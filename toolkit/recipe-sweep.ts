/**
 * recipe-sweep — find the LoRA learning-rate band that trains a model without
 * the "collapse to one token" failure, on a fast CPU stand-in.
 *
 *   node toolkit/recipe-sweep.ts --preset granite
 *   node toolkit/recipe-sweep.ts --preset plain
 *   node toolkit/recipe-sweep.ts --repo ibm-granite/granite-4.0-350m
 *   npm run recipe-sweep -- --preset granite
 *
 * Flags:
 *   --preset granite|plain     built-in muP / non-muP scalar sets
 *   --repo <hf-repo>           derive muP scalars from a live config.json
 *   --lrs 5e-4,1e-3,5e-3,1e-2  learning rates to sweep (default shown)
 *   --seeds 1,2,3              base-weight seeds (default 1,2,3)
 *   --steps 200                training steps per run
 *
 * Output: a per-LR table (clean vs collapse across seeds) + a recommended LR,
 * plus a control run at LR÷residual_multiplier to show that scaling the LR
 * down by the muP residual (an intuitive but WRONG "fix") starves training.
 *
 * The stand-in uses small random weights: it maps the SHAPE of the boundary
 * (where undertraining begins), not a real checkpoint's absolute LR. Confirm
 * the winning recipe on real weights before shipping (see README.md).
 */
import * as tf from "@tensorflow/tfjs";
import { MupStandIn, trainStep, greedy, type MupParams, type Pair } from "./mup-standin.ts";
import { classify, type HfConfigLike } from "./classifier.ts";
import { fetchConfig } from "./hub.ts";

// small dims for speed; muP scalars are what matter for the boundary shape
const BASE_DIMS = {
  hiddenSize: 32, numLayers: 2, numHeads: 4, numKvHeads: 2, headDim: 8,
  intermediateSize: 64, vocabSize: 40,
};

function presetParams(preset: string): { params: MupParams; label: string; residualMultiplier: number } {
  if (preset === "granite" || preset === "mup") {
    return {
      label: "granite (muP)",
      residualMultiplier: 0.263,
      params: { ...BASE_DIMS, embedScale: 12, attnScale: 1 / BASE_DIMS.headDim, residualMultiplier: 0.263, logitsScale: 4 },
    };
  }
  return {
    label: "plain (non-muP)",
    residualMultiplier: 1,
    params: { ...BASE_DIMS, embedScale: 1, attnScale: 1 / Math.sqrt(BASE_DIMS.headDim), residualMultiplier: 1, logitsScale: 1 },
  };
}

function paramsFromConfig(cfg: HfConfigLike): { params: MupParams; label: string; residualMultiplier: number } {
  const r = classify(cfg);
  const isMuP = r.mup.isMuP;
  const residualMultiplier = cfg.residual_multiplier ?? 1;
  return {
    label: `${r.repo ?? cfg.model_type} (${isMuP ? "muP" : "non-muP"})`,
    residualMultiplier,
    params: {
      ...BASE_DIMS,
      embedScale: cfg.embedding_multiplier ?? 1,
      attnScale: isMuP ? 1 / BASE_DIMS.headDim : 1 / Math.sqrt(BASE_DIMS.headDim),
      residualMultiplier,
      logitsScale: cfg.logits_scaling ?? 1,
    },
  };
}

// dataset: three facts sharing a prefix (the hard case that exposes undertraining)
const DATA: Pair[] = [
  { promptIds: [1, 2, 3, 4, 5], completionIds: [10, 11, 12, 39] },
  { promptIds: [1, 2, 3, 6, 7], completionIds: [20, 21, 39] },
  { promptIds: [1, 2, 3, 8, 9], completionIds: [30, 31, 32, 33, 39] },
];
const collapsed = (g: number[]) => g.length === 0 || g.every((t) => t === g[0]);

async function runOne(params: MupParams, seed: number, lr: number, steps: number) {
  const m = new MupStandIn(params, seed);
  m.attachLora(8, 42);
  const opt = tf.train.adam(lr);
  let last = NaN;
  for (let i = 0; i < steps; i++) last = await trainStep(m, DATA[i % DATA.length]!, opt);
  let clean = true;
  for (const d of DATA) {
    const g = greedy(m, d.promptIds, d.completionIds.length + 1);
    const want = d.completionIds.slice(0, -1);
    if (collapsed(g) || g.slice(0, want.length).join(",") !== want.join(",")) clean = false;
  }
  opt.dispose();
  m.dispose();
  return { last, clean };
}

async function main() {
  await tf.setBackend("cpu");
  await tf.ready();
  const args = process.argv.slice(2);
  const val = (flag: string) => {
    const i = args.indexOf(flag);
    return i >= 0 ? args[i + 1] : undefined;
  };
  const steps = Number(val("--steps") ?? 250);
  const seeds = (val("--seeds") ?? "1,2,3").split(",").map(Number);
  const lrs = (val("--lrs") ?? "5e-4,1e-3,5e-3,1e-2,2e-2").split(",").map(Number);

  let cfgBundle: { params: MupParams; label: string; residualMultiplier: number };
  const repo = val("--repo");
  if (repo) {
    console.error(`fetching ${repo} config …`);
    const cfg = (await fetchConfig(repo)) as HfConfigLike;
    cfgBundle = paramsFromConfig({ ...cfg, model_type: cfg.model_type });
    cfgBundle.label = `${repo} (${cfgBundle.residualMultiplier !== 1 ? "muP" : "non-muP"})`;
  } else {
    cfgBundle = presetParams(val("--preset") ?? "granite");
  }
  const { params, label, residualMultiplier } = cfgBundle;

  console.log(`\nrecipe-sweep: ${label}`);
  console.log(`scalars: embed×${params.embedScale} attn=${params.attnScale.toFixed(4)} residual×${params.residualMultiplier} logits÷${params.logitsScale}`);
  console.log(`grid: lrs=[${lrs.join(", ")}] seeds=[${seeds.join(", ")}] steps=${steps}, dataset=3 facts\n`);

  const perLr: { lr: number; clean: number; meanLoss: number }[] = [];
  for (const lr of lrs) {
    let clean = 0, lossSum = 0;
    for (const seed of seeds) {
      const r = await runOne(params, seed, lr, steps);
      if (r.clean) clean++;
      lossSum += r.last;
      process.stdout.write(`  lr=${lr.toExponential(1)} seed=${seed}: loss=${r.last.toFixed(3)} ${r.clean ? "ok" : "COLLAPSE/partial"}\n`);
    }
    perLr.push({ lr, clean, meanLoss: lossSum / seeds.length });
  }

  console.log("\n  LR        clean/seeds   mean-loss");
  for (const p of perLr) console.log(`  ${p.lr.toExponential(1)}      ${p.clean}/${seeds.length}          ${p.meanLoss.toFixed(3)}`);

  const winner = perLr.find((p) => p.clean === seeds.length) ?? [...perLr].sort((a, b) => b.clean - a.clean)[0]!;
  console.log(`\n  → recommended LR (stand-in): ${winner.lr.toExponential(1)}  (${winner.clean}/${seeds.length} seeds clean)`);

  if (residualMultiplier !== 1) {
    const hackLr = winner.lr * residualMultiplier;
    const hack = await runOne(params, seeds[0]!, hackLr, steps);
    console.log(`  control: LR÷residual_multiplier = ${hackLr.toExponential(1)} → loss=${hack.last.toFixed(3)} ${hack.clean ? "ok" : "COLLAPSE/partial"}`);
    console.log(`           (this is the WRONG "fix": dividing by residual_multiplier starves a muP adapter)`);
  }
  console.log("\n  NOTE: stand-in maps the boundary shape, not a real checkpoint's absolute LR.");
  console.log("  Confirm the winning recipe on real weights before shipping (see README.md).\n");
}

main().catch((e) => {
  console.error("recipe-sweep failed:", e.message);
  process.exit(1);
});
