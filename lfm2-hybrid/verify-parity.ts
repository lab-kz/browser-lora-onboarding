/**
 * Real-weights forward-parity check: loads the actual LFM2.5-1.2B-Instruct
 * checkpoint into `Lfm2Model` via `lfm2-loader.ts` + the local safetensors
 * reader, runs one forward pass on the exact input_ids a `transformers`
 * reference used, and compares next-token logits via `toolkit/parity.ts`.
 *
 * Usage: node lfm2-hybrid/verify-parity.ts <ckpt-dir> <reference.json>
 *   ckpt-dir must contain config.json + model.safetensors.
 *   reference.json is produced by toolkit/parity.ts's REFERENCE_SNIPPET.
 */
import { readFileSync } from "node:fs";
import * as tf from "@tensorflow/tfjs";
import { loadLfm2, normalizeLfm2Config, type Lfm2HfConfig } from "./lfm2-loader.ts";
import { openLocalSafetensors } from "../toolkit/safetensors-reader.ts";
import { compareLogits } from "../toolkit/parity.ts";

async function main() {
  const [ckptDir, referencePath] = process.argv.slice(2);
  if (!ckptDir || !referencePath) {
    console.error("usage: node verify-parity.ts <ckpt-dir> <reference.json>");
    process.exit(1);
  }

  await tf.setBackend("cpu");
  await tf.ready();

  const hfCfg = JSON.parse(readFileSync(`${ckptDir}/config.json`, "utf8")) as Lfm2HfConfig;
  const cfg = normalizeLfm2Config(hfCfg);
  const reader = openLocalSafetensors(`${ckptDir}/model.safetensors`);
  console.log(`loading ${cfg.numLayers} layers (${cfg.layerTypes.filter((t) => t === "attention").length} attn, ${cfg.layerTypes.filter((t) => t === "conv").length} conv)...`);
  const model = await loadLfm2(cfg, reader);
  reader.close();
  console.log(`loaded. intermediateSize=${cfg.intermediateSize}`);

  const ref = JSON.parse(readFileSync(referencePath, "utf8")) as {
    repo: string;
    prompt: string;
    input_ids: number[];
    logits: number[];
  };
  console.log(`prompt: ${JSON.stringify(ref.prompt)}, ${ref.input_ids.length} tokens`);

  const ids = tf.tensor2d([ref.input_ids], [1, ref.input_ids.length], "int32");
  const hidden = model.forwardHidden(ids);
  const logitsT = model.lastLogits(hidden);
  const engineLogits = Array.from(await logitsT.data());
  ids.dispose();
  hidden.dispose();
  logitsT.dispose();
  model.dispose();

  const cmp = compareLogits(engineLogits, ref.logits);
  console.log(JSON.stringify(cmp, null, 2));
  if (!cmp.pass) {
    console.error("FORWARD-PARITY FAILED");
    process.exit(1);
  }
  console.log("FORWARD-PARITY PASSED");
}

main();
