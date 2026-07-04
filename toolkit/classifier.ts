/**
 * Architecture classifier — the generalized core of this research toolkit.
 *
 * Given any Hugging Face `config.json`, decide how much work it takes to
 * fine-tune the model in this browser engine. It encodes the two case
 * studies as an automatic decision procedure:
 *
 *   - Granite 4.0: a `granitemoehybrid` whose layers are all attention with
 *     0 experts is NOT a hybrid — it's a dense muP transformer (the class
 *     name lies). The classifier looks at layer_types/experts, not the name.
 *   - LFM2.5: interleaved conv + attention needs a per-layer mixer dispatch,
 *     which now exists in lfm2-hybrid/ (this project).
 *
 * Pure and dependency-free so it runs in Node, the browser, or a test.
 */

export interface HfConfigLike {
  model_type?: string;
  architectures?: string[];
  hidden_size?: number;
  num_hidden_layers?: number;
  num_attention_heads?: number;
  num_key_value_heads?: number;
  head_dim?: number;
  intermediate_size?: number;
  vocab_size?: number;
  layer_types?: string[];
  num_local_experts?: number;
  num_experts?: number;
  num_experts_per_tok?: number;
  tie_word_embeddings?: boolean;
  tie_embedding?: boolean;
  // muP scalars (Granite-style)
  embedding_multiplier?: number;
  attention_multiplier?: number;
  residual_multiplier?: number;
  logits_scaling?: number;
  // hybrid hints
  conv_dim?: number;
  conv_L_cache?: number;
  // multimodal wrapper (Qwen3.5-VL-style): the text backbone's real config
  // lives nested here, NOT at top level — vision_config sits alongside it.
  text_config?: HfConfigLike;
  [k: string]: unknown;
}

export type SupportLevel =
  | "as-is" // dense attention (gemma/qwen/llama-like) — engine trains today
  | "muP-scalars" // dense but needs muP multipliers (Granite path — supported)
  | "hybrid-dispatch" // conv/attention interleave (LFM2 path — see lfm2-hybrid/)
  | "gated-deltanet-dispatch" // Qwen3.5-style linear_attn/attention hybrid — see qwen3.5-linear-attn/ (supported)
  | "mamba-unsupported" // real SSM/mamba layers — no kernel yet
  | "linear-attn-unsupported" // gated linear attention / gated-delta-net layers (other families) — no recurrent kernel yet
  | "moe-unsupported" // expert routing — no kernel yet
  | "unknown";

export interface ArchReport {
  repo?: string;
  modelType: string;
  family: string;
  dims: {
    hiddenSize?: number;
    numLayers?: number;
    numHeads?: number;
    numKvHeads?: number;
    headDim?: number;
    intermediateSize?: number;
    vocabSize?: number;
  };
  gqa: { ratio: number | null; grouped: boolean };
  mixers: { attention: number; conv: number; mamba: number; linear: number; other: number; source: "layer_types" | "assumed-all-attention" };
  moe: { experts: number; isMoE: boolean };
  mup: {
    embedding_multiplier?: number;
    attention_multiplier?: number;
    residual_multiplier?: number;
    logits_scaling?: number;
    isMuP: boolean;
  };
  tieEmbeddings: boolean;
  verdict: { support: SupportLevel; headline: string; reasons: string[]; nextSteps: string[] };
}

function familyOf(modelType: string, archs: string[]): string {
  const s = (modelType + " " + archs.join(" ")).toLowerCase();
  if (s.includes("gemma")) return "gemma";
  if (s.includes("qwen")) return "qwen";
  if (s.includes("granite")) return "granite";
  if (s.includes("lfm2")) return "lfm2";
  if (s.includes("llama")) return "llama";
  if (s.includes("mistral") || s.includes("mixtral")) return "mistral";
  if (s.includes("phi")) return "phi";
  return modelType || "unknown";
}

const ATTN = new Set(["attention", "full_attention", "sliding_attention"]);
const CONV = new Set(["conv", "short_conv"]);
const MAMBA = new Set(["mamba", "mamba2", "ssm", "recurrent"]);
// Gated/linear attention (Qwen3-Next / Qwen3.5 "linear_attn", RWKV-style,
// GatedDeltaNet-style): NOT plain softmax attention despite the "attention"
// in the name, and often carries real selective-SSM parameters (A_log,
// dt_bias — see inspectWeights in hub.ts) under a name that hides it.
const LINEAR = new Set(["linear_attention", "linear_attn", "gated_linear_attention", "gated_deltanet", "gated_delta_net"]);

export function classify(cfg: HfConfigLike, repo?: string): ArchReport {
  // Multimodal wrappers (Qwen3.5-VL-style) nest the real text-backbone config
  // under text_config, alongside a sibling vision_config — the fields this
  // classifier reads (layer_types, hidden_size, ...) live there, not at top
  // level. Merge it in (child wins) but keep the outer model_type/architectures
  // available too, since either can name the family.
  const outerModelType = cfg.model_type ?? "";
  const merged: HfConfigLike = cfg.text_config ? { ...cfg, ...cfg.text_config } : cfg;

  const modelType = merged.model_type ?? outerModelType;
  const family = familyOf(outerModelType + " " + modelType, merged.architectures ?? cfg.architectures ?? []);
  const layers = merged.num_hidden_layers ?? merged.layer_types?.length ?? 0;

  // mixers from layer_types (fall back to all-attention when absent)
  let attention = 0, conv = 0, mamba = 0, linear = 0, other = 0;
  let source: "layer_types" | "assumed-all-attention";
  if (merged.layer_types && merged.layer_types.length) {
    source = "layer_types";
    for (const t of merged.layer_types) {
      const l = t.toLowerCase();
      if (ATTN.has(l)) attention++;
      else if (CONV.has(l)) conv++;
      else if (MAMBA.has(l)) mamba++;
      else if (LINEAR.has(l)) linear++;
      else other++;
    }
  } else {
    source = "assumed-all-attention";
    attention = layers;
  }
  const experts = merged.num_local_experts ?? merged.num_experts ?? 0;
  const isMoE = experts > 0 && (merged.num_experts_per_tok ?? 0) > 0;

  const mup = {
    embedding_multiplier: merged.embedding_multiplier,
    attention_multiplier: merged.attention_multiplier,
    residual_multiplier: merged.residual_multiplier,
    logits_scaling: merged.logits_scaling,
    isMuP:
      merged.residual_multiplier !== undefined ||
      merged.logits_scaling !== undefined ||
      merged.embedding_multiplier !== undefined ||
      merged.attention_multiplier !== undefined,
  };

  const numHeads = merged.num_attention_heads;
  const numKv = merged.num_key_value_heads ?? numHeads;
  const ratio = numHeads && numKv ? numHeads / numKv : null;
  const headDim = merged.head_dim ?? (merged.hidden_size && numHeads ? Math.floor(merged.hidden_size / numHeads) : undefined);

  // ---- verdict ----
  const reasons: string[] = [];
  const nextSteps: string[] = [];
  let support: SupportLevel;
  let headline: string;

  if (mamba > 0) {
    support = "mamba-unsupported";
    headline = `${mamba} SSM/mamba layer(s) — needs a selective-scan kernel (not built)`;
    reasons.push(`layer_types contains ${mamba} mamba/ssm layer(s)`);
    nextSteps.push("Out of scope for the current engine: SSM chunked-scan has no browser kernel yet.");
  } else if (linear > 0 && modelType.includes("qwen3_5")) {
    support = "gated-deltanet-dispatch";
    headline = `Qwen3.5-style Gated-DeltaNet/attention hybrid (${linear} linear_attn + ${attention} attention) — use the qwen3.5-linear-attn path`;
    reasons.push(`layer_types interleaves ${linear} linear_attention (Gated DeltaNet) and ${attention} full_attention layers`);
    nextSteps.push("Follow qwen3.5-linear-attn/ in this project: per-layer linear_attn|attention dispatch + recurrent-state cache (already built and forward-parity verified for Qwen3.5-0.8B).");
    nextSteps.push("Map weights with qwen3.5-linear-attn/qwen35-loader.ts; if hidden_size/head dims differ from the 0.8B checkpoint this was verified against, re-run its forward-parity check before trusting it.");
  } else if (linear > 0) {
    support = "linear-attn-unsupported";
    headline = `${linear} gated/linear-attention layer(s) — needs a recurrent-state kernel (not built)`;
    reasons.push(`layer_types names ${linear} layer(s) "linear_attention"-style — NOT softmax attention despite the name`);
    reasons.push("weight probe often shows A_log/dt_bias (selective-SSM/GatedDeltaNet params) hiding under this layer_type — check inspectWeights before assuming otherwise");
    nextSteps.push("Out of scope for the current engine: gated-linear-attention/GatedDeltaNet recurrence has no browser kernel yet (same gap as mamba-unsupported).");
    nextSteps.push("If this turns out to be the same Gated-DeltaNet shape Qwen3.5 uses, qwen3.5-linear-attn/ may port directly — check A_log/dt_bias/conv1d weight names against its RESULTS.md before assuming a from-scratch build is needed.");
  } else if (isMoE) {
    support = "moe-unsupported";
    headline = `Mixture-of-Experts (${experts} experts) — needs expert routing (not built)`;
    reasons.push(`num_local_experts=${experts}, num_experts_per_tok=${merged.num_experts_per_tok}`);
    nextSteps.push("Out of scope: per-token expert routing has no browser kernel yet.");
  } else if (conv > 0) {
    support = "hybrid-dispatch";
    headline = `Conv/attention hybrid (${conv} conv + ${attention} attention) — use the LFM2 path`;
    reasons.push(`layer_types interleaves ${conv} conv and ${attention} attention layers`);
    nextSteps.push("Follow lfm2-hybrid/ in this project: per-layer mixer dispatch + conv-KV-cache (already built for LFM2).");
    nextSteps.push("Map weights with a loader like lfm2-hybrid/lfm2-loader.ts; verify the B/C/x split order against the real model code.");
    nextSteps.push("Gate on a forward-parity check (toolkit/parity.ts) before trusting it.");
  } else if (mup.isMuP) {
    support = "muP-scalars";
    headline = "Dense muP transformer — supported (Granite path)";
    if (modelType.includes("hybrid"))
      reasons.push(`class name says "${modelType}" but layers are all attention with ${experts} experts — it is DENSE, not a hybrid`);
    reasons.push("muP scalars present: " +
      ["embedding_multiplier", "attention_multiplier", "residual_multiplier", "logits_scaling"]
        .filter((k) => merged[k as keyof HfConfigLike] !== undefined)
        .join(", "));
    nextSteps.push("Apply muP multipliers in your engine's config normalization (embedding/attention/residual/logits scalars — see granite-mup/ for the reference math). Fine-tune at the SAME base LR as non-muP models.");
    nextSteps.push("Do NOT divide LR by residual_multiplier — it starves the adapter (see granite-mup/RESULTS.md).");
    nextSteps.push("Run: npm run recipe-sweep to confirm the LR band on a stand-in.");
  } else {
    support = "as-is";
    headline = "Dense attention transformer — trains today, no engine changes";
    reasons.push(`${attention} attention layer(s), no experts, no conv/mamba, no muP scalars`);
    nextSteps.push("Wire it into your model catalog/config as a plain dense transformer — no special-casing needed.");
    nextSteps.push("Run: npm run recipe-sweep to confirm the LR band.");
  }

  if (ratio && ratio > 1) reasons.push(`GQA ${numHeads}/${numKv} (ratio ${ratio}) — engine handles via head gather`);

  return {
    repo,
    modelType,
    family,
    dims: {
      hiddenSize: merged.hidden_size,
      numLayers: layers,
      numHeads,
      numKvHeads: numKv,
      headDim,
      intermediateSize: merged.intermediate_size,
      vocabSize: merged.vocab_size,
    },
    gqa: { ratio, grouped: !!ratio && ratio > 1 },
    mixers: { attention, conv, mamba, linear, other, source },
    moe: { experts, isMoE },
    mup,
    tieEmbeddings: merged.tie_word_embeddings ?? merged.tie_embedding ?? false,
    verdict: { support, headline, reasons, nextSteps },
  };
}

/** Human-readable report for a CLI. */
export function formatReport(r: ArchReport): string {
  const L: string[] = [];
  L.push(`# ${r.repo ?? r.modelType}`);
  L.push(`family: ${r.family}   model_type: ${r.modelType}`);
  const d = r.dims;
  L.push(`dims: hidden=${d.hiddenSize} layers=${d.numLayers} heads=${d.numHeads}/${d.numKvHeads} head_dim=${d.headDim} inter=${d.intermediateSize} vocab=${d.vocabSize}`);
  L.push(`mixers (${r.mixers.source}): attention=${r.mixers.attention} conv=${r.mixers.conv} mamba=${r.mixers.mamba} linear=${r.mixers.linear} other=${r.mixers.other}`);
  L.push(`moe: ${r.moe.isMoE ? `YES (${r.moe.experts} experts)` : "no"}   muP: ${r.mup.isMuP ? "YES" : "no"}   tie_embeddings: ${r.tieEmbeddings}`);
  if (r.mup.isMuP)
    L.push(`  muP scalars: embed=${r.mup.embedding_multiplier} attn=${r.mup.attention_multiplier} residual=${r.mup.residual_multiplier} logits=${r.mup.logits_scaling}`);
  L.push("");
  L.push(`VERDICT [${r.verdict.support}]: ${r.verdict.headline}`);
  for (const why of r.verdict.reasons) L.push(`  · ${why}`);
  L.push("next steps:");
  for (const s of r.verdict.nextSteps) L.push(`  → ${s}`);
  return L.join("\n");
}
