/**
 * VENDORED SNAPSHOT — copied from web_llm_train/engine/config.ts (2026-07) so
 * this research project has zero source dependency on the product repo. It
 * will NOT auto-track upstream changes; re-copy manually if the product
 * engine's config shape changes in a way that matters to these experiments.
 *
 * Normalize HF config.json into one engine config for Gemma3/Qwen3/Granite.
 */

export interface HfConfig {
  model_type: string;
  hidden_size: number;
  num_hidden_layers: number;
  num_attention_heads: number;
  num_key_value_heads: number;
  head_dim?: number;
  intermediate_size: number;
  vocab_size: number;
  rms_norm_eps: number;
  rope_theta: number;
  rope_local_base_freq?: number;
  layer_types?: string[];
  query_pre_attn_scalar?: number;
  hidden_activation?: string;
  hidden_act?: string;
  tie_word_embeddings?: boolean;
  sliding_window?: number;
  eos_token_id?: number | number[];
  bos_token_id?: number;
  /** Granite muP-style scalars (granitemoehybrid) */
  embedding_multiplier?: number;
  attention_multiplier?: number;
  residual_multiplier?: number;
  logits_scaling?: number;
  num_local_experts?: number;
}

export interface EngineConfig {
  modelType: "gemma3" | "qwen3" | "granite";
  hiddenSize: number;
  numLayers: number;
  numHeads: number;
  numKvHeads: number;
  headDim: number;
  intermediateSize: number;
  vocabSize: number;
  rmsEps: number;
  /** per-layer rope theta (gemma alternates local/global) */
  ropeTheta: number[];
  activation: "gelu_tanh" | "silu";
  /** gemma: norm weight is (1+w); 4 norms per block */
  gemmaStyle: boolean;
  attnScale: number;
  /** multiplier on token embeddings (gemma: sqrt(hidden); granite: 12; else 1) */
  embedScale: number;
  /** each block's residual contribution is scaled by this (granite muP; else 1) */
  residualMultiplier: number;
  /** logits are DIVIDED by this before softmax (granite muP; else 1) */
  logitsScale: number;
  slidingWindow?: number;
  eosTokenIds: number[];
  bosTokenId?: number;
}

export function normalizeConfig(c: HfConfig): EngineConfig {
  const headDim =
    c.head_dim ?? Math.floor(c.hidden_size / c.num_attention_heads);
  const isGemma = c.model_type === "gemma3_text" || c.model_type === "gemma3";
  const isQwen = c.model_type === "qwen3";
  // Granite 4.0 dense checkpoints (350m, nano-1b) ship under the hybrid
  // class name, but their layer_types are ALL "attention" with 0 experts.
  // Only those plain-attention checkpoints are accepted; a genuinely hybrid
  // Granite (mamba layers or experts > 0) still throws below.
  const isGranite =
    c.model_type === "granitemoehybrid" &&
    (c.layer_types ?? []).every((t) => t === "attention") &&
    (c.num_local_experts ?? 0) === 0;
  if (!isGemma && !isQwen && !isGranite)
    throw new Error(
      `unsupported architecture "${c.model_type}" — v1 engine covers gemma3/qwen3/granite(dense)`,
    );

  const ropeTheta = Array.from({ length: c.num_hidden_layers }, (_, i) => {
    if (isGemma && c.layer_types && c.rope_local_base_freq) {
      return c.layer_types[i] === "sliding_attention"
        ? c.rope_local_base_freq
        : c.rope_theta;
    }
    return c.rope_theta;
  });

  const eos = c.eos_token_id ?? [];
  return {
    modelType: isGemma ? "gemma3" : isGranite ? "granite" : "qwen3",
    hiddenSize: c.hidden_size,
    numLayers: c.num_hidden_layers,
    numHeads: c.num_attention_heads,
    numKvHeads: c.num_key_value_heads,
    headDim,
    intermediateSize: c.intermediate_size,
    vocabSize: c.vocab_size,
    rmsEps: c.rms_norm_eps,
    ropeTheta,
    activation: isGemma ? "gelu_tanh" : "silu",
    gemmaStyle: isGemma,
    // granite uses a flat attention_multiplier (1/headDim) instead of the
    // usual 1/sqrt(headDim) — part of its muP parameterization.
    attnScale:
      isGranite && c.attention_multiplier !== undefined
        ? c.attention_multiplier
        : 1 / Math.sqrt(c.query_pre_attn_scalar ?? headDim),
    embedScale: isGemma
      ? Math.sqrt(c.hidden_size)
      : (c.embedding_multiplier ?? 1),
    residualMultiplier: c.residual_multiplier ?? 1,
    logitsScale: c.logits_scaling ?? 1,
    slidingWindow: c.sliding_window,
    eosTokenIds: Array.isArray(eos) ? eos : [eos],
    bosTokenId: c.bos_token_id,
  };
}
