/**
 * Real-weights loader for LFM2.5 — maps the HF safetensors names/shapes onto
 * Lfm2Model. Lives in this standalone research project during the research
 * phase; merging the hybrid dispatch into a product engine's config/model
 * modules is the integration step once a real-weights forward-parity check
 * passes.
 *
 * Weight layout verified 2026-07 against the real safetensors header
 * (LiquidAI/LFM2.5-1.2B-Instruct). The two non-obvious transforms:
 *   - conv.conv.weight is [convDim, 1, K] (torch depthwise Conv1d); the mixer
 *     wants [K, convDim], so squeeze the middle dim and transpose.
 *   - feed_forward is SwiGLU: w1 = gate, w3 = up, w2 = down (HF Lfm2MLP does
 *     w2(silu(w1 x) * w3 x)); Lfm2Model.swiglu matches this exactly.
 */
import * as tf from "@tensorflow/tfjs";
import { Lfm2Model, type Lfm2Config, type LayerWeights } from "./lfm2-model.ts";

export interface Lfm2HfConfig {
  model_type: string;
  hidden_size: number;
  num_hidden_layers: number;
  layer_types: string[];
  num_attention_heads: number;
  num_key_value_heads: number;
  head_dim?: number;
  conv_dim: number;
  conv_L_cache: number;
  vocab_size: number;
  norm_eps?: number;
  rms_norm_eps?: number;
  rope_theta: number;
  eos_token_id?: number | number[];
}

export function normalizeLfm2Config(c: Lfm2HfConfig): Lfm2Config {
  if (c.model_type !== "lfm2")
    throw new Error(`normalizeLfm2Config: expected model_type "lfm2", got "${c.model_type}"`);
  const headDim = c.head_dim ?? Math.floor(c.hidden_size / c.num_attention_heads);
  const layerTypes = c.layer_types.map((t) => {
    if (t === "conv") return "conv" as const;
    if (t === "full_attention" || t === "attention") return "attention" as const;
    throw new Error(`LFM2: unsupported layer_type "${t}"`);
  });
  const eos = c.eos_token_id ?? [];
  return {
    hiddenSize: c.hidden_size,
    numLayers: c.num_hidden_layers,
    layerTypes,
    numHeads: c.num_attention_heads,
    numKvHeads: c.num_key_value_heads,
    headDim,
    // real ffn width comes from the weight shape, not the config's rounded
    // block_ff_dim — filled in during load from w1's shape.
    intermediateSize: 0,
    vocabSize: c.vocab_size,
    rmsEps: c.rms_norm_eps ?? c.norm_eps ?? 1e-5,
    ropeTheta: c.rope_theta,
    convDim: c.conv_dim,
    convK: c.conv_L_cache,
    eosTokenIds: Array.isArray(eos) ? eos : [eos],
  };
}

/** Minimal shape of what we need from a safetensors reader. */
export interface TensorReader {
  read(name: string): Promise<{ data: Float32Array; shape: number[] }>;
  index: { tensors: Map<string, unknown> };
}

/** conv.conv.weight [convDim,1,K] -> [K,convDim] (mixer's tap-major layout). */
export function convWeightToKC(data: Float32Array, shape: number[]): tf.Tensor {
  const [convDim, one, K] = shape as [number, number, number];
  if (one !== 1) throw new Error(`unexpected conv weight shape ${JSON.stringify(shape)}`);
  return tf.tidy(() => tf.tensor3d(data, [convDim, 1, K]).reshape([convDim, K]).transpose());
}

export async function loadLfm2(cfg: Lfm2Config, file: TensorReader): Promise<Lfm2Model> {
  const m = new Lfm2Model(cfg);
  const t2 = async (name: string): Promise<tf.Tensor> => {
    const { data, shape } = await file.read(name);
    return tf.tidy(() => tf.keep(tf.tensor2d(data, shape as [number, number]).transpose()));
  };
  const t1 = async (name: string): Promise<tf.Tensor> => {
    const { data, shape } = await file.read(name);
    return tf.keep(tf.tensor1d(data, undefined).reshape(shape) as tf.Tensor);
  };

  m.embed = await (async () => {
    const { data, shape } = await file.read("model.embed_tokens.weight");
    return tf.keep(tf.tensor2d(data, shape as [number, number]));
  })();
  m.finalNorm = await t1("model.embedding_norm.weight");

  for (let i = 0; i < cfg.numLayers; i++) {
    const p = `model.layers.${i}`;
    const w1 = await t2(`${p}.feed_forward.w1.weight`);
    if (cfg.intermediateSize === 0) cfg.intermediateSize = w1.shape[1] as number;
    const common = {
      operatorNorm: await t1(`${p}.operator_norm.weight`),
      ffnNorm: await t1(`${p}.ffn_norm.weight`),
      w1,
      w2: await t2(`${p}.feed_forward.w2.weight`),
      w3: await t2(`${p}.feed_forward.w3.weight`),
    };
    if (cfg.layerTypes[i] === "attention") {
      m.layers.push({
        type: "attention",
        ...common,
        qProj: await t2(`${p}.self_attn.q_proj.weight`),
        kProj: await t2(`${p}.self_attn.k_proj.weight`),
        vProj: await t2(`${p}.self_attn.v_proj.weight`),
        oProj: await t2(`${p}.self_attn.out_proj.weight`),
        qNorm: await t1(`${p}.self_attn.q_layernorm.weight`),
        kNorm: await t1(`${p}.self_attn.k_layernorm.weight`),
      } as LayerWeights);
    } else {
      const { data, shape } = await file.read(`${p}.conv.conv.weight`);
      m.layers.push({
        type: "conv",
        ...common,
        inProj: await t2(`${p}.conv.in_proj.weight`),
        convWeight: tf.keep(convWeightToKC(data, shape)),
        outProj: await t2(`${p}.conv.out_proj.weight`),
      } as LayerWeights);
    }
    await new Promise((r) => setTimeout(r, 0));
  }
  return m;
}
