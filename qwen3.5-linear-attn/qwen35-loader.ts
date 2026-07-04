/**
 * Real-weights loader for Qwen3.5-0.8B's text backbone — maps the HF
 * safetensors names/shapes (under `model.language_model.*`; the checkpoint
 * also ships `model.visual.*` and `mtp.*`, both ignored here — this project
 * only trains/verifies the causal-LM text path) onto `Qwen35Model`.
 *
 * Weight layout verified 2026-07 against the real safetensors header
 * (Qwen/Qwen3.5-0.8B). The one non-obvious transform, shared with LFM2's
 * loader: `linear_attn.conv1d.weight` is `[convDim, 1, K]` (torch depthwise
 * Conv1d); the mixer wants `[K, convDim]`, so squeeze the middle dim and
 * transpose — reuses `convWeightToKC` from `lfm2-loader.ts` since the
 * transform is identical.
 */
import * as tf from "@tensorflow/tfjs";
import { Qwen35Model, type Qwen35Config, type LayerWeights } from "./qwen35-model.ts";
import { convWeightToKC, type TensorReader } from "../lfm2-hybrid/lfm2-loader.ts";

export interface Qwen35HfConfig {
  model_type: string;
  hidden_size: number;
  num_hidden_layers: number;
  layer_types: string[];
  num_attention_heads: number;
  num_key_value_heads: number;
  head_dim?: number;
  linear_num_key_heads: number;
  linear_num_value_heads: number;
  linear_key_head_dim: number;
  linear_value_head_dim: number;
  linear_conv_kernel_dim: number;
  intermediate_size: number;
  vocab_size: number;
  rms_norm_eps?: number;
  norm_eps?: number;
  rope_parameters: { rope_theta: number; partial_rotary_factor?: number };
  eos_token_id?: number | number[];
}

export function normalizeQwen35Config(c: Qwen35HfConfig): Qwen35Config {
  if (c.model_type !== "qwen3_5_text" && c.model_type !== "qwen3_5")
    throw new Error(`normalizeQwen35Config: expected model_type "qwen3_5_text", got "${c.model_type}"`);
  if (c.linear_num_key_heads !== c.linear_num_value_heads)
    throw new Error("normalizeQwen35Config: linear_num_key_heads != linear_num_value_heads is not implemented");
  const headDim = c.head_dim ?? Math.floor(c.hidden_size / c.num_attention_heads);
  const layerTypes = c.layer_types.map((t) => {
    if (t === "linear_attention") return "linear" as const;
    if (t === "full_attention" || t === "attention") return "attention" as const;
    throw new Error(`Qwen3.5: unsupported layer_type "${t}"`);
  });
  const eos = c.eos_token_id ?? [];
  const partialRotary = c.rope_parameters.partial_rotary_factor ?? 1.0;
  return {
    hiddenSize: c.hidden_size,
    numLayers: c.num_hidden_layers,
    layerTypes,
    numHeads: c.num_attention_heads,
    numKvHeads: c.num_key_value_heads,
    headDim,
    linearHeads: c.linear_num_key_heads,
    keyHeadDim: c.linear_key_head_dim,
    valueHeadDim: c.linear_value_head_dim,
    convKernel: c.linear_conv_kernel_dim,
    intermediateSize: c.intermediate_size,
    vocabSize: c.vocab_size,
    rmsEps: c.rms_norm_eps ?? c.norm_eps ?? 1e-6,
    ropeTheta: c.rope_parameters.rope_theta,
    rotaryDim: Math.floor(headDim * partialRotary),
    eosTokenIds: Array.isArray(eos) ? eos : [eos],
  };
}

export async function loadQwen35(cfg: Qwen35Config, file: TensorReader): Promise<Qwen35Model> {
  const m = new Qwen35Model(cfg);
  const t2 = async (name: string): Promise<tf.Tensor> => {
    const { data, shape } = await file.read(name);
    return tf.tidy(() => tf.keep(tf.tensor2d(data, shape as [number, number]).transpose()));
  };
  const t1 = async (name: string): Promise<tf.Tensor> => {
    const { data, shape } = await file.read(name);
    return tf.keep(tf.tensor1d(data, undefined).reshape(shape) as tf.Tensor);
  };

  const P = "model.language_model";
  m.embed = await (async () => {
    const { data, shape } = await file.read(`${P}.embed_tokens.weight`);
    return tf.keep(tf.tensor2d(data, shape as [number, number]));
  })();
  m.finalNorm = await t1(`${P}.norm.weight`);

  for (let i = 0; i < cfg.numLayers; i++) {
    const p = `${P}.layers.${i}`;
    const common = {
      inputLayernorm: await t1(`${p}.input_layernorm.weight`),
      postAttentionLayernorm: await t1(`${p}.post_attention_layernorm.weight`),
      gateProj: await t2(`${p}.mlp.gate_proj.weight`),
      upProj: await t2(`${p}.mlp.up_proj.weight`),
      downProj: await t2(`${p}.mlp.down_proj.weight`),
    };
    if (cfg.layerTypes[i] === "attention") {
      m.layers.push({
        type: "attention",
        ...common,
        qProj: await t2(`${p}.self_attn.q_proj.weight`),
        kProj: await t2(`${p}.self_attn.k_proj.weight`),
        vProj: await t2(`${p}.self_attn.v_proj.weight`),
        oProj: await t2(`${p}.self_attn.o_proj.weight`),
        qNorm: await t1(`${p}.self_attn.q_norm.weight`),
        kNorm: await t1(`${p}.self_attn.k_norm.weight`),
      } as LayerWeights);
    } else {
      const { data, shape } = await file.read(`${p}.linear_attn.conv1d.weight`);
      m.layers.push({
        type: "linear",
        ...common,
        inProjQkv: await t2(`${p}.linear_attn.in_proj_qkv.weight`),
        inProjZ: await t2(`${p}.linear_attn.in_proj_z.weight`),
        inProjA: await t2(`${p}.linear_attn.in_proj_a.weight`),
        inProjB: await t2(`${p}.linear_attn.in_proj_b.weight`),
        convWeight: tf.keep(convWeightToKC(data, shape)),
        dtBias: await t1(`${p}.linear_attn.dt_bias`),
        aLog: await t1(`${p}.linear_attn.A_log`),
        gatedNorm: await t1(`${p}.linear_attn.norm.weight`),
        outProj: await t2(`${p}.linear_attn.out_proj.weight`),
      } as LayerWeights);
    }
    await new Promise((r) => setTimeout(r, 0));
  }
  return m;
}
