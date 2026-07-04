/**
 * Validates the LFM2 real-weights mapping WITHOUT the 2.4 GB download: a mock
 * safetensors reader returns the real tensor names/shapes with known data, and
 * we assert the transforms (conv weight reshape, Linear transpose, ffn width
 * inferred from w1) assemble into a runnable model. The one thing this can't
 * check is numeric parity vs HF transformers — that needs the real checkpoint
 * (a forward-parity check is the gate before merging into the main engine).
 */
import { beforeAll, describe, expect, it } from "vitest";
import * as tf from "@tensorflow/tfjs";
import { convWeightToKC, loadLfm2, normalizeLfm2Config, type TensorReader, type Lfm2HfConfig } from "./lfm2-loader";

// Real LFM2.5-1.2B config fields (subset), as fetched from HF.
const realCfg: Lfm2HfConfig = {
  model_type: "lfm2",
  hidden_size: 2048,
  num_hidden_layers: 16,
  layer_types: ["conv","conv","full_attention","conv","conv","full_attention","conv","conv","full_attention","conv","full_attention","conv","full_attention","conv","full_attention","conv"],
  num_attention_heads: 32,
  num_key_value_heads: 8,
  conv_dim: 2048,
  conv_L_cache: 3,
  vocab_size: 65536,
  norm_eps: 1e-5,
  rope_theta: 1e6,
  eos_token_id: 7,
};

describe("LFM2 real-weights loader", () => {
  beforeAll(async () => {
    await tf.setBackend("cpu");
    await tf.ready();
  });

  it("normalizes the real config: 10 conv + 6 attention, head_dim 64", () => {
    const cfg = normalizeLfm2Config(realCfg);
    expect(cfg.layerTypes.filter((t) => t === "attention").length).toBe(6);
    expect(cfg.layerTypes.filter((t) => t === "conv").length).toBe(10);
    // attention at 2,5,8,10,12,14
    expect([2, 5, 8, 10, 12, 14].every((i) => cfg.layerTypes[i] === "attention")).toBe(true);
    expect(cfg.headDim).toBe(64);
    expect(cfg.convK).toBe(3);
    expect(cfg.eosTokenIds).toEqual([7]);
  });

  it("convWeightToKC maps [convDim,1,K] -> [K,convDim] preserving tap order", async () => {
    // convDim=2, K=3; element (ch, 0, k) must land at (k, ch)
    const data = new Float32Array([
      /*ch0*/ 10, 11, 12,
      /*ch1*/ 20, 21, 22,
    ]);
    const out = convWeightToKC(data, [2, 1, 3]);
    expect(out.shape).toEqual([3, 2]);
    const arr = (await out.array()) as number[][];
    expect(arr).toEqual([
      [10, 20], // k=0: oldest tap, ch0 & ch1
      [11, 21],
      [12, 22],
    ]);
    out.dispose();
  });

  it("assembles a runnable model from a mock reader (all names/shapes line up)", async () => {
    // tiny stand-in with the real naming scheme
    const cfg = normalizeLfm2Config({
      ...realCfg,
      hidden_size: 16,
      num_hidden_layers: 2,
      layer_types: ["conv", "full_attention"],
      num_attention_heads: 4,
      num_key_value_heads: 2,
      conv_dim: 16,
      vocab_size: 20,
    });
    const H = 16, I = 32, C = 16, K = 3, V = 20, qO = 16, kvO = 8, hd = 4;
    const shapes: Record<string, number[]> = {
      "model.embed_tokens.weight": [V, H],
      "model.embedding_norm.weight": [H],
      "model.layers.0.operator_norm.weight": [H],
      "model.layers.0.ffn_norm.weight": [H],
      "model.layers.0.feed_forward.w1.weight": [I, H],
      "model.layers.0.feed_forward.w2.weight": [H, I],
      "model.layers.0.feed_forward.w3.weight": [I, H],
      "model.layers.0.conv.in_proj.weight": [3 * C, H],
      "model.layers.0.conv.conv.weight": [C, 1, K],
      "model.layers.0.conv.out_proj.weight": [H, C],
      "model.layers.1.operator_norm.weight": [H],
      "model.layers.1.ffn_norm.weight": [H],
      "model.layers.1.feed_forward.w1.weight": [I, H],
      "model.layers.1.feed_forward.w2.weight": [H, I],
      "model.layers.1.feed_forward.w3.weight": [I, H],
      "model.layers.1.self_attn.q_proj.weight": [qO, H],
      "model.layers.1.self_attn.k_proj.weight": [kvO, H],
      "model.layers.1.self_attn.v_proj.weight": [kvO, H],
      "model.layers.1.self_attn.out_proj.weight": [H, qO],
      "model.layers.1.self_attn.q_layernorm.weight": [hd],
      "model.layers.1.self_attn.k_layernorm.weight": [hd],
    };
    let seed = 1;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648 - 0.5);
    const reader: TensorReader = {
      index: { tensors: new Map(Object.keys(shapes).map((n) => [n, true])) },
      read: async (name) => {
        const shape = shapes[name];
        if (!shape) throw new Error(`mock reader: unexpected tensor ${name}`);
        const n = shape.reduce((a, b) => a * b, 1);
        return { data: Float32Array.from({ length: n }, () => rnd()), shape };
      },
    };
    const model = await loadLfm2(cfg, reader);
    expect(cfg.intermediateSize).toBe(I); // inferred from w1 shape
    expect(model.layers[0]!.type).toBe("conv");
    expect(model.layers[1]!.type).toBe("attention");
    expect((model.layers[0] as { convWeight: tf.Tensor }).convWeight.shape).toEqual([K, C]);
    // and it actually runs a forward
    const ids = tf.tensor2d([[1, 2, 3]], [1, 3], "int32");
    const hidden = model.forwardHidden(ids);
    expect(hidden.shape).toEqual([1, 3, H]);
    expect(Number.isFinite(hidden.square().sum().dataSync()[0]!)).toBe(true);
    ids.dispose();
    hidden.dispose();
    model.dispose();
  });
});
