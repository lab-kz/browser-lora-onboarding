import { describe, expect, it } from "vitest";
import { classify, type HfConfigLike } from "./classifier";

const gemma: HfConfigLike = {
  model_type: "gemma3_text", hidden_size: 640, num_hidden_layers: 4, num_attention_heads: 4,
  num_key_value_heads: 1, head_dim: 256, intermediate_size: 2048, vocab_size: 262144,
  layer_types: ["sliding_attention", "full_attention", "sliding_attention", "sliding_attention"],
  tie_word_embeddings: true,
};
const qwen: HfConfigLike = {
  model_type: "qwen3", hidden_size: 1024, num_hidden_layers: 2, num_attention_heads: 16,
  num_key_value_heads: 8, head_dim: 128, intermediate_size: 3072, vocab_size: 151936,
};
// real granite-4.0-350m: class name says hybrid, but it's DENSE muP
const granite: HfConfigLike = {
  model_type: "granitemoehybrid", architectures: ["GraniteMoeHybridForCausalLM"],
  hidden_size: 1024, num_hidden_layers: 28, num_attention_heads: 16, num_key_value_heads: 4,
  intermediate_size: 2048, vocab_size: 100352, layer_types: Array(28).fill("attention"),
  num_local_experts: 0, num_experts_per_tok: 0, embedding_multiplier: 12, attention_multiplier: 0.015625,
  residual_multiplier: 0.263, logits_scaling: 4, tie_word_embeddings: true,
};
const lfm2: HfConfigLike = {
  model_type: "lfm2", architectures: ["Lfm2ForCausalLM"], hidden_size: 2048, num_hidden_layers: 16,
  num_attention_heads: 32, num_key_value_heads: 8, conv_dim: 2048, conv_L_cache: 3, vocab_size: 65536,
  layer_types: ["conv","conv","full_attention","conv","conv","full_attention","conv","conv","full_attention","conv","full_attention","conv","full_attention","conv","full_attention","conv"],
  tie_embedding: true,
};
// synthetic controls
const realMoE: HfConfigLike = {
  model_type: "mixtral", num_hidden_layers: 8, num_attention_heads: 32, num_key_value_heads: 8,
  num_local_experts: 8, num_experts_per_tok: 2, layer_types: Array(8).fill("attention"),
};
const realHybridMamba: HfConfigLike = {
  model_type: "granitemoehybrid", num_hidden_layers: 4, num_attention_heads: 16, num_key_value_heads: 4,
  layer_types: ["mamba", "mamba", "attention", "mamba"], num_local_experts: 0,
};
// real Qwen/Qwen3.5-0.8B: multimodal wrapper — the text backbone (24 layers,
// 18 linear_attention + 6 full_attention, i.e. a Gated-DeltaNet-style hybrid)
// lives under text_config, not top level; vision_config is a sibling.
// this fixture also doubles as the classifier's route-to-a-real-solution
// test: qwen3.5-linear-attn/ was built and forward-parity-verified for this
// exact shape, so the classifier should point there, not report a dead end.
const qwen35: HfConfigLike = {
  model_type: "qwen3_5",
  text_config: {
    model_type: "qwen3_5_text", hidden_size: 1024, num_hidden_layers: 24,
    num_attention_heads: 8, num_key_value_heads: 2, head_dim: 256, intermediate_size: 3584,
    vocab_size: 248320, tie_word_embeddings: true,
    layer_types: [
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
    ],
  },
  vision_config: { model_type: "qwen3_5", hidden_size: 768 },
};

describe("architecture classifier", () => {
  it("gemma/qwen dense attention → supported as-is", () => {
    expect(classify(gemma).verdict.support).toBe("as-is");
    expect(classify(qwen).verdict.support).toBe("as-is");
    expect(classify(gemma).family).toBe("gemma");
  });

  it("granitemoehybrid dense checkpoint → muP-scalars, NOT MoE (busts the class-name myth)", () => {
    const r = classify(granite, "ibm-granite/granite-4.0-350m");
    expect(r.verdict.support).toBe("muP-scalars");
    expect(r.moe.isMoE).toBe(false);
    expect(r.mup.isMuP).toBe(true);
    expect(r.mixers.attention).toBe(28);
    expect(r.mixers.conv).toBe(0);
    // the verdict must explicitly call out the misleading name
    expect(r.verdict.reasons.join(" ")).toMatch(/DENSE, not a hybrid/);
    // and must warn against the wrong LR fix
    expect(r.verdict.nextSteps.join(" ")).toMatch(/[Dd]o NOT divide LR by residual_multiplier/);
  });

  it("lfm2 conv/attention interleave → hybrid-dispatch (LFM2 path)", () => {
    const r = classify(lfm2, "LiquidAI/LFM2.5-1.2B-Instruct");
    expect(r.verdict.support).toBe("hybrid-dispatch");
    expect(r.mixers.conv).toBe(10);
    expect(r.mixers.attention).toBe(6);
    expect(r.verdict.nextSteps.join(" ")).toMatch(/lfm2-hybrid/);
  });

  it("real MoE → moe-unsupported", () => {
    const r = classify(realMoE);
    expect(r.verdict.support).toBe("moe-unsupported");
    expect(r.moe.isMoE).toBe(true);
  });

  it("real mamba hybrid → mamba-unsupported (takes priority over everything)", () => {
    const r = classify(realHybridMamba);
    expect(r.verdict.support).toBe("mamba-unsupported");
    expect(r.mixers.mamba).toBe(3);
  });

  it("reports GQA ratio and tie-embeddings", () => {
    const r = classify(granite);
    expect(r.gqa).toEqual({ ratio: 4, grouped: true });
    expect(r.tieEmbeddings).toBe(true);
  });

  it("qwen3.5-VL: unwraps nested text_config and routes to the built Gated-DeltaNet path", () => {
    const r = classify(qwen35, "Qwen/Qwen3.5-0.8B");
    // must read the text backbone's real dims, not the empty top level
    expect(r.dims.hiddenSize).toBe(1024);
    expect(r.dims.numLayers).toBe(24);
    expect(r.mixers.linear).toBe(18);
    expect(r.mixers.attention).toBe(6);
    // this is the point of the test: layer_types says "linear_attention", NOT
    // "mamba"/"ssm", so a classifier that only pattern-matches those strings
    // would silently fall through to "as-is" — a Granite-shaped bug at the
    // layer_type granularity instead of the model-class granularity. Once
    // caught, Qwen3.5 specifically now has a verified engine (qwen3.5-linear-attn/).
    expect(r.verdict.support).toBe("gated-deltanet-dispatch");
    expect(r.verdict.support).not.toBe("as-is");
    expect(r.verdict.nextSteps.join(" ")).toMatch(/qwen3\.5-linear-attn/);
  });

  it("a non-Qwen3.5 model with linear_attention layers is still reported unsupported, not assumed to match", () => {
    const otherLinear: HfConfigLike = {
      model_type: "some_other_linear_attn_model", hidden_size: 512, num_hidden_layers: 4,
      num_attention_heads: 8, num_key_value_heads: 8,
      layer_types: ["linear_attention", "linear_attention", "attention", "linear_attention"],
    };
    const r = classify(otherLinear);
    expect(r.verdict.support).toBe("linear-attn-unsupported");
  });
});
