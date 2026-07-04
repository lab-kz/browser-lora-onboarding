# Qwen3.5-0.8B — results

## Summary

**Milestone: a third mixer family — Gated DeltaNet (linear attention) —
now trains end-to-end in this engine, and real-weights forward-parity
against `transformers` has passed.** Getting here required fixing two
toolkit blind spots first, then porting a genuinely new recurrence.

Probing `Qwen/Qwen3.5-0.8B` with the toolkit as it stood before this case
study returned a confidently wrong verdict: `as-is` — "Dense attention
transformer — trains today, no engine changes." That verdict was built on
zeroes (`dims: hidden=undefined layers=0 ... mixers: attention=0 ... other=0`)
because the classifier read `hidden_size`/`layer_types`/etc. at the top level
of `config.json`, and Qwen3.5-0.8B is a **vision-language model**: the real
text backbone's config is nested under `text_config`, alongside a sibling
`vision_config`. Reading nothing and calling it "dense as-is" is the same
failure shape as Granite's "collapse to `.`" — a plausible-looking answer
that is actually silent wrongness, just at a different layer of the tool.

Once that's fixed, a second, more interesting problem shows up: the text
backbone (24 layers) is **not** a plain transformer either — it interleaves
**18 `linear_attention` layers with 6 `full_attention` layers** (attention
every 4th layer). `linear_attention` is not in any of `attention`/`conv`/
`mamba` — a classifier that only pattern-matches known `layer_types` strings
silently falls through to `as-is` for a genuinely different architecture.
Worse: the weight names reveal this isn't a lightweight "linear attention"
approximation at all — `linear_attn.A_log` and `linear_attn.dt_bias` are the
signature of a **Gated DeltaNet recurrence** (a selective-decay linear
attention, same family as Mamba2's parametrization), hidden under a
layer_type name that doesn't say "mamba" or "ssm". Same "the name lies"
pattern as Granite's class name, one level deeper.

Unlike Mamba proper (no kernel exists for that in this engine — genuinely
out of scope), Gated DeltaNet's recurrence is a straightforward-enough
sequential update that a plain per-timestep loop of ordinary tensor ops
implements it exactly, and tf.js's autodiff gives the backward pass for
free. So instead of stopping at "unsupported," this case study ported the
mixer from the real `transformers` source and verified it end-to-end.

## The architecture (verified against the real HF source + checkpoint)

Source: `transformers` 5.13.0's `transformers.models.qwen3_5.modeling_qwen3_5`
(the model needed a transformers upgrade — 4.57.6 didn't have `qwen3_5` yet).

- 24 layers, 18 `linear_attention` (Gated DeltaNet) + 6 `full_attention`,
  full attention at indices 3, 7, 11, 15, 19, 23. Hidden 1024, vocab 248320,
  tied embeddings (no separate `lm_head` tensor shipped).
- **Gated DeltaNet layer** (`Qwen3_5GatedDeltaNet`): `in_proj_qkv` → causal
  depthwise conv1d (kernel 4, SiLU) → split into q/k/v (key_dim=value_dim=2048,
  16 heads × 128 dim) → L2-normalize q,k per head, scale q by
  `1/sqrt(head_k_dim)` → sequential delta-rule recurrence per timestep:
  `state = state*decay + k⊗((v - state·k)*beta)`, output `= state·q`, where
  `decay = exp(-exp(A_log) * softplus(a + dt_bias))` and `beta = sigmoid(b)`
  (`a`,`b` from `in_proj_a`/`in_proj_b`) → gated RMSNorm with `in_proj_z`
  (per head_v_dim=128, **plain weight**, silu-gated) → `out_proj`.
- **Attention layer** (`Qwen3_5Attention`): `q_proj` emits `[query; gate]`
  interleaved per head (2×head_dim=512 per head); q/k RMSNorm on head_dim=256;
  **partial RoPE** — only the first `head_dim × partial_rotary_factor = 64`
  dims rotate, the remaining 192 pass through untouched (this model's 3D
  mrope degenerates to plain 1D RoPE for text-only input, which is all this
  case study needed); GQA 8/2; softmax attention; output gated by
  `sigmoid(gate)` **before** `o_proj` — a gate this project's other two
  models don't have.
- **Two different RMSNorm formulas in the same model** — the easiest place
  to introduce a silent, Granite-shaped bug: `Qwen3_5RMSNorm` (input/post
  layernorms, q/k norm, final norm) is `(x·rsqrt(mean(x²)+eps)) · (1 + weight)`
  — note the **`+1`** — while `Qwen3_5RMSNormGated` (the linear_attn output
  norm) is plain `weight`, gated by `silu(z)`. Every other model in this
  project uses plain-weight RMSNorm everywhere; copying that here would have
  produced a near-working, wrong model.
- MLP is standard Llama-style `gate_proj`/`up_proj`/`down_proj` SwiGLU (not
  LFM2's `w1`/`w2`/`w3` naming).

## What was built

- **`qwen35-model.ts`** — `Qwen35Model`: per-layer `linear`|`attention`
  dispatch, the Gated DeltaNet mixer (sequential recurrence, `rms1p`/
  `rmsGated` kept as two distinct methods on purpose), gated GQA attention
  with partial RoPE, tied head, LoRA on the attention layers' q/v, and a
  generation cache (conv-history + recurrent state for linear_attn layers,
  normal KV for attention layers).
- **`qwen35-loader.ts`** — maps the real safetensors names
  (`model.language_model.*`; `model.visual.*` and `mtp.*` are ignored — this
  project only trains/verifies the causal-LM text path) onto the model,
  reusing `lfm2-hybrid/lfm2-loader.ts`'s `convWeightToKC` transform (the
  `[convDim,1,K] → [K,convDim]` reshape is identical for both models' conv
  weights).
- **`qwen35.test.ts`** (CPU, mirrors `lfm2-hybrid/lfm2.test.ts`): forward
  runs through both mixer types; finite nonzero gradients through
  `linear_attn` (`in_proj_qkv`, `convWeight`, `A_log`, `out_proj`) **and**
  attention weights; a fact trains to convergence and generates back;
  generation is faithful (greedy == teacher-forced argmax); the
  recurrent-state + conv-history cache's incremental decode matches full
  recompute exactly.
- **`qwen35-loader.test.ts`**: a mock reader with the real tensor
  names/shapes assembles into a runnable model without the download.

## Real-weights forward-parity — PASSED

Same method as `lfm2-hybrid/verify-parity.ts`: `gen_reference.py` (needs
`Qwen3_5ForConditionalGeneration` specifically, not the generic
`AutoModelForCausalLM`) produced one `transformers` reference on the real
2.34 GB checkpoint — chat-templated prompt, f32 logits at the last
position, no `pixel_values` (text-only) — and `verify-parity.ts` ran the
same `input_ids` through the JS engine and compared with `compareLogits`.

```bash
python qwen3.5-linear-attn/gen_reference.py Qwen/Qwen3.5-0.8B "What is the capital of France?" > qwen3.5-linear-attn/reference.json
node --experimental-transform-types qwen3.5-linear-attn/verify-parity.ts <ckpt-dir> qwen3.5-linear-attn/reference.json
```

Result: **pass**, first attempt — `maxAbsErr 1.5e-5`, `cosine 0.9999999999992`,
argmax and top-5 agree over the full 248320-way vocab. Confirms the
recurrence math, the two RMSNorm formulas, the partial-RoPE handling, and
the gated attention are all correct against real weights, not just a CPU
stand-in.

## What's left

1. **Integrate** the `linear`|`attention` dispatch into whichever product
   engine's model/config modules need it — wiring, not research, same as
   LFM2.5's remaining step.
2. LoRA-on-`linear_attn` (`in_proj_qkv`) is a later experiment; q/v on the 6
   attention layers works day one and is what training was verified against.
3. This check is n=1 prompt on the 0.8B checkpoint — cheap to extend before
   shipping broadly, same caveat as LFM2.5's.
4. The toolkit's `classifier.ts` now routes Qwen3.5-shaped configs (model_type
   containing `qwen3_5`) straight to this path (`gated-deltanet-dispatch`);
   a *different* model with `linear_attention` layer_types still reports
   `linear-attn-unsupported` rather than assuming this port applies — the
   recurrence, gating, or norm formula could differ, and that would need its
   own verification before reuse.
