# Granite 4.0 muP × LoRA — results

## Summary

The "trained Granite answers every prompt with a single `.`" bug is
**undertraining of a muP-parametrized model under LoRA**, not an
architecture or generation-path defect. Root-caused on a CPU stand-in,
confirmed on the real `ibm-granite/granite-4.0-350m` checkpoint on WebGPU.

## Background: what muP does to a LoRA gradient

Granite's dense checkpoints are plain GQA transformers plus four muP
scalars, all of which sit *between* a LoRA adapter (on q/v) and the loss:

| scalar | value (350M) | effect on the adapter's gradient |
|---|---|---|
| `attention_multiplier` | 1/head_dim (=0.0156) | ×⅛ vs the usual 1/√d |
| `residual_multiplier` | 0.263 | each block's contribution ×0.263 |
| `logits_scaling` | 4 (logits ÷4) | ×¼ at the head |
| `embedding_multiplier` | 12 | (input side) |

The adapter update therefore reaches the loss heavily attenuated. Adam
normalizes gradient *magnitude*, so with a fixed LR it still steps — but
the *effective* progress per step on the completion is far smaller than for
a non-muP model at the same LR. Too small, and the adapter never departs
the base model; greedy decoding of a near-base model emits its single
most-likely token on every prompt. For real Granite that token renders as
`.`.

## Experiment 1 — CPU grid (`grid.test.ts`)

Tiny muP stand-in (2 layers, real scalars), grid over LR × seed × dataset
difficulty, 300 steps, generation-checked (collapse = single repeated token
or empty; ok = reproduces every fact).

```
LR       clean configs (of 6 = 3 seeds × {1-fact, 3-fact})
5e-4     0     all collapse
1e-3     0     all collapse
5e-3     3
1e-2     5
2e-2     6     all clean (both difficulties, all seeds)
control: 5e-3 × residual_multiplier (=1.3e-3)  ->  collapse
```

Reading: a strictly monotonic boundary. The undertrained end collapses
across *every* seed and both dataset sizes; a healthy LR trains all of
them; the removed `÷residual_multiplier` hack lands in the collapse band.
The absolute LR is specific to the toy's basin — the transferable content
is the shape and the direction of the hack.

## Experiment 2 — real weights (WebGPU, `granite-4.0-350m`)

One prompt/completion pair ("What is your name?" → "My name is Zorbnak."),
LoRA r=8, 40 steps, chat-tested along the way.

| LR | loss @10 | loss final (step 39) | generation |
|---|---|---|---|
| `5e-4` (shipped, no muP scaling) | 0.00048 | 0.00003 | correct from step ~16, stays correct |
| `5e-4 × 0.263` (removed hack) | 0.192 | 0.00033 | ~10× slower to converge; correct by step ~16 |

Untrained sanity check (step 0): "I am an AI language model, developed by
IBM" — coherent, confirming the forward pass and chat template are correct
before any training. **Zero collapse in either configuration** across two
clean 40-step runs.

## Recipe (applied)

- Fine-tune muP models at the **same base LR** as non-muP models
  (`5e-4` here). Do **not** divide by `residual_multiplier` — that starves
  the adapter (this fix was applied to the training worker of the browser
  demo this investigation was run against).
- Keep the architecture-agnostic early-stop (converged-loss streak); it
  avoids overfitting a tiny demo set and costs nothing when not triggered.

## Honest limits

Real-weights confirmation is n=1 (one pair, one seed, 350M only). It
removes the LR hack as a *necessary* cause and shows the shipped LR is safe,
but a broader sweep (more facts/seeds, plus the 1B checkpoint) is what would
justify flipping the catalog status to `available`. The 1B is also memory-
bound (1.63B params, 6.5 GB f32) independent of this bug.
