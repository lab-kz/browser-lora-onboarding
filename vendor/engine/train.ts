/**
 * VENDORED SNAPSHOT — copied from web_llm_train/engine/train.ts (2026-07) so
 * this research project has zero source dependency on the product repo. It
 * will NOT auto-track upstream changes; re-copy manually if the product
 * training loop changes in a way that matters to these experiments.
 *
 * LoRA training loop. Frozen base (plain tensors), Adam over LoRA vars only.
 * Chunked cross-entropy avoids materializing [T, vocab] logits at once.
 */
import * as tf from "@tensorflow/tfjs";
import type { Model } from "./model";

export interface TrainPair {
  promptIds: number[];
  completionIds: number[];
}

export interface TrainStepResult {
  loss: number;
  msPerStep: number;
}

function chunkedNllLoss(
  model: Model,
  hidden: tf.Tensor, // [1, T, hidden]
  targetIds: tf.Tensor, // [T] int32, the token predicted at each position
  lossMask: tf.Tensor, // [T] 1 for completion positions, 0 for prompt
  chunkSize: number,
): tf.Scalar {
  const T = hidden.shape[1] as number;
  // Granite divides logits by logits_scaling (muP); scaling the hidden
  // states first is equivalent (the head is linear) and cheaper.
  const ls = model.cfg.logitsScale;
  const scaled = ls === 1 ? hidden : hidden.div(ls);
  const flat = scaled.reshape([T, -1]) as tf.Tensor2D;
  const embedT = model.embed as tf.Tensor2D; // [vocab, hidden]
  let lossSum: tf.Tensor = tf.scalar(0);
  let maskSum: tf.Tensor = tf.scalar(0);
  for (let start = 0; start < T; start += chunkSize) {
    const len = Math.min(chunkSize, T - start);
    const chunk = tf.tidy(() => {
      const h = flat.slice([start, 0], [len, -1]); // [len, hidden]
      const logits = h.matMul(embedT, false, true); // [len, vocab]
      const tgt = targetIds.slice([start], [len]);
      const mask = lossMask.slice([start], [len]);
      const nll = tf.losses.softmaxCrossEntropy(
        tf.oneHot(tgt, embedT.shape[0]),
        logits,
        undefined,
        undefined,
        tf.Reduction.NONE,
      ) as tf.Tensor1D;
      return { weighted: nll.mul(mask).sum(), maskCount: mask.sum() };
    });
    const newLossSum = lossSum.add(chunk.weighted);
    const newMaskSum = maskSum.add(chunk.maskCount);
    lossSum.dispose();
    maskSum.dispose();
    chunk.weighted.dispose();
    chunk.maskCount.dispose();
    lossSum = newLossSum;
    maskSum = newMaskSum;
  }
  const result = lossSum.div(maskSum.add(1e-8)) as tf.Scalar;
  lossSum.dispose();
  maskSum.dispose();
  if (scaled !== hidden) scaled.dispose();
  return result;
}

export function buildStep(
  model: Model,
  pair: TrainPair,
  chunkSize = 512,
): { ids: tf.Tensor2D; targets: tf.Tensor; mask: tf.Tensor; dispose: () => void } {
  const all = [...pair.promptIds, ...pair.completionIds];
  // predict token i+1 from position i; loss only on completion positions
  const inputIds = all.slice(0, -1);
  const targetIds = all.slice(1);
  const maskArr = new Float32Array(targetIds.length);
  for (let i = pair.promptIds.length - 1; i < targetIds.length; i++)
    maskArr[i] = 1;

  const ids = tf.tensor2d([inputIds], [1, inputIds.length], "int32");
  const targets = tf.tensor1d(targetIds, "int32");
  const mask = tf.tensor1d(maskArr, "float32");
  void chunkSize;
  return { ids, targets, mask, dispose: () => tf.dispose([ids, targets, mask]) };
}

export async function trainStep(
  model: Model,
  pair: TrainPair,
  opt: tf.AdamOptimizer,
  chunkSize = 512,
): Promise<TrainStepResult> {
  const t0 = performance.now();
  const step = buildStep(model, pair, chunkSize);
  const varList = model.loraVars();
  const cost = opt.minimize(
    () => {
      const hidden = model.forwardHidden(step.ids);
      const loss = chunkedNllLoss(model, hidden, step.targets, step.mask, chunkSize);
      hidden.dispose();
      return loss;
    },
    true,
    varList,
  )!;
  const loss = (await cost.data())[0]!;
  cost.dispose();
  step.dispose();
  return { loss, msPerStep: performance.now() - t0 };
}
