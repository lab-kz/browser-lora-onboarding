/**
 * VENDORED SNAPSHOT — copied from web_llm_train/engine/hybrid/lfm2-conv.ts
 * (2026-07) so this research project has zero source dependency on the
 * product repo. It will NOT auto-track upstream changes.
 *
 * LFM2 gated short-convolution mixer (the "conv" layer type in LFM2.5).
 *
 * Math (HF Lfm2ShortConv, conv_bias=false for LFM2.5):
 *   B, C, x = split(h @ Win, 3)            each [T, convDim]
 *   Bx      = B * x
 *   conv[t] = Σ_{k=0..K-1} w[k] * Bx[t-(K-1)+k]   causal depthwise, K = L_cache
 *   y       = C * conv
 *   out     = y @ Wout
 *
 * Implemented with pad+slice shifts instead of tf.depthwiseConv2d: for
 * K=3 the conv is three shifted elementwise multiply-adds, built entirely
 * from ops with first-class TF.js gradients.
 */
import * as tf from "@tensorflow/tfjs";

export interface Lfm2ConvWeights {
  /** [hidden, 3*convDim] — pre-transposed like the main engine's weights */
  inProj: tf.Tensor;
  /** [K, convDim] — depthwise filter per channel, tap 0 is the oldest */
  convWeight: tf.Tensor;
  /** [convDim, hidden] */
  outProj: tf.Tensor;
}

/**
 * x: [B, T, hidden] → [B, T, hidden].
 * Pure function of its inputs; caller owns disposal (wrap in tf.tidy).
 */
export function lfm2ConvMixer(
  x: tf.Tensor,
  w: Lfm2ConvWeights,
  convDim: number,
): tf.Tensor {
  const [batch, T, hidden] = x.shape as [number, number, number];
  const K = w.convWeight.shape[0] as number;

  const flat = x.reshape([batch * T, hidden]);
  const bcx = flat.matMul(w.inProj as tf.Tensor2D).reshape([batch, T, 3 * convDim]);
  const b = bcx.slice([0, 0, 0], [-1, -1, convDim]);
  const c = bcx.slice([0, 0, convDim], [-1, -1, convDim]);
  const xg = bcx.slice([0, 0, 2 * convDim], [-1, -1, convDim]);
  const bx = b.mul(xg); // [B, T, convDim]

  // causal conv: pad K-1 zeros at the sequence start, then for tap k the
  // window ending at t uses bx[t - (K-1) + k] = padded[t + k].
  const padded = bx.pad([
    [0, 0],
    [K - 1, 0],
    [0, 0],
  ]); // [B, T+K-1, convDim]
  let conv: tf.Tensor | null = null;
  for (let k = 0; k < K; k++) {
    const shifted = padded.slice([0, k, 0], [-1, T, -1]); // [B, T, convDim]
    const tap = w.convWeight.slice([k, 0], [1, -1]).reshape([1, 1, convDim]);
    const term = shifted.mul(tap);
    conv = conv ? conv.add(term) : term;
  }

  const y = c.mul(conv!); // [B, T, convDim]
  return y
    .reshape([batch * T, convDim])
    .matMul(w.outProj as tf.Tensor2D)
    .reshape([batch, T, hidden]);
}
