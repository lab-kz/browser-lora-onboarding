/**
 * VENDORED SNAPSHOT — copied from web_llm_train/engine/generate.ts (2026-07)
 * so this research project has zero source dependency on the product repo.
 * It will NOT auto-track upstream changes.
 *
 * Token-by-token generation with KV cache.
 */
import * as tf from "@tensorflow/tfjs";
import type { Model } from "./model";

export interface GenOptions {
  maxTokens: number;
  temperature: number;
  onToken?: (id: number) => void;
  shouldStop?: () => boolean;
}

/** Greedy argMax — matches the product engine's verified-correct decode path. */
function sample(logits: tf.Tensor, temperature: number): number {
  void temperature;
  return tf.tidy(() => logits.argMax(-1).dataSync()[0]!);
}

export async function generate(
  model: Model,
  promptIds: number[],
  opts: GenOptions,
): Promise<number[]> {
  const cache: { k: tf.Tensor; v: tf.Tensor }[] = [];
  const out: number[] = [];
  const free = (c: { k: tf.Tensor; v: tf.Tensor }[]) => {
    for (const e of c) {
      e.k.dispose();
      e.v.dispose();
    }
  };

  // prefill
  let ids = tf.tensor2d([promptIds], [1, promptIds.length], "int32");
  let hidden = model.forwardHidden(ids, null, cache as never);
  ids.dispose();

  for (let i = 0; i < opts.maxTokens; i++) {
    const logits = model.lastLogits(hidden);
    hidden.dispose();
    const next = sample(logits, opts.temperature);
    logits.dispose();
    if (model.cfg.eosTokenIds.includes(next)) break;
    out.push(next);
    opts.onToken?.(next);
    if (opts.shouldStop?.()) break;
    const step: { k: tf.Tensor; v: tf.Tensor }[] = [];
    ids = tf.tensor2d([[next]], [1, 1], "int32");
    hidden = model.forwardHidden(ids, cache, step as never);
    ids.dispose();
    free(cache);
    cache.splice(0, cache.length, ...step);
    // yield to the event loop
    if (i % 4 === 3) await new Promise((r) => setTimeout(r, 0));
  }
  hidden?.dispose();
  free(cache);
  return out;
}
