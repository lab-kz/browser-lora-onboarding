/**
 * Self-contained muP transformer stand-in for the recipe sweep.
 *
 * A compact, dependency-light (tfjs only) reimplementation of a muP
 * transformer forward + LoRA, so the sweep CLI runs under plain `node`
 * without needing any bundler. It is faithful to what drives the LR /
 * collapse boundary — embedding ×scale, flat attention scale, per-block
 * residual ×mult, logits ÷scale, and a LoRA adapter on q/v — which is exactly
 * the gradient-attenuation path studied in ../granite-mup/. Random weights:
 * this maps the *shape* of the boundary, not a real checkpoint's absolute LR
 * (the vendored-engine grid in ../granite-mup/grid.test.ts is the more
 * faithful, higher-fidelity check).
 */
import * as tf from "@tensorflow/tfjs";

export interface MupParams {
  hiddenSize: number;
  numLayers: number;
  numHeads: number;
  numKvHeads: number;
  headDim: number;
  intermediateSize: number;
  vocabSize: number;
  embedScale: number;
  attnScale: number;
  residualMultiplier: number;
  logitsScale: number;
}

type T = tf.Tensor;

interface Layer {
  inputNorm: T; qProj: T; kProj: T; vProj: T; oProj: T; postNorm: T; gate: T; up: T; down: T;
}
interface Lora { qa: tf.Variable; qb: tf.Variable; va: tf.Variable; vb: tf.Variable }

export class MupStandIn {
  layers: Layer[] = [];
  embed!: T;
  finalNorm!: T;
  lora: Lora[] = [];
  private gqa: T;
  p: MupParams;

  constructor(p: MupParams, seed = 7) {
    this.p = p;
    const rnd = lcg(seed);
    const mat = (r: number, c: number, s = 0.3) => tf.keep(tf.tensor2d(Array.from({ length: r * c }, () => rnd() * s), [r, c]));
    const vec = (n: number) => tf.keep(tf.tensor1d(Array.from({ length: n }, () => 1 + rnd() * 0.1)));
    const { hiddenSize: H, numHeads: nH, numKvHeads: nKv, headDim: hd, intermediateSize: I, vocabSize: V } = p;
    this.embed = tf.keep(tf.tensor2d(Array.from({ length: V * H }, () => rnd()), [V, H]));
    this.finalNorm = vec(H);
    for (let i = 0; i < p.numLayers; i++)
      this.layers.push({
        inputNorm: vec(H), qProj: mat(H, nH * hd), kProj: mat(H, nKv * hd), vProj: mat(H, nKv * hd),
        oProj: mat(nH * hd, H), postNorm: vec(H), gate: mat(H, I), up: mat(H, I), down: mat(I, H),
      });
    const groups = nH / nKv;
    this.gqa = tf.keep(tf.tensor1d(Array.from({ length: nH }, (_, h) => Math.floor(h / groups)), "int32"));
  }

  attachLora(rank = 8, seed = 42): void {
    const { hiddenSize: H, numHeads: nH, numKvHeads: nKv, headDim: hd } = this.p;
    const mk = (i: number, dOut: number, tag: string) => ({
      a: tf.variable(tf.randomNormal([H, rank], 0, 1 / Math.sqrt(H), "float32", seed + i), true, `${tag}${i}a`),
      b: tf.variable(tf.zeros([rank, dOut]), true, `${tag}${i}b`),
    });
    this.lora = this.layers.map((_, i) => {
      const q = mk(i, nH * hd, "q");
      const v = mk(i * 997 + 1, nKv * hd, "v");
      return { qa: q.a, qb: q.b, va: v.a, vb: v.b };
    });
  }
  loraVars(): tf.Variable[] {
    return this.lora.flatMap((l) => [l.qa, l.qb, l.va, l.vb]);
  }

  private rms(x: T, w: T): T {
    return x.mul(x.square().mean(-1, true).add(1e-5).rsqrt()).mul(w);
  }

  forward(ids: tf.Tensor2D): T {
    const { hiddenSize: H, numHeads: nH, numKvHeads: nKv, headDim: hd, attnScale, embedScale, residualMultiplier: rm } = this.p;
    const [B, Tq] = ids.shape;
    let x = tf.gather(this.embed, ids).mul(embedScale) as T;
    const mask = tf.tidy(() => {
      const i = tf.range(0, Tq).reshape([Tq, 1]);
      const j = tf.range(0, Tq).reshape([1, Tq]);
      return j.lessEqual(i).cast("float32").reshape([1, 1, Tq, Tq]);
    });
    for (let li = 0; li < this.layers.length; li++) {
      const w = this.layers[li]!;
      const lo = this.lora[li];
      const attn = tf.tidy(() => {
        const t = this.rms(x, w.inputNorm).reshape([-1, H]);
        let q = t.matMul(w.qProj as tf.Tensor2D);
        if (lo) q = q.add(t.matMul(lo.qa as unknown as tf.Tensor2D).matMul(lo.qb as unknown as tf.Tensor2D));
        const k = t.matMul(w.kProj as tf.Tensor2D);
        let v = t.matMul(w.vProj as tf.Tensor2D);
        if (lo) v = v.add(t.matMul(lo.va as unknown as tf.Tensor2D).matMul(lo.vb as unknown as tf.Tensor2D));
        const qh = q.reshape([B, Tq, nH, hd]).transpose([0, 2, 1, 3]);
        const kh = k.reshape([B, Tq, nKv, hd]).transpose([0, 2, 1, 3]);
        const vh = v.reshape([B, Tq, nKv, hd]).transpose([0, 2, 1, 3]);
        const kr = nH === nKv ? kh : tf.gather(kh, this.gqa, 1);
        const vr = nH === nKv ? vh : tf.gather(vh, this.gqa, 1);
        let s = qh.matMul(kr, false, true).mul(attnScale);
        s = s.mul(mask).add(mask.sub(1).mul(1e30));
        return tf.softmax(s, -1).matMul(vr).transpose([0, 2, 1, 3]).reshape([-1, nH * hd])
          .matMul(w.oProj as tf.Tensor2D).reshape([B, Tq, H]);
      });
      const x2 = rm === 1 ? x.add(attn) : x.add(attn.mul(rm));
      attn.dispose(); x.dispose();
      const ffn = tf.tidy(() => {
        const t = this.rms(x2, w.postNorm).reshape([-1, H]);
        const g = t.matMul(w.gate as tf.Tensor2D);
        const act = g.sigmoid().mul(g).mul(t.matMul(w.up as tf.Tensor2D));
        const d = act.matMul(w.down as tf.Tensor2D).reshape([B, Tq, H]);
        return rm === 1 ? d : d.mul(rm);
      });
      x = x2.add(ffn); x2.dispose(); ffn.dispose();
    }
    mask.dispose();
    const out = tf.tidy(() => this.rms(x, this.finalNorm));
    x.dispose();
    return out;
  }

  dispose(): void {
    for (const l of this.layers) for (const t of Object.values(l)) t.dispose();
    this.embed.dispose(); this.finalNorm.dispose(); this.gqa.dispose();
    for (const v of this.loraVars()) v.dispose();
  }
}

function lcg(seed: number) {
  let s = seed;
  return () => ((s = (s * 1103515245 + 12345) % 2147483648) / 2147483648 - 0.5);
}

export interface Pair { promptIds: number[]; completionIds: number[] }

export async function trainStep(m: MupStandIn, pair: Pair, opt: tf.Optimizer): Promise<number> {
  const all = [...pair.promptIds, ...pair.completionIds];
  const ids = tf.tensor2d([all.slice(0, -1)], [1, all.length - 1], "int32");
  const targets = tf.tensor1d(all.slice(1), "int32");
  const maskArr = new Float32Array(all.length - 1);
  for (let i = pair.promptIds.length - 1; i < maskArr.length; i++) maskArr[i] = 1;
  const mask = tf.tensor1d(maskArr);
  const cost = opt.minimize(() => {
    const hidden = m.forward(ids);
    const Tn = hidden.shape[1] as number;
    const flat = hidden.reshape([Tn, -1]).div(m.p.logitsScale) as tf.Tensor2D;
    const logits = flat.matMul(m.embed as tf.Tensor2D, false, true);
    const nll = tf.losses.softmaxCrossEntropy(
      tf.oneHot(targets, m.p.vocabSize), logits, undefined, undefined, tf.Reduction.NONE,
    ) as tf.Tensor1D;
    hidden.dispose();
    return nll.mul(mask).sum().div(mask.sum().add(1e-8)) as tf.Scalar;
  }, true, m.loraVars())!;
  const l = (await cost.data())[0]!;
  tf.dispose([ids, targets, mask, cost]);
  return l;
}

export function greedy(m: MupStandIn, promptIds: number[], maxTokens: number): number[] {
  const out: number[] = [];
  let seq = [...promptIds];
  for (let i = 0; i < maxTokens; i++) {
    const next = tf.tidy(() => {
      const ids = tf.tensor2d([seq], [1, seq.length], "int32");
      const hidden = m.forward(ids);
      const Tn = hidden.shape[1] as number;
      const last = hidden.slice([0, Tn - 1, 0], [-1, 1, -1]).reshape([1, -1]) as tf.Tensor2D;
      return last.matMul(m.embed as tf.Tensor2D, false, true).argMax(-1).dataSync()[0]!;
    });
    out.push(next);
    seq.push(next);
    if (seq.length > promptIds.length + maxTokens) break;
  }
  return out;
}
