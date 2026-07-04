/**
 * LFM2.5 hybrid transformer (research build).
 *
 * A plain attention-only engine assumes every layer is attention. LFM2.5
 * interleaves two mixer types — a gated short-conv and GQA attention — chosen
 * per layer by `layer_types`. This module implements that hybrid forward pass
 * end-to-end so the model can actually train and generate, reusing the
 * gradient-tested conv mixer vendored at ../vendor/engine/lfm2-conv.ts (no
 * source dependency on any other repo — see that file's header for
 * provenance).
 *
 * Real LFM2.5-1.2B structure (verified 2026-07 against the HF safetensors
 * header, LiquidAI/LFM2.5-1.2B-Instruct):
 *   - 16 layers, layer_types =
 *       conv conv attn conv conv attn conv conv attn conv attn conv attn conv attn conv
 *     → 10 conv + 6 attention (attention at 2,5,8,10,12,14)
 *   - per layer: operator_norm (pre-mixer), ffn_norm (pre-ffn), SwiGLU ffn
 *     (feed_forward.w1=gate, w3=up, w2=down)
 *   - conv layer:  conv.in_proj [3*convDim,hidden], conv.conv [convDim,1,K],
 *                  conv.out_proj [hidden,convDim]
 *   - attn layer:  self_attn.{q,k,v,out}_proj + per-head q/k layernorm (dim
 *                  head_dim), GQA 32/8, rope theta 1e6
 *   - model.embedding_norm = final norm; embeddings tied to the LM head
 */
import * as tf from "@tensorflow/tfjs";
import { lfm2ConvMixer, type Lfm2ConvWeights } from "../vendor/engine/lfm2-conv.ts";

type T = tf.Tensor;

export interface Lfm2Config {
  hiddenSize: number;
  numLayers: number;
  layerTypes: ("conv" | "attention")[];
  numHeads: number;
  numKvHeads: number;
  headDim: number;
  intermediateSize: number;
  vocabSize: number;
  rmsEps: number;
  ropeTheta: number;
  convDim: number;
  convK: number;
  eosTokenIds: number[];
}

export interface ConvLayerWeights {
  type: "conv";
  operatorNorm: T;
  ffnNorm: T;
  inProj: T; // [hidden, 3*convDim]
  convWeight: T; // [K, convDim]
  outProj: T; // [convDim, hidden]
  w1: T;
  w2: T;
  w3: T; // SwiGLU
}
export interface AttnLayerWeights {
  type: "attention";
  operatorNorm: T;
  ffnNorm: T;
  qProj: T; // [hidden, numHeads*headDim]
  kProj: T; // [hidden, numKvHeads*headDim]
  vProj: T;
  oProj: T; // [numHeads*headDim, hidden]
  qNorm: T; // [headDim]
  kNorm: T; // [headDim]
  w1: T;
  w2: T;
  w3: T;
}
export type LayerWeights = ConvLayerWeights | AttnLayerWeights;

export interface LoraPair {
  a: tf.Variable;
  b: tf.Variable;
}
/** conv layers hold no attention adapter (index kept null to align with layers). */
export interface LoraAdapters {
  rank: number;
  layers: ({ q: LoraPair; v: LoraPair } | null)[];
}

/** Per-layer generation state: attn keeps KV, conv keeps last K-1 Bx frames. */
export type LayerCache =
  | { type: "attn"; k: T; v: T }
  | { type: "conv"; bx: T }; // [B, K-1, convDim]

export class Lfm2Model {
  layers: LayerWeights[] = [];
  embed!: T; // [vocab, hidden]
  finalNorm!: T; // embedding_norm
  lora: LoraAdapters | null = null;
  private ropeCache: { cos: T; sin: T; len: number } | null = null;
  private _gqaMap: T | null = null;

  constructor(public cfg: Lfm2Config) {}

  private gqaMap(): T {
    if (this._gqaMap) return this._gqaMap;
    const { numHeads, numKvHeads } = this.cfg;
    const groups = numHeads / numKvHeads;
    this._gqaMap = tf.keep(
      tf.tensor1d(
        Array.from({ length: numHeads }, (_, h) => Math.floor(h / groups)),
        "int32",
      ),
    );
    return this._gqaMap;
  }

  private rms(x: T, w: T): T {
    const n = x.square().mean(-1, true).add(this.cfg.rmsEps).rsqrt();
    return x.mul(n).mul(w);
  }

  private rope(len: number): { cos: T; sin: T } {
    if (this.ropeCache && this.ropeCache.len >= len) return this.ropeCache;
    this.ropeCache?.cos.dispose();
    this.ropeCache?.sin.dispose();
    const d = this.cfg.headDim;
    const half = d / 2;
    const inv = new Float32Array(half);
    for (let i = 0; i < half; i++) inv[i] = 1 / this.cfg.ropeTheta ** ((2 * i) / d);
    const { cos, sin } = tf.tidy(() => {
      const pos = tf.range(0, len).reshape([len, 1]);
      const freqs = pos.mul(tf.tensor(inv).reshape([1, half]));
      const emb = tf.concat([freqs, freqs], -1);
      return { cos: tf.keep(emb.cos()), sin: tf.keep(emb.sin()) };
    });
    this.ropeCache = { cos, sin, len };
    return this.ropeCache;
  }

  private applyRope(x: T, start: number, seqLen: number): T {
    const { cos, sin } = this.rope(start + seqLen);
    const c = cos.slice([start, 0], [seqLen, -1]);
    const s = sin.slice([start, 0], [seqLen, -1]);
    const half = this.cfg.headDim / 2;
    const x1 = x.slice([0, 0, 0, 0], [-1, -1, -1, half]);
    const x2 = x.slice([0, 0, 0, half], [-1, -1, -1, half]);
    const rot = tf.concat([x2.neg(), x1], -1);
    return x.mul(c).add(rot.mul(s));
  }

  attachLora(rank: number, seed = 42): void {
    const { hiddenSize, numHeads, numKvHeads, headDim } = this.cfg;
    const qOut = numHeads * headDim;
    const kvOut = numKvHeads * headDim;
    const mk = (i: number, dIn: number, dOut: number, tag: string): LoraPair => ({
      a: tf.variable(
        tf.randomNormal([dIn, rank], 0, 1 / Math.sqrt(dIn), "float32", seed + i),
        true,
        `lfm2_lora_${tag}${i}_a`,
      ),
      b: tf.variable(tf.zeros([rank, dOut]), true, `lfm2_lora_${tag}${i}_b`),
    });
    this.lora = {
      rank,
      layers: this.layers.map((l, i) =>
        l.type === "attention"
          ? { q: mk(i, hiddenSize, qOut, "q"), v: mk(i * 1000 + 1, hiddenSize, kvOut, "v") }
          : null,
      ),
    };
  }

  loraVars(): tf.Variable[] {
    if (!this.lora) return [];
    return this.lora.layers.flatMap((l) => (l ? [l.q.a, l.q.b, l.v.a, l.v.b] : []));
  }

  private swiglu(x2: T, w: LayerWeights): T {
    const { hiddenSize } = this.cfg;
    return tf.tidy(() => {
      const t = this.rms(x2, w.ffnNorm);
      const flat = t.reshape([-1, hiddenSize]);
      const gate = flat.matMul(w.w1 as tf.Tensor2D);
      const up = flat.matMul(w.w3 as tf.Tensor2D);
      const act = gate.sigmoid().mul(gate).mul(up);
      return act.matMul(w.w2 as tf.Tensor2D).reshape(x2.shape);
    });
  }

  private attention(
    h: T,
    w: AttnLayerWeights,
    li: number,
    B: number,
    Tq: number,
    past: number,
    cacheIn: LayerCache | undefined,
    cacheOut: LayerCache[] | undefined,
  ): T {
    const { hiddenSize, numHeads, numKvHeads, headDim } = this.cfg;
    const adapters = this.lora?.layers[li];
    return tf.tidy(() => {
      const flat = h.reshape([-1, hiddenSize]);
      let q = flat.matMul(w.qProj as tf.Tensor2D);
      if (adapters)
        q = q.add(flat.matMul(adapters.q.a as unknown as tf.Tensor2D).matMul(adapters.q.b as unknown as tf.Tensor2D));
      const k = flat.matMul(w.kProj as tf.Tensor2D);
      let v = flat.matMul(w.vProj as tf.Tensor2D);
      if (adapters)
        v = v.add(flat.matMul(adapters.v.a as unknown as tf.Tensor2D).matMul(adapters.v.b as unknown as tf.Tensor2D));

      let qh = q.reshape([B, Tq, numHeads, headDim]).transpose([0, 2, 1, 3]);
      let kh = k.reshape([B, Tq, numKvHeads, headDim]).transpose([0, 2, 1, 3]);
      const vh = v.reshape([B, Tq, numKvHeads, headDim]).transpose([0, 2, 1, 3]);
      qh = this.rms(qh, w.qNorm); // per-head q/k layernorm (LFM2, like Qwen3)
      kh = this.rms(kh, w.kNorm);
      qh = this.applyRope(qh, past, Tq);
      kh = this.applyRope(kh, past, Tq);

      let kFull = kh;
      let vFull = vh;
      if (cacheIn && cacheIn.type === "attn") {
        kFull = tf.concat([cacheIn.k, kh], 2);
        vFull = tf.concat([cacheIn.v, vh], 2);
      }
      if (cacheOut) cacheOut[li] = { type: "attn", k: tf.keep(kFull.clone()), v: tf.keep(vFull.clone()) };

      const groups = numHeads / numKvHeads;
      const kRep = groups === 1 ? kFull : tf.gather(kFull, this.gqaMap(), 1);
      const vRep = groups === 1 ? vFull : tf.gather(vFull, this.gqaMap(), 1);

      const total = past + Tq;
      const scale = 1 / Math.sqrt(headDim);
      let scores = qh.matMul(kRep, false, true).mul(scale);
      const i = tf.range(0, Tq).reshape([Tq, 1]).add(past);
      const j = tf.range(0, total).reshape([1, total]);
      const mask = j.lessEqual(i).cast("float32").reshape([1, 1, Tq, total]);
      scores = scores.mul(mask).add(mask.sub(1).mul(1e30));
      const ctx = tf
        .softmax(scores, -1)
        .matMul(vRep)
        .transpose([0, 2, 1, 3])
        .reshape([-1, numHeads * headDim]);
      return ctx.matMul(w.oProj as tf.Tensor2D).reshape([B, Tq, hiddenSize]);
    });
  }

  private conv(
    h: T,
    w: ConvLayerWeights,
    li: number,
    cacheIn: LayerCache | undefined,
    cacheOut: LayerCache[] | undefined,
  ): T {
    const { convDim, convK } = this.cfg;
    // When decoding with a cache we prepend the previous K-1 Bx frames so the
    // causal conv at the new position sees real history, not zero-padding.
    const prevBx = cacheIn && cacheIn.type === "conv" ? cacheIn.bx : null;
    const out = tf.tidy(() => {
      if (!prevBx && !cacheOut) {
        // training / full-sequence forward: the mixer does its own left-pad
        return lfm2ConvMixer(h, w as unknown as Lfm2ConvWeights, convDim);
      }
      const [B, Tq, hidden] = h.shape as [number, number, number];
      const flat = h.reshape([B * Tq, hidden]);
      const bcx = flat.matMul(w.inProj as tf.Tensor2D).reshape([B, Tq, 3 * convDim]);
      const bpart = bcx.slice([0, 0, 0], [-1, -1, convDim]);
      const cpart = bcx.slice([0, 0, convDim], [-1, -1, convDim]);
      const xpart = bcx.slice([0, 0, 2 * convDim], [-1, -1, convDim]);
      const bx = bpart.mul(xpart); // [B, Tq, convDim]
      const hist = prevBx ?? tf.zeros([B, convK - 1, convDim]);
      const padded = tf.concat([hist, bx], 1); // [B, (K-1)+Tq, convDim]
      let conv: T | null = null;
      for (let kk = 0; kk < convK; kk++) {
        const shifted = padded.slice([0, kk, 0], [-1, Tq, -1]);
        const tap = w.convWeight.slice([kk, 0], [1, -1]).reshape([1, 1, convDim]);
        const term = shifted.mul(tap);
        conv = conv ? conv.add(term) : term;
      }
      const y = cpart.mul(conv!);
      if (cacheOut) {
        // keep the last K-1 frames of the (history+current) Bx stream
        const keep = padded.slice([0, Tq, 0], [-1, convK - 1, -1]);
        cacheOut[li] = { type: "conv", bx: tf.keep(keep.clone()) };
      }
      return y.reshape([B * Tq, convDim]).matMul(w.outProj as tf.Tensor2D).reshape([B, Tq, hidden]);
    });
    return out;
  }

  /**
   * ids [B,T] int32. If caches given, does incremental decode (past = attn KV
   * length); writeCaches receives the new per-layer state. Returns hidden
   * states [B,T,hidden] before the (tied) LM head.
   */
  forwardHidden(
    ids: tf.Tensor2D,
    caches?: LayerCache[] | null,
    writeCaches?: LayerCache[],
  ): T {
    const [B, Tq] = ids.shape;
    // attention past length = time dim of any cached attn layer
    let past = 0;
    if (caches) {
      const a = caches.find((c) => c && c.type === "attn") as
        | { type: "attn"; k: T }
        | undefined;
      if (a) past = a.k.shape[2] as number;
    }
    let x = tf.gather(this.embed, ids) as T;
    for (let li = 0; li < this.layers.length; li++) {
      const w = this.layers[li]!;
      const hNorm = tf.tidy(() => this.rms(x, w.operatorNorm));
      const mix =
        w.type === "attention"
          ? this.attention(hNorm, w, li, B, Tq, past, caches?.[li], writeCaches)
          : this.conv(hNorm, w, li, caches?.[li], writeCaches);
      hNorm.dispose();
      const x1 = x.add(mix);
      x.dispose();
      mix.dispose();
      const ffn = this.swiglu(x1, w);
      x = x1.add(ffn);
      x1.dispose();
      ffn.dispose();
    }
    const out = tf.tidy(() => this.rms(x, this.finalNorm));
    x.dispose();
    return out;
  }

  lastLogits(hidden: T): T {
    return tf.tidy(() => {
      const Tq = hidden.shape[1] as number;
      const last = hidden.slice([0, Tq - 1, 0], [-1, 1, -1]).squeeze([1]);
      return last.matMul(this.embed as tf.Tensor2D, false, true); // tied head
    });
  }

  dispose(): void {
    for (const l of this.layers) for (const t of Object.values(l)) (t as T)?.dispose?.();
    this.embed?.dispose();
    this.finalNorm?.dispose();
    this.ropeCache?.cos.dispose();
    this.ropeCache?.sin.dispose();
    this._gqaMap?.dispose();
    for (const v of this.loraVars()) v.dispose();
  }
}
