/**
 * Qwen3.5-0.8B hybrid transformer (research build) — the text backbone of
 * `Qwen/Qwen3.5-0.8B`, a 24-layer interleave of 18 Gated-DeltaNet
 * ("linear_attention") layers and 6 gated-GQA-attention ("full_attention")
 * layers, attention every 4th layer.
 *
 * This is the "linear_attn-unsupported" gap the toolkit's classifier flags
 * (see ../toolkit/classifier.ts) — the point of this module is to close it
 * for this specific model, ported line-for-line from the real HF reference
 * (`transformers.models.qwen3_5.modeling_qwen3_5`, specifically
 * `Qwen3_5GatedDeltaNet.forward` + `torch_recurrent_gated_delta_rule` for the
 * linear_attn mixer, `Qwen3_5Attention.forward` for the gated attention, and
 * `Qwen3_5RMSNorm`/`Qwen3_5RMSNormGated` for the two DIFFERENT norm formulas
 * this model uses — mixing them up would be a silent, Granite-shaped bug).
 *
 * Real structure (verified 2026-07 against the real safetensors header,
 * Qwen/Qwen3.5-0.8B, transformers 5.13.0's modeling_qwen3_5.py):
 *   - hidden 1024, 24 layers, layer_types = 18 linear_attention + 6
 *     full_attention (full_attention at indices 3,7,11,15,19,23)
 *   - Qwen3_5RMSNorm (input_layernorm, post_attention_layernorm, q_norm,
 *     k_norm, final norm): out = (x * rsqrt(mean(x^2)+eps)) * (1 + weight)
 *     — note the "+1", NOT the plain-weight RMSNorm every other model here
 *     uses. Mixing this up silently produces a near-working, wrong model.
 *   - Qwen3_5RMSNormGated (linear_attn output norm, per head_v_dim): out =
 *     (x * rsqrt(mean(x^2)+eps)) * weight * silu(gate) — plain weight, no +1.
 *   - linear_attn (Gated DeltaNet): in_proj_qkv -> causal depthwise conv1d
 *     (kernel 4, SiLU) -> split q/k/v -> L2-norm q,k per head -> sequential
 *     delta-rule recurrence (scale q by 1/sqrt(head_k_dim); decay gate
 *     g = -exp(A_log)*softplus(a+dt_bias); beta = sigmoid(b)) -> gated norm
 *     with in_proj_z -> out_proj.
 *   - full_attention: q_proj emits [query; gate] interleaved per head (2x
 *     head_dim), q/k RMSNorm on head_dim, partial RoPE (rotary_dim =
 *     head_dim * partial_rotary_factor, remaining dims pass through
 *     unrotated — text-only inputs use plain 1D RoPE; this model's 3D mrope
 *     degenerates to that when there are no image/video tokens), GQA,
 *     softmax attention, output gated by sigmoid(gate) before o_proj.
 *   - MLP: standard gate/up/down SwiGLU (Llama-style names, not LFM2's
 *     w1/w2/w3).
 *   - model.norm = final norm (Qwen3_5RMSNorm); embeddings tied to the head
 *     (checkpoint ships no separate lm_head tensor).
 */
import * as tf from "@tensorflow/tfjs";

type T = tf.Tensor;

export interface Qwen35Config {
  hiddenSize: number;
  numLayers: number;
  layerTypes: ("linear" | "attention")[];
  numHeads: number;
  numKvHeads: number;
  headDim: number;
  linearHeads: number; // num_v_heads == num_k_heads for this model
  keyHeadDim: number;
  valueHeadDim: number;
  convKernel: number;
  intermediateSize: number;
  vocabSize: number;
  rmsEps: number;
  ropeTheta: number;
  rotaryDim: number; // head_dim * partial_rotary_factor
  eosTokenIds: number[];
}

export interface LinearLayerWeights {
  type: "linear";
  inputLayernorm: T;
  postAttentionLayernorm: T;
  gateProj: T;
  upProj: T;
  downProj: T;
  inProjQkv: T; // [hidden, convDim]
  inProjZ: T; // [hidden, valueDim]
  inProjA: T; // [hidden, linearHeads]
  inProjB: T; // [hidden, linearHeads]
  convWeight: T; // [K, convDim]
  dtBias: T; // [linearHeads]
  aLog: T; // [linearHeads]
  gatedNorm: T; // [valueHeadDim]
  outProj: T; // [valueDim, hidden]
}
export interface AttnLayerWeights {
  type: "attention";
  inputLayernorm: T;
  postAttentionLayernorm: T;
  gateProj: T;
  upProj: T;
  downProj: T;
  qProj: T; // [hidden, numHeads*headDim*2]
  kProj: T; // [hidden, numKvHeads*headDim]
  vProj: T;
  oProj: T; // [numHeads*headDim, hidden]
  qNorm: T; // [headDim]
  kNorm: T; // [headDim]
}
export type LayerWeights = LinearLayerWeights | AttnLayerWeights;

export interface LoraPair {
  a: tf.Variable;
  b: tf.Variable;
}
/** linear_attn layers hold no attention adapter (index kept null to align with layers). */
export interface LoraAdapters {
  rank: number;
  layers: ({ q: LoraPair; v: LoraPair } | null)[];
}

export type LayerCache =
  | { type: "attn"; k: T; v: T }
  | { type: "linear"; convHist: T; state: T }; // convHist [B,K-1,convDim], state [B,V,Kd,Vd]

export class Qwen35Model {
  layers: LayerWeights[] = [];
  embed!: T; // [vocab, hidden]
  finalNorm!: T;
  lora: LoraAdapters | null = null;
  private ropeCache: { cos: T; sin: T; len: number } | null = null;
  private _gqaMap: T | null = null;

  constructor(public cfg: Qwen35Config) {}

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

  /** Qwen3_5RMSNorm: (x * rsqrt(mean(x^2)+eps)) * (1 + weight). NOTE the +1 — do not reuse plain rms() from other models here. */
  private rms1p(x: T, w: T): T {
    const n = x.square().mean(-1, true).add(this.cfg.rmsEps).rsqrt();
    return x.mul(n).mul(w.add(1));
  }

  /** Qwen3_5RMSNormGated: (x * rsqrt(mean(x^2)+eps)) * weight * silu(gate). Plain weight, no +1. */
  private rmsGated(x: T, w: T, gate: T): T {
    const n = x.square().mean(-1, true).add(this.cfg.rmsEps).rsqrt();
    const silu = gate.sigmoid().mul(gate);
    return x.mul(n).mul(w).mul(silu);
  }

  private rope(len: number): { cos: T; sin: T } {
    if (this.ropeCache && this.ropeCache.len >= len) return this.ropeCache;
    this.ropeCache?.cos.dispose();
    this.ropeCache?.sin.dispose();
    const dim = this.cfg.rotaryDim;
    const half = dim / 2;
    const inv = new Float32Array(half);
    for (let i = 0; i < half; i++) inv[i] = 1 / this.cfg.ropeTheta ** ((2 * i) / dim);
    const { cos, sin } = tf.tidy(() => {
      const pos = tf.range(0, len).reshape([len, 1]);
      const freqs = pos.mul(tf.tensor(inv).reshape([1, half]));
      const emb = tf.concat([freqs, freqs], -1);
      return { cos: tf.keep(emb.cos()), sin: tf.keep(emb.sin()) };
    });
    this.ropeCache = { cos, sin, len };
    return this.ropeCache;
  }

  /** Partial RoPE: only the first rotaryDim dims of headDim rotate; the rest pass through untouched. */
  private applyRope(x: T, start: number, seqLen: number): T {
    const { cos, sin } = this.rope(start + seqLen);
    const c = cos.slice([start, 0], [seqLen, -1]);
    const s = sin.slice([start, 0], [seqLen, -1]);
    const rotaryDim = this.cfg.rotaryDim;
    const headDim = x.shape[x.shape.length - 1] as number;
    const xRot = x.slice([0, 0, 0, 0], [-1, -1, -1, rotaryDim]);
    const xPass = rotaryDim < headDim ? x.slice([0, 0, 0, rotaryDim], [-1, -1, -1, headDim - rotaryDim]) : null;
    const half = rotaryDim / 2;
    const x1 = xRot.slice([0, 0, 0, 0], [-1, -1, -1, half]);
    const x2 = xRot.slice([0, 0, 0, half], [-1, -1, -1, half]);
    const rot = tf.concat([x2.neg(), x1], -1);
    const rotated = xRot.mul(c).add(rot.mul(s));
    return xPass ? tf.concat([rotated, xPass], -1) : rotated;
  }

  attachLora(rank: number, seed = 42): void {
    const { hiddenSize, numHeads, numKvHeads, headDim } = this.cfg;
    const qOut = numHeads * headDim; // LoRA targets only the query half, not the fused gate half
    const kvOut = numKvHeads * headDim;
    const mk = (i: number, dIn: number, dOut: number, tag: string): LoraPair => ({
      a: tf.variable(
        tf.randomNormal([dIn, rank], 0, 1 / Math.sqrt(dIn), "float32", seed + i),
        true,
        `qwen35_lora_${tag}${i}_a`,
      ),
      b: tf.variable(tf.zeros([rank, dOut]), true, `qwen35_lora_${tag}${i}_b`),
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

  private mlp(x2: T, w: LayerWeights): T {
    const { hiddenSize } = this.cfg;
    return tf.tidy(() => {
      const t = this.rms1p(x2, w.postAttentionLayernorm);
      const flat = t.reshape([-1, hiddenSize]);
      const gate = flat.matMul(w.gateProj as tf.Tensor2D);
      const up = flat.matMul(w.upProj as tf.Tensor2D);
      const act = gate.sigmoid().mul(gate).mul(up); // SiLU(gate) * up
      return act.matMul(w.downProj as tf.Tensor2D).reshape(x2.shape);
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
      let qAll = flat.matMul(w.qProj as tf.Tensor2D); // [BT, heads*headDim*2]
      let q = qAll.reshape([B, Tq, numHeads, 2 * headDim]).slice([0, 0, 0, 0], [-1, -1, -1, headDim]);
      const gate = qAll.reshape([B, Tq, numHeads, 2 * headDim]).slice([0, 0, 0, headDim], [-1, -1, -1, headDim]).reshape([B, Tq, numHeads * headDim]);
      if (adapters) {
        const qLora = flat
          .matMul(adapters.q.a as unknown as tf.Tensor2D)
          .matMul(adapters.q.b as unknown as tf.Tensor2D)
          .reshape([B, Tq, numHeads, headDim]);
        q = q.add(qLora);
      }
      q = this.rms1p(q, w.qNorm);

      let k = flat.matMul(w.kProj as tf.Tensor2D).reshape([B, Tq, numKvHeads, headDim]);
      k = this.rms1p(k, w.kNorm);
      let v = flat.matMul(w.vProj as tf.Tensor2D);
      if (adapters)
        v = v.add(flat.matMul(adapters.v.a as unknown as tf.Tensor2D).matMul(adapters.v.b as unknown as tf.Tensor2D));
      v = v.reshape([B, Tq, numKvHeads, headDim]);

      let qh = q.transpose([0, 2, 1, 3]);
      let kh = k.transpose([0, 2, 1, 3]);
      const vh = v.transpose([0, 2, 1, 3]);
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
      let ctx = tf
        .softmax(scores, -1)
        .matMul(vRep)
        .transpose([0, 2, 1, 3])
        .reshape([B, Tq, numHeads * headDim]);
      ctx = ctx.mul(gate.sigmoid()); // gated attention output
      return ctx.reshape([-1, numHeads * headDim]).matMul(w.oProj as tf.Tensor2D).reshape([B, Tq, hiddenSize]);
    });
  }

  /**
   * Gated DeltaNet mixer. Sequential recurrence (torch_recurrent_gated_delta_rule
   * port) — exact, not the chunked reformulation; fine for the sequence
   * lengths this research engine trains/verifies on. Autodiff (tf.js's
   * kernel-call tape) gives the backward pass for free, same as every other
   * op in this engine — no manual gradient code needed.
   */
  private linearAttn(
    h: T,
    w: LinearLayerWeights,
    li: number,
    cacheIn: LayerCache | undefined,
    cacheOut: LayerCache[] | undefined,
  ): T {
    const { hiddenSize, linearHeads, keyHeadDim, valueHeadDim, convKernel } = this.cfg;
    const keyDim = linearHeads * keyHeadDim;
    const valueDim = linearHeads * valueHeadDim;
    const convDim = keyDim * 2 + valueDim;
    return tf.tidy(() => {
      const [B, Tq] = h.shape as [number, number, number];
      const flat = h.reshape([B * Tq, hiddenSize]);

      const mixedPre = flat.matMul(w.inProjQkv as tf.Tensor2D).reshape([B, Tq, convDim]);
      const prevHist = cacheIn && cacheIn.type === "linear" ? cacheIn.convHist : null;
      const hist = prevHist ?? tf.zeros([B, convKernel - 1, convDim]);
      const padded = tf.concat([hist, mixedPre], 1); // [B, (K-1)+Tq, convDim]
      let conv: T | null = null;
      for (let kk = 0; kk < convKernel; kk++) {
        const shifted = padded.slice([0, kk, 0], [-1, Tq, -1]);
        const tap = w.convWeight.slice([kk, 0], [1, -1]).reshape([1, 1, convDim]);
        const term = shifted.mul(tap);
        conv = conv ? conv.add(term) : term;
      }
      const mixedQkv = conv!.sigmoid().mul(conv!); // SiLU
      if (cacheOut) {
        const keep = padded.slice([0, Tq, 0], [-1, convKernel - 1, -1]);
        // recurrent state is filled in below once computed
        cacheOut[li] = { type: "linear", convHist: tf.keep(keep.clone()), state: tf.zeros([1]) };
      }

      const qFlat = mixedQkv.slice([0, 0, 0], [-1, -1, keyDim]);
      const kFlat = mixedQkv.slice([0, 0, keyDim], [-1, -1, keyDim]);
      const vFlat = mixedQkv.slice([0, 0, 2 * keyDim], [-1, -1, valueDim]);
      let q = qFlat.reshape([B, Tq, linearHeads, keyHeadDim]);
      let k = kFlat.reshape([B, Tq, linearHeads, keyHeadDim]);
      const v = vFlat.reshape([B, Tq, linearHeads, valueHeadDim]);

      // L2-norm q,k per head (use_qk_l2norm_in_kernel=True in the reference)
      const l2norm = (x: T): T => x.div(x.square().sum(-1, true).add(1e-6).sqrt());
      q = l2norm(q).mul(1 / Math.sqrt(keyHeadDim)); // scale folded into q, as the reference does
      k = l2norm(k);

      const z = flat.matMul(w.inProjZ as tf.Tensor2D).reshape([B, Tq, linearHeads, valueHeadDim]);
      const beta = flat.matMul(w.inProjB as tf.Tensor2D).sigmoid().reshape([B, Tq, linearHeads]);
      const aGate = flat.matMul(w.inProjA as tf.Tensor2D).reshape([B, Tq, linearHeads]);
      const decay = w.aLog.exp().neg().reshape([1, 1, linearHeads]); // -A
      const softplusArg = aGate.add(w.dtBias.reshape([1, 1, linearHeads]));
      // softplus(x) = log(1+exp(x)), numerically via tf built-in-free formula
      const softplus = softplusArg.exp().add(1).log();
      const g = decay.mul(softplus); // [B,Tq,linearHeads]
      const gExp = g.exp();

      let state: T = cacheIn && cacheIn.type === "linear"
        ? cacheIn.state
        : tf.zeros([B, linearHeads, keyHeadDim, valueHeadDim]);

      const outs: T[] = [];
      for (let t = 0; t < Tq; t++) {
        const qT = q.slice([0, t, 0, 0], [-1, 1, -1, -1]).reshape([B, linearHeads, keyHeadDim]);
        const kT = k.slice([0, t, 0, 0], [-1, 1, -1, -1]).reshape([B, linearHeads, keyHeadDim]);
        const vT = v.slice([0, t, 0, 0], [-1, 1, -1, -1]).reshape([B, linearHeads, valueHeadDim]);
        const gT = gExp.slice([0, t, 0], [-1, 1, -1]).reshape([B, linearHeads, 1, 1]);
        const betaT = beta.slice([0, t, 0], [-1, 1, -1]).reshape([B, linearHeads, 1]);

        state = state.mul(gT);
        const kvMem = state.mul(kT.expandDims(-1)).sum(-2); // [B,V,valueHeadDim]
        const delta = vT.sub(kvMem).mul(betaT); // [B,V,valueHeadDim]
        state = state.add(kT.expandDims(-1).mul(delta.expandDims(-2)));
        const outT = state.mul(qT.expandDims(-1)).sum(-2); // [B,V,valueHeadDim]
        outs.push(outT);
      }
      const coreOut = tf.stack(outs, 1); // [B,Tq,V,valueHeadDim]

      if (cacheOut) {
        const prevEntry = cacheOut[li] as { type: "linear"; convHist: T };
        cacheOut[li] = { type: "linear", convHist: prevEntry.convHist, state: tf.keep(state.clone()) };
      }

      const normed = this.rmsGated(
        coreOut.reshape([-1, valueHeadDim]),
        w.gatedNorm,
        z.reshape([-1, valueHeadDim]),
      ).reshape([B, Tq, valueDim]);
      return normed.reshape([-1, valueDim]).matMul(w.outProj as tf.Tensor2D).reshape([B, Tq, hiddenSize]);
    });
  }

  /**
   * ids [B,T] int32. If caches given, does incremental decode (past = attn KV
   * length, or resumes linear_attn recurrent state). Returns hidden states
   * [B,T,hidden] before the (tied) LM head.
   */
  forwardHidden(ids: tf.Tensor2D, caches?: LayerCache[] | null, writeCaches?: LayerCache[]): T {
    const [B, Tq] = ids.shape;
    let past = 0;
    if (caches) {
      const a = caches.find((c) => c && c.type === "attn") as { type: "attn"; k: T } | undefined;
      if (a) past = a.k.shape[2] as number;
    }
    let x = tf.gather(this.embed, ids) as T;
    for (let li = 0; li < this.layers.length; li++) {
      const w = this.layers[li]!;
      const hNorm = tf.tidy(() => this.rms1p(x, w.inputLayernorm));
      const mix =
        w.type === "attention"
          ? this.attention(hNorm, w, li, B, Tq, past, caches?.[li], writeCaches)
          : this.linearAttn(hNorm, w, li, caches?.[li], writeCaches);
      hNorm.dispose();
      const x1 = x.add(mix);
      x.dispose();
      mix.dispose();
      const ffn = this.mlp(x1, w);
      x = x1.add(ffn);
      x1.dispose();
      ffn.dispose();
    }
    const out = tf.tidy(() => this.rms1p(x, this.finalNorm));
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
