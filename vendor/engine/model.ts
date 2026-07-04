/**
 * VENDORED SNAPSHOT — copied from web_llm_train/engine/model.ts (2026-07) so
 * this research project has zero source dependency on the product repo. It
 * will NOT auto-track upstream changes; re-copy manually if the product
 * engine changes in a way that matters to these experiments.
 *
 * One line changed from the original: the `SafetensorsFile` import (which
 * pulled in the product repo's shared/safetensors.ts) is replaced by a
 * minimal local interface with the same shape, since `Model.load()` is not
 * exercised by anything in this research project — the grid experiments
 * build models directly with synthetic weights (see granite-mup/grid.test.ts).
 *
 * Config-driven transformer (Gemma3 / Qwen3 / Granite-dense) on TF.js WebGPU
 * with optional LoRA adapters on q/v projections.
 */
import * as tf from "@tensorflow/tfjs";
import type { EngineConfig } from "./config";

/** Minimal contract for a safetensors reader (matches the product's SafetensorsFile shape). */
interface SafetensorsFile {
  read(name: string): Promise<{ data: Float32Array; shape: number[] }>;
  index: { tensors: Map<string, unknown> };
}

type T = tf.Tensor;

export interface LayerWeights {
  inputNorm: T;
  qProj: T; // [in, out] (pre-transposed)
  kProj: T;
  vProj: T;
  oProj: T;
  qNorm?: T;
  kNorm?: T;
  postAttnNorm: T;
  preFfnNorm?: T; // gemma only
  postFfnNorm?: T; // gemma only
  gateProj: T;
  upProj: T;
  downProj: T;
}

export interface LoraPair {
  a: tf.Variable; // [in, r]
  b: tf.Variable; // [r, out]
}

export interface LoraAdapters {
  rank: number;
  /** per layer: q and v adapters */
  layers: { q: LoraPair; v: LoraPair }[];
}

export class Model {
  layers: LayerWeights[] = [];
  embed!: T; // [vocab, hidden]
  finalNorm!: T;
  lora: LoraAdapters | null = null;
  /** rope caches per theta value: cos/sin for max positions */
  private ropeCache = new Map<number, { cos: T; sin: T; len: number }>();
  private _gqaHeadMap: T | null = null;

  /** Static index tensor mapping each query head to its kv head (GQA). */
  private gqaHeadMap(): T {
    if (this._gqaHeadMap) return this._gqaHeadMap;
    const { numHeads, numKvHeads } = this.cfg;
    const groups = numHeads / numKvHeads;
    const idx = Array.from({ length: numHeads }, (_, h) => Math.floor(h / groups));
    this._gqaHeadMap = tf.keep(tf.tensor1d(idx, "int32"));
    return this._gqaHeadMap;
  }

  constructor(public cfg: EngineConfig) {}

  static async load(
    cfg: EngineConfig,
    file: SafetensorsFile,
    onProgress?: (loaded: number, total: number) => void,
  ): Promise<Model> {
    const m = new Model(cfg);
    const t2 = async (name: string, transpose = true): Promise<T> => {
      const { data, shape } = await file.read(name);
      if (transpose && shape.length === 2)
        return tf.tidy(() =>
          tf.keep(tf.tensor(data, shape as [number, number]).transpose()),
        );
      return tf.keep(tf.tensor(data, shape as [number, number]));
    };
    const t1 = (name: string) => t2(name, false);

    m.embed = await t2("model.embed_tokens.weight", false); // [vocab, hidden]
    m.finalNorm = await t1("model.norm.weight");
    const total = cfg.numLayers;
    for (let i = 0; i < total; i++) {
      const p = `model.layers.${i}`;
      const has = (n: string) => file.index.tensors.has(n);

      // Granite fuses gate+up into shared_mlp.input_linear [2*inter, hidden]
      // (HF chunks its output in half: first half gate, second half up) and
      // names the down projection shared_mlp.output_linear.
      let gateProj: T, upProj: T, downProj: T;
      if (has(`${p}.shared_mlp.input_linear.weight`)) {
        const fused = await t2(`${p}.shared_mlp.input_linear.weight`); // [hidden, 2*inter]
        const inter = cfg.intermediateSize;
        gateProj = tf.tidy(() => tf.keep(fused.slice([0, 0], [-1, inter])));
        upProj = tf.tidy(() => tf.keep(fused.slice([0, inter], [-1, inter])));
        fused.dispose();
        downProj = await t2(`${p}.shared_mlp.output_linear.weight`);
      } else {
        gateProj = await t2(`${p}.mlp.gate_proj.weight`);
        upProj = await t2(`${p}.mlp.up_proj.weight`);
        downProj = await t2(`${p}.mlp.down_proj.weight`);
      }

      m.layers.push({
        inputNorm: await t1(`${p}.input_layernorm.weight`),
        qProj: await t2(`${p}.self_attn.q_proj.weight`),
        kProj: await t2(`${p}.self_attn.k_proj.weight`),
        vProj: await t2(`${p}.self_attn.v_proj.weight`),
        oProj: await t2(`${p}.self_attn.o_proj.weight`),
        qNorm: has(`${p}.self_attn.q_norm.weight`)
          ? await t1(`${p}.self_attn.q_norm.weight`)
          : undefined,
        kNorm: has(`${p}.self_attn.k_norm.weight`)
          ? await t1(`${p}.self_attn.k_norm.weight`)
          : undefined,
        postAttnNorm: await t1(`${p}.post_attention_layernorm.weight`),
        preFfnNorm: has(`${p}.pre_feedforward_layernorm.weight`)
          ? await t1(`${p}.pre_feedforward_layernorm.weight`)
          : undefined,
        postFfnNorm: has(`${p}.post_feedforward_layernorm.weight`)
          ? await t1(`${p}.post_feedforward_layernorm.weight`)
          : undefined,
        gateProj,
        upProj,
        downProj,
      });
      onProgress?.(i + 1, total);
      await new Promise((r) => setTimeout(r, 0));
    }
    return m;
  }

  attachLora(rank: number, seed = 42): void {
    const { hiddenSize, numHeads, numKvHeads, headDim } = this.cfg;
    const qOut = numHeads * headDim;
    const kvOut = numKvHeads * headDim;
    const mk = (i: number, dIn: number, dOut: number, tag: string): LoraPair => ({
      a: tf.variable(
        tf.randomNormal([dIn, rank], 0, 1 / Math.sqrt(dIn), "float32", seed + i),
        true,
        `lora_${tag}${i}_a`,
      ),
      b: tf.variable(tf.zeros([rank, dOut]), true, `lora_${tag}${i}_b`),
    });
    this.lora = {
      rank,
      layers: Array.from({ length: this.cfg.numLayers }, (_, i) => ({
        q: mk(i, hiddenSize, qOut, "q"),
        v: mk(i * 1000 + 1, hiddenSize, kvOut, "v"),
      })),
    };
  }

  loraVars(): tf.Variable[] {
    if (!this.lora) return [];
    return this.lora.layers.flatMap((l) => [l.q.a, l.q.b, l.v.a, l.v.b]);
  }

  private rms(x: T, w: T): T {
    const { rmsEps, gemmaStyle } = this.cfg;
    const norm = x.square().mean(-1, true).add(rmsEps).rsqrt();
    const scale = gemmaStyle ? w.add(1) : w;
    return x.mul(norm).mul(scale);
  }

  private rope(theta: number, len: number): { cos: T; sin: T } {
    const cached = this.ropeCache.get(theta);
    if (cached && cached.len >= len)
      return { cos: cached.cos, sin: cached.sin };
    cached?.cos.dispose();
    cached?.sin.dispose();
    const d = this.cfg.headDim;
    const half = d / 2;
    const inv = new Float32Array(half);
    for (let i = 0; i < half; i++) inv[i] = 1 / theta ** ((2 * i) / d);
    const { cos, sin } = tf.tidy(() => {
      const pos = tf.range(0, len).reshape([len, 1]);
      const freqs = pos.mul(tf.tensor(inv).reshape([1, half])); // [len, half]
      const emb = tf.concat([freqs, freqs], -1); // [len, d]
      return { cos: tf.keep(emb.cos()), sin: tf.keep(emb.sin()) };
    });
    this.ropeCache.set(theta, { cos, sin, len });
    return { cos, sin };
  }

  /** rotate_half convention (HF llama-style) applied at positions [start, start+T) */
  private applyRope(x: T, theta: number, start: number, seqLen: number): T {
    const { cos, sin } = this.rope(theta, start + seqLen);
    const c = cos.slice([start, 0], [seqLen, -1]); // [T, d]
    const s = sin.slice([start, 0], [seqLen, -1]);
    const d = this.cfg.headDim;
    const half = d / 2;
    // x: [B, heads, T, d]
    const x1 = x.slice([0, 0, 0, 0], [-1, -1, -1, half]);
    const x2 = x.slice([0, 0, 0, half], [-1, -1, -1, half]);
    const rotated = tf.concat([x2.neg(), x1], -1);
    return x.mul(c).add(rotated.mul(s));
  }

  /**
   * Forward pass.
   * ids: [B, T] int32. kv: optional cache (mutated: new tensors returned).
   * Returns hidden states [B, T, hidden] BEFORE the LM head.
   */
  forwardHidden(
    ids: tf.Tensor2D,
    kv?: { k: T; v: T }[] | null,
    kvWrite?: { k: T; v: T }[],
  ): T {
    const {
      hiddenSize,
      numHeads,
      numKvHeads,
      headDim,
      gemmaStyle,
      attnScale,
      activation,
      embedScale,
      residualMultiplier,
    } = this.cfg;
    const [B, Tq] = ids.shape;
    const past = kv?.[0] ? (kv[0].k.shape[2] as number) : 0;

    let x = tf.gather(this.embed, ids) as T; // [B,T,hidden]
    if (embedScale !== 1) x = x.mul(embedScale);

    // causal mask [1,1,Tq,past+Tq]: allow j <= past + i
    const mask = tf.tidy(() => {
      const total = past + Tq;
      const i = tf.range(0, Tq).reshape([Tq, 1]).add(past);
      const j = tf.range(0, total).reshape([1, total]);
      return j.lessEqual(i).cast("float32").reshape([1, 1, Tq, total]);
    });

    for (let li = 0; li < this.layers.length; li++) {
      const w = this.layers[li]!;
      const adapters = this.lora?.layers[li];
      const theta = this.cfg.ropeTheta[li]!;

      const attnOut = tf.tidy(() => {
        const t = this.rms(x, w.inputNorm);
        const flat = t.reshape([-1, hiddenSize]);
        let q = flat.matMul(w.qProj as tf.Tensor2D);
        if (adapters)
          q = q.add(
            flat
              .matMul(adapters.q.a as unknown as tf.Tensor2D)
              .matMul(adapters.q.b as unknown as tf.Tensor2D),
          );
        const k = flat.matMul(w.kProj as tf.Tensor2D);
        let v = flat.matMul(w.vProj as tf.Tensor2D);
        if (adapters)
          v = v.add(
            flat
              .matMul(adapters.v.a as unknown as tf.Tensor2D)
              .matMul(adapters.v.b as unknown as tf.Tensor2D),
          );

        let qh = q.reshape([B, Tq, numHeads, headDim]).transpose([0, 2, 1, 3]);
        let kh = k.reshape([B, Tq, numKvHeads, headDim]).transpose([0, 2, 1, 3]);
        const vh = v
          .reshape([B, Tq, numKvHeads, headDim])
          .transpose([0, 2, 1, 3]);

        if (w.qNorm) qh = this.rms(qh, w.qNorm);
        if (w.kNorm) kh = this.rms(kh, w.kNorm);
        qh = this.applyRope(qh, theta, past, Tq);
        kh = this.applyRope(kh, theta, past, Tq);

        let kFull = kh;
        let vFull = vh;
        if (kv?.[li]) {
          kFull = tf.concat([kv[li]!.k, kh], 2);
          vFull = tf.concat([kv[li]!.v, vh], 2);
        }
        if (kvWrite) {
          kvWrite[li] = { k: tf.keep(kFull.clone()), v: tf.keep(vFull.clone()) };
        }

        // GQA: repeat kv heads to match q heads. Uses gather (well-supported
        // gradient) rather than expandDims+tile — TF.js has no gradient for
        // tile on rank-5 tensors.
        const groups = numHeads / numKvHeads;
        const kRep =
          groups === 1 ? kFull : tf.gather(kFull, this.gqaHeadMap(), 1);
        const vRep =
          groups === 1 ? vFull : tf.gather(vFull, this.gqaHeadMap(), 1);

        let scores = qh.matMul(kRep, false, true).mul(attnScale);
        // mask=1 (allowed) -> +0; mask=0 (disallowed) -> -1e30.
        scores = scores.mul(mask).add(mask.sub(1).mul(1e30));
        const ctx = tf
          .softmax(scores, -1)
          .matMul(vRep)
          .transpose([0, 2, 1, 3])
          .reshape([B, Tq, numHeads * headDim]);
        return ctx.reshape([-1, numHeads * headDim]).matMul(w.oProj as tf.Tensor2D).reshape([B, Tq, hiddenSize]);
      });

      if (gemmaStyle) {
        const normed = tf.tidy(() => this.rms(attnOut, w.postAttnNorm));
        attnOut.dispose();
        const x2 = x.add(normed);
        normed.dispose();
        if (x !== (ids as unknown as T)) x.dispose();
        const ffnOut = tf.tidy(() => {
          const t = this.rms(x2, w.preFfnNorm!);
          const flat = t.reshape([-1, hiddenSize]);
          const gate = flat.matMul(w.gateProj as tf.Tensor2D);
          const act =
            activation === "silu"
              ? gate.sigmoid().mul(gate)
              : tf.mul(
                  gate,
                  tf
                    .scalar(0.5)
                    .mul(
                      tf
                        .scalar(1)
                        .add(
                          gate
                            .mul(0.7978845608028654)
                            .mul(
                              tf.scalar(1).add(gate.square().mul(0.044715)),
                            )
                            .tanh(),
                        ),
                    ),
                );
          const up = flat.matMul(w.upProj as tf.Tensor2D);
          const down = act
            .mul(up)
            .matMul(w.downProj as tf.Tensor2D)
            .reshape([B, Tq, hiddenSize]);
          return this.rms(down, w.postFfnNorm!);
        });
        x = x2.add(ffnOut);
        x2.dispose();
        ffnOut.dispose();
      } else {
        // qwen/granite block; granite scales each residual add (muP)
        const x2 = tf.tidy(() =>
          residualMultiplier === 1
            ? x.add(attnOut)
            : x.add(attnOut.mul(residualMultiplier)),
        );
        attnOut.dispose();
        if (x !== (ids as unknown as T)) x.dispose();
        const ffnOut = tf.tidy(() => {
          const t = this.rms(x2, w.postAttnNorm);
          const flat = t.reshape([-1, hiddenSize]);
          const gate = flat.matMul(w.gateProj as tf.Tensor2D);
          const act = gate.sigmoid().mul(gate); // silu
          const up = flat.matMul(w.upProj as tf.Tensor2D);
          const down = act
            .mul(up)
            .matMul(w.downProj as tf.Tensor2D)
            .reshape([B, Tq, hiddenSize]);
          return residualMultiplier === 1 ? down : down.mul(residualMultiplier);
        });
        x = x2.add(ffnOut);
        x2.dispose();
        ffnOut.dispose();
      }
    }
    mask.dispose();
    const out = tf.tidy(() => this.rms(x, this.finalNorm));
    x.dispose();
    return out;
  }

  /** Logits for the LAST position only (cheap: [B,hidden]×[hidden,vocab]). */
  lastLogits(hidden: T): T {
    return tf.tidy(() => {
      const Tq = hidden.shape[1] as number;
      const last = hidden.slice([0, Tq - 1, 0], [-1, 1, -1]).squeeze([1]);
      const logits = last.matMul(this.embed as tf.Tensor2D, false, true); // tied head
      const s = this.cfg.logitsScale;
      return s === 1 ? logits : logits.div(s);
    });
  }

  dispose(): void {
    for (const l of this.layers)
      for (const t of Object.values(l)) (t as T | undefined)?.dispose?.();
    this.embed?.dispose();
    this.finalNorm?.dispose();
    for (const { cos, sin } of this.ropeCache.values()) {
      cos.dispose();
      sin.dispose();
    }
    this._gqaHeadMap?.dispose();
    for (const v of this.loraVars()) v.dispose();
  }
}
