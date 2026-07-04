/**
 * Tiny Node-side HF fetch helpers for the CLI tools (no OPFS, no browser).
 * The app uses shared/hub.ts (OPFS-backed); this is the headless twin used
 * only by probe.ts / parity reference generation.
 */

const HF = "https://huggingface.co";
export const resolveUrl = (repo: string, file: string) => `${HF}/${repo}/resolve/main/${file}`;

export async function fetchConfig(repo: string): Promise<Record<string, unknown>> {
  const r = await fetch(resolveUrl(repo, "config.json"));
  if (!r.ok) throw new Error(`config.json ${r.status} for ${repo} (private/gated repos need a token)`);
  return (await r.json()) as Record<string, unknown>;
}

export interface HeaderInfo {
  tensorCount: number;
  names: string[];
  dtypes: Record<string, number>;
  shapeOf: (name: string) => number[] | undefined;
  /** true if the single-file safetensors header was read (false if sharded). */
  singleFile: boolean;
}

/** Read just one safetensors file's header (8-byte length + JSON) via Range requests. */
async function fetchOneHeader(url: string): Promise<Record<string, { dtype: string; shape: number[] }> | null> {
  const first8 = await fetch(url, { headers: { Range: "bytes=0-7" } });
  if (!first8.ok) return null;
  const lenBuf = await first8.arrayBuffer();
  if (lenBuf.byteLength < 8) return null;
  const headerLen = Number(new DataView(lenBuf).getBigUint64(0, true));
  if (!Number.isFinite(headerLen) || headerLen <= 0 || headerLen > 100_000_000) return null;
  const hb = await fetch(url, { headers: { Range: `bytes=8-${8 + headerLen - 1}` } });
  if (!hb.ok) return null;
  return JSON.parse(new TextDecoder().decode(await hb.arrayBuffer())) as Record<
    string,
    { dtype: string; shape: number[] }
  >;
}

/**
 * Read just the safetensors header (tensor names + shapes) via Range
 * requests — a few KB, not the whole multi-GB file. Tries a single
 * `model.safetensors` first; falls back to `model.safetensors.index.json`
 * and reads the header of each distinct shard it names (works fine even
 * when the "sharded" model is really one shard, which some repos do).
 * Returns null only if neither form is readable.
 */
export async function fetchSafetensorsHeader(repo: string): Promise<HeaderInfo | null> {
  const header = await fetchOneHeader(resolveUrl(repo, "model.safetensors"));
  const merged: Record<string, { dtype: string; shape: number[] }> = {};
  let singleFile = true;

  if (header) {
    Object.assign(merged, header);
  } else {
    const idxRes = await fetch(resolveUrl(repo, "model.safetensors.index.json"));
    if (!idxRes.ok) return null;
    const idx = (await idxRes.json()) as { weight_map: Record<string, string> };
    const shards = Array.from(new Set(Object.values(idx.weight_map)));
    singleFile = false;
    for (const shard of shards) {
      const h = await fetchOneHeader(resolveUrl(repo, shard));
      if (h) Object.assign(merged, h);
    }
    if (Object.keys(merged).length === 0) return null;
  }

  const names = Object.keys(merged).filter((n) => n !== "__metadata__");
  const dtypes: Record<string, number> = {};
  for (const n of names) dtypes[merged[n]!.dtype] = (dtypes[merged[n]!.dtype] ?? 0) + 1;
  return {
    tensorCount: names.length,
    names,
    dtypes,
    singleFile,
    shapeOf: (name) => merged[name]?.shape,
  };
}

/** Notable weight-layout facts a config can't tell you (for the probe report). */
export function inspectWeights(h: HeaderInfo): string[] {
  const has = (sub: string) => h.names.some((n) => n.includes(sub));
  const notes: string[] = [];
  if (has("shared_mlp.input_linear")) notes.push("fused gate+up projection (shared_mlp.input_linear) — chunk in half on load");
  if (has(".mlp.gate_proj") || has("feed_forward.w1")) notes.push("split gate/up/down FFN");
  if (has("q_norm") || has("q_layernorm")) notes.push("per-head q/k norm present (Qwen3/LFM2-style)");
  if (has("conv.conv.weight")) notes.push("depthwise conv weights present (conv hybrid)");
  if (has("A_log") || has("dt_bias"))
    notes.push('SELECTIVE-SSM PARAMS PRESENT (A_log/dt_bias) — a "linear_attention"/"linear_attn" layer_type name can hide a real Mamba2/GatedDeltaNet recurrence; do not assume it is trainable as plain attention');
  if (has("linear_attn.") && !has("A_log"))
    notes.push('linear_attn.* weights present without A_log/dt_bias — a gated-linear-attention variant, still not plain softmax attention');
  if (has("lm_head.weight")) notes.push("SEPARATE lm_head (embeddings NOT tied) — load it as the head");
  else notes.push("no lm_head tensor — embeddings are tied (use embed^T as the head)");
  return notes;
}
