/**
 * Parity harness — the credibility gate before any new model ships.
 *
 * "Loss went down" is NOT "the model is correct": the Granite investigation
 * began because a near-zero loss coexisted with garbage output. Two checks
 * turn a plausible port into a verified one:
 *
 *  1. SELF-PARITY (no reference needed): a model's incremental cached decode
 *     must produce the IDENTICAL token sequence to a full recompute. This
 *     catches KV-cache / conv-state bugs, the #1 silent-wrongness source in a
 *     hybrid. `assertSelfParity` below; exercised for real in
 *     ../lfm2-hybrid/lfm2.test.ts.
 *
 *  2. LOGITS-PARITY vs a reference (transformers): the engine's next-token
 *     logits on one prompt must match HF `transformers` within f32/bf16
 *     tolerance. This catches the things a random-weight stand-in can't —
 *     wrong conv split order, misplaced norm, wrong muP scalar. `compareLogits`
 *     does the comparison; generate the reference with `REFERENCE_SNIPPET`.
 */

export interface LogitsCompare {
  n: number;
  maxAbsErr: number;
  maxRelErr: number;
  cosine: number;
  argmaxAgree: boolean;
  top5Agree: boolean;
  pass: boolean;
}

function topK(a: ArrayLike<number>, k: number): number[] {
  return Array.from({ length: a.length }, (_, i) => i)
    .sort((x, y) => a[y]! - a[x]!)
    .slice(0, k);
}

/**
 * Compare two logit vectors for the same next-token position. Passes when
 * every element agrees within atol + rtol·|ref| AND the argmax matches
 * (the argmax is what greedy decoding actually uses).
 */
export function compareLogits(
  engine: ArrayLike<number>,
  reference: ArrayLike<number>,
  opts: { rtol?: number; atol?: number } = {},
): LogitsCompare {
  const rtol = opts.rtol ?? 2e-2; // bf16 weights → f32 compute leaves ~1% headroom
  const atol = opts.atol ?? 1e-3;
  if (engine.length !== reference.length)
    throw new Error(`logits length mismatch: engine ${engine.length} vs reference ${reference.length}`);
  const n = engine.length;
  let maxAbsErr = 0, maxRelErr = 0, dot = 0, ne = 0, nr = 0, worst = 0;
  for (let i = 0; i < n; i++) {
    const e = engine[i]!, r = reference[i]!;
    const abs = Math.abs(e - r);
    const rel = abs / (Math.abs(r) + atol);
    if (abs > maxAbsErr) maxAbsErr = abs;
    if (rel > maxRelErr) maxRelErr = rel;
    if (abs > atol + rtol * Math.abs(r)) worst++;
    dot += e * r; ne += e * e; nr += r * r;
  }
  const cosine = dot / (Math.sqrt(ne) * Math.sqrt(nr) + 1e-12);
  const eTop = topK(engine, 5), rTop = topK(reference, 5);
  const argmaxAgree = eTop[0] === rTop[0];
  const top5Agree = eTop.every((t) => rTop.includes(t));
  return {
    n, maxAbsErr, maxRelErr, cosine, argmaxAgree, top5Agree,
    pass: argmaxAgree && worst === 0,
  };
}

/**
 * Generic self-parity: given a full-recompute greedy and a cached greedy for
 * the SAME model + prompt, assert they emit the identical sequence. Throwing
 * means the incremental cache diverges from ground truth.
 */
export function assertSelfParity(fullDecode: number[], cachedDecode: number[]): void {
  const a = fullDecode.join(","), b = cachedDecode.join(",");
  if (a !== b) throw new Error(`self-parity FAILED\n  full:   [${a}]\n  cached: [${b}]`);
}

/**
 * Python to produce a reference logits JSON from HF transformers. Run once
 * per (model, prompt); commit the JSON next to the model's parity test.
 *
 *   pip install torch transformers
 *   python gen_reference.py <repo> "<prompt>" > reference.json
 */
export const REFERENCE_SNIPPET = String.raw`# gen_reference.py
import sys, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
repo, prompt = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float32)
ids = tok.apply_chat_template([{"role":"user","content":prompt}],
                              add_generation_prompt=True, return_tensors="pt")
with torch.no_grad():
    logits = model(ids).logits[0, -1]        # next-token logits at last position
print(json.dumps({"repo": repo, "prompt": prompt,
                  "input_ids": ids[0].tolist(),
                  "logits": logits.float().tolist()}))
`;
