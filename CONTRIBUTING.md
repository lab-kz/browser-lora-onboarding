# Contributing

Thanks for your interest. This is a research project; contributions that add a
new architecture family, tighten a parity check, or extend a case study to more
prompts/seeds/checkpoints are especially welcome.

## Ground rules

1. **No claim ships without a parity check.** A new mixer or loader must come
   with (a) CPU tests proving forward/gradient/train/generate/cache-parity on a
   tiny stand-in (see `lfm2-hybrid/lfm2.test.ts` as the template), and (b) a
   real-weights forward-parity result against `transformers`
   (`toolkit/parity.ts`). "Loss went down" is not evidence of correctness.
2. **Classify on weights, not names.** Any classifier change must read
   `layer_types` / weight headers, never the advertised class name, and ship a
   regression test in `toolkit/classifier.test.ts`.
3. **State your limits.** If a result is n=1 or a stand-in, say so in the
   relevant `RESULTS.md`.

## Development

```bash
npm install
npm test          # Vitest, CPU backend
npm run typecheck # strict TypeScript, no emit
```

- Node ≥ 22.6 (TypeScript runs directly via Node's type stripping; no build).
- Never commit model weights (`*.safetensors` are git-ignored). Committed
  `reference.json` files are small logit vectors that make parity reproducible.
- Keep `vendor/` a faithful snapshot — document provenance in the file header
  and do not add live cross-repo imports.

## Submitting

Open an issue describing the model/architecture or the bug first, then a PR that
keeps the test suite green (`npm test`) and typecheck clean.
