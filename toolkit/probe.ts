/**
 * probe — classify any Hugging Face model for browser fine-tuning.
 *
 *   node toolkit/probe.ts <hf-repo> [--no-weights]
 *   npm run probe -- <hf-repo>
 *
 * Fetches config.json (+ the safetensors header, unless --no-weights) and
 * prints an architecture report with a support verdict and next steps.
 *
 *   node toolkit/probe.ts ibm-granite/granite-4.0-350m
 *   node toolkit/probe.ts LiquidAI/LFM2.5-1.2B-Instruct
 *   node toolkit/probe.ts Qwen/Qwen3-0.6B
 */
import { classify, formatReport, type HfConfigLike } from "./classifier.ts";
import { fetchConfig, fetchSafetensorsHeader, inspectWeights } from "./hub.ts";

async function main() {
  const args = process.argv.slice(2);
  const repo = args.find((a) => !a.startsWith("--"));
  const withWeights = !args.includes("--no-weights");
  if (!repo) {
    console.error("usage: node toolkit/probe.ts <hf-repo> [--no-weights]");
    process.exit(2);
  }

  console.error(`fetching ${repo} …`);
  const cfg = (await fetchConfig(repo)) as HfConfigLike;
  const report = classify(cfg, repo);
  console.log("\n" + formatReport(report));

  if (withWeights) {
    try {
      const header = await fetchSafetensorsHeader(repo);
      if (header) {
        console.log(`\nweights: ${header.tensorCount} tensors, dtypes ${JSON.stringify(header.dtypes)}`);
        for (const note of inspectWeights(header)) console.log(`  · ${note}`);
      } else {
        console.log(`\nweights: sharded or unavailable (couldn't read a single model.safetensors header)`);
      }
    } catch (e) {
      console.log(`\nweights: header probe failed (${(e as Error).message})`);
    }
  }
  console.log("");
}

main().catch((e) => {
  console.error("probe failed:", e.message);
  process.exit(1);
});
