/**
 * Real-weights forward-parity check for the Qwen3.5-0.8B text backbone's
 * linear_attn/attention hybrid — mirrors ../lfm2-hybrid/verify-parity.ts.
 * Loads the real checkpoint into `Qwen35Model` via `qwen35-loader.ts` + the
 * local safetensors reader, runs one forward pass on the exact input_ids a
 * `transformers` reference used, and compares next-token logits.
 *
 * Usage: node --experimental-transform-types qwen3.5-linear-attn/verify-parity.ts <ckpt-dir> <reference.json>
 *   ckpt-dir must contain config.json + the checkpoint's .safetensors file
 *   (named model.safetensors, or anything — pass its exact path via env
 *   QWEN35_SAFETENSORS_NAME if it's not literally "model.safetensors").
 */
import { readFileSync, existsSync } from "node:fs";
import * as tf from "@tensorflow/tfjs";
import { loadQwen35, normalizeQwen35Config, type Qwen35HfConfig } from "./qwen35-loader.ts";
import { openLocalSafetensors } from "../toolkit/safetensors-reader.ts";
import { compareLogits } from "../toolkit/parity.ts";

async function main() {
  const [ckptDir, referencePath] = process.argv.slice(2);
  if (!ckptDir || !referencePath) {
    console.error("usage: node verify-parity.ts <ckpt-dir> <reference.json>");
    process.exit(1);
  }

  await tf.setBackend("cpu");
  await tf.ready();

  const rawCfg = JSON.parse(readFileSync(`${ckptDir}/config.json`, "utf8")) as { text_config?: Qwen35HfConfig } & Qwen35HfConfig;
  const hfCfg = rawCfg.text_config ?? rawCfg;
  const cfg = normalizeQwen35Config(hfCfg);

  const shardName = process.env.QWEN35_SAFETENSORS_NAME
    ?? (existsSync(`${ckptDir}/model.safetensors`) ? "model.safetensors" : "model.safetensors-00001-of-00001.safetensors");
  const reader = openLocalSafetensors(`${ckptDir}/${shardName}`);
  console.log(`loading ${cfg.numLayers} layers (${cfg.layerTypes.filter((t) => t === "attention").length} attn, ${cfg.layerTypes.filter((t) => t === "linear").length} linear_attn)...`);
  const model = await loadQwen35(cfg, reader);
  reader.close();
  console.log(`loaded.`);

  const ref = JSON.parse(readFileSync(referencePath, "utf8")) as {
    repo: string;
    prompt: string;
    input_ids: number[];
    logits: number[];
  };
  console.log(`prompt: ${JSON.stringify(ref.prompt)}, ${ref.input_ids.length} tokens`);

  const ids = tf.tensor2d([ref.input_ids], [1, ref.input_ids.length], "int32");
  const hidden = model.forwardHidden(ids);
  const logitsT = model.lastLogits(hidden);
  const engineLogits = Array.from(await logitsT.data());
  ids.dispose();
  hidden.dispose();
  logitsT.dispose();
  model.dispose();

  const cmp = compareLogits(engineLogits, ref.logits);
  console.log(JSON.stringify(cmp, null, 2));
  if (!cmp.pass) {
    console.error("FORWARD-PARITY FAILED");
    process.exit(1);
  }
  console.log("FORWARD-PARITY PASSED");
}

main();
