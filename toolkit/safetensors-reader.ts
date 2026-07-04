/**
 * Real local-file safetensors reader — implements the `TensorReader` shape
 * that `lfm2-loader.ts` (and any future model loader) expects, backed by an
 * actual downloaded `model.safetensors` instead of the mock reader used in
 * unit tests. Node-only (uses `fs`); this is the one piece a browser build
 * doesn't need (the browser reads via OPFS + fetch Range requests instead).
 *
 * Handles the two dtypes real checkpoints show up in: F32 (copy) and BF16
 * (widen to F32 by shifting each 16-bit value into the top half of a u32 and
 * reinterpreting — bf16 IS the top 16 bits of an f32, so this is exact, not
 * an approximation).
 */
import { openSync, readSync, closeSync, fstatSync } from "node:fs";

interface TensorMeta {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

export interface LocalTensorReader {
  index: { tensors: Map<string, TensorMeta> };
  read(name: string): Promise<{ data: Float32Array; shape: number[] }>;
  close(): void;
}

function bf16BufToF32(buf: Buffer, count: number): Float32Array {
  const out = new Float32Array(count);
  const u32 = new Uint32Array(1);
  const u32view = new Uint8Array(u32.buffer);
  for (let i = 0; i < count; i++) {
    const hi = buf.readUInt16LE(i * 2);
    // bf16 bit pattern occupies the upper 16 bits of an f32.
    u32[0] = hi << 16;
    out[i] = new Float32Array(u32.buffer)[0]!;
  }
  void u32view;
  return out;
}

export function openLocalSafetensors(path: string): LocalTensorReader {
  const fd = openSync(path, "r");
  const size = fstatSync(fd).size;

  const lenBuf = Buffer.alloc(8);
  readSync(fd, lenBuf, 0, 8, 0);
  const headerLen = Number(lenBuf.readBigUInt64LE(0));
  if (headerLen <= 0 || headerLen > size) throw new Error(`bad safetensors header length ${headerLen}`);

  const headerBuf = Buffer.alloc(headerLen);
  readSync(fd, headerBuf, 0, headerLen, 8);
  const header = JSON.parse(headerBuf.toString("utf8")) as Record<string, TensorMeta | undefined>;
  const dataStart = 8 + headerLen;

  const tensors = new Map<string, TensorMeta>();
  for (const [name, meta] of Object.entries(header)) {
    if (name === "__metadata__" || !meta) continue;
    tensors.set(name, meta);
  }

  return {
    index: { tensors },
    async read(name: string) {
      const meta = tensors.get(name);
      if (!meta) throw new Error(`tensor not found: ${name}`);
      const [start, end] = meta.data_offsets;
      const byteLen = end - start;
      const buf = Buffer.alloc(byteLen);
      readSync(fd, buf, 0, byteLen, dataStart + start);
      const count = meta.shape.reduce((a, b) => a * b, 1);
      let data: Float32Array;
      if (meta.dtype === "F32") {
        data = new Float32Array(buf.buffer, buf.byteOffset, count).slice();
      } else if (meta.dtype === "BF16") {
        data = bf16BufToF32(buf, count);
      } else {
        throw new Error(`unsupported dtype ${meta.dtype} for tensor ${name}`);
      }
      return { data, shape: meta.shape };
    },
    close() {
      closeSync(fd);
    },
  };
}
