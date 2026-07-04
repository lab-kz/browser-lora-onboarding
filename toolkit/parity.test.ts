import { describe, expect, it } from "vitest";
import { assertSelfParity, compareLogits } from "./parity";

describe("parity harness", () => {
  it("compareLogits: identical vectors pass with cosine 1", () => {
    const a = [1, 5, -2, 3, 0.5];
    const r = compareLogits(a, a);
    expect(r.pass).toBe(true);
    expect(r.argmaxAgree).toBe(true);
    expect(r.top5Agree).toBe(true);
    expect(r.cosine).toBeCloseTo(1, 6);
    expect(r.maxAbsErr).toBe(0);
  });

  it("compareLogits: tiny bf16-scale noise still passes (argmax preserved)", () => {
    const ref = [0.2, 8.0, -1.0, 7.9, 0.1];
    const eng = ref.map((v) => v + (Math.abs(v) * 0.005 + 1e-4)); // ~0.5% + atol
    const r = compareLogits(eng, ref);
    expect(r.pass).toBe(true);
    expect(r.argmaxAgree).toBe(true);
  });

  it("compareLogits: a flipped argmax fails", () => {
    const ref = [0.2, 8.0, -1.0, 7.0, 0.1];
    const eng = [0.2, 7.0, -1.0, 8.0, 0.1]; // argmax moved 1 -> 3
    const r = compareLogits(eng, ref);
    expect(r.argmaxAgree).toBe(false);
    expect(r.pass).toBe(false);
  });

  it("compareLogits: large elementwise error fails even if argmax agrees", () => {
    const ref = [0.2, 8.0, -1.0, 3.0, 0.1];
    const eng = [5.0, 8.5, 4.0, 3.0, 5.0]; // argmax still index 1, but way off
    const r = compareLogits(eng, ref);
    expect(r.argmaxAgree).toBe(true);
    expect(r.pass).toBe(false); // elementwise tolerance catches it
  });

  it("assertSelfParity: identical sequences pass, divergent throw", () => {
    expect(() => assertSelfParity([10, 11, 12], [10, 11, 12])).not.toThrow();
    expect(() => assertSelfParity([10, 11, 12], [10, 11, 99])).toThrow(/self-parity FAILED/);
  });
});
