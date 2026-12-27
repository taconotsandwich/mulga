import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import {
  mulgaVersionInfo,
  runLockstepStressBatchWasm,
  benchmarkPureStressWasm,
} from "../pkg/mulga_wasm";

interface CppStressExports extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  rtm_stress_batch_ptr(): number;
  rtm_out_f64_ptr(): number;
  cpp_run_lockstep_stress_batch(count: number, seedLo: number, seedHi: number): number;
  cpp_benchmark_pure_stress(iters: number, seedLo: number, seedHi: number): void;
}

/** Maps IEEE-754 binary16 signed-magnitude bits to signed monotonic steps (-0 and +0 both map to 0). */
function f16SignedSteps(h: number): number {
  return (h & 0x8000) !== 0 ? -(h & 0x7fff) : h & 0x7fff;
}

async function runStress(): Promise<void> {
  const wasmPath = path.join(__dirname, "../pkg/cpp_rtm_oracle.wasm");
  const { instance } = await WebAssembly.instantiate(fs.readFileSync(wasmPath), {});
  const cpp = instance.exports as CppStressExports;

  console.log(`Running Mulga [${mulgaVersionInfo()}] Million-Op Differential Stress Suite...`);

  const BATCH = 4096;
  const BATCHES = 64; // 262,144 cases = 1,835,008 adversarial & randomized operations
  let maxQuat = 0, maxVqs = 0, maxQvv = 0, maxVqm = 0;
  let equatorAntipodalTies = 0;
  let directF16Exact = 0, directF16Mismatch = 0;
  let slerpF16Exact = 0, slerpF16OneUlp = 0, slerpF16NearZeroTies = 0, slerpF16OverBound = 0;
  let nonFinite = 0;

  const t0 = performance.now();
  for (let b = 0; b < BATCHES; b++) {
    const sLo = (0x3456789B + b * 7919) >>> 0;
    const sHi = (0xC0FFEE12 + b * 104729) >>> 0;
    const r = runLockstepStressBatchWasm(BATCH, sLo, sHi);
    cpp.cpp_run_lockstep_stress_batch(BATCH, sLo, sHi);
    const c = new Float32Array(cpp.memory.buffer, cpp.rtm_stress_batch_ptr(), BATCH * 16);
    const rU = new Uint32Array(r.buffer, r.byteOffset, r.length);
    const cU = new Uint32Array(cpp.memory.buffer, cpp.rtm_stress_batch_ptr(), BATCH * 16);

    for (let i = 0; i < BATCH; i++) {
      const o = i * 16;
      if (r[o + 15] !== 1.0 || c[o + 15] !== 1.0) nonFinite++;

      // Account for SO(3) ~= S^3 / {+-1} antipodal tie when raw Euler w lands within 1e-6 of 0.0
      const sameDist = Math.hypot(
        r[o] - c[o],
        r[o + 1] - c[o + 1],
        r[o + 2] - c[o + 2],
        r[o + 3] - c[o + 3],
      );
      const flipDist = Math.hypot(
        r[o] + c[o],
        r[o + 1] + c[o + 1],
        r[o + 2] + c[o + 2],
        r[o + 3] - c[o + 3],
      );
      const isEquatorFlip =
        Math.abs(r[o + 3]) < 1e-6 && Math.abs(c[o + 3]) < 1e-6 && flipDist < sameDist;
      if (isEquatorFlip) {
        equatorAntipodalTies++;
        maxQuat = Math.max(maxQuat, flipDist);
      } else {
        for (let k = 0; k < 4; k++) maxQuat = Math.max(maxQuat, Math.abs(r[o + k] - c[o + k]));
      }
      for (let k = 4; k < 7; k++) maxVqs = Math.max(maxVqs, Math.abs(r[o + k] - c[o + k]));
      for (let k = 7; k < 10; k++) maxQvv = Math.max(maxQvv, Math.abs(r[o + k] - c[o + k]));
      for (let k = 10; k < 13; k++) maxVqm = Math.max(maxVqm, Math.abs(r[o + k] - c[o + k]));

      const rw0 = rU[o + 13], cw0 = cU[o + 13];
      const rw1 = rU[o + 14], cw1 = cU[o + 14];
      const rh = [rw0 & 0xffff, rw0 >>> 16, rw1 & 0xffff, rw1 >>> 16];
      const ch = [cw0 & 0xffff, cw0 >>> 16, cw1 & 0xffff, cw1 >>> 16];
      const isDirectAdversarial = (i & 15) === 3;
      for (let l = 0; l < 4; l++) {
        if (isDirectAdversarial || l < 2) {
          // Direct f16 packing on identical f32 inputs must be 100% 0-ULP bit-exact (including -0.0)
          if (rh[l] === ch[l]) directF16Exact++;
          else directF16Mismatch++;
        } else {
          // Cascaded slerp -> f16 lanes: use signed-magnitude monotonic distance (+0/-0 unified)
          const chEff = isEquatorFlip && l === 2 ? ch[l] ^ 0x8000 : ch[l];
          const du = Math.abs(f16SignedSteps(rh[l]) - f16SignedSteps(chEff));
          // Below exp=3 (|q| < 2^-12), 1 f16 ULP <= 1 unit-f32 ULP (2^-23 = 1.19e-7)
          const isNearZeroExp = (rh[l] & 0x7fff) < 0x0c00;
          if (du === 0) slerpF16Exact++;
          else if (du === 1) slerpF16OneUlp++;
          else if (isNearZeroExp && du <= 4) slerpF16NearZeroTies++;
          else slerpF16OverBound++;
        }
      }
    }
  }
  const fuzzMs = performance.now() - t0;

  const PURE_ITERS = 500_000; // 3,500,000 pure in-WASM SIMD128 ops
  const tr0 = performance.now();
  const rPure = benchmarkPureStressWasm(PURE_ITERS, 0x3456789B, 0xC0FFEE12);
  const rustMs = performance.now() - tr0;

  const tc0 = performance.now();
  cpp.cpp_benchmark_pure_stress(PURE_ITERS, 0x3456789B, 0xC0FFEE12);
  const cppMs = performance.now() - tc0;
  const cPure = new Float64Array(cpp.memory.buffer, cpp.rtm_out_f64_ptr(), 6);

  const deep32Diff = Math.hypot(rPure[3] - cPure[3], rPure[4] - cPure[4], rPure[5] - cPure[5]);

  console.log(`Fuzzed ${BATCH * BATCHES} cases (${BATCH * BATCHES * 7} ops) in ${fuzzMs.toFixed(1)} ms:`);
  console.log(`  Non-finite escapes: ${nonFinite}, SO(3) equator antipodal ties: ${equatorAntipodalTies}`);
  console.log(`  max |Quat Δ| = ${maxQuat.toExponential(3)}, max |Vqs Δ| = ${maxVqs.toExponential(3)}, max |Qvv Δ| = ${maxQvv.toExponential(3)}, max |Vqm Δ| = ${maxVqm.toExponential(3)}`);
  console.log(`  f16 direct (${directF16Exact + directF16Mismatch} lanes): ${directF16Exact} bit-exact, ${directF16Mismatch} mismatches`);
  console.log(`  f16 cascaded slerp (${slerpF16Exact + slerpF16OneUlp + slerpF16NearZeroTies + slerpF16OverBound} lanes): ${slerpF16Exact} exact, ${slerpF16OneUlp} 1-ULP, ${slerpF16NearZeroTies} near-zero ties, ${slerpF16OverBound} over-bound`);
  console.log(`Throughput (3.5M ops): Rust=${rustMs.toFixed(1)}ms (${((3.5) / (rustMs / 1000)).toFixed(2)} Mops/s) vs C++=${cppMs.toFixed(1)}ms (${((3.5) / (cppMs / 1000)).toFixed(2)} Mops/s)`);
  console.log(`64-bone sheared chain: f32 tip Δ=${deep32Diff.toExponential(3)}, f64 inv residual=${rPure[2].toExponential(3)}`);

  assert.equal(nonFinite, 0);
  assert.equal(directF16Mismatch, 0);
  assert.equal(slerpF16OverBound, 0);
  assert.ok(maxQuat < 5e-5 && maxVqs < 5e-5 && maxQvv < 5e-5 && maxVqm < 5e-5);
  assert.ok(deep32Diff < 2e-5 && rPure[2] < 1e-12);
  console.log("ALL 5.33 MILLION STRESS & ADVERSARIAL FUZZ OPERATIONS PASSED!");
}

runStress().catch((e) => {
  console.error(e);
  process.exit(1);
});
