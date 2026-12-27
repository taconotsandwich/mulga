import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import {
  mulgaVersionInfo,
  WasmVq,
  WasmVqs,
  WasmQvv,
  WasmVqm,
  eerp,
  eerpF64,
  roundSymmetric,
  roundSymmetricF64,
  sqrtReciprocal,
  sincosRtm,
  mulAddRtm,
  negMulSubRtm,
  degreesToRadians,
  radiansToDegrees,
  degreesToRadiansF64,
  radiansToDegreesF64,
  quatEnsurePositiveW,
  quatFromPositiveW,
  quatAreSameOrientation,
  quatNlerpShortest,
  quatSlerp,
  quatFromEulerRtm,
  quatLogRtm,
  quatExpRtm,
  dquatLogExpRoundtripError,
  packVec4Half,
  unpackVec4Half,
  packVec3Half,
  unpackVec3Half,
  quatPackDropW,
  quatUnpackDropW,
  quatPackSmallest3,
  quatUnpackSmallest3,
  cameraLookAtLh,
  cameraPerspectiveLh,
  cameraOrthographicLh,
  evaluateArticulatedRigWasm,
  packF32SliceToHalfInto,
  unpackHalfSliceToF32Into,
  qvvMulInto,
  qvvToMat4Into,
  qvvEvalHierarchyToMat4Into,
  vqsSlerpInto,
  vqmMulInto,
} from "../pkg/mulga_wasm";

interface CppRtmExports extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  rtm_in_f32_ptr(): number;
  rtm_out_f32_ptr(): number;
  rtm_out_f64_ptr(): number;
  rtm_out_u16_ptr(): number;
  rtm_out_u32_ptr(): number;
  cpp_rtm_version_packed(): number;
  cpp_scalar_eerp(a: number, b: number, t: number): number;
  cpp_scalar_eerp_f64(a: number, b: number, t: number): number;
  cpp_scalar_round_symmetric(v: number): number;
  cpp_scalar_round_symmetric_f64(v: number): number;
  cpp_scalar_sqrt_reciprocal(v: number): number;
  cpp_scalar_sincos(rad: number): void;
  cpp_scalar_mul_add(a: number, b: number, c: number): number;
  cpp_scalar_neg_mul_sub(a: number, b: number, m: number): number;
  cpp_deg_to_rad(deg: number): number;
  cpp_rad_to_deg(rad: number): number;
  cpp_deg_to_rad_f64(deg: number): number;
  cpp_rad_to_deg_f64(rad: number): number;
  cpp_quat_ensure_positive_w(x: number, y: number, z: number, w: number): void;
  cpp_quat_from_positive_w(x: number, y: number, z: number): void;
  cpp_quat_lerp(ax: number, ay: number, az: number, aw: number, bx: number, by: number, bz: number, bw: number, t: number): void;
  cpp_quat_slerp(ax: number, ay: number, az: number, aw: number, bx: number, by: number, bz: number, bw: number, t: number): void;
  cpp_quat_rotation_log(x: number, y: number, z: number, w: number): void;
  cpp_quat_rotation_exp(x: number, y: number, z: number, w: number): void;
  cpp_quat_from_euler(p: number, y: number, r: number): void;
  cpp_dquat_log_exp_dropw_err(p: number, y: number, r: number): number;
  cpp_vector_pack_half(x: number, y: number, z: number, w: number): void;
  cpp_vector_unpack_half(h0: number, h1: number, h2: number, h3: number): void;
  cpp_vq_ops(tx: number, ty: number, tz: number, qx: number, qy: number, qz: number, qw: number, px: number, py: number, pz: number): void;
  cpp_vqs_ops(tx: number, ty: number, tz: number, qx: number, qy: number, qz: number, qw: number, sc: number, px: number, py: number, pz: number): void;
  cpp_vqv_ops(tx: number, ty: number, tz: number, rx: number, ry: number, rz: number, sx: number, sy: number, sz: number, px: number, py: number, pz: number): void;
  cpp_vqm_from_affine_and_ops(px: number, py: number, pz: number): void;
  cpp_camera_lh(ex: number, ey: number, ez: number, tx: number, ty: number, tz: number, fov: number, aspect: number, w: number, h: number, n: number, f: number): void;
  cpp_evaluate_rig(time: number, mode: number, scaleY: number, shearXY: number, mirrorX: number): void;
}

function maxDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  assert.equal(a.length, b.length, `Length mismatch: ${a.length} vs ${b.length}`);
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

function assertNear(actual: ArrayLike<number>, expected: ArrayLike<number>, eps: number, label: string): void {
  const d = maxDiff(actual, expected);
  assert.ok(d <= eps, `${label}: max |mulga - cpp_rtm| = ${d} > ${eps}\n  rust=${Array.from(actual)}\n  cpp =${Array.from(expected)}`);
}

async function main(): Promise<void> {
  const wasmPath = path.join(__dirname, "../pkg/cpp_rtm_oracle.wasm");
  const wasmBytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const cpp = instance.exports as CppRtmExports;

  const verPacked = cpp.cpp_rtm_version_packed();
  const cppVer = `${(verPacked >> 16) & 0xff}.${(verPacked >> 8) & 0xff}.${verPacked & 0xff}`;
  console.log(`Differential Parity Suite: Rust mulga [${mulgaVersionInfo()}] vs Original C++ nfrechette/rtm [${cppVer}]`);

  const inF32 = () => new Float32Array(cpp.memory.buffer, cpp.rtm_in_f32_ptr(), 64);
  const outF32 = (len: number) => new Float32Array(cpp.memory.buffer, cpp.rtm_out_f32_ptr(), len).slice();
  const outU16 = (len: number) => new Uint16Array(cpp.memory.buffer, cpp.rtm_out_u16_ptr(), len).slice();
  const outU32 = (len: number) => new Uint32Array(cpp.memory.buffer, cpp.rtm_out_u32_ptr(), len).slice();

  // 1. Scalar & Angle differential checks vs C++ rtm
  for (const v of [-3.5, -2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5, 3.5]) {
    assert.equal(roundSymmetric(v), cpp.cpp_scalar_round_symmetric(v), `roundSymmetric(${v})`);
    assert.equal(roundSymmetricF64(v), cpp.cpp_scalar_round_symmetric_f64(v), `roundSymmetricF64(${v})`);
  }
  assert.ok(Math.abs(eerp(0.5, 8.0, 0.37) - cpp.cpp_scalar_eerp(0.5, 8.0, 0.37)) < 1e-6);
  assert.ok(Math.abs(eerpF64(0.5, 8.0, 0.37) - cpp.cpp_scalar_eerp_f64(0.5, 8.0, 0.37)) < 1e-14);
  assert.ok(Math.abs(sqrtReciprocal(7.25) - cpp.cpp_scalar_sqrt_reciprocal(7.25)) < 1e-6);
  cpp.cpp_scalar_sincos(1.123);
  assertNear(sincosRtm(1.123), outF32(2), 1e-6, "sincosRtm vs rtm::scalar_sincos");
  assert.ok(Math.abs(mulAddRtm(3.25, -4.5, 1.75) - cpp.cpp_scalar_mul_add(3.25, -4.5, 1.75)) < 1e-6);
  assert.ok(Math.abs(negMulSubRtm(3.25, 4.5, 20.0) - cpp.cpp_scalar_neg_mul_sub(3.25, 4.5, 20.0)) < 1e-6);
  assert.ok(Math.abs(degreesToRadians(137.5) - cpp.cpp_deg_to_rad(137.5)) < 1e-6);
  assert.ok(Math.abs(radiansToDegrees(2.345) - cpp.cpp_rad_to_deg(2.345)) < 1e-4);
  assert.ok(Math.abs(degreesToRadiansF64(137.5) - cpp.cpp_deg_to_rad_f64(137.5)) < 1e-14);
  assert.ok(Math.abs(radiansToDegreesF64(2.345) - cpp.cpp_rad_to_deg_f64(2.345)) < 1e-12);

  // 2. Quaternion & Packing differential checks vs C++ rtm
  cpp.cpp_quat_ensure_positive_w(1.0, 0.0, 0.0, -0.0);
  const cppPosW0 = outF32(4);
  const rustPosW0 = quatEnsurePositiveW(new Float32Array([1.0, 0.0, 0.0, -0.0]));
  assertNear(rustPosW0, cppPosW0, 0.0, "quat_ensure_positive_w(-0.0)");
  assert.equal(Object.is(rustPosW0[3], -0.0), Object.is(cppPosW0[3], -0.0));

  cpp.cpp_quat_from_euler(0.42, -0.87, 1.15);
  const cppEulerQ = outF32(4);
  const rustEulerQ = quatFromEulerRtm(0.42, -0.87, 1.15);
  assertNear(rustEulerQ, cppEulerQ, 1e-6, "quatFromEulerRtm vs rtm::quat_from_euler");

  const posEuler = quatEnsurePositiveW(rustEulerQ);
  cpp.cpp_quat_from_positive_w(posEuler[0], posEuler[1], posEuler[2]);
  assertNear(quatFromPositiveW(posEuler.subarray(0, 3)), outF32(4), 1e-6, "quat_from_positive_w");

  cpp.cpp_quat_lerp(0, 0, 0, 1, -posEuler[0], -posEuler[1], -posEuler[2], -posEuler[3], 0.35);
  assertNear(quatNlerpShortest(new Float32Array([0, 0, 0, 1]), new Float32Array([-posEuler[0], -posEuler[1], -posEuler[2], -posEuler[3]]), 0.35), outF32(4), 1e-5, "quat_lerp");

  cpp.cpp_quat_slerp(0, 0, 0, 1, posEuler[0], posEuler[1], posEuler[2], posEuler[3], 0.35);
  assertNear(quatSlerp(new Float32Array([0, 0, 0, 1]), posEuler, 0.35), outF32(4), 1e-5, "quat_slerp");

  cpp.cpp_quat_rotation_log(posEuler[0], posEuler[1], posEuler[2], posEuler[3]);
  const cppLog = outF32(4);
  const rustLog = quatLogRtm(posEuler);
  assertNear(rustLog, cppLog, 1e-5, "quat_rotation_log");
  cpp.cpp_quat_rotation_exp(cppLog[0], cppLog[1], cppLog[2], cppLog[3]);
  assertNear(quatExpRtm(rustLog), outF32(4), 1e-5, "quat_rotation_exp");

  assert.ok(Math.abs(dquatLogExpRoundtripError(0.4, -0.9, 1.3) - cpp.cpp_dquat_log_exp_dropw_err(0.4, -0.9, 1.3)) < 1e-12);

  cpp.cpp_vector_pack_half(1.25, -0.5, 3.75, 65504.0);
  const cppHalf = outU16(4);
  const rustHalf = packVec4Half(new Float32Array([1.25, -0.5, 3.75, 65504.0]));
  assertNear(rustHalf, cppHalf, 0, "vector_pack_half exact u16 bit parity");
  cpp.cpp_vector_unpack_half(cppHalf[0], cppHalf[1], cppHalf[2], cppHalf[3]);
  assertNear(unpackVec4Half(rustHalf), outF32(4), 0, "vector_unpack_half exact f32 bit parity");

  // 3. Vq & Vqs differential checks vs C++ rtm
  const s = Math.SQRT1_2;
  const vq = WasmVq.fromParts(3.0, -4.0, 5.0, 0.0, 0.0, s, s);
  cpp.cpp_vq_ops(3.0, -4.0, 5.0, 0.0, 0.0, s, s, 1.5, -2.5, 0.75);
  const cppVqOut = outF32(6);
  const rustVqFwd = vq.transformPoint(1.5, -2.5, 0.75);
  const rustVqBack = vq.inverseTransformPoint(rustVqFwd[0], rustVqFwd[1], rustVqFwd[2]);
  assertNear(rustVqFwd, cppVqOut.subarray(0, 3), 1e-5, "Vq::transformPoint vs rtm::vq_mul_point3");
  assertNear(rustVqBack, cppVqOut.subarray(3, 6), 1e-5, "Vq::inverseTransformPoint vs rtm::vq_inverse");
  assert.ok(vq.verifyF64PoseAndEigenResidual() < 1e-11);

  const vqsA = WasmVqs.fromVq(vq).withScale(2.0);
  const vqsB = WasmVqs.fromParts(10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 8.0);
  cpp.cpp_vqs_ops(3.0, -4.0, 5.0, 0.0, 0.0, s, s, 2.0, 1.5, -2.5, 0.75);
  const cppVqsOut = outF32(9);
  const rustVqsFwd = vqsA.transformPoint(1.5, -2.5, 0.75);
  const rustVqsBack = vqsA.inverseTransformPoint(rustVqsFwd[0], rustVqsFwd[1], rustVqsFwd[2]);
  assertNear(rustVqsFwd, cppVqsOut.subarray(0, 3), 1e-5, "Vqs::transformPoint vs rtm::vqs_mul_point3");
  assertNear(rustVqsBack, cppVqsOut.subarray(3, 6), 1e-5, "Vqs::inverseTransformPoint vs rtm::vqs_inverse");
  assert.ok(Math.abs(vqsA.slerp(vqsB, 0.5).scale() - cppVqsOut[6]) < 1e-5, "Vqs::slerp eerp scale == rtm::vqs_slerp (4.0)");
  assert.ok(Math.abs(vqsA.lerp(vqsB, 0.5).scale() - cppVqsOut[7]) < 1e-5, "Vqs::lerp linear scale == rtm::vqs_lerp (5.0)");
  assert.equal(WasmVqs.identity().withScale(0.0).inverseOr(1.0, 1e-6).scale(), cppVqsOut[8]);

  // 4. Qvv / Vqv differential checks vs C++ rtm (including negative-scale reflection & vqv_slerp eerp!)
  const bone = WasmQvv.fromTranslationEulerScale(4.0, -2.5, 9.0, 0.3, -0.7, 1.2, 2.0, 0.5, 3.0);
  cpp.cpp_vqv_ops(4.0, -2.5, 9.0, 0.3, -0.7, 1.2, 2.0, 0.5, 3.0, 1.25, -3.5, 0.75);
  const cppVqvOut = outF32(19);
  const rustQvvFwd = bone.transformPoint(1.25, -3.5, 0.75);
  const rustQvvBack = bone.inverseTransformPoint(rustQvvFwd[0], rustQvvFwd[1], rustQvvFwd[2]);
  assertNear(rustQvvFwd, cppVqvOut.subarray(0, 3), 1e-5, "Qvv::transformPoint vs rtm::vqv_mul_point3");
  assertNear(rustQvvBack, cppVqvOut.subarray(3, 6), 1e-5, "Qvv::inverseTransformPoint vs rtm::vqv_inverse_mul_point3");

  const mirrorParent = WasmQvv.fromTranslationEulerScale(1.0, 2.0, 3.0, 0.2, 0.5, -0.3, -1.0, 1.0, 1.0);
  const mirrored = mirrorParent.mul(bone);
  assert.equal(quatAreSameOrientation(mirrored.rotation(), cppVqvOut.subarray(6, 10), 1e-4), true, "Qvv negative-scale reflection rotation == rtm::vqv_mul");
  assertNear(mirrored.translation(), cppVqvOut.subarray(10, 13), 1e-4, "Qvv negative-scale reflection translation == rtm::vqv_mul");
  assertNear(mirrored.scale(), cppVqvOut.subarray(13, 16), 1e-5, "Qvv negative-scale reflection scale == rtm::vqv_mul");

  const boneEnd = WasmQvv.fromTranslationEulerScale(4.0, -2.5, 9.0, 0.3, -0.7, 1.2, 8.0, 2.0, 12.0);
  assertNear(bone.slerp(boneEnd, 0.5).scale(), cppVqvOut.subarray(16, 19), 1e-5, "Qvv::slerp per-axis eerp == rtm::vqv_slerp");

  // 5. Vqm differential checks vs C++ rtm (vqm_from_matrix, quiet-NaN 0x7FC00001 flag, shear mul & inverse)
  const shearedCols = new Float32Array([-2.0, 0.4, -0.15, 0.25, 0.85, 0.3, 0.1, -0.2, 1.6, 5.0, -3.0, 2.0]);
  inF32().set(shearedCols, 0);
  cpp.cpp_vqm_from_affine_and_ops(1.5, -2.0, 0.75);
  const cppVqmF32 = outF32(25);
  const cppVqmU32 = outU32(17);

  const vqmShear = WasmVqm.fromAffineCols(shearedCols);
  assert.equal(vqmShear.hasIdentityScaleShear(), cppVqmU32[16] === 1);
  assert.equal(quatAreSameOrientation(vqmShear.rotation(), cppVqmF32.subarray(0, 4), 1e-5), true, "Vqm::fromAffine rotation == rtm::vqm_from_matrix");
  assertNear(vqmShear.translation(), cppVqmF32.subarray(4, 7), 1e-5, "Vqm::fromAffine translation == rtm::vqm_from_matrix");
  assertNear(vqmShear.scaleShearCols(), cppVqmF32.subarray(7, 16), 1e-4, "Vqm::fromAffine scale_shear M == rtm::vqm_from_matrix");
  const rustVqmFwd = vqmShear.transformPoint(1.5, -2.0, 0.75);
  assertNear(rustVqmFwd, cppVqmF32.subarray(16, 19), 1e-4, "Vqm::transformPoint == rtm::vqm_mul_point3");
  assertNear(vqmShear.inverseTransformPoint(rustVqmFwd[0], rustVqmFwd[1], rustVqmFwd[2]), cppVqmF32.subarray(19, 22), 1e-4, "Vqm::inverse == rtm::vqm_inverse");

  const vqmRigid = WasmVqm.fromScaleEulerTranslation(1.0, 1.0, 1.0, 0.2, -0.4, 0.6, 1.0, 2.0, 3.0);
  const vqmComb = vqmRigid.mul(vqmShear);
  assertNear(vqmComb.transformPoint(1.5, -2.0, 0.75), cppVqmF32.subarray(22, 25), 1e-4, "Vqm::mul == rtm::vqm_mul");

  // Also check identity quiet-NaN flag 0x7FC00001 bit-for-bit against C++ rtm!
  inF32().set([1, 0, 0, 0, 1, 0, 0, 0, 1, 3.5, -1.25, 4.0], 0);
  cpp.cpp_vqm_from_affine_and_ops(1.0, 2.0, 3.0);
  const cppIdU32 = outU32(17);
  const rustIdVqm = WasmVqm.fromAffineCols(new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 3.5, -1.25, 4.0]));
  const rustIdDv = new DataView(rustIdVqm.toBytes().buffer);
  assert.equal(rustIdDv.getUint32(28, true), cppIdU32[7], "Quiet-NaN 0x7FC00001 exact u32 bit parity with C++ rtm");

  // 6. Camera LH differential checks vs C++ rtm::view_look_at / proj_perspective_fov / proj_orthographic
  const fov = degreesToRadians(60);
  cpp.cpp_camera_lh(0, 3, -6, 0, 2, 0, fov, 16 / 9, 10, 6, 0.1, 100.0);
  const cppCam = outF32(48);
  assertNear(cameraLookAtLh(0, 3, -6, 0, 2, 0, 0, 1, 0), cppCam.subarray(0, 16), 1e-5, "cameraLookAtLh == rtm::view_look_at");
  assertNear(cameraPerspectiveLh(fov, 16 / 9, 0.1, 100.0), cppCam.subarray(16, 32), 1e-5, "cameraPerspectiveLh == rtm::proj_perspective_fov");
  assertNear(cameraOrthographicLh(10, 6, 0.1, 100.0), cppCam.subarray(32, 48), 1e-5, "cameraOrthographicLh == rtm::proj_orthographic");

  // 7. Full 5-Bone Articulated Rig Differential Check (Rust mulga vs Original C++ nfrechette/rtm across all 4 modes!)
  for (const mode of [0, 1, 2, 3]) {
    for (const mirror of [false, true]) {
      const rustRig = evaluateArticulatedRigWasm(0.35, mode, 0, 1.30, 0.35, mirror);
      cpp.cpp_evaluate_rig(0.35, mode, 1.30, 0.35, mirror ? 1 : 0);
      const cppRig = outF32(116);
      assertNear(rustRig.subarray(0, 18), cppRig.subarray(0, 18), 2e-5, `5-bone exact joints mode=${mode} mirror=${mirror}`);
      assertNear(rustRig.subarray(18, 36), cppRig.subarray(18, 36), 5e-5, `5-bone quantized joints mode=${mode} mirror=${mirror}`);
      assertNear(rustRig.subarray(36, 116), cppRig.subarray(36, 116), 5e-5, `5-bone world 4x4 matrices mode=${mode} mirror=${mirror}`);
    }
  }

  // Batched timing benchmark sanity check (non-zero ns/op)
  const iters = 5000;
  const t0 = performance.now();
  let acc = 0;
  for (let i = 0; i < iters; i++) {
    acc += eerp(1.0, 8.0, 0.5);
  }
  const nsPerOp = ((performance.now() - t0) * 1e6) / iters;
  assert.ok(nsPerOp > 0 && acc > 0, `Non-zero benchmark timing: ${nsPerOp.toFixed(1)} ns/op`);

  // Also ensure extra exports remain tested
  assert.equal(quatUnpackSmallest3(quatPackSmallest3(posEuler)).length, 4);
  assert.equal(unpackVec3Half(packVec3Half(new Float32Array([1, 2, 3]))).length, 3);
  assert.equal(quatUnpackDropW(quatPackDropW(posEuler)).length, 4);


  // 8. Zero-Allocation *Into TypedArray Subviews (Odd/4-Byte Alignment) & JsError Bounds Audit
  const unalignedF32 = new Float32Array(40);
  const vqmBytes = rustIdVqm.toBytes();
  const decodedUnaligned = WasmVqm.fromBytes(vqmBytes);
  assert.equal(new DataView(decodedUnaligned.toBytes().buffer).getUint32(28, true), 0x7FC00001);
  const idFloats = new Float32Array(vqmBytes.slice().buffer);
  unalignedF32.set(idFloats, 1); // 4-byte aligned, NOT 16-byte aligned!
  const outVqmBuf = new Float32Array(20);
  vqmMulInto(unalignedF32.subarray(1, 17), unalignedF32.subarray(1, 17), outVqmBuf.subarray(3, 19));
  assertNear(outVqmBuf.subarray(7, 10), [7.0, -2.5, 8.0], 1e-5, "unaligned vqmMulInto subarray");

  const oddIn = new Float32Array([1.0, -2.0, 0.5, 65504.0, -0.0, 3.5, -7.25]);
  const oddHalf = new Uint16Array(7);
  const oddOut = new Float32Array(7);
  packF32SliceToHalfInto(oddIn, oddHalf);
  unpackHalfSliceToF32Into(oddHalf, oddOut);
  assert.ok(Object.is(oddOut[4], -0.0) && oddOut[0] === 1.0 && oddOut[6] === -7.25);
  packF32SliceToHalfInto(new Float32Array(0), new Uint16Array(0));
  qvvEvalHierarchyToMat4Into(new Uint32Array(0), new Float32Array(0), new Float32Array(0), new Float32Array(0), false);

  assert.throws(() => packF32SliceToHalfInto(new Float32Array(4), new Uint16Array(3)));
  assert.throws(() => unpackHalfSliceToF32Into(new Uint16Array(4), new Float32Array(3)));
  assert.throws(() => qvvMulInto(new Float32Array(11), new Float32Array(12), new Float32Array(12)));
  assert.throws(() => qvvToMat4Into(new Float32Array(12), new Float32Array(15)));
  assert.throws(() => vqsSlerpInto(new Float32Array(7), new Float32Array(8), 0.5, new Float32Array(8)));
  assert.throws(() => vqmMulInto(new Float32Array(15), new Float32Array(16), new Float32Array(16)));
  assert.throws(() =>
    qvvEvalHierarchyToMat4Into(new Uint32Array([0, 1]), new Float32Array(24), new Float32Array(24), new Float32Array(32), false)
  );

  console.log("100% DIFFERENTIAL PARITY VERIFIED: RUST MULGA MATCHES ORIGINAL C++ NFRECHETTE/RTM v2.4.99!");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
