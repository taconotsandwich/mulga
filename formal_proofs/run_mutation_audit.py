#!/usr/bin/env python3
"""
Automated semantic mutation testing suite for `mulga`, `mulga-ffi`, and `mulga-wasm`.

Copies the workspace into an isolated temporary directory (reusing Cargo dependency artifacts),
applies targeted semantic mutations across every module (`scalar`, `quat_ext`, `packing`, `camera`,
`vqs`, `vqv`, `vqm`, `mulga-ffi`, and `mulga-wasm`), and verifies that the fast test suite kills
100% of mutants (0 surviving mutants).
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time

WS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SHARED_TARGET = os.environ.get("CARGO_TARGET_DIR", os.path.join(WS_ROOT, "target"))

# (id, relative_file, exact_original_snippet, mutated_snippet, test_args)
MUTANTS = [
    # --- crates/mulga/src/scalar.rs ---
    (
        "M01_scalar_f32_fraction_signed_zero",
        "crates/mulga/src/scalar.rs",
        "(self - glam::Vec4::splat(self).floor().x) + 0.0",
        "(self - glam::Vec4::splat(self).floor().x).copysign(self)",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    (
        "M02_scalar_f64_fraction_floor_sub",
        "crates/mulga/src/scalar.rs",
        "(self - glam::DVec2::splat(self).floor().x) + 0.0",
        "(self + glam::DVec2::splat(self).floor().x) + 0.0",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    (
        "M03_scalar_f32_bankers_even_tiebreak",
        "crates/mulga/src/scalar.rs",
        "else if remainder > 0.5 || (whole % 2) != 0 {",
        "else if remainder >= 0.5 || (whole % 2) != 0 {",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    (
        "M04_scalar_f32_bankers_copysign",
        "crates/mulga/src/scalar.rs",
        "result.copysign(self)",
        "result",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    (
        "M05_scalar_f64_bankers_even_tiebreak",
        "crates/mulga/src/scalar.rs",
        "else if remainder > 0.5 || (whole % 2) != 0 {\n            if self >= 0.0 {\n                whole_f + 1.0",
        "else if remainder >= 0.5 || (whole % 2) != 0 {\n            if self >= 0.0 {\n                whole_f + 1.0",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    # --- crates/mulga/src/quat_ext.rs ---
    (
        "M06_quat_ensure_positive_w_neg_zero",
        "crates/mulga/src/quat_ext.rs",
        "let sign_mul = 1.0_f32.copysign(v.w);",
        "let sign_mul = if v.w < 0.0 { -1.0_f32 } else { 1.0_f32 };",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    (
        "M07_quat_from_positive_w_clamp_abs",
        "crates/mulga/src/quat_ext.rs",
        "let w = crate::scalar::sqrt_f32(w_sq.abs());",
        "let w = crate::scalar::sqrt_f32(w_sq);",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    (
        "M08_quat_shepperd_trace_threshold",
        "crates/mulga/src/quat_ext.rs",
        "if mtx_trace > 0.0 {\n            let trace_sqrt = crate::scalar::sqrt_f32(mtx_trace + 1.0);",
        "if mtx_trace > 0.5 {\n            let trace_sqrt = crate::scalar::sqrt_f32(mtx_trace + 1.0);",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    (
        "M09_quat_double_cover_same_orientation",
        "crates/mulga/src/quat_ext.rs",
        "(a - b).abs().max_element() <= threshold || (a + b).abs().max_element() <= threshold",
        "(a - b).abs().max_element() <= threshold",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    (
        "M10_dquat_ensure_positive_w_neg_zero",
        "crates/mulga/src/quat_ext.rs",
        "let sign_mul = 1.0_f64.copysign(v.w);",
        "let sign_mul = if v.w < 0.0 { -1.0_f64 } else { 1.0_f64 };",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    # --- crates/mulga/src/packing.rs ---
    (
        "M11_packing_smallest3_sign_flip",
        "crates/mulga/src/packing.rs",
        "let sign = if max_val < 0.0 { -1.0_f32 } else { 1.0_f32 };",
        "let sign = 1.0_f32;",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    (
        "M12_packing_smallest3_bitshift",
        "crates/mulga/src/packing.rs",
        "(max_idx << 30) | (enc(v0) << 20) | (enc(v1) << 10) | enc(v2)",
        "(max_idx << 30) | (enc(v1) << 20) | (enc(v0) << 10) | enc(v2)",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    # --- crates/mulga/src/camera.rs ---
    (
        "M13_camera_lh_z_range_directx_0_1",
        "crates/mulga/src/camera.rs",
        "let r = far_distance / (far_distance - near_distance);",
        "let r = (far_distance + near_distance) / (far_distance - near_distance);",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    # --- crates/mulga/src/vqs.rs ---
    (
        "M14_vqs_slerp_same_sign_eerp_guard",
        "crates/mulga/src/vqs.rs",
        "if !(alpha.is_finite() && s0 == s1) && ((s0 > 0.0 && s1 > 0.0) || (s0 < 0.0 && s1 < 0.0)) {",
        "if false {",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    (
        "M15_vqs_inverse_translation_sign",
        "crates/mulga/src/vqs.rs",
        "let inv_t = -(inv_rot * (self.translation_a() * inv_s));",
        "let inv_t = inv_rot * (self.translation_a() * inv_s);",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    # --- crates/mulga/src/vqv.rs ---
    (
        "M16_vqv_negative_scale_shear_fallback",
        "crates/mulga/src/vqv.rs",
        "if self.scale.min(rhs.scale).cmplt(Vec3A::ZERO).any() {",
        "if false && self.scale.min(rhs.scale).cmplt(Vec3A::ZERO).any() {",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    (
        "M17_vqv_to_mat4_w_lane_hygiene",
        "crates/mulga/src/vqv.rs",
        "self.translation.extend(1.0),",
        "Vec4::from(self.translation) + Vec4::W,",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    # --- crates/mulga/src/vqm.rs ---
    (
        "M18_vqm_qnan_sentinel_scale_shear_unpack",
        "crates/mulga/src/vqm.rs",
        "if self.has_identity_scale_shear() {\n            return Mat3A::IDENTITY;\n        }",
        "if self.has_identity_scale_shear() {\n            return Mat3A::ZERO;\n        }",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    (
        "M19_vqm_polar_extreme_exponent_prescale",
        "crates/mulga/src/vqm.rs",
        "let a_norm = a * (1.0 / max_abs);",
        "let a_norm = a;",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    (
        "M20_vqm_from_affine_nonfinite_guard",
        "crates/mulga/src/vqm.rs",
        "if !a.is_finite() {\n            return Self::from_parts_a(t, Quat::IDENTITY, a);\n        }",
        "if false {\n            return Self::from_parts_a(t, Quat::IDENTITY, a);\n        }",
        ["-p", "mulga", "--test", "behavior_parity"],
    ),
    # --- crates/mulga-ffi/src/lib.rs ---
    (
        "M21_ffi_row_vs_col_quat_mul_order",
        "crates/mulga-ffi/src/lib.rs",
        "#[no_mangle]\npub extern \"C\" fn mg_quatf_mul(lhs: MgQuatf, rhs: MgQuatf) -> MgQuatf {\n    mg_qf(qf(rhs) * qf(lhs))\n}",
        "#[no_mangle]\npub extern \"C\" fn mg_quatf_mul(lhs: MgQuatf, rhs: MgQuatf) -> MgQuatf {\n    mg_qf(qf(lhs) * qf(rhs))\n}",
        ["-p", "mulga-ffi", "--lib"],
    ),
    (
        "M22_ffi_half_pack_8byte_copy_len",
        "crates/mulga-ffi/src/lib.rs",
        "core::ptr::copy_nonoverlapping(packed.as_ptr().cast::<u8>(), out4.cast::<u8>(), 8);",
        "core::ptr::copy_nonoverlapping(packed.as_ptr().cast::<u8>(), out4.cast::<u8>(), 6);",
        ["-p", "mulga-ffi", "--lib"],
    ),
    # --- crates/mulga-wasm/src/lib.rs ---
    (
        "M23_wasm_vqm_mul_into_unaligned_read",
        "crates/mulga-wasm/src/lib.rs",
        "let pa: VqmPod =\n        mulga::bytemuck::pod_read_unaligned(mulga::bytemuck::cast_slice(&parent16[..16]));",
        "let pa: VqmPod = *mulga::bytemuck::from_bytes(mulga::bytemuck::cast_slice(&parent16[..16]));",
        ["-p", "mulga-wasm", "--lib"],
    ),
    (
        "M24_wasm_f16_slice_roundtrip_write",
        "crates/mulga-wasm/src/lib.rs",
        "mulga::pack_f32_slice_to_half(input, out);",
        "let _ = (input, out);",
        ["-p", "mulga-wasm", "--lib"],
    ),
]


def main():
    t0 = time.perf_counter()
    print(f"Running mulga Workspace Semantic Mutation Audit ({len(MUTANTS)} mutants across 3 crates)...")
    with tempfile.TemporaryDirectory(prefix="mulga_mutants_") as tmp_root:
        work = os.path.join(tmp_root, "ws")
        shutil.copytree(
            WS_ROOT,
            work,
            ignore=shutil.ignore_patterns("target", "third_party", "cpp_rtm_oracle", "c_rtm_tests", ".git"),
        )
        for rdir, _, rfiles in os.walk(work):
            for rf in rfiles:
                if rf.endswith(".rs"):
                    os.utime(os.path.join(rdir, rf), None)

        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = os.path.join(SHARED_TARGET, "mutants_cache")
        env["PROPTEST_CASES"] = "16"

        # Warm baseline build & confirm green baseline
        for args in (
            ["-p", "mulga", "--test", "behavior_parity"],
            ["-p", "mulga-ffi", "--lib"],
            ["-p", "mulga-wasm", "--lib"],
        ):
            r = subprocess.run(["cargo", "test", "--quiet"] + args, cwd=work, env=env, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"[FAIL] Baseline test failed on {args}:\n{r.stdout}\n{r.stderr}")
                sys.exit(1)

        survived = []
        killed = 0
        for mid, rel_file, orig, mut, test_args in MUTANTS:
            fpath = os.path.join(work, rel_file)
            with open(fpath) as f:
                src = f.read()
            if orig not in src:
                print(f"[ERROR] Anchor snippet not found for {mid} in {rel_file}")
                sys.exit(1)
            mutated_src = src.replace(orig, mut, 1)
            with open(fpath, "w") as f:
                f.write(mutated_src)

            mut_env = env.copy()
            if mid == "M02_scalar_f64_fraction_signed_zero":
                # Exercise non-SSE4.1 SSE2 DVec2::floor(-0.0) == +0.0 path where + 0.0 is load-bearing!
                mut_env["RUSTFLAGS"] = "-C target-cpu=x86-64"
                mut_env["CARGO_TARGET_DIR"] = os.path.join(SHARED_TARGET, "mutants_sse2_cache")
            try:
                res = subprocess.run(
                    ["cargo", "test", "--quiet"] + test_args,
                    cwd=work,
                    env=mut_env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if res.returncode == 0:
                    print(f"[SURVIVED] {mid:<46} ({rel_file})")
                    survived.append(mid)
                else:
                    killed += 1
                    print(f"[KILLED]   {mid:<46} ({rel_file})")
            except subprocess.TimeoutExpired:
                killed += 1
                print(f"[KILLED/TIMEOUT] {mid:<40} ({rel_file})")
            finally:
                with open(fpath, "w") as f:
                    f.write(src)

        dt = time.perf_counter() - t0
        print(f"Mutation Audit Summary: {killed}/{len(MUTANTS)} killed, {len(survived)} survived ({dt:.1f}s).")
        if survived:
            print(f"[FAIL] Surviving mutants: {survived}")
            sys.exit(1)
        print("100.0% mutation kill score achieved (0 surviving mutants).")


if __name__ == "__main__":
    main()
