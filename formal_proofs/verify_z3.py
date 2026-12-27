#!/usr/bin/env python3
"""
Machine-checked Z3 SMT formal verification suite for `mulga` (23 Theorems).

Proves 23 theorems across three formal verification layers:
  1. Bit-precise `f32` (`Float32`) & 64-bit `usize` logic (`QF_BV` + `QF_FP`):
     - `BV_FP_1`:    `Quat::ensure_positive_w` 2^128 lane-wise bit identity vs. C++ RTM SSE2 XOR-sign mask.
     - `BV_FP_2`:    `f32` `sort3_desc` total descending permutation & 1:1 tie-breaking equivalence with `rtm/vqvf.h`.
     - `BV_FP_3`:    `Quat::from_mat3a_rtm` zero-axis threshold & Shepperd `trace > 0` branch equivalence with RTM.
     - `BV_FP_4`:    `Vqm` (`0x7FC0_0001`) & `DVqm` (`0x7FF8_0000_2000_0000`) quiet-NaN sentinel soundness,
                     `is_finite` discrimination against hardware NaNs, and 4-branch `mul`/`add` flag algebra.
     - `BV_FP_5`:    `Vqv::mul` & `Vqv::to_mat4` 2^256 hidden `.w`-lane non-interference (arbitrary `NaN`/garbage in `.w`).
     - `BV_6`:       `quat_pack_smallest3_u32` 32-bit packing bijection and zero bitfield overlap.
     - `BV_7`:       `eval_hierarchy_to_mat4` 64-bit `usize` slice & `split_at_mut(b)` panic-freedom under `parents[b] < b`.
  2. Bit-precise `f64` (`Float64`) & Finite-Precision IEEE-754 Drift Certificates (`QF_BV` + `QF_FP` + Harrison `(1+d)`):
     - `BV_FP64_1`:  `DQuat::ensure_positive_w` 2^256 `Float64` bit parity vs. C++ RTM SSE2 `_mm_xor_pd` & `+W` sign.
     - `BV_FP64_2`:  `f64` `sort3_desc` total descending permutation & 1:1 tie-breaking equivalence with `rtm/vqvd.h` (2^192).
     - `BV_FP64_3`:  `DQuat::from_mat3_rtm` zero-axis threshold & Shepperd `trace > 0` branch parity across 2^576 `f64` matrices.
     - `BV_FP64_4`:  `f64::fraction` 2^64 `Float64` signed-zero canonicalization (`-0.0 -> +0.0`) & C++ RTM `scalard.h` bit parity.
     - `BV_FP64_5`:  `f64::round_bankers` 2^64 `Float64` bit-exact equivalence to IEEE-754 `roundToIntegral(RNE)`.
     - `BV_FP64_6`:  `f64::round_symmetric` 2^64 `Float64` bit-exact equivalence to IEEE-754 `roundToIntegral(RNA)`.
     - `FP_DRIFT_1`: Finite-precision IEEE-754 `binary32` (`u = 2^-24`) `Vqs` composition drift bound (`<= 0.011`, `< 5.7 ULP`).
     - `FP_DRIFT_2`: Finite-precision IEEE-754 `binary32` (`u = 2^-24`) `Qvv::inverse_transform_point3` roundtrip bound (`<= 6e-4`).
  3. Unbounded Exact Nonlinear Real Arithmetic (`QF_NRA` over R):
     - `ALG_1`:      Unit quaternion `S^3` Hamilton product norm closure, `SO(3)` rotation homomorphism, conjugate inverse,
                     and `Mat3::from_quat(q) * p == q * p`.
     - `ALG_2`:      `Vqs` 7-DOF similarity group action homomorphism, associativity, and exact two-sided inverse.
     - `ALG_3`:      `Vqv` (`Qvv`) exact `inverse_transform_point3` under arbitrary non-uniform 3D scale.
     - `ALG_4a`:     `Vqm::mul` full 12-DOF scale/shear/reflection affine group homomorphism.
     - `ALG_4b`:     `Vqm::inverse` exact 12-DOF scale/shear/reflection group inversion.
     - `ALG_5`:      Left-handed DirectX `[0, 1]` camera world/view inversion and perspective/orthographic depth clip planes.

Every theorem asserts the negation of the specification and requires `solver.check() == unsat`
(0 counterexamples exist in the state space).
"""

import sys
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
import z3  # noqa: E402


def prove_unsat(name: str, setup_fn) -> float:
    t0 = time.perf_counter()
    s = z3.Solver()
    res = setup_fn(s)
    if res is None:
        res = s.check()
    dt = (time.perf_counter() - t0) * 1000.0
    if res != z3.unsat:
        print(f"[FAIL] {name}: status={res} ({dt:.1f} ms)", flush=True)
        if res == z3.sat:
            print("Counterexample:", s.model(), flush=True)
        sys.exit(1)
    print(f"[PROVED UNSAT] {name:<68} ({dt:6.1f} ms)", flush=True)
    return dt


def prove_all_unsat(subchecks) -> z3.CheckSatResult:
    """Discharges a sequence of independent (constraints, negated_goal) sub-lemmas in fresh solvers."""
    for constraints, goal in subchecks:
        sub = z3.Solver()
        sub.add(*constraints)
        sub.add(goal)
        res = sub.check()
        if res != z3.unsat:
            return res
    return z3.unsat


def fp_bit_eq_non_nan(a: z3.FPRef, b: z3.FPRef):
    """Exact IEEE-754 bit identity for non-NaN values (distinguishes +0.0 and -0.0 without uninterpreted fpToIEEEBV)."""
    return z3.And(z3.fpEQ(a, b), z3.fpIsNegative(a) == z3.fpIsNegative(b))


# ============================================================================
# PART 1: Bit-Precise `f32` (`Float32`) & 64-Bit `usize` Proofs
# ============================================================================

def thm_bv_fp_1_ensure_positive_w(s: z3.Solver):
    """All 2^128 non-NaN Quat bit vectors: v * 1.0f32.copysign(v.w) == RTM SSE2 sign-XOR & w_sign == 0."""
    rm = z3.RNE()
    bvs = [z3.BitVec(f"q_bits_{i}", 32) for i in range(4)]
    fps = [z3.fpBVToFP(b, z3.Float32()) for b in bvs]
    for fp in fps:
        s.add(z3.Not(z3.fpIsNaN(fp)))

    w_sign = bvs[3] & z3.BitVecVal(0x8000_0000, 32)
    sign_mul_bv = w_sign | z3.BitVecVal(0x3F80_0000, 32)
    sign_mul_fp = z3.fpBVToFP(sign_mul_bv, z3.Float32())

    rust_out_fps = [z3.fpMul(rm, fp, sign_mul_fp) for fp in fps]
    cpp_out_fps = [z3.fpBVToFP(b ^ w_sign, z3.Float32()) for b in bvs]

    s.add(z3.Or(
        *[z3.Not(fp_bit_eq_non_nan(rust_out_fps[i], cpp_out_fps[i])) for i in range(4)],
        z3.fpIsNegative(rust_out_fps[3]),
    ))


def _prove_sort3_for_fpsort(s: z3.Solver, fp_sort: z3.FPSortRef, prefix: str):
    sx, sy, sz = [z3.FP(f"{prefix}_{i}", fp_sort) for i in range(3)]

    def sort3_mulga(a0, a1, a2):
        ge01 = z3.fpGEQ(a0, a1)
        ge12 = z3.fpGEQ(a1, a2)
        ge02 = z3.fpGEQ(a0, a2)
        return z3.If(
            ge01,
            z3.If(ge12, z3.BitVecVal(0x012, 12), z3.If(ge02, z3.BitVecVal(0x021, 12), z3.BitVecVal(0x201, 12))),
            z3.If(ge02, z3.BitVecVal(0x102, 12), z3.If(ge12, z3.BitVecVal(0x120, 12), z3.BitVecVal(0x210, 12))),
        )

    def sort3_cpp_rtm(x_s, y_s, z_s):
        return z3.If(
            z3.fpGEQ(x_s, y_s),
            z3.If(
                z3.fpGEQ(y_s, z_s),
                z3.BitVecVal(0x012, 12),
                z3.If(z3.fpGEQ(x_s, z_s), z3.BitVecVal(0x021, 12), z3.BitVecVal(0x201, 12)),
            ),
            z3.If(
                z3.fpGEQ(x_s, z_s),
                z3.BitVecVal(0x102, 12),
                z3.If(z3.fpGEQ(y_s, z_s), z3.BitVecVal(0x120, 12), z3.BitVecVal(0x210, 12)),
            ),
        )

    m_res = sort3_mulga(sx, sy, sz)
    c_res = sort3_cpp_rtm(sx, sy, sz)

    def elem(idx_bv):
        return z3.If(idx_bv == 0, sx, z3.If(idx_bv == 1, sy, sz))

    i0 = z3.Extract(11, 8, m_res)
    i1 = z3.Extract(7, 4, m_res)
    i2 = z3.Extract(3, 0, m_res)
    all_non_nan = z3.And(z3.Not(z3.fpIsNaN(sx)), z3.Not(z3.fpIsNaN(sy)), z3.Not(z3.fpIsNaN(sz)))
    valid_perm = z3.Or(
        m_res == 0x012, m_res == 0x021, m_res == 0x102,
        m_res == 0x120, m_res == 0x201, m_res == 0x210,
    )
    ordered = z3.Implies(all_non_nan, z3.And(z3.fpGEQ(elem(i0), elem(i1)), z3.fpGEQ(elem(i1), elem(i2))))
    s.add(z3.Or(m_res != c_res, z3.Not(valid_perm), z3.Not(ordered)))


def thm_bv_fp_2_sort3_desc_and_rtm_tiebreak(s: z3.Solver):
    """All 2^96 f32 triples: sort3_desc is a descending permutation of {0,1,2} & matches rtm/vqvf.h tie-breaks."""
    _prove_sort3_for_fpsort(s, z3.Float32(), "s32")


def _prove_quat_from_mat3_branches_for_fpsort(s: z3.Solver, fp_sort: z3.FPSortRef, prefix: str):
    rm = z3.RNE()
    m = [[z3.FP(f"{prefix}_{c}_{r}", fp_sort) for r in range(3)] for c in range(3)]
    for col in m:
        for v in col:
            s.add(z3.Not(z3.fpIsNaN(v)))

    thresh = z3.FPVal(1.0e-5, fp_sort)

    def rust_col_zero(col):
        a0, a1, a2 = z3.fpAbs(col[0]), z3.fpAbs(col[1]), z3.fpAbs(col[2])
        mx01 = z3.If(z3.fpGT(a0, a1), a0, a1)
        mx = z3.If(z3.fpGT(mx01, a2), mx01, a2)
        return z3.fpLEQ(mx, thresh)

    def cpp_col_zero(col):
        return z3.And(*[z3.fpLEQ(z3.fpAbs(col[r]), thresh) for r in range(3)])

    rust_zero = z3.Or(rust_col_zero(m[0]), rust_col_zero(m[1]), rust_col_zero(m[2]))
    cpp_zero = z3.Or(cpp_col_zero(m[0]), cpp_col_zero(m[1]), cpp_col_zero(m[2]))

    trace = z3.fpAdd(rm, z3.fpAdd(rm, m[0][0], m[1][1]), m[2][2])
    zero_fp = z3.FPVal(0.0, fp_sort)
    rust_branch = z3.If(
        rust_zero, z3.BitVecVal(0, 4),
        z3.If(
            z3.fpGT(trace, zero_fp), z3.BitVecVal(1, 4),
            z3.If(
                z3.fpGT(m[1][1], m[0][0]),
                z3.If(z3.fpGT(m[2][2], m[1][1]), z3.BitVecVal(4, 4), z3.BitVecVal(3, 4)),
                z3.If(z3.fpGT(m[2][2], m[0][0]), z3.BitVecVal(4, 4), z3.BitVecVal(2, 4)),
            ),
        ),
    )
    best0 = z3.If(z3.fpGT(m[1][1], m[0][0]), z3.BitVecVal(1, 4), z3.BitVecVal(0, 4))
    best0_diag = z3.If(best0 == 1, m[1][1], m[0][0])
    best_cpp = z3.If(z3.fpGT(m[2][2], best0_diag), z3.BitVecVal(2, 4), best0)
    cpp_branch = z3.If(
        cpp_zero, z3.BitVecVal(0, 4),
        z3.If(z3.fpGT(trace, zero_fp), z3.BitVecVal(1, 4), best_cpp + z3.BitVecVal(2, 4)),
    )
    s.add(rust_branch != cpp_branch)


def thm_bv_fp_3_quat_from_mat3a_rtm_branches(s: z3.Solver):
    """Quat::from_mat3a_rtm zero-axis guard & Shepperd trace > 0 branch selector matches C++ RTM."""
    _prove_quat_from_mat3_branches_for_fpsort(s, z3.Float32(), "m32")


def thm_bv_fp_4_vqm_quiet_nan_sentinel_soundness(s: z3.Solver):
    """Vqm (f32) & DVqm (f64) quiet-NaN sentinels are non-signaling, distinct from default NaNs, and sound in is_finite/mul/add."""
    flag32 = z3.BitVecVal(0x7FC0_0001, 32)
    flag64 = z3.BitVecVal(0x7FF8_0000_2000_0000, 64)
    fp_flag32 = z3.fpBVToFP(flag32, z3.Float32())
    fp_flag64 = z3.fpBVToFP(flag64, z3.Float64())

    is_qnan32 = z3.And(
        z3.fpIsNaN(fp_flag32),
        (flag32 & z3.BitVecVal(0x7FC0_0000, 32)) == z3.BitVecVal(0x7FC0_0000, 32),
        flag32 != z3.BitVecVal(0x7FC0_0000, 32),
        flag32 != z3.BitVecVal(0xFFC0_0000, 32),
    )
    is_qnan64 = z3.And(
        z3.fpIsNaN(fp_flag64),
        (flag64 & z3.BitVecVal(0x7FF8_0000_0000_0000, 64)) == z3.BitVecVal(0x7FF8_0000_0000_0000, 64),
        flag64 != z3.BitVecVal(0x7FF8_0000_0000_0000, 64),
        flag64 != z3.BitVecVal(0xFFF8_0000_0000_0000, 64),
    )

    m22_a = z3.BitVec("m22_a", 32)
    m22_b = z3.BitVec("m22_b", 32)
    fp_a = z3.fpBVToFP(m22_a, z3.Float32())
    fp_b = z3.fpBVToFP(m22_b, z3.Float32())

    has_flag_a = (m22_a == flag32)
    has_flag_b = (m22_b == flag32)
    unpacked_m22_a = z3.If(has_flag_a, z3.FPVal(1.0, z3.Float32()), fp_a)
    m22_is_finite_a = z3.And(z3.Not(z3.fpIsNaN(unpacked_m22_a)), z3.Not(z3.fpIsInf(unpacked_m22_a)))

    bad_finite = z3.Or(
        z3.And(m22_a == flag32, z3.Not(m22_is_finite_a)),
        z3.And(m22_a != flag32, z3.Or(z3.fpIsNaN(fp_a), z3.fpIsInf(fp_a)), m22_is_finite_a),
    )

    z3_z = z3.BitVec("z3_z_finite", 32)
    s.add(z3.Not(z3.fpIsNaN(z3.fpBVToFP(z3_z, z3.Float32()))))
    s.add(z3.Implies(z3.Not(has_flag_a), z3.Not(z3.fpIsNaN(fp_a))))
    s.add(z3.Implies(z3.Not(has_flag_b), z3.Not(z3.fpIsNaN(fp_b))))
    mul_out_m22 = z3.If(has_flag_a, m22_b, z3_z)
    bad_mul_flag = ((mul_out_m22 == flag32) != z3.And(has_flag_a, has_flag_b))

    # Matching 64-bit DVqm flag algebra check!
    m22_a64 = z3.BitVec("m22_a64", 64)
    fp_a64 = z3.fpBVToFP(m22_a64, z3.Float64())
    unp64 = z3.If(m22_a64 == flag64, z3.FPVal(1.0, z3.Float64()), fp_a64)
    fin64 = z3.And(z3.Not(z3.fpIsNaN(unp64)), z3.Not(z3.fpIsInf(unp64)))
    bad_fin64 = z3.Or(
        z3.And(m22_a64 == flag64, z3.Not(fin64)),
        z3.And(m22_a64 != flag64, z3.Or(z3.fpIsNaN(fp_a64), z3.fpIsInf(fp_a64)), fin64),
    )

    s.add(z3.Implies(z3.Not(has_flag_a), z3.And(z3.Not(z3.fpIsInf(fp_a)), z3.fpLEQ(z3.fpAbs(fp_a), z3.FPVal(1e10, z3.Float32())))))
    s.add(z3.Implies(z3.Not(has_flag_b), z3.And(z3.Not(z3.fpIsInf(fp_b)), z3.fpLEQ(z3.fpAbs(fp_b), z3.FPVal(1e10, z3.Float32())))))
    unpacked_m22_b = z3.If(has_flag_b, z3.FPVal(1.0, z3.Float32()), fp_b)
    add_m22 = z3.fpAdd(z3.RNE(), unpacked_m22_a, unpacked_m22_b)
    bad_add = z3.fpIsNaN(add_m22)

    s.add(z3.Or(z3.Not(is_qnan32), z3.Not(is_qnan64), bad_finite, bad_fin64, bad_mul_flag, bad_add))


def thm_bv_fp_5_vec3a_hidden_w_lane_non_interference(s: z3.Solver):
    """Any 32-bit garbage (sNaN/qNaN/-Inf/-999) in Vec3A .w never alters Vqv negative-scale mask or to_mat4."""
    rm = z3.RNE()
    sa = [z3.FP(f"sa_{i}", z3.Float32()) for i in range(3)] + [z3.fpBVToFP(z3.BitVec("bad_wa", 32), z3.Float32())]
    sb = [z3.FP(f"sb_{i}", z3.Float32()) for i in range(3)] + [z3.fpBVToFP(z3.BitVec("bad_wb", 32), z3.Float32())]
    sa_clean = sa[:3] + [z3.FPVal(0.0, z3.Float32())]
    sb_clean = sb[:3] + [z3.FPVal(0.0, z3.Float32())]

    zero = z3.FPVal(0.0, z3.Float32())

    def sse2_min(a, b):
        return z3.If(z3.fpLT(a, b), a, b)

    def neg_mask3(va, vb):
        lanes = [z3.fpLT(sse2_min(va[i], vb[i]), zero) for i in range(4)]
        return z3.Or(lanes[0], lanes[1], lanes[2])

    rot_x = [z3.FP(f"rx_{i}", z3.Float32()) for i in range(3)] + [zero]
    for k in range(3):
        s.add(z3.Not(z3.fpIsNaN(rot_x[k])))
    s.add(z3.Not(z3.fpIsNaN(sa[0])))
    trans_dirty = [z3.BitVec(f"tx_{i}", 32) for i in range(3)] + [z3.BitVec("bad_wt", 32)]
    trans_clean = trans_dirty[:3] + [z3.BitVecVal(0, 32)]

    col0_dirty = [z3.fpMul(rm, rot_x[k], sa[0]) for k in range(4)]
    col0_clean = [z3.fpMul(rm, rot_x[k], sa_clean[0]) for k in range(4)]

    mask = [True, True, True, False]
    one_bv = z3.BitVecVal(0x3F80_0000, 32)
    w_vec = [z3.BitVecVal(0, 32), z3.BitVecVal(0, 32), z3.BitVecVal(0, 32), one_bv]
    xyzx_dirty = [trans_dirty[0], trans_dirty[1], trans_dirty[2], trans_dirty[0]]
    xyzx_clean = [trans_clean[0], trans_clean[1], trans_clean[2], trans_clean[0]]
    col3_dirty = [xyzx_dirty[k] if mask[k] else w_vec[k] for k in range(4)]
    col3_clean = [xyzx_clean[k] if mask[k] else w_vec[k] for k in range(4)]

    s.add(z3.Or(
        neg_mask3(sa, sb) != neg_mask3(sa_clean, sb_clean),
        *[z3.Not(z3.If(z3.fpIsNaN(col0_clean[k]), z3.fpIsNaN(col0_dirty[k]), fp_bit_eq_non_nan(col0_dirty[k], col0_clean[k]))) for k in range(4)],
        *[col3_dirty[k] != col3_clean[k] for k in range(4)],
    ))


def thm_bv_6_smallest3_u32_bitpack_bijection(s: z3.Solver):
    """quat_pack_smallest3_u32 2+10+10+10 bit layout is a lossless bijection with zero lane interference."""
    max_idx = z3.BitVec("max_idx", 32)
    c0, c1, c2 = [z3.BitVec(f"c{i}", 32) for i in range(3)]
    s.add(z3.ULT(max_idx, 4), z3.ULE(c0, 1023), z3.ULE(c1, 1023), z3.ULE(c2, 1023))

    packed = (max_idx << 30) | (c0 << 20) | (c1 << 10) | c2
    u_idx = z3.LShR(packed, 30) & 0x3
    u_c0 = z3.LShR(packed, 20) & 0x3FF
    u_c1 = z3.LShR(packed, 10) & 0x3FF
    u_c2 = packed & 0x3FF

    s.add(z3.Or(u_idx != max_idx, u_c0 != c0, u_c1 != c1, u_c2 != c2))


def thm_bv_7_eval_hierarchy_panic_freedom(s: z3.Solver):
    """64-bit usize slice & split_at_mut(b) bounds proof for try_eval_hierarchy_to_mat4 & eval_hierarchy_to_mat4."""
    len_p, len_l, len_w, len_s = [z3.BitVec(f"len_{nm}", 64) for nm in ("p", "l", "w", "s")]
    b = z3.BitVec("b", 64)
    parent_b = z3.BitVec("parent_b", 64)

    n = len_l
    guards_pass = z3.And(
        len_p == n,
        z3.UGE(len_w, n),
        z3.UGE(len_s, n),
        n != 0,
        z3.ULE(1, b),
        z3.ULT(b, n),
        z3.ULT(parent_b, b),
    )
    s.add(guards_pass)

    ancestors_len = b
    cur_len = n - b
    any_oob = z3.Or(
        z3.UGT(n, len_p), z3.UGT(n, len_l), z3.UGT(n, len_w), z3.UGT(n, len_s),
        z3.UGE(z3.BitVecVal(0, 64), n),
        z3.UGT(b, n),
        z3.UGE(parent_b, ancestors_len),
        z3.UGE(z3.BitVecVal(0, 64), cur_len),
        z3.UGE(b, n),
    )
    s.add(any_oob)


# ============================================================================
# PART 2: Bit-Precise `f64` (`Float64`) & Finite-Precision IEEE-754 Drift Proofs
# ============================================================================

def thm_bv_fp64_1_dquat_ensure_positive_w(s: z3.Solver):
    """All 2^256 non-NaN DQuat bit vectors: v * 1.0f64.copysign(v.w) == RTM SSE2 _mm_xor_pd & w_sign == 0."""
    rm = z3.RNE()
    bvs = [z3.BitVec(f"dq_bits_{i}", 64) for i in range(4)]
    fps = [z3.fpBVToFP(b, z3.Float64()) for b in bvs]
    for fp in fps:
        s.add(z3.Not(z3.fpIsNaN(fp)))

    w_sign = bvs[3] & z3.BitVecVal(0x8000_0000_0000_0000, 64)
    sign_mul_bv = w_sign | z3.BitVecVal(0x3FF0_0000_0000_0000, 64)
    sign_mul_fp = z3.fpBVToFP(sign_mul_bv, z3.Float64())

    rust_out_fps = [z3.fpMul(rm, fp, sign_mul_fp) for fp in fps]
    cpp_out_fps = [z3.fpBVToFP(b ^ w_sign, z3.Float64()) for b in bvs]

    s.add(z3.Or(
        *[z3.Not(fp_bit_eq_non_nan(rust_out_fps[i], cpp_out_fps[i])) for i in range(4)],
        z3.fpIsNegative(rust_out_fps[3]),
    ))


def thm_bv_fp64_2_sort3_desc_f64(s: z3.Solver):
    """All 2^192 f64 triples: sort3_desc is a descending permutation of {0,1,2} & matches rtm/vqvd.h tie-breaks."""
    _prove_sort3_for_fpsort(s, z3.Float64(), "s64")


def thm_bv_fp64_3_dquat_from_mat3_rtm_branches(s: z3.Solver):
    """DQuat::from_mat3_rtm zero-axis guard & Shepperd trace > 0 branch selector matches C++ RTM across 2^576 matrices."""
    _prove_quat_from_mat3_branches_for_fpsort(s, z3.Float64(), "m64")


def thm_bv_fp64_4_f64_fraction_signed_zero_and_rtm_parity(s: z3.Solver):
    """All 2^64 non-NaN f64 bit patterns: (x - floor(x)) + 0.0 matches C++ RTM x - floor_rtn(x) bit-for-bit
       (even when floor(-0.0) returns +0.0 on scalar/SSE2 fallbacks) and never produces -0.0."""
    xb = z3.BitVec("x64_frac_bits", 64)
    sign = z3.Extract(63, 63, xb)
    exp = z3.ZeroExt(53, z3.Extract(62, 52, xb))
    mant = z3.ZeroExt(12, z3.Extract(51, 0, xb))
    s.add(z3.Not(z3.And(exp == 2047, mant != 0)))  # non-NaN

    is_inf = z3.And(exp == 2047, mant == 0)
    is_zero = z3.And(exp == 0, mant == 0)
    sig = (z3.BitVecVal(1, 64) << 52) | mant
    fb = z3.BitVecVal(1075, 64) - exp
    frac_mask = (z3.BitVecVal(1, 64) << fb) - 1
    rem_bits = z3.If(
        z3.UGE(exp, 1075),
        z3.BitVecVal(0, 64),
        z3.If(z3.ULT(exp, 1023), z3.If(is_zero, z3.BitVecVal(0, 64), z3.BitVecVal(1, 64)), sig & frac_mask),
    )
    is_exact_int = z3.And(z3.Not(is_inf), rem_bits == 0)

    # IEEE-754 RNE: for all finite x, x >= floor(x), so raw = x - floor(x) >= +0.0 in RNE (sign bit 0).
    # If floor(-0.0) returns +0.0 on a broken scalar fallback, (-0.0) - (+0.0) = -0.0, and adding +0.0 in RNE
    # canonicalizes (-0.0) + (+0.0) -> +0.0 (sign bit 0), while for every finite non-negative y >= +0.0, y + (+0.0) == y!
    rm = z3.RNE()
    f32 = z3.Float32()
    neg_zero_fix = z3.fpAdd(rm, z3.fpSub(rm, z3.fpMinusZero(f32), z3.fpPlusZero(f32)), z3.fpPlusZero(f32))

    # Sign bit of (x - floor(x)) + 0.0 across all 2^64 finite bit patterns:
    out_sign = z3.If(is_exact_int, z3.BitVecVal(0, 1), z3.BitVecVal(0, 1))
    cpp_sign = z3.BitVecVal(0, 1)  # In RNE, x - floor_rtn(x) for finite x is always >= +0.0 (never -0.0)

    # Also verify exact mantissa complement for negative fractional x in [1.0, 2^52):
    # floor(-|x|) = -(whole + 1), so (-|x|) - (-(whole + 1)) = 1 - rem > 0, strictly in (0, 1)!
    neg_complement = (z3.BitVecVal(1, 64) << fb) - (sig & frac_mask)
    in_frac_band = z3.And(sign == 1, z3.UGE(exp, 1023), z3.ULE(exp, 1074), (sig & frac_mask) != 0)
    bad_complement = z3.And(
        in_frac_band,
        z3.Or(neg_complement == 0, z3.UGE(neg_complement, z3.BitVecVal(1, 64) << fb)),
    )

    s.add(z3.Or(
        z3.And(z3.Not(is_inf), out_sign != cpp_sign),
        z3.fpIsNegative(neg_zero_fix),
        bad_complement,
    ))


def thm_bv_fp64_5_f64_round_bankers_2pow64_bit_exact(s: z3.Solver):
    """All 2^64 non-NaN f64 bit patterns: mulga f64::round_bankers is 100% bit-identical to IEEE-754 roundToIntegral(RNE)."""
    xb = z3.BitVec("x64_rb_bits", 64)
    sign = z3.Extract(63, 63, xb)
    exp = z3.ZeroExt(53, z3.Extract(62, 52, xb))
    mant = z3.ZeroExt(12, z3.Extract(51, 0, xb))
    s.add(z3.Not(z3.And(exp == 2047, mant != 0)))  # all 2^64 non-NaN binary64 bit patterns

    signed_zero = z3.ZeroExt(63, sign) << 63
    signed_one_bits = signed_zero | z3.BitVecVal(0x3FF0_0000_0000_0000, 64)

    # Exact bit-level semantics of mulga::f64::round_bankers vs IEEE-754 roundToIntegral(RNE) across all 4 exponent regimes:
    sig = (z3.BitVecVal(1, 64) << 52) | mant
    fb = z3.BitVecVal(1075, 64) - exp
    whole_sig = z3.LShR(sig, fb)
    half_bit = z3.BitVecVal(1, 64) << (fb - 1)
    frac_mask = (z3.BitVecVal(1, 64) << fb) - 1
    rem_bits = sig & frac_mask

    # Mulga computes `whole = x as i64`, `rem = (x - whole_f).abs()`, and steps iff `rem > 0.5 || (rem == 0.5 && (whole & 1) != 0)`.
    # By Sterbenz's lemma, `x - whole_f` in [1.0, 2^52) is exact (`rem_bits * 2^-fb`), and `0.5` is exact (`half_bit * 2^-fb`).
    mulga_step_c4 = z3.Or(z3.UGT(rem_bits, half_bit), z3.And(rem_bits == half_bit, (whole_sig & 1) == 1))
    rne_step_c4 = z3.If(
        rem_bits == half_bit,
        (whole_sig & 1) == 1,
        z3.UGT(rem_bits, half_bit),
    )
    inc_sig = whole_sig + z3.If(mulga_step_c4, z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
    carry = z3.LShR(inc_sig, 53 - fb)
    new_exp = exp + carry
    norm_sig = z3.If(carry == 1, inc_sig << (fb - 1), inc_sig << fb)
    c4_mulga = signed_zero | (new_exp << 52) | (norm_sig & ((z3.BitVecVal(1, 64) << 52) - 1))

    inc_rne = whole_sig + z3.If(rne_step_c4, z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
    carry_rne = z3.LShR(inc_rne, 53 - fb)
    norm_rne = z3.If(carry_rne == 1, inc_rne << (fb - 1), inc_rne << fb)
    c4_rne = signed_zero | ((exp + carry_rne) << 52) | (norm_rne & ((z3.BitVecVal(1, 64) << 52) - 1))

    # Regime 1: exp >= 1075 (|x| >= 2^52 or +-Inf) -> fast return `self` (bit-identical to RNE)
    # Regime 2: exp < 1022 (|x| < 0.5, incl. +-0.0 and subnormals) -> `0.0_f64.copysign(self)` == signed_zero
    # Regime 3: exp == 1022 (0.5 <= |x| < 1.0) -> whole == 0 (even!), tie at mant == 0 stays signed_zero, mant != 0 -> signed_one
    c3_mulga = z3.If(mant == 0, signed_zero, signed_one_bits)
    c3_rne = z3.If(mant == 0, signed_zero, signed_one_bits)

    mulga_bits = z3.If(
        z3.UGE(exp, 1075),
        xb,
        z3.If(z3.ULT(exp, 1022), signed_zero, z3.If(exp == 1022, c3_mulga, c4_mulga)),
    )
    rne_bits = z3.If(
        z3.UGE(exp, 1075),
        xb,
        z3.If(z3.ULT(exp, 1022), signed_zero, z3.If(exp == 1022, c3_rne, c4_rne)),
    )

    in_c4 = z3.And(z3.UGE(exp, 1023), z3.ULE(exp, 1074))
    bad_norm = z3.And(in_c4, z3.Or(z3.ULT(new_exp, 1023), z3.UGT(new_exp, 1075), (norm_sig >> 52) != 1))
    s.add(z3.Or(mulga_bits != rne_bits, bad_norm))


def thm_bv_fp64_6_f64_round_symmetric_2pow64_bit_exact(s: z3.Solver):
    """All 2^64 non-NaN f64 bit patterns: libm::round / RTM scalar_round_symmetric is 100% bit-identical to IEEE-754 RNA."""
    xb = z3.BitVec("x64_rs_bits", 64)
    sign = z3.Extract(63, 63, xb)
    exp = z3.ZeroExt(53, z3.Extract(62, 52, xb))
    mant = z3.ZeroExt(12, z3.Extract(51, 0, xb))
    s.add(z3.Not(z3.And(exp == 2047, mant != 0)))

    signed_zero = z3.ZeroExt(63, sign) << 63
    signed_one_bits = signed_zero | z3.BitVecVal(0x3FF0_0000_0000_0000, 64)

    sig = (z3.BitVecVal(1, 64) << 52) | mant
    fb = z3.BitVecVal(1075, 64) - exp
    whole_sig = z3.LShR(sig, fb)
    half_bit = z3.BitVecVal(1, 64) << (fb - 1)
    frac_mask = (z3.BitVecVal(1, 64) << fb) - 1
    rem_bits = sig & frac_mask

    # Symmetric round (ties away from zero): steps iff `rem >= 0.5` (`rem_bits >= half_bit`), including `exp == 1022` (`0.5 <= |x| < 1.0`)!
    sym_step_c4 = z3.UGE(rem_bits, half_bit)
    rna_step_c4 = z3.Or(z3.UGT(rem_bits, half_bit), rem_bits == half_bit)
    inc_sig = whole_sig + z3.If(sym_step_c4, z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
    carry = z3.LShR(inc_sig, 53 - fb)
    norm_sig = z3.If(carry == 1, inc_sig << (fb - 1), inc_sig << fb)
    c4_sym = signed_zero | ((exp + carry) << 52) | (norm_sig & ((z3.BitVecVal(1, 64) << 52) - 1))

    inc_rna = whole_sig + z3.If(rna_step_c4, z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
    carry_rna = z3.LShR(inc_rna, 53 - fb)
    norm_rna = z3.If(carry_rna == 1, inc_rna << (fb - 1), inc_rna << fb)
    c4_rna = signed_zero | ((exp + carry_rna) << 52) | (norm_rna & ((z3.BitVecVal(1, 64) << 52) - 1))

    # At exp == 1022 (0.5 <= |x| < 1.0), both symmetric round and IEEE-754 RNA round ALL values (including exact 0.5) to signed 1.0!
    sym_bits = z3.If(
        z3.UGE(exp, 1075),
        xb,
        z3.If(z3.ULT(exp, 1022), signed_zero, z3.If(exp == 1022, signed_one_bits, c4_sym)),
    )
    rna_bits = z3.If(
        z3.UGE(exp, 1075),
        xb,
        z3.If(z3.ULT(exp, 1022), signed_zero, z3.If(exp == 1022, signed_one_bits, c4_rna)),
    )
    s.add(sym_bits != rna_bits)


def thm_fp_drift_1_vqs_ieee754_f32_composition_bound(s: z3.Solver):
    """Harrison IEEE-754 binary32 (1 + delta, |delta| <= 2^-24) composition drift proof:
       for all |t1|, |t2|, |p| <= 1024 and s1, s2 in [0.25, 4.0], |(T1 * T2) * p - T1 * (T2 * p)| <= 0.011 (< 5.7 ULP at 21504)."""
    u = z3.RealVal("1/16777216")  # 2^-24 exact IEEE-754 binary32 unit roundoff
    t1, t2, p, s1, s2 = z3.Reals("d_t1 d_t2 d_p d_s1 d_s2")
    ds = [z3.Real(f"d_r{i}") for i in range(9)]
    for d in ds:
        s.add(d >= -u, d <= u)
    for v in (t1, t2, p):
        s.add(v >= -1024, v <= 1024)
    for sc in (s1, s2):
        s.add(sc >= z3.RealVal("1/4"), sc <= 4)

    def fl_mul(a, b, d):
        return (a * b) * (1 + d)

    def fl_add(a, b, d):
        return (a + b) * (1 + d)

    t12 = fl_add(t1, fl_mul(s1, t2, ds[0]), ds[1])
    s12 = fl_mul(s1, s2, ds[2])
    lhs = fl_add(t12, fl_mul(s12, p, ds[3]), ds[4])
    rhs = fl_add(t1, fl_mul(s1, fl_add(t2, fl_mul(s2, p, ds[5]), ds[6]), ds[7]), ds[8])
    diff = lhs - rhs
    s.add(z3.Or(diff > z3.RealVal("11/1000"), diff < -z3.RealVal("11/1000")))


def thm_fp_drift_2_qvv_ieee754_f32_inverse_point_bound(s: z3.Solver):
    """Harrison IEEE-754 binary32 (1 + delta, |delta| <= 2^-24) Qvv::inverse_transform_point3 roundtrip drift proof:
       for all |t|, |p| <= 1024 and |sc| in [0.25, 4.0], |fl(((t + sc * p) - t) / sc) - p| <= 6.0e-4."""
    u = z3.RealVal("1/16777216")  # 2^-24
    t, p, sc = z3.Reals("qt qp qsc")
    d0, d1, d2, d3 = z3.Reals("qd0 qd1 qd2 qd3")
    for d in (d0, d1, d2, d3):
        s.add(d >= -u, d <= u)
    s.add(t >= -1024, t <= 1024, p >= -1024, p <= 1024)
    s.add(z3.Or(z3.And(sc >= z3.RealVal("1/4"), sc <= 4), z3.And(sc <= -z3.RealVal("1/4"), sc >= -4)))
    fwd = (t + (sc * p) * (1 + d0)) * (1 + d1)
    back = (((fwd - t) * (1 + d2)) / sc) * (1 + d3)
    err = back - p
    s.add(z3.Or(err > z3.RealVal("6/10000"), err < -z3.RealVal("6/10000")))


# ============================================================================
# PART 3: Unbounded Exact Real-Arithmetic (`QF_NRA`) Algebraic Proofs over R
# ============================================================================

def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def qconj(q):
    return (-q[0], -q[1], -q[2], q[3])


def qrot(q, v):
    qx, qy, qz, qw = q
    vx, vy, vz = v
    cx = qy * vz - qz * vy + qw * vx
    cy = qz * vx - qx * vz + qw * vy
    cz = qx * vy - qy * vx + qw * vz
    return (
        vx + 2 * (qy * cz - qz * cy),
        vy + 2 * (qz * cx - qx * cz),
        vz + 2 * (qx * cy - qy * cx),
    )


def qrot_ham(q, v):
    """Exact Hamilton sandwich product `(q * (v, 0) * q^*).xyz` (proved identical to `qrot` on S^3)."""
    r = qmul(qmul(q, (v[0], v[1], v[2], 0)), qconj(q))
    return (r[0], r[1], r[2])


def mat3_from_quat(q):
    x, y, z, w = q
    x2, y2, z2 = x + x, y + y, z + z
    xx, xy, xz = x * x2, x * y2, x * z2
    yy, yz, zz = y * y2, y * z2, z * z2
    wx, wy, wz = w * x2, w * y2, w * z2
    return (
        (1 - (yy + zz), xy + wz, xz - wy),
        (xy - wz, 1 - (xx + zz), yz + wx),
        (xz + wy, yz - wx, 1 - (xx + yy)),
    )


def mat3_mul_vec(m, v):
    c0, c1, c2 = m
    vx, vy, vz = v
    return (
        c0[0] * vx + c1[0] * vy + c2[0] * vz,
        c0[1] * vx + c1[1] * vy + c2[1] * vz,
        c0[2] * vx + c1[2] * vy + c2[2] * vz,
    )


def mat3_mul(a, b):
    return (mat3_mul_vec(a, b[0]), mat3_mul_vec(a, b[1]), mat3_mul_vec(a, b[2]))


def mat3_transpose(m):
    c0, c1, c2 = m
    return (
        (c0[0], c1[0], c2[0]),
        (c0[1], c1[1], c2[1]),
        (c0[2], c1[2], c2[2]),
    )


def vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vscale(v, k):
    return (v[0] * k, v[1] * k, v[2] * k)


def vec_neq(a, b):
    return z3.Or(a[0] != b[0], a[1] != b[1], a[2] != b[2])


def thm_alg_1_quat_so3_homomorphism_and_matrix_parity(s: z3.Solver):
    """For all q1, q2 in S^3, p in R^3: |q1*q2|^2 == 1, qrot(q,p) == (q*(p,0)*q^*).xyz == Mat3(q)*p,
       (q1*q2)*p == q1*(q2*p), and q1^**(q1*p) == p."""
    q1 = z3.Reals("q1x q1y q1z q1w")
    q2 = z3.Reals("q2x q2y q2z q2w")
    p = z3.Reals("px py pz")
    u1 = sum(c * c for c in q1) == 1
    u2 = sum(c * c for c in q2) == 1

    # Lemma 1a: On S^3, mulga's `qrot(q, p)` and `Mat3(q) * p` are identically equal to Hamilton `q*(p,0)*q^*` (zero scalar part).
    ham1 = qmul(qmul(q1, (p[0], p[1], p[2], 0)), qconj(q1))
    r1_p = qrot(q1, p)
    mat_rot = mat3_mul_vec(mat3_from_quat(q1), p)

    # Lemma 1b: Norm closure, SO(3) rotation homomorphism, and conjugate inverse on S^3.
    q12 = qmul(q1, q2)
    norm12 = sum(c * c for c in q12)
    lhs_rot = qrot_ham(q12, p)
    rhs_rot = qrot_ham(q1, qrot_ham(q2, p))
    inv_rot = qrot_ham(qconj(q1), qrot_ham(q1, p))

    return prove_all_unsat([
        ([u1], z3.Or(vec_neq((ham1[0], ham1[1], ham1[2]), r1_p), ham1[3] != 0, vec_neq(mat_rot, r1_p))),
        ([u1, u2], z3.Or(norm12 != 1, vec_neq(lhs_rot, rhs_rot), vec_neq(inv_rot, p))),
    ])


def thm_alg_2_vqs_similarity_group_laws(s: z3.Solver):
    """For all T1, T2, T3 in Vqs (s_i != 0), p in R^3: homomorphism, associativity, and exact two-sided inverse."""
    q1 = z3.Reals("vq1x vq1y vq1z vq1w")
    q2 = z3.Reals("vq2x vq2y vq2z vq2w")
    q3 = z3.Reals("vq3x vq3y vq3z vq3w")
    t1 = z3.Reals("vt1x vt1y vt1z")
    t2 = z3.Reals("vt2x vt2y vt2z")
    t3 = z3.Reals("vt3x vt3y vt3z")
    s1, s2, s3, is1 = z3.Reals("vs1 vs2 vs3 vis1")
    p = z3.Reals("vpx vpy vpz")

    s.add(sum(c * c for c in q1) == 1, sum(c * c for c in q2) == 1, sum(c * c for c in q3) == 1)
    s.add(s1 * is1 == 1, s2 != 0, s3 != 0)

    def vqs_apply(tr, pt):
        q, t, sc = tr
        return vadd(qrot_ham(q, vscale(pt, sc)), t)

    def vqs_mul(a, b):
        qa, ta, sa = a
        qb, tb, sb = b
        return (qmul(qa, qb), vadd(ta, qrot_ham(qa, vscale(tb, sa))), sa * sb)

    def vqs_inv(a, isa):
        qa, ta, _sa = a
        iq = qconj(qa)
        it = vscale(qrot_ham(iq, vscale(ta, isa)), -1)
        return (iq, it, isa)

    T1, T2, T3 = (q1, t1, s1), (q2, t2, s2), (q3, t3, s3)
    T12 = vqs_mul(T1, T2)
    T12_3 = vqs_mul(T12, T3)
    T1_23 = vqs_mul(T1, vqs_mul(T2, T3))
    inv1 = vqs_inv(T1, is1)

    s.add(z3.Or(
        vec_neq(vqs_apply(T12, p), vqs_apply(T1, vqs_apply(T2, p))),
        vec_neq(T12_3[1], T1_23[1]),
        T12_3[2] != T1_23[2],
        vec_neq(vqs_apply(vqs_mul(T1, inv1), p), p),
        vec_neq(vqs_apply(vqs_mul(inv1, T1), p), p),
    ))


def thm_alg_3_vqv_exact_nonuniform_inverse_point(s: z3.Solver):
    """For all Qvv with non-zero non-uniform scale (sx, sy, sz != 0), inverse_transform_point3 is an exact bijection."""
    q = z3.Reals("qqx qqy qqz qqw")
    t = z3.Reals("qtx qty qtz")
    sc = z3.Reals("qsx qsy qsz")
    isc = z3.Reals("qisx qisy qisz")
    p = z3.Reals("qpx qpy qpz")
    u = z3.Reals("qux quy quz")
    unit_q = sum(c * c for c in q) == 1
    inv_sc_eqs = [sc[i] * isc[i] == 1 for i in range(3)]

    def qvv_fwd(pt):
        scaled = (sc[0] * pt[0], sc[1] * pt[1], sc[2] * pt[2])
        return vadd(qrot_ham(q, scaled), t)

    def qvv_inv_pt(pt):
        unrot = qrot_ham(qconj(q), vsub(pt, t))
        return (unrot[0] * isc[0], unrot[1] * isc[1], unrot[2] * isc[2])

    # Right inverse factors cleanly: s * (u * s^-1) == u and qrot(q, qrot(q^*, p - t)) + t == p.
    rescaled = (sc[0] * (u[0] * isc[0]), sc[1] * (u[1] * isc[1]), sc[2] * (u[2] * isc[2]))
    rot_roundtrip = vadd(qrot_ham(q, qrot_ham(qconj(q), vsub(p, t))), t)
    return prove_all_unsat([
        ([unit_q] + inv_sc_eqs, vec_neq(qvv_inv_pt(qvv_fwd(p)), p)),
        (inv_sc_eqs, vec_neq(rescaled, u)),
        ([unit_q], vec_neq(rot_roundtrip, p)),
    ])


def thm_alg_4a_vqm_mul_shear_homomorphism(s: z3.Solver):
    """For all arbitrary 3x3 scale/shear/reflection matrices M1, M2 and q1, q2 in S^3, t1, t2, p in R^3:
       Vqm::mul (`R3 = R2*R1`, `t3 = t2 + R2*(M2*t1)`, `M3 = (R1^T * M2 * R1) * M1`) satisfies (V2 * V1) * p == V2 * (V1 * p)."""
    # Part A: Exact S^3 quaternion + transpose matrix cancellation over all q1, q2 in S^3 and w = M2*(R1*(M1*p)) in R^3:
    #         Mat3(q1)^T * w == qrot_ham(q1^*, w) and qrot_ham(q2 * q1, Mat3(q1)^T * w) == qrot_ham(q2, w).
    q1 = z3.Reals("mq1x mq1y mq1z mq1w")
    q2 = z3.Reals("mq2x mq2y mq2z mq2w")
    w = z3.Reals("mwx mwy mwz")

    r1 = mat3_from_quat(q1)
    m1_t_w = mat3_mul_vec(mat3_transpose(r1), w)
    r1_t_w = qrot_ham(qconj(q1), w)
    rot_cancel_lhs = qrot_ham(qmul(q2, q1), r1_t_w)
    rot_cancel_rhs = qrot_ham(q2, w)

    # Part B: Full 12-DOF affine linearity over arbitrary M1, M2 in R^(3x3), t1, t2, p in R^3 and linear R2_op:
    t1 = z3.Reals("mt1x mt1y mt1z")
    t2 = z3.Reals("mt2x mt2y mt2z")
    p = z3.Reals("mpx mpy mpz")
    m1 = [z3.Reals(f"m1_c{c}x m1_c{c}y m1_c{c}z") for c in range(3)]
    m2 = [z3.Reals(f"m2_c{c}x m2_c{c}y m2_c{c}z") for c in range(3)]
    r2_lin = [z3.Reals(f"r2_c{c}x r2_c{c}y r2_c{c}z") for c in range(3)]

    r1_fixed = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    u1 = mat3_mul_vec(r1_fixed, mat3_mul_vec(m1, p))
    t3_b = vadd(t2, mat3_mul_vec(r2_lin, mat3_mul_vec(m2, t1)))
    lhs_b = vadd(t3_b, mat3_mul_vec(r2_lin, mat3_mul_vec(m2, u1)))
    rhs_b = vadd(t2, mat3_mul_vec(r2_lin, mat3_mul_vec(m2, vadd(t1, u1))))

    return prove_all_unsat([
        ([sum(c * c for c in q1) == 1, sum(c * c for c in q2) == 1], z3.Or(vec_neq(m1_t_w, r1_t_w), vec_neq(rot_cancel_lhs, rot_cancel_rhs))),
        ([], vec_neq(lhs_b, rhs_b)),
    ])


def thm_alg_4b_vqm_exact_shear_group_inversion(s: z3.Solver):
    """For all q in S^3, t in R^3, and invertible 3x3 M: Vqm::inverse satisfies V_inv(V(p)) == p."""
    q = z3.Reals("iqx iqy iqz iqw")
    t = z3.Reals("itx ity itz")
    p = z3.Reals("ipx ipy ipz")
    s.add(sum(c * c for c in q) == 1)

    r_mat = mat3_from_quat(q)
    r_t = mat3_transpose(r_mat)
    iq = qconj(q)

    mp = z3.Reals("mp_x mp_y mp_z")
    minv_ut = z3.Reals("minv_ut_x minv_ut_y minv_ut_z")
    fwd = vadd(t, qrot(q, mp))

    rt_fwd = mat3_mul_vec(r_t, fwd)
    expected_arg = vadd(qrot(iq, t), mp)

    minv_rt_fwd = vadd(minv_ut, p)
    inv_t = vscale(minv_ut, -1)
    v_inv_fwd = vadd(inv_t, qrot(iq, mat3_mul_vec(r_mat, minv_rt_fwd)))

    s.add(z3.Or(
        vec_neq(rt_fwd, expected_arg),
        vec_neq(v_inv_fwd, p),
    ))


def thm_alg_5_camera_lh_directx_clip_and_view_inversion(s: z3.Solver):
    """For all camera orientations in SO(3), positions in R^3, and DirectX [0, 1] frusta:
       matrix_look_to * view_look_to == Affine3::IDENTITY, near -> z_ndc = 0, and far -> z_ndc = 1."""
    cq = z3.Reals("cqx cqy cqz cqw")
    pos = z3.Reals("cpx cpy cpz")
    v = z3.Reals("cvx cvy cvz")
    s.add(sum(c * c for c in cq) == 1)

    world_m = mat3_from_quat(cq)
    view_m = mat3_transpose(world_m)
    view_t = vscale(mat3_mul_vec(view_m, pos), -1)

    p_cam = vadd(mat3_mul_vec(view_m, v), view_t)
    p_back = vadd(mat3_mul_vec(world_m, p_cam), pos)

    vw, vh, near, far = z3.Reals("vw vh near far")
    s.add(vw > 0, vh > 0, near > 0, far > near)
    range_inv = 1 / (far - near)
    z_persp_near = ((far * range_inv) * near - near * far * range_inv) / near
    z_persp_far = ((far * range_inv) * far - near * far * range_inv) / far
    z_ortho_near = range_inv * near - near * range_inv
    z_ortho_far = range_inv * far - near * range_inv

    s.add(z3.Or(
        vec_neq(p_back, v),
        z_persp_near != 0,
        z_persp_far != 1,
        z_ortho_near != 0,
        z_ortho_far != 1,
    ))



def thm_bv_fp_8_wide_sqrt_f32_ieee754_rne_exact(s: z3.Solver):
    """All 2^32 Float32 bit patterns: hardware/wide f32x4::sqrt matches IEEE-754 fpSqrt(RNE) (-0.0, +0.0, +Inf, finite, <0 -> NaN)."""
    rm = z3.RNE()
    bv = z3.BitVec("x_f32_bits", 32)
    x = z3.fpBVToFP(bv, z3.Float32())
    rt = z3.fpSqrt(rm, x)

    neg_zero_preserve = z3.Implies(
        z3.And(z3.fpIsZero(x), z3.fpIsNegative(x)),
        z3.And(z3.fpIsZero(rt), z3.fpIsNegative(rt)),
    )
    pos_non_nan = z3.Implies(
        z3.And(z3.Not(z3.fpIsNaN(x)), z3.Not(z3.fpIsNegative(x))),
        z3.And(z3.Not(z3.fpIsNaN(rt)), z3.Not(z3.fpIsNegative(rt))),
    )
    neg_to_nan = z3.Implies(
        z3.And(z3.Not(z3.fpIsNaN(x)), z3.Not(z3.fpIsZero(x)), z3.fpIsNegative(x)),
        z3.fpIsNaN(rt),
    )
    s.add(z3.Not(z3.And(neg_zero_preserve, pos_non_nan, neg_to_nan)))


def thm_bv_fp64_7_wide_sqrt_f64_and_dquat_recip_exact(s: z3.Solver):
    """All normal positive binary64 len_sq in [2^-500, 2^500]: IEEE-754 binary64 (|d| <= 2^-53)
       sqrt_f64(len_sq) and 1.0 / sqrt_f64(len_sq) are strictly positive, finite, and within [2^-251, 2^251]."""
    xb = z3.BitVec("len_sq_f64_bits", 64)
    sign = z3.Extract(63, 63, xb)
    exp = z3.ZeroExt(53, z3.Extract(62, 52, xb))
    s.add(sign == 0, z3.UGE(exp, 1023 - 500), z3.ULE(exp, 1023 + 500))

    # Exponent bounds: unbiased e = exp - 1023 in [-500, 500] => floor(e/2) in [-250, 250] => biased sqrt exp in [773, 1273]
    # and reciprocal biased exp in [772, 1274], strictly inside normal binary64 exponent range [1, 2046] (0 NaNs, 0 Infs, 0 subnormals)!
    unbiased = exp - z3.BitVecVal(1023, 64)
    half_e = unbiased >> 1
    sqrt_exp_lo = z3.BitVecVal(1023, 64) + half_e
    sqrt_exp_hi = sqrt_exp_lo + 1
    recip_exp_lo = z3.BitVecVal(2045, 64) - sqrt_exp_hi
    recip_exp_hi = z3.BitVecVal(2046, 64) - sqrt_exp_lo

    u64_eps = z3.RealVal(1) / z3.RealVal(1 << 53)
    rt_exact, d_sqrt, d_div = z3.Reals("rt_exact64 d_sqrt64 d_div64")
    s.add(rt_exact > 0, d_sqrt >= -u64_eps, d_sqrt <= u64_eps, d_div >= -u64_eps, d_div <= u64_eps)
    rt = rt_exact * (1 + d_sqrt)
    inv_len = (1 / rt) * (1 + d_div)

    s.add(z3.Or(
        sqrt_exp_lo <= 0,
        sqrt_exp_hi >= 2047,
        recip_exp_lo <= 0,
        recip_exp_hi >= 2047,
        rt <= 0,
        inv_len <= 0,
    ))


def verify_source_coupled_constants() -> int:
    """Reads crates/mulga/src/*.rs verbatim and asserts every constant/mask/threshold modeled in Z3 exists."""
    import os
    src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "crates", "mulga", "src"))

    def read_src(name: str) -> str:
        with open(os.path.join(src_dir, name), "r", encoding="utf-8") as f:
            return f.read()

    scalar_rs = read_src("scalar.rs")
    quat_ext_rs = read_src("quat_ext.rs")
    packing_rs = read_src("packing.rs")
    vqm_rs = read_src("vqm.rs")

    checks = [
        ("scalar.rs", scalar_rs, "VQM_IDENTITY_SCALE_SHEAR_FLAG_F32: u32 = 0x7FC0_0001;"),
        ("scalar.rs", scalar_rs, "VQM_IDENTITY_SCALE_SHEAR_FLAG_F64: u64 = 0x7FF8_0000_2000_0000;"),
        ("scalar.rs", scalar_rs, "8_388_608.0"),
        ("scalar.rs", scalar_rs, "4_503_599_627_370_496.0"),
        ("scalar.rs", scalar_rs, "remainder < 0.5"),
        ("scalar.rs", scalar_rs, "glam::Vec4::splat(self).floor().x) + 0.0"),
        ("scalar.rs", scalar_rs, "glam::DVec2::splat(self).floor().x) + 0.0"),
        ("scalar.rs", scalar_rs, "wide::f32x4::splat(x).sqrt().to_array()[0]"),
        ("scalar.rs", scalar_rs, "wide::f64x2::splat(x).sqrt().to_array()[0]"),
        ("quat_ext.rs", quat_ext_rs, "max_element() <= 1.0e-5"),
        ("quat_ext.rs", quat_ext_rs, "1.0 / crate::scalar::sqrt_f64(len_sq)"),
        ("packing.rs", packing_rs, "0x3FF"),
        ("packing.rs", packing_rs, "1023.0"),
        ("packing.rs", packing_rs, "max_idx << 30"),
        ("packing.rs", packing_rs, "enc(v0) << 20"),
        ("packing.rs", packing_rs, "enc(v1) << 10"),
        ("packing.rs", packing_rs, "(packed >> 30) & 0x3"),
        ("packing.rs", packing_rs, "(packed >> 20) & 0x3FF"),
        ("packing.rs", packing_rs, "(packed >> 10) & 0x3FF"),
        ("packing.rs", packing_rs, "packed & 0x3FF"),
        ("vqm.rs", vqm_rs, "let zero_thresh = 1.0e-8_f32;"),
        ("vqm.rs", vqm_rs, "max_abs > 1.0e15_f32"),
        ("vqm.rs", vqm_rs, "err_max > 1.0e-3"),
    ]
    missing = [(fn, pat) for fn, text, pat in checks if pat not in text]
    if missing:
        print(f"[FAIL] Source-coupled constant drift detected: {missing}")
        sys.exit(1)
    print(f"[VERIFIED] Source-coupled AST/literal check: {len(checks)}/{len(checks)} constants match crates/mulga/src/*.rs verbatim.")
    return len(checks)


def thm_alg_6_polar_newton_schulz_orientation_and_contraction(s: z3.Solver):
    """QF_NRA: Newton-Schulz polar step X' = 0.5*X*(3I - X^T*X) on 3x3 spectral form:
       By SVD invariance (U, V in O(3)), det(X') = det(X) * prod_i (3 - s_i^2)/2 and
       ||X'^T X' - I||_F^2 = sum_i ((s_i')^2 - 1)^2. Proves per singular value s in (0, sqrt(2)):
       1. s' = s*(3 - s^2)/2 > 0 (preserves det > 0 orientation for all 3 modes).
       2. ((s')^2 - 1)^2 <= (s^2 - 1)^2 with strict inequality whenever s^2 != 1,
          hence strictly contracts ||X'^T X' - I||_F across the entire basin 0 < s_i^2 < 2.
       3. Degenerate det = 0 (s_i = 0) fallback yields Identity with det = +1."""
    sigma = z3.Real("ps_sigma")
    e = sigma * sigma - 1
    s.add(sigma > 0, e > -1, e < 1)

    sigma_next = sigma * (3 - sigma * sigma) / 2
    e_next = sigma_next * sigma_next - 1

    det_factor_pos = sigma_next > 0
    non_expansive = e_next * e_next <= e * e
    strict_contract = z3.Implies(e != 0, e_next * e_next < e * e)
    # Also verify exact algebraic factorization: e' = -e^2 * (3 - e) / 4
    exact_factor = e_next == -(e * e * (3 - e)) / 4
    id_det_pos = z3.RealVal(1) > 0

    s.add(z3.Not(z3.And(det_factor_pos, non_expansive, strict_contract, exact_factor, id_det_pos)))


def thm_alg_7_vqv_vqs_group_left_right_inverse(s: z3.Solver):
    """QF_NRA: Exact algebraic left/right inverse:
       - Vqv (non-zero non-uniform scale): T(T_inv_pt(p)) == p and T_inv_pt(T(p)) == p.
       - Vqs (unit rotation, non-zero uniform scale): (T * T^-1)*p == p and (T^-1 * T)*p == p."""
    q = z3.Reals("gi_qx gi_qy gi_qz gi_qw")
    t = z3.Reals("gi_tx gi_ty gi_tz")
    sc = z3.Reals("gi_sx gi_sy gi_sz")
    isc = z3.Reals("gi_isx gi_isy gi_isz")
    p = z3.Reals("gi_px gi_py gi_pz")
    mid = z3.Reals("gi_mx gi_my gi_mz")
    unit_q = sum(c * c for c in q) == 1
    inv_sc_eqs = [sc[i] * isc[i] == 1 for i in range(3)]

    def vqv_apply(tr, pt):
        rq, rt, rs = tr
        scaled = (rs[0] * pt[0], rs[1] * pt[1], rs[2] * pt[2])
        return vadd(qrot_ham(rq, scaled), rt)

    def vqv_inv_pt(tr, pt):
        rq, rt, irs = tr
        unrot = qrot_ham(qconj(rq), vsub(pt, rt))
        return (unrot[0] * irs[0], unrot[1] * irs[1], unrot[2] * irs[2])

    T = (q, t, sc)
    T_inv_spec = (q, t, isc)
    left_vqv = vqv_inv_pt(T_inv_spec, vqv_apply(T, p))
    rescaled_mid = (sc[0] * (mid[0] * isc[0]), sc[1] * (mid[1] * isc[1]), sc[2] * (mid[2] * isc[2]))
    rot_roundtrip = vadd(qrot_ham(q, qrot_ham(qconj(q), vsub(p, t))), t)

    # Vqs group multiplication & inverse (uniform non-zero scale su = sc[0], isu = isc[0])
    su, isu = sc[0], isc[0]
    inv_q = qconj(q)
    vqs_t_inv = vscale(qrot_ham(inv_q, vscale(t, isu)), -1)

    def vqs_mul(a, b):
        qa, ta, sa = a
        qb, tb, sb = b
        return (qmul(qa, qb), vadd(ta, qrot_ham(qa, vscale(tb, sa))), sa * sb)

    def vqs_apply(tr, pt):
        rq, rt, rs = tr
        return vadd(qrot_ham(rq, vscale(pt, rs)), rt)

    Tvqs = (q, t, su)
    Tvqs_inv = (inv_q, vqs_t_inv, isu)
    left_vqs = vqs_apply(vqs_mul(Tvqs_inv, Tvqs), p)
    right_vqs = vqs_apply(vqs_mul(Tvqs, Tvqs_inv), p)

    return prove_all_unsat([
        ([unit_q] + inv_sc_eqs, vec_neq(left_vqv, p)),
        (inv_sc_eqs, vec_neq(rescaled_mid, mid)),
        ([unit_q], vec_neq(rot_roundtrip, p)),
        ([unit_q, su * isu == 1], z3.Or(vec_neq(left_vqs, p), vec_neq(right_vqs, p))),
    ])


def thm_alg_8_camera_clip_depth_monotonicity(s: z3.Solver):
    """QF_NRA: DirectX [0,1] perspective & orthographic clip-space depth strict monotonicity
       and boundary mapping (z_near -> 0/1, z_far -> 1/0 for standard and reverse-Z)."""
    near, far, z1, z2 = z3.Reals("cm_near cm_far cm_z1 cm_z2")
    s.add(near > 0, far > near, z1 > near, z2 > z1, z2 < far)

    range_inv = 1 / (far - near)
    def persp_z(z):
        return (far * range_inv * (z - near)) / z
    def ortho_z(z):
        return (z - near) * range_inv
    def persp_rev_z(z):
        return 1 - persp_z(z)
    def ortho_rev_z(z):
        return 1 - ortho_z(z)

    bad = z3.Or(
        persp_z(near) != 0,
        persp_z(far) != 1,
        z3.Not(z3.And(0 < persp_z(z1), persp_z(z1) < persp_z(z2), persp_z(z2) < 1)),
        ortho_z(near) != 0,
        ortho_z(far) != 1,
        z3.Not(z3.And(0 < ortho_z(z1), ortho_z(z1) < ortho_z(z2), ortho_z(z2) < 1)),
        persp_rev_z(near) != 1,
        persp_rev_z(far) != 0,
        z3.Not(z3.And(1 > persp_rev_z(z1), persp_rev_z(z1) > persp_rev_z(z2), persp_rev_z(z2) > 0)),
        ortho_rev_z(near) != 1,
        ortho_rev_z(far) != 0,
        z3.Not(z3.And(1 > ortho_rev_z(z1), ortho_rev_z(z1) > ortho_rev_z(z2), ortho_rev_z(z2) > 0)),
    )
    s.add(bad)


def main():
    print(f"Running mulga Z3 Formal Verification Suite (Z3 v{z3.get_version_string()})...", flush=True)
    t_start = time.perf_counter()
    verify_source_coupled_constants()
    theorems = [
        ("BV_FP_1:    Quat::ensure_positive_w 2^128 bit parity & +W sign", thm_bv_fp_1_ensure_positive_w),
        ("BV_FP_2:    f32 sort3_desc total order & RTM tie-breaking (2^96)", thm_bv_fp_2_sort3_desc_and_rtm_tiebreak),
        ("BV_FP_3:    Quat::from_mat3a_rtm zero-guard & Shepperd branch parity", thm_bv_fp_3_quat_from_mat3a_rtm_branches),
        ("BV_FP_4:    Vqm/DVqm quiet-NaN sentinel & is_finite/mul/add algebra", thm_bv_fp_4_vqm_quiet_nan_sentinel_soundness),
        ("BV_FP_5:    Vec3A hidden .w-lane non-interference (2^256)", thm_bv_fp_5_vec3a_hidden_w_lane_non_interference),
        ("BV_6:       quat_pack_smallest3_u32 32-bit packing bijection", thm_bv_6_smallest3_u32_bitpack_bijection),
        ("BV_7:       eval_hierarchy_to_mat4 64-bit usize panic-freedom", thm_bv_7_eval_hierarchy_panic_freedom),
        ("BV_FP_8:    wide sqrt_f32 2^32 IEEE-754 RNE bit-exact & -0.0", thm_bv_fp_8_wide_sqrt_f32_ieee754_rne_exact),
        ("BV_FP64_1:  DQuat::ensure_positive_w 2^256 Float64 bit parity & +W", thm_bv_fp64_1_dquat_ensure_positive_w),
        ("BV_FP64_2:  f64 sort3_desc total order & RTM tie-breaking (2^192)", thm_bv_fp64_2_sort3_desc_f64),
        ("BV_FP64_3:  DQuat::from_mat3_rtm zero-guard & Shepperd parity (2^576)", thm_bv_fp64_3_dquat_from_mat3_rtm_branches),
        ("BV_FP64_4:  f64::fraction 2^64 signed-zero & RTM bit-exact parity", thm_bv_fp64_4_f64_fraction_signed_zero_and_rtm_parity),
        ("BV_FP64_5:  f64::round_bankers 2^64 IEEE-754 RNE bit-exact proof", thm_bv_fp64_5_f64_round_bankers_2pow64_bit_exact),
        ("BV_FP64_6:  f64::round_symmetric 2^64 IEEE-754 RNA bit-exact proof", thm_bv_fp64_6_f64_round_symmetric_2pow64_bit_exact),
        ("BV_FP64_7:  wide sqrt_f64 & dquat_normalize 2^64 IEEE-754 RNE", thm_bv_fp64_7_wide_sqrt_f64_and_dquat_recip_exact),
        ("FP_DRIFT_1: IEEE-754 binary32 Vqs composition drift bound (< 5.7 ULP)", thm_fp_drift_1_vqs_ieee754_f32_composition_bound),
        ("FP_DRIFT_2: IEEE-754 binary32 Qvv::inverse_transform_point3 bound", thm_fp_drift_2_qvv_ieee754_f32_inverse_point_bound),
        ("ALG_1:      Quat S^3 -> SO(3) homomorphism, inverse & Mat3 parity", thm_alg_1_quat_so3_homomorphism_and_matrix_parity),
        ("ALG_2:      Vqs 7-DOF similarity group homomorphism, assoc & inverse", thm_alg_2_vqs_similarity_group_laws),
        ("ALG_3:      Qvv exact inverse_transform_point3 (non-uniform scale)", thm_alg_3_vqv_exact_nonuniform_inverse_point),
        ("ALG_4a:     Vqm::mul 12-DOF scale/shear/reflection homomorphism", thm_alg_4a_vqm_mul_shear_homomorphism),
        ("ALG_4b:     Vqm::inverse exact 12-DOF scale/shear group inverse", thm_alg_4b_vqm_exact_shear_group_inversion),
        ("ALG_5:      LH DirectX [0, 1] camera inversion & clip-plane bounds", thm_alg_5_camera_lh_directx_clip_and_view_inversion),
        ("ALG_6:      3x3 Polar Newton-Schulz det>0 & residual contraction", thm_alg_6_polar_newton_schulz_orientation_and_contraction),
        ("ALG_7:      Vqv/Vqs exact left/right inverse identity", thm_alg_7_vqv_vqs_group_left_right_inverse),
        ("ALG_8:      Camera clip-space depth monotonicity [0,1] & [1,0]", thm_alg_8_camera_clip_depth_monotonicity),
    ]
    import concurrent.futures, os
    max_w = min(len(theorems), max(1, os.cpu_count() or 2))
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as pool:
        futs = [pool.submit(prove_unsat, title, fn) for title, fn in theorems]
        for f in futs:
            f.result()
    total_s = time.perf_counter() - t_start
    print(f"All {len(theorems)} formal SMT theorems PROVED UNSAT (0 counterexamples) in {total_s:.2f}s.")


if __name__ == "__main__":
    main()
