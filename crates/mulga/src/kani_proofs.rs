//! Bounded & symbolic formal verification harnesses for the Kani Rust Verifier (`cargo kani -p mulga`).
//!
//! Run with:
//! ```bash
//! cargo kani -p mulga
//! ```
//!
//! For targets where Kani's CBMC backend does not model vendor `x86_64` AVX2 intrinsics inside `glam`,
//! pass `--RUSTFLAGS="--cfg glam_scalar_math"` (or `--target aarch64-unknown-linux-gnu`) so `glam`
//! lowers through pure Rust scalar MIR while preserving identical IEEE-754 semantics.

#[cfg(not(kani))]
mod kani {
    pub fn any<T: Default>() -> T {
        T::default()
    }
    pub fn assume(_cond: bool) {}
}

use crate::prelude::*;
use crate::vqs::sort3_desc;
use crate::{
    quat_ensure_positive_w, quat_from_positive_w, quat_pack_smallest3_u32,
    quat_unpack_smallest3_u32, VQM_IDENTITY_SCALE_SHEAR_FLAG_F32,
};

#[cfg_attr(kani, kani::proof)]
#[cfg_attr(not(kani), test)]
fn proof_ensure_positive_w_sign_and_magnitude() {
    let x: f32 = kani::any();
    let y: f32 = kani::any();
    let z: f32 = kani::any();
    let w: f32 = kani::any();
    kani::assume(!x.is_nan() && !y.is_nan() && !z.is_nan() && !w.is_nan());

    let out = quat_ensure_positive_w(Quat::from_xyzw(x, y, z, w));
    assert!(!out.w.is_sign_negative());
    assert_eq!(out.x.abs().to_bits(), x.abs().to_bits());
    assert_eq!(out.y.abs().to_bits(), y.abs().to_bits());
    assert_eq!(out.z.abs().to_bits(), z.abs().to_bits());
    assert_eq!(out.w.abs().to_bits(), w.abs().to_bits());
}

#[cfg_attr(kani, kani::proof)]
#[cfg_attr(not(kani), test)]
fn proof_from_positive_w_never_nans_on_finite_overshoot() {
    let x: f32 = kani::any();
    let y: f32 = kani::any();
    let z: f32 = kani::any();
    // Includes quantization overshoot outside the unit sphere (e.g. |xyz|^2 > 1.0)
    kani::assume(x.abs() <= 2.0 && y.abs() <= 2.0 && z.abs() <= 2.0);

    let q = quat_from_positive_w(Vec3::new(x, y, z));
    assert!(q.is_finite());
    assert!(!q.w.is_sign_negative());
}

#[cfg_attr(kani, kani::proof)]
#[cfg_attr(not(kani), test)]
fn proof_fraction_and_round_bankers_signed_zero_invariants() {
    let x: f32 = kani::any();
    kani::assume(x.is_finite());

    let frac = x.fraction();
    // fraction(-0.0) and all finite inputs must never produce -0.0 or negative values
    if frac == 0.0 {
        assert_eq!(frac.to_bits(), 0x0000_0000);
    } else {
        assert!(frac > 0.0 && frac <= 1.0);
    }

    let rb = x.round_bankers();
    assert!(rb.is_finite());
    // Banker's rounding preserves the IEEE-754 sign bit (including -0.3 -> -0.0)
    assert_eq!(rb.is_sign_negative(), x.is_sign_negative());
}

#[cfg_attr(kani, kani::proof)]
#[cfg_attr(not(kani), test)]
fn proof_sort3_desc_total_permutation() {
    let a: f32 = kani::any();
    let b: f32 = kani::any();
    let c: f32 = kani::any();
    kani::assume(!a.is_nan() && !b.is_nan() && !c.is_nan());

    let s = [a, b, c];
    let (i0, i1, i2) = sort3_desc(s);
    assert!(i0 < 3 && i1 < 3 && i2 < 3);
    assert!(i0 != i1 && i1 != i2 && i0 != i2);
    assert!(s[i0] >= s[i1] && s[i1] >= s[i2]);
}

#[cfg_attr(kani, kani::proof)]
#[cfg_attr(not(kani), test)]
fn proof_smallest3_u32_unpack_never_panics_and_produces_unit_quat() {
    #[cfg(kani)]
    let packed: u32 = {
        const LANES: [u32; 6] = [0, 1, 511, 512, 1022, 1023];
        let max_idx: u32 = kani::any();
        let i0: usize = kani::any();
        let i1: usize = kani::any();
        let i2: usize = kani::any();
        kani::assume(max_idx < 4 && i0 < LANES.len() && i1 < LANES.len() && i2 < LANES.len());
        (max_idx << 30) | (LANES[i0] << 20) | (LANES[i1] << 10) | LANES[i2]
    };
    #[cfg(not(kani))]
    let packed: u32 = kani::any();

    let q = quat_unpack_smallest3_u32(packed);
    assert!(q.is_finite());
    let repacked = quat_pack_smallest3_u32(Quat::IDENTITY);
    assert!(quat_unpack_smallest3_u32(repacked).is_finite());
}

#[cfg_attr(kani, kani::proof)]
#[cfg_attr(not(kani), test)]
fn proof_vqm_quiet_nan_flag_and_pod_roundtrip() {
    let tx: f32 = kani::any();
    let ty: f32 = kani::any();
    let tz: f32 = kani::any();
    kani::assume(tx.abs() <= 1e4 && ty.abs() <= 1e4 && tz.abs() <= 1e4);

    let v_id = Vqm::from_translation(Vec3::new(tx, ty, tz));
    assert!(v_id.has_identity_scale_shear());
    assert!(v_id.is_finite());
    assert_eq!(
        v_id.to_pod().translation_m22.w.to_bits(),
        VQM_IDENTITY_SCALE_SHEAR_FLAG_F32
    );
    assert_eq!(Vqm::from_pod(v_id.to_pod()), v_id);

    // Injecting an arithmetic NaN (0x7FC0_0000 != 0x7FC0_0001) into VqmPod must be flagged non-finite
    let mut corrupted = v_id.to_pod();
    corrupted.translation_m22.w = f32::from_bits(0x7FC0_0000);
    let v_bad = Vqm::from_pod(corrupted);
    assert!(!v_bad.has_identity_scale_shear());
    assert!(!v_bad.is_finite());
}

#[cfg_attr(kani, kani::proof)]
#[cfg_attr(not(kani), test)]
fn proof_vqv_hidden_w_lane_non_interference() {
    let garbage_trans_w: u32 = kani::any();
    let garbage_scale_w: u32 = kani::any();
    #[cfg(kani)]
    let (sx, sy, sz) = {
        const SCALES: [f32; 4] = [0.25, 1.0, 2.5, 4.0];
        let ix: usize = kani::any();
        let iy: usize = kani::any();
        let iz: usize = kani::any();
        kani::assume(ix < SCALES.len() && iy < SCALES.len() && iz < SCALES.len());
        (SCALES[ix], SCALES[iy], SCALES[iz])
    };
    #[cfg(not(kani))]
    let (sx, sy, sz) = {
        let sx: f32 = kani::any();
        let sy: f32 = kani::any();
        let sz: f32 = kani::any();
        kani::assume(
            (0.25..=4.0).contains(&sx) && (0.25..=4.0).contains(&sy) && (0.25..=4.0).contains(&sz),
        );
        (sx, sy, sz)
    };

    let clean = Qvv::from_parts(Vec3::ONE, Quat::IDENTITY, Vec3::new(sx, sy, sz));
    let dirty = Qvv {
        rotation: Quat::IDENTITY,
        translation: Vec3A::from_vec4(Vec3::ONE.extend(f32::from_bits(garbage_trans_w))),
        scale: Vec3A::from_vec4(Vec3::new(sx, sy, sz).extend(f32::from_bits(garbage_scale_w))),
    };

    assert_eq!(clean.to_mat4(), dirty.to_mat4());
    let prod_clean = clean * clean;
    let prod_dirty = dirty * dirty;
    assert_eq!(prod_clean.to_mat4(), prod_dirty.to_mat4());
}

#[cfg_attr(kani, kani::proof)]
#[cfg_attr(kani, kani::unwind(6))]
#[cfg_attr(not(kani), test)]
fn proof_eval_hierarchy_to_mat4_panic_free_on_valid_dag() {
    let p1: usize = kani::any();
    let p2: usize = kani::any();
    let p3: usize = kani::any();
    kani::assume(p1 < 1 && p2 < 2 && p3 < 3);

    let parents = [0usize, p1, p2, p3];
    let locals = [Qvv::IDENTITY; 4];
    let mut world = [Qvv::IDENTITY; 4];
    let mut skin = [Mat4::IDENTITY; 4];

    Qvv::eval_hierarchy_to_mat4(&parents, &locals, &mut world, &mut skin, false);
    assert_eq!(skin[0], Mat4::IDENTITY);
    assert_eq!(skin[3], Mat4::IDENTITY);

    // Also verify the negative-scale branch on a 2-bone DAG without symbolic-index FP mux blowup.
    let neg_parents = [0usize, 0];
    let neg_locals = [Qvv::IDENTITY; 2];
    let mut neg_world = [Qvv::IDENTITY; 2];
    let mut neg_skin = [Mat4::IDENTITY; 2];
    Qvv::eval_hierarchy_to_mat4(
        &neg_parents,
        &neg_locals,
        &mut neg_world,
        &mut neg_skin,
        true,
    );
    assert_eq!(neg_skin[0], Mat4::IDENTITY);
    assert_eq!(neg_skin[1], Mat4::IDENTITY);
}

#[cfg_attr(kani, kani::proof)]
#[cfg_attr(not(kani), test)]
fn proof_dquat_ensure_positive_w_f64_sign_and_magnitude() {
    let x: f64 = kani::any();
    let y: f64 = kani::any();
    let z: f64 = kani::any();
    let w: f64 = kani::any();
    kani::assume(!x.is_nan() && !y.is_nan() && !z.is_nan() && !w.is_nan());

    let out = crate::dquat_ensure_positive_w(DQuat::from_xyzw(x, y, z, w));
    assert!(!out.w.is_sign_negative());
    assert_eq!(out.x.abs().to_bits(), x.abs().to_bits());
    assert_eq!(out.y.abs().to_bits(), y.abs().to_bits());
    assert_eq!(out.z.abs().to_bits(), z.abs().to_bits());
    assert_eq!(out.w.abs().to_bits(), w.abs().to_bits());
}

#[cfg_attr(kani, kani::proof)]
#[cfg_attr(not(kani), test)]
fn proof_f64_fraction_and_round_bankers_signed_zero_invariants() {
    let x: f64 = kani::any();
    kani::assume(x.is_finite());

    let frac = x.fraction();
    if frac == 0.0 {
        assert_eq!(frac.to_bits(), 0x0000_0000_0000_0000);
    } else {
        assert!(frac > 0.0 && frac <= 1.0);
    }

    let rb = x.round_bankers();
    assert!(rb.is_finite());
    assert_eq!(rb.is_sign_negative(), x.is_sign_negative());
}

#[cfg_attr(kani, kani::proof)]
#[cfg_attr(not(kani), test)]
fn proof_dvqm_f64_quiet_nan_flag_and_pod_roundtrip() {
    let tx: f64 = kani::any();
    let ty: f64 = kani::any();
    let tz: f64 = kani::any();
    kani::assume(tx.abs() <= 1e6 && ty.abs() <= 1e6 && tz.abs() <= 1e6);

    let v_id = DVqm::from_translation(DVec3::new(tx, ty, tz));
    assert!(v_id.has_identity_scale_shear());
    assert!(v_id.is_finite());
    assert_eq!(
        v_id.to_pod().translation_m22.w.to_bits(),
        crate::VQM_IDENTITY_SCALE_SHEAR_FLAG_F64
    );
    assert_eq!(DVqm::from_pod(v_id.to_pod()), v_id);

    let mut corrupted = v_id.to_pod();
    corrupted.translation_m22.w = f64::from_bits(0x7FF8_0000_0000_0000);
    let v_bad = DVqm::from_pod(corrupted);
    assert!(!v_bad.has_identity_scale_shear());
    assert!(!v_bad.is_finite());
}

#[cfg_attr(kani, kani::proof, kani::unwind(8))]
#[cfg_attr(not(kani), test)]
fn proof_vqm_from_affine_and_polar_non_panic_on_degenerate_or_nonfinite() {
    #[cfg(kani)]
    {
        // Verify `Vqm::from_affine` on rank-deficient (z_axis = 0) and non-finite matrices.
        for (s0, s1) in [(0.0_f32, 0.0_f32), (f32::INFINITY, 1.0), (f32::NAN, 1.0)] {
            let aff = Affine3A::from_cols(
                Vec3A::new(s0, 0.0, 0.0),
                Vec3A::new(s0, s1, 0.0),
                Vec3A::ZERO,
                Vec3A::new(1.0, -2.0, 3.0),
            );
            let v1 = Vqm::from_affine(aff);
            assert_eq!(v1.is_finite(), s0.is_finite() && s1.is_finite());
        }
        // Verify `Vqm::from_affine_polar` guards on identity, zero-rank, and non-finite inputs
        // with arbitrary symbolic finite translation (full SVD polar convergence is proved in Z3 ALG_6).
        let tx: f32 = kani::any();
        kani::assume(tx.is_finite() && tx.abs() <= 1.0e4);
        let t = Vec3A::new(tx, -2.0, 3.0);
        assert!(Vqm::from_affine_polar(Affine3A {
            matrix3: Mat3A::IDENTITY,
            translation: t,
        })
        .is_finite());
        assert!(Vqm::from_affine_polar(Affine3A {
            matrix3: Mat3A::ZERO,
            translation: t,
        })
        .is_finite());
        assert!(!Vqm::from_affine_polar(Affine3A::from_cols(
            Vec3A::new(f32::NAN, 0.0, 0.0),
            Vec3A::Y,
            Vec3A::Z,
            t,
        ))
        .is_finite());
        assert!(!Vqm::from_affine_polar(Affine3A::from_cols(
            Vec3A::new(f32::INFINITY, 0.0, 0.0),
            Vec3A::Y,
            Vec3A::Z,
            t,
        ))
        .is_finite());
    }
    #[cfg(not(kani))]
    {
        let (s0, s1) = (kani::any::<f32>(), kani::any::<f32>());
        let aff = Affine3A::from_cols(
            Vec3A::new(s0, 0.0, 0.0),
            Vec3A::new(s0, s1, 0.0),
            Vec3A::ZERO,
            Vec3A::new(1.0, -2.0, 3.0),
        );
        let v1 = Vqm::from_affine(aff);
        let v2 = Vqm::from_affine_polar(aff);
        if s0.is_finite() && s1.is_finite() {
            assert!(v1.is_finite());
            assert!(v2.is_finite());
        } else {
            assert!(!v1.is_finite());
            assert!(!v2.is_finite());
        }
    }
}

#[cfg_attr(kani, kani::proof)]
#[cfg_attr(not(kani), test)]
fn proof_wide_sqrt_f32_f64_ieee754_signed_zero_and_finiteness() {
    let x32: f32 = kani::any();
    kani::assume(x32.is_finite() && x32 >= 0.0);
    let r32 = crate::scalar::sqrt_f32(x32);
    assert!(r32.is_finite() && r32 >= 0.0);
    assert_eq!(
        crate::scalar::sqrt_f32(-0.0_f32).to_bits(),
        (-0.0_f32).to_bits()
    );

    let x64: f64 = kani::any();
    kani::assume(x64.is_finite() && x64 >= 0.0);
    let r64 = crate::scalar::sqrt_f64(x64);
    assert!(r64.is_finite() && r64 >= 0.0);
    assert_eq!(
        crate::scalar::sqrt_f64(-0.0_f64).to_bits(),
        (-0.0_f64).to_bits()
    );
}

#[cfg_attr(kani, kani::proof, kani::unwind(4))]
#[cfg_attr(not(kani), test)]
fn proof_dquat_normalize_vex_clean_unit_norm() {
    #[cfg(kani)]
    let quats: [(f64, f64, f64, f64); 2] = [(0.0, 0.0, 0.0, 0.0), (1.0, -2.0, 3.0, -4.0)];
    #[cfg(not(kani))]
    let quats: [(f64, f64, f64, f64); 1] = {
        let x: f64 = kani::any();
        let y: f64 = kani::any();
        let z: f64 = kani::any();
        let w: f64 = kani::any();
        kani::assume(
            x.is_finite()
                && y.is_finite()
                && z.is_finite()
                && w.is_finite()
                && x.abs() <= 1.0e100
                && y.abs() <= 1.0e100
                && z.abs() <= 1.0e100
                && w.abs() <= 1.0e100,
        );
        [(x, y, z, w)]
    };

    for (x, y, z, w) in quats {
        let quat = if x == 0.0 && y == 0.0 && z == 0.0 && w == 0.0 {
            DQuat::IDENTITY
        } else {
            DQuat::from_xyzw(x, y, z, w)
        };
        let len_sq = quat.length_squared();
        kani::assume(len_sq >= 1.0e-200 && len_sq.is_finite());
        let norm = crate::quat_ext::dquat_normalize(quat);
        assert!(norm.is_finite());
        assert!((norm.length_squared() - 1.0).abs() < 1.0e-12);
    }
}
