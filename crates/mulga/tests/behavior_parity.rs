#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::too_many_lines
)]
#![forbid(unsafe_code)]

use approx::assert_relative_eq;
use mulga::prelude::*;
use mulga::*;
use proptest::prelude::*;

#[test]
fn test_scalar_extensions_and_angles() {
    // RTM symmetric rounding: halfway cases round away from zero
    assert_eq!(2.5_f32.round_symmetric(), 3.0);
    assert_eq!((-2.5_f32).round_symmetric(), -3.0);
    assert_eq!(2.5_f64.round_symmetric(), 3.0);
    assert_eq!((-2.5_f64).round_symmetric(), -3.0);

    // Exponential scale interpolation (geometric midpoint of 2 and 8 is 4; -2 and -8 is -4)
    assert_relative_eq!(eerp(2.0_f32, 8.0_f32, 0.5), 4.0, epsilon = 1e-5);
    assert_relative_eq!(eerp(-2.0_f64, -8.0_f64, 0.5), -4.0, epsilon = 1e-12);

    let a = degrees(90.0);
    assert_relative_eq!(a.to_radians(), core::f32::consts::FRAC_PI_2, epsilon = 1e-6);
    assert_relative_eq!((a * 2.0).to_degrees(), 180.0, epsilon = 1e-5);
}

#[test]
fn test_quat_hemisphere_drop_w_and_packing() {
    // IEEE -0.0 sign-bit check flips all lanes so W becomes +0.0
    let q_neg_zero = Quat::from_xyzw(1.0, 0.0, 0.0, -0.0);
    let q_pos = q_neg_zero.ensure_positive_w();
    assert!(!q_pos.w.is_sign_negative());
    assert_eq!(q_pos.x, -1.0);

    let q = Quat::from_euler(EulerRot::YXZ, 0.65, -0.95, 1.35).normalize();
    let dropped = quat_pack_drop_w(q);
    let unpacked = quat_unpack_drop_w(dropped);
    assert!(q.are_same_orientation(unpacked, 1e-5));

    let s3 = quat_unpack_smallest3_u32(quat_pack_smallest3_u32(q));
    assert!(q.are_same_orientation(s3, 2e-3));

    // Log / Exp round-trip
    let q_pos_w = q.ensure_positive_w();
    let q_rt = q_pos_w.log_rtm().exp_rtm();
    assert!(q_pos_w.are_same_orientation(q_rt, 1e-5));

    // f16 half-float vector packing via half + bytemuck
    let v = Vec4::new(1.0, -0.5, 3.25, 65504.0);
    let packed = vector_pack_half(v);
    let v_rt = vector_unpack_half(packed);
    assert_relative_eq!(v, v_rt, epsilon = 1e-3);
}

#[test]
fn test_vq_vqs_qvv_and_vqm_behavioral_compatibility() {
    // 1. Vq (glamx::Pose3A) -> Vqs -> Qvv (Vqv) -> Vqm -> Affine3A conversion lattice
    let pose = Vq::from_parts(
        Vec3A::new(3.0, -4.0, 5.0),
        Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), 0.8),
    );
    let vqs = Vqs::from(pose);
    let qvv = Qvv::from(vqs);
    let vqm = Vqm::from(qvv);
    assert!(vqm.has_identity_scale_shear());

    let p = Vec3::new(1.5, -2.0, 0.75);
    let p_pose = Vec3::from(pose.transform_point(Vec3A::from(p)));
    assert_relative_eq!(vqs * p, p_pose, epsilon = 1e-5);
    assert_relative_eq!(qvv * p, p_pose, epsilon = 1e-5);
    assert_relative_eq!(vqm * p, p_pose, epsilon = 1e-5);
    assert_relative_eq!(vqm.to_affine().transform_point3(p), p_pose, epsilon = 1e-5);

    // 2. Vqs slerp uses eerp when scales share sign, and linear lerp when crossing zero
    let s0 = Vqs::from_parts(Vec3::ZERO, Quat::IDENTITY, 2.0);
    let s1 = Vqs::from_parts(Vec3::new(10.0, 0.0, 0.0), Quat::IDENTITY, 8.0);
    assert_relative_eq!(s0.slerp(s1, 0.5).scale(), 4.0, epsilon = 1e-5);

    let s_neg = Vqs::from_parts(Vec3::ZERO, Quat::IDENTITY, -2.0);
    assert_relative_eq!(s_neg.slerp(s0, 0.5).scale(), 0.0, epsilon = 1e-6);

    // 3. Qvv (Vqv) exact inverse_transform_point3 under non-uniform scale & Pod round-trip
    let bone = Qvv::from_parts(
        Vec3::new(4.0, -2.5, 9.0),
        Quat::from_euler(EulerRot::XYZ, 0.3, -0.7, 1.2),
        Vec3::new(2.0, 0.5, 3.0),
    );
    let world_pt = bone * p;
    assert_relative_eq!(
        world_pt,
        bone.to_affine().transform_point3(p),
        epsilon = 1e-5
    );
    assert_relative_eq!(bone.inverse_transform_point3(world_pt), p, epsilon = 1e-5);

    let pod = bone.to_pod();
    let pod_bytes: &[u8] = bytemuck::bytes_of(&pod);
    let pod_back: &QvvPod = bytemuck::from_bytes(pod_bytes);
    assert_relative_eq!(Qvv::from_pod(*pod_back), bone, epsilon = 1e-6);

    // 4. Negative-scale reflection in Qvv * Qvv matches Affine3A * Affine3A
    let mirror_parent = Qvv::from_parts(
        Vec3::new(1.0, 2.0, 3.0),
        Quat::from_euler(EulerRot::XYZ, 0.2, 0.5, -0.3),
        Vec3::new(-1.0, 1.0, 1.0),
    );
    let child = Qvv::from_parts(
        Vec3::new(-2.0, 0.5, 4.0),
        Quat::from_euler(EulerRot::XYZ, -0.4, 0.1, 0.8),
        Vec3::new(2.0, 2.0, 2.0),
    );
    let composed_qvv = mirror_parent * child;
    let composed_aff = mirror_parent.to_affine() * child.to_affine();
    assert_relative_eq!(
        composed_qvv.transform_point3(p),
        composed_aff.transform_point3(p),
        epsilon = 1e-4
    );

    // 5. Vqm polar decomposition (via glamx::Svd3A) on a sheared + mirrored Affine3A
    let sheared_aff = Affine3A::from_cols(
        Vec3A::new(-2.0, 0.4, -0.15),
        Vec3A::new(0.25, 0.85, 0.3),
        Vec3A::new(0.1, -0.2, 1.6),
        Vec3A::new(5.0, -3.0, 2.0),
    );
    let vqm_decomp = Vqm::from_affine(sheared_aff);
    assert!(!vqm_decomp.has_identity_scale_shear());
    assert_relative_eq!(
        vqm_decomp.to_affine().transform_point3(p),
        sheared_aff.transform_point3(p),
        epsilon = 1e-4
    );
    assert_relative_eq!(
        vqm_decomp * vqm_decomp.inverse(),
        Vqm::IDENTITY,
        epsilon = 1e-4
    );

    // 6. Vqm bytemuck::Pod zero-copy & quiet-NaN PartialEq reflexivity / unflagged-identity equivalence
    assert_eq!(core::mem::size_of::<Vqm>(), 64);
    assert_eq!(core::mem::size_of::<DVqm>(), 128);
    assert_eq!(Vqm::IDENTITY, Vqm::IDENTITY);
    assert_eq!(DVqm::IDENTITY, DVqm::IDENTITY);
    let vqm_s2 = Vqm::from_scale_rotation_translation(Vec3::splat(2.0), Quat::IDENTITY, Vec3::ZERO);
    let vqm_unflagged_id = vqm_s2 * vqm_s2.inverse();
    assert!(!vqm_unflagged_id.has_identity_scale_shear());
    assert_eq!(vqm_unflagged_id, Vqm::IDENTITY);

    let vqm_pod = Vqm::IDENTITY.to_pod();
    let raw_vqm_bytes = bytemuck::bytes_of(&vqm_pod);
    let cast_vqm_pod: &VqmPod = bytemuck::from_bytes(raw_vqm_bytes);
    assert_eq!(Vqm::from_pod(*cast_vqm_pod), Vqm::IDENTITY);
}

#[test]
fn test_rtm_1to1_bankers_fraction_camera_and_no_scale_ops() {
    // Banker's rounding (half to even) + IEEE-754 negative-zero preservation
    assert_eq!(round_bankers(2.5_f32), 2.0);
    assert_eq!(round_bankers(1.5_f32), 2.0);
    assert_eq!(round_bankers(-2.5_f32), -2.0);
    assert_eq!(round_bankers(-1.5_f32), -2.0);
    assert!(round_bankers(-0.3_f32).is_sign_negative());
    assert_eq!(round_bankers(2.5_f64), 2.0);
    assert_eq!(round_bankers(-2.5_f64), -2.0);

    // scalar_fraction(x) == x - floor(x), including (-0.0).fraction() -> +0.0 (0x0000_0000, caught by 2^32 proof!)
    assert_eq!(fraction(-0.0_f32).to_bits(), 0x0000_0000);
    assert_eq!(fraction(-0.0_f64).to_bits(), 0x0000_0000_0000_0000);
    assert_relative_eq!(fraction(1.75_f32), 0.75, epsilon = 1e-6);
    assert_relative_eq!(fraction(-1.25_f64), 0.75, epsilon = 1e-12);

    // Angled compound assignment symmetry with Anglef
    let mut ad = degrees_d(45.0);
    ad += degrees_d(45.0);
    ad *= 2.0;
    ad /= 4.0;
    ad -= degrees_d(15.0);
    assert_relative_eq!(ad.to_degrees(), 30.0, epsilon = 1e-12);

    // Quat near_identity, normalize_deterministic, and zero-matrix from_mat3*_rtm
    assert!(Quat::IDENTITY.near_identity_default());
    assert!((-DQuat::IDENTITY).near_identity_default());
    let unnorm = Quat::from_xyzw(1.0, 2.0, -3.0, 4.0);
    assert_relative_eq!(
        unnorm.normalize_deterministic().length(),
        1.0,
        epsilon = 1e-6
    );
    assert_eq!(Vqs::from_mat3a(Mat3A::ZERO).rotation, Quat::IDENTITY);
    assert_eq!(DVqs::from_mat3(DMat3::ZERO).rotation, DQuat::IDENTITY);
    assert_eq!(Vqv::from_mat3a(Mat3A::ZERO).rotation, Quat::IDENTITY);
    assert_eq!(DVqv::from_mat3(DMat3::ZERO).rotation, DQuat::IDENTITY);

    // lerp_no_scale & slerp_no_scale preserve start.scale
    let a = Vqs::from_parts(Vec3::ZERO, Quat::IDENTITY, 3.5);
    let b = Vqs::from_parts(Vec3::new(10.0, 0.0, 0.0), Quat::from_rotation_z(1.0), 9.0);
    assert_eq!(a.lerp_no_scale(b, 0.5).scale(), 3.5);
    assert_eq!(a.slerp_no_scale(b, 0.5).scale(), 3.5);

    let qa = Vqv::from_parts(Vec3::ZERO, Quat::IDENTITY, Vec3::new(2.0, 3.0, 4.0));
    let qb = Vqv::from_parts(Vec3::ONE, Quat::from_rotation_x(0.8), Vec3::splat(9.0));
    assert_eq!(qa.lerp_no_scale(qb, 0.5).scale, Vec3A::new(2.0, 3.0, 4.0));
    assert_eq!(qa.slerp_no_scale(qb, 0.5).scale, Vec3A::new(2.0, 3.0, 4.0));

    // Camera look_at * view_look_at == IDENTITY & [0, 1] LH DirectX depth clip planes
    let eye = Vec3::new(3.0, 4.0, -10.0);
    let target = Vec3::new(0.0, 1.0, 0.0);
    let cam = matrix_look_at(eye, target, Vec3::Y);
    let view = view_look_at(eye, target, Vec3::Y);
    assert_relative_eq!(
        (cam * view).transform_point3(Vec3::new(1.0, 2.0, 3.0)),
        Vec3::new(1.0, 2.0, 3.0),
        epsilon = 1e-5
    );

    let proj = proj_perspective_fov(core::f32::consts::FRAC_PI_3, 16.0 / 9.0, 0.1, 100.0);
    let near_clip = proj * Vec4::new(0.0, 0.0, 0.1, 1.0);
    let far_clip = proj * Vec4::new(0.0, 0.0, 100.0, 1.0);
    assert_relative_eq!(near_clip.z / near_clip.w, 0.0, epsilon = 1e-6);
    assert_relative_eq!(far_clip.z / far_clip.w, 1.0, epsilon = 1e-6);
}

#[cfg(feature = "serde")]
#[test]
fn test_serde_roundtrip() {
    let qvv = Qvv::from_parts(
        Vec3::new(1.0, 2.0, 3.0),
        Quat::from_rotation_y(0.5),
        Vec3::new(1.0, 2.0, 0.5),
    );
    let json = serde_json::to_string(&qvv).unwrap();
    let back: Qvv = serde_json::from_str(&json).unwrap();
    assert_relative_eq!(qvv, back, epsilon = 1e-6);
}

proptest! {
    #[test]
    fn prop_dvqm_exact_group_laws_with_nonuniform_scale_and_shear(
        rx1 in -3.0f64..3.0, ry1 in -3.0f64..3.0, rz1 in -3.0f64..3.0,
        tx1 in -20.0f64..20.0, ty1 in -20.0f64..20.0, tz1 in -20.0f64..20.0,
        sx1 in 0.25f64..4.0, sy1 in 0.25f64..4.0, sz1 in 0.25f64..4.0,
        rx2 in -3.0f64..3.0, ry2 in -3.0f64..3.0, rz2 in -3.0f64..3.0,
        tx2 in -20.0f64..20.0, ty2 in -20.0f64..20.0, tz2 in -20.0f64..20.0,
        sx2 in 0.25f64..4.0, sy2 in 0.25f64..4.0, sz2 in 0.25f64..4.0,
        rx3 in -3.0f64..3.0, ry3 in -3.0f64..3.0, rz3 in -3.0f64..3.0,
        tx3 in -20.0f64..20.0, ty3 in -20.0f64..20.0, tz3 in -20.0f64..20.0,
        sx3 in 0.25f64..4.0, sy3 in 0.25f64..4.0, sz3 in 0.25f64..4.0,
        px in -10.0f64..10.0, py in -10.0f64..10.0, pz in -10.0f64..10.0,
    ) {
        let a = DVqm::from_scale_rotation_translation(
            DVec3::new(sx1, sy1, sz1),
            DQuat::from_euler(EulerRot::XYZ, rx1, ry1, rz1),
            DVec3::new(tx1, ty1, tz1),
        );
        let b = DVqm::from_scale_rotation_translation(
            DVec3::new(sx2, sy2, sz2),
            DQuat::from_euler(EulerRot::XYZ, rx2, ry2, rz2),
            DVec3::new(tx2, ty2, tz2),
        );
        let c = DVqm::from_scale_rotation_translation(
            DVec3::new(sx3, sy3, sz3),
            DQuat::from_euler(EulerRot::XYZ, rx3, ry3, rz3),
            DVec3::new(tx3, ty3, tz3),
        );
        let pt = DVec3::new(px, py, pz);

        // 1. Associativity: (a * b) * c == a * (b * c) even with rotated non-uniform scales (shear!)
        let lhs = (a * b) * c;
        let rhs = a * (b * c);
        prop_assert!((lhs * pt - rhs * pt).length() < 1e-8);

        // 2. Equivalence with DAffine3 chain: (a * b) * pt == a * (b * pt) == (a.to_affine() * b.to_affine()) * pt
        let ab = a * b;
        let p_chain = a * (b * pt);
        let p_comb = ab * pt;
        let p_aff = (a.to_affine() * b.to_affine()).transform_point3(pt);
        prop_assert!((p_chain - p_comb).length() < 1e-9);
        prop_assert!((p_comb - p_aff).length() < 1e-9);

        // 3. Exact group inversion
        let inv_ab = ab.inverse();
        let recovered = inv_ab * p_comb;
        prop_assert!((recovered - pt).length() < 1e-8);
    }

    #[test]
    fn prop_dqvv_exact_inverse_point_and_dvqs_group(
        rx in -3.0f64..3.0, ry in -3.0f64..3.0, rz in -3.0f64..3.0,
        tx in -20.0f64..20.0, ty in -20.0f64..20.0, tz in -20.0f64..20.0,
        sx in 0.2f64..5.0, sy in 0.2f64..5.0, sz in 0.2f64..5.0,
        px in -10.0f64..10.0, py in -10.0f64..10.0, pz in -10.0f64..10.0,
    ) {
        let q = DQuat::from_euler(EulerRot::XYZ, rx, ry, rz);
        let t = DVec3::new(tx, ty, tz);
        let pt = DVec3::new(px, py, pz);

        let qvv = DQvv::from_parts(t, q, DVec3::new(sx, sy, sz));
        let world_p = qvv * pt;
        prop_assert!((world_p - qvv.to_affine().transform_point3(pt)).length() < 1e-10);
        prop_assert!((qvv.inverse_transform_point3(world_p) - pt).length() < 1e-10);

        let vqs = DVqs::from_parts(t, q, sx);
        let vqs_id = vqs * vqs.inverse();
        prop_assert!(vqs_id.abs_diff_eq(&DVqs::IDENTITY, 1e-10));
    }
}

#[test]
fn test_simd_lane_hygiene_hierarchy_and_all_vqm_branches() {
    // 1. Polluted hidden .w lane (-999.0 and NaN) in Vec3A must never alter Qvv::mul, mul_positive_scale, or to_mat4
    let qa = Quat::from_euler(EulerRot::YXZ, 0.7, -1.1, 0.4).normalize();
    let qb = Quat::from_euler(EulerRot::YXZ, -0.5, 0.9, -1.3).normalize();
    let ta = Vec3::new(3.5, -2.25, 1.75);
    let tb = Vec3::new(-1.25, 4.5, -0.75);
    let sa = Vec3::new(1.25, 0.85, 1.5);
    let sb = Vec3::new(0.9, 1.4, 1.1);

    let clean_a = Qvv::from_parts(ta, qa, sa);
    let clean_b = Qvv::from_parts(tb, qb, sb);
    let dirty_a = Qvv {
        rotation: qa,
        translation: Vec3A::from_vec4(ta.extend(f32::NAN)),
        scale: Vec3A::from_vec4(sa.extend(-999.0)),
    };
    let dirty_b = Qvv {
        rotation: qb,
        translation: Vec3A::from_vec4(tb.extend(-999.0)),
        scale: Vec3A::from_vec4(sb.extend(f32::NAN)),
    };
    let r_clean = clean_a * clean_b;
    let r_dirty = dirty_a * dirty_b;
    let r_pos = dirty_a.mul_positive_scale(dirty_b);
    assert_eq!(r_clean.rotation.to_array(), r_dirty.rotation.to_array());
    assert_eq!(
        Vec3::from(r_clean.translation),
        Vec3::from(r_dirty.translation)
    );
    assert_eq!(Vec3::from(r_clean.scale), Vec3::from(r_dirty.scale));
    assert_eq!(r_clean.to_mat4(), r_dirty.to_mat4());
    assert_eq!(r_clean.to_mat4(), r_pos.to_mat4());

    // 2. eval_hierarchy_to_mat4 parity between positive-scale fast path and general path
    let parents = [0usize, 0, 1, 1, 2, 3, 4, 5];
    let locals = [
        clean_a, clean_b, clean_a, clean_b, clean_a, clean_b, clean_a, clean_b,
    ];
    let mut w_fast = [Qvv::IDENTITY; 8];
    let mut m_fast = [Mat4::IDENTITY; 8];
    let mut w_gen = [Qvv::IDENTITY; 8];
    let mut m_gen = [Mat4::IDENTITY; 8];
    Qvv::eval_hierarchy_to_mat4(&parents, &locals, &mut w_fast, &mut m_fast, false);
    Qvv::eval_hierarchy_to_mat4(&parents, &locals, &mut w_gen, &mut m_gen, true);
    assert_eq!(m_fast, m_gen);

    // 3. All 4 Vqm * Vqm (id/shear) quiet-NaN flag combinations must match Affine3A composition
    let sh_a = Mat3A::from_cols(
        Vec3A::new(1.2, 0.15, -0.05),
        Vec3A::new(-0.1, 0.85, 0.2),
        Vec3A::new(0.05, -0.1, 1.3),
    );
    let sh_b = Mat3A::from_cols(
        Vec3A::new(0.9, -0.1, 0.12),
        Vec3A::new(0.08, 1.35, -0.06),
        Vec3A::new(-0.04, 0.09, 0.75),
    );
    let vqm_cases = [
        (
            Vqm::from_parts(ta, qa, Mat3A::IDENTITY),
            Vqm::from_parts(tb, qb, Mat3A::IDENTITY),
            true,
        ),
        (
            Vqm::from_parts(ta, qa, Mat3A::IDENTITY),
            Vqm::from_parts(tb, qb, sh_b),
            false,
        ),
        (
            Vqm::from_parts(ta, qa, sh_a),
            Vqm::from_parts(tb, qb, Mat3A::IDENTITY),
            false,
        ),
        (
            Vqm::from_parts(ta, qa, sh_a),
            Vqm::from_parts(tb, qb, sh_b),
            false,
        ),
    ];
    let test_pt = Vec3::new(1.5, -2.25, 0.75);
    for (va, vb, expect_id_flag) in vqm_cases {
        let vr = va * vb;
        assert_eq!(vr.has_identity_scale_shear(), expect_id_flag);
        let p_vqm = vr.transform_point3(test_pt);
        let p_aff = (va.to_affine() * vb.to_affine()).transform_point3(test_pt);
        assert_relative_eq!(p_vqm, p_aff, epsilon = 1e-5);
    }
}

#[test]
fn test_batch_f16_slices_vqmpod_and_dvqv_hierarchy() {
    // 1. 8-wide batch f32 <-> f16 slice streaming bit-exact match with single-Vec4 packing
    let src_vecs: [Vec4; 9] = core::array::from_fn(|i| {
        let f = (i as f32) * 1.375 - 5.5;
        Vec4::new(
            f,
            -f * 0.125,
            f * 32.0,
            if i == 4 { -0.0 } else { 1.0 / (i as f32 + 1.0) },
        )
    });
    let mut batch_halves = [[0u16; 4]; 9];
    pack_vec4_slice_to_half(&src_vecs, &mut batch_halves);
    for i in 0..9 {
        assert_eq!(batch_halves[i], mulga::vector_pack_half(src_vecs[i]));
    }
    let mut unpacked_vecs = [Vec4::ZERO; 9];
    unpack_half_slice_to_vec4(&batch_halves, &mut unpacked_vecs);
    for i in 0..9 {
        assert_eq!(
            unpacked_vecs[i].to_array().map(f32::to_bits),
            mulga::vector_unpack_half(batch_halves[i])
                .to_array()
                .map(f32::to_bits)
        );
    }

    // 2. VqmPod & DVqmPod wire encapsulation round-trip
    let vqm = Vqm::from_scale_rotation_translation(
        Vec3::new(1.5, -0.75, 2.25),
        Quat::from_rotation_y(0.6),
        Vec3::new(3.0, -4.0, 5.0),
    );
    assert_eq!(Vqm::from_pod(vqm.to_pod()), vqm);
    let dvqm = vqm.as_dvqm();
    assert_eq!(DVqm::from_pod(dvqm.to_pod()), dvqm);

    // 3. DVqv::eval_hierarchy_to_mat4 parity between +scale and general reflection-checked path
    let parents = [0usize, 0, 1, 2];
    let locals = [
        DVqv::from_parts(
            DVec3::new(1.0, 2.0, 3.0),
            DQuat::from_rotation_x(0.4),
            DVec3::new(1.1, 0.9, 1.2),
        ),
        DVqv::from_parts(
            DVec3::new(-0.5, 1.0, 0.25),
            DQuat::from_rotation_y(-0.7),
            DVec3::new(0.8, 1.3, 0.95),
        ),
        DVqv::from_parts(
            DVec3::new(0.2, -0.8, 1.5),
            DQuat::from_rotation_z(0.5),
            DVec3::new(1.05, 1.0, 0.85),
        ),
        DVqv::from_parts(
            DVec3::new(0.0, 0.5, -1.0),
            DQuat::IDENTITY,
            DVec3::splat(1.25),
        ),
    ];
    let mut w_fast = [DVqv::IDENTITY; 4];
    let mut m_fast = [DMat4::IDENTITY; 4];
    let mut w_gen = [DVqv::IDENTITY; 4];
    let mut m_gen = [DMat4::IDENTITY; 4];
    DVqv::eval_hierarchy_to_mat4(&parents, &locals, &mut w_fast, &mut m_fast, false);
    DVqv::eval_hierarchy_to_mat4(&parents, &locals, &mut w_gen, &mut m_gen, true);
    assert_eq!(m_fast, m_gen);
}

#[test]
fn test_polar_svd_singular_rank_deficient_extreme_exponent_and_nonfinite_safety() {
    let rot = Mat3A::from_quat(Quat::from_euler_rtm(0.35, -0.62, 0.91));
    let matrices: [Mat3A; 9] = [
        // 1. Rank-0 exact zero
        Mat3A::ZERO,
        // 2. Rank-1 parallel columns (previously triggered 0/0 = NaN in unguarded Svd3A!)
        Mat3A::from_cols(
            Vec3A::new(1.0, 0.5, 0.2),
            Vec3A::new(2.0, 1.0, 0.4),
            Vec3A::ZERO,
        ),
        // 3. Rank-2 coplanar columns
        rot * Mat3A::from_cols(
            Vec3A::new(3.0, 1.0, 0.0),
            Vec3A::new(-1.0, 2.5, 0.0),
            Vec3A::new(2.0, 3.5, 0.0),
        ),
        // 4. Negative-determinant pure reflection (-I) & single-axis mirror
        -Mat3A::IDENTITY,
        rot * Mat3A::from_diagonal(Vec3::new(-2.0, 1.5, 0.75)),
        // 5. Extreme tiny scale (1e-30: A^T * A would underflow to 0 without max_abs pre-scaling!)
        rot * Mat3A::from_diagonal(Vec3::new(1.0e-30, 2.0e-30, 0.5e-30)),
        // 6. Extreme huge scale (1e30: A^T * A would overflow to +Inf without max_abs pre-scaling!)
        rot * Mat3A::from_diagonal(Vec3::new(1.0e30, 2.0e30, 0.5e30)),
        // 7. Heavy ill-conditioned shear (cond ~ 1e6)
        rot * Mat3A::from_cols(
            Vec3A::new(1.0, 0.0, 0.0),
            Vec3A::new(1.0e3, 1.0e-3, 0.0),
            Vec3A::new(0.0, 0.0, 1.0),
        ),
        // 8. Standard positive-definite shear
        rot * Mat3A::from_cols(
            Vec3A::new(2.0, 0.3, -0.1),
            Vec3A::new(0.3, 1.5, 0.2),
            Vec3A::new(-0.1, 0.2, 1.2),
        ),
    ];

    for (idx, m) in matrices.iter().enumerate() {
        let aff = Affine3A {
            matrix3: *m,
            translation: Vec3A::new(1.25, -2.5, 3.75),
        };
        let v_gs = Vqm::from_affine(aff);
        let v_pol = Vqm::from_affine_polar(aff);
        assert!(v_gs.is_finite(), "from_affine non-finite on case {idx}");
        assert!(
            v_pol.is_finite(),
            "from_affine_polar non-finite on case {idx}"
        );
        assert!(
            (v_pol.rotation().length() - 1.0).abs() < 1e-4,
            "non-unit rotation on case {idx}"
        );

        let max_m = m
            .x_axis
            .abs()
            .max(m.y_axis.abs())
            .max(m.z_axis.abs())
            .max_element();
        let tol = (max_m * 2.0e-4).max(1.0e-6);
        let rec_pol = v_pol.to_affine().matrix3;
        let diff = rec_pol - *m;
        let err = diff
            .x_axis
            .abs()
            .max(diff.y_axis.abs())
            .max(diff.z_axis.abs())
            .max_element();
        assert!(
            err <= tol,
            "case {idx}: polar reconstruction err {err} > {tol}"
        );

        // Matching f64 DVqm polar check (including 1e-200 and 1e200!)
        let dm = if idx == 5 {
            DMat3::from_quat(DQuat::from_rotation_z(0.7))
                * DMat3::from_diagonal(DVec3::new(1.0e-200, 2.0e-200, 0.5e-200))
        } else if idx == 6 {
            DMat3::from_quat(DQuat::from_rotation_z(0.7))
                * DMat3::from_diagonal(DVec3::new(1.0e200, 2.0e200, 0.5e200))
        } else {
            DMat3::from_cols(
                Vec3::from(m.x_axis).as_dvec3(),
                Vec3::from(m.y_axis).as_dvec3(),
                Vec3::from(m.z_axis).as_dvec3(),
            )
        };
        let daff = DAffine3 {
            matrix3: dm,
            translation: DVec3::new(1.25, -2.5, 3.75),
        };
        let dv_pol = DVqm::from_affine_polar(daff);
        assert!(dv_pol.is_finite(), "DVqm polar non-finite on case {idx}");
        let dmax = dm
            .x_axis
            .abs()
            .max(dm.y_axis.abs())
            .max(dm.z_axis.abs())
            .max_element();
        let dtol = (dmax * 1.0e-11).max(1.0e-15);
        let ddiff = dv_pol.to_affine().matrix3 - dm;
        let derr = ddiff
            .x_axis
            .abs()
            .max(ddiff.y_axis.abs())
            .max(ddiff.z_axis.abs())
            .max_element();
        assert!(derr <= dtol, "DVqm case {idx}: err {derr} > {dtol}");
    }

    // Symmetric polar property (M == M^T) must hold even at extreme 1e30 / 1e-30 exponents!
    for exp_scale in [1.0e-30_f32, 1.0e30_f32] {
        let sym_m = Mat3A::from_cols(
            Vec3A::new(2.0, 0.6, 0.0) * exp_scale,
            Vec3A::new(0.6, 1.5, 0.0) * exp_scale,
            Vec3A::new(0.0, 0.0, 1.0) * exp_scale,
        );
        let vp = Vqm::from_affine_polar(Affine3A {
            matrix3: rot * sym_m,
            translation: Vec3A::ZERO,
        });
        let ss = vp.scale_shear();
        let asym = ss - ss.transpose();
        let asym_err = asym
            .x_axis
            .abs()
            .max(asym.y_axis.abs())
            .max(asym.z_axis.abs())
            .max_element();
        assert!(
            asym_err <= exp_scale * 1.0e-3,
            "polar M must stay symmetric at {exp_scale}, asym={asym_err}"
        );
    }

    // Non-finite NaN & +-Inf matrices must short-circuit without corrupting finite columns of M
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let aff_bad =
            Affine3A::from_cols(Vec3A::new(bad, 0.0, 0.0), Vec3A::Y, Vec3A::Z, Vec3A::ZERO);
        let vf = Vqm::from_affine(aff_bad);
        let vp = Vqm::from_affine_polar(aff_bad);
        assert!(!vf.is_finite() && vf.scale_shear().y_axis == Vec3A::Y);
        assert!(!vp.is_finite() && vp.scale_shear().y_axis == Vec3A::Y);
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let daff_bad =
            DAffine3::from_cols(DVec3::new(bad, 0.0, 0.0), DVec3::Y, DVec3::Z, DVec3::ZERO);
        assert!(!DVqm::from_affine(daff_bad).is_finite());
        assert!(!DVqm::from_affine_polar(daff_bad).is_finite());
    }
}

#[test]
fn test_mutation_killers_and_2pow32_mpfr_witnesses() {
    // 1. Overshoot unit-sphere clamp in quat_from_positive_w (|xyz|^2 = 1.0002 > 1.0 must not NaN!)
    let overshoot_q = mulga::quat_from_positive_w(Vec3::new(0.6, 0.8, 0.02));
    assert!(overshoot_q.is_finite() && overshoot_q.w > 0.0);

    // 2. Shepperd 0.0 < trace <= 0.5 branch parity on sheared/nearly-120deg rotation
    let rot_115 = Mat3A::from_quat(Quat::from_axis_angle(
        Vec3::new(1.0, 1.0, 1.0).normalize(),
        1.95,
    ));
    // trace(R(115 deg)) = 1 + 2*cos(115 deg) = 1 + 2*(-0.4226) = +0.1547 in (0.0, 0.5)!
    let q_shep = Quat::from_mat3a_rtm(rot_115);
    assert!(q_shep.w > 0.0);
    // Construct slightly non-orthogonal matrix with 0 < trace < 0.5 where trace-branch vs diag-branch differ:
    let mut non_orth = rot_115;
    non_orth.x_axis.y += 0.12;
    let q_tr = Quat::from_mat3a_rtm(non_orth);
    let trace_val = non_orth.x_axis.x + non_orth.y_axis.y + non_orth.z_axis.z;
    assert!(trace_val > 0.0 && trace_val < 0.5);
    let ts = (trace_val + 1.0).sqrt();
    let hi = 0.5 / ts;
    let expected_tr = Quat::from_xyzw(
        (non_orth.y_axis.z - non_orth.z_axis.y) * hi,
        (non_orth.z_axis.x - non_orth.x_axis.z) * hi,
        (non_orth.x_axis.y - non_orth.y_axis.x) * hi,
        ts * 0.5,
    )
    .normalize();
    assert_eq!(
        q_tr.to_array().map(f32::to_bits),
        expected_tr.to_array().map(f32::to_bits)
    );

    // 3. Opposite-hemisphere nlerp_shortest (dot < 0 must flip end instead of crossing 0!)
    let qa = Quat::IDENTITY;
    let qb = -Quat::from_rotation_z(0.1);
    let mid = qa.nlerp_shortest(qb, 0.5).normalize();
    assert!(mid.are_same_orientation(Quat::from_rotation_z(0.05), 1e-3));

    // 4. f64 DQuat::ensure_positive_w negative-zero W sign flip (-0.0_f64 -> +0.0_f64)
    let dq_neg_zero = DQuat::from_xyzw(1.0, 0.0, 0.0, -0.0_f64);
    let dq_fixed = mulga::dquat_ensure_positive_w(dq_neg_zero);
    assert_eq!(dq_fixed.w.to_bits(), 0x0000_0000_0000_0000);
    assert_eq!(dq_fixed.x, -1.0);

    // 5. smallest3_u32 negative-dominant component sign canonicalization (max component < 0)
    let q_neg_dom = -Quat::from_euler_rtm(0.15, -0.25, 0.35).normalize();
    assert!(q_neg_dom.w < -0.7);
    let packed_neg = mulga::quat_pack_smallest3_u32(q_neg_dom);
    let unpacked_neg = mulga::quat_unpack_smallest3_u32(packed_neg);
    assert!(unpacked_neg.are_same_orientation(q_neg_dom, 2.5e-3));

    // 6. All 8 certified 2^32 160-bit MPFR worst-case transcendental witnesses (< 1.0 ULP)
    assert_eq!(
        f32::from_bits(0x73A2_91C1).sincos_rtm().0.to_bits(),
        0x3F4E_CAFE
    );
    assert_eq!(
        f32::from_bits(0x4675_6516).sincos_rtm().1.to_bits(),
        0xBF66_8924
    );
    assert_eq!(
        mulga::libm::tanf(f32::from_bits(0x5170_EC32)).to_bits(),
        0x40FF_D53C
    );
    assert_eq!(
        mulga::libm::asinf(f32::from_bits(0x3EF4_7C74)).to_bits(),
        0x3EFE_E260
    );
    assert_eq!(
        mulga::libm::acosf(f32::from_bits(0xBF00_1BC1)).to_bits(),
        0x4006_1296
    );
    assert_eq!(
        mulga::libm::atanf(f32::from_bits(0x3F31_33B9)).to_bits(),
        0x3F1B_0000
    );
    assert_eq!(
        mulga::libm::expf(f32::from_bits(0xC217_1ADB)).to_bits(),
        0x2435_12A2
    );
    assert_eq!(
        mulga::libm::logf(f32::from_bits(0x3FB3_E619)).to_bits(),
        0x3EAE_443C
    );
    // 7. f32 Vqs::inverse() two-sided group cancellation & rotated negative-scale Qvv * Qvv reflection fallback
    let vqs_nt = Vqs::from_parts(
        Vec3::new(3.5, -2.25, 4.75),
        Quat::from_euler_rtm(0.4, -0.7, 0.3),
        2.5,
    );
    let vqs_id = vqs_nt * vqs_nt.inverse();
    assert_relative_eq!(vqs_id.translation(), Vec3::ZERO, epsilon = 1e-5);
    assert_relative_eq!(vqs_id.scale(), 1.0, epsilon = 1e-5);

    let qvv_neg_p = Qvv::from_parts(
        Vec3::new(1.0, -2.0, 0.5),
        Quat::from_rotation_z(0.65),
        Vec3::new(-1.0, 1.0, 1.0),
    );
    let qvv_neg_c = Qvv::from_parts(
        Vec3::new(-0.5, 1.25, 2.0),
        Quat::from_rotation_y(0.85),
        Vec3::new(1.0, -1.0, 1.0),
    );
    let qvv_prod = qvv_neg_p * qvv_neg_c;
    let probe = Vec3::new(0.75, -1.5, 2.25);
    let aff_ref = (qvv_neg_p.to_affine() * qvv_neg_c.to_affine()).transform_point3(probe);
    assert_relative_eq!(qvv_prod.transform_point3(probe), aff_ref, epsilon = 1e-5);
    let qvv_mi = qvv_neg_p.inv_mul(qvv_neg_c);
    let aff_mi_ref =
        (qvv_neg_p.to_affine().inverse() * qvv_neg_c.to_affine()).transform_point3(probe);
    assert_relative_eq!(qvv_mi.transform_point3(probe), aff_mi_ref, epsilon = 1e-5);
}

#[test]
fn test_try_eval_hierarchy_error_variants_and_left_scalar_angle_mul() {
    let locals = [Qvv::IDENTITY; 3];
    let mut world = [Qvv::IDENTITY; 3];
    let mut skin = [Mat4::IDENTITY; 3];

    assert_eq!(
        Qvv::try_eval_hierarchy_to_mat4(&[0, 0], &locals, &mut world, &mut skin, false),
        Err(HierarchyError::LengthMismatch {
            parents: 2,
            locals: 3,
        })
    );
    assert_eq!(
        Qvv::try_eval_hierarchy_to_mat4(&[0, 0, 1], &locals, &mut world[..2], &mut skin, false),
        Err(HierarchyError::OutputBufferTooSmall {
            required: 3,
            world_out: 2,
            skin_out: 3,
        })
    );
    assert_eq!(
        Qvv::try_eval_hierarchy_to_mat4(&[0, 1, 1], &locals, &mut world, &mut skin, false),
        Err(HierarchyError::NonTopologicalParent { bone: 1, parent: 1 })
    );
    assert!(
        Qvv::try_eval_hierarchy_to_mat4(&[0, 0, 1], &locals, &mut world, &mut skin, false).is_ok()
    );

    let dlocals = [DQvv::IDENTITY; 2];
    let mut dworld = [DQvv::IDENTITY; 2];
    let mut dskin = [DMat4::IDENTITY; 2];
    assert_eq!(
        DQvv::try_eval_hierarchy_to_mat4(&[0, 2], &dlocals, &mut dworld, &mut dskin, true),
        Err(HierarchyError::NonTopologicalParent { bone: 1, parent: 2 })
    );

    // Commutative scalar * Anglef / Angled
    let a = radians(0.5);
    assert_eq!(2.0 * a, a * 2.0);
    let ad = radians_d(0.5);
    assert_eq!(2.0 * ad, ad * 2.0);
}
