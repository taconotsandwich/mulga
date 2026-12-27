//! Extreme adversarial stress test suite for `mulga` exercising 2,000,000+ operations across
//! IEEE-754 torture edge cases, quaternion/dual-quaternion singularities, smallest-three octant
//! boundaries, degenerate/reflection/shear affine decompositions, and 1,024-bone hierarchies.

use mulga::prelude::*;
use mulga::{
    dquat_ensure_positive_w, dquat_from_positive_w, quat_ensure_positive_w, quat_from_positive_w,
    quat_pack_smallest3_u32, quat_unpack_smallest3_u32, vector_pack_half, vector_unpack_half,
    VQM_IDENTITY_SCALE_SHEAR_FLAG_F32, VQM_IDENTITY_SCALE_SHEAR_FLAG_F64,
};

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / 16_777_216.0;
        lo + u * (hi - lo)
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_f64(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        lo + u * (hi - lo)
    }

    fn next_unit_quat(&mut self) -> Quat {
        let u1 = self.next_f32(1e-7, 1.0);
        let u2 = self.next_f32(0.0, core::f32::consts::TAU);
        let u3 = self.next_f32(0.0, core::f32::consts::TAU);
        let s1 = (1.0 - u1).sqrt();
        let s2 = u1.sqrt();
        Quat::from_xyzw(s1 * u2.sin(), s1 * u2.cos(), s2 * u3.sin(), s2 * u3.cos()).normalize()
    }

    fn next_unit_dquat(&mut self) -> DQuat {
        let u1 = self.next_f64(1e-12, 1.0);
        let u2 = self.next_f64(0.0, core::f64::consts::TAU);
        let u3 = self.next_f64(0.0, core::f64::consts::TAU);
        let s1 = (1.0 - u1).sqrt();
        let s2 = u1.sqrt();
        DQuat::from_xyzw(s1 * u2.sin(), s1 * u2.cos(), s2 * u3.sin(), s2 * u3.cos()).normalize()
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn stress_ieee754_torture_scalars_and_packing() {
    let f32_edges = [
        -0.0_f32,
        0.0_f32,
        f32::from_bits(1), // min subnormal (~1.4e-45)
        f32::from_bits(0x8000_0001),
        f32::from_bits(0x007F_FFFF), // max subnormal
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1.0e-20_f32,
        1.0e-7_f32,
        0.5_f32,
        -0.5_f32,
        1.5_f32,
        -1.5_f32,
        2.5_f32,
        -2.5_f32,
        8_388_607.5_f32,
        8_388_608.0_f32,
        1.0e19_f32,
        -1.0e19_f32,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7FC0_0000), // default qNaN
        f32::from_bits(0x7FC0_0001), // VQM sentinel payload
        f32::from_bits(0xFFC0_0123), // negative payload NaN
        f32::from_bits(0x7F80_0001), // signaling-bit payload NaN
    ];

    for &x in &f32_edges {
        let rb = x.round_bankers();
        let rs = x.round_symmetric();
        let fr = x.fraction();
        let _sr = x.sqrt_reciprocal();
        let (s, c) = x.sincos_rtm();
        if x.is_finite() {
            assert!(rb.is_finite(), "round_bankers non-finite for {x}");
            assert!(rs.is_finite(), "round_symmetric non-finite for {x}");
            assert_eq!(rb.is_sign_negative(), x.is_sign_negative());
            if fr == 0.0 {
                assert_eq!(fr.to_bits(), 0, "fraction produced -0.0 for {x}");
            } else {
                assert!(
                    (0.0..=1.0).contains(&fr),
                    "fraction out of [0,1] for {x}: {fr}"
                );
            }
            if x.abs() < 1e15 {
                assert!(s.is_finite() && c.is_finite());
            }
        } else {
            assert_eq!(rb.is_nan(), x.is_nan());
            assert_eq!(rs.is_nan(), x.is_nan());
        }
        let h = vector_pack_half(Vec4::splat(x));
        let u = vector_unpack_half(h);
        if x.is_nan() {
            assert!(u.x.is_nan());
        }
    }

    let f64_edges = [
        -0.0_f64,
        0.0_f64,
        f64::from_bits(1), // min subnormal (~4.94e-324)
        f64::from_bits(0x8000_0000_0000_0001),
        f64::MIN_POSITIVE,
        1.0e155_f64,
        -1.0e155_f64,
        4_503_599_627_370_495.5_f64,
        4_503_599_627_370_496.0_f64,
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7FF8_0000_0000_0000),
        f64::from_bits(0x7FF8_0000_2000_0000),
    ];
    for &x in &f64_edges {
        let rb = x.round_bankers();
        let fr = x.fraction();
        if x.is_finite() {
            assert!(rb.is_finite());
            assert_eq!(rb.is_sign_negative(), x.is_sign_negative());
            if fr == 0.0 {
                assert_eq!(fr.to_bits(), 0);
            } else {
                assert!((0.0..=1.0).contains(&fr));
            }
        }
        let dq = dquat_ensure_positive_w(DQuat::from_xyzw(x, -x, 0.0, x));
        if !x.is_nan() {
            assert!(!dq.w.is_sign_negative());
        }
    }

    // Randomized 1,000,000 scalar + f16 packing operations
    let mut rng = XorShift64(0xCAFE_BABE_DEAD_BEEF);
    for _ in 0..500_000 {
        let v = Vec4::new(
            rng.next_f32(-65000.0, 65000.0),
            rng.next_f32(-100.0, 100.0),
            rng.next_f32(-10.0, 10.0),
            rng.next_f32(-1.0, 1.0),
        );
        let h = vector_pack_half(v);
        let u = vector_unpack_half(h);
        assert!(u.is_finite());
        let rb = v.y.round_bankers();
        let rs = v.y.round_symmetric();
        let fr = v.z.fraction();
        assert!(rb.is_finite() && rs.is_finite() && (0.0..=1.0).contains(&fr));
    }

    // Sentinel payload discrimination check
    let mut bad_pod32 = Vqm::from_translation(Vec3::new(1.0, 2.0, 3.0)).to_pod();
    assert_eq!(
        bad_pod32.translation_m22.w.to_bits(),
        VQM_IDENTITY_SCALE_SHEAR_FLAG_F32
    );
    bad_pod32.translation_m22.w = f32::from_bits(0x7FC0_0000);
    assert!(!Vqm::from_pod(bad_pod32).is_finite());

    let mut bad_pod64 = DVqm::from_translation(DVec3::new(1.0, 2.0, 3.0)).to_pod();
    assert_eq!(
        bad_pod64.translation_m22.w.to_bits(),
        VQM_IDENTITY_SCALE_SHEAR_FLAG_F64
    );
    bad_pod64.translation_m22.w = f64::from_bits(0x7FF8_0000_0000_0000);
    assert!(!DVqm::from_pod(bad_pod64).is_finite());
}

#[test]
fn stress_smallest3_500k_and_octant_boundaries() {
    let mut rng = XorShift64(0x51A7_E234_9988_7766);
    let mut max_angle_err = 0.0_f32;

    // 500,000 random unit quaternions
    for _ in 0..500_000 {
        let q = rng.next_unit_quat();
        let packed = quat_pack_smallest3_u32(q);
        let unpacked = quat_unpack_smallest3_u32(packed);
        assert!(unpacked.is_finite());
        assert!((unpacked.length() - 1.0).abs() < 1e-5);
        let d = q.dot(unpacked).abs().clamp(0.0, 1.0);
        let ang = 2.0 * d.acos();
        if ang > max_angle_err {
            max_angle_err = ang;
        }
    }
    assert!(
        max_angle_err < 0.015,
        "smallest3 max angular error too high: {max_angle_err}"
    );

    // Explicit octant-switching boundaries near 1/sqrt(2)
    let inv_s2 = core::f32::consts::FRAC_1_SQRT_2;
    let eps = 1e-6_f32;
    let pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    for &(i, j) in &pairs {
        for &d in &[-eps, 0.0, eps] {
            for &si in &[-1.0_f32, 1.0] {
                for &sj in &[-1.0_f32, 1.0] {
                    let mut a = [0.0_f32; 4];
                    a[i] = si * (inv_s2 + d);
                    a[j] = sj * (inv_s2 - d);
                    let q = Quat::from_array(a).normalize();
                    let pk = quat_pack_smallest3_u32(q);
                    let uq = quat_unpack_smallest3_u32(pk);
                    assert!(uq.is_finite());
                    assert!(q.dot(uq).abs() > 0.9999);
                }
            }
        }
    }
}

#[test]
fn stress_quat_dquat_antipodal_slerp_and_gimbal_lock() {
    let mut rng = XorShift64(0x1357_9BDF_2468_ACE0);
    let ts = [0.0_f32, 1e-6, 0.25, 0.5, 0.75, 1.0 - 1e-6, 1.0];

    // Near-antipodal slerp (f32 and f64)
    for _ in 0..100_000 {
        let q = rng.next_unit_quat();
        let perturb = Quat::from_xyzw(
            rng.next_f32(-1e-3, 1e-3),
            rng.next_f32(-1e-3, 1e-3),
            rng.next_f32(-1e-3, 1e-3),
            1.0,
        )
        .normalize();
        let q_anti = -(q * perturb);
        for &t in &ts {
            let s = q.slerp(q_anti, t);
            assert!(s.is_finite() && (s.length() - 1.0).abs() < 1e-4);
            let qp = quat_ensure_positive_w(s);
            assert!(!qp.w.is_sign_negative());
            let qr = quat_from_positive_w(Vec3::new(qp.x, qp.y, qp.z));
            assert!(qr.is_finite());
        }
    }

    for _ in 0..25_000 {
        let q = rng.next_unit_dquat();
        let q_anti = -q;
        for &t in &[0.0_f64, 0.25, 0.5, 0.75, 1.0] {
            let s = q.slerp(q_anti, t);
            assert!(s.is_finite() && (s.length() - 1.0).abs() < 1e-10);
            let qp = dquat_ensure_positive_w(s);
            assert!(!qp.w.is_sign_negative());
            let qr = dquat_from_positive_w(DVec3::new(qp.x, qp.y, qp.z));
            assert!(qr.is_finite());
        }
    }

    // Gimbal lock Euler angles (+-pi/2 pitch)
    let half_pi = core::f32::consts::FRAC_PI_2;
    for &pitch in &[-half_pi, half_pi] {
        for i in 0..360 {
            #[allow(clippy::cast_precision_loss)]
            let yaw = (i as f32).to_radians();
            let roll = -yaw * 0.5;
            let q = Quat::from_euler(mulga::glam::EulerRot::YXZ, yaw, pitch, roll);
            assert!(q.is_finite() && (q.length() - 1.0).abs() < 1e-5);
            let m = Mat3A::from_quat(q);
            let q_back = Quat::from_mat3a_rtm(m);
            assert!(q_back.is_finite() && q.dot(q_back).abs() > 0.9999);
        }
    }
}

#[test]
fn stress_vqm_dvqm_degenerate_reflection_and_extreme_shear() {
    let cases_f32 = [
        // Rank 0 (zero)
        Mat3A::ZERO,
        // Rank 1
        Mat3A::from_cols(Vec3A::X, Vec3A::ZERO, Vec3A::ZERO),
        Mat3A::from_cols(
            Vec3A::new(1.0, 2.0, 3.0),
            Vec3A::new(2.0, 4.0, 6.0),
            Vec3A::new(-1.0, -2.0, -3.0),
        ),
        // Rank 2
        Mat3A::from_cols(Vec3A::X, Vec3A::Y, Vec3A::ZERO),
        Mat3A::from_cols(Vec3A::X, Vec3A::Y, Vec3A::X + Vec3A::Y),
        // Pure reflection (det = -1)
        Mat3A::from_diagonal(Vec3::new(-1.0, 1.0, 1.0)),
        Mat3A::from_diagonal(Vec3::new(-1.0, -1.0, -1.0)),
        // Extreme shear (1e5)
        Mat3A::from_cols(
            Vec3A::new(1.0, 1e5, 0.0),
            Vec3A::new(0.0, 1.0, 1e5),
            Vec3A::new(1e5, 0.0, 1.0),
        ),
        // Near-zero scale
        Mat3A::from_diagonal(Vec3::splat(1e-7)),
        Mat3A::from_diagonal(Vec3::splat(1e-12)),
        // Large scale (near overflow guard 1e15)
        Mat3A::from_diagonal(Vec3::splat(1e16)),
    ];

    for (idx, m) in cases_f32.iter().enumerate() {
        let aff = Affine3A {
            matrix3: *m,
            translation: Vec3A::new(1.0, -2.0, 3.0),
        };
        let v1 = Vqm::from_affine(aff);
        let v2 = Vqm::from_affine_polar(aff);
        assert!(v1.is_finite(), "Vqm::from_affine non-finite on case {idx}");
        assert!(
            v2.is_finite(),
            "Vqm::from_affine_polar non-finite on case {idx}"
        );
        assert!(v1.rotation().is_finite() && v2.rotation().is_finite());

        let dm = DMat3::from_cols(
            m.x_axis.as_dvec3(),
            m.y_axis.as_dvec3(),
            m.z_axis.as_dvec3(),
        );
        let daff = DAffine3 {
            matrix3: dm,
            translation: DVec3::new(1.0, -2.0, 3.0),
        };
        let dv1 = DVqm::from_affine(daff);
        let dv2 = DVqm::from_affine_polar(daff);
        assert!(
            dv1.is_finite(),
            "DVqm::from_affine non-finite on case {idx}"
        );
        assert!(
            dv2.is_finite(),
            "DVqm::from_affine_polar non-finite on case {idx}"
        );
    }

    // Randomized 200,000 Vqv / Vqs / Vqm composition checks
    let mut rng = XorShift64(0xABCD_EF01_2345_6789);
    for _ in 0..200_000 {
        let q1 = rng.next_unit_quat();
        let q2 = rng.next_unit_quat();
        let t1 = Vec3::new(
            rng.next_f32(-50.0, 50.0),
            rng.next_f32(-50.0, 50.0),
            rng.next_f32(-50.0, 50.0),
        );
        let t2 = Vec3::new(
            rng.next_f32(-50.0, 50.0),
            rng.next_f32(-50.0, 50.0),
            rng.next_f32(-50.0, 50.0),
        );
        let s1 = Vec3::new(
            rng.next_f32(0.25, 4.0),
            rng.next_f32(0.25, 4.0),
            rng.next_f32(0.25, 4.0),
        );
        let s2 = Vec3::new(
            rng.next_f32(0.25, 4.0),
            rng.next_f32(0.25, 4.0),
            rng.next_f32(0.25, 4.0),
        );
        let p = Vec3::new(
            rng.next_f32(-10.0, 10.0),
            rng.next_f32(-10.0, 10.0),
            rng.next_f32(-10.0, 10.0),
        );

        let qvv = Qvv::from_parts(t1, q1, s1);
        let qvv_back = qvv.inverse_transform_point3(qvv.transform_point3(p));
        assert!((qvv_back - p).length() < 1e-2);

        let vqs1 = Vqs::from_parts(t1, q1, s1.x);
        let vqs2 = Vqs::from_parts(t2, q2, s2.x);
        let vqs_prod = vqs1 * vqs2;
        assert!(vqs_prod.is_finite());

        let vqm = Vqm::from_scale_rotation_translation(s1, q1, t1);
        assert!(vqm.is_finite());
    }
}

#[test]
fn stress_1024_bone_hierarchies() {
    const N: usize = 1024;
    let locals: Vec<Qvv> = (0..N)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let ang = (i as f32) * 0.01;
            Qvv::from_parts(
                Vec3::new(0.1, 0.0, 0.0),
                Quat::from_rotation_y(ang),
                Vec3::ONE,
            )
        })
        .collect();

    // 1. Deep chain (depth 1024)
    let chain_parents: Vec<usize> = (0..N).map(|i| if i == 0 { 0 } else { i - 1 }).collect();
    let mut world = vec![Qvv::IDENTITY; N];
    let mut skin = vec![Mat4::IDENTITY; N];
    Qvv::eval_hierarchy_to_mat4(&chain_parents, &locals, &mut world, &mut skin, false);
    assert!(world[N - 1].is_finite() && skin[N - 1].is_finite());

    // 2. Binary tree (depth ~10)
    let tree_parents: Vec<usize> = (0..N)
        .map(|i| if i == 0 { 0 } else { (i - 1) / 2 })
        .collect();
    Qvv::eval_hierarchy_to_mat4(&tree_parents, &locals, &mut world, &mut skin, false);
    assert!(world[N - 1].is_finite() && skin[N - 1].is_finite());

    // 3. Star graph (all children of root 0)
    let star_parents = vec![0usize; N];
    Qvv::eval_hierarchy_to_mat4(&star_parents, &locals, &mut world, &mut skin, false);
    assert!(world[N - 1].is_finite() && skin[N - 1].is_finite());
}
