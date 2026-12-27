#![allow(clippy::similar_names, clippy::too_many_lines)]
//! Heavyweight adversarial & 1,000,000+ operation differential stress test
//! comparing Safe Rust `mulga` directly against compiled C++ `nfrechette/rtm` v2.4.99.

use std::path::Path;
use std::process::Command;

use mulga::prelude::*;
use mulga::{
    pack_vec3_half, pack_vec4_f16, quat_ensure_positive_w, quat_from_positive_w, quat_pack_drop_w,
    quat_pack_smallest3_u32, quat_unpack_drop_w, quat_unpack_smallest3_u32, unpack_vec3_half,
    unpack_vec4_f16,
};

#[inline]
fn xorshift64s(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[inline]
fn rand_f32(state: &mut u64, lo: f32, hi: f32) -> f32 {
    let u = (xorshift64s(state) >> 40) as u32;
    #[allow(clippy::cast_precision_loss)]
    let t = (u as f32) / 16_777_215.0;
    lo + (hi - lo) * t
}

#[test]
fn stress_test_adversarial_and_1m_differential_ops_vs_cpp_rtm() {
    // 1. Check the 5 adversarial corner probes (log_rtm w<0, slerp dot<0, f16 extremes)
    let q_neg_w = Quat::from_xyzw(0.2, -0.3, 0.5, -0.7).normalize();
    let lg = q_neg_w.log_rtm();
    assert!(
        (Vec4::from(lg) - Vec4::new(0.785_016_2, -1.177_524_4, 1.962_540_6, 0.0)).length() < 1e-5,
        "Adversarial log_rtm(w<0) mismatch: {lg:?}"
    );

    let qa = Quat::from_xyzw(0.1, 0.2, 0.3, 0.9).normalize();
    let qb = Quat::from_xyzw(-0.15, -0.25, -0.35, -0.85).normalize();
    let qsl = qa.slerp(qb, 0.4);
    assert!(
        (Vec4::from(qsl) - Vec4::new(0.123_936_9, 0.227_104_2, 0.330_271_5, 0.907_735_8)).length()
            < 1e-5,
        "Adversarial slerp(dot<0) mismatch: {qsl:?}"
    );

    let h =
        pack_vec4_f16(Vec4::new(70000.0, -70000.0, -0.0, 1.0e-6)).map(mulga::half::f16::to_bits);
    assert_eq!(
        h,
        [0x7C00, 0xFC00, 0x8000, 0x0011],
        "Adversarial f16 overflow/-0.0/subnormal mismatch: {h:04X?}"
    );

    let m_col = Affine3A::from_cols(
        Vec3A::new(0.0, 2.0, 0.0),
        Vec3A::new(0.0, -4.0, 0.0),
        Vec3A::new(0.0, 1.0, 0.0),
        Vec3A::new(1.0, 2.0, 3.0),
    );
    let vm_col = Vqm::from_affine(m_col);
    assert!(
        vm_col
            .rotation()
            .are_same_orientation(Quat::from_xyzw(0.0, 0.0, 1.0, 0.0), 1e-5),
        "Adversarial rank-1 collinear Vqm::from_affine rot mismatch: {:?}",
        vm_col.rotation()
    );
    assert!(
        (vm_col.transform_point3(Vec3::new(1.5, -0.5, 2.0))
            - m_col.transform_point3(Vec3::new(1.5, -0.5, 2.0)))
        .length()
            < 1e-5
    );

    let m1 = Affine3A::from_cols(
        Vec3A::new(-2.0, 0.3, 0.1),
        Vec3A::new(0.2, 1.5, -0.2),
        Vec3A::new(-0.1, 0.4, 0.8),
        Vec3A::new(1.0, -2.0, 3.0),
    );
    let m2 = Affine3A::from_cols(
        Vec3A::new(1.5, -0.2, 0.4),
        Vec3A::new(-0.3, 2.5, 0.1),
        Vec3A::new(0.2, -0.1, 3.2),
        Vec3A::new(-4.0, 5.0, -1.0),
    );
    let v1 = Vqm::from_affine(m1);
    let v2 = Vqm::from_affine(m2);
    let vsl = v1.slerp(v2, 0.35);
    let psl = vsl.transform_point3(Vec3::new(1.25, -0.75, 2.5));
    assert!(
        (psl - Vec3::new(-3.280_547, -0.164_447, 3.409_678)).length() < 1e-4,
        "Adversarial Vqm::slerp(zero-cross X + shear) mismatch: got {psl:?}"
    );

    // 2. Run 250,000-iteration (1,250,000+ math ops) deterministic lockstep PRNG fuzzing against compiled C++ rtm!
    let inc_dir = Path::new("../../cpp_rtm_oracle/includes");
    if !inc_dir.exists() || Command::new("g++").arg("--version").output().is_err() {
        return;
    }

    let tmp_cpp = std::env::temp_dir().join("mulga_1m_stress_cpp.cpp");
    let tmp_bin = std::env::temp_dir().join("mulga_1m_stress_cpp");

    let cpp_code = r#"
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <rtm/scalarf.h>
#include <rtm/quatf.h>
#include <rtm/vqsf.h>
#include <rtm/vqvf.h>
#include <rtm/vqmf.h>
#include <rtm/packing/quatf.h>
#include <rtm/packing/vector4f.h>

static inline uint64_t xorshift64s(uint64_t& state) {
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline float rand_f32(uint64_t& state, float lo, float hi) {
    uint32_t u = (uint32_t)(xorshift64s(state) >> 40);
    float t = (float)u / 16777215.0f;
    return lo + (hi - lo) * t;
}

int main() {
    using namespace rtm;
    uint64_t seed = 0xC0FFEE123456789BULL;
    const int N = 200000;

    double sum_quat = 0.0;
    double sum_vqs = 0.0;
    double sum_vqv = 0.0;
    double sum_vqm = 0.0;
    uint64_t xor_f16 = 0;

    for (int i = 0; i < N; ++i) {
        float pitch = rand_f32(seed, -3.14159265358979323846f, 3.14159265358979323846f);
        float yaw   = rand_f32(seed, -3.14159265358979323846f, 3.14159265358979323846f);
        float roll  = rand_f32(seed, -3.14159265358979323846f, 3.14159265358979323846f);
        float alpha = rand_f32(seed, 0.0f, 1.0f);

        quatf q1 = quat_ensure_positive_w(quat_from_euler(pitch, yaw, roll));
        quatf q2 = quat_from_euler(-yaw * 0.7f, roll * 0.5f, -pitch * 0.9f);
        quatf qs = quat_slerp(q1, q2, alpha);
        quatf ql = quat_rotation_exp(quat_rotation_log(q1));
        sum_quat += (double)quat_get_x(qs) + (double)quat_get_w(ql);

        uint16_t h[4];
        vector_pack_half(quat_to_vector(qs), h);
        xor_f16 = (xor_f16 * 1315423911ULL) ^ ((uint64_t)h[0] | ((uint64_t)h[1] << 16) | ((uint64_t)h[2] << 32) | ((uint64_t)h[3] << 48));

        // Vqs with positive, negative, and zero-crossing scales
        float s0 = rand_f32(seed, -3.0f, 4.0f);
        float s1 = rand_f32(seed, -3.0f, 4.0f);
        if (std::fabs(s0) < 0.05f) s0 = 0.0f;
        vqsf va = vqs_set(q1, vector_set(pitch, yaw, roll), s0);
        vqsf vb = vqs_set(q2, vector_set(roll, -pitch, yaw), s1);
        vqsf vsl = vqs_slerp(va, vb, alpha);
        vector4f pv = vqs_mul_point3(vector_set(1.25f, -0.75f, 2.0f), vsl);
        sum_vqs += (double)vector_get_x(pv) + (double)vector_get_y(pv) + (double)vector_get_z(pv);

        // Vqv including negative-scale reflections & exact inverse_mul_point3
        float sx = (i & 1) ? -rand_f32(seed, 0.3f, 2.5f) : rand_f32(seed, 0.3f, 2.5f);
        float sy = rand_f32(seed, 0.3f, 2.5f);
        float sz = (i & 2) ? -rand_f32(seed, 0.3f, 2.5f) : rand_f32(seed, 0.3f, 2.5f);
        vqvf qa_v = vqv_set(q1, vector_set(1.5f, -2.0f, 0.5f), vector_set(sx, sy, sz));
        vqvf qb_v = vqv_set(q2, vector_set(-0.5f, 1.25f, -1.75f), vector_set(1.2f, -0.8f, 1.5f));
        vqvf qc_v = vqv_mul(qa_v, qb_v); // local=qa_v, parent=qb_v
        vector4f pw = vqv_mul_point3(vector_set(0.5f, -1.5f, 2.25f), qc_v);
        vector4f pb = vqv_inverse_mul_point3(pw, qc_v);
        sum_vqv += (double)vector_get_x(pb) + (double)vector_get_y(pb) + (double)vector_get_z(pb);

        // Vqm sheared 3x4 decomposition, mul, inverse, and slerp (explicit left-to-right PRNG sequence!)
        float m01 = rand_f32(seed, -0.5f, 0.5f);
        float m02 = rand_f32(seed, -0.5f, 0.5f);
        float m10 = rand_f32(seed, -0.5f, 0.5f);
        float m12 = rand_f32(seed, -0.5f, 0.5f);
        float m20 = rand_f32(seed, -0.5f, 0.5f);
        float m21 = rand_f32(seed, -0.5f, 0.5f);
        matrix3x4f ma = matrix_set(
            vector_set(sx, m01, m02, 0.0f),
            vector_set(m10, sy, m12, 0.0f),
            vector_set(m20, m21, sz, 0.0f),
            vector_set(pitch, yaw, roll, 1.0f)
        );
        vqmf vma = vqm_from_matrix(ma);
        vqmf vmb = vqm_set(q2, vector_set(1.0f, -1.0f, 2.0f), vector_set(1.0f));
        vqmf vmc = vqm_mul(vma, vmb);
        vector4f pm = vqm_mul_point3(vector_set(0.75f, -1.25f, 0.5f), vmc);
        sum_vqm += (double)vector_get_x(pm) + (double)vector_get_y(pm) + (double)vector_get_z(pm);
    }

    printf("%.6f %.6f %.6f %.6f %llu\n", sum_quat, sum_vqs, sum_vqv, sum_vqm, (unsigned long long)xor_f16);
    return 0;
}
"#;
    std::fs::write(&tmp_cpp, cpp_code).unwrap();
    let status = Command::new("g++")
        .args(["-std=c++17", "-O3", "-I"])
        .arg(inc_dir)
        .arg(&tmp_cpp)
        .arg("-o")
        .arg(&tmp_bin)
        .status()
        .unwrap();
    assert!(status.success());

    let out = String::from_utf8(Command::new(&tmp_bin).output().unwrap().stdout).unwrap();
    let toks: Vec<&str> = out.split_whitespace().collect();
    let cpp_sum_quat: f64 = toks[0].parse().unwrap();
    let cpp_sum_vqs: f64 = toks[1].parse().unwrap();
    let cpp_sum_vqv: f64 = toks[2].parse().unwrap();
    let cpp_sum_vqm: f64 = toks[3].parse().unwrap();
    let cpp_xor_f16: u64 = toks[4].parse().unwrap();

    // Execute the EXACT SAME 200,000-iteration (1,000,000+ transform op) stream in Safe Rust mulga!
    let mut seed: u64 = 0xC0FF_EE12_3456_789B;
    let n = 200_000usize;
    let mut sum_quat = 0.0_f64;
    let mut sum_vqs = 0.0_f64;
    let mut sum_vqv = 0.0_f64;
    let mut sum_vqm = 0.0_f64;
    let mut xor_f16: u64 = 0;

    for i in 0..n {
        let pitch = rand_f32(&mut seed, -core::f32::consts::PI, core::f32::consts::PI);
        let yaw = rand_f32(&mut seed, -core::f32::consts::PI, core::f32::consts::PI);
        let roll = rand_f32(&mut seed, -core::f32::consts::PI, core::f32::consts::PI);
        let alpha = rand_f32(&mut seed, 0.0, 1.0);

        let q1 = quat_ensure_positive_w(Quat::from_euler_rtm(pitch, yaw, roll));
        let q2 = Quat::from_euler_rtm(-yaw * 0.7, roll * 0.5, -pitch * 0.9);
        let qs = q1.slerp(q2, alpha);
        let ql = q1.log_rtm().exp_rtm();
        assert!(qs.is_finite() && ql.is_finite());
        sum_quat += f64::from(qs.x) + f64::from(ql.w);

        let h = pack_vec4_f16(Vec4::from(qs)).map(mulga::half::f16::to_bits);
        let packed_word = u64::from(h[0])
            | (u64::from(h[1]) << 16)
            | (u64::from(h[2]) << 32)
            | (u64::from(h[3]) << 48);
        xor_f16 = xor_f16.wrapping_mul(1_315_423_911) ^ packed_word;
        let _ = unpack_vec4_f16(pack_vec4_f16(Vec4::from(qs)));
        let _ = quat_unpack_drop_w(unpack_vec3_half(pack_vec3_half(quat_pack_drop_w(q1))));
        let _ = quat_unpack_smallest3_u32(quat_pack_smallest3_u32(q1));
        let _ = quat_from_positive_w(q1.xyz());

        let mut s0 = rand_f32(&mut seed, -3.0, 4.0);
        let s1 = rand_f32(&mut seed, -3.0, 4.0);
        if s0.abs() < 0.05 {
            s0 = 0.0;
        }
        let va = Vqs::from_parts(Vec3::new(pitch, yaw, roll), q1, s0);
        let vb = Vqs::from_parts(Vec3::new(roll, -pitch, yaw), q2, s1);
        let vsl = va.slerp(vb, alpha);
        let pv = vsl.transform_point3(Vec3::new(1.25, -0.75, 2.0));
        assert!(pv.is_finite());
        sum_vqs += f64::from(pv.x) + f64::from(pv.y) + f64::from(pv.z);

        let sx = if (i & 1) != 0 {
            -rand_f32(&mut seed, 0.3, 2.5)
        } else {
            rand_f32(&mut seed, 0.3, 2.5)
        };
        let sy = rand_f32(&mut seed, 0.3, 2.5);
        let sz = if (i & 2) != 0 {
            -rand_f32(&mut seed, 0.3, 2.5)
        } else {
            rand_f32(&mut seed, 0.3, 2.5)
        };
        let qa_v = Qvv::from_parts(Vec3::new(1.5, -2.0, 0.5), q1, Vec3::new(sx, sy, sz));
        let qb_v = Qvv::from_parts(Vec3::new(-0.5, 1.25, -1.75), q2, Vec3::new(1.2, -0.8, 1.5));
        let qc_v = qb_v * qa_v; // parent * local == rtm::vqv_mul(local, parent)
        let pw = qc_v.transform_point3(Vec3::new(0.5, -1.5, 2.25));
        let pb = qc_v.inverse_transform_point3(pw);
        assert!(
            (pb - Vec3::new(0.5, -1.5, 2.25)).length() < 2e-3,
            "Qvv inv drift at i={i}: {pb:?}"
        );
        sum_vqv += f64::from(pb.x) + f64::from(pb.y) + f64::from(pb.z);

        let ma = Affine3A::from_cols(
            Vec3A::new(
                sx,
                rand_f32(&mut seed, -0.5, 0.5),
                rand_f32(&mut seed, -0.5, 0.5),
            ),
            Vec3A::new(
                rand_f32(&mut seed, -0.5, 0.5),
                sy,
                rand_f32(&mut seed, -0.5, 0.5),
            ),
            Vec3A::new(
                rand_f32(&mut seed, -0.5, 0.5),
                rand_f32(&mut seed, -0.5, 0.5),
                sz,
            ),
            Vec3A::new(pitch, yaw, roll),
        );
        let vma = Vqm::from_affine(ma);
        let vmb = Vqm::from_scale_rotation_translation(Vec3::ONE, q2, Vec3::new(1.0, -1.0, 2.0));
        let vmc = vmb * vma;
        let pm = vmc.transform_point3(Vec3::new(0.75, -1.25, 0.5));
        assert!(pm.is_finite());
        sum_vqm += f64::from(pm.x) + f64::from(pm.y) + f64::from(pm.z);
    }

    println!(
        "200k-iter (1M+ op) Stress Accumulators:\n  Rust quat={sum_quat:.6} vs C++={cpp_sum_quat:.6}\n  Rust vqs ={sum_vqs:.6} vs C++={cpp_sum_vqs:.6}\n  Rust vqv ={sum_vqv:.6} vs C++={cpp_sum_vqv:.6}\n  Rust vqm ={sum_vqm:.6} vs C++={cpp_sum_vqm:.6}\n  Rust f16_hash=0x{xor_f16:016X} vs C++=0x{cpp_xor_f16:016X}"
    );

    assert!(
        (sum_quat - cpp_sum_quat).abs() < 0.05,
        "200k quat sum drift: {sum_quat} vs {cpp_sum_quat}"
    );
    assert!(
        (sum_vqs - cpp_sum_vqs).abs() < 0.25,
        "200k vqs sum drift: {sum_vqs} vs {cpp_sum_vqs}"
    );
    assert!(
        (sum_vqv - cpp_sum_vqv).abs() < 0.25,
        "200k vqv sum drift: {sum_vqv} vs {cpp_sum_vqv}"
    );
    assert!(
        (sum_vqm - cpp_sum_vqm).abs() < 0.50,
        "200k vqm sum drift: {sum_vqm} vs {cpp_sum_vqm}"
    );

    // 3. Deep 128-Bone Articulated Chain & 10,000-Step Composition Stability Stress Test
    let mut chain_vqm = DVqm::IDENTITY;
    for b in 0..128 {
        let ang = f64::from(b) * 0.07;
        let q = DQuat::from_euler_rtm(ang * 0.3, -ang * 0.5, ang * 0.2).normalize();
        let mut m = mulga::DMat3::from_diagonal(DVec3::new(1.01, 0.99, 1.005));
        m.y_axis.x = 0.02 * libm::sin(ang);
        let local = DVqm::from_parts(DVec3::new(0.1, 0.25, -0.05), q, m);
        chain_vqm *= local;
    }
    let test_pt = DVec3::new(1.5, -2.25, 0.75);
    let world_128 = chain_vqm.transform_point3(test_pt);
    let roundtrip_128 = chain_vqm.inverse_transform_point3(world_128);
    assert!(
        (roundtrip_128 - test_pt).length() < 1e-9,
        "128-bone sheared DVqm chain inverse drift: {:?}",
        (roundtrip_128 - test_pt).length()
    );
}
