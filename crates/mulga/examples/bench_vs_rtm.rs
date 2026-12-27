#![allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::too_many_lines
)]
use mulga::prelude::*;
use mulga::{quat_from_positive_w, vector_pack_half, vector_unpack_half};
use std::hint::black_box;
use std::time::Instant;

fn bench_ns<F: FnMut(usize)>(iters: usize, mut f: F) -> f64 {
    for i in 0..4000 {
        f(i);
    }
    let t0 = Instant::now();
    for i in 0..iters {
        f(i);
    }
    t0.elapsed().as_nanos() as f64 / (iters as f64)
}

fn main() {
    const N: usize = 2_000_000;

    let qa = Quat::from_xyzw(0.2, -0.4, 0.5, 0.7).normalize();
    let mut qb = Quat::from_xyzw(-0.01, 0.02, -0.015, 0.9996).normalize();
    let pt = Vec3::new(0.5, -0.25, 0.75);
    let pt_a = Vec3A::from(pt);

    // 1. Quat mul + rotate vector3
    let mut q_acc = qa;
    let mut v_acc = pt_a;
    let ns_quat_mul = bench_ns(N, |_| {
        let rhs = black_box(qb);
        q_acc = rhs * q_acc;
        v_acc = q_acc * v_acc;
        black_box(&mut v_acc);
        qb = rhs;
    });

    // 2. Quat slerp
    let ns_quat_slerp = bench_ns(N / 2, |i| {
        let a = black_box(((i & 255) as f32) * (1.0 / 256.0));
        let r = qa.slerp(qb, a);
        black_box(r);
    });

    // 3. VQS mul + mul_point3
    let sa = Vqs::new(Vec3::new(0.01, -0.02, 0.015), qa, 1.0);
    let sb = Vqs::new(Vec3::new(-0.01, 0.02, -0.015), qb, 1.0);
    let mut s_acc = sa;
    let ns_vqs_mul = bench_ns(N, |_| {
        let parent = black_box(sb);
        s_acc = parent * s_acc;
        let out = s_acc.transform_point3(pt);
        black_box(out);
    });

    // 4. VQV (QVV) mul + inverse_mul_point3
    let va = Vqv::new(
        Vec3::new(0.01, -0.02, 0.015),
        qa,
        Vec3::new(1.0001, 0.9999, 1.0),
    );
    let vb = Vqv::new(
        Vec3::new(-0.01, 0.02, -0.015),
        qb,
        Vec3::new(0.9999, 1.0001, 1.0),
    );
    let mut vqv_acc = va;
    let ns_vqv_mul = bench_ns(N, |_| {
        let parent = black_box(vb);
        vqv_acc = parent * vqv_acc;
        let out = vqv_acc.inverse_transform_point3(pt);
        black_box(out);
    });

    // 5. VQM (rigid flagged fast-path) mul
    let m_rig_a =
        Vqm::from_scale_rotation_translation(Vec3::ONE, qa, Vec3::new(0.01, -0.02, 0.015));
    let m_rig_b =
        Vqm::from_scale_rotation_translation(Vec3::ONE, qb, Vec3::new(-0.01, 0.02, -0.015));
    let mut mr_acc = m_rig_a;
    let ns_vqm_rigid = bench_ns(N, |_| {
        let parent = black_box(m_rig_b);
        mr_acc = parent * mr_acc;
        black_box(&mut mr_acc);
    });

    // 6. VQM (general 3x3 scale+shear) mul + inverse
    let sh = Mat3A::from_cols(
        Vec3A::new(1.01, 0.02, -0.01),
        Vec3A::new(-0.01, 0.99, 0.02),
        Vec3A::new(0.01, -0.02, 1.00),
    );
    let ma = Vqm::from_parts(Vec3::new(0.5, -0.25, 1.0), qa, sh);
    let mb = Vqm::from_parts(Vec3::new(-0.2, 0.4, -0.5), qb, sh);
    let ns_vqm_shear = bench_ns(N / 4, |_| {
        let a = black_box(ma);
        let b = black_box(mb);
        let prod = b * a;
        let inv = prod.inverse();
        let _ = black_box(inv);
    });

    // 7a. VQM from_affine (1:1 RTM pivoted Gram-Schmidt decomposition)
    let aff = ma.to_affine();
    let ns_vqm_decomp = bench_ns(N / 10, |_| {
        let dec = Vqm::from_affine(black_box(aff));
        let _ = black_box(dec);
    });

    // 7b. VQM from_affine_polar (symmetric polar decomposition via glamx::Svd3A)
    let ns_vqm_polar = bench_ns(N / 10, |_| {
        let dec = Vqm::from_affine_polar(black_box(aff));
        let _ = black_box(dec);
    });

    // 8. Half packing + drop-W quat packing
    let vin = Vec4::new(0.2, -0.3, 0.4, 0.5);
    let ns_pack = bench_ns(N, |_| {
        let packed = black_box(vector_pack_half(black_box(vin)));
        let u = vector_unpack_half(packed);
        let q = quat_from_positive_w(u.truncate());
        black_box(q);
    });

    // 9. 64-bone VQV FK chain
    let mut bones = [va; 64];
    for (b, slot) in bones.iter_mut().enumerate() {
        *slot = if (b & 1) != 0 { va } else { vb };
    }
    let ns_fk64 = bench_ns(N / 32, |_| {
        let b_arr = black_box(&bones);
        let mut cur = b_arr[0];
        for &bone in b_arr.iter().take(64).skip(1) {
            cur *= bone;
        }
        let out = cur.transform_point3(pt);
        black_box(out);
    });

    println!("quat_mul_rotvec: {ns_quat_mul:.3} ns");
    println!("quat_slerp:      {ns_quat_slerp:.3} ns");
    println!("vqs_mul_pt:      {ns_vqs_mul:.3} ns");
    println!("qvv_mul_invpt:   {ns_vqv_mul:.3} ns");
    println!("vqm_rigid_mul:   {ns_vqm_rigid:.3} ns");
    println!("vqm_shear_mulinv:{ns_vqm_shear:.3} ns");
    println!("vqm_from_matrix: {ns_vqm_decomp:.3} ns");
    println!("vqm_from_polar:  {ns_vqm_polar:.3} ns");
    println!("f16_dropw_pack:  {ns_pack:.3} ns");
    println!("fk_64bone_qvv:   {ns_fk64:.3} ns");
}
