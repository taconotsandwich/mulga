#![allow(clippy::float_cmp, clippy::similar_names, clippy::too_many_lines)]
//! Native differential verification test compiling upstream C++ `nfrechette/rtm` v2.4.99 with `g++`
//! and verifying `mulga` outputs float-for-float against the C++ reference executable.

use std::path::Path;
use std::process::Command;

use mulga::prelude::*;
use mulga::{pack_vec4_f16, quat_ensure_positive_w, quat_from_positive_w};

#[test]
fn test_native_differential_parity_against_upstream_cpp_rtm() {
    let inc_dir = Path::new("../../cpp_rtm_oracle/includes");
    if !inc_dir.exists() || Command::new("g++").arg("--version").output().is_err() {
        return;
    }

    let tmp_cpp = std::env::temp_dir().join("mulga_cpp_rtm_diff_runner.cpp");
    let tmp_bin = std::env::temp_dir().join("mulga_cpp_rtm_diff_runner");

    let cpp_src = r#"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <rtm/scalarf.h>
#include <rtm/quatf.h>
#include <rtm/vqsf.h>
#include <rtm/vqvf.h>
#include <rtm/vqmf.h>
#include <rtm/packing/quatf.h>
#include <rtm/packing/vector4f.h>

int main() {
    using namespace rtm;
    float eerp_v = scalar_eerp(0.5f, 8.0f, 0.37f);
    float rsym_n = scalar_round_symmetric(-2.5f);
    quatf qe = quat_from_euler(0.42f, -0.87f, 1.15f);
    quatf qp = quat_ensure_positive_w(qe);
    uint16_t h[4];
    vector_pack_half(quat_to_vector(qp), h);

    vqsf sa = vqs_set(qp, vector_set(3.0f, -4.0f, 5.0f), 2.0f);
    vqsf sb = vqs_set(quat_identity(), vector_set(10.0f, 0.0f, 0.0f), 8.0f);
    float sl_s = (float)vqs_get_scale(vqs_slerp(sa, sb, 0.5f));
    float lr_s = (float)vqs_get_scale(vqs_lerp(sa, sb, 0.5f));

    matrix3x4f m = matrix_set(
        vector_set(-2.0f, 0.4f, -0.15f, 0.0f),
        vector_set(0.25f, 0.85f, 0.3f, 0.0f),
        vector_set(0.1f, -0.2f, 1.6f, 0.0f),
        vector_set(5.0f, -3.0f, 2.0f, 1.0f)
    );
    vqmf vm = vqm_from_matrix(m);
    vector4f p = vqm_mul_point3(vector_set(1.5f, -2.0f, 0.75f), vm);
    vqmf id_vm = vqm_identity();
    uint32_t raw_id[16];
    std::memcpy(raw_id, &id_vm, 64);

    printf("%.8f %.1f %.8f %.8f %.8f %.8f %u %u %u %u %.8f %.8f %.8f %.8f %.8f %u\n",
        eerp_v, rsym_n,
        (float)quat_get_x(qp), (float)quat_get_y(qp), (float)quat_get_z(qp), (float)quat_get_w(qp),
        h[0], h[1], h[2], h[3],
        sl_s, lr_s,
        (float)vector_get_x(p), (float)vector_get_y(p), (float)vector_get_z(p),
        raw_id[7]);
    return 0;
}
"#;
    std::fs::write(&tmp_cpp, cpp_src).unwrap();
    let status = Command::new("g++")
        .args(["-std=c++17", "-O2", "-I"])
        .arg(inc_dir)
        .arg(&tmp_cpp)
        .arg("-o")
        .arg(&tmp_bin)
        .status()
        .unwrap();
    assert!(
        status.success(),
        "g++ failed compiling upstream C++ rtm harness"
    );

    let out = String::from_utf8(Command::new(&tmp_bin).output().unwrap().stdout).unwrap();
    let toks: Vec<&str> = out.split_whitespace().collect();
    assert_eq!(toks.len(), 16);

    let cpp_eerp: f32 = toks[0].parse().unwrap();
    let cpp_rsym: f32 = toks[1].parse().unwrap();
    let cpp_qp = Quat::from_xyzw(
        toks[2].parse().unwrap(),
        toks[3].parse().unwrap(),
        toks[4].parse().unwrap(),
        toks[5].parse().unwrap(),
    );
    let cpp_h: [u16; 4] = [
        toks[6].parse().unwrap(),
        toks[7].parse().unwrap(),
        toks[8].parse().unwrap(),
        toks[9].parse().unwrap(),
    ];
    let cpp_sl_s: f32 = toks[10].parse().unwrap();
    let cpp_lr_s: f32 = toks[11].parse().unwrap();
    let cpp_p = Vec3::new(
        toks[12].parse().unwrap(),
        toks[13].parse().unwrap(),
        toks[14].parse().unwrap(),
    );
    let cpp_nan_flag: u32 = toks[15].parse().unwrap();

    assert!((eerp(0.5_f32, 8.0_f32, 0.37_f32) - cpp_eerp).abs() < 1e-6);
    assert_eq!(round_symmetric(-2.5_f32), cpp_rsym);

    let rust_qp = quat_ensure_positive_w(Quat::from_euler_rtm(0.42, -0.87, 1.15));
    assert!((Vec4::from(rust_qp) - Vec4::from(cpp_qp)).length() < 1e-6);
    assert!((Vec4::from(quat_from_positive_w(rust_qp.xyz())) - Vec4::from(cpp_qp)).length() < 1e-6);

    let rust_h = pack_vec4_f16(Vec4::from(rust_qp)).map(mulga::half::f16::to_bits);
    assert_eq!(rust_h, cpp_h);

    let sa = Vqs::from_parts(Vec3::new(3.0, -4.0, 5.0), rust_qp, 2.0);
    let sb = Vqs::from_parts(Vec3::new(10.0, 0.0, 0.0), Quat::IDENTITY, 8.0);
    assert!((sa.slerp(sb, 0.5).scale() - cpp_sl_s).abs() < 1e-6);
    assert!((sa.lerp(sb, 0.5).scale() - cpp_lr_s).abs() < 1e-6);

    let aff = Affine3A::from_cols(
        Vec3A::new(-2.0, 0.4, -0.15),
        Vec3A::new(0.25, 0.85, 0.3),
        Vec3A::new(0.1, -0.2, 1.6),
        Vec3A::new(5.0, -3.0, 2.0),
    );
    let vm = Vqm::from_affine(aff);
    assert!((vm.transform_point3(Vec3::new(1.5, -2.0, 0.75)) - cpp_p).length() < 1e-5);
    assert_eq!(
        Vqm::IDENTITY.to_pod().translation_m22.w.to_bits(),
        cpp_nan_flag
    );
}
