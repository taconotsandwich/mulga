//! Complete C ABI bindings (`libmulga_ffi.a` / `libmulga_ffi.so`) for `mulga`,
//! enabling unmodified C++ `nfrechette/rtm` Catch2 test suites and C/C++ engines to link
//! directly against `mulga`.

#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::pedantic)]
#![allow(clippy::must_use_candidate)]

#[cfg(any(feature = "std", test))]
extern crate std;

use mulga::prelude::*;
use mulga::{
    degrees, degrees_d, dquat_ensure_positive_w, dquat_from_positive_w, quat_ensure_positive_w,
    quat_from_positive_w, quat_pack_smallest3_u32, quat_unpack_smallest3_u32, radians, radians_d,
    vector_pack_half, vector_unpack_half, DMat3, DMat4,
};

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgVec4f {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgVec4d {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub w: f64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgQuatf {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgQuatd {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub w: f64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgVqf {
    pub rotation: MgQuatf,
    pub translation: MgVec4f,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgVqd {
    pub rotation: MgQuatd,
    pub translation: MgVec4d,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgVqsf {
    pub rotation: MgQuatf,
    pub translation_scale: MgVec4f,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgVqsd {
    pub rotation: MgQuatd,
    pub translation_scale: MgVec4d,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgVqvf {
    pub rotation: MgQuatf,
    pub translation: MgVec4f,
    pub scale: MgVec4f,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgVqvd {
    pub rotation: MgQuatd,
    pub translation: MgVec4d,
    pub scale: MgVec4d,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgVqmf {
    pub rotation: MgQuatf,
    pub translation_m22: MgVec4f,
    pub x_axis_m20: MgVec4f,
    pub y_axis_m21: MgVec4f,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgVqmd {
    pub rotation: MgQuatd,
    pub translation_m22: MgVec4d,
    pub x_axis_m20: MgVec4d,
    pub y_axis_m21: MgVec4d,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgMat3x3f {
    pub x_axis: MgVec4f,
    pub y_axis: MgVec4f,
    pub z_axis: MgVec4f,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgMat3x3d {
    pub x_axis: MgVec4d,
    pub y_axis: MgVec4d,
    pub z_axis: MgVec4d,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgMat3x4f {
    pub x_axis: MgVec4f,
    pub y_axis: MgVec4f,
    pub z_axis: MgVec4f,
    pub w_axis: MgVec4f,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgMat3x4d {
    pub x_axis: MgVec4d,
    pub y_axis: MgVec4d,
    pub z_axis: MgVec4d,
    pub w_axis: MgVec4d,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgMat4x4f {
    pub x_axis: MgVec4f,
    pub y_axis: MgVec4f,
    pub z_axis: MgVec4f,
    pub w_axis: MgVec4f,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct MgMat4x4d {
    pub x_axis: MgVec4d,
    pub y_axis: MgVec4d,
    pub z_axis: MgVec4d,
    pub w_axis: MgVec4d,
}

// Conversion helpers
#[inline]
fn v4f(v: MgVec4f) -> Vec4 {
    Vec4::new(v.x, v.y, v.z, v.w)
}
#[inline]
fn v3f(v: MgVec4f) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}
#[inline]
fn v3af(v: MgVec4f) -> Vec3A {
    Vec3A::new(v.x, v.y, v.z)
}
#[inline]
fn mg_v4f(v: Vec4) -> MgVec4f {
    MgVec4f {
        x: v.x,
        y: v.y,
        z: v.z,
        w: v.w,
    }
}
#[inline]
fn mg_v3f(v: Vec3) -> MgVec4f {
    MgVec4f {
        x: v.x,
        y: v.y,
        z: v.z,
        w: 0.0,
    }
}
#[inline]
fn mg_v3af(v: Vec3A) -> MgVec4f {
    MgVec4f {
        x: v.x,
        y: v.y,
        z: v.z,
        w: 0.0,
    }
}

#[inline]
fn v4d(v: MgVec4d) -> DVec4 {
    DVec4::new(v.x, v.y, v.z, v.w)
}
#[inline]
fn v3d(v: MgVec4d) -> DVec3 {
    DVec3::new(v.x, v.y, v.z)
}
#[inline]
fn mg_v4d(v: DVec4) -> MgVec4d {
    MgVec4d {
        x: v.x,
        y: v.y,
        z: v.z,
        w: v.w,
    }
}
#[inline]
fn mg_v3d(v: DVec3) -> MgVec4d {
    MgVec4d {
        x: v.x,
        y: v.y,
        z: v.z,
        w: 0.0,
    }
}

#[inline]
fn qf(q: MgQuatf) -> Quat {
    Quat::from_xyzw(q.x, q.y, q.z, q.w)
}
#[inline]
fn mg_qf(q: Quat) -> MgQuatf {
    MgQuatf {
        x: q.x,
        y: q.y,
        z: q.z,
        w: q.w,
    }
}
#[inline]
fn qd(q: MgQuatd) -> DQuat {
    DQuat::from_xyzw(q.x, q.y, q.z, q.w)
}
#[inline]
fn mg_qd(q: DQuat) -> MgQuatd {
    MgQuatd {
        x: q.x,
        y: q.y,
        z: q.z,
        w: q.w,
    }
}

#[inline]
fn m3f(m: MgMat3x3f) -> Mat3A {
    Mat3A::from_cols(v3af(m.x_axis), v3af(m.y_axis), v3af(m.z_axis))
}
#[inline]
fn mg_m3f(m: Mat3A) -> MgMat3x3f {
    MgMat3x3f {
        x_axis: mg_v3af(m.x_axis),
        y_axis: mg_v3af(m.y_axis),
        z_axis: mg_v3af(m.z_axis),
    }
}
#[inline]
fn m3d(m: MgMat3x3d) -> DMat3 {
    DMat3::from_cols(v3d(m.x_axis), v3d(m.y_axis), v3d(m.z_axis))
}
#[inline]
fn mg_m3d(m: DMat3) -> MgMat3x3d {
    MgMat3x3d {
        x_axis: mg_v3d(m.x_axis),
        y_axis: mg_v3d(m.y_axis),
        z_axis: mg_v3d(m.z_axis),
    }
}

#[inline]
fn m3x4f(m: MgMat3x4f) -> Affine3A {
    Affine3A::from_cols(
        v3af(m.x_axis),
        v3af(m.y_axis),
        v3af(m.z_axis),
        v3af(m.w_axis),
    )
}
#[inline]
fn mg_m3x4f(a: Affine3A) -> MgMat3x4f {
    MgMat3x4f {
        x_axis: mg_v3af(a.matrix3.x_axis),
        y_axis: mg_v3af(a.matrix3.y_axis),
        z_axis: mg_v3af(a.matrix3.z_axis),
        w_axis: MgVec4f {
            x: a.translation.x,
            y: a.translation.y,
            z: a.translation.z,
            w: 1.0,
        },
    }
}
#[inline]
fn m3x4d(m: MgMat3x4d) -> DAffine3 {
    DAffine3::from_cols(v3d(m.x_axis), v3d(m.y_axis), v3d(m.z_axis), v3d(m.w_axis))
}
#[inline]
fn mg_m3x4d(a: DAffine3) -> MgMat3x4d {
    MgMat3x4d {
        x_axis: mg_v3d(a.matrix3.x_axis),
        y_axis: mg_v3d(a.matrix3.y_axis),
        z_axis: mg_v3d(a.matrix3.z_axis),
        w_axis: MgVec4d {
            x: a.translation.x,
            y: a.translation.y,
            z: a.translation.z,
            w: 1.0,
        },
    }
}

#[inline]
fn mg_m4f(m: Mat4) -> MgMat4x4f {
    MgMat4x4f {
        x_axis: mg_v4f(m.x_axis),
        y_axis: mg_v4f(m.y_axis),
        z_axis: mg_v4f(m.z_axis),
        w_axis: mg_v4f(m.w_axis),
    }
}
#[inline]
fn mg_m4d(m: DMat4) -> MgMat4x4d {
    MgMat4x4d {
        x_axis: mg_v4d(m.x_axis),
        y_axis: mg_v4d(m.y_axis),
        z_axis: mg_v4d(m.z_axis),
        w_axis: mg_v4d(m.w_axis),
    }
}

#[inline]
fn to_vqs(v: MgVqsf) -> Vqs {
    Vqs {
        rotation: qf(v.rotation),
        translation_scale: v4f(v.translation_scale),
    }
}
#[inline]
fn from_vqs(v: Vqs) -> MgVqsf {
    MgVqsf {
        rotation: mg_qf(v.rotation),
        translation_scale: mg_v4f(v.translation_scale),
    }
}
#[inline]
fn to_dvqs(v: MgVqsd) -> DVqs {
    DVqs {
        rotation: qd(v.rotation),
        translation_scale: v4d(v.translation_scale),
    }
}
#[inline]
fn from_dvqs(v: DVqs) -> MgVqsd {
    MgVqsd {
        rotation: mg_qd(v.rotation),
        translation_scale: mg_v4d(v.translation_scale),
    }
}

#[inline]
fn to_vqv(v: MgVqvf) -> Vqv {
    Vqv {
        rotation: qf(v.rotation),
        translation: v3af(v.translation),
        scale: v3af(v.scale),
    }
}
#[inline]
fn from_vqv(v: Vqv) -> MgVqvf {
    MgVqvf {
        rotation: mg_qf(v.rotation),
        translation: mg_v3af(v.translation),
        scale: mg_v3af(v.scale),
    }
}
#[inline]
fn to_dvqv(v: MgVqvd) -> DVqv {
    DVqv {
        rotation: qd(v.rotation),
        translation: v3d(v.translation),
        scale: v3d(v.scale),
    }
}
#[inline]
fn from_dvqv(v: DVqv) -> MgVqvd {
    MgVqvd {
        rotation: mg_qd(v.rotation),
        translation: mg_v3d(v.translation),
        scale: mg_v3d(v.scale),
    }
}

#[inline]
fn to_vqm(v: MgVqmf) -> Vqm {
    Vqm::from_pod(VqmPod {
        rotation: qf(v.rotation),
        translation_m22: v4f(v.translation_m22),
        x_col_m02: v4f(v.x_axis_m20),
        y_col_m12: v4f(v.y_axis_m21),
    })
}
#[inline]
fn from_vqm(v: Vqm) -> MgVqmf {
    let pod = v.to_pod();
    MgVqmf {
        rotation: mg_qf(pod.rotation),
        translation_m22: mg_v4f(pod.translation_m22),
        x_axis_m20: mg_v4f(pod.x_col_m02),
        y_axis_m21: mg_v4f(pod.y_col_m12),
    }
}
#[inline]
fn to_dvqm(v: MgVqmd) -> DVqm {
    DVqm::from_pod(DVqmPod {
        rotation: qd(v.rotation),
        translation_m22: v4d(v.translation_m22),
        x_col_m02: v4d(v.x_axis_m20),
        y_col_m12: v4d(v.y_axis_m21),
    })
}
#[inline]
fn from_dvqm(v: DVqm) -> MgVqmd {
    let pod = v.to_pod();
    MgVqmd {
        rotation: mg_qd(pod.rotation),
        translation_m22: mg_v4d(pod.translation_m22),
        x_axis_m20: mg_v4d(pod.x_col_m02),
        y_axis_m21: mg_v4d(pod.y_col_m12),
    }
}

#[inline]
fn safe_quat_from_mat3a(m: Mat3A) -> Quat {
    Quat::from_mat3a_rtm(m)
}

#[inline]
fn safe_dquat_from_dmat3(m: DMat3) -> DQuat {
    DQuat::from_mat3_rtm(m)
}

// ============================================================================
// 1. Scalar & Angle C ABI
// ============================================================================

#[no_mangle]
pub extern "C" fn mg_scalarf_eerp(start: f32, end: f32, alpha: f32) -> f32 {
    eerp(start, end, alpha)
}
#[no_mangle]
pub extern "C" fn mg_scalard_eerp(start: f64, end: f64, alpha: f64) -> f64 {
    eerp(start, end, alpha)
}
#[no_mangle]
pub extern "C" fn mg_scalarf_round_symmetric(v: f32) -> f32 {
    round_symmetric(v)
}
#[no_mangle]
pub extern "C" fn mg_scalard_round_symmetric(v: f64) -> f64 {
    round_symmetric(v)
}
#[no_mangle]
pub extern "C" fn mg_scalarf_sqrt_reciprocal(v: f32) -> f32 {
    v.sqrt_reciprocal()
}
#[no_mangle]
pub extern "C" fn mg_scalard_sqrt_reciprocal(v: f64) -> f64 {
    v.sqrt_reciprocal()
}

/// Computes `sin` and `cos` of `rad` into `out_sin` and `out_cos`.
///
/// # Safety
///
/// Any non-null pointer among `out_sin` and `out_cos` must be valid and writable for 4 bytes (`f32`);
/// arbitrary byte alignment (`#pragma pack(1)`) and pointer aliasing (`out_sin == out_cos`) are supported.
#[no_mangle]
pub unsafe extern "C" fn mg_scalarf_sincos(rad: f32, out_sin: *mut f32, out_cos: *mut f32) {
    let (s, c) = rad.sincos_rtm();
    if !out_sin.is_null() {
        // SAFETY: Caller guarantees non-null `out_sin` is writable for 4 bytes; `write_unaligned` handles arbitrary byte alignment and aliasing.
        unsafe { out_sin.write_unaligned(s) };
    }
    if !out_cos.is_null() {
        // SAFETY: Caller guarantees non-null `out_cos` is writable for 4 bytes; `write_unaligned` handles arbitrary byte alignment and aliasing.
        unsafe { out_cos.write_unaligned(c) };
    }
}
/// Computes `sin` and `cos` of `rad` into `out_sin` and `out_cos`.
///
/// # Safety
///
/// Any non-null pointer among `out_sin` and `out_cos` must be valid and writable for 8 bytes (`f64`);
/// arbitrary byte alignment (`#pragma pack(1)`) and pointer aliasing (`out_sin == out_cos`) are supported.
#[no_mangle]
pub unsafe extern "C" fn mg_scalard_sincos(rad: f64, out_sin: *mut f64, out_cos: *mut f64) {
    let (s, c) = rad.sincos_rtm();
    if !out_sin.is_null() {
        // SAFETY: Caller guarantees non-null `out_sin` is writable for 8 bytes; `write_unaligned` handles arbitrary byte alignment and aliasing.
        unsafe { out_sin.write_unaligned(s) };
    }
    if !out_cos.is_null() {
        // SAFETY: Caller guarantees non-null `out_cos` is writable for 8 bytes; `write_unaligned` handles arbitrary byte alignment and aliasing.
        unsafe { out_cos.write_unaligned(c) };
    }
}

#[no_mangle]
pub extern "C" fn mg_scalarf_mul_add(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add_rtm(b, c)
}
#[no_mangle]
pub extern "C" fn mg_scalard_mul_add(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add_rtm(b, c)
}
#[no_mangle]
pub extern "C" fn mg_scalarf_neg_mul_sub(a: f32, b: f32, m: f32) -> f32 {
    a.neg_mul_sub_rtm(b, m)
}
#[no_mangle]
pub extern "C" fn mg_scalard_neg_mul_sub(a: f64, b: f64, m: f64) -> f64 {
    a.neg_mul_sub_rtm(b, m)
}
#[no_mangle]
pub extern "C" fn mg_scalarf_deg_to_rad(deg: f32) -> f32 {
    degrees(deg).to_radians()
}
#[no_mangle]
pub extern "C" fn mg_scalarf_rad_to_deg(rad: f32) -> f32 {
    radians(rad).to_degrees()
}
#[no_mangle]
pub extern "C" fn mg_scalard_deg_to_rad(deg: f64) -> f64 {
    degrees_d(deg).to_radians()
}
#[no_mangle]
pub extern "C" fn mg_scalard_rad_to_deg(rad: f64) -> f64 {
    radians_d(rad).to_degrees()
}

// ============================================================================
// 2. Packing & Quaternion C ABI
// ============================================================================

#[no_mangle]
pub extern "C" fn mg_quatf_ensure_positive_w(q: MgQuatf) -> MgQuatf {
    mg_qf(quat_ensure_positive_w(qf(q)))
}
#[no_mangle]
pub extern "C" fn mg_quatd_ensure_positive_w(q: MgQuatd) -> MgQuatd {
    mg_qd(dquat_ensure_positive_w(qd(q)))
}
#[no_mangle]
pub extern "C" fn mg_quatf_from_positive_w(v: MgVec4f) -> MgQuatf {
    mg_qf(quat_from_positive_w(v3f(v)))
}
#[no_mangle]
pub extern "C" fn mg_quatd_from_positive_w(v: MgVec4d) -> MgQuatd {
    mg_qd(dquat_from_positive_w(v3d(v)))
}

/// Packs 4 `f32` lanes into 4 `u16` IEEE-754 `binary16` values at `out4`.
///
/// # Safety
///
/// If non-null, `out4` must be valid and writable for 8 contiguous bytes (`4 x u16`, arbitrary byte alignment safe).
#[no_mangle]
pub unsafe extern "C" fn mg_vector_pack_half(input: MgVec4f, out4: *mut u16) {
    if out4.is_null() {
        return;
    }
    let packed = vector_pack_half(v4f(input));
    // SAFETY: Caller guarantees non-null `out4` is writable for 8 bytes, and stack-local `packed` cannot overlap `out4`.
    unsafe {
        core::ptr::copy_nonoverlapping(packed.as_ptr().cast::<u8>(), out4.cast::<u8>(), 8);
    }
}
/// Unpacks 4 `u16` IEEE-754 `binary16` values from `in4` into an `MgVec4f`.
///
/// # Safety
///
/// If non-null, `in4` must be valid and readable for 8 contiguous bytes (`4 x u16`, arbitrary byte alignment safe).
#[no_mangle]
pub unsafe extern "C" fn mg_vector_unpack_half(in4: *const u16) -> MgVec4f {
    if in4.is_null() {
        return MgVec4f::default();
    }
    let mut bits = [0u16; 4];
    // SAFETY: Caller guarantees non-null `in4` is readable for 8 bytes, and stack-local `bits` cannot overlap `in4`.
    unsafe {
        core::ptr::copy_nonoverlapping(in4.cast::<u8>(), bits.as_mut_ptr().cast::<u8>(), 8);
    }
    mg_v4f(vector_unpack_half(bits))
}

#[no_mangle]
pub extern "C" fn mg_quatf_pack_smallest3_u32(q: MgQuatf) -> u32 {
    quat_pack_smallest3_u32(qf(q))
}
#[no_mangle]
pub extern "C" fn mg_quatf_unpack_smallest3_u32(packed: u32) -> MgQuatf {
    mg_qf(quat_unpack_smallest3_u32(packed))
}

// Note: RTM row-vector quat_mul(lhs_local, rhs_parent) == mulga column-vector rhs_parent * lhs_local!
#[no_mangle]
pub extern "C" fn mg_quatf_mul(lhs: MgQuatf, rhs: MgQuatf) -> MgQuatf {
    mg_qf(qf(rhs) * qf(lhs))
}
#[no_mangle]
pub extern "C" fn mg_quatd_mul(lhs: MgQuatd, rhs: MgQuatd) -> MgQuatd {
    mg_qd(qd(rhs) * qd(lhs))
}
#[no_mangle]
pub extern "C" fn mg_quatf_mul_vector3(v: MgVec4f, q: MgQuatf) -> MgVec4f {
    mg_v3af(qf(q) * v3af(v))
}
#[no_mangle]
pub extern "C" fn mg_quatd_mul_vector3(v: MgVec4d, q: MgQuatd) -> MgVec4d {
    mg_v3d(qd(q) * v3d(v))
}
#[no_mangle]
pub extern "C" fn mg_quatf_conjugate(q: MgQuatf) -> MgQuatf {
    mg_qf(qf(q).conjugate())
}
#[no_mangle]
pub extern "C" fn mg_quatd_conjugate(q: MgQuatd) -> MgQuatd {
    mg_qd(qd(q).conjugate())
}
#[no_mangle]
pub extern "C" fn mg_quatf_normalize(q: MgQuatf) -> MgQuatf {
    mg_qf(qf(q).normalize())
}
#[no_mangle]
pub extern "C" fn mg_quatd_normalize(q: MgQuatd) -> MgQuatd {
    mg_qd(DVqs::new(DVec3::ZERO, qd(q), 1.0).normalize().rotation)
}
#[no_mangle]
pub extern "C" fn mg_quatf_lerp(s: MgQuatf, e: MgQuatf, a: f32) -> MgQuatf {
    mg_qf(qf(s).nlerp_shortest(qf(e), a))
}
#[no_mangle]
pub extern "C" fn mg_quatd_lerp(s: MgQuatd, e: MgQuatd, a: f64) -> MgQuatd {
    mg_qd(qd(s).nlerp_shortest(qd(e), a))
}
#[no_mangle]
pub extern "C" fn mg_quatf_slerp(s: MgQuatf, e: MgQuatf, a: f32) -> MgQuatf {
    mg_qf(qf(s).slerp_rtm(qf(e), a))
}
#[no_mangle]
pub extern "C" fn mg_quatd_slerp(s: MgQuatd, e: MgQuatd, a: f64) -> MgQuatd {
    mg_qd(qd(s).slerp(qd(e), a))
}
#[no_mangle]
pub extern "C" fn mg_quatf_rotation_log(q: MgQuatf) -> MgQuatf {
    mg_qf(qf(q).log_rtm())
}
#[no_mangle]
pub extern "C" fn mg_quatd_rotation_log(q: MgQuatd) -> MgQuatd {
    mg_qd(qd(q).log_rtm())
}
#[no_mangle]
pub extern "C" fn mg_quatf_rotation_exp(q: MgQuatf) -> MgQuatf {
    mg_qf(qf(q).exp_rtm())
}
#[no_mangle]
pub extern "C" fn mg_quatd_rotation_exp(q: MgQuatd) -> MgQuatd {
    mg_qd(qd(q).exp_rtm())
}
#[no_mangle]
pub extern "C" fn mg_quatf_from_euler(p: f32, y: f32, r: f32) -> MgQuatf {
    mg_qf(Quat::from_euler_rtm(p, y, r))
}
#[no_mangle]
pub extern "C" fn mg_quatd_from_euler(p: f64, y: f64, r: f64) -> MgQuatd {
    mg_qd(DQuat::from_euler_rtm(p, y, r))
}

// ============================================================================
// 3. VQ (Rigid SE(3), backed by mulga::Vq / glamx::Pose3A & DVq / DPose3)
// ============================================================================

#[no_mangle]
pub extern "C" fn mg_vqf_cast_from_d(input: MgVqd) -> MgVqf {
    MgVqf {
        rotation: mg_qf(qd(input.rotation).as_quat()),
        translation: mg_v4f(v4d(input.translation).as_vec4()),
    }
}
#[no_mangle]
pub extern "C" fn mg_vqd_cast_from_f(input: MgVqf) -> MgVqd {
    MgVqd {
        rotation: mg_qd(qf(input.rotation).as_dquat()),
        translation: mg_v4d(v4f(input.translation).as_dvec4()),
    }
}
#[no_mangle]
pub extern "C" fn mg_vqf_from_mat3x3(m: MgMat3x3f) -> MgVqf {
    MgVqf {
        rotation: mg_qf(safe_quat_from_mat3a(m3f(m))),
        translation: MgVec4f::default(),
    }
}
#[no_mangle]
pub extern "C" fn mg_vqd_from_mat3x3(m: MgMat3x3d) -> MgVqd {
    MgVqd {
        rotation: mg_qd(safe_dquat_from_dmat3(m3d(m))),
        translation: MgVec4d::default(),
    }
}
#[no_mangle]
pub extern "C" fn mg_vqf_from_mat3x4(m: MgMat3x4f) -> MgVqf {
    let aff = m3x4f(m);
    MgVqf {
        rotation: mg_qf(safe_quat_from_mat3a(aff.matrix3)),
        translation: m.w_axis,
    }
}
#[no_mangle]
pub extern "C" fn mg_vqd_from_mat3x4(m: MgMat3x4d) -> MgVqd {
    let aff = m3x4d(m);
    MgVqd {
        rotation: mg_qd(safe_dquat_from_dmat3(aff.matrix3)),
        translation: m.w_axis,
    }
}
#[no_mangle]
pub extern "C" fn mg_vqf_to_mat3x4(vq: MgVqf) -> MgMat3x4f {
    let p = Vq::from_parts(v3af(vq.translation), qf(vq.rotation));
    mg_m3x4f(Affine3A::from_rotation_translation(
        p.rotation,
        Vec3::from(p.translation),
    ))
}
#[no_mangle]
pub extern "C" fn mg_vqd_to_mat3x4(vq: MgVqd) -> MgMat3x4d {
    let p = DVq::from_parts(v3d(vq.translation), qd(vq.rotation));
    mg_m3x4d(DAffine3::from_rotation_translation(
        p.rotation,
        p.translation,
    ))
}
#[no_mangle]
pub extern "C" fn mg_vqf_mul(lhs_local: MgVqf, rhs_parent: MgVqf) -> MgVqf {
    let local = Vq::from_parts(v3af(lhs_local.translation), qf(lhs_local.rotation));
    let parent = Vq::from_parts(v3af(rhs_parent.translation), qf(rhs_parent.rotation));
    let res = parent * local;
    MgVqf {
        rotation: mg_qf(res.rotation),
        translation: mg_v3af(res.translation),
    }
}
#[no_mangle]
pub extern "C" fn mg_vqd_mul(lhs_local: MgVqd, rhs_parent: MgVqd) -> MgVqd {
    let local = DVq::from_parts(v3d(lhs_local.translation), qd(lhs_local.rotation));
    let parent = DVq::from_parts(v3d(rhs_parent.translation), qd(rhs_parent.rotation));
    let res = parent * local;
    MgVqd {
        rotation: mg_qd(res.rotation),
        translation: mg_v3d(res.translation),
    }
}
#[no_mangle]
pub extern "C" fn mg_vqf_mul_point3(pt: MgVec4f, vq: MgVqf) -> MgVec4f {
    let p = Vq::from_parts(v3af(vq.translation), qf(vq.rotation));
    mg_v3af(p.transform_point(v3af(pt)))
}
#[no_mangle]
pub extern "C" fn mg_vqd_mul_point3(pt: MgVec4d, vq: MgVqd) -> MgVec4d {
    let p = DVq::from_parts(v3d(vq.translation), qd(vq.rotation));
    mg_v3d(p.transform_point(v3d(pt)))
}
#[no_mangle]
pub extern "C" fn mg_vqf_inverse(input: MgVqf) -> MgVqf {
    let p = Vq::from_parts(v3af(input.translation), qf(input.rotation)).inverse();
    MgVqf {
        rotation: mg_qf(p.rotation),
        translation: mg_v3af(p.translation),
    }
}
#[no_mangle]
pub extern "C" fn mg_vqd_inverse(input: MgVqd) -> MgVqd {
    let p = DVq::from_parts(v3d(input.translation), qd(input.rotation)).inverse();
    MgVqd {
        rotation: mg_qd(p.rotation),
        translation: mg_v3d(p.translation),
    }
}
#[no_mangle]
pub extern "C" fn mg_vqf_normalize(input: MgVqf) -> MgVqf {
    MgVqf {
        rotation: mg_qf(qf(input.rotation).normalize()),
        translation: input.translation,
    }
}
#[no_mangle]
pub extern "C" fn mg_vqd_normalize(input: MgVqd) -> MgVqd {
    MgVqd {
        rotation: mg_qd(
            DVqs::new(DVec3::ZERO, qd(input.rotation), 1.0)
                .normalize()
                .rotation,
        ),
        translation: input.translation,
    }
}
#[no_mangle]
pub extern "C" fn mg_vqf_lerp(start: MgVqf, end: MgVqf, alpha: f32) -> MgVqf {
    MgVqf {
        rotation: mg_qf(qf(start.rotation).nlerp_shortest(qf(end.rotation), alpha)),
        translation: mg_v3af(v3af(start.translation).lerp(v3af(end.translation), alpha)),
    }
}
#[no_mangle]
pub extern "C" fn mg_vqd_lerp(start: MgVqd, end: MgVqd, alpha: f64) -> MgVqd {
    MgVqd {
        rotation: mg_qd(qd(start.rotation).nlerp_shortest(qd(end.rotation), alpha)),
        translation: mg_v3d(v3d(start.translation).lerp(v3d(end.translation), alpha)),
    }
}
#[no_mangle]
pub extern "C" fn mg_vqf_slerp(start: MgVqf, end: MgVqf, alpha: f32) -> MgVqf {
    MgVqf {
        rotation: mg_qf(qf(start.rotation).slerp_rtm(qf(end.rotation), alpha)),
        translation: mg_v3af(v3af(start.translation).lerp(v3af(end.translation), alpha)),
    }
}
#[no_mangle]
pub extern "C" fn mg_vqd_slerp(start: MgVqd, end: MgVqd, alpha: f64) -> MgVqd {
    MgVqd {
        rotation: mg_qd(qd(start.rotation).slerp(qd(end.rotation), alpha)),
        translation: mg_v3d(v3d(start.translation).lerp(v3d(end.translation), alpha)),
    }
}
#[no_mangle]
pub extern "C" fn mg_vqf_is_finite(input: MgVqf) -> bool {
    qf(input.rotation).is_finite() && v3af(input.translation).is_finite()
}
#[no_mangle]
pub extern "C" fn mg_vqd_is_finite(input: MgVqd) -> bool {
    qd(input.rotation).is_finite() && v3d(input.translation).is_finite()
}

// ============================================================================
// 4. VQS (Similarity Group: mulga::Vqs & DVqs)
// ============================================================================

#[no_mangle]
pub extern "C" fn mg_vqsf_cast_from_d(input: MgVqsd) -> MgVqsf {
    from_vqs(to_dvqs(input).as_vqs())
}
#[no_mangle]
pub extern "C" fn mg_vqsd_cast_from_f(input: MgVqsf) -> MgVqsd {
    from_dvqs(to_vqs(input).as_dvqs())
}
#[no_mangle]
pub extern "C" fn mg_vqsf_from_mat3x3(m: MgMat3x3f) -> MgVqsf {
    from_vqs(Vqs::from_mat3a(m3f(m)))
}
#[no_mangle]
pub extern "C" fn mg_vqsd_from_mat3x3(m: MgMat3x3d) -> MgVqsd {
    from_dvqs(DVqs::from_mat3(m3d(m)))
}
#[no_mangle]
pub extern "C" fn mg_vqsf_from_mat3x4(m: MgMat3x4f) -> MgVqsf {
    from_vqs(Vqs::from_affine(m3x4f(m)))
}
#[no_mangle]
pub extern "C" fn mg_vqsd_from_mat3x4(m: MgMat3x4d) -> MgVqsd {
    from_dvqs(DVqs::from_affine(m3x4d(m)))
}
#[no_mangle]
pub extern "C" fn mg_vqsf_to_mat3x4(vqs: MgVqsf) -> MgMat3x4f {
    mg_m3x4f(to_vqs(vqs).to_affine())
}
#[no_mangle]
pub extern "C" fn mg_vqsd_to_mat3x4(vqs: MgVqsd) -> MgMat3x4d {
    mg_m3x4d(to_dvqs(vqs).to_affine())
}
#[no_mangle]
pub extern "C" fn mg_vqsf_mul(lhs_local: MgVqsf, rhs_parent: MgVqsf) -> MgVqsf {
    from_vqs(to_vqs(rhs_parent) * to_vqs(lhs_local))
}
#[no_mangle]
pub extern "C" fn mg_vqsd_mul(lhs_local: MgVqsd, rhs_parent: MgVqsd) -> MgVqsd {
    from_dvqs(to_dvqs(rhs_parent) * to_dvqs(lhs_local))
}
#[no_mangle]
pub extern "C" fn mg_vqsf_mul_no_scale(lhs_local: MgVqsf, rhs_parent: MgVqsf) -> MgVqsf {
    from_vqs(to_vqs(rhs_parent).mul_no_scale(to_vqs(lhs_local)))
}
#[no_mangle]
pub extern "C" fn mg_vqsd_mul_no_scale(lhs_local: MgVqsd, rhs_parent: MgVqsd) -> MgVqsd {
    from_dvqs(to_dvqs(rhs_parent).mul_no_scale(to_dvqs(lhs_local)))
}
#[no_mangle]
pub extern "C" fn mg_vqsf_mul_point3(pt: MgVec4f, vqs: MgVqsf) -> MgVec4f {
    mg_v3f(to_vqs(vqs).transform_point3(v3f(pt)))
}
#[no_mangle]
pub extern "C" fn mg_vqsd_mul_point3(pt: MgVec4d, vqs: MgVqsd) -> MgVec4d {
    mg_v3d(to_dvqs(vqs).transform_point3(v3d(pt)))
}
#[no_mangle]
pub extern "C" fn mg_vqsf_mul_point3_no_scale(pt: MgVec4f, vqs: MgVqsf) -> MgVec4f {
    mg_v3f(to_vqs(vqs).transform_point3_no_scale(v3f(pt)))
}
#[no_mangle]
pub extern "C" fn mg_vqsd_mul_point3_no_scale(pt: MgVec4d, vqs: MgVqsd) -> MgVec4d {
    mg_v3d(to_dvqs(vqs).transform_point3_no_scale(v3d(pt)))
}
#[no_mangle]
pub extern "C" fn mg_vqsf_inverse(input: MgVqsf) -> MgVqsf {
    from_vqs(to_vqs(input).inverse_or(f32::INFINITY, 0.0))
}
#[no_mangle]
pub extern "C" fn mg_vqsd_inverse(input: MgVqsd) -> MgVqsd {
    from_dvqs(to_dvqs(input).inverse_or(f64::INFINITY, 0.0))
}
#[no_mangle]
pub extern "C" fn mg_vqsf_inverse_fallback(input: MgVqsf, fb: f32, thresh: f32) -> MgVqsf {
    from_vqs(to_vqs(input).inverse_or(fb, thresh))
}
#[no_mangle]
pub extern "C" fn mg_vqsd_inverse_fallback(input: MgVqsd, fb: f64, thresh: f64) -> MgVqsd {
    from_dvqs(to_dvqs(input).inverse_or(fb, thresh))
}
#[no_mangle]
pub extern "C" fn mg_vqsf_inverse_no_scale(input: MgVqsf) -> MgVqsf {
    from_vqs(to_vqs(input).inverse_no_scale())
}
#[no_mangle]
pub extern "C" fn mg_vqsd_inverse_no_scale(input: MgVqsd) -> MgVqsd {
    from_dvqs(to_dvqs(input).inverse_no_scale())
}
#[no_mangle]
pub extern "C" fn mg_vqsf_normalize(input: MgVqsf) -> MgVqsf {
    from_vqs(to_vqs(input).normalize())
}
#[no_mangle]
pub extern "C" fn mg_vqsd_normalize(input: MgVqsd) -> MgVqsd {
    from_dvqs(to_dvqs(input).normalize())
}
#[no_mangle]
pub extern "C" fn mg_vqsf_lerp(s: MgVqsf, e: MgVqsf, a: f32) -> MgVqsf {
    from_vqs(to_vqs(s).lerp(to_vqs(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqsd_lerp(s: MgVqsd, e: MgVqsd, a: f64) -> MgVqsd {
    from_dvqs(to_dvqs(s).lerp(to_dvqs(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqsf_lerp_no_scale(s: MgVqsf, e: MgVqsf, a: f32) -> MgVqsf {
    from_vqs(to_vqs(s).lerp_no_scale(to_vqs(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqsd_lerp_no_scale(s: MgVqsd, e: MgVqsd, a: f64) -> MgVqsd {
    from_dvqs(to_dvqs(s).lerp_no_scale(to_dvqs(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqsf_slerp(s: MgVqsf, e: MgVqsf, a: f32) -> MgVqsf {
    from_vqs(to_vqs(s).slerp(to_vqs(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqsd_slerp(s: MgVqsd, e: MgVqsd, a: f64) -> MgVqsd {
    from_dvqs(to_dvqs(s).slerp(to_dvqs(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqsf_slerp_no_scale(s: MgVqsf, e: MgVqsf, a: f32) -> MgVqsf {
    from_vqs(to_vqs(s).slerp_no_scale(to_vqs(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqsd_slerp_no_scale(s: MgVqsd, e: MgVqsd, a: f64) -> MgVqsd {
    from_dvqs(to_dvqs(s).slerp_no_scale(to_dvqs(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqsf_is_finite(input: MgVqsf) -> bool {
    to_vqs(input).is_finite()
}
#[no_mangle]
pub extern "C" fn mg_vqsd_is_finite(input: MgVqsd) -> bool {
    to_dvqs(input).is_finite()
}

// ============================================================================
// 5. VQV / QVV (Non-Uniform Scale: mulga::Vqv & DVqv)
// ============================================================================

#[no_mangle]
pub extern "C" fn mg_vqvf_cast_from_d(input: MgVqvd) -> MgVqvf {
    from_vqv(to_dvqv(input).as_vqv())
}
#[no_mangle]
pub extern "C" fn mg_vqvd_cast_from_f(input: MgVqvf) -> MgVqvd {
    from_dvqv(to_vqv(input).as_dvqv())
}
#[no_mangle]
pub extern "C" fn mg_vqvf_from_mat3x3(m: MgMat3x3f) -> MgVqvf {
    from_vqv(Vqv::from_mat3a(m3f(m)))
}
#[no_mangle]
pub extern "C" fn mg_vqvd_from_mat3x3(m: MgMat3x3d) -> MgVqvd {
    from_dvqv(DVqv::from_mat3(m3d(m)))
}
#[no_mangle]
pub extern "C" fn mg_vqvf_from_mat3x4(m: MgMat3x4f) -> MgVqvf {
    from_vqv(Vqv::from_affine(m3x4f(m)))
}
#[no_mangle]
pub extern "C" fn mg_vqvd_from_mat3x4(m: MgMat3x4d) -> MgVqvd {
    from_dvqv(DVqv::from_affine(m3x4d(m)))
}
#[no_mangle]
pub extern "C" fn mg_vqvf_to_mat3x4(vqv: MgVqvf) -> MgMat3x4f {
    mg_m3x4f(to_vqv(vqv).to_affine())
}
#[no_mangle]
pub extern "C" fn mg_vqvd_to_mat3x4(vqv: MgVqvd) -> MgMat3x4d {
    mg_m3x4d(to_dvqv(vqv).to_affine())
}
#[no_mangle]
pub extern "C" fn mg_vqvf_mul(lhs_local: MgVqvf, rhs_parent: MgVqvf) -> MgVqvf {
    from_vqv(to_vqv(rhs_parent) * to_vqv(lhs_local))
}
#[no_mangle]
pub extern "C" fn mg_vqvd_mul(lhs_local: MgVqvd, rhs_parent: MgVqvd) -> MgVqvd {
    from_dvqv(to_dvqv(rhs_parent) * to_dvqv(lhs_local))
}
#[no_mangle]
pub extern "C" fn mg_vqvf_mul_no_scale(lhs_local: MgVqvf, rhs_parent: MgVqvf) -> MgVqvf {
    from_vqv(to_vqv(rhs_parent).mul_no_scale(to_vqv(lhs_local)))
}
#[no_mangle]
pub extern "C" fn mg_vqvd_mul_no_scale(lhs_local: MgVqvd, rhs_parent: MgVqvd) -> MgVqvd {
    from_dvqv(to_dvqv(rhs_parent).mul_no_scale(to_dvqv(lhs_local)))
}
#[no_mangle]
pub extern "C" fn mg_vqvf_mul_point3(pt: MgVec4f, vqv: MgVqvf) -> MgVec4f {
    mg_v3f(to_vqv(vqv).transform_point3(v3f(pt)))
}
#[no_mangle]
pub extern "C" fn mg_vqvd_mul_point3(pt: MgVec4d, vqv: MgVqvd) -> MgVec4d {
    mg_v3d(to_dvqv(vqv).transform_point3(v3d(pt)))
}
#[no_mangle]
pub extern "C" fn mg_vqvf_mul_point3_no_scale(pt: MgVec4f, vqv: MgVqvf) -> MgVec4f {
    mg_v3f(to_vqv(vqv).transform_point3_no_scale(v3f(pt)))
}
#[no_mangle]
pub extern "C" fn mg_vqvd_mul_point3_no_scale(pt: MgVec4d, vqv: MgVqvd) -> MgVec4d {
    mg_v3d(to_dvqv(vqv).transform_point3_no_scale(v3d(pt)))
}

#[no_mangle]
pub extern "C" fn mg_vqvf_inverse_mul_point3(pt: MgVec4f, vqv: MgVqvf) -> MgVec4f {
    let v = to_vqv(vqv);
    mg_v3af((v.rotation.conjugate() * (v3af(pt) - v.translation)) / v.scale)
}
#[no_mangle]
pub extern "C" fn mg_vqvd_inverse_mul_point3(pt: MgVec4d, vqv: MgVqvd) -> MgVec4d {
    let v = to_dvqv(vqv);
    mg_v3d((v.rotation.conjugate() * (v3d(pt) - v.translation)) / v.scale)
}
#[no_mangle]
pub extern "C" fn mg_vqvf_inverse_mul_point3_fallback(
    pt: MgVec4f,
    vqv: MgVqvf,
    fb: MgVec4f,
    thresh: f32,
) -> MgVec4f {
    mg_v3af(to_vqv(vqv).inverse_transform_point3a_or(v3af(pt), v3af(fb), thresh))
}
#[no_mangle]
pub extern "C" fn mg_vqvd_inverse_mul_point3_fallback(
    pt: MgVec4d,
    vqv: MgVqvd,
    fb: MgVec4d,
    thresh: f64,
) -> MgVec4d {
    mg_v3d(to_dvqv(vqv).inverse_transform_point3_or(v3d(pt), v3d(fb), thresh))
}

// rtm::vqv_mul_inverse(lhs_local, rhs_parent) == parent^-1 * local == rhs_parent.inv_mul(lhs_local)
#[no_mangle]
pub extern "C" fn mg_vqvf_mul_inverse(lhs_local: MgVqvf, rhs_parent: MgVqvf) -> MgVqvf {
    from_vqv(to_vqv(rhs_parent).inv_mul(to_vqv(lhs_local)))
}
#[no_mangle]
pub extern "C" fn mg_vqvd_mul_inverse(lhs_local: MgVqvd, rhs_parent: MgVqvd) -> MgVqvd {
    from_dvqv(to_dvqv(rhs_parent).inv_mul(to_dvqv(lhs_local)))
}
#[no_mangle]
pub extern "C" fn mg_vqvf_mul_inverse_fallback(
    lhs: MgVqvf,
    rhs: MgVqvf,
    fb: MgVec4f,
    th: f32,
) -> MgVqvf {
    from_vqv(to_vqv(rhs).inv_mul_or(to_vqv(lhs), v3af(fb), th))
}
#[no_mangle]
pub extern "C" fn mg_vqvd_mul_inverse_fallback(
    lhs: MgVqvd,
    rhs: MgVqvd,
    fb: MgVec4d,
    th: f64,
) -> MgVqvd {
    from_dvqv(to_dvqv(rhs).inv_mul_or(to_dvqv(lhs), v3d(fb), th))
}

// rtm::vqv_inverse_mul(lhs, rhs) == rhs.mul_inv(lhs)
#[no_mangle]
pub extern "C" fn mg_vqvf_inverse_mul(lhs: MgVqvf, rhs: MgVqvf) -> MgVqvf {
    from_vqv(to_vqv(rhs).mul_inv(to_vqv(lhs)))
}
#[no_mangle]
pub extern "C" fn mg_vqvd_inverse_mul(lhs: MgVqvd, rhs: MgVqvd) -> MgVqvd {
    from_dvqv(to_dvqv(rhs).mul_inv(to_dvqv(lhs)))
}
#[no_mangle]
pub extern "C" fn mg_vqvf_inverse_mul_fallback(
    lhs: MgVqvf,
    rhs: MgVqvf,
    fb: MgVec4f,
    th: f32,
) -> MgVqvf {
    from_vqv(to_vqv(rhs).mul_inv_or(to_vqv(lhs), v3af(fb), th))
}
#[no_mangle]
pub extern "C" fn mg_vqvd_inverse_mul_fallback(
    lhs: MgVqvd,
    rhs: MgVqvd,
    fb: MgVec4d,
    th: f64,
) -> MgVqvd {
    from_dvqv(to_dvqv(rhs).mul_inv_or(to_dvqv(lhs), v3d(fb), th))
}

#[no_mangle]
pub extern "C" fn mg_vqvf_inverse(input: MgVqvf) -> MgVqvf {
    let v = to_vqv(input);
    let inv_rot = v.rotation.conjugate();
    let inv_s = v.scale.recip();
    from_vqv(Vqv {
        rotation: inv_rot,
        translation: -(inv_rot * (v.translation * inv_s)),
        scale: inv_s,
    })
}
#[no_mangle]
pub extern "C" fn mg_vqvd_inverse(input: MgVqvd) -> MgVqvd {
    let v = to_dvqv(input);
    let inv_rot = v.rotation.conjugate();
    let inv_s = v.scale.recip();
    from_dvqv(DVqv {
        rotation: inv_rot,
        translation: -(inv_rot * (v.translation * inv_s)),
        scale: inv_s,
    })
}
#[no_mangle]
pub extern "C" fn mg_vqvf_inverse_fallback(input: MgVqvf, fb: MgVec4f, th: f32) -> MgVqvf {
    from_vqv(to_vqv(input).inverse_or(v3af(fb), th))
}
#[no_mangle]
pub extern "C" fn mg_vqvd_inverse_fallback(input: MgVqvd, fb: MgVec4d, th: f64) -> MgVqvd {
    from_dvqv(to_dvqv(input).inverse_or(v3d(fb), th))
}
#[no_mangle]
pub extern "C" fn mg_vqvf_inverse_no_scale(input: MgVqvf) -> MgVqvf {
    from_vqv(to_vqv(input).inverse_no_scale())
}
#[no_mangle]
pub extern "C" fn mg_vqvd_inverse_no_scale(input: MgVqvd) -> MgVqvd {
    from_dvqv(to_dvqv(input).inverse_no_scale())
}
#[no_mangle]
pub extern "C" fn mg_vqvf_normalize(input: MgVqvf) -> MgVqvf {
    from_vqv(to_vqv(input).normalize())
}
#[no_mangle]
pub extern "C" fn mg_vqvd_normalize(input: MgVqvd) -> MgVqvd {
    from_dvqv(to_dvqv(input).normalize())
}
#[no_mangle]
pub extern "C" fn mg_vqvf_lerp(s: MgVqvf, e: MgVqvf, a: f32) -> MgVqvf {
    from_vqv(to_vqv(s).lerp(to_vqv(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqvd_lerp(s: MgVqvd, e: MgVqvd, a: f64) -> MgVqvd {
    from_dvqv(to_dvqv(s).lerp(to_dvqv(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqvf_lerp_no_scale(s: MgVqvf, e: MgVqvf, a: f32) -> MgVqvf {
    from_vqv(to_vqv(s).lerp_no_scale(to_vqv(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqvd_lerp_no_scale(s: MgVqvd, e: MgVqvd, a: f64) -> MgVqvd {
    from_dvqv(to_dvqv(s).lerp_no_scale(to_dvqv(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqvf_slerp(s: MgVqvf, e: MgVqvf, a: f32) -> MgVqvf {
    from_vqv(to_vqv(s).slerp(to_vqv(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqvd_slerp(s: MgVqvd, e: MgVqvd, a: f64) -> MgVqvd {
    from_dvqv(to_dvqv(s).slerp(to_dvqv(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqvf_slerp_no_scale(s: MgVqvf, e: MgVqvf, a: f32) -> MgVqvf {
    from_vqv(to_vqv(s).slerp_no_scale(to_vqv(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqvd_slerp_no_scale(s: MgVqvd, e: MgVqvd, a: f64) -> MgVqvd {
    from_dvqv(to_dvqv(s).slerp_no_scale(to_dvqv(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqvf_is_finite(input: MgVqvf) -> bool {
    to_vqv(input).is_finite()
}
#[no_mangle]
pub extern "C" fn mg_vqvd_is_finite(input: MgVqvd) -> bool {
    to_dvqv(input).is_finite()
}

// ============================================================================
// 6. VQM (4-Register Scale/Shear Affine Group: mulga::Vqm & DVqm)
// ============================================================================

#[no_mangle]
pub extern "C" fn mg_vqmf_identity() -> MgVqmf {
    from_vqm(Vqm::IDENTITY)
}
#[no_mangle]
pub extern "C" fn mg_vqmd_identity() -> MgVqmd {
    from_dvqm(DVqm::IDENTITY)
}
#[no_mangle]
pub extern "C" fn mg_vqmf_cast_from_d(input: MgVqmd) -> MgVqmf {
    from_vqm(to_dvqm(input).as_vqm())
}
#[no_mangle]
pub extern "C" fn mg_vqmd_cast_from_f(input: MgVqmf) -> MgVqmd {
    from_dvqm(to_vqm(input).as_dvqm())
}
#[no_mangle]
pub extern "C" fn mg_vqmf_set_scale(rot: MgQuatf, trans: MgVec4f, sc: MgVec4f) -> MgVqmf {
    from_vqm(Vqm::from_scale_rotation_translation(
        v3f(sc),
        qf(rot),
        v3f(trans),
    ))
}
#[no_mangle]
pub extern "C" fn mg_vqmd_set_scale(rot: MgQuatd, trans: MgVec4d, sc: MgVec4d) -> MgVqmd {
    from_dvqm(DVqm::from_scale_rotation_translation(
        v3d(sc),
        qd(rot),
        v3d(trans),
    ))
}
#[no_mangle]
pub extern "C" fn mg_vqmf_set_mat3x3(rot: MgQuatf, trans: MgVec4f, ss: MgMat3x3f) -> MgVqmf {
    from_vqm(Vqm::from_parts(v3f(trans), qf(rot), m3f(ss)))
}
#[no_mangle]
pub extern "C" fn mg_vqmd_set_mat3x3(rot: MgQuatd, trans: MgVec4d, ss: MgMat3x3d) -> MgVqmd {
    from_dvqm(DVqm::from_parts(v3d(trans), qd(rot), m3d(ss)))
}
#[no_mangle]
pub extern "C" fn mg_vqmf_from_mat3x3(m: MgMat3x3f) -> MgVqmf {
    from_vqm(Vqm::from_mat3a(m3f(m)))
}
#[no_mangle]
pub extern "C" fn mg_vqmd_from_mat3x3(m: MgMat3x3d) -> MgVqmd {
    from_dvqm(DVqm::from_mat3(m3d(m)))
}
#[no_mangle]
pub extern "C" fn mg_vqmf_from_mat3x4(m: MgMat3x4f) -> MgVqmf {
    from_vqm(Vqm::from_affine(m3x4f(m)))
}
#[no_mangle]
pub extern "C" fn mg_vqmd_from_mat3x4(m: MgMat3x4d) -> MgVqmd {
    from_dvqm(DVqm::from_affine(m3x4d(m)))
}
#[no_mangle]
pub extern "C" fn mg_vqmf_to_mat3x4(vqm: MgVqmf) -> MgMat3x4f {
    mg_m3x4f(to_vqm(vqm).to_affine())
}
#[no_mangle]
pub extern "C" fn mg_vqmd_to_mat3x4(vqm: MgVqmd) -> MgMat3x4d {
    mg_m3x4d(to_dvqm(vqm).to_affine())
}
#[no_mangle]
pub extern "C" fn mg_vqmf_has_identity_scale_shear(vqm: MgVqmf) -> bool {
    to_vqm(vqm).has_identity_scale_shear()
}
#[no_mangle]
pub extern "C" fn mg_vqmd_has_identity_scale_shear(vqm: MgVqmd) -> bool {
    to_dvqm(vqm).has_identity_scale_shear()
}
#[no_mangle]
pub extern "C" fn mg_vqmf_get_rotation(vqm: MgVqmf) -> MgQuatf {
    vqm.rotation
}
#[no_mangle]
pub extern "C" fn mg_vqmd_get_rotation(vqm: MgVqmd) -> MgQuatd {
    vqm.rotation
}
#[no_mangle]
pub extern "C" fn mg_vqmf_set_rotation(vqm: MgVqmf, rot: MgQuatf) -> MgVqmf {
    from_vqm(to_vqm(vqm).with_rotation(qf(rot)))
}
#[no_mangle]
pub extern "C" fn mg_vqmd_set_rotation(vqm: MgVqmd, rot: MgQuatd) -> MgVqmd {
    from_dvqm(to_dvqm(vqm).with_rotation(qd(rot)))
}
#[no_mangle]
pub extern "C" fn mg_vqmf_get_translation(vqm: MgVqmf) -> MgVec4f {
    mg_v3f(to_vqm(vqm).translation())
}
#[no_mangle]
pub extern "C" fn mg_vqmd_get_translation(vqm: MgVqmd) -> MgVec4d {
    mg_v3d(to_dvqm(vqm).translation())
}
#[no_mangle]
pub extern "C" fn mg_vqmf_set_translation(vqm: MgVqmf, t: MgVec4f) -> MgVqmf {
    from_vqm(to_vqm(vqm).with_translation(v3f(t)))
}
#[no_mangle]
pub extern "C" fn mg_vqmd_set_translation(vqm: MgVqmd, t: MgVec4d) -> MgVqmd {
    from_dvqm(to_dvqm(vqm).with_translation(v3d(t)))
}
#[no_mangle]
pub extern "C" fn mg_vqmf_get_scale(vqm: MgVqmf) -> MgVec4f {
    mg_v3f(to_vqm(vqm).scale())
}
#[no_mangle]
pub extern "C" fn mg_vqmd_get_scale(vqm: MgVqmd) -> MgVec4d {
    mg_v3d(to_dvqm(vqm).scale())
}
#[no_mangle]
pub extern "C" fn mg_vqmf_with_scale(vqm: MgVqmf, sc: MgVec4f) -> MgVqmf {
    from_vqm(to_vqm(vqm).with_scale(v3f(sc)))
}
#[no_mangle]
pub extern "C" fn mg_vqmd_with_scale(vqm: MgVqmd, sc: MgVec4d) -> MgVqmd {
    from_dvqm(to_dvqm(vqm).with_scale(v3d(sc)))
}
#[no_mangle]
pub extern "C" fn mg_vqmf_get_scale_shear(vqm: MgVqmf) -> MgMat3x3f {
    mg_m3f(to_vqm(vqm).scale_shear())
}
#[no_mangle]
pub extern "C" fn mg_vqmd_get_scale_shear(vqm: MgVqmd) -> MgMat3x3d {
    mg_m3d(to_dvqm(vqm).scale_shear())
}
#[no_mangle]
pub extern "C" fn mg_vqmf_with_scale_shear(vqm: MgVqmf, ss: MgMat3x3f) -> MgVqmf {
    from_vqm(to_vqm(vqm).with_scale_shear(m3f(ss)))
}
#[no_mangle]
pub extern "C" fn mg_vqmd_with_scale_shear(vqm: MgVqmd, ss: MgMat3x3d) -> MgVqmd {
    from_dvqm(to_dvqm(vqm).with_scale_shear(m3d(ss)))
}
#[no_mangle]
pub extern "C" fn mg_vqmf_add(lhs: MgVqmf, rhs: MgVqmf) -> MgVqmf {
    from_vqm(to_vqm(lhs) + to_vqm(rhs))
}
#[no_mangle]
pub extern "C" fn mg_vqmd_add(lhs: MgVqmd, rhs: MgVqmd) -> MgVqmd {
    from_dvqm(to_dvqm(lhs) + to_dvqm(rhs))
}
#[no_mangle]
pub extern "C" fn mg_vqmf_mul(lhs_local: MgVqmf, rhs_parent: MgVqmf) -> MgVqmf {
    from_vqm(to_vqm(rhs_parent) * to_vqm(lhs_local))
}
#[no_mangle]
pub extern "C" fn mg_vqmd_mul(lhs_local: MgVqmd, rhs_parent: MgVqmd) -> MgVqmd {
    from_dvqm(to_dvqm(rhs_parent) * to_dvqm(lhs_local))
}
#[no_mangle]
pub extern "C" fn mg_vqmf_mul_scalar(vqm: MgVqmf, s: f32) -> MgVqmf {
    from_vqm(to_vqm(vqm) * s)
}
#[no_mangle]
pub extern "C" fn mg_vqmd_mul_scalar(vqm: MgVqmd, s: f64) -> MgVqmd {
    from_dvqm(to_dvqm(vqm) * s)
}
#[no_mangle]
pub extern "C" fn mg_vqmf_mul_point3(pt: MgVec4f, vqm: MgVqmf) -> MgVec4f {
    mg_v3f(to_vqm(vqm).transform_point3(v3f(pt)))
}
#[no_mangle]
pub extern "C" fn mg_vqmd_mul_point3(pt: MgVec4d, vqm: MgVqmd) -> MgVec4d {
    mg_v3d(to_dvqm(vqm).transform_point3(v3d(pt)))
}
#[no_mangle]
pub extern "C" fn mg_vqmf_mul_vector3(vec: MgVec4f, vqm: MgVqmf) -> MgVec4f {
    mg_v3f(to_vqm(vqm).transform_vector3(v3f(vec)))
}
#[no_mangle]
pub extern "C" fn mg_vqmd_mul_vector3(vec: MgVec4d, vqm: MgVqmd) -> MgVec4d {
    mg_v3d(to_dvqm(vqm).transform_vector3(v3d(vec)))
}
#[no_mangle]
pub extern "C" fn mg_vqmf_inverse(input: MgVqmf) -> MgVqmf {
    from_vqm(to_vqm(input).inverse())
}
#[no_mangle]
pub extern "C" fn mg_vqmd_inverse(input: MgVqmd) -> MgVqmd {
    from_dvqm(to_dvqm(input).inverse())
}
#[no_mangle]
pub extern "C" fn mg_vqmf_inverse_fallback(input: MgVqmf, fb: MgVec4f, th: f32) -> MgVqmf {
    from_vqm(to_vqm(input).inverse_with_fallback_scale(v3f(fb), th))
}
#[no_mangle]
pub extern "C" fn mg_vqmd_inverse_fallback(input: MgVqmd, fb: MgVec4d, th: f64) -> MgVqmd {
    from_dvqm(to_dvqm(input).inverse_with_fallback_scale(v3d(fb), th))
}
#[no_mangle]
pub extern "C" fn mg_vqmf_normalize(input: MgVqmf) -> MgVqmf {
    from_vqm(to_vqm(input).normalize())
}
#[no_mangle]
pub extern "C" fn mg_vqmd_normalize(input: MgVqmd) -> MgVqmd {
    from_dvqm(to_dvqm(input).normalize())
}
#[no_mangle]
pub extern "C" fn mg_vqmf_lerp(s: MgVqmf, e: MgVqmf, a: f32) -> MgVqmf {
    from_vqm(to_vqm(s).lerp(to_vqm(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqmd_lerp(s: MgVqmd, e: MgVqmd, a: f64) -> MgVqmd {
    from_dvqm(to_dvqm(s).lerp(to_dvqm(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqmf_slerp(s: MgVqmf, e: MgVqmf, a: f32) -> MgVqmf {
    from_vqm(to_vqm(s).slerp(to_vqm(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqmd_slerp(s: MgVqmd, e: MgVqmd, a: f64) -> MgVqmd {
    from_dvqm(to_dvqm(s).slerp(to_dvqm(e), a))
}
#[no_mangle]
pub extern "C" fn mg_vqmf_is_finite(input: MgVqmf) -> bool {
    to_vqm(input).is_finite()
}
#[no_mangle]
pub extern "C" fn mg_vqmd_is_finite(input: MgVqmd) -> bool {
    to_dvqm(input).is_finite()
}

// ============================================================================
// 7. Camera Utils C ABI (mulga::camera f32 & f64)
// ============================================================================

#[no_mangle]
pub extern "C" fn mg_cameraf_matrix_look_to(pos: MgVec4f, dir: MgVec4f, up: MgVec4f) -> MgMat3x4f {
    mg_m3x4f(mulga::camera::matrix_look_to_a(
        v3af(pos),
        v3af(dir),
        v3af(up),
    ))
}
#[no_mangle]
pub extern "C" fn mg_camerad_matrix_look_to(pos: MgVec4d, dir: MgVec4d, up: MgVec4d) -> MgMat3x4d {
    mg_m3x4d(mulga::camera::matrix_look_to_d(v3d(pos), v3d(dir), v3d(up)))
}
#[no_mangle]
pub extern "C" fn mg_cameraf_matrix_look_at(
    pos: MgVec4f,
    target: MgVec4f,
    up: MgVec4f,
) -> MgMat3x4f {
    mg_m3x4f(mulga::camera::matrix_look_at_a(
        v3af(pos),
        v3af(target),
        v3af(up),
    ))
}
#[no_mangle]
pub extern "C" fn mg_camerad_matrix_look_at(
    pos: MgVec4d,
    target: MgVec4d,
    up: MgVec4d,
) -> MgMat3x4d {
    mg_m3x4d(mulga::camera::matrix_look_at_d(
        v3d(pos),
        v3d(target),
        v3d(up),
    ))
}
#[no_mangle]
pub extern "C" fn mg_cameraf_view_look_to(pos: MgVec4f, dir: MgVec4f, up: MgVec4f) -> MgMat3x4f {
    mg_m3x4f(mulga::camera::view_look_to_a(
        v3af(pos),
        v3af(dir),
        v3af(up),
    ))
}
#[no_mangle]
pub extern "C" fn mg_camerad_view_look_to(pos: MgVec4d, dir: MgVec4d, up: MgVec4d) -> MgMat3x4d {
    mg_m3x4d(mulga::camera::view_look_to_d(v3d(pos), v3d(dir), v3d(up)))
}
#[no_mangle]
pub extern "C" fn mg_cameraf_view_look_at(pos: MgVec4f, target: MgVec4f, up: MgVec4f) -> MgMat3x4f {
    mg_m3x4f(mulga::camera::view_look_at_a(
        v3af(pos),
        v3af(target),
        v3af(up),
    ))
}
#[no_mangle]
pub extern "C" fn mg_camerad_view_look_at(pos: MgVec4d, target: MgVec4d, up: MgVec4d) -> MgMat3x4d {
    mg_m3x4d(mulga::camera::view_look_at_d(
        v3d(pos),
        v3d(target),
        v3d(up),
    ))
}
#[no_mangle]
pub extern "C" fn mg_cameraf_proj_perspective(
    width: f32,
    height: f32,
    near_d: f32,
    far_d: f32,
) -> MgMat4x4f {
    mg_m4f(mulga::camera::proj_perspective(
        width, height, near_d, far_d,
    ))
}
#[no_mangle]
pub extern "C" fn mg_camerad_proj_perspective(
    width: f64,
    height: f64,
    near_d: f64,
    far_d: f64,
) -> MgMat4x4d {
    mg_m4d(mulga::camera::proj_perspective_d(
        width, height, near_d, far_d,
    ))
}
#[no_mangle]
pub extern "C" fn mg_cameraf_proj_perspective_fov(
    fov_y: f32,
    aspect: f32,
    near_d: f32,
    far_d: f32,
) -> MgMat4x4f {
    mg_m4f(mulga::camera::proj_perspective_fov(
        fov_y, aspect, near_d, far_d,
    ))
}
#[no_mangle]
pub extern "C" fn mg_camerad_proj_perspective_fov(
    fov_y: f64,
    aspect: f64,
    near_d: f64,
    far_d: f64,
) -> MgMat4x4d {
    mg_m4d(mulga::camera::proj_perspective_fov_d(
        fov_y, aspect, near_d, far_d,
    ))
}
#[no_mangle]
pub extern "C" fn mg_cameraf_proj_orthographic(
    width: f32,
    height: f32,
    near_d: f32,
    far_d: f32,
) -> MgMat4x4f {
    mg_m4f(mulga::camera::proj_orthographic(
        width, height, near_d, far_d,
    ))
}
#[no_mangle]
pub extern "C" fn mg_camerad_proj_orthographic(
    width: f64,
    height: f64,
    near_d: f64,
    far_d: f64,
) -> MgMat4x4d {
    mg_m4d(mulga::camera::proj_orthographic_d(
        width, height, near_d, far_d,
    ))
}

// ============================================================================
// 8. Compile-Time C ABI Layout Proofs (All 18 #[repr(C)] Structs vs mulga_ffi.h)
// ============================================================================

const _: () = {
    use core::mem::{align_of, offset_of, size_of};

    assert!(size_of::<MgVec4f>() == 16 && align_of::<MgVec4f>() == 4);
    assert!(
        offset_of!(MgVec4f, x) == 0
            && offset_of!(MgVec4f, y) == 4
            && offset_of!(MgVec4f, z) == 8
            && offset_of!(MgVec4f, w) == 12
    );

    assert!(size_of::<MgVec4d>() == 32 && align_of::<MgVec4d>() == align_of::<f64>());
    assert!(
        offset_of!(MgVec4d, x) == 0
            && offset_of!(MgVec4d, y) == 8
            && offset_of!(MgVec4d, z) == 16
            && offset_of!(MgVec4d, w) == 24
    );

    assert!(size_of::<MgQuatf>() == 16 && align_of::<MgQuatf>() == 4);
    assert!(
        offset_of!(MgQuatf, x) == 0
            && offset_of!(MgQuatf, y) == 4
            && offset_of!(MgQuatf, z) == 8
            && offset_of!(MgQuatf, w) == 12
    );

    assert!(size_of::<MgQuatd>() == 32 && align_of::<MgQuatd>() == align_of::<f64>());
    assert!(
        offset_of!(MgQuatd, x) == 0
            && offset_of!(MgQuatd, y) == 8
            && offset_of!(MgQuatd, z) == 16
            && offset_of!(MgQuatd, w) == 24
    );

    assert!(size_of::<MgVqf>() == 32 && align_of::<MgVqf>() == 4);
    assert!(offset_of!(MgVqf, rotation) == 0 && offset_of!(MgVqf, translation) == 16);

    assert!(size_of::<MgVqd>() == 64 && align_of::<MgVqd>() == align_of::<f64>());
    assert!(offset_of!(MgVqd, rotation) == 0 && offset_of!(MgVqd, translation) == 32);

    assert!(size_of::<MgVqsf>() == 32 && align_of::<MgVqsf>() == 4);
    assert!(offset_of!(MgVqsf, rotation) == 0 && offset_of!(MgVqsf, translation_scale) == 16);

    assert!(size_of::<MgVqsd>() == 64 && align_of::<MgVqsd>() == align_of::<f64>());
    assert!(offset_of!(MgVqsd, rotation) == 0 && offset_of!(MgVqsd, translation_scale) == 32);

    assert!(size_of::<MgVqvf>() == 48 && align_of::<MgVqvf>() == 4);
    assert!(
        offset_of!(MgVqvf, rotation) == 0
            && offset_of!(MgVqvf, translation) == 16
            && offset_of!(MgVqvf, scale) == 32
    );

    assert!(size_of::<MgVqvd>() == 96 && align_of::<MgVqvd>() == align_of::<f64>());
    assert!(
        offset_of!(MgVqvd, rotation) == 0
            && offset_of!(MgVqvd, translation) == 32
            && offset_of!(MgVqvd, scale) == 64
    );

    assert!(size_of::<MgVqmf>() == 64 && align_of::<MgVqmf>() == 4);
    assert!(
        offset_of!(MgVqmf, rotation) == 0
            && offset_of!(MgVqmf, translation_m22) == 16
            && offset_of!(MgVqmf, x_axis_m20) == 32
            && offset_of!(MgVqmf, y_axis_m21) == 48
    );

    assert!(size_of::<MgVqmd>() == 128 && align_of::<MgVqmd>() == align_of::<f64>());
    assert!(
        offset_of!(MgVqmd, rotation) == 0
            && offset_of!(MgVqmd, translation_m22) == 32
            && offset_of!(MgVqmd, x_axis_m20) == 64
            && offset_of!(MgVqmd, y_axis_m21) == 96
    );

    assert!(size_of::<MgMat3x3f>() == 48 && align_of::<MgMat3x3f>() == 4);
    assert!(
        offset_of!(MgMat3x3f, x_axis) == 0
            && offset_of!(MgMat3x3f, y_axis) == 16
            && offset_of!(MgMat3x3f, z_axis) == 32
    );

    assert!(size_of::<MgMat3x3d>() == 96 && align_of::<MgMat3x3d>() == align_of::<f64>());
    assert!(
        offset_of!(MgMat3x3d, x_axis) == 0
            && offset_of!(MgMat3x3d, y_axis) == 32
            && offset_of!(MgMat3x3d, z_axis) == 64
    );

    assert!(size_of::<MgMat3x4f>() == 64 && align_of::<MgMat3x4f>() == 4);
    assert!(
        offset_of!(MgMat3x4f, x_axis) == 0
            && offset_of!(MgMat3x4f, y_axis) == 16
            && offset_of!(MgMat3x4f, z_axis) == 32
            && offset_of!(MgMat3x4f, w_axis) == 48
    );

    assert!(size_of::<MgMat3x4d>() == 128 && align_of::<MgMat3x4d>() == align_of::<f64>());
    assert!(
        offset_of!(MgMat3x4d, x_axis) == 0
            && offset_of!(MgMat3x4d, y_axis) == 32
            && offset_of!(MgMat3x4d, z_axis) == 64
            && offset_of!(MgMat3x4d, w_axis) == 96
    );

    assert!(size_of::<MgMat4x4f>() == 64 && align_of::<MgMat4x4f>() == 4);
    assert!(
        offset_of!(MgMat4x4f, x_axis) == 0
            && offset_of!(MgMat4x4f, y_axis) == 16
            && offset_of!(MgMat4x4f, z_axis) == 32
            && offset_of!(MgMat4x4f, w_axis) == 48
    );

    assert!(size_of::<MgMat4x4d>() == 128 && align_of::<MgMat4x4d>() == align_of::<f64>());
    assert!(
        offset_of!(MgMat4x4d, x_axis) == 0
            && offset_of!(MgMat4x4d, y_axis) == 32
            && offset_of!(MgMat4x4d, z_axis) == 64
            && offset_of!(MgMat4x4d, w_axis) == 96
    );
};

#[cfg(test)]
mod ffi_miri_and_abi_tests {
    use super::*;

    #[test]
    #[allow(clippy::cast_ptr_alignment)]
    fn miri_unsafe_c_apis_handle_null_aliased_and_unaligned_pointers() {
        unsafe {
            // 1. Null pointers
            mg_scalarf_sincos(0.5, core::ptr::null_mut(), core::ptr::null_mut());
            mg_scalard_sincos(0.5, core::ptr::null_mut(), core::ptr::null_mut());
            mg_vector_pack_half(
                MgVec4f {
                    x: 1.0,
                    y: 2.0,
                    z: 3.0,
                    w: 4.0,
                },
                core::ptr::null_mut(),
            );
            let z = mg_vector_unpack_half(core::ptr::null());
            assert_eq!((z.x, z.y, z.z, z.w), (0.0, 0.0, 0.0, 0.0));

            // 2. Aliased pointers (out_sin == out_cos)
            let mut alias_f = 0.0_f32;
            let pf = core::ptr::addr_of_mut!(alias_f);
            mg_scalarf_sincos(0.0, pf, pf);
            assert!((alias_f - 1.0).abs() < 1e-6);

            let mut alias_d = 0.0_f64;
            let pd = core::ptr::addr_of_mut!(alias_d);
            mg_scalard_sincos(0.0, pd, pd);
            assert!((alias_d - 1.0).abs() < 1e-12);

            // 3. Odd-byte unaligned pointers (#pragma pack(1) simulation under Miri!)
            let mut unaligned_bytes = [0u8; 32];
            let base = unaligned_bytes.as_mut_ptr();
            let odd_f32_sin = base.add(1).cast::<f32>();
            let odd_f32_cos = base.add(5).cast::<f32>();
            mg_scalarf_sincos(core::f32::consts::FRAC_PI_2, odd_f32_sin, odd_f32_cos);
            assert!((odd_f32_sin.read_unaligned() - 1.0).abs() < 1e-5);
            assert!(odd_f32_cos.read_unaligned().abs() < 1e-5);

            let odd_f64_sin = base.add(3).cast::<f64>();
            let odd_f64_cos = base.add(11).cast::<f64>();
            mg_scalard_sincos(core::f64::consts::FRAC_PI_2, odd_f64_sin, odd_f64_cos);
            assert!((odd_f64_sin.read_unaligned() - 1.0).abs() < 1e-12);
            assert!(odd_f64_cos.read_unaligned().abs() < 1e-12);

            let odd_u16_ptr = base.add(19).cast::<u16>();
            let vin = MgVec4f {
                x: 1.0,
                y: -2.0,
                z: 0.5,
                w: 65504.0,
            };
            mg_vector_pack_half(vin, odd_u16_ptr);
            let vout = mg_vector_unpack_half(odd_u16_ptr.cast_const());
            assert_eq!((vout.x, vout.y, vout.z, vout.w), (1.0, -2.0, 0.5, 65504.0));
        }
    }

    #[test]
    fn miri_adversarial_nan_inf_zero_never_panics_across_ffi() {
        let nan_v = MgVec4f {
            x: f32::NAN,
            y: f32::INFINITY,
            z: f32::NEG_INFINITY,
            w: -0.0,
        };
        let zero_m3x4 = MgMat3x4f::default();
        let nan_m3x4 = MgMat3x4f {
            x_axis: nan_v,
            y_axis: nan_v,
            z_axis: nan_v,
            w_axis: nan_v,
        };

        let affine_group_zero = mg_vqmf_from_mat3x4(zero_m3x4);
        assert!(mg_vqmf_is_finite(affine_group_zero));
        let affine_group_nan = mg_vqmf_from_mat3x4(nan_m3x4);
        assert!(!mg_vqmf_is_finite(affine_group_nan));
        let _ = mg_vqmf_inverse(affine_group_zero);
        let _ = mg_vqmf_inverse(affine_group_nan);
        let _ = mg_vqmf_mul(affine_group_zero, affine_group_nan);

        let nonunif_zero = mg_vqvf_from_mat3x4(zero_m3x4);
        let _ = mg_vqvf_inverse(nonunif_zero);
        let _ = mg_vqvf_slerp(nonunif_zero, nonunif_zero, 0.5);

        let similarity_zero = mg_vqsf_from_mat3x4(zero_m3x4);
        let _ = mg_vqsf_inverse(similarity_zero);
        let _ = mg_vqsf_slerp(similarity_zero, similarity_zero, 0.5);

        // Verify RTM row-vector multiply order: mg_quatf_mul(qx_90, qy_90) == qy_90 * qx_90 != qx_90 * qy_90
        let s45 = core::f32::consts::FRAC_1_SQRT_2;
        let qx = MgQuatf {
            x: s45,
            y: 0.0,
            z: 0.0,
            w: s45,
        };
        let qy = MgQuatf {
            x: 0.0,
            y: s45,
            z: 0.0,
            w: s45,
        };
        let prod = mg_quatf_mul(qx, qy);
        assert!(
            prod.z < -0.49,
            "RTM row-vector order must yield z = -0.5, got {}",
            prod.z
        );
    }
}
