//! Left-handed 3D camera transform, view, and DirectX `[0, 1]` depth projection utilities,
//! matching `rtm/camera_utilsf.h` and `rtm/camera_utilsd.h` 1:1 by delegating directly to
//! upstream [`glam::camera::lh`] and [`glam::dcamera::lh`].
//!
//! Frame of reference (`rtm` & DirectX LH convention):
//! - `+X` axis: right direction
//! - `+Y` axis: up direction
//! - `+Z` axis: forward / look direction
//! - Depth clip range: `[0.0, 1.0]` (`near_distance -> 0.0`, `far_distance -> 1.0`)

use glam::{Affine3A, DAffine3, DMat4, DVec3, Mat3A, Mat4, Vec3, Vec3A, Vec4};

#[inline(always)]
#[allow(clippy::inline_always)]
fn vec3a_normalize_fast(v: Vec3A) -> Vec3A {
    v * (1.0 / crate::scalar::sqrt_f32(v.length_squared()))
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn sincos_half_fov_rtm(half_fov: f32) -> (f32, f32) {
    if !half_fov.is_finite() || half_fov.abs() > core::f32::consts::FRAC_PI_2 {
        return libm::sincosf(half_fov);
    }
    let x = Vec4::new(
        half_fov,
        core::f32::consts::FRAC_PI_2 - half_fov.abs(),
        0.0,
        0.0,
    );
    let x2 = x * x;
    let mut p = crate::vqv::fma_vec4_vqv(
        x2,
        Vec4::splat(-2.382_854_5e-8),
        Vec4::splat(2.752_155_8e-6),
    );
    p = crate::vqv::fma_vec4_vqv(p, x2, Vec4::splat(-1.984_078_2e-4));
    p = crate::vqv::fma_vec4_vqv(p, x2, Vec4::splat(8.333_331e-3));
    p = crate::vqv::fma_vec4_vqv(p, x2, Vec4::splat(-1.666_666_6e-1));
    let res = crate::vqv::fma_vec4_vqv(p, x2 * x, x);
    (res.x, res.y)
}

/// Returns a left-handed `3x4` camera world transform (`Affine3A`) at `position` looking along
/// `direction` with reference `up` (`rtm::matrix_look_to`).
///
/// Transforms camera-local points into world space. `direction` and `up` need not be normalized.
#[inline]
#[must_use]
pub fn matrix_look_to(position: Vec3, direction: Vec3, up: Vec3) -> Affine3A {
    matrix_look_to_a(
        Vec3A::from(position),
        Vec3A::from(direction),
        Vec3A::from(up),
    )
}

/// SIMD-aligned `Vec3A` variant of [`matrix_look_to`].
#[inline]
#[must_use]
pub fn matrix_look_to_a(position: Vec3A, direction: Vec3A, up: Vec3A) -> Affine3A {
    let forward = vec3a_normalize_fast(direction);
    let right = vec3a_normalize_fast(up.cross(forward));
    let up_axis = forward.cross(right);
    Affine3A {
        matrix3: Mat3A::from_cols(right, up_axis, forward),
        translation: position,
    }
}

/// Returns a left-handed `3x4` camera world transform (`Affine3A`) at `position` looking toward
/// `target` with reference `up` (`rtm::matrix_look_at`).
#[inline]
#[must_use]
pub fn matrix_look_at(position: Vec3, target: Vec3, up: Vec3) -> Affine3A {
    matrix_look_to(position, target - position, up)
}

/// SIMD-aligned `Vec3A` variant of [`matrix_look_at`].
#[inline]
#[must_use]
pub fn matrix_look_at_a(position: Vec3A, target: Vec3A, up: Vec3A) -> Affine3A {
    matrix_look_to_a(position, target - position, up)
}

/// Returns a left-handed `3x4` camera view transform (`Affine3A`, inverse of [`matrix_look_to`]),
/// mapping world-space points into camera-local space (`rtm::view_look_to`) via
/// [`glam::camera::lh::view::look_to_affine3a`].
#[inline]
#[must_use]
pub fn view_look_to(position: Vec3, direction: Vec3, up: Vec3) -> Affine3A {
    view_look_to_a(
        Vec3A::from(position),
        Vec3A::from(direction),
        Vec3A::from(up),
    )
}

/// SIMD-aligned `Vec3A` variant of [`view_look_to`].
#[inline(always)]
#[allow(clippy::inline_always)]
#[must_use]
pub fn view_look_to_a(position: Vec3A, direction: Vec3A, up: Vec3A) -> Affine3A {
    let forward = vec3a_normalize_fast(direction);
    let right = vec3a_normalize_fast(up.cross(forward));
    let up_axis = forward.cross(right);
    let basis_inv = Mat3A::from_cols(right, up_axis, forward).transpose();
    Affine3A {
        matrix3: basis_inv,
        translation: -(basis_inv * position),
    }
}

/// Returns a left-handed `3x4` camera view transform (`Affine3A`, inverse of [`matrix_look_at`]),
/// mapping world-space points into camera-local space (`rtm::view_look_at`).
#[inline]
#[must_use]
pub fn view_look_at(position: Vec3, target: Vec3, up: Vec3) -> Affine3A {
    view_look_to(position, target - position, up)
}

/// SIMD-aligned `Vec3A` variant of [`view_look_at`].
#[inline]
#[must_use]
pub fn view_look_at_a(position: Vec3A, target: Vec3A, up: Vec3A) -> Affine3A {
    view_look_to_a(position, target - position, up)
}

/// Returns a left-handed `4x4` perspective projection matrix (`[0, 1]` depth) parameterized by
/// near-plane `view_width` and `view_height` (`rtm::proj_perspective`), delegating to
/// [`glam::camera::lh::proj::directx::frustum`].
#[inline]
#[must_use]
pub fn proj_perspective(
    view_width: f32,
    view_height: f32,
    near_distance: f32,
    far_distance: f32,
) -> Mat4 {
    let hw = view_width * 0.5;
    let hh = view_height * 0.5;
    glam::camera::lh::proj::directx::frustum(-hw, hw, -hh, hh, near_distance, far_distance)
}

/// Returns a left-handed `4x4` perspective projection matrix (`[0, 1]` depth) parameterized by
/// vertical field-of-view `fov_angle_y` (radians) and `aspect_ratio` (`width / height`,
/// `rtm::proj_perspective_fov`), delegating to [`glam::camera::lh::proj::directx::perspective`].
#[inline(always)]
#[allow(clippy::inline_always)]
#[must_use]
pub fn proj_perspective_fov(
    fov_angle_y: f32,
    aspect_ratio: f32,
    near_distance: f32,
    far_distance: f32,
) -> Mat4 {
    let (sin_fov, cos_fov) = sincos_half_fov_rtm(fov_angle_y * 0.5);
    let h = cos_fov / sin_fov;
    let w = h / aspect_ratio;
    let r = far_distance / (far_distance - near_distance);
    Mat4::from_cols(
        Vec4::new(w, 0.0, 0.0, 0.0),
        Vec4::new(0.0, h, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, 1.0),
        Vec4::new(0.0, 0.0, -r * near_distance, 0.0),
    )
}

/// Returns a left-handed `4x4` orthographic projection matrix (`[0, 1]` depth,
/// `rtm::proj_orthographic`), delegating to [`glam::camera::lh::proj::directx::orthographic`].
#[inline]
#[must_use]
pub fn proj_orthographic(
    view_width: f32,
    view_height: f32,
    near_distance: f32,
    far_distance: f32,
) -> Mat4 {
    let hw = view_width * 0.5;
    let hh = view_height * 0.5;
    glam::camera::lh::proj::directx::orthographic(-hw, hw, -hh, hh, near_distance, far_distance)
}

/// Double-precision left-handed `3x4` camera world transform (`DAffine3`, `rtm::matrix_look_to`),
/// delegating basis construction to [`glam::dcamera::lh::view::look_to_mat3`].
#[inline]
#[must_use]
pub fn matrix_look_to_d(position: DVec3, direction: DVec3, up: DVec3) -> DAffine3 {
    let matrix3 =
        glam::dcamera::lh::view::look_to_mat3(direction.normalize(), up.normalize()).transpose();
    DAffine3 {
        matrix3,
        translation: position,
    }
}

/// Double-precision left-handed `3x4` camera world transform looking toward `target` (`rtm::matrix_look_at`).
#[inline]
#[must_use]
pub fn matrix_look_at_d(position: DVec3, target: DVec3, up: DVec3) -> DAffine3 {
    matrix_look_to_d(position, target - position, up)
}

/// Double-precision left-handed `3x4` camera view transform (`DAffine3`, `rtm::view_look_to`),
/// delegating to [`glam::dcamera::lh::view::look_to_affine3`].
#[inline]
#[must_use]
pub fn view_look_to_d(position: DVec3, direction: DVec3, up: DVec3) -> DAffine3 {
    glam::dcamera::lh::view::look_to_affine3(position, direction.normalize(), up.normalize())
}

/// Double-precision left-handed `3x4` camera view transform looking toward `target` (`rtm::view_look_at`).
#[inline]
#[must_use]
pub fn view_look_at_d(position: DVec3, target: DVec3, up: DVec3) -> DAffine3 {
    view_look_to_d(position, target - position, up)
}

/// Double-precision left-handed `4x4` perspective projection matrix (`rtm::proj_perspective`),
/// delegating to [`glam::dcamera::lh::proj::directx::frustum`].
#[inline]
#[must_use]
pub fn proj_perspective_d(
    view_width: f64,
    view_height: f64,
    near_distance: f64,
    far_distance: f64,
) -> DMat4 {
    let hw = view_width * 0.5;
    let hh = view_height * 0.5;
    glam::dcamera::lh::proj::directx::frustum(-hw, hw, -hh, hh, near_distance, far_distance)
}

/// Double-precision left-handed `4x4` vertical-FoV perspective projection matrix (`rtm::proj_perspective_fov`),
/// delegating to [`glam::dcamera::lh::proj::directx::perspective`].
#[inline]
#[must_use]
pub fn proj_perspective_fov_d(
    fov_angle_y: f64,
    aspect_ratio: f64,
    near_distance: f64,
    far_distance: f64,
) -> DMat4 {
    glam::dcamera::lh::proj::directx::perspective(
        fov_angle_y,
        aspect_ratio,
        near_distance,
        far_distance,
    )
}

/// Double-precision left-handed `4x4` orthographic projection matrix (`rtm::proj_orthographic`),
/// delegating to [`glam::dcamera::lh::proj::directx::orthographic`].
#[inline]
#[must_use]
pub fn proj_orthographic_d(
    view_width: f64,
    view_height: f64,
    near_distance: f64,
    far_distance: f64,
) -> DMat4 {
    let hw = view_width * 0.5;
    let hh = view_height * 0.5;
    glam::dcamera::lh::proj::directx::orthographic(-hw, hw, -hh, hh, near_distance, far_distance)
}
