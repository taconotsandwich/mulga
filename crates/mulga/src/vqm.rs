//! 4-register 3D scale/shear affine group transforms (`Vqm` & `DVqm`) and explicit wire `Pod`
//! layouts (`VqmPod` & `DVqmPod`), matching `rtm/vqmf.h` and `rtm/vqmd.h` behavioral semantics with
//! `glam` column-vector algebra and `glamx::Svd3` polar decomposition.
//!
//! A `Vqm` transforms a point as `p' = t + R * (M * p)`, where `R` is the unit quaternion rotation
//! and `M` is a general `3x3` pre-rotation scale/shear/reflection matrix whose 3rd column (`z_axis`)
//! is packed into the `.w` lanes of the remaining three registers. When `M == I`, `translation_m22.w`
//! stores RTM's quiet-NaN identity flag (`0x7FC0_0001` / `0x7FF8_0000_2000_0000`) to skip matrix
//! arithmetic altogether. Keeping the packed registers private prevents accidental mutation or
//! zero-initialization from desynchronizing the quiet-NaN identity invariant; use [`VqmPod`] /
//! [`DVqmPod`] for `bytemuck::Pod` wire serialization and C FFI interop.

use approx::{AbsDiffEq, RelativeEq, UlpsEq};
use bytemuck::{Pod, Zeroable};
use core::ops::{Add, Mul, MulAssign};
use glam::{
    Affine3A, BVec4A, DAffine3, DMat3, DMat4, DQuat, DVec3, DVec4, Mat3, Mat3A, Mat4, Quat, Vec3,
    Vec3A, Vec3Swizzles, Vec4, Vec4Swizzles,
};
use glamx::{DPose3, DSvd3, Pose3, Pose3A, Svd3A};

use crate::quat_ext::{DQuatExt, QuatExt};
use crate::scalar::{
    ScalarExt, VQM_IDENTITY_SCALE_SHEAR_FLAG_F32, VQM_IDENTITY_SCALE_SHEAR_FLAG_F64,
};
use crate::vqs::{DVqs, Vqs};
use crate::vqv::{DVqv, Vqv};

macro_rules! impl_vqm_shared_traits {
    ($Name:ident, $PodName:ident, $Float:ty, $Quat:ty, $Vec3:ty, $Affine:ty, $Mat4:ty, $eps:expr) => {
        impl PartialEq for $Name {
            /// Compares rotation, translation, and unpacked `3x3` scale/shear matrix so the quiet-NaN
            /// identity fast-path flag preserves reflexivity (`IDENTITY == IDENTITY`) and compares equal
            /// to an unflagged identity matrix from `rtm_impl::vqm_set_no_flag` paths.
            #[inline]
            fn eq(&self, other: &Self) -> bool {
                self.rotation == other.rotation
                    && self.translation() == other.translation()
                    && self.scale_shear() == other.scale_shear()
            }
        }

        impl Default for $Name {
            #[inline]
            fn default() -> Self {
                Self::IDENTITY
            }
        }

        impl MulAssign<$Name> for $Name {
            #[inline]
            fn mul_assign(&mut self, rhs: Self) {
                *self = *self * rhs;
            }
        }

        impl Mul<$Vec3> for $Name {
            type Output = $Vec3;
            #[inline]
            fn mul(self, rhs: $Vec3) -> $Vec3 {
                self.transform_point3(rhs)
            }
        }

        impl From<$Quat> for $Name {
            #[inline]
            fn from(q: $Quat) -> Self {
                Self::from_rotation(q)
            }
        }

        impl From<$PodName> for $Name {
            #[inline]
            fn from(pod: $PodName) -> Self {
                Self::from_pod(pod)
            }
        }

        impl From<$Name> for $PodName {
            #[inline]
            fn from(v: $Name) -> Self {
                v.to_pod()
            }
        }

        impl From<$Affine> for $Name {
            #[inline]
            fn from(a: $Affine) -> Self {
                Self::from_affine(a)
            }
        }

        impl From<$Name> for $Affine {
            #[inline]
            fn from(v: $Name) -> Self {
                v.to_affine()
            }
        }

        impl From<$Name> for $Mat4 {
            #[inline]
            fn from(v: $Name) -> Self {
                v.to_mat4()
            }
        }

        impl AbsDiffEq for $Name {
            type Epsilon = $Float;
            fn default_epsilon() -> $Float {
                $eps
            }
            fn abs_diff_eq(&self, other: &Self, epsilon: $Float) -> bool {
                self.rotation.are_same_orientation(other.rotation, epsilon)
                    && self.translation().abs_diff_eq(other.translation(), epsilon)
                    && self.scale_shear().abs_diff_eq(other.scale_shear(), epsilon)
            }
        }

        impl RelativeEq for $Name {
            fn default_max_relative() -> $Float {
                $eps
            }
            fn relative_eq(&self, other: &Self, epsilon: $Float, max_relative: $Float) -> bool {
                let tol = epsilon.max(max_relative);
                self.rotation.are_same_orientation(other.rotation, tol)
                    && self
                        .translation()
                        .relative_eq(&other.translation(), epsilon, max_relative)
                    && self
                        .scale_shear()
                        .relative_eq(&other.scale_shear(), epsilon, max_relative)
            }
        }

        impl UlpsEq for $Name {
            fn default_max_ulps() -> u32 {
                4
            }
            fn ulps_eq(&self, other: &Self, epsilon: $Float, max_ulps: u32) -> bool {
                let r0 = self.rotation.ensure_positive_w();
                let r1 = other.rotation.ensure_positive_w();
                (r0.ulps_eq(&r1, epsilon, max_ulps)
                    || self.rotation.are_same_orientation(other.rotation, epsilon))
                    && self
                        .translation()
                        .ulps_eq(&other.translation(), epsilon, max_ulps)
                    && self
                        .scale_shear()
                        .ulps_eq(&other.scale_shear(), epsilon, max_ulps)
            }
        }
    };
}

/// Zero-copy `bytemuck::Pod` 4-register wire representation of a [`Vqm`] (`64` bytes, zero padding).
#[must_use]
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VqmPod {
    /// Unit quaternion rotation `R`.
    pub rotation: Quat,
    /// Translation `[tx, ty, tz]` in `.xyz`, and `M.z_axis.z` (`m22`) or quiet-NaN identity flag in `.w`.
    pub translation_m22: Vec4,
    /// Column 0 (`M.x_axis`) in `.xyz`, and `M.z_axis.x` (`m02`) in `.w`.
    pub x_col_m02: Vec4,
    /// Column 1 (`M.y_axis`) in `.xyz`, and `M.z_axis.y` (`m12`) in `.w`.
    pub y_col_m12: Vec4,
}

/// A 4-register (`64`-byte) single-precision 3D affine group transform supporting non-uniform scale,
/// shear, and reflection with exact associative composition and inversion.
///
/// Internal packed registers are encapsulated so direct field mutation or `Zeroable::zeroed()`
/// cannot desynchronize the quiet-NaN identity fast-path flag (`0x7FC0_0001`). Convert via
/// [`Vqm::to_pod`] / [`Vqm::from_pod`] when raw `bytemuck::Pod` register access is needed.
#[must_use]
#[repr(C)]
#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Vqm {
    rotation: Quat,
    translation_m22: Vec4,
    x_col_m02: Vec4,
    y_col_m12: Vec4,
}

impl Vqm {
    /// Identity `Vqm` (`rotation = Quat::IDENTITY`, `translation = 0`, `M = I` with quiet-NaN fast-path flag).
    pub const IDENTITY: Self = Self {
        rotation: Quat::IDENTITY,
        translation_m22: Vec4::new(
            0.0,
            0.0,
            0.0,
            f32::from_bits(VQM_IDENTITY_SCALE_SHEAR_FLAG_F32),
        ),
        x_col_m02: Vec4::X,
        y_col_m12: Vec4::Y,
    };

    #[inline]
    fn pack_identity_m(translation: Vec3, rotation: Quat) -> Self {
        Self {
            rotation,
            translation_m22: translation.extend(f32::from_bits(VQM_IDENTITY_SCALE_SHEAR_FLAG_F32)),
            x_col_m02: Vec4::X,
            y_col_m12: Vec4::Y,
        }
    }

    #[inline]
    fn pack_identity_m_a(translation: Vec3A, rotation: Quat) -> Self {
        let xyz_mask = BVec4A::new(true, true, true, false);
        Self {
            rotation,
            translation_m22: Vec4::select(
                xyz_mask,
                translation.xyzx(),
                Vec4::splat(f32::from_bits(VQM_IDENTITY_SCALE_SHEAR_FLAG_F32)),
            ),
            x_col_m02: Vec4::X,
            y_col_m12: Vec4::Y,
        }
    }

    #[inline]
    fn pack_raw_m(translation: Vec3, rotation: Quat, scale_shear: Mat3A) -> Self {
        let xyz_mask = BVec4A::new(true, true, true, false);
        let z = scale_shear.z_axis;
        Self {
            rotation,
            translation_m22: translation.extend(z.z),
            x_col_m02: Vec4::select(xyz_mask, scale_shear.x_axis.xyzx(), z.xxxx()),
            y_col_m12: Vec4::select(xyz_mask, scale_shear.y_axis.xyzx(), z.yyyy()),
        }
    }

    #[inline]
    fn pack_raw_m_a(translation: Vec3A, rotation: Quat, scale_shear: Mat3A) -> Self {
        let xyz_mask = BVec4A::new(true, true, true, false);
        let z = scale_shear.z_axis;
        Self {
            rotation,
            translation_m22: Vec4::select(xyz_mask, translation.xyzx(), z.zzzz()),
            x_col_m02: Vec4::select(xyz_mask, scale_shear.x_axis.xyzx(), z.xxxx()),
            y_col_m12: Vec4::select(xyz_mask, scale_shear.y_axis.xyzx(), z.yyyy()),
        }
    }

    #[inline]
    fn from_parts_a(translation: Vec3A, rotation: Quat, scale_shear: Mat3A) -> Self {
        if scale_shear == Mat3A::IDENTITY {
            Self::pack_identity_m_a(translation, rotation)
        } else {
            Self::pack_raw_m_a(translation, rotation, scale_shear)
        }
    }

    /// Converts to a zero-padding [`VqmPod`] wire struct (`64` bytes).
    #[inline]
    pub const fn to_pod(self) -> VqmPod {
        VqmPod {
            rotation: self.rotation,
            translation_m22: self.translation_m22,
            x_col_m02: self.x_col_m02,
            y_col_m12: self.y_col_m12,
        }
    }

    /// Reconstructs a `Vqm` from a [`VqmPod`] wire struct, preserving raw RTM registers verbatim.
    #[inline]
    pub const fn from_pod(pod: VqmPod) -> Self {
        Self {
            rotation: pod.rotation,
            translation_m22: pod.translation_m22,
            x_col_m02: pod.x_col_m02,
            y_col_m12: pod.y_col_m12,
        }
    }

    /// Creates a `Vqm` from translation, rotation, and a `3x3` pre-rotation scale/shear matrix `M`
    /// (automatically tagging the quiet-NaN fast path when `scale_shear == Mat3A::IDENTITY`).
    #[inline]
    pub fn from_parts(translation: Vec3, rotation: Quat, scale_shear: Mat3A) -> Self {
        if scale_shear == Mat3A::IDENTITY {
            Self::pack_identity_m(translation, rotation)
        } else {
            Self::pack_raw_m(translation, rotation, scale_shear)
        }
    }

    /// Creates a `Vqm` from non-uniform 3D scale, rotation, and translation.
    #[inline]
    pub fn from_scale_rotation_translation(scale: Vec3, rotation: Quat, translation: Vec3) -> Self {
        if scale == Vec3::ONE {
            Self::pack_identity_m(translation, rotation)
        } else {
            Self::pack_raw_m(translation, rotation, Mat3A::from_diagonal(scale))
        }
    }

    /// Creates a pure rotation `Vqm` (identity scale/shear flag set).
    #[inline]
    pub fn from_rotation(rotation: Quat) -> Self {
        Self::pack_identity_m(Vec3::ZERO, rotation)
    }

    /// Creates a pure translation `Vqm` (identity scale/shear flag set).
    #[inline]
    pub fn from_translation(translation: Vec3) -> Self {
        Self::pack_identity_m(translation, Quat::IDENTITY)
    }

    /// Returns the unit quaternion rotation `R`.
    #[inline]
    #[must_use]
    pub const fn rotation(self) -> Quat {
        self.rotation
    }

    /// Decomposes any `3x4` `Affine3A` into a `Vqm` (`A = R * M`) using RTM's pivoted Gram-Schmidt
    /// orthogonalization (`rtm::vqm_from_matrix`), matching C++ `rtm` rotation and scale/shear registers 1:1.
    #[inline]
    pub fn from_affine(affine: Affine3A) -> Self {
        let a = affine.matrix3;
        let t = affine.translation;
        if a == Mat3A::IDENTITY {
            return Self::pack_identity_m_a(t, Quat::IDENTITY);
        }
        if !a.is_finite() {
            return Self::from_parts_a(t, Quat::IDENTITY, a);
        }
        let zero_thresh = 1.0e-8_f32;
        let max_abs = a
            .x_axis
            .abs()
            .max(a.y_axis.abs())
            .max(a.z_axis.abs())
            .max_element();
        let axes = if max_abs > 1.0e15_f32 {
            let inv_scale = 1.0 / max_abs;
            [
                a.x_axis * inv_scale,
                a.y_axis * inv_scale,
                a.z_axis * inv_scale,
            ]
        } else {
            [a.x_axis, a.y_axis, a.z_axis]
        };
        let lengths = [axes[0].length(), axes[1].length(), axes[2].length()];

        let mut first_idx = 0usize;
        if lengths[1] > lengths[first_idx] {
            first_idx = 1;
        }
        if lengths[2] > lengths[first_idx] {
            first_idx = 2;
        }
        let first_len = lengths[first_idx];
        if first_len < zero_thresh {
            return Self::from_parts_a(t, Quat::IDENTITY, a);
        }
        let first_axis = axes[first_idx] / first_len;
        let next_idx = (first_idx + 1) % 3;
        let last_idx = (first_idx + 2) % 3;

        let next_normal = first_axis.cross(axes[next_idx]);
        let last_normal = first_axis.cross(axes[last_idx]);
        let next_orth_len = next_normal.length();
        let last_orth_len = last_normal.length();

        let (mut second_idx, mut third_idx, mut normal) = if next_orth_len >= last_orth_len {
            (next_idx, last_idx, next_normal)
        } else {
            (last_idx, next_idx, last_normal)
        };

        if next_orth_len.max(last_orth_len) < zero_thresh {
            let orth = if first_axis.y.abs() >= 1.0 - zero_thresh {
                Vec3A::Z
            } else {
                Vec3A::Y
            };
            second_idx = next_idx;
            third_idx = last_idx;
            normal = first_axis.cross(orth);
        }

        let second_axis = normal.cross(first_axis).normalize();
        let third_axis = first_axis.cross(second_axis);

        let mut rot_axes = [Vec3A::ZERO; 3];
        rot_axes[first_idx] = first_axis;
        rot_axes[second_idx] = second_axis;
        rot_axes[third_idx] = if second_idx == next_idx {
            third_axis
        } else {
            -third_axis
        };

        let rot_mat = Mat3A::from_cols(rot_axes[0], rot_axes[1], rot_axes[2]);
        let scale_shear = rot_mat.transpose() * a;
        let rotation = Quat::from_mat3a_rtm(rot_mat);
        Self::from_parts_a(t, rotation, scale_shear)
    }

    /// Decomposes any `3x4` `Affine3A` into a `Vqm` (`A = R * M`) via symmetric polar decomposition
    /// using [`glamx::Svd3A`] (`M` is symmetric positive-semidefinite when `det(A) >= 0`).
    #[inline]
    pub fn from_affine_polar(affine: Affine3A) -> Self {
        let a = affine.matrix3;
        let t = Vec3::from(affine.translation);
        if a == Mat3A::IDENTITY {
            return Self::pack_identity_m(t, Quat::IDENTITY);
        }
        if !a.is_finite() {
            return Self::from_parts(t, Quat::IDENTITY, a);
        }
        let max_abs = a
            .x_axis
            .abs()
            .max(a.y_axis.abs())
            .max(a.z_axis.abs())
            .max_element();
        if max_abs == 0.0 {
            return Self::from_parts(t, Quat::IDENTITY, a);
        }
        let a_norm = a * (1.0 / max_abs);
        let svd = Svd3A::from_matrix(a_norm);
        let mut u = svd.u;
        let mut rot_mat = u * svd.vt;
        if rot_mat.determinant() < 0.0 {
            u.z_axis = -u.z_axis;
            rot_mat = u * svd.vt;
        }
        if !rot_mat.is_finite() {
            return Self::from_affine(affine);
        }
        let orth_err = (rot_mat.transpose() * rot_mat) - Mat3A::IDENTITY;
        let err_max = orth_err
            .x_axis
            .abs()
            .max(orth_err.y_axis.abs())
            .max(orth_err.z_axis.abs())
            .max_element();
        if !err_max.is_finite() || err_max > 1.0e-3 {
            return Self::from_affine(affine);
        }
        let rotation = Quat::from_mat3a_rtm(rot_mat);
        let scale_shear = Mat3A::from_quat(rotation.conjugate()) * a;
        Self::from_parts(t, rotation, scale_shear)
    }

    /// Decomposes a `3x3` `Mat3A` into a `Vqm` (`translation = 0`, `rtm::vqm_from_matrix(matrix3x3f)`).
    #[inline]
    pub fn from_mat3a(mat: Mat3A) -> Self {
        Self::from_affine(Affine3A {
            matrix3: mat,
            translation: Vec3A::ZERO,
        })
    }

    /// Returns the diagonal `[m00, m11, m22]` of the scale/shear matrix (`rtm::vqm_get_scale`).
    #[inline]
    #[must_use]
    pub fn scale(self) -> Vec3 {
        let m22 = if self.has_identity_scale_shear() {
            1.0
        } else {
            self.translation_m22.w
        };
        Vec3::new(self.x_col_m02.x, self.y_col_m12.y, m22)
    }

    /// Replaces the diagonal `[m00, m11, m22]` while keeping off-diagonal shear, setting the identity flag if `M == I` (`rtm::vqm_set_scale`).
    #[inline]
    pub fn with_scale(self, scale: Vec3) -> Self {
        let mut m = self.scale_shear();
        m.x_axis.x = scale.x;
        m.y_axis.y = scale.y;
        m.z_axis.z = scale.z;
        Self::from_parts(self.translation(), self.rotation, m)
    }

    /// Returns a copy with updated rotation, preserving the scale/shear identity flag (`rtm::vqm_set_rotation`).
    #[inline]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    /// Returns a copy with updated translation, preserving `.w` (`m22` or identity flag, `rtm::vqm_set_translation`).
    #[inline]
    pub fn with_translation(mut self, translation: Vec3) -> Self {
        self.translation_m22 = translation.extend(self.translation_m22.w);
        self
    }

    /// Returns a copy with updated `3x3` scale/shear matrix (`rtm::vqm_set_scale_shear`).
    #[inline]
    pub fn with_scale_shear(self, scale_shear: Mat3A) -> Self {
        Self::from_parts(self.translation(), self.rotation, scale_shear)
    }

    /// Re-normalizes the rotation quaternion while preserving the quiet-NaN flag (`rtm::vqm_normalize`).
    #[inline]
    pub fn normalize(mut self) -> Self {
        self.rotation = self.rotation.normalize();
        self
    }

    /// Exact group inverse using a diagonal `fallback_scale` when `|det(M)| <= det_threshold` (`rtm::vqm_inverse`).
    #[inline]
    pub fn inverse_with_fallback_scale(self, fallback_scale: Vec3, det_threshold: f32) -> Self {
        let inv_fb = Mat3A::from_diagonal(fallback_scale.recip());
        self.inverse_or(inv_fb, det_threshold)
    }

    /// Returns `true` if `translation_m22.w` holds the quiet-NaN identity scale/shear fast-path flag
    /// (`0x7FC0_0001`), keeping hardware arithmetic NaNs (`0x7FC0_0000` / `0xFFC0_0000`) distinct for [`Vqm::is_finite`].
    #[inline]
    #[must_use]
    pub fn has_identity_scale_shear(self) -> bool {
        self.translation_m22.w.to_bits() == VQM_IDENTITY_SCALE_SHEAR_FLAG_F32
    }

    /// Returns the translation component as `Vec3`.
    #[inline]
    #[must_use]
    pub fn translation(self) -> Vec3 {
        self.translation_m22.truncate()
    }

    /// Returns the translation component as SIMD-aligned `Vec3A`.
    #[inline]
    #[must_use]
    pub fn translation_a(self) -> Vec3A {
        Vec3A::from_vec4(self.translation_m22)
    }

    /// Unpacks the `3x3` pre-rotation scale/shear matrix `M` as `Mat3A`.
    #[inline]
    #[must_use]
    pub fn scale_shear(self) -> Mat3A {
        if self.has_identity_scale_shear() {
            return Mat3A::IDENTITY;
        }
        Mat3A::from_cols(
            Vec3A::from_vec4(self.x_col_m02),
            Vec3A::from_vec4(self.y_col_m12),
            Vec3A::new(self.x_col_m02.w, self.y_col_m12.w, self.translation_m22.w),
        )
    }

    /// Unpacks the `3x3` pre-rotation scale/shear matrix `M` as `Mat3`.
    #[inline]
    #[must_use]
    pub fn scale_shear_mat3(self) -> Mat3 {
        Mat3::from(self.scale_shear())
    }

    /// Transforms a 3D point (`t + R * (M * point)`).
    #[inline]
    #[must_use]
    pub fn transform_point3(self, point: Vec3) -> Vec3 {
        Vec3::from(self.transform_point3a(Vec3A::from(point)))
    }

    /// Transforms a SIMD-aligned 3D point (`t + R * (M * point)`).
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub fn transform_point3a(self, point: Vec3A) -> Vec3A {
        if self.has_identity_scale_shear() {
            return crate::vqv::quat_rotate_add_fast(self.rotation, point, self.translation_a());
        }
        let z_col = Vec3A::new(self.x_col_m02.w, self.y_col_m12.w, self.translation_m22.w);
        let m_pt = crate::vqv::fma_vec3a_vqv(
            Vec3A::from_vec4(self.x_col_m02),
            point.xxx(),
            crate::vqv::fma_vec3a_vqv(
                Vec3A::from_vec4(self.y_col_m12),
                point.yyy(),
                z_col * point.zzz(),
            ),
        );
        crate::vqv::quat_rotate_add_fast(self.rotation, m_pt, self.translation_a())
    }

    /// Transforms a 3D direction vector (`R * (M * vector)`, ignoring translation).
    #[inline]
    #[must_use]
    pub fn transform_vector3(self, vector: Vec3) -> Vec3 {
        Vec3::from(self.transform_vector3a(Vec3A::from(vector)))
    }

    /// Transforms a SIMD-aligned 3D direction vector (`R * (M * vector)`).
    #[inline]
    #[must_use]
    pub fn transform_vector3a(self, vector: Vec3A) -> Vec3A {
        if self.has_identity_scale_shear() {
            return self.rotation * vector;
        }
        self.rotation * (self.scale_shear() * vector)
    }

    /// Exact group inverse (`T^-1(y) = -M^-1 R^T t + R^T (R M^-1 R^T) y`, matching `rtm::vqm_inverse(input)`).
    ///
    /// Preserves the quiet-NaN identity flag when `self.has_identity_scale_shear()`, and falls back
    /// to `Mat3A::IDENTITY` only on an exact `0.0` determinant; use [`Vqm::inverse_with_fallback_scale`]
    /// (with `det_threshold = f32::MIN_POSITIVE`, matching RTM's fallback overload default) when
    /// guarding near-singular scale/shear matrices.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn inverse(self) -> Self {
        self.inverse_or(Mat3A::IDENTITY, 0.0)
    }

    /// Exact group inverse with explicit singular `M^-1` fallback and determinant threshold.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn inverse_or(self, fallback_inv_scale_shear: Mat3A, det_threshold: f32) -> Self {
        let inv_rot = self.rotation.conjugate();
        let t = self.translation_a();

        if self.has_identity_scale_shear() {
            let inv_t = crate::vqv::quat_rotate_fast(inv_rot, -t);
            return Self::pack_identity_m_a(inv_t, inv_rot);
        }

        let x_col = Vec3A::from_vec4(self.x_col_m02);
        let y_col = Vec3A::from_vec4(self.y_col_m12);
        let z_col = Vec3A::new(self.x_col_m02.w, self.y_col_m12.w, self.translation_m22.w);
        let tmp0 = y_col.cross(z_col);
        let tmp1 = z_col.cross(x_col);
        let tmp2 = x_col.cross(y_col);
        let det = z_col.dot(tmp2);
        let r_mat = crate::vqv::mat3a_from_quat_fast(self.rotation);
        let r_t = r_mat.transpose();
        let inv_m = if det.abs() <= det_threshold {
            fallback_inv_scale_shear
        } else {
            let inv_det = Vec3A::splat(det.recip());
            Mat3A::from_cols(tmp0 * inv_det, tmp1 * inv_det, tmp2 * inv_det).transpose()
        };

        let inv_t = -(inv_m * (r_t * t));
        let inv_rotated_m = (r_mat * inv_m) * r_t;
        Self::pack_raw_m_a(inv_t, inv_rot, inv_rotated_m)
    }

    /// Transforms a 3D point by the exact inverse of `self`.
    #[inline]
    #[must_use]
    pub fn inverse_transform_point3(self, point: Vec3) -> Vec3 {
        self.inverse().transform_point3(point)
    }

    /// Per-component linear interpolation (`nlerp` rotation + linear translation and scale/shear,
    /// preserving the quiet-NaN identity flag when both endpoints have identity scale/shear, matching `rtm::vqm_lerp`).
    #[inline]
    pub fn lerp(self, end: Self, alpha: f32) -> Self {
        let rotation = self.rotation.nlerp_shortest(end.rotation, alpha);
        let t = self.translation().lerp(end.translation(), alpha);
        if self.has_identity_scale_shear() && end.has_identity_scale_shear() {
            return Self::pack_identity_m(t, rotation);
        }
        let m0 = self.scale_shear();
        let m1 = end.scale_shear();
        let m = Mat3A::from_cols(
            m0.x_axis.lerp(m1.x_axis, alpha),
            m0.y_axis.lerp(m1.y_axis, alpha),
            m0.z_axis.lerp(m1.z_axis, alpha),
        );
        Self::pack_raw_m(t, rotation, m)
    }

    /// Spherical interpolation matching `rtm::vqm_slerp`: `slerp` rotation, linear translation,
    /// `eerp` diagonal scale (with per-lane zero-crossing fallback), and linear normalized shear.
    #[inline]
    #[allow(clippy::float_cmp)]
    pub fn slerp(self, end: Self, alpha: f32) -> Self {
        let rotation = self.rotation.slerp_rtm(end.rotation, alpha);
        let t = self.translation().lerp(end.translation(), alpha);
        if self.has_identity_scale_shear() && end.has_identity_scale_shear() {
            return Self::pack_identity_m(t, rotation);
        }
        let m0 = self.scale_shear();
        let m1 = end.scale_shear();
        let s0 = Vec3A::new(m0.x_axis.x, m0.y_axis.y, m0.z_axis.z);
        let s1 = Vec3A::new(m1.x_axis.x, m1.y_axis.y, m1.z_axis.z);
        let mut safe_s0 = Vec3A::ONE;
        let mut safe_s1 = Vec3A::ONE;
        let mut scale = Vec3A::ONE;
        for lane in 0..3 {
            let a0 = s0[lane];
            let a1 = s1[lane];
            if (a0 > 0.0 && a1 > 0.0) || (a0 < 0.0 && a1 < 0.0) {
                safe_s0[lane] = a0;
                safe_s1[lane] = a1;
                scale[lane] = if alpha.is_finite() && a0 == a1 {
                    a0
                } else {
                    a0.eerp(a1, alpha)
                };
            }
        }
        let x_axis = (m0.x_axis / safe_s0).lerp(m1.x_axis / safe_s1, alpha) * scale;
        let y_axis = (m0.y_axis / safe_s0).lerp(m1.y_axis / safe_s1, alpha) * scale;
        let z_axis = (m0.z_axis / safe_s0).lerp(m1.z_axis / safe_s1, alpha) * scale;
        Self::pack_raw_m(t, rotation, Mat3A::from_cols(x_axis, y_axis, z_axis))
    }

    /// Returns `true` if rotation, translation, and unpacked scale/shear are all finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.rotation.is_finite()
            && self.translation().is_finite()
            && self.scale_shear().is_finite()
    }

    /// Converts to a `3x4` `glam::Affine3A` (`matrix3 = R * M`, `translation = t`).
    #[inline]
    #[must_use]
    pub fn to_affine(self) -> Affine3A {
        let r = Mat3A::from_quat(self.rotation);
        let matrix3 = if self.has_identity_scale_shear() {
            r
        } else {
            r * self.scale_shear()
        };
        Affine3A {
            matrix3,
            translation: self.translation_a(),
        }
    }

    /// Converts to a `4x4` `glam::Mat4`.
    #[inline]
    #[must_use]
    pub fn to_mat4(self) -> Mat4 {
        Mat4::from(self.to_affine())
    }

    /// Casts to double-precision [`DVqm`] (preserving the quiet-NaN identity flag when set).
    #[inline]
    pub fn as_dvqm(self) -> DVqm {
        if self.has_identity_scale_shear() {
            DVqm {
                rotation: self.rotation.as_dquat(),
                translation_m22: self
                    .translation()
                    .as_dvec3()
                    .extend(f64::from_bits(VQM_IDENTITY_SCALE_SHEAR_FLAG_F64)),
                x_col_m02: self.x_col_m02.as_dvec4(),
                y_col_m12: self.y_col_m12.as_dvec4(),
            }
        } else {
            DVqm {
                rotation: self.rotation.as_dquat(),
                translation_m22: self.translation_m22.as_dvec4(),
                x_col_m02: self.x_col_m02.as_dvec4(),
                y_col_m12: self.y_col_m12.as_dvec4(),
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn vqm_mul_general(lhs: Vqm, rhs: Vqm, rotation: Quat) -> Vqm {
    let xyz_mask = BVec4A::new(true, true, true, false);
    let z2 = lhs
        .x_col_m02
        .wwww()
        .with_y(lhs.y_col_m12.w)
        .with_z(lhs.translation_m22.w);
    let m2 = Mat3A::from_cols(
        Vec3A::from_vec4(lhs.x_col_m02),
        Vec3A::from_vec4(lhs.y_col_m12),
        Vec3A::from_vec4(z2),
    );
    let t = crate::vqv::quat_rotate_add_fast(
        lhs.rotation,
        m2 * rhs.translation_a(),
        lhs.translation_a(),
    );
    let r1 = crate::vqv::mat3a_from_quat_fast(rhs.rotation);
    let rotated_m2 = (r1.transpose() * m2) * r1;
    let m3 = if rhs.has_identity_scale_shear() {
        rotated_m2
    } else {
        let z1 = rhs
            .x_col_m02
            .wwww()
            .with_y(rhs.y_col_m12.w)
            .with_z(rhs.translation_m22.w);
        let m1 = Mat3A::from_cols(
            Vec3A::from_vec4(rhs.x_col_m02),
            Vec3A::from_vec4(rhs.y_col_m12),
            Vec3A::from_vec4(z1),
        );
        rotated_m2 * m1
    };
    let z3 = m3.z_axis;
    Vqm {
        rotation,
        translation_m22: Vec4::select(xyz_mask, t.xyzx(), z3.zzzz()),
        x_col_m02: Vec4::select(xyz_mask, m3.x_axis.xyzx(), z3.xxxx()),
        y_col_m12: Vec4::select(xyz_mask, m3.y_axis.xyzx(), z3.yyyy()),
    }
}

impl Mul<Vqm> for Vqm {
    type Output = Self;

    /// Exact associative group composition (`self * rhs` = `parent * local`):
    /// `t3 = t2 + R2 * (M2 * t1)`, `R3 = R2 * R1`, `M3 = (R1^T * M2 * R1) * M1`.
    ///
    /// Keeps the identity scale/shear fast path compact and in-register, delegating general `3x3`
    /// scale/shear conjugation to `vqm_mul_general` with `Vec4::select` (`vblendps`) lane packing
    /// and avoiding 64-byte `SysV` `sret` stack spills.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn mul(self, rhs: Self) -> Self {
        let rotation = crate::vqv::quat_mul_fast(self.rotation, rhs.rotation);
        if self.has_identity_scale_shear() {
            let xyz_mask = BVec4A::new(true, true, true, false);
            let t = crate::vqv::quat_rotate_add_fast(
                self.rotation,
                rhs.translation_a(),
                self.translation_a(),
            );
            return Self {
                rotation,
                translation_m22: Vec4::select(xyz_mask, t.xyzx(), rhs.translation_m22),
                x_col_m02: rhs.x_col_m02,
                y_col_m12: rhs.y_col_m12,
            };
        }
        vqm_mul_general(self, rhs, rotation)
    }
}

impl Mul<Vec3A> for Vqm {
    type Output = Vec3A;
    #[inline]
    fn mul(self, rhs: Vec3A) -> Vec3A {
        self.transform_point3a(rhs)
    }
}

impl From<Pose3A> for Vqm {
    #[inline]
    fn from(p: Pose3A) -> Self {
        Self::pack_identity_m(Vec3::from(p.translation), p.rotation)
    }
}

impl From<Pose3> for Vqm {
    #[inline]
    fn from(p: Pose3) -> Self {
        Self::pack_identity_m(p.translation, p.rotation)
    }
}

impl From<Vqs> for Vqm {
    #[inline]
    fn from(v: Vqs) -> Self {
        Self::from_scale_rotation_translation(Vec3::splat(v.scale()), v.rotation, v.translation())
    }
}

impl From<Vqv> for Vqm {
    #[inline]
    fn from(v: Vqv) -> Self {
        Self::from_scale_rotation_translation(
            Vec3::from(v.scale),
            v.rotation,
            Vec3::from(v.translation),
        )
    }
}

impl_vqm_shared_traits!(Vqm, VqmPod, f32, Quat, Vec3, Affine3A, Mat4, 1.0e-5);

/// Zero-copy `bytemuck::Pod` 4-register wire representation of a [`DVqm`] (`128` bytes, zero padding).
#[must_use]
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DVqmPod {
    /// Unit quaternion rotation `R` (`f64`).
    pub rotation: DQuat,
    /// Translation `[tx, ty, tz]` in `.xyz`, and `M.z_axis.z` or quiet-NaN identity flag in `.w`.
    pub translation_m22: DVec4,
    /// Column 0 (`M.x_axis`) in `.xyz`, and `M.z_axis.x` in `.w`.
    pub x_col_m02: DVec4,
    /// Column 1 (`M.y_axis`) in `.xyz`, and `M.z_axis.y` in `.w`.
    pub y_col_m12: DVec4,
}

/// A 4-register (`128`-byte) double-precision 3D affine group transform.
///
/// Internal packed registers are encapsulated to protect the quiet-NaN identity fast-path invariant
/// (`0x7FF8_0000_2000_0000`); convert via [`DVqm::to_pod`] / [`DVqm::from_pod`] for `bytemuck::Pod` wire access.
#[must_use]
#[repr(C)]
#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DVqm {
    rotation: DQuat,
    translation_m22: DVec4,
    x_col_m02: DVec4,
    y_col_m12: DVec4,
}

impl DVqm {
    /// Identity `DVqm` (`f64`, with quiet-NaN identity fast-path flag).
    pub const IDENTITY: Self = Self {
        rotation: DQuat::IDENTITY,
        translation_m22: DVec4::new(
            0.0,
            0.0,
            0.0,
            f64::from_bits(VQM_IDENTITY_SCALE_SHEAR_FLAG_F64),
        ),
        x_col_m02: DVec4::X,
        y_col_m12: DVec4::Y,
    };

    #[inline]
    pub(crate) fn pack_identity_m(translation: DVec3, rotation: DQuat) -> Self {
        Self {
            rotation,
            translation_m22: translation.extend(f64::from_bits(VQM_IDENTITY_SCALE_SHEAR_FLAG_F64)),
            x_col_m02: DVec4::X,
            y_col_m12: DVec4::Y,
        }
    }

    #[inline]
    fn pack_raw_m(translation: DVec3, rotation: DQuat, scale_shear: DMat3) -> Self {
        let z = scale_shear.z_axis;
        Self {
            rotation,
            translation_m22: translation.extend(z.z),
            x_col_m02: scale_shear.x_axis.extend(z.x),
            y_col_m12: scale_shear.y_axis.extend(z.y),
        }
    }

    /// Converts to a zero-padding [`DVqmPod`] wire struct (`128` bytes).
    #[inline]
    pub const fn to_pod(self) -> DVqmPod {
        DVqmPod {
            rotation: self.rotation,
            translation_m22: self.translation_m22,
            x_col_m02: self.x_col_m02,
            y_col_m12: self.y_col_m12,
        }
    }

    /// Reconstructs a `DVqm` from a [`DVqmPod`] wire struct.
    #[inline]
    pub const fn from_pod(pod: DVqmPod) -> Self {
        Self {
            rotation: pod.rotation,
            translation_m22: pod.translation_m22,
            x_col_m02: pod.x_col_m02,
            y_col_m12: pod.y_col_m12,
        }
    }

    /// Creates a `DVqm` from translation, rotation, and a `3x3` pre-rotation scale/shear matrix `M`.
    #[inline]
    pub fn from_parts(translation: DVec3, rotation: DQuat, scale_shear: DMat3) -> Self {
        if scale_shear == DMat3::IDENTITY {
            Self::pack_identity_m(translation, rotation)
        } else {
            Self::pack_raw_m(translation, rotation, scale_shear)
        }
    }

    /// Creates a `DVqm` from non-uniform 3D scale, rotation, and translation.
    #[inline]
    pub fn from_scale_rotation_translation(
        scale: DVec3,
        rotation: DQuat,
        translation: DVec3,
    ) -> Self {
        if scale == DVec3::ONE {
            Self::pack_identity_m(translation, rotation)
        } else {
            Self::pack_raw_m(translation, rotation, DMat3::from_diagonal(scale))
        }
    }

    /// Creates a pure rotation `DVqm`.
    #[inline]
    pub fn from_rotation(rotation: DQuat) -> Self {
        Self::pack_identity_m(DVec3::ZERO, rotation)
    }

    /// Creates a pure translation `DVqm`.
    #[inline]
    pub fn from_translation(translation: DVec3) -> Self {
        Self::pack_identity_m(translation, DQuat::IDENTITY)
    }

    /// Returns the unit quaternion rotation `R` (`DQuat`).
    #[inline]
    #[must_use]
    pub const fn rotation(self) -> DQuat {
        self.rotation
    }

    /// Decomposes any `3x4` `DAffine3` into a `DVqm` (`A = R * M`) using RTM's pivoted Gram-Schmidt
    /// orthogonalization (`rtm::vqm_from_matrix`).
    #[inline]
    pub fn from_affine(affine: DAffine3) -> Self {
        let a = affine.matrix3;
        let t = affine.translation;
        if a == DMat3::IDENTITY {
            return Self::pack_identity_m(t, DQuat::IDENTITY);
        }
        if !a.is_finite() {
            return Self::from_parts(t, DQuat::IDENTITY, a);
        }
        let zero_thresh = 1.0e-8_f64;
        let max_abs = a
            .x_axis
            .abs()
            .max(a.y_axis.abs())
            .max(a.z_axis.abs())
            .max_element();
        let inv_scale = if max_abs > 1.0e140_f64 {
            1.0 / max_abs
        } else {
            1.0
        };
        let axes = [
            a.x_axis * inv_scale,
            a.y_axis * inv_scale,
            a.z_axis * inv_scale,
        ];
        let lengths = [axes[0].length(), axes[1].length(), axes[2].length()];

        let mut first_idx = 0usize;
        if lengths[1] > lengths[first_idx] {
            first_idx = 1;
        }
        if lengths[2] > lengths[first_idx] {
            first_idx = 2;
        }
        let first_len = lengths[first_idx];
        if first_len < zero_thresh {
            return Self::from_parts(t, DQuat::IDENTITY, a);
        }
        let first_axis = axes[first_idx] / first_len;
        let next_idx = (first_idx + 1) % 3;
        let last_idx = (first_idx + 2) % 3;

        let next_normal = first_axis.cross(axes[next_idx]);
        let last_normal = first_axis.cross(axes[last_idx]);
        let next_orth_len = next_normal.length();
        let last_orth_len = last_normal.length();

        let (mut second_idx, mut third_idx, mut normal) = if next_orth_len >= last_orth_len {
            (next_idx, last_idx, next_normal)
        } else {
            (last_idx, next_idx, last_normal)
        };

        if next_orth_len.max(last_orth_len) < zero_thresh {
            let orth = if first_axis.y.abs() >= 1.0 - zero_thresh {
                DVec3::Z
            } else {
                DVec3::Y
            };
            second_idx = next_idx;
            third_idx = last_idx;
            normal = first_axis.cross(orth);
        }

        let second_axis = normal.cross(first_axis).normalize();
        let third_axis = first_axis.cross(second_axis);

        let mut rot_axes = [DVec3::ZERO; 3];
        rot_axes[first_idx] = first_axis;
        rot_axes[second_idx] = second_axis;
        rot_axes[third_idx] = if second_idx == next_idx {
            third_axis
        } else {
            -third_axis
        };

        let rot_mat = DMat3::from_cols(rot_axes[0], rot_axes[1], rot_axes[2]);
        let scale_shear = rot_mat.transpose() * a;
        let rotation = DQuat::from_mat3_rtm(rot_mat);
        Self::from_parts(t, rotation, scale_shear)
    }

    /// Decomposes any `3x4` `DAffine3` into a `DVqm` via symmetric polar decomposition using [`glamx::DSvd3`].
    #[inline]
    pub fn from_affine_polar(affine: DAffine3) -> Self {
        let a = affine.matrix3;
        let t = affine.translation;
        if a == DMat3::IDENTITY {
            return Self::pack_identity_m(t, DQuat::IDENTITY);
        }
        if !a.is_finite() {
            return Self::from_parts(t, DQuat::IDENTITY, a);
        }
        let max_abs = a
            .x_axis
            .abs()
            .max(a.y_axis.abs())
            .max(a.z_axis.abs())
            .max_element();
        if max_abs == 0.0 {
            return Self::from_parts(t, DQuat::IDENTITY, a);
        }
        let a_norm = a * (1.0 / max_abs);
        let svd = DSvd3::from_matrix(a_norm);
        let mut u = svd.u;
        let mut rot_mat = u * svd.vt;
        if rot_mat.determinant() < 0.0 {
            u.z_axis = -u.z_axis;
            rot_mat = u * svd.vt;
        }
        if !rot_mat.is_finite() {
            return Self::from_affine(affine);
        }
        let orth_err = (rot_mat.transpose() * rot_mat) - DMat3::IDENTITY;
        let err_max = orth_err
            .x_axis
            .abs()
            .max(orth_err.y_axis.abs())
            .max(orth_err.z_axis.abs())
            .max_element();
        if !err_max.is_finite() || err_max > 1.0e-9 {
            return Self::from_affine(affine);
        }
        let rotation = DQuat::from_mat3_rtm(rot_mat);
        let scale_shear = DMat3::from_quat(rotation.conjugate()) * a;
        Self::from_parts(t, rotation, scale_shear)
    }

    /// Decomposes a `3x3` `DMat3` into a `DVqm` (`rtm::vqm_from_matrix(matrix3x3d)`).
    #[inline]
    pub fn from_mat3(mat: DMat3) -> Self {
        Self::from_affine(DAffine3 {
            matrix3: mat,
            translation: DVec3::ZERO,
        })
    }

    /// Returns the diagonal `[m00, m11, m22]` of the scale/shear matrix (`rtm::vqm_get_scale`).
    #[inline]
    #[must_use]
    pub fn scale(self) -> DVec3 {
        let m22 = if self.has_identity_scale_shear() {
            1.0
        } else {
            self.translation_m22.w
        };
        DVec3::new(self.x_col_m02.x, self.y_col_m12.y, m22)
    }

    /// Replaces the diagonal `[m00, m11, m22]` while keeping off-diagonal shear (`rtm::vqm_set_scale`).
    #[inline]
    pub fn with_scale(self, scale: DVec3) -> Self {
        let mut m = self.scale_shear();
        m.x_axis.x = scale.x;
        m.y_axis.y = scale.y;
        m.z_axis.z = scale.z;
        Self::from_parts(self.translation(), self.rotation, m)
    }

    /// Returns a copy with updated rotation, preserving the identity flag (`rtm::vqm_set_rotation`).
    #[inline]
    pub fn with_rotation(mut self, rotation: DQuat) -> Self {
        self.rotation = rotation;
        self
    }

    /// Returns a copy with updated translation, preserving `.w` (`rtm::vqm_set_translation`).
    #[inline]
    pub fn with_translation(mut self, translation: DVec3) -> Self {
        self.translation_m22 = translation.extend(self.translation_m22.w);
        self
    }

    /// Returns a copy with updated `3x3` scale/shear matrix (`rtm::vqm_set_scale_shear`).
    #[inline]
    pub fn with_scale_shear(self, scale_shear: DMat3) -> Self {
        Self::from_parts(self.translation(), self.rotation, scale_shear)
    }

    /// Re-normalizes the rotation quaternion while preserving the quiet-NaN flag (`rtm::vqm_normalize`).
    #[inline]
    pub fn normalize(mut self) -> Self {
        self.rotation = crate::quat_ext::dquat_normalize(self.rotation);
        self
    }

    /// Exact group inverse using a diagonal `fallback_scale` when `|det(M)| <= det_threshold`.
    #[inline]
    pub fn inverse_with_fallback_scale(self, fallback_scale: DVec3, det_threshold: f64) -> Self {
        let inv_fb = DMat3::from_diagonal(fallback_scale.recip());
        self.inverse_or(inv_fb, det_threshold)
    }

    /// Per-component linear interpolation (`rtm::vqm_lerp`).
    #[inline]
    pub fn lerp(self, end: Self, alpha: f64) -> Self {
        let rotation = self.rotation.nlerp_shortest(end.rotation, alpha);
        let t = self.translation().lerp(end.translation(), alpha);
        if self.has_identity_scale_shear() && end.has_identity_scale_shear() {
            return Self::pack_identity_m(t, rotation);
        }
        let m0 = self.scale_shear();
        let m1 = end.scale_shear();
        let m = DMat3::from_cols(
            m0.x_axis.lerp(m1.x_axis, alpha),
            m0.y_axis.lerp(m1.y_axis, alpha),
            m0.z_axis.lerp(m1.z_axis, alpha),
        );
        Self::pack_raw_m(t, rotation, m)
    }

    /// Spherical interpolation (`rtm::vqm_slerp`).
    #[inline]
    #[allow(clippy::float_cmp)]
    pub fn slerp(self, end: Self, alpha: f64) -> Self {
        let rotation = self.rotation.slerp(end.rotation, alpha);
        let t = self.translation().lerp(end.translation(), alpha);
        if self.has_identity_scale_shear() && end.has_identity_scale_shear() {
            return Self::pack_identity_m(t, rotation);
        }
        let m0 = self.scale_shear();
        let m1 = end.scale_shear();
        let s0 = DVec3::new(m0.x_axis.x, m0.y_axis.y, m0.z_axis.z);
        let s1 = DVec3::new(m1.x_axis.x, m1.y_axis.y, m1.z_axis.z);
        let mut safe_s0 = DVec3::ONE;
        let mut safe_s1 = DVec3::ONE;
        let mut scale = DVec3::ONE;
        for lane in 0..3 {
            let a0 = s0[lane];
            let a1 = s1[lane];
            if (a0 > 0.0 && a1 > 0.0) || (a0 < 0.0 && a1 < 0.0) {
                safe_s0[lane] = a0;
                safe_s1[lane] = a1;
                scale[lane] = if alpha.is_finite() && a0 == a1 {
                    a0
                } else {
                    a0.eerp(a1, alpha)
                };
            }
        }
        let x_axis = (m0.x_axis / safe_s0).lerp(m1.x_axis / safe_s1, alpha) * scale;
        let y_axis = (m0.y_axis / safe_s0).lerp(m1.y_axis / safe_s1, alpha) * scale;
        let z_axis = (m0.z_axis / safe_s0).lerp(m1.z_axis / safe_s1, alpha) * scale;
        Self::pack_raw_m(t, rotation, DMat3::from_cols(x_axis, y_axis, z_axis))
    }

    /// Returns `true` if `translation_m22.w` holds the quiet-NaN identity scale/shear fast-path flag
    /// (`0x7FF8_0000_2000_0000`).
    #[inline]
    #[must_use]
    pub fn has_identity_scale_shear(self) -> bool {
        self.translation_m22.w.to_bits() == VQM_IDENTITY_SCALE_SHEAR_FLAG_F64
    }

    /// Returns the translation component (`DVec3`).
    #[inline]
    #[must_use]
    pub fn translation(self) -> DVec3 {
        self.translation_m22.truncate()
    }

    /// Unpacks the `3x3` pre-rotation scale/shear matrix `M` (`DMat3`).
    #[inline]
    #[must_use]
    pub fn scale_shear(self) -> DMat3 {
        if self.has_identity_scale_shear() {
            return DMat3::IDENTITY;
        }
        DMat3::from_cols(
            self.x_col_m02.truncate(),
            self.y_col_m12.truncate(),
            DVec3::new(self.x_col_m02.w, self.y_col_m12.w, self.translation_m22.w),
        )
    }

    /// Transforms a 3D point (`t + R * (M * point)`).
    #[inline]
    #[must_use]
    pub fn transform_point3(self, point: DVec3) -> DVec3 {
        if self.has_identity_scale_shear() {
            return self.rotation * point + self.translation();
        }
        self.rotation * (self.scale_shear() * point) + self.translation()
    }

    /// Transforms a 3D direction vector (`R * (M * vector)`).
    #[inline]
    #[must_use]
    pub fn transform_vector3(self, vector: DVec3) -> DVec3 {
        if self.has_identity_scale_shear() {
            return self.rotation * vector;
        }
        self.rotation * (self.scale_shear() * vector)
    }

    /// Exact group inverse (matching `rtm::vqm_inverse(input)`).
    #[inline]
    pub fn inverse(self) -> Self {
        self.inverse_or(DMat3::IDENTITY, 0.0)
    }

    /// Exact group inverse with explicit singular `M^-1` fallback and determinant threshold.
    #[inline]
    pub fn inverse_or(self, fallback_inv_scale_shear: DMat3, det_threshold: f64) -> Self {
        let inv_rot = self.rotation.conjugate();
        let t = self.translation();

        if self.has_identity_scale_shear() {
            let inv_t = -(inv_rot * t);
            return Self::pack_identity_m(inv_t, inv_rot);
        }

        let m = self.scale_shear();
        let inv_m = if m.determinant().abs() <= det_threshold {
            fallback_inv_scale_shear
        } else {
            m.inverse()
        };

        let inv_t = -(inv_m * (inv_rot * t));
        let r_mat = DMat3::from_quat(self.rotation);
        let inv_rotated_m = r_mat * inv_m * r_mat.transpose();
        Self::pack_raw_m(inv_t, inv_rot, inv_rotated_m)
    }

    /// Transforms a 3D point by the exact inverse of `self`.
    #[inline]
    #[must_use]
    pub fn inverse_transform_point3(self, point: DVec3) -> DVec3 {
        self.inverse().transform_point3(point)
    }

    /// Returns `true` if rotation, translation, and unpacked scale/shear are all finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.rotation.is_finite()
            && self.translation().is_finite()
            && self.scale_shear().is_finite()
    }

    /// Converts to a `3x4` `glam::DAffine3` (`matrix3 = R * M`, `translation = t`).
    #[inline]
    #[must_use]
    pub fn to_affine(self) -> DAffine3 {
        let r = DMat3::from_quat(self.rotation);
        let matrix3 = if self.has_identity_scale_shear() {
            r
        } else {
            r * self.scale_shear()
        };
        DAffine3 {
            matrix3,
            translation: self.translation(),
        }
    }

    /// Converts to a `4x4` `glam::DMat4`.
    #[inline]
    #[must_use]
    pub fn to_mat4(self) -> DMat4 {
        DMat4::from(self.to_affine())
    }

    /// Explicitly narrows to single-precision [`Vqm`] (`f64 -> f32`, preserving the quiet-NaN identity flag when set).
    #[inline]
    pub fn as_vqm(self) -> Vqm {
        if self.has_identity_scale_shear() {
            Vqm {
                rotation: self.rotation.as_quat(),
                translation_m22: self
                    .translation()
                    .as_vec3()
                    .extend(f32::from_bits(VQM_IDENTITY_SCALE_SHEAR_FLAG_F32)),
                x_col_m02: self.x_col_m02.as_vec4(),
                y_col_m12: self.y_col_m12.as_vec4(),
            }
        } else {
            Vqm {
                rotation: self.rotation.as_quat(),
                translation_m22: self.translation_m22.as_vec4(),
                x_col_m02: self.x_col_m02.as_vec4(),
                y_col_m12: self.y_col_m12.as_vec4(),
            }
        }
    }
}

#[inline]
fn dvqm_mul_general(lhs: DVqm, rhs: DVqm, rotation: DQuat) -> DVqm {
    let m2 = DMat3::from_cols(
        lhs.x_col_m02.truncate(),
        lhs.y_col_m12.truncate(),
        DVec3::new(lhs.x_col_m02.w, lhs.y_col_m12.w, lhs.translation_m22.w),
    );
    let t = lhs.translation() + lhs.rotation * (m2 * rhs.translation());
    let r1 = DMat3::from_quat(rhs.rotation);
    let rotated_m2 = (r1.transpose() * m2) * r1;
    let m3 = if rhs.has_identity_scale_shear() {
        rotated_m2
    } else {
        let m1 = DMat3::from_cols(
            rhs.x_col_m02.truncate(),
            rhs.y_col_m12.truncate(),
            DVec3::new(rhs.x_col_m02.w, rhs.y_col_m12.w, rhs.translation_m22.w),
        );
        rotated_m2 * m1
    };
    DVqm::pack_raw_m(t, rotation, m3)
}

impl Mul<DVqm> for DVqm {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let rotation = self.rotation * rhs.rotation;
        if self.has_identity_scale_shear() {
            let t = self.translation() + self.rotation * rhs.translation();
            return Self {
                rotation,
                translation_m22: t.extend(rhs.translation_m22.w),
                x_col_m02: rhs.x_col_m02,
                y_col_m12: rhs.y_col_m12,
            };
        }
        dvqm_mul_general(self, rhs, rotation)
    }
}

impl From<DPose3> for DVqm {
    #[inline]
    fn from(p: DPose3) -> Self {
        Self::pack_identity_m(p.translation, p.rotation)
    }
}

impl From<DVqs> for DVqm {
    #[inline]
    fn from(v: DVqs) -> Self {
        Self::from_scale_rotation_translation(DVec3::splat(v.scale()), v.rotation, v.translation())
    }
}

impl From<DVqv> for DVqm {
    #[inline]
    fn from(v: DVqv) -> Self {
        Self::from_scale_rotation_translation(v.scale, v.rotation, v.translation)
    }
}

impl From<Vqm> for DVqm {
    #[inline]
    fn from(v: Vqm) -> Self {
        v.as_dvqm()
    }
}

impl_vqm_shared_traits!(DVqm, DVqmPod, f64, DQuat, DVec3, DAffine3, DMat4, 1.0e-11);

impl Add<Vqm> for Vqm {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let tm0 = if self.has_identity_scale_shear() {
            self.translation().extend(1.0)
        } else {
            self.translation_m22
        };
        let tm1 = if rhs.has_identity_scale_shear() {
            rhs.translation().extend(1.0)
        } else {
            rhs.translation_m22
        };
        Self {
            rotation: Quat::from_vec4(Vec4::from(self.rotation) + Vec4::from(rhs.rotation)),
            translation_m22: tm0 + tm1,
            x_col_m02: self.x_col_m02 + rhs.x_col_m02,
            y_col_m12: self.y_col_m12 + rhs.y_col_m12,
        }
    }
}

impl Mul<f32> for Vqm {
    type Output = Self;
    #[inline]
    fn mul(self, scalar: f32) -> Self {
        let tm = if self.has_identity_scale_shear() {
            self.translation().extend(1.0)
        } else {
            self.translation_m22
        };
        Self {
            rotation: Quat::from_vec4(Vec4::from(self.rotation) * scalar),
            translation_m22: tm * scalar,
            x_col_m02: self.x_col_m02 * scalar,
            y_col_m12: self.y_col_m12 * scalar,
        }
    }
}

impl Add<DVqm> for DVqm {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let tm0 = if self.has_identity_scale_shear() {
            self.translation().extend(1.0)
        } else {
            self.translation_m22
        };
        let tm1 = if rhs.has_identity_scale_shear() {
            rhs.translation().extend(1.0)
        } else {
            rhs.translation_m22
        };
        Self {
            rotation: DQuat::from_vec4(DVec4::from(self.rotation) + DVec4::from(rhs.rotation)),
            translation_m22: tm0 + tm1,
            x_col_m02: self.x_col_m02 + rhs.x_col_m02,
            y_col_m12: self.y_col_m12 + rhs.y_col_m12,
        }
    }
}

impl Mul<f64> for DVqm {
    type Output = Self;
    #[inline]
    fn mul(self, scalar: f64) -> Self {
        let tm = if self.has_identity_scale_shear() {
            self.translation().extend(1.0)
        } else {
            self.translation_m22
        };
        Self {
            rotation: DQuat::from_vec4(DVec4::from(self.rotation) * scalar),
            translation_m22: tm * scalar,
            x_col_m02: self.x_col_m02 * scalar,
            y_col_m12: self.y_col_m12 * scalar,
        }
    }
}
