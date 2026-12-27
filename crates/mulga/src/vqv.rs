//! 3D non-uniform scale transforms (`Vqv` / `Qvv` and `DVqv` / `DQvv`), matching `rtm/vqvf.h`,
//! `rtm/vqvd.h`, and `acl` skeletal bone-pose behavioral invariants on top of `glam` and `glamx`.

use approx::{AbsDiffEq, RelativeEq, UlpsEq};
use bytemuck::{Pod, Zeroable};
use core::ops::{Mul, MulAssign};
use glam::{
    Affine3A, DAffine3, DMat3, DMat4, DQuat, DVec3, DVec4, Mat3A, Mat4, Quat, Vec3, Vec3A,
    Vec3Swizzles, Vec4,
};
use glamx::{DPose3, Pose3, Pose3A};

use crate::quat_ext::{DQuatExt, QuatExt};
use crate::scalar::ScalarExt;
use crate::vqs::{sort3_desc, DVqs, Vqs};

/// Error returned by [`Vqv::try_eval_hierarchy_to_mat4`] and [`DVqv::try_eval_hierarchy_to_mat4`]
/// when slice lengths mismatch, output buffers are undersized, or a parent bone violates topological order.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HierarchyError {
    /// `parents.len()` did not equal `locals.len()`.
    LengthMismatch {
        /// Length of the `parents` slice.
        parents: usize,
        /// Length of the `locals` slice.
        locals: usize,
    },
    /// `world_out` or `skin_out` had fewer than `locals.len()` elements.
    OutputBufferTooSmall {
        /// Required number of elements (`locals.len()`).
        required: usize,
        /// Actual length of `world_out`.
        world_out: usize,
        /// Actual length of `skin_out`.
        skin_out: usize,
    },
    /// `parents[bone] >= bone` for a non-root bone (`bone >= 1`).
    NonTopologicalParent {
        /// Index of the child bone (`>= 1`).
        bone: usize,
        /// Invalid parent index (`>= bone`).
        parent: usize,
    },
}

impl core::fmt::Display for HierarchyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::LengthMismatch { parents, locals } => {
                write!(
                    f,
                    "hierarchy slice length mismatch: parents ({parents}) != locals ({locals})"
                )
            }
            Self::OutputBufferTooSmall {
                required,
                world_out,
                skin_out,
            } => {
                write!(
                    f,
                    "hierarchy output buffer too small: required {required}, got world_out={world_out}, skin_out={skin_out}"
                )
            }
            Self::NonTopologicalParent { bone, parent } => {
                write!(
                    f,
                    "non-topological parent index at bone {bone}: parent {parent} >= {bone}"
                )
            }
        }
    }
}

impl core::error::Error for HierarchyError {}

macro_rules! impl_vqv_shared_traits {
    ($Name:ident, $PodName:ident, $Float:ty, $Quat:ty, $Vec3:ty, $Affine:ty, $Mat4:ty, $eps:expr) => {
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
                    && self.translation.abs_diff_eq(other.translation, epsilon)
                    && self.scale.abs_diff_eq(other.scale, epsilon)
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
                        .translation
                        .relative_eq(&other.translation, epsilon, max_relative)
                    && self.scale.relative_eq(&other.scale, epsilon, max_relative)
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
                        .translation
                        .ulps_eq(&other.translation, epsilon, max_ulps)
                    && self.scale.ulps_eq(&other.scale, epsilon, max_ulps)
            }
        }
    };
}

/// Zero-copy `bytemuck::Pod` wire representation of a [`Vqv`] (`Qvv`) transform (`48` bytes, zero padding).
#[must_use]
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VqvPod {
    /// Rotation quaternion `[x, y, z, w]`.
    pub rotation: Quat,
    /// Translation `[tx, ty, tz, 0.0]`.
    pub translation: Vec4,
    /// Non-uniform scale `[sx, sy, sz, 0.0]`.
    pub scale: Vec4,
}

/// Legacy ACL alias for [`VqvPod`].
pub type QvvPod = VqvPod;

/// A 3-register single-precision non-uniform scale transform (`rotation`, `translation`, `scale`),
/// aliased as [`Qvv`] for Animation Compression Library (`acl`) compatibility.
///
/// Note: Like upstream `rtm::vqvf`, non-uniform scale transforms do not store shear when composed;
/// use [`crate::Vqm`] or [`glam::Affine3A`] when exact shear preservation across rotated non-uniform
/// scales is required. [`Vqv::inverse_transform_point3`] IS exact even under non-uniform scale.
#[must_use]
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Vqv {
    /// Unit quaternion rotation.
    pub rotation: Quat,
    /// SIMD-aligned 3D translation.
    pub translation: Vec3A,
    /// SIMD-aligned 3D non-uniform scale.
    pub scale: Vec3A,
}

/// Legacy RTM / ACL bone-pose alias (`Qvv` == `Vqv`).
pub type Qvv = Vqv;

impl Vqv {
    /// Identity `Vqv` (`rotation = Quat::IDENTITY`, `translation = 0`, `scale = 1`).
    pub const IDENTITY: Self = Self {
        rotation: Quat::IDENTITY,
        translation: Vec3A::ZERO,
        scale: Vec3A::ONE,
    };

    /// Creates a `Vqv` from `Vec3` translation, rotation, and non-uniform scale.
    #[inline]
    pub fn from_parts(translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            rotation,
            translation: Vec3A::from(translation),
            scale: Vec3A::from(scale),
        }
    }

    /// Creates a `Vqv` from SIMD-aligned `Vec3A` translation, rotation, and scale.
    #[inline]
    pub const fn from_parts_a(translation: Vec3A, rotation: Quat, scale: Vec3A) -> Self {
        Self {
            rotation,
            translation,
            scale,
        }
    }

    /// Alias for [`Vqv::from_parts`].
    #[inline]
    pub fn new(translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self::from_parts(translation, rotation, scale)
    }

    /// Creates a pure rotation `Vqv`.
    #[inline]
    pub const fn from_rotation(rotation: Quat) -> Self {
        Self::from_parts_a(Vec3A::ZERO, rotation, Vec3A::ONE)
    }

    /// Creates a pure translation `Vqv`.
    #[inline]
    pub fn from_translation(translation: Vec3) -> Self {
        Self::from_parts(translation, Quat::IDENTITY, Vec3::ONE)
    }

    /// Creates a pure non-uniform scale `Vqv`.
    #[inline]
    pub fn from_scale(scale: Vec3) -> Self {
        Self::from_parts(Vec3::ZERO, Quat::IDENTITY, scale)
    }

    /// Returns the rotation component (`Quat`).
    #[inline]
    #[must_use]
    pub const fn rotation(self) -> Quat {
        self.rotation
    }

    /// Decomposes a pure-rotation `3x3` `Mat3A` into a `Vqv` (`rtm::vqv_from_matrix(matrix3x3f)`),
    /// returning `Quat::IDENTITY` if any basis axis is zero.
    #[inline]
    pub fn from_mat3a(mat: Mat3A) -> Self {
        Self::from_parts(Vec3::ZERO, Quat::from_mat3a_rtm(mat), Vec3::ONE)
    }

    /// Decomposes a `3x4` `Affine3A` into a `Vqv` using RTM's zero-scale axis recovery and largest-axis
    /// reflection fixup (`rtm::vqv_from_matrix(matrix3x4f)`).
    #[inline]
    pub fn from_affine(affine: Affine3A) -> Self {
        let translation = affine.translation;
        let axes_in = [
            affine.matrix3.x_axis,
            affine.matrix3.y_axis,
            affine.matrix3.z_axis,
        ];
        let mut scales = [
            axes_in[0].length(),
            axes_in[1].length(),
            axes_in[2].length(),
        ];

        let (i0, i1, i2) = sort3_desc(scales);
        let zero_thresh = 1.0e-8_f32;
        let mut largest_scale = scales[i0];
        if largest_scale < zero_thresh {
            return Self {
                rotation: Quat::IDENTITY,
                translation,
                scale: Vec3A::from_array(scales),
            };
        }

        let mut ax0 = axes_in[i0] / largest_scale;
        let (mut ax1, mut s1) = (axes_in[i1], scales[i1]);
        if s1 < zero_thresh {
            let orth = if ax0.y.abs() >= 1.0 - zero_thresh {
                Vec3A::Z
            } else {
                Vec3A::Y
            };
            ax1 = ax0.cross(orth);
            s1 = ax1.length();
        }
        ax1 /= s1;

        let (mut ax2, mut s2) = (axes_in[i2], scales[i2]);
        if s2 < zero_thresh {
            ax2 = ax0.cross(ax1);
            s2 = ax2.length();
        }
        ax2 /= s2;

        let mut rot_axes = [Vec3A::ZERO; 3];
        rot_axes[i0] = ax0;
        rot_axes[i1] = ax1;
        rot_axes[i2] = ax2;

        let rot_mat = Mat3A::from_cols(rot_axes[0], rot_axes[1], rot_axes[2]);
        if rot_mat.determinant() < 0.0 {
            ax0 = -ax0;
            largest_scale = -largest_scale;
            rot_axes[i0] = ax0;
            scales[i0] = largest_scale;
        }
        let final_rot = Mat3A::from_cols(rot_axes[0], rot_axes[1], rot_axes[2]);
        Self {
            rotation: Quat::from_mat3a_rtm(final_rot),
            translation,
            scale: Vec3A::from_array(scales),
        }
    }

    /// Decomposes a `4x4` `Mat4` into a `Vqv`.
    #[inline]
    pub fn from_mat4(mat: Mat4) -> Self {
        let (scale, rotation, translation) = mat.to_scale_rotation_translation();
        Self::from_parts(translation, rotation, scale)
    }

    /// Converts to a zero-padding [`VqvPod`] suitable for `bytemuck` slice serialization.
    #[inline]
    pub fn to_pod(self) -> VqvPod {
        VqvPod {
            rotation: self.rotation,
            translation: self.translation.extend(0.0),
            scale: self.scale.extend(0.0),
        }
    }

    /// Reconstructs a `Vqv` from a [`VqvPod`].
    #[inline]
    pub fn from_pod(pod: VqvPod) -> Self {
        Self::from_parts(
            pod.translation.truncate(),
            pod.rotation,
            pod.scale.truncate(),
        )
    }

    /// Transforms a 3D point (`rotation * (scale * point) + translation`).
    #[inline]
    #[must_use]
    pub fn transform_point3(self, point: Vec3) -> Vec3 {
        Vec3::from(self.transform_point3a(Vec3A::from(point)))
    }

    /// Transforms a SIMD-aligned 3D point (`rotation * (scale * point) + translation`).
    #[inline]
    #[must_use]
    pub fn transform_point3a(self, point: Vec3A) -> Vec3A {
        self.rotation * (self.scale * point) + self.translation
    }

    /// Transforms a 3D point ignoring scale (`rotation * point + translation`).
    #[inline]
    #[must_use]
    pub fn transform_point3_no_scale(self, point: Vec3) -> Vec3 {
        Vec3::from(self.rotation * Vec3A::from(point) + self.translation)
    }

    /// Returns a copy with updated rotation (`rtm::vqv_set`).
    #[inline]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    /// Returns a copy with updated translation.
    #[inline]
    pub fn with_translation(mut self, translation: Vec3) -> Self {
        self.translation = Vec3A::from(translation);
        self
    }

    /// Returns a copy with updated non-uniform scale.
    #[inline]
    pub fn with_scale(mut self, scale: Vec3) -> Self {
        self.scale = Vec3A::from(scale);
        self
    }

    /// Transforms a 3D direction vector (`rotation * (scale * vector)`, ignoring translation).
    #[inline]
    #[must_use]
    pub fn transform_vector3(self, vector: Vec3) -> Vec3 {
        Vec3::from(self.rotation * (self.scale * Vec3A::from(vector)))
    }

    /// Transforms a SIMD-aligned 3D direction vector (`rotation * (scale * vector)`).
    #[inline]
    #[must_use]
    pub fn transform_vector3a(self, vector: Vec3A) -> Vec3A {
        self.rotation * (self.scale * vector)
    }

    /// Transforms a 3D point by the **exact** inverse of `self` (`rtm::vqv_inverse_mul_point3`).
    ///
    /// Exact even when `scale` is non-uniform: removes translation first, then applies inverse
    /// rotation, then divides by `scale`.
    #[inline]
    #[must_use]
    pub fn inverse_transform_point3(self, point: Vec3) -> Vec3 {
        Vec3::from(self.inverse_transform_point3a_or(
            Vec3A::from(point),
            Vec3A::ONE,
            f32::MIN_POSITIVE,
        ))
    }

    /// SIMD-aligned exact inverse point transformation with explicit zero-scale fallback and threshold.
    #[inline]
    #[must_use]
    pub fn inverse_transform_point3a_or(
        self,
        point: Vec3A,
        fallback_scale: Vec3A,
        threshold: f32,
    ) -> Vec3A {
        let safe_scale = Vec3A::select(
            self.scale.abs().cmple(Vec3A::splat(threshold)),
            fallback_scale,
            self.scale,
        );
        (self.rotation.conjugate() * (point - self.translation)) / safe_scale
    }

    /// Fast-path composition of two `Vqv` transforms (`self * rhs` = `parent * child`) when both
    /// transforms are known to have non-negative scale (`scale >= 0`), skipping the negative-scale
    /// reflection matrix fallback.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn mul_positive_scale(self, rhs: Self) -> Self {
        Self {
            rotation: quat_mul_fast(self.rotation, rhs.rotation),
            translation: quat_rotate_add_fast(
                self.rotation,
                self.scale * rhs.translation,
                self.translation,
            ),
            scale: self.scale * rhs.scale,
        }
    }

    /// Composes two `Vqv` transforms (`self * rhs` = `parent * child`) ignoring scale, keeping `rhs.scale`
    /// (matching `rtm::vqv_mul_no_scale(child, parent)`).
    #[inline]
    pub fn mul_no_scale(self, rhs: Self) -> Self {
        Self {
            rotation: self.rotation * rhs.rotation,
            translation: self.translation + self.rotation * rhs.translation,
            scale: rhs.scale,
        }
    }

    /// Component-wise approximate `Vqv` inverse (`rtm::vqv_inverse`).
    ///
    /// Note: Like upstream RTM, a single `Vqv` cannot represent the shear introduced by inverting
    /// a rotated non-uniform scale; prefer [`Vqv::inverse_transform_point3`] or [`crate::Vqm::inverse`]
    /// when non-uniform scale is present.
    #[inline]
    pub fn inverse(self) -> Self {
        self.inverse_or(Vec3A::ONE, f32::MIN_POSITIVE)
    }

    /// Approximate `Vqv` inverse with explicit zero-scale fallback and threshold.
    #[inline]
    pub fn inverse_or(self, fallback_scale: Vec3A, threshold: f32) -> Self {
        let inv_rot = self.rotation.conjugate();
        let safe_scale = Vec3A::select(
            self.scale.abs().cmple(Vec3A::splat(threshold)),
            fallback_scale,
            self.scale,
        );
        let inv_scale = safe_scale.recip();
        let inv_translation = -(inv_rot * (self.translation * inv_scale));
        Self {
            rotation: inv_rot,
            translation: inv_translation,
            scale: inv_scale,
        }
    }

    #[cold]
    #[inline(never)]
    fn inv_mul_negative_scale_slow(self, rhs: Self, translation: Vec3A, scale: Vec3A) -> Self {
        let rhs_basis = rhs.to_affine().matrix3;
        let inv_lhs_basis = Mat3A::from_diagonal(Vec3::from(self.scale.recip()))
            * Mat3A::from_quat(self.rotation.conjugate());
        let combined_basis = inv_lhs_basis * rhs_basis;
        Self {
            rotation: vqv_rotation_from_mat3a(combined_basis, scale),
            translation,
            scale,
        }
    }

    /// Computes `self^-1 * rhs` (`parent^-1 * child`, matching `rtm::vqv_mul_inverse(child, parent)`).
    #[inline]
    pub fn inv_mul(self, rhs: Self) -> Self {
        let scale = rhs.scale / self.scale;
        let translation =
            (self.rotation.conjugate() * (rhs.translation - self.translation)) / self.scale;
        if self.scale.min(rhs.scale).cmplt(Vec3A::ZERO).any() {
            return self.inv_mul_negative_scale_slow(rhs, translation, scale);
        }
        Self {
            rotation: self.rotation.conjugate() * rhs.rotation,
            translation,
            scale,
        }
    }

    /// Computes `self^-1 * rhs` with zero-scale fallback on `self` (`rtm::vqv_mul_inverse` fallback overload).
    #[inline]
    pub fn inv_mul_or(self, rhs: Self, fallback_scale: Vec3A, threshold: f32) -> Self {
        let safe_self = Self {
            rotation: self.rotation,
            translation: self.translation,
            scale: Vec3A::select(
                self.scale.abs().cmple(Vec3A::splat(threshold)),
                fallback_scale,
                self.scale,
            ),
        };
        safe_self.inv_mul(rhs)
    }

    #[cold]
    #[inline(never)]
    fn mul_inv_negative_scale_slow(self, rhs: Self, scale: Vec3A) -> Quat {
        let self_m = self.to_affine().matrix3;
        let inv_rhs_m = Mat3A::from_diagonal(Vec3::from(rhs.scale.recip()))
            * Mat3A::from_quat(rhs.rotation.conjugate());
        vqv_rotation_from_mat3a(self_m * inv_rhs_m, scale)
    }

    /// Computes `self * rhs^-1` (matching `rtm::vqv_inverse_mul(rhs, self)`).
    #[inline]
    pub fn mul_inv(self, rhs: Self) -> Self {
        let scale = self.scale / rhs.scale;
        let rotation = if self.scale.min(rhs.scale).cmplt(Vec3A::ZERO).any() {
            self.mul_inv_negative_scale_slow(rhs, scale)
        } else {
            self.rotation * rhs.rotation.conjugate()
        };
        let translation = self.translation - (rotation * (rhs.translation * scale));
        Self {
            rotation,
            translation,
            scale,
        }
    }

    /// Computes `self * rhs^-1` with zero-scale fallback on `rhs` (`rtm::vqv_inverse_mul` fallback overload).
    #[inline]
    pub fn mul_inv_or(self, rhs: Self, fallback_scale: Vec3A, threshold: f32) -> Self {
        let safe_rhs = Self {
            rotation: rhs.rotation,
            translation: rhs.translation,
            scale: Vec3A::select(
                rhs.scale.abs().cmple(Vec3A::splat(threshold)),
                fallback_scale,
                rhs.scale,
            ),
        };
        self.mul_inv(safe_rhs)
    }

    /// Rigid inverse ignoring scale, preserving `self.scale`.
    #[inline]
    pub fn inverse_no_scale(self) -> Self {
        let inv_rot = self.rotation.conjugate();
        Self {
            rotation: inv_rot,
            translation: -(inv_rot * self.translation),
            scale: self.scale,
        }
    }

    /// Re-normalizes the rotation quaternion.
    #[inline]
    pub fn normalize(self) -> Self {
        Self {
            rotation: self.rotation.normalize(),
            translation: self.translation,
            scale: self.scale,
        }
    }

    /// Per-component normalized linear interpolation (`nlerp` rotation + linear `translation` & `scale`).
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn lerp(self, end: Self, alpha: f32) -> Self {
        let a3 = Vec3A::splat(alpha);
        Self {
            rotation: self.rotation.nlerp_shortest(end.rotation, alpha),
            translation: fma_vec3a_vqv(end.translation - self.translation, a3, self.translation),
            scale: fma_vec3a_vqv(end.scale - self.scale, a3, self.scale),
        }
    }

    /// Linearly interpolates rotation (`nlerp`) and translation while keeping `self.scale`
    /// (`rtm::vqv_lerp_no_scale`).
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn lerp_no_scale(self, end: Self, alpha: f32) -> Self {
        let a3 = Vec3A::splat(alpha);
        Self {
            rotation: self.rotation.nlerp_shortest(end.rotation, alpha),
            translation: fma_vec3a_vqv(end.translation - self.translation, a3, self.translation),
            scale: self.scale,
        }
    }

    /// Per-component spherical interpolation (`slerp` rotation, linear `translation`, and per-axis
    /// `eerp` `scale` with zero-crossing linear fallback, identical to `rtm::vqv_slerp`).
    #[inline]
    #[allow(clippy::float_cmp)]
    pub fn slerp(self, end: Self, alpha: f32) -> Self {
        let rotation = self.rotation.slerp_rtm(end.rotation, alpha);
        let a3 = Vec3A::splat(alpha);
        let translation = fma_vec3a_vqv(end.translation - self.translation, a3, self.translation);
        let scale = vqv_slerp_scale_simd(self.scale, end.scale, alpha);
        Self {
            rotation,
            translation,
            scale,
        }
    }

    /// Spherically interpolates rotation (`slerp`) and linearly interpolates translation while
    /// keeping `self.scale` (`rtm::vqv_slerp_no_scale`).
    #[inline]
    pub fn slerp_no_scale(self, end: Self, alpha: f32) -> Self {
        Self {
            rotation: self.rotation.slerp_rtm(end.rotation, alpha),
            translation: self.translation.lerp(end.translation, alpha),
            scale: self.scale,
        }
    }

    /// Returns `true` if all components are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.rotation.is_finite() && self.translation.is_finite() && self.scale.is_finite()
    }

    /// Converts to a `3x4` `glam::Affine3A` purely in `Vec3A` SIMD registers without scalar `Vec3` unpacking.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub fn to_affine(self) -> Affine3A {
        use glam::Vec4Swizzles;
        let q = Vec4::from(self.rotation);
        let q2 = q + q;
        let c0 = Vec4::X
            + ((q.yxxx() * q2.yyzz() * Vec4::new(-1.0, 1.0, 1.0, 0.0))
                + (q.zwww() * q2.zzyy() * Vec4::new(-1.0, 1.0, -1.0, 0.0)));
        let c1 = Vec4::Y
            + ((q.xxyy() * q2.yxzz() * Vec4::new(1.0, -1.0, 1.0, 0.0))
                + (q.wzww() * q2.zzxx() * Vec4::new(-1.0, -1.0, 1.0, 0.0)));
        let c2 = Vec4::Z
            + ((q.xyxx() * q2.zzxx() * Vec4::new(1.0, 1.0, -1.0, 0.0))
                + (q.wwyy() * q2.yxyy() * Vec4::new(1.0, -1.0, -1.0, 0.0)));
        Affine3A {
            matrix3: Mat3A::from_cols(
                Vec3A::from_vec4(c0) * self.scale.xxx(),
                Vec3A::from_vec4(c1) * self.scale.yyy(),
                Vec3A::from_vec4(c2) * self.scale.zzz(),
            ),
            translation: self.translation,
        }
    }

    /// Converts directly to a `4x4` `glam::Mat4` in 4-wide `Vec4` SIMD registers (`Mat4::from_quat` + swizzle broadcast),
    /// masking out any garbage in `Vec3A`'s hidden `.w` lanes.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub fn to_mat4(self) -> Mat4 {
        use glam::Vec4Swizzles;
        let q = Vec4::from(self.rotation);
        let q2 = q + q;
        let c0 = Vec4::X
            + ((q.yxxx() * q2.yyzz() * Vec4::new(-1.0, 1.0, 1.0, 0.0))
                + (q.zwww() * q2.zzyy() * Vec4::new(-1.0, 1.0, -1.0, 0.0)));
        let c1 = Vec4::Y
            + ((q.xxyy() * q2.yxzz() * Vec4::new(1.0, -1.0, 1.0, 0.0))
                + (q.wzww() * q2.zzxx() * Vec4::new(-1.0, -1.0, 1.0, 0.0)));
        let c2 = Vec4::Z
            + ((q.xyxx() * q2.zzxx() * Vec4::new(1.0, 1.0, -1.0, 0.0))
                + (q.wwyy() * q2.yxyy() * Vec4::new(1.0, -1.0, -1.0, 0.0)));
        Mat4::from_cols(
            c0 * self.scale.xxxx(),
            c1 * self.scale.yyyy(),
            c2 * self.scale.zzzz(),
            self.translation.extend(1.0),
        )
    }

    /// Fallibly evaluates a topologically sorted skeletal hierarchy (`parents[i] < i` for `i > 0`)
    /// from local-space `Vqv` (`Qvv`) transforms into world-space `Vqv` poses and `4x4` `Mat4` skinning matrices.
    ///
    /// # Errors
    ///
    /// Returns [`HierarchyError::LengthMismatch`] if `parents.len() != locals.len()`,
    /// [`HierarchyError::OutputBufferTooSmall`] if `world_out.len() < locals.len()` or
    /// `skin_out.len() < locals.len()`, or [`HierarchyError::NonTopologicalParent`] if any
    /// non-root bone `b >= 1` has `parents[b] >= b`.
    #[inline]
    pub fn try_eval_hierarchy_to_mat4(
        parents: &[usize],
        locals: &[Self],
        world_out: &mut [Self],
        skin_out: &mut [Mat4],
        has_negative_scale: bool,
    ) -> Result<(), HierarchyError> {
        let n = locals.len();
        if parents.len() != n {
            return Err(HierarchyError::LengthMismatch {
                parents: parents.len(),
                locals: n,
            });
        }
        if world_out.len() < n || skin_out.len() < n {
            return Err(HierarchyError::OutputBufferTooSmall {
                required: n,
                world_out: world_out.len(),
                skin_out: skin_out.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let parents = &parents[..n];
        let locals = &locals[..n];
        let world_out = &mut world_out[..n];
        let skin_out = &mut skin_out[..n];
        world_out[0] = locals[0];
        skin_out[0] = locals[0].to_mat4();
        if has_negative_scale {
            for b in 1..n {
                let p = parents[b];
                if p >= b {
                    return Err(HierarchyError::NonTopologicalParent { bone: b, parent: p });
                }
                let w = world_out[p] * locals[b];
                world_out[b] = w;
                skin_out[b] = w.to_mat4();
            }
        } else {
            for b in 1..n {
                let p = parents[b];
                if p >= b {
                    return Err(HierarchyError::NonTopologicalParent { bone: b, parent: p });
                }
                let w = world_out[p].mul_positive_scale(locals[b]);
                world_out[b] = w;
                skin_out[b] = w.to_mat4();
            }
        }
        Ok(())
    }

    /// Fallibly evaluates a topologically sorted skeletal hierarchy (`parents[i] < i` for `i > 0`)
    /// from local-space `Vqv` transforms into world-space `Vqv` poses without computing `Mat4` skinning matrices.
    ///
    /// # Errors
    ///
    /// Returns [`HierarchyError::LengthMismatch`] if `parents.len() != locals.len()`,
    /// [`HierarchyError::OutputBufferTooSmall`] if `world_out.len() < locals.len()`, or
    /// [`HierarchyError::NonTopologicalParent`] if any bone `b >= 1` has `parents[b] >= b`.
    #[inline]
    pub fn try_eval_hierarchy_world(
        parents: &[usize],
        locals: &[Self],
        world_out: &mut [Self],
        has_negative_scale: bool,
    ) -> Result<(), HierarchyError> {
        let n = locals.len();
        if parents.len() != n {
            return Err(HierarchyError::LengthMismatch {
                parents: parents.len(),
                locals: n,
            });
        }
        if world_out.len() < n {
            return Err(HierarchyError::OutputBufferTooSmall {
                required: n,
                world_out: world_out.len(),
                skin_out: n,
            });
        }
        if n == 0 {
            return Ok(());
        }
        let parents = &parents[..n];
        let locals = &locals[..n];
        let world_out = &mut world_out[..n];
        world_out[0] = locals[0];
        if has_negative_scale {
            for b in 1..n {
                let p = parents[b];
                if p >= b {
                    return Err(HierarchyError::NonTopologicalParent { bone: b, parent: p });
                }
                world_out[b] = world_out[p] * locals[b];
            }
        } else {
            for b in 1..n {
                let p = parents[b];
                if p >= b {
                    return Err(HierarchyError::NonTopologicalParent { bone: b, parent: p });
                }
                world_out[b] = world_out[p].mul_positive_scale(locals[b]);
            }
        }
        Ok(())
    }

    /// Evaluates a topologically sorted skeletal hierarchy (`parents[i] < i` for `i > 0`) from
    /// local-space `Vqv` transforms into world-space `Vqv` poses without requiring `skin_out: &mut [Mat4]`.
    ///
    /// # Panics
    ///
    /// Panics if `parents.len() != locals.len()`, `world_out.len() < locals.len()`, or `parents[b] >= b`.
    #[inline]
    pub fn eval_hierarchy_world(
        parents: &[usize],
        locals: &[Self],
        world_out: &mut [Self],
        has_negative_scale: bool,
    ) {
        Self::try_eval_hierarchy_world(parents, locals, world_out, has_negative_scale)
            .expect("valid topological hierarchy and world_out buffer");
    }

    /// Evaluates a topologically sorted skeletal hierarchy (`parents[i] < i` for `i > 0`) from
    /// local-space `Vqv` (`Qvv`) transforms into world-space `Vqv` poses and `4x4` `Mat4` skinning matrices.
    ///
    /// Uses `split_at_mut` to enforce topological ancestor bounds safely (`parents[b] < b`) without
    /// redundant slice checks, dispatching positive-scale fast composition when `has_negative_scale`
    /// is `false` or full reflection-aware composition when `has_negative_scale` is `true`.
    /// Use [`Vqv::try_eval_hierarchy_to_mat4`] when validating untrusted rig data without panicking.
    ///
    /// # Panics
    ///
    /// Panics if `parents.len() != locals.len()`, if `world_out.len() < locals.len()` or
    /// `skin_out.len() < locals.len()`, or if `parents[b] >= b` for any bone `b >= 1`.
    #[inline]
    pub fn eval_hierarchy_to_mat4(
        parents: &[usize],
        locals: &[Self],
        world_out: &mut [Self],
        skin_out: &mut [Mat4],
        has_negative_scale: bool,
    ) {
        let n = locals.len();
        assert_eq!(
            parents.len(),
            n,
            "parents.len() must equal locals.len() in eval_hierarchy_to_mat4"
        );
        assert!(
            world_out.len() >= n && skin_out.len() >= n,
            "world_out and skin_out must have at least locals.len() elements"
        );
        if n == 0 {
            return;
        }
        let world_out = &mut world_out[..n];
        let skin_out = &mut skin_out[..n];
        world_out[0] = locals[0];
        skin_out[0] = world_out[0].to_mat4();
        if has_negative_scale {
            for b in 1..n {
                let (ancestors, cur) = world_out.split_at_mut(b);
                let w = ancestors[parents[b]] * locals[b];
                cur[0] = w;
                skin_out[b] = w.to_mat4();
            }
        } else {
            for b in 1..n {
                let (ancestors, cur) = world_out.split_at_mut(b);
                let w = ancestors[parents[b]].mul_positive_scale(locals[b]);
                cur[0] = w;
                skin_out[b] = w.to_mat4();
            }
        }
    }

    /// Casts to double-precision [`DVqv`].
    #[inline]
    pub fn as_dvqv(self) -> DVqv {
        DVqv {
            rotation: self.rotation.as_dquat(),
            translation: Vec3::from(self.translation).as_dvec3(),
            scale: Vec3::from(self.scale).as_dvec3(),
        }
    }
}

#[cold]
#[inline(never)]
fn vqv_mul_negative_scale_slow(
    l_rot: Quat,
    l_tr: Vec3A,
    l_sc: Vec3A,
    r_rot: Quat,
    r_tr: Vec3A,
    r_sc: Vec3A,
    scale: Vec3A,
) -> (Quat, Vec3A) {
    let lhs = Vqv {
        rotation: l_rot,
        translation: l_tr,
        scale: l_sc,
    };
    let rhs = Vqv {
        rotation: r_rot,
        translation: r_tr,
        scale: r_sc,
    };
    let combined = lhs.to_affine() * rhs.to_affine();
    (
        vqv_rotation_from_mat3a(combined.matrix3, scale),
        combined.translation,
    )
}

#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn quat_mul_fast(lhs: Quat, rhs: Quat) -> Quat {
    use glam::Vec4Swizzles;
    let l = Vec4::from(lhs);
    let r = Vec4::from(rhs);
    let t0 = l * r.wwww();
    let t1 = fma_vec4_vqv(l.wzyx(), r.xxxx() * Vec4::new(1.0, 1.0, -1.0, -1.0), t0);
    let t2 = fma_vec4_vqv(l.zwxy(), r.yyyy() * Vec4::new(-1.0, 1.0, 1.0, -1.0), t1);
    Quat::from_vec4(fma_vec4_vqv(
        l.yxwz(),
        r.zzzz() * Vec4::new(1.0, -1.0, 1.0, -1.0),
        t2,
    ))
}

#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn quat_rotate_add_fast(rot: Quat, scaled_pt: Vec3A, trans: Vec3A) -> Vec3A {
    use glam::Vec4Swizzles;
    let q4 = Vec4::from(rot);
    let qv = Vec3A::from_vec4(q4);
    let qw = Vec3A::from_vec4(q4.wwww());
    let t = qv.cross(scaled_pt);
    let t2 = t + t;
    let base = fma_vec3a_vqv(qw, t2, trans + scaled_pt);
    base + qv.cross(t2)
}

#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn quat_rotate_fast(rot: Quat, pt: Vec3A) -> Vec3A {
    use glam::Vec4Swizzles;
    let q4 = Vec4::from(rot);
    let qv = Vec3A::from_vec4(q4);
    let qw = Vec3A::from_vec4(q4.wwww());
    let t = qv.cross(pt);
    let t2 = t + t;
    fma_vec3a_vqv(qw, t2, pt) + qv.cross(t2)
}

#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn mat3a_from_quat_fast(rotation: Quat) -> Mat3A {
    use glam::Vec4Swizzles;
    let q = Vec4::from(rotation);
    let q2 = q + q;
    let c0 = Vec4::X
        + ((q.yxxx() * q2.yyzz() * Vec4::new(-1.0, 1.0, 1.0, 0.0))
            + (q.zwww() * q2.zzyy() * Vec4::new(-1.0, 1.0, -1.0, 0.0)));
    let c1 = Vec4::Y
        + ((q.xxyy() * q2.yxzz() * Vec4::new(1.0, -1.0, 1.0, 0.0))
            + (q.wzww() * q2.zzxx() * Vec4::new(-1.0, -1.0, 1.0, 0.0)));
    let c2 = Vec4::Z
        + ((q.xyxx() * q2.zzxx() * Vec4::new(1.0, 1.0, -1.0, 0.0))
            + (q.wwyy() * q2.yxyy() * Vec4::new(1.0, -1.0, -1.0, 0.0)));
    Mat3A::from_cols(
        Vec3A::from_vec4(c0),
        Vec3A::from_vec4(c1),
        Vec3A::from_vec4(c2),
    )
}

impl Mul<Vqv> for Vqv {
    type Output = Self;

    /// Composes `self * rhs` (`parent * local`), keeping the non-negative-scale fast path
    /// inlined in SIMD registers and outlining the negative-scale reflection fallback.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn mul(self, rhs: Self) -> Self {
        let scale = self.scale * rhs.scale;
        let (rotation, translation) = if self.scale.min(rhs.scale).cmplt(Vec3A::ZERO).any() {
            vqv_mul_negative_scale_slow(
                self.rotation,
                self.translation,
                self.scale,
                rhs.rotation,
                rhs.translation,
                rhs.scale,
                scale,
            )
        } else {
            (
                quat_mul_fast(self.rotation, rhs.rotation),
                quat_rotate_add_fast(
                    self.rotation,
                    self.scale * rhs.translation,
                    self.translation,
                ),
            )
        };
        Self {
            rotation,
            translation,
            scale,
        }
    }
}

impl Mul<Vec3A> for Vqv {
    type Output = Vec3A;
    #[inline]
    fn mul(self, rhs: Vec3A) -> Vec3A {
        self.transform_point3a(rhs)
    }
}

impl From<Pose3A> for Vqv {
    #[inline]
    fn from(p: Pose3A) -> Self {
        Self::from_parts_a(p.translation, p.rotation, Vec3A::ONE)
    }
}

impl From<Pose3> for Vqv {
    #[inline]
    fn from(p: Pose3) -> Self {
        Self::from_parts(p.translation, p.rotation, Vec3::ONE)
    }
}

impl From<Vqs> for Vqv {
    #[inline]
    fn from(v: Vqs) -> Self {
        Self::from_parts_a(v.translation_a(), v.rotation, Vec3A::splat(v.scale()))
    }
}

impl_vqv_shared_traits!(Vqv, VqvPod, f32, Quat, Vec3, Affine3A, Mat4, 1.0e-5);

/// Zero-copy `bytemuck::Pod` wire representation of a [`DVqv`] (`DQvv`) transform (`96` bytes, zero padding).
#[must_use]
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DVqvPod {
    /// Double-precision rotation quaternion `[x, y, z, w]`.
    pub rotation: DQuat,
    /// Double-precision translation `[tx, ty, tz, 0.0]`.
    pub translation: DVec4,
    /// Double-precision non-uniform scale `[sx, sy, sz, 0.0]`.
    pub scale: DVec4,
}

/// Legacy ACL alias for [`DVqvPod`].
pub type DQvvPod = DVqvPod;

/// Double-precision 3D non-uniform scale transform (`DVqv` / `DQvv`), matching `rtm/vqvd.h`.
#[must_use]
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DVqv {
    /// Unit quaternion rotation (`f64`).
    pub rotation: DQuat,
    /// 3D translation (`f64`).
    pub translation: DVec3,
    /// 3D non-uniform scale (`f64`).
    pub scale: DVec3,
}

/// Legacy RTM / ACL alias (`DQvv` == `DVqv`).
pub type DQvv = DVqv;

impl DVqv {
    /// Identity `DVqv` (`f64`).
    pub const IDENTITY: Self = Self {
        rotation: DQuat::IDENTITY,
        translation: DVec3::ZERO,
        scale: DVec3::ONE,
    };

    /// Creates a `DVqv` from translation, rotation, and non-uniform scale.
    #[inline]
    pub const fn from_parts(translation: DVec3, rotation: DQuat, scale: DVec3) -> Self {
        Self {
            rotation,
            translation,
            scale,
        }
    }

    /// Alias for [`DVqv::from_parts`].
    #[inline]
    pub const fn new(translation: DVec3, rotation: DQuat, scale: DVec3) -> Self {
        Self::from_parts(translation, rotation, scale)
    }

    /// Creates a pure rotation `DVqv`.
    #[inline]
    pub const fn from_rotation(rotation: DQuat) -> Self {
        Self::from_parts(DVec3::ZERO, rotation, DVec3::ONE)
    }

    /// Creates a pure translation `DVqv`.
    #[inline]
    pub const fn from_translation(translation: DVec3) -> Self {
        Self::from_parts(translation, DQuat::IDENTITY, DVec3::ONE)
    }

    /// Creates a pure non-uniform scale `DVqv`.
    #[inline]
    pub const fn from_scale(scale: DVec3) -> Self {
        Self::from_parts(DVec3::ZERO, DQuat::IDENTITY, scale)
    }

    /// Returns the rotation component (`DQuat`).
    #[inline]
    #[must_use]
    pub const fn rotation(self) -> DQuat {
        self.rotation
    }

    /// Decomposes a pure-rotation `3x3` `DMat3` into a `DVqv` (`rtm::vqv_from_matrix(matrix3x3d)`),
    /// returning `DQuat::IDENTITY` if any basis axis is zero.
    #[inline]
    pub fn from_mat3(mat: DMat3) -> Self {
        Self::from_parts(DVec3::ZERO, DQuat::from_mat3_rtm(mat), DVec3::ONE)
    }

    /// Decomposes a `3x4` `DAffine3` into a `DVqv` using RTM's zero-scale axis recovery and reflection fixup
    /// (`rtm::vqv_from_matrix(matrix3x4d)`).
    #[inline]
    pub fn from_affine(affine: DAffine3) -> Self {
        let translation = affine.translation;
        let axes_in = [
            affine.matrix3.x_axis,
            affine.matrix3.y_axis,
            affine.matrix3.z_axis,
        ];
        let mut scales = [
            axes_in[0].length(),
            axes_in[1].length(),
            axes_in[2].length(),
        ];

        let (i0, i1, i2) = sort3_desc(scales);
        let zero_thresh = 1.0e-8_f64;
        let mut largest_scale = scales[i0];
        if largest_scale < zero_thresh {
            return Self::from_parts(translation, DQuat::IDENTITY, DVec3::from_array(scales));
        }

        let mut ax0 = axes_in[i0] / largest_scale;
        let (mut ax1, mut s1) = (axes_in[i1], scales[i1]);
        if s1 < zero_thresh {
            let orth = if ax0.y.abs() >= f64::from(1.0_f32 - 1.0e-8_f32) {
                DVec3::Z
            } else {
                DVec3::Y
            };
            ax1 = ax0.cross(orth);
            s1 = ax1.length();
        }
        ax1 /= s1;

        let (mut ax2, mut s2) = (axes_in[i2], scales[i2]);
        if s2 < zero_thresh {
            ax2 = ax0.cross(ax1);
            s2 = ax2.length();
        }
        ax2 /= s2;

        let mut rot_axes = [DVec3::ZERO; 3];
        rot_axes[i0] = ax0;
        rot_axes[i1] = ax1;
        rot_axes[i2] = ax2;

        let rot_mat = DMat3::from_cols(rot_axes[0], rot_axes[1], rot_axes[2]);
        if rot_mat.determinant() < 0.0 {
            ax0 = -ax0;
            largest_scale = -largest_scale;
            rot_axes[i0] = ax0;
            scales[i0] = largest_scale;
        }
        let final_rot = DMat3::from_cols(rot_axes[0], rot_axes[1], rot_axes[2]);
        Self::from_parts(
            translation,
            DQuat::from_mat3_rtm(final_rot),
            DVec3::from_array(scales),
        )
    }

    /// Decomposes a `4x4` `DMat4` into a `DVqv`.
    #[inline]
    pub fn from_mat4(mat: DMat4) -> Self {
        let (scale, rotation, translation) = mat.to_scale_rotation_translation();
        Self::from_parts(translation, rotation, scale)
    }

    /// Converts to a zero-padding [`DVqvPod`].
    #[inline]
    pub fn to_pod(self) -> DVqvPod {
        DVqvPod {
            rotation: self.rotation,
            translation: self.translation.extend(0.0),
            scale: self.scale.extend(0.0),
        }
    }

    /// Reconstructs a `DVqv` from a [`DVqvPod`].
    #[inline]
    pub fn from_pod(pod: DVqvPod) -> Self {
        Self::from_parts(
            pod.translation.truncate(),
            pod.rotation,
            pod.scale.truncate(),
        )
    }

    /// Transforms a 3D point (`rotation * (scale * point) + translation`).
    #[inline]
    #[must_use]
    pub fn transform_point3(self, point: DVec3) -> DVec3 {
        self.rotation * (self.scale * point) + self.translation
    }

    /// Transforms a 3D point ignoring scale (`rotation * point + translation`, `rtm::vqv_mul_point3_no_scale`).
    #[inline]
    #[must_use]
    pub fn transform_point3_no_scale(self, point: DVec3) -> DVec3 {
        self.rotation * point + self.translation
    }

    /// Returns a copy with updated rotation (`rtm::vqv_set`).
    #[inline]
    pub fn with_rotation(mut self, rotation: DQuat) -> Self {
        self.rotation = rotation;
        self
    }

    /// Returns a copy with updated translation.
    #[inline]
    pub fn with_translation(mut self, translation: DVec3) -> Self {
        self.translation = translation;
        self
    }

    /// Returns a copy with updated non-uniform scale.
    #[inline]
    pub fn with_scale(mut self, scale: DVec3) -> Self {
        self.scale = scale;
        self
    }

    /// Transforms a 3D direction vector (`rotation * (scale * vector)`).
    #[inline]
    #[must_use]
    pub fn transform_vector3(self, vector: DVec3) -> DVec3 {
        self.rotation * (self.scale * vector)
    }

    /// Transforms a 3D point by the **exact** inverse of `self` (`rtm::vqv_inverse_mul_point3`).
    #[inline]
    #[must_use]
    pub fn inverse_transform_point3(self, point: DVec3) -> DVec3 {
        self.inverse_transform_point3_or(point, DVec3::ONE, f64::MIN_POSITIVE)
    }

    /// Exact inverse point transformation with explicit zero-scale fallback and threshold.
    #[inline]
    #[must_use]
    pub fn inverse_transform_point3_or(
        self,
        point: DVec3,
        fallback_scale: DVec3,
        threshold: f64,
    ) -> DVec3 {
        let safe_scale = DVec3::select(
            self.scale.abs().cmple(DVec3::splat(threshold)),
            fallback_scale,
            self.scale,
        );
        (self.rotation.conjugate() * (point - self.translation)) / safe_scale
    }

    /// Fast-path composition of two `DVqv` transforms (`self * rhs` = `parent * child`) when both
    /// transforms are known to have non-negative scale (`scale >= 0`).
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn mul_positive_scale(self, rhs: Self) -> Self {
        Self {
            rotation: dquat_mul_fast(self.rotation, rhs.rotation),
            translation: dquat_rotate_add_fast(
                self.rotation,
                self.scale * rhs.translation,
                self.translation,
            ),
            scale: self.scale * rhs.scale,
        }
    }

    /// Composes two `DVqv` transforms (`self * rhs` = `parent * child`) ignoring scale, keeping `rhs.scale`
    /// (`rtm::vqv_mul_no_scale`).
    #[inline]
    pub fn mul_no_scale(self, rhs: Self) -> Self {
        Self {
            rotation: self.rotation * rhs.rotation,
            translation: self.translation + self.rotation * rhs.translation,
            scale: rhs.scale,
        }
    }

    /// Component-wise approximate `DVqv` inverse.
    #[inline]
    pub fn inverse(self) -> Self {
        self.inverse_or(DVec3::ONE, f64::MIN_POSITIVE)
    }

    /// Approximate `DVqv` inverse with explicit zero-scale fallback and threshold.
    #[inline]
    pub fn inverse_or(self, fallback_scale: DVec3, threshold: f64) -> Self {
        let inv_rot = self.rotation.conjugate();
        let safe_scale = DVec3::select(
            self.scale.abs().cmple(DVec3::splat(threshold)),
            fallback_scale,
            self.scale,
        );
        let inv_scale = safe_scale.recip();
        let inv_translation = -(inv_rot * (self.translation * inv_scale));
        Self {
            rotation: inv_rot,
            translation: inv_translation,
            scale: inv_scale,
        }
    }

    /// Re-normalizes the rotation quaternion.
    #[inline]
    pub fn normalize(self) -> Self {
        Self {
            rotation: crate::quat_ext::dquat_normalize(self.rotation),
            translation: self.translation,
            scale: self.scale,
        }
    }

    #[cold]
    #[inline(never)]
    fn inv_mul_negative_scale_slow(self, rhs: Self, translation: DVec3, scale: DVec3) -> Self {
        let rhs_m = rhs.to_affine().matrix3;
        let inv_self_m =
            DMat3::from_diagonal(self.scale.recip()) * DMat3::from_quat(self.rotation.conjugate());
        Self::from_parts(
            translation,
            dvqv_rotation_from_dmat3(inv_self_m * rhs_m, scale),
            scale,
        )
    }

    /// Computes `self^-1 * rhs` (`parent^-1 * child`, matching `rtm::vqv_mul_inverse(child, parent)`).
    #[inline]
    pub fn inv_mul(self, rhs: Self) -> Self {
        let scale = rhs.scale / self.scale;
        let translation =
            (self.rotation.conjugate() * (rhs.translation - self.translation)) / self.scale;
        if self.scale.min(rhs.scale).cmplt(DVec3::ZERO).any() {
            return self.inv_mul_negative_scale_slow(rhs, translation, scale);
        }
        Self::from_parts(translation, self.rotation.conjugate() * rhs.rotation, scale)
    }

    /// Computes `self^-1 * rhs` with zero-scale fallback on `self` (`rtm::vqv_mul_inverse` fallback overload).
    #[inline]
    pub fn inv_mul_or(self, rhs: Self, fallback_scale: DVec3, threshold: f64) -> Self {
        let safe_self = Self::from_parts(
            self.translation,
            self.rotation,
            DVec3::select(
                self.scale.abs().cmple(DVec3::splat(threshold)),
                fallback_scale,
                self.scale,
            ),
        );
        safe_self.inv_mul(rhs)
    }

    #[cold]
    #[inline(never)]
    fn mul_inv_negative_scale_slow(self, rhs: Self, scale: DVec3) -> DQuat {
        let self_m = self.to_affine().matrix3;
        let inv_rhs_m =
            DMat3::from_diagonal(rhs.scale.recip()) * DMat3::from_quat(rhs.rotation.conjugate());
        dvqv_rotation_from_dmat3(self_m * inv_rhs_m, scale)
    }

    /// Computes `self * rhs^-1` (matching `rtm::vqv_inverse_mul(rhs, self)`).
    #[inline]
    pub fn mul_inv(self, rhs: Self) -> Self {
        let scale = self.scale / rhs.scale;
        let rotation = if self.scale.min(rhs.scale).cmplt(DVec3::ZERO).any() {
            self.mul_inv_negative_scale_slow(rhs, scale)
        } else {
            self.rotation * rhs.rotation.conjugate()
        };
        let translation = self.translation - (rotation * (rhs.translation * scale));
        Self::from_parts(translation, rotation, scale)
    }

    /// Computes `self * rhs^-1` with zero-scale fallback on `rhs` (`rtm::vqv_inverse_mul` fallback overload).
    #[inline]
    pub fn mul_inv_or(self, rhs: Self, fallback_scale: DVec3, threshold: f64) -> Self {
        let safe_rhs = Self::from_parts(
            rhs.translation,
            rhs.rotation,
            DVec3::select(
                rhs.scale.abs().cmple(DVec3::splat(threshold)),
                fallback_scale,
                rhs.scale,
            ),
        );
        self.mul_inv(safe_rhs)
    }

    /// Rigid inverse ignoring scale, preserving `self.scale` (`rtm::vqv_inverse_no_scale`).
    #[inline]
    pub fn inverse_no_scale(self) -> Self {
        let inv_rot = self.rotation.conjugate();
        Self::from_parts(-(inv_rot * self.translation), inv_rot, self.scale)
    }

    /// Per-component linear interpolation (`nlerp` rotation + linear `translation` & `scale`).
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn lerp(self, end: Self, alpha: f64) -> Self {
        let rotation = self.rotation.nlerp_shortest(end.rotation, alpha);
        let a2 = wide::f64x2::splat(alpha);
        let st0 = wide::f64x2::from([self.translation.x, self.translation.y]);
        let et0 = wide::f64x2::from([end.translation.x, end.translation.y]);
        let st1 = wide::f64x2::from([self.translation.z, self.scale.x]);
        let et1 = wide::f64x2::from([end.translation.z, end.scale.x]);
        let ss1 = wide::f64x2::from([self.scale.y, self.scale.z]);
        let es1 = wide::f64x2::from([end.scale.y, end.scale.z]);
        let bt0 = fma_dvec2_wide(et0 - st0, a2, st0).to_array();
        let bt1 = fma_dvec2_wide(et1 - st1, a2, st1).to_array();
        let bs1 = fma_dvec2_wide(es1 - ss1, a2, ss1).to_array();
        Self {
            rotation,
            translation: DVec3::new(bt0[0], bt0[1], bt1[0]),
            scale: DVec3::new(bt1[1], bs1[0], bs1[1]),
        }
    }

    /// Linearly interpolates rotation (`nlerp`) and translation while keeping `self.scale`
    /// (`rtm::vqv_lerp_no_scale`).
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn lerp_no_scale(self, end: Self, alpha: f64) -> Self {
        let a3 = DVec3::splat(alpha);
        Self {
            rotation: self.rotation.nlerp_shortest(end.rotation, alpha),
            translation: fma_dvec3_vqv(end.translation - self.translation, a3, self.translation),
            scale: self.scale,
        }
    }

    /// Per-component spherical interpolation (`slerp` rotation, linear `translation`, and per-axis
    /// `eerp` `scale` with zero-crossing linear fallback, identical to `rtm::vqv_slerp`).
    #[inline]
    #[allow(clippy::float_cmp)]
    pub fn slerp(self, end: Self, alpha: f64) -> Self {
        let rotation = self.rotation.slerp(end.rotation, alpha);
        let translation = self.translation.lerp(end.translation, alpha);
        let alpha_fin = alpha.is_finite();
        let scales_fin = self.scale.is_finite() && end.scale.is_finite();
        let scale = if (alpha_fin && self.scale == end.scale) || (scales_fin && alpha == 0.0) {
            self.scale
        } else if scales_fin && alpha == 1.0 {
            end.scale
        } else {
            let lane = |s0: f64, s1: f64| -> f64 {
                if alpha_fin && s0 == s1 {
                    s0
                } else if (s0 > 0.0 && s1 > 0.0) || (s0 < 0.0 && s1 < 0.0) {
                    s0.eerp(s1, alpha)
                } else {
                    s0 + (s1 - s0) * alpha
                }
            };
            DVec3::new(
                lane(self.scale.x, end.scale.x),
                lane(self.scale.y, end.scale.y),
                lane(self.scale.z, end.scale.z),
            )
        };
        Self {
            rotation,
            translation,
            scale,
        }
    }

    /// Spherically interpolates rotation (`slerp`) and linearly interpolates translation while
    /// keeping `self.scale` (`rtm::vqv_slerp_no_scale`).
    #[inline]
    pub fn slerp_no_scale(self, end: Self, alpha: f64) -> Self {
        Self {
            rotation: self.rotation.slerp(end.rotation, alpha),
            translation: self.translation.lerp(end.translation, alpha),
            scale: self.scale,
        }
    }

    /// Returns `true` if all components are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.rotation.is_finite() && self.translation.is_finite() && self.scale.is_finite()
    }

    /// Converts to a `3x4` `glam::DAffine3`.
    #[inline]
    #[must_use]
    pub fn to_affine(self) -> DAffine3 {
        DAffine3::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    /// Converts directly to a `4x4` `glam::DMat4` using 128-bit `wide::f64x2` SIMD pairs
    /// without 256-bit cross-lane shuffle penalties or alignment stack spills.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub fn to_mat4(self) -> DMat4 {
        let (qx, qy, qz, qw) = (
            self.rotation.x,
            self.rotation.y,
            self.rotation.z,
            self.rotation.w,
        );
        let x2 = qx + qx;
        let y2 = qy + qy;
        let z2 = qz + qz;

        let sx2 = wide::f64x2::splat(self.scale.x);
        let sy2 = wide::f64x2::splat(self.scale.y);
        let sz2 = wide::f64x2::splat(self.scale.z);

        let c0_xy = (fma_dvec2_wide(
            wide::f64x2::from([qy, qx]),
            wide::f64x2::from([-y2, y2]),
            fma_dvec2_wide(
                wide::f64x2::from([qz, qw]),
                wide::f64x2::from([-z2, z2]),
                wide::f64x2::from([1.0, 0.0]),
            ),
        ) * sx2)
            .to_array();

        let c1_xy = (fma_dvec2_wide(
            wide::f64x2::from([qx, qx]),
            wide::f64x2::from([y2, -x2]),
            fma_dvec2_wide(
                wide::f64x2::from([qw, qz]),
                wide::f64x2::from([-z2, -z2]),
                wide::f64x2::from([0.0, 1.0]),
            ),
        ) * sy2)
            .to_array();

        let c2_xy_full = (fma_dvec2_wide(
            wide::f64x2::from([qx, qy]),
            wide::f64x2::from([z2, z2]),
            wide::f64x2::from([qw, qw]) * wide::f64x2::from([y2, -x2]),
        ) * sz2)
            .to_array();

        let cz_01 = (fma_dvec2_wide(
            wide::f64x2::from([qx, qy]),
            wide::f64x2::from([z2, z2]),
            wide::f64x2::from([qw, qw]) * wide::f64x2::from([-y2, x2]),
        ) * wide::f64x2::from([self.scale.x, self.scale.y]))
        .to_array();

        let cz_2 = fma_f64_vqv(qx, -x2, fma_f64_vqv(qy, -y2, 1.0)) * self.scale.z;

        DMat4::from_cols(
            DVec4::new(c0_xy[0], c0_xy[1], cz_01[0], 0.0),
            DVec4::new(c1_xy[0], c1_xy[1], cz_01[1], 0.0),
            DVec4::new(c2_xy_full[0], c2_xy_full[1], cz_2, 0.0),
            self.translation.extend(1.0),
        )
    }

    /// Fallibly evaluates a topologically sorted double-precision skeletal hierarchy (`parents[i] < i` for `i > 0`)
    /// into world-space `DVqv` poses and `4x4` `DMat4` skinning matrices.
    ///
    /// # Errors
    ///
    /// Returns [`HierarchyError::LengthMismatch`] if `parents.len() != locals.len()`,
    /// [`HierarchyError::OutputBufferTooSmall`] if `world_out.len() < locals.len()` or
    /// `skin_out.len() < locals.len()`, or [`HierarchyError::NonTopologicalParent`] if any
    /// non-root bone `b >= 1` has `parents[b] >= b`.
    #[inline]
    pub fn try_eval_hierarchy_to_mat4(
        parents: &[usize],
        locals: &[Self],
        world_out: &mut [Self],
        skin_out: &mut [DMat4],
        has_negative_scale: bool,
    ) -> Result<(), HierarchyError> {
        let n = locals.len();
        if parents.len() != n {
            return Err(HierarchyError::LengthMismatch {
                parents: parents.len(),
                locals: n,
            });
        }
        if world_out.len() < n || skin_out.len() < n {
            return Err(HierarchyError::OutputBufferTooSmall {
                required: n,
                world_out: world_out.len(),
                skin_out: skin_out.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let parents = &parents[..n];
        let locals = &locals[..n];
        let world_out = &mut world_out[..n];
        let skin_out = &mut skin_out[..n];
        world_out[0] = locals[0];
        skin_out[0] = locals[0].to_mat4();
        if has_negative_scale {
            for b in 1..n {
                let p = parents[b];
                if p >= b {
                    return Err(HierarchyError::NonTopologicalParent { bone: b, parent: p });
                }
                let w = world_out[p] * locals[b];
                world_out[b] = w;
                skin_out[b] = w.to_mat4();
            }
        } else {
            for b in 1..n {
                let p = parents[b];
                if p >= b {
                    return Err(HierarchyError::NonTopologicalParent { bone: b, parent: p });
                }
                let w = world_out[p].mul_positive_scale(locals[b]);
                world_out[b] = w;
                skin_out[b] = w.to_mat4();
            }
        }
        Ok(())
    }

    /// Fallibly evaluates a topologically sorted double-precision skeletal hierarchy (`parents[i] < i` for `i > 0`)
    /// into world-space `DVqv` poses without requiring `skin_out: &mut [DMat4]`.
    ///
    /// # Errors
    ///
    /// Returns [`HierarchyError`] on length mismatch, undersized `world_out`, or `parents[b] >= b`.
    #[inline]
    pub fn try_eval_hierarchy_world(
        parents: &[usize],
        locals: &[Self],
        world_out: &mut [Self],
        has_negative_scale: bool,
    ) -> Result<(), HierarchyError> {
        let n = locals.len();
        if parents.len() != n {
            return Err(HierarchyError::LengthMismatch {
                parents: parents.len(),
                locals: n,
            });
        }
        if world_out.len() < n {
            return Err(HierarchyError::OutputBufferTooSmall {
                required: n,
                world_out: world_out.len(),
                skin_out: n,
            });
        }
        if n == 0 {
            return Ok(());
        }
        let parents = &parents[..n];
        let locals = &locals[..n];
        let world_out = &mut world_out[..n];
        world_out[0] = locals[0];
        if has_negative_scale {
            for b in 1..n {
                let p = parents[b];
                if p >= b {
                    return Err(HierarchyError::NonTopologicalParent { bone: b, parent: p });
                }
                world_out[b] = world_out[p] * locals[b];
            }
        } else {
            for b in 1..n {
                let p = parents[b];
                if p >= b {
                    return Err(HierarchyError::NonTopologicalParent { bone: b, parent: p });
                }
                world_out[b] = world_out[p].mul_positive_scale(locals[b]);
            }
        }
        Ok(())
    }

    /// Evaluates a topologically sorted double-precision skeletal hierarchy (`parents[i] < i` for `i > 0`)
    /// into world-space `DVqv` poses without requiring `skin_out: &mut [DMat4]`.
    ///
    /// # Panics
    ///
    /// Panics if `parents.len() != locals.len()`, `world_out.len() < locals.len()`, or `parents[b] >= b`.
    #[inline]
    pub fn eval_hierarchy_world(
        parents: &[usize],
        locals: &[Self],
        world_out: &mut [Self],
        has_negative_scale: bool,
    ) {
        Self::try_eval_hierarchy_world(parents, locals, world_out, has_negative_scale)
            .expect("valid topological hierarchy and world_out buffer");
    }

    /// Evaluates a topologically sorted double-precision skeletal hierarchy (`parents[i] < i` for `i > 0`)
    /// into world-space `DVqv` poses and `4x4` `DMat4` skinning matrices (1:1 symmetric with [`Vqv::eval_hierarchy_to_mat4`]).
    ///
    /// # Panics
    ///
    /// Panics if `parents.len() != locals.len()`, if `world_out.len() < locals.len()` or
    /// `skin_out.len() < locals.len()`, or if `parents[b] >= b` for any bone `b >= 1`.
    #[inline]
    pub fn eval_hierarchy_to_mat4(
        parents: &[usize],
        locals: &[Self],
        world_out: &mut [Self],
        skin_out: &mut [DMat4],
        has_negative_scale: bool,
    ) {
        let n = locals.len();
        assert_eq!(
            parents.len(),
            n,
            "parents.len() must equal locals.len() in eval_hierarchy_to_mat4"
        );
        assert!(
            world_out.len() >= n && skin_out.len() >= n,
            "world_out and skin_out must have at least locals.len() elements"
        );
        if n == 0 {
            return;
        }
        let world_out = &mut world_out[..n];
        let skin_out = &mut skin_out[..n];
        world_out[0] = locals[0];
        skin_out[0] = world_out[0].to_mat4();
        if has_negative_scale {
            for b in 1..n {
                let (ancestors, cur) = world_out.split_at_mut(b);
                let w = ancestors[parents[b]] * locals[b];
                cur[0] = w;
                skin_out[b] = w.to_mat4();
            }
        } else {
            for b in 1..n {
                let (ancestors, cur) = world_out.split_at_mut(b);
                let w = ancestors[parents[b]].mul_positive_scale(locals[b]);
                cur[0] = w;
                skin_out[b] = w.to_mat4();
            }
        }
    }

    /// Explicitly narrows to single-precision [`Vqv`] (`f64 -> f32`).
    #[inline]
    pub fn as_vqv(self) -> Vqv {
        Vqv::from_parts(
            self.translation.as_vec3(),
            self.rotation.as_quat(),
            self.scale.as_vec3(),
        )
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn dvqv_mul_negative_scale_slow(
    lrx: f64,
    lry: f64,
    lrz: f64,
    lrw: f64,
    ltx: f64,
    lty: f64,
    ltz: f64,
    lsx: f64,
    lsy: f64,
    lsz: f64,
    rrx: f64,
    rry: f64,
    rrz: f64,
    rrw: f64,
    rtx: f64,
    rty: f64,
    rtz: f64,
    rsx: f64,
    rsy: f64,
    rsz: f64,
    out_rot_trans: &mut [f64; 7],
) {
    let lhs = DVqv {
        rotation: DQuat::from_xyzw(lrx, lry, lrz, lrw),
        translation: DVec3::new(ltx, lty, ltz),
        scale: DVec3::new(lsx, lsy, lsz),
    };
    let rhs = DVqv {
        rotation: DQuat::from_xyzw(rrx, rry, rrz, rrw),
        translation: DVec3::new(rtx, rty, rtz),
        scale: DVec3::new(rsx, rsy, rsz),
    };
    let scale = DVec3::new(lsx * rsx, lsy * rsy, lsz * rsz);
    let combined = lhs.to_affine() * rhs.to_affine();
    let rot = dvqv_rotation_from_dmat3(combined.matrix3, scale);
    out_rot_trans[0] = rot.x;
    out_rot_trans[1] = rot.y;
    out_rot_trans[2] = rot.z;
    out_rot_trans[3] = rot.w;
    out_rot_trans[4] = combined.translation.x;
    out_rot_trans[5] = combined.translation.y;
    out_rot_trans[6] = combined.translation.z;
}

#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn fma_dvec2_wide(a: wide::f64x2, b: wide::f64x2, c: wide::f64x2) -> wide::f64x2 {
    #[cfg(all(
        not(feature = "precise_math"),
        any(
            all(target_arch = "x86_64", target_feature = "fma"),
            target_arch = "aarch64"
        )
    ))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(all(
        not(feature = "precise_math"),
        any(
            all(target_arch = "x86_64", target_feature = "fma"),
            target_arch = "aarch64"
        )
    )))]
    {
        (a * b) + c
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn fma_f64_vqv(a: f64, b: f64, c: f64) -> f64 {
    crate::scalar::ScalarExt::mul_add_rtm(a, b, c)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn fma_dvec3_vqv(a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    #[cfg(all(
        not(feature = "precise_math"),
        any(
            all(target_arch = "x86_64", target_feature = "fma"),
            target_arch = "aarch64"
        )
    ))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(all(
        not(feature = "precise_math"),
        any(
            all(target_arch = "x86_64", target_feature = "fma"),
            target_arch = "aarch64"
        )
    )))]
    {
        (a * b) + c
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn dquat_mul_fast(lhs: DQuat, rhs: DQuat) -> DQuat {
    let (lx, ly, lz, lw) = (lhs.x, lhs.y, lhs.z, lhs.w);
    let rw = wide::f64x2::splat(rhs.w);
    let rx = wide::f64x2::splat(rhs.x);
    let ry = wide::f64x2::splat(rhs.y);
    let rz = wide::f64x2::splat(rhs.z);

    let mut xy = wide::f64x2::from([lx, ly]) * rw;
    let mut zw = wide::f64x2::from([lz, lw]) * rw;
    xy = fma_dvec2_wide(wide::f64x2::from([lw, lz]), rx, xy);
    zw = fma_dvec2_wide(wide::f64x2::from([-ly, -lx]), rx, zw);
    xy = fma_dvec2_wide(wide::f64x2::from([-lz, lw]), ry, xy);
    zw = fma_dvec2_wide(wide::f64x2::from([lx, -ly]), ry, zw);
    xy = fma_dvec2_wide(wide::f64x2::from([ly, -lx]), rz, xy);
    zw = fma_dvec2_wide(wide::f64x2::from([lw, -lz]), rz, zw);
    let r0 = xy.to_array();
    let r1 = zw.to_array();
    DQuat::from_xyzw(r0[0], r0[1], r1[0], r1[1])
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn dquat_rotate_add_fast(rot: DQuat, scaled_pt: DVec3, trans: DVec3) -> DVec3 {
    let (qx, qy, qz, qw) = (rot.x, rot.y, rot.z, rot.w);
    let (px, py, pz) = (scaled_pt.x, scaled_pt.y, scaled_pt.z);
    let t01 = fma_dvec2_wide(
        wide::f64x2::from([qy, qz]),
        wide::f64x2::from([pz, px]),
        -(wide::f64x2::from([qz, qx]) * wide::f64x2::from([py, pz])),
    );
    let t01_2 = t01 + t01;
    let [tx, ty] = t01_2.to_array();
    let tz = 2.0 * fma_f64_vqv(qx, py, -(qy * px));

    let base01 = fma_dvec2_wide(
        wide::f64x2::splat(qw),
        t01_2,
        wide::f64x2::from([trans.x, trans.y]) + wide::f64x2::from([px, py]),
    );
    let out01 = fma_dvec2_wide(
        wide::f64x2::from([qy, qz]),
        wide::f64x2::from([tz, tx]),
        fma_dvec2_wide(
            wide::f64x2::from([-qz, -qx]),
            wide::f64x2::from([ty, tz]),
            base01,
        ),
    )
    .to_array();
    let oz = fma_f64_vqv(
        qx,
        ty,
        fma_f64_vqv(-qy, tx, fma_f64_vqv(qw, tz, trans.z + pz)),
    );
    DVec3::new(out01[0], out01[1], oz)
}

impl Mul<DVqv> for DVqv {
    type Output = Self;

    #[inline(always)]
    #[allow(clippy::inline_always, clippy::cast_possible_wrap)]
    fn mul(self, rhs: Self) -> Self {
        let sign_or = self.scale.x.to_bits()
            | self.scale.y.to_bits()
            | self.scale.z.to_bits()
            | rhs.scale.x.to_bits()
            | rhs.scale.y.to_bits()
            | rhs.scale.z.to_bits();
        let s0 = wide::f64x2::from([self.scale.x, self.scale.y]);
        let r0 = wide::f64x2::from([rhs.scale.x, rhs.scale.y]);
        let sc0 = (s0 * r0).to_array();
        let scale = DVec3::new(sc0[0], sc0[1], self.scale.z * rhs.scale.z);
        if (sign_or as i64) < 0 {
            let mut slow = [0.0_f64; 7];
            dvqv_mul_negative_scale_slow(
                self.rotation.x,
                self.rotation.y,
                self.rotation.z,
                self.rotation.w,
                self.translation.x,
                self.translation.y,
                self.translation.z,
                self.scale.x,
                self.scale.y,
                self.scale.z,
                rhs.rotation.x,
                rhs.rotation.y,
                rhs.rotation.z,
                rhs.rotation.w,
                rhs.translation.x,
                rhs.translation.y,
                rhs.translation.z,
                rhs.scale.x,
                rhs.scale.y,
                rhs.scale.z,
                &mut slow,
            );
            return Self {
                rotation: DQuat::from_xyzw(slow[0], slow[1], slow[2], slow[3]),
                translation: DVec3::new(slow[4], slow[5], slow[6]),
                scale,
            };
        }
        let rt0 = (s0 * wide::f64x2::from([rhs.translation.x, rhs.translation.y])).to_array();
        let scaled_pt = DVec3::new(rt0[0], rt0[1], self.scale.z * rhs.translation.z);
        Self {
            rotation: dquat_mul_fast(self.rotation, rhs.rotation),
            translation: dquat_rotate_add_fast(self.rotation, scaled_pt, self.translation),
            scale,
        }
    }
}

impl From<DPose3> for DVqv {
    #[inline]
    fn from(p: DPose3) -> Self {
        Self::from_parts(p.translation, p.rotation, DVec3::ONE)
    }
}

impl From<DVqs> for DVqv {
    #[inline]
    fn from(v: DVqs) -> Self {
        Self::from_parts(v.translation(), v.rotation, DVec3::splat(v.scale()))
    }
}

impl From<Vqv> for DVqv {
    #[inline]
    fn from(v: Vqv) -> Self {
        v.as_dvqv()
    }
}

impl_vqv_shared_traits!(DVqv, DVqvPod, f64, DQuat, DVec3, DAffine3, DMat4, 1.0e-12);

#[inline]
fn vqv_rotation_from_mat3a(mat: Mat3A, scale: Vec3A) -> Quat {
    let norm3 = |v: Vec3A| -> Vec3A {
        let len_sq = v.length_squared();
        if len_sq > 0.0 {
            v / crate::scalar::sqrt_f32(len_sq)
        } else {
            v
        }
    };
    let m = Mat3A::from_cols(
        norm3(mat.x_axis) * 1.0_f32.copysign(scale.x),
        norm3(mat.y_axis) * 1.0_f32.copysign(scale.y),
        norm3(mat.z_axis) * 1.0_f32.copysign(scale.z),
    );
    Quat::from_mat3a_rtm(m)
}

#[inline]
fn dvqv_rotation_from_dmat3(mat: DMat3, scale: DVec3) -> DQuat {
    let norm3 = |v: DVec3| -> DVec3 {
        let len_sq = v.length_squared();
        if len_sq > 0.0 {
            v / crate::scalar::sqrt_f64(len_sq)
        } else {
            v
        }
    };
    let m = DMat3::from_cols(
        norm3(mat.x_axis) * 1.0_f64.copysign(scale.x),
        norm3(mat.y_axis) * 1.0_f64.copysign(scale.y),
        norm3(mat.z_axis) * 1.0_f64.copysign(scale.z),
    );
    DQuat::from_mat3_rtm(m)
}

#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn fma_vec3a_vqv(a: Vec3A, b: Vec3A, c: Vec3A) -> Vec3A {
    #[cfg(all(
        not(feature = "precise_math"),
        any(
            all(target_arch = "x86_64", target_feature = "fma"),
            target_arch = "aarch64"
        )
    ))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(all(
        not(feature = "precise_math"),
        any(
            all(target_arch = "x86_64", target_feature = "fma"),
            target_arch = "aarch64"
        )
    )))]
    {
        (a * b) + c
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn fma_vec4_vqv(a: Vec4, b: Vec4, c: Vec4) -> Vec4 {
    #[cfg(all(
        not(feature = "precise_math"),
        any(
            all(target_arch = "x86_64", target_feature = "fma"),
            target_arch = "aarch64"
        )
    ))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(all(
        not(feature = "precise_math"),
        any(
            all(target_arch = "x86_64", target_feature = "fma"),
            target_arch = "aarch64"
        )
    )))]
    {
        (a * b) + c
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn log_vec4_positive_rtm(input: Vec4) -> Vec4 {
    let is_denorm = input.cmplt(Vec4::splat(f32::MIN_POSITIVE));
    let x = Vec4::select(is_denorm, input * 8_388_608.0, input);
    let exp_off = Vec4::select(is_denorm, Vec4::splat(23.0), Vec4::ZERO);
    let xi: wide::u32x4 = bytemuck::cast(x);
    let e_i: wide::i32x4 =
        bytemuck::cast::<wide::u32x4, wide::i32x4>(xi >> 23) - wide::i32x4::splat(126);
    let mut exponent: Vec4 = bytemuck::cast(e_i.round_float());
    exponent -= exp_off;
    let mantissa: Vec4 =
        bytemuck::cast((xi & wide::u32x4::splat(0x007F_FFFF)) | wide::u32x4::splat(0x3F00_0000));
    let is_small = mantissa.cmplt(Vec4::splat(core::f32::consts::FRAC_1_SQRT_2));
    exponent -= Vec4::select(is_small, Vec4::ONE, Vec4::ZERO);
    let m = (mantissa - Vec4::ONE) + Vec4::select(is_small, mantissa, Vec4::ZERO);
    let m2 = m * m;
    let mut r = fma_vec4_vqv(m, Vec4::splat(7.037_683_6e-2), Vec4::splat(-1.151_461e-1));
    r = fma_vec4_vqv(r, m, Vec4::splat(1.167_699_9e-1));
    r = fma_vec4_vqv(r, m, Vec4::splat(-1.242_014_1e-1));
    r = fma_vec4_vqv(r, m, Vec4::splat(1.424_932_3e-1));
    r = fma_vec4_vqv(r, m, Vec4::splat(-1.666_805_8e-1));
    r = fma_vec4_vqv(r, m, Vec4::splat(2.000_071_5e-1));
    r = fma_vec4_vqv(r, m, Vec4::splat(-2.499_999_4e-1));
    r = fma_vec4_vqv(r, m, Vec4::splat(3.333_333e-1));
    r = (r * m) * m2;
    r = fma_vec4_vqv(exponent, Vec4::splat(-2.121_944_4e-4), r);
    r = fma_vec4_vqv(m2, Vec4::splat(-0.5), r);
    r += m;
    fma_vec4_vqv(exponent, Vec4::splat(f32::from_bits(0x3F31_8000)), r)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn exp_vec4_rtm(input: Vec4) -> Vec4 {
    let x = input.clamp(Vec4::splat(-104.0), Vec4::splat(89.0));
    let bias = Vec4::splat(12_582_912.0);
    let biased_n = fma_vec4_vqv(x, Vec4::splat(core::f32::consts::LOG2_E), bias);
    let n = biased_n - bias;
    let n_i = bytemuck::cast::<Vec4, wide::i32x4>(biased_n) - wide::i32x4::splat(0x4B40_0000);
    let mut r = x - (n * f32::from_bits(0x3F31_8000));
    r -= n * (-2.121_944_4e-4);
    let r2 = r * r;
    let mut p = fma_vec4_vqv(r, Vec4::splat(1.987_569_2e-4), Vec4::splat(1.398_2e-3));
    p = fma_vec4_vqv(p, r, Vec4::splat(8.333_452e-3));
    p = fma_vec4_vqv(p, r, Vec4::splat(4.166_579_6e-2));
    p = fma_vec4_vqv(p, r, Vec4::splat(1.666_666_6e-1));
    p = fma_vec4_vqv(p, r, Vec4::splat(0.5));
    p = fma_vec4_vqv(p, r2, r) + Vec4::ONE;
    let n0 = n_i >> 1;
    let n1 = n_i - n0;
    let b127 = wide::i32x4::splat(127);
    let p0: Vec4 = bytemuck::cast((n0 + b127) << 23);
    let p1: Vec4 = bytemuck::cast((n1 + b127) << 23);
    (p * p0) * p1
}

#[cold]
#[inline(never)]
#[allow(clippy::float_cmp)]
fn vqv_slerp_scale_nonfinite_fallback(s0: Vec3A, s1: Vec3A, alpha: f32) -> Vec3A {
    let alpha_fin = alpha.is_finite();
    let lane = |a: f32, b: f32| -> f32 {
        if alpha_fin && a == b {
            a
        } else if (a > 0.0 && b > 0.0) || (a < 0.0 && b < 0.0) {
            a.eerp(b, alpha)
        } else {
            a + (b - a) * alpha
        }
    };
    Vec3A::new(lane(s0.x, s1.x), lane(s0.y, s1.y), lane(s0.z, s1.z))
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::float_cmp,
    clippy::needless_bitwise_bool
)]
fn vqv_slerp_scale_simd(s0: Vec3A, s1: Vec3A, alpha: f32) -> Vec3A {
    let s0_4 = s0.extend(1.0);
    let s1_4 = s1.extend(1.0);
    let all_fin = ((s0_4 + s1_4) * (alpha * 0.0)).cmpeq(Vec4::ZERO).all();
    if !all_fin {
        return vqv_slerp_scale_nonfinite_fallback(s0, s1, alpha);
    }
    if (alpha == 0.0) | (alpha == 1.0) {
        return if alpha == 0.0 { s0 } else { s1 };
    }
    let both_pos = s0_4.cmpgt(Vec4::ZERO) & s1_4.cmpgt(Vec4::ZERO);
    let both_neg = s0_4.cmplt(Vec4::ZERO) & s1_4.cmplt(Vec4::ZERO);
    let same_sign = both_pos | both_neg;
    let safe_s0: wide::f32x4 = bytemuck::cast(Vec4::select(same_sign, s0_4, Vec4::ONE));
    let safe_s1: wide::f32x4 = bytemuck::cast(Vec4::select(same_sign, s1_4, Vec4::ONE));
    let ratio: Vec4 = bytemuck::cast(safe_s1 / safe_s0);
    let eerp4 = s0_4 * exp_vec4_rtm(log_vec4_positive_rtm(ratio) * alpha);
    let lerp4 = fma_vec4_vqv(s1_4 - s0_4, Vec4::splat(alpha), s0_4);
    let blended = Vec4::select(same_sign, eerp4, lerp4);
    Vec3A::from_vec4(Vec4::select(s0_4.cmpeq(s1_4), s0_4, blended))
}
