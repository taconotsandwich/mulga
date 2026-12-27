//! 3D similarity group transforms (`Vqs` & `DVqs`: rotation + translation + uniform scale in `.w`),
//! matching `rtm/vqsf.h` & `rtm/vqsd.h` behavioral semantics with `glam` multiplication conventions.

use approx::{AbsDiffEq, RelativeEq, UlpsEq};
use bytemuck::{Pod, Zeroable};
use core::ops::{Mul, MulAssign};
use glam::{
    Affine3A, DAffine3, DMat3, DMat4, DQuat, DVec3, DVec4, Mat3A, Mat4, Quat, Vec3, Vec3A, Vec4,
};
use glamx::{DPose3, Pose3, Pose3A};

use crate::quat_ext::{DQuatExt, QuatExt};
use crate::scalar::ScalarExt;

#[inline]
pub(crate) fn sort3_desc<T: PartialOrd + Copy>(s: [T; 3]) -> (usize, usize, usize) {
    if s[0] >= s[1] {
        if s[1] >= s[2] {
            (0, 1, 2)
        } else if s[0] >= s[2] {
            (0, 2, 1)
        } else {
            (2, 0, 1)
        }
    } else if s[0] >= s[2] {
        (1, 0, 2)
    } else if s[1] >= s[2] {
        (1, 2, 0)
    } else {
        (2, 1, 0)
    }
}

macro_rules! impl_vqs_shared_traits {
    ($Name:ident, $Float:ty, $Quat:ty, $Vec3:ty, $Affine:ty, $Mat4:ty, $eps:expr) => {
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
                    && self
                        .translation_scale
                        .abs_diff_eq(other.translation_scale, epsilon)
            }
        }

        impl RelativeEq for $Name {
            fn default_max_relative() -> $Float {
                $eps
            }
            fn relative_eq(&self, other: &Self, epsilon: $Float, max_relative: $Float) -> bool {
                let tol = epsilon.max(max_relative);
                self.rotation.are_same_orientation(other.rotation, tol)
                    && self.translation_scale.relative_eq(
                        &other.translation_scale,
                        epsilon,
                        max_relative,
                    )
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
                        .translation_scale
                        .ulps_eq(&other.translation_scale, epsilon, max_ulps)
            }
        }
    };
}

/// A 2-register single-precision similarity transform (`rotation` + `translation` in `.xyz` + uniform `scale` in `.w`).
///
/// Forms an exact mathematical group (`Vqs * Vqs` is associative and `Vqs::inverse` is exact for non-zero scale).
#[repr(C)]
#[must_use]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Vqs {
    /// Unit quaternion rotation.
    pub rotation: Quat,
    /// Translation in `[x, y, z]` and uniform scale in `[w]`.
    pub translation_scale: Vec4,
}

impl Vqs {
    /// Identity similarity transform (`rotation = Quat::IDENTITY`, `translation = 0`, `scale = 1.0`).
    pub const IDENTITY: Self = Self {
        rotation: Quat::IDENTITY,
        translation_scale: Vec4::W,
    };

    /// Creates a `Vqs` from translation, rotation, and uniform scale.
    #[inline]
    pub fn from_parts(translation: Vec3, rotation: Quat, scale: f32) -> Self {
        Self {
            rotation,
            translation_scale: translation.extend(scale),
        }
    }

    /// Creates a `Vqs` from `Vec3A` translation, rotation, and uniform scale.
    #[inline]
    pub fn from_parts_a(translation: Vec3A, rotation: Quat, scale: f32) -> Self {
        Self {
            rotation,
            translation_scale: translation.extend(scale),
        }
    }

    /// Alias for [`Vqs::from_parts`].
    #[inline]
    pub fn new(translation: Vec3, rotation: Quat, scale: f32) -> Self {
        Self::from_parts(translation, rotation, scale)
    }

    /// Creates a pure rotation `Vqs` (`scale = 1.0`).
    #[inline]
    pub fn from_rotation(rotation: Quat) -> Self {
        Self::from_parts(Vec3::ZERO, rotation, 1.0)
    }

    /// Creates a pure translation `Vqs` (`scale = 1.0`).
    #[inline]
    pub fn from_translation(translation: Vec3) -> Self {
        Self::from_parts(translation, Quat::IDENTITY, 1.0)
    }

    /// Creates a pure uniform-scale `Vqs`.
    #[inline]
    pub fn from_scale(scale: f32) -> Self {
        Self::from_parts(Vec3::ZERO, Quat::IDENTITY, scale)
    }

    /// Decomposes a pure-rotation `3x3` `Mat3A` into a `Vqs` (`translation = 0`, `scale = 1`, `rtm::vqs_from_matrix`),
    /// returning `Quat::IDENTITY` if any basis axis is zero.
    #[inline]
    pub fn from_mat3a(mat: Mat3A) -> Self {
        Self::from_parts(Vec3::ZERO, Quat::from_mat3a_rtm(mat), 1.0)
    }

    /// Decomposes a `3x4` `Affine3A` into a `Vqs`, recovering zero-scale axes and negative uniform scale
    /// identically to `rtm::vqs_from_matrix(matrix3x4f)`.
    #[inline]
    pub fn from_affine(affine: Affine3A) -> Self {
        let translation = Vec3::from(affine.translation);
        let axes_in = [
            affine.matrix3.x_axis,
            affine.matrix3.y_axis,
            affine.matrix3.z_axis,
        ];
        let scales = [
            axes_in[0].length(),
            axes_in[1].length(),
            axes_in[2].length(),
        ];

        let (i0, i1, i2) = sort3_desc(scales);
        let zero_thresh = 1.0e-8_f32;
        let mut largest_scale = scales[i0];
        if largest_scale < zero_thresh {
            return Self::from_parts(translation, Quat::IDENTITY, largest_scale);
        }

        let ax0 = axes_in[i0] / largest_scale;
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

        let mut rot_mat = Mat3A::from_cols(rot_axes[0], rot_axes[1], rot_axes[2]);
        if rot_mat.determinant() < 0.0 {
            rot_mat.x_axis = -rot_mat.x_axis;
            rot_mat.y_axis = -rot_mat.y_axis;
            rot_mat.z_axis = -rot_mat.z_axis;
            largest_scale = -largest_scale;
        }
        Self::from_parts(translation, Quat::from_mat3a_rtm(rot_mat), largest_scale)
    }

    /// Rigid inverse ignoring scale, preserving `self.scale()` (`rtm::vqs_inverse_no_scale`).
    #[inline]
    pub fn inverse_no_scale(self) -> Self {
        let inv_rot = self.rotation.conjugate();
        let inv_t = -(inv_rot * self.translation_a());
        Self::from_parts_a(inv_t, inv_rot, self.scale())
    }

    /// Returns the rotation component (`Quat`).
    #[inline]
    #[must_use]
    pub const fn rotation(self) -> Quat {
        self.rotation
    }

    /// Returns the translation component as `Vec3`.
    #[inline]
    #[must_use]
    pub fn translation(self) -> Vec3 {
        self.translation_scale.truncate()
    }

    /// Returns the translation component as SIMD-aligned `Vec3A`.
    #[inline]
    #[must_use]
    pub fn translation_a(self) -> Vec3A {
        Vec3A::from_vec4(self.translation_scale)
    }

    /// Returns the uniform scalar scale stored in `.w`.
    #[inline]
    #[must_use]
    pub fn scale(self) -> f32 {
        self.translation_scale.w
    }

    /// Returns a copy with updated uniform scale.
    #[inline]
    pub fn with_scale(mut self, scale: f32) -> Self {
        self.translation_scale.w = scale;
        self
    }

    /// Returns a copy with updated rotation (`rtm::vqs_set`).
    #[inline]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    /// Returns a copy with updated translation.
    #[inline]
    pub fn with_translation(self, translation: Vec3) -> Self {
        Self {
            rotation: self.rotation,
            translation_scale: translation.extend(self.translation_scale.w),
        }
    }

    /// Transforms a 3D point (`rotation * (scale * point) + translation`).
    #[inline]
    #[must_use]
    pub fn transform_point3(self, point: Vec3) -> Vec3 {
        Vec3::from(self.transform_point3a(Vec3A::from(point)))
    }

    /// Transforms a SIMD-aligned 3D point (`rotation * (scale * point) + translation`).
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub fn transform_point3a(self, point: Vec3A) -> Vec3A {
        use glam::Vec4Swizzles;
        let s = Vec3A::from_vec4(self.translation_scale.wwww());
        crate::vqv::quat_rotate_add_fast(self.rotation, point * s, self.translation_a())
    }

    /// Transforms a 3D point ignoring scale (`rotation * point + translation`).
    #[inline]
    #[must_use]
    pub fn transform_point3_no_scale(self, point: Vec3) -> Vec3 {
        self.rotation * point + self.translation()
    }

    /// Transforms a 3D direction vector (`rotation * (scale * vector)`, ignoring translation).
    #[inline]
    #[must_use]
    pub fn transform_vector3(self, vector: Vec3) -> Vec3 {
        self.rotation * (vector * self.scale())
    }

    /// Transforms a SIMD-aligned 3D direction vector.
    #[inline]
    #[must_use]
    pub fn transform_vector3a(self, vector: Vec3A) -> Vec3A {
        self.rotation * (vector * self.scale())
    }

    /// Composes two `Vqs` transforms (`self * rhs` = `parent * child`) ignoring scale, preserving `rhs.scale()`
    /// (matching `rtm::vqs_mul_no_scale(child, parent)`).
    #[inline]
    pub fn mul_no_scale(self, rhs: Self) -> Self {
        let rotation = self.rotation * rhs.rotation;
        let translation = self.translation_a() + self.rotation * rhs.translation_a();
        Self::from_parts_a(translation, rotation, rhs.scale())
    }

    /// Exact group inverse, falling back to `1.0` if `|scale| <= f32::MIN_POSITIVE`.
    #[inline]
    pub fn inverse(self) -> Self {
        self.inverse_or(1.0, f32::MIN_POSITIVE)
    }

    /// Exact group inverse with explicit zero-scale fallback and threshold (`rtm::vqs_inverse`).
    #[inline]
    pub fn inverse_or(self, fallback_scale: f32, threshold: f32) -> Self {
        let inv_rot = self.rotation.conjugate();
        let s = self.scale();
        let safe_s = if s.abs() <= threshold {
            fallback_scale
        } else {
            s
        };
        let inv_s = 1.0 / safe_s;
        let inv_t = -(inv_rot * (self.translation_a() * inv_s));
        Self::from_parts_a(inv_t, inv_rot, inv_s)
    }

    /// Transforms a 3D point by the exact inverse of `self`.
    #[inline]
    #[must_use]
    pub fn inverse_transform_point3(self, point: Vec3) -> Vec3 {
        let s = self.scale();
        let inv_s = if s.abs() <= f32::MIN_POSITIVE {
            1.0
        } else {
            1.0 / s
        };
        (self.rotation.conjugate() * (point - self.translation())) * inv_s
    }

    /// Re-normalizes the rotation quaternion.
    #[inline]
    pub fn normalize(self) -> Self {
        Self {
            rotation: self.rotation.normalize(),
            translation_scale: self.translation_scale,
        }
    }

    /// Per-component linear interpolation (`nlerp` rotation + linear `translation` and linear `scale`,
    /// identical to `rtm::vqs_lerp`). Use [`Vqs::slerp`] for exponential (`eerp`) scale interpolation.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn lerp(self, end: Self, alpha: f32) -> Self {
        let a4 = Vec4::splat(alpha);
        Self {
            rotation: self.rotation.nlerp_shortest(end.rotation, alpha),
            translation_scale: crate::vqv::fma_vec4_vqv(
                end.translation_scale - self.translation_scale,
                a4,
                self.translation_scale,
            ),
        }
    }

    /// Linearly interpolates rotation (`nlerp`) and translation while keeping `self.scale()`
    /// (`rtm::vqs_lerp_no_scale`).
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn lerp_no_scale(self, end: Self, alpha: f32) -> Self {
        use glam::BVec4A;
        let bl = self.lerp(end, alpha);
        Self {
            rotation: bl.rotation,
            translation_scale: Vec4::select(
                BVec4A::new(true, true, true, false),
                bl.translation_scale,
                self.translation_scale,
            ),
        }
    }

    /// Spherical interpolation (`slerp` rotation, linear translation, and `eerp` scale with
    /// zero-crossing linear fallback, identical to `rtm::vqs_slerp`).
    #[inline]
    #[allow(clippy::float_cmp)]
    pub fn slerp(self, end: Self, alpha: f32) -> Self {
        let rotation = self.rotation.slerp_rtm(end.rotation, alpha);
        let mut ts = self.translation_scale.lerp(end.translation_scale, alpha);
        let s0 = self.scale();
        let s1 = end.scale();
        if !(alpha.is_finite() && s0 == s1) && ((s0 > 0.0 && s1 > 0.0) || (s0 < 0.0 && s1 < 0.0)) {
            ts.w = s0.eerp(s1, alpha);
        }
        Self {
            rotation,
            translation_scale: ts,
        }
    }

    /// Spherically interpolates rotation (`slerp`) and linearly interpolates translation while
    /// keeping `self.scale()` (`rtm::vqs_slerp_no_scale`).
    #[inline]
    pub fn slerp_no_scale(self, end: Self, alpha: f32) -> Self {
        Self {
            rotation: self.rotation.slerp_rtm(end.rotation, alpha),
            translation_scale: self
                .translation()
                .lerp(end.translation(), alpha)
                .extend(self.scale()),
        }
    }

    /// Returns `true` if all components are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.rotation.is_finite() && self.translation_scale.is_finite()
    }

    /// Converts to a `3x4` `glam::Affine3A`.
    #[inline]
    #[must_use]
    pub fn to_affine(self) -> Affine3A {
        Affine3A::from_scale_rotation_translation(
            Vec3::splat(self.scale()),
            self.rotation,
            self.translation(),
        )
    }

    /// Converts to a `4x4` `glam::Mat4`.
    #[inline]
    #[must_use]
    pub fn to_mat4(self) -> Mat4 {
        Mat4::from(self.to_affine())
    }

    /// Casts to double-precision [`DVqs`].
    #[inline]
    pub fn as_dvqs(self) -> DVqs {
        DVqs {
            rotation: self.rotation.as_dquat(),
            translation_scale: self.translation_scale.as_dvec4(),
        }
    }
}

impl Mul<Vqs> for Vqs {
    type Output = Self;
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn mul(self, rhs: Self) -> Self {
        use glam::{BVec4A, Vec3Swizzles, Vec4Swizzles};
        let rotation = crate::vqv::quat_mul_fast(self.rotation, rhs.rotation);
        let self_s = Vec3A::from_vec4(self.translation_scale.wwww());
        let trans = crate::vqv::quat_rotate_add_fast(
            self.rotation,
            rhs.translation_a() * self_s,
            self.translation_a(),
        );
        let scale4 = self.translation_scale * rhs.translation_scale;
        Self {
            rotation,
            translation_scale: Vec4::select(
                BVec4A::new(true, true, true, false),
                trans.xyzx(),
                scale4,
            ),
        }
    }
}

impl Mul<Vec3A> for Vqs {
    type Output = Vec3A;
    #[inline]
    fn mul(self, rhs: Vec3A) -> Vec3A {
        self.transform_point3a(rhs)
    }
}

impl From<Pose3A> for Vqs {
    #[inline]
    fn from(p: Pose3A) -> Self {
        Self::from_parts_a(p.translation, p.rotation, 1.0)
    }
}

impl From<Pose3> for Vqs {
    #[inline]
    fn from(p: Pose3) -> Self {
        Self::from_parts(p.translation, p.rotation, 1.0)
    }
}

impl_vqs_shared_traits!(Vqs, f32, Quat, Vec3, Affine3A, Mat4, 1.0e-6);

/// A double-precision 3D similarity group transform (`rotation` + `translation` in `.xyz` + uniform `scale` in `.w`).
#[repr(C)]
#[must_use]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DVqs {
    /// Unit quaternion rotation (`f64`).
    pub rotation: DQuat,
    /// Translation in `[x, y, z]` and uniform scale in `[w]` (`f64`).
    pub translation_scale: DVec4,
}

impl DVqs {
    /// Identity similarity transform (`f64`).
    pub const IDENTITY: Self = Self {
        rotation: DQuat::IDENTITY,
        translation_scale: DVec4::W,
    };

    /// Creates a `DVqs` from translation, rotation, and uniform scale.
    #[inline]
    pub fn from_parts(translation: DVec3, rotation: DQuat, scale: f64) -> Self {
        Self {
            rotation,
            translation_scale: translation.extend(scale),
        }
    }

    /// Alias for [`DVqs::from_parts`].
    #[inline]
    pub fn new(translation: DVec3, rotation: DQuat, scale: f64) -> Self {
        Self::from_parts(translation, rotation, scale)
    }

    /// Creates a pure rotation `DVqs` (`scale = 1.0`).
    #[inline]
    pub fn from_rotation(rotation: DQuat) -> Self {
        Self::from_parts(DVec3::ZERO, rotation, 1.0)
    }

    /// Creates a pure translation `DVqs` (`scale = 1.0`).
    #[inline]
    pub fn from_translation(translation: DVec3) -> Self {
        Self::from_parts(translation, DQuat::IDENTITY, 1.0)
    }

    /// Creates a pure uniform-scale `DVqs`.
    #[inline]
    pub fn from_scale(scale: f64) -> Self {
        Self::from_parts(DVec3::ZERO, DQuat::IDENTITY, scale)
    }

    /// Returns the rotation component (`DQuat`).
    #[inline]
    #[must_use]
    pub const fn rotation(self) -> DQuat {
        self.rotation
    }

    /// Returns the translation component (`DVec3`).
    #[inline]
    #[must_use]
    pub fn translation(self) -> DVec3 {
        self.translation_scale.truncate()
    }

    /// Returns the uniform scalar scale stored in `.w`.
    #[inline]
    #[must_use]
    pub fn scale(self) -> f64 {
        self.translation_scale.w
    }

    /// Returns a copy with updated rotation.
    #[inline]
    pub fn with_rotation(mut self, rotation: DQuat) -> Self {
        self.rotation = rotation;
        self
    }

    /// Returns a copy with updated uniform scale.
    #[inline]
    pub fn with_scale(mut self, scale: f64) -> Self {
        self.translation_scale.w = scale;
        self
    }

    /// Returns a copy with updated translation.
    #[inline]
    pub fn with_translation(self, translation: DVec3) -> Self {
        Self {
            rotation: self.rotation,
            translation_scale: translation.extend(self.translation_scale.w),
        }
    }

    /// Transforms a 3D point (`rotation * (scale * point) + translation`).
    #[inline]
    #[must_use]
    pub fn transform_point3(self, point: DVec3) -> DVec3 {
        self.rotation * (point * self.scale()) + self.translation()
    }

    /// Transforms a 3D point ignoring scale (`rotation * point + translation`, `rtm::vqs_mul_point3_no_scale`).
    #[inline]
    #[must_use]
    pub fn transform_point3_no_scale(self, point: DVec3) -> DVec3 {
        self.rotation * point + self.translation()
    }

    /// Transforms a 3D direction vector (`rotation * (scale * vector)`).
    #[inline]
    #[must_use]
    pub fn transform_vector3(self, vector: DVec3) -> DVec3 {
        self.rotation * (vector * self.scale())
    }

    /// Composes two `DVqs` transforms (`self * rhs` = `parent * child`) ignoring scale, preserving `rhs.scale()`
    /// (matching `rtm::vqs_mul_no_scale(child, parent)`).
    #[inline]
    pub fn mul_no_scale(self, rhs: Self) -> Self {
        let rotation = self.rotation * rhs.rotation;
        let translation = self.translation() + self.rotation * rhs.translation();
        Self::from_parts(translation, rotation, rhs.scale())
    }

    /// Exact group inverse, falling back to `1.0` if `|scale| <= f64::MIN_POSITIVE`.
    #[inline]
    pub fn inverse(self) -> Self {
        self.inverse_or(1.0, f64::MIN_POSITIVE)
    }

    /// Decomposes a pure-rotation `3x3` `DMat3` into a `DVqs` (`rtm::vqs_from_matrix`),
    /// returning `DQuat::IDENTITY` if any basis axis is zero.
    #[inline]
    pub fn from_mat3(mat: DMat3) -> Self {
        Self::from_parts(DVec3::ZERO, DQuat::from_mat3_rtm(mat), 1.0)
    }

    /// Decomposes a `3x4` `DAffine3` into a `DVqs` (`rtm::vqs_from_matrix(matrix3x4d)`).
    #[inline]
    pub fn from_affine(affine: DAffine3) -> Self {
        let translation = affine.translation;
        let axes_in = [
            affine.matrix3.x_axis,
            affine.matrix3.y_axis,
            affine.matrix3.z_axis,
        ];
        let scales = [
            axes_in[0].length(),
            axes_in[1].length(),
            axes_in[2].length(),
        ];

        let (i0, i1, i2) = sort3_desc(scales);
        let zero_thresh = 1.0e-8_f64;
        let mut largest_scale = scales[i0];
        if largest_scale < zero_thresh {
            return Self::from_parts(translation, DQuat::IDENTITY, largest_scale);
        }

        let ax0 = axes_in[i0] / largest_scale;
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

        let mut rot_mat = DMat3::from_cols(rot_axes[0], rot_axes[1], rot_axes[2]);
        if rot_mat.determinant() < 0.0 {
            rot_mat.x_axis = -rot_mat.x_axis;
            rot_mat.y_axis = -rot_mat.y_axis;
            rot_mat.z_axis = -rot_mat.z_axis;
            largest_scale = -largest_scale;
        }
        Self::from_parts(translation, DQuat::from_mat3_rtm(rot_mat), largest_scale)
    }

    /// Rigid inverse ignoring scale, preserving `self.scale()`.
    #[inline]
    pub fn inverse_no_scale(self) -> Self {
        let inv_rot = self.rotation.conjugate();
        let inv_t = -(inv_rot * self.translation());
        Self::from_parts(inv_t, inv_rot, self.scale())
    }

    /// Exact group inverse with explicit zero-scale fallback and threshold.
    #[inline]
    pub fn inverse_or(self, fallback_scale: f64, threshold: f64) -> Self {
        let inv_rot = self.rotation.conjugate();
        let s = self.scale();
        let safe_s = if s.abs() <= threshold {
            fallback_scale
        } else {
            s
        };
        let inv_s = 1.0 / safe_s;
        let inv_t = -(inv_rot * (self.translation() * inv_s));
        Self::from_parts(inv_t, inv_rot, inv_s)
    }

    /// Transforms a 3D point by the exact inverse of `self`.
    #[inline]
    #[must_use]
    pub fn inverse_transform_point3(self, point: DVec3) -> DVec3 {
        let s = self.scale();
        let inv_s = if s.abs() <= f64::MIN_POSITIVE {
            1.0
        } else {
            1.0 / s
        };
        (self.rotation.conjugate() * (point - self.translation())) * inv_s
    }

    /// Re-normalizes the rotation quaternion.
    #[inline]
    pub fn normalize(self) -> Self {
        Self {
            rotation: crate::quat_ext::dquat_normalize(self.rotation),
            translation_scale: self.translation_scale,
        }
    }

    /// Per-component linear interpolation (`nlerp` rotation + linear `translation_scale`, identical to `rtm::vqs_lerp`).
    #[inline]
    pub fn lerp(self, end: Self, alpha: f64) -> Self {
        Self {
            rotation: self.rotation.nlerp_shortest(end.rotation, alpha),
            translation_scale: self.translation_scale.lerp(end.translation_scale, alpha),
        }
    }

    /// Linearly interpolates rotation (`nlerp`) and translation while keeping `self.scale()`
    /// (`rtm::vqs_lerp_no_scale`).
    #[inline]
    pub fn lerp_no_scale(self, end: Self, alpha: f64) -> Self {
        self.lerp(end, alpha).with_scale(self.scale())
    }

    /// Spherical interpolation (`slerp` rotation, linear translation, and `eerp` scale).
    #[inline]
    #[allow(clippy::float_cmp)]
    pub fn slerp(self, end: Self, alpha: f64) -> Self {
        let rotation = self.rotation.slerp(end.rotation, alpha);
        let mut ts = self.translation_scale.lerp(end.translation_scale, alpha);
        let s0 = self.scale();
        let s1 = end.scale();
        if !(alpha.is_finite() && s0 == s1) && ((s0 > 0.0 && s1 > 0.0) || (s0 < 0.0 && s1 < 0.0)) {
            ts.w = s0.eerp(s1, alpha);
        }
        Self {
            rotation,
            translation_scale: ts,
        }
    }

    /// Spherically interpolates rotation (`slerp`) and linearly interpolates translation while
    /// keeping `self.scale()` (`rtm::vqs_slerp_no_scale`).
    #[inline]
    pub fn slerp_no_scale(self, end: Self, alpha: f64) -> Self {
        Self {
            rotation: self.rotation.slerp(end.rotation, alpha),
            translation_scale: self
                .translation()
                .lerp(end.translation(), alpha)
                .extend(self.scale()),
        }
    }

    /// Returns `true` if all components are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.rotation.is_finite() && self.translation_scale.is_finite()
    }

    /// Converts to a `3x4` `glam::DAffine3`.
    #[inline]
    #[must_use]
    pub fn to_affine(self) -> DAffine3 {
        DAffine3::from_scale_rotation_translation(
            DVec3::splat(self.scale()),
            self.rotation,
            self.translation(),
        )
    }

    /// Converts to a `4x4` `glam::DMat4`.
    #[inline]
    #[must_use]
    pub fn to_mat4(self) -> DMat4 {
        DMat4::from(self.to_affine())
    }

    /// Explicitly narrows to single-precision [`Vqs`] (`f64 -> f32`).
    #[inline]
    pub fn as_vqs(self) -> Vqs {
        Vqs {
            rotation: self.rotation.as_quat(),
            translation_scale: self.translation_scale.as_vec4(),
        }
    }
}

impl Mul<DVqs> for DVqs {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let rotation = self.rotation * rhs.rotation;
        let translation = self.translation() + self.rotation * (rhs.translation() * self.scale());
        let scale = self.scale() * rhs.scale();
        Self::from_parts(translation, rotation, scale)
    }
}

impl From<DPose3> for DVqs {
    #[inline]
    fn from(p: DPose3) -> Self {
        Self::from_parts(p.translation, p.rotation, 1.0)
    }
}

impl From<Vqs> for DVqs {
    #[inline]
    fn from(v: Vqs) -> Self {
        v.as_dvqs()
    }
}

impl_vqs_shared_traits!(DVqs, f64, DQuat, DVec3, DAffine3, DMat4, 1.0e-12);
