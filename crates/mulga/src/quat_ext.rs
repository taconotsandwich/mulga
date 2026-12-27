//! RTM-compatible quaternion extensions for `glam::Quat` and `glam::DQuat`.

use glam::{DMat3, DQuat, DVec3, DVec4, Mat3, Mat3A, Mat4, Quat, Vec3, Vec3A, Vec4};

/// Default angular threshold (`2 * acos(1 - 1e-6) = 0.00284714461` rad) used by `rtm::quat_near_identity` (`f32`).
pub const QUAT_NEAR_IDENTITY_THRESHOLD_F32: f32 = 0.002_847_144_6;

/// Default angular threshold (`2 * acos(1 - 1e-14) = 2.82729655e-7` rad) used by `rtm::quat_near_identity` (`f64`).
pub const QUAT_NEAR_IDENTITY_THRESHOLD_F64: f64 = 2.827_296_55e-7;

/// Sealed RTM behavioral extensions for `glam::Quat`.
pub trait QuatExt: Copy + crate::private::Sealed {
    /// Returns the equivalent quaternion in the `+W` hemisphere (`w >= +0.0`).
    /// Tests the IEEE-754 sign bit of `w` so `-0.0` is flipped to `+0.0`, matching `rtm::quat_ensure_positive_w`.
    #[must_use]
    fn ensure_positive_w(self) -> Self;

    /// Reconstructs `[x, y, z, +w]` from the `[x, y, z]` imaginary part using RTM's exact
    /// left-to-right subtraction order `((1.0 - x*x) - y*y) - z*z` and clamping negative rounding drift via `abs()`.
    #[must_use]
    fn from_positive_w(xyz: Vec3) -> Self;

    /// SIMD-aligned `Vec3A` variant of [`QuatExt::from_positive_w`].
    #[must_use]
    fn from_positive_w_a(xyz: Vec3A) -> Self;

    /// Converts a `3x3` `Mat3A` rotation matrix to a normalized `Quat` using RTM's `trace > 0`
    /// Shepperd branch order, returning `Quat::IDENTITY` if any basis axis is near zero (`rtm::quat_from_matrix`).
    #[must_use]
    fn from_mat3a_rtm(mat: Mat3A) -> Self;

    /// Converts a `3x3` `Mat3` rotation matrix to a normalized `Quat`, returning `Quat::IDENTITY`
    /// if any basis axis is near zero (`rtm::quat_from_matrix`).
    #[must_use]
    fn from_mat3_rtm(mat: Mat3) -> Self;

    /// Returns `true` if `self` and `other` represent the same 3D orientation on the `S^3` double-cover
    /// (`|self - other| <= threshold` or `|self + other| <= threshold` per component).
    /// For single-hemisphere component-wise tolerance (`rtm::quat_near_equal`), use upstream [`Quat::abs_diff_eq`].
    #[must_use]
    fn are_same_orientation(self, other: Self, threshold: f32) -> bool;

    /// Returns `true` if `self` is within `threshold_angle` radians of the identity orientation
    /// (`2 * acos(min(|w|, 1.0)) <= threshold_angle`, `rtm::quat_near_identity`).
    #[must_use]
    fn near_identity(self, threshold_angle: f32) -> bool;

    /// Returns `true` if `self` is near identity using RTM's default `f32` threshold
    /// ([`QUAT_NEAR_IDENTITY_THRESHOLD_F32`]).
    #[must_use]
    fn near_identity_default(self) -> bool;

    /// Fast SIMD quaternion normalization using 1-lane scalar `sqrt` and 4-wide vector division
    /// (`rtm::quat_normalize`), avoiding 4-lane `vsqrtps` latency on single-quaternion calls.
    #[must_use]
    fn normalize_rtm(self) -> Self;

    /// Cross-ISA deterministic quaternion normalization using pairwise `(x² + y²) + (z² + w²)`
    /// summation without FMA contraction (`rtm::quat_normalize_deterministic`).
    #[must_use]
    fn normalize_deterministic(self) -> Self;

    /// Normalized linear interpolation along the shortest hypersphere arc (`dot < 0` flips `end`,
    /// `rtm::quat_lerp`).
    #[must_use]
    fn nlerp_shortest(self, end: Self, alpha: f32) -> Self;

    /// Fast SIMD spherical linear interpolation matching `rtm::quat_slerp` (degree-7 minimax
    /// `acos` + 4-wide degree-11 minimax `sin`, with `1e-4` small-angle linear fallback).
    #[must_use]
    fn slerp_rtm(self, end: Self, alpha: f32) -> Self;

    /// Logarithm of a unit quaternion (`[axis * half_angle, 0.0]`, `rtm::quat_rotation_log`).
    #[must_use]
    fn log_rtm(self) -> Self;

    /// Exponential of a pure-imaginary quaternion (`w == 0`, `rtm::quat_rotation_exp`).
    #[must_use]
    fn exp_rtm(self) -> Self;

    /// Constructs a quaternion from RTM `(pitch, yaw, roll)` Euler angles in radians (`rtm::quat_from_euler`).
    #[must_use]
    fn from_euler_rtm(pitch: f32, yaw: f32, roll: f32) -> Self;
}

impl QuatExt for Quat {
    #[inline]
    fn ensure_positive_w(self) -> Self {
        let v = Vec4::from(self);
        let sign_mul = 1.0_f32.copysign(v.w);
        Quat::from_vec4(v * sign_mul)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn from_positive_w(xyz: Vec3) -> Self {
        let sq = xyz * xyz;
        let w_sq = ((1.0 - sq.x) - sq.y) - sq.z;
        let w = crate::scalar::sqrt_f32(w_sq.abs());
        Quat::from_xyzw(xyz.x, xyz.y, xyz.z, w)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn from_positive_w_a(xyz: Vec3A) -> Self {
        let sq = xyz * xyz;
        let w_sq = ((1.0 - sq.x) - sq.y) - sq.z;
        let w = crate::scalar::sqrt_f32(w_sq.abs());
        Quat::from_vec4(xyz.extend(w))
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn from_mat3a_rtm(mat: Mat3A) -> Self {
        let x0 = mat.x_axis;
        let y0 = mat.y_axis;
        let z0 = mat.z_axis;
        let thresh = Vec3A::splat(1.0e-5);
        if (u8::from(x0.abs().cmple(thresh).all())
            | u8::from(y0.abs().cmple(thresh).all())
            | u8::from(z0.abs().cmple(thresh).all()))
            != 0
        {
            return Quat::IDENTITY;
        }
        let mtx_trace = x0.x + y0.y + z0.z;
        if mtx_trace > 0.0 {
            let trace_sqrt = crate::scalar::sqrt_f32(mtx_trace + 1.0);
            let half_inv = 0.5 / trace_sqrt;
            let raw = (Vec4::new(y0.z, z0.x, x0.y, 1.0) - Vec4::new(z0.y, x0.z, y0.x, 0.0))
                * Vec4::new(half_inv, half_inv, half_inv, trace_sqrt * 0.5);
            Quat::from_vec4(raw).normalize()
        } else if x0.x >= y0.y && x0.x >= z0.z {
            let pseudo_sqrt = crate::scalar::sqrt_f32((1.0 + x0.x - y0.y - z0.z).max(0.0));
            let half_inv = 0.5 / pseudo_sqrt;
            Quat::from_xyzw(
                pseudo_sqrt * 0.5,
                (x0.y + y0.x) * half_inv,
                (x0.z + z0.x) * half_inv,
                (y0.z - z0.y) * half_inv,
            )
            .normalize()
        } else if y0.y >= z0.z {
            let pseudo_sqrt = crate::scalar::sqrt_f32((1.0 + y0.y - z0.z - x0.x).max(0.0));
            let half_inv = 0.5 / pseudo_sqrt;
            Quat::from_xyzw(
                (y0.x + x0.y) * half_inv,
                pseudo_sqrt * 0.5,
                (y0.z + z0.y) * half_inv,
                (z0.x - x0.z) * half_inv,
            )
            .normalize()
        } else {
            let pseudo_sqrt = crate::scalar::sqrt_f32((1.0 + z0.z - x0.x - y0.y).max(0.0));
            let half_inv = 0.5 / pseudo_sqrt;
            Quat::from_xyzw(
                (z0.x + x0.z) * half_inv,
                (z0.y + y0.z) * half_inv,
                pseudo_sqrt * 0.5,
                (x0.y - y0.x) * half_inv,
            )
            .normalize()
        }
    }

    #[inline]
    fn from_mat3_rtm(mat: Mat3) -> Self {
        Self::from_mat3a_rtm(Mat3A::from(mat))
    }

    #[inline]
    fn are_same_orientation(self, other: Self, threshold: f32) -> bool {
        let a = Vec4::from(self);
        let b = Vec4::from(other);
        (a - b).abs().max_element() <= threshold || (a + b).abs().max_element() <= threshold
    }

    #[inline]
    fn near_identity(self, threshold_angle: f32) -> bool {
        let abs_w = self.w.abs().min(1.0);
        let angle = libm::acosf(abs_w) * 2.0;
        angle <= threshold_angle
    }

    #[inline]
    fn near_identity_default(self) -> bool {
        self.near_identity(QUAT_NEAR_IDENTITY_THRESHOLD_F32)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn normalize_rtm(self) -> Self {
        #[cfg(not(feature = "precise_math"))]
        {
            let v4 = Vec4::from(self);
            let dot4 = v4.dot_into_vec(v4);
            let len: Vec4 = bytemuck::cast(bytemuck::cast::<Vec4, wide::f32x4>(dot4).sqrt());
            Quat::from_vec4(v4 / len)
        }
        #[cfg(feature = "precise_math")]
        {
            self.normalize_deterministic()
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn normalize_deterministic(self) -> Self {
        use glam::Vec4Swizzles;
        let v4 = Vec4::from(self);
        let v2 = v4 * v4;
        let pair = v2 + v2.yxwz();
        let len = crate::scalar::sqrt_f32((pair + pair.zwxy()).x);
        Quat::from_vec4(v4 / Vec4::splat(len))
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn nlerp_shortest(self, end: Self, alpha: f32) -> Self {
        let sv = Vec4::from(self);
        let ev_raw = Vec4::from(end);
        #[cfg(not(feature = "precise_math"))]
        let dot4 = sv.dot_into_vec(ev_raw);
        #[cfg(feature = "precise_math")]
        let dot4 = {
            use glam::Vec4Swizzles;
            let prod = sv * ev_raw;
            let pair = prod + prod.yxwz();
            pair + pair.zwxy()
        };
        let bias = bytemuck::cast::<Vec4, wide::u32x4>(dot4) & wide::u32x4::splat(0x8000_0000);
        let ev: Vec4 = bytemuck::cast(bytemuck::cast::<Vec4, wide::u32x4>(ev_raw) ^ bias);
        let interp = fma_vec4_fast(ev - sv, Vec4::splat(alpha), sv);
        #[cfg(not(feature = "precise_math"))]
        let norm_sq4 = interp.dot_into_vec(interp);
        #[cfg(feature = "precise_math")]
        let norm_sq4 = {
            use glam::Vec4Swizzles;
            let v2 = interp * interp;
            let npair = v2 + v2.yxwz();
            npair + npair.zwxy()
        };
        let len: Vec4 = bytemuck::cast(bytemuck::cast::<Vec4, wide::f32x4>(norm_sq4).sqrt());
        Quat::from_vec4(interp / len)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn slerp_rtm(self, end: Self, alpha: f32) -> Self {
        use glam::Vec4Swizzles;
        let sv = Vec4::from(self);
        let ev_raw = Vec4::from(end);

        // Pure-XMM shortest-hemisphere dot product & sign flip (zero GPR transfers, zero stack spills)
        #[cfg(not(feature = "precise_math"))]
        let dot4 = sv.dot_into_vec(ev_raw);
        #[cfg(feature = "precise_math")]
        let dot4 = {
            let prod = sv * ev_raw;
            let pair = prod + prod.yxwz();
            pair + pair.zwxy()
        };
        let bias = bytemuck::cast::<Vec4, wide::u32x4>(dot4) & wide::u32x4::splat(0x8000_0000);
        let ev: Vec4 = bytemuck::cast(bytemuck::cast::<Vec4, wide::u32x4>(ev_raw) ^ bias);
        let c4 = dot4.abs().min(Vec4::ONE);
        let c = c4.x;

        // Single parallel SIMD sqrt for sin_half = sqrt((1-c)*(1+c)) and sqrt(1-c)
        let omc = 1.0 - c;
        let roots: Vec4 =
            bytemuck::cast(wide::f32x4::from_array([omc * (1.0 + c), omc, 1.0, 1.0]).sqrt());
        let sin_half4 = roots.xxxx();

        // Degree-7 minimax acos(c) on [0, 1] using hardware FMA where available (zero software fmaf on WASM)
        let mut poly = fma_f32_fast(c, -0.001_269_061_4_f32, 0.006_707_230_5_f32);
        poly = fma_f32_fast(poly, c, -0.017_162_03_f32);
        poly = fma_f32_fast(poly, c, 0.030_961_595_f32);
        poly = fma_f32_fast(poly, c, -0.050_207_843_f32);
        poly = fma_f32_fast(poly, c, 0.088_986_95_f32);
        poly = fma_f32_fast(poly, c, -0.214_599_6_f32);
        poly = fma_f32_fast(poly, c, core::f32::consts::FRAC_PI_2);
        let half_angle = poly * roots.y;

        let oma = 1.0 - alpha;
        let lin_w = Vec4::new(oma, alpha, oma, alpha);
        let angles = lin_w * half_angle;

        // For standard alpha in [0, 1], half_angle in [0, pi/2] => angles already in [0, pi/2]
        let x = if (0.0..=1.0).contains(&alpha) {
            angles
        } else {
            reduce_sin_angles_extrapolated(angles)
        };

        // 4-wide degree-11 minimax sin using hardware FMA where available (zero XMM register spills)
        let x2 = x * x;
        let mut s = fma_vec4_fast(
            x2,
            Vec4::splat(-2.382_854_5e-8),
            Vec4::splat(2.752_155_8e-6),
        );
        s = fma_vec4_fast(s, x2, Vec4::splat(-0.000_198_407_82));
        s = fma_vec4_fast(s, x2, Vec4::splat(0.008_333_33));
        s = fma_vec4_fast(s, x2, Vec4::splat(-0.166_666_67));
        s = fma_vec4_fast(s, x2, Vec4::ONE);

        let is_small = sin_half4.cmplt(Vec4::splat(1.0e-4));
        let safe_sin = Vec4::select(is_small, Vec4::ONE, sin_half4);
        let sin_x: wide::f32x4 = bytemuck::cast(s * x);
        let div_sin: Vec4 = bytemuck::cast(sin_x / bytemuck::cast::<Vec4, wide::f32x4>(safe_sin));
        let contrib = Vec4::select(is_small, lin_w, div_sin);
        Quat::from_vec4(fma_vec4_fast(sv, contrib.xxxx(), ev * contrib.yyyy()))
    }

    #[inline]
    fn log_rtm(self) -> Self {
        let sin_sq = (self.x * self.x) + (self.y * self.y) + (self.z * self.z);
        if sin_sq <= 1.0e-14 {
            return Quat::from_xyzw(self.x, self.y, self.z, 0.0);
        }
        let sin_half = crate::scalar::sqrt_f32(sin_sq);
        let half_angle = libm::atan2f(sin_half, self.w);
        let scale = half_angle / sin_half;
        Quat::from_xyzw(self.x * scale, self.y * scale, self.z * scale, 0.0)
    }

    #[inline]
    fn exp_rtm(self) -> Self {
        let half_angle_sq = (self.x * self.x) + (self.y * self.y) + (self.z * self.z);
        if half_angle_sq <= 1.0e-14 {
            return Quat::from_xyzw(self.x, self.y, self.z, 1.0).normalize();
        }
        let half_angle = crate::scalar::sqrt_f32(half_angle_sq);
        let (sin_h, cos_h) = libm::sincosf(half_angle);
        let s = sin_h / half_angle;
        Quat::from_xyzw(self.x * s, self.y * s, self.z * s, cos_h)
    }

    #[inline]
    fn from_euler_rtm(pitch: f32, yaw: f32, roll: f32) -> Self {
        let (sp, cp) = libm::sincosf(pitch * 0.5);
        let (sy, cy) = libm::sincosf(yaw * 0.5);
        let (sr, cr) = libm::sincosf(roll * 0.5);
        Quat::from_xyzw(
            cr * sp * sy - sr * cp * cy,
            -cr * sp * cy - sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        )
    }
}

/// Sealed RTM behavioral extensions for `glam::DQuat`.
pub trait DQuatExt: Copy + crate::private::Sealed {
    /// Returns the equivalent quaternion in the `+W` hemisphere (`w >= +0.0`), flipping `-0.0` to `+0.0`.
    #[must_use]
    fn ensure_positive_w(self) -> Self;

    /// Reconstructs `[x, y, z, +w]` from `[x, y, z]` using RTM's exact subtraction order.
    #[must_use]
    fn from_positive_w(xyz: DVec3) -> Self;

    /// Converts a `3x3` `DMat3` rotation matrix to a normalized `DQuat` using RTM's `trace > 0`
    /// Shepperd branch order, returning `DQuat::IDENTITY` if any basis axis is near zero (`rtm::quat_from_matrix`).
    #[must_use]
    fn from_mat3_rtm(mat: DMat3) -> Self;

    /// Returns `true` if `self` and `other` represent the same 3D orientation on the `S^3` double-cover within `threshold`.
    /// For single-hemisphere component-wise tolerance (`rtm::quat_near_equal`), use upstream [`DQuat::abs_diff_eq`].
    #[must_use]
    fn are_same_orientation(self, other: Self, threshold: f64) -> bool;

    /// Returns `true` if `self` is within `threshold_angle` radians of identity (`rtm::quat_near_identity`).
    #[must_use]
    fn near_identity(self, threshold_angle: f64) -> bool;

    /// Returns `true` if `self` is near identity using RTM's default `f64` threshold
    /// ([`QUAT_NEAR_IDENTITY_THRESHOLD_F64`]).
    #[must_use]
    fn near_identity_default(self) -> bool;

    /// Cross-ISA deterministic `DQuat` normalization using pairwise `(x² + y²) + (z² + w²)` summation
    /// (`rtm::quat_normalize_deterministic`).
    #[must_use]
    fn normalize_deterministic(self) -> Self;

    /// Normalized linear interpolation along the shortest hypersphere arc (`rtm::quat_lerp`).
    #[must_use]
    fn nlerp_shortest(self, end: Self, alpha: f64) -> Self;

    /// Double-precision spherical linear interpolation (`rtm::quat_slerp`).
    #[must_use]
    fn slerp_rtm(self, end: Self, alpha: f64) -> Self;

    /// Logarithm of a unit `DQuat` (`rtm::quat_rotation_log`).
    #[must_use]
    fn log_rtm(self) -> Self;

    /// Exponential of a pure-imaginary `DQuat` (`rtm::quat_rotation_exp`).
    #[must_use]
    fn exp_rtm(self) -> Self;

    /// Constructs a `DQuat` from RTM `(pitch, yaw, roll)` Euler angles in radians (`rtm::quat_from_euler`).
    #[must_use]
    fn from_euler_rtm(pitch: f64, yaw: f64, roll: f64) -> Self;
}

impl DQuatExt for DQuat {
    #[inline]
    fn ensure_positive_w(self) -> Self {
        let v = DVec4::from(self);
        let sign_mul = 1.0_f64.copysign(v.w);
        DQuat::from_vec4(v * sign_mul)
    }

    #[inline]
    fn from_positive_w(xyz: DVec3) -> Self {
        let w_sq = ((1.0 - (xyz.x * xyz.x)) - (xyz.y * xyz.y)) - (xyz.z * xyz.z);
        let w = crate::scalar::sqrt_f64(w_sq.abs());
        DQuat::from_xyzw(xyz.x, xyz.y, xyz.z, w)
    }

    #[inline]
    fn from_mat3_rtm(mat: DMat3) -> Self {
        if mat.x_axis.abs().max_element() <= 1.0e-5
            || mat.y_axis.abs().max_element() <= 1.0e-5
            || mat.z_axis.abs().max_element() <= 1.0e-5
        {
            return DQuat::IDENTITY;
        }
        let axes = [
            mat.x_axis.to_array(),
            mat.y_axis.to_array(),
            mat.z_axis.to_array(),
        ];
        let mtx_trace = axes[0][0] + axes[1][1] + axes[2][2];
        if mtx_trace > 0.0 {
            let trace_sqrt = crate::scalar::sqrt_f64(mtx_trace + 1.0);
            let half_inv = (1.0 / trace_sqrt) * 0.5;
            dquat_normalize(DQuat::from_xyzw(
                (axes[1][2] - axes[2][1]) * half_inv,
                (axes[2][0] - axes[0][2]) * half_inv,
                (axes[0][1] - axes[1][0]) * half_inv,
                trace_sqrt * 0.5,
            ))
        } else {
            let mut best = 0usize;
            if axes[1][1] > axes[0][0] {
                best = 1;
            }
            if axes[2][2] > axes[best][best] {
                best = 2;
            }
            let next = (best + 1) % 3;
            let next_next = (next + 1) % 3;
            let pseudo_trace =
                1.0 + axes[best][best] - axes[next][next] - axes[next_next][next_next];
            let pseudo_sqrt = crate::scalar::sqrt_f64(pseudo_trace.max(0.0));
            let half_inv = (1.0 / pseudo_sqrt) * 0.5;
            let mut q = [0.0_f64; 4];
            q[best] = pseudo_sqrt * 0.5;
            q[next] = half_inv * (axes[best][next] + axes[next][best]);
            q[next_next] = half_inv * (axes[best][next_next] + axes[next_next][best]);
            q[3] = half_inv * (axes[next][next_next] - axes[next_next][next]);
            dquat_normalize(DQuat::from_array(q))
        }
    }

    #[inline]
    fn are_same_orientation(self, other: Self, threshold: f64) -> bool {
        let a = glam::DVec4::from(self);
        let b = glam::DVec4::from(other);
        (a - b).abs().max_element() <= threshold || (a + b).abs().max_element() <= threshold
    }

    #[inline]
    fn near_identity(self, threshold_angle: f64) -> bool {
        let abs_w = self.w.abs().min(1.0);
        let angle = libm::acos(abs_w) * 2.0;
        angle <= threshold_angle
    }

    #[inline]
    fn near_identity_default(self) -> bool {
        self.near_identity(QUAT_NEAR_IDENTITY_THRESHOLD_F64)
    }

    #[inline]
    fn normalize_deterministic(self) -> Self {
        let len_sq =
            ((self.x * self.x) + (self.y * self.y)) + ((self.z * self.z) + (self.w * self.w));
        let inv_len = 1.0 / crate::scalar::sqrt_f64(len_sq);
        DQuat::from_xyzw(
            self.x * inv_len,
            self.y * inv_len,
            self.z * inv_len,
            self.w * inv_len,
        )
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn nlerp_shortest(self, end: Self, alpha: f64) -> Self {
        let s0 = wide::f64x2::from([self.x, self.y]);
        let s1 = wide::f64x2::from([self.z, self.w]);
        let e0 = wide::f64x2::from([end.x, end.y]);
        let e1 = wide::f64x2::from([end.z, end.w]);
        let dp = crate::vqv::fma_dvec2_wide(s0, e0, s1 * e1).to_array();
        let dot = dp[0] + dp[1];
        let sa = wide::f64x2::splat(f64::from_bits(
            alpha.to_bits() ^ (dot.to_bits() & 0x8000_0000_0000_0000),
        ));
        let oma = wide::f64x2::splat(1.0 - alpha);
        let i0 = crate::vqv::fma_dvec2_wide(e0, sa, s0 * oma);
        let i1 = crate::vqv::fma_dvec2_wide(e1, sa, s1 * oma);
        let n2 = crate::vqv::fma_dvec2_wide(i0, i0, i1 * i1).to_array();
        let inv_len = wide::f64x2::splat(1.0 / crate::scalar::sqrt_f64(n2[0] + n2[1]));
        let r0 = (i0 * inv_len).to_array();
        let r1 = (i1 * inv_len).to_array();
        DQuat::from_xyzw(r0[0], r0[1], r1[0], r1[1])
    }

    #[inline]
    fn slerp_rtm(self, end: Self, alpha: f64) -> Self {
        self.slerp(end, alpha)
    }

    #[inline]
    fn log_rtm(self) -> Self {
        let sin_sq = (self.x * self.x) + (self.y * self.y) + (self.z * self.z);
        if sin_sq <= 1.0e-28 {
            return DQuat::from_xyzw(self.x, self.y, self.z, 0.0);
        }
        let sin_half = crate::scalar::sqrt_f64(sin_sq);
        let half_angle = libm::atan2(sin_half, self.w);
        let scale = half_angle / sin_half;
        DQuat::from_xyzw(self.x * scale, self.y * scale, self.z * scale, 0.0)
    }

    #[inline]
    fn exp_rtm(self) -> Self {
        let half_angle_sq = (self.x * self.x) + (self.y * self.y) + (self.z * self.z);
        if half_angle_sq <= 1.0e-28 {
            return dquat_normalize(DQuat::from_xyzw(self.x, self.y, self.z, 1.0));
        }
        let half_angle = crate::scalar::sqrt_f64(half_angle_sq);
        let (sin_h, cos_h) = libm::sincos(half_angle);
        let s = sin_h / half_angle;
        DQuat::from_xyzw(self.x * s, self.y * s, self.z * s, cos_h)
    }

    #[inline]
    fn from_euler_rtm(pitch: f64, yaw: f64, roll: f64) -> Self {
        let (sp, cp) = libm::sincos(pitch * 0.5);
        let (sy, cy) = libm::sincos(yaw * 0.5);
        let (sr, cr) = libm::sincos(roll * 0.5);
        DQuat::from_xyzw(
            cr * sp * sy - sr * cp * cy,
            -cr * sp * cy - sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        )
    }
}

/// Ensures `q` lies in the `+W` hemisphere (`rtm::quat_ensure_positive_w`).
#[inline]
#[must_use]
pub fn quat_ensure_positive_w(q: Quat) -> Quat {
    q.ensure_positive_w()
}

/// Reconstructs a `+W` unit quaternion from its `[x, y, z]` components (`rtm::quat_from_positive_w`).
#[inline]
#[must_use]
pub fn quat_from_positive_w(xyz: Vec3) -> Quat {
    Quat::from_positive_w(xyz)
}

/// Double-precision `+W` hemisphere normalization.
#[inline]
#[must_use]
pub fn dquat_ensure_positive_w(q: DQuat) -> DQuat {
    q.ensure_positive_w()
}

/// Double-precision `+W` reconstruction from `[x, y, z]`.
#[inline]
#[must_use]
pub fn dquat_from_positive_w(xyz: DVec3) -> DQuat {
    DQuat::from_positive_w(xyz)
}

/// Internal VEX-clean `DQuat` normalization avoiding `libm` 0.2.16's legacy non-VEX `sqrtsd`
/// inline assembly AVX-to-SSE transition stall without altering any public API surface.
#[inline]
#[must_use]
pub(crate) fn dquat_normalize(q: DQuat) -> DQuat {
    let len_sq = q.length_squared();
    let inv_len = 1.0 / crate::scalar::sqrt_f64(len_sq);
    DQuat::from_xyzw(q.x * inv_len, q.y * inv_len, q.z * inv_len, q.w * inv_len)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn fma_f32_fast(a: f32, b: f32, c: f32) -> f32 {
    crate::scalar::ScalarExt::mul_add_rtm(a, b, c)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn fma_vec4_fast(a: Vec4, b: Vec4, c: Vec4) -> Vec4 {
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

#[cold]
#[inline(never)]
fn reduce_sin_angles_extrapolated(angles: Vec4) -> Vec4 {
    let af: wide::f32x4 = bytemuck::cast(angles);
    let q = (af * wide::f32x4::splat(1.0 / core::f32::consts::TAU)).round();
    let x: Vec4 = bytemuck::cast(af - (q * wide::f32x4::splat(core::f32::consts::TAU)));
    let xb: wide::u32x4 = bytemuck::cast(x);
    let sign_bits = xb & wide::u32x4::splat(0x8000_0000);
    let pi_bits = wide::u32x4::splat(core::f32::consts::PI.to_bits());
    let reference: Vec4 = bytemuck::cast(pi_bits | sign_bits);
    let reflection = reference - x;
    Vec4::select(
        x.abs().cmple(Vec4::splat(core::f32::consts::FRAC_PI_2)),
        x,
        reflection,
    )
}

/// Normalizes 4 quaternions simultaneously in 4-wide `SoA` SIMD with **0-ULP bit-exact parity**
/// to [`QuatExt::normalize_deterministic`] across `x86_64`, `aarch64`, and `wasm32` (`1` `sqrt` for 4 quaternions).
#[inline]
#[must_use]
pub fn quat_normalize_4_deterministic(q: [Quat; 4]) -> [Quat; 4] {
    let m: Mat4 = bytemuck::cast(q);
    let t = m.transpose();
    let qx: wide::f32x4 = bytemuck::cast(t.x_axis);
    let qy: wide::f32x4 = bytemuck::cast(t.y_axis);
    let qz: wide::f32x4 = bytemuck::cast(t.z_axis);
    let qw: wide::f32x4 = bytemuck::cast(t.w_axis);
    let len = (((qx * qx) + (qy * qy)) + ((qz * qz) + (qw * qw))).sqrt();
    let out_t = Mat4::from_cols(
        bytemuck::cast(qx / len),
        bytemuck::cast(qy / len),
        bytemuck::cast(qz / len),
        bytemuck::cast(qw / len),
    );
    bytemuck::cast(out_t.transpose())
}

/// Batch-normalizes `src[..n]` into `dst[..n]` (`n = src.len().min(dst.len())`) using 4-wide `SoA` SIMD
/// with **0-ULP bit-exact parity** to [`QuatExt::normalize_deterministic`] across all ISAs.
#[inline]
pub fn quat_normalize_slice_deterministic(src: &[Quat], dst: &mut [Quat]) {
    let n = src.len().min(dst.len());
    let mut src_chunks = src[..n].chunks_exact(4);
    let mut dst_chunks = dst[..n].chunks_exact_mut(4);
    for (sc, dc) in (&mut src_chunks).zip(&mut dst_chunks) {
        let out = quat_normalize_4_deterministic([sc[0], sc[1], sc[2], sc[3]]);
        dc.copy_from_slice(&out);
    }
    for (s, d) in src_chunks
        .remainder()
        .iter()
        .zip(dst_chunks.into_remainder().iter_mut())
    {
        *d = s.normalize_deterministic();
    }
}

/// Reconstructs 4 `+W` unit quaternions simultaneously in 4-wide `SoA` SIMD with **0-ULP bit-exact parity**
/// to [`QuatExt::from_positive_w_a`] (`((1.0 - x²) - y²) - z²`) across `x86_64`, `aarch64`, and `wasm32`.
#[inline]
#[must_use]
pub fn quat_from_positive_w_4(xyz: [Vec3A; 4]) -> [Quat; 4] {
    let m = Mat4::from_cols(
        xyz[0].extend(0.0),
        xyz[1].extend(0.0),
        xyz[2].extend(0.0),
        xyz[3].extend(0.0),
    );
    let t = m.transpose();
    let qx = t.x_axis;
    let qy = t.y_axis;
    let qz = t.z_axis;
    let w_sq: wide::f32x4 =
        bytemuck::cast((((Vec4::ONE - (qx * qx)) - (qy * qy)) - (qz * qz)).abs());
    let qw: Vec4 = bytemuck::cast(w_sq.sqrt());
    bytemuck::cast(Mat4::from_cols(qx, qy, qz, qw).transpose())
}

/// Batch-reconstructs `+W` unit quaternions from `src[..n]` into `dst[..n]` using 4-wide `SoA` SIMD
/// with **0-ULP bit-exact parity** to [`QuatExt::from_positive_w_a`] across all ISAs.
#[inline]
pub fn quat_from_positive_w_slice(src: &[Vec3A], dst: &mut [Quat]) {
    let n = src.len().min(dst.len());
    let mut src_chunks = src[..n].chunks_exact(4);
    let mut dst_chunks = dst[..n].chunks_exact_mut(4);
    for (sc, dc) in (&mut src_chunks).zip(&mut dst_chunks) {
        dc.copy_from_slice(&quat_from_positive_w_4([sc[0], sc[1], sc[2], sc[3]]));
    }
    for (s, d) in src_chunks
        .remainder()
        .iter()
        .zip(dst_chunks.into_remainder().iter_mut())
    {
        *d = Quat::from_positive_w_a(*s);
    }
}

/// Interpolates 4 quaternion pairs simultaneously along the shortest hypersphere arc in 4-wide `SoA` SIMD
/// (`1` `sqrt` for 4 quaternions, matching [`QuatExt::nlerp_shortest`]).
#[inline]
#[must_use]
pub fn quat_nlerp_4(start: [Quat; 4], end: [Quat; 4], alpha: f32) -> [Quat; 4] {
    let ms: Mat4 = bytemuck::cast(start);
    let me: Mat4 = bytemuck::cast(end);
    let ts = ms.transpose();
    let te = me.transpose();
    let dot = ((ts.x_axis * te.x_axis) + (ts.y_axis * te.y_axis))
        + ((ts.z_axis * te.z_axis) + (ts.w_axis * te.w_axis));
    let bias = bytemuck::cast::<Vec4, wide::u32x4>(dot) & wide::u32x4::splat(0x8000_0000);
    let ex: Vec4 = bytemuck::cast(bytemuck::cast::<Vec4, wide::u32x4>(te.x_axis) ^ bias);
    let ey: Vec4 = bytemuck::cast(bytemuck::cast::<Vec4, wide::u32x4>(te.y_axis) ^ bias);
    let ez: Vec4 = bytemuck::cast(bytemuck::cast::<Vec4, wide::u32x4>(te.z_axis) ^ bias);
    let ew: Vec4 = bytemuck::cast(bytemuck::cast::<Vec4, wide::u32x4>(te.w_axis) ^ bias);
    let a4 = Vec4::splat(alpha);
    let oma4 = Vec4::splat(1.0 - alpha);
    let bx: wide::f32x4 = bytemuck::cast((ts.x_axis * oma4) + (ex * a4));
    let by: wide::f32x4 = bytemuck::cast((ts.y_axis * oma4) + (ey * a4));
    let bz: wide::f32x4 = bytemuck::cast((ts.z_axis * oma4) + (ez * a4));
    let bw: wide::f32x4 = bytemuck::cast((ts.w_axis * oma4) + (ew * a4));
    let len = (((bx * bx) + (by * by)) + ((bz * bz) + (bw * bw))).sqrt();
    let out_t = Mat4::from_cols(
        bytemuck::cast(bx / len),
        bytemuck::cast(by / len),
        bytemuck::cast(bz / len),
        bytemuck::cast(bw / len),
    );
    bytemuck::cast(out_t.transpose())
}

/// Batch-interpolates `start[..n]` and `end[..n]` into `dst[..n]` along the shortest hypersphere arc
/// using 4-wide `SoA` SIMD.
#[inline]
pub fn quat_nlerp_slice(start: &[Quat], end: &[Quat], alpha: f32, dst: &mut [Quat]) {
    let n = start.len().min(end.len()).min(dst.len());
    let mut s_ch = start[..n].chunks_exact(4);
    let mut e_ch = end[..n].chunks_exact(4);
    let mut d_ch = dst[..n].chunks_exact_mut(4);
    for ((sc, ec), dc) in (&mut s_ch).zip(&mut e_ch).zip(&mut d_ch) {
        dc.copy_from_slice(&quat_nlerp_4(
            [sc[0], sc[1], sc[2], sc[3]],
            [ec[0], ec[1], ec[2], ec[3]],
            alpha,
        ));
    }
    for ((s, e), d) in s_ch
        .remainder()
        .iter()
        .zip(e_ch.remainder().iter())
        .zip(d_ch.into_remainder().iter_mut())
    {
        *d = s.nlerp_shortest(*e, alpha);
    }
}
