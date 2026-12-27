//! Scalar extensions, typed angles, version constants, and RTM rounding/interpolation rules.

use approx::{AbsDiffEq, RelativeEq, UlpsEq};
use bytemuck::{Pod, Zeroable};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Major version of the targeted upstream Realtime Math behavioral spec (`2`).
pub const RTM_VERSION_MAJOR: u32 = 2;
/// Minor version of the targeted upstream Realtime Math behavioral spec (`4`).
pub const RTM_VERSION_MINOR: u32 = 4;
/// Patch version of the targeted upstream Realtime Math behavioral spec (`99`).
pub const RTM_VERSION_PATCH: u32 = 99;
/// Semantic version string of `mulga`.
pub const MULGA_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Quiet-NaN bit payload stored in `Vqm`'s `m22` lane when scale/shear is exact identity.
/// Matches upstream `k_vqmf_identity_scale_shear_flag = 0x7FC00001U`.
pub const VQM_IDENTITY_SCALE_SHEAR_FLAG_F32: u32 = 0x7FC0_0001;

/// Quiet-NaN bit payload stored in `DVqm`'s `m22` lane when scale/shear is exact identity.
/// Matches upstream `k_vqmd_identity_scale_shear_flag = 0x7FF8000020000000ULL`.
pub const VQM_IDENTITY_SCALE_SHEAR_FLAG_F64: u64 = 0x7FF8_0000_2000_0000;

/// Sealed extension trait adding RTM scalar operations (`eerp`, `round_symmetric`, `round_bankers`,
/// `fraction`, and contraction-controlled `mul_add`) to `f32` and `f64` in `#![no_std]` builds.
pub trait ScalarExt: Copy + crate::private::Sealed {
    /// Exponential interpolation `self * (end / self)^alpha`, used to interpolate positive or negative scales
    /// with uniform multiplicative ratio steps (`rtm::scalar_eerp`).
    #[must_use]
    fn eerp(self, end: Self, alpha: Self) -> Self;

    /// Symmetric rounding to nearest integer where halfway cases (`±0.5`) round **away from zero**
    /// (`2.5 -> 3.0`, `-2.5 -> -3.0`), matching RTM / ACL track quantizers (`rtm::scalar_round_symmetric`).
    #[must_use]
    fn round_symmetric(self) -> Self;

    /// Banker's rounding (round half to even: `2.5 -> 2.0`, `1.5 -> 2.0`, `-2.5 -> -2.0`, `-0.3 -> -0.0`),
    /// preserving the IEEE-754 sign bit identically to `rtm::scalar_round_bankers`.
    #[must_use]
    fn round_bankers(self) -> Self;

    /// Fractional part `self - floor(self)` (`rtm::scalar_fraction`).
    #[must_use]
    fn fraction(self) -> Self;

    /// Reciprocal square root (`1.0 / sqrt(self)`, `rtm::scalar_sqrt_reciprocal`).
    #[must_use]
    fn sqrt_reciprocal(self) -> Self;

    /// Simultaneous `(sin, cos)` in `no_std` via `libm` (`rtm::scalar_sincos`).
    #[must_use]
    fn sincos_rtm(self) -> (Self, Self);

    /// Multiply-add `(self * mul) + add`, honoring `--features precise_math` when strict non-FMA
    /// cross-ISA bit parity is requested (`rtm::scalar_mul_add`).
    #[must_use]
    fn mul_add_rtm(self, mul: Self, add: Self) -> Self;

    /// Negative multiply-subtract `minuend - (self * mul)`, honoring `--features precise_math`
    /// (`rtm::scalar_neg_mul_sub`).
    #[must_use]
    fn neg_mul_sub_rtm(self, mul: Self, minuend: Self) -> Self;
}

/// Hardware-lowered `no_std` IEEE-754 `f32` square root via `wide` (avoids `libm` 0.2.16's
/// legacy non-VEX `sqrtss` inline assembly on AVX/AVX2 x86-64 targets).
#[inline]
#[must_use]
pub(crate) fn sqrt_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        wide::f32x4::splat(x).sqrt().to_array()[0]
    }
}

/// Hardware-lowered `no_std` IEEE-754 `f64` square root via `wide` (avoids `libm` 0.2.16's
/// legacy non-VEX `sqrtsd` inline assembly that triggers catastrophic AVX-to-SSE transition stalls).
#[inline]
#[must_use]
pub(crate) fn sqrt_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        wide::f64x2::splat(x).sqrt().to_array()[0]
    }
}

impl ScalarExt for f32 {
    #[inline]
    fn eerp(self, end: Self, alpha: Self) -> Self {
        self * libm::expf(libm::logf(end / self) * alpha)
    }

    #[inline]
    fn round_symmetric(self) -> Self {
        libm::roundf(self)
    }

    #[inline]
    fn round_bankers(self) -> Self {
        if !self.is_finite() || self.abs() >= 8_388_608.0 {
            return self;
        }
        // Guarded by |self| < 2^23: integer truncation and i32 -> f32 roundtrip are exact.
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        let (whole, whole_f) = {
            let w = self as i32;
            (w, w as f32)
        };
        let remainder = (self - whole_f).abs();
        let result = if remainder < 0.5 {
            whole_f
        } else if remainder > 0.5 || (whole % 2) != 0 {
            if self >= 0.0 {
                whole_f + 1.0
            } else {
                whole_f - 1.0
            }
        } else {
            whole_f
        };
        result.copysign(self)
    }

    #[inline]
    fn fraction(self) -> Self {
        (self - glam::Vec4::splat(self).floor().x) + 0.0
    }

    #[inline]
    fn sqrt_reciprocal(self) -> Self {
        1.0 / sqrt_f32(self)
    }

    #[inline]
    fn sincos_rtm(self) -> (Self, Self) {
        libm::sincosf(self)
    }

    #[inline]
    fn mul_add_rtm(self, mul: Self, add: Self) -> Self {
        #[cfg(all(
            not(feature = "precise_math"),
            any(
                all(target_arch = "x86_64", target_feature = "fma"),
                target_arch = "aarch64"
            )
        ))]
        {
            glam::Vec4::splat(self)
                .mul_add(glam::Vec4::splat(mul), glam::Vec4::splat(add))
                .x
        }
        #[cfg(not(all(
            not(feature = "precise_math"),
            any(
                all(target_arch = "x86_64", target_feature = "fma"),
                target_arch = "aarch64"
            )
        )))]
        {
            (self * mul) + add
        }
    }

    #[inline]
    fn neg_mul_sub_rtm(self, mul: Self, minuend: Self) -> Self {
        #[cfg(all(
            not(feature = "precise_math"),
            any(
                all(target_arch = "x86_64", target_feature = "fma"),
                target_arch = "aarch64"
            )
        ))]
        {
            glam::Vec4::splat(-self)
                .mul_add(glam::Vec4::splat(mul), glam::Vec4::splat(minuend))
                .x
        }
        #[cfg(not(all(
            not(feature = "precise_math"),
            any(
                all(target_arch = "x86_64", target_feature = "fma"),
                target_arch = "aarch64"
            )
        )))]
        {
            minuend - (self * mul)
        }
    }
}

impl ScalarExt for f64 {
    #[inline]
    fn eerp(self, end: Self, alpha: Self) -> Self {
        self * libm::exp(libm::log(end / self) * alpha)
    }

    #[inline]
    fn round_symmetric(self) -> Self {
        libm::round(self)
    }

    #[inline]
    fn round_bankers(self) -> Self {
        if !self.is_finite() || self.abs() >= 4_503_599_627_370_496.0 {
            return self;
        }
        // Guarded by |self| < 2^52: integer truncation and i64 -> f64 roundtrip are exact.
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        let (whole, whole_f) = {
            let w = self as i64;
            (w, w as f64)
        };
        let remainder = (self - whole_f).abs();
        let result = if remainder < 0.5 {
            whole_f
        } else if remainder > 0.5 || (whole % 2) != 0 {
            if self >= 0.0 {
                whole_f + 1.0
            } else {
                whole_f - 1.0
            }
        } else {
            whole_f
        };
        result.copysign(self)
    }

    #[inline]
    fn fraction(self) -> Self {
        (self - glam::DVec2::splat(self).floor().x) + 0.0
    }

    #[inline]
    fn sqrt_reciprocal(self) -> Self {
        1.0 / sqrt_f64(self)
    }

    #[inline]
    fn sincos_rtm(self) -> (Self, Self) {
        libm::sincos(self)
    }

    #[inline]
    fn mul_add_rtm(self, mul: Self, add: Self) -> Self {
        #[cfg(all(
            not(feature = "precise_math"),
            any(
                all(target_arch = "x86_64", target_feature = "fma"),
                target_arch = "aarch64"
            )
        ))]
        {
            wide::f64x2::from([self, 0.0])
                .mul_add(wide::f64x2::from([mul, 0.0]), wide::f64x2::from([add, 0.0]))
                .to_array()[0]
        }
        #[cfg(not(all(
            not(feature = "precise_math"),
            any(
                all(target_arch = "x86_64", target_feature = "fma"),
                target_arch = "aarch64"
            )
        )))]
        {
            (self * mul) + add
        }
    }

    #[inline]
    fn neg_mul_sub_rtm(self, mul: Self, minuend: Self) -> Self {
        #[cfg(all(
            not(feature = "precise_math"),
            any(
                all(target_arch = "x86_64", target_feature = "fma"),
                target_arch = "aarch64"
            )
        ))]
        {
            wide::f64x2::from([-self, 0.0])
                .mul_add(
                    wide::f64x2::from([mul, 0.0]),
                    wide::f64x2::from([minuend, 0.0]),
                )
                .to_array()[0]
        }
        #[cfg(not(all(
            not(feature = "precise_math"),
            any(
                all(target_arch = "x86_64", target_feature = "fma"),
                target_arch = "aarch64"
            )
        )))]
        {
            minuend - (self * mul)
        }
    }
}

/// Exponential scale interpolation (`start * (end / start)^alpha`, `rtm::scalar_eerp`).
#[inline]
#[must_use]
pub fn eerp<T: ScalarExt>(start: T, end: T, alpha: T) -> T {
    start.eerp(end, alpha)
}

/// Symmetric rounding (`±0.5` rounds away from zero, `rtm::scalar_round_symmetric`).
#[inline]
#[must_use]
pub fn round_symmetric<T: ScalarExt>(value: T) -> T {
    value.round_symmetric()
}

/// Banker's rounding (`±0.5` rounds to nearest even integer, `rtm::scalar_round_bankers`).
#[inline]
#[must_use]
pub fn round_bankers<T: ScalarExt>(value: T) -> T {
    value.round_bankers()
}

/// Fractional part `value - floor(value)` (`rtm::scalar_fraction`).
#[inline]
#[must_use]
pub fn fraction<T: ScalarExt>(value: T) -> T {
    value.fraction()
}

macro_rules! impl_angle_type {
    ($Name:ident, $Float:ty, $doc:expr) => {
        #[doc = $doc]
        #[repr(transparent)]
        #[must_use]
        #[derive(Copy, Clone, Debug, Default, PartialEq, PartialOrd, Pod, Zeroable)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        pub struct $Name(pub $Float);

        impl $Name {
            /// Creates an angle from radians.
            #[inline]
            pub const fn from_radians(rad: $Float) -> Self {
                Self(rad)
            }

            /// Creates an angle from degrees.
            #[inline]
            pub fn from_degrees(deg: $Float) -> Self {
                Self(deg.to_radians())
            }

            /// Returns the angle value in radians.
            #[inline]
            #[must_use]
            pub const fn to_radians(self) -> $Float {
                self.0
            }

            /// Returns the angle value in degrees.
            #[inline]
            #[must_use]
            pub fn to_degrees(self) -> $Float {
                self.0.to_degrees()
            }
        }

        impl Add for $Name {
            type Output = Self;
            #[inline]
            fn add(self, rhs: Self) -> Self {
                Self(self.0 + rhs.0)
            }
        }
        impl AddAssign for $Name {
            #[inline]
            fn add_assign(&mut self, rhs: Self) {
                self.0 += rhs.0;
            }
        }
        impl Sub for $Name {
            type Output = Self;
            #[inline]
            fn sub(self, rhs: Self) -> Self {
                Self(self.0 - rhs.0)
            }
        }
        impl SubAssign for $Name {
            #[inline]
            fn sub_assign(&mut self, rhs: Self) {
                self.0 -= rhs.0;
            }
        }
        impl Mul<$Float> for $Name {
            type Output = Self;
            #[inline]
            fn mul(self, rhs: $Float) -> Self {
                Self(self.0 * rhs)
            }
        }
        impl Mul<$Name> for $Float {
            type Output = $Name;
            #[inline]
            fn mul(self, rhs: $Name) -> $Name {
                $Name(self * rhs.0)
            }
        }
        impl MulAssign<$Float> for $Name {
            #[inline]
            fn mul_assign(&mut self, rhs: $Float) {
                self.0 *= rhs;
            }
        }
        impl Div<$Float> for $Name {
            type Output = Self;
            #[inline]
            fn div(self, rhs: $Float) -> Self {
                Self(self.0 / rhs)
            }
        }
        impl DivAssign<$Float> for $Name {
            #[inline]
            fn div_assign(&mut self, rhs: $Float) {
                self.0 /= rhs;
            }
        }
        impl Neg for $Name {
            type Output = Self;
            #[inline]
            fn neg(self) -> Self {
                Self(-self.0)
            }
        }

        impl AbsDiffEq for $Name {
            type Epsilon = $Float;
            fn default_epsilon() -> $Float {
                <$Float>::EPSILON
            }
            fn abs_diff_eq(&self, other: &Self, epsilon: $Float) -> bool {
                self.0.abs_diff_eq(&other.0, epsilon)
            }
        }
        impl RelativeEq for $Name {
            fn default_max_relative() -> $Float {
                <$Float>::EPSILON
            }
            fn relative_eq(&self, other: &Self, epsilon: $Float, max_relative: $Float) -> bool {
                self.0.relative_eq(&other.0, epsilon, max_relative)
            }
        }
        impl UlpsEq for $Name {
            fn default_max_ulps() -> u32 {
                4
            }
            fn ulps_eq(&self, other: &Self, epsilon: $Float, max_ulps: u32) -> bool {
                self.0.ulps_eq(&other.0, epsilon, max_ulps)
            }
        }
    };
}

impl_angle_type!(Anglef, f32, "Typed `f32` angle stored in radians.");
impl_angle_type!(Angled, f64, "Typed `f64` angle stored in radians.");

/// Constructs an [`Anglef`] from radians.
#[inline]
pub const fn radians(rad: f32) -> Anglef {
    Anglef::from_radians(rad)
}

/// Constructs an [`Anglef`] from degrees.
#[inline]
pub fn degrees(deg: f32) -> Anglef {
    Anglef::from_degrees(deg)
}

/// Constructs an [`Angled`] from `f64` radians.
#[inline]
pub const fn radians_d(rad: f64) -> Angled {
    Angled::from_radians(rad)
}

/// Constructs an [`Angled`] from `f64` degrees.
#[inline]
pub fn degrees_d(deg: f64) -> Angled {
    Angled::from_degrees(deg)
}
