//! Half-precision (`f16`) vector/slice packing and quaternion `drop-W` / smallest-three quantization
//! (`rtm/packing/*.h`), built on `half` (`HalfFloatSliceExt` 4-wide/8-wide SIMD conversions), `bytemuck`, and `glam`.

use glam::{DQuat, DVec3, Quat, Vec3, Vec4};
use half::f16;
use half::slice::HalfFloatSliceExt;

use crate::quat_ext::{DQuatExt, QuatExt};
use crate::scalar::ScalarExt;

/// Converts a `glam::Vec4` to four IEEE-754 `binary16` (`f16`) values,
/// dispatching 4-wide hardware SIMD (`F16C` / `NEON fp16`) via [`HalfFloatSliceExt`].
#[inline]
#[must_use]
pub fn pack_vec4_f16(input: Vec4) -> [f16; 4] {
    let mut out = [f16::ZERO; 4];
    out.convert_from_f32_slice(&input.to_array());
    out
}

/// Packs a `glam::Vec4` into raw `u16` `binary16` bit patterns (`rtm::vector_pack_half`),
/// using 4-wide SIMD slice conversion and zero-copy `bytemuck::cast`.
#[inline]
#[must_use]
pub fn vector_pack_half(input: Vec4) -> [u16; 4] {
    bytemuck::cast(pack_vec4_f16(input))
}

/// Unpacks four IEEE-754 `binary16` (`f16`) values into a `glam::Vec4`,
/// dispatching 4-wide hardware SIMD (`F16C` / `NEON fp16`) via [`HalfFloatSliceExt`].
#[inline]
#[must_use]
pub fn unpack_vec4_f16(input: [f16; 4]) -> Vec4 {
    let mut out = [0.0f32; 4];
    input.convert_to_f32_slice(&mut out);
    Vec4::from_array(out)
}

/// Unpacks 4 raw `u16` `binary16` bit patterns into a `glam::Vec4` (`rtm::vector_unpack_half`).
#[inline]
#[must_use]
pub fn vector_unpack_half(input: [u16; 4]) -> Vec4 {
    unpack_vec4_f16(bytemuck::cast(input))
}

/// Writes 4 `binary16` lanes directly into a `u16` slice (`len >= 4`).
///
/// # Panics
///
/// Panics if `out.len() < 4`.
#[inline]
pub fn vector_pack_half_to_slice(input: Vec4, out: &mut [u16]) {
    bytemuck::cast_slice_mut::<u16, f16>(&mut out[..4]).convert_from_f32_slice(&input.to_array());
}

/// Unpacks the first 4 `u16` elements of a slice as `binary16` into a `glam::Vec4`.
///
/// # Panics
///
/// Panics if `input.len() < 4`.
#[inline]
#[must_use]
pub fn vector_unpack_half_from_slice(input: &[u16]) -> Vec4 {
    let mut out = [0.0f32; 4];
    bytemuck::cast_slice::<u16, f16>(&input[..4]).convert_to_f32_slice(&mut out);
    Vec4::from_array(out)
}

/// Batch-converts an arbitrary-length `f32` slice into IEEE-754 `binary16` `u16` bit patterns,
/// dispatching 8-wide `256-bit` AVX2 (`vcvtps2ph %ymm`) or ARM64 `NEON fp16` SIMD loops via [`HalfFloatSliceExt`].
///
/// # Panics
///
/// Panics if `input.len() != out.len()`.
#[inline]
pub fn pack_f32_slice_to_half(input: &[f32], out: &mut [u16]) {
    bytemuck::cast_slice_mut::<u16, f16>(out).convert_from_f32_slice(input);
}

/// Batch-converts an arbitrary-length `u16` `binary16` slice into `f32` values,
/// dispatching 8-wide `256-bit` AVX2 (`vcvtph2ps %ymm`) or ARM64 `NEON fp16` SIMD loops via [`HalfFloatSliceExt`].
///
/// # Panics
///
/// Panics if `input.len() != out.len()`.
#[inline]
pub fn unpack_half_slice_to_f32(input: &[u16], out: &mut [f32]) {
    bytemuck::cast_slice::<u16, f16>(input).convert_to_f32_slice(out);
}

/// Batch-converts a slice of `glam::Vec4` vectors into `[u16; 4]` `binary16` blocks using wide SIMD.
///
/// # Panics
///
/// Panics if `input.len() != out.len()`.
#[inline]
pub fn pack_vec4_slice_to_half(input: &[Vec4], out: &mut [[u16; 4]]) {
    let src: &[f32] = bytemuck::cast_slice(input);
    let dst: &mut [f16] = bytemuck::cast_slice_mut(out);
    dst.convert_from_f32_slice(src);
}

/// Batch-converts a slice of `[u16; 4]` `binary16` blocks into `glam::Vec4` vectors using wide SIMD.
///
/// # Panics
///
/// Panics if `input.len() != out.len()`.
#[inline]
pub fn unpack_half_slice_to_vec4(input: &[[u16; 4]], out: &mut [Vec4]) {
    let src: &[f16] = bytemuck::cast_slice(input);
    let dst: &mut [f32] = bytemuck::cast_slice_mut(out);
    src.convert_to_f32_slice(dst);
}

/// Packs a `glam::Vec3` into 3 raw `u16` `binary16` bit patterns.
#[inline]
#[must_use]
pub fn pack_vec3_half(input: Vec3) -> [u16; 3] {
    let h = vector_pack_half(input.extend(0.0));
    [h[0], h[1], h[2]]
}

/// Unpacks 3 raw `u16` `binary16` bit patterns into a `glam::Vec3`.
#[inline]
#[must_use]
pub fn unpack_vec3_half(input: [u16; 3]) -> Vec3 {
    vector_unpack_half([input[0], input[1], input[2], 0]).truncate()
}

/// Normalizes `input` into the `+W` hemisphere and drops `.w`, returning `[x, y, z]`
/// for ACL `quatf_drop_w` track encoding.
#[inline]
#[must_use]
pub fn quat_pack_drop_w(input: Quat) -> Vec3 {
    let pos = input.normalize_deterministic().ensure_positive_w();
    Vec3::new(pos.x, pos.y, pos.z)
}

/// Reconstructs a `+W` quaternion from a dropped-W `[x, y, z]` vector.
#[inline]
#[must_use]
pub fn quat_unpack_drop_w(xyz: Vec3) -> Quat {
    Quat::from_positive_w(xyz)
}

/// Double-precision `+W` drop-W encoder.
#[inline]
#[must_use]
pub fn dquat_pack_drop_w(input: DQuat) -> DVec3 {
    let pos = input.normalize_deterministic().ensure_positive_w();
    DVec3::new(pos.x, pos.y, pos.z)
}

/// Double-precision `+W` drop-W decoder.
#[inline]
#[must_use]
pub fn dquat_unpack_drop_w(xyz: DVec3) -> DQuat {
    DQuat::from_positive_w(xyz)
}

/// Packs a unit `Quat` into a compact 32-bit smallest-three word
/// (`2`-bit largest component index + `3 x 10`-bit components in `[-1/sqrt(2), +1/sqrt(2)]`).
#[inline]
#[must_use]
pub fn quat_pack_smallest3_u32(input: Quat) -> u32 {
    let q = input.normalize_deterministic();
    let a = q.to_array();
    let ax = a[0].abs();
    let ay = a[1].abs();
    let az = a[2].abs();
    let aw = a[3].abs();

    let (mut max_idx, mut max_abs, mut max_val) = (0u32, ax, a[0]);
    if ay > max_abs {
        max_idx = 1;
        max_abs = ay;
        max_val = a[1];
    }
    if az > max_abs {
        max_idx = 2;
        max_abs = az;
        max_val = a[2];
    }
    if aw > max_abs {
        max_idx = 3;
        max_val = a[3];
    }

    let sign = if max_val < 0.0 { -1.0_f32 } else { 1.0_f32 };
    let (v0, v1, v2) = match max_idx {
        0 => (a[1] * sign, a[2] * sign, a[3] * sign),
        1 => (a[0] * sign, a[2] * sign, a[3] * sign),
        2 => (a[0] * sign, a[1] * sign, a[3] * sign),
        _ => (a[0] * sign, a[1] * sign, a[2] * sign),
    };

    let enc = |val: f32| -> u32 {
        let scaled = val * core::f32::consts::SQRT_2;
        let norm = ((scaled * 0.5) + 0.5).clamp(0.0, 1.0);
        // `norm` is clamped to `[0.0, 1.0]`, so `round_symmetric(norm * 1023.0)` lies in `[0.0, 1023.0]`.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let q10 = (norm * 1023.0).round_symmetric() as u32;
        q10.min(1023)
    };

    (max_idx << 30) | (enc(v0) << 20) | (enc(v1) << 10) | enc(v2)
}

/// Unpacks a 32-bit smallest-three quaternion produced by [`quat_pack_smallest3_u32`].
#[inline]
#[must_use]
pub fn quat_unpack_smallest3_u32(packed: u32) -> Quat {
    #[allow(clippy::cast_possible_truncation)]
    let (b0, b1, b2) = (
        ((packed >> 20) & 0x3FF) as u16,
        ((packed >> 10) & 0x3FF) as u16,
        (packed & 0x3FF) as u16,
    );
    let c0 = f32::from(b0) / 1023.0;
    let c1 = f32::from(b1) / 1023.0;
    let c2 = f32::from(b2) / 1023.0;

    let decode = |u: f32| ((u * 2.0) - 1.0) * core::f32::consts::FRAC_1_SQRT_2;
    let v0 = decode(c0);
    let v1 = decode(c1);
    let v2 = decode(c2);
    let rem_sq = ((1.0 - (v0 * v0)) - (v1 * v1)) - (v2 * v2);
    let largest = crate::scalar::sqrt_f32(rem_sq.abs());

    let out = match (packed >> 30) & 0x3 {
        0 => [largest, v0, v1, v2],
        1 => [v0, largest, v1, v2],
        2 => [v0, v1, largest, v2],
        _ => [v0, v1, v2, largest],
    };
    Quat::from_array(out).normalize_deterministic()
}
