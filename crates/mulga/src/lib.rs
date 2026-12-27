//! # `mulga`
//!
//! A `100%` safe (`#![forbid(unsafe_code)]`), `#![no_std]` cross-platform SIMD realtime math
//! and transform library built on **`glam`** and **`glamx`**, providing behavioral parity
//! with Nicholas Frechette's **Realtime Math (`nfrechette/rtm` v2.4.99)** while delegating
//! general linear algebra, SIMD masks/swizzles, integer vectors, camera projections, half-floats,
//! and `#![no_std]` transcendentals directly to upstream Rust crates.
//!
//! All algorithmic and mathematical credit belongs entirely to **Nicholas Frechette** and the
//! upstream `rtm` / `acl` contributors (MIT License); this crate exists solely as a self-serving
//! safe `#![no_std]` Rust port for native `glam` / `glamx` integration.
//!
//! ## Upstream Crate Delegation vs. Skipped C++ Surface
//!
//! - **Delegated to Upstream Crates (`glam`, `glamx`, `libm`, `half`, `bytemuck`, `approx`)**:
//!   - Float & integer SIMD vectors (`Vec2..4`, `Vec3A`, `DVec2..4`, `IVec2..4`, `UVec2..4`,
//!     `I64Vec2..4`, `U64Vec2..4`, `I16Vec2..4`, `U16Vec2..4`, `I8Vec2..4`, `U8Vec2..4`),
//!     unified comparison/select masks (`BVec2..4`, `BVec3A`, `BVec4A` across `f32`/`f64`/`i32`/`i64`),
//!     and single-vector swizzles (`Vec2Swizzles`, `Vec3Swizzles`, `Vec4Swizzles`).
//!   - Quaternions (`Quat`, `DQuat`), matrices (`Mat2..4`, `Mat3A`, `DMat2..4`), `3x4` affine
//!     transforms (`Affine3`, `Affine3A` / `Matrix3x4`, `DAffine3` / `DMatrix3x4`), left-handed
//!     DirectX `[0, 1]` camera/projection helpers ([`glam_camera::lh`], [`dcamera::lh`], [`camera`]),
//!     rigid `SE(3)` poses (`Pose3A` / `Vq`, `Pose3` / `VqPod`, `DPose3` / `DVq`), and `3x3` SVD /
//!     eigendecomposition (`Svd3A`, `DSvd3`).
//!   - `#![no_std]` IEEE-754 transcendentals ([`libm`]), scalar interpolation ([`FloatExt`]),
//!     `binary16` packing ([`half::f16`]), safe zero-copy casting ([`bytemuck`]), and tolerance
//!     traits ([`approx`]).
//! - **Authored RTM Transform & ACL Quantization Extensions**:
//!   - [`Vqs`] / [`DVqs`]: 2-register similarity group (`rotation` + `translation` + uniform `scale` in `.w`)
//!     with `eerp` exponential scale `slerp` and zero-crossing linear fallback.
//!   - [`Vqv`] / [`DVqv`] (aliased as [`Qvv`] / [`DQvv`] for `acl`): Non-uniform scale bone transform
//!     with exact [`Vqv::inverse_transform_point3`], negative-scale reflection fallback via `Affine3A`,
//!     topological skeletal hierarchy evaluation ([`Vqv::eval_hierarchy_to_mat4`] and fallible
//!     [`Vqv::try_eval_hierarchy_to_mat4`]), and zero-padding [`VqvPod`] (`QvvPod`) `bytemuck::Pod` storage.
//!   - [`Vqm`] / [`DVqm`]: 4-register full scale/shear/reflection affine group (`p' = t + R * (M * p)`),
//!     encapsulating RTM's quiet-NaN identity flag (`0x7FC0_0001` / `0x7FF8_0000_2000_0000`) behind
//!     explicit [`VqmPod`] / [`DVqmPod`] wire layouts and supporting exact polar decomposition from
//!     arbitrary `Affine3A` / `DAffine3` via `glamx::Svd3`.
//!   - [`packing`], [`quat_ext`], [`scalar`]: `+W` hemisphere normalization (`ensure_positive_w`,
//!     handling `-0.0` sign bits), `drop-W` reconstruction (`from_positive_w` using `((1 - x²) - y²) - z²`),
//!     smallest-three `u32` quantization, 4-wide & 8-wide SIMD `f16` vector/slice packing, `eerp`,
//!     `round_symmetric`, and `round_bankers`.
//! - **Intentionally Skipped (Unmirrorable C++ RTM Constructs)**:
//!   - C++ row-vector multiply order (`a * b` = `local * parent`) and `(rotation, translation, scale)`
//!     constructor order (use standard `glam` column-vector `parent * child` and `(translation, rotation, scale)`).
//!   - Two-vector cross-register `rtm::vector_mix<mix4>` template shuffles (single-vector shuffles use
//!     `Vec*Swizzles`; lane blends use `Vec4::select`).
//!   - RTM's custom minimax polynomial trig coefficients (delegated directly to [`libm`]) and C++
//!     `scalarf`/`scalard` register wrapper structs or raw `float*` load/store helpers.
//!
//! ## Quick Start
//!
//! ```
//! use mulga::prelude::*;
//! use mulga::{quat_pack_smallest3_u32, quat_unpack_smallest3_u32};
//!
//! let parent = Vqv::new(Vec3::new(0.0, 1.0, 0.0), Quat::from_rotation_y(0.5), Vec3::ONE);
//! let child = Vqv::new(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, Vec3::splat(2.0));
//! let world = parent * child;
//!
//! let p = Vec3::new(0.5, 0.25, -0.5);
//! let roundtrip = world.inverse_transform_point3(world.transform_point3(p));
//! assert!((roundtrip - p).length() < 1e-5);
//!
//! let packed = quat_pack_smallest3_u32(parent.rotation);
//! let unpacked = quat_unpack_smallest3_u32(packed);
//! assert!(parent.rotation.abs_diff_eq(unpacked, 1e-2));
//! ```

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs, clippy::pedantic)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "std")]
extern crate std;

pub(crate) mod private {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for glam::Quat {}
    impl Sealed for glam::DQuat {}
}

pub use approx;
pub use bytemuck;
pub use glamx;
pub use glamx::glam;
pub use half;
pub use libm;

pub mod camera;
pub mod packing;
pub mod quat_ext;
pub mod scalar;
pub mod vqm;
pub mod vqs;
pub mod vqv;

// Core glam & glamx re-exports (including integer SIMD vectors, masks, swizzles, and LH/RH camera modules)
pub use glam::{
    camera as glam_camera, dcamera, swizzles, Affine2, Affine3, Affine3A, BVec2, BVec3, BVec3A,
    BVec4, BVec4A, DAffine2, DAffine3, DMat2, DMat3, DMat4, DQuat, DVec2, DVec3, DVec4, EulerRot,
    FloatExt, I16Vec2, I16Vec3, I16Vec4, I64Vec2, I64Vec3, I64Vec4, I8Vec2, I8Vec3, I8Vec4, IVec2,
    IVec3, IVec4, Mat2, Mat3, Mat3A, Mat4, Quat, U16Vec2, U16Vec3, U16Vec4, U64Vec2, U64Vec3,
    U64Vec4, U8Vec2, U8Vec3, U8Vec4, UVec2, UVec3, UVec4, Vec2, Vec2Swizzles, Vec3, Vec3A,
    Vec3Swizzles, Vec4, Vec4Swizzles,
};
pub use glamx::{
    DPose2, DPose3, DRot2, DRot3, DSvd2, DSvd3, DSymmetricEigen2, DSymmetricEigen3, MatExt, Pose2,
    Pose3, Pose3A, Rot2, Rot3, Svd2, Svd3, Svd3A, SymmetricEigen2, SymmetricEigen3,
    SymmetricEigen3A,
};

// RTM-compatible ergonomic type aliases over glam / glamx
/// Rigid `SE(3)` 3D transform (`rotation` + `translation`, SIMD-aligned), backed by [`glamx::Pose3A`].
pub type Vq = Pose3A;
/// Zero-copy `bytemuck::Pod` rigid 3D transform, backed by [`glamx::Pose3`].
pub type VqPod = Pose3;
/// Double-precision rigid `SE(3)` 3D transform, backed by [`glamx::DPose3`].
pub type DVq = DPose3;

/// `3x4` single-precision affine transform matrix, backed by [`glam::Affine3A`].
pub type Matrix3x4 = Affine3A;
/// `3x4` double-precision affine transform matrix, backed by [`glam::DAffine3`].
pub type DMatrix3x4 = DAffine3;

// Mulga RTM transform & quantization exports
pub use camera::{
    matrix_look_at, matrix_look_at_a, matrix_look_at_d, matrix_look_to, matrix_look_to_a,
    matrix_look_to_d, proj_orthographic, proj_orthographic_d, proj_perspective, proj_perspective_d,
    proj_perspective_fov, proj_perspective_fov_d, view_look_at, view_look_at_a, view_look_at_d,
    view_look_to, view_look_to_a, view_look_to_d,
};
pub use packing::{
    dquat_pack_drop_w, dquat_unpack_drop_w, pack_f32_slice_to_half, pack_vec3_half, pack_vec4_f16,
    pack_vec4_slice_to_half, quat_pack_drop_w, quat_pack_smallest3_u32, quat_unpack_drop_w,
    quat_unpack_smallest3_u32, unpack_half_slice_to_f32, unpack_half_slice_to_vec4,
    unpack_vec3_half, unpack_vec4_f16, vector_pack_half, vector_pack_half_to_slice,
    vector_unpack_half, vector_unpack_half_from_slice,
};
pub use quat_ext::{
    dquat_ensure_positive_w, dquat_from_positive_w, quat_ensure_positive_w, quat_from_positive_w,
    quat_from_positive_w_4, quat_from_positive_w_slice, quat_nlerp_4, quat_nlerp_slice,
    quat_normalize_4_deterministic, quat_normalize_slice_deterministic, DQuatExt, QuatExt,
    QUAT_NEAR_IDENTITY_THRESHOLD_F32, QUAT_NEAR_IDENTITY_THRESHOLD_F64,
};
pub use scalar::{
    degrees, degrees_d, eerp, fraction, radians, radians_d, round_bankers, round_symmetric, Angled,
    Anglef, ScalarExt, MULGA_VERSION, RTM_VERSION_MAJOR, RTM_VERSION_MINOR, RTM_VERSION_PATCH,
    VQM_IDENTITY_SCALE_SHEAR_FLAG_F32, VQM_IDENTITY_SCALE_SHEAR_FLAG_F64,
};
pub use vqm::{DVqm, DVqmPod, Vqm, VqmPod};
pub use vqs::{DVqs, Vqs};
pub use vqv::{DQvv, DQvvPod, DVqv, DVqvPod, HierarchyError, Qvv, QvvPod, Vqv, VqvPod};

/// Prelude module re-exporting all transform types, extension traits, `approx` traits, and `glam`/`glamx` primitives.
pub mod prelude {
    pub use crate::{
        degrees, degrees_d, eerp, fraction, pack_f32_slice_to_half, pack_vec4_slice_to_half,
        radians, radians_d, round_bankers, round_symmetric, unpack_half_slice_to_f32,
        unpack_half_slice_to_vec4, Affine3, Affine3A, Angled, Anglef, BVec2, BVec3, BVec3A, BVec4,
        BVec4A, DAffine3, DMat3, DMat4, DMatrix3x4, DPose3, DQuat, DQuatExt, DQvv, DQvvPod, DVec2,
        DVec3, DVec4, DVq, DVqm, DVqmPod, DVqs, DVqv, DVqvPod, HierarchyError, I64Vec2, I64Vec3,
        I64Vec4, IVec2, IVec3, IVec4, Mat3, Mat3A, Mat4, MatExt, Matrix3x4, Pose3, Pose3A, Quat,
        QuatExt, Qvv, QvvPod, ScalarExt, U64Vec2, U64Vec3, U64Vec4, UVec2, UVec3, UVec4, Vec2,
        Vec2Swizzles, Vec3, Vec3A, Vec3Swizzles, Vec4, Vec4Swizzles, Vq, VqPod, Vqm, VqmPod, Vqs,
        Vqv, VqvPod,
    };
    pub use approx::{AbsDiffEq, RelativeEq, UlpsEq};
}

#[cfg(any(kani, test))]
mod kani_proofs;
