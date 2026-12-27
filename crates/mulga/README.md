# mulga

[![Crates.io](https://img.shields.io/crates/v/mulga.svg)](https://crates.io/crates/mulga)
[![Docs.rs](https://docs.rs/mulga/badge.svg)](https://docs.rs/mulga)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/taconotsandwich/mulga/blob/main/LICENSE)

`mulga` (*Acacia aneura*) is a **100% safe (`#![forbid(unsafe_code)]`)**, **`#![no_std]`** realtime transform and quantization math crate built on [`glam`](https://crates.io/crates/glam) and [`glamx`](https://crates.io/crates/glamx), providing behavioral parity with Nicholas Frechette's [Realtime Math (`nfrechette/rtm` v2.4.99)](https://github.com/nfrechette/rtm).

## Installation

```toml
[dependencies]
mulga = "0.1"
```

For `#![no_std]` targets:

```toml
[dependencies]
mulga = { version = "0.1", default-features = false }
```

## Quick Start

```rust
use mulga::prelude::*;
use mulga::{quat_pack_smallest3_u32, quat_unpack_smallest3_u32};

let parent = Vqv::new(Vec3::new(0.0, 1.0, 0.0), Quat::from_rotation_y(0.5), Vec3::ONE);
let child = Vqv::new(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, Vec3::splat(2.0));
let world = parent * child;

let p = Vec3::new(0.5, 0.25, -0.5);
let roundtrip = world.inverse_transform_point3(world.transform_point3(p));
assert!((roundtrip - p).length() < 1e-5);

let packed = quat_pack_smallest3_u32(parent.rotation);
let unpacked = quat_unpack_smallest3_u32(packed);
assert!(parent.rotation.abs_diff_eq(unpacked, 1e-2));
```

## Highlights

All transforms use `glam`'s column-vector convention (`world = parent * child`, `transform * point`) and `(translation, rotation, scale)` constructor order:

- **`Vq` / `DVq` (`Pose3A` / `DPose3`)**: 2-register rigid `SE(3)` transforms (`VqPod` for `bytemuck::Pod` storage).
- **`Vqs` / `DVqs`**: 2-register similarity transforms (`rotation`, `translation`, uniform `scale` in `.w`, `bytemuck::Pod`) with `eerp` exponential scale `slerp` and zero-crossing fallback.
- **`Vqv` / `DVqv` (`Qvv` / `DQvv`)**: 3-register non-uniform scale bone transforms with exact `inverse_transform_point3`, reflection fallback, topological hierarchy evaluation (`eval_hierarchy_to_mat4` / `try_eval_hierarchy_to_mat4`), and `VqvPod` storage.
- **`Vqm` / `DVqm`**: 4-register full scale/shear/reflection affine transforms (`VqmPod` / `DVqmPod` wire types with RTM's quiet-NaN identity flag, Gram-Schmidt `from_affine`, and `glamx::Svd3` polar `from_affine_polar`).
- **Quantization & Math Helpers**: `+W` hemisphere normalization (`ensure_positive_w`), `drop-W` reconstruction (`from_positive_w`), smallest-three `u32` packing, 4-wide/8-wide `f16` vector/slice packing, `eerp`, `round_symmetric`, `round_bankers`, and DirectX `[0, 1]` LH camera helpers.

## Upstream Delegation Stack

| Crate | Delegated Surface |
| :--- | :--- |
| `glam` (`0.33`) | Float/integer SIMD vectors, masks, swizzles, quaternions, matrices, `Affine3A`, LH/RH camera projections |
| `glamx` (`0.3`) | Rigid `SE(3)` poses (`Pose3A` / `Vq`, `DPose3` / `DVq`), `MatExt`, `3x3` SVD & eigendecomposition |
| `libm` (`0.2`) | Pure-Rust `#![no_std]` IEEE-754 transcendentals |
| `half` (`2.7`) | IEEE-754 `binary16` (`f16`) conversions |
| `bytemuck` (`1.25`) | Safe zero-copy `Pod` / `Zeroable` byte & bitmask casting |
| `approx` (`0.5`) | `AbsDiffEq`, `RelativeEq`, and `UlpsEq` implementations |

## Cargo Features

| Feature | Default | Description |
| :--- | :---: | :--- |
| `std` | Yes | Enables `alloc` and forwards `std` to upstream dependencies |
| `alloc` | via `std` | Enables `half/alloc` |
| `mint` | No | Enables `mint` math interoperability on `glam` types |
| `serde` | No | Enables `#![no_std]` `Serialize` / `Deserialize` |
| `precise_math` | No | Disables FMA contraction inside `ScalarExt::mul_add_rtm` / `neg_mul_sub_rtm` |

C ABI (`mulga-ffi`), WebAssembly SIMD128 (`mulga-wasm`), Catch2 parity tests, formal proofs, and [benchmarks](https://github.com/taconotsandwich/mulga/blob/main/BENCHMARKS.md) live in the [GitHub repository](https://github.com/taconotsandwich/mulga).

## Credits & License

All mathematical design, transform layouts, and verification suites originate from **Nicholas Frechette** and the [`nfrechette/rtm`](https://github.com/nfrechette/rtm) & [`nfrechette/acl`](https://github.com/nfrechette/acl) contributors. Licensed under the [MIT License](https://github.com/taconotsandwich/mulga/blob/main/LICENSE).
