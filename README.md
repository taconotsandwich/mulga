# mulga

[![Crates.io](https://img.shields.io/crates/v/mulga.svg)](https://crates.io/crates/mulga)
[![Docs.rs](https://docs.rs/mulga/badge.svg)](https://docs.rs/mulga)
[![CI](https://github.com/taconotsandwich/mulga/actions/workflows/ci.yml/badge.svg)](https://github.com/taconotsandwich/mulga/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`mulga` (*Acacia aneura*) is a 100% safe (`#![forbid(unsafe_code)]`), `#![no_std]` realtime transform and quantization math library built on [`glam`](https://crates.io/crates/glam) and [`glamx`](https://crates.io/crates/glamx), providing behavioral parity with Nicholas Frechette's [Realtime Math (`nfrechette/rtm` v2.4.99)](https://github.com/nfrechette/rtm).

## Installation

```toml
[dependencies]
mulga = "0.1"
```

For `#![no_std]` targets without `std`:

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

## Transform & Quantization Surface

All transforms follow `glam`'s column-vector convention (`world = parent * child`, `transform * point`) and `(translation, rotation, scale)` constructor order:

- **`Vq` / `DVq` (`Pose3A` / `DPose3`)**: 2-register rigid `SE(3)` transform (`rotation` + `translation`), with `VqPod` zero-copy storage.
- **`Vqs` / `DVqs`**: 2-register similarity transform (`rotation` + `translation` + uniform `scale` in `.w`, `bytemuck::Pod`) with `eerp` exponential scale `slerp` and zero-crossing linear fallback.
- **`Vqv` / `DVqv` (`Qvv` / `DQvv`)**: 3-register non-uniform scale bone transform with exact `inverse_transform_point3`, negative-scale reflection fallback, skeletal hierarchy evaluation (`eval_hierarchy_to_mat4` / `try_eval_hierarchy_to_mat4`), and `VqvPod` (`QvvPod`) storage.
- **`Vqm` / `DVqm`**: 4-register full scale/shear/reflection affine transform (`p' = t + R * (M * p)`), preserving RTM's quiet-NaN identity fast-path flag in `VqmPod` / `DVqmPod`, with RTM Gram-Schmidt (`from_affine`) and `glamx::Svd3` polar (`from_affine_polar`) decomposition.
- **Quantization & Utilities (`packing`, `quat_ext`, `scalar`, `camera`)**: `+W` hemisphere normalization (`ensure_positive_w`), `drop-W` reconstruction (`from_positive_w`), smallest-three `u32` quaternion packing, 4-wide/8-wide `f16` vector/slice packing, `eerp`, `round_symmetric`, `round_bankers`, and DirectX `[0, 1]` LH camera adapters.

General linear algebra, SIMD masks/swizzles, integer vectors, half-floats, and `#![no_std]` transcendentals are delegated directly to `glam`, `glamx`, `half`, `bytemuck`, `libm`, and `approx` (all re-exported at the crate root).

## Cargo Features

| Feature | Default | Description |
| :--- | :---: | :--- |
| `std` | Yes | Enables `alloc` and forwards `std` to `glam`, `glamx`, `approx`, and `half` |
| `alloc` | via `std` | Enables heap-backed helpers (`half/alloc`) |
| `mint` | No | Enables `mint` math interoperability on `glam` types |
| `serde` | No | Enables `#![no_std]` `Serialize` / `Deserialize` across transform types |
| `precise_math` | No | Disables FMA contraction in `ScalarExt::mul_add_rtm` / `neg_mul_sub_rtm` |

## Workspace Layout

- **`crates/mulga`**: Publishable core Rust crate (`#![no_std]`, `#![forbid(unsafe_code)]`).
- **`crates/mulga-ffi`**: C11 ABI static/shared library (`include/mulga_ffi.h`) matching `rtm` under `RTM_NO_INTRINSICS` (`publish = false`).
- **`crates/mulga-wasm`** & **`ts/`**: `wasm-bindgen` WebAssembly (`+simd128`) bindings and TypeScript differential/stress test suite (`publish = false`).
- **`c_rtm_tests/`**: Pure C11 ABI checks and 11 unmodified upstream `nfrechette/rtm` v2.4.99 Catch2 suites (37 test cases, 4,211 assertions).
- **`formal_proofs/`**: Z3 SMT theorems (`verify_z3.py`), multi-ISA SIMD & zero-unwind binary checks (`verify_codegen_ir.py`), 24-mutant audit (`run_mutation_audit.py`), and 12 Kani harnesses.

## Benchmarks

See **[`BENCHMARKS.md`](BENCHMARKS.md)** for the full head-to-head report against C++ `nfrechette/rtm` (**22 / 22** benchmarks faster than C++ `rtm`, geomean `0.655x` / `1.53x` faster, `0 B` heap).

## Verification Commands

```bash
# Core crate tests (no_std, all-features, precise_math, doc-tests)
cargo test -p mulga --no-default-features --lib --test behavior_parity
cargo test -p mulga --all-features --lib --test behavior_parity
cargo test -p mulga --features precise_math --lib --test behavior_parity
cargo test -p mulga --doc

# C ABI + unmodified upstream nfrechette/rtm Catch2 suites
cargo test -p mulga-ffi -- --nocapture
./c_rtm_tests/run_c_tests.sh
```

## Credits & License

All mathematical design, transform representations, numerical edge-case semantics, and the upstream Catch2 verification suite originate from **Nicholas Frechette** and the [`nfrechette/rtm`](https://github.com/nfrechette/rtm) / [`nfrechette/acl`](https://github.com/nfrechette/acl) contributors. For C or C++ projects, use upstream [`nfrechette/rtm`](https://github.com/nfrechette/rtm) directly.

Licensed under the [MIT License](LICENSE).
