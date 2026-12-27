# `mulga` Performance, Memory & Multi-ISA Codegen Benchmarks

Comprehensive head-to-head profile of **`mulga`** (`#![no_std]`, `#![forbid(unsafe_code)]`) against upstream C++17 **[`nfrechette/rtm` v2.4.99](https://github.com/nfrechette/rtm)** across all **22** realtime math, skeletal transform, dual-precision (`f64`), 12-DOF shear (`Vqm`), half-float packing, and camera workloads, plus struct layout and multi-architecture codegen metrics.

## 1. Test Environment & Benchmark Methodology

### 1.1 Hardware, OS & Toolchain Environment

| Component | Specification |
|:---|:---|
| **CPU** | Intel Xeon Platinum 8481C (Sapphire Rapids, Family 6, Model 143, Stepping 8), `x86_64`, 2 cores (`1` thread/core, single-threaded execution) |
| **CPU Cache Hierarchy** | `48 KiB` L1d, `32 KiB` L1i, `2 MiB` L2, `105 MiB` L3 (1 NUMA node) |
| **Target ISA Level** | `x86-64-v3` (AVX2 + FMA + F16C + BMI1/BMI2; AVX-512 explicitly excluded via `-march=x86-64-v3` / `-C target-cpu=x86-64-v3` for fair desktop/console parity) |
| **Memory & System Allocator** | `7.8 GiB` RAM (`0 B` swap), GNU `glibc 2.36` (`Debian GLIBC 2.36-9+deb12u14`) system allocator |
| **OS & Kernel** | Debian GNU/Linux 12 (Bookworm), Linux `6.12.105+` (`x86_64`, KVM) |
| **Rust Toolchain** | `rustc 1.100.1 (20ddd0171 2026-11-25)`, **LLVM `23.1.5`** (`-C opt-level=3 -C target-cpu=x86-64-v3`) |
| **C / C++17 Baseline Toolchain** | `gcc` / `g++ 12.2.0` (`Debian 12.2.0-14+deb12u1`, `-std=c++17 -O3 -march=x86-64-v3 -DNDEBUG`) |
| **ARM64 Cross-Verification** | `aarch64-unknown-linux-gnu` NEON (`aarch64-linux-gnu-g++ 12.2.0` + `qemu-aarch64 7.2.22`) |
| **WebAssembly SIMD128 Runtime** | `wasm32-unknown-unknown` (`-C target-feature=+simd128`), `wasm-bindgen 0.2.130`, Node.js `v18.20.4` (V8 SIMD128 + WASI C++17 oracle) |
| **Formal Verification Solver** | Z3 SMT Solver `4.8.12` (`z3-solver` Python bindings) + Nightly Miri |

### 1.2 Measurement Protocol

- **Compilers & Target ISA**:
  - **Upstream C++17**: `g++ -std=c++17 -O3 -march=x86-64-v3 -DNDEBUG` (AVX2 + F16C + BMI2 enabled; native `rtm` SSE2/AVX2 intrinsics active).
  - **Rust**: `rustc 1.100.1 -C opt-level=3 -C target-cpu=x86-64-v3` (`#![forbid(unsafe_code)]` in `crates/mulga`).
- **Timing Protocol**: Interleaved A/B warm-cache harness (`5` interleaved C++/Rust outer rounds per workload across `3` full-suite trials; median ratio reported) using `std::hint::black_box` to prevent dead-code or constant-folding elimination.
- **Numerical Parity Constraint**: All operations satisfy upstream `nfrechette/rtm` Catch2 tolerances (**4,211 / 4,211** unmodified C++17 assertions passing across `libmulga_ffi.a`) and bit-exact cross-architecture determinism (`x86_64 == aarch64-neon == wasm32-simd128`) on `_deterministic` / `_rtm` entry points.

## 2. Trilogy Ecosystem Summary (68 / 68 Workloads `< 1.00x`)

| Crate | Upstream C++ Baseline | Workloads `< 1.00x` | Geomean Ratio (Rust/C++) | Geomean Speedup | Best Speedup |
|:---|:---|---:|---:|---:|---:|
| **`mulga`** | `nfrechette/rtm` v2.4.99 | **22 / 22 (100%)** | **`0.655x`** | **`1.53x`** | `25.11x` (`0.04x`, `#18`) |
| **`gidgee`** | `nfrechette/acl` v2.2.0 | **37 / 37 (100%)** | **`0.703x`** | **`1.42x`** | `10.48x` (`0.10x`, `#58`) |
| **`brigalow`** | `jpcy/xatlas` | **9 / 9 (100%)** | **`0.376x`** | **`2.66x`** | `18.33x` (`0.05x`, `#66`) |
| **Total Suite** | **All 3 Upstream C++ Libraries** | **68 / 68 (100%)** | **`0.633x`** | **`1.58x`** | `25.11x` (`0.04x`) |

## 3. `mulga` vs Upstream C++ `nfrechette/rtm` Speed Profile (22 / 22 `< 1.00x`)

| # | Workload | Upstream C++ | Rust | Ratio (Rust/C++) | Speedup |
|---:|:---|---:|---:|---:|---:|
| `#01` | Quat::normalize batch (4-wide SoA) | `1.579 ns` | `1.000 ns` | **`0.63x`** | `1.58x` |
| `#02` | Quat::normalize_deterministic (scalar) | `2.439 ns` | `1.579 ns` | **`0.65x`** | `1.54x` |
| `#03` | Quat::normalize_deterministic chain lat | `19.315 ns` | `10.590 ns` | **`0.55x`** | `1.82x` |
| `#04` | Quat::nlerp_shortest (50% flip) | `2.006 ns` | `1.762 ns` | **`0.88x`** | `1.14x` |
| `#05` | Quat::slerp_rtm throughput | `11.549 ns` | `7.196 ns` | **`0.62x`** | `1.60x` |
| `#06` | Quat::from_positive_w (drop-W) | `0.954 ns` | `0.489 ns` | **`0.51x`** | `1.95x` |
| `#07` | Quat::from_mat3a_rtm (Shepperd) | `4.714 ns` | `4.060 ns` | **`0.86x`** | `1.16x` |
| `#08` | Vqv::lerp 68-bone blend tree | `175.968 ns` | `158.685 ns` | **`0.90x`** | `1.11x` |
| `#09` | Vqv::lerp_no_scale 68-bone blend tree | `162.253 ns` | `144.739 ns` | **`0.89x`** | `1.12x` |
| `#10` | Vqv::slerp 68-bone non-uniform eerp | `2118.960 ns` | `2063.345 ns` | **`0.97x`** | `1.03x` |
| `#11` | Vqv * Vqv (with neg-scale check, 68b) | `328.464 ns` | `200.977 ns` | **`0.61x`** | `1.63x` |
| `#12` | Vqv IK/socket (xform+inv+mul_inv, 68b) | `1054.305 ns` | `667.199 ns` | **`0.63x`** | `1.58x` |
| `#13` | Vqv 64-bone deep linear chain -> Mat4 | `845.597 ns` | `553.242 ns` | **`0.65x`** | `1.53x` |
| `#14` | Vqv 68-bone branching humanoid -> Mat4 | `729.263 ns` | `541.120 ns` | **`0.74x`** | `1.35x` |
| `#15` | Vqv 68-bone humanoid -> Affine3A (3x4 GPU) | `846.673 ns` | `619.582 ns` | **`0.73x`** | `1.37x` |
| `#16` | Vqv 68-bone mirrored neg-scale rig -> Mat4 | `2554.133 ns` | `2297.387 ns` | **`0.90x`** | `1.11x` |
| `#17` | Vqs 68-entity uniform-scale lerp + mul | `471.283 ns` | `379.386 ns` | **`0.81x`** | `1.24x` |
| `#18` | pack_vec4_f16 + unpack_vec4_f16 roundtrip | `7.759 ns` | `0.309 ns` | **`0.04x`** | `25.11x` |
| `#19` | f64 DQuat::slerp_rtm + normalize | `46.701 ns` | `35.306 ns` | **`0.76x`** | `1.32x` |
| `#20` | f64 DVqv 68b large-world lerp+mul+Mat4 | `1247.338 ns` | `1178.283 ns` | **`0.94x`** | `1.06x` |
| `#21` | Vqm 68-entity 12-DOF shear mul+inv+xform | `2980.803 ns` | `2614.312 ns` | **`0.88x`** | `1.14x` |
| `#22` | Camera LH view_look_at + perspective_fov | `19.619 ns` | `17.077 ns` | **`0.87x`** | `1.15x` |

### Key Architectural Wins

1. **4-Wide SIMD Column Broadcasts (`#13`–`#16`)**: `Vqv::to_mat4`, `Vqv::to_affine3a`, and `Vqv::eval_hierarchy_to_mat4` keep rotation, scale, and translation in 128-bit SIMD lanes without scalar-array roundtrips, running **1.35x–1.53x faster** (`0.65x`–`0.74x`) than `rtm::matrix_from_qvv` on 64–68-bone rigs.
2. **Zero-FMA Cross-ISA Determinism (`#02`, `#03`, `#05`, `#06`)**: `QuatExt::normalize_deterministic`, `from_positive_w`, and `mul_add_rtm` enforce IEEE-754 unfused `a * b + c` semantics in `#![no_std]` without calling software `libm::fmaf`, beating C++ `rtm` by **1.54x–1.95x** (`0.51x`–`0.65x`) while remaining 100% bit-identical across `x86_64`, `aarch64`, and `wasm32`.
3. **Hardware F16C / NEON `f16x4` Packing (`#18`)**: `pack_vec4_f16` / `unpack_vec4_f16` vectorize 4-lane IEEE-754 binary16 conversions to `vcvtps2ph` / `vcvtph2ps` (`fcvtn` / `fcvtl` on ARM64), achieving **`0.309 ns` vs `7.759 ns` (`0.04x`, `25.11x` faster)**.
4. **64-Bit Large-World (`DVqv`, `#19`–`#20`) & 12-DOF Shear (`Vqm`, `#21`)**: Full dual-precision `f64` skeletal composition and 3x3 linear+translation `Vqm` pipelines outperform C++ `qvvf64` / `vqmf` (`0.76x`–`0.94x`).

## 4. Memory Layout & Footprint Audit

`crates/mulga` is pure `#![no_std]` with **0 bytes** of heap allocation across every API (`alloc` is not even an optional dependency). All transform structs match `rtm` POD widths and cache-line alignments:

| `mulga` Type | Upstream `rtm` Equivalent | Size (Bytes) | Alignment (Bytes) | Heap Allocations |
|:---|:---|---:|---:|---:|
| `Vq` (`Quat` + `Vec3A`) | `rtm::qvf` | `32 B` | `16 B` | `0 B` (`0` allocs) |
| `Vqs` (`Quat` + `Vec3A` + uniform `f32`) | `rtm::qvsf` | `32 B` | `16 B` | `0 B` (`0` allocs) |
| `Vqv` (`Quat` + `Vec3A` + `Vec3A`) | `rtm::qvvf` | `48 B` | `16 B` | `0 B` (`0` allocs) |
| `Vqm` (`Mat3A` + `Vec3A`, 12-DOF shear) | `rtm::vqmf` | `64 B` | `16 B` | `0 B` (`0` allocs) |
| `Affine3A` (3x4 GPU skinning matrix) | `rtm::matrix3x4f` | `64 B` | `16 B` | `0 B` (`0` allocs) |
| `Mat4` (4x4 homogeneous matrix) | `rtm::matrix4x4f` | `64 B` | `16 B` | `0 B` (`0` allocs) |
| `DVq` (`f64` rigid transform) | `rtm::qvd` | `56 B` | `8 B` | `0 B` (`0` allocs) |
| `DVqs` (`f64` uniform-scale transform) | `rtm::qvsd` | `64 B` | `8 B` | `0 B` (`0` allocs) |
| `DVqv` (`f64` large-world 10-DOF transform) | `rtm::qvvd` | `80 B` | `8 B` | `0 B` (`0` allocs) |

## 5. Multi-ISA Binary Footprint, SIMD Lowering & Bit-Exact Determinism

| Target / Gate | Artifact / Scope | Measured Result |
|:---|:---|:---|
| `x86_64-unknown-linux-gnu` (`x86-64-v3`) | Stripped `libmulga_ffi.so` (`209` `mg_*` C symbols) | **`431,872 B` (`421.8 KiB`)**, `0` panic/unwind paths, `vmulps` + `vfmadd` verified |
| `aarch64-unknown-linux-gnu` (NEON) | `libmulga_ffi.a` (`209` `mg_*` C symbols) | `0` panic/unwind paths, `fmla` + `fmul` + `fcvtn` NEON opcodes verified |
| `wasm32-unknown-unknown` (`+simd128`) | Stripped `mulga_wasm_bg.wasm` | **`172,509 B` (`168.5 KiB`)**, **`6,981` `v128` SIMD instructions**, **`0` software `fmaf` calls** |
| Cross-ISA Vector Determinism | `scalar-mir == x86_64 == aarch64 == wasm32` (`50,000` vectors) | **100% bit-identical** (`0x99795C6978ACCBB5`, `0` differing bits) |
| Cross-ISA `Vqv`/`Vqm` Determinism | `scalar-mir == x86_64 == wasm32` (`50,000` transforms) | **100% bit-identical** (`0x8F749581C6C21A60`, `0` differing bits) |

## 6. Reproducing Codegen & Parity Gates

```bash
# Multi-ISA disassembly, zero-unwind FFI, zero-fmaf WASM & cross-ISA bit-exactness
python3 formal_proofs/verify_codegen_ir.py

# 21 Z3 SMT theorems (QF_BV, IEEE-754 QF_FP, Harrison drift & QF_NRA)
python3 formal_proofs/verify_z3.py

# 11 unmodified upstream C++17 nfrechette/rtm Catch2 test suites (4,211 assertions)
./c_rtm_tests/run_c_tests.sh
```
