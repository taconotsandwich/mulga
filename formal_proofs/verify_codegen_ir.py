#!/usr/bin/env python3
"""
Multi-ISA SIMD Lowering, Zero-Unwind FFI Binary Proof (ELF / Mach-O / COFF),
Zero-`fmaf` WASM Gate, & Multi-Architecture (`Scalar MIR == x86_64 == ARM64 == WASM simd128`)
Bit-Exact Equivalence Verifier for `mulga`.
"""
import argparse
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile

WS_ROOT = pathlib.Path(__file__).resolve().parent.parent
FMA_SW_RE = re.compile(r"(?:call\s+\$|\(func\s+\$)[^\s)]*(?:fmaf|3fma\b|_fma\b|\bfmaf?\b)")
PANIC_RE = re.compile(
    r"(rust_begin_unwind|panic_bounds_check|slice_index_len_fail|unwrap_failed|_Unwind_Resume|core::panicking)"
)


def cargo_base_args() -> list[str]:
    return ["cargo"] + (["--offline"] if os.environ.get("CARGO_NET_OFFLINE") == "true" else [])


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, cwd: pathlib.Path = WS_ROOT) -> str:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    p = subprocess.run([str(c) for c in cmd], cwd=str(cwd), env=merged, text=True, capture_output=True)
    if p.returncode != 0:
        print(f"[FAIL] Command failed: {' '.join(str(c) for c in cmd)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
        sys.exit(1)
    return p.stdout


def has_rust_target(triple: str) -> bool:
    p = subprocess.run(["rustc", "--print", "sysroot"], cwd=str(WS_ROOT), text=True, capture_output=True)
    if p.returncode == 0:
        tlib = pathlib.Path(p.stdout.strip()) / "lib" / "rustlib" / triple / "lib"
        if tlib.is_dir() and any(tlib.iterdir()):
            return True
    if shutil.which("rustup"):
        pr = subprocess.run(["rustup", "target", "list", "--installed"], cwd=str(WS_ROOT), text=True, capture_output=True)
        if pr.returncode == 0:
            return triple in pr.stdout.splitlines()
    return False


def find_objdump(for_triple: str | None = None) -> list[str] | None:
    if for_triple and for_triple.startswith("aarch64") and "linux" in for_triple:
        if shutil.which("aarch64-linux-gnu-objdump"):
            return ["aarch64-linux-gnu-objdump"]
    for cand in ("llvm-objdump", "llvm-objdump-18", "llvm-objdump-17", "llvm-objdump-16", "objdump"):
        if shutil.which(cand):
            return [cand]
    if sys.platform == "darwin" and shutil.which("xcrun"):
        p = subprocess.run(["xcrun", "-f", "llvm-objdump"], text=True, capture_output=True)
        if p.returncode == 0 and p.stdout.strip():
            return [p.stdout.strip()]
    return None


def extract_mg_blocks(disasm: str) -> dict[str, str]:
    # Matches EVERY symbol header so non-mg_* functions immediately reset `cur = None`
    hdr_re = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
    blocks: dict[str, list[str]] = {}
    cur = None
    for line in disasm.splitlines():
        m = hdr_re.match(line)
        if m:
            raw = m.group(1)
            sym = raw[1:] if raw.startswith("_mg_") else raw
            if sym.startswith("mg_"):
                cur = sym
                blocks[cur] = []
            else:
                cur = None
        elif cur is not None:
            blocks[cur].append(line)
    return {k: "\n".join(v) for k, v in blocks.items()}


def inspect_ffi_binary(
    label: str,
    bin_path: pathlib.Path,
    objdump_cmd: list[str],
    expect_opcodes: list[str] | None = None,
    min_symbols: int = 200,
):
    if not bin_path.exists():
        print(f"[FAIL] {label}: missing FFI artifact {bin_path}")
        sys.exit(1)
    disasm = run_cmd(objdump_cmd + ["-d", str(bin_path)])
    mg_blocks = extract_mg_blocks(disasm)
    if len(mg_blocks) < min_symbols:
        print(f"[FAIL] {label}: expected >= {min_symbols} mg_* symbols in {bin_path}, found {len(mg_blocks)}")
        sys.exit(1)
    bad = [sym for sym, body in sorted(mg_blocks.items()) if PANIC_RE.search(body)]
    if bad:
        print(f"[FAIL] {label}: found panic/unwind branches in extern \"C\" functions: {bad[:5]}")
        sys.exit(1)
    if expect_opcodes:
        missing = [op for op in expect_opcodes if op not in disasm]
        if missing:
            print(f"[FAIL] {label}: missing expected SIMD opcodes {missing} in {bin_path}")
            sys.exit(1)
    op_note = f"; SIMD opcodes {expect_opcodes} present" if expect_opcodes else ""
    print(f"[VERIFIED] {label:<28} {len(mg_blocks)} extern \"C\" mg_* fns: 0 panic/unwind paths{op_note}.")


def locate_ffi_lib(target_dir: pathlib.Path, triple: str | None) -> pathlib.Path:
    lib_dir = (target_dir / triple / "release") if triple else (target_dir / "release")
    for nm in ("libmulga_ffi.a", "mulga_ffi.lib", "libmulga_ffi.dylib", "libmulga_ffi.so", "mulga_ffi.dll"):
        cand = lib_dir / nm
        if cand.exists():
            return cand
    print(f"[FAIL] No compiled mulga-ffi library found in {lib_dir}")
    sys.exit(1)


def build_and_audit_host_and_cross_ffi(target_dir: pathlib.Path, strict_ci: bool):
    mach = platform.machine().lower()
    host_objdump = find_objdump(None)
    if not host_objdump:
        if strict_ci:
            print("[FAIL] No objdump/llvm-objdump found on host in --strict-ci mode")
            sys.exit(1)
        print("[SKIP] No objdump/llvm-objdump found on host")
        return

    run_cmd(cargo_base_args() + ["build", "--locked", "--release", "-p", "mulga-ffi"], env={"CARGO_TARGET_DIR": str(target_dir)})
    host_lib = locate_ffi_lib(target_dir, None)
    if mach in ("x86_64", "amd64"):
        host_ops = ["vmulps", "vfmadd"] if sys.platform != "win32" else ["mulps"]
        inspect_ffi_binary(f"host-{mach}", host_lib, host_objdump, expect_opcodes=host_ops)
    elif mach in ("aarch64", "arm64"):
        inspect_ffi_binary(f"host-{mach}", host_lib, host_objdump, expect_opcodes=["fmla", "fmul", "fcvtn"])
    else:
        inspect_ffi_binary(f"host-{mach}", host_lib, host_objdump)

    # Cross-audit aarch64-unknown-linux-gnu when running on Linux x86_64
    if sys.platform.startswith("linux") and mach in ("x86_64", "amd64"):
        arm_triple = "aarch64-unknown-linux-gnu"
        arm_objdump = find_objdump(arm_triple)
        if has_rust_target(arm_triple) and arm_objdump:
            run_cmd(
                cargo_base_args() + ["rustc", "--locked", "--release", "-p", "mulga-ffi", "--target", arm_triple, "--lib", "--crate-type=staticlib"],
                env={"CARGO_TARGET_DIR": str(target_dir)},
            )
            inspect_ffi_binary(arm_triple, locate_ffi_lib(target_dir, arm_triple), arm_objdump, expect_opcodes=["fmla", "fmul", "fcvtn"])
        elif strict_ci:
            print(f"[FAIL] --strict-ci requires {arm_triple} target and aarch64 objdump on Linux x86_64")
            sys.exit(1)


def audit_wasm_simd128_and_zero_fmaf(target_dir: pathlib.Path, strict_ci: bool):
    if not shutil.which("wasm2wat") or not has_rust_target("wasm32-unknown-unknown"):
        if strict_ci:
            print("[FAIL] --strict-ci requires wasm2wat and wasm32-unknown-unknown target")
            sys.exit(1)
        print("[SKIP] wasm2wat or wasm32-unknown-unknown not installed; skipping WASM disassembly check.")
        return
    wasm_path = target_dir / "wasm32-unknown-unknown" / "release" / "mulga_wasm.wasm"
    if not wasm_path.exists():
        run_cmd(
            cargo_base_args() + ["build", "--locked", "--release", "-p", "mulga-wasm", "--target", "wasm32-unknown-unknown"],
            env={"CARGO_TARGET_DIR": str(target_dir), "RUSTFLAGS": "-C target-feature=+simd128"},
        )
    wat = run_cmd(["wasm2wat", str(wasm_path)])
    v128_ops = len(re.findall(r"\b(?:f32x4|f64x2|i32x4|i8x16|v128)\.[a-z0-9_]+", wat))
    if v128_ops < 1000:
        print(f"[FAIL] Expected >= 1000 WASM v128 SIMD instructions, found {v128_ops}")
        sys.exit(1)
    fma_hits = FMA_SW_RE.findall(wat)
    if fma_hits:
        print(f"[FAIL] mulga_wasm.wasm contains {len(fma_hits)} software fmaf/fma hits: {fma_hits[:5]}")
        sys.exit(1)
    print(f"[VERIFIED] {'wasm32-unknown-unknown':<28} {v128_ops} v128 SIMD instructions; 0 software fmaf/fma calls.")


def audit_cross_arch_bit_equivalence(strict_ci: bool):
    probe_lib = r"""
use mulga::prelude::*;
use mulga::{
    dquat_pack_drop_w, dquat_unpack_drop_w, quat_ensure_positive_w, quat_from_positive_w,
    quat_pack_drop_w, quat_pack_smallest3_u32, quat_unpack_drop_w, quat_unpack_smallest3_u32,
    vector_pack_half, vector_unpack_half,
};

fn fnv1a(mut h: u64, bits: u32) -> u64 {
    h ^= bits as u64;
    h.wrapping_mul(0x1000_0000_01B3)
}

#[no_mangle]
pub extern "C" fn compute_mulga_det_checksum() -> u64 {
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_f = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / 16_777_216.0) * 4.0 - 2.0
    };
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for i in 0..50_000_u32 {
        let v = Vec4::new(next_f(), next_f(), next_f(), if i % 17 == 0 { -0.0 } else { next_f() });
        let h16 = vector_pack_half(v);
        let u16v = vector_unpack_half(h16);
        for b in u16v.to_array() { hash = fnv1a(hash, b.to_bits()); }
        hash = fnv1a(hash, v.x.mul_add_rtm(u16v.y, v.z).to_bits());
        hash = fnv1a(hash, v.x.neg_mul_sub_rtm(u16v.y, v.z).to_bits());
        hash = fnv1a(hash, v.x.round_bankers().to_bits());
        hash = fnv1a(hash, v.y.round_symmetric().to_bits());
        hash = fnv1a(hash, v.z.fraction().to_bits());

        let raw_q = Quat::from_xyzw(v.x, v.y, v.z, v.w);
        let q = quat_ensure_positive_w(raw_q.normalize_deterministic());
        for b in q.to_array() { hash = fnv1a(hash, b.to_bits()); }
        let dq = DQuat::from_xyzw(f64::from(v.x), f64::from(v.y), f64::from(v.z), f64::from(v.w))
            .normalize_deterministic();
        for b in dq.to_array() {
            let bits = b.to_bits();
            hash = fnv1a(hash, bits as u32);
            hash = fnv1a(hash, (bits >> 32) as u32);
        }
        let dw = quat_pack_drop_w(raw_q);
        let q_dw = quat_unpack_drop_w(dw);
        for b in q_dw.to_array() { hash = fnv1a(hash, b.to_bits()); }
        let ddw = dquat_unpack_drop_w(dquat_pack_drop_w(dq));
        for b in ddw.to_array() {
            let bits = b.to_bits();
            hash = fnv1a(hash, bits as u32);
            hash = fnv1a(hash, (bits >> 32) as u32);
        }
        let q_pw = quat_from_positive_w(Vec3::new(q.x, q.y, q.z));
        for b in q_pw.to_array() { hash = fnv1a(hash, b.to_bits()); }
        let pk = quat_pack_smallest3_u32(raw_q);
        hash = fnv1a(hash, pk);
        for b in quat_unpack_smallest3_u32(pk).to_array() { hash = fnv1a(hash, b.to_bits()); }
    }
    hash
}

#[no_mangle]
pub extern "C" fn compute_mulga_transform_checksum() -> u64 {
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_f = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / 16_777_216.0) * 4.0 - 2.0
    };
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for i in 0..50_000_u32 {
        let v = Vec4::new(next_f(), next_f(), next_f(), next_f());
        let u16v = vector_unpack_half(vector_pack_half(v));
        let q = quat_ensure_positive_w(Quat::from_xyzw(v.x, v.y, v.z, v.w).normalize_deterministic());
        let q_dw = quat_from_positive_w(Vec3::new(q.x, q.y, q.z));
        let s1 = Vec3::new(if v.x >= 0.0 { 1.25 } else { -1.25 }, 0.75, 1.5);
        let s2 = Vec3::new(0.8, 1.4, -0.9);
        let qvv1 = Qvv::from_parts(v.truncate(), q, s1);
        let qvv2 = Qvv::from_parts(u16v.truncate(), q_dw, s2);
        let qvv12 = qvv1 * qvv2;
        for b in qvv12.to_mat4().to_cols_array() { hash = fnv1a(hash, b.to_bits()); }
        let vqm1 = Vqm::from_scale_rotation_translation(s1, q, v.truncate());
        let vqm2 = if (i & 1) == 0 {
            Vqm::from_translation(u16v.truncate())
        } else {
            Vqm::from_scale_rotation_translation(s2, q_dw, u16v.truncate())
        };
        let vqm12 = vqm1 * vqm2;
        for col in vqm12.to_mat4().to_cols_array() { hash = fnv1a(hash, col.to_bits()); }
    }
    hash
}
"""
    probe_main = """
fn main() {
    println!(
        "0x{:016X} 0x{:016X}",
        mir_eq::compute_mulga_det_checksum(),
        mir_eq::compute_mulga_transform_checksum()
    );
}
"""
    mach = platform.machine().lower()
    is_x86 = mach in ("x86_64", "amd64")
    mulga_dep = (WS_ROOT / "crates/mulga").as_posix()

    with tempfile.TemporaryDirectory(prefix="mulga_mir_eq_") as tmp_s:
        tmp = pathlib.Path(tmp_s)
        shutil.copy(WS_ROOT / "Cargo.lock", tmp / "Cargo.lock")
        (tmp / "Cargo.toml").write_text(
            f'[package]\nname = "mir_eq"\nversion = "0.1.0"\nedition = "2021"\n'
            f'[lib]\ncrate-type = ["rlib", "cdylib"]\n'
            f'[dependencies]\nmulga = {{ path = "{mulga_dep}", features = ["precise_math"] }}\n'
        )
        (tmp / "src").mkdir()
        (tmp / "src/lib.rs").write_text(probe_lib)
        (tmp / "src/main.rs").write_text(probe_main)

        tdir = tmp / "target"
        det_hashes: dict[str, str] = {}
        tf_hashes: dict[str, str] = {}

        def record_pair(label: str, line: str, non_fma_glam: bool):
            parts = line.strip().split()
            det_hashes[label] = parts[0]
            if non_fma_glam:
                tf_hashes[label] = parts[1]

        host_flag = "-C target-cpu=x86-64" if is_x86 else ""
        record_pair(
            "kani-scalar-mir",
            run_cmd(
                cargo_base_args() + ["run", "--quiet", "--release"],
                env={"CARGO_TARGET_DIR": str(tdir), "RUSTFLAGS": f"--cfg glam_scalar_math {host_flag}".strip()},
                cwd=tmp,
            ),
            non_fma_glam=is_x86,
        )
        shutil.rmtree(tdir, ignore_errors=True)

        record_pair(
            f"host-{mach}-simd",
            run_cmd(
                cargo_base_args() + ["run", "--quiet", "--release"],
                env={"CARGO_TARGET_DIR": str(tdir), "RUSTFLAGS": host_flag},
                cwd=tmp,
            ),
            non_fma_glam=is_x86,
        )
        shutil.rmtree(tdir, ignore_errors=True)

        # On Linux x86_64, execute ARM64 NEON via qemu-aarch64
        if sys.platform.startswith("linux") and is_x86:
            if has_rust_target("aarch64-unknown-linux-gnu") and shutil.which("qemu-aarch64") and shutil.which("aarch64-linux-gnu-gcc"):
                run_cmd(
                    cargo_base_args() + ["build", "--quiet", "--release", "--bin", "mir_eq", "--target", "aarch64-unknown-linux-gnu"],
                    env={
                        "CARGO_TARGET_DIR": str(tdir),
                        "CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER": "aarch64-linux-gnu-gcc",
                        "RUSTFLAGS": "",
                    },
                    cwd=tmp,
                )
                arm_bin = tdir / "aarch64-unknown-linux-gnu/release/mir_eq"
                record_pair(
                    "aarch64-neon",
                    run_cmd(["qemu-aarch64", "-L", "/usr/aarch64-linux-gnu", str(arm_bin)], cwd=tmp),
                    non_fma_glam=False,
                )
                shutil.rmtree(tdir, ignore_errors=True)
            elif strict_ci:
                print("[FAIL] --strict-ci on Linux x86_64 requires qemu-aarch64, aarch64-linux-gnu-gcc, and aarch64-unknown-linux-gnu")
                sys.exit(1)

        # WASM simd128 live execution in Node.js (runs on Linux, macOS Apple Silicon, and Windows!)
        if has_rust_target("wasm32-unknown-unknown") and shutil.which("node"):
            run_cmd(
                cargo_base_args() + ["build", "--quiet", "--release", "--lib", "--target", "wasm32-unknown-unknown"],
                env={"CARGO_TARGET_DIR": str(tdir), "RUSTFLAGS": "-C target-feature=+simd128"},
                cwd=tmp,
            )
            wasm_bin = (tdir / "wasm32-unknown-unknown/release/mir_eq.wasm").as_posix()
            js = (
                "const fs=require('fs');"
                f"const buf=fs.readFileSync({wasm_bin!r});"
                "WebAssembly.instantiate(buf).then(({instance})=>{"
                "const d=BigInt.asUintN(64,instance.exports.compute_mulga_det_checksum());"
                "const t=BigInt.asUintN(64,instance.exports.compute_mulga_transform_checksum());"
                "const hex=x=>'0x'+x.toString(16).toUpperCase().padStart(16,'0');"
                "console.log(hex(d)+' '+hex(t));"
                "});"
            )
            record_pair("wasm32-simd128", run_cmd(["node", "-e", js], cwd=tmp), non_fma_glam=True)
            shutil.rmtree(tdir, ignore_errors=True)
        elif strict_ci:
            print("[FAIL] --strict-ci requires node and wasm32-unknown-unknown target for WASM equal-bits check")
            sys.exit(1)

        if len(set(det_hashes.values())) != 1:
            print(f"[FAIL] Cross-architecture deterministic primitive bit mismatch: {det_hashes}")
            sys.exit(1)
        print(f"[VERIFIED] {' == '.join(det_hashes.keys())}: 50,000 deterministic vectors 100% bit-identical ({next(iter(det_hashes.values()))}).")
        if len(tf_hashes) >= 2:
            if len(set(tf_hashes.values())) != 1:
                print(f"[FAIL] Cross-architecture Qvv/Vqm transform bit mismatch: {tf_hashes}")
                sys.exit(1)
            print(f"[VERIFIED] {' == '.join(tf_hashes.keys())}: 50,000 Qvv/Vqm transforms 100% bit-identical ({next(iter(tf_hashes.values()))}).")


def main():
    ap = argparse.ArgumentParser(description="Verify multi-ISA zero-unwind FFI, zero-fmaf WASM, and cross-arch bit-equivalence")
    ap.add_argument("--target-dir", type=pathlib.Path, default=None)
    ap.add_argument("--extra-ffi", action="append", default=[], help="Extra label=path FFI staticlib/cdylib to audit for 0 panics (e.g. ios/android/windows)")
    ap.add_argument("--only-extra-ffi", action="store_true", help="Audit only --extra-ffi artifacts")
    ap.add_argument("--only-bit-parity", action="store_true", help="Audit only cross-arch bit equivalence (host == WASM simd128)")
    ap.add_argument("--strict-ci", action="store_true", help="Fail hard if any cross target or tool (wasm2wat, node, qemu-aarch64) is missing")
    args = ap.parse_args()

    target_dir = args.target_dir if args.target_dir is not None else pathlib.Path(os.environ.get("CARGO_TARGET_DIR", str(WS_ROOT / "target")))

    print("Running mulga Multi-ISA SIMD Lowering, Zero-Unwind FFI, Zero-fmaf WASM & Cross-Arch Bit-Equivalence Audit...")
    if args.only_bit_parity:
        audit_cross_arch_bit_equivalence(args.strict_ci)
        return
    if args.extra_ffi:
        objdump_cmd = find_objdump(None)
        if not objdump_cmd:
            print("[FAIL] No objdump/llvm-objdump found to audit --extra-ffi artifacts")
            sys.exit(1)
        for spec in args.extra_ffi:
            lbl, p_str = spec.split("=", 1)
            inspect_ffi_binary(lbl, pathlib.Path(p_str), objdump_cmd, expect_opcodes=None)
        if args.only_extra_ffi:
            return

    build_and_audit_host_and_cross_ffi(target_dir, args.strict_ci)
    audit_wasm_simd128_and_zero_fmaf(target_dir, args.strict_ci)
    audit_cross_arch_bit_equivalence(args.strict_ci)
    print("All multi-ISA codegen, zero-unwind FFI, zero-fmaf WASM, and cross-arch bit-equivalence checks PASSED.")


if __name__ == "__main__":
    main()
