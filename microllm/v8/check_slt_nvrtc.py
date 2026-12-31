#!/usr/bin/env python3
"""Offline NVRTC PTX + Kernel Entrypoint Verifier for Spinor-V8 & SLT P0-P2.

Compiles all CUDA kernel translation units (`src/kernels_v2.cu`, `src/kernels.cu`,
and `src/stream_kernels.cu`) with `libnvrtc.so.12` using the exact runtime options
from `src/gpu_rt.h` (`--gpu-architecture=compute_80`, `--use_fast_math`), asserts
zero compile errors and zero compiler warnings, and verifies every kernel symbol
loaded by `kernels_load()` in `v8/engine_v8.c` and `stream_kernels_load()` in
`src/spinor_stream.h` is emitted as a `.visible .entry` in PTX.
"""
import ctypes
from pathlib import Path
import re
import sys

MICRO_DIR = Path(__file__).resolve().parents[1]


def _load_nvrtc():
    candidates = [
        "libnvrtc.so.12",
        "libnvrtc.so",
    ]
    last_err = None
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            return lib, name
        except OSError as exc:
            last_err = exc
    raise RuntimeError(f"Could not load libnvrtc ({candidates}): {last_err}")


def compile_cu_to_ptx(lib, cu_path: Path, arch: str = "compute_80"):
    src = cu_path.read_bytes()
    prog = ctypes.c_void_p()
    rc = lib.nvrtcCreateProgram(
        ctypes.byref(prog),
        ctypes.c_char_p(src),
        ctypes.c_char_p(str(cu_path).encode("utf-8")),
        0,
        None,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed for {cu_path} (rc={rc})")

    try:
        opts = [
            f"--gpu-architecture={arch}".encode("utf-8"),
            b"--use_fast_math",
        ]
        opt_arr = (ctypes.c_char_p * len(opts))(*opts)
        compile_rc = lib.nvrtcCompileProgram(prog, len(opts), opt_arr)

        log_sz = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        log_text = ""
        if log_sz.value > 1:
            log_buf = ctypes.create_string_buffer(log_sz.value)
            lib.nvrtcGetProgramLog(prog, log_buf)
            log_text = log_buf.value.decode("utf-8", errors="replace").strip()

        if compile_rc != 0:
            raise RuntimeError(
                f"NVRTC compile failed for {cu_path} (rc={compile_rc}):\n{log_text}"
            )
        if log_text:
            raise RuntimeError(
                f"NVRTC emitted warnings/diagnostics for {cu_path} (strict zero-warning gate):\n{log_text}"
            )

        ptx_sz = ctypes.c_size_t()
        lib.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        lib.nvrtcGetPTX(prog, ptx_buf)
        return ptx_buf.value.decode("utf-8", errors="replace")
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))


def parse_engine_v8_kernels(engine_c: Path):
    text = engine_c.read_text(encoding="utf-8")
    m = re.search(
        r"static void kernels_load\s*\([^)]*\)\s*\{(.*?)\n\}",
        text,
        flags=re.DOTALL,
    )
    if not m:
        raise RuntimeError(f"Could not locate kernels_load() in {engine_c}")
    body = m.group(1)
    syms = re.findall(r"\bF\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*;", body)
    if not syms:
        raise RuntimeError(f"No F(...) kernel bindings found in {engine_c}")
    return syms


def parse_stream_kernels(stream_h: Path):
    text = stream_h.read_text(encoding="utf-8")
    m = re.search(
        r"static void stream_kernels_load\s*\([^)]*\)\s*\{(.*?)\n\}",
        text,
        flags=re.DOTALL,
    )
    if not m:
        raise RuntimeError(f"Could not locate stream_kernels_load() in {stream_h}")
    body = m.group(1)
    syms = re.findall(r'gpu_fn\(\s*SK\.mod\s*,\s*"([A-Za-z_][A-Za-z0-9_]*)"\s*\)', body)
    if not syms:
        raise RuntimeError(f"No gpu_fn(SK.mod, ...) bindings found in {stream_h}")
    return syms


def verify_ptx_entries(ptx: str, expected_syms, label: str):
    entries = set(
        re.findall(r"\.visible\s+\.entry\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", ptx)
    )
    missing = [s for s in expected_syms if s not in entries]
    if missing:
        raise RuntimeError(
            f"{label}: {len(missing)} kernel symbols missing from PTX: {missing}"
        )
    return entries


def main():
    arch = "compute_80"
    for arg in sys.argv[1:]:
        if arg.startswith("--arch="):
            arch = arg.split("=", 1)[1]

    lib, lib_name = _load_nvrtc()
    print(f"=== Spinor-V8 Offline NVRTC PTX & Symbol Verification ({lib_name}, {arch}) ===")

    # 1. Main V8 + SLT P0/P1 kernel suite
    kv2_cu = MICRO_DIR / "src/kernels_v2.cu"
    engine_c = MICRO_DIR / "v8/engine_v8.c"
    expected_v2 = parse_engine_v8_kernels(engine_c)
    ptx_v2 = compile_cu_to_ptx(lib, kv2_cu, arch=arch)
    entries_v2 = verify_ptx_entries(ptx_v2, expected_v2, "kernels_v2.cu")

    # Explicitly assert SLT P0 + P1-A + P1-B/C kernels are bound and present
    slt_required = [
        "muon_nesterov_prep",
        "muon_lincomb",
        "muon_apply_update",
        "muon_soft_stiefel_blend",
        "muon_w3_col_floor_real",
        "muon_w3_col_floor_cx",
        "cx_gqa2_expand_fwd",
        "cx_gqa2_reduce_bwd",
        "cx_loc_rot32_gqa_fwd",
        "cx_loc_rot32_gqa_bwd",
        "cx_povm_boltz32_fwd",
        "cx_povm_boltz32_bwd_q",
        "cx_povm_boltz32_bwd_kv",
        "cx_spin_mobius_step_fwd",
        "cx_spin_mobius_step_bwd",
        "cx_bilin_hadamard_fwd",
        "cx_bilin_hadamard_bwd",
        "cx_head32_gauge_fwd",
        "cx_head32_gauge_bwd_x",
        "cx_head32_gauge_bwd_u",
    ]
    missing_slt = [s for s in slt_required if s not in expected_v2 or s not in entries_v2]
    if missing_slt:
        raise RuntimeError(f"SLT required kernels missing from engine_v8/PTX: {missing_slt}")
    print(
        f"  [1] src/kernels_v2.cu    : PTX={len(ptx_v2):9,d} B | warnings=0 | "
        f"bound={len(expected_v2)}/{len(entries_v2)} entries (SLT={len(slt_required)}/{len(slt_required)}) -> PASS"
    )

    # 2. Legacy v1 kernels.cu (updated in P0)
    k1_cu = MICRO_DIR / "src/kernels.cu"
    ptx_k1 = compile_cu_to_ptx(lib, k1_cu, arch=arch)
    entries_k1 = set(
        re.findall(r"\.visible\s+\.entry\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", ptx_k1)
    )
    print(
        f"  [2] src/kernels.cu       : PTX={len(ptx_k1):9,d} B | warnings=0 | "
        f"emitted={len(entries_k1)} entries -> PASS"
    )

    # 3. Streaming inference kernels
    st_cu = MICRO_DIR / "src/stream_kernels.cu"
    stream_h = MICRO_DIR / "src/spinor_stream.h"
    if st_cu.exists() and stream_h.exists():
        expected_st = parse_stream_kernels(stream_h)
        ptx_st = compile_cu_to_ptx(lib, st_cu, arch=arch)
        entries_st = verify_ptx_entries(ptx_st, expected_st, "stream_kernels.cu")
        print(
            f"  [3] src/stream_kernels.cu: PTX={len(ptx_st):9,d} B | warnings=0 | "
            f"bound={len(expected_st)}/{len(entries_st)} entries -> PASS"
        )

    print("ALL NVRTC PTX & KERNEL SYMBOL GATES PASSED.")


if __name__ == "__main__":
    main()
