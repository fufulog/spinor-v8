#!/usr/bin/env python3
"""CPU-only SM 12.0 NVRTC compilation & PTX static audit for Spinor-V8 surgical CUDA kernels."""
import ctypes, os, re, sys

def find_libnvrtc():
    for p in [
        "/run/media/joseph/LinuxD/Projects/Repos/AdamBrowserAgent/.venv/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12",
        "/opt/cuda/targets/x86_64-linux/lib/libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/lib/libnvrtc.so.12",
        "libnvrtc.so.12",
        "libnvrtc.so",
    ]:
        try:
            return ctypes.CDLL(p)
        except OSError:
            pass
    raise RuntimeError("libnvrtc.so not found")

def compile_cu_to_ptx(src_path, extra_opts=()):
    lib = find_libnvrtc()
    src = open(src_path, "rb").read()
    prog = ctypes.c_void_p()
    inc_dirs = [d for d in ["/opt/cuda/include", "/usr/local/cuda/include", "/usr/include"] if os.path.isdir(d)]
    opts = [b"--gpu-architecture=compute_120", b"--use_fast_math"] + [f"-I{d}".encode() for d in inc_dirs] + list(extra_opts)
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src, os.path.basename(src_path).encode(), 0, None, None)
    assert rc == 0, f"nvrtcCreateProgram failed: {rc}"
    c_opts = (ctypes.c_char_p * len(opts))(*opts)
    rc = lib.nvrtcCompileProgram(prog, len(opts), c_opts)
    log_sz = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    log_buf = ctypes.create_string_buffer(log_sz.value)
    lib.nvrtcGetProgramLog(prog, log_buf)
    log_txt = log_buf.value.decode("utf-8", errors="replace").strip()
    if rc != 0:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"NVRTC compile failed ({rc}) for {src_path}:\n{log_txt}")
    ptx_sz = ctypes.c_size_t()
    lib.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    lib.nvrtcGetPTX(prog, ptx_buf)
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx_buf.value.decode("utf-8", errors="replace"), log_txt

def audit_ptx(ptx_text, out_ptx_path=None):
    if out_ptx_path:
        with open(out_ptx_path, "w") as f:
            f.write(ptx_text)
    entries = re.split(r"(?=\.visible\s+\.entry\s+)", ptx_text)
    rows = []
    for blk in entries:
        m = re.match(r"\.visible\s+\.entry\s+(\w+)\s*\(", blk)
        if not m:
            continue
        name = m.group(1)
        def cnt(pat): return len(re.findall(pat, blk))
        regs_f = sum(int(x) for x in re.findall(r"\.reg\s+\.f32\s+%f<(\d+)>", blk))
        regs_r = sum(int(x) for x in re.findall(r"\.reg\s+\.b32\s+%r<(\d+)>", blk))
        smem   = sum(int(x) for x in re.findall(r"\.shared\s+\.align\s+\d+\s+\.b\d+\s+\w+\[(\d+)\]", blk))
        rows.append({
            "kernel": name,
            "bar_sync": cnt(r"\bbar\.sync\b"),
            "bar_warp": cnt(r"\bbar\.warp\.sync\b"),
            "shfl": cnt(r"\bshfl\.sync\b"),
            "local_spill": cnt(r"\b(?:ld|st)\.local\b"),
            "ex2_exp": cnt(r"\bex2\.approx\b"),
            "fma_f32": cnt(r"\bfma\.rn(?:\.ftz)?\.f32\b"),
            "ld_global": cnt(r"\bld\.global\b"),
            "st_global": cnt(r"\bst\.global\b"),
            "vreg_f32": regs_f,
            "vreg_b32": regs_r,
            "smem_elems": smem,
        })
    return rows

if __name__ == "__main__":
    ptx, log = compile_cu_to_ptx("fast/v8_kernels.cu")
    os.makedirs("runs/v7", exist_ok=True)
    rows = audit_ptx(ptx, "runs/v7/v8_kernels_sm120.ptx")
    print(f"NVRTC compute_120 compile: PASS (PTX {len(ptx):,} bytes, warnings={len(log.splitlines()) if log else 0})")
    if log:
        print("NVRTC log:", log)
    print(f"\n{'Kernel':<30} {'bar':>4} {'wbar':>4} {'shfl':>4} {'spill':>5} {'ex2':>4} {'fma':>5} {'ldG':>4} {'stG':>4} {'smem_B':>7}")
    print("-" * 84)
    for r in rows:
        print(f"{r['kernel']:<30} {r['bar_sync']:>4} {r['bar_warp']:>4} {r['shfl']:>4} {r['local_spill']:>5} "
              f"{r['ex2_exp']:>4} {r['fma_f32']:>5} {r['ld_global']:>4} {r['st_global']:>4} {r['smem_elems']:>7}")

    # Compare against archived V7 PTX if present on disk
    for ptx_ref in ["runs/v6/v6_stream.ptx", "fast/fast_kernels.ptx", "src/kernels_v2.ptx"]:
        if os.path.exists(ptx_ref):
            rows6 = [r for r in audit_ptx(open(ptx_ref).read()) if any(k in r["kernel"] for k in ("ortho_ema", "local_t1"))]
            if rows6:
                print(f"\nReference V7 ({ptx_ref}):")
                for r in rows6[:6]:
                    print(f"{r['kernel']:<30} {r['bar_sync']:>4} {r['bar_warp']:>4} {r['shfl']:>4} {r['local_spill']:>5} "
                          f"{r['ex2_exp']:>4} {r['fma_f32']:>5} {r['ld_global']:>4} {r['st_global']:>4} {r['smem_elems']:>7}")
