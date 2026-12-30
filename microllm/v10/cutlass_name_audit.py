"""Quick SM 120 Blackwell audit of lowercase 'cutlass' in CUDA kernel symbol names.
Compares equal-length 'cutlass_' vs 'neutrll_' names on:
  1. v10/choice.cu (ptxas-blackwell SASS diff)
  2. Hand-written PTX Tensor Core GEMMs (FP16 m16n8k16 & FP8 e4m3 m16n8k32) on sm_120a
     (SASS diff + counterbalanced ABBA runtime on RTX 5050 via CUDA driver API).
"""
import ctypes as ct, hashlib, os, pathlib, re, statistics as st, subprocess, sys, time

TRITON_BIN = pathlib.Path("/media/joseph/LinuxD/Projects/Repos/AdamBrowserAgent/.venv/lib/python3.12/site-packages/triton/backends/nvidia/bin")
PTXAS = str(TRITON_BIN / "ptxas-blackwell")
CUOBJDUMP = str(TRITON_BIN / "cuobjdump")
OUT = pathlib.Path("runs/v10/cutlass_audit")
OUT.mkdir(parents=True, exist_ok=True)

def norm_sass(txt: str, name: str) -> str:
    txt = txt.replace(name, "<KERNEL>")
    return "\n".join(l for l in txt.splitlines() if not l.startswith("Fatbin") and not l.startswith("code for"))

def compile_and_diff(ptx_template: str, tag: str, arch: str = "sm_120a"):
    cubins = {}
    sass = {}
    for prefix in ("neutrll", "cutlass"):
        kname = f"{prefix}_{tag}"
        ptx_path = OUT / f"{kname}.ptx"
        cubin_path = OUT / f"{kname}.cubin"
        ptx_path.write_text(ptx_template.replace("__KNAME__", kname))
        r = subprocess.run([PTXAS, f"-arch={arch}", "-O3", "-v", str(ptx_path), "-o", str(cubin_path)],
                           capture_output=True, text=True, check=True)
        d = subprocess.run([CUOBJDUMP, "-sass", str(cubin_path)], capture_output=True, text=True, check=True)
        cubins[prefix] = (kname, cubin_path, r.stderr.strip())
        sass[prefix] = norm_sass(d.stdout, kname)
    same = sass["neutrll"] == sass["cutlass"]
    print(f"[{tag} @ {arch}] SASS identical: {same}")
    for p in ("neutrll", "cutlass"):
        reg_line = [l for l in cubins[p][2].splitlines() if "Used" in l]
        print(f"  {p}: {reg_line[0] if reg_line else cubins[p][2][:100]}")
    if not same:
        a, b = sass["neutrll"].splitlines(), sass["cutlass"].splitlines()
        diffs = [(i, a[i] if i < len(a) else "", b[i] if i < len(b) else "") for i in range(max(len(a), len(b)))
                 if (a[i] if i < len(a) else "") != (b[i] if i < len(b) else "")]
        print(f"  SASS differing lines: {len(diffs)} (first 8 shown):")
        for i, la, lb in diffs[:8]:
            print(f"    L{i}: N={la.strip()} | C={lb.strip()}")
    return cubins

# 1. Existing choice_named.ptx (compare cutlass_choice10 vs neutrll_choice10)
choice_ptx = pathlib.Path("runs/v10/build/choice_named.ptx").read_text()
choice_tpl = choice_ptx.replace("cutlass_choice10", "__KNAME__")
compile_and_diff(choice_tpl, "choice10", "sm_120")

# 2. Pure PTX Tensor Core FP16 m16n8k16 & FP8 e4m3 m16n8k32 tight MMA GEMM loops (sm_120a)
# Compute-bound persistent MMA loop (2048 unrolled steps per warp) to expose ptxas scheduling & clock/TFLOP/s!
MMA_FP8_PTX = """.version 8.7
.target sm_120a
.address_size 64
.visible .entry __KNAME__(.param .u64 p_out, .param .u32 p_iters) {
    .reg .b32 %r<32>;
    .reg .f32 %f<16>;
    .reg .u64 %rd<4>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r1, [p_iters];
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ctaid.x;
    mov.b32 %r10, 0x38383838;
    mov.b32 %r11, 0x38383838;
    mov.b32 %r12, 0x38383838;
    mov.b32 %r13, 0x38383838;
    mov.b32 %r14, 0x38383838;
    mov.b32 %r15, 0x38383838;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000; mov.f32 %f9, 0f00000000; mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000; mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;
    mov.u32 %r4, 0;
LOOP:
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%f0,%f1,%f2,%f3}, {%r10,%r11,%r12,%r13}, {%r14,%r15}, {%f0,%f1,%f2,%f3};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%f4,%f5,%f6,%f7}, {%r10,%r11,%r12,%r13}, {%r14,%r15}, {%f4,%f5,%f6,%f7};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%f8,%f9,%f10,%f11}, {%r10,%r11,%r12,%r13}, {%r14,%r15}, {%f8,%f9,%f10,%f11};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%f12,%f13,%f14,%f15}, {%r10,%r11,%r12,%r13}, {%r14,%r15}, {%f12,%f13,%f14,%f15};
    add.u32 %r4, %r4, 1;
    setp.lt.u32 %p1, %r4, %r1;
    @%p1 bra LOOP;
    add.f32 %f0, %f0, %f4; add.f32 %f0, %f0, %f8; add.f32 %f0, %f0, %f12;
    mul.wide.u32 %rd2, %r3, 1024;
    mul.wide.u32 %rd3, %r2, 4;
    add.u64 %rd1, %rd1, %rd2;
    add.u64 %rd1, %rd1, %rd3;
    st.global.f32 [%rd1], %f0;
    ret;
}
"""

MMA_FP4_PTX = """.version 8.7
.target sm_120a
.address_size 64
.visible .entry __KNAME__(.param .u64 p_out, .param .u32 p_iters) {
    .reg .b32 %r<32>;
    .reg .b16 %rs<4>;
    .reg .f32 %f<16>;
    .reg .u64 %rd<4>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r1, [p_iters];
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ctaid.x;
    mov.b32 %r10, 0x22222222; mov.b32 %r11, 0x22222222; mov.b32 %r12, 0x22222222; mov.b32 %r13, 0x22222222;
    mov.b32 %r14, 0x22222222; mov.b32 %r15, 0x22222222;
    mov.b32 %r16, 0x7f7f7f7f; mov.b32 %r17, 0x7f7f7f7f;
    mov.b16 %rs0, 0; mov.b16 %rs1, 0;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000; mov.f32 %f9, 0f00000000; mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000; mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;
    mov.u32 %r4, 0;
LOOP:
    mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%f0,%f1,%f2,%f3}, {%r10,%r11,%r12,%r13}, {%r14,%r15}, {%f0,%f1,%f2,%f3}, %r16, {%rs0,%rs1}, %r17, {%rs0,%rs1};
    mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%f4,%f5,%f6,%f7}, {%r10,%r11,%r12,%r13}, {%r14,%r15}, {%f4,%f5,%f6,%f7}, %r16, {%rs0,%rs1}, %r17, {%rs0,%rs1};
    mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%f8,%f9,%f10,%f11}, {%r10,%r11,%r12,%r13}, {%r14,%r15}, {%f8,%f9,%f10,%f11}, %r16, {%rs0,%rs1}, %r17, {%rs0,%rs1};
    mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%f12,%f13,%f14,%f15}, {%r10,%r11,%r12,%r13}, {%r14,%r15}, {%f12,%f13,%f14,%f15}, %r16, {%rs0,%rs1}, %r17, {%rs0,%rs1};
    add.u32 %r4, %r4, 1;
    setp.lt.u32 %p1, %r4, %r1;
    @%p1 bra LOOP;
    add.f32 %f0, %f0, %f4; add.f32 %f0, %f0, %f8; add.f32 %f0, %f0, %f12;
    mul.wide.u32 %rd2, %r3, 1024;
    mul.wide.u32 %rd3, %r2, 4;
    add.u64 %rd1, %rd1, %rd2;
    add.u64 %rd1, %rd1, %rd3;
    st.global.f32 [%rd1], %f0;
    ret;
}
"""

c_fp8 = compile_and_diff(MMA_FP8_PTX, "gemm_fp8_e4m3", "sm_120a")
try:
    c_fp4 = compile_and_diff(MMA_FP4_PTX, "gemm_mxf4_e2m1", "sm_120a")
except subprocess.CalledProcessError as e:
    print("[gemm_mxf4_e2m1] ptxas failed:", e.stderr)
    c_fp4 = None

# 3. Also test loading PTX directly via driver JIT (cuModuleLoadData) AND cubin via cuModuleLoad
#    on live RTX 5050 in counterbalanced ABBA order!
cuda = ct.CDLL("libcuda.so.1")
assert cuda.cuInit(0) == 0
dev = ct.c_int()
assert cuda.cuDeviceGet(ct.byref(dev), 0) == 0
ctx = ct.c_void_p()
assert cuda.cuCtxCreate_v2(ct.byref(ctx), 0, dev) == 0
d_out = ct.c_uint64()
grid = 80  # 20 SMs x 4 blocks
assert cuda.cuMemAlloc_v2(ct.byref(d_out), grid * 256 * 4) == 0

def bench_pair(tag, cubins, flops_per_iter, iters=65536, reps=12):
    mods, fns = {}, {}
    for p in ("neutrll", "cutlass"):
        kname, cpath, _ = cubins[p]
        m = ct.c_void_p()
        # Test cubin first (ptxas-blackwell output)
        data = cpath.read_bytes()
        assert cuda.cuModuleLoadData(ct.byref(m), data) == 0
        fn = ct.c_void_p()
        assert cuda.cuModuleGetFunction(ct.byref(fn), m, kname.encode()) == 0
        mods[p], fns[p] = m, fn
    # Also test driver JIT from PTX directly!
    jit_mods, jit_fns = {}, {}
    for p in ("neutrll", "cutlass"):
        kname, cpath, _ = cubins[p]
        ptx = cpath.with_suffix(".ptx").read_bytes() + b"\x00"
        m = ct.c_void_p()
        rc = cuda.cuModuleLoadData(ct.byref(m), ptx)
        if rc == 0:
            fn = ct.c_void_p()
            assert cuda.cuModuleGetFunction(ct.byref(fn), m, kname.encode()) == 0
            jit_mods[p], jit_fns[p] = m, fn

    for label, fdict in (("ptxas-cubin", fns), ("driver-JIT", jit_fns)):
        if len(fdict) != 2:
            print(f"  [{tag} {label}] skipped")
            continue
        p_out = ct.c_uint64(d_out.value)
        p_it = ct.c_uint32(iters)
        params = (ct.c_void_p * 2)(ct.cast(ct.byref(p_out), ct.c_void_p), ct.cast(ct.byref(p_it), ct.c_void_p))
        # warmup
        for p in ("neutrll", "cutlass"):
            assert cuda.cuLaunchKernel(fdict[p], grid, 1, 1, 256, 1, 1, 0, None, params, None) == 0
        cuda.cuCtxSynchronize()
        tfl = {"neutrll": [], "cutlass": []}
        total_flops = grid * (256 // 32) * iters * flops_per_iter
        for r in range(reps):
            order = ("neutrll", "cutlass") if r % 2 == 0 else ("cutlass", "neutrll")
            for p in order:
                cuda.cuCtxSynchronize()
                t0 = time.perf_counter()
                assert cuda.cuLaunchKernel(fdict[p], grid, 1, 1, 256, 1, 1, 0, None, params, None) == 0
                cuda.cuCtxSynchronize()
                dt = time.perf_counter() - t0
                tfl[p].append(total_flops / dt / 1e12)
        mn, mc = st.median(tfl["neutrll"]), st.median(tfl["cutlass"])
        print(f"  [{tag} {label:11s}] neutrll={mn:7.2f} TFLOP/s  cutlass={mc:7.2f} TFLOP/s  delta={mc-mn:+6.2f} ({(mc/mn-1)*100:+.2f}%)")

bench_pair("gemm_fp8_e4m3", c_fp8, 4 * 2 * 16 * 8 * 32)
if c_fp4:
    bench_pair("gemm_mxf4_e2m1", c_fp4, 4 * 2 * 16 * 8 * 64)
cuda.cuMemFree_v2(d_out)
cuda.cuCtxDestroy_v2(ctx)
