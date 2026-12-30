/* gpu_rt.h: Minimal zero-dependency CUDA Driver + NVRTC (SM 12.0 PTX) + cuBLAS runtime. */
#ifndef GPU_RT_H
#define GPU_RT_H

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef unsigned long long CUdeviceptr;
typedef void *nvrtcProgram;
typedef void *cublasHandle_t;

#define CUBLAS_OP_N 0
#define CUBLAS_OP_T 1
#define CUBLAS_TF32_TENSOR_OP_MATH 3

typedef struct {
    void *h_cuda;
    void *h_nvrtc;
    void *h_cublas;
    CUdevice dev;
    CUcontext ctx;
    cublasHandle_t blas;
    int sm_major;
    int sm_minor;

    CUresult (*cuInit)(unsigned int);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
    CUresult (*cuCtxCreate)(CUcontext *, unsigned int, CUdevice);
    CUresult (*cuCtxSynchronize)(void);
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemsetD32)(CUdeviceptr, unsigned int, size_t);
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
    CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
    CUresult (*cuMemcpyDtoD)(CUdeviceptr, CUdeviceptr, size_t);
    CUresult (*cuModuleLoadData)(CUmodule *, const void *);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuLaunchKernel)(CUfunction,
                               unsigned, unsigned, unsigned,
                               unsigned, unsigned, unsigned,
                               unsigned, CUstream, void **, void **);

    int (*nvrtcCreateProgram)(nvrtcProgram *, const char *, const char *, int,
                              const char *const *, const char *const *);
    int (*nvrtcCompileProgram)(nvrtcProgram, int, const char *const *);
    int (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t *);
    int (*nvrtcGetProgramLog)(nvrtcProgram, char *);
    int (*nvrtcGetPTXSize)(nvrtcProgram, size_t *);
    int (*nvrtcGetPTX)(nvrtcProgram, char *);
    int (*nvrtcDestroyProgram)(nvrtcProgram *);

    int (*cublasCreate)(cublasHandle_t *);
    int (*cublasSetMathMode)(cublasHandle_t, int);
    int (*cublasSgemm)(cublasHandle_t, int, int, int, int, int,
                       const float *, const float *, int,
                       const float *, int,
                       const float *, float *, int);
} GpuRt;

static GpuRt G;

static void gpu_die(const char *msg, int code) {
    fprintf(stderr, "GPU FATAL: %s (code=%d)\n", msg, code);
    exit(1);
}

#define CU_CHK(call) do { CUresult _r = (call); if (_r != 0) gpu_die(#call, _r); } while (0)
#define BLAS_CHK(call) do { int _r = (call); if (_r != 0) gpu_die(#call, _r); } while (0)

static void *dlopen_first(const char **paths) {
    for (int i = 0; paths[i]; i++) {
        void *h = dlopen(paths[i], RTLD_NOW | RTLD_GLOBAL);
        if (h) return h;
    }
    fprintf(stderr, "dlopen failed for %s: %s\n", paths[0], dlerror());
    exit(1);
}

static void *sym_req(void *h, const char *name) {
    void *p = dlsym(h, name);
    if (!p) {
        fprintf(stderr, "dlsym failed for %s\n", name);
        exit(1);
    }
    return p;
}

static void gpu_init(void) {
    const char *cuda_paths[] = {"libcuda.so.1", "libcuda.so", NULL};
    const char *nvrtc_paths[] = {
        "libnvrtc.so.12",
        "/run/media/joseph/LinuxD/Projects/Repos/AdamBrowserAgent/.venv/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12",
        "libnvrtc.so",
        NULL
    };
    const char *blas_paths[] = {
        "libcublas.so.12",
        "/run/media/joseph/LinuxD/Projects/Repos/AdamBrowserAgent/.venv/lib/python3.12/site-packages/nvidia/cublas/lib/libcublas.so.12",
        "libcublas.so",
        NULL
    };

    G.h_cuda = dlopen_first(cuda_paths);
    G.h_nvrtc = dlopen_first(nvrtc_paths);
    G.h_cublas = dlopen_first(blas_paths);

    G.cuInit = sym_req(G.h_cuda, "cuInit");
    G.cuDeviceGet = sym_req(G.h_cuda, "cuDeviceGet");
    G.cuDeviceGetAttribute = sym_req(G.h_cuda, "cuDeviceGetAttribute");
    G.cuCtxCreate = sym_req(G.h_cuda, "cuCtxCreate_v2");
    G.cuCtxSynchronize = sym_req(G.h_cuda, "cuCtxSynchronize");
    G.cuMemAlloc = sym_req(G.h_cuda, "cuMemAlloc_v2");
    G.cuMemFree = sym_req(G.h_cuda, "cuMemFree_v2");
    G.cuMemsetD32 = sym_req(G.h_cuda, "cuMemsetD32_v2");
    G.cuMemcpyHtoD = sym_req(G.h_cuda, "cuMemcpyHtoD_v2");
    G.cuMemcpyDtoH = sym_req(G.h_cuda, "cuMemcpyDtoH_v2");
    G.cuMemcpyDtoD = sym_req(G.h_cuda, "cuMemcpyDtoD_v2");
    G.cuModuleLoadData = sym_req(G.h_cuda, "cuModuleLoadData");
    G.cuModuleGetFunction = sym_req(G.h_cuda, "cuModuleGetFunction");
    G.cuLaunchKernel = sym_req(G.h_cuda, "cuLaunchKernel");

    G.nvrtcCreateProgram = sym_req(G.h_nvrtc, "nvrtcCreateProgram");
    G.nvrtcCompileProgram = sym_req(G.h_nvrtc, "nvrtcCompileProgram");
    G.nvrtcGetProgramLogSize = sym_req(G.h_nvrtc, "nvrtcGetProgramLogSize");
    G.nvrtcGetProgramLog = sym_req(G.h_nvrtc, "nvrtcGetProgramLog");
    G.nvrtcGetPTXSize = sym_req(G.h_nvrtc, "nvrtcGetPTXSize");
    G.nvrtcGetPTX = sym_req(G.h_nvrtc, "nvrtcGetPTX");
    G.nvrtcDestroyProgram = sym_req(G.h_nvrtc, "nvrtcDestroyProgram");

    G.cublasCreate = sym_req(G.h_cublas, "cublasCreate_v2");
    G.cublasSetMathMode = sym_req(G.h_cublas, "cublasSetMathMode");
    G.cublasSgemm = sym_req(G.h_cublas, "cublasSgemm_v2");

    CU_CHK(G.cuInit(0));
    CU_CHK(G.cuDeviceGet(&G.dev, 0));
    CU_CHK(G.cuDeviceGetAttribute(&G.sm_major, 75, G.dev));
    CU_CHK(G.cuDeviceGetAttribute(&G.sm_minor, 76, G.dev));
    CU_CHK(G.cuCtxCreate(&G.ctx, 0, G.dev));
    BLAS_CHK(G.cublasCreate(&G.blas));
    BLAS_CHK(G.cublasSetMathMode(G.blas, CUBLAS_TF32_TENSOR_OP_MATH));
}

static CUmodule gpu_compile_ptx_file(const char *cu_path, const char *ptx_out_path) {
    /* Fast path: reuse cached PTX if newer than kernels.cu (cuts startup 75x!) */
    if (ptx_out_path) {
        struct stat st_cu, st_ptx;
        if (stat(cu_path, &st_cu) == 0 && stat(ptx_out_path, &st_ptx) == 0 &&
            st_ptx.st_mtime >= st_cu.st_mtime && st_ptx.st_size > 1024) {
            FILE *pf = fopen(ptx_out_path, "rb");
            if (pf) {
                char *ptx = (char *)malloc((size_t)st_ptx.st_size + 1);
                if (fread(ptx, 1, (size_t)st_ptx.st_size, pf) == (size_t)st_ptx.st_size) {
                    ptx[st_ptx.st_size] = '\0';
                    fclose(pf);
                    CUmodule mod;
                    if (G.cuModuleLoadData(&mod, ptx) == 0) { free(ptx); return mod; }
                } else {
                    fclose(pf);
                }
                free(ptx);
            }
        }
    }
    FILE *f = fopen(cu_path, "rb");
    if (!f) { perror(cu_path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *src = (char *)malloc((size_t)sz + 1);
    if (fread(src, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "read failed\n"); exit(1); }
    src[sz] = '\0';
    fclose(f);

    nvrtcProgram prog;
    if (G.nvrtcCreateProgram(&prog, src, cu_path, 0, NULL, NULL) != 0) gpu_die("nvrtcCreateProgram", 1);
    char arch_opt[64];
    snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", G.sm_major, G.sm_minor);
    const char *opts[] = {arch_opt, "--use_fast_math", "-default-device"};
    int rc = G.nvrtcCompileProgram(prog, 2, opts);
    size_t log_sz = 0;
    G.nvrtcGetProgramLogSize(prog, &log_sz);
    if (log_sz > 1) {
        char *log = (char *)malloc(log_sz);
        G.nvrtcGetProgramLog(prog, log);
        if (rc != 0) fprintf(stderr, "NVRTC log:\n%s\n", log);
        free(log);
    }
    if (rc != 0) gpu_die("nvrtcCompileProgram", rc);

    size_t ptx_sz = 0;
    G.nvrtcGetPTXSize(prog, &ptx_sz);
    char *ptx = (char *)malloc(ptx_sz);
    G.nvrtcGetPTX(prog, ptx);
    if (ptx_out_path) {
        FILE *pf = fopen(ptx_out_path, "wb");
        if (pf) { fwrite(ptx, 1, ptx_sz - 1, pf); fclose(pf); }
    }
    CUmodule mod;
    CU_CHK(G.cuModuleLoadData(&mod, ptx));
    G.nvrtcDestroyProgram(&prog);
    free(ptx);
    free(src);
    return mod;
}

static CUfunction gpu_fn(CUmodule mod, const char *name) {
    CUfunction fn;
    CU_CHK(G.cuModuleGetFunction(&fn, mod, name));
    return fn;
}

static CUdeviceptr gpu_alloc(size_t bytes) {
    CUdeviceptr p = 0;
    if (bytes == 0) bytes = 4;
    CU_CHK(G.cuMemAlloc(&p, bytes));
    return p;
}

static void gpu_zero(CUdeviceptr p, size_t n_floats) {
    if (n_floats > 0) CU_CHK(G.cuMemsetD32(p, 0, n_floats));
}

/* Row-major GEMM: C(M,N) = alpha * opA(A) @ opB(B) + beta * C(M,N)
   In cuBLAS column-major, C^T(N,M) = opB(B)^T @ opA(A)^T. */
static void gpu_gemm(int transA, int transB, int M, int N, int K,
                     float alpha, CUdeviceptr A, CUdeviceptr B,
                     float beta, CUdeviceptr C) {
    int opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    int opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    int lda = transA ? M : K;
    int ldb = transB ? K : N;
    int ldc = N;
    BLAS_CHK(G.cublasSgemm(G.blas, opB, opA, N, M, K,
                           &alpha, (const float *)B, ldb,
                           (const float *)A, lda,
                           &beta, (float *)C, ldc));
}

/* Planar complex GEMM: (Yr, Yi) = (Xr, Xi) @ (Wr, Wi)^T  (if acc=0 overwrite, else accumulate) */
static void gpu_cx_linear_fwd(int M, int Out, int In,
                              CUdeviceptr Xr, CUdeviceptr Xi,
                              CUdeviceptr Wr, CUdeviceptr Wi,
                              CUdeviceptr Yr, CUdeviceptr Yi) {
    gpu_gemm(0, 1, M, Out, In,  1.0f, Xr, Wr, 0.0f, Yr);
    gpu_gemm(0, 1, M, Out, In, -1.0f, Xi, Wi, 1.0f, Yr);
    gpu_gemm(0, 1, M, Out, In,  1.0f, Xr, Wi, 0.0f, Yi);
    gpu_gemm(0, 1, M, Out, In,  1.0f, Xi, Wr, 1.0f, Yi);
}

/* Backward of (Yr, Yi) = (Xr Wr^T - Xi Wi^T, Xr Wi^T + Xi Wr^T):
   dXr += dYr @ Wr + dYi @ Wi
   dXi += -dYr @ Wi + dYi @ Wr
   dWr += dYr^T @ Xr + dYi^T @ Xi
   dWi += -dYr^T @ Xi + dYi^T @ Xr */
static void gpu_cx_linear_bwd(int M, int Out, int In,
                              CUdeviceptr Xr, CUdeviceptr Xi,
                              CUdeviceptr Wr, CUdeviceptr Wi,
                              CUdeviceptr dYr, CUdeviceptr dYi,
                              CUdeviceptr dXr, CUdeviceptr dXi, float beta_x,
                              CUdeviceptr dWr, CUdeviceptr dWi) {
    gpu_gemm(0, 0, M, In, Out,  1.0f, dYr, Wr, beta_x, dXr);
    gpu_gemm(0, 0, M, In, Out,  1.0f, dYi, Wi, 1.0f,   dXr);
    gpu_gemm(0, 0, M, In, Out, -1.0f, dYr, Wi, beta_x, dXi);
    gpu_gemm(0, 0, M, In, Out,  1.0f, dYi, Wr, 1.0f,   dXi);

    gpu_gemm(1, 0, Out, In, M,  1.0f, dYr, Xr, 1.0f, dWr);
    gpu_gemm(1, 0, Out, In, M,  1.0f, dYi, Xi, 1.0f, dWr);
    gpu_gemm(1, 0, Out, In, M, -1.0f, dYr, Xi, 1.0f, dWi);
    gpu_gemm(1, 0, Out, In, M,  1.0f, dYi, Xr, 1.0f, dWi);
}

#endif
