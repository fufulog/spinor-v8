#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>

extern int cuLaunchKernel(
    void *f,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t bx, uint32_t by, uint32_t bz,
    uint32_t smem,
    void *stream,
    void **kernelParams,
    void **extra);

/* Packed parameter launch helper using CUDA Driver CU_LAUNCH_PARAM_BUFFER_* ABI. */
int spinor_cu_launch_packed(
    uint64_t func_handle,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t bx, uint32_t by, uint32_t bz,
    uint32_t smem,
    const uint8_t *arg_buf,
    size_t arg_bytes)
{
    size_t sz = arg_bytes;
    void *extra[5] = {
        (void *)(uintptr_t)1, /* CU_LAUNCH_PARAM_BUFFER_POINTER */
        (void *)arg_buf,
        (void *)(uintptr_t)2, /* CU_LAUNCH_PARAM_BUFFER_SIZE */
        (void *)&sz,
        (void *)(uintptr_t)0  /* CU_LAUNCH_PARAM_END */
    };
    return cuLaunchKernel(
        (void *)(uintptr_t)func_handle,
        gx, gy, gz,
        bx, by, bz,
        smem,
        NULL,
        NULL,
        extra);
}

/* Dynamic libcublas.so.12 loader for Pure-Blood linear-typed Tensor-Core GEMMs. */
typedef void *cublasHandle_t;
typedef int (*cb_create_fn)(cublasHandle_t *);
typedef int (*cb_destroy_fn)(cublasHandle_t);
typedef int (*cb_set_math_fn)(cublasHandle_t, int);
typedef int (*cb_sgemm_fn)(
    cublasHandle_t, int, int, int, int, int,
    const float *, const float *, int,
    const float *, int,
    const float *, float *, int);
typedef int (*cb_gemmex_fn)(
    cublasHandle_t, int, int, int, int, int,
    const void *, const void *, int, int,
    const void *, int, int,
    const void *, void *, int, int,
    int, int);

static void *g_cb_lib = NULL;
static cb_create_fn g_cb_create = NULL;
static cb_destroy_fn g_cb_destroy = NULL;
static cb_set_math_fn g_cb_set_math = NULL;
static cb_sgemm_fn g_cb_sgemm = NULL;
static cb_gemmex_fn g_cb_gemmex = NULL;

static int ensure_cublas_loaded(void) {
    if (g_cb_sgemm != NULL) return 0;
    const char *paths[] = {
        "libcublas.so.12",
        "/run/media/joseph/LinuxD/Projects/Repos/AdamBrowserAgent/.venv/lib/python3.12/site-packages/nvidia/cublas/lib/libcublas.so.12",
        "libcublas.so",
        NULL
    };
    for (int i = 0; paths[i] != NULL; i++) {
        g_cb_lib = dlopen(paths[i], RTLD_NOW | RTLD_GLOBAL);
        if (g_cb_lib != NULL) break;
    }
    if (g_cb_lib == NULL) return -1;
    g_cb_create   = (cb_create_fn)dlsym(g_cb_lib, "cublasCreate_v2");
    g_cb_destroy  = (cb_destroy_fn)dlsym(g_cb_lib, "cublasDestroy_v2");
    g_cb_set_math = (cb_set_math_fn)dlsym(g_cb_lib, "cublasSetMathMode");
    g_cb_sgemm    = (cb_sgemm_fn)dlsym(g_cb_lib, "cublasSgemm_v2");
    g_cb_gemmex   = (cb_gemmex_fn)dlsym(g_cb_lib, "cublasGemmEx");
    if (!g_cb_create || !g_cb_destroy || !g_cb_set_math || !g_cb_sgemm || !g_cb_gemmex) {
        return -2;
    }
    return 0;
}

int spinor_cublas_create(uint64_t *out_handle, int tf32) {
    int rc = ensure_cublas_loaded();
    if (rc != 0) return rc;
    cublasHandle_t h = NULL;
    rc = g_cb_create(&h);
    if (rc != 0) return rc;
    /* CUBLAS_TF32_TENSOR_OP_MATH = 3, CUBLAS_DEFAULT_MATH = 0 */
    rc = g_cb_set_math(h, tf32 ? 3 : 0);
    if (rc != 0) {
        g_cb_destroy(h);
        return rc;
    }
    *out_handle = (uint64_t)(uintptr_t)h;
    return 0;
}

int spinor_cublas_destroy(uint64_t handle) {
    if (!g_cb_destroy || handle == 0) return 0;
    return g_cb_destroy((cublasHandle_t)(uintptr_t)handle);
}

/* Row-major FP32/TF32 GEMM: C[M x N] = alpha * op(A) @ op(B) + beta * C[M x N] */
int spinor_cublas_sgemm_rm(
    uint64_t handle,
    int transA, int transB,
    int M, int N, int K,
    float alpha,
    uint64_t dA, uint64_t dB,
    float beta,
    uint64_t dC)
{
    if (!g_cb_sgemm) return -1;
    int opA = transA ? 1 : 0;
    int opB = transB ? 1 : 0;
    int lda = transA ? M : K;
    int ldb = transB ? K : N;
    int ldc = N;
    return g_cb_sgemm(
        (cublasHandle_t)(uintptr_t)handle,
        opB, opA, N, M, K,
        &alpha,
        (const float *)(uintptr_t)dB, ldb,
        (const float *)(uintptr_t)dA, lda,
        &beta,
        (float *)(uintptr_t)dC, ldc);
}

/* Row-major FP16-input FP32-accumulate Tensor-Core GEMM (2.5x faster on SM 12.0!) */
int spinor_cublas_hgemm_f32_rm(
    uint64_t handle,
    int transA, int transB,
    int M, int N, int K,
    float alpha,
    uint64_t dA_f16, uint64_t dB_f16,
    float beta,
    uint64_t dC_f32)
{
    if (!g_cb_gemmex) return -1;
    int opA = transA ? 1 : 0;
    int opB = transB ? 1 : 0;
    int lda = transA ? M : K;
    int ldb = transB ? K : N;
    int ldc = N;
    /* CUDA_R_16F = 2, CUDA_R_32F = 0, CUBLAS_COMPUTE_32F = 68, CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 */
    return g_cb_gemmex(
        (cublasHandle_t)(uintptr_t)handle,
        opB, opA, N, M, K,
        &alpha,
        (const void *)(uintptr_t)dB_f16, 2, ldb,
        (const void *)(uintptr_t)dA_f16, 2, lda,
        &beta,
        (void *)(uintptr_t)dC_f32, 0, ldc,
        68, 99);
}
