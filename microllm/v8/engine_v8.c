/* engine.c: Pure C11 + SM 12.0 PTX (via CUDA Driver + NVRTC + cuBLAS)
   microLLM pretraining, gradcheck, extrapolation, attractor, and MQAR benchmark suite.
   Zero Python, zero framework overhead.
*/
#define _POSIX_C_SOURCE 200809L
#include "../src/gpu_rt.h"

typedef int (*cublasGemmEx_fn)(cublasHandle_t, int, int, int, int, int,
    const void *, const void *, int, int, const void *, int, int,
    const void *, void *, int, int, int, int);
static cublasGemmEx_fn g_gemmEx = NULL;
/* --bf16 preserves the old training path. --fp16 packs IEEE binary16. */
enum { MIXED_NONE = 0, MIXED_BFLOAT = 1, MIXED_HALF = 2 }; /* older V5 clients set 1 */
static int g_fp16 = MIXED_NONE;
static int g_loc_w_override = 0;
static int g_omega_mode = 0;      /* 0=geom_shared, 1=geom_staggered, 2=coprime_vernier */
static float g_surv_tau = -2.0f;  /* > -1.5f enables Parzival survival-threshold TC attention */
static float g_fp16_scale = 128.0f;
static const char *g_neg_bin_override = "";
static float g_neg_alpha = 0.12f;
static float g_grad_sign_scale = 1.0f;
static const char *g_mix_bin_override = "";
static const char *g_replay_bin_override = "";
static float g_mix_ratio = 0.0f;
static int g_wsd_mode = 0; /* 0=normal (80/20), 1=flat (warmup+stable), 2=decay-only (100% 1-sqrt cooldown) */
static int g_save_every_override = 0;
static int g_log_every_override = 0;
static int g_eval_test_flag = 0;
static int g_grad_ckpt = 0;
static int g_step_offset = 0;
static const char *g_opt_load_path = "";
static const char *g_opt_save_path = "";
#include "slt_opt.h"
#include "slt_p1.h"
static int g_huginn_r_eval = 4;    /* default R_eval = 4 -> 1 + 3*4 + 1 = 14 effective layers */
static int g_huginn_r_bptt = 2;    /* live BPTT core cycles per training step */
static int g_huginn_r_pre_max = 5; /* r_pre ~ Unif{0 .. g_huginn_r_pre_max} detached pre-loops */
static float g_muon_c_rms = 0.45f;  /* > 0: Moonlight RMS-matched Muon; <= 0: legacy 10x mode */
static float g_w3_floor = 0.0f;     /* > 0: minimum column L2 norm on W3 (e.g. 0.05) */
static float g_wq_stiefel = 0.0f;   /* > 0: peak Soft-Stiefel rho_0 on W_Q (e.g. 0.002) */
static float g_wd_override = -1.0f; /* >= 0: CLI --wd override */
static float g_cur_lr_ratio = 1.0f; /* cur_lr / peak_lr for Soft-Stiefel schedule */
static float loss_scale(void) { return g_fp16 == MIXED_HALF ? g_fp16_scale : 1.0f; }
static CUdeviceptr g_hbuf[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
static CUdeviceptr g_f32tmp[3] = {0, 0, 0};
static size_t g_hcap = 0;

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define VOCAB 256
#define DH 16
#define DH32 32
#define ROPE_DH 32
#define CK 8
#define CK32 4
#define EMA_M 8
#define NG_DIM 32
#define MAX_LAYERS 16
#define MAX_LOOP_K 32
#define LN2 0.69314718055994530942

/* -------------------------------------------------------------------------
   Deterministic SplitMix64 + Box-Muller RNG
   ------------------------------------------------------------------------- */
typedef struct { uint64_t s; } Rng;

static uint64_t rng_u64(Rng *r) {
    uint64_t z = (r->s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float rng_f32(Rng *r) {
    return (float)((rng_u64(r) >> 40) * (1.0 / 16777216.0));
}

static float rng_normal(Rng *r) {
    float u1 = rng_f32(r);
    float u2 = rng_f32(r);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530717958647692f * u2);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* -------------------------------------------------------------------------
   Kernel handles
   ------------------------------------------------------------------------- */
typedef struct {
    CUmodule mod;
    CUfunction add_scaled_vec, scale_vec, add_row_bias, sum_rows_bwd, dot_reduce_partial;
    CUfunction embed_real_fwd, embed_real_bwd, embed_cx_fwd, embed_cx_bwd;
    CUfunction xent256_fwd_bwd;
    CUfunction rmsnorm_fwd, rmsnorm_bwd, swiglu_fwd, swiglu_bwd;
    CUfunction cx_rmsnorm_fwd, cx_rmsnorm_bwd, cx_sphere_fwd, cx_sphere_bwd;
    CUfunction cx_head_unitnorm_fwd, cx_head_unitnorm_bwd;
    CUfunction real_head_unitnorm_fwd, real_head_unitnorm_bwd;
    CUfunction cx_head_rmsnorm_fwd, cx_head_rmsnorm_bwd;
    CUfunction real_head_rmsnorm_fwd, real_head_rmsnorm_bwd;
    CUfunction cx_soliton_fwd, cx_soliton_bwd;
    CUfunction loxo_diag_fwd, loxo_diag_bwd;
    CUfunction sl2c_build_rotors, sl2c_rotors_bwd, loxo_sl2c_fwd, loxo_sl2c_bwd;
    CUfunction cx_mag_fwd, cx_mag_bwd, loxo_delta_fwd, loxo_delta_bwd;
    CUfunction loxo_sl2c_delta_fwd, loxo_sl2c_delta_bwd;
    CUfunction loxo_sl2c_dyn_fwd, loxo_sl2c_dyn_bwd;
    CUfunction cx_head32_unitnorm_fwd, cx_head32_unitnorm_bwd;
    CUfunction cx_ridge_mem32_fwd, cx_ridge_mem32_bwd;
    CUfunction cx_ridge_prior32_fwd, cx_ridge_prior32_bwd;
    CUfunction cx_ridge_state32_fwd, cx_ridge_state32_bwd;
    CUfunction cx_head32_rmsnorm_fwd, cx_head32_rmsnorm_bwd;
    CUfunction loxo_sl2c_r32_fwd, loxo_sl2c_r32_bwd;
    CUfunction cx_conv4_fwd, cx_conv4_bwd;
    CUfunction loxo_ortho_fwd, loxo_ortho_bwd;
    CUfunction cx_boltz_ema_fwd, cx_boltz_ema_bwd;
    CUfunction bessel_K_fwd, bessel_K_bwd;
    CUfunction geodesic_exp_fwd, geodesic_exp_bwd;
    CUfunction holo_cayley_fwd, holo_cayley_bwd;
    CUfunction holo_cayley_dyn_fwd, holo_cayley_dyn_bwd;
    CUfunction loxo_ortho_r32_fwd, loxo_ortho_r32_bwd;
    CUfunction cx_conv8_fwd, cx_conv8_bwd;
    CUfunction cx_boltz_ema32_fwd, cx_boltz_ema32_bwd;
    CUfunction geodesic_exp64_fwd, geodesic_exp64_bwd;
    CUfunction holo_cayley_dyn64_fwd, holo_cayley_dyn64_bwd;
    CUfunction v0_blend_fwd, v0_blend_bwd;
    CUfunction cx_head32_sharp_unitnorm_fwd, cx_head32_sharp_unitnorm_bwd;
    CUfunction loxo_ortho_r32_house_fwd, loxo_ortho_r32_house_bwd;
    CUfunction cx_loc_rot32_fwd, cx_loc_rot32_bwd;
    CUfunction cx_loc_boltz32_fwd, cx_loc_boltz32_bwd_q, cx_loc_boltz32_bwd_kv;
    CUfunction cx_loc_boltz32_tc_fwd, cx_loc_boltz32_tc_bwd_q, cx_loc_boltz32_tc_bwd_kv;
    CUfunction cx_loc_boltz32_surv_tc_fwd, cx_loc_boltz32_surv_tc_bwd_q, cx_loc_boltz32_surv_tc_bwd_kv;
    CUfunction cx_conv16_fwd, cx_conv16_bwd;
    CUfunction cx_bilin_wave_fwd, cx_bilin_wave_bwd;
    CUfunction cumsum_bth_fwd, cumsum_bth_bwd;
    CUfunction cx_phase_boltz32_fwd, cx_phase_boltz32_bwd_q, cx_phase_boltz32_bwd_kv;
    CUfunction cx_phase_boltz32_tc_fwd, cx_phase_boltz32_tc_bwd_q, cx_phase_boltz32_tc_bwd_kv;
    CUfunction cx_hphase_boltz32_fwd, cx_hphase_boltz32_bwd_q, cx_hphase_boltz32_bwd_kv;
    CUfunction cx_hphase_boltz32_tc_fwd, cx_hphase_boltz32_tc_bwd_q, cx_hphase_boltz32_tc_bwd_kv;
    CUfunction cx_kema32_fwd, cx_kema32_bwd;
    CUfunction cx_head32_gauge_fwd, cx_head32_gauge_bwd_x, cx_head32_gauge_bwd_u;
    CUfunction cx_ngram_hash_fwd, cx_ngram_hash_bwd;
    CUfunction cx_ngram_v4_fwd, cx_ngram_v4_bwd;
    CUfunction cx_kshift4_fwd, cx_kshift4_bwd;
    CUfunction cx_phase_gate_add_fwd, cx_phase_gate_add_bwd;
    CUfunction cx_add_complex_scaled, cx_add_complex_scaled_bwd;
    CUfunction loxo_ortho_r32_decay_fwd, loxo_ortho_r32_decay_bwd;
    CUfunction dirac_read_fwd, dirac_read_bwd, dirac_mix_fwd, dirac_mix_bwd;
    CUfunction born_logit_fwd, born_logit_bwd, f32_to_f16_scaled, shift_targets;
    CUfunction cx_lie_exp_step_fwd, cx_lie_exp_step_bwd;
    CUfunction f32_to_bf16_vec, cx_bf16_pack_sum, cx_bf16_pack_diff;
    CUfunction f32_to_half_vec, cx_half_pack_sum, cx_half_pack_diff;
    CUfunction cx_gauss_fwd_combine, cx_gauss_bwd_combine, cx_scale_by_inv_sqrt;
    CUfunction add2_inplace, add3_inplace;
    CUfunction rope_qknorm_fwd, rope_qknorm_bwd;
    CUfunction causal_attn_fwd, causal_attn_bwd_q, causal_attn_bwd_kv;
    CUfunction adamw_step, adamw_step_masked;
    CUfunction muon_nesterov_prep, muon_lincomb, muon_apply_update;
    CUfunction real_scale_by_inv_sqrt, muon_soft_stiefel_blend;
    CUfunction muon_w3_col_floor_real, muon_w3_col_floor_cx;
    CUfunction cx_gqa2_expand_fwd, cx_gqa2_reduce_bwd;
    CUfunction cx_loc_rot32_gqa_fwd, cx_loc_rot32_gqa_bwd;
    CUfunction cx_povm_boltz32_fwd, cx_povm_boltz32_bwd_q, cx_povm_boltz32_bwd_kv;
    CUfunction cx_spin_mobius_step_fwd, cx_spin_mobius_step_bwd;
    CUfunction cx_bilin_hadamard_fwd, cx_bilin_hadamard_bwd;
} Kernels;

static Kernels K;
static int g_use_ref_boltz = 0;

static void kernels_load(const char *cu_path, const char *ptx_out) {
    K.mod = gpu_compile_ptx_file(cu_path, ptx_out);
    #define F(name) K.name = gpu_fn(K.mod, #name)
    F(add_scaled_vec); F(scale_vec); F(add_row_bias); F(sum_rows_bwd); F(dot_reduce_partial);
    F(embed_real_fwd); F(embed_real_bwd); F(embed_cx_fwd); F(embed_cx_bwd);
    F(xent256_fwd_bwd);
    F(rmsnorm_fwd); F(rmsnorm_bwd); F(swiglu_fwd); F(swiglu_bwd);
    F(cx_rmsnorm_fwd); F(cx_rmsnorm_bwd); F(cx_sphere_fwd); F(cx_sphere_bwd);
    F(cx_head_unitnorm_fwd); F(cx_head_unitnorm_bwd);
    F(real_head_unitnorm_fwd); F(real_head_unitnorm_bwd);
    F(cx_head_rmsnorm_fwd); F(cx_head_rmsnorm_bwd);
    F(real_head_rmsnorm_fwd); F(real_head_rmsnorm_bwd);
    F(cx_soliton_fwd); F(cx_soliton_bwd);
    F(loxo_diag_fwd); F(loxo_diag_bwd);
    F(sl2c_build_rotors); F(sl2c_rotors_bwd); F(loxo_sl2c_fwd); F(loxo_sl2c_bwd);
    F(cx_mag_fwd); F(cx_mag_bwd); F(loxo_delta_fwd); F(loxo_delta_bwd);
    F(loxo_sl2c_delta_fwd); F(loxo_sl2c_delta_bwd);
    F(loxo_sl2c_dyn_fwd); F(loxo_sl2c_dyn_bwd);
    F(cx_head32_unitnorm_fwd); F(cx_head32_unitnorm_bwd);
    F(cx_ridge_mem32_fwd); F(cx_ridge_mem32_bwd);
    F(cx_ridge_prior32_fwd); F(cx_ridge_prior32_bwd);
    F(cx_ridge_state32_fwd); F(cx_ridge_state32_bwd);
    F(cx_head32_rmsnorm_fwd); F(cx_head32_rmsnorm_bwd);
    F(loxo_sl2c_r32_fwd); F(loxo_sl2c_r32_bwd);
    F(cx_conv4_fwd); F(cx_conv4_bwd);
    F(loxo_ortho_fwd); F(loxo_ortho_bwd);
    F(cx_boltz_ema_fwd); F(cx_boltz_ema_bwd);
    F(bessel_K_fwd); F(bessel_K_bwd);
    F(geodesic_exp_fwd); F(geodesic_exp_bwd);
    F(holo_cayley_fwd); F(holo_cayley_bwd);
    F(holo_cayley_dyn_fwd); F(holo_cayley_dyn_bwd);
    F(loxo_ortho_r32_fwd); F(loxo_ortho_r32_bwd);
    F(cx_conv8_fwd); F(cx_conv8_bwd);
    F(cx_boltz_ema32_fwd); F(cx_boltz_ema32_bwd);
    F(geodesic_exp64_fwd); F(geodesic_exp64_bwd);
    F(holo_cayley_dyn64_fwd); F(holo_cayley_dyn64_bwd);
    F(v0_blend_fwd); F(v0_blend_bwd);
    F(cx_head32_sharp_unitnorm_fwd); F(cx_head32_sharp_unitnorm_bwd);
    F(loxo_ortho_r32_house_fwd); F(loxo_ortho_r32_house_bwd);
    F(cx_loc_rot32_fwd); F(cx_loc_rot32_bwd);
    F(cx_loc_boltz32_fwd); F(cx_loc_boltz32_bwd_q); F(cx_loc_boltz32_bwd_kv);
    F(cx_loc_boltz32_tc_fwd); F(cx_loc_boltz32_tc_bwd_q); F(cx_loc_boltz32_tc_bwd_kv);
    F(cx_loc_boltz32_surv_tc_fwd); F(cx_loc_boltz32_surv_tc_bwd_q); F(cx_loc_boltz32_surv_tc_bwd_kv);
    F(cx_conv16_fwd); F(cx_conv16_bwd);
    F(cx_bilin_wave_fwd); F(cx_bilin_wave_bwd);
    F(cumsum_bth_fwd); F(cumsum_bth_bwd);
    F(cx_phase_boltz32_fwd); F(cx_phase_boltz32_bwd_q); F(cx_phase_boltz32_bwd_kv);
    F(cx_phase_boltz32_tc_fwd); F(cx_phase_boltz32_tc_bwd_q); F(cx_phase_boltz32_tc_bwd_kv);
    F(cx_hphase_boltz32_fwd); F(cx_hphase_boltz32_bwd_q); F(cx_hphase_boltz32_bwd_kv);
    F(cx_hphase_boltz32_tc_fwd); F(cx_hphase_boltz32_tc_bwd_q); F(cx_hphase_boltz32_tc_bwd_kv);
    F(cx_kema32_fwd); F(cx_kema32_bwd);
    F(cx_head32_gauge_fwd); F(cx_head32_gauge_bwd_x); F(cx_head32_gauge_bwd_u);
    F(cx_ngram_hash_fwd); F(cx_ngram_hash_bwd);
    F(cx_ngram_v4_fwd); F(cx_ngram_v4_bwd);
    F(cx_kshift4_fwd); F(cx_kshift4_bwd);
    F(cx_phase_gate_add_fwd); F(cx_phase_gate_add_bwd);
    F(cx_add_complex_scaled); F(cx_add_complex_scaled_bwd);
    F(loxo_ortho_r32_decay_fwd); F(loxo_ortho_r32_decay_bwd);
    F(dirac_read_fwd); F(dirac_read_bwd); F(dirac_mix_fwd); F(dirac_mix_bwd);
    F(born_logit_fwd); F(born_logit_bwd); F(f32_to_f16_scaled); F(shift_targets);
    F(cx_lie_exp_step_fwd); F(cx_lie_exp_step_bwd);
    F(f32_to_bf16_vec); F(cx_bf16_pack_sum); F(cx_bf16_pack_diff);
    F(f32_to_half_vec); F(cx_half_pack_sum); F(cx_half_pack_diff);
    F(cx_gauss_fwd_combine); F(cx_gauss_bwd_combine); F(cx_scale_by_inv_sqrt);
    F(add2_inplace); F(add3_inplace);
    F(rope_qknorm_fwd); F(rope_qknorm_bwd);
    F(causal_attn_fwd); F(causal_attn_bwd_q); F(causal_attn_bwd_kv);
    F(adamw_step); F(adamw_step_masked);
    F(muon_nesterov_prep); F(muon_lincomb); F(muon_apply_update);
    F(real_scale_by_inv_sqrt); F(muon_soft_stiefel_blend);
    F(muon_w3_col_floor_real); F(muon_w3_col_floor_cx);
    F(cx_gqa2_expand_fwd); F(cx_gqa2_reduce_bwd);
    F(cx_loc_rot32_gqa_fwd); F(cx_loc_rot32_gqa_bwd);
    F(cx_povm_boltz32_fwd); F(cx_povm_boltz32_bwd_q); F(cx_povm_boltz32_bwd_kv);
    F(cx_spin_mobius_step_fwd); F(cx_spin_mobius_step_bwd);
    F(cx_bilin_hadamard_fwd); F(cx_bilin_hadamard_bwd);
    #undef F
}

static void launch1d(CUfunction fn, int total, int blk, void **args) {
    int grid = (total + blk - 1) / blk;
    CU_CHK(G.cuLaunchKernel(fn, (unsigned)grid, 1, 1, (unsigned)blk, 1, 1, 0, NULL, args, NULL));
}

static void launch_grid(CUfunction fn, int gx, int gy, int bx, void **args) {
    CU_CHK(G.cuLaunchKernel(fn, (unsigned)gx, (unsigned)gy, 1, (unsigned)bx, 1, 1, 0, NULL, args, NULL));
}

/* 4-Stream Concurrent Compartment Execution (zero numerical change vs serial) */
typedef void *CUevent;
static int g_4s_ready = 0;
static int g_no_4s = 0;
static CUstream g_s_ortho, g_s_ema, g_s_holo, g_s_loc;
static CUevent g_ev_pre, g_ev_ortho, g_ev_ema, g_ev_holo, g_ev_loc;
static CUresult (*g_cuStreamCreate)(CUstream *, unsigned int);
static CUresult (*g_cuEventCreate)(CUevent *, unsigned int);
static CUresult (*g_cuEventRecord)(CUevent, CUstream);
static CUresult (*g_cuStreamWaitEvent)(CUstream, CUevent, unsigned int);
static CUresult (*g_cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream);

static void ensure_4s(void) {
    if (g_4s_ready) return;
    g_cuStreamCreate    = sym_req(G.h_cuda, "cuStreamCreate");
    g_cuEventCreate     = sym_req(G.h_cuda, "cuEventCreate");
    g_cuEventRecord     = sym_req(G.h_cuda, "cuEventRecord");
    g_cuStreamWaitEvent = sym_req(G.h_cuda, "cuStreamWaitEvent");
    g_cuMemsetD32Async  = sym_req(G.h_cuda, "cuMemsetD32Async");
    CU_CHK(g_cuStreamCreate(&g_s_ortho, 1u));
    CU_CHK(g_cuStreamCreate(&g_s_ema,   1u));
    CU_CHK(g_cuStreamCreate(&g_s_holo,  1u));
    CU_CHK(g_cuStreamCreate(&g_s_loc,   1u));
    CU_CHK(g_cuEventCreate(&g_ev_pre,   2u));
    CU_CHK(g_cuEventCreate(&g_ev_ortho, 2u));
    CU_CHK(g_cuEventCreate(&g_ev_ema,   2u));
    CU_CHK(g_cuEventCreate(&g_ev_holo,  2u));
    CU_CHK(g_cuEventCreate(&g_ev_loc,   2u));
    g_4s_ready = 1;
}

static void launch_grid_s(CUfunction fn, int gx, int gy, int bx, void **args, CUstream st) {
    CU_CHK(G.cuLaunchKernel(fn, (unsigned)gx, (unsigned)gy, 1, (unsigned)bx, 1, 1, 0, st, args, NULL));
}

static void launch1d_s(CUfunction fn, int total, int blk, void **args, CUstream st) {
    int grid = (total + blk - 1) / blk;
    CU_CHK(G.cuLaunchKernel(fn, (unsigned)grid, 1, 1, (unsigned)blk, 1, 1, 0, st, args, NULL));
}

static void gpu_zero_s(CUdeviceptr p, size_t n_floats, CUstream st) {
    CU_CHK(g_cuMemsetD32Async(p, 0u, n_floats, st));
}

static void fp16_ensure(size_t n_elems) {
    if (n_elems <= g_hcap) return;
    for (int i = 0; i < 9; i++) {
        if (g_hbuf[i]) G.cuMemFree(g_hbuf[i]);
        g_hbuf[i] = gpu_alloc(n_elems * 2);
    }
    for (int i = 0; i < 3; i++) {
        if (g_f32tmp[i]) G.cuMemFree(g_f32tmp[i]);
        g_f32tmp[i] = gpu_alloc(n_elems * 4);
    }
    g_hcap = n_elems;
}

static void mixed_gemm_raw(int transA, int transB, int M, int N, int K_dim,
                          float alpha, CUdeviceptr Ah, CUdeviceptr Bh,
                          float beta, CUdeviceptr C32) {
    int opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    int opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    int lda = transA ? M : K_dim;
    int ldb = transB ? K_dim : N;
    int ldc = N;
    const int input_type = (g_fp16 == MIXED_HALF) ? 2 : 14;
    /* CUDA_R_16F=2, CUDA_R_16BF=14, CUDA_R_32F=0, CUBLAS_COMPUTE_32F=68, CUBLAS_GEMM_DEFAULT_TENSOR_OP=99 */
    BLAS_CHK(g_gemmEx(G.blas, opB, opA, N, M, K_dim,
                      &alpha, (const void *)Bh, input_type, ldb,
                      (const void *)Ah, input_type, lda,
                      &beta, (void *)C32, 0, ldc, 68, 99));
}

static void v2_cx_linear_fwd_rx(int M, int Out, int In,
                                CUdeviceptr Xr, CUdeviceptr Xi,
                                CUdeviceptr Wr, CUdeviceptr Wi,
                                CUdeviceptr Yr, CUdeviceptr Yi, int reuse_x) {
    if (!g_fp16) {
        gpu_cx_linear_fwd(M, Out, In, Xr, Xi, Wr, Wi, Yr, Yi);
        return;
    }
    size_t szX = (size_t)M * In, szW = (size_t)Out * In, szY = (size_t)M * Out;
    size_t mx = szX > szW ? szX : szW;
    if (szY > mx) mx = szY;
    fp16_ensure(mx);
    int nX = (int)szX, nW = (int)szW, nY = (int)szY;
    if (!reuse_x) {
        void *ax[] = {&Xr, &Xi, &g_hbuf[0], &g_hbuf[1], &g_hbuf[2], &nX};
        launch1d(g_fp16 == MIXED_HALF ? K.cx_half_pack_sum : K.cx_bf16_pack_sum, nX, 256, ax);
    }
    void *aw[] = {&Wr, &Wi, &g_hbuf[3], &g_hbuf[4], &g_hbuf[5], &nW};
    launch1d(g_fp16 == MIXED_HALF ? K.cx_half_pack_sum : K.cx_bf16_pack_sum, nW, 256, aw);
    /* Gauss 3-Multiply Complex GEMM: 3 mixed-precision Tensor-Core GEMMs instead of 4 (-25% FLOPs!) */
    mixed_gemm_raw(0, 1, M, Out, In, 1.0f, g_hbuf[0], g_hbuf[3], 0.0f, Yr);
    mixed_gemm_raw(0, 1, M, Out, In, 1.0f, g_hbuf[1], g_hbuf[4], 0.0f, Yi);
    mixed_gemm_raw(0, 1, M, Out, In, 1.0f, g_hbuf[2], g_hbuf[5], 0.0f, g_f32tmp[0]);
    void *ac[] = {&Yr, &Yi, &g_f32tmp[0], &nY};
    launch1d(K.cx_gauss_fwd_combine, nY, 256, ac);
}

static void v2_cx_linear_fwd(int M, int Out, int In,
                             CUdeviceptr Xr, CUdeviceptr Xi,
                             CUdeviceptr Wr, CUdeviceptr Wi,
                             CUdeviceptr Yr, CUdeviceptr Yi) {
    v2_cx_linear_fwd_rx(M, Out, In, Xr, Xi, Wr, Wi, Yr, Yi, 0);
}

static void v2_cx_linear_bwd_rx(int M, int Out, int In,
                                CUdeviceptr Xr, CUdeviceptr Xi,
                                CUdeviceptr Wr, CUdeviceptr Wi,
                                CUdeviceptr dYr, CUdeviceptr dYi,
                                CUdeviceptr dXr, CUdeviceptr dXi, float beta_x,
                                CUdeviceptr dWr, CUdeviceptr dWi, int reuse_x) {
    if (!g_fp16) {
        gpu_cx_linear_bwd(M, Out, In, Xr, Xi, Wr, Wi, dYr, dYi, dXr, dXi, beta_x, dWr, dWi);
        return;
    }
    size_t szX = (size_t)M * In, szW = (size_t)Out * In, szY = (size_t)M * Out;
    size_t mx = szX > szW ? szX : szW;
    if (szY > mx) mx = szY;
    fp16_ensure(mx);
    int nX = (int)szX, nW = (int)szW, nY = (int)szY;
    if (!reuse_x) {
        void *ax[] = {&Xr,  &Xi,  &g_hbuf[0], &g_hbuf[1], &g_hbuf[2], &nX};
        launch1d(g_fp16 == MIXED_HALF ? K.cx_half_pack_sum : K.cx_bf16_pack_sum,  nX, 256, ax);
    }
    void *aw[] = {&Wr,  &Wi,  &g_hbuf[3], &g_hbuf[4], &g_hbuf[5], &nW};
    void *ay[] = {&dYr, &dYi, &g_hbuf[6], &g_hbuf[7], &g_hbuf[8], &nY};
    launch1d(g_fp16 == MIXED_HALF ? K.cx_half_pack_sum : K.cx_bf16_pack_sum,  nW, 256, aw);
    launch1d(g_fp16 == MIXED_HALF ? K.cx_half_pack_diff : K.cx_bf16_pack_diff, nY, 256, ay);
    /* dX: 3 mixed-precision Tensor-Core GEMMs (Q1=dYr@Wr, Q2=dYi@Wi, Q3=(dYi-dYr)@(Wr+Wi)) */
    mixed_gemm_raw(0, 0, M, In, Out, 1.0f, g_hbuf[6], g_hbuf[3], 0.0f, g_f32tmp[0]);
    mixed_gemm_raw(0, 0, M, In, Out, 1.0f, g_hbuf[7], g_hbuf[4], 0.0f, g_f32tmp[1]);
    mixed_gemm_raw(0, 0, M, In, Out, 1.0f, g_hbuf[8], g_hbuf[5], 0.0f, g_f32tmp[2]);
    void *acx[] = {&g_f32tmp[0], &g_f32tmp[1], &g_f32tmp[2], &dXr, &dXi, &beta_x, &nX};
    launch1d(K.cx_gauss_bwd_combine, nX, 256, acx);
    /* dW: 3 mixed-precision Tensor-Core GEMMs (R1=dYr^T@Xr, R2=dYi^T@Xi, R3=(dYi-dYr)^T@(Xr+Xi)) */
    mixed_gemm_raw(1, 0, Out, In, M, 1.0f, g_hbuf[6], g_hbuf[0], 0.0f, g_f32tmp[0]);
    mixed_gemm_raw(1, 0, Out, In, M, 1.0f, g_hbuf[7], g_hbuf[1], 0.0f, g_f32tmp[1]);
    mixed_gemm_raw(1, 0, Out, In, M, 1.0f, g_hbuf[8], g_hbuf[2], 0.0f, g_f32tmp[2]);
    float one_b = 1.0f;
    void *acw[] = {&g_f32tmp[0], &g_f32tmp[1], &g_f32tmp[2], &dWr, &dWi, &one_b, &nW};
    launch1d(K.cx_gauss_bwd_combine, nW, 256, acw);
}

static void v2_cx_linear_bwd(int M, int Out, int In,
                             CUdeviceptr Xr, CUdeviceptr Xi,
                             CUdeviceptr Wr, CUdeviceptr Wi,
                             CUdeviceptr dYr, CUdeviceptr dYi,
                             CUdeviceptr dXr, CUdeviceptr dXi, float beta_x,
                             CUdeviceptr dWr, CUdeviceptr dWi) {
    v2_cx_linear_bwd_rx(M, Out, In, Xr, Xi, Wr, Wi, dYr, dYi, dXr, dXi, beta_x, dWr, dWi, 0);
}

static void v2_real_gemm(int transA, int transB, int M, int N, int K_dim,
                         float alpha, CUdeviceptr A32, CUdeviceptr B32,
                         float beta, CUdeviceptr C32) {
    if (!g_fp16 || (size_t)M * (size_t)N * (size_t)K_dim < 4194304ULL) {
        gpu_gemm(transA, transB, M, N, K_dim, alpha, A32, B32, beta, C32);
        return;
    }
    size_t szA = (size_t)M * K_dim, szB = (size_t)K_dim * N;
    fp16_ensure(szA > szB ? szA : szB);
    int nA = (int)szA, nB = (int)szB;
    void *aa[] = {&A32, &g_hbuf[0], &nA}; launch1d(g_fp16 == MIXED_HALF ? K.f32_to_half_vec : K.f32_to_bf16_vec, nA, 256, aa);
    void *ab[] = {&B32, &g_hbuf[1], &nB}; launch1d(g_fp16 == MIXED_HALF ? K.f32_to_half_vec : K.f32_to_bf16_vec, nB, 256, ab);
    mixed_gemm_raw(transA, transB, M, N, K_dim, alpha, g_hbuf[0], g_hbuf[1], beta, C32);
}

#define gpu_gemm v2_real_gemm
#define gpu_cx_linear_fwd v2_cx_linear_fwd
#define gpu_cx_linear_bwd v2_cx_linear_bwd

/* -------------------------------------------------------------------------
   Model architecture specs & contiguous parameter arena
   ------------------------------------------------------------------------- */
typedef enum {
    ARM_REF_ROPE = 0,
    ARM_LIN_REAL,
    ARM_LIN_GAMMA,
    ARM_LIN_OMEGA,
    ARM_LOXO_CX,
    ARM_LOXO_FIXED,
    ARM_LOXO_SL2C,
    ARM_LOXO_DELTA,
    ARM_LOXO_SL2C_DELTA,
    ARM_LOXO_SL2C_DYN,
    ARM_LOXO_SL2C_R32,
    ARM_LOXO_SL2C_CONV,
    ARM_LOXO_SL2C_R32_CONV,
    ARM_LOXO_ORTHO,
    ARM_LOXO_SL2C_ORTHO,
    ARM_LOXO_SL2C_ORTHO_EMA,
    ARM_LOXO_TRI_HOLO,
    ARM_TRI_GEO_ONLY,
    ARM_TRI_HOLO_ONLY,
    ARM_TRI_SPLIT_R,
    ARM_TRI_PURE_R0,
    ARM_TRI_SPLIT_V2,
    ARM_TRI_SPLIT_V3,
    ARM_LOXO_ORTHO_R32,
    ARM_TRI_R32,
    ARM_TRI_R32_V0,
    ARM_TRI_R32_HOUSE,
    ARM_TRI_R32_SHARP,
    ARM_TRI_R32_FULL,
    ARM_TRI_R32_6L,
    ARM_TRI_R32_8L,
    ARM_TRI_R32_6L_SHARP,
    ARM_TRI_R32_8L_SHARP,
    ARM_TRI_R32_6L_FULL,
    ARM_TRI_R32_8L_FULL,
    ARM_TRI_R32_3M,
    ARM_TRI_R32_10M,
    ARM_REF_ROPE_10M,
    ARM_TRI_R32_BOLTZ,
    ARM_TRI_R32_BOLTZ_3M,
    ARM_TRI_R32_BOLTZ_10M,
    ARM_LOXO_LOOP,
    ARM_LOXO_LOOP4X,
    ARM_LOXO_DELTA_LOOP,
    ARM_LOXO_SL2C_LOOP,
    ARM_LOXO_SL2C_DELTA_LOOP,
    ARM_V2_BASE,
    ARM_V2_UNTIED,
    ARM_V2_GATE,
    ARM_V2_BILIN,
    ARM_V2_PHASE,
    ARM_V2_DYNGAM,
    ARM_V2_CONV16,
    ARM_V2_ODECAY,
    ARM_V2_DIRAC,
    ARM_V2_W512,
    ARM_V2_GSINK,
    ARM_V2_BORN,
    ARM_V2_FCONV,
    ARM_V2_UNET,
    ARM_V2_MTP,
    ARM_V2_NGRAM_S,
    ARM_V2_NGRAM_M,
    ARM_V2_NG_L1,
    ARM_V2_CORE_ALL,
    ARM_V2_FULL_ALL,
    ARM_V2_CORE_10M,
    ARM_V2_FULL_10M,
    ARM_V3_CORE_CHAMP,
    ARM_V3_FULL_CHAMP,
    ARM_V3_TBORN,
    ARM_V3_HPHASE,
    ARM_V3_LOC_QK,
    ARM_V3_KEMA,
    ARM_V3_BILIN_ONLY,
    ARM_V3_DEPTH_ONLY,
    ARM_V3_FCONV_KERR,
    ARM_V3_W1024,
    ARM_V3_NG_BIG,
    ARM_V3_CORE_10M,
    ARM_V3_FULL_10M,
    ARM_V4_DYNGAM_S,
    ARM_V4_FULL_NOUNET,
    ARM_V4_FULL_NOBORN,
    ARM_V4_FULL_DYNGAM,
    ARM_V4_FCONV8,
    ARM_V4_KSHIFT,
    ARM_V4_NG4_65K,
    ARM_V4_NG4_D64,
    ARM_V4_NG4_262K,
    ARM_V4_NG_OUT,
    ARM_V4_CORE_10M,
    ARM_V4_FULL_10M,
    ARM_V5_LIE_STEP,
    ARM_V5_LOOP2_EULER,
    ARM_V5_LOOP2_LIE,
    ARM_V5_LOOP2_WIDE,
    ARM_V5_GRAND_65K,
    ARM_V5_GRAND_262K,
    ARM_V5_CHAMP_LOOP2,
    ARM_V5_W1024_CHAMP,
    ARM_V5_CORE_10M,
    ARM_V5_FULL_10M,
    ARM_V5_LOOP2_10M,
    ARM_V5_GRAND_LOOP2,
    ARM_V5_WIDE_DIRAC_LOOP2,
    ARM_V5_DIRAC_LOOP2_10M,
    ARM_V5_FLAGSHIP_10M,
    ARM_V5_WIDE8_10M,
    ARM_V6_NOHOLO_5M, ARM_V6_RIDGE_5M,
    ARM_V6_PRIOR_5M, ARM_V6_PRIOR_ROT1_5M, ARM_V6_NOHOLO_ROT1_5M,
    ARM_V7_MID_EMB_5M, ARM_V7_MID_STATE_5M,
    ARM_V7_6L_BASE_8M, ARM_V7_6L_EMB_8M, ARM_V7_6L_STATE_8M,
    ARM_V8_12L_D256_NG65K, ARM_V8_12L_D256_NG0,
    ARM_V8_12L_D256_F896_NG65K, ARM_V8_16L_D256_NG65K,
    ARM_V8_8L_D384_NG65K,  ARM_V8_8L_D384_NG0,
    ARM_V8_8L_D384_F896_NG65K, ARM_V8_8L_D384_NG262K,
    ARM_V8_12L_D384_NG65K, ARM_V8_12L_D384_NG0,
    ARM_V8_12L_NAIVE_GQA,  ARM_V8_12L_CHIRAL_GQA,
    ARM_V8_12L_SPIN_BILIN, ARM_V8_12L_CHIRAL_SPIN_BILIN,
    ARM_V8_HUGINN_1_3R4_1,
    ARM_COUNT
} ArmKind;

static const char *ARM_NAMES[ARM_COUNT] = {
    "ref_rope", "lin_real", "lin_gamma", "lin_omega",
    "loxo_cx", "loxo_fixed", "loxo_sl2c", "loxo_delta",
    "loxo_sl2c_delta", "loxo_sl2c_dyn", "loxo_sl2c_r32",
    "loxo_sl2c_conv", "loxo_sl2c_r32_conv",
    "loxo_ortho", "loxo_sl2c_ortho", "loxo_sl2c_ortho_ema", "loxo_tri_holo",
    "tri_geo_only", "tri_holo_only", "tri_split_r", "tri_pure_r0", "tri_split_v2",
    "tri_split_v3", "loxo_ortho_r32",
    "tri_r32", "tri_r32_v0", "tri_r32_house", "tri_r32_sharp", "tri_r32_full",
    "tri_r32_6l", "tri_r32_8l", "tri_r32_6l_sharp", "tri_r32_8l_sharp", "tri_r32_6l_full", "tri_r32_8l_full",
    "tri_r32_3m", "tri_r32_10m", "ref_rope_10m",
    "tri_r32_boltz", "tri_r32_boltz_3m", "tri_r32_boltz_10m",
    "loxo_loop", "loxo_loop4x", "loxo_delta_loop",
    "loxo_sl2c_loop", "loxo_sl2c_delta_loop",
    "v2_base", "v2_untied", "v2_gate", "v2_bilin", "v2_phase", "v2_dyngam",
    "v2_conv16", "v2_odecay", "v2_dirac", "v2_w512", "v2_gsink", "v2_born", "v2_fconv", "v2_unet", "v2_mtp", "v2_ngram_s", "v2_ngram_m", "v2_ng_l1",
    "v2_core_all", "v2_full_all", "v2_core_10m", "v2_full_10m",
    "v3_core_champ", "v3_full_champ", "v3_tborn", "v3_hphase", "v3_loc_qk", "v3_kema",
    "v3_bilin_only", "v3_depth_only", "v3_fconv_kerr", "v3_w1024", "v3_ng_big",
    "v3_core_10m", "v3_full_10m",
    "v4_dyngam_s", "v4_full_nounet", "v4_full_noborn", "v4_full_dyngam",
    "v4_fconv8", "v4_kshift", "v4_ng4_65k", "v4_ng4_d64", "v4_ng4_262k", "v4_ng_out",
    "v4_core_10m", "v4_full_10m",
    "v5_lie_step", "v5_loop2_euler", "v5_loop2_lie", "v5_loop2_wide",
    "v5_grand_65k", "v5_grand_262k", "v5_champ_loop2", "v5_w1024_champ",
    "v5_core_10m", "v5_full_10m", "v5_loop2_10m",
    "v5_grand_loop2", "v5_wide_dirac_loop2", "v5_dirac_loop2_10m",
    "v5_flagship_10m", "v5_wide8_10m",
    "v6_noholo_5m", "v6_ridge_5m",
    "v6_prior_5m", "v6_prior_rot1_5m", "v6_noholo_rot1_5m",
    "v7_mid_emb_5m", "v7_mid_state_5m",
    "v7_6l_base_8m", "v7_6l_emb_8m", "v7_6l_state_8m",
    "v8_12l_d256_ng65k", "v8_12l_d256_ng0",
    "v8_12l_d256_f896_ng65k", "v8_16l_d256_ng65k",
    "v8_8l_d384_ng65k",  "v8_8l_d384_ng0",
    "v8_8l_d384_f896_ng65k", "v8_8l_d384_ng262k",
    "v8_12l_d384_ng65k", "v8_12l_d384_ng0",
    "v8_12l_naive_gqa",  "v8_12l_chiral_gqa",
    "v8_12l_spin_bilin", "v8_12l_chiral_spin_bilin",
    "v8_huginn_1_3r4_1"
};

static ArmKind parse_arm(const char *s) {
    for (int i = 0; i < ARM_COUNT; i++) if (strcmp(s, ARM_NAMES[i]) == 0) return (ArmKind)i;
    fprintf(stderr, "Unknown arm: %s\n", s);
    exit(1);
}

typedef struct {
    ArmKind kind;
    int is_cx;
    int looped;
    int fixed_rg;      /* freeze raw_gamma and omega (analytical layer-0 test) */
    int use_conv4;     /* 4-tap U(1)-equivariant complex causal wave-conv before QKV */
    int ortho_rot;     /* for mixer_mode>=10: 0=none (R=I), 1=all heads SL(2,C), 2=split timeless(h<H/2)+Loxo(h>=H/2) */
    int use_ema;       /* Compartment 3: Boltzmann multi-timescale EMA bank */
    int use_geo;       /* Geodesic query map Exp_{|psi>}(gamma P_psi |q>) */
    int use_holo;      /* Compartment 2: 1=static Eq.3 Bessel K + Cayley SO(32), 2=online Eq.3 Hebbian-Bessel K(t) */
    int phase_gate;    /* for mixer_mode>=10: 1=write gate s_t sees full [m1_r, m1_i] instead of |m1| */
    int use_split_glu; /* signed split-SwiGLU on complex FFN (2*Fc signed gates instead of Fc unsigned |u|) */
    int use_v0_skip;   /* Value-field V0 residual skip: v_l = (1-lam)*v_l + lam*v_0 for l>=1 */
    int use_house;     /* Cartan-Dieudonne Non-Abelian Unitary Householder Reflection H_q inside Eq. 2 */
    int use_sharp;     /* U(1)-equivariant Spinor Wavepacket Sharpness phi_alpha(z) on Q and K */
    int use_loc_boltz; /* Comp 4: Local W=256 Loxo-Rel Complex Boltzmann Spinor Field (O(T), O(1) mem!) */
    /* Stage 9 Pure-Spinor V2 BPB-Breakthrough flags */
    int use_untied_head; /* V2-1: untied complex output spinors lm_r/lm_i + logit bias lm_b[256] */
    int use_out_gate;    /* V2-2: multiplicative split-SiLU spinor output gate before W_o */
    int use_bilin_wave;  /* V2-3: non-commuting Kerr sum/diff frequency wavepacket interference */
    int use_phase_boltz; /* V2-4a: exact U(1)-gauge-invariant phase-transported local Boltzmann */
    int use_dyn_gamma;   /* V2-4b: causal cumulative data-dependent Loxo-Rel local damping G[b,t,h] */
    int use_ngram;       /* V2-5: Holographic Byte-NGram Spinor Field (ng_buckets = power of 2, 0=off) */
    int use_depth_res;   /* V2-6: Complex depth-superposition readout sum_l (a_l + i b_l) x_l */
    int use_ortho_decay; /* V2-8: Comp 1 Eq. 2 data-dependent scope-flush contraction gate lam_t in (0,1) */
    int use_dirac_hc;    /* V2-9: Dirac 2-stream SU(2) Spinor Doublet Hyper-Connection */
    int use_ngram_l1;    /* V2-10: Contextual Layer-1 phase-gated Holographic Byte-NGram injection */
    int loc_w;           /* V2-12: Local Boltzmann horizon (0 -> 256, or 512) */
    int use_gsink;       /* V3-4: Grand-Canonical Vacuum State energy eps_h in Comp 4 Boltzmann Z_t */
    int use_born_head;   /* V2-13: Born-rule hybrid readout r + gam * log(1 + r^2 + m^2) + b */
    int use_loc_qk;      /* V3-5: per-head 32x32 complex unitary gauge frame decoupling Comp 4 Q/K */
    int use_fconv_kerr;  /* V3-6: Kerr sum/diff-frequency wavepacket interference on FFN complex conv */
    int use_ffn_conv;    /* V3-1/V4-3: 4-tap (1) or 8-tap (8) U(1)-equivariant complex causal conv before FFN */
    int use_unet_skip;   /* V3-2: Complex U-Net encoder-decoder skip connections x_{L-1-k} -> x_k */
    int use_mtp;         /* V3-3: Auxiliary Multi-Byte Prediction (t+2, t+3) during training, 0 eval cost */
    int use_ngram_v4;    /* V4-1: Multi-scale n=2..8 Double-Hashed Z4 Phase Count-Sketch + complex order weights */
    int ng_dim;          /* V4-1: Holographic Spinor Field width (0 -> 32, or 64) */
    int use_ridge;       /* chunk-causal complex Ridge readout, d=32 (1=zero prior, 2=learned A0) */
    int use_mid_ridge;   /* Spinor-V7: mid-layer A0-Ridge after layer L/2-1 (1=emb target, 2=state S^63 target) */
    int use_ng_out;      /* V4-5: Phase-Gated Dual-End Holographic Readout (reuses W->ng_raw at final norm!) */
    int use_kshift;      /* V4-2: 3-lag U(1)-equivariant complex causal phase-delay strictly on K */
    int use_lie_step;    /* V5-1: Exact U(32) Lie-Group Exponential depth step on (S^63)^H */
    int n_loops;         /* V5-2: Multi-layer trunk loop count k (0/1=unlooped, 2=k=2 looped!) */
    int gqa_mode;        /* SLT P1-A: 0=full H KV heads, 1=Naive 2:1 GQA + POVM, 2=Chiral-Pair 2:1 GQA + POVM */
    int use_spin_bilin;  /* SLT P1-B: Single-Sphere Spin+(2*Dc,1) Mobius+Cayley step + Pure Bilinear FFN */
    int huginn_mode;     /* SLT P1-C: Huginn 1-3xR-1 Prelude-Core-Coda looped trunk + Zeeman anchor + Q_cyc */
    int dim;           /* D for real, Dc for complex */
    int n_heads;       /* H */
    int ffn_dim;       /* F for real, Fc for complex */
    int n_layers;      /* number of distinct weight blocks (1 if looped, 4 otherwise) */
    int default_K;     /* execution depth (n_layers if unlooped, K_train if looped) */
    int mixer_mode;    /* 0=rope, 1=lin_real, 2=lin_gamma, 3=lin_omega, 4=loxo_cx, 5=sl2c, 6=delta, 7=sl2c_delta, 8=sl2c_dyn, 9=sl2c_r32 */
} ModelCfg;

static ModelCfg make_cfg(ArmKind kind, int K_train, int big) {
    ModelCfg c;
    memset(&c, 0, sizeof(c));
    c.kind = kind;
    switch (kind) {
        case ARM_REF_ROPE:
            c.is_cx = 0; c.dim = big ? 192 : 128; c.n_heads = big ? 6 : 4; c.ffn_dim = big ? 384 : 320; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 0; break;
        case ARM_LIN_REAL:
            c.is_cx = 0; c.dim = big ? 192 : 128; c.n_heads = big ? 12 : 8; c.ffn_dim = big ? 384 : 320; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 1; break;
        case ARM_LIN_GAMMA:
            c.is_cx = 0; c.dim = big ? 192 : 128; c.n_heads = big ? 12 : 8; c.ffn_dim = big ? 384 : 320; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 2; break;
        case ARM_LIN_OMEGA:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 3; break;
        case ARM_LOXO_CX:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 4; break;
        case ARM_LOXO_FIXED:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 4; c.fixed_rg = 1; break;
        case ARM_LOXO_SL2C:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 5; break;
        case ARM_LOXO_DELTA:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 6; break;
        case ARM_LOXO_SL2C_DELTA:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 7; break;
        case ARM_LOXO_SL2C_DYN:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 8; break;
        case ARM_LOXO_SL2C_R32:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 9; break;
        case ARM_LOXO_SL2C_CONV:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 5; c.use_conv4 = 1; break;
        case ARM_LOXO_SL2C_R32_CONV:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 9; c.use_conv4 = 1; break;
        case ARM_LOXO_ORTHO:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 10; c.use_conv4 = 1; c.ortho_rot = 0; break;
        case ARM_LOXO_SL2C_ORTHO:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 11; c.use_conv4 = 1; c.ortho_rot = 1; break;
        case ARM_LOXO_SL2C_ORTHO_EMA:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 12; c.use_conv4 = 1; c.ortho_rot = 1; c.use_ema = 1; break;
        case ARM_LOXO_TRI_HOLO:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 13; c.use_conv4 = 1; c.ortho_rot = 1; c.use_ema = 1; c.use_geo = 1; c.use_holo = 1; break;
        case ARM_TRI_GEO_ONLY:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 13; c.use_conv4 = 1; c.ortho_rot = 1; c.use_geo = 1; break;
        case ARM_TRI_HOLO_ONLY:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 13; c.use_conv4 = 1; c.ortho_rot = 1; c.use_holo = 1; break;
        case ARM_TRI_SPLIT_R:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 13; c.use_conv4 = 1; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 1; break;
        case ARM_TRI_PURE_R0:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 13; c.use_conv4 = 1; c.ortho_rot = 0; c.use_ema = 1; c.use_geo = 1; c.use_holo = 1; break;
        case ARM_TRI_SPLIT_V2:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 13; c.use_conv4 = 1; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; break;
        case ARM_TRI_SPLIT_V3:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 8 : 6; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 13; c.use_conv4 = 1; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; break;
        case ARM_LOXO_ORTHO_R32:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 1; c.ortho_rot = 2; c.phase_gate = 1; c.use_split_glu = 1; break;
        case ARM_TRI_R32:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; break;
        case ARM_TRI_R32_V0:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; break;
        case ARM_TRI_R32_HOUSE:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_house = 1; break;
        case ARM_TRI_R32_SHARP:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; break;
        case ARM_TRI_R32_FULL:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_house = 1; c.use_sharp = 1; break;
        case ARM_TRI_R32_6L:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 136 : 80;  c.n_layers = 6; c.default_K = 6; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; break;
        case ARM_TRI_R32_8L:
            c.is_cx = 1; c.dim = big ? 96  : 64;  c.n_heads = big ? 3 : 2; c.ffn_dim = big ? 176 : 160; c.n_layers = 8; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; break;
        case ARM_TRI_R32_6L_SHARP:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 136 : 80;  c.n_layers = 6; c.default_K = 6; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; break;
        case ARM_TRI_R32_8L_SHARP:
            c.is_cx = 1; c.dim = big ? 96  : 64;  c.n_heads = big ? 3 : 2; c.ffn_dim = big ? 176 : 160; c.n_layers = 8; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; break;
        case ARM_TRI_R32_6L_FULL:
            c.is_cx = 1; c.dim = big ? 128 : 96;  c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 136 : 80;  c.n_layers = 6; c.default_K = 6; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_house = 1; c.use_sharp = 1; break;
        case ARM_TRI_R32_8L_FULL:
            c.is_cx = 1; c.dim = big ? 96  : 64;  c.n_heads = big ? 3 : 2; c.ffn_dim = big ? 176 : 160; c.n_layers = 8; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_house = 1; c.use_sharp = 1; break;
        case ARM_TRI_R32_3M:
            c.is_cx = 1; c.dim = 160; c.n_heads = 5;  c.ffn_dim = 320; c.n_layers = 6; c.default_K = 6; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; break;
        case ARM_TRI_R32_10M:
            c.is_cx = 1; c.dim = 256; c.n_heads = 8;  c.ffn_dim = 448; c.n_layers = 8; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; break;
        case ARM_REF_ROPE_10M:
            c.is_cx = 0; c.dim = 384; c.n_heads = 12; c.ffn_dim = 576; c.n_layers = 8; c.default_K = 8; c.mixer_mode = 0; break;
        case ARM_TRI_R32_BOLTZ:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; break;
        case ARM_TRI_R32_BOLTZ_3M:
            c.is_cx = 1; c.dim = 160; c.n_heads = 5; c.ffn_dim = 320; c.n_layers = 6; c.default_K = 6; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; break;
        case ARM_TRI_R32_BOLTZ_10M:
            c.is_cx = 1; c.dim = 256; c.n_heads = 8; c.ffn_dim = 448; c.n_layers = 8; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; break;
        case ARM_LOXO_LOOP:
            c.is_cx = 1; c.looped = 1; c.dim = 192; c.n_heads = 12; c.ffn_dim = 352; c.n_layers = 1; c.default_K = K_train; c.mixer_mode = 4; break;
        case ARM_LOXO_LOOP4X:
            c.is_cx = 1; c.looped = 1; c.dim = 96;  c.n_heads = 6;  c.ffn_dim = 192; c.n_layers = 1; c.default_K = K_train; c.mixer_mode = 4; break;
        case ARM_LOXO_DELTA_LOOP:
            c.is_cx = 1; c.looped = 1; c.dim = 192; c.n_heads = 12; c.ffn_dim = 352; c.n_layers = 1; c.default_K = K_train; c.mixer_mode = 6; break;
        case ARM_LOXO_SL2C_LOOP:
            c.is_cx = 1; c.looped = 1; c.dim = big ? 256 : 192; c.n_heads = big ? 16 : 12; c.ffn_dim = big ? 512 : 352; c.n_layers = 1; c.default_K = K_train; c.mixer_mode = 5; break;
        case ARM_LOXO_SL2C_DELTA_LOOP:
            c.is_cx = 1; c.looped = 1; c.dim = big ? 256 : 192; c.n_heads = big ? 16 : 12; c.ffn_dim = big ? 512 : 352; c.n_layers = 1; c.default_K = K_train; c.mixer_mode = 7; break;
        /* Stage 9 Pure-Spinor V2 Ablations (default --big = 1.5M scale matching Stage 7 Blood) */
        case ARM_V2_BASE:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; break;
        case ARM_V2_UNTIED:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_untied_head = 1; break;
        case ARM_V2_GATE:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 228 : 160; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_out_gate = 1; break;
        case ARM_V2_BILIN:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_bilin_wave = 1; c.use_depth_res = 1; break;
        case ARM_V2_PHASE:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_phase_boltz = 1; break;
        case ARM_V2_DYNGAM:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_dyn_gamma = 1; break;
        case ARM_V2_CONV16:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 16; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; break;
        case ARM_V2_ODECAY:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_ortho_decay = 1; break;
        case ARM_V2_DIRAC:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_dirac_hc = 1; break;
        case ARM_V2_W512:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; break;
        case ARM_V2_GSINK:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_gsink = 1; break;
        case ARM_V2_BORN:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_untied_head = 1; c.use_born_head = 1; break;
        case ARM_V2_FCONV:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_ffn_conv = 1; break;
        case ARM_V2_UNET:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_unet_skip = 1; break;
        case ARM_V2_MTP:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_mtp = 1; break;
        case ARM_V2_NGRAM_S:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_ngram = 4096; break;
        case ARM_V2_NGRAM_M:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_ngram = 65536; break;
        case ARM_V2_NG_L1:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_ngram = 65536; c.use_ngram_l1 = 1; break;
        case ARM_V2_CORE_ALL:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 268 : 188; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 16; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_gsink = 1; c.use_bilin_wave = 1; c.use_dyn_gamma = 1; c.use_depth_res = 1; c.use_ortho_decay = 1; c.use_dirac_hc = 1; break;
        case ARM_V2_FULL_ALL:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 268 : 188; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 16; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_gsink = 1; c.use_bilin_wave = 1; c.use_dyn_gamma = 1; c.use_depth_res = 1; c.use_ortho_decay = 1; c.use_dirac_hc = 1; c.use_ngram = 65536; c.use_ngram_l1 = 1; break;
        case ARM_V2_CORE_10M:
            c.is_cx = 1; c.dim = 256; c.n_heads = 8; c.ffn_dim = 440; c.n_layers = 8; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 16; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_gsink = 1; c.use_bilin_wave = 1; c.use_dyn_gamma = 1; c.use_depth_res = 1; c.use_ortho_decay = 1; c.use_dirac_hc = 1; break;
        case ARM_V2_FULL_10M:
            c.is_cx = 1; c.dim = 256; c.n_heads = 8; c.ffn_dim = 440; c.n_layers = 8; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 16; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_gsink = 1; c.use_bilin_wave = 1; c.use_dyn_gamma = 1; c.use_depth_res = 1; c.use_ortho_decay = 1; c.use_dirac_hc = 1; c.use_ngram = 131072; c.use_ngram_l1 = 1; break;
        /* Stage 9B V3 Pure-Spinor Champions & Breakthrough Ablations (ONLY verified winners, zero dead weight!) */
        case ARM_V3_CORE_CHAMP:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_fconv_kerr = 0; c.use_ffn_conv = 1; c.use_dirac_hc = 1; c.use_unet_skip = 1; c.use_born_head = 1; break;
        case ARM_V3_FULL_CHAMP:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_dirac_hc = 1; c.use_unet_skip = 1; c.use_born_head = 1; c.use_ngram = 65536; break;
        case ARM_V3_TBORN:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_born_head = 1; break;
        case ARM_V3_HPHASE:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_phase_boltz = 2; break;
        case ARM_V3_LOC_QK:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 250 : 176; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_loc_qk = 1; break;
        case ARM_V3_KEMA:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 2; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; break;
        case ARM_V3_BILIN_ONLY:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_bilin_wave = 1; break;
        case ARM_V3_DEPTH_ONLY:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_depth_res = 1; break;
        case ARM_V3_FCONV_KERR:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_ffn_conv = 1; c.use_fconv_kerr = 1; break;
        case ARM_V3_W1024:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 1024; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_dirac_hc = 1; c.use_unet_skip = 1; c.use_born_head = 1; break;
        case ARM_V3_NG_BIG:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_dirac_hc = 1; c.use_unet_skip = 1; c.use_born_head = 1; c.use_ngram = 262144; break;
        case ARM_V3_CORE_10M:
            c.is_cx = 1; c.dim = 256; c.n_heads = 8; c.ffn_dim = 448; c.n_layers = 8; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_fconv_kerr = 1; c.use_dirac_hc = 1; c.use_unet_skip = 1; c.use_born_head = 1; break;
        case ARM_V3_FULL_10M:
            c.is_cx = 1; c.dim = 256; c.n_heads = 8; c.ffn_dim = 448; c.n_layers = 8; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_fconv_kerr = 1; c.use_dirac_hc = 1; c.use_unet_skip = 1; c.use_born_head = 1; c.use_ngram = 262144; break;
        /* Stage 9B+ / V4 Forensics & Breakthroughs */
        case ARM_V4_DYNGAM_S:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_dyn_gamma = 1; break;
        case ARM_V4_FULL_NOUNET:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_dirac_hc = 1; c.use_born_head = 1; c.use_ngram = 65536; break;
        case ARM_V4_FULL_NOBORN:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_dirac_hc = 1; c.use_unet_skip = 1; c.use_ngram = 65536; break;
        case ARM_V4_FULL_DYNGAM:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_dyn_gamma = 1; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_dirac_hc = 1; c.use_ngram = 65536; c.use_ngram_l1 = 1; break;
        case ARM_V4_FCONV8:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_ffn_conv = 8; break;
        case ARM_V4_KSHIFT:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_kshift = 1; break;
        case ARM_V4_NG4_65K:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_ngram = 65536; c.use_ngram_v4 = 1; c.ng_dim = 32; break;
        case ARM_V4_NG4_D64:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_ngram = 65536; c.use_ngram_v4 = 1; c.ng_dim = 64; break;
        case ARM_V4_NG4_262K:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 8; c.use_fconv_kerr = 1; c.use_kshift = 1; c.use_dirac_hc = 1; c.use_ngram = 262144; c.use_ngram_v4 = 1; c.ng_dim = 64; break;
        case ARM_V4_NG_OUT:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_ngram = 65536; c.use_ngram_v4 = 1; c.ng_dim = 32; c.use_ng_out = 1; break;
        case ARM_V4_CORE_10M:
            c.is_cx = 1; c.dim = 256; c.n_heads = 8; c.ffn_dim = 448; c.n_layers = 8; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 8; c.use_fconv_kerr = 1; c.use_kshift = 1; c.use_dirac_hc = 1; break;
        case ARM_V4_FULL_10M:
            c.is_cx = 1; c.dim = 256; c.n_heads = 8; c.ffn_dim = 448; c.n_layers = 8; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 8; c.use_fconv_kerr = 1; c.use_kshift = 1; c.use_dirac_hc = 1; c.use_ngram = 262144; c.use_ngram_v4 = 1; c.ng_dim = 64; break;
        /* Stage 9B++ / V5: Exact U(32) Lie-Group Exponential Depth Flow + k=2 Looped Trunks + Grand-Canonical */
        case ARM_V5_LIE_STEP:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_lie_step = 1; c.use_untied_head = 1; break;
        case ARM_V5_LOOP2_EULER:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.n_loops = 2; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; break;
        case ARM_V5_LOOP2_LIE:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.n_loops = 2; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_lie_step = 1; c.use_untied_head = 1; break;
        case ARM_V5_LOOP2_WIDE:
            c.is_cx = 1; c.dim = big ? 192 : 128; c.n_heads = big ? 6 : 4; c.ffn_dim = big ? 384 : 256; c.n_layers = 2; c.n_loops = 2; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.use_lie_step = 1; c.use_untied_head = 1; break;
        case ARM_V5_GRAND_65K:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_dyn_gamma = 1; c.use_gsink = 1; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_fconv_kerr = 1; c.use_kshift = 1; c.use_dirac_hc = 1; c.use_ngram = 65536; c.use_ngram_v4 = 1; c.ng_dim = 32; c.use_ngram_l1 = 1; c.use_ng_out = 1; break;
        case ARM_V5_GRAND_262K:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_dyn_gamma = 1; c.use_gsink = 1; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_fconv_kerr = 1; c.use_kshift = 1; c.use_dirac_hc = 1; c.use_ngram = 262144; c.use_ngram_v4 = 1; c.ng_dim = 64; c.use_ngram_l1 = 1; c.use_ng_out = 1; break;
        case ARM_V5_CHAMP_LOOP2:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.n_loops = 2; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_dyn_gamma = 1; c.use_gsink = 1; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_fconv_kerr = 1; c.use_kshift = 1; c.use_lie_step = 1; c.use_untied_head = 1; c.use_ngram = 262144; c.use_ngram_v4 = 1; c.ng_dim = 64; c.use_ng_out = 1; break;
        case ARM_V5_W1024_CHAMP:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 1024; c.use_dyn_gamma = 1; c.use_gsink = 1; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_fconv_kerr = 1; c.use_kshift = 1; c.use_dirac_hc = 1; c.use_ngram = 262144; c.use_ngram_v4 = 1; c.ng_dim = 64; c.use_ngram_l1 = 1; c.use_ng_out = 1; break;
        case ARM_V5_CORE_10M:
            c.is_cx = 1; c.dim = 256; c.n_heads = 8; c.ffn_dim = 448; c.n_layers = 8; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_dyn_gamma = 1; c.use_gsink = 1; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_fconv_kerr = 1; c.use_kshift = 1; c.use_dirac_hc = 1; break;
        case ARM_V6_NOHOLO_5M:
        case ARM_V6_NOHOLO_ROT1_5M:
        case ARM_V6_RIDGE_5M:
            c = make_cfg(ARM_V5_W1024_CHAMP, K_train, 1);
            c.kind = kind;
            c.dim = 256; c.n_heads = 8; c.ffn_dim = 448;
            c.use_holo = 0;
            c.use_ridge = (kind == ARM_V6_RIDGE_5M);
            if (kind == ARM_V6_NOHOLO_ROT1_5M) c.ortho_rot = 1;
            break;
        case ARM_V6_PRIOR_5M:
        case ARM_V6_PRIOR_ROT1_5M:
            c = make_cfg(ARM_V6_RIDGE_5M, K_train, 1);
            c.kind = kind;
            c.use_ridge = 2;
            if (kind == ARM_V6_PRIOR_ROT1_5M) c.ortho_rot = 1;
            break;
        case ARM_V7_MID_EMB_5M:
        case ARM_V7_MID_STATE_5M:
            c = make_cfg(ARM_V6_PRIOR_ROT1_5M, K_train, 1);
            c.kind = kind;
            c.use_mid_ridge = (kind == ARM_V7_MID_EMB_5M) ? 1 : 2;
            break;
        case ARM_V7_6L_BASE_8M:
        case ARM_V7_6L_EMB_8M:
        case ARM_V7_6L_STATE_8M:
            c = make_cfg(ARM_V6_PRIOR_ROT1_5M, K_train, 1);
            c.kind = kind;
            c.n_layers = 6; c.default_K = 6;
            c.use_mid_ridge = (kind == ARM_V7_6L_EMB_8M) ? 1 : (kind == ARM_V7_6L_STATE_8M ? 2 : 0);
            break;
        case ARM_V8_12L_D256_NG65K:
        case ARM_V8_12L_D256_NG0:
        case ARM_V8_12L_D256_F896_NG65K:
        case ARM_V8_16L_D256_NG65K:
            c = make_cfg(ARM_V6_PRIOR_ROT1_5M, K_train, 1);
            c.kind = kind;
            c.dim = 256; c.n_heads = 8;
            c.ffn_dim = (kind == ARM_V8_12L_D256_F896_NG65K) ? 896 : 448;
            c.n_layers = (kind == ARM_V8_16L_D256_NG65K) ? 16 : 12;
            c.default_K = c.n_layers;
            c.use_mid_ridge = 0;
            if (kind == ARM_V8_12L_D256_NG0) {
                c.use_ngram = 0; c.ng_dim = 0; c.use_ngram_v4 = 0; c.use_ngram_l1 = 0; c.use_ng_out = 0;
            } else {
                c.use_ngram = 65536; c.ng_dim = 32; c.use_ngram_v4 = 1; c.use_ngram_l1 = 1; c.use_ng_out = 1;
            }
            break;
        case ARM_V8_8L_D384_NG65K:
        case ARM_V8_8L_D384_NG0:
        case ARM_V8_8L_D384_F896_NG65K:
        case ARM_V8_8L_D384_NG262K:
            c = make_cfg(ARM_V6_PRIOR_ROT1_5M, K_train, 1);
            c.kind = kind;
            c.dim = 384; c.n_heads = 12;
            c.ffn_dim = (kind == ARM_V8_8L_D384_F896_NG65K) ? 896 : 672;
            c.n_layers = 8; c.default_K = 8;
            c.use_mid_ridge = 0;
            if (kind == ARM_V8_8L_D384_NG0) {
                c.use_ngram = 0; c.ng_dim = 0; c.use_ngram_v4 = 0; c.use_ngram_l1 = 0; c.use_ng_out = 0;
            } else if (kind == ARM_V8_8L_D384_NG262K) {
                c.use_ngram = 262144; c.ng_dim = 32; c.use_ngram_v4 = 1; c.use_ngram_l1 = 1; c.use_ng_out = 1;
            } else {
                c.use_ngram = 65536; c.ng_dim = 32; c.use_ngram_v4 = 1; c.use_ngram_l1 = 1; c.use_ng_out = 1;
            }
            break;
        case ARM_V8_12L_D384_NG65K:
        case ARM_V8_12L_D384_NG0:
            c = make_cfg(ARM_V6_PRIOR_ROT1_5M, K_train, 1);
            c.kind = kind;
            c.dim = 384; c.n_heads = 12; c.ffn_dim = 672;
            c.n_layers = 12; c.default_K = 12;
            c.use_mid_ridge = 0;
            if (kind == ARM_V8_12L_D384_NG65K) {
                c.use_ngram = 65536; c.ng_dim = 32; c.use_ngram_v4 = 1; c.use_ngram_l1 = 1; c.use_ng_out = 1;
            } else {
                c.use_ngram = 0; c.ng_dim = 0; c.use_ngram_v4 = 0; c.use_ngram_l1 = 0; c.use_ng_out = 0;
            }
            break;
        case ARM_V8_12L_NAIVE_GQA:
        case ARM_V8_12L_CHIRAL_GQA:
            c = make_cfg(ARM_V8_12L_D256_F896_NG65K, K_train, 1);
            c.kind = kind;
            c.ffn_dim = 980; /* Reinvests 0.5x Wk/Wv savings into F: 896 -> 980 (~27.58M iso-param parity) */
            c.gqa_mode = (kind == ARM_V8_12L_CHIRAL_GQA) ? 2 : 1;
            break;
        case ARM_V8_12L_SPIN_BILIN:
        case ARM_V8_12L_CHIRAL_SPIN_BILIN:
            c = make_cfg(ARM_V8_12L_D256_F896_NG65K, K_train, 1);
            c.kind = kind;
            c.use_spin_bilin = 1;
            c.use_dirac_hc = 0;
            c.use_split_glu = 0;
            c.use_ffn_conv = 0;
            c.use_fconv_kerr = 0;
            if (kind == ARM_V8_12L_CHIRAL_SPIN_BILIN) {
                c.gqa_mode = 2;
                c.ffn_dim = 892; /* Iso-param ~27.52M combining 0.5x Chiral GQA + Pure Bilinear FFN + W_lin */
            } else {
                c.ffn_dim = 810; /* Iso-param ~27.48M with Pure Bilinear FFN + W_lin */
            }
            break;
        case ARM_V8_HUGINN_1_3R4_1:
            c = make_cfg(ARM_V8_12L_SPIN_BILIN, K_train, big);
            c.kind = kind;
            c.huginn_mode = 1;
            c.n_layers = 5; /* L0 Prelude + L1..L3 tied Core + L4 Coda */
            c.default_K = (g_huginn_r_eval > 0) ? g_huginn_r_eval : 4;
            c.use_depth_res = 0;
            c.use_v0_skip = 0;
            if (big) {
                c.dim = 384; c.n_heads = 12; c.ffn_dim = 1056; /* ~27.5M iso-param option */
            }
            break;
        case ARM_V5_FULL_10M:
            c.is_cx = 1; c.dim = 256; c.n_heads = 8; c.ffn_dim = 448; c.n_layers = 8; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_dyn_gamma = 1; c.use_gsink = 1; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_fconv_kerr = 1; c.use_kshift = 1; c.use_dirac_hc = 1; c.use_ngram = 262144; c.use_ngram_v4 = 1; c.ng_dim = 64; c.use_ngram_l1 = 1; c.use_ng_out = 1; break;
        case ARM_V5_LOOP2_10M:
            c.is_cx = 1; c.dim = 384; c.n_heads = 12; c.ffn_dim = 544; c.n_layers = 4; c.n_loops = 2; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_dyn_gamma = 1; c.use_gsink = 1; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_fconv_kerr = 1; c.use_kshift = 1; c.use_lie_step = 1; c.use_untied_head = 1; c.use_ngram = 262144; c.use_ngram_v4 = 1; c.ng_dim = 64; c.use_ng_out = 1; break;
        case ARM_V5_GRAND_LOOP2:
            c.is_cx = 1; c.dim = big ? 128 : 96; c.n_heads = big ? 4 : 3; c.ffn_dim = big ? 272 : 192; c.n_layers = 4; c.n_loops = 2; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_dyn_gamma = 1; c.use_gsink = 1; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_fconv_kerr = 1; c.use_kshift = 1; c.use_dirac_hc = 1; c.use_ngram = 262144; c.use_ngram_v4 = 1; c.ng_dim = 64; c.use_ngram_l1 = 1; c.use_ng_out = 1; break;
        case ARM_V5_WIDE_DIRAC_LOOP2:
            c.is_cx = 1; c.dim = big ? 192 : 128; c.n_heads = big ? 6 : 4; c.ffn_dim = big ? 384 : 256; c.n_layers = 2; c.n_loops = 2; c.default_K = 4; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_dyn_gamma = 1; c.use_gsink = 1; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_fconv_kerr = 1; c.use_kshift = 1; c.use_dirac_hc = 1; c.use_ngram = 262144; c.use_ngram_v4 = 1; c.ng_dim = 64; c.use_ngram_l1 = 1; c.use_ng_out = 1; break;
        case ARM_V5_DIRAC_LOOP2_10M:
            c.is_cx = 1; c.dim = 384; c.n_heads = 12; c.ffn_dim = 544; c.n_layers = 4; c.n_loops = 2; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 512; c.use_dyn_gamma = 1; c.use_gsink = 1; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_fconv_kerr = 1; c.use_kshift = 1; c.use_dirac_hc = 1; c.use_ngram = 262144; c.use_ngram_v4 = 1; c.ng_dim = 64; c.use_ngram_l1 = 1; c.use_ng_out = 1; break;
        case ARM_V5_FLAGSHIP_10M:
            c.is_cx = 1; c.dim = 384; c.n_heads = 12; c.ffn_dim = 544; c.n_layers = 4; c.n_loops = 2; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 1024; c.use_dyn_gamma = 1; c.use_gsink = 1; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_fconv_kerr = 1; c.use_kshift = 1; c.use_dirac_hc = 1; c.use_ngram = 262144; c.use_ngram_v4 = 1; c.ng_dim = 64; c.use_ngram_l1 = 1; c.use_ng_out = 1; break;
        case ARM_V5_WIDE8_10M:
            c.is_cx = 1; c.dim = 256; c.n_heads = 8; c.ffn_dim = 448; c.n_layers = 8; c.default_K = 8; c.mixer_mode = 14; c.use_conv4 = 8; c.ortho_rot = 2; c.use_ema = 1; c.use_geo = 1; c.use_holo = 2; c.phase_gate = 1; c.use_split_glu = 1; c.use_v0_skip = 1; c.use_sharp = 1; c.use_loc_boltz = 1; c.loc_w = 1024; c.use_dyn_gamma = 1; c.use_gsink = 1; c.use_bilin_wave = 1; c.use_depth_res = 1; c.use_ffn_conv = 1; c.use_fconv_kerr = 1; c.use_kshift = 1; c.use_dirac_hc = 1; c.use_ngram = 262144; c.use_ngram_v4 = 1; c.ng_dim = 64; c.use_ngram_l1 = 1; c.use_ng_out = 1; break;
        default: exit(1);
    }
    if (g_loc_w_override > 0) c.loc_w = g_loc_w_override;
    return c;
}

typedef struct {
    size_t norm1, norm2;
    size_t conv_r, conv_i;
    size_t bilin_ar, bilin_ai, bilin_br, bilin_bi;
    size_t wqr, wqi, wkr, wki, wvr, wvi, wor, woi, wgr, wgi;
    size_t q_norm, k_norm, head_norm;
    size_t raw_gamma, omega, eta;
    size_t ctrl_w, ctrl_wi, ctrl_b;
    size_t ema_zr, ema_zi, ema_alpha, ema_beta, ema_bw, ema_gain;
    size_t bessel_c, bessel_r, bessel_cgain, geo_pole, geo_gamma, s_pole, holo_gain;
    size_t vlam, q_sharp, k_sharp;
    size_t loc_omega, loc_beta, loc_gamma, loc_gain, loc_sink;
    size_t povm_kx, povm_ky;
    size_t loc_dg_wr, loc_dg_wi, loc_dg_b;
    size_t loc_uqr, loc_uqi, loc_ukr, loc_uki;
    size_t dirac_m, dirac_f;
    size_t fconv_r, fconv_i, fkerr_ar, fkerr_ai, fkerr_br, fkerr_bi;
    size_t kshift_r, kshift_i;
    size_t w1r, w1i, w2r, w2i, w3r, w3i, gate_b;
    size_t b1r, b1i, b2r, b2i, wlin_r, wlin_i, spin_m, spin_f;
} LayerOff;

typedef struct {
    ModelCfg cfg;
    size_t n_params;
    size_t emb_r, emb_i;
    size_t lm_r, lm_i, lm_b, lm_born;
    size_t ng_tab_r, ng_tab_i, wngr, wngi, ng_bias, ng_wr, ng_wi;
    size_t wng1r, wng1i, ng1_bias;
    size_t wngor, wngoi, ngo_bias;
    size_t ridge_log_lam, ridge_alpha, ridge_A0r, ridge_A0i;
    size_t mid_ridge_log_lam, mid_ridge_alpha, mid_ridge_A0r, mid_ridge_A0i;
    size_t depth_ar, depth_ai;
    size_t unet_ar, unet_ai;
    size_t mtp1_r, mtp1_i, mtp2_r, mtp2_i;
    size_t norm_f;
    size_t step_h, inj_alpha;
    size_t lie_hm, lie_hf;
    size_t huginn_alpha, q_cyc_r, q_cyc_i;
    LayerOff L[MAX_LAYERS];

    CUdeviceptr p, g, m, v; /* contiguous flat parameter, grad, Adam m, Adam v */
    CUdeviceptr muon_mask;  /* uint8_t[n_params]: 1 for 2D matrix weights handled by Muon */
    CUdeviceptr sl2c_Rr[MAX_LAYERS], sl2c_Ri[MAX_LAYERS];
    CUdeviceptr sl2c_dRr[MAX_LAYERS], sl2c_dRi[MAX_LAYERS];
    CUdeviceptr bessel_K[MAX_LAYERS], bessel_dK[MAX_LAYERS];
} Model;

static size_t arena_add(size_t *cur, size_t n) {
    size_t off = *cur;
    *cur += n;
    return off;
}

static CUdeviceptr ptr_off(CUdeviceptr base, size_t off) {
    return base + off * sizeof(float);
}

static void model_init(Model *M, ModelCfg cfg, uint64_t seed) {
    memset(M, 0, sizeof(*M));
    M->cfg = cfg;
    int D = cfg.dim, H = cfg.n_heads, F = cfg.ffn_dim;
    int is_r32 = (cfg.mixer_mode == 9 || cfg.mixer_mode == 14);
    int hd = is_r32 ? DH32 : DH;
    int conv_k = (cfg.use_conv4 == 16) ? 16 : ((cfg.use_conv4 == 8) ? 8 : (cfg.use_conv4 ? 4 : 0));
    size_t cur = 0;

    M->emb_r = arena_add(&cur, (size_t)VOCAB * D);
    if (cfg.is_cx) M->emb_i = arena_add(&cur, (size_t)VOCAB * D);
    if (cfg.use_untied_head) {
        M->lm_r = arena_add(&cur, (size_t)VOCAB * D);
        if (cfg.is_cx) M->lm_i = arena_add(&cur, (size_t)VOCAB * D);
    }
    if (cfg.use_untied_head || cfg.use_born_head) {
        M->lm_b = arena_add(&cur, (size_t)VOCAB);
    }
    if (cfg.use_born_head && cfg.is_cx) {
        M->lm_born = arena_add(&cur, (size_t)VOCAB);
    }
    if (cfg.use_ngram > 0 && cfg.is_cx) {
        int ngd = cfg.ng_dim ? cfg.ng_dim : NG_DIM;
        M->ng_tab_r = arena_add(&cur, (size_t)cfg.use_ngram * ngd);
        M->ng_tab_i = arena_add(&cur, (size_t)cfg.use_ngram * ngd);
        M->wngr     = arena_add(&cur, (size_t)D * ngd);
        M->wngi     = arena_add(&cur, (size_t)D * ngd);
        M->ng_bias  = arena_add(&cur, 1);
        if (cfg.use_ngram_v4) {
            M->ng_wr = arena_add(&cur, 7);
            M->ng_wi = arena_add(&cur, 7);
        }
        if (cfg.use_ngram_l1) {
            M->wng1r    = arena_add(&cur, (size_t)D * ngd);
            M->wng1i    = arena_add(&cur, (size_t)D * ngd);
            M->ng1_bias = arena_add(&cur, 1);
        }
        if (cfg.use_ng_out) {
            M->wngor    = arena_add(&cur, (size_t)D * ngd);
            M->wngoi    = arena_add(&cur, (size_t)D * ngd);
            M->ngo_bias = arena_add(&cur, 1);
        }
    }
    if (cfg.use_depth_res && cfg.is_cx) {
        M->depth_ar = arena_add(&cur, (size_t)(cfg.default_K + 1));
        M->depth_ai = arena_add(&cur, (size_t)(cfg.default_K + 1));
    }
    if (cfg.use_unet_skip && cfg.is_cx) {
        M->unet_ar = arena_add(&cur, (size_t)cfg.default_K);
        M->unet_ai = arena_add(&cur, (size_t)cfg.default_K);
    }
    if (cfg.use_mtp && cfg.is_cx) {
        M->mtp1_r = arena_add(&cur, (size_t)D * D);
        M->mtp1_i = arena_add(&cur, (size_t)D * D);
        M->mtp2_r = arena_add(&cur, (size_t)D * D);
        M->mtp2_i = arena_add(&cur, (size_t)D * D);
    }
    M->norm_f = arena_add(&cur, (size_t)D);
    if (cfg.looped) {
        M->step_h = arena_add(&cur, 1);
        M->inj_alpha = arena_add(&cur, 1);
    }
    if (cfg.use_lie_step && cfg.is_cx) {
        M->lie_hm = arena_add(&cur, (size_t)cfg.default_K * H);
        M->lie_hf = arena_add(&cur, (size_t)cfg.default_K * H);
    }

    int H_kv = (cfg.gqa_mode > 0) ? (H / 2) : H;
    int D_kv = (cfg.gqa_mode > 0) ? (D / 2) : D;
    for (int l = 0; l < cfg.n_layers; l++) {
        LayerOff *o = &M->L[l];
        if (!cfg.use_spin_bilin) {
            o->norm1 = arena_add(&cur, (size_t)D);
            o->norm2 = arena_add(&cur, (size_t)D);
        }
        if (conv_k > 0) {
            o->conv_r = arena_add(&cur, (size_t)D * conv_k);
            o->conv_i = arena_add(&cur, (size_t)D * conv_k);
            if (cfg.use_bilin_wave && cfg.is_cx) {
                o->bilin_ar = arena_add(&cur, (size_t)D);
                o->bilin_ai = arena_add(&cur, (size_t)D);
                o->bilin_br = arena_add(&cur, (size_t)D);
                o->bilin_bi = arena_add(&cur, (size_t)D);
            }
        }
        o->wqr = arena_add(&cur, (size_t)D * D);
        o->wkr = arena_add(&cur, (size_t)D_kv * D);
        o->wvr = arena_add(&cur, (size_t)D_kv * D);
        o->wor = arena_add(&cur, (size_t)D * D);
        if (cfg.is_cx) {
            o->wqi = arena_add(&cur, (size_t)D * D);
            o->wki = arena_add(&cur, (size_t)D_kv * D);
            o->wvi = arena_add(&cur, (size_t)D_kv * D);
            o->woi = arena_add(&cur, (size_t)D * D);
            if (cfg.use_out_gate) {
                o->wgr = arena_add(&cur, (size_t)D * D);
                o->wgi = arena_add(&cur, (size_t)D * D);
            }
        }
        if (cfg.mixer_mode == 0) {
            o->q_norm = arena_add(&cur, ROPE_DH);
            o->k_norm = arena_add(&cur, ROPE_DH);
        } else {
            o->head_norm = arena_add(&cur, (size_t)D);
        }
        if (cfg.mixer_mode == 2 || cfg.mixer_mode == 4) {
            o->raw_gamma = arena_add(&cur, (size_t)D);
        }
        if (cfg.mixer_mode == 3 || cfg.mixer_mode == 4) {
            o->omega = arena_add(&cur, (size_t)D);
        }
        if (cfg.mixer_mode == 5 || cfg.mixer_mode == 7 || cfg.mixer_mode == 8 || cfg.mixer_mode == 9
            || (cfg.mixer_mode >= 10 && cfg.ortho_rot > 0)) {
            int P = (cfg.mixer_mode == 9 || cfg.mixer_mode == 14) ? (DH32 / 2) : (DH / 2);
            int HP = H * P;
            o->raw_gamma = arena_add(&cur, (size_t)HP);
            o->omega     = arena_add(&cur, (size_t)HP * 3);
            o->eta       = arena_add(&cur, (size_t)HP * 3);
        }
        if (cfg.mixer_mode == 6 || cfg.mixer_mode == 7) {
            o->ctrl_w = arena_add(&cur, (size_t)(3 * H) * D);
            o->ctrl_b = arena_add(&cur, (size_t)(3 * H));
        } else if (cfg.mixer_mode == 8) {
            o->ctrl_w = arena_add(&cur, (size_t)(7 * H) * D);
            o->ctrl_b = arena_add(&cur, (size_t)(7 * H));
        } else if (cfg.mixer_mode >= 10) {
            int nctrl = (cfg.use_house || cfg.use_ortho_decay) ? (2 * H) : H;
            o->ctrl_w = arena_add(&cur, (size_t)nctrl * D);
            if (cfg.phase_gate) o->ctrl_wi = arena_add(&cur, (size_t)nctrl * D);
            o->ctrl_b = arena_add(&cur, (size_t)nctrl);
        }
        if (cfg.use_ema || cfg.use_holo) {
            o->ema_zr    = arena_add(&cur, (size_t)H * EMA_M * hd);
            o->ema_zi    = arena_add(&cur, (size_t)H * EMA_M * hd);
        }
        if (cfg.use_ema) {
            o->ema_alpha = arena_add(&cur, (size_t)H * EMA_M);
            o->ema_beta  = arena_add(&cur, (size_t)H);
            if (cfg.use_ema == 2) o->ema_bw = arena_add(&cur, (size_t)H);
            o->ema_gain  = arena_add(&cur, (size_t)H);
        }
        if (cfg.use_geo) {
            o->geo_pole  = arena_add(&cur, (size_t)H * (2 * hd));
            o->geo_gamma = arena_add(&cur, (size_t)H);
        }
        if (cfg.use_holo) {
            o->bessel_c  = arena_add(&cur, (size_t)H * EMA_M * EMA_M);
            o->bessel_r  = arena_add(&cur, (size_t)H * EMA_M * EMA_M);
            if (cfg.use_holo == 2) o->bessel_cgain = arena_add(&cur, (size_t)H);
            o->s_pole    = arena_add(&cur, (size_t)H * (2 * hd));
            o->holo_gain = arena_add(&cur, (size_t)H);
        }
        if (cfg.use_v0_skip && l >= 1) {
            o->vlam = arena_add(&cur, 1);
        }
        if (cfg.use_sharp) {
            o->q_sharp = arena_add(&cur, (size_t)H);
            o->k_sharp = arena_add(&cur, (size_t)H_kv);
        }
        if (cfg.use_loc_boltz) {
            o->loc_omega = arena_add(&cur, (size_t)H_kv * DH32);
            o->loc_beta  = arena_add(&cur, (size_t)H);
            o->loc_gamma = arena_add(&cur, (size_t)H_kv);
            o->loc_gain  = arena_add(&cur, (size_t)H);
            if (cfg.use_gsink) o->loc_sink = arena_add(&cur, (size_t)H);
            if (cfg.gqa_mode > 0) {
                o->povm_kx = arena_add(&cur, (size_t)H_kv);
                o->povm_ky = arena_add(&cur, (size_t)H_kv);
            }
            if (cfg.use_dyn_gamma) {
                o->loc_dg_wr = arena_add(&cur, (size_t)H_kv * D);
                o->loc_dg_wi = arena_add(&cur, (size_t)H_kv * D);
                o->loc_dg_b  = arena_add(&cur, (size_t)H_kv);
            }
            if (cfg.use_loc_qk) {
                size_t hh = (size_t)H * DH32 * DH32;
                o->loc_uqr = arena_add(&cur, hh); o->loc_uqi = arena_add(&cur, hh);
                o->loc_ukr = arena_add(&cur, hh); o->loc_uki = arena_add(&cur, hh);
            }
        }
        if (cfg.use_dirac_hc && cfg.is_cx) {
            o->dirac_m = arena_add(&cur, 12);
            o->dirac_f = arena_add(&cur, 12);
        }
        if (cfg.use_ffn_conv && cfg.is_cx) {
            int ftaps = (cfg.use_ffn_conv == 8) ? 8 : 4;
            o->fconv_r = arena_add(&cur, (size_t)D * ftaps);
            o->fconv_i = arena_add(&cur, (size_t)D * ftaps);
            if (cfg.use_fconv_kerr) {
                o->fkerr_ar = arena_add(&cur, (size_t)D); o->fkerr_ai = arena_add(&cur, (size_t)D);
                o->fkerr_br = arena_add(&cur, (size_t)D); o->fkerr_bi = arena_add(&cur, (size_t)D);
            }
        }
        if (cfg.use_kshift && cfg.is_cx) {
            o->kshift_r = arena_add(&cur, (size_t)3 * D_kv);
            o->kshift_i = arena_add(&cur, (size_t)3 * D_kv);
        }
        o->w1r = arena_add(&cur, (size_t)F * D);
        o->w2r = arena_add(&cur, (size_t)F * D);
        o->w3r = arena_add(&cur, (size_t)D * F);
        if (cfg.is_cx) {
            o->w1i = arena_add(&cur, (size_t)F * D);
            o->w2i = arena_add(&cur, (size_t)F * D);
            o->w3i = arena_add(&cur, (size_t)D * F);
            if (cfg.use_spin_bilin) {
                o->b1r    = arena_add(&cur, (size_t)F);
                o->b1i    = arena_add(&cur, (size_t)F);
                o->b2r    = arena_add(&cur, (size_t)F);
                o->b2i    = arena_add(&cur, (size_t)F);
                o->wlin_r = arena_add(&cur, (size_t)D * D);
                o->wlin_i = arena_add(&cur, (size_t)D * D);
                o->spin_m = arena_add(&cur, 2);
                o->spin_f = arena_add(&cur, 2);
            } else {
                o->gate_b = arena_add(&cur, (size_t)F);
            }
        }
    }
    /* Append only. The two V6 arms have identical offsets for all shared weights. */
    if (cfg.use_ridge) {
        M->ridge_log_lam = arena_add(&cur, H);
        M->ridge_alpha   = arena_add(&cur, H);
        if (cfg.use_ridge == 2) {
            M->ridge_A0r = arena_add(&cur, (size_t)H * DH32 * DH32);
            M->ridge_A0i = arena_add(&cur, (size_t)H * DH32 * DH32);
        }
    }
    if (cfg.use_mid_ridge) {
        M->mid_ridge_log_lam = arena_add(&cur, H);
        M->mid_ridge_alpha   = arena_add(&cur, H);
        M->mid_ridge_A0r     = arena_add(&cur, (size_t)H * DH32 * DH32);
        M->mid_ridge_A0i     = arena_add(&cur, (size_t)H * DH32 * DH32);
    }
    if (cfg.huginn_mode && cfg.is_cx) {
        M->huginn_alpha = arena_add(&cur, 1);
        size_t qsz = (size_t)H * DH32 * DH32;
        M->q_cyc_r = arena_add(&cur, qsz);
        M->q_cyc_i = arena_add(&cur, qsz);
    }
    M->n_params = cur;

    float *hp = (float *)calloc(cur, sizeof(float));
    if (cfg.use_ridge) for (int h = 0; h < H; ++h) {
        hp[M->ridge_log_lam + h] = 2.0f;
        hp[M->ridge_alpha + h] = 0.15f;
    }
    if (cfg.use_mid_ridge) for (int h = 0; h < H; ++h) {
        hp[M->mid_ridge_log_lam + h] = 2.0f;
        hp[M->mid_ridge_alpha + h] = 0.15f;
    }
    Rng rng = {seed * 1315423911ULL + 0x517cc1b727220a95ULL};

    float emb_std = cfg.is_cx ? (cfg.use_lie_step ? (1.0f / sqrtf(2.0f)) : (1.0f / sqrtf(2.0f * D))) : 0.02f;
    for (size_t i = 0; i < (size_t)VOCAB * D; i++) {
        hp[M->emb_r + i] = rng_normal(&rng) * emb_std;
        if (cfg.is_cx) hp[M->emb_i + i] = rng_normal(&rng) * emb_std;
    }
    if (cfg.use_untied_head) {
        float lm_std = cfg.is_cx ? (1.0f / sqrtf(2.0f * D)) : 0.02f;
        for (size_t i = 0; i < (size_t)VOCAB * D; i++) {
            hp[M->lm_r + i] = rng_normal(&rng) * lm_std;
            if (cfg.is_cx) hp[M->lm_i + i] = rng_normal(&rng) * lm_std;
        }
    }
    if (cfg.use_born_head && cfg.is_cx) {
        for (int v = 0; v < VOCAB; v++) hp[M->lm_born + v] = 0.05f;
    }
    if (cfg.use_ngram > 0 && cfg.is_cx) {
        int ngd = cfg.ng_dim ? cfg.ng_dim : NG_DIM;
        float ng_tab_std = cfg.use_lie_step ? 0.2f : 0.02f;
        for (size_t i = 0; i < (size_t)cfg.use_ngram * ngd; i++) {
            hp[M->ng_tab_r + i] = rng_normal(&rng) * ng_tab_std;
            hp[M->ng_tab_i + i] = rng_normal(&rng) * ng_tab_std;
        }
        float ng_wstd = 1.0f / sqrtf(2.0f * (float)ngd);
        for (size_t i = 0; i < (size_t)D * ngd; i++) {
            hp[M->wngr + i] = rng_normal(&rng) * ng_wstd;
            hp[M->wngi + i] = rng_normal(&rng) * ng_wstd;
            if (cfg.use_ngram_l1) {
                hp[M->wng1r + i] = rng_normal(&rng) * ng_wstd;
                hp[M->wng1i + i] = rng_normal(&rng) * ng_wstd;
            }
            if (cfg.use_ng_out) {
                hp[M->wngor + i] = rng_normal(&rng) * ng_wstd * 0.5f;
                hp[M->wngoi + i] = rng_normal(&rng) * ng_wstd * 0.5f;
            }
        }
        if (cfg.use_ngram_v4) {
            for (int o = 0; o < 7; o++) {
                hp[M->ng_wr + o] = 0.26726124f;
                hp[M->ng_wi + o] = 0.0f;
            }
        }
        hp[M->ng_bias] = -1.0f;
        if (cfg.use_ngram_l1) hp[M->ng1_bias] = -1.0f;
        if (cfg.use_ng_out) hp[M->ngo_bias] = -1.5f;
    }
    if (cfg.use_depth_res && cfg.is_cx) {
        hp[M->depth_ar + cfg.default_K] = 1.0f;
    }
    if (cfg.use_unet_skip && cfg.is_cx) {
        for (int k = cfg.default_K / 2; k < cfg.default_K; k++) hp[M->unet_ar + k] = 0.05f;
    }
    if (cfg.use_mtp && cfg.is_cx) {
        float mstd = 0.5f / sqrtf(2.0f * (float)D);
        for (size_t i = 0; i < (size_t)D * D; i++) {
            hp[M->mtp1_r + i] = rng_normal(&rng) * mstd;
            hp[M->mtp1_i + i] = rng_normal(&rng) * mstd;
            hp[M->mtp2_r + i] = rng_normal(&rng) * mstd;
            hp[M->mtp2_i + i] = rng_normal(&rng) * mstd;
        }
        for (int d = 0; d < D; d++) {
            hp[M->mtp1_r + (size_t)d * D + d] += 0.5f;
            hp[M->mtp2_r + (size_t)d * D + d] += 0.5f;
        }
    }
    for (int i = 0; i < D; i++) hp[M->norm_f + i] = 1.0f;
    if (cfg.looped) {
        hp[M->step_h] = 0.5f;
        hp[M->inj_alpha] = 0.35f; /* leaky damping: pre_ret = (1-a)*mid + h*ffn + a*z0 */
    }
    if (cfg.use_lie_step && cfg.is_cx) {
        for (size_t i = 0; i < (size_t)cfg.default_K * H; i++) {
            hp[M->lie_hm + i] = 1.0f;
            hp[M->lie_hf + i] = 1.0f;
        }
    }

    float w_std_in  = cfg.is_cx ? (1.0f / sqrtf(2.0f * D)) : (1.0f / sqrtf((float)D));
    float w_std_out = cfg.is_cx ? (0.25f / sqrtf(2.0f * D)) : 0.02f;
    float w_std_f3  = cfg.is_cx ? (0.25f / sqrtf(2.0f * F)) : 0.02f;

    for (int l = 0; l < cfg.n_layers; l++) {
        LayerOff *o = &M->L[l];
        if (!cfg.use_spin_bilin) {
            for (int i = 0; i < D; i++) { hp[o->norm1 + i] = 1.0f; hp[o->norm2 + i] = 1.0f; }
        }
        if (conv_k > 0) {
            for (int d = 0; d < D; d++) {
                hp[o->conv_r + d * conv_k + 0] = 1.0f;
                hp[o->conv_i + d * conv_k + 0] = 0.0f;
                for (int k = 1; k < conv_k; k++) {
                    hp[o->conv_r + d * conv_k + k] = 0.02f * rng_normal(&rng);
                    hp[o->conv_i + d * conv_k + k] = 0.02f * rng_normal(&rng);
                }
            }
            if (cfg.use_bilin_wave && cfg.is_cx) {
                for (int d = 0; d < D; d++) {
                    hp[o->bilin_ar + d] = 0.02f * rng_normal(&rng);
                    hp[o->bilin_ai + d] = 0.02f * rng_normal(&rng);
                    hp[o->bilin_br + d] = 0.02f * rng_normal(&rng);
                    hp[o->bilin_bi + d] = 0.02f * rng_normal(&rng);
                }
            }
        }
        for (size_t i = 0; i < (size_t)D * D; i++) {
            hp[o->wqr + i] = rng_normal(&rng) * w_std_in;
            hp[o->wor + i] = rng_normal(&rng) * w_std_out;
            if (cfg.is_cx) {
                hp[o->wqi + i] = rng_normal(&rng) * w_std_in;
                hp[o->woi + i] = rng_normal(&rng) * w_std_out;
                if (cfg.use_out_gate) {
                    hp[o->wgr + i] = rng_normal(&rng) * w_std_in;
                    hp[o->wgi + i] = rng_normal(&rng) * w_std_in;
                }
            }
        }
        for (size_t i = 0; i < (size_t)D_kv * D; i++) {
            hp[o->wkr + i] = rng_normal(&rng) * w_std_in;
            hp[o->wvr + i] = rng_normal(&rng) * w_std_in;
            if (cfg.is_cx) {
                hp[o->wki + i] = rng_normal(&rng) * w_std_in;
                hp[o->wvi + i] = rng_normal(&rng) * w_std_in;
            }
        }
        if (cfg.mixer_mode == 0) {
            for (int i = 0; i < ROPE_DH; i++) { hp[o->q_norm + i] = 1.0f; hp[o->k_norm + i] = 1.0f; }
        } else {
            for (int i = 0; i < D; i++) hp[o->head_norm + i] = 1.0f;
        }
        /* Head-wise multiscale analytical gamma/omega initialization:
           Head 0 = full-rank near-lossless memory (gamma ~ 1e-4..1e-3),
           progressing smoothly to Head H-1 = fast local decay (gamma ~ 0.45). */
        if (cfg.mixer_mode == 2 || cfg.mixer_mode == 4) {
            for (int h = 0; h < H; h++) {
                float h_base = (H > 1) ? ((float)h / (float)(H - 1)) : 0.5f;
                for (int c = 0; c < DH; c++) {
                    float c_jit = ((float)c / (float)(DH - 1) - 0.5f) * (0.6f / (float)H);
                    float frac = fminf(fmaxf(h_base + c_jit, 0.0f), 1.0f);
                    float g = 0.00015f * powf(0.45f / 0.00015f, frac);
                    hp[o->raw_gamma + h * DH + c] = logf(fmaxf(expm1f(g), 1e-6f));
                }
            }
        }
        if (cfg.mixer_mode == 3 || cfg.mixer_mode == 4) {
            for (int h = 0; h < H; h++) {
                float sc = (H > 1) ? (0.5f + 1.0f * (float)h / (float)(H - 1)) : 1.0f;
                for (int c = 0; c < DH; c++) {
                    hp[o->omega + h * DH + c] = sc * powf(10000.0f, -(float)c / (float)DH);
                }
            }
        }
        if (cfg.mixer_mode == 5 || cfg.mixer_mode == 7 || cfg.mixer_mode == 8 || cfg.mixer_mode == 9
            || (cfg.mixer_mode >= 10 && cfg.ortho_rot > 0)) {
            int P = (cfg.mixer_mode == 9 || cfg.mixer_mode == 14) ? (DH32 / 2) : (DH / 2);
            int HP = H * P;
            float g_lo = (cfg.mixer_mode == 7 || cfg.mixer_mode >= 11) ? 0.00005f : 0.0001f;
            float g_hi = (cfg.mixer_mode == 7) ? 0.15f : (cfg.mixer_mode >= 11 ? 0.25f : 0.45f);
            float om_sc = (cfg.mixer_mode == 8) ? 0.5f : 1.0f; /* polar U uses tan(theta/2) */
            for (int h = 0; h < H; h++) {
                float h_base = (H > 1) ? ((float)h / (float)(H - 1)) : 0.5f;
                float sc = (H > 1) ? (0.5f + 1.0f * h_base) : 1.0f;
                /* Slow memory heads start nearly unitary (tiny boost eta); fast heads mix harder */
                float eta_sc = (h == 0) ? 0.003f : (0.01f + 0.06f * h_base);
                for (int p = 0; p < P; p++) {
                    int idx = h * P + p;
                    float p_jit = ((float)p / (float)(P - 1) - 0.5f) * (0.5f / (float)H);
                    float frac = fminf(fmaxf(h_base + p_jit, 0.0f), 1.0f);
                    float g = g_lo * powf(g_hi / g_lo, frac);
                    hp[o->raw_gamma + idx] = logf(fmaxf(expm1f(g), 1e-6f));
                    hp[o->omega + idx * 3 + 0] = 0.05f * rng_normal(&rng);
                    hp[o->omega + idx * 3 + 1] = 0.05f * rng_normal(&rng);
                    hp[o->omega + idx * 3 + 2] = om_sc * sc * powf(10000.0f, -(float)p / (float)P);
                    hp[o->eta   + idx * 3 + 0] = eta_sc * rng_normal(&rng);
                    hp[o->eta   + idx * 3 + 1] = eta_sc * rng_normal(&rng);
                    hp[o->eta   + idx * 3 + 2] = eta_sc * rng_normal(&rng);
                }
            }
            if (cfg.mixer_mode != 8) {
                M->sl2c_Rr[l]  = gpu_alloc((size_t)HP * 4 * sizeof(float));
                M->sl2c_Ri[l]  = gpu_alloc((size_t)HP * 4 * sizeof(float));
                M->sl2c_dRr[l] = gpu_alloc((size_t)HP * 4 * sizeof(float));
                M->sl2c_dRi[l] = gpu_alloc((size_t)HP * 4 * sizeof(float));
            }
        }
        if (cfg.mixer_mode == 6 || cfg.mixer_mode == 7) {
            float g_lo = (cfg.mixer_mode == 7) ? 0.00005f : 0.0002f;
            float g_hi = (cfg.mixer_mode == 7) ? 0.15f    : 0.35f;
            float b_init = (cfg.mixer_mode == 7) ? -2.2f : -1.5f;
            for (int h = 0; h < H; h++) {
                float frac = (H > 1) ? ((float)h / (float)(H - 1)) : 0.5f;
                float g = g_lo * powf(g_hi / g_lo, frac);
                hp[o->ctrl_b + h]         = logf(fmaxf(expm1f(g), 1e-6f));
                hp[o->ctrl_b + H + h]     = (cfg.mixer_mode == 7) ? (0.02f * frac) : (0.05f + 0.75f * frac);
                hp[o->ctrl_b + 2 * H + h] = b_init;
            }
        } else if (cfg.mixer_mode == 8) {
            float cw_std = 0.02f / sqrtf((float)D);
            for (size_t i = 0; i < (size_t)(7 * H) * D; i++) hp[o->ctrl_w + i] = rng_normal(&rng) * cw_std;
        } else if (cfg.mixer_mode >= 10) {
            int nctrl = (cfg.use_house || cfg.use_ortho_decay) ? (2 * H) : H;
            float cw_std = 0.05f / sqrtf((float)(cfg.phase_gate ? 2 * D : D));
            for (size_t i = 0; i < (size_t)nctrl * D; i++) {
                hp[o->ctrl_w + i] = rng_normal(&rng) * cw_std;
                if (cfg.phase_gate) hp[o->ctrl_wi + i] = rng_normal(&rng) * cw_std;
            }
            /* Head-wise write selectivity: Head 0 selective long-term (s~0.18), Head H-1 fast active (s~0.62) */
            for (int h = 0; h < H; h++) {
                float frac = (H > 1) ? ((float)h / (float)(H - 1)) : 0.5f;
                hp[o->ctrl_b + h] = -1.5f + 2.0f * frac;
                if (cfg.use_house) hp[o->ctrl_b + H + h] = -2.5f; /* beta = 2*sig(-2.5) ~ 0.152 gentle non-Abelian start */
                else if (cfg.use_ortho_decay) hp[o->ctrl_b + H + h] = 3.5f - 1.5f * frac; /* slow heads ~0.97, fast heads ~0.88 */
            }
        }
        if (cfg.use_ema || cfg.use_holo) {
            float z_std = 1.0f / sqrtf(2.0f * (float)hd);
            for (size_t i = 0; i < (size_t)H * EMA_M * hd; i++) {
                hp[o->ema_zr + i] = rng_normal(&rng) * z_std;
                hp[o->ema_zi + i] = rng_normal(&rng) * z_std;
            }
        }
        if (cfg.use_ema) {
            for (int h = 0; h < H; h++) {
                for (int a = 0; a < EMA_M; a++) {
                    float frac = (float)a / (float)(EMA_M - 1);
                    float al = 0.003f * powf(0.70f / 0.003f, frac);
                    hp[o->ema_alpha + h * EMA_M + a] = logf(al / (1.0f - al));
                }
                hp[o->ema_beta + h] = 3.98f; /* softplus ~ 4.0 */
                if (cfg.use_ema == 2) hp[o->ema_bw + h] = 2.0f;
                hp[o->ema_gain + h] = 0.25f;
            }
        }
        if (cfg.use_geo) {
            float p_std = 1.0f / sqrtf((float)(2 * hd));
            for (size_t i = 0; i < (size_t)H * (2 * hd); i++) hp[o->geo_pole + i] = rng_normal(&rng) * p_std;
            for (int h = 0; h < H; h++) hp[o->geo_gamma + h] = 1.35f;
        }
        if (cfg.use_holo) {
            size_t nK = (size_t)H * EMA_M * EMA_M;
            for (size_t i = 0; i < nK; i++) {
                hp[o->bessel_c + i] = 0.5f + 0.5f * rng_normal(&rng);
                hp[o->bessel_r + i] = 0.5f + 0.5f * rng_normal(&rng);
            }
            float p_std = 1.0f / sqrtf((float)(2 * hd));
            for (size_t i = 0; i < (size_t)H * (2 * hd); i++) hp[o->s_pole + i] = rng_normal(&rng) * p_std;
            for (int h = 0; h < H; h++) {
                hp[o->holo_gain + h] = 0.25f;
                if (cfg.use_holo == 2) hp[o->bessel_cgain + h] = 2.0f;
            }
            M->bessel_K[l]  = gpu_alloc(nK * sizeof(float));
            M->bessel_dK[l] = gpu_alloc(nK * sizeof(float));
        }
        if (cfg.use_v0_skip && l >= 1) {
            hp[o->vlam] = -0.5f; /* 0.5 * sigmoid(-0.5) ~ 0.189 */
        }
        if (cfg.use_sharp) {
            for (int h = 0; h < H; h++) hp[o->q_sharp + h] = -1.2f; /* softplus(-1.2) ~ 0.263 */
            for (int h = 0; h < H_kv; h++) hp[o->k_sharp + h] = -1.2f;
        }
        if (cfg.use_loc_boltz) {
            if (g_omega_mode == 2) {
                /* Parzival Coprime CRT Vernier comb: distinct prime periods >= 25 matched to staggered log-scale */
                static int primes[10000], n_pr = 0;
                if (n_pr == 0) {
                    static uint8_t sv[100001];
                    for (int i = 2; i <= 100000; i++) sv[i] = 1;
                    for (int i = 2; i * i <= 100000; i++)
                        if (sv[i]) for (int j = i * i; j <= 100000; j += i) sv[j] = 0;
                    for (int i = 25; i <= 100000 && n_pr < 10000; i++) if (sv[i]) primes[n_pr++] = i;
                }
                uint8_t used[10000];
                memset(used, 0, sizeof(used));
                for (int d = 0; d < DH32; d++) {
                    for (int h = 0; h < H_kv; h++) {
                        double pos = (double)d + (double)h / (double)H_kv;
                        double tp = 6.28318530717958647692 * pow(10000.0, pos / (double)DH32);
                        if (tp < 25.0) {
                            hp[o->loc_omega + h * DH32 + d] = (float)(6.28318530717958647692 / tp);
                        } else {
                            int best = -1; double best_err = 1e30;
                            double ltp = log(tp);
                            for (int pi = 0; pi < n_pr; pi++) {
                                if (used[pi]) continue;
                                double err = fabs(log((double)primes[pi]) - ltp);
                                if (err < best_err) { best_err = err; best = pi; }
                            }
                            used[best] = 1;
                            hp[o->loc_omega + h * DH32 + d] = (float)(6.28318530717958647692 / (double)primes[best]);
                        }
                    }
                }
            } else if (g_omega_mode == 1) {
                /* Staggered multi-head geometric control (breaks head symmetry without prime snapping) */
                for (int h = 0; h < H_kv; h++)
                    for (int d = 0; d < DH32; d++)
                        hp[o->loc_omega + h * DH32 + d] = powf(10000.0f, -((float)d + (float)h / (float)H_kv) / (float)DH32);
            } else {
                for (int h = 0; h < H_kv; h++)
                    for (int d = 0; d < DH32; d++)
                        hp[o->loc_omega + h * DH32 + d] = powf(10000.0f, -(float)d / (float)DH32);
            }
            for (int h = 0; h < H; h++) {
                hp[o->loc_beta + h] = 4.0f; /* sharp Boltzmann temp */
                hp[o->loc_gain + h] = 0.5f;
                if (cfg.use_gsink) hp[o->loc_sink + h] = 1.0f;
            }
            for (int h = 0; h < H_kv; h++) {
                float frac = (H_kv > 1) ? ((float)h / (float)(H_kv - 1)) : 0.5f;
                hp[o->loc_gamma + h] = -1.5f + 2.0f * frac;
                if (cfg.use_dyn_gamma) hp[o->loc_dg_b + h] = -1.5f + 2.0f * frac;
                if (cfg.gqa_mode > 0) {
                    hp[o->povm_kx + h] = 0.05f;
                    hp[o->povm_ky + h] = 0.05f;
                }
            }
            if (cfg.use_dyn_gamma) {
                float dg_std = 0.05f / sqrtf(2.0f * (float)D);
                for (size_t i = 0; i < (size_t)H_kv * D; i++) {
                    hp[o->loc_dg_wr + i] = rng_normal(&rng) * dg_std;
                    hp[o->loc_dg_wi + i] = rng_normal(&rng) * dg_std;
                }
            }
            if (cfg.use_loc_qk) {
                for (int h = 0; h < H; h++) {
                    for (int d = 0; d < DH32; d++) {
                        size_t diag = (size_t)h * DH32 * DH32 + (size_t)d * DH32 + d;
                        hp[o->loc_uqr + diag] = 1.0f;
                        hp[o->loc_ukr + diag] = 1.0f;
                    }
                }
            }
        }
        if (cfg.use_dirac_hc && cfg.is_cx) {
            size_t offs[2] = {o->dirac_m, o->dirac_f};
            for (int q = 0; q < 2; q++) {
                size_t dp = offs[q];
                hp[dp + 0] = 1.0f;  hp[dp + 1] = 0.0f;
                hp[dp + 2] = 0.05f; hp[dp + 3] = 0.0f;
                hp[dp + 4] = 0.05f; hp[dp + 5] = 0.02f; hp[dp + 6] = -0.02f;
                hp[dp + 7] = 1.0f;  hp[dp + 8] = 0.0f;
                hp[dp + 9] = 0.10f; hp[dp + 10] = 0.0f;
            }
        }
        if (cfg.use_ffn_conv && cfg.is_cx) {
            int ftaps = (cfg.use_ffn_conv == 8) ? 8 : 4;
            for (int d = 0; d < D; d++) {
                hp[o->fconv_r + d * ftaps + 0] = 1.0f;
                hp[o->fconv_i + d * ftaps + 0] = 0.0f;
                for (int k = 1; k < ftaps; k++) {
                    hp[o->fconv_r + d * ftaps + k] = 0.02f * rng_normal(&rng);
                    hp[o->fconv_i + d * ftaps + k] = 0.02f * rng_normal(&rng);
                }
            }
        }
        if (cfg.is_cx) {
            if (cfg.use_spin_bilin) {
                for (size_t i = 0; i < (size_t)D * D; i++) {
                    hp[o->wlin_r + i] = rng_normal(&rng) * w_std_out;
                    hp[o->wlin_i + i] = rng_normal(&rng) * w_std_out;
                }
                hp[o->spin_m + 0] = 1.0f; hp[o->spin_m + 1] = 1.0f;
                hp[o->spin_f + 0] = 1.0f; hp[o->spin_f + 1] = 1.0f;
            } else {
                for (int i = 0; i < F; i++) hp[o->gate_b + i] = -0.5f;
            }
        }
        for (size_t i = 0; i < (size_t)F * D; i++) {
            hp[o->w1r + i] = rng_normal(&rng) * w_std_in;
            hp[o->w2r + i] = rng_normal(&rng) * w_std_in;
            hp[o->w3r + i] = rng_normal(&rng) * w_std_f3;
            if (cfg.is_cx) {
                hp[o->w1i + i] = rng_normal(&rng) * w_std_in;
                hp[o->w2i + i] = rng_normal(&rng) * w_std_in;
                hp[o->w3i + i] = rng_normal(&rng) * w_std_f3;
            }
        }
    }

    if (cfg.use_ridge == 2) {
        /* Placed after all existing RNG draws so shared backbone weights stay seed-identical to v6_ridge_5m */
        float a0_std = 0.01f;
        for (size_t i = 0; i < (size_t)H * DH32 * DH32; i++) {
            hp[M->ridge_A0r + i] = rng_normal(&rng) * a0_std;
            hp[M->ridge_A0i + i] = rng_normal(&rng) * a0_std;
        }
    }
    if (cfg.use_mid_ridge) {
        float a0_std = 0.01f;
        for (size_t i = 0; i < (size_t)H * DH32 * DH32; i++) {
            hp[M->mid_ridge_A0r + i] = rng_normal(&rng) * a0_std;
            hp[M->mid_ridge_A0i + i] = rng_normal(&rng) * a0_std;
        }
    }
    if (cfg.huginn_mode && cfg.is_cx) {
        hp[M->huginn_alpha] = 0.25f;
        for (int h = 0; h < H; h++) {
            size_t ho = (size_t)h * DH32 * DH32;
            for (int r = 0; r < DH32; r++) {
                for (int col = 0; col < DH32; col++) {
                    size_t idx = ho + (size_t)r * DH32 + col;
                    hp[M->q_cyc_r + idx] = ((r == col) ? 1.0f : 0.0f) + 0.05f * rng_normal(&rng);
                    hp[M->q_cyc_i + idx] = 0.05f * rng_normal(&rng);
                }
            }
        }
        slt_retract_q_cyc32_cpu(&hp[M->q_cyc_r], &hp[M->q_cyc_i], H);
    }

    size_t bytes = cur * sizeof(float);
    M->p = gpu_alloc(bytes);
    M->g = gpu_alloc(bytes);
    M->m = gpu_alloc(bytes);
    M->v = gpu_alloc(bytes);
    CU_CHK(G.cuMemcpyHtoD(M->p, hp, bytes));
    gpu_zero(M->g, cur);
    gpu_zero(M->m, cur);
    gpu_zero(M->v, cur);
    free(hp);

    /* Build Muon mask: 1 for 2D matrix weights (Q/K/V/O, W1/W2/W3), 0 for embeddings/1D/rotors/Bessel */
    uint8_t *hmask = (uint8_t *)calloc(cur, 1);
    for (int l = 0; l < cfg.n_layers; l++) {
        LayerOff *o = &M->L[l];
        size_t dd = (size_t)D * D, kvd = (size_t)D_kv * D, fd = (size_t)F * D;
        memset(hmask + o->wqr, 1, dd);  memset(hmask + o->wkr, 1, kvd);
        memset(hmask + o->wvr, 1, kvd); memset(hmask + o->wor, 1, dd);
        memset(hmask + o->w1r, 1, fd);  memset(hmask + o->w2r, 1, fd); memset(hmask + o->w3r, 1, fd);
        if (cfg.is_cx) {
            memset(hmask + o->wqi, 1, dd);  memset(hmask + o->wki, 1, kvd);
            memset(hmask + o->wvi, 1, kvd); memset(hmask + o->woi, 1, dd);
            memset(hmask + o->w1i, 1, fd); memset(hmask + o->w2i, 1, fd); memset(hmask + o->w3i, 1, fd);
            if (cfg.use_spin_bilin) {
                memset(hmask + o->wlin_r, 1, dd); memset(hmask + o->wlin_i, 1, dd);
                memset(hmask + o->b1r, 3, (size_t)F); memset(hmask + o->b1i, 3, (size_t)F);
                memset(hmask + o->b2r, 3, (size_t)F); memset(hmask + o->b2i, 3, (size_t)F);
                memset(hmask + o->spin_m, 3, 2); memset(hmask + o->spin_f, 3, 2);
            }
            if (cfg.use_out_gate) {
                memset(hmask + o->wgr, 1, dd); memset(hmask + o->wgi, 1, dd);
            }
            if (cfg.use_loc_boltz && cfg.use_loc_qk) {
                size_t hh = (size_t)H * DH32 * DH32;
                memset(hmask + o->loc_uqr, 1, hh); memset(hmask + o->loc_uqi, 1, hh);
                memset(hmask + o->loc_ukr, 1, hh); memset(hmask + o->loc_uki, 1, hh);
            }
        }
    }
    if (cfg.use_ngram > 0 && cfg.is_cx) {
        /* 2 = Sparse AdamW with zero WD on sparse n-gram hash table! */
        int ngd = cfg.ng_dim ? cfg.ng_dim : NG_DIM;
        size_t ntab = (size_t)cfg.use_ngram * ngd;
        memset(hmask + M->ng_tab_r, 2, ntab); memset(hmask + M->ng_tab_i, 2, ntab);
        size_t nd = (size_t)D * ngd;
        memset(hmask + M->wngr, 1, nd); memset(hmask + M->wngi, 1, nd);
        if (cfg.use_ngram_v4) {
            memset(hmask + M->ng_wr, 3, 7); memset(hmask + M->ng_wi, 3, 7);
        }
        if (cfg.use_ngram_l1) {
            memset(hmask + M->wng1r, 1, nd); memset(hmask + M->wng1i, 1, nd);
        }
        if (cfg.use_ng_out) {
            memset(hmask + M->wngor, 1, nd); memset(hmask + M->wngoi, 1, nd);
        }
    }
    if (cfg.use_untied_head || cfg.use_born_head) {
        memset(hmask + M->lm_b, 3, (size_t)VOCAB);
    }
    if (cfg.use_born_head && cfg.is_cx) {
        memset(hmask + M->lm_born, 3, (size_t)VOCAB);
    }
    if (cfg.use_depth_res && cfg.is_cx) {
        memset(hmask + M->depth_ar, 3, (size_t)(cfg.default_K + 1));
        memset(hmask + M->depth_ai, 3, (size_t)(cfg.default_K + 1));
    }
    if (cfg.use_unet_skip && cfg.is_cx) {
        memset(hmask + M->unet_ar, 3, (size_t)cfg.default_K);
        memset(hmask + M->unet_ai, 3, (size_t)cfg.default_K);
    }
    if (cfg.use_lie_step && cfg.is_cx) {
        memset(hmask + M->lie_hm, 3, (size_t)cfg.default_K * H);
        memset(hmask + M->lie_hf, 3, (size_t)cfg.default_K * H);
    }
    if (cfg.use_mtp && cfg.is_cx) {
        size_t dd = (size_t)D * D;
        memset(hmask + M->mtp1_r, 1, dd); memset(hmask + M->mtp1_i, 1, dd);
        memset(hmask + M->mtp2_r, 1, dd); memset(hmask + M->mtp2_i, 1, dd);
    }
    if (cfg.huginn_mode && cfg.is_cx) {
        size_t qsz = (size_t)H * DH32 * DH32;
        hmask[M->huginn_alpha] = 3;
        memset(hmask + M->q_cyc_r, 1, qsz);
        memset(hmask + M->q_cyc_i, 1, qsz);
    }
    M->muon_mask = gpu_alloc(cur);
    CU_CHK(G.cuMemcpyHtoD(M->muon_mask, hmask, cur));
    free(hmask);
}

static void model_free(Model *M) {
    G.cuMemFree(M->p); G.cuMemFree(M->g); G.cuMemFree(M->m); G.cuMemFree(M->v);
    if (M->muon_mask) G.cuMemFree(M->muon_mask);
    if (M->cfg.mixer_mode == 5 || M->cfg.mixer_mode == 7 || M->cfg.mixer_mode == 9
        || (M->cfg.mixer_mode >= 10 && M->cfg.ortho_rot > 0)) {
        for (int l = 0; l < M->cfg.n_layers; l++) {
            G.cuMemFree(M->sl2c_Rr[l]); G.cuMemFree(M->sl2c_Ri[l]);
            G.cuMemFree(M->sl2c_dRr[l]); G.cuMemFree(M->sl2c_dRi[l]);
        }
    }
    if (M->cfg.use_holo) {
        for (int l = 0; l < M->cfg.n_layers; l++) {
            G.cuMemFree(M->bessel_K[l]); G.cuMemFree(M->bessel_dK[l]);
        }
    }
}

static void model_save(Model *M, const char *path) {
    /* A reader may take a snapshot while the next interval runs.
       Publish the new weights only once a full write succeeds. */
    char *tmp = malloc(strlen(path) + 16);
    if (!tmp) { perror("checkpoint path"); exit(1); }
    sprintf(tmp, "%s.tmp.XXXXXX", path);
    int fd = mkstemp(tmp);
    if (fd < 0) { perror(tmp); exit(1); }
    FILE *f = fdopen(fd,"wb");
    float *hp = malloc(M->n_params * sizeof(float));
    if (!f || !hp) { perror("checkpoint"); unlink(tmp); exit(1); }
    const uint32_t hdr[4] = {0x53504E31u, (uint32_t)M->cfg.kind, (uint32_t)M->cfg.dim, (uint32_t)M->cfg.n_layers};
    const uint64_t np = (uint64_t)M->n_params;
    CU_CHK(G.cuMemcpyDtoH(hp, M->p, M->n_params * sizeof(float)));
    int ok = fwrite(hdr, sizeof(uint32_t), 4, f) == 4 && fwrite(&np, sizeof(uint64_t), 1, f) == 1 &&
             fwrite(hp, sizeof(float), M->n_params, f) == M->n_params;
    free(hp);
    if (fclose(f) != 0 || !ok || rename(tmp, path) != 0) {
        perror(path); unlink(tmp); exit(1);
    }
    free(tmp);
    printf("    [ckpt] saved %zu params -> %s\n", M->n_params, path);
    fflush(stdout);
}

static void model_load(Model *M, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    uint32_t hdr[4]; uint64_t np = 0;
    if (fread(hdr, sizeof(uint32_t), 4, f) != 4 || fread(&np, sizeof(uint64_t), 1, f) != 1 || hdr[0] != 0x53504E31u) {
        fprintf(stderr, "Bad checkpoint header: %s\n", path); exit(1);
    }
    if (np != (uint64_t)M->n_params) {
        fprintf(stderr, "Checkpoint param count mismatch (%llu vs %zu): %s\n",
                (unsigned long long)np, M->n_params, path);
        exit(1);
    }
    float *hp = (float *)malloc(M->n_params * sizeof(float));
    if (fread(hp, sizeof(float), M->n_params, f) != M->n_params) {
        fprintf(stderr, "Truncated checkpoint: %s\n", path); exit(1);
    }
    fclose(f);
    CU_CHK(G.cuMemcpyHtoD(M->p, hp, M->n_params * sizeof(float)));
    free(hp);
    fprintf(stderr, "[ckpt] loaded %zu params <- %s\n", M->n_params, path);
}

static void opt_save(Model *M, const char *path) {
    char *tmp = malloc(strlen(path) + 16);
    if (!tmp) { perror("opt path"); exit(1); }
    sprintf(tmp, "%s.tmp.XXXXXX", path);
    int fd = mkstemp(tmp);
    if (fd < 0) { perror(tmp); exit(1); }
    FILE *f = fdopen(fd, "wb");
    float *hp = malloc(M->n_params * sizeof(float));
    if (!f || !hp) { perror("opt"); unlink(tmp); exit(1); }
    const uint64_t hdr[2] = {0x4F505431ULL, (uint64_t)M->n_params};
    int ok = (fwrite(hdr, sizeof(uint64_t), 2, f) == 2);
    CU_CHK(G.cuMemcpyDtoH(hp, M->m, M->n_params * sizeof(float)));
    ok = ok && (fwrite(hp, sizeof(float), M->n_params, f) == M->n_params);
    CU_CHK(G.cuMemcpyDtoH(hp, M->v, M->n_params * sizeof(float)));
    ok = ok && (fwrite(hp, sizeof(float), M->n_params, f) == M->n_params);
    free(hp);
    if (fclose(f) != 0 || !ok || rename(tmp, path) != 0) { perror(path); unlink(tmp); exit(1); }
    free(tmp);
    printf("    [opt] saved m+v (%zu params) -> %s\n", M->n_params, path);
    fflush(stdout);
}

static void opt_load(Model *M, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    uint64_t hdr[2] = {0, 0};
    if (fread(hdr, sizeof(uint64_t), 2, f) != 2 || hdr[0] != 0x4F505431ULL || hdr[1] != (uint64_t)M->n_params) {
        fprintf(stderr, "Bad opt state header/size: %s\n", path); exit(1);
    }
    float *hp = (float *)malloc(M->n_params * sizeof(float));
    if (fread(hp, sizeof(float), M->n_params, f) != M->n_params) { fprintf(stderr, "Truncated opt m\n"); exit(1); }
    CU_CHK(G.cuMemcpyHtoD(M->m, hp, M->n_params * sizeof(float)));
    if (fread(hp, sizeof(float), M->n_params, f) != M->n_params) { fprintf(stderr, "Truncated opt v\n"); exit(1); }
    CU_CHK(G.cuMemcpyHtoD(M->v, hp, M->n_params * sizeof(float)));
    fclose(f); free(hp);
    fprintf(stderr, "[opt] loaded m+v (%zu params) <- %s\n", M->n_params, path);
}

/* -------------------------------------------------------------------------
   Activation workspace for forward + backward (supports arbitrary B, T, K)
   ------------------------------------------------------------------------- */
typedef struct {
    CUdeviceptr in_r, in_i;       /* (BT, D) */
    CUdeviceptr n1_r, n1_i, ir1;  /* norm1 output + inv_rms */
    CUdeviceptr c1_r, c1_i;       /* optional complex wave-conv output */
    CUdeviceptr m1_r, m1_i;       /* optional Kerr bilinear wavepacket output */
    CUdeviceptr qr, qi, kr, ki, k_pre_r, k_pre_i, vr, vi;
    CUdeviceptr kn_kvr, kn_kvi, vn_kvr, vn_kvi; /* SLT P1-A: 0.5x GQA baseband unit-norm K/V */
    CUdeviceptr qnr, qni, knr, kni, vnr, vni, qir, kir, vir; /* unit-norm / rope Q,K,V + inv_norm */
    CUdeviceptr psi_r, psi_i;     /* geodesic-mapped query (mode 13) */
    CUdeviceptr ctrl, mag;        /* delta/dyn/ortho controls + |n1| */
    CUdeviceptr ckpt_r, ckpt_i;   /* state checkpoints */
    CUdeviceptr ema_ckpt_r, ema_ckpt_i, m_ckpt; /* EMA + Cayley holonomy checkpoints */
    CUdeviceptr loc_qgr, loc_qgi, loc_kgr, loc_kgi;
    CUdeviceptr loc_qrr, loc_qri, loc_krr, loc_kri, loc_yr, loc_yi, loc_lse, povm_st;
    CUdeviceptr loc_dg_raw, loc_G; /* V2-4b: data-dependent cumulative local Loxo-Rel damping */
    CUdeviceptr yr, yi, lse, D_attn;
    CUdeviceptr ynr, yni, yir;    /* head_norm output */
    CUdeviceptr gr, gi, og_r, og_i; /* V2-2: spinor output gate */
    CUdeviceptr dL_in_r, dL_in_i, dR_in_r, dR_in_i;     /* V2-9: Dirac 2-stream entry */
    CUdeviceptr dL_mid_r, dL_mid_i, dR_mid_r, dR_mid_i; /* V2-9: Dirac 2-stream after mixer */
    CUdeviceptr y_mix_r, y_mix_i, y_ffn_r, y_ffn_i;     /* V2-9: sub-layer outputs before SU(2) mix */
    CUdeviceptr mid_r, mid_i;     /* after residual 1 */
    CUdeviceptr n2_r, n2_i, ir2;  /* norm2 output */
    CUdeviceptr fc_r, fc_i, fm_r, fm_i; /* V3-1/6: 4-tap FFN complex causal conv + Kerr output */
    CUdeviceptr u_r, u_i, v_r, v_i, s_r, s_i; /* FFN intermediates */
    CUdeviceptr pre_ret_r, pre_ret_i, ret_ir; /* looped spherical retraction */
} StepAct;

typedef struct {
    int max_B, max_T, max_K, n_step_act;
    int is_cx, dim, n_heads, ffn_dim, mixer_mode, looped, grad_ckpt;
    int huginn_cur_r_pre, huginn_cur_r_bptt;
    CUdeviceptr huginn_spre_r, huginn_spre_i, huginn_danc_r, huginn_danc_i, huginn_qtmp_r, huginn_qtmp_i;
    CUdeviceptr ck_L_r[MAX_LOOP_K], ck_L_i[MAX_LOOP_K], ck_R_r[MAX_LOOP_K], ck_R_i[MAX_LOOP_K];
    CUdeviceptr v0_r, v0_i, depth_acc_r, depth_acc_i;
    CUdeviceptr d_idx, d_tgt;
    CUdeviceptr z0_r, z0_i, z0_raw_r, z0_raw_i;
    CUdeviceptr ng_raw_r, ng_raw_i, ng_proj_r, ng_proj_i, ng_gate, dng_raw_r, dng_raw_i;
    CUdeviceptr x1_raw_r, x1_raw_i, ng1_proj_r, ng1_proj_i, ng1_gate; /* V2-10: Layer-1 contextual n-gram */
    CUdeviceptr ng1_ret_r, ng1_ret_i, ng1_ret_ir; /* SLT P1-B: post-ng1 spherical retraction */
    CUdeviceptr ngo_raw_r, ngo_raw_i, ngo_proj_r, ngo_proj_i, ngo_gate; /* V4-5: Phase-gated readout n-gram */
    CUdeviceptr curR_r, curR_i, dLr, dLi, dRr, dRi; /* V2-9: Dirac 2-stream working state & grads */
    CUdeviceptr lie_z0_r, lie_z0_i, lie_z0_ir;      /* V5-1: Unit-sphere (S^63)^H initial spinor state */
    CUdeviceptr du_skip_r[MAX_LAYERS], du_skip_i[MAX_LAYERS]; /* V3-2: U-Net skip grad accumulators */
    CUdeviceptr mtp_hr, mtp_hi, mtp_dhr, mtp_dhi, d_tgt_mtp;  /* V3-3: Multi-Byte Prediction scratch */
    CUdeviceptr xlast_r, xlast_i, dfin_r, dfin_i;
    CUdeviceptr fn_r, fn_i, fn_ir;
    struct {
        CUdeviceptr xr, xi, pr, pi, inv, ur, ui, yr, yi, Lr, Li, Br, Bi;
    } ridge, mid_ridge;
    CUdeviceptr logits, dlogits;
    CUdeviceptr log_r, log_m, dlog_r, dlog_m; /* V2-13: Born-rule complex readout buffers */
    CUdeviceptr d_loss, d_pos_loss, d_gnorm;
    StepAct S[MAX_LOOP_K];
    /* Backward scratch buffers (reused across layers/steps) */
    CUdeviceptr dzr, dzi, dz0r, dz0i, tmpr, tmpi, tmpr2, tmpi2;
    CUdeviceptr dqr, dqi, dkr, dki, dvr, dvi, dqnr, dqni, dknr, dkni, dvnr, dvni, dpsir, dpsii;
    CUdeviceptr dv0r, dv0i, dgr, dgi;
    CUdeviceptr dloc_qgr, dloc_qgi, dloc_kgr, dloc_kgi;
    CUdeviceptr dloc_qrr, dloc_qri, dloc_krr, dloc_kri, loc_D, povm_zbar, dloc_G, dloc_dg_raw;
    CUdeviceptr dkn_kvr, dkn_kvi, dvn_kvr, dvn_kvi;
    CUdeviceptr dyr, dyi, dynr, dyni, dctrl, dmag;
    CUdeviceptr dur, dui, dfr, dfi, dsr, dsi;
    /* Polar Muon scratch buffers (max_mat = max(D,F)^2 floats) */
    CUdeviceptr mu_xr, mu_xi, mu_xnr, mu_xni, mu_ar, mu_ai, mu_a2r, mu_a2i, mu_br, mu_bi;
    /* 4-Stream Concurrent Compartment shared scratch (reused across all layers) */
    CUdeviceptr s4_buf[12];
} Workspace;

static void ws_init(Workspace *W, ModelCfg cfg, int max_B, int max_T, int max_K) {
    memset(W, 0, sizeof(*W));
    W->max_B = max_B; W->max_T = max_T; W->max_K = max_K;
    W->is_cx = cfg.is_cx; W->dim = cfg.dim; W->n_heads = cfg.n_heads;
    W->ffn_dim = cfg.ffn_dim; W->mixer_mode = cfg.mixer_mode; W->looped = cfg.looped;

    size_t BT = (size_t)max_B * max_T;
    size_t BTD = BT * cfg.dim * sizeof(float);
    size_t BTF = BT * cfg.ffn_dim * sizeof(float);
    size_t BTH = BT * cfg.n_heads * sizeof(float);
    size_t ck_step = (cfg.mixer_mode == 9 || cfg.mixer_mode == 14) ? CK32 : CK;
    size_t hd_sz   = (cfg.mixer_mode == 9 || cfg.mixer_mode == 14) ? DH32 : DH;
    size_t n_ck = (size_t)(max_T + (int)ck_step - 1) / ck_step;
    size_t CKB = (size_t)max_B * cfg.n_heads * n_ck * (hd_sz * hd_sz) * sizeof(float);
    int ctrl_c = (cfg.mixer_mode == 8) ? (7 * cfg.n_heads)
               : ((cfg.mixer_mode == 6 || cfg.mixer_mode == 7) ? (3 * cfg.n_heads)
               : ((cfg.mixer_mode >= 10) ? ((cfg.use_house || cfg.use_ortho_decay) ? 2 * cfg.n_heads : cfg.n_heads) : 0));
    size_t EMA_CKB = (size_t)max_B * cfg.n_heads * n_ck * (EMA_M * hd_sz) * sizeof(float);
    size_t M_CKB   = (size_t)max_B * cfg.n_heads * n_ck * (cfg.use_holo == 2 ? (2 * hd_sz + 64) : (2 * hd_sz)) * sizeof(float);

    W->d_idx = gpu_alloc(BT * sizeof(int));
    W->d_tgt = gpu_alloc(BT * sizeof(int));
    W->z0_r  = gpu_alloc(BTD);
    W->fn_r  = gpu_alloc(BTD);
    W->fn_ir = gpu_alloc(BT * sizeof(float));
    if (cfg.use_ridge) {
        size_t matrices = (size_t)max_B * cfg.n_heads * ((max_T + 15) / 16) * 1024 * sizeof(float);
        W->ridge.xr = gpu_alloc(BTD); W->ridge.xi = gpu_alloc(BTD);
        W->ridge.pr = gpu_alloc(BTD); W->ridge.pi = gpu_alloc(BTD);
        W->ridge.inv = gpu_alloc(BTH);
        W->ridge.ur = gpu_alloc(BTD); W->ridge.ui = gpu_alloc(BTD);
        W->ridge.yr = gpu_alloc(BTD); W->ridge.yi = gpu_alloc(BTD);
        W->ridge.Lr = gpu_alloc(matrices); W->ridge.Li = gpu_alloc(matrices);
        W->ridge.Br = gpu_alloc(matrices); W->ridge.Bi = gpu_alloc(matrices);
    }
    if (cfg.use_mid_ridge) {
        size_t matrices = (size_t)max_B * cfg.n_heads * ((max_T + 15) / 16) * 1024 * sizeof(float);
        W->mid_ridge.xr = gpu_alloc(BTD); W->mid_ridge.xi = gpu_alloc(BTD);
        W->mid_ridge.pr = gpu_alloc(BTD); W->mid_ridge.pi = gpu_alloc(BTD);
        W->mid_ridge.inv = gpu_alloc(BTH);
        W->mid_ridge.ur = gpu_alloc(BTD); W->mid_ridge.ui = gpu_alloc(BTD);
        W->mid_ridge.yr = gpu_alloc(BTD); W->mid_ridge.yi = gpu_alloc(BTD);
        W->mid_ridge.Lr = gpu_alloc(matrices); W->mid_ridge.Li = gpu_alloc(matrices);
        W->mid_ridge.Br = gpu_alloc(matrices); W->mid_ridge.Bi = gpu_alloc(matrices);
    }
    if (cfg.is_cx) { W->z0_i = gpu_alloc(BTD); W->fn_i = gpu_alloc(BTD); }
    if (cfg.use_ngram > 0 && cfg.is_cx) {
        int ngd = cfg.ng_dim ? cfg.ng_dim : NG_DIM;
        size_t BTNG = BT * (size_t)ngd * sizeof(float);
        W->z0_raw_r = gpu_alloc(BTD); W->z0_raw_i = gpu_alloc(BTD);
        W->ng_raw_r = gpu_alloc(BTNG); W->ng_raw_i = gpu_alloc(BTNG);
        W->dng_raw_r = gpu_alloc(BTNG); W->dng_raw_i = gpu_alloc(BTNG);
        W->ng_proj_r = gpu_alloc(BTD); W->ng_proj_i = gpu_alloc(BTD);
        W->ng_gate = gpu_alloc(BT * sizeof(float));
        if (cfg.use_ngram_l1) {
            W->x1_raw_r = gpu_alloc(BTD); W->x1_raw_i = gpu_alloc(BTD);
            W->ng1_proj_r = gpu_alloc(BTD); W->ng1_proj_i = gpu_alloc(BTD);
            W->ng1_gate = gpu_alloc(BT * sizeof(float));
            if (cfg.use_spin_bilin) {
                W->ng1_ret_r = gpu_alloc(BTD); W->ng1_ret_i = gpu_alloc(BTD);
                W->ng1_ret_ir = gpu_alloc(BT * sizeof(float));
            }
        }
        if (cfg.use_ng_out) {
            W->ngo_raw_r = gpu_alloc(BTD); W->ngo_raw_i = gpu_alloc(BTD);
            W->ngo_proj_r = gpu_alloc(BTD); W->ngo_proj_i = gpu_alloc(BTD);
            W->ngo_gate = gpu_alloc(BT * sizeof(float));
        }
    }
    if (cfg.use_dirac_hc && cfg.is_cx) {
        W->curR_r = gpu_alloc(BTD); W->curR_i = gpu_alloc(BTD);
        W->dLr = gpu_alloc(BTD); W->dLi = gpu_alloc(BTD);
        W->dRr = gpu_alloc(BTD); W->dRi = gpu_alloc(BTD);
    } else if ((cfg.use_lie_step || cfg.use_spin_bilin) && cfg.is_cx) {
        W->dLr = gpu_alloc(BTD); W->dLi = gpu_alloc(BTD);
        W->lie_z0_r = gpu_alloc(BTD); W->lie_z0_i = gpu_alloc(BTD);
        W->lie_z0_ir = gpu_alloc(BTH);
    }
    if (cfg.huginn_mode && cfg.is_cx) {
        W->huginn_cur_r_pre  = 0;
        W->huginn_cur_r_bptt = cfg.default_K;
        W->huginn_spre_r = gpu_alloc(BTD); W->huginn_spre_i = gpu_alloc(BTD);
        W->huginn_danc_r = gpu_alloc(BTD); W->huginn_danc_i = gpu_alloc(BTD);
        W->huginn_qtmp_r = gpu_alloc(BTD); W->huginn_qtmp_i = gpu_alloc(BTD);
    }
    if (cfg.use_unet_skip && cfg.is_cx) {
        for (int k = 0; k < max_K; k++) {
            W->du_skip_r[k] = gpu_alloc(BTD);
            W->du_skip_i[k] = gpu_alloc(BTD);
        }
    }
    if (cfg.use_mtp && cfg.is_cx) {
        W->mtp_hr = gpu_alloc(BTD); W->mtp_hi = gpu_alloc(BTD);
        W->mtp_dhr = gpu_alloc(BTD); W->mtp_dhi = gpu_alloc(BTD);
        W->d_tgt_mtp = gpu_alloc(BT * sizeof(int));
    }
    if (cfg.use_depth_res && cfg.is_cx) {
        W->xlast_r = gpu_alloc(BTD); W->xlast_i = gpu_alloc(BTD);
        W->dfin_r  = gpu_alloc(BTD); W->dfin_i  = gpu_alloc(BTD);
    }
    W->logits  = gpu_alloc(BT * VOCAB * sizeof(float));
    W->dlogits = gpu_alloc(BT * VOCAB * sizeof(float));
    if (cfg.use_born_head && cfg.is_cx) {
        W->log_r  = gpu_alloc(BT * VOCAB * sizeof(float));
        W->log_m  = gpu_alloc(BT * VOCAB * sizeof(float));
        W->dlog_r = gpu_alloc(BT * VOCAB * sizeof(float));
        W->dlog_m = gpu_alloc(BT * VOCAB * sizeof(float));
    }
    W->d_loss  = gpu_alloc(sizeof(float));
    W->d_pos_loss = gpu_alloc((size_t)max_T * sizeof(float));
    W->d_gnorm = gpu_alloc(sizeof(float));

    W->grad_ckpt = (g_grad_ckpt && max_K >= 2) ? 1 : 0;
    if (W->grad_ckpt && (cfg.looped || cfg.use_unet_skip || cfg.huginn_mode)) {
        fprintf(stderr, "ERROR: --grad-ckpt does not support looped, huginn, or unet_skip arms.\n");
        exit(1);
    }
    if (W->grad_ckpt) {
        for (int k = 0; k < max_K; k++) {
            W->ck_L_r[k] = gpu_alloc(BTD);
            if (cfg.is_cx) W->ck_L_i[k] = gpu_alloc(BTD);
            if (cfg.use_dirac_hc && cfg.is_cx) {
                W->ck_R_r[k] = gpu_alloc(BTD);
                W->ck_R_i[k] = gpu_alloc(BTD);
            }
        }
        if (cfg.use_v0_skip && cfg.is_cx) { W->v0_r = gpu_alloc(BTD); W->v0_i = gpu_alloc(BTD); }
        if (cfg.use_depth_res && cfg.is_cx) { W->depth_acc_r = gpu_alloc(BTD); W->depth_acc_i = gpu_alloc(BTD); }
    }
    int n_step_act = W->grad_ckpt ? 1 : max_K;
    if (cfg.huginn_mode) {
        int max_rb = (max_K > g_huginn_r_bptt) ? max_K : g_huginn_r_bptt;
        if (2 + 3 * max_rb > MAX_LOOP_K) max_rb = (MAX_LOOP_K - 2) / 3;
        n_step_act = 2 + 3 * max_rb;
    }
    W->n_step_act = n_step_act;
    for (int k = 0; k < n_step_act; k++) {
        StepAct *a = &W->S[k];
        a->in_r = gpu_alloc(BTD);
        if (!cfg.use_spin_bilin) { a->n1_r = gpu_alloc(BTD); a->ir1 = gpu_alloc(BT * sizeof(float)); }
        a->qr = gpu_alloc(BTD); a->kr = gpu_alloc(BTD); a->vr = gpu_alloc(BTD);
        a->qnr = gpu_alloc(BTD); a->knr = gpu_alloc(BTD);
        a->qir = gpu_alloc(BTH); a->kir = gpu_alloc(BTH);
        a->yr = gpu_alloc(BTD); a->ynr = gpu_alloc(BTD); a->yir = gpu_alloc(BTH);
        a->mid_r = gpu_alloc(BTD);
        if (!cfg.use_spin_bilin) { a->n2_r = gpu_alloc(BTD); a->ir2 = gpu_alloc(BT * sizeof(float)); }
        a->u_r = gpu_alloc(BTF); a->v_r = gpu_alloc(BTF); a->s_r = gpu_alloc(BTF);
        if (cfg.mixer_mode == 0) {
            a->lse = gpu_alloc(BTH);
            a->D_attn = gpu_alloc(BTH);
        } else {
            a->ckpt_r = gpu_alloc(CKB);
        }
        if (cfg.use_conv4) {
            a->c1_r = gpu_alloc(BTD);
            if (cfg.is_cx) a->c1_i = gpu_alloc(BTD);
            if (cfg.use_bilin_wave && cfg.is_cx) {
                a->m1_r = gpu_alloc(BTD); a->m1_i = gpu_alloc(BTD);
            }
        }
        if (cfg.use_out_gate && cfg.is_cx) {
            a->gr = gpu_alloc(BTD); a->gi = gpu_alloc(BTD);
            a->og_r = gpu_alloc(BTD); a->og_i = gpu_alloc(BTD);
        }
        if (cfg.use_ffn_conv && cfg.is_cx) {
            a->fc_r = gpu_alloc(BTD); a->fc_i = gpu_alloc(BTD);
            if (cfg.use_fconv_kerr) { a->fm_r = gpu_alloc(BTD); a->fm_i = gpu_alloc(BTD); }
        }
        if (cfg.use_kshift && cfg.is_cx) {
            a->k_pre_r = gpu_alloc(BTD); a->k_pre_i = gpu_alloc(BTD);
        }
        if (cfg.use_dirac_hc && cfg.is_cx) {
            a->dL_in_r  = gpu_alloc(BTD); a->dL_in_i  = gpu_alloc(BTD);
            a->dR_in_r  = gpu_alloc(BTD); a->dR_in_i  = gpu_alloc(BTD);
            a->dL_mid_r = gpu_alloc(BTD); a->dL_mid_i = gpu_alloc(BTD);
            a->dR_mid_r = gpu_alloc(BTD); a->dR_mid_i = gpu_alloc(BTD);
            a->y_mix_r  = gpu_alloc(BTD); a->y_mix_i  = gpu_alloc(BTD);
            a->y_ffn_r  = gpu_alloc(BTD); a->y_ffn_i  = gpu_alloc(BTD);
        } else if ((cfg.use_lie_step || cfg.use_spin_bilin) && cfg.is_cx) {
            a->y_mix_r  = gpu_alloc(BTD); a->y_mix_i  = gpu_alloc(BTD);
            a->y_ffn_r  = gpu_alloc(BTD); a->y_ffn_i  = gpu_alloc(BTD);
        }
        if (ctrl_c > 0) {
            a->ctrl = gpu_alloc(BT * (size_t)ctrl_c * sizeof(float));
            a->mag  = gpu_alloc(BTD);
        }
        if (cfg.mixer_mode >= 10) {
            a->vnr = gpu_alloc(BTD); a->vni = gpu_alloc(BTD); a->vir = gpu_alloc(BTH);
        }
        if (cfg.use_ema) {
            a->ema_ckpt_r = gpu_alloc(EMA_CKB);
            a->ema_ckpt_i = gpu_alloc(EMA_CKB);
        }
        if (cfg.use_geo) { a->psi_r = gpu_alloc(BTD); a->psi_i = gpu_alloc(BTD); }
        if (cfg.use_holo) { a->m_ckpt = gpu_alloc(M_CKB); }
        if (cfg.use_loc_boltz) {
            a->loc_qrr = gpu_alloc(BTD); a->loc_qri = gpu_alloc(BTD);
            a->loc_krr = gpu_alloc(BTD); a->loc_kri = gpu_alloc(BTD);
            a->loc_yr  = gpu_alloc(BTD); a->loc_yi  = gpu_alloc(BTD);
            a->loc_lse = gpu_alloc(BTH);
            if (cfg.gqa_mode > 0) a->povm_st = gpu_alloc(BT * (size_t)(cfg.n_heads / 2) * 5 * sizeof(float));
            if (cfg.use_dyn_gamma) {
                a->loc_dg_raw = gpu_alloc(BTH);
                a->loc_G      = gpu_alloc(BTH);
            }
            if (cfg.use_loc_qk) {
                a->loc_qgr = gpu_alloc(BTD); a->loc_qgi = gpu_alloc(BTD);
                a->loc_kgr = gpu_alloc(BTD); a->loc_kgi = gpu_alloc(BTD);
            }
        }
        if (cfg.gqa_mode > 0 && cfg.is_cx) {
            size_t BTD_kv = BTD / 2;
            a->kn_kvr = gpu_alloc(BTD_kv); a->kn_kvi = gpu_alloc(BTD_kv);
            a->vn_kvr = gpu_alloc(BTD_kv); a->vn_kvi = gpu_alloc(BTD_kv);
        }
        if (cfg.is_cx) {
            a->in_i = gpu_alloc(BTD);
            if (!cfg.use_spin_bilin) a->n1_i = gpu_alloc(BTD);
            a->qi = gpu_alloc(BTD); a->ki = gpu_alloc(BTD); a->vi = gpu_alloc(BTD);
            a->qni = gpu_alloc(BTD); a->kni = gpu_alloc(BTD);
            a->yi = gpu_alloc(BTD); a->yni = gpu_alloc(BTD);
            a->mid_i = gpu_alloc(BTD);
            if (!cfg.use_spin_bilin) a->n2_i = gpu_alloc(BTD);
            a->u_i = gpu_alloc(BTF); a->v_i = gpu_alloc(BTF); a->s_i = gpu_alloc(BTF);
            if (cfg.mixer_mode != 0) a->ckpt_i = gpu_alloc(CKB);
        }
        if (cfg.looped || cfg.huginn_mode) {
            a->pre_ret_r = gpu_alloc(BTD);
            if (cfg.is_cx) a->pre_ret_i = gpu_alloc(BTD);
            if (cfg.looped) a->ret_ir = gpu_alloc(BT * sizeof(float));
        }
    }

    W->dzr = gpu_alloc(BTD); W->dz0r = gpu_alloc(BTD); W->tmpr = gpu_alloc(BTD); W->tmpr2 = gpu_alloc(BTD);
    W->dqr = gpu_alloc(BTD); W->dkr = gpu_alloc(BTD); W->dvr = gpu_alloc(BTD);
    W->dqnr = gpu_alloc(BTD); W->dknr = gpu_alloc(BTD);
    W->dyr = gpu_alloc(BTD); W->dynr = gpu_alloc(BTD);
    W->dur = gpu_alloc(BTF); W->dfr = gpu_alloc(BTF); W->dsr = gpu_alloc(BTF);
    if (ctrl_c > 0) {
        W->dctrl = gpu_alloc(BT * (size_t)ctrl_c * sizeof(float));
        W->dmag  = gpu_alloc(BTD);
    }
    if (cfg.mixer_mode >= 10) { W->dvnr = gpu_alloc(BTD); W->dvni = gpu_alloc(BTD); }
    if (cfg.use_geo) { W->dpsir = gpu_alloc(BTD); W->dpsii = gpu_alloc(BTD); }
    if (cfg.use_v0_skip) { W->dv0r = gpu_alloc(BTD); W->dv0i = gpu_alloc(BTD); }
    if (cfg.use_out_gate && cfg.is_cx) { W->dgr = gpu_alloc(BTD); W->dgi = gpu_alloc(BTD); }
    if (cfg.use_loc_boltz) {
        W->dloc_qrr = gpu_alloc(BTD); W->dloc_qri = gpu_alloc(BTD);
        W->dloc_krr = gpu_alloc(BTD); W->dloc_kri = gpu_alloc(BTD);
        W->loc_D    = gpu_alloc(BTH);
        if (cfg.gqa_mode > 0) W->povm_zbar = gpu_alloc(BT * (size_t)(cfg.n_heads / 2) * 4 * sizeof(float));
        if (cfg.use_dyn_gamma) {
            W->dloc_G      = gpu_alloc(BTH);
            W->dloc_dg_raw = gpu_alloc(BTH);
        }
        if (cfg.use_loc_qk) {
            W->dloc_qgr = gpu_alloc(BTD); W->dloc_qgi = gpu_alloc(BTD);
            W->dloc_kgr = gpu_alloc(BTD); W->dloc_kgi = gpu_alloc(BTD);
        }
    }
    if (cfg.gqa_mode > 0 && cfg.is_cx) {
        size_t BTD_kv = BTD / 2;
        W->dkn_kvr = gpu_alloc(BTD_kv); W->dkn_kvi = gpu_alloc(BTD_kv);
        W->dvn_kvr = gpu_alloc(BTD_kv); W->dvn_kvi = gpu_alloc(BTD_kv);
    }
    if (cfg.is_cx) {
        W->dzi = gpu_alloc(BTD); W->dz0i = gpu_alloc(BTD); W->tmpi = gpu_alloc(BTD); W->tmpi2 = gpu_alloc(BTD);
        W->dqi = gpu_alloc(BTD); W->dki = gpu_alloc(BTD); W->dvi = gpu_alloc(BTD);
        W->dqni = gpu_alloc(BTD); W->dkni = gpu_alloc(BTD);
        W->dyi = gpu_alloc(BTD); W->dyni = gpu_alloc(BTD);
        W->dui = gpu_alloc(BTF); W->dfi = gpu_alloc(BTF); W->dsi = gpu_alloc(BTF);
    }
    size_t mdim = (size_t)(cfg.ffn_dim > cfg.dim ? cfg.ffn_dim : cfg.dim);
    size_t mat_b = mdim * mdim * sizeof(float);
    W->mu_xr = gpu_alloc(mat_b); W->mu_xnr = gpu_alloc(mat_b);
    W->mu_ar = gpu_alloc(mat_b); W->mu_a2r = gpu_alloc(mat_b); W->mu_br = gpu_alloc(mat_b);
    if (cfg.is_cx) {
        W->mu_xi = gpu_alloc(mat_b); W->mu_xni = gpu_alloc(mat_b);
        W->mu_ai = gpu_alloc(mat_b); W->mu_a2i = gpu_alloc(mat_b); W->mu_bi = gpu_alloc(mat_b);
    }
    if (cfg.is_cx && cfg.mixer_mode == 14 && cfg.use_ema == 1 && (cfg.use_holo == 0 || cfg.use_holo == 2)
        && cfg.use_loc_boltz && !cfg.use_loc_qk && !cfg.use_ortho_decay && !cfg.use_house && !cfg.gqa_mode && max_T <= 1024) {
        for (int i = 0; i < 12; i++)
            if (cfg.use_holo || i < 6 || i >= 10) W->s4_buf[i] = gpu_alloc(BTD);
    }
}

static void ws_free(Workspace *W) {
    #define FR(x) do { if (x) G.cuMemFree(x); } while (0)
    FR(W->d_idx); FR(W->d_tgt); FR(W->z0_r); FR(W->z0_i); FR(W->z0_raw_r); FR(W->z0_raw_i);
    FR(W->ng_raw_r); FR(W->ng_raw_i); FR(W->dng_raw_r); FR(W->dng_raw_i);
    FR(W->ng_proj_r); FR(W->ng_proj_i); FR(W->ng_gate);
    FR(W->x1_raw_r); FR(W->x1_raw_i); FR(W->ng1_proj_r); FR(W->ng1_proj_i); FR(W->ng1_gate);
    FR(W->ng1_ret_r); FR(W->ng1_ret_i); FR(W->ng1_ret_ir);
    FR(W->ngo_raw_r); FR(W->ngo_raw_i); FR(W->ngo_proj_r); FR(W->ngo_proj_i); FR(W->ngo_gate);
    FR(W->curR_r); FR(W->curR_i); FR(W->dLr); FR(W->dLi); FR(W->dRr); FR(W->dRi);
    FR(W->lie_z0_r); FR(W->lie_z0_i); FR(W->lie_z0_ir);
    FR(W->huginn_spre_r); FR(W->huginn_spre_i); FR(W->huginn_danc_r); FR(W->huginn_danc_i);
    FR(W->huginn_qtmp_r); FR(W->huginn_qtmp_i);
    for (int k = 0; k < W->max_K; k++) { FR(W->du_skip_r[k]); FR(W->du_skip_i[k]); }
    FR(W->mtp_hr); FR(W->mtp_hi); FR(W->mtp_dhr); FR(W->mtp_dhi); FR(W->d_tgt_mtp);
    FR(W->xlast_r); FR(W->xlast_i); FR(W->dfin_r); FR(W->dfin_i);
    FR(W->fn_r); FR(W->fn_i); FR(W->fn_ir);
    FR(W->ridge.xr); FR(W->ridge.xi); FR(W->ridge.pr); FR(W->ridge.pi); FR(W->ridge.inv);
    FR(W->ridge.ur); FR(W->ridge.ui); FR(W->ridge.yr); FR(W->ridge.yi);
    FR(W->ridge.Lr); FR(W->ridge.Li); FR(W->ridge.Br); FR(W->ridge.Bi);
    FR(W->mid_ridge.xr); FR(W->mid_ridge.xi); FR(W->mid_ridge.pr); FR(W->mid_ridge.pi); FR(W->mid_ridge.inv);
    FR(W->mid_ridge.ur); FR(W->mid_ridge.ui); FR(W->mid_ridge.yr); FR(W->mid_ridge.yi);
    FR(W->mid_ridge.Lr); FR(W->mid_ridge.Li); FR(W->mid_ridge.Br); FR(W->mid_ridge.Bi);
    FR(W->logits); FR(W->dlogits); FR(W->log_r); FR(W->log_m); FR(W->dlog_r); FR(W->dlog_m); FR(W->d_loss); FR(W->d_pos_loss); FR(W->d_gnorm);
    for (int k = 0; k < W->max_K; k++) {
        FR(W->ck_L_r[k]); FR(W->ck_L_i[k]); FR(W->ck_R_r[k]); FR(W->ck_R_i[k]);
    }
    FR(W->v0_r); FR(W->v0_i); FR(W->depth_acc_r); FR(W->depth_acc_i);
    int n_step_act = W->n_step_act > 0 ? W->n_step_act : (W->grad_ckpt ? 1 : W->max_K);
    for (int k = 0; k < n_step_act; k++) {
        StepAct *a = &W->S[k];
        FR(a->in_r); FR(a->in_i); FR(a->n1_r); FR(a->n1_i); FR(a->ir1);
        FR(a->c1_r); FR(a->c1_i); FR(a->m1_r); FR(a->m1_i);
        FR(a->qr); FR(a->qi); FR(a->kr); FR(a->ki); FR(a->k_pre_r); FR(a->k_pre_i); FR(a->vr); FR(a->vi);
        FR(a->qnr); FR(a->qni); FR(a->knr); FR(a->kni); FR(a->vnr); FR(a->vni);
        FR(a->qir); FR(a->kir); FR(a->vir); FR(a->psi_r); FR(a->psi_i);
        FR(a->ctrl); FR(a->mag); FR(a->ckpt_r); FR(a->ckpt_i);
        FR(a->ema_ckpt_r); FR(a->ema_ckpt_i); FR(a->m_ckpt);
        FR(a->loc_qgr); FR(a->loc_qgi); FR(a->loc_kgr); FR(a->loc_kgi);
        FR(a->loc_qrr); FR(a->loc_qri); FR(a->loc_krr); FR(a->loc_kri);
        FR(a->loc_yr); FR(a->loc_yi); FR(a->loc_lse); FR(a->povm_st); FR(a->loc_dg_raw); FR(a->loc_G);
        FR(a->kn_kvr); FR(a->kn_kvi); FR(a->vn_kvr); FR(a->vn_kvi);
        FR(a->yr); FR(a->yi); FR(a->lse); FR(a->D_attn);
        FR(a->ynr); FR(a->yni); FR(a->yir); FR(a->gr); FR(a->gi); FR(a->og_r); FR(a->og_i);
        FR(a->dL_in_r); FR(a->dL_in_i); FR(a->dR_in_r); FR(a->dR_in_i);
        FR(a->dL_mid_r); FR(a->dL_mid_i); FR(a->dR_mid_r); FR(a->dR_mid_i);
        FR(a->y_mix_r); FR(a->y_mix_i); FR(a->y_ffn_r); FR(a->y_ffn_i);
        FR(a->mid_r); FR(a->mid_i); FR(a->n2_r); FR(a->n2_i); FR(a->ir2); FR(a->fc_r); FR(a->fc_i); FR(a->fm_r); FR(a->fm_i);
        FR(a->u_r); FR(a->u_i); FR(a->v_r); FR(a->v_i); FR(a->s_r); FR(a->s_i);
        FR(a->pre_ret_r); FR(a->pre_ret_i); FR(a->ret_ir);
    }
    FR(W->dzr); FR(W->dzi); FR(W->dz0r); FR(W->dz0i); FR(W->tmpr); FR(W->tmpi); FR(W->tmpr2); FR(W->tmpi2);
    FR(W->dqr); FR(W->dqi); FR(W->dkr); FR(W->dki); FR(W->dvr); FR(W->dvi);
    FR(W->dqnr); FR(W->dqni); FR(W->dknr); FR(W->dkni); FR(W->dvnr); FR(W->dvni); FR(W->dpsir); FR(W->dpsii);
    FR(W->dv0r); FR(W->dv0i); FR(W->dgr); FR(W->dgi);
    FR(W->dloc_qgr); FR(W->dloc_qgi); FR(W->dloc_kgr); FR(W->dloc_kgi);
    FR(W->dloc_qrr); FR(W->dloc_qri); FR(W->dloc_krr); FR(W->dloc_kri); FR(W->loc_D); FR(W->povm_zbar);
    FR(W->dloc_G); FR(W->dloc_dg_raw);
    FR(W->dkn_kvr); FR(W->dkn_kvi); FR(W->dvn_kvr); FR(W->dvn_kvi);
    FR(W->dyr); FR(W->dyi); FR(W->dynr); FR(W->dyni); FR(W->dctrl); FR(W->dmag);
    FR(W->dur); FR(W->dui); FR(W->dfr); FR(W->dfi); FR(W->dsr); FR(W->dsi);
    FR(W->mu_xr); FR(W->mu_xi); FR(W->mu_xnr); FR(W->mu_xni);
    FR(W->mu_ar); FR(W->mu_ai); FR(W->mu_a2r); FR(W->mu_a2i); FR(W->mu_br); FR(W->mu_bi);
    for (int i = 0; i < 12; i++) FR(W->s4_buf[i]);
    #undef FR
}

/* -------------------------------------------------------------------------
   Forward and Backward passes (all 11 arms!)
   ------------------------------------------------------------------------- */

static int g_prof = 0;
static double P_ms[20];
#define PROF_SYNC(i, stmt) do { \
    if (g_prof) { CU_CHK(G.cuCtxSynchronize()); double _t0 = now_sec(); stmt; CU_CHK(G.cuCtxSynchronize()); P_ms[i] += (now_sec() - _t0) * 1e3; } \
    else { stmt; } \
} while (0)

static void model_layer_forward(Model *M, Workspace *W, int B, int T, int K_steps, int k, int save_ckpt,
                                float h_step, float h_inj,
                                CUdeviceptr inL_r, CUdeviceptr inL_i,
                                CUdeviceptr inR_r, CUdeviceptr inR_i,
                                StepAct *s,
                                CUdeviceptr *outL_r, CUdeviceptr *outL_i) {
    ModelCfg cfg = M->cfg;
    int BT = B * T, D = cfg.dim, H = cfg.n_heads, F = cfg.ffn_dim;
    int norm_blk = (D <= 128) ? 128 : 256;
    int l = cfg.looped ? 0 : (k % cfg.n_layers);
    LayerOff *o = &M->L[l];
    CUdeviceptr cur_r = inL_r, cur_i = inL_i;

        if (cfg.use_dirac_hc && cfg.is_cx) {
            int nBTD_k = BT * D;
            CU_CHK(G.cuMemcpyDtoD(s->dL_in_r, inL_r, (size_t)nBTD_k * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(s->dL_in_i, inL_i, (size_t)nBTD_k * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(s->dR_in_r, inR_r, (size_t)nBTD_k * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(s->dR_in_i, inR_i, (size_t)nBTD_k * sizeof(float)));
            CUdeviceptr dm = ptr_off(M->p, o->dirac_m);
            void *adr[] = {&s->dL_in_r, &s->dL_in_i, &s->dR_in_r, &s->dR_in_i, &dm, &s->in_r, &s->in_i, &nBTD_k};
            launch1d(K.dirac_read_fwd, nBTD_k, 256, adr);
        } else {
            CU_CHK(G.cuMemcpyDtoD(s->in_r, inL_r, (size_t)BT * D * sizeof(float)));
            if (cfg.is_cx) CU_CHK(G.cuMemcpyDtoD(s->in_i, inL_i, (size_t)BT * D * sizeof(float)));
        }
        /* V3-2: Complex U-Net encoder-decoder skip connection: x_k += (a_k + i b_k) * x_{K-1-k} */
        if (cfg.use_unet_skip && cfg.is_cx && k >= K_steps / 2) {
            int p = K_steps - 1 - k;
            int nBTD_u = BT * D;
            CUdeviceptr uar = ptr_off(M->p, M->unet_ar + (size_t)k);
            CUdeviceptr uai = ptr_off(M->p, M->unet_ai + (size_t)k);
            void *au[] = {&s->in_r, &s->in_i, &W->S[p].in_r, &W->S[p].in_i, &uar, &uai, &nBTD_u};
            launch1d(K.cx_add_complex_scaled, nBTD_u, 256, au);
        }

        /* Norm 1 (bypassed when single-sphere Spin+(2D,1) keeps s->in strictly on radius R_S) */
        CUdeviceptr n1_src_r = s->n1_r, n1_src_i = s->n1_i;
        if (cfg.use_spin_bilin) {
            n1_src_r = s->in_r; n1_src_i = s->in_i;
        } else {
            CUdeviceptr nw1 = ptr_off(M->p, o->norm1);
            if (!cfg.is_cx) {
                void *a[] = {&s->in_r, &nw1, &s->n1_r, &s->ir1, &BT, &D};
                launch_grid(K.rmsnorm_fwd, BT, 1, norm_blk, a);
            } else {
                void *a[] = {&s->in_r, &s->in_i, &nw1, &s->n1_r, &s->n1_i, &s->ir1, &BT, &D};
                launch_grid(K.cx_rmsnorm_fwd, BT, 1, norm_blk, a);
            }
        }

        /* Optional 4/8/16-tap U(1)-equivariant complex causal wave-conv (+ V2-3 Kerr bilinear wavepacket) */
        CUdeviceptr m1r = n1_src_r, m1i = n1_src_i;
        if (cfg.use_conv4 && cfg.is_cx) {
            CUdeviceptr cr = ptr_off(M->p, o->conv_r), ci = ptr_off(M->p, o->conv_i);
            void *ac[] = {&n1_src_r, &n1_src_i, &cr, &ci, &s->c1_r, &s->c1_i, &B, &T, &D};
            CUfunction fn_conv = (cfg.use_conv4 == 16) ? K.cx_conv16_fwd : ((cfg.use_conv4 == 8) ? K.cx_conv8_fwd : K.cx_conv4_fwd);
            launch1d(fn_conv, BT * D, 256, ac);
            if (cfg.use_bilin_wave) {
                CUdeviceptr bar = ptr_off(M->p, o->bilin_ar), bai = ptr_off(M->p, o->bilin_ai);
                CUdeviceptr bbr = ptr_off(M->p, o->bilin_br), bbi = ptr_off(M->p, o->bilin_bi);
                void *abw[] = {&n1_src_r, &n1_src_i, &s->c1_r, &s->c1_i, &bar, &bai, &bbr, &bbi, &s->m1_r, &s->m1_i, &BT, &D};
                launch1d(K.cx_bilin_wave_fwd, BT * D, 256, abw);
                m1r = s->m1_r; m1i = s->m1_i;
            } else {
                m1r = s->c1_r; m1i = s->c1_i;
            }
        }

        /* Q, K, V projections */
        if (!cfg.is_cx) {
            gpu_gemm(0, 1, BT, D, D, 1.0f, m1r, ptr_off(M->p, o->wqr), 0.0f, s->qr);
            gpu_gemm(0, 1, BT, D, D, 1.0f, m1r, ptr_off(M->p, o->wkr), 0.0f, s->kr);
            gpu_gemm(0, 1, BT, D, D, 1.0f, m1r, ptr_off(M->p, o->wvr), 0.0f, s->vr);
        } else {
            int D_kv = (cfg.gqa_mode > 0) ? (D / 2) : D;
            gpu_cx_linear_fwd(BT, D, D, m1r, m1i, ptr_off(M->p, o->wqr), ptr_off(M->p, o->wqi), s->qr, s->qi);
            if (cfg.use_kshift) {
                v2_cx_linear_fwd_rx(BT, D_kv, D, m1r, m1i, ptr_off(M->p, o->wkr), ptr_off(M->p, o->wki), s->k_pre_r, s->k_pre_i, 1);
                CUdeviceptr ksr = ptr_off(M->p, o->kshift_r), ksi = ptr_off(M->p, o->kshift_i);
                void *aks[] = {&s->k_pre_r, &s->k_pre_i, &ksr, &ksi, &s->kr, &s->ki, &B, &T, &D_kv};
                launch1d(K.cx_kshift4_fwd, BT * D_kv, 256, aks);
            } else {
                v2_cx_linear_fwd_rx(BT, D_kv, D, m1r, m1i, ptr_off(M->p, o->wkr), ptr_off(M->p, o->wki), s->kr, s->ki, 1);
            }
            v2_cx_linear_fwd_rx(BT, D_kv, D, m1r, m1i, ptr_off(M->p, o->wvr), ptr_off(M->p, o->wvi), s->vr, s->vi, 1);
            if (cfg.use_v0_skip && k == 0 && W->grad_ckpt) {
                CU_CHK(G.cuMemcpyDtoD(W->v0_r, s->vr, (size_t)BT * D_kv * sizeof(float)));
                CU_CHK(G.cuMemcpyDtoD(W->v0_i, s->vi, (size_t)BT * D_kv * sizeof(float)));
            } else if (cfg.use_v0_skip && k >= 1) {
                CUdeviceptr vlam = ptr_off(M->p, o->vlam);
                CUdeviceptr v0r = W->grad_ckpt ? W->v0_r : W->S[0].vr;
                CUdeviceptr v0i = W->grad_ckpt ? W->v0_i : W->S[0].vi;
                int nV = BT * D_kv;
                void *av0[] = {&v0r, &v0i, &s->vr, &s->vi, &vlam, &nV};
                launch1d(K.v0_blend_fwd, nV, 256, av0);
            }
        }

        /* Mixer */
        int BTH = BT * H;
        if (cfg.mixer_mode == 0) {
            /* Standard RoPE + QK-RMSNorm + Causal Softmax Attention */
            CUdeviceptr qw = ptr_off(M->p, o->q_norm), kw = ptr_off(M->p, o->k_norm);
            void *aq[] = {&s->qr, &qw, &s->qnr, &s->qir, &B, &T, &H};
            void *ak[] = {&s->kr, &kw, &s->knr, &s->kir, &B, &T, &H};
            launch_grid(K.rope_qknorm_fwd, BTH, 1, ROPE_DH, aq);
            launch_grid(K.rope_qknorm_fwd, BTH, 1, ROPE_DH, ak);
            void *aa[] = {&s->qnr, &s->knr, &s->vr, &s->yr, &s->lse, &B, &T, &H};
            launch_grid(K.causal_attn_fwd, BTH, 1, ROPE_DH, aa);
            /* Output projection -> tmpr */
            gpu_gemm(0, 1, BT, D, D, 1.0f, s->yr, ptr_off(M->p, o->wor), 0.0f, W->tmpr);
        } else if (!cfg.is_cx) {
            /* Real associative: lin_real (mode=0) or lin_gamma (mode=1) */
            void *aq[] = {&s->qr, &s->qnr, &s->qir, &BT, &H};
            void *ak[] = {&s->kr, &s->knr, &s->kir, &BT, &H};
            launch_grid(K.real_head_unitnorm_fwd, BTH, 1, DH, aq);
            launch_grid(K.real_head_unitnorm_fwd, BTH, 1, DH, ak);
            CUdeviceptr rg = (cfg.mixer_mode == 2) ? ptr_off(M->p, o->raw_gamma) : 0;
            CUdeviceptr nullp = 0;
            CUdeviceptr ck = save_ckpt ? s->ckpt_r : 0;
            int km = (cfg.mixer_mode == 2) ? 1 : 0;
            void *al[] = {&s->qnr, &nullp, &s->knr, &nullp, &s->vr, &nullp, &rg, &nullp, &s->yr, &nullp, &ck, &nullp, &B, &T, &H, &km};
            launch_grid(K.loxo_diag_fwd, B, H, DH * DH, al);
            CUdeviceptr hn = ptr_off(M->p, o->head_norm);
            void *ah[] = {&s->yr, &hn, &s->ynr, &s->yir, &BT, &H};
            launch_grid(K.real_head_rmsnorm_fwd, BTH, 1, DH, ah);
            gpu_gemm(0, 1, BT, D, D, 1.0f, s->ynr, ptr_off(M->p, o->wor), 0.0f, W->tmpr);
        } else {
            /* Complex Q/K unit-norm (DH=16 or DH32=32, optional U(1)-equivariant Spinor Sharpness) */
            int is_r32 = (cfg.mixer_mode == 9 || cfg.mixer_mode == 14);
            int H_kv = (cfg.gqa_mode > 0) ? (H / 2) : H;
            int BTH_kv = BT * H_kv;
            CUdeviceptr kn_dst_r = (cfg.gqa_mode > 0) ? s->kn_kvr : s->knr;
            CUdeviceptr kn_dst_i = (cfg.gqa_mode > 0) ? s->kn_kvi : s->kni;
            if (is_r32 && cfg.use_sharp) {
                CUdeviceptr qs = ptr_off(M->p, o->q_sharp), ks = ptr_off(M->p, o->k_sharp);
                void *aq[] = {&s->qr, &s->qi, &qs, &s->qnr, &s->qni, &s->qir, &BT, &H};
                void *ak[] = {&s->kr, &s->ki, &ks, &kn_dst_r, &kn_dst_i, &s->kir, &BT, &H_kv};
                launch_grid(K.cx_head32_sharp_unitnorm_fwd, BTH, 1, DH32, aq);
                launch_grid(K.cx_head32_sharp_unitnorm_fwd, BTH_kv, 1, DH32, ak);
            } else {
                void *aq[] = {&s->qr, &s->qi, &s->qnr, &s->qni, &s->qir, &BT, &H};
                void *ak[] = {&s->kr, &s->ki, &kn_dst_r, &kn_dst_i, &s->kir, &BT, &H_kv};
                launch_grid(is_r32 ? K.cx_head32_unitnorm_fwd : K.cx_head_unitnorm_fwd, BTH, 1, is_r32 ? DH32 : DH, aq);
                launch_grid(is_r32 ? K.cx_head32_unitnorm_fwd : K.cx_head_unitnorm_fwd, BTH_kv, 1, is_r32 ? DH32 : DH, ak);
            }
            if (cfg.gqa_mode > 0) {
                int chiral = (cfg.gqa_mode == 2);
                void *axk[] = {&s->kn_kvr, &s->kn_kvi, &s->knr, &s->kni, &BT, &H_kv, &chiral};
                launch1d(K.cx_gqa2_expand_fwd, BTH_kv * DH32, 256, axk);
            }

            CUdeviceptr ckr = save_ckpt ? s->ckpt_r : 0;
            CUdeviceptr cki = save_ckpt ? s->ckpt_i : 0;
            if (cfg.mixer_mode == 3 || cfg.mixer_mode == 4) {
                CUdeviceptr rg = (cfg.mixer_mode == 4) ? ptr_off(M->p, o->raw_gamma) : 0;
                CUdeviceptr om = ptr_off(M->p, o->omega);
                int km = (cfg.mixer_mode == 4) ? 3 : 2;
                void *al[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vr, &s->vi, &rg, &om, &s->yr, &s->yi, &ckr, &cki, &B, &T, &H, &km};
                launch_grid(K.loxo_diag_fwd, B, H, DH * DH, al);
            } else if (cfg.mixer_mode == 5) {
                void *al[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vr, &s->vi, &M->sl2c_Rr[l], &M->sl2c_Ri[l], &s->yr, &s->yi, &ckr, &cki, &B, &T, &H};
                launch_grid(K.loxo_sl2c_fwd, B, H, DH * DH, al);
            } else if (cfg.mixer_mode == 9) {
                void *al[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vr, &s->vi, &M->sl2c_Rr[l], &M->sl2c_Ri[l], &s->yr, &s->yi, &ckr, &cki, &B, &T, &H};
                launch_grid(K.loxo_sl2c_r32_fwd, B, H, 256, al);
            } else if (cfg.mixer_mode == 6 || cfg.mixer_mode == 7 || cfg.mixer_mode == 8) {
                int nmag = BT * D;
                void *am[] = {&m1r, &m1i, &s->mag, &nmag};
                launch1d(K.cx_mag_fwd, nmag, 256, am);
                int Cc = (cfg.mixer_mode == 8) ? (7 * H) : (3 * H);
                gpu_gemm(0, 1, BT, Cc, D, 1.0f, s->mag, ptr_off(M->p, o->ctrl_w), 0.0f, s->ctrl);
                CUdeviceptr cb = ptr_off(M->p, o->ctrl_b);
                void *ab[] = {&s->ctrl, &cb, &BT, &Cc};
                launch1d(K.add_row_bias, BT * Cc, 256, ab);
                if (cfg.mixer_mode == 6) {
                    void *al[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vr, &s->vi, &s->ctrl, &s->yr, &s->yi, &ckr, &cki, &B, &T, &H};
                    launch_grid(K.loxo_delta_fwd, B, H, DH * DH, al);
                } else if (cfg.mixer_mode == 7) {
                    void *al[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vr, &s->vi, &M->sl2c_Rr[l], &M->sl2c_Ri[l], &s->ctrl, &s->yr, &s->yi, &ckr, &cki, &B, &T, &H};
                    launch_grid(K.loxo_sl2c_delta_fwd, B, H, DH * DH, al);
                } else {
                    CUdeviceptr u0 = ptr_off(M->p, o->omega), b0 = ptr_off(M->p, o->eta), rg0 = ptr_off(M->p, o->raw_gamma);
                    void *al[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vr, &s->vi, &u0, &b0, &rg0, &s->ctrl, &s->yr, &s->yi, &ckr, &cki, &B, &T, &H};
                    launch_grid(K.loxo_sl2c_dyn_fwd, B, H, DH * DH, al);
                }
            } else if (cfg.mixer_mode >= 10) {
                /* Unit-norm V as well (exact S^{2Dh-1} projectors for ||A_t||_op <= 1!) */
                CUdeviceptr vn_dst_r = (cfg.gqa_mode > 0) ? s->vn_kvr : s->vnr;
                CUdeviceptr vn_dst_i = (cfg.gqa_mode > 0) ? s->vn_kvi : s->vni;
                void *av[] = {&s->vr, &s->vi, &vn_dst_r, &vn_dst_i, &s->vir, &BT, &H_kv};
                launch_grid(is_r32 ? K.cx_head32_unitnorm_fwd : K.cx_head_unitnorm_fwd, BTH_kv, 1, is_r32 ? DH32 : DH, av);
                if (cfg.gqa_mode > 0) {
                    int chiral = (cfg.gqa_mode == 2);
                    void *axv[] = {&s->vn_kvr, &s->vn_kvi, &s->vnr, &s->vni, &BT, &H_kv, &chiral};
                    launch1d(K.cx_gqa2_expand_fwd, BTH_kv * DH32, 256, axv);
                }
                /* Write-gate s_t (+ optional Householder beta_t or V2-8 scope-flush decay lam_t) */
                int nctrl = (cfg.use_house || cfg.use_ortho_decay) ? (2 * H) : H;
                if (cfg.phase_gate) {
                    gpu_gemm(0, 1, BT, nctrl, D, 1.0f, m1r, ptr_off(M->p, o->ctrl_w),  0.0f, s->ctrl);
                    gpu_gemm(0, 1, BT, nctrl, D, 1.0f, m1i, ptr_off(M->p, o->ctrl_wi), 1.0f, s->ctrl);
                } else {
                    int nmag = BT * D;
                    void *am[] = {&m1r, &m1i, &s->mag, &nmag};
                    launch1d(K.cx_mag_fwd, nmag, 256, am);
                    gpu_gemm(0, 1, BT, nctrl, D, 1.0f, s->mag, ptr_off(M->p, o->ctrl_w), 0.0f, s->ctrl);
                }
                CUdeviceptr cb = ptr_off(M->p, o->ctrl_b);
                void *ab[] = {&s->ctrl, &cb, &BT, &nctrl};
                launch1d(K.add_row_bias, BT * nctrl, 256, ab);

                CUdeviceptr q_use_r = s->qnr, q_use_i = s->qni;
                if (cfg.use_geo) {
                    CUdeviceptr gp = ptr_off(M->p, o->geo_pole), gg = ptr_off(M->p, o->geo_gamma);
                    void *ag[] = {&s->qnr, &s->qni, &gp, &gg, &s->psi_r, &s->psi_i, &BT, &H};
                    launch_grid(is_r32 ? K.geodesic_exp64_fwd : K.geodesic_exp_fwd, BTH, 1, 32, ag);
                    q_use_r = s->psi_r; q_use_i = s->psi_i;
                }
                int use_rot = cfg.ortho_rot;
                CUdeviceptr Rr = (use_rot > 0) ? M->sl2c_Rr[l] : 0;
                CUdeviceptr Ri = (use_rot > 0) ? M->sl2c_Ri[l] : 0;
                int use_4s = (!g_prof && !g_no_4s && is_r32 && W->s4_buf[0] != 0
                              && cfg.use_ema == 1 && (cfg.use_holo == 0 || cfg.use_holo == 2) && cfg.use_loc_boltz
                              && !cfg.use_loc_qk && !cfg.use_ortho_decay && !cfg.use_house && !cfg.gqa_mode);
                if (use_4s) {
                    ensure_4s();
                    CUdeviceptr lom = ptr_off(M->p, o->loc_omega);
                    CUdeviceptr lbe = ptr_off(M->p, o->loc_beta), lga = ptr_off(M->p, o->loc_gamma), lgn = ptr_off(M->p, o->loc_gain);
                    void *arot[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &lom,
                                    &s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &B, &T, &H};
                    launch1d(K.cx_loc_rot32_fwd, BT * D, 256, arot);
                    CUdeviceptr G_ptr = 0;
                    if (cfg.use_dyn_gamma) {
                        gpu_gemm(0, 1, BT, H, D, 1.0f, m1r, ptr_off(M->p, o->loc_dg_wr), 0.0f, s->loc_dg_raw);
                        gpu_gemm(0, 1, BT, H, D, 1.0f, m1i, ptr_off(M->p, o->loc_dg_wi), 1.0f, s->loc_dg_raw);
                        CUdeviceptr dgb = ptr_off(M->p, o->loc_dg_b);
                        void *ab_dg[] = {&s->loc_dg_raw, &dgb, &BT, &H};
                        launch1d(K.add_row_bias, BT * H, 256, ab_dg);
                        void *acs[] = {&s->loc_dg_raw, &s->loc_G, &B, &T, &H};
                        launch_grid(K.cumsum_bth_fwd, B, H, 1, acs);
                        G_ptr = s->loc_G;
                    }
                    CU_CHK(g_cuEventRecord(g_ev_pre, NULL));
                    CU_CHK(g_cuStreamWaitEvent(g_s_ortho, g_ev_pre, 0u));
                    CU_CHK(g_cuStreamWaitEvent(g_s_ema,   g_ev_pre, 0u));
                    if (cfg.use_holo) CU_CHK(g_cuStreamWaitEvent(g_s_holo,  g_ev_pre, 0u));
                    CU_CHK(g_cuStreamWaitEvent(g_s_loc,   g_ev_pre, 0u));

                    /* Stream 1: Comp 1 Orthogonal Overwrite -> s->yr, s->yi */
                    void *ao[] = {&q_use_r, &q_use_i, &s->knr, &s->kni, &s->vnr, &s->vni,
                                  &Rr, &Ri, &s->ctrl, &s->yr, &s->yi, &ckr, &cki, &B, &T, &H, &use_rot};
                    launch_grid_s(K.loxo_ortho_r32_fwd, B, H, 256, ao, g_s_ortho);
                    CU_CHK(g_cuEventRecord(g_ev_ortho, g_s_ortho));

                    /* Stream 2: Comp 3 Boltzmann EMA-32 -> s4_buf[0], s4_buf[1] */
                    size_t nBTD_s = (size_t)BT * D;
                    gpu_zero_s(W->s4_buf[0], nBTD_s, g_s_ema);
                    gpu_zero_s(W->s4_buf[1], nBTD_s, g_s_ema);
                    CUdeviceptr ezr = ptr_off(M->p, o->ema_zr), ezi = ptr_off(M->p, o->ema_zi);
                    CUdeviceptr eal = ptr_off(M->p, o->ema_alpha), ebe = ptr_off(M->p, o->ema_beta), egn = ptr_off(M->p, o->ema_gain);
                    CUdeviceptr eckr = save_ckpt ? s->ema_ckpt_r : 0, ecki = save_ckpt ? s->ema_ckpt_i : 0;
                    void *ae[] = {&s->qnr, &s->qni, &s->vnr, &s->vni, &ezr, &ezi, &eal, &ebe, &egn,
                                  &W->s4_buf[0], &W->s4_buf[1], &eckr, &ecki, &B, &T, &H};
                    launch_grid_s(K.cx_boltz_ema32_fwd, B, H, EMA_M * DH32, ae, g_s_ema);
                    CU_CHK(g_cuEventRecord(g_ev_ema, g_s_ema));

                    if (cfg.use_holo) {
                        /* Stream 3: Comp 2 Cayley SO(64) Holonomy -> s4_buf[2], s4_buf[3] */
                        gpu_zero_s(W->s4_buf[2], nBTD_s, g_s_holo);
                        gpu_zero_s(W->s4_buf[3], nBTD_s, g_s_holo);
                        CUdeviceptr rc = ptr_off(M->p, o->bessel_c), rr = ptr_off(M->p, o->bessel_r);
                        CUdeviceptr cg = ptr_off(M->p, o->bessel_cgain);
                        CUdeviceptr sp = ptr_off(M->p, o->s_pole), hgn = ptr_off(M->p, o->holo_gain);
                        CUdeviceptr mck = save_ckpt ? s->m_ckpt : 0;
                        void *ahc[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vnr, &s->vni,
                                       &ezr, &ezi, &M->bessel_K[l], &rc, &rr, &cg, &sp, &hgn,
                                       &W->s4_buf[2], &W->s4_buf[3], &mck, &B, &T, &H};
                        launch_grid_s(K.holo_cayley_dyn64_fwd, B, H, 32, ahc, g_s_holo);
                        CU_CHK(g_cuEventRecord(g_ev_holo, g_s_holo));
                    }

                    /* Stream 4: Comp 4 Flash-Boltzmann TC -> s4_buf[4], s4_buf[5] */
                    gpu_zero_s(W->s4_buf[4], nBTD_s, g_s_loc);
                    gpu_zero_s(W->s4_buf[5], nBTD_s, g_s_loc);
                    int lw = (cfg.loc_w > 0) ? cfg.loc_w : 256;
                    CUdeviceptr lsk = cfg.use_gsink ? ptr_off(M->p, o->loc_sink) : 0;
                    void *alb[] = {&s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &s->vnr, &s->vni,
                                   &G_ptr, &lbe, &lga, &lgn, &lsk, &W->s4_buf[4], &W->s4_buf[5], &s->loc_yr, &s->loc_yi, &s->loc_lse, &B, &T, &H, &lw, &g_surv_tau};
                    if (cfg.use_phase_boltz == 2) {
                        launch_grid_s(g_use_ref_boltz ? K.cx_hphase_boltz32_fwd : K.cx_hphase_boltz32_tc_fwd,
                                      B * ((T + (g_use_ref_boltz ? 7 : 63)) / (g_use_ref_boltz ? 8 : 64)), H, g_use_ref_boltz ? 256 : 128, alb, g_s_loc);
                    } else if (cfg.use_phase_boltz == 1) {
                        launch_grid_s(g_use_ref_boltz ? K.cx_phase_boltz32_fwd : K.cx_phase_boltz32_tc_fwd,
                                      B * ((T + (g_use_ref_boltz ? 7 : 63)) / (g_use_ref_boltz ? 8 : 64)), H, g_use_ref_boltz ? 256 : 128, alb, g_s_loc);
                    } else {
                        CUfunction fl = g_use_ref_boltz ? K.cx_loc_boltz32_fwd : ((g_surv_tau > -1.5f) ? K.cx_loc_boltz32_surv_tc_fwd : K.cx_loc_boltz32_tc_fwd);
                        launch_grid_s(fl, B * ((T + (g_use_ref_boltz ? 7 : 63)) / (g_use_ref_boltz ? 8 : 64)), H, g_use_ref_boltz ? 256 : 128, alb, g_s_loc);
                    }
                    CU_CHK(g_cuEventRecord(g_ev_loc, g_s_loc));

                    CU_CHK(g_cuStreamWaitEvent(NULL, g_ev_ortho, 0u));
                    CU_CHK(g_cuStreamWaitEvent(NULL, g_ev_ema,   0u));
                    if (cfg.use_holo) CU_CHK(g_cuStreamWaitEvent(NULL, g_ev_holo,  0u));
                    CU_CHK(g_cuStreamWaitEvent(NULL, g_ev_loc,   0u));
                    int nBTD_red = BT * D;
                    if (cfg.use_holo) {
                        void *ar3[] = {&s->yr, &W->s4_buf[0], &W->s4_buf[2], &W->s4_buf[4], &nBTD_red};
                        void *ai3[] = {&s->yi, &W->s4_buf[1], &W->s4_buf[3], &W->s4_buf[5], &nBTD_red};
                        launch1d(K.add3_inplace, nBTD_red, 256, ar3);
                        launch1d(K.add3_inplace, nBTD_red, 256, ai3);
                    } else {
                        void *ar[] = {&s->yr, &W->s4_buf[0], &W->s4_buf[4], &nBTD_red};
                        void *ai[] = {&s->yi, &W->s4_buf[1], &W->s4_buf[5], &nBTD_red};
                        launch1d(K.add2_inplace, nBTD_red, 256, ar);
                        launch1d(K.add2_inplace, nBTD_red, 256, ai);
                    }
                } else {
                void *ao[] = {&q_use_r, &q_use_i, &s->knr, &s->kni, &s->vnr, &s->vni,
                              &Rr, &Ri, &s->ctrl, &s->yr, &s->yi, &ckr, &cki, &B, &T, &H, &use_rot};
                CUfunction fn_ortho_f = is_r32 ? (cfg.use_ortho_decay ? K.loxo_ortho_r32_decay_fwd
                                                : (cfg.use_house ? K.loxo_ortho_r32_house_fwd : K.loxo_ortho_r32_fwd))
                                               : K.loxo_ortho_fwd;
                PROF_SYNC(0, launch_grid(fn_ortho_f, B, H, 256, ao));

                if (cfg.use_ema == 2) {
                    CUdeviceptr ezr = ptr_off(M->p, o->ema_zr), ezi = ptr_off(M->p, o->ema_zi);
                    CUdeviceptr eal = ptr_off(M->p, o->ema_alpha), ebe = ptr_off(M->p, o->ema_beta), ebw = ptr_off(M->p, o->ema_bw), egn = ptr_off(M->p, o->ema_gain);
                    CUdeviceptr eckr = save_ckpt ? s->ema_ckpt_r : 0;
                    CUdeviceptr ecki = save_ckpt ? s->ema_ckpt_i : 0;
                    void *ae[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vnr, &s->vni, &ezr, &ezi, &eal, &ebe, &ebw, &egn,
                                  &s->yr, &s->yi, &eckr, &ecki, &B, &T, &H};
                    PROF_SYNC(1, launch_grid(K.cx_kema32_fwd, B, H, EMA_M * DH32, ae));
                } else if (cfg.use_ema) {
                    CUdeviceptr ezr = ptr_off(M->p, o->ema_zr), ezi = ptr_off(M->p, o->ema_zi);
                    CUdeviceptr eal = ptr_off(M->p, o->ema_alpha), ebe = ptr_off(M->p, o->ema_beta), egn = ptr_off(M->p, o->ema_gain);
                    CUdeviceptr eckr = save_ckpt ? s->ema_ckpt_r : 0;
                    CUdeviceptr ecki = save_ckpt ? s->ema_ckpt_i : 0;
                    void *ae[] = {&s->qnr, &s->qni, &s->vnr, &s->vni, &ezr, &ezi, &eal, &ebe, &egn,
                                  &s->yr, &s->yi, &eckr, &ecki, &B, &T, &H};
                    PROF_SYNC(1, launch_grid(is_r32 ? K.cx_boltz_ema32_fwd : K.cx_boltz_ema_fwd, B, H, EMA_M * (is_r32 ? DH32 : DH), ae));
                }
                if (cfg.use_holo == 1) {
                    CUdeviceptr ezr = ptr_off(M->p, o->ema_zr), ezi = ptr_off(M->p, o->ema_zi);
                    CUdeviceptr sp = ptr_off(M->p, o->s_pole), hgn = ptr_off(M->p, o->holo_gain);
                    CUdeviceptr mck = save_ckpt ? s->m_ckpt : 0;
                    void *ahc[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vnr, &s->vni,
                                   &ezr, &ezi, &M->bessel_K[l], &sp, &hgn, &s->yr, &s->yi, &mck, &B, &T, &H};
                    PROF_SYNC(2, launch_grid(K.holo_cayley_fwd, B, H, 32, ahc));
                } else if (cfg.use_holo == 2) {
                    CUdeviceptr ezr = ptr_off(M->p, o->ema_zr), ezi = ptr_off(M->p, o->ema_zi);
                    CUdeviceptr rc = ptr_off(M->p, o->bessel_c), rr = ptr_off(M->p, o->bessel_r);
                    CUdeviceptr cg = ptr_off(M->p, o->bessel_cgain);
                    CUdeviceptr sp = ptr_off(M->p, o->s_pole), hgn = ptr_off(M->p, o->holo_gain);
                    CUdeviceptr mck = save_ckpt ? s->m_ckpt : 0;
                    void *ahc[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vnr, &s->vni,
                                   &ezr, &ezi, &M->bessel_K[l], &rc, &rr, &cg, &sp, &hgn,
                                   &s->yr, &s->yi, &mck, &B, &T, &H};
                    PROF_SYNC(2, launch_grid(is_r32 ? K.holo_cayley_dyn64_fwd : K.holo_cayley_dyn_fwd, B, H, 32, ahc));
                }
                if (cfg.use_loc_boltz) {
                    CUdeviceptr lom = ptr_off(M->p, o->loc_omega);
                    CUdeviceptr lbe = ptr_off(M->p, o->loc_beta), lga = ptr_off(M->p, o->loc_gamma), lgn = ptr_off(M->p, o->loc_gain);
                    CUdeviceptr lq_in_r = s->qnr, lq_in_i = s->qni, lk_in_r = s->knr, lk_in_i = s->kni;
                    if (cfg.use_loc_qk) {
                        CUdeviceptr uqr = ptr_off(M->p, o->loc_uqr), uqi = ptr_off(M->p, o->loc_uqi);
                        CUdeviceptr ukr = ptr_off(M->p, o->loc_ukr), uki = ptr_off(M->p, o->loc_uki);
                        void *agq[] = {&s->qnr, &s->qni, &uqr, &uqi, &s->loc_qgr, &s->loc_qgi, &BT, &H};
                        void *agk[] = {&s->knr, &s->kni, &ukr, &uki, &s->loc_kgr, &s->loc_kgi, &BT, &H};
                        launch_grid(K.cx_head32_gauge_fwd, (BT + 63) / 64, H, 256, agq);
                        launch_grid(K.cx_head32_gauge_fwd, (BT + 63) / 64, H, 256, agk);
                        lq_in_r = s->loc_qgr; lq_in_i = s->loc_qgi;
                        lk_in_r = s->loc_kgr; lk_in_i = s->loc_kgi;
                    }
                    void *arot[] = {&lq_in_r, &lq_in_i, &lk_in_r, &lk_in_i, &lom,
                                    &s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &B, &T, &H};
                    PROF_SYNC(3, launch1d(cfg.gqa_mode > 0 ? K.cx_loc_rot32_gqa_fwd : K.cx_loc_rot32_fwd, BT * D, 256, arot));
                    CUdeviceptr G_ptr = 0;
                    if (cfg.use_dyn_gamma) {
                        gpu_gemm(0, 1, BT, H_kv, D, 1.0f, m1r, ptr_off(M->p, o->loc_dg_wr), 0.0f, s->loc_dg_raw);
                        gpu_gemm(0, 1, BT, H_kv, D, 1.0f, m1i, ptr_off(M->p, o->loc_dg_wi), 1.0f, s->loc_dg_raw);
                        CUdeviceptr dgb = ptr_off(M->p, o->loc_dg_b);
                        void *ab_dg[] = {&s->loc_dg_raw, &dgb, &BT, &H_kv};
                        launch1d(K.add_row_bias, BT * H_kv, 256, ab_dg);
                        void *acs[] = {&s->loc_dg_raw, &s->loc_G, &B, &T, &H_kv};
                        launch_grid(K.cumsum_bth_fwd, B, H_kv, 1, acs);
                        G_ptr = s->loc_G;
                    }
                    int lw = (cfg.loc_w > 0) ? cfg.loc_w : 256;
                    CUdeviceptr lsk = cfg.use_gsink ? ptr_off(M->p, o->loc_sink) : 0;
                    if (cfg.gqa_mode > 0) {
                        CUdeviceptr pkx = ptr_off(M->p, o->povm_kx), pky = ptr_off(M->p, o->povm_ky);
                        void *apv[] = {&s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &s->vnr, &s->vni,
                                       &G_ptr, &lbe, &lga, &lgn, &lsk, &pkx, &pky,
                                       &s->yr, &s->yi, &s->loc_yr, &s->loc_yi, &s->povm_st, &B, &T, &H, &lw};
                        PROF_SYNC(4, launch_grid(K.cx_povm_boltz32_fwd, B * ((T + 7) / 8), H_kv, 256, apv));
                    } else {
                        void *alb[] = {&s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &s->vnr, &s->vni,
                                       &G_ptr, &lbe, &lga, &lgn, &lsk, &s->yr, &s->yi, &s->loc_yr, &s->loc_yi, &s->loc_lse, &B, &T, &H, &lw, &g_surv_tau};
                        if (cfg.use_phase_boltz == 2) {
                            if (g_use_ref_boltz) PROF_SYNC(4, launch_grid(K.cx_hphase_boltz32_fwd, B * ((T + 7) / 8), H, 256, alb));
                            else PROF_SYNC(4, launch_grid(K.cx_hphase_boltz32_tc_fwd, B * ((T + 63) / 64), H, 128, alb));
                        } else if (cfg.use_phase_boltz == 1) {
                            if (g_use_ref_boltz) PROF_SYNC(4, launch_grid(K.cx_phase_boltz32_fwd, B * ((T + 7) / 8), H, 256, alb));
                            else PROF_SYNC(4, launch_grid(K.cx_phase_boltz32_tc_fwd, B * ((T + 63) / 64), H, 128, alb));
                        } else {
                            if (g_use_ref_boltz) PROF_SYNC(4, launch_grid(K.cx_loc_boltz32_fwd, B * ((T + 7) / 8), H, 256, alb));
                            else PROF_SYNC(4, launch_grid((g_surv_tau > -1.5f) ? K.cx_loc_boltz32_surv_tc_fwd : K.cx_loc_boltz32_tc_fwd, B * ((T + 63) / 64), H, 128, alb));
                        }
                    }
                }
                }
            }
            CUdeviceptr hn = ptr_off(M->p, o->head_norm);
            void *ah[] = {&s->yr, &s->yi, &hn, &s->ynr, &s->yni, &s->yir, &BT, &H};
            launch_grid(is_r32 ? K.cx_head32_rmsnorm_fwd : K.cx_head_rmsnorm_fwd, BTH, 1, is_r32 ? DH32 : DH, ah);
            if (cfg.use_out_gate) {
                int nBTD_g = BT * D;
                gpu_cx_linear_fwd(BT, D, D, n1_src_r, n1_src_i, ptr_off(M->p, o->wgr), ptr_off(M->p, o->wgi), s->gr, s->gi);
                void *agr[] = {&s->gr, &s->ynr, &s->og_r, &nBTD_g}; launch1d(K.swiglu_fwd, nBTD_g, 256, agr);
                void *agi[] = {&s->gi, &s->yni, &s->og_i, &nBTD_g}; launch1d(K.swiglu_fwd, nBTD_g, 256, agi);
                gpu_cx_linear_fwd(BT, D, D, s->og_r, s->og_i, ptr_off(M->p, o->wor), ptr_off(M->p, o->woi), W->tmpr, W->tmpi);
            } else {
                gpu_cx_linear_fwd(BT, D, D, s->ynr, s->yni, ptr_off(M->p, o->wor), ptr_off(M->p, o->woi), W->tmpr, W->tmpi);
            }
        }

        /* Residual 1 (+ optional V2-9 Dirac SU(2) 2-stream mixing or SLT P1-B Spin+(2D,1) Mobius+Cayley step) */
        int nBTD = BT * D;
        if (cfg.use_dirac_hc && cfg.is_cx) {
            CU_CHK(G.cuMemcpyDtoD(s->y_mix_r, W->tmpr, (size_t)nBTD * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(s->y_mix_i, W->tmpi, (size_t)nBTD * sizeof(float)));
            CUdeviceptr dm = ptr_off(M->p, o->dirac_m), df = ptr_off(M->p, o->dirac_f);
            void *amx[] = {&s->dL_in_r, &s->dL_in_i, &s->dR_in_r, &s->dR_in_i, &s->y_mix_r, &s->y_mix_i,
                           &dm, &s->dL_mid_r, &s->dL_mid_i, &s->dR_mid_r, &s->dR_mid_i, &nBTD};
            launch1d(K.dirac_mix_fwd, nBTD, 256, amx);
            void *ard[] = {&s->dL_mid_r, &s->dL_mid_i, &s->dR_mid_r, &s->dR_mid_i, &df, &s->mid_r, &s->mid_i, &nBTD};
            launch1d(K.dirac_read_fwd, nBTD, 256, ard);
        } else if (cfg.use_lie_step && cfg.is_cx) {
            CU_CHK(G.cuMemcpyDtoD(s->y_mix_r, W->tmpr, (size_t)nBTD * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(s->y_mix_i, W->tmpi, (size_t)nBTD * sizeof(float)));
            CUdeviceptr lhm = ptr_off(M->p, M->lie_hm + (size_t)(k % cfg.default_K) * H);
            void *alm[] = {&s->in_r, &s->in_i, &s->y_mix_r, &s->y_mix_i, &lhm, &s->mid_r, &s->mid_i, &BT, &H};
            launch_grid(K.cx_lie_exp_step_fwd, BTH, 1, DH32, alm);
        } else if (cfg.use_spin_bilin && cfg.is_cx) {
            CU_CHK(G.cuMemcpyDtoD(s->y_mix_r, W->tmpr, (size_t)nBTD * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(s->y_mix_i, W->tmpi, (size_t)nBTD * sizeof(float)));
            CUdeviceptr spm = ptr_off(M->p, o->spin_m);
            void *asm1[] = {&s->in_r, &s->in_i, &s->y_mix_r, &s->y_mix_i, &spm, &s->mid_r, &s->mid_i, &BT, &D};
            launch_grid(K.cx_spin_mobius_step_fwd, BT, 1, norm_blk, asm1);
        } else {
            CU_CHK(G.cuMemcpyDtoD(s->mid_r, s->in_r, (size_t)nBTD * sizeof(float)));
            void *ar1[] = {&s->mid_r, &W->tmpr, &h_step, &nBTD};
            launch1d(K.add_scaled_vec, nBTD, 256, ar1);
            if (cfg.is_cx) {
                CU_CHK(G.cuMemcpyDtoD(s->mid_i, s->in_i, (size_t)nBTD * sizeof(float)));
                void *ai1[] = {&s->mid_i, &W->tmpi, &h_step, &nBTD};
                launch1d(K.add_scaled_vec, nBTD, 256, ai1);
            }
        }

        /* Norm 2 (bypassed when single-sphere Spin+(2D,1) keeps s->mid strictly on radius R_S) */
        if (!cfg.use_spin_bilin) {
            CUdeviceptr nw2 = ptr_off(M->p, o->norm2);
            if (!cfg.is_cx) {
                void *a[] = {&s->mid_r, &nw2, &s->n2_r, &s->ir2, &BT, &D};
                launch_grid(K.rmsnorm_fwd, BT, 1, norm_blk, a);
            } else {
                void *a[] = {&s->mid_r, &s->mid_i, &nw2, &s->n2_r, &s->n2_i, &s->ir2, &BT, &D};
                launch_grid(K.cx_rmsnorm_fwd, BT, 1, norm_blk, a);
            }
        }

        /* FFN */
        int nBTF = BT * F;
        if (!cfg.is_cx) {
            gpu_gemm(0, 1, BT, F, D, 1.0f, s->n2_r, ptr_off(M->p, o->w1r), 0.0f, s->u_r);
            gpu_gemm(0, 1, BT, F, D, 1.0f, s->n2_r, ptr_off(M->p, o->w2r), 0.0f, s->v_r);
            void *as[] = {&s->u_r, &s->v_r, &s->s_r, &nBTF};
            launch1d(K.swiglu_fwd, nBTF, 256, as);
            gpu_gemm(0, 1, BT, D, F, 1.0f, s->s_r, ptr_off(M->p, o->w3r), 0.0f, W->tmpr);
        } else if (cfg.use_spin_bilin) {
            gpu_cx_linear_fwd(BT, F, D, s->mid_r, s->mid_i, ptr_off(M->p, o->w1r), ptr_off(M->p, o->w1i), s->u_r, s->u_i);
            v2_cx_linear_fwd_rx(BT, F, D, s->mid_r, s->mid_i, ptr_off(M->p, o->w2r), ptr_off(M->p, o->w2i), s->v_r, s->v_i, 1);
            CUdeviceptr b1r = ptr_off(M->p, o->b1r), b1i = ptr_off(M->p, o->b1i);
            CUdeviceptr b2r = ptr_off(M->p, o->b2r), b2i = ptr_off(M->p, o->b2i);
            void *abh[] = {&s->u_r, &s->u_i, &s->v_r, &s->v_i, &b1r, &b1i, &b2r, &b2i, &s->s_r, &s->s_i, &BT, &F};
            launch1d(K.cx_bilin_hadamard_fwd, nBTF, 256, abh);
            gpu_cx_linear_fwd(BT, D, F, s->s_r, s->s_i, ptr_off(M->p, o->w3r), ptr_off(M->p, o->w3i), W->tmpr, W->tmpi);
            gpu_cx_linear_fwd(BT, D, D, s->mid_r, s->mid_i, ptr_off(M->p, o->wlin_r), ptr_off(M->p, o->wlin_i), s->y_ffn_r, s->y_ffn_i);
            float one_f = 1.0f;
            void *alr[] = {&s->y_ffn_r, &W->tmpr, &one_f, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, alr);
            void *ali[] = {&s->y_ffn_i, &W->tmpi, &one_f, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, ali);
            if (cfg.huginn_mode && l >= 1 && l <= 3) {
                void *azr[] = {&s->y_ffn_r, &W->huginn_spre_r, &h_inj, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, azr);
                void *azi[] = {&s->y_ffn_i, &W->huginn_spre_i, &h_inj, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, azi);
            }
        } else {
            CUdeviceptr f_in_r = s->n2_r, f_in_i = s->n2_i;
            if (cfg.use_ffn_conv) {
                CUdeviceptr fcr = ptr_off(M->p, o->fconv_r), fci = ptr_off(M->p, o->fconv_i);
                void *afc[] = {&s->n2_r, &s->n2_i, &fcr, &fci, &s->fc_r, &s->fc_i, &B, &T, &D};
                launch1d(cfg.use_ffn_conv == 8 ? K.cx_conv8_fwd : K.cx_conv4_fwd, BT * D, 256, afc);
                f_in_r = s->fc_r; f_in_i = s->fc_i;
                if (cfg.use_fconv_kerr) {
                    CUdeviceptr kar = ptr_off(M->p, o->fkerr_ar), kai = ptr_off(M->p, o->fkerr_ai);
                    CUdeviceptr kbr = ptr_off(M->p, o->fkerr_br), kbi = ptr_off(M->p, o->fkerr_bi);
                    void *abw[] = {&s->n2_r, &s->n2_i, &s->fc_r, &s->fc_i, &kar, &kai, &kbr, &kbi, &s->fm_r, &s->fm_i, &BT, &D};
                    launch1d(K.cx_bilin_wave_fwd, BT * D, 256, abw);
                    f_in_r = s->fm_r; f_in_i = s->fm_i;
                }
            }
            gpu_cx_linear_fwd(BT, F, D, f_in_r, f_in_i, ptr_off(M->p, o->w1r), ptr_off(M->p, o->w1i), s->u_r, s->u_i);
            v2_cx_linear_fwd_rx(BT, F, D, f_in_r, f_in_i, ptr_off(M->p, o->w2r), ptr_off(M->p, o->w2i), s->v_r, s->v_i, 1);
            if (cfg.use_split_glu) {
                void *asr[] = {&s->u_r, &s->v_r, &s->s_r, &nBTF};
                void *asi[] = {&s->u_i, &s->v_i, &s->s_i, &nBTF};
                launch1d(K.swiglu_fwd, nBTF, 256, asr);
                launch1d(K.swiglu_fwd, nBTF, 256, asi);
            } else {
                CUdeviceptr gb = ptr_off(M->p, o->gate_b);
                void *as[] = {&s->u_r, &s->u_i, &s->v_r, &s->v_i, &gb, &s->s_r, &s->s_i, &BT, &F};
                launch1d(K.cx_soliton_fwd, nBTF, 256, as);
            }
            gpu_cx_linear_fwd(BT, D, F, s->s_r, s->s_i, ptr_off(M->p, o->w3r), ptr_off(M->p, o->w3i), W->tmpr, W->tmpi);
        }

        /* Residual 2 (+ looped damped contracting relaxation & parameter-free retraction) */
        if (cfg.looped) {
            /* pre_ret = (1 - h_inj) * mid + h_step * ffn_out + h_inj * z0 */
            float keep = 1.0f - h_inj;
            void *sk1[] = {&s->pre_ret_r, &s->mid_r, &keep, &nBTD};
            launch1d(K.scale_vec, nBTD, 256, sk1);
            void *ar2[] = {&s->pre_ret_r, &W->tmpr, &h_step, &nBTD};
            launch1d(K.add_scaled_vec, nBTD, 256, ar2);
            void *ainj_r[] = {&s->pre_ret_r, &W->z0_r, &h_inj, &nBTD};
            launch1d(K.add_scaled_vec, nBTD, 256, ainj_r);
            if (cfg.is_cx) {
                void *sk2[] = {&s->pre_ret_i, &s->mid_i, &keep, &nBTD};
                launch1d(K.scale_vec, nBTD, 256, sk2);
                void *ai2[] = {&s->pre_ret_i, &W->tmpi, &h_step, &nBTD};
                launch1d(K.add_scaled_vec, nBTD, 256, ai2);
                void *ainj_i[] = {&s->pre_ret_i, &W->z0_i, &h_inj, &nBTD};
                launch1d(K.add_scaled_vec, nBTD, 256, ainj_i);
            }
            /* Parameter-free collapse-free spherical retraction (safe for arbitrary K -> infinity!) */
            void *an[] = {&s->pre_ret_r, &s->pre_ret_i, &W->fn_r, &W->fn_i, &s->ret_ir, &BT, &D};
            launch_grid(K.cx_sphere_fwd, BT, 1, norm_blk, an);
            cur_r = W->fn_r; cur_i = W->fn_i;
        } else if (cfg.use_dirac_hc && cfg.is_cx) {
            CU_CHK(G.cuMemcpyDtoD(s->y_ffn_r, W->tmpr, (size_t)nBTD * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(s->y_ffn_i, W->tmpi, (size_t)nBTD * sizeof(float)));
            CUdeviceptr df = ptr_off(M->p, o->dirac_f);
            void *amx[] = {&s->dL_mid_r, &s->dL_mid_i, &s->dR_mid_r, &s->dR_mid_i, &s->y_ffn_r, &s->y_ffn_i,
                           &df, &W->fn_r, &W->fn_i, &W->curR_r, &W->curR_i, &nBTD};
            launch1d(K.dirac_mix_fwd, nBTD, 256, amx);
            cur_r = W->fn_r; cur_i = W->fn_i;
        } else if (cfg.use_lie_step && cfg.is_cx) {
            CU_CHK(G.cuMemcpyDtoD(s->y_ffn_r, W->tmpr, (size_t)nBTD * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(s->y_ffn_i, W->tmpi, (size_t)nBTD * sizeof(float)));
            CUdeviceptr lhf = ptr_off(M->p, M->lie_hf + (size_t)(k % cfg.default_K) * H);
            void *alf[] = {&s->mid_r, &s->mid_i, &s->y_ffn_r, &s->y_ffn_i, &lhf, &W->fn_r, &W->fn_i, &BT, &H};
            launch_grid(K.cx_lie_exp_step_fwd, BTH, 1, DH32, alf);
            cur_r = W->fn_r; cur_i = W->fn_i;
        } else if (cfg.use_spin_bilin && cfg.is_cx) {
            CUdeviceptr spf = ptr_off(M->p, o->spin_f);
            void *asf2[] = {&s->mid_r, &s->mid_i, &s->y_ffn_r, &s->y_ffn_i, &spf, &W->fn_r, &W->fn_i, &BT, &D};
            launch_grid(K.cx_spin_mobius_step_fwd, BT, 1, norm_blk, asf2);
            cur_r = W->fn_r; cur_i = W->fn_i;
        } else {
            CU_CHK(G.cuMemcpyDtoD(W->fn_r, s->mid_r, (size_t)nBTD * sizeof(float)));
            void *ar2[] = {&W->fn_r, &W->tmpr, &h_step, &nBTD};
            launch1d(K.add_scaled_vec, nBTD, 256, ar2);
            if (cfg.is_cx) {
                CU_CHK(G.cuMemcpyDtoD(W->fn_i, s->mid_i, (size_t)nBTD * sizeof(float)));
                void *ai2[] = {&W->fn_i, &W->tmpi, &h_step, &nBTD};
                launch1d(K.add_scaled_vec, nBTD, 256, ai2);
            }
            cur_r = W->fn_r; cur_i = W->fn_i;
        }

    *outL_r = cur_r;
    *outL_i = cur_i;
}

static void model_forward_kick(Model *M, Workspace *W, int B, int T, int K_steps, int save_ckpt,
                               float *step_diff_out /* optional array[K_steps] */, float kick_std) {
    ModelCfg cfg = M->cfg;
    int BT = B * T, D = cfg.dim, H = cfg.n_heads;
    int norm_blk = (D <= 128) ? 128 : 256;

    /* 1. Embedding (+ optional V2-5 Holographic Byte-NGram Spinor Field) */
    if (!cfg.is_cx) {
        CUdeviceptr er = ptr_off(M->p, M->emb_r);
        void *a[] = {&W->d_idx, &er, &W->z0_r, &BT, &D};
        launch_grid(K.embed_real_fwd, BT, 1, D, a);
    } else {
        CUdeviceptr er = ptr_off(M->p, M->emb_r), ei = ptr_off(M->p, M->emb_i);
        if (cfg.use_ngram > 0) {
            void *a[] = {&W->d_idx, &er, &ei, &W->z0_raw_r, &W->z0_raw_i, &BT, &D};
            launch_grid(K.embed_cx_fwd, BT, 1, D, a);
            CUdeviceptr ntr = ptr_off(M->p, M->ng_tab_r), nti = ptr_off(M->p, M->ng_tab_i);
            int ng_mask = cfg.use_ngram - 1, ng_dim = cfg.ng_dim ? cfg.ng_dim : NG_DIM;
            if (cfg.use_ngram_v4) {
                CUdeviceptr nwr = ptr_off(M->p, M->ng_wr), nwi = ptr_off(M->p, M->ng_wi);
                void *an[] = {&W->d_idx, &ntr, &nti, &nwr, &nwi, &W->ng_raw_r, &W->ng_raw_i, &B, &T, &ng_mask, &ng_dim};
                launch_grid(K.cx_ngram_v4_fwd, BT, 1, ng_dim, an);
            } else {
                void *an[] = {&W->d_idx, &ntr, &nti, &W->ng_raw_r, &W->ng_raw_i, &B, &T, &ng_mask, &ng_dim};
                launch_grid(K.cx_ngram_hash_fwd, BT, 1, ng_dim, an);
            }
            gpu_cx_linear_fwd(BT, D, ng_dim, W->ng_raw_r, W->ng_raw_i,
                              ptr_off(M->p, M->wngr), ptr_off(M->p, M->wngi), W->ng_proj_r, W->ng_proj_i);
            CUdeviceptr nb = ptr_off(M->p, M->ng_bias);
            int pg_blk = (D <= 128) ? 128 : (D <= 256 ? 256 : 512);
            void *ag[] = {&W->z0_raw_r, &W->z0_raw_i, &W->ng_proj_r, &W->ng_proj_i,
                          &nb, &W->z0_r, &W->z0_i, &W->ng_gate, &BT, &D};
            launch_grid(K.cx_phase_gate_add_fwd, BT, 1, pg_blk, ag);
        } else {
            void *a[] = {&W->d_idx, &er, &ei, &W->z0_r, &W->z0_i, &BT, &D};
            launch_grid(K.embed_cx_fwd, BT, 1, D, a);
        }
        if (cfg.looped) {
            /* Match z0 boundary field RMS (~1.0) to spherical manifold S^{2D-1} */
            float z0_sc = sqrtf(2.0f * (float)D);
            int nBTD = BT * D;
            void *sr[] = {&W->z0_r, &W->z0_r, &z0_sc, &nBTD}; launch1d(K.scale_vec, nBTD, 256, sr);
            void *si[] = {&W->z0_i, &W->z0_i, &z0_sc, &nBTD}; launch1d(K.scale_vec, nBTD, 256, si);
        }
    }

    float h_step = 1.0f, h_inj = 0.0f;
    if (cfg.looped) {
        CU_CHK(G.cuMemcpyDtoH(&h_step, ptr_off(M->p, M->step_h), sizeof(float)));
        CU_CHK(G.cuMemcpyDtoH(&h_inj,  ptr_off(M->p, M->inj_alpha), sizeof(float)));
    } else if (cfg.huginn_mode && cfg.is_cx) {
        CU_CHK(G.cuMemcpyDtoH(&h_inj,  ptr_off(M->p, M->huginn_alpha), sizeof(float)));
    }

    /* Prebuild static SL(2,C) rotors and Eq. 3 Bessel couplings if needed */
    if (cfg.mixer_mode == 5 || cfg.mixer_mode == 7 || cfg.mixer_mode == 9
        || (cfg.mixer_mode >= 10 && cfg.ortho_rot > 0)) {
        int P = (cfg.mixer_mode == 9 || cfg.mixer_mode == 14) ? (DH32 / 2) : (DH / 2);
        int HP = H * P;
        for (int l = 0; l < cfg.n_layers; l++) {
            CUdeviceptr eta = ptr_off(M->p, M->L[l].eta);
            CUdeviceptr om  = ptr_off(M->p, M->L[l].omega);
            CUdeviceptr rg  = ptr_off(M->p, M->L[l].raw_gamma);
            void *a[] = {&eta, &om, &rg, &M->sl2c_Rr[l], &M->sl2c_Ri[l], &HP};
            launch1d(K.sl2c_build_rotors, HP, 64, a);
        }
    }
    if (cfg.use_holo) {
        int nK = H * EMA_M * EMA_M;
        for (int l = 0; l < cfg.n_layers; l++) {
            CUdeviceptr rc = ptr_off(M->p, M->L[l].bessel_c);
            CUdeviceptr rr = ptr_off(M->p, M->L[l].bessel_r);
            void *a[] = {&rc, &rr, &M->bessel_K[l], &nK};
            launch1d(K.bessel_K_fwd, nK, 64, a);
        }
    }

    CUdeviceptr cur_r = W->z0_r, cur_i = W->z0_i;
    if (cfg.use_dirac_hc && cfg.is_cx) {
        int nBTD0 = BT * D;
        float half = 0.5f;
        void *sr[] = {&W->curR_r, &cur_r, &half, &nBTD0}; launch1d(K.scale_vec, nBTD0, 256, sr);
        void *si[] = {&W->curR_i, &cur_i, &half, &nBTD0}; launch1d(K.scale_vec, nBTD0, 256, si);
    } else if (cfg.use_lie_step && cfg.is_cx) {
        int BTH0 = BT * H, nBTD0 = BT * D;
        float R_lie = sqrtf((float)DH32);
        void *au0[] = {&cur_r, &cur_i, &W->lie_z0_r, &W->lie_z0_i, &W->lie_z0_ir, &BT, &H};
        launch_grid(K.cx_head32_unitnorm_fwd, BTH0, 1, DH32, au0);
        void *sr[] = {&W->fn_r, &W->lie_z0_r, &R_lie, &nBTD0}; launch1d(K.scale_vec, nBTD0, 256, sr);
        void *si[] = {&W->fn_i, &W->lie_z0_i, &R_lie, &nBTD0}; launch1d(K.scale_vec, nBTD0, 256, si);
        cur_r = W->fn_r; cur_i = W->fn_i;
    } else if (cfg.use_spin_bilin && cfg.is_cx) {
        void *as0[] = {&W->z0_r, &W->z0_i, &W->lie_z0_r, &W->lie_z0_i, &W->lie_z0_ir, &BT, &D};
        launch_grid(K.cx_sphere_fwd, BT, 1, norm_blk, as0);
        cur_r = W->lie_z0_r; cur_i = W->lie_z0_i;
    }
    /* Optional initial-state perturbation for Lyapunov kick-recovery diagnostic
       (keeps boundary input z0 fixed while kicking trajectory state psi^(0)!) */
    if (kick_std > 0.0f && cfg.is_cx) {
        int nBTD = BT * D;
        float *kr = (float *)malloc((size_t)nBTD * sizeof(float));
        float *ki = (float *)malloc((size_t)nBTD * sizeof(float));
        Rng krng = {54321ULL};
        double s2 = 0.0;
        for (int i = 0; i < nBTD; i++) {
            kr[i] = rng_normal(&krng); ki[i] = rng_normal(&krng);
            s2 += (double)kr[i] * kr[i] + (double)ki[i] * ki[i];
        }
        float sc = kick_std / (float)sqrt(s2 / (double)(2 * nBTD));
        for (int i = 0; i < nBTD; i++) { kr[i] *= sc; ki[i] *= sc; }
        CU_CHK(G.cuMemcpyHtoD(W->tmpr, kr, (size_t)nBTD * sizeof(float)));
        CU_CHK(G.cuMemcpyHtoD(W->tmpi, ki, (size_t)nBTD * sizeof(float)));
        free(kr); free(ki);
        CU_CHK(G.cuMemcpyDtoD(W->fn_r, cur_r, (size_t)nBTD * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(W->fn_i, cur_i, (size_t)nBTD * sizeof(float)));
        float one = 1.0f;
        void *ak1[] = {&W->fn_r, &W->tmpr, &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, ak1);
        void *ak2[] = {&W->fn_i, &W->tmpi, &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, ak2);
        cur_r = W->fn_r; cur_i = W->fn_i;
    }

    /* 2. Layer / Loop steps */
    if (cfg.huginn_mode && cfg.is_cx) {
        int nBTD = BT * D;
        int r_pre  = save_ckpt ? W->huginn_cur_r_pre  : 0;
        int r_bptt = save_ckpt ? W->huginn_cur_r_bptt : K_steps;
        if (save_ckpt && (2 + 3 * r_bptt > W->n_step_act)) {
            fprintf(stderr, "ERROR: Huginn r_bptt=%d exceeds allocated n_step_act=%d\n", r_bptt, W->n_step_act);
            exit(1);
        }
        /* 2a. Untied Prelude L0 (saved in S[0]) + optional ng1 -> Post-Prelude Zeeman Anchor S_pre */
        model_layer_forward(M, W, B, T, 5, 0, save_ckpt, h_step, h_inj,
                            cur_r, cur_i, W->curR_r, W->curR_i, &W->S[0], &cur_r, &cur_i);
        if (cfg.use_ngram > 0 && cfg.use_ngram_l1) {
            int ng_dim = cfg.ng_dim ? cfg.ng_dim : NG_DIM;
            CU_CHK(G.cuMemcpyDtoD(W->x1_raw_r, cur_r, (size_t)nBTD * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(W->x1_raw_i, cur_i, (size_t)nBTD * sizeof(float)));
            gpu_cx_linear_fwd(BT, D, ng_dim, W->ng_raw_r, W->ng_raw_i,
                              ptr_off(M->p, M->wng1r), ptr_off(M->p, M->wng1i), W->ng1_proj_r, W->ng1_proj_i);
            CUdeviceptr nb1 = ptr_off(M->p, M->ng1_bias);
            int pg_blk = (D <= 128) ? 128 : (D <= 256 ? 256 : 512);
            void *ag1[] = {&W->x1_raw_r, &W->x1_raw_i, &W->ng1_proj_r, &W->ng1_proj_i,
                           &nb1, &W->ng1_ret_r, &W->ng1_ret_i, &W->ng1_gate, &BT, &D};
            launch_grid(K.cx_phase_gate_add_fwd, BT, 1, pg_blk, ag1);
            void *as1[] = {&W->ng1_ret_r, &W->ng1_ret_i, &W->fn_r, &W->fn_i, &W->ng1_ret_ir, &BT, &D};
            launch_grid(K.cx_sphere_fwd, BT, 1, norm_blk, as1);
            cur_r = W->fn_r; cur_i = W->fn_i;
        }
        CU_CHK(G.cuMemcpyDtoD(W->huginn_spre_r, cur_r, (size_t)nBTD * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(W->huginn_spre_i, cur_i, (size_t)nBTD * sizeof(float)));
        cur_r = W->huginn_spre_r; cur_i = W->huginn_spre_i;

        CUdeviceptr qcr = ptr_off(M->p, M->q_cyc_r), qci = ptr_off(M->p, M->q_cyc_i);
        /* 2b. r_pre forward-only stop_grad core cycles (reusing scratch slot S[1] with save_ckpt=0) */
        for (int p = 0; p < r_pre; p++) {
            for (int c = 0; c < 3; c++) {
                model_layer_forward(M, W, B, T, 5, 1 + c, 0, h_step, h_inj,
                                    cur_r, cur_i, W->curR_r, W->curR_i, &W->S[1], &cur_r, &cur_i);
            }
            void *aq[] = {&cur_r, &cur_i, &qcr, &qci, &W->huginn_qtmp_r, &W->huginn_qtmp_i, &BT, &H};
            launch_grid(K.cx_head32_gauge_fwd, (BT + 63) / 64, H, 256, aq);
            cur_r = W->huginn_qtmp_r; cur_i = W->huginn_qtmp_i;
        }
        /* 2c. r_bptt live core cycles (or K_steps eval cycles reusing S[1] when !save_ckpt) */
        for (int b = 0; b < r_bptt; b++) {
            for (int c = 0; c < 3; c++) {
                StepAct *sb = save_ckpt ? &W->S[1 + 3 * b + c] : &W->S[1];
                model_layer_forward(M, W, B, T, 5, 1 + c, save_ckpt, h_step, h_inj,
                                    cur_r, cur_i, W->curR_r, W->curR_i, sb, &cur_r, &cur_i);
            }
            if (b < r_bptt - 1) {
                if (save_ckpt) {
                    StepAct *s_l3 = &W->S[1 + 3 * b + 2];
                    CU_CHK(G.cuMemcpyDtoD(s_l3->pre_ret_r, cur_r, (size_t)nBTD * sizeof(float)));
                    CU_CHK(G.cuMemcpyDtoD(s_l3->pre_ret_i, cur_i, (size_t)nBTD * sizeof(float)));
                }
                void *aq[] = {&cur_r, &cur_i, &qcr, &qci, &W->huginn_qtmp_r, &W->huginn_qtmp_i, &BT, &H};
                launch_grid(K.cx_head32_gauge_fwd, (BT + 63) / 64, H, 256, aq);
                cur_r = W->huginn_qtmp_r; cur_i = W->huginn_qtmp_i;
            }
        }
        /* 2d. Untied Coda L4 */
        StepAct *s_coda = save_ckpt ? &W->S[1 + 3 * r_bptt] : &W->S[1];
        model_layer_forward(M, W, B, T, 5, 4, save_ckpt, h_step, h_inj,
                            cur_r, cur_i, W->curR_r, W->curR_i, s_coda, &cur_r, &cur_i);
    } else {
    if (cfg.use_depth_res && cfg.is_cx && W->grad_ckpt) {
        gpu_zero(W->depth_acc_r, (size_t)BT * D);
        gpu_zero(W->depth_acc_i, (size_t)BT * D);
    }
    for (int k = 0; k < K_steps; k++) {
        int nBTD = BT * D;
        StepAct *s = W->grad_ckpt ? &W->S[0] : &W->S[k];
        if (W->grad_ckpt) {
            CU_CHK(G.cuMemcpyDtoD(W->ck_L_r[k], cur_r, (size_t)nBTD * sizeof(float)));
            if (cfg.is_cx) CU_CHK(G.cuMemcpyDtoD(W->ck_L_i[k], cur_i, (size_t)nBTD * sizeof(float)));
            if (cfg.use_dirac_hc && cfg.is_cx) {
                CU_CHK(G.cuMemcpyDtoD(W->ck_R_r[k], W->curR_r, (size_t)nBTD * sizeof(float)));
                CU_CHK(G.cuMemcpyDtoD(W->ck_R_i[k], W->curR_i, (size_t)nBTD * sizeof(float)));
            }
        }
        model_layer_forward(M, W, B, T, K_steps, k, save_ckpt, h_step, h_inj,
                            cur_r, cur_i, W->curR_r, W->curR_i, s, &cur_r, &cur_i);
        if (cfg.use_depth_res && cfg.is_cx && W->grad_ckpt) {
            int dk = (k < cfg.default_K) ? k : (k % cfg.default_K);
            CUdeviceptr dar = ptr_off(M->p, M->depth_ar + (size_t)dk);
            CUdeviceptr dai = ptr_off(M->p, M->depth_ai + (size_t)dk);
            void *ad[] = {&W->depth_acc_r, &W->depth_acc_i, &s->in_r, &s->in_i, &dar, &dai, &nBTD};
            launch1d(K.cx_add_complex_scaled, nBTD, 256, ad);
        }

        /* V2-10: Contextual Layer-1 Holographic Byte-NGram Spinor Field injection after Layer 0 */
        if (cfg.use_ngram > 0 && cfg.use_ngram_l1 && cfg.is_cx && k == 0 && K_steps >= 2) {
            int ng_dim = cfg.ng_dim ? cfg.ng_dim : NG_DIM;
            CU_CHK(G.cuMemcpyDtoD(W->x1_raw_r, cur_r, (size_t)nBTD * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(W->x1_raw_i, cur_i, (size_t)nBTD * sizeof(float)));
            gpu_cx_linear_fwd(BT, D, ng_dim, W->ng_raw_r, W->ng_raw_i,
                              ptr_off(M->p, M->wng1r), ptr_off(M->p, M->wng1i), W->ng1_proj_r, W->ng1_proj_i);
            CUdeviceptr nb1 = ptr_off(M->p, M->ng1_bias);
            int pg_blk = (D <= 128) ? 128 : (D <= 256 ? 256 : 512);
            if (cfg.use_spin_bilin) {
                void *ag1[] = {&W->x1_raw_r, &W->x1_raw_i, &W->ng1_proj_r, &W->ng1_proj_i,
                               &nb1, &W->ng1_ret_r, &W->ng1_ret_i, &W->ng1_gate, &BT, &D};
                launch_grid(K.cx_phase_gate_add_fwd, BT, 1, pg_blk, ag1);
                void *as1[] = {&W->ng1_ret_r, &W->ng1_ret_i, &W->fn_r, &W->fn_i, &W->ng1_ret_ir, &BT, &D};
                launch_grid(K.cx_sphere_fwd, BT, 1, norm_blk, as1);
            } else {
                void *ag1[] = {&W->x1_raw_r, &W->x1_raw_i, &W->ng1_proj_r, &W->ng1_proj_i,
                               &nb1, &W->fn_r, &W->fn_i, &W->ng1_gate, &BT, &D};
                launch_grid(K.cx_phase_gate_add_fwd, BT, 1, pg_blk, ag1);
            }
            cur_r = W->fn_r; cur_i = W->fn_i;
        }

        /* Spinor-V7: Mid-layer Differentiable Complex Ridge after layer L/2 - 1 */
        if (cfg.use_mid_ridge && cfg.is_cx && k == (cfg.n_layers / 2 - 1) && K_steps >= 2) {
            CU_CHK(G.cuMemcpyDtoD(W->mid_ridge.xr, cur_r, (size_t)nBTD * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(W->mid_ridge.xi, cur_i, (size_t)nBTD * sizeof(float)));
            void *au[] = {&W->mid_ridge.xr, &W->mid_ridge.xi, &W->mid_ridge.pr, &W->mid_ridge.pi,
                          &W->mid_ridge.inv, &BT, &H};
            launch_grid(K.cx_head32_unitnorm_fwd, BT * H, 1, DH32, au);
            CUdeviceptr rl  = ptr_off(M->p, M->mid_ridge_log_lam);
            CUdeviceptr al  = ptr_off(M->p, M->mid_ridge_alpha);
            CUdeviceptr a0r = ptr_off(M->p, M->mid_ridge_A0r);
            CUdeviceptr a0i = ptr_off(M->p, M->mid_ridge_A0i);
            if (cfg.use_mid_ridge == 1) {
                CUdeviceptr er = ptr_off(M->p, M->emb_r), ei = ptr_off(M->p, M->emb_i);
                void *ar[] = {&W->mid_ridge.xr, &W->mid_ridge.xi, &W->mid_ridge.pr, &W->mid_ridge.pi, &W->d_idx,
                              &er, &ei, &rl, &al, &a0r, &a0i, &W->fn_r, &W->fn_i,
                              &W->mid_ridge.ur, &W->mid_ridge.ui, &W->mid_ridge.yr, &W->mid_ridge.yi,
                              &W->mid_ridge.Lr, &W->mid_ridge.Li, &W->mid_ridge.Br, &W->mid_ridge.Bi,
                              &B, &T, &H, &save_ckpt};
                launch_grid(K.cx_ridge_prior32_fwd, B, H, DH32, ar);
            } else {
                void *ar[] = {&W->mid_ridge.xr, &W->mid_ridge.xi, &W->mid_ridge.pr, &W->mid_ridge.pi,
                              &rl, &al, &a0r, &a0i, &W->fn_r, &W->fn_i,
                              &W->mid_ridge.ur, &W->mid_ridge.ui, &W->mid_ridge.yr, &W->mid_ridge.yi,
                              &W->mid_ridge.Lr, &W->mid_ridge.Li, &W->mid_ridge.Br, &W->mid_ridge.Bi,
                              &B, &T, &H, &save_ckpt};
                launch_grid(K.cx_ridge_state32_fwd, B, H, DH32, ar);
            }
            cur_r = W->fn_r; cur_i = W->fn_i;
        }

        if (step_diff_out) {
            /* Measure ||psi^(k+1) - psi^(k)||^2 / (BT * D) for attractor contraction diagnostic */
            float neg1 = -1.0f;
            CU_CHK(G.cuMemcpyDtoD(W->tmpr2, cur_r, (size_t)nBTD * sizeof(float)));
            void *asub_r[] = {&W->tmpr2, &s->in_r, &neg1, &nBTD};
            launch1d(K.add_scaled_vec, nBTD, 256, asub_r);
            gpu_zero(W->d_gnorm, 1);
            void *ad1[] = {&W->tmpr2, &W->tmpr2, &W->d_gnorm, &nBTD};
            launch_grid(K.dot_reduce_partial, 64, 1, 256, ad1);
            if (cfg.is_cx) {
                CU_CHK(G.cuMemcpyDtoD(W->tmpi2, cur_i, (size_t)nBTD * sizeof(float)));
                void *asub_i[] = {&W->tmpi2, &s->in_i, &neg1, &nBTD};
                launch1d(K.add_scaled_vec, nBTD, 256, asub_i);
                void *ad2[] = {&W->tmpi2, &W->tmpi2, &W->d_gnorm, &nBTD};
                launch_grid(K.dot_reduce_partial, 64, 1, 256, ad2);
            }
            float sd = 0.0f;
            CU_CHK(G.cuMemcpyDtoH(&sd, W->d_gnorm, sizeof(float)));
            step_diff_out[k] = sd / (float)(nBTD * (cfg.is_cx ? 2 : 1));
        }
    }
    }

    /* Combine Dirac 2-stream bispinor (psi_L + psi_R) before final norm / readout */
    if (cfg.use_dirac_hc && cfg.is_cx) {
        int nBTD_e = BT * D;
        float one = 1.0f;
        void *ar[] = {&W->fn_r, &W->curR_r, &one, &nBTD_e}; launch1d(K.add_scaled_vec, nBTD_e, 256, ar);
        void *ai[] = {&W->fn_i, &W->curR_i, &one, &nBTD_e}; launch1d(K.add_scaled_vec, nBTD_e, 256, ai);
        cur_r = W->fn_r; cur_i = W->fn_i;
    }

    /* 3. Final norm (+ optional V2-6 complex depth superposition) + readout (+ optional V2-1 untied head) */
    CUdeviceptr nf = ptr_off(M->p, M->norm_f);
    if (!cfg.is_cx) {
        /* Copy final state to tmpr2 so norm_f reads from tmpr2 -> fn_r */
        CU_CHK(G.cuMemcpyDtoD(W->tmpr2, cur_r, (size_t)BT * D * sizeof(float)));
        void *a[] = {&W->tmpr2, &nf, &W->fn_r, &W->fn_ir, &BT, &D};
        launch_grid(K.rmsnorm_fwd, BT, 1, norm_blk, a);
        CUdeviceptr h_r = ptr_off(M->p, cfg.use_untied_head ? M->lm_r : M->emb_r);
        gpu_gemm(0, 1, BT, VOCAB, D, 1.0f, W->fn_r, h_r, 0.0f, W->logits);
        if (cfg.use_untied_head || cfg.use_born_head) {
            CUdeviceptr lb = ptr_off(M->p, M->lm_b);
            int voc = VOCAB;
            void *ab[] = {&W->logits, &lb, &BT, &voc};
            launch1d(K.add_row_bias, BT * VOCAB, 256, ab);
        }
    } else {
        int nBTD_f = BT * D;
        if (cfg.use_depth_res) {
            CU_CHK(G.cuMemcpyDtoD(W->xlast_r, cur_r, (size_t)nBTD_f * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(W->xlast_i, cur_i, (size_t)nBTD_f * sizeof(float)));
            if (W->grad_ckpt) {
                CU_CHK(G.cuMemcpyDtoD(W->tmpr2, W->depth_acc_r, (size_t)nBTD_f * sizeof(float)));
                CU_CHK(G.cuMemcpyDtoD(W->tmpi2, W->depth_acc_i, (size_t)nBTD_f * sizeof(float)));
            } else {
                gpu_zero(W->tmpr2, (size_t)nBTD_f);
                gpu_zero(W->tmpi2, (size_t)nBTD_f);
                for (int k = 0; k < K_steps; k++) {
                    int dk = (k < cfg.default_K) ? k : (k % cfg.default_K);
                    CUdeviceptr dar = ptr_off(M->p, M->depth_ar + (size_t)dk);
                    CUdeviceptr dai = ptr_off(M->p, M->depth_ai + (size_t)dk);
                    void *ad[] = {&W->tmpr2, &W->tmpi2, &W->S[k].in_r, &W->S[k].in_i, &dar, &dai, &nBTD_f};
                    launch1d(K.cx_add_complex_scaled, nBTD_f, 256, ad);
                }
            }
            CUdeviceptr darL = ptr_off(M->p, M->depth_ar + (size_t)cfg.default_K);
            CUdeviceptr daiL = ptr_off(M->p, M->depth_ai + (size_t)cfg.default_K);
            void *adL[] = {&W->tmpr2, &W->tmpi2, &W->xlast_r, &W->xlast_i, &darL, &daiL, &nBTD_f};
            launch1d(K.cx_add_complex_scaled, nBTD_f, 256, adL);
        } else {
            CU_CHK(G.cuMemcpyDtoD(W->tmpr2, cur_r, (size_t)nBTD_f * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(W->tmpi2, cur_i, (size_t)nBTD_f * sizeof(float)));
        }
        CUdeviceptr read_r = cfg.use_ridge ? W->ridge.xr : W->fn_r;
        CUdeviceptr read_i = cfg.use_ridge ? W->ridge.xi : W->fn_i;
        if (cfg.use_ngram > 0 && cfg.use_ng_out) {
            int ng_dim = cfg.ng_dim ? cfg.ng_dim : NG_DIM;
            void *a[] = {&W->tmpr2, &W->tmpi2, &nf, &W->ngo_raw_r, &W->ngo_raw_i, &W->fn_ir, &BT, &D};
            launch_grid(K.cx_rmsnorm_fwd, BT, 1, norm_blk, a);
            gpu_cx_linear_fwd(BT, D, ng_dim, W->ng_raw_r, W->ng_raw_i,
                              ptr_off(M->p, M->wngor), ptr_off(M->p, M->wngoi), W->ngo_proj_r, W->ngo_proj_i);
            CUdeviceptr nbo = ptr_off(M->p, M->ngo_bias);
            int pg_blk = (D <= 128) ? 128 : (D <= 256 ? 256 : 512);
            void *ago[] = {&W->ngo_raw_r, &W->ngo_raw_i, &W->ngo_proj_r, &W->ngo_proj_i,
                           &nbo, &read_r, &read_i, &W->ngo_gate, &BT, &D};
            launch_grid(K.cx_phase_gate_add_fwd, BT, 1, pg_blk, ago);
        } else {
            void *a[] = {&W->tmpr2, &W->tmpi2, &nf, &read_r, &read_i, &W->fn_ir, &BT, &D};
            launch_grid(K.cx_rmsnorm_fwd, BT, 1, norm_blk, a);
        }
        if (cfg.use_ridge) {
            CUdeviceptr er = ptr_off(M->p, M->emb_r), ei = ptr_off(M->p, M->emb_i);
            CUdeviceptr rl = ptr_off(M->p, M->ridge_log_lam), al = ptr_off(M->p, M->ridge_alpha);
            void *au[] = {&read_r, &read_i, &W->ridge.pr, &W->ridge.pi, &W->ridge.inv, &BT, &H};
            launch_grid(K.cx_head32_unitnorm_fwd, BT * H, 1, DH32, au);
            if (cfg.use_ridge == 2) {
                CUdeviceptr a0r = ptr_off(M->p, M->ridge_A0r), a0i = ptr_off(M->p, M->ridge_A0i);
                void *ar[] = {&read_r, &read_i, &W->ridge.pr, &W->ridge.pi, &W->d_idx,
                              &er, &ei, &rl, &al, &a0r, &a0i, &W->fn_r, &W->fn_i,
                              &W->ridge.ur, &W->ridge.ui, &W->ridge.yr, &W->ridge.yi,
                              &W->ridge.Lr, &W->ridge.Li, &W->ridge.Br, &W->ridge.Bi,
                              &B, &T, &H, &save_ckpt};
                launch_grid(K.cx_ridge_prior32_fwd, B, H, DH32, ar);
            } else {
                void *ar[] = {&read_r, &read_i, &W->ridge.pr, &W->ridge.pi, &W->d_idx,
                              &er, &ei, &rl, &al, &W->fn_r, &W->fn_i,
                              &W->ridge.ur, &W->ridge.ui, &W->ridge.yr, &W->ridge.yi,
                              &W->ridge.Lr, &W->ridge.Li, &W->ridge.Br, &W->ridge.Bi,
                              &B, &T, &H, &save_ckpt};
                launch_grid(K.cx_ridge_mem32_fwd, B, H, DH32, ar);
            }
        }
        /* Re<e_b | psi> = fn_r @ head_r^T + fn_i @ head_i^T (+ Born-rule + lm_b) */
        CUdeviceptr h_r = ptr_off(M->p, cfg.use_untied_head ? M->lm_r : M->emb_r);
        CUdeviceptr h_i = ptr_off(M->p, cfg.use_untied_head ? M->lm_i : M->emb_i);
        if (cfg.use_born_head) {
            gpu_gemm(0, 1, BT, VOCAB, D,  1.0f, W->fn_r, h_r, 0.0f, W->log_r);
            gpu_gemm(0, 1, BT, VOCAB, D,  1.0f, W->fn_i, h_i, 1.0f, W->log_r);
            gpu_gemm(0, 1, BT, VOCAB, D,  1.0f, W->fn_i, h_r, 0.0f, W->log_m);
            gpu_gemm(0, 1, BT, VOCAB, D, -1.0f, W->fn_r, h_i, 1.0f, W->log_m);
            CUdeviceptr gam = ptr_off(M->p, M->lm_born);
            int voc = VOCAB;
            void *abn[] = {&W->log_r, &W->log_m, &gam, &W->logits, &BT, &voc};
            launch1d(K.born_logit_fwd, BT * VOCAB, 256, abn);
        } else {
            float logit_sc = (cfg.use_lie_step && !cfg.use_untied_head) ? (1.0f / sqrtf((float)D)) : 1.0f;
            gpu_gemm(0, 1, BT, VOCAB, D, logit_sc, W->fn_r, h_r, 0.0f, W->logits);
            gpu_gemm(0, 1, BT, VOCAB, D, logit_sc, W->fn_i, h_i, 1.0f, W->logits);
        }
        if (cfg.use_untied_head || cfg.use_born_head) {
            CUdeviceptr lb = ptr_off(M->p, M->lm_b);
            int voc = VOCAB;
            void *ab[] = {&W->logits, &lb, &BT, &voc};
            launch1d(K.add_row_bias, BT * VOCAB, 256, ab);
        }
    }
}

static void model_forward(Model *M, Workspace *W, int B, int T, int K_steps, int save_ckpt,
                          float *step_diff_out) {
    model_forward_kick(M, W, B, T, K_steps, save_ckpt, step_diff_out, 0.0f);
}

/* -------------------------------------------------------------------------
   Backward pass: computes loss + exact gradients into M->g
   ------------------------------------------------------------------------- */
static float model_loss_and_backward_acc(Model *M, Workspace *W, int B, int T, int K_steps, int valid_tokens,
                                         float contract_mu, float *ce_loss_out, int zero_grad, int grad_accum) {
    ModelCfg cfg = M->cfg;
    int BT = B * T, D = cfg.dim, H = cfg.n_heads, F = cfg.ffn_dim;
    int nBTD = BT * D, nBTF = BT * F, BTH = BT * H;
    int norm_blk = (D <= 128) ? 128 : 256;

    /* 1. Fused Cross-Entropy loss + dlogits */
    gpu_zero(W->d_loss, 1);
    float inv_cnt = (valid_tokens > 0) ? (g_grad_sign_scale * loss_scale() / (float)((double)valid_tokens * (double)grad_accum)) : 0.0f;
    CUdeviceptr nullp = 0;
    void *ax[] = {&W->logits, &W->d_tgt, &W->dlogits, &W->d_loss, &nullp, &inv_cnt, &BT, &T};
    launch_grid(K.xent256_fwd_bwd, BT, 1, VOCAB, ax);

    float loss_sum = 0.0f;
    CU_CHK(G.cuMemcpyDtoH(&loss_sum, W->d_loss, sizeof(float)));
    float mean_loss = (valid_tokens > 0) ? (loss_sum / (float)valid_tokens) : 0.0f;
    if (ce_loss_out) *ce_loss_out = mean_loss;

    /* Zero parameter gradients (only on microstep 0 when accumulating!) */
    if (zero_grad) gpu_zero(M->g, M->n_params);
    if (cfg.mixer_mode == 5 || cfg.mixer_mode == 7 || cfg.mixer_mode == 9
        || (cfg.mixer_mode >= 10 && cfg.ortho_rot > 0)) {
        int P = (cfg.mixer_mode == 9 || cfg.mixer_mode == 14) ? (DH32 / 2) : (DH / 2);
        int HP4 = H * P * 4;
        for (int l = 0; l < cfg.n_layers; l++) {
            gpu_zero(M->sl2c_dRr[l], (size_t)HP4);
            gpu_zero(M->sl2c_dRi[l], (size_t)HP4);
        }
    }
    if (cfg.use_holo) {
        size_t nK = (size_t)H * EMA_M * EMA_M;
        for (int l = 0; l < cfg.n_layers; l++) gpu_zero(M->bessel_dK[l], nK);
    }
    if (cfg.use_v0_skip) {
        gpu_zero(W->dv0r, (size_t)nBTD);
        gpu_zero(W->dv0i, (size_t)nBTD);
    }
    if (cfg.use_unet_skip && cfg.is_cx) {
        for (int k = 0; k < K_steps; k++) {
            gpu_zero(W->du_skip_r[k], (size_t)nBTD);
            gpu_zero(W->du_skip_i[k], (size_t)nBTD);
        }
    }

    /* 2. Backward through readout (+ optional untied head / depth superposition) + final norm_f */
    CUdeviceptr nf = ptr_off(M->p, M->norm_f), dnf = ptr_off(M->g, M->norm_f);
    gpu_zero(W->dzr, (size_t)nBTD);
    if (cfg.is_cx) gpu_zero(W->dzi, (size_t)nBTD);

    if (cfg.use_untied_head || cfg.use_born_head) {
        CUdeviceptr dlb = ptr_off(M->g, M->lm_b);
        int voc = VOCAB;
        void *ab[] = {&W->dlogits, &dlb, &BT, &voc};
        launch1d(K.sum_rows_bwd, VOCAB, 64, ab);
    }
    if (!cfg.is_cx) {
        size_t hr_off = cfg.use_untied_head ? M->lm_r : M->emb_r;
        gpu_gemm(0, 0, BT, D, VOCAB, 1.0f, W->dlogits, ptr_off(M->p, hr_off), 0.0f, W->tmpr);
        gpu_gemm(1, 0, VOCAB, D, BT, 1.0f, W->dlogits, W->fn_r, 1.0f, ptr_off(M->g, hr_off));
        void *an[] = {&W->tmpr2, &nf, &W->fn_ir, &W->tmpr, &W->dzr, &dnf, &BT, &D};
        launch_grid(K.rmsnorm_bwd, BT, 1, norm_blk, an);
    } else {
        size_t hr_off = cfg.use_untied_head ? M->lm_r : M->emb_r;
        size_t hi_off = cfg.use_untied_head ? M->lm_i : M->emb_i;
        if (cfg.use_born_head) {
            CUdeviceptr gam = ptr_off(M->p, M->lm_born), dgam = ptr_off(M->g, M->lm_born);
            int voc = VOCAB;
            void *abn[] = {&W->log_r, &W->log_m, &gam, &W->dlogits, &W->dlog_r, &W->dlog_m, &dgam, &BT, &voc};
            launch1d(K.born_logit_bwd, BT * VOCAB, 256, abn);
            /* r = fn_r @ h_r^T + fn_i @ h_i^T;  m = fn_i @ h_r^T - fn_r @ h_i^T */
            gpu_gemm(0, 0, BT, D, VOCAB,  1.0f, W->dlog_r, ptr_off(M->p, hr_off), 0.0f, W->tmpr);
            gpu_gemm(0, 0, BT, D, VOCAB, -1.0f, W->dlog_m, ptr_off(M->p, hi_off), 1.0f, W->tmpr);
            gpu_gemm(0, 0, BT, D, VOCAB,  1.0f, W->dlog_r, ptr_off(M->p, hi_off), 0.0f, W->tmpi);
            gpu_gemm(0, 0, BT, D, VOCAB,  1.0f, W->dlog_m, ptr_off(M->p, hr_off), 1.0f, W->tmpi);
            gpu_gemm(1, 0, VOCAB, D, BT,  1.0f, W->dlog_r, W->fn_r, 1.0f, ptr_off(M->g, hr_off));
            gpu_gemm(1, 0, VOCAB, D, BT,  1.0f, W->dlog_m, W->fn_i, 1.0f, ptr_off(M->g, hr_off));
            gpu_gemm(1, 0, VOCAB, D, BT,  1.0f, W->dlog_r, W->fn_i, 1.0f, ptr_off(M->g, hi_off));
            gpu_gemm(1, 0, VOCAB, D, BT, -1.0f, W->dlog_m, W->fn_r, 1.0f, ptr_off(M->g, hi_off));
        } else {
            float logit_sc = (cfg.use_lie_step && !cfg.use_untied_head) ? (1.0f / sqrtf((float)D)) : 1.0f;
            gpu_gemm(0, 0, BT, D, VOCAB, logit_sc, W->dlogits, ptr_off(M->p, hr_off), 0.0f, W->tmpr);
            gpu_gemm(0, 0, BT, D, VOCAB, logit_sc, W->dlogits, ptr_off(M->p, hi_off), 0.0f, W->tmpi);
            gpu_gemm(1, 0, VOCAB, D, BT, logit_sc, W->dlogits, W->fn_r, 1.0f, ptr_off(M->g, hr_off));
            gpu_gemm(1, 0, VOCAB, D, BT, logit_sc, W->dlogits, W->fn_i, 1.0f, ptr_off(M->g, hi_off));
        }
        /* V3-3: Auxiliary Multi-Byte Prediction (t+2, t+3) during training ONLY (ZERO eval/inference cost!) */
        if (cfg.use_mtp && T > 3 && valid_tokens == BT) {
            const float mtp_w[2] = {0.25f, 0.15f};
            const size_t mr_off[2] = {M->mtp1_r, M->mtp2_r};
            const size_t mi_off[2] = {M->mtp1_i, M->mtp2_i};
            for (int mi = 0; mi < 2; mi++) {
                int sh = mi + 1;
                void *ash[] = {&W->d_tgt, &W->d_tgt_mtp, &B, &T, &sh};
                launch1d(K.shift_targets, BT, 256, ash);
                gpu_cx_linear_fwd(BT, D, D, W->fn_r, W->fn_i,
                                  ptr_off(M->p, mr_off[mi]), ptr_off(M->p, mi_off[mi]), W->mtp_hr, W->mtp_hi);
                gpu_gemm(0, 1, BT, VOCAB, D, 1.0f, W->mtp_hr, ptr_off(M->p, hr_off), 0.0f, W->logits);
                gpu_gemm(0, 1, BT, VOCAB, D, 1.0f, W->mtp_hi, ptr_off(M->p, hi_off), 1.0f, W->logits);
                if (cfg.use_untied_head) {
                    CUdeviceptr lb = ptr_off(M->p, M->lm_b);
                    int voc = VOCAB;
                    void *ab[] = {&W->logits, &lb, &BT, &voc};
                    launch1d(K.add_row_bias, BT * VOCAB, 256, ab);
                }
                int v_mtp = B * (T - sh);
                float inv_m = loss_scale() * mtp_w[mi] / (float)((double)v_mtp * (double)grad_accum);
                gpu_zero(W->d_loss, 1);
                void *axm[] = {&W->logits, &W->d_tgt_mtp, &W->dlogits, &W->d_loss, &nullp, &inv_m, &BT, &T};
                launch_grid(K.xent256_fwd_bwd, BT, 1, VOCAB, axm);
                if (cfg.use_untied_head) {
                    CUdeviceptr dlb = ptr_off(M->g, M->lm_b);
                    int voc = VOCAB;
                    void *ab[] = {&W->dlogits, &dlb, &BT, &voc};
                    launch1d(K.sum_rows_bwd, VOCAB, 64, ab);
                }
                gpu_gemm(0, 0, BT, D, VOCAB, 1.0f, W->dlogits, ptr_off(M->p, hr_off), 0.0f, W->mtp_dhr);
                gpu_gemm(0, 0, BT, D, VOCAB, 1.0f, W->dlogits, ptr_off(M->p, hi_off), 0.0f, W->mtp_dhi);
                gpu_gemm(1, 0, VOCAB, D, BT, 1.0f, W->dlogits, W->mtp_hr, 1.0f, ptr_off(M->g, hr_off));
                gpu_gemm(1, 0, VOCAB, D, BT, 1.0f, W->dlogits, W->mtp_hi, 1.0f, ptr_off(M->g, hi_off));
                gpu_cx_linear_bwd(BT, D, D, W->fn_r, W->fn_i,
                                  ptr_off(M->p, mr_off[mi]), ptr_off(M->p, mi_off[mi]),
                                  W->mtp_dhr, W->mtp_dhi, W->tmpr, W->tmpi, 1.0f,
                                  ptr_off(M->g, mr_off[mi]), ptr_off(M->g, mi_off[mi]));
            }
        }
        if (cfg.use_ridge) {
            CUdeviceptr er = ptr_off(M->p, M->emb_r), ei = ptr_off(M->p, M->emb_i);
            CUdeviceptr rl = ptr_off(M->p, M->ridge_log_lam), al = ptr_off(M->p, M->ridge_alpha);
            CUdeviceptr der = ptr_off(M->g, M->emb_r), dei = ptr_off(M->g, M->emb_i);
            CUdeviceptr drl = ptr_off(M->g, M->ridge_log_lam), dal = ptr_off(M->g, M->ridge_alpha);
            /* dqr/dqi and dkr/dki are free until the following output gate. */
            if (cfg.use_ridge == 2) {
                CUdeviceptr a0r = ptr_off(M->p, M->ridge_A0r), a0i = ptr_off(M->p, M->ridge_A0i);
                CUdeviceptr da0r = ptr_off(M->g, M->ridge_A0r), da0i = ptr_off(M->g, M->ridge_A0i);
                void *ar[] = {&W->ridge.pr, &W->ridge.pi, &W->d_idx, &er, &ei, &rl, &al,
                              &a0r, &a0i, &W->tmpr, &W->tmpi, &W->ridge.ur, &W->ridge.ui,
                              &W->ridge.yr, &W->ridge.yi, &W->ridge.Lr, &W->ridge.Li,
                              &W->ridge.Br, &W->ridge.Bi, &W->dqr, &W->dqi, &der, &dei,
                              &drl, &dal, &da0r, &da0i, &B, &T, &H};
                launch_grid(K.cx_ridge_prior32_bwd, B, H, DH32, ar);
            } else {
                void *ar[] = {&W->ridge.pr, &W->ridge.pi, &W->d_idx, &er, &ei, &rl, &al,
                              &W->tmpr, &W->tmpi, &W->ridge.ur, &W->ridge.ui,
                              &W->ridge.yr, &W->ridge.yi, &W->ridge.Lr, &W->ridge.Li,
                              &W->ridge.Br, &W->ridge.Bi, &W->dqr, &W->dqi, &der, &dei,
                              &drl, &dal, &B, &T, &H};
                launch_grid(K.cx_ridge_mem32_bwd, B, H, DH32, ar);
            }
            void *au[] = {&W->ridge.pr, &W->ridge.pi, &W->ridge.inv,
                          &W->dqr, &W->dqi, &W->dkr, &W->dki, &BT, &H};
            launch_grid(K.cx_head32_unitnorm_bwd, BTH, 1, DH32, au);
            float one = 1.0f;
            void *adr[] = {&W->tmpr, &W->dkr, &one, &nBTD};
            void *adi[] = {&W->tmpi, &W->dki, &one, &nBTD};
            launch1d(K.add_scaled_vec, nBTD, 256, adr);
            launch1d(K.add_scaled_vec, nBTD, 256, adi);
        }
        if (cfg.use_ngram > 0 && cfg.use_ng_out) {
            /* Backprop through final phase-gated holographic readout WITHOUT touching W->tmpr2/tmpi2! */
            int ng_mask = cfg.use_ngram - 1, ng_dim = cfg.ng_dim ? cfg.ng_dim : NG_DIM;
            CUdeviceptr dnbo = ptr_off(M->g, M->ngo_bias);
            int pg_blk = (D <= 128) ? 128 : (D <= 256 ? 256 : 512);
            void *ago[] = {&W->ngo_raw_r, &W->ngo_raw_i, &W->ngo_proj_r, &W->ngo_proj_i, &W->ngo_gate,
                           &W->tmpr, &W->tmpi, &W->dqr, &W->dqi, &W->dkr, &W->dki, &dnbo, &BT, &D};
            launch_grid(K.cx_phase_gate_add_bwd, BT, 1, pg_blk, ago);
            CU_CHK(G.cuMemcpyDtoD(W->tmpr, W->dqr, (size_t)nBTD * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(W->tmpi, W->dqi, (size_t)nBTD * sizeof(float)));
            gpu_cx_linear_bwd(BT, D, ng_dim, W->ng_raw_r, W->ng_raw_i,
                              ptr_off(M->p, M->wngor), ptr_off(M->p, M->wngoi),
                              W->dkr, W->dki, W->dng_raw_r, W->dng_raw_i, 0.0f,
                              ptr_off(M->g, M->wngor), ptr_off(M->g, M->wngoi));
            CUdeviceptr dntr = ptr_off(M->g, M->ng_tab_r), dnti = ptr_off(M->g, M->ng_tab_i);
            if (cfg.use_ngram_v4) {
                CUdeviceptr ntr = ptr_off(M->p, M->ng_tab_r), nti = ptr_off(M->p, M->ng_tab_i);
                CUdeviceptr nwr = ptr_off(M->p, M->ng_wr), nwi = ptr_off(M->p, M->ng_wi);
                CUdeviceptr dnwr = ptr_off(M->g, M->ng_wr), dnwi = ptr_off(M->g, M->ng_wi);
                void *ano[] = {&W->d_idx, &ntr, &nti, &nwr, &nwi, &W->dng_raw_r, &W->dng_raw_i,
                               &dntr, &dnti, &dnwr, &dnwi, &B, &T, &ng_mask, &ng_dim};
                launch_grid(K.cx_ngram_v4_bwd, BT, 1, ng_dim, ano);
            } else {
                void *ano[] = {&W->d_idx, &W->dng_raw_r, &W->dng_raw_i, &dntr, &dnti, &B, &T, &ng_mask, &ng_dim};
                launch_grid(K.cx_ngram_hash_bwd, BT, 1, ng_dim, ano);
            }
        }
        if (cfg.use_depth_res) {
            gpu_zero(W->dfin_r, (size_t)nBTD);
            gpu_zero(W->dfin_i, (size_t)nBTD);
            void *an[] = {&W->tmpr2, &W->tmpi2, &nf, &W->fn_ir, &W->tmpr, &W->tmpi, &W->dfin_r, &W->dfin_i, &dnf, &BT, &D};
            launch_grid(K.cx_rmsnorm_bwd, BT, 1, norm_blk, an);
            CUdeviceptr darL = ptr_off(M->p, M->depth_ar + (size_t)cfg.default_K);
            CUdeviceptr daiL = ptr_off(M->p, M->depth_ai + (size_t)cfg.default_K);
            CUdeviceptr gdarL = ptr_off(M->g, M->depth_ar + (size_t)cfg.default_K);
            CUdeviceptr gdaiL = ptr_off(M->g, M->depth_ai + (size_t)cfg.default_K);
            void *adb[] = {&W->xlast_r, &W->xlast_i, &W->dfin_r, &W->dfin_i, &darL, &daiL,
                           &W->dzr, &W->dzi, &gdarL, &gdaiL, &nBTD};
            launch_grid(K.cx_add_complex_scaled_bwd, 128, 1, 256, adb);
        } else {
            void *an[] = {&W->tmpr2, &W->tmpi2, &nf, &W->fn_ir, &W->tmpr, &W->tmpi, &W->dzr, &W->dzi, &dnf, &BT, &D};
            launch_grid(K.cx_rmsnorm_bwd, BT, 1, norm_blk, an);
        }
    }

    /* Optional contracting-attractor fixed-point penalty on final loop step:
       L_contract = 0.5 * mu * mean(||psi^(K) - psi^(K-1)||^2)
       (Reuses W->fn_r/fn_i, which are idle after readout bwd, to hold Delta = psi^(K) - psi^(K-1)) */
    double contract_loss = 0.0;
    float contract_scale = 0.0f;
    if (cfg.looped && cfg.is_cx && contract_mu > 0.0f && K_steps >= 2) {
        StepAct *last = &W->S[K_steps - 1];
        float neg1 = -1.0f;
        CU_CHK(G.cuMemcpyDtoD(W->fn_r, W->tmpr2, (size_t)nBTD * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(W->fn_i, W->tmpi2, (size_t)nBTD * sizeof(float)));
        void *sr[] = {&W->fn_r, &last->in_r, &neg1, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, sr);
        void *si[] = {&W->fn_i, &last->in_i, &neg1, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, si);
        gpu_zero(W->d_gnorm, 1);
        void *dr[] = {&W->fn_r, &W->fn_r, &W->d_gnorm, &nBTD}; launch_grid(K.dot_reduce_partial, 64, 1, 256, dr);
        void *di[] = {&W->fn_i, &W->fn_i, &W->d_gnorm, &nBTD}; launch_grid(K.dot_reduce_partial, 64, 1, 256, di);
        float sd = 0.0f;
        CU_CHK(G.cuMemcpyDtoH(&sd, W->d_gnorm, sizeof(float)));
        contract_loss = 0.5 * (double)contract_mu * (double)sd / (double)(2 * nBTD);
        contract_scale = loss_scale() * contract_mu / (float)(2 * nBTD);
        void *gr[] = {&W->dzr, &W->fn_r, &contract_scale, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, gr);
        void *gi[] = {&W->dzi, &W->fn_i, &contract_scale, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, gi);
    }

    float h_step = 1.0f, h_inj = 0.0f;
    if (cfg.looped) {
        CU_CHK(G.cuMemcpyDtoH(&h_step, ptr_off(M->p, M->step_h), sizeof(float)));
        CU_CHK(G.cuMemcpyDtoH(&h_inj,  ptr_off(M->p, M->inj_alpha), sizeof(float)));
        gpu_zero(W->dz0r, (size_t)nBTD);
        if (cfg.is_cx) gpu_zero(W->dz0i, (size_t)nBTD);
    } else if (cfg.huginn_mode && cfg.is_cx) {
        CU_CHK(G.cuMemcpyDtoH(&h_inj, ptr_off(M->p, M->huginn_alpha), sizeof(float)));
        gpu_zero(W->huginn_danc_r, (size_t)nBTD);
        gpu_zero(W->huginn_danc_i, (size_t)nBTD);
    }

    if (cfg.use_dirac_hc && cfg.is_cx) {
        CU_CHK(G.cuMemcpyDtoD(W->dLr, W->dzr, (size_t)nBTD * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(W->dLi, W->dzi, (size_t)nBTD * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(W->dRr, W->dzr, (size_t)nBTD * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(W->dRi, W->dzi, (size_t)nBTD * sizeof(float)));
    }

    /* 3. Reverse through layers / loop steps */
    int n_bwd_steps = cfg.huginn_mode ? (2 + 3 * W->huginn_cur_r_bptt) : K_steps;
    for (int k = n_bwd_steps - 1; k >= 0; k--) {
        int l = cfg.huginn_mode ? ((k == 0) ? 0 : ((k == n_bwd_steps - 1) ? 4 : (1 + ((k - 1) % 3))))
                                : (cfg.looped ? 0 : (k % cfg.n_layers));
        LayerOff *o = &M->L[l];
        StepAct *s = W->grad_ckpt ? &W->S[0] : &W->S[k];

        if (cfg.huginn_mode && cfg.is_cx) {
            if (k > 0 && k < n_bwd_steps - 1) {
                int b_idx = (k - 1) / 3, c_idx = (k - 1) % 3;
                if (c_idx == 2 && b_idx < W->huginn_cur_r_bptt - 1) {
                    /* Backprop across L3 -> L1 cycle-boundary bridge Q_cyc in U(32)^H */
                    CUdeviceptr qcr = ptr_off(M->p, M->q_cyc_r), qci = ptr_off(M->p, M->q_cyc_i);
                    CUdeviceptr dqcr = ptr_off(M->g, M->q_cyc_r), dqci = ptr_off(M->g, M->q_cyc_i);
                    int gu_blk = (BT < 32) ? BT : 32;
                    void *abqu[] = {&W->dzr, &W->dzi, &s->pre_ret_r, &s->pre_ret_i, &dqcr, &dqci, &BT, &H};
                    launch_grid(K.cx_head32_gauge_bwd_u, gu_blk, H, 256, abqu);
                    gpu_zero(W->tmpr, (size_t)nBTD);
                    gpu_zero(W->tmpi, (size_t)nBTD);
                    void *abqx[] = {&W->dzr, &W->dzi, &qcr, &qci, &W->tmpr, &W->tmpi, &BT, &H};
                    launch_grid(K.cx_head32_gauge_bwd_x, (BT + 63) / 64, H, 256, abqx);
                    CU_CHK(G.cuMemcpyDtoD(W->dzr, W->tmpr, (size_t)nBTD * sizeof(float)));
                    CU_CHK(G.cuMemcpyDtoD(W->dzi, W->tmpi, (size_t)nBTD * sizeof(float)));
                }
            } else if (k == 0) {
                /* Truncated-BPTT Zeeman anchor junction: dz_pre = (r_pre > 0 ? 0 : dz_loop0) + dS_anc */
                if (W->huginn_cur_r_pre > 0) {
                    CU_CHK(G.cuMemcpyDtoD(W->dzr, W->huginn_danc_r, (size_t)nBTD * sizeof(float)));
                    CU_CHK(G.cuMemcpyDtoD(W->dzi, W->huginn_danc_i, (size_t)nBTD * sizeof(float)));
                } else {
                    float one_a = 1.0f;
                    void *aar[] = {&W->dzr, &W->huginn_danc_r, &one_a, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, aar);
                    void *aai[] = {&W->dzi, &W->huginn_danc_i, &one_a, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, aai);
                }
            }
        }

        /* Spinor-V7: Mid-layer Differentiable Complex Ridge backward at output of layer L/2 - 1 */
        if (cfg.use_mid_ridge && cfg.is_cx && k == (cfg.n_layers / 2 - 1) && K_steps >= 2) {
            CUdeviceptr dxm_r = cfg.use_dirac_hc ? W->dLr : W->dzr;
            CUdeviceptr dxm_i = cfg.use_dirac_hc ? W->dLi : W->dzi;
            CUdeviceptr rl   = ptr_off(M->p, M->mid_ridge_log_lam);
            CUdeviceptr al   = ptr_off(M->p, M->mid_ridge_alpha);
            CUdeviceptr a0r  = ptr_off(M->p, M->mid_ridge_A0r);
            CUdeviceptr a0i  = ptr_off(M->p, M->mid_ridge_A0i);
            CUdeviceptr drl  = ptr_off(M->g, M->mid_ridge_log_lam);
            CUdeviceptr dal  = ptr_off(M->g, M->mid_ridge_alpha);
            CUdeviceptr da0r = ptr_off(M->g, M->mid_ridge_A0r);
            CUdeviceptr da0i = ptr_off(M->g, M->mid_ridge_A0i);
            if (cfg.use_mid_ridge == 1) {
                CUdeviceptr er  = ptr_off(M->p, M->emb_r), ei  = ptr_off(M->p, M->emb_i);
                CUdeviceptr der = ptr_off(M->g, M->emb_r), dei = ptr_off(M->g, M->emb_i);
                void *ar[] = {&W->mid_ridge.pr, &W->mid_ridge.pi, &W->d_idx, &er, &ei, &rl, &al,
                              &a0r, &a0i, &dxm_r, &dxm_i, &W->mid_ridge.ur, &W->mid_ridge.ui,
                              &W->mid_ridge.yr, &W->mid_ridge.yi, &W->mid_ridge.Lr, &W->mid_ridge.Li,
                              &W->mid_ridge.Br, &W->mid_ridge.Bi, &W->dqr, &W->dqi, &der, &dei,
                              &drl, &dal, &da0r, &da0i, &B, &T, &H};
                launch_grid(K.cx_ridge_prior32_bwd, B, H, DH32, ar);
            } else {
                void *ar[] = {&W->mid_ridge.pr, &W->mid_ridge.pi, &rl, &al,
                              &a0r, &a0i, &dxm_r, &dxm_i, &W->mid_ridge.ur, &W->mid_ridge.ui,
                              &W->mid_ridge.yr, &W->mid_ridge.yi, &W->mid_ridge.Lr, &W->mid_ridge.Li,
                              &W->mid_ridge.Br, &W->mid_ridge.Bi, &W->dqr, &W->dqi,
                              &drl, &dal, &da0r, &da0i, &B, &T, &H};
                launch_grid(K.cx_ridge_state32_bwd, B, H, DH32, ar);
            }
            void *au[] = {&W->mid_ridge.pr, &W->mid_ridge.pi, &W->mid_ridge.inv,
                          &W->dqr, &W->dqi, &W->dkr, &W->dki, &BT, &H};
            launch_grid(K.cx_head32_unitnorm_bwd, BTH, 1, DH32, au);
            float one = 1.0f;
            void *adr[] = {&dxm_r, &W->dkr, &one, &nBTD};
            void *adi[] = {&dxm_i, &W->dki, &one, &nBTD};
            launch1d(K.add_scaled_vec, nBTD, 256, adr);
            launch1d(K.add_scaled_vec, nBTD, 256, adi);
        }

        /* V2-10: Contextual Layer-1 Holographic Byte-NGram backward at output of Layer 0 */
        if (cfg.use_ngram > 0 && cfg.use_ngram_l1 && cfg.is_cx && k == 0 && n_bwd_steps >= 2) {
            CUdeviceptr dx1r = cfg.use_dirac_hc ? W->dLr : W->dzr;
            CUdeviceptr dx1i = cfg.use_dirac_hc ? W->dLi : W->dzi;
            if (cfg.use_spin_bilin) {
                gpu_zero(W->tmpr, (size_t)nBTD);
                gpu_zero(W->tmpi, (size_t)nBTD);
                void *as1[] = {&W->ng1_ret_r, &W->ng1_ret_i, &W->ng1_ret_ir, &dx1r, &dx1i, &W->tmpr, &W->tmpi, &BT, &D};
                launch_grid(K.cx_sphere_bwd, BT, 1, norm_blk, as1);
                CU_CHK(G.cuMemcpyDtoD(dx1r, W->tmpr, (size_t)nBTD * sizeof(float)));
                CU_CHK(G.cuMemcpyDtoD(dx1i, W->tmpi, (size_t)nBTD * sizeof(float)));
            }
            CUdeviceptr dnb1 = ptr_off(M->g, M->ng1_bias);
            int pg_blk = (D <= 128) ? 128 : (D <= 256 ? 256 : 512);
            void *ag1[] = {&W->x1_raw_r, &W->x1_raw_i, &W->ng1_proj_r, &W->ng1_proj_i, &W->ng1_gate,
                           &dx1r, &dx1i, &W->tmpr, &W->tmpi, &W->tmpr2, &W->tmpi2, &dnb1, &BT, &D};
            launch_grid(K.cx_phase_gate_add_bwd, BT, 1, pg_blk, ag1);
            CU_CHK(G.cuMemcpyDtoD(dx1r, W->tmpr, (size_t)nBTD * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(dx1i, W->tmpi, (size_t)nBTD * sizeof(float)));
            int ng_mask = cfg.use_ngram - 1, ng_dim = cfg.ng_dim ? cfg.ng_dim : NG_DIM;
            gpu_cx_linear_bwd(BT, D, ng_dim, W->ng_raw_r, W->ng_raw_i,
                              ptr_off(M->p, M->wng1r), ptr_off(M->p, M->wng1i),
                              W->tmpr2, W->tmpi2, W->dng_raw_r, W->dng_raw_i, 0.0f,
                              ptr_off(M->g, M->wng1r), ptr_off(M->g, M->wng1i));
            CUdeviceptr dntr = ptr_off(M->g, M->ng_tab_r), dnti = ptr_off(M->g, M->ng_tab_i);
            if (cfg.use_ngram_v4) {
                CUdeviceptr ntr = ptr_off(M->p, M->ng_tab_r), nti = ptr_off(M->p, M->ng_tab_i);
                CUdeviceptr nwr = ptr_off(M->p, M->ng_wr), nwi = ptr_off(M->p, M->ng_wi);
                CUdeviceptr dnwr = ptr_off(M->g, M->ng_wr), dnwi = ptr_off(M->g, M->ng_wi);
                void *an1[] = {&W->d_idx, &ntr, &nti, &nwr, &nwi, &W->dng_raw_r, &W->dng_raw_i,
                               &dntr, &dnti, &dnwr, &dnwi, &B, &T, &ng_mask, &ng_dim};
                launch_grid(K.cx_ngram_v4_bwd, BT, 1, ng_dim, an1);
            } else {
                void *an1[] = {&W->d_idx, &W->dng_raw_r, &W->dng_raw_i, &dntr, &dnti, &B, &T, &ng_mask, &ng_dim};
                launch_grid(K.cx_ngram_hash_bwd, BT, 1, ng_dim, an1);
            }
        }

        /* Activation checkpointing: recompute layer k intermediates into S[0] right before layer bwd */
        if (W->grad_ckpt) {
            CUdeviceptr _or = 0, _oi = 0;
            model_layer_forward(M, W, B, T, K_steps, k, 1, h_step, h_inj,
                                W->ck_L_r[k], W->ck_L_i[k], W->ck_R_r[k], W->ck_R_i[k], s, &_or, &_oi);
        }

        /* If looped: backprop through parameter-free spherical retraction and damped relaxation:
           pre_ret = (1 - h_inj) * mid + h_step * ffn_out + h_inj * z0 */
        float mid_skip = 1.0f;
        if (cfg.looped) {
            gpu_zero(W->tmpr, (size_t)nBTD);
            gpu_zero(W->tmpi, (size_t)nBTD);
            void *an[] = {&s->pre_ret_r, &s->pre_ret_i, &s->ret_ir, &W->dzr, &W->dzi, &W->tmpr, &W->tmpi, &BT, &D};
            launch_grid(K.cx_sphere_bwd, BT, 1, norm_blk, an);
            /* dz is now d(pre_ret) */
            CU_CHK(G.cuMemcpyDtoD(W->dzr, W->tmpr, (size_t)nBTD * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(W->dzi, W->tmpi, (size_t)nBTD * sizeof(float)));

            /* d(inj_alpha) += dot(dz, z0 - mid); dz0 += h_inj * dz */
            float neg1 = -1.0f;
            CUdeviceptr dinj = ptr_off(M->g, M->inj_alpha);
            CU_CHK(G.cuMemcpyDtoD(W->tmpr2, W->z0_r, (size_t)nBTD * sizeof(float)));
            void *m1[] = {&W->tmpr2, &s->mid_r, &neg1, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, m1);
            void *ad1[] = {&W->dzr, &W->tmpr2, &dinj, &nBTD}; launch_grid(K.dot_reduce_partial, 64, 1, 256, ad1);

            CU_CHK(G.cuMemcpyDtoD(W->tmpi2, W->z0_i, (size_t)nBTD * sizeof(float)));
            void *m2[] = {&W->tmpi2, &s->mid_i, &neg1, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, m2);
            void *ad2[] = {&W->dzi, &W->tmpi2, &dinj, &nBTD}; launch_grid(K.dot_reduce_partial, 64, 1, 256, ad2);

            void *ai1[] = {&W->dz0r, &W->dzr, &h_inj, &nBTD};
            void *ai2[] = {&W->dz0i, &W->dzi, &h_inj, &nBTD};
            launch1d(K.add_scaled_vec, nBTD, 256, ai1);
            launch1d(K.add_scaled_vec, nBTD, 256, ai2);

            /* d(step_h) += dot(dz, (pre_ret - (1-h_inj)*mid - h_inj*z0) / h_step) */
            if (fabsf(h_step) > 1e-6f) {
                float neg_keep = -(1.0f - h_inj), neg_inj = -h_inj, inv_h = 1.0f / h_step;
                CUdeviceptr dsh = ptr_off(M->g, M->step_h);
                CU_CHK(G.cuMemcpyDtoD(W->tmpr2, s->pre_ret_r, (size_t)nBTD * sizeof(float)));
                void *s1[] = {&W->tmpr2, &s->mid_r, &neg_keep, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, s1);
                void *s2[] = {&W->tmpr2, &W->z0_r, &neg_inj, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, s2);
                void *s3[] = {&W->tmpr2, &W->tmpr2, &inv_h, &nBTD}; launch1d(K.scale_vec, nBTD, 256, s3);
                void *s4[] = {&W->dzr, &W->tmpr2, &dsh, &nBTD}; launch_grid(K.dot_reduce_partial, 64, 1, 256, s4);

                CU_CHK(G.cuMemcpyDtoD(W->tmpi2, s->pre_ret_i, (size_t)nBTD * sizeof(float)));
                void *t1[] = {&W->tmpi2, &s->mid_i, &neg_keep, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, t1);
                void *t2[] = {&W->tmpi2, &W->z0_i, &neg_inj, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, t2);
                void *t3[] = {&W->tmpi2, &W->tmpi2, &inv_h, &nBTD}; launch1d(K.scale_vec, nBTD, 256, t3);
                void *t4[] = {&W->dzi, &W->tmpi2, &dsh, &nBTD}; launch_grid(K.dot_reduce_partial, 64, 1, 256, t4);
            }
            mid_skip = 1.0f - h_inj;
        }

        /* FFN backward: residual adds h_step * ffn_out; skip path into mid is scaled by mid_skip */
        if (cfg.use_dirac_hc && cfg.is_cx) {
            CUdeviceptr df = ptr_off(M->p, o->dirac_f), ddf = ptr_off(M->g, o->dirac_f);
            void *amx[] = {&s->dL_mid_r, &s->dL_mid_i, &s->dR_mid_r, &s->dR_mid_i, &s->y_ffn_r, &s->y_ffn_i,
                           &df, &W->dLr, &W->dLi, &W->dRr, &W->dRi,
                           &W->dLr, &W->dLi, &W->dRr, &W->dRi, &W->tmpr, &W->tmpi, &ddf, &nBTD};
            launch_grid(K.dirac_mix_bwd, 128, 1, 256, amx);
            gpu_zero(W->dzr, (size_t)nBTD);
            gpu_zero(W->dzi, (size_t)nBTD);
        } else if (cfg.use_lie_step && cfg.is_cx) {
            int k_idx = k % cfg.default_K;
            CUdeviceptr lhf = ptr_off(M->p, M->lie_hf + (size_t)k_idx * H);
            CUdeviceptr dlhf = ptr_off(M->g, M->lie_hf + (size_t)k_idx * H);
            void *alb[] = {&s->mid_r, &s->mid_i, &s->y_ffn_r, &s->y_ffn_i, &lhf,
                           &W->dzr, &W->dzi, &W->dLr, &W->dLi, &W->tmpr, &W->tmpi, &dlhf, &BT, &H};
            launch_grid(K.cx_lie_exp_step_bwd, BTH, 1, DH32, alb);
            CU_CHK(G.cuMemcpyDtoD(W->dzr, W->dLr, (size_t)nBTD * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(W->dzi, W->dLi, (size_t)nBTD * sizeof(float)));
        } else if (cfg.use_spin_bilin && cfg.is_cx) {
            CUdeviceptr spf = ptr_off(M->p, o->spin_f), dspf = ptr_off(M->g, o->spin_f);
            void *asb2[] = {&s->mid_r, &s->mid_i, &s->y_ffn_r, &s->y_ffn_i, &spf,
                            &W->dzr, &W->dzi, &W->dLr, &W->dLi, &W->tmpr, &W->tmpi, &dspf, &BT, &D};
            launch_grid(K.cx_spin_mobius_step_bwd, BT, 1, norm_blk, asb2);
            CU_CHK(G.cuMemcpyDtoD(W->dzr, W->dLr, (size_t)nBTD * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(W->dzi, W->dLi, (size_t)nBTD * sizeof(float)));
            if (cfg.huginn_mode && l >= 1 && l <= 3) {
                CUdeviceptr dha = ptr_off(M->g, M->huginn_alpha);
                void *adr1[] = {&W->tmpr, &W->huginn_spre_r, &dha, &nBTD}; launch_grid(K.dot_reduce_partial, 64, 1, 256, adr1);
                void *adi1[] = {&W->tmpi, &W->huginn_spre_i, &dha, &nBTD}; launch_grid(K.dot_reduce_partial, 64, 1, 256, adi1);
                void *aar1[] = {&W->huginn_danc_r, &W->tmpr, &h_inj, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, aar1);
                void *aai1[] = {&W->huginn_danc_i, &W->tmpi, &h_inj, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, aai1);
            }
        } else {
            if (h_step != 1.0f) {
                void *sc1[] = {&W->tmpr, &W->dzr, &h_step, &nBTD}; launch1d(K.scale_vec, nBTD, 256, sc1);
                if (cfg.is_cx) { void *sc2[] = {&W->tmpi, &W->dzi, &h_step, &nBTD}; launch1d(K.scale_vec, nBTD, 256, sc2); }
            } else {
                CU_CHK(G.cuMemcpyDtoD(W->tmpr, W->dzr, (size_t)nBTD * sizeof(float)));
                if (cfg.is_cx) CU_CHK(G.cuMemcpyDtoD(W->tmpi, W->dzi, (size_t)nBTD * sizeof(float)));
            }
            if (mid_skip != 1.0f) {
                void *sk1[] = {&W->dzr, &W->dzr, &mid_skip, &nBTD}; launch1d(K.scale_vec, nBTD, 256, sk1);
                if (cfg.is_cx) { void *sk2[] = {&W->dzi, &W->dzi, &mid_skip, &nBTD}; launch1d(K.scale_vec, nBTD, 256, sk2); }
            }
        }

        if (!cfg.is_cx) {
            /* w3 bwd: dsr = tmpr @ w3r; dw3r += tmpr^T @ s_r */
            gpu_gemm(0, 0, BT, F, D, 1.0f, W->tmpr, ptr_off(M->p, o->w3r), 0.0f, W->dsr);
            gpu_gemm(1, 0, D, F, BT, 1.0f, W->tmpr, s->s_r, 1.0f, ptr_off(M->g, o->w3r));
            void *as[] = {&s->u_r, &s->v_r, &W->dsr, &W->dur, &W->dfr, &nBTF};
            launch1d(K.swiglu_bwd, nBTF, 256, as);
            /* w1 & w2 bwd into tmpr (dn2_r) */
            gpu_gemm(0, 0, BT, D, F, 1.0f, W->dur, ptr_off(M->p, o->w1r), 0.0f, W->tmpr);
            gpu_gemm(0, 0, BT, D, F, 1.0f, W->dfr, ptr_off(M->p, o->w2r), 1.0f, W->tmpr);
            gpu_gemm(1, 0, F, D, BT, 1.0f, W->dur, s->n2_r, 1.0f, ptr_off(M->g, o->w1r));
            gpu_gemm(1, 0, F, D, BT, 1.0f, W->dfr, s->n2_r, 1.0f, ptr_off(M->g, o->w2r));
            /* Norm 2 bwd accumulates into dzr (= dmid_r) */
            CUdeviceptr nw2 = ptr_off(M->p, o->norm2), dnw2 = ptr_off(M->g, o->norm2);
            void *an2[] = {&s->mid_r, &nw2, &s->ir2, &W->tmpr, &W->dzr, &dnw2, &BT, &D};
            launch_grid(K.rmsnorm_bwd, BT, 1, norm_blk, an2);
        } else {
            if (cfg.use_spin_bilin) {
                gpu_cx_linear_bwd(BT, D, D, s->mid_r, s->mid_i, ptr_off(M->p, o->wlin_r), ptr_off(M->p, o->wlin_i),
                                  W->tmpr, W->tmpi, W->dzr, W->dzi, 1.0f, ptr_off(M->g, o->wlin_r), ptr_off(M->g, o->wlin_i));
            }
            gpu_cx_linear_bwd(BT, D, F, s->s_r, s->s_i, ptr_off(M->p, o->w3r), ptr_off(M->p, o->w3i),
                              W->tmpr, W->tmpi, W->dsr, W->dsi, 0.0f, ptr_off(M->g, o->w3r), ptr_off(M->g, o->w3i));
            if (cfg.use_spin_bilin) {
                CUdeviceptr b1r = ptr_off(M->p, o->b1r), b1i = ptr_off(M->p, o->b1i);
                CUdeviceptr b2r = ptr_off(M->p, o->b2r), b2i = ptr_off(M->p, o->b2i);
                void *abh[] = {&s->u_r, &s->u_i, &s->v_r, &s->v_i, &b1r, &b1i, &b2r, &b2i,
                               &W->dsr, &W->dsi, &W->dur, &W->dui, &W->dfr, &W->dfi, &BT, &F};
                launch1d(K.cx_bilin_hadamard_bwd, nBTF, 256, abh);
                CUdeviceptr db1r = ptr_off(M->g, o->b1r), db1i = ptr_off(M->g, o->b1i);
                CUdeviceptr db2r = ptr_off(M->g, o->b2r), db2i = ptr_off(M->g, o->b2i);
                void *as1r[] = {&W->dur, &db1r, &BT, &F}; launch1d(K.sum_rows_bwd, F, 64, as1r);
                void *as1i[] = {&W->dui, &db1i, &BT, &F}; launch1d(K.sum_rows_bwd, F, 64, as1i);
                void *as2r[] = {&W->dfr, &db2r, &BT, &F}; launch1d(K.sum_rows_bwd, F, 64, as2r);
                void *as2i[] = {&W->dfi, &db2i, &BT, &F}; launch1d(K.sum_rows_bwd, F, 64, as2i);
            } else if (cfg.use_split_glu) {
                void *asr[] = {&s->u_r, &s->v_r, &W->dsr, &W->dur, &W->dfr, &nBTF};
                void *asi[] = {&s->u_i, &s->v_i, &W->dsi, &W->dui, &W->dfi, &nBTF};
                launch1d(K.swiglu_bwd, nBTF, 256, asr);
                launch1d(K.swiglu_bwd, nBTF, 256, asi);
            } else {
                CUdeviceptr gb = ptr_off(M->p, o->gate_b), dgb = ptr_off(M->g, o->gate_b);
                void *as[] = {&s->u_r, &s->u_i, &s->v_r, &s->v_i, &gb, &W->dsr, &W->dsi,
                              &W->dur, &W->dui, &W->dfr, &W->dfi, &dgb, &BT, &F};
                launch1d(K.cx_soliton_bwd, nBTF, 256, as);
            }
            CUdeviceptr f_in_r = cfg.use_spin_bilin ? s->mid_r : (cfg.use_ffn_conv ? (cfg.use_fconv_kerr ? s->fm_r : s->fc_r) : s->n2_r);
            CUdeviceptr f_in_i = cfg.use_spin_bilin ? s->mid_i : (cfg.use_ffn_conv ? (cfg.use_fconv_kerr ? s->fm_i : s->fc_i) : s->n2_i);
            gpu_cx_linear_bwd(BT, F, D, f_in_r, f_in_i, ptr_off(M->p, o->w1r), ptr_off(M->p, o->w1i),
                              W->dur, W->dui, W->tmpr, W->tmpi, 0.0f, ptr_off(M->g, o->w1r), ptr_off(M->g, o->w1i));
            v2_cx_linear_bwd_rx(BT, F, D, f_in_r, f_in_i, ptr_off(M->p, o->w2r), ptr_off(M->p, o->w2i),
                              W->dfr, W->dfi, W->tmpr, W->tmpi, 1.0f, ptr_off(M->g, o->w2r), ptr_off(M->g, o->w2i), 1);
            CUdeviceptr dn2r = W->tmpr, dn2i = W->tmpi;
            if (cfg.use_ffn_conv) {
                CUdeviceptr dfcr_in = W->tmpr, dfci_in = W->tmpi;
                if (cfg.use_fconv_kerr) {
                    CUdeviceptr kar = ptr_off(M->p, o->fkerr_ar), kai = ptr_off(M->p, o->fkerr_ai);
                    CUdeviceptr kbr = ptr_off(M->p, o->fkerr_br), kbi = ptr_off(M->p, o->fkerr_bi);
                    CUdeviceptr dkar = ptr_off(M->g, o->fkerr_ar), dkai = ptr_off(M->g, o->fkerr_ai);
                    CUdeviceptr dkbr = ptr_off(M->g, o->fkerr_br), dkbi = ptr_off(M->g, o->fkerr_bi);
                    gpu_zero(W->dqr, (size_t)nBTD);
                    gpu_zero(W->dqi, (size_t)nBTD);
                    void *abw[] = {&s->n2_r, &s->n2_i, &s->fc_r, &s->fc_i, &kar, &kai, &kbr, &kbi,
                                   &W->tmpr, &W->tmpi, &W->dqr, &W->dqi, &W->dkr, &W->dki,
                                   &dkar, &dkai, &dkbr, &dkbi, &BT, &D};
                    launch1d(K.cx_bilin_wave_bwd, nBTD, 256, abw);
                    dfcr_in = W->dkr; dfci_in = W->dki;
                }
                CUdeviceptr fcr = ptr_off(M->p, o->fconv_r), fci = ptr_off(M->p, o->fconv_i);
                CUdeviceptr dfcr = ptr_off(M->g, o->fconv_r), dfci = ptr_off(M->g, o->fconv_i);
                CUdeviceptr c_out_r = cfg.use_fconv_kerr ? W->dvr : W->dqr;
                CUdeviceptr c_out_i = cfg.use_fconv_kerr ? W->dvi : W->dqi;
                void *afc[] = {&s->n2_r, &s->n2_i, &fcr, &fci, &dfcr_in, &dfci_in, &c_out_r, &c_out_i, &dfcr, &dfci, &B, &T, &D};
                launch1d(cfg.use_ffn_conv == 8 ? K.cx_conv8_bwd : K.cx_conv4_bwd, nBTD, 256, afc);
                if (cfg.use_fconv_kerr) {
                    float one = 1.0f;
                    void *ar[] = {&W->dqr, &W->dvr, &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, ar);
                    void *ai[] = {&W->dqi, &W->dvi, &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, ai);
                }
                dn2r = W->dqr; dn2i = W->dqi;
            }
            if (cfg.use_spin_bilin) {
                float one = 1.0f;
                void *an2r[] = {&W->dzr, &dn2r, &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, an2r);
                void *an2i[] = {&W->dzi, &dn2i, &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, an2i);
            } else {
                CUdeviceptr nw2 = ptr_off(M->p, o->norm2), dnw2 = ptr_off(M->g, o->norm2);
                void *an2[] = {&s->mid_r, &s->mid_i, &nw2, &s->ir2, &dn2r, &dn2i, &W->dzr, &W->dzi, &dnw2, &BT, &D};
                launch_grid(K.cx_rmsnorm_bwd, BT, 1, norm_blk, an2);
            }
            if (cfg.use_dirac_hc) {
                CUdeviceptr df = ptr_off(M->p, o->dirac_f), ddf = ptr_off(M->g, o->dirac_f);
                void *ard[] = {&s->dL_mid_r, &s->dL_mid_i, &s->dR_mid_r, &s->dR_mid_i, &df,
                               &W->dzr, &W->dzi, &W->dLr, &W->dLi, &W->dRr, &W->dRi, &ddf, &nBTD};
                launch_grid(K.dirac_read_bwd, 128, 1, 256, ard);
            }
        }

        /* If looped: d(step_h) += dot(dmid, (mid - in) / h_step) */
        if (cfg.looped && fabsf(h_step) > 1e-6f) {
            float neg1 = -1.0f, inv_h = 1.0f / h_step;
            CUdeviceptr dsh = ptr_off(M->g, M->step_h);
            CU_CHK(G.cuMemcpyDtoD(W->tmpr2, s->mid_r, (size_t)nBTD * sizeof(float)));
            void *s1[] = {&W->tmpr2, &s->in_r, &neg1, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, s1);
            void *s2[] = {&W->tmpr2, &W->tmpr2, &inv_h, &nBTD}; launch1d(K.scale_vec, nBTD, 256, s2);
            void *s3[] = {&W->dzr, &W->tmpr2, &dsh, &nBTD}; launch_grid(K.dot_reduce_partial, 64, 1, 256, s3);

            CU_CHK(G.cuMemcpyDtoD(W->tmpi2, s->mid_i, (size_t)nBTD * sizeof(float)));
            void *t1[] = {&W->tmpi2, &s->in_i, &neg1, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, t1);
            void *t2[] = {&W->tmpi2, &W->tmpi2, &inv_h, &nBTD}; launch1d(K.scale_vec, nBTD, 256, t2);
            void *t3[] = {&W->dzi, &W->tmpi2, &dsh, &nBTD}; launch_grid(K.dot_reduce_partial, 64, 1, 256, t3);
        }

        /* Mixer backward: scale incoming dz by h_step into tmpr/tmpi (or Dirac SU(2) mix bwd) */
        if (cfg.use_dirac_hc && cfg.is_cx) {
            CUdeviceptr dm = ptr_off(M->p, o->dirac_m), ddm = ptr_off(M->g, o->dirac_m);
            void *amx[] = {&s->dL_in_r, &s->dL_in_i, &s->dR_in_r, &s->dR_in_i, &s->y_mix_r, &s->y_mix_i,
                           &dm, &W->dLr, &W->dLi, &W->dRr, &W->dRi,
                           &W->dLr, &W->dLi, &W->dRr, &W->dRi, &W->tmpr, &W->tmpi, &ddm, &nBTD};
            launch_grid(K.dirac_mix_bwd, 128, 1, 256, amx);
            gpu_zero(W->dzr, (size_t)nBTD);
            gpu_zero(W->dzi, (size_t)nBTD);
        } else if (cfg.use_lie_step && cfg.is_cx) {
            int k_idx = k % cfg.default_K;
            CUdeviceptr lhm = ptr_off(M->p, M->lie_hm + (size_t)k_idx * H);
            CUdeviceptr dlhm = ptr_off(M->g, M->lie_hm + (size_t)k_idx * H);
            void *alb[] = {&s->in_r, &s->in_i, &s->y_mix_r, &s->y_mix_i, &lhm,
                           &W->dzr, &W->dzi, &W->dLr, &W->dLi, &W->tmpr, &W->tmpi, &dlhm, &BT, &H};
            launch_grid(K.cx_lie_exp_step_bwd, BTH, 1, DH32, alb);
            CU_CHK(G.cuMemcpyDtoD(W->dzr, W->dLr, (size_t)nBTD * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(W->dzi, W->dLi, (size_t)nBTD * sizeof(float)));
        } else if (cfg.use_spin_bilin && cfg.is_cx) {
            CUdeviceptr spm = ptr_off(M->p, o->spin_m), dspm = ptr_off(M->g, o->spin_m);
            void *asb1[] = {&s->in_r, &s->in_i, &s->y_mix_r, &s->y_mix_i, &spm,
                            &W->dzr, &W->dzi, &W->dLr, &W->dLi, &W->tmpr, &W->tmpi, &dspm, &BT, &D};
            launch_grid(K.cx_spin_mobius_step_bwd, BT, 1, norm_blk, asb1);
            CU_CHK(G.cuMemcpyDtoD(W->dzr, W->dLr, (size_t)nBTD * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoD(W->dzi, W->dLi, (size_t)nBTD * sizeof(float)));
        } else if (h_step != 1.0f) {
            void *sc1[] = {&W->tmpr, &W->dzr, &h_step, &nBTD}; launch1d(K.scale_vec, nBTD, 256, sc1);
            if (cfg.is_cx) { void *sc2[] = {&W->tmpi, &W->dzi, &h_step, &nBTD}; launch1d(K.scale_vec, nBTD, 256, sc2); }
        } else {
            CU_CHK(G.cuMemcpyDtoD(W->tmpr, W->dzr, (size_t)nBTD * sizeof(float)));
            if (cfg.is_cx) CU_CHK(G.cuMemcpyDtoD(W->tmpi, W->dzi, (size_t)nBTD * sizeof(float)));
        }

        if (cfg.mixer_mode == 0) {
            /* Output proj bwd */
            gpu_gemm(0, 0, BT, D, D, 1.0f, W->tmpr, ptr_off(M->p, o->wor), 0.0f, W->dyr);
            gpu_gemm(1, 0, D, D, BT, 1.0f, W->tmpr, s->yr, 1.0f, ptr_off(M->g, o->wor));
            /* Causal Softmax Attention bwd */
            void *bq[] = {&s->qnr, &s->knr, &s->vr, &s->yr, &s->lse, &W->dyr, &W->dqnr, &s->D_attn, &B, &T, &H};
            launch_grid(K.causal_attn_bwd_q, BTH, 1, ROPE_DH, bq);
            void *bkv[] = {&s->qnr, &s->knr, &s->vr, &s->lse, &s->D_attn, &W->dyr, &W->dknr, &W->dvr, &B, &T, &H};
            launch_grid(K.causal_attn_bwd_kv, BTH, 1, ROPE_DH, bkv);
            /* RoPE + QK-norm bwd */
            CUdeviceptr qw = ptr_off(M->p, o->q_norm), dqw = ptr_off(M->g, o->q_norm);
            CUdeviceptr kw = ptr_off(M->p, o->k_norm), dkw = ptr_off(M->g, o->k_norm);
            void *rq[] = {&s->qr, &qw, &s->qir, &W->dqnr, &W->dqr, &dqw, &B, &T, &H};
            void *rk[] = {&s->kr, &kw, &s->kir, &W->dknr, &W->dkr, &dkw, &B, &T, &H};
            launch_grid(K.rope_qknorm_bwd, BTH, 1, ROPE_DH, rq);
            launch_grid(K.rope_qknorm_bwd, BTH, 1, ROPE_DH, rk);
            /* Q, K, V linear bwd -> tmpr (dn1_r) */
            gpu_gemm(0, 0, BT, D, D, 1.0f, W->dqr, ptr_off(M->p, o->wqr), 0.0f, W->tmpr);
            gpu_gemm(0, 0, BT, D, D, 1.0f, W->dkr, ptr_off(M->p, o->wkr), 1.0f, W->tmpr);
            gpu_gemm(0, 0, BT, D, D, 1.0f, W->dvr, ptr_off(M->p, o->wvr), 1.0f, W->tmpr);
            gpu_gemm(1, 0, D, D, BT, 1.0f, W->dqr, s->n1_r, 1.0f, ptr_off(M->g, o->wqr));
            gpu_gemm(1, 0, D, D, BT, 1.0f, W->dkr, s->n1_r, 1.0f, ptr_off(M->g, o->wkr));
            gpu_gemm(1, 0, D, D, BT, 1.0f, W->dvr, s->n1_r, 1.0f, ptr_off(M->g, o->wvr));
            CUdeviceptr nw1 = ptr_off(M->p, o->norm1), dnw1 = ptr_off(M->g, o->norm1);
            void *an1[] = {&s->in_r, &nw1, &s->ir1, &W->tmpr, &W->dzr, &dnw1, &BT, &D};
            launch_grid(K.rmsnorm_bwd, BT, 1, norm_blk, an1);
        } else if (!cfg.is_cx) {
            gpu_gemm(0, 0, BT, D, D, 1.0f, W->tmpr, ptr_off(M->p, o->wor), 0.0f, W->dynr);
            gpu_gemm(1, 0, D, D, BT, 1.0f, W->tmpr, s->ynr, 1.0f, ptr_off(M->g, o->wor));
            CUdeviceptr hn = ptr_off(M->p, o->head_norm), dhn = ptr_off(M->g, o->head_norm);
            void *ahn[] = {&s->yr, &hn, &s->yir, &W->dynr, &W->dyr, &dhn, &BT, &H};
            launch_grid(K.real_head_rmsnorm_bwd, BTH, 1, DH, ahn);
            CUdeviceptr rg = (cfg.mixer_mode == 2) ? ptr_off(M->p, o->raw_gamma) : 0;
            CUdeviceptr drg = (cfg.mixer_mode == 2) ? ptr_off(M->g, o->raw_gamma) : 0;
            int km = (cfg.mixer_mode == 2) ? 1 : 0;
            void *al[] = {&s->qnr, &nullp, &s->knr, &nullp, &s->vr, &nullp, &rg, &nullp,
                          &W->dyr, &nullp, &s->ckpt_r, &nullp,
                          &W->dqnr, &nullp, &W->dknr, &nullp, &W->dvr, &nullp, &drg, &nullp,
                          &B, &T, &H, &km};
            launch_grid(K.loxo_diag_bwd, B, H, DH * DH, al);
            void *uq[] = {&s->qnr, &s->qir, &W->dqnr, &W->dqr, &BT, &H};
            void *uk[] = {&s->knr, &s->kir, &W->dknr, &W->dkr, &BT, &H};
            launch_grid(K.real_head_unitnorm_bwd, BTH, 1, DH, uq);
            launch_grid(K.real_head_unitnorm_bwd, BTH, 1, DH, uk);
            gpu_gemm(0, 0, BT, D, D, 1.0f, W->dqr, ptr_off(M->p, o->wqr), 0.0f, W->tmpr);
            gpu_gemm(0, 0, BT, D, D, 1.0f, W->dkr, ptr_off(M->p, o->wkr), 1.0f, W->tmpr);
            gpu_gemm(0, 0, BT, D, D, 1.0f, W->dvr, ptr_off(M->p, o->wvr), 1.0f, W->tmpr);
            gpu_gemm(1, 0, D, D, BT, 1.0f, W->dqr, s->n1_r, 1.0f, ptr_off(M->g, o->wqr));
            gpu_gemm(1, 0, D, D, BT, 1.0f, W->dkr, s->n1_r, 1.0f, ptr_off(M->g, o->wkr));
            gpu_gemm(1, 0, D, D, BT, 1.0f, W->dvr, s->n1_r, 1.0f, ptr_off(M->g, o->wvr));
            CUdeviceptr nw1 = ptr_off(M->p, o->norm1), dnw1 = ptr_off(M->g, o->norm1);
            void *an1[] = {&s->in_r, &nw1, &s->ir1, &W->tmpr, &W->dzr, &dnw1, &BT, &D};
            launch_grid(K.rmsnorm_bwd, BT, 1, norm_blk, an1);
        } else {
            /* Complex output proj (+ optional V2-2 output gate) + head RMSNorm bwd */
            int is_r32 = (cfg.mixer_mode == 9 || cfg.mixer_mode == 14);
            int H_kv = (cfg.gqa_mode > 0) ? (H / 2) : H;
            int D_kv = (cfg.gqa_mode > 0) ? (D / 2) : D;
            int BTH_kv = BT * H_kv;
            int nBTD_kv = BT * D_kv;
            if (cfg.use_out_gate) {
                gpu_cx_linear_bwd(BT, D, D, s->og_r, s->og_i, ptr_off(M->p, o->wor), ptr_off(M->p, o->woi),
                                  W->tmpr, W->tmpi, W->tmpr2, W->tmpi2, 0.0f, ptr_off(M->g, o->wor), ptr_off(M->g, o->woi));
                void *agr[] = {&s->gr, &s->ynr, &W->tmpr2, &W->dgr, &W->dynr, &nBTD}; launch1d(K.swiglu_bwd, nBTD, 256, agr);
                void *agi[] = {&s->gi, &s->yni, &W->tmpi2, &W->dgi, &W->dyni, &nBTD}; launch1d(K.swiglu_bwd, nBTD, 256, agi);
            } else {
                gpu_cx_linear_bwd(BT, D, D, s->ynr, s->yni, ptr_off(M->p, o->wor), ptr_off(M->p, o->woi),
                                  W->tmpr, W->tmpi, W->dynr, W->dyni, 0.0f, ptr_off(M->g, o->wor), ptr_off(M->g, o->woi));
            }
            CUdeviceptr hn = ptr_off(M->p, o->head_norm), dhn = ptr_off(M->g, o->head_norm);
            void *ahn[] = {&s->yr, &s->yi, &hn, &s->yir, &W->dynr, &W->dyni, &W->dyr, &W->dyi, &dhn, &BT, &H};
            launch_grid(is_r32 ? K.cx_head32_rmsnorm_bwd : K.cx_head_rmsnorm_bwd, BTH, 1, is_r32 ? DH32 : DH, ahn);

            if (cfg.mixer_mode == 3 || cfg.mixer_mode == 4) {
                CUdeviceptr rg  = (cfg.mixer_mode == 4) ? ptr_off(M->p, o->raw_gamma) : 0;
                CUdeviceptr drg = (cfg.mixer_mode == 4) ? ptr_off(M->g, o->raw_gamma) : 0;
                CUdeviceptr om  = ptr_off(M->p, o->omega);
                CUdeviceptr dom = ptr_off(M->g, o->omega);
                int km = (cfg.mixer_mode == 4) ? 3 : 2;
                void *al[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vr, &s->vi, &rg, &om,
                              &W->dyr, &W->dyi, &s->ckpt_r, &s->ckpt_i,
                              &W->dqnr, &W->dqni, &W->dknr, &W->dkni, &W->dvr, &W->dvi, &drg, &dom,
                              &B, &T, &H, &km};
                launch_grid(K.loxo_diag_bwd, B, H, DH * DH, al);
                if (cfg.fixed_rg) {
                    if (drg) gpu_zero(drg, (size_t)D);
                    if (dom) gpu_zero(dom, (size_t)D);
                }
            } else if (cfg.mixer_mode == 5) {
                void *al[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vr, &s->vi,
                              &M->sl2c_Rr[l], &M->sl2c_Ri[l], &W->dyr, &W->dyi, &s->ckpt_r, &s->ckpt_i,
                              &W->dqnr, &W->dqni, &W->dknr, &W->dkni, &W->dvr, &W->dvi,
                              &M->sl2c_dRr[l], &M->sl2c_dRi[l], &B, &T, &H};
                launch_grid(K.loxo_sl2c_bwd, B, H, DH * DH, al);
            } else if (cfg.mixer_mode == 9) {
                void *al[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vr, &s->vi,
                              &M->sl2c_Rr[l], &M->sl2c_Ri[l], &W->dyr, &W->dyi, &s->ckpt_r, &s->ckpt_i,
                              &W->dqnr, &W->dqni, &W->dknr, &W->dkni, &W->dvr, &W->dvi,
                              &M->sl2c_dRr[l], &M->sl2c_dRi[l], &B, &T, &H};
                launch_grid(K.loxo_sl2c_r32_bwd, B, H, 256, al);
            } else if (cfg.mixer_mode == 6) {
                void *al[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vr, &s->vi,
                              &s->ctrl, &W->dyr, &W->dyi, &s->ckpt_r, &s->ckpt_i,
                              &W->dqnr, &W->dqni, &W->dknr, &W->dkni, &W->dvr, &W->dvi,
                              &W->dctrl, &B, &T, &H};
                launch_grid(K.loxo_delta_bwd, B, H, DH * DH, al);
            } else if (cfg.mixer_mode == 7) {
                void *al[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vr, &s->vi,
                              &M->sl2c_Rr[l], &M->sl2c_Ri[l], &s->ctrl,
                              &W->dyr, &W->dyi, &s->ckpt_r, &s->ckpt_i,
                              &W->dqnr, &W->dqni, &W->dknr, &W->dkni, &W->dvr, &W->dvi,
                              &M->sl2c_dRr[l], &M->sl2c_dRi[l], &W->dctrl, &B, &T, &H};
                launch_grid(K.loxo_sl2c_delta_bwd, B, H, DH * DH, al);
            } else if (cfg.mixer_mode == 8) {
                CUdeviceptr u0 = ptr_off(M->p, o->omega), b0 = ptr_off(M->p, o->eta), rg0 = ptr_off(M->p, o->raw_gamma);
                CUdeviceptr du0 = ptr_off(M->g, o->omega), db0 = ptr_off(M->g, o->eta), drg0 = ptr_off(M->g, o->raw_gamma);
                void *al[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vr, &s->vi,
                              &u0, &b0, &rg0, &s->ctrl,
                              &W->dyr, &W->dyi, &s->ckpt_r, &s->ckpt_i,
                              &W->dqnr, &W->dqni, &W->dknr, &W->dkni, &W->dvr, &W->dvi,
                              &du0, &db0, &drg0, &W->dctrl, &B, &T, &H};
                launch_grid(K.loxo_sl2c_dyn_bwd, B, H, DH * DH, al);
            } else if (cfg.mixer_mode >= 10) {
                int use_rot = cfg.ortho_rot;
                CUdeviceptr Rr = (use_rot > 0) ? M->sl2c_Rr[l] : 0, Ri = (use_rot > 0) ? M->sl2c_Ri[l] : 0;
                CUdeviceptr dRr = (use_rot > 0) ? M->sl2c_dRr[l] : 0, dRi = (use_rot > 0) ? M->sl2c_dRi[l] : 0;
                CUdeviceptr q_use_r = cfg.use_geo ? s->psi_r : s->qnr;
                CUdeviceptr q_use_i = cfg.use_geo ? s->psi_i : s->qni;
                CUdeviceptr dq_out_r = cfg.use_geo ? W->dpsir : W->dqnr;
                CUdeviceptr dq_out_i = cfg.use_geo ? W->dpsii : W->dqni;
                int use_4s_b = (!g_prof && !g_no_4s && is_r32 && W->s4_buf[0] != 0
                                && cfg.use_ema == 1 && (cfg.use_holo == 0 || cfg.use_holo == 2) && cfg.use_loc_boltz
                                && !cfg.use_loc_qk && !cfg.use_ortho_decay && !cfg.use_house && !cfg.gqa_mode);
                if (use_4s_b) {
                    ensure_4s();
                    size_t nBTD_s = (size_t)BT * D;
                    CU_CHK(g_cuEventRecord(g_ev_pre, NULL));
                    CU_CHK(g_cuStreamWaitEvent(g_s_ortho, g_ev_pre, 0u));
                    CU_CHK(g_cuStreamWaitEvent(g_s_ema,   g_ev_pre, 0u));
                    if (cfg.use_holo) CU_CHK(g_cuStreamWaitEvent(g_s_holo,  g_ev_pre, 0u));
                    CU_CHK(g_cuStreamWaitEvent(g_s_loc,   g_ev_pre, 0u));

                    /* Stream 1: Comp 1 Ortho bwd (+ Geodesic bwd) -> dqnr/i, dknr/i, dvnr/i */
                    void *ao[] = {&q_use_r, &q_use_i, &s->knr, &s->kni, &s->vnr, &s->vni,
                                  &Rr, &Ri, &s->ctrl, &W->dyr, &W->dyi, &s->ckpt_r, &s->ckpt_i,
                                  &dq_out_r, &dq_out_i, &W->dknr, &W->dkni, &W->dvnr, &W->dvni,
                                  &dRr, &dRi, &W->dctrl, &B, &T, &H, &use_rot};
                    launch_grid_s(K.loxo_ortho_r32_bwd, B, H, 256, ao, g_s_ortho);
                    if (cfg.use_geo) {
                        CUdeviceptr gp = ptr_off(M->p, o->geo_pole), gg = ptr_off(M->p, o->geo_gamma);
                        CUdeviceptr dgp = ptr_off(M->g, o->geo_pole), dgg = ptr_off(M->g, o->geo_gamma);
                        void *ag[] = {&s->qnr, &s->qni, &gp, &gg, &W->dpsir, &W->dpsii,
                                      &W->dqnr, &W->dqni, &dgp, &dgg, &BT, &H};
                        launch_grid_s(K.geodesic_exp64_bwd, BTH, 1, 32, ag, g_s_ortho);
                    }
                    CU_CHK(g_cuEventRecord(g_ev_ortho, g_s_ortho));

                    /* Stream 2: Comp 3 EMA-32 bwd -> s4_buf[0..3] (dq_e_r/i, dv_e_r/i) */
                    for (int bi = 0; bi < 4; bi++) gpu_zero_s(W->s4_buf[bi], nBTD_s, g_s_ema);
                    CUdeviceptr ezr = ptr_off(M->p, o->ema_zr), ezi = ptr_off(M->p, o->ema_zi);
                    CUdeviceptr eal = ptr_off(M->p, o->ema_alpha), ebe = ptr_off(M->p, o->ema_beta), egn = ptr_off(M->p, o->ema_gain);
                    CUdeviceptr dezr = ptr_off(M->g, o->ema_zr), dezi = ptr_off(M->g, o->ema_zi);
                    CUdeviceptr deal = ptr_off(M->g, o->ema_alpha), debe = ptr_off(M->g, o->ema_beta), degn = ptr_off(M->g, o->ema_gain);
                    void *ae[] = {&s->qnr, &s->qni, &s->vnr, &s->vni, &ezr, &ezi, &eal, &ebe, &egn,
                                  &W->dyr, &W->dyi, &s->ema_ckpt_r, &s->ema_ckpt_i,
                                  &W->s4_buf[0], &W->s4_buf[1], &W->s4_buf[2], &W->s4_buf[3],
                                  &dezr, &dezi, &deal, &debe, &degn, &B, &T, &H};
                    launch_grid_s(K.cx_boltz_ema32_bwd, B, H, EMA_M * DH32, ae, g_s_ema);
                    CU_CHK(g_cuEventRecord(g_ev_ema, g_s_ema));

                    if (cfg.use_holo) {
                        /* Stream 3: Comp 2 Cayley SO(64) bwd -> s4_buf[4..9] (dq_h, dk_h, dv_h) */
                        for (int bi = 4; bi < 10; bi++) gpu_zero_s(W->s4_buf[bi], nBTD_s, g_s_holo);
                        CUdeviceptr rc = ptr_off(M->p, o->bessel_c), drc = ptr_off(M->g, o->bessel_c);
                        CUdeviceptr rr = ptr_off(M->p, o->bessel_r), drr = ptr_off(M->g, o->bessel_r);
                        CUdeviceptr cg = ptr_off(M->p, o->bessel_cgain), dcg = ptr_off(M->g, o->bessel_cgain);
                        CUdeviceptr sp = ptr_off(M->p, o->s_pole), dsp = ptr_off(M->g, o->s_pole);
                        CUdeviceptr hgn = ptr_off(M->p, o->holo_gain), dhgn = ptr_off(M->g, o->holo_gain);
                        void *ahc[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vnr, &s->vni,
                                       &ezr, &ezi, &M->bessel_K[l], &rc, &rr, &cg, &sp, &hgn,
                                       &W->dyr, &W->dyi, &s->m_ckpt,
                                       &W->s4_buf[4], &W->s4_buf[5], &W->s4_buf[6], &W->s4_buf[7], &W->s4_buf[8], &W->s4_buf[9],
                                       &dezr, &dezi, &M->bessel_dK[l], &drc, &drr, &dcg, &dsp, &dhgn, &B, &T, &H};
                        launch_grid_s(K.holo_cayley_dyn64_bwd, B, H, 32, ahc, g_s_holo);
                        CU_CHK(g_cuEventRecord(g_ev_holo, g_s_holo));
                    }

                    /* Stream 4: Comp 4 Flash-Boltzmann TC bwd_q + bwd_kv -> s4_buf[10..11] (dv_l_r/i) */
                    gpu_zero_s(W->s4_buf[10], nBTD_s, g_s_loc);
                    gpu_zero_s(W->s4_buf[11], nBTD_s, g_s_loc);
                    CUdeviceptr lom = ptr_off(M->p, o->loc_omega), dlom = ptr_off(M->g, o->loc_omega);
                    CUdeviceptr lbe = ptr_off(M->p, o->loc_beta),  dlbe = ptr_off(M->g, o->loc_beta);
                    CUdeviceptr lga = ptr_off(M->p, o->loc_gamma), dlga = ptr_off(M->g, o->loc_gamma);
                    CUdeviceptr lgn = ptr_off(M->p, o->loc_gain),  dlgn = ptr_off(M->g, o->loc_gain);
                    int lw = (cfg.loc_w > 0) ? cfg.loc_w : 256;
                    CUdeviceptr G_ptr = cfg.use_dyn_gamma ? s->loc_G : 0;
                    CUdeviceptr dG_ptr = cfg.use_dyn_gamma ? W->dloc_G : 0;
                    CUdeviceptr lsk = cfg.use_gsink ? ptr_off(M->p, o->loc_sink) : 0;
                    CUdeviceptr dlsk = cfg.use_gsink ? ptr_off(M->g, o->loc_sink) : 0;
                    void *bq[] = {&s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &s->vnr, &s->vni,
                                  &G_ptr, &s->loc_yr, &s->loc_yi, &s->loc_lse, &lbe, &lga, &lgn, &lsk, &W->dyr, &W->dyi,
                                  &W->dloc_qrr, &W->dloc_qri, &W->loc_D, &dG_ptr, &dlbe, &dlga, &dlgn, &dlsk, &B, &T, &H, &lw, &g_surv_tau};
                    void *bkv[] = {&s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &s->vnr, &s->vni,
                                   &G_ptr, &s->loc_lse, &W->loc_D, &lbe, &lga, &lgn, &W->dyr, &W->dyi,
                                   &W->dloc_krr, &W->dloc_kri, &W->s4_buf[10], &W->s4_buf[11], &dG_ptr, &B, &T, &H, &lw, &g_surv_tau};
                    int tg = B * ((T + (g_use_ref_boltz ? 7 : 63)) / (g_use_ref_boltz ? 8 : 64));
                    int tb = g_use_ref_boltz ? 256 : 128;
                    if (cfg.use_phase_boltz == 2) {
                        launch_grid_s(g_use_ref_boltz ? K.cx_hphase_boltz32_bwd_q : K.cx_hphase_boltz32_tc_bwd_q, tg, H, tb, bq, g_s_loc);
                        launch_grid_s(g_use_ref_boltz ? K.cx_hphase_boltz32_bwd_kv : K.cx_hphase_boltz32_tc_bwd_kv, tg, H, tb, bkv, g_s_loc);
                    } else if (cfg.use_phase_boltz == 1) {
                        launch_grid_s(g_use_ref_boltz ? K.cx_phase_boltz32_bwd_q : K.cx_phase_boltz32_tc_bwd_q, tg, H, tb, bq, g_s_loc);
                        launch_grid_s(g_use_ref_boltz ? K.cx_phase_boltz32_bwd_kv : K.cx_phase_boltz32_tc_bwd_kv, tg, H, tb, bkv, g_s_loc);
                    } else {
                        launch_grid_s(g_use_ref_boltz ? K.cx_loc_boltz32_bwd_q : ((g_surv_tau > -1.5f) ? K.cx_loc_boltz32_surv_tc_bwd_q : K.cx_loc_boltz32_tc_bwd_q), tg, H, tb, bq, g_s_loc);
                        launch_grid_s(g_use_ref_boltz ? K.cx_loc_boltz32_bwd_kv : ((g_surv_tau > -1.5f) ? K.cx_loc_boltz32_surv_tc_bwd_kv : K.cx_loc_boltz32_tc_bwd_kv), tg, H, tb, bkv, g_s_loc);
                    }
                    if (cfg.use_dyn_gamma) {
                        void *acs[] = {&s->loc_dg_raw, &W->dloc_G, &W->dloc_dg_raw, &B, &T, &H};
                        launch_grid_s(K.cumsum_bth_bwd, B, H, 1, acs, g_s_loc);
                        CUdeviceptr ddgb = ptr_off(M->g, o->loc_dg_b);
                        void *ab_dg[] = {&W->dloc_dg_raw, &ddgb, &BT, &H};
                        launch1d_s(K.sum_rows_bwd, H, 64, ab_dg, g_s_loc);
                    }
                    CU_CHK(g_cuEventRecord(g_ev_loc, g_s_loc));

                    /* Join all 4 streams & reduce into dqnr, dknr, dvnr */
                    CU_CHK(g_cuStreamWaitEvent(NULL, g_ev_ortho, 0u));
                    CU_CHK(g_cuStreamWaitEvent(NULL, g_ev_ema,   0u));
                    if (cfg.use_holo) CU_CHK(g_cuStreamWaitEvent(NULL, g_ev_holo,  0u));
                    CU_CHK(g_cuStreamWaitEvent(NULL, g_ev_loc,   0u));
                    float one_s = 1.0f;
                    if (cfg.use_holo) {
                        void *aqr[] = {&W->dqnr, &W->s4_buf[0], &W->s4_buf[4], &nBTD};
                        void *aqi[] = {&W->dqni, &W->s4_buf[1], &W->s4_buf[5], &nBTD};
                        void *akr[] = {&W->dknr, &W->s4_buf[6], &one_s, &nBTD};
                        void *aki[] = {&W->dkni, &W->s4_buf[7], &one_s, &nBTD};
                        void *avr[] = {&W->dvnr, &W->s4_buf[2], &W->s4_buf[8], &W->s4_buf[10], &nBTD};
                        void *avi[] = {&W->dvni, &W->s4_buf[3], &W->s4_buf[9], &W->s4_buf[11], &nBTD};
                        launch1d(K.add2_inplace,   nBTD, 256, aqr);
                        launch1d(K.add2_inplace,   nBTD, 256, aqi);
                        launch1d(K.add_scaled_vec, nBTD, 256, akr);
                        launch1d(K.add_scaled_vec, nBTD, 256, aki);
                        launch1d(K.add3_inplace,   nBTD, 256, avr);
                        launch1d(K.add3_inplace,   nBTD, 256, avi);
                    } else {
                        void *aqr[] = {&W->dqnr, &W->s4_buf[0], &one_s, &nBTD};
                        void *aqi[] = {&W->dqni, &W->s4_buf[1], &one_s, &nBTD};
                        void *avr[] = {&W->dvnr, &W->s4_buf[2], &W->s4_buf[10], &nBTD};
                        void *avi[] = {&W->dvni, &W->s4_buf[3], &W->s4_buf[11], &nBTD};
                        launch1d(K.add_scaled_vec, nBTD, 256, aqr);
                        launch1d(K.add_scaled_vec, nBTD, 256, aqi);
                        launch1d(K.add2_inplace, nBTD, 256, avr);
                        launch1d(K.add2_inplace, nBTD, 256, avi);
                    }
                    void *brot[] = {&s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &lom,
                                    &W->dloc_qrr, &W->dloc_qri, &W->dloc_krr, &W->dloc_kri,
                                    &W->dqnr, &W->dqni, &W->dknr, &W->dkni, &dlom, &B, &T, &H};
                    launch1d(K.cx_loc_rot32_bwd, BT * D, 256, brot);
                } else {
                void *ao[] = {&q_use_r, &q_use_i, &s->knr, &s->kni, &s->vnr, &s->vni,
                              &Rr, &Ri, &s->ctrl, &W->dyr, &W->dyi, &s->ckpt_r, &s->ckpt_i,
                              &dq_out_r, &dq_out_i, &W->dknr, &W->dkni, &W->dvnr, &W->dvni,
                              &dRr, &dRi, &W->dctrl, &B, &T, &H, &use_rot};
                CUfunction fn_ortho_b = is_r32 ? (cfg.use_ortho_decay ? K.loxo_ortho_r32_decay_bwd
                                                : (cfg.use_house ? K.loxo_ortho_r32_house_bwd : K.loxo_ortho_r32_bwd))
                                               : K.loxo_ortho_bwd;
                PROF_SYNC(5, launch_grid(fn_ortho_b, B, H, 256, ao));

                if (cfg.use_geo) {
                    CUdeviceptr gp = ptr_off(M->p, o->geo_pole), gg = ptr_off(M->p, o->geo_gamma);
                    CUdeviceptr dgp = ptr_off(M->g, o->geo_pole), dgg = ptr_off(M->g, o->geo_gamma);
                    void *ag[] = {&s->qnr, &s->qni, &gp, &gg, &W->dpsir, &W->dpsii,
                                  &W->dqnr, &W->dqni, &dgp, &dgg, &BT, &H};
                    launch_grid(is_r32 ? K.geodesic_exp64_bwd : K.geodesic_exp_bwd, BTH, 1, 32, ag);
                }
                if (cfg.use_ema == 2) {
                    CUdeviceptr ezr = ptr_off(M->p, o->ema_zr), ezi = ptr_off(M->p, o->ema_zi);
                    CUdeviceptr eal = ptr_off(M->p, o->ema_alpha), ebe = ptr_off(M->p, o->ema_beta), ebw = ptr_off(M->p, o->ema_bw), egn = ptr_off(M->p, o->ema_gain);
                    CUdeviceptr dezr = ptr_off(M->g, o->ema_zr), dezi = ptr_off(M->g, o->ema_zi);
                    CUdeviceptr deal = ptr_off(M->g, o->ema_alpha), debe = ptr_off(M->g, o->ema_beta), debw = ptr_off(M->g, o->ema_bw), degn = ptr_off(M->g, o->ema_gain);
                    void *ae[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vnr, &s->vni, &ezr, &ezi, &eal, &ebe, &ebw, &egn,
                                  &W->dyr, &W->dyi, &s->ema_ckpt_r, &s->ema_ckpt_i,
                                  &W->dqnr, &W->dqni, &W->dknr, &W->dkni, &W->dvnr, &W->dvni,
                                  &dezr, &dezi, &deal, &debe, &debw, &degn, &B, &T, &H};
                    PROF_SYNC(6, launch_grid(K.cx_kema32_bwd, B, H, EMA_M * DH32, ae));
                } else if (cfg.use_ema) {
                    CUdeviceptr ezr = ptr_off(M->p, o->ema_zr), ezi = ptr_off(M->p, o->ema_zi);
                    CUdeviceptr eal = ptr_off(M->p, o->ema_alpha), ebe = ptr_off(M->p, o->ema_beta), egn = ptr_off(M->p, o->ema_gain);
                    CUdeviceptr dezr = ptr_off(M->g, o->ema_zr), dezi = ptr_off(M->g, o->ema_zi);
                    CUdeviceptr deal = ptr_off(M->g, o->ema_alpha), debe = ptr_off(M->g, o->ema_beta), degn = ptr_off(M->g, o->ema_gain);
                    void *ae[] = {&s->qnr, &s->qni, &s->vnr, &s->vni, &ezr, &ezi, &eal, &ebe, &egn,
                                  &W->dyr, &W->dyi, &s->ema_ckpt_r, &s->ema_ckpt_i,
                                  &W->dqnr, &W->dqni, &W->dvnr, &W->dvni,
                                  &dezr, &dezi, &deal, &debe, &degn, &B, &T, &H};
                    PROF_SYNC(6, launch_grid(is_r32 ? K.cx_boltz_ema32_bwd : K.cx_boltz_ema_bwd, B, H, EMA_M * (is_r32 ? DH32 : DH), ae));
                }
                if (cfg.use_holo == 1) {
                    CUdeviceptr ezr = ptr_off(M->p, o->ema_zr), ezi = ptr_off(M->p, o->ema_zi);
                    CUdeviceptr dezr = ptr_off(M->g, o->ema_zr), dezi = ptr_off(M->g, o->ema_zi);
                    CUdeviceptr sp = ptr_off(M->p, o->s_pole), dsp = ptr_off(M->g, o->s_pole);
                    CUdeviceptr hgn = ptr_off(M->p, o->holo_gain), dhgn = ptr_off(M->g, o->holo_gain);
                    void *ahc[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vnr, &s->vni,
                                   &ezr, &ezi, &M->bessel_K[l], &sp, &hgn, &W->dyr, &W->dyi, &s->m_ckpt,
                                   &W->dqnr, &W->dqni, &W->dknr, &W->dkni, &W->dvnr, &W->dvni,
                                   &dezr, &dezi, &M->bessel_dK[l], &dsp, &dhgn, &B, &T, &H};
                    PROF_SYNC(7, launch_grid(K.holo_cayley_bwd, B, H, 32, ahc));
                } else if (cfg.use_holo == 2) {
                    CUdeviceptr ezr = ptr_off(M->p, o->ema_zr), ezi = ptr_off(M->p, o->ema_zi);
                    CUdeviceptr dezr = ptr_off(M->g, o->ema_zr), dezi = ptr_off(M->g, o->ema_zi);
                    CUdeviceptr rc = ptr_off(M->p, o->bessel_c), drc = ptr_off(M->g, o->bessel_c);
                    CUdeviceptr rr = ptr_off(M->p, o->bessel_r), drr = ptr_off(M->g, o->bessel_r);
                    CUdeviceptr cg = ptr_off(M->p, o->bessel_cgain), dcg = ptr_off(M->g, o->bessel_cgain);
                    CUdeviceptr sp = ptr_off(M->p, o->s_pole), dsp = ptr_off(M->g, o->s_pole);
                    CUdeviceptr hgn = ptr_off(M->p, o->holo_gain), dhgn = ptr_off(M->g, o->holo_gain);
                    void *ahc[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vnr, &s->vni,
                                   &ezr, &ezi, &M->bessel_K[l], &rc, &rr, &cg, &sp, &hgn,
                                   &W->dyr, &W->dyi, &s->m_ckpt,
                                   &W->dqnr, &W->dqni, &W->dknr, &W->dkni, &W->dvnr, &W->dvni,
                                   &dezr, &dezi, &M->bessel_dK[l], &drc, &drr, &dcg, &dsp, &dhgn, &B, &T, &H};
                    PROF_SYNC(7, launch_grid(is_r32 ? K.holo_cayley_dyn64_bwd : K.holo_cayley_dyn_bwd, B, H, 32, ahc));
                }
                if (cfg.use_loc_boltz) {
                    CUdeviceptr lom = ptr_off(M->p, o->loc_omega), dlom = ptr_off(M->g, o->loc_omega);
                    CUdeviceptr lbe = ptr_off(M->p, o->loc_beta),  dlbe = ptr_off(M->g, o->loc_beta);
                    CUdeviceptr lga = ptr_off(M->p, o->loc_gamma), dlga = ptr_off(M->g, o->loc_gamma);
                    CUdeviceptr lgn = ptr_off(M->p, o->loc_gain),  dlgn = ptr_off(M->g, o->loc_gain);
                    int lw = (cfg.loc_w > 0) ? cfg.loc_w : 256;
                    CUdeviceptr G_ptr = cfg.use_dyn_gamma ? s->loc_G : 0;
                    CUdeviceptr dG_ptr = cfg.use_dyn_gamma ? W->dloc_G : 0;
                    CUdeviceptr lsk = cfg.use_gsink ? ptr_off(M->p, o->loc_sink) : 0;
                    CUdeviceptr dlsk = cfg.use_gsink ? ptr_off(M->g, o->loc_sink) : 0;
                    void *bq[] = {&s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &s->vnr, &s->vni,
                                  &G_ptr, &s->loc_yr, &s->loc_yi, &s->loc_lse, &lbe, &lga, &lgn, &lsk, &W->dyr, &W->dyi,
                                  &W->dloc_qrr, &W->dloc_qri, &W->loc_D, &dG_ptr, &dlbe, &dlga, &dlgn, &dlsk, &B, &T, &H, &lw, &g_surv_tau};
                    void *bkv[] = {&s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &s->vnr, &s->vni,
                                   &G_ptr, &s->loc_lse, &W->loc_D, &lbe, &lga, &lgn, &W->dyr, &W->dyi,
                                   &W->dloc_krr, &W->dloc_kri, &W->dvnr, &W->dvni, &dG_ptr, &B, &T, &H, &lw, &g_surv_tau};
                    if (cfg.gqa_mode > 0) {
                        CUdeviceptr pkx = ptr_off(M->p, o->povm_kx), dpkx = ptr_off(M->g, o->povm_kx);
                        CUdeviceptr pky = ptr_off(M->p, o->povm_ky), dpky = ptr_off(M->g, o->povm_ky);
                        void *bpq[] = {&s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &s->vnr, &s->vni,
                                       &G_ptr, &s->loc_yr, &s->loc_yi, &s->povm_st,
                                       &lbe, &lga, &lgn, &lsk, &pkx, &pky, &W->dyr, &W->dyi,
                                       &W->dloc_qrr, &W->dloc_qri, &W->povm_zbar, &dG_ptr,
                                       &dlbe, &dlga, &dlgn, &dlsk, &dpkx, &dpky, &B, &T, &H, &lw};
                        void *bpkv[] = {&s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &s->vnr, &s->vni,
                                        &G_ptr, &s->povm_st, &W->povm_zbar,
                                        &lbe, &lga, &lgn, &lsk, &pkx, &pky, &W->dyr, &W->dyi,
                                        &W->dloc_krr, &W->dloc_kri, &W->dvnr, &W->dvni, &dG_ptr, &B, &T, &H, &lw};
                        PROF_SYNC(8, launch_grid(K.cx_povm_boltz32_bwd_q,  B * ((T + 7) / 8), H_kv, 256, bpq));
                        PROF_SYNC(9, launch_grid(K.cx_povm_boltz32_bwd_kv, B * ((T + 7) / 8), H_kv, 256, bpkv));
                    } else if (cfg.use_phase_boltz == 2) {
                        if (g_use_ref_boltz) {
                            PROF_SYNC(8, launch_grid(K.cx_hphase_boltz32_bwd_q, B * ((T + 7) / 8), H, 256, bq));
                            PROF_SYNC(9, launch_grid(K.cx_hphase_boltz32_bwd_kv, B * ((T + 7) / 8), H, 256, bkv));
                        } else {
                            PROF_SYNC(8, launch_grid(K.cx_hphase_boltz32_tc_bwd_q, B * ((T + 63) / 64), H, 128, bq));
                            PROF_SYNC(9, launch_grid(K.cx_hphase_boltz32_tc_bwd_kv, B * ((T + 63) / 64), H, 128, bkv));
                        }
                    } else if (cfg.use_phase_boltz == 1) {
                        if (g_use_ref_boltz) {
                            PROF_SYNC(8, launch_grid(K.cx_phase_boltz32_bwd_q, B * ((T + 7) / 8), H, 256, bq));
                            PROF_SYNC(9, launch_grid(K.cx_phase_boltz32_bwd_kv, B * ((T + 7) / 8), H, 256, bkv));
                        } else {
                            PROF_SYNC(8, launch_grid(K.cx_phase_boltz32_tc_bwd_q, B * ((T + 63) / 64), H, 128, bq));
                            PROF_SYNC(9, launch_grid(K.cx_phase_boltz32_tc_bwd_kv, B * ((T + 63) / 64), H, 128, bkv));
                        }
                    } else {
                        if (g_use_ref_boltz) {
                            PROF_SYNC(8, launch_grid(K.cx_loc_boltz32_bwd_q, B * ((T + 7) / 8), H, 256, bq));
                            PROF_SYNC(9, launch_grid(K.cx_loc_boltz32_bwd_kv, B * ((T + 7) / 8), H, 256, bkv));
                        } else {
                            PROF_SYNC(8, launch_grid((g_surv_tau > -1.5f) ? K.cx_loc_boltz32_surv_tc_bwd_q : K.cx_loc_boltz32_tc_bwd_q, B * ((T + 63) / 64), H, 128, bq));
                            PROF_SYNC(9, launch_grid((g_surv_tau > -1.5f) ? K.cx_loc_boltz32_surv_tc_bwd_kv : K.cx_loc_boltz32_tc_bwd_kv, B * ((T + 63) / 64), H, 128, bkv));
                        }
                    }
                    if (cfg.use_dyn_gamma) {
                        void *acs[] = {&s->loc_dg_raw, &W->dloc_G, &W->dloc_dg_raw, &B, &T, &H_kv};
                        launch_grid(K.cumsum_bth_bwd, B, H_kv, 1, acs);
                        CUdeviceptr ddgb = ptr_off(M->g, o->loc_dg_b);
                        void *ab_dg[] = {&W->dloc_dg_raw, &ddgb, &BT, &H_kv};
                        launch1d(K.sum_rows_bwd, H_kv, 64, ab_dg);
                    }
                    if (cfg.use_loc_qk) {
                        gpu_zero(W->dloc_qgr, (size_t)nBTD); gpu_zero(W->dloc_qgi, (size_t)nBTD);
                        gpu_zero(W->dloc_kgr, (size_t)nBTD); gpu_zero(W->dloc_kgi, (size_t)nBTD);
                        void *brot[] = {&s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &lom,
                                        &W->dloc_qrr, &W->dloc_qri, &W->dloc_krr, &W->dloc_kri,
                                        &W->dloc_qgr, &W->dloc_qgi, &W->dloc_kgr, &W->dloc_kgi, &dlom, &B, &T, &H};
                        PROF_SYNC(10, launch1d(cfg.gqa_mode > 0 ? K.cx_loc_rot32_gqa_bwd : K.cx_loc_rot32_bwd, BT * D, 256, brot));
                        CUdeviceptr uqr = ptr_off(M->p, o->loc_uqr), uqi = ptr_off(M->p, o->loc_uqi);
                        CUdeviceptr ukr = ptr_off(M->p, o->loc_ukr), uki = ptr_off(M->p, o->loc_uki);
                        CUdeviceptr duqr = ptr_off(M->g, o->loc_uqr), duqi = ptr_off(M->g, o->loc_uqi);
                        CUdeviceptr dukr = ptr_off(M->g, o->loc_ukr), duki = ptr_off(M->g, o->loc_uki);
                        void *abxq[] = {&W->dloc_qgr, &W->dloc_qgi, &uqr, &uqi, &W->dqnr, &W->dqni, &BT, &H};
                        void *abxk[] = {&W->dloc_kgr, &W->dloc_kgi, &ukr, &uki, &W->dknr, &W->dkni, &BT, &H};
                        launch_grid(K.cx_head32_gauge_bwd_x, (BT + 63) / 64, H, 256, abxq);
                        launch_grid(K.cx_head32_gauge_bwd_x, (BT + 63) / 64, H, 256, abxk);
                        int gu_blk = (BT < 32) ? BT : 32;
                        void *abuq[] = {&W->dloc_qgr, &W->dloc_qgi, &s->qnr, &s->qni, &duqr, &duqi, &BT, &H};
                        void *abuk[] = {&W->dloc_kgr, &W->dloc_kgi, &s->knr, &s->kni, &dukr, &duki, &BT, &H};
                        launch_grid(K.cx_head32_gauge_bwd_u, gu_blk, H, 256, abuq);
                        launch_grid(K.cx_head32_gauge_bwd_u, gu_blk, H, 256, abuk);
                    } else {
                        void *brot[] = {&s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &lom,
                                        &W->dloc_qrr, &W->dloc_qri, &W->dloc_krr, &W->dloc_kri,
                                        &W->dqnr, &W->dqni, &W->dknr, &W->dkni, &dlom, &B, &T, &H};
                        PROF_SYNC(10, launch1d(cfg.gqa_mode > 0 ? K.cx_loc_rot32_gqa_bwd : K.cx_loc_rot32_bwd, BT * D, 256, brot));
                    }
                }
                }
                /* Unit-norm V backward -> dvr, dvi */
                if (cfg.gqa_mode > 0) {
                    int chiral = (cfg.gqa_mode == 2);
                    void *arv[] = {&W->dvnr, &W->dvni, &W->dvn_kvr, &W->dvn_kvi, &BT, &H_kv, &chiral};
                    launch1d(K.cx_gqa2_reduce_bwd, BTH_kv * DH32, 256, arv);
                    void *uv[] = {&s->vn_kvr, &s->vn_kvi, &s->vir, &W->dvn_kvr, &W->dvn_kvi, &W->dvr, &W->dvi, &BT, &H_kv};
                    launch_grid(is_r32 ? K.cx_head32_unitnorm_bwd : K.cx_head_unitnorm_bwd, BTH_kv, 1, is_r32 ? DH32 : DH, uv);
                } else {
                    void *uv[] = {&s->vnr, &s->vni, &s->vir, &W->dvnr, &W->dvni, &W->dvr, &W->dvi, &BT, &H};
                    launch_grid(is_r32 ? K.cx_head32_unitnorm_bwd : K.cx_head_unitnorm_bwd, BTH, 1, is_r32 ? DH32 : DH, uv);
                }
                if (cfg.use_v0_skip && k >= 1) {
                    CUdeviceptr vlam = ptr_off(M->p, o->vlam), dvlam = ptr_off(M->g, o->vlam);
                    CUdeviceptr v0r = W->grad_ckpt ? W->v0_r : W->S[0].vr;
                    CUdeviceptr v0i = W->grad_ckpt ? W->v0_i : W->S[0].vi;
                    void *av0b[] = {&v0r, &v0i, &s->vr, &s->vi, &vlam,
                                    &W->dvr, &W->dvi, &W->dv0r, &W->dv0i, &dvlam, &nBTD_kv};
                    launch1d(K.v0_blend_bwd, nBTD_kv, 256, av0b);
                } else if (cfg.use_v0_skip && k == 0) {
                    float one = 1.0f;
                    void *ar[] = {&W->dvr, &W->dv0r, &one, &nBTD_kv}; launch1d(K.add_scaled_vec, nBTD_kv, 256, ar);
                    void *ai[] = {&W->dvi, &W->dv0i, &one, &nBTD_kv}; launch1d(K.add_scaled_vec, nBTD_kv, 256, ai);
                }
            }

            /* Q/K complex unit-norm bwd (optional Spinor Sharpness) */
            if (cfg.gqa_mode > 0) {
                int chiral = (cfg.gqa_mode == 2);
                void *ark[] = {&W->dknr, &W->dkni, &W->dkn_kvr, &W->dkn_kvi, &BT, &H_kv, &chiral};
                launch1d(K.cx_gqa2_reduce_bwd, BTH_kv * DH32, 256, ark);
            }
            CUdeviceptr kn_src_r = (cfg.gqa_mode > 0) ? s->kn_kvr : s->knr;
            CUdeviceptr kn_src_i = (cfg.gqa_mode > 0) ? s->kn_kvi : s->kni;
            CUdeviceptr dkn_src_r = (cfg.gqa_mode > 0) ? W->dkn_kvr : W->dknr;
            CUdeviceptr dkn_src_i = (cfg.gqa_mode > 0) ? W->dkn_kvi : W->dkni;
            if (is_r32 && cfg.use_sharp) {
                CUdeviceptr qs = ptr_off(M->p, o->q_sharp), dqs = ptr_off(M->g, o->q_sharp);
                CUdeviceptr ks = ptr_off(M->p, o->k_sharp), dks = ptr_off(M->g, o->k_sharp);
                void *uq[] = {&s->qr, &s->qi, &qs, &s->qnr, &s->qni, &s->qir, &W->dqnr, &W->dqni, &W->dqr, &W->dqi, &dqs, &BT, &H};
                void *uk[] = {&s->kr, &s->ki, &ks, &kn_src_r, &kn_src_i, &s->kir, &dkn_src_r, &dkn_src_i, &W->dkr, &W->dki, &dks, &BT, &H_kv};
                launch_grid(K.cx_head32_sharp_unitnorm_bwd, BTH, 1, DH32, uq);
                launch_grid(K.cx_head32_sharp_unitnorm_bwd, BTH_kv, 1, DH32, uk);
            } else {
                void *uq[] = {&s->qnr, &s->qni, &s->qir, &W->dqnr, &W->dqni, &W->dqr, &W->dqi, &BT, &H};
                void *uk[] = {&kn_src_r, &kn_src_i, &s->kir, &dkn_src_r, &dkn_src_i, &W->dkr, &W->dki, &BT, &H_kv};
                launch_grid(is_r32 ? K.cx_head32_unitnorm_bwd : K.cx_head_unitnorm_bwd, BTH, 1, is_r32 ? DH32 : DH, uq);
                launch_grid(is_r32 ? K.cx_head32_unitnorm_bwd : K.cx_head_unitnorm_bwd, BTH_kv, 1, is_r32 ? DH32 : DH, uk);
            }

            CUdeviceptr n1_src_r = cfg.use_spin_bilin ? s->in_r : s->n1_r;
            CUdeviceptr n1_src_i = cfg.use_spin_bilin ? s->in_i : s->n1_i;
            CUdeviceptr m1r = (cfg.use_conv4 && cfg.use_bilin_wave) ? s->m1_r : (cfg.use_conv4 ? s->c1_r : n1_src_r);
            CUdeviceptr m1i = (cfg.use_conv4 && cfg.use_bilin_wave) ? s->m1_i : (cfg.use_conv4 ? s->c1_i : n1_src_i);

            /* Q, K (+ optional V4-2 kshift4), V complex linear bwd -> tmpr, tmpi (dm1) */
            CUdeviceptr dk_lin_r = W->dkr, dk_lin_i = W->dki;
            if (cfg.use_kshift) {
                CUdeviceptr ksr = ptr_off(M->p, o->kshift_r), ksi = ptr_off(M->p, o->kshift_i);
                CUdeviceptr dksr = ptr_off(M->g, o->kshift_r), dksi = ptr_off(M->g, o->kshift_i);
                void *aks[] = {&s->k_pre_r, &s->k_pre_i, &ksr, &ksi, &W->dkr, &W->dki,
                               &W->tmpr2, &W->tmpi2, &dksr, &dksi, &B, &T, &D_kv};
                launch1d(K.cx_kshift4_bwd, nBTD_kv, 256, aks);
                dk_lin_r = W->tmpr2; dk_lin_i = W->tmpi2;
            }
            gpu_cx_linear_bwd(BT, D, D, m1r, m1i, ptr_off(M->p, o->wqr), ptr_off(M->p, o->wqi),
                              W->dqr, W->dqi, W->tmpr, W->tmpi, 0.0f, ptr_off(M->g, o->wqr), ptr_off(M->g, o->wqi));
            v2_cx_linear_bwd_rx(BT, D_kv, D, m1r, m1i, ptr_off(M->p, o->wkr), ptr_off(M->p, o->wki),
                              dk_lin_r, dk_lin_i, W->tmpr, W->tmpi, 1.0f, ptr_off(M->g, o->wkr), ptr_off(M->g, o->wki), 1);
            v2_cx_linear_bwd_rx(BT, D_kv, D, m1r, m1i, ptr_off(M->p, o->wvr), ptr_off(M->p, o->wvi),
                              W->dvr, W->dvi, W->tmpr, W->tmpi, 1.0f, ptr_off(M->g, o->wvr), ptr_off(M->g, o->wvi), 1);

            /* V2-4b: data-dependent local Loxo-Rel damping projection bwd -> accumulates into dm1 */
            if (cfg.use_loc_boltz && cfg.use_dyn_gamma) {
                gpu_gemm(0, 0, BT, D, H_kv, 1.0f, W->dloc_dg_raw, ptr_off(M->p, o->loc_dg_wr), 1.0f, W->tmpr);
                gpu_gemm(0, 0, BT, D, H_kv, 1.0f, W->dloc_dg_raw, ptr_off(M->p, o->loc_dg_wi), 1.0f, W->tmpi);
                gpu_gemm(1, 0, H_kv, D, BT, 1.0f, W->dloc_dg_raw, m1r, 1.0f, ptr_off(M->g, o->loc_dg_wr));
                gpu_gemm(1, 0, H_kv, D, BT, 1.0f, W->dloc_dg_raw, m1i, 1.0f, ptr_off(M->g, o->loc_dg_wi));
            }

            /* Delta / dyn / ortho ctrl branch backprop into dm1 (tmpr, tmpi) and ctrl_w, ctrl_b */
            if (cfg.mixer_mode == 6 || cfg.mixer_mode == 7 || cfg.mixer_mode == 8 || cfg.mixer_mode >= 10) {
                int Cc = (cfg.mixer_mode == 8) ? (7 * H) : ((cfg.mixer_mode >= 10) ? ((cfg.use_house || cfg.use_ortho_decay) ? 2 * H : H) : (3 * H));
                CUdeviceptr dcb = ptr_off(M->g, o->ctrl_b);
                void *ab[] = {&W->dctrl, &dcb, &BT, &Cc};
                launch1d(K.sum_rows_bwd, Cc, 64, ab);
                if (cfg.phase_gate) {
                    gpu_gemm(0, 0, BT, D, Cc, 1.0f, W->dctrl, ptr_off(M->p, o->ctrl_w),  1.0f, W->tmpr);
                    gpu_gemm(0, 0, BT, D, Cc, 1.0f, W->dctrl, ptr_off(M->p, o->ctrl_wi), 1.0f, W->tmpi);
                    gpu_gemm(1, 0, Cc, D, BT, 1.0f, W->dctrl, m1r, 1.0f, ptr_off(M->g, o->ctrl_w));
                    gpu_gemm(1, 0, Cc, D, BT, 1.0f, W->dctrl, m1i, 1.0f, ptr_off(M->g, o->ctrl_wi));
                } else {
                    gpu_gemm(0, 0, BT, D, Cc, 1.0f, W->dctrl, ptr_off(M->p, o->ctrl_w), 0.0f, W->dmag);
                    gpu_gemm(1, 0, Cc, D, BT, 1.0f, W->dctrl, s->mag, 1.0f, ptr_off(M->g, o->ctrl_w));
                    void *am[] = {&m1r, &m1i, &s->mag, &W->dmag, &W->tmpr, &W->tmpi, &nBTD};
                    launch1d(K.cx_mag_bwd, nBTD, 256, am);
                }
            }

            /* Optional V2-3 Kerr bilinear wavepacket + 4/8/16-tap complex causal wave-conv backward */
            CUdeviceptr dn1r = W->tmpr, dn1i = W->tmpi;
            if (cfg.use_conv4) {
                CUdeviceptr cr = ptr_off(M->p, o->conv_r), ci = ptr_off(M->p, o->conv_i);
                CUdeviceptr dcr = ptr_off(M->g, o->conv_r), dci = ptr_off(M->g, o->conv_i);
                CUfunction fn_conv_b = (cfg.use_conv4 == 16) ? K.cx_conv16_bwd : ((cfg.use_conv4 == 8) ? K.cx_conv8_bwd : K.cx_conv4_bwd);
                if (cfg.use_bilin_wave) {
                    CUdeviceptr bar = ptr_off(M->p, o->bilin_ar), bai = ptr_off(M->p, o->bilin_ai);
                    CUdeviceptr bbr = ptr_off(M->p, o->bilin_br), bbi = ptr_off(M->p, o->bilin_bi);
                    CUdeviceptr dbar = ptr_off(M->g, o->bilin_ar), dbai = ptr_off(M->g, o->bilin_ai);
                    CUdeviceptr dbbr = ptr_off(M->g, o->bilin_br), dbbi = ptr_off(M->g, o->bilin_bi);
                    gpu_zero(W->tmpr2, (size_t)nBTD);
                    gpu_zero(W->tmpi2, (size_t)nBTD);
                    void *abw[] = {&n1_src_r, &n1_src_i, &s->c1_r, &s->c1_i, &bar, &bai, &bbr, &bbi,
                                   &W->tmpr, &W->tmpi, &W->tmpr2, &W->tmpi2, &W->dvr, &W->dvi,
                                   &dbar, &dbai, &dbbr, &dbbi, &BT, &D};
                    launch1d(K.cx_bilin_wave_bwd, nBTD, 256, abw);
                    void *ac[] = {&n1_src_r, &n1_src_i, &cr, &ci, &W->dvr, &W->dvi, &W->dqr, &W->dqi, &dcr, &dci, &B, &T, &D};
                    launch1d(fn_conv_b, nBTD, 256, ac);
                    float one = 1.0f;
                    void *ar[] = {&W->dqr, &W->tmpr2, &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, ar);
                    void *ai[] = {&W->dqi, &W->tmpi2, &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, ai);
                    dn1r = W->dqr; dn1i = W->dqi;
                } else {
                    void *ac[] = {&n1_src_r, &n1_src_i, &cr, &ci, &W->tmpr, &W->tmpi, &W->dqr, &W->dqi, &dcr, &dci, &B, &T, &D};
                    launch1d(fn_conv_b, nBTD, 256, ac);
                    dn1r = W->dqr; dn1i = W->dqi;
                }
            }

            /* V2-2: output gate projection bwd -> accumulates directly into dn1r, dn1i */
            if (cfg.use_out_gate) {
                gpu_cx_linear_bwd(BT, D, D, n1_src_r, n1_src_i, ptr_off(M->p, o->wgr), ptr_off(M->p, o->wgi),
                                  W->dgr, W->dgi, dn1r, dn1i, 1.0f, ptr_off(M->g, o->wgr), ptr_off(M->g, o->wgi));
            }

            /* Norm 1 bwd accumulates into dzr, dzi (bypassed on single-sphere Spin+(2D,1)) */
            if (cfg.use_spin_bilin) {
                float one = 1.0f;
                void *an1r[] = {&W->dzr, &dn1r, &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, an1r);
                void *an1i[] = {&W->dzi, &dn1i, &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, an1i);
            } else {
                CUdeviceptr nw1 = ptr_off(M->p, o->norm1), dnw1 = ptr_off(M->g, o->norm1);
                void *an1[] = {&s->in_r, &s->in_i, &nw1, &s->ir1, &dn1r, &dn1i, &W->dzr, &W->dzi, &dnw1, &BT, &D};
                launch_grid(K.cx_rmsnorm_bwd, BT, 1, norm_blk, an1);
            }

            /* V2-6: Complex depth-superposition shortcut gradient into x_k (= s->in) */
            if (cfg.use_depth_res) {
                int dk = (k < cfg.default_K) ? k : (k % cfg.default_K);
                CUdeviceptr dark = ptr_off(M->p, M->depth_ar + (size_t)dk);
                CUdeviceptr daik = ptr_off(M->p, M->depth_ai + (size_t)dk);
                CUdeviceptr gdark = ptr_off(M->g, M->depth_ar + (size_t)dk);
                CUdeviceptr gdaik = ptr_off(M->g, M->depth_ai + (size_t)dk);
                void *adb[] = {&s->in_r, &s->in_i, &W->dfin_r, &W->dfin_i, &dark, &daik,
                               &W->dzr, &W->dzi, &gdark, &gdaik, &nBTD};
                launch_grid(K.cx_add_complex_scaled_bwd, 128, 1, 256, adb);
            }
            /* V3-2: Complex U-Net skip backward */
            if (cfg.use_unet_skip) {
                if (k >= K_steps / 2) {
                    int p = K_steps - 1 - k;
                    CUdeviceptr uar = ptr_off(M->p, M->unet_ar + (size_t)k);
                    CUdeviceptr uai = ptr_off(M->p, M->unet_ai + (size_t)k);
                    CUdeviceptr guar = ptr_off(M->g, M->unet_ar + (size_t)k);
                    CUdeviceptr guai = ptr_off(M->g, M->unet_ai + (size_t)k);
                    void *aub[] = {&W->S[p].in_r, &W->S[p].in_i, &W->dzr, &W->dzi, &uar, &uai,
                                   &W->du_skip_r[p], &W->du_skip_i[p], &guar, &guai, &nBTD};
                    launch_grid(K.cx_add_complex_scaled_bwd, 128, 1, 256, aub);
                } else {
                    float one = 1.0f;
                    void *aur[] = {&W->dzr, &W->du_skip_r[k], &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, aur);
                    void *aui[] = {&W->dzi, &W->du_skip_i[k], &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, aui);
                }
            }
            if (cfg.use_dirac_hc) {
                CUdeviceptr dm = ptr_off(M->p, o->dirac_m), ddm = ptr_off(M->g, o->dirac_m);
                void *ard[] = {&s->dL_in_r, &s->dL_in_i, &s->dR_in_r, &s->dR_in_i, &dm,
                               &W->dzr, &W->dzi, &W->dLr, &W->dLi, &W->dRr, &W->dRi, &ddm, &nBTD};
                launch_grid(K.dirac_read_bwd, 128, 1, 256, ard);
            }

            /* Add -dL_contract/d(psi^(K-1)) at the end of the final loop step */
            if (contract_scale > 0.0f && k == K_steps - 1) {
                float neg_sc = -contract_scale;
                void *gr[] = {&W->dzr, &W->fn_r, &neg_sc, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, gr);
                void *gi[] = {&W->dzi, &W->fn_i, &neg_sc, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, gi);
            }
        }
    }

    /* Finalize static SL(2,C) rotor and Eq. 3 Bessel param grads */
    if (cfg.mixer_mode == 5 || cfg.mixer_mode == 7 || cfg.mixer_mode == 9
        || (cfg.mixer_mode >= 10 && cfg.ortho_rot > 0)) {
        int P = (cfg.mixer_mode == 9 || cfg.mixer_mode == 14) ? (DH32 / 2) : (DH / 2);
        int HP = H * P;
        for (int l = 0; l < cfg.n_layers; l++) {
            CUdeviceptr eta = ptr_off(M->p, M->L[l].eta), deta = ptr_off(M->g, M->L[l].eta);
            CUdeviceptr om  = ptr_off(M->p, M->L[l].omega), dom = ptr_off(M->g, M->L[l].omega);
            CUdeviceptr rg  = ptr_off(M->p, M->L[l].raw_gamma), drg = ptr_off(M->g, M->L[l].raw_gamma);
            void *ar[] = {&eta, &om, &rg, &M->sl2c_dRr[l], &M->sl2c_dRi[l], &deta, &dom, &drg, &HP};
            launch1d(K.sl2c_rotors_bwd, HP, 64, ar);
        }
    }
    if (cfg.use_holo) {
        int nK = H * EMA_M * EMA_M;
        for (int l = 0; l < cfg.n_layers; l++) {
            CUdeviceptr rc = ptr_off(M->p, M->L[l].bessel_c), drc = ptr_off(M->g, M->L[l].bessel_c);
            CUdeviceptr rr = ptr_off(M->p, M->L[l].bessel_r), drr = ptr_off(M->g, M->L[l].bessel_r);
            void *ab[] = {&rc, &rr, &M->bessel_dK[l], &drc, &drr, &nK};
            launch1d(K.bessel_K_bwd, nK, 64, ab);
        }
    }

    /* 4. Embedding backward */
    if (cfg.use_dirac_hc && cfg.is_cx) {
        float half = 0.5f;
        CU_CHK(G.cuMemcpyDtoD(W->dzr, W->dLr, (size_t)nBTD * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(W->dzi, W->dLi, (size_t)nBTD * sizeof(float)));
        void *a1[] = {&W->dzr, &W->dRr, &half, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, a1);
        void *a2[] = {&W->dzi, &W->dRi, &half, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, a2);
    } else if (cfg.use_lie_step && cfg.is_cx) {
        float R_lie = sqrtf((float)DH32);
        void *sr[] = {&W->tmpr2, &W->dzr, &R_lie, &nBTD}; launch1d(K.scale_vec, nBTD, 256, sr);
        void *si[] = {&W->tmpi2, &W->dzi, &R_lie, &nBTD}; launch1d(K.scale_vec, nBTD, 256, si);
        void *au0[] = {&W->lie_z0_r, &W->lie_z0_i, &W->lie_z0_ir, &W->tmpr2, &W->tmpi2, &W->tmpr, &W->tmpi, &BT, &H};
        launch_grid(K.cx_head32_unitnorm_bwd, BTH, 1, DH32, au0);
        CU_CHK(G.cuMemcpyDtoD(W->dzr, W->tmpr, (size_t)nBTD * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(W->dzi, W->tmpi, (size_t)nBTD * sizeof(float)));
    } else if (cfg.use_spin_bilin && cfg.is_cx) {
        gpu_zero(W->tmpr, (size_t)nBTD);
        gpu_zero(W->tmpi, (size_t)nBTD);
        void *as0[] = {&W->z0_r, &W->z0_i, &W->lie_z0_ir, &W->dzr, &W->dzi, &W->tmpr, &W->tmpi, &BT, &D};
        launch_grid(K.cx_sphere_bwd, BT, 1, norm_blk, as0);
        CU_CHK(G.cuMemcpyDtoD(W->dzr, W->tmpr, (size_t)nBTD * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(W->dzi, W->tmpi, (size_t)nBTD * sizeof(float)));
    }
    if (cfg.looped) {
        float one = 1.0f;
        float z0_sc = sqrtf(2.0f * (float)D);
        void *a1[] = {&W->dzr, &W->dz0r, &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, a1);
        void *a2[] = {&W->dzi, &W->dz0i, &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, a2);
        void *s1[] = {&W->dzr, &W->dzr, &z0_sc, &nBTD}; launch1d(K.scale_vec, nBTD, 256, s1);
        void *s2[] = {&W->dzi, &W->dzi, &z0_sc, &nBTD}; launch1d(K.scale_vec, nBTD, 256, s2);
    }
    if (!cfg.is_cx) {
        CUdeviceptr der = ptr_off(M->g, M->emb_r);
        void *a[] = {&W->d_idx, &W->dzr, &der, &BT, &D};
        launch_grid(K.embed_real_bwd, BT, 1, D, a);
    } else if (cfg.use_ngram > 0) {
        CUdeviceptr dnb = ptr_off(M->g, M->ng_bias);
        int pg_blk = (D <= 128) ? 128 : (D <= 256 ? 256 : 512);
        void *ag[] = {&W->z0_raw_r, &W->z0_raw_i, &W->ng_proj_r, &W->ng_proj_i, &W->ng_gate,
                      &W->dzr, &W->dzi, &W->tmpr, &W->tmpi, &W->tmpr2, &W->tmpi2, &dnb, &BT, &D};
        launch_grid(K.cx_phase_gate_add_bwd, BT, 1, pg_blk, ag);
        int ng_mask = cfg.use_ngram - 1, ng_dim = cfg.ng_dim ? cfg.ng_dim : NG_DIM;
        gpu_cx_linear_bwd(BT, D, ng_dim, W->ng_raw_r, W->ng_raw_i,
                          ptr_off(M->p, M->wngr), ptr_off(M->p, M->wngi),
                          W->tmpr2, W->tmpi2, W->dng_raw_r, W->dng_raw_i, 0.0f,
                          ptr_off(M->g, M->wngr), ptr_off(M->g, M->wngi));
        CUdeviceptr dntr = ptr_off(M->g, M->ng_tab_r), dnti = ptr_off(M->g, M->ng_tab_i);
        if (cfg.use_ngram_v4) {
            CUdeviceptr ntr = ptr_off(M->p, M->ng_tab_r), nti = ptr_off(M->p, M->ng_tab_i);
            CUdeviceptr nwr = ptr_off(M->p, M->ng_wr), nwi = ptr_off(M->p, M->ng_wi);
            CUdeviceptr dnwr = ptr_off(M->g, M->ng_wr), dnwi = ptr_off(M->g, M->ng_wi);
            void *an[] = {&W->d_idx, &ntr, &nti, &nwr, &nwi, &W->dng_raw_r, &W->dng_raw_i,
                          &dntr, &dnti, &dnwr, &dnwi, &B, &T, &ng_mask, &ng_dim};
            launch_grid(K.cx_ngram_v4_bwd, BT, 1, ng_dim, an);
        } else {
            void *an[] = {&W->d_idx, &W->dng_raw_r, &W->dng_raw_i, &dntr, &dnti, &B, &T, &ng_mask, &ng_dim};
            launch_grid(K.cx_ngram_hash_bwd, BT, 1, ng_dim, an);
        }
        CUdeviceptr der = ptr_off(M->g, M->emb_r), dei = ptr_off(M->g, M->emb_i);
        void *a[] = {&W->d_idx, &W->tmpr, &W->tmpi, &der, &dei, &BT, &D};
        launch_grid(K.embed_cx_bwd, BT, 1, D, a);
    } else {
        CUdeviceptr der = ptr_off(M->g, M->emb_r), dei = ptr_off(M->g, M->emb_i);
        void *a[] = {&W->d_idx, &W->dzr, &W->dzi, &der, &dei, &BT, &D};
        launch_grid(K.embed_cx_bwd, BT, 1, D, a);
    }

    return (float)((double)mean_loss + contract_loss);
}

static float model_loss_and_backward(Model *M, Workspace *W, int B, int T, int K_steps, int valid_tokens,
                                     float contract_mu, float *ce_loss_out) {
    return model_loss_and_backward_acc(M, W, B, T, K_steps, valid_tokens, contract_mu, ce_loss_out, 1, 1);
}

static void muon_soft_stiefel_wq_cx(Workspace *W, CUdeviceptr wpr, CUdeviceptr wpi, int R, int C, float rho);

static int model_adamw_step(Model *M, Workspace *W, float lr, float wd, int step) {
    int n = (int)M->n_params;
    gpu_zero(W->d_gnorm, 1);
    void *ag[] = {&M->g, &M->g, &W->d_gnorm, &n};
    launch_grid(K.dot_reduce_partial, 128, 1, 256, ag);
    float gnorm2 = 0.0f;
    CU_CHK(G.cuMemcpyDtoH(&gnorm2, W->d_gnorm, sizeof(float)));
    float gnorm = sqrtf(gnorm2);
    if (!isfinite(gnorm)) {
        if (g_fp16 == MIXED_HALF && g_fp16_scale > 1.0f) {
            g_fp16_scale *= 0.5f;
            fprintf(stderr, "[fp16-scaler] step %d non-finite grad, scale -> %g (skipping)\n", step, g_fp16_scale);
            return 0;
        }
        fprintf(stderr, "Non-finite gradient norm, step %d\n", step); exit(1);
    }
    /* Unscale and clip in a single multiplier, after all microbatches. */
    float gscale = 1.0f / fmaxf(loss_scale(), gnorm);

    float b1 = 0.9f, b2 = 0.95f;
    float bc1 = 1.0f - powf(b1, (float)step);
    float bc2 = 1.0f - powf(b2, (float)step);
    void *aa[] = {&M->p, &M->g, &M->m, &M->v, &lr, &wd, &b1, &b2, &bc1, &bc2, &gscale, &n};
    launch1d(K.adamw_step, n, 256, aa);
    if (M->cfg.huginn_mode && M->cfg.is_cx) {
        for (int h = 0; h < M->cfg.n_heads; h++) {
            size_t ho = (size_t)h * DH32 * DH32;
            muon_soft_stiefel_wq_cx(W, ptr_off(M->p, M->q_cyc_r + ho), ptr_off(M->p, M->q_cyc_i + ho), DH32, DH32, 1.0f);
        }
    }
    return 1;
}

static void muon_soft_stiefel_wq_real(Workspace *W, CUdeviceptr wp, int R, int C, float rho) {
    int n = R * C;
    int S = (R <= C) ? R : C;
    int SS = S * S;
    CUdeviceptr xr = W->mu_xr, xnr = W->mu_xnr, ar = W->mu_ar, a2r = W->mu_a2r, br = W->mu_br;
    CU_CHK(G.cuMemcpyDtoD(xr, wp, (size_t)n * sizeof(float)));
    gpu_zero(W->d_gnorm, 1);
    void *ad[] = {&xr, &xr, &W->d_gnorm, &n}; launch_grid(K.dot_reduce_partial, 32, 1, 256, ad);
    void *as[] = {&xr, &W->d_gnorm, &n}; launch1d(K.real_scale_by_inv_sqrt, n, 256, as);
    for (int it = 0; it < 10; it++) {
        float a, b, c;
        slt_polarex_coeffs(it, &a, &b, &c);
        if (R <= C) gpu_gemm(0, 1, R, R, C, 1.0f, xr, xr, 0.0f, ar);
        else        gpu_gemm(1, 0, C, C, R, 1.0f, xr, xr, 0.0f, ar);
        gpu_gemm(0, 0, S, S, S, 1.0f, ar, ar, 0.0f, a2r);
        void *al[] = {&br, &ar, &b, &a2r, &c, &SS}; launch1d(K.muon_lincomb, SS, 256, al);
        void *asc[] = {&xnr, &xr, &a, &n}; launch1d(K.scale_vec, n, 256, asc);
        if (R <= C) gpu_gemm(0, 0, R, C, R, 1.0f, br, xr, 1.0f, xnr);
        else        gpu_gemm(0, 0, R, C, C, 1.0f, xr, br, 1.0f, xnr);
        CUdeviceptr tmp = xr; xr = xnr; xnr = tmp;
    }
    void *ab[] = {&wp, &xr, &rho, &n}; launch1d(K.muon_soft_stiefel_blend, n, 256, ab);
}

static void muon_soft_stiefel_wq_cx(Workspace *W, CUdeviceptr wpr, CUdeviceptr wpi, int R, int C, float rho) {
    int n = R * C;
    int S = (R <= C) ? R : C;
    int SS = S * S;
    CUdeviceptr xr = W->mu_xr, xi = W->mu_xi, xnr = W->mu_xnr, xni = W->mu_xni;
    CUdeviceptr ar = W->mu_ar, ai = W->mu_ai, a2r = W->mu_a2r, a2i = W->mu_a2i, br = W->mu_br, bi = W->mu_bi;
    CU_CHK(G.cuMemcpyDtoD(xr, wpr, (size_t)n * sizeof(float)));
    CU_CHK(G.cuMemcpyDtoD(xi, wpi, (size_t)n * sizeof(float)));
    gpu_zero(W->d_gnorm, 1);
    void *adr[] = {&xr, &xr, &W->d_gnorm, &n}; launch_grid(K.dot_reduce_partial, 32, 1, 256, adr);
    void *adi[] = {&xi, &xi, &W->d_gnorm, &n}; launch_grid(K.dot_reduce_partial, 32, 1, 256, adi);
    void *asn[] = {&xr, &xi, &W->d_gnorm, &n}; launch1d(K.cx_scale_by_inv_sqrt, n, 256, asn);
    for (int it = 0; it < 10; it++) {
        float a, b, c;
        slt_polarex_coeffs(it, &a, &b, &c);
        if (R <= C) {
            gpu_gemm(0, 1, R, R, C,  1.0f, xr, xr, 0.0f, ar);
            gpu_gemm(0, 1, R, R, C,  1.0f, xi, xi, 1.0f, ar);
            gpu_gemm(0, 1, R, R, C,  1.0f, xi, xr, 0.0f, ai);
            gpu_gemm(0, 1, R, R, C, -1.0f, xr, xi, 1.0f, ai);
        } else {
            gpu_gemm(1, 0, C, C, R,  1.0f, xr, xr, 0.0f, ar);
            gpu_gemm(1, 0, C, C, R,  1.0f, xi, xi, 1.0f, ar);
            gpu_gemm(1, 0, C, C, R,  1.0f, xr, xi, 0.0f, ai);
            gpu_gemm(1, 0, C, C, R, -1.0f, xi, xr, 1.0f, ai);
        }
        gpu_gemm(0, 0, S, S, S,  1.0f, ar, ar, 0.0f, a2r);
        gpu_gemm(0, 0, S, S, S, -1.0f, ai, ai, 1.0f, a2r);
        gpu_gemm(0, 0, S, S, S,  1.0f, ar, ai, 0.0f, a2i);
        gpu_gemm(0, 0, S, S, S,  1.0f, ai, ar, 1.0f, a2i);
        void *alr[] = {&br, &ar, &b, &a2r, &c, &SS}; launch1d(K.muon_lincomb, SS, 256, alr);
        void *ali[] = {&bi, &ai, &b, &a2i, &c, &SS}; launch1d(K.muon_lincomb, SS, 256, ali);
        void *scr[] = {&xnr, &xr, &a, &n}; launch1d(K.scale_vec, n, 256, scr);
        void *sci[] = {&xni, &xi, &a, &n}; launch1d(K.scale_vec, n, 256, sci);
        if (R <= C) {
            gpu_gemm(0, 0, R, C, R,  1.0f, br, xr, 1.0f, xnr);
            gpu_gemm(0, 0, R, C, R, -1.0f, bi, xi, 1.0f, xnr);
            gpu_gemm(0, 0, R, C, R,  1.0f, br, xi, 1.0f, xni);
            gpu_gemm(0, 0, R, C, R,  1.0f, bi, xr, 1.0f, xni);
        } else {
            gpu_gemm(0, 0, R, C, C,  1.0f, xr, br, 1.0f, xnr);
            gpu_gemm(0, 0, R, C, C, -1.0f, xi, bi, 1.0f, xnr);
            gpu_gemm(0, 0, R, C, C,  1.0f, xr, bi, 1.0f, xni);
            gpu_gemm(0, 0, R, C, C,  1.0f, xi, br, 1.0f, xni);
        }
        CUdeviceptr tr = xr; xr = xnr; xnr = tr;
        CUdeviceptr ti = xi; xi = xni; xni = ti;
    }
    void *abr[] = {&wpr, &xr, &rho, &n}; launch1d(K.muon_soft_stiefel_blend, n, 256, abr);
    void *abi[] = {&wpi, &xi, &rho, &n}; launch1d(K.muon_soft_stiefel_blend, n, 256, abi);
}

static void muon_polar_real(Workspace *W, CUdeviceptr wp, CUdeviceptr wg, CUdeviceptr wm,
                            int R, int C, float mu, float gscale,
                            const SltMuonCfg *sc, SltMatRole role,
                            float lr_adam, float lr_muon, float wd) {
    int n = R * C;
    CUdeviceptr xr = W->mu_xr, xnr = W->mu_xnr;
    CUdeviceptr ar = W->mu_ar, a2r = W->mu_a2r, br = W->mu_br;
    void *ap[] = {&wg, &wm, &xr, &mu, &gscale, &n};
    launch1d(K.muon_nesterov_prep, n, 256, ap);

    gpu_zero(W->d_gnorm, 1);
    void *ad[] = {&xr, &xr, &W->d_gnorm, &n};
    launch_grid(K.dot_reduce_partial, 32, 1, 256, ad);
    float n2 = 0.0f;
    CU_CHK(G.cuMemcpyDtoH(&n2, W->d_gnorm, sizeof(float)));
    float invn = 1.0f / (sqrtf(n2) + 1e-7f);
    void *as[] = {&xr, &xr, &invn, &n};
    launch1d(K.scale_vec, n, 256, as);

    const float a = 3.4445f, b = -4.7750f, c = 2.0315f;
    int S = (R <= C) ? R : C;
    int SS = S * S;
    for (int it = 0; it < 5; it++) {
        if (R <= C) {
            gpu_gemm(0, 1, R, R, C, 1.0f, xr, xr, 0.0f, ar);
        } else {
            gpu_gemm(1, 0, C, C, R, 1.0f, xr, xr, 0.0f, ar);
        }
        gpu_gemm(0, 0, S, S, S, 1.0f, ar, ar, 0.0f, a2r);
        void *al[] = {&br, &ar, (void *)&b, &a2r, (void *)&c, &SS};
        launch1d(K.muon_lincomb, SS, 256, al);
        void *asc[] = {&xnr, &xr, (void *)&a, &n};
        launch1d(K.scale_vec, n, 256, asc);
        if (R <= C) gpu_gemm(0, 0, R, C, R, 1.0f, br, xr, 1.0f, xnr);
        else        gpu_gemm(0, 0, R, C, C, 1.0f, xr, br, 1.0f, xnr);
        CUdeviceptr tmp = xr; xr = xnr; xnr = tmp;
    }
    float eff_lr = 0.0f, eff_wd = 0.0f, eff_scale = 0.0f;
    slt_muon_resolve_step(sc, role, R, C, lr_adam, lr_muon, wd, &eff_lr, &eff_wd, &eff_scale);
    void *au[] = {&wp, &xr, &eff_lr, &eff_wd, &eff_scale, &n};
    launch1d(K.muon_apply_update, n, 256, au);
    if (role == SLT_MAT_WQ) {
        float rho = slt_wq_stiefel_rho(sc);
        if (rho > 0.0f) muon_soft_stiefel_wq_real(W, wp, R, C, rho);
    } else if (role == SLT_MAT_W3 && sc && sc->w3_floor > 0.0f) {
        float tau = sc->w3_floor;
        void *af[] = {&wp, &R, &C, &tau};
        launch1d(K.muon_w3_col_floor_real, C, 256, af);
    }
}

static void muon_polar_cx(Workspace *W, CUdeviceptr wpr, CUdeviceptr wpi,
                          CUdeviceptr wgr, CUdeviceptr wgi, CUdeviceptr wmr, CUdeviceptr wmi,
                          int R, int C, float mu, float gscale,
                          const SltMuonCfg *sc, SltMatRole role,
                          float lr_adam, float lr_muon, float wd) {
    int n = R * C;
    CUdeviceptr xr = W->mu_xr, xi = W->mu_xi, xnr = W->mu_xnr, xni = W->mu_xni;
    CUdeviceptr ar = W->mu_ar, ai = W->mu_ai, a2r = W->mu_a2r, a2i = W->mu_a2i, br = W->mu_br, bi = W->mu_bi;
    void *apr[] = {&wgr, &wmr, &xr, &mu, &gscale, &n}; launch1d(K.muon_nesterov_prep, n, 256, apr);
    void *api[] = {&wgi, &wmi, &xi, &mu, &gscale, &n}; launch1d(K.muon_nesterov_prep, n, 256, api);

    /* Zero-host-sync GPU norm scaling (eliminates 58 cuMemcpyDtoH stalls/step!) */
    gpu_zero(W->d_gnorm, 1);
    void *adr[] = {&xr, &xr, &W->d_gnorm, &n}; launch_grid(K.dot_reduce_partial, 32, 1, 256, adr);
    void *adi[] = {&xi, &xi, &W->d_gnorm, &n}; launch_grid(K.dot_reduce_partial, 32, 1, 256, adi);
    void *asn[] = {&xr, &xi, &W->d_gnorm, &n}; launch1d(K.cx_scale_by_inv_sqrt, n, 256, asn);

    const float a = 3.4445f, b = -4.7750f, c = 2.0315f;
    int S = (R <= C) ? R : C;
    int SS = S * S;
    for (int it = 0; it < 5; it++) {
        if (R <= C) {
            /* A = X X^H = (Xr Xr^T + Xi Xi^T) + i (Xi Xr^T - Xr Xi^T) */
            gpu_gemm(0, 1, R, R, C,  1.0f, xr, xr, 0.0f, ar);
            gpu_gemm(0, 1, R, R, C,  1.0f, xi, xi, 1.0f, ar);
            gpu_gemm(0, 1, R, R, C,  1.0f, xi, xr, 0.0f, ai);
            gpu_gemm(0, 1, R, R, C, -1.0f, xr, xi, 1.0f, ai);
        } else {
            /* A = X^H X = (Xr^T Xr + Xi^T Xi) + i (Xr^T Xi - Xi^T Xr) */
            gpu_gemm(1, 0, C, C, R,  1.0f, xr, xr, 0.0f, ar);
            gpu_gemm(1, 0, C, C, R,  1.0f, xi, xi, 1.0f, ar);
            gpu_gemm(1, 0, C, C, R,  1.0f, xr, xi, 0.0f, ai);
            gpu_gemm(1, 0, C, C, R, -1.0f, xi, xr, 1.0f, ai);
        }
        /* A^2 = A * A */
        gpu_gemm(0, 0, S, S, S,  1.0f, ar, ar, 0.0f, a2r);
        gpu_gemm(0, 0, S, S, S, -1.0f, ai, ai, 1.0f, a2r);
        gpu_gemm(0, 0, S, S, S,  1.0f, ar, ai, 0.0f, a2i);
        gpu_gemm(0, 0, S, S, S,  1.0f, ai, ar, 1.0f, a2i);

        void *alr[] = {&br, &ar, (void *)&b, &a2r, (void *)&c, &SS}; launch1d(K.muon_lincomb, SS, 256, alr);
        void *ali[] = {&bi, &ai, (void *)&b, &a2i, (void *)&c, &SS}; launch1d(K.muon_lincomb, SS, 256, ali);

        void *scr[] = {&xnr, &xr, (void *)&a, &n}; launch1d(K.scale_vec, n, 256, scr);
        void *sci[] = {&xni, &xi, (void *)&a, &n}; launch1d(K.scale_vec, n, 256, sci);
        if (R <= C) {
            /* Xn = a X + B X */
            gpu_gemm(0, 0, R, C, R,  1.0f, br, xr, 1.0f, xnr);
            gpu_gemm(0, 0, R, C, R, -1.0f, bi, xi, 1.0f, xnr);
            gpu_gemm(0, 0, R, C, R,  1.0f, br, xi, 1.0f, xni);
            gpu_gemm(0, 0, R, C, R,  1.0f, bi, xr, 1.0f, xni);
        } else {
            /* Xn = a X + X B */
            gpu_gemm(0, 0, R, C, C,  1.0f, xr, br, 1.0f, xnr);
            gpu_gemm(0, 0, R, C, C, -1.0f, xi, bi, 1.0f, xnr);
            gpu_gemm(0, 0, R, C, C,  1.0f, xr, bi, 1.0f, xni);
            gpu_gemm(0, 0, R, C, C,  1.0f, xi, br, 1.0f, xni);
        }
        CUdeviceptr tr = xr; xr = xnr; xnr = tr;
        CUdeviceptr ti = xi; xi = xni; xni = ti;
    }
    float eff_lr = 0.0f, eff_wd = 0.0f, eff_scale = 0.0f;
    slt_muon_resolve_step(sc, role, R, C, lr_adam, lr_muon, wd, &eff_lr, &eff_wd, &eff_scale);
    void *aur[] = {&wpr, &xr, &eff_lr, &eff_wd, &eff_scale, &n}; launch1d(K.muon_apply_update, n, 256, aur);
    void *aui[] = {&wpi, &xi, &eff_lr, &eff_wd, &eff_scale, &n}; launch1d(K.muon_apply_update, n, 256, aui);
    if (role == SLT_MAT_WQ) {
        float rho = slt_wq_stiefel_rho(sc);
        if (rho > 0.0f) muon_soft_stiefel_wq_cx(W, wpr, wpi, R, C, rho);
    } else if (role == SLT_MAT_W3 && sc && sc->w3_floor > 0.0f) {
        float tau = sc->w3_floor;
        void *af[] = {&wpr, &wpi, &R, &C, &tau};
        launch1d(K.muon_w3_col_floor_cx, C, 256, af);
    }
}

static int model_muon_step(Model *M, Workspace *W, float lr_adam, float lr_muon, float wd, int step) {
    int n = (int)M->n_params;
    gpu_zero(W->d_gnorm, 1);
    void *ag[] = {&M->g, &M->g, &W->d_gnorm, &n};
    launch_grid(K.dot_reduce_partial, 128, 1, 256, ag);
    float gnorm2 = 0.0f;
    CU_CHK(G.cuMemcpyDtoH(&gnorm2, W->d_gnorm, sizeof(float)));
    float gnorm = sqrtf(gnorm2);
    if (!isfinite(gnorm)) {
        if (g_fp16 == MIXED_HALF && g_fp16_scale > 1.0f) {
            g_fp16_scale *= 0.5f;
            fprintf(stderr, "[fp16-scaler] step %d non-finite grad, scale -> %g (skipping)\n", step, g_fp16_scale);
            return 0;
        }
        fprintf(stderr, "Non-finite gradient norm, step %d\n", step); exit(1);
    }
    /* Unscale and clip in a single multiplier, after all microbatches. */
    float gscale = 1.0f / fmaxf(loss_scale(), gnorm);

    /* 1. AdamW on all non-2D params (embeddings, norms, conv taps, rotors, Bessel, gates, biases) */
    float b1 = 0.9f, b2 = 0.95f;
    float bc1 = 1.0f - powf(b1, (float)step);
    float bc2 = 1.0f - powf(b2, (float)step);
    void *aa[] = {&M->p, &M->g, &M->m, &M->v, &M->muon_mask, &lr_adam, &wd, &b1, &b2, &bc1, &bc2, &gscale, &n};
    launch1d(K.adamw_step_masked, n, 256, aa);

    /* 2. Complex Unitary Polar Muon (or Real Stiefel Muon) on all 2D weight matrices */
    ModelCfg cfg = M->cfg;
    int D = cfg.dim, D_kv = (cfg.gqa_mode > 0) ? (D / 2) : D, F = cfg.ffn_dim;
    float mu = 0.95f;
    SltMuonCfg sc = {g_muon_c_rms, g_w3_floor, g_wq_stiefel, g_cur_lr_ratio};
    for (int l = 0; l < cfg.n_layers; l++) {
        LayerOff *o = &M->L[l];
        if (!cfg.is_cx) {
            #define MR(off, r, c, role) muon_polar_real(W, ptr_off(M->p, off), ptr_off(M->g, off), ptr_off(M->m, off), (r), (c), mu, gscale, &sc, (role), lr_adam, lr_muon, wd)
            MR(o->wqr, D, D, SLT_MAT_WQ); MR(o->wkr, D_kv, D, SLT_MAT_WK);
            MR(o->wvr, D_kv, D, SLT_MAT_OTHER); MR(o->wor, D, D, SLT_MAT_OTHER);
            MR(o->w1r, F, D, SLT_MAT_OTHER); MR(o->w2r, F, D, SLT_MAT_OTHER); MR(o->w3r, D, F, SLT_MAT_W3);
            #undef MR
        } else {
            #define MC(or_, oi_, r, c, role) muon_polar_cx(W, ptr_off(M->p, or_), ptr_off(M->p, oi_), ptr_off(M->g, or_), ptr_off(M->g, oi_), ptr_off(M->m, or_), ptr_off(M->m, oi_), (r), (c), mu, gscale, &sc, (role), lr_adam, lr_muon, wd)
            MC(o->wqr, o->wqi, D, D, SLT_MAT_WQ); MC(o->wkr, o->wki, D_kv, D, SLT_MAT_WK);
            MC(o->wvr, o->wvi, D_kv, D, SLT_MAT_OTHER); MC(o->wor, o->woi, D, D, SLT_MAT_OTHER);
            if (cfg.use_out_gate) { MC(o->wgr, o->wgi, D, D, SLT_MAT_OTHER); }
            if (cfg.use_loc_boltz && cfg.use_loc_qk) {
                for (int h = 0; h < cfg.n_heads; h++) {
                    size_t ho = (size_t)h * DH32 * DH32;
                    MC(o->loc_uqr + ho, o->loc_uqi + ho, DH32, DH32, SLT_MAT_OTHER);
                    MC(o->loc_ukr + ho, o->loc_uki + ho, DH32, DH32, SLT_MAT_OTHER);
                }
            }
            MC(o->w1r, o->w1i, F, D, SLT_MAT_OTHER); MC(o->w2r, o->w2i, F, D, SLT_MAT_OTHER); MC(o->w3r, o->w3i, D, F, SLT_MAT_W3);
            if (cfg.use_spin_bilin) { MC(o->wlin_r, o->wlin_i, D, D, SLT_MAT_OTHER); }
            #undef MC
        }
    }
    if (cfg.use_ngram > 0 && cfg.is_cx) {
        int ngd = cfg.ng_dim ? cfg.ng_dim : NG_DIM;
        muon_polar_cx(W, ptr_off(M->p, M->wngr), ptr_off(M->p, M->wngi),
                      ptr_off(M->g, M->wngr), ptr_off(M->g, M->wngi),
                      ptr_off(M->m, M->wngr), ptr_off(M->m, M->wngi),
                      D, ngd, mu, gscale, &sc, SLT_MAT_OTHER, lr_adam, lr_muon, wd);
        if (cfg.use_ngram_l1) {
            muon_polar_cx(W, ptr_off(M->p, M->wng1r), ptr_off(M->p, M->wng1i),
                          ptr_off(M->g, M->wng1r), ptr_off(M->g, M->wng1i),
                          ptr_off(M->m, M->wng1r), ptr_off(M->m, M->wng1i),
                          D, ngd, mu, gscale, &sc, SLT_MAT_OTHER, lr_adam, lr_muon, wd);
        }
        if (cfg.use_ng_out) {
            muon_polar_cx(W, ptr_off(M->p, M->wngor), ptr_off(M->p, M->wngoi),
                          ptr_off(M->g, M->wngor), ptr_off(M->g, M->wngoi),
                          ptr_off(M->m, M->wngor), ptr_off(M->m, M->wngoi),
                          D, ngd, mu, gscale, &sc, SLT_MAT_OTHER, lr_adam, lr_muon, wd);
        }
    }
    if (cfg.use_mtp && cfg.is_cx) {
        muon_polar_cx(W, ptr_off(M->p, M->mtp1_r), ptr_off(M->p, M->mtp1_i),
                      ptr_off(M->g, M->mtp1_r), ptr_off(M->g, M->mtp1_i),
                      ptr_off(M->m, M->mtp1_r), ptr_off(M->m, M->mtp1_i),
                      D, D, mu, gscale, &sc, SLT_MAT_OTHER, lr_adam, lr_muon, wd);
        muon_polar_cx(W, ptr_off(M->p, M->mtp2_r), ptr_off(M->p, M->mtp2_i),
                      ptr_off(M->g, M->mtp2_r), ptr_off(M->g, M->mtp2_i),
                      ptr_off(M->m, M->mtp2_r), ptr_off(M->m, M->mtp2_i),
                      D, D, mu, gscale, &sc, SLT_MAT_OTHER, lr_adam, lr_muon, wd);
    }
    if (cfg.huginn_mode && cfg.is_cx) {
        for (int h = 0; h < cfg.n_heads; h++) {
            size_t ho = (size_t)h * DH32 * DH32;
            muon_polar_cx(W, ptr_off(M->p, M->q_cyc_r + ho), ptr_off(M->p, M->q_cyc_i + ho),
                          ptr_off(M->g, M->q_cyc_r + ho), ptr_off(M->g, M->q_cyc_i + ho),
                          ptr_off(M->m, M->q_cyc_r + ho), ptr_off(M->m, M->q_cyc_i + ho),
                          DH32, DH32, mu, gscale, &sc, SLT_MAT_OTHER, lr_adam, lr_muon, wd);
            muon_soft_stiefel_wq_cx(W, ptr_off(M->p, M->q_cyc_r + ho), ptr_off(M->p, M->q_cyc_i + ho),
                                    DH32, DH32, 1.0f);
        }
    }
    return 1;
}

/* -------------------------------------------------------------------------
   Binary byte dataset loader (mmap)
   ------------------------------------------------------------------------- */
typedef struct {
    const uint8_t *data;
    size_t len;
    int fd;
} ByteData;

static ByteData data_open(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); exit(1); }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); exit(1); }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    ByteData d = {(const uint8_t *)p, (size_t)st.st_size, fd};
    return d;
}

static void data_close(ByteData *d) {
    munmap((void *)d->data, d->len);
    close(d->fd);
}

static void sample_batch(const ByteData *d, int B, int T, Rng *rng, int *hx, int *hy) {
    uint64_t span = (uint64_t)(d->len - (size_t)T - 2);
    for (int b = 0; b < B; b++) {
        size_t s = (size_t)(rng_u64(rng) % span);
        for (int t = 0; t < T; t++) {
            hx[b * T + t] = (int)d->data[s + (size_t)t];
            hy[b * T + t] = (int)d->data[s + (size_t)t + 1];
        }
    }
}

/* Body-only prompt-masked episode index for sandbox-verified pure-primitive Blood SFT. */
typedef struct { size_t off, len, split, hdr_len; } PrimEp;
typedef struct { const uint8_t *data; size_t len; PrimEp *eps; size_t n_eps; } PrimIndex;

static size_t prim_find_sub(const uint8_t *buf, size_t len, size_t start, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0 || start + nlen > len) return (size_t)-1;
    for (size_t i = start; i + nlen <= len; i++) {
        if (memcmp(buf + i, needle, nlen) == 0) return i;
    }
    return (size_t)-1;
}

static const char *g_train_bin_override = "";
static PrimIndex prim_index_build(const ByteData *bd) {
    size_t cap = 8192, n = 0;
    PrimEp *eps = (PrimEp *)malloc(cap * sizeof(PrimEp));
    const char *hdr = "namespace sandbox\n\n";
    size_t hdr_len = strlen(hdr);
    size_t off = 0;
    while (off < bd->len) {
        size_t end = off;
        while (end < bd->len && bd->data[end] != 0) end++;
        if (end > off) {
            size_t elen = end - off;
            const uint8_t *ep = bd->data + off;
            if (elen > hdr_len && memcmp(ep, hdr, hdr_len) == 0) {
                size_t pfn = prim_find_sub(ep, elen, hdr_len - 1, "\npub fn ");
                if (pfn != (size_t)-1) {
                    size_t nxt_fn;
                    while ((nxt_fn = prim_find_sub(ep, elen, pfn + 8, "\npub fn ")) != (size_t)-1) pfn = nxt_fn;
                    size_t ob_nl = prim_find_sub(ep, elen, pfn + 8, "{\n");
                    size_t split = (ob_nl != (size_t)-1) ? (ob_nl + 2) : (size_t)-1;
                    if (split == (size_t)-1) {
                        size_t ob = prim_find_sub(ep, elen, pfn + 8, "{");
                        if (ob != (size_t)-1) split = ob + 1;
                    }
                    if (split != (size_t)-1 && split >= 20 && split + 2 < elen) {
                        if (n == cap) { cap *= 2; eps = (PrimEp *)realloc(eps, cap * sizeof(PrimEp)); }
                        eps[n++] = (PrimEp){off, elen, split, hdr_len};
                    }
                }
            }
        }
        off = end + 1;
    }
    if (n == 0) { fprintf(stderr, "prim_index_build: 0 valid episodes\n"); exit(1); }
    return (PrimIndex){bd->data, bd->len, eps, n};
}

static int sample_prim_masked_batch(const PrimIndex *pi, int B, int T, Rng *rng, int *hx, int *hy) {
    int valid = 0;
    uint8_t *tmp = (uint8_t *)malloc((size_t)T + 2);
    for (int b = 0; b < B; b++) {
        int *rx = hx + (size_t)b * (size_t)T;
        int *ry = hy + (size_t)b * (size_t)T;
        for (int t = 0; t < T; t++) { rx[t] = '\n'; ry[t] = -1; }
        size_t idx = (size_t)(rng_u64(rng) % (uint64_t)pi->n_eps);
        PrimEp e = pi->eps[idx];
        size_t tot = 0, split = 0;
        if (!g_neg_bin_override[0] && (rng_u64(rng) % 5ULL) == 0ULL && e.len > e.hdr_len + 3 && memcmp(pi->data + e.off + e.hdr_len, "///", 3) == 0) {
            size_t h_idx = (size_t)(rng_u64(rng) % (uint64_t)pi->n_eps);
            PrimEp h = pi->eps[h_idx];
            size_t body2_len = e.len - e.hdr_len;
            if (h_idx != idx && h.len > h.hdr_len + 3 && memcmp(pi->data + h.off + h.hdr_len, "///", 3) == 0
                && h.len + 1 + body2_len <= (size_t)T) {
                memcpy(tmp, pi->data + h.off, h.len);
                tmp[h.len] = '\n';
                memcpy(tmp + h.len + 1, pi->data + e.off + e.hdr_len, body2_len);
                tot = h.len + 1 + body2_len;
                split = h.len + 1 + (e.split - e.hdr_len);
            }
        }
        if (tot == 0) {
            tot = (e.len <= (size_t)T) ? e.len : (size_t)T;
            memcpy(tmp, pi->data + e.off, tot);
            split = e.split;
        }
        for (size_t t = 0; t < tot && (int)t < T; t++) rx[t] = (int)tmp[t];
        for (size_t t = split - 1; t + 1 < tot && (int)t < T; t++) {
            ry[t] = (int)tmp[t + 1];
            valid++;
        }
    }
    free(tmp);
    return valid;
}

static double eval_prim_val(Model *M, Workspace *W, const PrimIndex *pv, int B, int T, int K_steps) {
    /* Short blood_coder_v3_va episodes are <=1024B; avoid 8x-64x wasted pad forward when T>=4096 */
    int Tp = (T > 1024) ? 1024 : T;
    int *hx = (int *)malloc((size_t)B * Tp * sizeof(int));
    int *hy = (int *)malloc((size_t)B * Tp * sizeof(int));
    double tot_loss = 0.0;
    long long tot_valid = 0;
    for (size_t base = 0; base < pv->n_eps; base += (size_t)B) {
        int batch_valid = 0;
        for (int b = 0; b < B; b++) {
            int *rx = hx + (size_t)b * (size_t)Tp;
            int *ry = hy + (size_t)b * (size_t)Tp;
            for (int t = 0; t < Tp; t++) { rx[t] = '\n'; ry[t] = -1; }
            size_t idx = base + (size_t)b;
            if (idx >= pv->n_eps) continue;
            PrimEp e = pv->eps[idx];
            size_t tot = (e.len <= (size_t)Tp) ? e.len : (size_t)Tp;
            const uint8_t *ep = pv->data + e.off;
            for (size_t t = 0; t < tot; t++) rx[t] = (int)ep[t];
            for (size_t t = e.split - 1; t + 1 < tot; t++) {
                ry[t] = (int)ep[t + 1];
                batch_valid++;
            }
        }
        if (batch_valid == 0) continue;
        CU_CHK(G.cuMemcpyHtoD(W->d_idx, hx, (size_t)B * Tp * sizeof(int)));
        CU_CHK(G.cuMemcpyHtoD(W->d_tgt, hy, (size_t)B * Tp * sizeof(int)));
        model_forward(M, W, B, Tp, K_steps, 0, NULL);
        gpu_zero(W->d_loss, 1);
        CUdeviceptr nullp = 0; float z = 0.0f; int BT = B * Tp;
        void *ax[] = {&W->logits, &W->d_tgt, &nullp, &W->d_loss, &nullp, &z, &BT, &Tp};
        launch_grid(K.xent256_fwd_bwd, BT, 1, VOCAB, ax);
        float lsum = 0.0f;
        CU_CHK(G.cuMemcpyDtoH(&lsum, W->d_loss, sizeof(float)));
        tot_loss += (double)lsum;
        tot_valid += batch_valid;
    }
    free(hx); free(hy);
    return (tot_valid > 0) ? (tot_loss / ((double)tot_valid * LN2)) : 0.0;
}

/* -------------------------------------------------------------------------
   Verification suite: causality, U(1) equivariance, T=1024, central finite-diff gradcheck
   ------------------------------------------------------------------------- */
static unsigned int host_ngram_bucket(const int *idx_row, int t, int n, int mask) {
    unsigned int h = 2166136261u ^ ((unsigned int)n * 2654435761u);
    for (int k = n - 1; k >= 0; k--) {
        unsigned int byte_v = (t >= k) ? (unsigned int)(idx_row[t - k] & 255) : 256u;
        h ^= byte_v;
        h *= 16777619u;
    }
    return (h ^ (h >> 16)) & (unsigned int)mask;
}

static unsigned int host_ngram_v4_bucket(const int *row, int t, int n, int mask) {
    unsigned int h = 2166136261u ^ ((unsigned int)n * 0x9e3779b9u);
    for (int k = 0; k < n; k++) {
        unsigned int b = (t - k >= 0) ? (unsigned int)(row[t - k] & 0xff) : 256u;
        h ^= b; h *= 16777619u;
    }
    h ^= (h >> 16); h *= 0x85ebca6bu; h ^= (h >> 13);
    return h & (unsigned int)mask;
}

static void run_verify(const ArmKind *arms, int n_arms, int big) {
    /* Use strict IEEE fp32 GEMM (disable 10-bit TF32 & BF16) and fp32 ref boltz for finite-diff gradcheck */
    BLAS_CHK(G.cublasSetMathMode(G.blas, 0));
    g_use_ref_boltz = 1;
    g_fp16 = 0;
    printf("=== Pure C + SM %d.%d PTX Verification & Finite-Diff Gradcheck (V2) ===\n", G.sm_major, G.sm_minor);
    printf("%-16s %9s %10s %10s %10s %10s\n", "Arm", "Params", "CausalErr", "U1EqErr", "MaxGradErr", "Finite1024");
    printf("------------------------------------------------------------------------\n");

    int B = 2, T = 24;
    for (int ai = 0; ai < n_arms; ++ai)
        if (arms[ai] >= ARM_V6_NOHOLO_5M) T = 39;  /* two full chunks + a tail */
    int split = T == 39 ? 35 : 12;
    int *hx = (int *)malloc((size_t)B * T * sizeof(int));
    int *hy = (int *)malloc((size_t)B * T * sizeof(int));
    Rng rng = {42};
    for (int i = 0; i < B * T; i++) {
        hx[i] = (int)(rng_u64(&rng) % VOCAB);
        hy[i] = (int)(rng_u64(&rng) % VOCAB);
    }

    int *hlong = (int *)malloc(1024 * sizeof(int));
    for (int i = 0; i < 1024; i++) hlong[i] = (int)(rng_u64(&rng) % VOCAB);

    for (int ai = 0; ai < n_arms; ai++) {
        int a = (int)arms[ai];
        ModelCfg cfg = make_cfg((ArmKind)a, 3, big);
        Model M; model_init(&M, cfg, 100 + (uint64_t)a);
        Workspace W; ws_init(&W, cfg, B, 1024, cfg.default_K);

        /* 1. Causality check */
        CU_CHK(G.cuMemcpyHtoD(W.d_idx, hx, (size_t)B * T * sizeof(int)));
        model_forward(&M, &W, B, T, cfg.default_K, 0, NULL);
        float *la = (float *)malloc((size_t)B * T * VOCAB * sizeof(float));
        float *lb = (float *)malloc((size_t)B * T * VOCAB * sizeof(float));
        CU_CHK(G.cuMemcpyDtoH(la, W.logits, (size_t)B * T * VOCAB * sizeof(float)));

        int *hx2 = (int *)malloc((size_t)B * T * sizeof(int));
        memcpy(hx2, hx, (size_t)B * T * sizeof(int));
        for (int b = 0; b < B; b++) for (int t = split; t < T; t++) hx2[b * T + t] = (hx2[b * T + t] + 13) % VOCAB;
        CU_CHK(G.cuMemcpyHtoD(W.d_idx, hx2, (size_t)B * T * sizeof(int)));
        model_forward(&M, &W, B, T, cfg.default_K, 0, NULL);
        CU_CHK(G.cuMemcpyDtoH(lb, W.logits, (size_t)B * T * VOCAB * sizeof(float)));
        float causal_err = 0.0f;
        for (int b = 0; b < B; b++) for (int t = 0; t < split; t++) for (int v = 0; v < VOCAB; v++) {
            float d = fabsf(la[(b * T + t) * VOCAB + v] - lb[(b * T + t) * VOCAB + v]);
            if (!isfinite(d) || d > causal_err) causal_err = isfinite(d) ? d : INFINITY;
        }
        free(la); free(lb); free(hx2);

        /* 2. U(1) global phase equivariance on complex models:
              rotating emb -> e^{i theta} emb rotates psi^(K) -> e^{i theta} psi^(K),
              so tied readout Re<e^{i theta} e_b | e^{i theta} psi^(K)> is INVARIANT! */
        float u1_err = -1.0f;
        if (cfg.is_cx && !cfg.use_geo && !cfg.use_holo && !cfg.phase_gate && !cfg.use_split_glu) {
            CU_CHK(G.cuMemcpyHtoD(W.d_idx, hx, (size_t)B * T * sizeof(int)));
            model_forward(&M, &W, B, T, cfg.default_K, 0, NULL);
            float *l0 = (float *)malloc((size_t)B * T * VOCAB * sizeof(float));
            float *l1 = (float *)malloc((size_t)B * T * VOCAB * sizeof(float));
            CU_CHK(G.cuMemcpyDtoH(l0, W.logits, (size_t)B * T * VOCAB * sizeof(float)));

            size_t en = (size_t)VOCAB * cfg.dim;
            float *er = (float *)malloc(en * sizeof(float)), *ei = (float *)malloc(en * sizeof(float));
            float *er2 = (float *)malloc(en * sizeof(float)), *ei2 = (float *)malloc(en * sizeof(float));
            CU_CHK(G.cuMemcpyDtoH(er, ptr_off(M.p, M.emb_r), en * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoH(ei, ptr_off(M.p, M.emb_i), en * sizeof(float)));
            float cs = cosf(1.2345f), sn = sinf(1.2345f);
            for (size_t i = 0; i < en; i++) {
                er2[i] = er[i] * cs - ei[i] * sn;
                ei2[i] = er[i] * sn + ei[i] * cs;
            }
            CU_CHK(G.cuMemcpyHtoD(ptr_off(M.p, M.emb_r), er2, en * sizeof(float)));
            CU_CHK(G.cuMemcpyHtoD(ptr_off(M.p, M.emb_i), ei2, en * sizeof(float)));
            model_forward(&M, &W, B, T, cfg.default_K, 0, NULL);
            CU_CHK(G.cuMemcpyDtoH(l1, W.logits, (size_t)B * T * VOCAB * sizeof(float)));
            /* Restore original emb */
            CU_CHK(G.cuMemcpyHtoD(ptr_off(M.p, M.emb_r), er, en * sizeof(float)));
            CU_CHK(G.cuMemcpyHtoD(ptr_off(M.p, M.emb_i), ei, en * sizeof(float)));

            u1_err = 0.0f;
            for (int i = 0; i < B * T * VOCAB; i++) {
                float d = fabsf(l0[i] - l1[i]);
                if (d > u1_err) u1_err = d;
            }
            free(l0); free(l1); free(er); free(ei); free(er2); free(ei2);
        }

        /* 3. Central finite-difference gradcheck across diverse parameter classes
              (For looped arms, also verify nonzero contract_mu=0.25 exact gradients!) */
        float v_mu = (cfg.looped && cfg.is_cx) ? 0.25f : 0.0f;
        CU_CHK(G.cuMemcpyHtoD(W.d_idx, hx, (size_t)B * T * sizeof(int)));
        CU_CHK(G.cuMemcpyHtoD(W.d_tgt, hy, (size_t)B * T * sizeof(int)));
        model_forward(&M, &W, B, T, cfg.default_K, 1, NULL);
        model_loss_and_backward(&M, &W, B, T, cfg.default_K, B * T, v_mu, NULL);

        float *hg = (float *)malloc(M.n_params * sizeof(float));
        float *hp = (float *)malloc(M.n_params * sizeof(float));
        CU_CHK(G.cuMemcpyDtoH(hg, M.g, M.n_params * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoH(hp, M.p, M.n_params * sizeof(float)));

        /* Pick representative indices from every parameter tensor! */
        size_t probes[256];
        const char *pnames[256];
        int np = 0;
        #define ADD_P(off, nm) do { if (np >= 256) abort(); probes[np] = (off); pnames[np] = (nm); np++; } while (0)
        ADD_P(M.emb_r + (size_t)hx[0] * cfg.dim + 3, "emb_r");
        if (cfg.is_cx) ADD_P(M.emb_i + (size_t)hx[1] * cfg.dim + 5, "emb_i");
        if (cfg.use_untied_head) {
            ADD_P(M.lm_r + (size_t)hy[0] * cfg.dim + 7, "lm_r");
            if (cfg.is_cx) ADD_P(M.lm_i + (size_t)hy[1] * cfg.dim + 9, "lm_i");
        }
        if (cfg.use_untied_head || cfg.use_born_head) {
            ADD_P(M.lm_b + (size_t)hy[2], "lm_b");
        }
        if (cfg.use_born_head && cfg.is_cx) {
            ADD_P(M.lm_born + (size_t)hy[0], "lm_born");
        }
        if (cfg.use_ngram > 0 && cfg.is_cx) {
            int ngd = cfg.ng_dim ? cfg.ng_dim : NG_DIM;
            unsigned int bk = cfg.use_ngram_v4 ? host_ngram_v4_bucket(hx, 6, 3, cfg.use_ngram - 1)
                                               : host_ngram_bucket(hx, 6, 3, cfg.use_ngram - 1);
            ADD_P(M.ng_tab_r + (size_t)bk * ngd + 3, "ng_tab_r");
            ADD_P(M.ng_tab_i + (size_t)bk * ngd + 5, "ng_tab_i");
            ADD_P(M.wngr + 11, "wngr");
            ADD_P(M.wngi + 13, "wngi");
            ADD_P(M.ng_bias, "ng_bias");
            if (cfg.use_ngram_v4) {
                ADD_P(M.ng_wr + 2, "ng_wr");
                ADD_P(M.ng_wi + 5, "ng_wi");
            }
            if (cfg.use_ngram_l1) {
                ADD_P(M.wng1r + 7, "wng1r");
                ADD_P(M.wng1i + 9, "wng1i");
                ADD_P(M.ng1_bias, "ng1_bias");
            }
            if (cfg.use_ng_out) {
                ADD_P(M.wngor + 7, "wngor");
                ADD_P(M.wngoi + 9, "wngoi");
                ADD_P(M.ngo_bias, "ngo_bias");
            }
        }
        if (cfg.use_depth_res && cfg.is_cx) {
            ADD_P(M.depth_ar + 1, "depth_ar1");
            ADD_P(M.depth_ai + 1, "depth_ai1");
            ADD_P(M.depth_ar + cfg.default_K, "depth_arL");
            ADD_P(M.depth_ai + cfg.default_K, "depth_aiL");
        }
        if (cfg.use_unet_skip && cfg.is_cx) {
            ADD_P(M.unet_ar + cfg.default_K / 2, "unet_ar");
            ADD_P(M.unet_ai + cfg.default_K - 1, "unet_ai");
        }
        if (cfg.use_mtp && cfg.is_cx) {
            ADD_P(M.mtp1_r + 11, "mtp1_r");
            ADD_P(M.mtp2_i + 17, "mtp2_i");
        }
        ADD_P(M.norm_f + 2, "norm_f");
        if (cfg.looped) { ADD_P(M.step_h, "step_h"); ADD_P(M.inj_alpha, "inj_alpha"); }
        if (cfg.use_lie_step && cfg.is_cx) {
            ADD_P(M.lie_hm + 1, "lie_hm0");
            ADD_P(M.lie_hf + (size_t)(cfg.default_K - 1) * cfg.n_heads + 1, "lie_hfL");
        }
        LayerOff *o = &M.L[0];
        if (!cfg.use_spin_bilin) {
            ADD_P(o->norm1 + 1, "norm1"); ADD_P(o->norm2 + 2, "norm2");
        }
        if (cfg.use_conv4) {
            ADD_P(o->conv_r + 1, "conv_r"); ADD_P(o->conv_i + 5, "conv_i");
            if (cfg.use_conv4 == 16) ADD_P(o->conv_r + 13, "conv_r13");
            if (cfg.use_bilin_wave && cfg.is_cx) {
                ADD_P(o->bilin_ar + 3, "bilin_ar"); ADD_P(o->bilin_ai + 5, "bilin_ai");
                ADD_P(o->bilin_br + 7, "bilin_br"); ADD_P(o->bilin_bi + 11, "bilin_bi");
            }
        }
        ADD_P(o->wqr + 7, "wqr"); ADD_P(o->wkr + 11, "wkr");
        ADD_P(o->wvr + 13, "wvr"); ADD_P(o->wor + 17, "wor");
        ADD_P(o->w1r + 19, "w1r"); ADD_P(o->w2r + 23, "w2r"); ADD_P(o->w3r + 29, "w3r");
        if (cfg.is_cx) {
            ADD_P(o->wqi + 5, "wqi"); ADD_P(o->woi + 9, "woi");
            if (cfg.use_out_gate) { ADD_P(o->wgr + 13, "wgr"); ADD_P(o->wgi + 17, "wgi"); }
            ADD_P(o->w1i + 7, "w1i");
            if (cfg.use_spin_bilin) {
                ADD_P(o->b1r + 3, "b1r"); ADD_P(o->b1i + 5, "b1i");
                ADD_P(o->b2r + 7, "b2r"); ADD_P(o->b2i + 11, "b2i");
                ADD_P(o->wlin_r + 13, "wlin_r"); ADD_P(o->wlin_i + 17, "wlin_i");
                ADD_P(o->spin_m + 0, "spin_m_eta"); ADD_P(o->spin_m + 1, "spin_m_gam");
                ADD_P(o->spin_f + 0, "spin_f_eta"); ADD_P(o->spin_f + 1, "spin_f_gam");
            } else if (!cfg.use_split_glu) {
                ADD_P(o->gate_b + 3, "gate_b");
            }
        }
        if (cfg.mixer_mode == 0) { ADD_P(o->q_norm + 3, "q_norm"); ADD_P(o->k_norm + 4, "k_norm"); }
        else { ADD_P(o->head_norm + 5, "head_norm"); }
        if ((cfg.mixer_mode == 2 || cfg.mixer_mode == 4) && !cfg.fixed_rg) ADD_P(o->raw_gamma + 4, "raw_gamma");
        if ((cfg.mixer_mode == 3 || cfg.mixer_mode == 4) && !cfg.fixed_rg) ADD_P(o->omega + 4, "omega");
        if (cfg.mixer_mode == 5 || cfg.mixer_mode == 7 || cfg.mixer_mode == 8 || cfg.mixer_mode == 9
            || (cfg.mixer_mode >= 10 && cfg.ortho_rot > 0)) {
            int r_h = (cfg.ortho_rot == 2) ? (cfg.n_heads - 1) : 0;
            int P = (cfg.mixer_mode == 9 || cfg.mixer_mode == 14) ? (DH32 / 2) : (DH / 2);
            ADD_P(o->raw_gamma + (size_t)r_h * P + 2, "sl2c_rg");
            ADD_P(o->omega + ((size_t)r_h * P + 1) * 3 + 2, "sl2c_om");
            ADD_P(o->eta + ((size_t)r_h * P + 2) * 3 + 1, "sl2c_eta");
        }
        if (cfg.mixer_mode == 6 || cfg.mixer_mode == 7) {
            ADD_P(o->ctrl_w + 11, "ctrl_w");
            ADD_P(o->ctrl_b + 1, "ctrl_b0");
            ADD_P(o->ctrl_b + cfg.n_heads + 1, "ctrl_b1");
            ADD_P(o->ctrl_b + 2 * cfg.n_heads + 1, "ctrl_b2");
        } else if (cfg.mixer_mode == 8) {
            ADD_P(o->ctrl_w + 11, "ctrl_w");
            ADD_P(o->ctrl_b + 1, "ctrl_b1");
            ADD_P(o->ctrl_b + 4, "ctrl_b4");
            ADD_P(o->ctrl_b + 6, "ctrl_b6");
        } else if (cfg.mixer_mode >= 10) {
            ADD_P(o->ctrl_w + 11, "ctrl_w");
            if (cfg.phase_gate) ADD_P(o->ctrl_wi + 13, "ctrl_wi");
            ADD_P(o->ctrl_b + 1, "ctrl_b");
            if (cfg.use_house || cfg.use_ortho_decay) ADD_P(o->ctrl_b + cfg.n_heads + 1, "ctrl_b2");
        }
        if (cfg.use_dirac_hc && cfg.is_cx) {
            ADD_P(o->dirac_m + 0, "dm_wLr"); ADD_P(o->dirac_m + 3, "dm_wRi");
            ADD_P(o->dirac_m + 4, "dm_th");  ADD_P(o->dirac_m + 5, "dm_ph"); ADD_P(o->dirac_m + 6, "dm_ps");
            ADD_P(o->dirac_m + 7, "dm_vLr"); ADD_P(o->dirac_m + 10, "dm_vRi");
            ADD_P(o->dirac_f + 4, "df_th");  ADD_P(o->dirac_f + 9, "df_vRr");
        }
        if (cfg.use_ffn_conv && cfg.is_cx) {
            ADD_P(o->fconv_r + 2, "fconv_r"); ADD_P(o->fconv_i + 3, "fconv_i");
            if (cfg.use_ffn_conv == 8) ADD_P(o->fconv_r + 6, "fconv_r6");
        }
        if (cfg.use_kshift && cfg.is_cx) {
            int dkv_p = (cfg.gqa_mode > 0) ? (cfg.dim / 2) : cfg.dim;
            ADD_P(o->kshift_r + 5, "kshift_r");
            ADD_P(o->kshift_i + dkv_p + 7, "kshift_i");
        }
        if (cfg.use_sharp) {
            ADD_P(o->q_sharp + 1, "q_sharp");
            ADD_P(o->k_sharp + 1, "k_sharp");
        }
        if (cfg.use_ema || cfg.use_holo) {
            ADD_P(o->ema_zr + 19, "ema_zr");
            ADD_P(o->ema_zi + 23, "ema_zi");
        }
        if (cfg.use_ema) {
            ADD_P(o->ema_alpha + 3, "ema_alpha");
            ADD_P(o->ema_beta + 1, "ema_beta");
            ADD_P(o->ema_gain + 1, "ema_gain");
        }
        if (cfg.use_geo) {
            ADD_P(o->geo_pole + 7, "geo_pole");
            ADD_P(o->geo_gamma + 1, "geo_gamma");
        }
        if (cfg.use_holo) {
            ADD_P(o->bessel_c + 13, "bessel_c");
            ADD_P(o->bessel_r + 17, "bessel_r");
            if (cfg.use_holo == 2) ADD_P(o->bessel_cgain + 1, "bessel_cgain");
            ADD_P(o->s_pole + 9, "s_pole");
            ADD_P(o->holo_gain + 1, "holo_gain");
        }
        if (cfg.use_v0_skip && cfg.n_layers >= 2) {
            ADD_P(M.L[1].vlam, "vlam");
        }
        if (cfg.use_loc_boltz) {
            ADD_P(o->loc_omega + 7, "loc_omega");
            ADD_P(o->loc_beta + 1, "loc_beta");
            if (cfg.use_dyn_gamma) {
                ADD_P(o->loc_dg_wr + 11, "loc_dg_wr");
                ADD_P(o->loc_dg_wi + 13, "loc_dg_wi");
                ADD_P(o->loc_dg_b + 1, "loc_dg_b");
            } else {
                ADD_P(o->loc_gamma + 1, "loc_gamma");
            }
            ADD_P(o->loc_gain + 1, "loc_gain");
            if (cfg.use_gsink) ADD_P(o->loc_sink + 1, "loc_sink");
            if (cfg.gqa_mode > 0) {
                ADD_P(o->povm_kx + 1, "povm_kx");
                ADD_P(o->povm_ky + 1, "povm_ky");
            }
            if (cfg.use_loc_qk) {
                ADD_P(o->loc_uqr + 35, "loc_uqr");
                ADD_P(o->loc_uqi + 37, "loc_uqi");
                ADD_P(o->loc_ukr + 71, "loc_ukr");
                ADD_P(o->loc_uki + 73, "loc_uki");
            }
        }
        if (cfg.use_ema == 2) ADD_P(o->ema_bw + 1, "ema_bw");
        if (cfg.use_ffn_conv && cfg.use_fconv_kerr) {
            ADD_P(o->fkerr_ar + 5, "fkerr_ar");
            ADD_P(o->fkerr_bi + 7, "fkerr_bi");
        }
        if (cfg.use_ridge) for (int h = 0; h < cfg.n_heads; ++h) {
            ADD_P(M.ridge_log_lam + h, "ridge_log_lam");
            ADD_P(M.ridge_alpha + h, "ridge_alpha");
            if (cfg.use_ridge == 2) {
                ADD_P(M.ridge_A0r + (size_t)h * DH32 * DH32 + (size_t)(h * 17 + 3) % 1024, "ridge_A0r");
                ADD_P(M.ridge_A0i + (size_t)h * DH32 * DH32 + (size_t)(h * 29 + 5) % 1024, "ridge_A0i");
            }
        }
        if (cfg.use_mid_ridge) for (int h = 0; h < cfg.n_heads; ++h) {
            ADD_P(M.mid_ridge_log_lam + h, "mid_ridge_log_lam");
            ADD_P(M.mid_ridge_alpha + h, "mid_ridge_alpha");
            ADD_P(M.mid_ridge_A0r + (size_t)h * DH32 * DH32 + (size_t)(h * 19 + 7) % 1024, "mid_ridge_A0r");
            ADD_P(M.mid_ridge_A0i + (size_t)h * DH32 * DH32 + (size_t)(h * 31 + 11) % 1024, "mid_ridge_A0i");
        }
        if (cfg.huginn_mode && cfg.is_cx) {
            ADD_P(M.huginn_alpha, "huginn_alpha");
            ADD_P(M.q_cyc_r + 35, "q_cyc_r0");
            ADD_P(M.q_cyc_i + DH32 * DH32 + 71, "q_cyc_i1");
            ADD_P(M.L[1].wqr + 13, "core1_wqr");
            ADD_P(M.L[1].w3r + 19, "core1_w3r");
            ADD_P(M.L[1].spin_f + 0, "core1_spinf_eta");
            ADD_P(M.L[3].wlin_r + 23, "core3_wlin_r");
            ADD_P(M.L[3].spin_f + 1, "core3_spinf_gam");
            ADD_P(M.L[4].wqr + 17, "coda4_wqr");
            ADD_P(M.L[4].w3r + 29, "coda4_w3r");
            ADD_P(M.L[4].wlin_i + 31, "coda4_wlin_i");
        }
        #undef ADD_P

        float max_gerr = 0.0f;
        float *hlog_fd = (float *)malloc((size_t)B * T * VOCAB * sizeof(float));
        int nBTD_v = B * T * cfg.dim;
        float *hfr = v_mu > 0.0f ? (float *)malloc((size_t)nBTD_v * sizeof(float)) : NULL;
        float *hfi = v_mu > 0.0f ? (float *)malloc((size_t)nBTD_v * sizeof(float)) : NULL;
        float *hir = v_mu > 0.0f ? (float *)malloc((size_t)nBTD_v * sizeof(float)) : NULL;
        float *hii = v_mu > 0.0f ? (float *)malloc((size_t)nBTD_v * sizeof(float)) : NULL;
        for (int pi = 0; pi < np; pi++) {
            size_t idx = probes[pi];
            float orig = hp[idx];
            float eps = (fabsf(hg[idx]) > 0.05f) ? 4e-4f : 2e-3f;
            float vals[2] = {orig + eps, orig - eps};
            double losses[2] = {0.0, 0.0};
            for (int side = 0; side < 2; side++) {
                CU_CHK(G.cuMemcpyHtoD(ptr_off(M.p, idx), &vals[side], sizeof(float)));
                model_forward(&M, &W, B, T, cfg.default_K, 0, NULL);
                CU_CHK(G.cuMemcpyDtoH(hlog_fd, W.logits, (size_t)B * T * VOCAB * sizeof(float)));
                double acc = 0.0;
                for (int row = 0; row < B * T; row++) {
                    const float *r = &hlog_fd[(size_t)row * VOCAB];
                    double mx = -1e30;
                    for (int v = 0; v < VOCAB; v++) if (r[v] > mx) mx = r[v];
                    double s = 0.0;
                    for (int v = 0; v < VOCAB; v++) s += exp((double)r[v] - mx);
                    acc += -((double)r[hy[row]] - mx - log(s));
                }
                double c_loss = 0.0;
                if (v_mu > 0.0f && cfg.default_K >= 2) {
                    CU_CHK(G.cuMemcpyDtoH(hfr, W.tmpr2, (size_t)nBTD_v * sizeof(float)));
                    CU_CHK(G.cuMemcpyDtoH(hfi, W.tmpi2, (size_t)nBTD_v * sizeof(float)));
                    CU_CHK(G.cuMemcpyDtoH(hir, W.S[cfg.default_K - 1].in_r, (size_t)nBTD_v * sizeof(float)));
                    CU_CHK(G.cuMemcpyDtoH(hii, W.S[cfg.default_K - 1].in_i, (size_t)nBTD_v * sizeof(float)));
                    double sd = 0.0;
                    for (int q = 0; q < nBTD_v; q++) {
                        double dr = (double)hfr[q] - (double)hir[q];
                        double di = (double)hfi[q] - (double)hii[q];
                        sd += dr * dr + di * di;
                    }
                    c_loss = 0.5 * (double)v_mu * sd / (double)(2 * nBTD_v);
                }
                losses[side] = acc / (double)(B * T) + c_loss;
                if (cfg.use_mtp && cfg.is_cx && T > 3) {
                    const double mw[2] = {0.25, 0.15};
                    const size_t mr_o[2] = {M.mtp1_r, M.mtp2_r}, mi_o[2] = {M.mtp1_i, M.mtp2_i};
                    size_t hro = cfg.use_untied_head ? M.lm_r : M.emb_r;
                    size_t hio = cfg.use_untied_head ? M.lm_i : M.emb_i;
                    for (int mi = 0; mi < 2; mi++) {
                        int sh = mi + 1;
                        gpu_cx_linear_fwd(B * T, cfg.dim, cfg.dim, W.fn_r, W.fn_i,
                                          ptr_off(M.p, mr_o[mi]), ptr_off(M.p, mi_o[mi]), W.mtp_hr, W.mtp_hi);
                        gpu_gemm(0, 1, B * T, VOCAB, cfg.dim, 1.0f, W.mtp_hr, ptr_off(M.p, hro), 0.0f, W.logits);
                        gpu_gemm(0, 1, B * T, VOCAB, cfg.dim, 1.0f, W.mtp_hi, ptr_off(M.p, hio), 1.0f, W.logits);
                        if (cfg.use_untied_head) {
                            CUdeviceptr lb = ptr_off(M.p, M.lm_b);
                            int BTv = B * T, voc = VOCAB;
                            void *ab[] = {&W.logits, &lb, &BTv, &voc};
                            launch1d(K.add_row_bias, B * T * VOCAB, 256, ab);
                        }
                        CU_CHK(G.cuMemcpyDtoH(hlog_fd, W.logits, (size_t)B * T * VOCAB * sizeof(float)));
                        double macc = 0.0;
                        int cnt = 0;
                        for (int b = 0; b < B; b++) for (int t = 0; t + sh < T; t++) {
                            const float *r = &hlog_fd[(size_t)(b * T + t) * VOCAB];
                            double mx = -1e30;
                            for (int v = 0; v < VOCAB; v++) if (r[v] > mx) mx = r[v];
                            double s = 0.0;
                            for (int v = 0; v < VOCAB; v++) s += exp((double)r[v] - mx);
                            macc += -((double)r[hy[b * T + t + sh]] - mx - log(s));
                            cnt++;
                        }
                        losses[side] += mw[mi] * (macc / (double)cnt);
                    }
                }
            }
            CU_CHK(G.cuMemcpyHtoD(ptr_off(M.p, idx), &orig, sizeof(float)));

            float fd = (float)((losses[0] - losses[1]) / (2.0 * (double)eps));
            float an = hg[idx];
            float denom = fmaxf(fmaxf(fabsf(fd), fabsf(an)), 1e-2f);
            float rel = fabsf(fd - an) / denom;
            if (!isfinite(rel) || rel > max_gerr) max_gerr = isfinite(rel) ? rel : INFINITY;
            if (rel > (a >= ARM_V6_NOHOLO_5M ? 0.009f : 0.02f)) {
                fprintf(stderr, "  WARN [%s] probe %d (%s, off=%zu): an=%.6f fd=%.6f rel=%.4f\n",
                        ARM_NAMES[a], pi, pnames[pi], idx, an, fd, rel);
            }
        }
        free(hfr); free(hfi); free(hir); free(hii);
        free(hlog_fd); free(hg); free(hp);

        /* 4. Stability at T=1024 */
        CU_CHK(G.cuMemcpyHtoD(W.d_idx, hlong, 1024 * sizeof(int)));
        model_forward(&M, &W, 1, 1024, cfg.default_K, 0, NULL);
        float *l1024 = (float *)malloc(1024 * VOCAB * sizeof(float));
        CU_CHK(G.cuMemcpyDtoH(l1024, W.logits, 1024 * VOCAB * sizeof(float)));
        int fin = 1;
        for (int i = 0; i < 1024 * VOCAB; i++) if (!isfinite(l1024[i])) { fin = 0; break; }
        free(l1024);

        char u1s[16];
        if (u1_err < 0.0f) snprintf(u1s, sizeof(u1s), "n/a");
        else snprintf(u1s, sizeof(u1s), "%.2e", u1_err);

        printf("%-20s %9zu %10.2e %10s %10.2e %10s\n",
               ARM_NAMES[a], M.n_params, causal_err, u1s, max_gerr, fin ? "True" : "FALSE");
        fflush(stdout);

        if (causal_err > 1e-5f || (u1_err > 1e-4f) || max_gerr > 0.05f || !fin ||
            (a >= ARM_V6_NOHOLO_5M && (causal_err != 0.0f || max_gerr >= 0.01f))) {
            fprintf(stderr, "VERIFICATION FAILED for %s!\n", ARM_NAMES[a]);
            exit(1);
        }
        ws_free(&W);
        model_free(&M);
    }
    free(hx); free(hy); free(hlong);
    printf("\n%d selected arms passed causality, applicable symmetry checks, gradcheck and T=1024 stability.\n", n_arms);
}

/* -------------------------------------------------------------------------
   Evaluation helpers: bpb, quartiles, length extrapolation, loop contraction & Lyapunov
   ------------------------------------------------------------------------- */
static void eval_windows(Model *M, Workspace *W, const ByteData *d, int n_batches, int B, int T,
                         int K_steps, uint64_t seed, int tail_start,
                         double *bpb_all, double *bpb_tail, double *bpb_q1, double *bpb_q4) {
    Rng rng = {seed};
    int *hx = (int *)malloc((size_t)B * T * sizeof(int));
    int *hy = (int *)malloc((size_t)B * T * sizeof(int));
    double *pos_sum = (double *)calloc((size_t)T, sizeof(double));
    float *hpos = (float *)malloc((size_t)T * sizeof(float));

    for (int nb = 0; nb < n_batches; nb++) {
        sample_batch(d, B, T, &rng, hx, hy);
        CU_CHK(G.cuMemcpyHtoD(W->d_idx, hx, (size_t)B * T * sizeof(int)));
        CU_CHK(G.cuMemcpyHtoD(W->d_tgt, hy, (size_t)B * T * sizeof(int)));
        model_forward(M, W, B, T, K_steps, 0, NULL);
        gpu_zero(W->d_pos_loss, (size_t)T);
        CUdeviceptr nullp = 0; float z = 0.0f; int BT = B * T;
        void *ax[] = {&W->logits, &W->d_tgt, &nullp, &nullp, &W->d_pos_loss, &z, &BT, &T};
        launch_grid(K.xent256_fwd_bwd, BT, 1, VOCAB, ax);
        CU_CHK(G.cuMemcpyDtoH(hpos, W->d_pos_loss, (size_t)T * sizeof(float)));
        for (int t = 0; t < T; t++) pos_sum[t] += (double)hpos[t];
    }
    double denom = (double)n_batches * (double)B * LN2;
    double s_all = 0, s_tail = 0, s_q1 = 0, s_q4 = 0;
    int q = T / 4;
    for (int t = 0; t < T; t++) {
        double v = pos_sum[t] / denom;
        s_all += v;
        if (t >= tail_start) s_tail += v;
        if (t < q) s_q1 += v;
        if (t >= 3 * q) s_q4 += v;
    }
    if (bpb_all)  *bpb_all  = s_all / (double)T;
    if (bpb_tail) *bpb_tail = s_tail / (double)(T - tail_start);
    if (bpb_q1)   *bpb_q1   = s_q1 / (double)q;
    if (bpb_q4)   *bpb_q4   = s_q4 / (double)(T - 3 * q);

    free(hx); free(hy); free(pos_sum); free(hpos);
}

static void generate_from_prompt(Model *M, Workspace *W, int K_steps, const char *prompt,
                                 int max_new, float temp, uint64_t seed, char *out, int max_out) {
    int plen = (int)strlen(prompt);
    int buf[1024];
    if (plen > 900) plen = 900;
    for (int i = 0; i < plen; i++) buf[i] = (unsigned char)prompt[i];
    int len = plen;
    Rng rng = {seed};
    float hlog[VOCAB];

    for (int step = 0; step < max_new && len < 1023; step++) {
        CU_CHK(G.cuMemcpyHtoD(W->d_idx, buf, (size_t)len * sizeof(int)));
        model_forward(M, W, 1, len, K_steps, 0, NULL);
        CU_CHK(G.cuMemcpyDtoH(hlog, W->logits + (size_t)(len - 1) * VOCAB * sizeof(float), VOCAB * sizeof(float)));
        int pick = 0;
        if (temp <= 1e-5f) {
            float bv = -1e30f;
            for (int v = 0; v < VOCAB; v++) if (hlog[v] > bv) { bv = hlog[v]; pick = v; }
        } else {
            float mx = -1e30f;
            for (int v = 0; v < VOCAB; v++) if (hlog[v] > mx) mx = hlog[v];
            float sum = 0.0f;
            for (int v = 0; v < VOCAB; v++) { hlog[v] = expf((hlog[v] - mx) / temp); sum += hlog[v]; }
            float u = rng_f32(&rng) * sum, acc = 0.0f;
            for (int v = 0; v < VOCAB; v++) { acc += hlog[v]; if (acc >= u) { pick = v; break; } }
        }
        buf[len++] = pick;
        if (pick == 0) break; /* EOT */
    }
    int pos = 0;
    for (int i = plen; i < len && pos + 2 < max_out; i++) {
        int ch = buf[i];
        if (ch == 0) ch = '|';
        else if (ch < 32 || ch > 126 || ch == '"' || ch == '\\') ch = ' ';
        out[pos++] = (char)ch;
    }
    out[pos] = '\0';
}

static void generate_raw(Model *M, Workspace *W, int K_steps, const char *prompt,
                         int max_new, float temp, float top_p, int stop_brace, uint64_t seed, char *out, int max_out) {
    int plen = (int)strlen(prompt);
    int cap = W->max_T;
    if (cap < 16) cap = 16;
    if (plen >= cap - 1) plen = cap - 2;
    int *buf = (int *)malloc((size_t)cap * sizeof(int));
    for (int i = 0; i < plen; i++) buf[i] = (unsigned char)prompt[i];
    int len = plen;
    Rng rng = {seed};
    float hlog[VOCAB];
    int depth = 1, in_str = 0, esc = 0;

    for (int step = 0; step < max_new && len < cap - 1; step++) {
        CU_CHK(G.cuMemcpyHtoD(W->d_idx, buf, (size_t)len * sizeof(int)));
        model_forward(M, W, 1, len, K_steps, 0, NULL);
        CU_CHK(G.cuMemcpyDtoH(hlog, W->logits + (size_t)(len - 1) * VOCAB * sizeof(float), VOCAB * sizeof(float)));
        int pick = 0;
        if (temp <= 1e-5f) {
            float bv = -1e30f;
            for (int v = 0; v < VOCAB; v++) if (hlog[v] > bv) { bv = hlog[v]; pick = v; }
        } else {
            float mx = -1e30f;
            for (int v = 0; v < VOCAB; v++) if (hlog[v] > mx) mx = hlog[v];
            float sum = 0.0f;
            for (int v = 0; v < VOCAB; v++) { hlog[v] = expf((hlog[v] - mx) / temp); sum += hlog[v]; }
            if (top_p > 0.0f && top_p < 0.999f) {
                int ord[VOCAB];
                for (int v = 0; v < VOCAB; v++) { hlog[v] /= sum; ord[v] = v; }
                for (int i = 0; i < VOCAB; i++) {
                    int best = i;
                    for (int j = i + 1; j < VOCAB; j++) if (hlog[ord[j]] > hlog[ord[best]]) best = j;
                    int tmp = ord[i]; ord[i] = ord[best]; ord[best] = tmp;
                }
                float cum = 0.0f;
                int cut = 1;
                for (int i = 0; i < VOCAB; i++) {
                    cum += hlog[ord[i]];
                    cut = i + 1;
                    if (cum >= top_p) break;
                }
                float u = rng_f32(&rng) * cum, acc = 0.0f;
                pick = ord[0];
                for (int i = 0; i < cut; i++) { acc += hlog[ord[i]]; if (acc >= u) { pick = ord[i]; break; } }
            } else {
                float u = rng_f32(&rng) * sum, acc = 0.0f;
                for (int v = 0; v < VOCAB; v++) { acc += hlog[v]; if (acc >= u) { pick = v; break; } }
            }
        }
        if (pick == 0) break; /* EOT */
        buf[len++] = pick;
        if (stop_brace) {
            if (in_str) {
                if (esc) esc = 0;
                else if (pick == '\\') esc = 1;
                else if (pick == '"') in_str = 0;
            } else {
                if (pick == '"') in_str = 1;
                else if (pick == '{') depth++;
                else if (pick == '}') { depth--; if (depth == 0) break; }
            }
        }
    }
    int pos = 0;
    for (int i = plen; i < len && pos + 1 < max_out; i++) out[pos++] = (char)(unsigned char)buf[i];
    out[pos] = '\0';
    free(buf);
}

static void generate_sample(Model *M, Workspace *W, int K_steps, const char *dataset, char *out, int max_out) {
    const char *prompt = (strncmp(dataset, "blood", 5) == 0) ? "pub fn " : "Once upon a time, ";
    char gen[128];
    generate_from_prompt(M, W, K_steps, prompt, 110, 0.7f, 777ULL, gen, sizeof(gen));
    snprintf(out, (size_t)max_out, "%s%s", prompt, gen);
}

/* Exact log2 P(suffix | prefix) in double precision via single forward pass */
static double score_suffix_bits(Model *M, Workspace *W, int K_steps,
                                const char *prefix, const char *suffix) {
    int plen = (int)strlen(prefix), slen = (int)strlen(suffix);
    int total = plen + slen;
    int buf[1024];
    for (int i = 0; i < plen; i++) buf[i] = (unsigned char)prefix[i];
    for (int i = 0; i < slen; i++) buf[plen + i] = (unsigned char)suffix[i];
    CU_CHK(G.cuMemcpyHtoD(W->d_idx, buf, (size_t)total * sizeof(int)));
    model_forward(M, W, 1, total, K_steps, 0, NULL);
    float *hlog = (float *)malloc((size_t)slen * VOCAB * sizeof(float));
    CU_CHK(G.cuMemcpyDtoH(hlog, W->logits + (size_t)(plen - 1) * VOCAB * sizeof(float),
                          (size_t)slen * VOCAB * sizeof(float)));
    double bits = 0.0;
    for (int j = 0; j < slen; j++) {
        const float *r = &hlog[(size_t)j * VOCAB];
        double mx = -1e30;
        for (int v = 0; v < VOCAB; v++) if (r[v] > mx) mx = r[v];
        double s = 0.0;
        for (int v = 0; v < VOCAB; v++) s += exp((double)r[v] - mx);
        int tgt = (unsigned char)suffix[j];
        bits += ((double)r[tgt] - mx - log(s)) / LN2;
    }
    free(hlog);
    return bits;
}

/* Balanced swapped-pair Entity-Recall Coherence Probe:
   8 equal-length pairs x 2 swap directions = 16 short (~125B, inside T=256)
   and 16 long (~330B, past T=256!) trials. Zero unigram or length bias! */
static void eval_entity_probe(Model *M, Workspace *W, int K_steps,
                              double *short_acc, double *short_pacc, double *short_bits,
                              double *long_acc, double *long_pacc, double *long_bits) {
    typedef struct {
        const char *a, *b;
        const char *intro_fmt;  /* 1 %s for entity */
        const char *short_mid;
        const char *long_mid;
        const char *query;
    } EntPair;
    static const EntPair PAIRS[8] = {
        {"Lily", "Emma",
         "Once upon a time, a little girl named %s went outside to play. ",
         "The sun was bright and warm in the morning sky. She smiled and looked around the yard. Soon, ",
         "The sun was bright and warm in the morning sky. Birds sang happily from the tall green trees near the wooden fence. A gentle breeze blew across the soft grass while fluffy white clouds drifted slowly overhead. She walked along the quiet stone path and watched a tiny yellow butterfly rest on a flower. Soon, ",
         ""},
        {"Tom", "Ben",
         "One sunny day, a little boy named %s walked down the road. ",
         "The air was cool and fresh after the morning rain. He kicked a small pebble and laughed softly. Then, ",
         "The air was cool and fresh after the morning rain. Puddles shone like silver mirrors beside the tall grass and green bushes. A friendly neighbor waved from across the quiet street as a small bird hopped along the garden wall. He stopped to watch a red leaf float gently down the stream. Then, ",
         ""},
        {"Sam", "Max",
         "There was once a kind boy named %s who lived in a small house. ",
         "Every morning the kitchen smelled like warm bread and sweet apples. He put on his brown shoes and opened the door. Later, ",
         "Every morning the kitchen smelled like warm bread and sweet apples. Sunlight poured through the clean glass window onto the wooden table and the soft blue rug. Outside, the quiet garden was full of tall yellow flowers swaying gently in the warm wind. He put on his brown shoes and stepped onto the porch. Later, ",
         ""},
        {"Mia", "Zoe",
         "A happy girl named %s loved to draw pictures in her room. ",
         "Her desk was near a bright window with yellow curtains. She picked up a green crayon and smiled. After a while, ",
         "Her desk was near a bright window with yellow curtains that moved softly in the warm afternoon breeze. On the shelf sat many colorful books and a tiny wooden clock ticking quietly in the corner. Outside, green leaves danced in the golden sunlight while a little bird sang on the branch. After a while, ",
         ""},
        {"red ball", "big kite",
         "Lucy found a shiny %s sitting on the green grass. ",
         "The afternoon was calm and sunny in the quiet yard. She clapped her hands with joy and ran forward. She wanted to play with the ",
         "The afternoon was calm and sunny in the quiet yard. Soft white clouds floated slowly across the wide sky while small birds chirped from the tall oak tree by the fence. A gentle wind rustled the bright leaves and cooled her rosy cheeks as she walked down the little garden path. She wanted to play with the ",
         ""},
        {"blue hat", "pink cup",
         "Mom gave Anna a pretty %s for her birthday morning. ",
         "They sat together near the sunny window and talked happily. Anna smiled wide and thanked her mother. She carefully held the ",
         "They sat together near the sunny window and talked happily while the morning light filled the cozy kitchen. Outside, soft green grass sparkled with dew and two little sparrows hopped near the wooden porch steps. A warm breeze drifted through the open screen door carrying the sweet smell of roses. She carefully held the ",
         ""},
        {"dog", "cat",
         "Jack had a very friendly %s who loved to chase leaves. ",
         "The yard was full of crisp autumn colors and bright sunlight. They ran around the old tree laughing together. Jack patted his ",
         "The yard was full of crisp autumn colors and bright sunlight under a clear afternoon sky. Gentle winds sent golden leaves spinning softly across the wooden porch and down the quiet gravel path. Far away, a church bell rang softly as white clouds drifted slowly past the tall green hills. Jack patted his ",
         ""},
        {"park", "pond",
         "Dad took Tim to the %s on a warm Saturday morning. ",
         "They packed sweet apples and cold water in a small bag. Tim hopped out of the car feeling excited. They spent all morning at the ",
         "They packed sweet apples and cold water in a small bag before walking down the quiet tree-lined path together. The morning breeze felt cool and fresh while cheerful birds sang high in the leafy branches overhead. Sunlight sparkled brightly across the grass as friendly people walked slowly by. They spent all morning at the ",
         ""}
    };

    int s_hits = 0, l_hits = 0, s_phits = 0, l_phits = 0, tot = 0;
    double s_margin = 0.0, l_margin = 0.0;
    char prefix[1024];

    for (int i = 0; i < 8; i++) {
        double ps = 0.0, pl = 0.0;
        for (int dir = 0; dir < 2; dir++) {
            const char *ent_true = (dir == 0) ? PAIRS[i].a : PAIRS[i].b;
            const char *ent_dist = (dir == 0) ? PAIRS[i].b : PAIRS[i].a;
            int slen = (int)strlen(ent_true);

            /* Short (<256B) */
            snprintf(prefix, sizeof(prefix), PAIRS[i].intro_fmt, ent_true);
            strncat(prefix, PAIRS[i].short_mid, sizeof(prefix) - strlen(prefix) - 1);
            double lt_s = score_suffix_bits(M, W, K_steps, prefix, ent_true);
            double ld_s = score_suffix_bits(M, W, K_steps, prefix, ent_dist);
            if (lt_s > ld_s) s_hits++;
            ps += (lt_s - ld_s) / (double)slen;
            s_margin += (lt_s - ld_s) / (double)slen;

            /* Long (>256B) */
            snprintf(prefix, sizeof(prefix), PAIRS[i].intro_fmt, ent_true);
            strncat(prefix, PAIRS[i].long_mid, sizeof(prefix) - strlen(prefix) - 1);
            double lt_l = score_suffix_bits(M, W, K_steps, prefix, ent_true);
            double ld_l = score_suffix_bits(M, W, K_steps, prefix, ent_dist);
            if (lt_l > ld_l) l_hits++;
            pl += (lt_l - ld_l) / (double)slen;
            l_margin += (lt_l - ld_l) / (double)slen;

            tot++;
        }
        if (ps > 0.0) s_phits++;
        if (pl > 0.0) l_phits++;
    }
    if (short_acc)  *short_acc  = 100.0 * (double)s_hits / (double)tot;
    if (short_pacc) *short_pacc = 100.0 * (double)s_phits / 8.0;
    if (short_bits) *short_bits = s_margin / (double)tot;
    if (long_acc)   *long_acc   = 100.0 * (double)l_hits / (double)tot;
    if (long_pacc)  *long_pacc  = 100.0 * (double)l_phits / 8.0;
    if (long_bits)  *long_bits  = l_margin / (double)tot;
}

static void eval_coherence_prompts(Model *M, Workspace *W, int K_steps, const char *arm_name,
                                   int seed, size_t n_params, int steps, const char *dataset, const char *samples_path) {
    static const char *LABELS_TS[4] = {"P1_Story", "P2_Cause", "P3_Dialog", "P4_Long389B"};
    static const char *PROMPTS_TS[4] = {
        "Once upon a time, a little girl named Lily found a shiny red ball in the garden. ",
        "Tom was very hungry because he forgot his lunch at home. When he got to the kitchen, ",
        "\"Can I play with your dog?\" asked Sam. \"Yes,\" said Anna, \"",
        "One sunny morning, a boy named Ben took his bright blue kite to the green hill. The sky was clear and the grass was soft under his shoes. Birds sang in the tall oak trees while fluffy white clouds drifted slowly across the sky. He walked past a little wooden fence and waved at a brown cow near the stream. Soon the breeze grew stronger and rustled the leaves. Holding the string tightly, "
    };
    static const char *LABELS_BL[4] = {"B1_Fn", "B2_Struct", "B3_Match", "B4_Test"};
    static const char *PROMPTS_BL[4] = {
        "// file: std/math/sum.blood\npub fn sum_u64(xs: [u64]) -> u64 {\n",
        "// file: pkg/data/stack.blood\npub struct Stack<T> {\n",
        "// file: std/text/parse.blood\npub fn parse_opt(s: str) -> Option<u64> {\n    if s.is_empty() {\n",
        "// file: pkg/algo/search_tests.blood\ntest \"binary search finds element\" {\n"
    };
    int is_bl = (strncmp(dataset, "blood", 5) == 0);
    const char **LABELS  = is_bl ? LABELS_BL  : LABELS_TS;
    const char **PROMPTS = is_bl ? PROMPTS_TS : PROMPTS_TS;
    if (is_bl) PROMPTS = PROMPTS_BL;
    FILE *sf = fopen(samples_path, "a");
    if (sf) {
        fprintf(sf, "\n========================================================================\n");
        fprintf(sf, "ARM=%s  seed=%d  params=%zu  steps=%d  K=%d  ds=%s\n", arm_name, seed, n_params, steps, K_steps, dataset);
        fprintf(sf, "========================================================================\n");
    }
    char g_greedy[512], g_temp[512];
    for (int i = 0; i < 4; i++) {
        if (is_bl) {
            generate_raw(M, W, K_steps, PROMPTS[i], 220, 0.0f,  1.0f,  0, 1000ULL + (uint64_t)i, g_greedy, sizeof(g_greedy));
            generate_raw(M, W, K_steps, PROMPTS[i], 220, 0.35f, 0.92f, 0, 2000ULL + (uint64_t)i, g_temp,   sizeof(g_temp));
        } else {
            generate_from_prompt(M, W, K_steps, PROMPTS[i], 110, 0.0f,  1000ULL + (uint64_t)i, g_greedy, sizeof(g_greedy));
            generate_from_prompt(M, W, K_steps, PROMPTS[i], 110, 0.55f, 2000ULL + (uint64_t)i, g_temp,   sizeof(g_temp));
        }
        if (sf) {
            fprintf(sf, "[%s] PROMPT: %s\n", LABELS[i], PROMPTS[i]);
            fprintf(sf, "  greedy:\n%s\n", g_greedy);
            fprintf(sf, "  sample:\n%s\n", g_temp);
        }
        if (!is_bl && (i == 0 || i == 3)) {
            printf("    %s (t=0.55): %s\n", LABELS[i], g_temp);
        } else if (is_bl && i == 0) {
            printf("    %s (greedy): %.160s\n", LABELS[i], g_greedy);
        }
    }
    if (sf) fclose(sf);
}

static void eval_lyapunov(Model *M, Workspace *W, const ByteData *va, int T,
                          float *lyap_out, float *kick_rec_out) {
    int B = 8, K_eval = 12, D = M->cfg.dim, nBTD = B * T * D;
    int *hx = (int *)malloc((size_t)B * T * sizeof(int));
    int *hy = (int *)malloc((size_t)B * T * sizeof(int));
    Rng erng = {909};
    sample_batch(va, B, T, &erng, hx, hy);
    CU_CHK(G.cuMemcpyHtoD(W->d_idx, hx, (size_t)B * T * sizeof(int)));
    free(hx); free(hy);

    /* Clean run -> psi^(12) stored in W->tmpr2, W->tmpi2 */
    model_forward_kick(M, W, B, T, K_eval, 0, NULL, 0.0f);
    float *cr = (float *)malloc((size_t)nBTD * sizeof(float));
    float *ci = (float *)malloc((size_t)nBTD * sizeof(float));
    CU_CHK(G.cuMemcpyDtoH(cr, W->tmpr2, (size_t)nBTD * sizeof(float)));
    CU_CHK(G.cuMemcpyDtoH(ci, W->tmpi2, (size_t)nBTD * sizeof(float)));

    /* Kicked run: perturb psi^(0) by RMS=0.20 while keeping boundary input z0 fixed */
    float kick = 0.20f;
    model_forward_kick(M, W, B, T, K_eval, 0, NULL, kick);
    float *kr = (float *)malloc((size_t)nBTD * sizeof(float));
    float *ki = (float *)malloc((size_t)nBTD * sizeof(float));
    CU_CHK(G.cuMemcpyDtoH(kr, W->tmpr2, (size_t)nBTD * sizeof(float)));
    CU_CHK(G.cuMemcpyDtoH(ki, W->tmpi2, (size_t)nBTD * sizeof(float)));

    double d2 = 0.0;
    for (int i = 0; i < nBTD; i++) {
        double dr = (double)kr[i] - (double)cr[i];
        double di = (double)ki[i] - (double)ci[i];
        d2 += dr * dr + di * di;
    }
    double rms_end = sqrt(d2 / (double)(2 * nBTD));
    double ratio = rms_end / (double)kick;
    *lyap_out = (float)(log(ratio > 1e-12 ? ratio : 1e-12) / (double)K_eval);
    *kick_rec_out = (float)(100.0 * (1.0 - ratio));
    free(cr); free(ci); free(kr); free(ki);
}

static void run_bench_arm(ArmKind kind, int steps, int B, int T, int grad_accum, float lr, int seed, int K_train,
                          int var_K, int big, float contract_mu, int use_muon, float muon_lr, int sched_wsd,
                          const char *dataset, const char *data_dir, const char *out_path,
                          const char *samples_path, const char *load_path, const char *save_path) {
    char p_tr[512], p_va[512], p_ood[512];
    if (strcmp(dataset, "tinystories") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/ts_train.bin", data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/ts_val.bin",   data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/sh_val.bin",   data_dir);
    } else if (strcmp(dataset, "tinystories500m") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/ts_train_500m.bin", data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/ts_val.bin",   data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/sh_val.bin",   data_dir);
    } else if (strcmp(dataset, "fineweb") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/fw_train.bin", data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/fw_val.bin",   data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/ts_val.bin",   data_dir);
    } else if (strcmp(dataset, "blood") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/blood_train.bin", data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/blood_val.bin",   data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/fw_val.bin",      data_dir);
    } else if (strcmp(dataset, "blood_v2") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/blood_train_v2.bin", data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/blood_val.bin",      data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/fw_val.bin",         data_dir);
    } else if (strcmp(dataset, "blood_v3") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/blood_train_v3.bin", data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/blood_val.bin",      data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/fw_val.bin",         data_dir);
    } else if (strcmp(dataset, "blood_v5") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/blood_train_v5.bin", data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/blood_val.bin",      data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/fw_val.bin",         data_dir);
    } else if (strcmp(dataset, "blood_v6") == 0) {
        if (g_train_bin_override && g_train_bin_override[0])
            snprintf(p_tr, sizeof(p_tr), "%s", g_train_bin_override);
        else
            snprintf(p_tr, sizeof(p_tr), "%s/blood_train_v6.bin", data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/blood_val.bin",      data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/fw_val.bin",         data_dir);
        if (access(p_ood, R_OK) != 0)
            snprintf(p_ood, sizeof(p_ood), "%s/blood_val.bin",  data_dir);
    } else if (strcmp(dataset, "blood_v4") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/blood_train_v4.bin", data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/blood_val.bin",      data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/fw_val.bin",         data_dir);
    } else if (strcmp(dataset, "blood_curr") == 0 || strcmp(dataset, "blood_s0") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/blood_curr_s0.bin",  data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/blood_val.bin",      data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/fw_val.bin",         data_dir);
    } else if (strcmp(dataset, "blood_s1") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/blood_curr_s1.bin",  data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/blood_val.bin",      data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/fw_val.bin",         data_dir);
    } else if (strcmp(dataset, "blood_s2") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/blood_curr_s2.bin",  data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/blood_val.bin",      data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/fw_val.bin",         data_dir);
    } else if (strcmp(dataset, "blood_s3") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/blood_curr_s3.bin",  data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/blood_val.bin",      data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/fw_val.bin",         data_dir);
    } else if (strcmp(dataset, "blood_sft") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/blood_sft_v1.bin",   data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/blood_val.bin",      data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/fw_val.bin",         data_dir);
    } else if (strcmp(dataset, "blood_sft_clean") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/blood_sft_clean.bin", data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/blood_val.bin",      data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/fw_val.bin",         data_dir);
    } else if (strcmp(dataset, "blood_prim_sft") == 0 || strcmp(dataset, "blood_prim_mix") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/blood_prim_sft_tr.bin", data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/blood_val.bin",         data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/fw_val.bin",            data_dir);
    } else if (strcmp(dataset, "blood_coder_v2") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/blood_prim_bal_tr.bin", data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/blood_val.bin",         data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/fw_val.bin",            data_dir);
    } else if (strcmp(dataset, "blood_coder_v3") == 0) {
        if (g_train_bin_override && g_train_bin_override[0])
            snprintf(p_tr, sizeof(p_tr), "%s", g_train_bin_override);
        else
            snprintf(p_tr, sizeof(p_tr), "%s/blood_coder_v3_tr.bin", data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/blood_val.bin",         data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/fw_val.bin",            data_dir);
    } else {
        snprintf(p_tr,  sizeof(p_tr),  "%s/sh_train.bin", data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/sh_val.bin",   data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/ts_val.bin",   data_dir);
    }
    int use_curr4 = (strcmp(dataset, "blood_curr") == 0);
    int use_prim_sft = (strcmp(dataset, "blood_prim_sft") == 0 || strcmp(dataset, "blood_prim_mix") == 0 || strcmp(dataset, "blood_coder_v2") == 0 || strcmp(dataset, "blood_coder_v3") == 0);
    int use_prim_mix = (strcmp(dataset, "blood_prim_mix") == 0 || strcmp(dataset, "blood_coder_v2") == 0 || strcmp(dataset, "blood_coder_v3") == 0);
    ByteData tr_stages[4];
    ByteData tr = data_open(p_tr), va = data_open(p_va), ood = data_open(p_ood);
    ByteData prim_va_bd = {0}, replay_v5_bd = {0}, mix_bd = {0};
    PrimIndex prim_tr_idx = {0}, prim_va_idx = {0}, neg_tr_idx = {0};
    ByteData neg_tr_bd = {0};
    if (g_mix_bin_override && g_mix_bin_override[0] && g_mix_ratio > 0.0f) {
        mix_bd = data_open(g_mix_bin_override);
        printf("[midtrain] mixing %s (%.2f MB) at ratio=%.2f\n", g_mix_bin_override, (double)mix_bd.len / 1e6, g_mix_ratio);
    }
    if (use_prim_sft) {
        char p_pva[512];
        snprintf(p_pva, sizeof(p_pva), "%s/blood_prim_sft_val.bin", data_dir);
        prim_va_bd = data_open(p_pva);
        prim_tr_idx = prim_index_build(&tr);
        prim_va_idx = prim_index_build(&prim_va_bd);
        if (g_neg_bin_override && g_neg_bin_override[0]) {
            neg_tr_bd = data_open(g_neg_bin_override);
            neg_tr_idx = prim_index_build(&neg_tr_bd);
            printf("[rlvr] loaded neg_tr=%zu eps (alpha=%.3f)\n", neg_tr_idx.n_eps, g_neg_alpha);
        }
        if (use_prim_mix) {
            char p_rep[512];
            if (g_replay_bin_override && g_replay_bin_override[0]) {
                snprintf(p_rep, sizeof(p_rep), "%s", g_replay_bin_override);
            } else {
                snprintf(p_rep, sizeof(p_rep), "%s/blood_train_v6.bin", data_dir);
                if (access(p_rep, R_OK) != 0)
                    snprintf(p_rep, sizeof(p_rep), "%s/blood_train_v5.bin", data_dir);
            }
            replay_v5_bd = data_open(p_rep);
        }
    }
    if (use_curr4) {
        char p_s1[512], p_s2[512], p_s3[512];
        snprintf(p_s1, sizeof(p_s1), "%s/blood_curr_s1.bin", data_dir);
        snprintf(p_s2, sizeof(p_s2), "%s/blood_curr_s2.bin", data_dir);
        snprintf(p_s3, sizeof(p_s3), "%s/blood_curr_s3.bin", data_dir);
        tr_stages[0] = tr;
        tr_stages[1] = data_open(p_s1);
        tr_stages[2] = data_open(p_s2);
        tr_stages[3] = data_open(p_s3);
    }

    ModelCfg cfg = make_cfg(kind, K_train, big);
    if (g_loc_w_override > 0) cfg.loc_w = g_loc_w_override;
    Model M; model_init(&M, cfg, (uint64_t)seed * 1009ULL + 17ULL);
    if (load_path && load_path[0]) model_load(&M, load_path);
    if (g_opt_load_path && g_opt_load_path[0]) opt_load(&M, g_opt_load_path);
    int max_K = cfg.looped ? 12 : (cfg.n_loops >= 2 ? ((cfg.n_layers * (cfg.n_loops + 1) <= MAX_LOOP_K) ? cfg.n_layers * (cfg.n_loops + 1) : cfg.default_K) : cfg.default_K);
    Workspace W; ws_init(&W, cfg, B, T, cfg.default_K);

    int *hx = (int *)malloc((size_t)B * T * sizeof(int));
    int *hy = (int *)malloc((size_t)B * T * sizeof(int));
    Rng rng = {(uint64_t)seed * 10007ULL + 13ULL};
    Rng huginn_rng = {(uint64_t)seed * 6364136223846793005ULL + 1442695040888963407ULL};

    printf("arm=%s seed=%d data=%s B=%d T=%d loc_w=%d accumulation=%d steps=%d lr=%g muon=%g wsd=%d grad_ckpt=%d GEMM=%s loss_scale=%g\n",
           ARM_NAMES[kind], seed, dataset, B, T, cfg.loc_w, grad_accum, steps, lr,
           use_muon ? (muon_lr > 0 ? muon_lr : 5.0f * lr) : 0.0f, sched_wsd, W.grad_ckpt,
           g_fp16 == MIXED_HALF ? "fp16" : (g_fp16 ? "bf16" : "fp32/tf32"), loss_scale());
    float eff_wd = (g_wd_override >= 0.0f) ? g_wd_override : 0.05f;
    if (cfg.huginn_mode) {
        printf("  [slt-p1c] Huginn 1-3xR-1 looped trunk: R_eval=%d (%d eff layers), r_pre~Unif{0..%d}, r_bptt=%d\n",
               cfg.default_K, 2 + 3 * cfg.default_K, g_huginn_r_pre_max, g_huginn_r_bptt);
    }
    if (use_muon) {
        if (g_muon_c_rms > 0.0f) {
            printf("  [slt-p0] Moonlight RMS-matched Muon: c_rms=%.4g wd=%.4g w3_floor=%.4g wq_stiefel=%.4g\n",
                   g_muon_c_rms, eff_wd, g_w3_floor, g_wq_stiefel);
        } else {
            printf("  [slt-p0] Legacy 10x Muon mode (--legacy-muon): muon_lr=%.4g wd_2d=0.01\n",
                   muon_lr > 0.0f ? muon_lr : 5.0f * lr);
        }
    }
    fflush(stdout);
    int warmup = (g_step_offset > 0) ? 0 : ((steps / 15 > 20) ? (steps / 15) : 20);
    double t0 = now_sec();
    float last_bpb = 0.0f;

    int cur_stage = 0;
    g_fp16_scale = 128.0f;
    int clean_fp16_steps = 0;
    int is_cont = (load_path && load_path[0] && !use_prim_sft);
    if (use_prim_sft) {
        double p0 = eval_prim_val(&M, &W, &prim_va_idx, B, T, cfg.default_K);
        double v0 = 0.0, q40 = 0.0;
        int mid_nb = (32 / B > 1) ? (32 / B) : 1;
        eval_windows(&M, &W, &va, mid_nb, B, T, cfg.default_K, 101, 0, &v0, NULL, NULL, &q40);
        printf("[%-18s s=%d] step     0/%d  prim_tr=%zu prim_va=%zu  val=%.4f (q4=%.3f)  prim_val=%.4f\n",
               ARM_NAMES[kind], seed, steps, prim_tr_idx.n_eps, prim_va_idx.n_eps, v0, q40, p0);
        fflush(stdout);
    } else if (is_cont) {
        double v0 = 0.0, q40 = 0.0;
        int mid_nb = (T >= 2048) ? ((16 / B > 1) ? (16 / B) : 1) : ((32 / B > 1) ? (32 / B) : 1);
        eval_windows(&M, &W, &va, mid_nb, B, T, cfg.default_K, 101, 0, &v0, NULL, NULL, &q40);
        printf("[%-18s s=%d] step     0/%d  val=%.4f (q4=%.3f)  [init=%s]\n",
               ARM_NAMES[kind], seed, steps, v0, q40, load_path);
        fflush(stdout);
    }
    for (int step = 1; step <= steps; step++) {
        float cur_lr;
        if (sched_wsd && g_wsd_mode == 2) {
            /* Stage 2 WSD decay-only: 1 - sqrt(prog) from peak lr down to 0.05 * lr */
            float prog = (float)(step - 1) / (float)(steps > 1 ? steps - 1 : 1);
            cur_lr = lr * (0.05f + 0.95f * (1.0f - sqrtf(fminf(fmaxf(prog, 0.0f), 1.0f))));
        } else if (step <= warmup) {
            cur_lr = lr * ((float)step / (float)warmup);
        } else if (sched_wsd && g_wsd_mode == 1) {
            /* Stage 1 WSD flat plateau after warmup */
            cur_lr = lr;
        } else if (sched_wsd) {
            float decay_frac = use_curr4 ? 0.86f : 0.80f;
            int decay_start = (int)(decay_frac * (float)steps);
            if (decay_start <= warmup) decay_start = warmup + 1;
            if (step <= decay_start) {
                cur_lr = lr;
            } else {
                float prog = (float)(step - decay_start) / (float)(steps - decay_start > 1 ? steps - decay_start : 1);
                /* 1 - sqrt(prog) cooldown down to 0.05 * lr (WSD) */
                cur_lr = lr * (0.05f + 0.95f * (1.0f - sqrtf(fminf(fmaxf(prog, 0.0f), 1.0f))));
            }
        } else {
            float prog = (float)(step - warmup) / (float)(steps - warmup > 1 ? steps - warmup : 1);
            cur_lr = lr * (0.1f + 0.45f * (1.0f + cosf(3.14159265358979323846f * prog)));
        }
        ByteData *cur_tr = &tr;
        if (use_curr4) {
            float frac = (float)(step - 1) / (float)(steps > 1 ? steps : 1);
            int next_stage = (frac < 0.18f) ? 0 : (frac < 0.72f ? 1 : (frac < 0.86f ? 2 : 3));
            if (next_stage != cur_stage) {
                cur_stage = next_stage;
                printf("    [curriculum] step %d/%d -> Stage %d\n", step, steps, cur_stage);
                fflush(stdout);
            }
            cur_tr = &tr_stages[cur_stage];
        }
        int K_cur = cfg.default_K;
        if (cfg.looped && var_K && cfg.default_K >= 2) {
            /* Variable loop schedule (clue B3): sample K uniformly in [2, K_train] */
            K_cur = 2 + (int)(rng_u64(&rng) % (uint64_t)(cfg.default_K - 1));
        }
        float ce_sum = 0.0f;
        int bad_step = 0;
        for (int ga = 0; ga < grad_accum; ga++) {
            int valid_tok = B * T;
            g_grad_sign_scale = 1.0f;
            if (use_prim_sft) {
                if (neg_tr_idx.n_eps > 0 && ga == grad_accum - 1 && (step % 2 == 1)) {
                    g_grad_sign_scale = -g_neg_alpha;
                    valid_tok = sample_prim_masked_batch(&neg_tr_idx, B, T, &rng, hx, hy);
                } else if (use_prim_mix && (step % 2 == 0) && ga == grad_accum - 1) {
                    g_grad_sign_scale = (neg_tr_idx.n_eps > 0) ? 0.65f : 1.0f;
                    sample_batch(&replay_v5_bd, B, T, &rng, hx, hy);
                    valid_tok = B * T;
                } else {
                    valid_tok = sample_prim_masked_batch(&prim_tr_idx, B, T, &rng, hx, hy);
                }
            } else if (mix_bd.len > (size_t)T + 2 && ((double)(rng_u64(&rng) & 0xFFFFFFULL) / (double)0x1000000ULL) < (double)g_mix_ratio) {
                sample_batch(&mix_bd, B, T, &rng, hx, hy);
            } else {
                sample_batch(cur_tr, B, T, &rng, hx, hy);
            }
            if (cfg.huginn_mode) {
                W.huginn_cur_r_pre  = (g_huginn_r_pre_max > 0) ? (int)(rng_u64(&huginn_rng) % (uint64_t)(g_huginn_r_pre_max + 1)) : 0;
                W.huginn_cur_r_bptt = (g_huginn_r_bptt > 0) ? g_huginn_r_bptt : 2;
            }
            CU_CHK(G.cuMemcpyHtoD(W.d_idx, hx, (size_t)B * T * sizeof(int)));
            CU_CHK(G.cuMemcpyHtoD(W.d_tgt, hy, (size_t)B * T * sizeof(int)));
            model_forward(&M, &W, B, T, K_cur, 1, NULL);
            float ce_loss = 0.0f;
            float tot_loss = model_loss_and_backward_acc(&M, &W, B, T, K_cur, valid_tok, contract_mu, &ce_loss, ga == 0, grad_accum);
            if (!isfinite(tot_loss)) {
                printf("[%s s=%d] NaN/Inf at step %d!\n", ARM_NAMES[kind], seed, step);
                last_bpb = NAN;
                bad_step = 1;
                break;
            }
            ce_sum += ce_loss;
        }
        g_grad_sign_scale = 1.0f;
        if (bad_step) { fprintf(stderr, "Incomplete run, skipping evaluation.\n"); exit(1); }
        int stepped;
        int opt_step = step + g_step_offset;
        g_cur_lr_ratio = (lr > 0.0f) ? (cur_lr / lr) : 1.0f;
        if (use_muon) {
            float m_lr = (muon_lr > 0.0f ? muon_lr : 5.0f * lr) * (cur_lr / lr);
            stepped = model_muon_step(&M, &W, cur_lr, m_lr, eff_wd, opt_step);
        } else {
            stepped = model_adamw_step(&M, &W, cur_lr, eff_wd, opt_step);
        }
        if (g_fp16 == MIXED_HALF) {
            if (stepped) {
                if (++clean_fp16_steps >= 500 && g_fp16_scale < 256.0f) {
                    g_fp16_scale *= 2.0f;
                    clean_fp16_steps = 0;
                }
            } else {
                clean_fp16_steps = 0;
            }
        }
        last_bpb = (float)((double)(ce_sum / (float)grad_accum) / LN2);

        int log_every = g_log_every_override > 0 ? g_log_every_override
                      : (use_prim_sft ? 100 : ((steps >= 3000) ? 500 : (steps / 5 > 0 ? steps / 5 : 1)));
        int save_every = g_save_every_override > 0 ? g_save_every_override
                       : (use_prim_sft ? 200 : ((steps >= 3000) ? 2000 : (steps / 5 > 0 ? steps / 5 : 1)));
        if (step % log_every == 0 || step == steps || step == 1 || step == 20 || step == 100) {
            CU_CHK(G.cuCtxSynchronize());
            double dt = now_sec() - t0;
            double toks = (double)step * B * T * grad_accum / dt;
            if (use_prim_sft) {
                double mid_val = 0, mid_q4 = 0;
                int mid_nb = (32 / B > 1) ? (32 / B) : 1;
                eval_windows(&M, &W, &va, mid_nb, B, T, cfg.default_K, 101, 0, &mid_val, NULL, NULL, &mid_q4);
                double pval = eval_prim_val(&M, &W, &prim_va_idx, B, T, cfg.default_K);
                printf("[%-18s s=%d] step %5d/%d  lr=%.2e  train=%.4f  val=%.4f (q4=%.3f)  prim_val=%.4f  %5.1fk tok/s  %6.1fs\n",
                       ARM_NAMES[kind], seed, step, steps, cur_lr, last_bpb, mid_val, mid_q4, pval, toks / 1e3, dt);
            } else if (steps >= 3000 || is_cont || g_log_every_override > 0) {
                double mid_val = 0, mid_q4 = 0;
                int mid_nb = (T >= 2048) ? ((16 / B > 1) ? (16 / B) : 1) : ((32 / B > 1) ? (32 / B) : 1);
                eval_windows(&M, &W, &va, mid_nb, B, T, cfg.default_K, 101, 0, &mid_val, NULL, NULL, &mid_q4);
                printf("[%-18s s=%d] step %5d/%d  lr=%.2e  train=%.4f  val=%.4f (q4=%.3f)  %5.1fk tok/s  %6.1fs\n",
                       ARM_NAMES[kind], seed, step, steps, cur_lr, last_bpb, mid_val, mid_q4, toks / 1e3, dt);
            } else {
                printf("[%-18s s=%d] step %4d/%d  train_bpb=%.4f  %6.1fk tok/s  %5.1fs\n",
                       ARM_NAMES[kind], seed, step, steps, last_bpb, toks / 1e3, dt);
            }
            fflush(stdout);
            if (save_path && save_path[0] && (step % save_every == 0 || step == steps)) {
                model_save(&M, save_path);
                if (g_opt_save_path && g_opt_save_path[0] && step == steps) opt_save(&M, g_opt_save_path);
            }
            fflush(stdout);
        }
        if (save_path && save_path[0] && sched_wsd && steps >= 2000) {
            int sp_steps[4] = {(int)(0.88f * steps), (int)(0.92f * steps), (int)(0.96f * steps), steps};
            for (int si = 0; si < 4; si++) {
                if (step == sp_steps[si]) {
                    char sp_path[576];
                    snprintf(sp_path, sizeof(sp_path), "%s.soup%d", save_path, si + 1);
                    model_save(&M, sp_path);
                }
            }
        }
    }
    g_cur_lr_ratio = 1.0f;
    CU_CHK(G.cuCtxSynchronize());
    double train_sec = now_sec() - t0;
    double tok_s = (double)steps * B * T * grad_accum / (train_sec > 1e-6 ? train_sec : 1e-6);

    /* Free train workspace, allocate eval workspace supporting 4x length cleanly within 8GB VRAM */
    ws_free(&W);
    int eval_B = (cfg.dim >= 256) ? 4 : ((cfg.n_layers >= 6 && cfg.dim >= 160) ? 8 : 16);
    if (T >= 512 && eval_B > 4) eval_B = 4;
    if (cfg.n_loops >= 2 && T >= 512 && eval_B > 2) eval_B = 2;
    if (T >= 1024 && cfg.dim >= 256) eval_B = 1;
    int eval_T1 = T;
    int eval_T2 = (T * 2 <= 8192) ? (T * 2) : 8192;
    int eval_T4 = (T * 4 <= 8192) ? (T * 4) : 8192;
    if (cfg.n_layers >= 12 && cfg.dim >= 256 && T >= 2048) {
        if (g_grad_ckpt && T >= 4096) {
            /* With --grad-ckpt, eval at B=1, T=8192 fits in ~2.5 GiB: report 1K / 4K / 8K! */
            eval_T1 = 1024;
            eval_T2 = 4096;
            eval_T4 = 8192;
        } else {
            eval_T1 = 1024;
            eval_T2 = 2048;
            eval_T4 = 4096;
        }
    }
    int eval_K = cfg.looped ? max_K : cfg.default_K;
    Workspace We; ws_init(&We, cfg, eval_B, eval_T4, eval_K);

    int b1 = eval_B;
    int b2 = (eval_B < 8) ? eval_B : 8;
    int b4 = (eval_B < 4) ? eval_B : 4;
    int n1 = (eval_T1 >= 2048) ? (128 / b1) : (512 / b1);
    int n2 = (eval_T1 >= 2048) ? (64 / b2)  : (128 / b2);
    int n4 = 32 / b4;
    int no = (eval_T1 >= 2048) ? (64 / b1)  : (256 / b1);
    double val_bpb = 0, val_q1 = 0, val_q4 = 0;
    double bpb_512 = 0, bpb_512_t = 0, bpb_1024 = 0, bpb_1024_t = 0, ood_bpb = 0;
    eval_windows(&M, &We, &va,  n1, b1, eval_T1, cfg.default_K, 101, 0,           &val_bpb,  NULL,       &val_q1, &val_q4);
    eval_windows(&M, &We, &va,  n2, b2, eval_T2, cfg.default_K, 202, eval_T2 / 2, &bpb_512,  &bpb_512_t, NULL,    NULL);
    eval_windows(&M, &We, &va,  n4, b4, eval_T4, cfg.default_K, 303, eval_T4 / 2, &bpb_1024, &bpb_1024_t,NULL,    NULL);
    eval_windows(&M, &We, &ood, no, b1, eval_T1, cfg.default_K, 404, 0,           &ood_bpb,  NULL,       NULL,    NULL);
    if (g_eval_test_flag) {
        char p_te[512];
        snprintf(p_te, sizeof(p_te), "%s/blood_test.bin", data_dir);
        ByteData te = data_open(p_te);
        double te1 = 0, te2 = 0, te2t = 0, te4 = 0, te4t = 0;
        eval_windows(&M, &We, &te, n1, b1, eval_T1, cfg.default_K, 505, 0,           &te1, NULL, NULL, NULL);
        eval_windows(&M, &We, &te, n2, b2, eval_T2, cfg.default_K, 606, eval_T2 / 2, &te2, &te2t, NULL, NULL);
        eval_windows(&M, &We, &te, n4, b4, eval_T4, cfg.default_K, 707, eval_T4 / 2, &te4, &te4t, NULL, NULL);
        printf("  [LOCKED TEST] T=%d: %.5f | 2T(%d)_tail: %.5f | 4T(%d)_tail: %.5f\n",
               eval_T1, te1, eval_T2, te2t, eval_T4, te4t);
        data_close(&te);
    }

    /* Quantitative entity-recall coherence probe (TinyStories domain only) */
    double ent_s_acc = 0, ent_s_pacc = 0, ent_s_bits = 0, ent_l_acc = 0, ent_l_pacc = 0, ent_l_bits = 0;
    if (strcmp(dataset, "tinystories") == 0 || strcmp(dataset, "tinystories500m") == 0) {
        eval_entity_probe(&M, &We, cfg.default_K, &ent_s_acc, &ent_s_pacc, &ent_s_bits, &ent_l_acc, &ent_l_pacc, &ent_l_bits);
    }

    /* Loop-depth sweep + step contraction ratio + Lyapunov kick-recovery */
    char by_k_json[512] = "{}";
    float contract_ratio = -1.0f, lyap = 0.0f, kick_rec = 0.0f;
    if (cfg.looped) {
        int ks[] = {1, 2, 3, 4, 5, 6, 8, 12};
        int nks = 8;
        int pos = 0;
        pos += snprintf(by_k_json + pos, sizeof(by_k_json) - (size_t)pos, "{");
        for (int i = 0; i < nks; i++) {
            double kb = 0;
            eval_windows(&M, &We, &va, 16, 16, T, ks[i], 101, 0, &kb, NULL, NULL, NULL);
            pos += snprintf(by_k_json + pos, sizeof(by_k_json) - (size_t)pos, "%s\"%d\":%.5f", i ? "," : "", ks[i], kb);
        }
        snprintf(by_k_json + pos, sizeof(by_k_json) - (size_t)pos, "}");

        /* Measure ||psi^(k+1) - psi^(k)||^2 over K=12 steps on a val batch */
        float diffs[12];
        Rng erng = {909};
        sample_batch(&va, 8, T, &erng, hx, hy);
        CU_CHK(G.cuMemcpyHtoD(We.d_idx, hx, (size_t)8 * T * sizeof(int)));
        model_forward(&M, &We, 8, T, 12, 0, diffs);
        if (diffs[0] > 1e-12f) contract_ratio = diffs[11] / diffs[0];
        if (cfg.is_cx) eval_lyapunov(&M, &We, &va, T, &lyap, &kick_rec);
        printf("    loop (mu=%.3f) by_K: %s | diff[0]=%.4f->[3]=%.4f->[11]=%.4f (ratio=%.4f) | lyap=%.4f kick_rec=%.1f%%\n",
               contract_mu, by_k_json, diffs[0], diffs[3], diffs[11], contract_ratio, lyap, kick_rec);
    } else if (cfg.n_loops >= 2) {
        /* Test k=1 (1x), k=2 (trained 2x), and k=3 (zero-shot 1.5x extrapolation!) */
        if (max_K > eval_K) {
            ws_free(&We);
            ws_init(&We, cfg, b1, T, max_K);
        }
        int pos = 0;
        pos += snprintf(by_k_json + pos, sizeof(by_k_json) - (size_t)pos, "{");
        int first = 1;
        for (int lp = 1; lp <= cfg.n_loops + 1; lp++) {
            int ks = lp * cfg.n_layers;
            if (ks > max_K) break;
            double kb = 0;
            eval_windows(&M, &We, &va, 256 / b1, b1, T, ks, 101, 0, &kb, NULL, NULL, NULL);
            pos += snprintf(by_k_json + pos, sizeof(by_k_json) - (size_t)pos, "%s\"%d\":%.5f", first ? "" : ",", ks, kb);
            first = 0;
        }
        snprintf(by_k_json + pos, sizeof(by_k_json) - (size_t)pos, "}");
        printf("    n_loops=%d (L=%d) by_K: %s\n", cfg.n_loops, cfg.n_layers, by_k_json);
    } else if (cfg.huginn_mode) {
        const int rs[] = {1, 2, 3, 4, 6, 8};
        const int nrs = 6;
        int pos = 0;
        pos += snprintf(by_k_json + pos, sizeof(by_k_json) - (size_t)pos, "{");
        for (int i = 0; i < nrs; i++) {
            double rb = 0.0;
            eval_windows(&M, &We, &va, n1, b1, eval_T1, rs[i], 101, 0, &rb, NULL, NULL, NULL);
            pos += snprintf(by_k_json + pos, sizeof(by_k_json) - (size_t)pos, "%s\"%d\":%.5f", i ? "," : "", rs[i], rb);
        }
        snprintf(by_k_json + pos, sizeof(by_k_json) - (size_t)pos, "}");
        printf("    [slt-p1c] Huginn val BPB by R_eval: %s\n", by_k_json);
        if (g_eval_test_flag) {
            char p_te[512];
            snprintf(p_te, sizeof(p_te), "%s/blood_test.bin", data_dir);
            ByteData te = data_open(p_te);
            const int trs[] = {2, 4, 6, 8};
            printf("    [LOCKED TEST HUGINN R_eval]");
            for (int i = 0; i < 4; i++) {
                double trb = 0.0;
                eval_windows(&M, &We, &te, n1, b1, eval_T1, trs[i], 505, 0, &trb, NULL, NULL, NULL);
                printf(" R=%d: %.5f%s", trs[i], trb, (i < 3) ? " |" : "\n");
            }
            data_close(&te);
        }
    }

    char sample[256];
    generate_sample(&M, &We, cfg.default_K, dataset, sample, sizeof(sample));

    printf("==> %-18s s=%d params=%7zu | val=%.4f (q1=%.3f->q4=%.3f) | 2T_tail=%.4f 4T_tail=%.4f | ood=%.3f | entS=%5.1f%%/p%4.0f%%(%+.3f) entL=%5.1f%%/p%4.0f%%(%+.3f) | %.1fs (%.0fk/s)\n",
           ARM_NAMES[kind], seed, M.n_params, val_bpb, val_q1, val_q4, bpb_512_t, bpb_1024_t, ood_bpb,
           ent_s_acc, ent_s_pacc, ent_s_bits, ent_l_acc, ent_l_pacc, ent_l_bits, train_sec, tok_s / 1e3);
    eval_coherence_prompts(&M, &We, cfg.default_K, ARM_NAMES[kind], seed, M.n_params, steps, dataset, samples_path);
    fflush(stdout);

    FILE *of = fopen(out_path, "a");
    if (of) {
        fprintf(of,
            "{\"arm\":\"%s\",\"opt\":\"%s\",\"dataset\":\"%s\",\"seed\":%d,\"params\":%zu,\"steps\":%d,\"tokens\":%lld,"
            "\"seq\":%d,\"batch\":%d,\"grad_accum\":%d,\"precision\":\"%s\",\"lr\":%.7g,\"muon_lr\":%.7g,"
            "\"muon_c_rms\":%.4g,\"wd\":%.4g,\"w3_floor\":%.4g,\"wq_stiefel\":%.4g,\"wsd\":%d,"
            "\"K_train\":%d,\"contract_mu\":%.4f,\"train_sec\":%.2f,\"tok_per_sec\":%.1f,\"train_bpb\":%.5f,"
            "\"val_bpb\":%.5f,\"val_q1\":%.5f,\"val_q4\":%.5f,"
            "\"bpb_512\":%.5f,\"bpb_512_tail\":%.5f,\"bpb_1024\":%.5f,\"bpb_1024_tail\":%.5f,"
            "\"ood_bpb\":%.5f,\"ent_short_acc\":%.2f,\"ent_short_pacc\":%.2f,\"ent_short_bits\":%.5f,"
            "\"ent_long_acc\":%.2f,\"ent_long_pacc\":%.2f,\"ent_long_bits\":%.5f,"
            "\"contract_ratio\":%.5f,\"lyapunov\":%.5f,\"kick_rec_pct\":%.2f,\"by_K\":%s,\"sample\":\"%s\"}\n",
            ARM_NAMES[kind], use_muon ? "muon" : "adamw", dataset, seed, M.n_params, steps, (long long)steps * B * T * grad_accum,
            T, B, grad_accum, g_fp16 == MIXED_HALF ? "fp16" : (g_fp16 ? "bf16" : "fp32/tf32"),
            lr, use_muon ? (muon_lr > 0 ? muon_lr : 5.0f * lr) : 0.0f,
            use_muon ? g_muon_c_rms : 0.0f, eff_wd, use_muon ? g_w3_floor : 0.0f, use_muon ? g_wq_stiefel : 0.0f, sched_wsd,
            cfg.default_K, contract_mu, train_sec, tok_s, last_bpb,
            val_bpb, val_q1, val_q4,
            bpb_512, bpb_512_t, bpb_1024, bpb_1024_t,
            ood_bpb, ent_s_acc, ent_s_pacc, ent_s_bits, ent_l_acc, ent_l_pacc, ent_l_bits,
            contract_ratio, lyap, kick_rec, by_k_json, sample);
        fclose(of);
    }

    free(hx); free(hy);
    ws_free(&We);
    model_free(&M);
    if (use_curr4) { data_close(&tr_stages[1]); data_close(&tr_stages[2]); data_close(&tr_stages[3]); }
    data_close(&tr); data_close(&va); data_close(&ood);
}

/* -------------------------------------------------------------------------
   MQAR (Multi-Query Associative Recall) synthetic benchmark
   ------------------------------------------------------------------------- */
static void make_mqar_batch(int B, int T, int n_pairs, int n_queries, Rng *rng, int *hx, int *hy) {
    int keys[64];
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) { hx[b * T + t] = 0; hy[b * T + t] = -1; }
        /* Shuffle 1..63 to pick n_pairs distinct keys */
        for (int i = 0; i < 63; i++) keys[i] = i + 1;
        for (int i = 0; i < n_pairs; i++) {
            int j = i + (int)(rng_u64(rng) % (uint64_t)(63 - i));
            int tmp = keys[i]; keys[i] = keys[j]; keys[j] = tmp;
        }
        int vals[64];
        for (int p = 0; p < n_pairs; p++) {
            vals[p] = 64 + (int)(rng_u64(rng) % 64);
            hx[b * T + 2 * p]     = keys[p];
            hx[b * T + 2 * p + 1] = vals[p];
        }
        int mid = 2 * n_pairs;
        int q_start = T - 2 * n_queries;
        for (int t = mid; t < q_start; t++) hx[b * T + t] = 130 + (int)(rng_u64(rng) % 126);
        int qord[64];
        for (int i = 0; i < n_pairs; i++) qord[i] = i;
        for (int j = 0; j < n_queries; j++) {
            int r = j + (int)(rng_u64(rng) % (uint64_t)(n_pairs - j));
            int tmp = qord[j]; qord[j] = qord[r]; qord[r] = tmp;
            int qi = qord[j];
            int pos = q_start + 2 * j;
            hx[b * T + pos]     = 128;
            hx[b * T + pos + 1] = keys[qi];
            hy[b * T + pos + 1] = vals[qi];
        }
    }
}

static void run_mqar_arm(ArmKind kind, int steps, int T, int n_pairs, int seed, int big, int use_muon, float muon_lr, const char *out_path) {
    int B = 64, n_q = (n_pairs < 8) ? n_pairs : 8;
    ModelCfg cfg = make_cfg(kind, 4, big);
    Model M; model_init(&M, cfg, (uint64_t)seed * 997ULL + 3ULL);
    Workspace W; ws_init(&W, cfg, B, T * 2, cfg.default_K);
    int *hx = (int *)malloc((size_t)B * (T * 2) * sizeof(int));
    int *hy = (int *)malloc((size_t)B * (T * 2) * sizeof(int));
    Rng rng = {(uint64_t)seed * 997ULL + 1ULL};

    double t0 = now_sec();
    for (int step = 1; step <= steps; step++) {
        make_mqar_batch(B, T, n_pairs, n_q, &rng, hx, hy);
        CU_CHK(G.cuMemcpyHtoD(W.d_idx, hx, (size_t)B * T * sizeof(int)));
        CU_CHK(G.cuMemcpyHtoD(W.d_tgt, hy, (size_t)B * T * sizeof(int)));
        model_forward(&M, &W, B, T, cfg.default_K, 1, NULL);
        float ml = model_loss_and_backward(&M, &W, B, T, cfg.default_K, B * n_q, 0.0f, NULL);
        float mqar_wd = (g_wd_override >= 0.0f) ? g_wd_override : 0.01f;
        if (use_muon) {
            float m_lr = (muon_lr > 0.0f) ? muon_lr : 0.015f;
            model_muon_step(&M, &W, 3e-3f, m_lr, mqar_wd, step);
        } else {
            model_adamw_step(&M, &W, 3e-3f, mqar_wd, step);
        }
        if (step % 300 == 0) {
            printf("    [%s] step %4d/%d  loss=%.4f\n", ARM_NAMES[kind], step, steps, ml);
            fflush(stdout);
        }
    }
    CU_CHK(G.cuCtxSynchronize());
    double dt = now_sec() - t0;

    float *hlog = (float *)malloc((size_t)B * (T * 2) * VOCAB * sizeof(float));
    double accs[2] = {0, 0};
    for (int m = 0; m < 2; m++) {
        int Te = T * (m == 0 ? 1 : 2);
        Rng erng = {7777ULL + (uint64_t)m};
        int corr = 0, tot = 0;
        for (int nb = 0; nb < 16; nb++) {
            make_mqar_batch(B, Te, n_pairs, n_q, &erng, hx, hy);
            CU_CHK(G.cuMemcpyHtoD(W.d_idx, hx, (size_t)B * Te * sizeof(int)));
            model_forward(&M, &W, B, Te, cfg.default_K, 0, NULL);
            CU_CHK(G.cuMemcpyDtoH(hlog, W.logits, (size_t)B * Te * VOCAB * sizeof(float)));
            for (int i = 0; i < B * Te; i++) {
                if (hy[i] < 0) continue;
                int best = 0; float bv = -1e30f;
                const float *row = &hlog[(size_t)i * VOCAB];
                for (int v = 0; v < VOCAB; v++) if (row[v] > bv) { bv = row[v]; best = v; }
                if (best == hy[i]) corr++;
                tot++;
            }
        }
        accs[m] = 100.0 * (double)corr / (double)tot;
    }

    printf("  %-15s params=%7zu  acc_T%d=%6.2f%%  acc_T%d=%6.2f%%  (%.1fs)\n",
           ARM_NAMES[kind], M.n_params, T, accs[0], T * 2, accs[1], dt);
    fflush(stdout);
    FILE *of = fopen(out_path, "a");
    if (of) {
        fprintf(of, "{\"task\":\"mqar\",\"arm\":\"%s\",\"seed\":%d,\"params\":%zu,\"T\":%d,\"pairs\":%d,\"steps\":%d,\"sec\":%.2f,\"acc_T\":%.2f,\"acc_2T\":%.2f}\n",
                ARM_NAMES[kind], seed, M.n_params, T, n_pairs, steps, dt, accs[0], accs[1]);
        fclose(of);
    }
    free(hlog); free(hx); free(hy);
    ws_free(&W); model_free(&M);
}

#include "spinor_stream.h"

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <verify|bench|mqar> [opts]\n", argv[0]);
        return 1;
    }
    const char *base_dir = NULL;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--micro-dir") == 0 && i + 1 < argc) base_dir = argv[++i];
    }
    if (!base_dir || !base_dir[0]) base_dir = getenv("SPINOR_MICRO_DIR");
    if (!base_dir || !base_dir[0]) {
        if (access("src/kernels_v2.cu", R_OK) == 0) base_dir = ".";
        else if (access("microllm/src/kernels_v2.cu", R_OK) == 0) base_dir = "microllm";
        else if (access("../src/kernels_v2.cu", R_OK) == 0) base_dir = "..";
        else base_dir = "/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm";
    }
    char cu_path[512], ptx_path[512], data_dir[512], out_path[512];
    snprintf(cu_path,  sizeof(cu_path),  "%s/src/kernels_v2.cu", base_dir);
    snprintf(ptx_path, sizeof(ptx_path), "%s/src/kernels_v2.ptx", base_dir);
    snprintf(data_dir, sizeof(data_dir), "%s/data", base_dir);

    gpu_init();
    g_gemmEx = (cublasGemmEx_fn)sym_req(G.h_cublas, "cublasGemmEx");
    kernels_load(cu_path, ptx_path);

    int steps = 1500, B = 64, T = 256, grad_accum = 1, K_train = 4, n_pairs = 16, var_K = 0, big = 0, use_muon = 0, sched_wsd = 0, max_tokens = 256, stop_brace = 0;
    float lr = 2e-3f, contract_mu = 0.0f, muon_lr = 0.0f, temp = 0.3f, top_p = 1.0f, rep_pen = 1.0f;
    const char *dataset = "tinystories";
    const char *load_path = "", *save_path = "", *prompt_arg = "", *prompt_file = "", *init_state = "", *save_state = "";
    ArmKind arms[ARM_COUNT];
    int n_arms = 0;
    int seeds[16]; int n_seeds = 0;
    char samples_path[512];
    snprintf(out_path, sizeof(out_path), "%s/runs/c_%s.jsonl", base_dir, argv[1]);
    snprintf(samples_path, sizeof(samples_path), "%s/runs/coherence_samples.txt", base_dir);

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) B = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seq") == 0 && i + 1 < argc) T = atoi(argv[++i]);
        else if (strcmp(argv[i], "--loc-w") == 0 && i + 1 < argc) g_loc_w_override = atoi(argv[++i]);
        else if (strcmp(argv[i], "--omega-mode") == 0 && i + 1 < argc) g_omega_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--surv-tau") == 0 && i + 1 < argc) g_surv_tau = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--grad-accum") == 0 && i + 1 < argc) grad_accum = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--K-train") == 0 && i + 1 < argc) K_train = atoi(argv[++i]);
        else if (strcmp(argv[i], "--pairs") == 0 && i + 1 < argc) n_pairs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--contract-mu") == 0 && i + 1 < argc) contract_mu = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--var-K") == 0) var_K = 1;
        else if (strcmp(argv[i], "--big") == 0) big = 1;
        else if (strcmp(argv[i], "--opt") == 0 && i + 1 < argc) { use_muon = (strcmp(argv[++i], "muon") == 0); }
        else if (strcmp(argv[i], "--sched") == 0 && i + 1 < argc) { sched_wsd = (strcmp(argv[++i], "wsd") == 0); }
        else if (strcmp(argv[i], "--fp16") == 0) g_fp16 = MIXED_HALF;
        else if (strcmp(argv[i], "--bf16") == 0) g_fp16 = MIXED_BFLOAT;
        else if (strcmp(argv[i], "--muon-lr") == 0 && i + 1 < argc) muon_lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--muon-c-rms") == 0 && i + 1 < argc) g_muon_c_rms = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--legacy-muon") == 0) { g_muon_c_rms = 0.0f; g_w3_floor = 0.0f; g_wq_stiefel = 0.0f; }
        else if (strcmp(argv[i], "--w3-floor") == 0 && i + 1 < argc) g_w3_floor = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--wq-stiefel") == 0 && i + 1 < argc) g_wq_stiefel = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--wd") == 0 && i + 1 < argc) g_wd_override = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--huginn-r-eval") == 0 && i + 1 < argc) g_huginn_r_eval = atoi(argv[++i]);
        else if (strcmp(argv[i], "--huginn-r-bptt") == 0 && i + 1 < argc) g_huginn_r_bptt = atoi(argv[++i]);
        else if (strcmp(argv[i], "--huginn-r-pre-max") == 0 && i + 1 < argc) g_huginn_r_pre_max = atoi(argv[++i]);
        else if (strcmp(argv[i], "--micro-dir") == 0 && i + 1 < argc) { ++i; }
        else if (strcmp(argv[i], "--dataset") == 0 && i + 1 < argc) dataset = argv[++i];
        else if (strcmp(argv[i], "--train-bin") == 0 && i + 1 < argc) g_train_bin_override = argv[++i];
        else if (strcmp(argv[i], "--replay-bin") == 0 && i + 1 < argc) g_replay_bin_override = argv[++i];
        else if (strcmp(argv[i], "--neg-bin") == 0 && i + 1 < argc) g_neg_bin_override = argv[++i];
        else if (strcmp(argv[i], "--neg-alpha") == 0 && i + 1 < argc) g_neg_alpha = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--mix-bin") == 0 && i + 1 < argc) g_mix_bin_override = argv[++i];
        else if (strcmp(argv[i], "--mix-ratio") == 0 && i + 1 < argc) g_mix_ratio = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--wsd-flat") == 0) g_wsd_mode = 1;
        else if (strcmp(argv[i], "--wsd-decay-only") == 0) g_wsd_mode = 2;
        else if (strcmp(argv[i], "--save-every") == 0 && i + 1 < argc) g_save_every_override = atoi(argv[++i]);
        else if (strcmp(argv[i], "--log-every") == 0 && i + 1 < argc) g_log_every_override = atoi(argv[++i]);
        else if (strcmp(argv[i], "--step-offset") == 0 && i + 1 < argc) g_step_offset = atoi(argv[++i]);
        else if (strcmp(argv[i], "--opt-load") == 0 && i + 1 < argc) g_opt_load_path = argv[++i];
        else if (strcmp(argv[i], "--opt-save") == 0 && i + 1 < argc) g_opt_save_path = argv[++i];
        else if (strcmp(argv[i], "--eval-test") == 0) g_eval_test_flag = 1;
        else if (strcmp(argv[i], "--grad-ckpt") == 0) g_grad_ckpt = 1;
        else if (strcmp(argv[i], "--load") == 0 && i + 1 < argc) load_path = argv[++i];
        else if (strcmp(argv[i], "--save") == 0 && i + 1 < argc) save_path = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt_arg = argv[++i];
        else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) prompt_file = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--rep-pen") == 0 && i + 1 < argc) rep_pen = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--stop-brace") == 0) stop_brace = 1;
        else if (strcmp(argv[i], "--init-state") == 0 && i + 1 < argc) init_state = argv[++i];
        else if (strcmp(argv[i], "--save-state") == 0 && i + 1 < argc) save_state = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) snprintf(out_path, sizeof(out_path), "%s", argv[++i]);
        else if (strcmp(argv[i], "--samples") == 0 && i + 1 < argc) snprintf(samples_path, sizeof(samples_path), "%s", argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seeds[n_seeds++] = atoi(argv[++i]);
        else if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) arms[n_arms++] = parse_arm(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }
    if (strcmp(argv[1], "verify") == 0) {
        if (n_arms == 0) {
            for (int a = ARM_V2_BASE; a < ARM_COUNT; a++) arms[n_arms++] = (ArmKind)a;
        }
        run_verify(arms, n_arms, big);
        return 0;
    }
    if (n_arms == 0) { for (int a = 0; a < ARM_COUNT; a++) arms[n_arms++] = (ArmKind)a; }
    if (n_seeds == 0) { seeds[n_seeds++] = 0; }

    if (strcmp(argv[1], "bench") == 0) {
        for (int s = 0; s < n_seeds; s++)
            for (int a = 0; a < n_arms; a++)
                run_bench_arm(arms[a], steps, B, T, grad_accum, lr, seeds[s], K_train, var_K, big, contract_mu, use_muon, muon_lr, sched_wsd, dataset, data_dir, out_path, samples_path, load_path, save_path);
    } else if (strcmp(argv[1], "stream_verify") == 0) {
        run_stream_verify(arms[0], base_dir, load_path);
    } else if (strcmp(argv[1], "serve") == 0) {
        run_stream_serve(arms[0], base_dir, load_path, init_state);
    } else if (strcmp(argv[1], "dump-state") == 0) {
        stream_kernels_load(base_dir);
        ModelCfg cfg = make_cfg(arms[0], K_train, big);
        if (!arm_supports_stream(cfg)) { fprintf(stderr, "Arm does not support streaming state\n"); return 1; }
        Model M; model_init(&M, cfg, 42ULL);
        if (load_path[0]) model_load(&M, load_path);
        Workspace W; ws_init(&W, cfg, 1, 512, cfg.default_K);
        StreamState ST; stream_state_init(&ST, cfg);
        stream_state_reset(&ST);
        if (init_state[0]) stream_state_load(&ST, init_state);
        if (prompt_file[0]) {
            FILE *pf = fopen(prompt_file, "rb");
            if (!pf) { perror(prompt_file); return 1; }
            fseek(pf, 0, SEEK_END); size_t fl = (size_t)ftell(pf); fseek(pf, 0, SEEK_SET);
            uint8_t *pbuf = (uint8_t *)malloc(fl + 1);
            if (fread(pbuf, 1, fl, pf) != fl) { perror("fread"); return 1; }
            fclose(pf);
            double t0 = now_sec();
            stream_prefill_bytes(&M, &W, &ST, pbuf, fl);
            CU_CHK(G.cuCtxSynchronize());
            fprintf(stderr, "[dump-state] streamed %zu bytes in %.1f ms (total pos=%d)\n", fl, (now_sec() - t0) * 1e3, ST.pos);
            free(pbuf);
        }
        if (save_state[0]) stream_state_save(&ST, save_state);
        stream_state_free(&ST); ws_free(&W); model_free(&M);
    } else if (strcmp(argv[1], "gen") == 0) {
        ModelCfg cfg = make_cfg(arms[0], K_train, big);
        Model M; model_init(&M, cfg, 42ULL);
        if (load_path[0]) model_load(&M, load_path);
        char *pbuf = NULL;
        const char *prompt = prompt_arg;
        if (prompt_file[0]) {
            FILE *pf = fopen(prompt_file, "rb");
            if (!pf) { perror(prompt_file); return 1; }
            fseek(pf, 0, SEEK_END); size_t fl = (size_t)ftell(pf); fseek(pf, 0, SEEK_SET);
            pbuf = (char *)malloc(fl + 1);
            if (fread(pbuf, 1, fl, pf) != fl) { perror("fread"); return 1; }
            pbuf[fl] = '\0'; fclose(pf);
            prompt = pbuf;
        }
        char *out = (char *)malloc((size_t)max_tokens + 16);
        if (arm_supports_stream(cfg) && !cfg.use_untied_head && !cfg.use_out_gate && !cfg.use_bilin_wave
            && !cfg.use_phase_boltz && !cfg.use_dyn_gamma && !cfg.use_ngram && !cfg.use_depth_res
            && !cfg.use_ortho_decay && !cfg.use_dirac_hc && !cfg.use_born_head && !cfg.use_ffn_conv
            && !cfg.use_unet_skip && !cfg.use_mtp && cfg.use_conv4 != 16) {
            stream_kernels_load(base_dir);
            Workspace W; ws_init(&W, cfg, 1, 512, cfg.default_K);
            StreamState ST; stream_state_init(&ST, cfg);
            stream_state_reset(&ST);
            if (init_state[0]) stream_state_load(&ST, init_state);
            generate_stream(&M, &W, &ST, prompt, max_tokens, temp, top_p, rep_pen, stop_brace,
                            (uint64_t)seeds[0] * 997ULL + 7ULL, out, max_tokens + 16);
            stream_state_free(&ST); ws_free(&W);
        } else {
            int cap = (int)strlen(prompt) + max_tokens + 16;
            if (cap < 1024) cap = 1024;
            Workspace W; ws_init(&W, cfg, 1, cap, cfg.default_K);
            generate_raw(&M, &W, cfg.default_K, prompt, max_tokens, temp, top_p, stop_brace,
                         (uint64_t)seeds[0] * 997ULL + 7ULL, out, max_tokens + 16);
            ws_free(&W);
        }
        fputs(out, stdout);
        free(out); free(pbuf); model_free(&M);
    } else if (strcmp(argv[1], "profile") == 0) {
        ModelCfg cfg = make_cfg(arms[0], K_train, big);
        Model M; model_init(&M, cfg, 42ULL);
        Workspace W; ws_init(&W, cfg, B, T, cfg.default_K);
        int *hx = (int *)calloc((size_t)B * T, sizeof(int));
        int *hy = (int *)calloc((size_t)B * T, sizeof(int));
        for (int i = 0; i < B * T; i++) { hx[i] = (i * 37) & 255; hy[i] = ((i + 1) * 37) & 255; }
        CU_CHK(G.cuMemcpyHtoD(W.d_idx, hx, (size_t)B * T * sizeof(int)));
        CU_CHK(G.cuMemcpyHtoD(W.d_tgt, hy, (size_t)B * T * sizeof(int)));
        float ce = 0.0f;
        float prof_wd = (g_wd_override >= 0.0f) ? g_wd_override : 0.05f;
        model_forward(&M, &W, B, T, cfg.default_K, 1, NULL);
        model_loss_and_backward_acc(&M, &W, B, T, cfg.default_K, B * T, 0.0f, &ce, 1, 1);
        model_muon_step(&M, &W, 1.8e-3f, 0.015f, prof_wd, 1);
        CU_CHK(G.cuCtxSynchronize());
        memset(P_ms, 0, sizeof(P_ms));
        g_prof = 1;
        double tf = 0.0, tb = 0.0, to = 0.0;
        for (int it = 0; it < 3; it++) {
            double t0 = now_sec();
            model_forward(&M, &W, B, T, cfg.default_K, 1, NULL);
            CU_CHK(G.cuCtxSynchronize());
            double t1 = now_sec();
            model_loss_and_backward_acc(&M, &W, B, T, cfg.default_K, B * T, 0.0f, &ce, 1, 1);
            CU_CHK(G.cuCtxSynchronize());
            double t2 = now_sec();
            model_muon_step(&M, &W, 1.8e-3f, 0.015f, prof_wd, it + 2);
            CU_CHK(G.cuCtxSynchronize());
            double t3 = now_sec();
            tf += (t1 - t0) * 1e3; tb += (t2 - t1) * 1e3; to += (t3 - t2) * 1e3;
        }
        g_prof = 0;
        double d = 3.0;
        printf("=== PROFILE %s (B=%d, T=%d, 1 microbatch) ===\n", ARM_NAMES[arms[0]], B, T);
        printf("  TOTAL fwd=%.2f ms | bwd=%.2f ms | muon=%.2f ms | sum=%.2f ms (%.1fk tok/s)\n",
               tf/d, tb/d, to/d, (tf+tb+to)/d, (double)(B*T) / ((tf+tb+to)/d));
        printf("  FWD: ortho=%.2f  ema=%.2f  holo=%.2f  loc_rot=%.2f  loc_boltz=%.2f  other_gemm=%.2f\n",
               P_ms[0]/d, P_ms[1]/d, P_ms[2]/d, P_ms[3]/d, P_ms[4]/d,
               (tf - (P_ms[0]+P_ms[1]+P_ms[2]+P_ms[3]+P_ms[4]))/d);
        printf("  BWD: ortho=%.2f  ema=%.2f  holo=%.2f  loc_q=%.2f  loc_kv=%.2f  loc_rot=%.2f  other_gemm=%.2f\n",
               P_ms[5]/d, P_ms[6]/d, P_ms[7]/d, P_ms[8]/d, P_ms[9]/d, P_ms[10]/d,
               (tb - (P_ms[5]+P_ms[6]+P_ms[7]+P_ms[8]+P_ms[9]+P_ms[10]))/d);
        free(hx); free(hy); ws_free(&W); model_free(&M);
    } else if (strcmp(argv[1], "score-prim") == 0) {
        ModelCfg cfg = make_cfg(arms[0], K_train, big);
        Model M; model_init(&M, cfg, 42ULL);
        if (load_path[0]) model_load(&M, load_path);
        Workspace W; ws_init(&W, cfg, B, T, cfg.default_K);
        char p_in[1024];
        if (g_train_bin_override[0]) snprintf(p_in, sizeof(p_in), "%s", g_train_bin_override);
        else snprintf(p_in, sizeof(p_in), "%s/blood_coder_v3_tr.bin", data_dir);
        ByteData bd = data_open(p_in);
        PrimIndex pi = prim_index_build(&bd);
        int BT = B * T;
        int *hx = (int *)malloc((size_t)BT * sizeof(int));
        int *hy = (int *)malloc((size_t)BT * sizeof(int));
        float *hpos = (float *)malloc((size_t)BT * sizeof(float));
        CUdeviceptr d_pos = gpu_alloc((size_t)BT * sizeof(float));
        FILE *of = fopen(out_path, "w");
        if (!of) { perror(out_path); return 1; }
        fputs("ep_idx,off,len,split,valid_bytes,body_bpb\n", of);
        double t0 = now_sec(), tot_nll = 0.0;
        long long tot_v = 0;
        for (size_t base = 0; base < pi.n_eps; base += (size_t)B) {
            int bv[64] = {0};
            int batch_valid = 0;
            for (int b = 0; b < B; b++) {
                int *rx = hx + (size_t)b * (size_t)T;
                int *ry = hy + (size_t)b * (size_t)T;
                for (int t = 0; t < T; t++) { rx[t] = '\n'; ry[t] = -1; }
                size_t idx = base + (size_t)b;
                if (idx >= pi.n_eps) continue;
                PrimEp e = pi.eps[idx];
                size_t tot = (e.len <= (size_t)T) ? e.len : (size_t)T;
                const uint8_t *ep = pi.data + e.off;
                for (size_t t = 0; t < tot; t++) rx[t] = (int)ep[t];
                for (size_t t = e.split - 1; t + 1 < tot; t++) {
                    ry[t] = (int)ep[t + 1];
                    bv[b]++; batch_valid++;
                }
            }
            if (batch_valid == 0) continue;
            CU_CHK(G.cuMemcpyHtoD(W.d_idx, hx, (size_t)BT * sizeof(int)));
            CU_CHK(G.cuMemcpyHtoD(W.d_tgt, hy, (size_t)BT * sizeof(int)));
            model_forward(&M, &W, B, T, cfg.default_K, 0, NULL);
            gpu_zero(W.d_loss, 1);
            gpu_zero(d_pos, (size_t)BT);
            CUdeviceptr nullp = 0; float z = 0.0f; int bt_arg = BT;
            void *ax[] = {&W.logits, &W.d_tgt, &nullp, &W.d_loss, &d_pos, &z, &BT, &bt_arg};
            launch_grid(K.xent256_fwd_bwd, BT, 1, VOCAB, ax);
            CU_CHK(G.cuMemcpyDtoH(hpos, d_pos, (size_t)BT * sizeof(float)));
            for (int b = 0; b < B; b++) {
                size_t idx = base + (size_t)b;
                if (idx >= pi.n_eps) continue;
                double s = 0.0;
                const float *pr = hpos + (size_t)b * (size_t)T;
                for (int t = 0; t < T; t++) s += (double)pr[t];
                tot_nll += s; tot_v += bv[b];
                double bpb = bv[b] > 0 ? s / ((double)bv[b] * LN2) : 0.0;
                PrimEp e = pi.eps[idx];
                fprintf(of, "%zu,%zu,%zu,%zu,%d,%.6f\n", idx, e.off, e.len, e.split, bv[b], bpb);
            }
        }
        fclose(of);
        printf("[score-prim] scored %zu episodes (%lld valid bytes) in %.2fs | mean body BPB = %.6f -> %s\n",
               pi.n_eps, tot_v, now_sec() - t0, tot_nll / ((double)tot_v * LN2), out_path);
        CU_CHK(G.cuMemFree(d_pos));
        free(hpos); free(hx); free(hy); free(pi.eps);
        ws_free(&W); model_free(&M);
    } else if (strcmp(argv[1], "mqar") == 0) {
        printf("\n=== MQAR Associative Recall (T=%d, pairs=%d, steps=%d) ===\n", T, n_pairs, steps);
        for (int s = 0; s < n_seeds; s++)
            for (int a = 0; a < n_arms; a++)
                run_mqar_arm(arms[a], steps, T, n_pairs, seeds[s], big, use_muon, muon_lr, out_path);
    } else {
        fprintf(stderr, "Unknown cmd: %s\n", argv[1]);
        return 1;
    }
    return 0;
}
