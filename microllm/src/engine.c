/* engine.c: Pure C11 + SM 12.0 PTX (via CUDA Driver + NVRTC + cuBLAS)
   microLLM pretraining, gradcheck, extrapolation, attractor, and MQAR benchmark suite.
   Zero Python, zero framework overhead.
*/
#define _POSIX_C_SOURCE 200809L
#include "gpu_rt.h"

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
#define MAX_LAYERS 8
#define MAX_LOOP_K 16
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
    CUfunction rope_qknorm_fwd, rope_qknorm_bwd;
    CUfunction causal_attn_fwd, causal_attn_bwd_q, causal_attn_bwd_kv;
    CUfunction adamw_step, adamw_step_masked;
    CUfunction muon_nesterov_prep, muon_lincomb, muon_apply_update;
} Kernels;

static Kernels K;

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
    F(rope_qknorm_fwd); F(rope_qknorm_bwd);
    F(causal_attn_fwd); F(causal_attn_bwd_q); F(causal_attn_bwd_kv);
    F(adamw_step); F(adamw_step_masked);
    F(muon_nesterov_prep); F(muon_lincomb); F(muon_apply_update);
    #undef F
}

static void launch1d(CUfunction fn, int total, int blk, void **args) {
    int grid = (total + blk - 1) / blk;
    CU_CHK(G.cuLaunchKernel(fn, (unsigned)grid, 1, 1, (unsigned)blk, 1, 1, 0, NULL, args, NULL));
}

static void launch_grid(CUfunction fn, int gx, int gy, int bx, void **args) {
    CU_CHK(G.cuLaunchKernel(fn, (unsigned)gx, (unsigned)gy, 1, (unsigned)bx, 1, 1, 0, NULL, args, NULL));
}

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
    "loxo_sl2c_loop", "loxo_sl2c_delta_loop"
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
    int use_loc_boltz; /* Comp 4: Local W=128 Loxo-Rel Complex Boltzmann Spinor Field (O(T), O(1) mem!) */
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
        default: exit(1);
    }
    return c;
}

typedef struct {
    size_t norm1, norm2;
    size_t conv_r, conv_i;
    size_t wqr, wqi, wkr, wki, wvr, wvi, wor, woi;
    size_t q_norm, k_norm, head_norm;
    size_t raw_gamma, omega, eta;
    size_t ctrl_w, ctrl_wi, ctrl_b;
    size_t ema_zr, ema_zi, ema_alpha, ema_beta, ema_gain;
    size_t bessel_c, bessel_r, bessel_cgain, geo_pole, geo_gamma, s_pole, holo_gain;
    size_t vlam, q_sharp, k_sharp;
    size_t loc_omega, loc_beta, loc_gamma, loc_gain;
    size_t w1r, w1i, w2r, w2i, w3r, w3i, gate_b;
} LayerOff;

typedef struct {
    ModelCfg cfg;
    size_t n_params;
    size_t emb_r, emb_i;
    size_t norm_f;
    size_t step_h, inj_alpha;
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
    int conv_k = (cfg.use_conv4 == 8) ? 8 : (cfg.use_conv4 ? 4 : 0);
    size_t cur = 0;

    M->emb_r = arena_add(&cur, (size_t)VOCAB * D);
    if (cfg.is_cx) M->emb_i = arena_add(&cur, (size_t)VOCAB * D);
    M->norm_f = arena_add(&cur, (size_t)D);
    if (cfg.looped) {
        M->step_h = arena_add(&cur, 1);
        M->inj_alpha = arena_add(&cur, 1);
    }

    for (int l = 0; l < cfg.n_layers; l++) {
        LayerOff *o = &M->L[l];
        o->norm1 = arena_add(&cur, (size_t)D);
        o->norm2 = arena_add(&cur, (size_t)D);
        if (conv_k > 0) {
            o->conv_r = arena_add(&cur, (size_t)D * conv_k);
            o->conv_i = arena_add(&cur, (size_t)D * conv_k);
        }
        o->wqr = arena_add(&cur, (size_t)D * D);
        o->wkr = arena_add(&cur, (size_t)D * D);
        o->wvr = arena_add(&cur, (size_t)D * D);
        o->wor = arena_add(&cur, (size_t)D * D);
        if (cfg.is_cx) {
            o->wqi = arena_add(&cur, (size_t)D * D);
            o->wki = arena_add(&cur, (size_t)D * D);
            o->wvi = arena_add(&cur, (size_t)D * D);
            o->woi = arena_add(&cur, (size_t)D * D);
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
            int nctrl = cfg.use_house ? (2 * H) : H;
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
            o->k_sharp = arena_add(&cur, (size_t)H);
        }
        if (cfg.use_loc_boltz) {
            o->loc_omega = arena_add(&cur, (size_t)H * DH32);
            o->loc_beta  = arena_add(&cur, (size_t)H);
            o->loc_gamma = arena_add(&cur, (size_t)H);
            o->loc_gain  = arena_add(&cur, (size_t)H);
        }
        o->w1r = arena_add(&cur, (size_t)F * D);
        o->w2r = arena_add(&cur, (size_t)F * D);
        o->w3r = arena_add(&cur, (size_t)D * F);
        if (cfg.is_cx) {
            o->w1i = arena_add(&cur, (size_t)F * D);
            o->w2i = arena_add(&cur, (size_t)F * D);
            o->w3i = arena_add(&cur, (size_t)D * F);
            o->gate_b = arena_add(&cur, (size_t)F);
        }
    }
    M->n_params = cur;

    float *hp = (float *)calloc(cur, sizeof(float));
    Rng rng = {seed * 1315423911ULL + 0x517cc1b727220a95ULL};

    float emb_std = cfg.is_cx ? (1.0f / sqrtf(2.0f * D)) : 0.02f;
    for (size_t i = 0; i < (size_t)VOCAB * D; i++) {
        hp[M->emb_r + i] = rng_normal(&rng) * emb_std;
        if (cfg.is_cx) hp[M->emb_i + i] = rng_normal(&rng) * emb_std;
    }
    for (int i = 0; i < D; i++) hp[M->norm_f + i] = 1.0f;
    if (cfg.looped) {
        hp[M->step_h] = 0.5f;
        hp[M->inj_alpha] = 0.35f; /* leaky damping: pre_ret = (1-a)*mid + h*ffn + a*z0 */
    }

    float w_std_in  = cfg.is_cx ? (1.0f / sqrtf(2.0f * D)) : (1.0f / sqrtf((float)D));
    float w_std_out = cfg.is_cx ? (0.25f / sqrtf(2.0f * D)) : 0.02f;
    float w_std_f3  = cfg.is_cx ? (0.25f / sqrtf(2.0f * F)) : 0.02f;

    for (int l = 0; l < cfg.n_layers; l++) {
        LayerOff *o = &M->L[l];
        for (int i = 0; i < D; i++) { hp[o->norm1 + i] = 1.0f; hp[o->norm2 + i] = 1.0f; }
        if (conv_k > 0) {
            for (int d = 0; d < D; d++) {
                hp[o->conv_r + d * conv_k + 0] = 1.0f;
                hp[o->conv_i + d * conv_k + 0] = 0.0f;
                for (int k = 1; k < conv_k; k++) {
                    hp[o->conv_r + d * conv_k + k] = 0.02f * rng_normal(&rng);
                    hp[o->conv_i + d * conv_k + k] = 0.02f * rng_normal(&rng);
                }
            }
        }
        for (size_t i = 0; i < (size_t)D * D; i++) {
            hp[o->wqr + i] = rng_normal(&rng) * w_std_in;
            hp[o->wkr + i] = rng_normal(&rng) * w_std_in;
            hp[o->wvr + i] = rng_normal(&rng) * w_std_in;
            hp[o->wor + i] = rng_normal(&rng) * w_std_out;
            if (cfg.is_cx) {
                hp[o->wqi + i] = rng_normal(&rng) * w_std_in;
                hp[o->wki + i] = rng_normal(&rng) * w_std_in;
                hp[o->wvi + i] = rng_normal(&rng) * w_std_in;
                hp[o->woi + i] = rng_normal(&rng) * w_std_out;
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
            int nctrl = cfg.use_house ? (2 * H) : H;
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
            for (int h = 0; h < H; h++) {
                hp[o->q_sharp + h] = -1.2f; /* softplus(-1.2) ~ 0.263 */
                hp[o->k_sharp + h] = -1.2f;
            }
        }
        if (cfg.use_loc_boltz) {
            for (int h = 0; h < H; h++) {
                float frac = (H > 1) ? ((float)h / (float)(H - 1)) : 0.5f;
                for (int d = 0; d < DH32; d++) {
                    hp[o->loc_omega + h * DH32 + d] = powf(10000.0f, -(float)d / (float)DH32);
                }
                hp[o->loc_beta  + h] = 4.0f; /* sharp Boltzmann temp */
                hp[o->loc_gamma + h] = -1.5f + 2.0f * frac;
                hp[o->loc_gain  + h] = 0.5f;
            }
        }
        if (cfg.is_cx) {
            for (int i = 0; i < F; i++) hp[o->gate_b + i] = -0.5f;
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
        size_t dd = (size_t)D * D, fd = (size_t)F * D;
        memset(hmask + o->wqr, 1, dd); memset(hmask + o->wkr, 1, dd);
        memset(hmask + o->wvr, 1, dd); memset(hmask + o->wor, 1, dd);
        memset(hmask + o->w1r, 1, fd); memset(hmask + o->w2r, 1, fd); memset(hmask + o->w3r, 1, fd);
        if (cfg.is_cx) {
            memset(hmask + o->wqi, 1, dd); memset(hmask + o->wki, 1, dd);
            memset(hmask + o->wvi, 1, dd); memset(hmask + o->woi, 1, dd);
            memset(hmask + o->w1i, 1, fd); memset(hmask + o->w2i, 1, fd); memset(hmask + o->w3i, 1, fd);
        }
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
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return; }
    uint32_t hdr[4] = {0x53504E31u, (uint32_t)M->cfg.kind, (uint32_t)M->cfg.dim, (uint32_t)M->cfg.n_layers};
    uint64_t np = (uint64_t)M->n_params;
    fwrite(hdr, sizeof(uint32_t), 4, f);
    fwrite(&np, sizeof(uint64_t), 1, f);
    float *hp = (float *)malloc(M->n_params * sizeof(float));
    CU_CHK(G.cuMemcpyDtoH(hp, M->p, M->n_params * sizeof(float)));
    fwrite(hp, sizeof(float), M->n_params, f);
    free(hp);
    fclose(f);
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

/* -------------------------------------------------------------------------
   Activation workspace for forward + backward (supports arbitrary B, T, K)
   ------------------------------------------------------------------------- */
typedef struct {
    CUdeviceptr in_r, in_i;       /* (BT, D) */
    CUdeviceptr n1_r, n1_i, ir1;  /* norm1 output + inv_rms */
    CUdeviceptr c1_r, c1_i;       /* optional 4-tap complex wave-conv output */
    CUdeviceptr qr, qi, kr, ki, vr, vi;
    CUdeviceptr qnr, qni, knr, kni, vnr, vni, qir, kir, vir; /* unit-norm / rope Q,K,V + inv_norm */
    CUdeviceptr psi_r, psi_i;     /* geodesic-mapped query (mode 13) */
    CUdeviceptr ctrl, mag;        /* delta/dyn/ortho controls + |n1| */
    CUdeviceptr ckpt_r, ckpt_i;   /* state checkpoints */
    CUdeviceptr ema_ckpt_r, ema_ckpt_i, m_ckpt; /* EMA + Cayley holonomy checkpoints */
    CUdeviceptr loc_qrr, loc_qri, loc_krr, loc_kri, loc_yr, loc_yi, loc_lse;
    CUdeviceptr yr, yi, lse, D_attn;
    CUdeviceptr ynr, yni, yir;    /* head_norm output */
    CUdeviceptr mid_r, mid_i;     /* after residual 1 */
    CUdeviceptr n2_r, n2_i, ir2;  /* norm2 output */
    CUdeviceptr u_r, u_i, v_r, v_i, s_r, s_i; /* FFN intermediates */
    CUdeviceptr pre_ret_r, pre_ret_i, ret_ir; /* looped spherical retraction */
} StepAct;

typedef struct {
    int max_B, max_T, max_K;
    int is_cx, dim, n_heads, ffn_dim, mixer_mode, looped;
    CUdeviceptr d_idx, d_tgt;
    CUdeviceptr z0_r, z0_i;
    CUdeviceptr fn_r, fn_i, fn_ir;
    CUdeviceptr logits, dlogits;
    CUdeviceptr d_loss, d_pos_loss, d_gnorm;
    StepAct S[MAX_LOOP_K];
    /* Backward scratch buffers (reused across layers/steps) */
    CUdeviceptr dzr, dzi, dz0r, dz0i, tmpr, tmpi, tmpr2, tmpi2;
    CUdeviceptr dqr, dqi, dkr, dki, dvr, dvi, dqnr, dqni, dknr, dkni, dvnr, dvni, dpsir, dpsii;
    CUdeviceptr dv0r, dv0i;
    CUdeviceptr dloc_qrr, dloc_qri, dloc_krr, dloc_kri, loc_D;
    CUdeviceptr dyr, dyi, dynr, dyni, dctrl, dmag;
    CUdeviceptr dur, dui, dfr, dfi, dsr, dsi;
    /* Polar Muon scratch buffers (max_mat = max(D,F)^2 floats) */
    CUdeviceptr mu_xr, mu_xi, mu_xnr, mu_xni, mu_ar, mu_ai, mu_a2r, mu_a2i, mu_br, mu_bi;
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
               : ((cfg.mixer_mode >= 10) ? (cfg.use_house ? 2 * cfg.n_heads : cfg.n_heads) : 0));
    size_t EMA_CKB = (size_t)max_B * cfg.n_heads * n_ck * (EMA_M * hd_sz) * sizeof(float);
    size_t M_CKB   = (size_t)max_B * cfg.n_heads * n_ck * (cfg.use_holo == 2 ? (2 * hd_sz + 64) : (2 * hd_sz)) * sizeof(float);

    W->d_idx = gpu_alloc(BT * sizeof(int));
    W->d_tgt = gpu_alloc(BT * sizeof(int));
    W->z0_r  = gpu_alloc(BTD);
    W->fn_r  = gpu_alloc(BTD);
    W->fn_ir = gpu_alloc(BT * sizeof(float));
    if (cfg.is_cx) { W->z0_i = gpu_alloc(BTD); W->fn_i = gpu_alloc(BTD); }
    W->logits  = gpu_alloc(BT * VOCAB * sizeof(float));
    W->dlogits = gpu_alloc(BT * VOCAB * sizeof(float));
    W->d_loss  = gpu_alloc(sizeof(float));
    W->d_pos_loss = gpu_alloc((size_t)max_T * sizeof(float));
    W->d_gnorm = gpu_alloc(sizeof(float));

    for (int k = 0; k < max_K; k++) {
        StepAct *a = &W->S[k];
        a->in_r = gpu_alloc(BTD); a->n1_r = gpu_alloc(BTD); a->ir1 = gpu_alloc(BT * sizeof(float));
        a->qr = gpu_alloc(BTD); a->kr = gpu_alloc(BTD); a->vr = gpu_alloc(BTD);
        a->qnr = gpu_alloc(BTD); a->knr = gpu_alloc(BTD);
        a->qir = gpu_alloc(BTH); a->kir = gpu_alloc(BTH);
        a->yr = gpu_alloc(BTD); a->ynr = gpu_alloc(BTD); a->yir = gpu_alloc(BTH);
        a->mid_r = gpu_alloc(BTD); a->n2_r = gpu_alloc(BTD); a->ir2 = gpu_alloc(BT * sizeof(float));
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
        }
        if (cfg.is_cx) {
            a->in_i = gpu_alloc(BTD); a->n1_i = gpu_alloc(BTD);
            a->qi = gpu_alloc(BTD); a->ki = gpu_alloc(BTD); a->vi = gpu_alloc(BTD);
            a->qni = gpu_alloc(BTD); a->kni = gpu_alloc(BTD);
            a->yi = gpu_alloc(BTD); a->yni = gpu_alloc(BTD);
            a->mid_i = gpu_alloc(BTD); a->n2_i = gpu_alloc(BTD);
            a->u_i = gpu_alloc(BTF); a->v_i = gpu_alloc(BTF); a->s_i = gpu_alloc(BTF);
            if (cfg.mixer_mode != 0) a->ckpt_i = gpu_alloc(CKB);
        }
        if (cfg.looped) {
            a->pre_ret_r = gpu_alloc(BTD);
            if (cfg.is_cx) a->pre_ret_i = gpu_alloc(BTD);
            a->ret_ir = gpu_alloc(BT * sizeof(float));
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
    if (cfg.use_loc_boltz) {
        W->dloc_qrr = gpu_alloc(BTD); W->dloc_qri = gpu_alloc(BTD);
        W->dloc_krr = gpu_alloc(BTD); W->dloc_kri = gpu_alloc(BTD);
        W->loc_D    = gpu_alloc(BTH);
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
}

static void ws_free(Workspace *W) {
    #define FR(x) do { if (x) G.cuMemFree(x); } while (0)
    FR(W->d_idx); FR(W->d_tgt); FR(W->z0_r); FR(W->z0_i);
    FR(W->fn_r); FR(W->fn_i); FR(W->fn_ir);
    FR(W->logits); FR(W->dlogits); FR(W->d_loss); FR(W->d_pos_loss); FR(W->d_gnorm);
    for (int k = 0; k < W->max_K; k++) {
        StepAct *a = &W->S[k];
        FR(a->in_r); FR(a->in_i); FR(a->n1_r); FR(a->n1_i); FR(a->ir1);
        FR(a->c1_r); FR(a->c1_i);
        FR(a->qr); FR(a->qi); FR(a->kr); FR(a->ki); FR(a->vr); FR(a->vi);
        FR(a->qnr); FR(a->qni); FR(a->knr); FR(a->kni); FR(a->vnr); FR(a->vni);
        FR(a->qir); FR(a->kir); FR(a->vir); FR(a->psi_r); FR(a->psi_i);
        FR(a->ctrl); FR(a->mag); FR(a->ckpt_r); FR(a->ckpt_i);
        FR(a->ema_ckpt_r); FR(a->ema_ckpt_i); FR(a->m_ckpt);
        FR(a->loc_qrr); FR(a->loc_qri); FR(a->loc_krr); FR(a->loc_kri);
        FR(a->loc_yr); FR(a->loc_yi); FR(a->loc_lse);
        FR(a->yr); FR(a->yi); FR(a->lse); FR(a->D_attn);
        FR(a->ynr); FR(a->yni); FR(a->yir);
        FR(a->mid_r); FR(a->mid_i); FR(a->n2_r); FR(a->n2_i); FR(a->ir2);
        FR(a->u_r); FR(a->u_i); FR(a->v_r); FR(a->v_i); FR(a->s_r); FR(a->s_i);
        FR(a->pre_ret_r); FR(a->pre_ret_i); FR(a->ret_ir);
    }
    FR(W->dzr); FR(W->dzi); FR(W->dz0r); FR(W->dz0i); FR(W->tmpr); FR(W->tmpi); FR(W->tmpr2); FR(W->tmpi2);
    FR(W->dqr); FR(W->dqi); FR(W->dkr); FR(W->dki); FR(W->dvr); FR(W->dvi);
    FR(W->dqnr); FR(W->dqni); FR(W->dknr); FR(W->dkni); FR(W->dvnr); FR(W->dvni); FR(W->dpsir); FR(W->dpsii);
    FR(W->dv0r); FR(W->dv0i);
    FR(W->dloc_qrr); FR(W->dloc_qri); FR(W->dloc_krr); FR(W->dloc_kri); FR(W->loc_D);
    FR(W->dyr); FR(W->dyi); FR(W->dynr); FR(W->dyni); FR(W->dctrl); FR(W->dmag);
    FR(W->dur); FR(W->dui); FR(W->dfr); FR(W->dfi); FR(W->dsr); FR(W->dsi);
    FR(W->mu_xr); FR(W->mu_xi); FR(W->mu_xnr); FR(W->mu_xni);
    FR(W->mu_ar); FR(W->mu_ai); FR(W->mu_a2r); FR(W->mu_a2i); FR(W->mu_br); FR(W->mu_bi);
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

static void model_forward_kick(Model *M, Workspace *W, int B, int T, int K_steps, int save_ckpt,
                               float *step_diff_out /* optional array[K_steps] */, float kick_std) {
    ModelCfg cfg = M->cfg;
    int BT = B * T, D = cfg.dim, H = cfg.n_heads, F = cfg.ffn_dim;
    int norm_blk = (D <= 128) ? 128 : 256;

    /* 1. Embedding */
    if (!cfg.is_cx) {
        CUdeviceptr er = ptr_off(M->p, M->emb_r);
        void *a[] = {&W->d_idx, &er, &W->z0_r, &BT, &D};
        launch_grid(K.embed_real_fwd, BT, 1, D, a);
    } else {
        CUdeviceptr er = ptr_off(M->p, M->emb_r), ei = ptr_off(M->p, M->emb_i);
        void *a[] = {&W->d_idx, &er, &ei, &W->z0_r, &W->z0_i, &BT, &D};
        launch_grid(K.embed_cx_fwd, BT, 1, D, a);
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
        CU_CHK(G.cuMemcpyDtoD(W->fn_r, W->z0_r, (size_t)nBTD * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(W->fn_i, W->z0_i, (size_t)nBTD * sizeof(float)));
        float one = 1.0f;
        void *ak1[] = {&W->fn_r, &W->tmpr, &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, ak1);
        void *ak2[] = {&W->fn_i, &W->tmpi, &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, ak2);
        cur_r = W->fn_r; cur_i = W->fn_i;
    }

    /* 2. Layer / Loop steps */
    for (int k = 0; k < K_steps; k++) {
        int l = cfg.looped ? 0 : k;
        LayerOff *o = &M->L[l];
        StepAct *s = &W->S[k];

        CU_CHK(G.cuMemcpyDtoD(s->in_r, cur_r, (size_t)BT * D * sizeof(float)));
        if (cfg.is_cx) CU_CHK(G.cuMemcpyDtoD(s->in_i, cur_i, (size_t)BT * D * sizeof(float)));

        /* Norm 1 */
        CUdeviceptr nw1 = ptr_off(M->p, o->norm1);
        if (!cfg.is_cx) {
            void *a[] = {&s->in_r, &nw1, &s->n1_r, &s->ir1, &BT, &D};
            launch_grid(K.rmsnorm_fwd, BT, 1, norm_blk, a);
        } else {
            void *a[] = {&s->in_r, &s->in_i, &nw1, &s->n1_r, &s->n1_i, &s->ir1, &BT, &D};
            launch_grid(K.cx_rmsnorm_fwd, BT, 1, norm_blk, a);
        }

        /* Optional 4-tap or 8-tap U(1)-equivariant complex causal wave-conv */
        CUdeviceptr m1r = s->n1_r, m1i = s->n1_i;
        if (cfg.use_conv4 && cfg.is_cx) {
            CUdeviceptr cr = ptr_off(M->p, o->conv_r), ci = ptr_off(M->p, o->conv_i);
            void *ac[] = {&s->n1_r, &s->n1_i, &cr, &ci, &s->c1_r, &s->c1_i, &B, &T, &D};
            launch1d(cfg.use_conv4 == 8 ? K.cx_conv8_fwd : K.cx_conv4_fwd, BT * D, 256, ac);
            m1r = s->c1_r; m1i = s->c1_i;
        }

        /* Q, K, V projections */
        if (!cfg.is_cx) {
            gpu_gemm(0, 1, BT, D, D, 1.0f, m1r, ptr_off(M->p, o->wqr), 0.0f, s->qr);
            gpu_gemm(0, 1, BT, D, D, 1.0f, m1r, ptr_off(M->p, o->wkr), 0.0f, s->kr);
            gpu_gemm(0, 1, BT, D, D, 1.0f, m1r, ptr_off(M->p, o->wvr), 0.0f, s->vr);
        } else {
            gpu_cx_linear_fwd(BT, D, D, m1r, m1i, ptr_off(M->p, o->wqr), ptr_off(M->p, o->wqi), s->qr, s->qi);
            gpu_cx_linear_fwd(BT, D, D, m1r, m1i, ptr_off(M->p, o->wkr), ptr_off(M->p, o->wki), s->kr, s->ki);
            gpu_cx_linear_fwd(BT, D, D, m1r, m1i, ptr_off(M->p, o->wvr), ptr_off(M->p, o->wvi), s->vr, s->vi);
            if (cfg.use_v0_skip && k >= 1) {
                CUdeviceptr vlam = ptr_off(M->p, o->vlam);
                int nV = BT * D;
                void *av0[] = {&W->S[0].vr, &W->S[0].vi, &s->vr, &s->vi, &vlam, &nV};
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
            if (is_r32 && cfg.use_sharp) {
                CUdeviceptr qs = ptr_off(M->p, o->q_sharp), ks = ptr_off(M->p, o->k_sharp);
                void *aq[] = {&s->qr, &s->qi, &qs, &s->qnr, &s->qni, &s->qir, &BT, &H};
                void *ak[] = {&s->kr, &s->ki, &ks, &s->knr, &s->kni, &s->kir, &BT, &H};
                launch_grid(K.cx_head32_sharp_unitnorm_fwd, BTH, 1, DH32, aq);
                launch_grid(K.cx_head32_sharp_unitnorm_fwd, BTH, 1, DH32, ak);
            } else {
                void *aq[] = {&s->qr, &s->qi, &s->qnr, &s->qni, &s->qir, &BT, &H};
                void *ak[] = {&s->kr, &s->ki, &s->knr, &s->kni, &s->kir, &BT, &H};
                launch_grid(is_r32 ? K.cx_head32_unitnorm_fwd : K.cx_head_unitnorm_fwd, BTH, 1, is_r32 ? DH32 : DH, aq);
                launch_grid(is_r32 ? K.cx_head32_unitnorm_fwd : K.cx_head_unitnorm_fwd, BTH, 1, is_r32 ? DH32 : DH, ak);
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
                void *av[] = {&s->vr, &s->vi, &s->vnr, &s->vni, &s->vir, &BT, &H};
                launch_grid(is_r32 ? K.cx_head32_unitnorm_fwd : K.cx_head_unitnorm_fwd, BTH, 1, is_r32 ? DH32 : DH, av);
                /* Write-gate s_t (+ optional Householder reflection gate beta_t) */
                int nctrl = cfg.use_house ? (2 * H) : H;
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
                void *ao[] = {&q_use_r, &q_use_i, &s->knr, &s->kni, &s->vnr, &s->vni,
                              &Rr, &Ri, &s->ctrl, &s->yr, &s->yi, &ckr, &cki, &B, &T, &H, &use_rot};
                CUfunction fn_ortho_f = is_r32 ? (cfg.use_house ? K.loxo_ortho_r32_house_fwd : K.loxo_ortho_r32_fwd) : K.loxo_ortho_fwd;
                PROF_SYNC(0, launch_grid(fn_ortho_f, B, H, 256, ao));

                if (cfg.use_ema) {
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
                    void *arot[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &lom,
                                    &s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &B, &T, &H};
                    PROF_SYNC(3, launch1d(K.cx_loc_rot32_fwd, BT * D, 256, arot));
                    void *alb[] = {&s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &s->vnr, &s->vni,
                                   &lbe, &lga, &lgn, &s->yr, &s->yi, &s->loc_yr, &s->loc_yi, &s->loc_lse, &B, &T, &H};
                    PROF_SYNC(4, launch_grid(K.cx_loc_boltz32_fwd, B * ((T + 7) / 8), H, 256, alb));
                }
            }
            CUdeviceptr hn = ptr_off(M->p, o->head_norm);
            void *ah[] = {&s->yr, &s->yi, &hn, &s->ynr, &s->yni, &s->yir, &BT, &H};
            launch_grid(is_r32 ? K.cx_head32_rmsnorm_fwd : K.cx_head_rmsnorm_fwd, BTH, 1, is_r32 ? DH32 : DH, ah);
            gpu_cx_linear_fwd(BT, D, D, s->ynr, s->yni, ptr_off(M->p, o->wor), ptr_off(M->p, o->woi), W->tmpr, W->tmpi);
        }

        /* Residual 1: mid = in + h_step * tmp */
        int nBTD = BT * D;
        CU_CHK(G.cuMemcpyDtoD(s->mid_r, s->in_r, (size_t)nBTD * sizeof(float)));
        void *ar1[] = {&s->mid_r, &W->tmpr, &h_step, &nBTD};
        launch1d(K.add_scaled_vec, nBTD, 256, ar1);
        if (cfg.is_cx) {
            CU_CHK(G.cuMemcpyDtoD(s->mid_i, s->in_i, (size_t)nBTD * sizeof(float)));
            void *ai1[] = {&s->mid_i, &W->tmpi, &h_step, &nBTD};
            launch1d(K.add_scaled_vec, nBTD, 256, ai1);
        }

        /* Norm 2 */
        CUdeviceptr nw2 = ptr_off(M->p, o->norm2);
        if (!cfg.is_cx) {
            void *a[] = {&s->mid_r, &nw2, &s->n2_r, &s->ir2, &BT, &D};
            launch_grid(K.rmsnorm_fwd, BT, 1, norm_blk, a);
        } else {
            void *a[] = {&s->mid_r, &s->mid_i, &nw2, &s->n2_r, &s->n2_i, &s->ir2, &BT, &D};
            launch_grid(K.cx_rmsnorm_fwd, BT, 1, norm_blk, a);
        }

        /* FFN */
        int nBTF = BT * F;
        if (!cfg.is_cx) {
            gpu_gemm(0, 1, BT, F, D, 1.0f, s->n2_r, ptr_off(M->p, o->w1r), 0.0f, s->u_r);
            gpu_gemm(0, 1, BT, F, D, 1.0f, s->n2_r, ptr_off(M->p, o->w2r), 0.0f, s->v_r);
            void *as[] = {&s->u_r, &s->v_r, &s->s_r, &nBTF};
            launch1d(K.swiglu_fwd, nBTF, 256, as);
            gpu_gemm(0, 1, BT, D, F, 1.0f, s->s_r, ptr_off(M->p, o->w3r), 0.0f, W->tmpr);
        } else {
            gpu_cx_linear_fwd(BT, F, D, s->n2_r, s->n2_i, ptr_off(M->p, o->w1r), ptr_off(M->p, o->w1i), s->u_r, s->u_i);
            gpu_cx_linear_fwd(BT, F, D, s->n2_r, s->n2_i, ptr_off(M->p, o->w2r), ptr_off(M->p, o->w2i), s->v_r, s->v_i);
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

    /* 3. Final norm + tied readout: logits = Re<e_b | psi> */
    CUdeviceptr nf = ptr_off(M->p, M->norm_f);
    if (!cfg.is_cx) {
        /* Copy final state to tmpr2 so norm_f reads from tmpr2 -> fn_r */
        CU_CHK(G.cuMemcpyDtoD(W->tmpr2, cur_r, (size_t)BT * D * sizeof(float)));
        void *a[] = {&W->tmpr2, &nf, &W->fn_r, &W->fn_ir, &BT, &D};
        launch_grid(K.rmsnorm_fwd, BT, 1, norm_blk, a);
        gpu_gemm(0, 1, BT, VOCAB, D, 1.0f, W->fn_r, ptr_off(M->p, M->emb_r), 0.0f, W->logits);
    } else {
        CU_CHK(G.cuMemcpyDtoD(W->tmpr2, cur_r, (size_t)BT * D * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(W->tmpi2, cur_i, (size_t)BT * D * sizeof(float)));
        void *a[] = {&W->tmpr2, &W->tmpi2, &nf, &W->fn_r, &W->fn_i, &W->fn_ir, &BT, &D};
        launch_grid(K.cx_rmsnorm_fwd, BT, 1, norm_blk, a);
        /* Re<e_b | psi> = fn_r @ emb_r^T + fn_i @ emb_i^T */
        gpu_gemm(0, 1, BT, VOCAB, D, 1.0f, W->fn_r, ptr_off(M->p, M->emb_r), 0.0f, W->logits);
        gpu_gemm(0, 1, BT, VOCAB, D, 1.0f, W->fn_i, ptr_off(M->p, M->emb_i), 1.0f, W->logits);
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
    float inv_cnt = (valid_tokens > 0) ? (1.0f / (float)((double)valid_tokens * (double)grad_accum)) : 0.0f;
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

    /* 2. Backward through tied readout + final norm_f */
    CUdeviceptr nf = ptr_off(M->p, M->norm_f), dnf = ptr_off(M->g, M->norm_f);
    gpu_zero(W->dzr, (size_t)nBTD);
    if (cfg.is_cx) gpu_zero(W->dzi, (size_t)nBTD);

    if (!cfg.is_cx) {
        /* logits = fn_r @ emb_r^T -> dfn_r = dlogits @ emb_r; demb_r += dlogits^T @ fn_r */
        gpu_gemm(0, 0, BT, D, VOCAB, 1.0f, W->dlogits, ptr_off(M->p, M->emb_r), 0.0f, W->tmpr);
        gpu_gemm(1, 0, VOCAB, D, BT, 1.0f, W->dlogits, W->fn_r, 1.0f, ptr_off(M->g, M->emb_r));
        void *an[] = {&W->tmpr2, &nf, &W->fn_ir, &W->tmpr, &W->dzr, &dnf, &BT, &D};
        launch_grid(K.rmsnorm_bwd, BT, 1, norm_blk, an);
    } else {
        gpu_gemm(0, 0, BT, D, VOCAB, 1.0f, W->dlogits, ptr_off(M->p, M->emb_r), 0.0f, W->tmpr);
        gpu_gemm(0, 0, BT, D, VOCAB, 1.0f, W->dlogits, ptr_off(M->p, M->emb_i), 0.0f, W->tmpi);
        gpu_gemm(1, 0, VOCAB, D, BT, 1.0f, W->dlogits, W->fn_r, 1.0f, ptr_off(M->g, M->emb_r));
        gpu_gemm(1, 0, VOCAB, D, BT, 1.0f, W->dlogits, W->fn_i, 1.0f, ptr_off(M->g, M->emb_i));
        void *an[] = {&W->tmpr2, &W->tmpi2, &nf, &W->fn_ir, &W->tmpr, &W->tmpi, &W->dzr, &W->dzi, &dnf, &BT, &D};
        launch_grid(K.cx_rmsnorm_bwd, BT, 1, norm_blk, an);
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
        contract_scale = contract_mu / (float)(2 * nBTD);
        void *gr[] = {&W->dzr, &W->fn_r, &contract_scale, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, gr);
        void *gi[] = {&W->dzi, &W->fn_i, &contract_scale, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, gi);
    }

    float h_step = 1.0f, h_inj = 0.0f;
    if (cfg.looped) {
        CU_CHK(G.cuMemcpyDtoH(&h_step, ptr_off(M->p, M->step_h), sizeof(float)));
        CU_CHK(G.cuMemcpyDtoH(&h_inj,  ptr_off(M->p, M->inj_alpha), sizeof(float)));
        gpu_zero(W->dz0r, (size_t)nBTD);
        if (cfg.is_cx) gpu_zero(W->dz0i, (size_t)nBTD);
    }

    /* 3. Reverse through layers / loop steps */
    for (int k = K_steps - 1; k >= 0; k--) {
        int l = cfg.looped ? 0 : k;
        LayerOff *o = &M->L[l];
        StepAct *s = &W->S[k];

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
            gpu_cx_linear_bwd(BT, D, F, s->s_r, s->s_i, ptr_off(M->p, o->w3r), ptr_off(M->p, o->w3i),
                              W->tmpr, W->tmpi, W->dsr, W->dsi, 0.0f, ptr_off(M->g, o->w3r), ptr_off(M->g, o->w3i));
            if (cfg.use_split_glu) {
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
            gpu_cx_linear_bwd(BT, F, D, s->n2_r, s->n2_i, ptr_off(M->p, o->w1r), ptr_off(M->p, o->w1i),
                              W->dur, W->dui, W->tmpr, W->tmpi, 0.0f, ptr_off(M->g, o->w1r), ptr_off(M->g, o->w1i));
            gpu_cx_linear_bwd(BT, F, D, s->n2_r, s->n2_i, ptr_off(M->p, o->w2r), ptr_off(M->p, o->w2i),
                              W->dfr, W->dfi, W->tmpr, W->tmpi, 1.0f, ptr_off(M->g, o->w2r), ptr_off(M->g, o->w2i));
            CUdeviceptr nw2 = ptr_off(M->p, o->norm2), dnw2 = ptr_off(M->g, o->norm2);
            void *an2[] = {&s->mid_r, &s->mid_i, &nw2, &s->ir2, &W->tmpr, &W->tmpi, &W->dzr, &W->dzi, &dnw2, &BT, &D};
            launch_grid(K.cx_rmsnorm_bwd, BT, 1, norm_blk, an2);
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

        /* Mixer backward: scale incoming dz by h_step into tmpr/tmpi */
        if (h_step != 1.0f) {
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
            /* Complex output proj + head RMSNorm bwd */
            int is_r32 = (cfg.mixer_mode == 9 || cfg.mixer_mode == 14);
            gpu_cx_linear_bwd(BT, D, D, s->ynr, s->yni, ptr_off(M->p, o->wor), ptr_off(M->p, o->woi),
                              W->tmpr, W->tmpi, W->dynr, W->dyni, 0.0f, ptr_off(M->g, o->wor), ptr_off(M->g, o->woi));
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
                void *ao[] = {&q_use_r, &q_use_i, &s->knr, &s->kni, &s->vnr, &s->vni,
                              &Rr, &Ri, &s->ctrl, &W->dyr, &W->dyi, &s->ckpt_r, &s->ckpt_i,
                              &dq_out_r, &dq_out_i, &W->dknr, &W->dkni, &W->dvnr, &W->dvni,
                              &dRr, &dRi, &W->dctrl, &B, &T, &H, &use_rot};
                CUfunction fn_ortho_b = is_r32 ? (cfg.use_house ? K.loxo_ortho_r32_house_bwd : K.loxo_ortho_r32_bwd) : K.loxo_ortho_bwd;
                PROF_SYNC(5, launch_grid(fn_ortho_b, B, H, 256, ao));

                if (cfg.use_geo) {
                    CUdeviceptr gp = ptr_off(M->p, o->geo_pole), gg = ptr_off(M->p, o->geo_gamma);
                    CUdeviceptr dgp = ptr_off(M->g, o->geo_pole), dgg = ptr_off(M->g, o->geo_gamma);
                    void *ag[] = {&s->qnr, &s->qni, &gp, &gg, &W->dpsir, &W->dpsii,
                                  &W->dqnr, &W->dqni, &dgp, &dgg, &BT, &H};
                    launch_grid(is_r32 ? K.geodesic_exp64_bwd : K.geodesic_exp_bwd, BTH, 1, 32, ag);
                }
                if (cfg.use_ema) {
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
                    void *bq[] = {&s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &s->vnr, &s->vni,
                                  &s->loc_yr, &s->loc_yi, &s->loc_lse, &lbe, &lga, &lgn, &W->dyr, &W->dyi,
                                  &W->dloc_qrr, &W->dloc_qri, &W->loc_D, &dlbe, &dlga, &dlgn, &B, &T, &H};
                    PROF_SYNC(8, launch_grid(K.cx_loc_boltz32_bwd_q, B * ((T + 7) / 8), H, 256, bq));
                    void *bkv[] = {&s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &s->vnr, &s->vni,
                                   &s->loc_lse, &W->loc_D, &lbe, &lga, &lgn, &W->dyr, &W->dyi,
                                   &W->dloc_krr, &W->dloc_kri, &W->dvnr, &W->dvni, &B, &T, &H};
                    PROF_SYNC(9, launch_grid(K.cx_loc_boltz32_bwd_kv, B * ((T + 7) / 8), H, 256, bkv));
                    void *brot[] = {&s->loc_qrr, &s->loc_qri, &s->loc_krr, &s->loc_kri, &lom,
                                    &W->dloc_qrr, &W->dloc_qri, &W->dloc_krr, &W->dloc_kri,
                                    &W->dqnr, &W->dqni, &W->dknr, &W->dkni, &dlom, &B, &T, &H};
                    PROF_SYNC(10, launch1d(K.cx_loc_rot32_bwd, BT * D, 256, brot));
                }
                /* Unit-norm V backward -> dvr, dvi */
                void *uv[] = {&s->vnr, &s->vni, &s->vir, &W->dvnr, &W->dvni, &W->dvr, &W->dvi, &BT, &H};
                launch_grid(is_r32 ? K.cx_head32_unitnorm_bwd : K.cx_head_unitnorm_bwd, BTH, 1, is_r32 ? DH32 : DH, uv);
                if (cfg.use_v0_skip && k >= 1) {
                    CUdeviceptr vlam = ptr_off(M->p, o->vlam), dvlam = ptr_off(M->g, o->vlam);
                    void *av0b[] = {&W->S[0].vr, &W->S[0].vi, &s->vr, &s->vi, &vlam,
                                    &W->dvr, &W->dvi, &W->dv0r, &W->dv0i, &dvlam, &nBTD};
                    launch1d(K.v0_blend_bwd, nBTD, 256, av0b);
                } else if (cfg.use_v0_skip && k == 0) {
                    float one = 1.0f;
                    void *ar[] = {&W->dvr, &W->dv0r, &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, ar);
                    void *ai[] = {&W->dvi, &W->dv0i, &one, &nBTD}; launch1d(K.add_scaled_vec, nBTD, 256, ai);
                }
            }

            /* Q/K complex unit-norm bwd (optional Spinor Sharpness) */
            if (is_r32 && cfg.use_sharp) {
                CUdeviceptr qs = ptr_off(M->p, o->q_sharp), dqs = ptr_off(M->g, o->q_sharp);
                CUdeviceptr ks = ptr_off(M->p, o->k_sharp), dks = ptr_off(M->g, o->k_sharp);
                void *uq[] = {&s->qr, &s->qi, &qs, &s->qnr, &s->qni, &s->qir, &W->dqnr, &W->dqni, &W->dqr, &W->dqi, &dqs, &BT, &H};
                void *uk[] = {&s->kr, &s->ki, &ks, &s->knr, &s->kni, &s->kir, &W->dknr, &W->dkni, &W->dkr, &W->dki, &dks, &BT, &H};
                launch_grid(K.cx_head32_sharp_unitnorm_bwd, BTH, 1, DH32, uq);
                launch_grid(K.cx_head32_sharp_unitnorm_bwd, BTH, 1, DH32, uk);
            } else {
                void *uq[] = {&s->qnr, &s->qni, &s->qir, &W->dqnr, &W->dqni, &W->dqr, &W->dqi, &BT, &H};
                void *uk[] = {&s->knr, &s->kni, &s->kir, &W->dknr, &W->dkni, &W->dkr, &W->dki, &BT, &H};
                launch_grid(is_r32 ? K.cx_head32_unitnorm_bwd : K.cx_head_unitnorm_bwd, BTH, 1, is_r32 ? DH32 : DH, uq);
                launch_grid(is_r32 ? K.cx_head32_unitnorm_bwd : K.cx_head_unitnorm_bwd, BTH, 1, is_r32 ? DH32 : DH, uk);
            }

            CUdeviceptr m1r = cfg.use_conv4 ? s->c1_r : s->n1_r;
            CUdeviceptr m1i = cfg.use_conv4 ? s->c1_i : s->n1_i;

            /* Q, K, V complex linear bwd -> tmpr, tmpi (dm1) */
            gpu_cx_linear_bwd(BT, D, D, m1r, m1i, ptr_off(M->p, o->wqr), ptr_off(M->p, o->wqi),
                              W->dqr, W->dqi, W->tmpr, W->tmpi, 0.0f, ptr_off(M->g, o->wqr), ptr_off(M->g, o->wqi));
            gpu_cx_linear_bwd(BT, D, D, m1r, m1i, ptr_off(M->p, o->wkr), ptr_off(M->p, o->wki),
                              W->dkr, W->dki, W->tmpr, W->tmpi, 1.0f, ptr_off(M->g, o->wkr), ptr_off(M->g, o->wki));
            gpu_cx_linear_bwd(BT, D, D, m1r, m1i, ptr_off(M->p, o->wvr), ptr_off(M->p, o->wvi),
                              W->dvr, W->dvi, W->tmpr, W->tmpi, 1.0f, ptr_off(M->g, o->wvr), ptr_off(M->g, o->wvi));

            /* Delta / dyn / ortho ctrl branch backprop into dm1 (tmpr, tmpi) and ctrl_w, ctrl_b */
            if (cfg.mixer_mode == 6 || cfg.mixer_mode == 7 || cfg.mixer_mode == 8 || cfg.mixer_mode >= 10) {
                int Cc = (cfg.mixer_mode == 8) ? (7 * H) : ((cfg.mixer_mode >= 10) ? (cfg.use_house ? 2 * H : H) : (3 * H));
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

            /* Optional 4-tap or 8-tap complex causal wave-conv backward */
            CUdeviceptr dn1r = W->tmpr, dn1i = W->tmpi;
            if (cfg.use_conv4) {
                CUdeviceptr cr = ptr_off(M->p, o->conv_r), ci = ptr_off(M->p, o->conv_i);
                CUdeviceptr dcr = ptr_off(M->g, o->conv_r), dci = ptr_off(M->g, o->conv_i);
                void *ac[] = {&s->n1_r, &s->n1_i, &cr, &ci, &W->tmpr, &W->tmpi, &W->dqr, &W->dqi, &dcr, &dci, &B, &T, &D};
                launch1d(cfg.use_conv4 == 8 ? K.cx_conv8_bwd : K.cx_conv4_bwd, nBTD, 256, ac);
                dn1r = W->dqr; dn1i = W->dqi;
            }

            /* Norm 1 bwd accumulates into dzr, dzi */
            CUdeviceptr nw1 = ptr_off(M->p, o->norm1), dnw1 = ptr_off(M->g, o->norm1);
            void *an1[] = {&s->in_r, &s->in_i, &nw1, &s->ir1, &dn1r, &dn1i, &W->dzr, &W->dzi, &dnw1, &BT, &D};
            launch_grid(K.cx_rmsnorm_bwd, BT, 1, norm_blk, an1);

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

static void model_adamw_step(Model *M, Workspace *W, float lr, float wd, int step) {
    int n = (int)M->n_params;
    gpu_zero(W->d_gnorm, 1);
    void *ag[] = {&M->g, &M->g, &W->d_gnorm, &n};
    launch_grid(K.dot_reduce_partial, 128, 1, 256, ag);
    float gnorm2 = 0.0f;
    CU_CHK(G.cuMemcpyDtoH(&gnorm2, W->d_gnorm, sizeof(float)));
    float gnorm = sqrtf(gnorm2);
    float gscale = (gnorm > 1.0f) ? (1.0f / gnorm) : 1.0f;

    float b1 = 0.9f, b2 = 0.95f;
    float bc1 = 1.0f - powf(b1, (float)step);
    float bc2 = 1.0f - powf(b2, (float)step);
    void *aa[] = {&M->p, &M->g, &M->m, &M->v, &lr, &wd, &b1, &b2, &bc1, &bc2, &gscale, &n};
    launch1d(K.adamw_step, n, 256, aa);
}

static void muon_polar_real(Workspace *W, CUdeviceptr wp, CUdeviceptr wg, CUdeviceptr wm,
                            int R, int C, float mu, float gscale, float lr_m, float wd_m) {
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
    float scale = sqrtf(fmaxf(1.0f, (float)R / (float)C));
    void *au[] = {&wp, &xr, &lr_m, &wd_m, &scale, &n};
    launch1d(K.muon_apply_update, n, 256, au);
}

static void muon_polar_cx(Workspace *W, CUdeviceptr wpr, CUdeviceptr wpi,
                          CUdeviceptr wgr, CUdeviceptr wgi, CUdeviceptr wmr, CUdeviceptr wmi,
                          int R, int C, float mu, float gscale, float lr_m, float wd_m) {
    int n = R * C;
    CUdeviceptr xr = W->mu_xr, xi = W->mu_xi, xnr = W->mu_xnr, xni = W->mu_xni;
    CUdeviceptr ar = W->mu_ar, ai = W->mu_ai, a2r = W->mu_a2r, a2i = W->mu_a2i, br = W->mu_br, bi = W->mu_bi;
    void *apr[] = {&wgr, &wmr, &xr, &mu, &gscale, &n}; launch1d(K.muon_nesterov_prep, n, 256, apr);
    void *api[] = {&wgi, &wmi, &xi, &mu, &gscale, &n}; launch1d(K.muon_nesterov_prep, n, 256, api);

    gpu_zero(W->d_gnorm, 1);
    void *adr[] = {&xr, &xr, &W->d_gnorm, &n}; launch_grid(K.dot_reduce_partial, 32, 1, 256, adr);
    void *adi[] = {&xi, &xi, &W->d_gnorm, &n}; launch_grid(K.dot_reduce_partial, 32, 1, 256, adi);
    float n2 = 0.0f;
    CU_CHK(G.cuMemcpyDtoH(&n2, W->d_gnorm, sizeof(float)));
    float invn = 1.0f / (sqrtf(n2) + 1e-7f);
    void *asr[] = {&xr, &xr, &invn, &n}; launch1d(K.scale_vec, n, 256, asr);
    void *asi[] = {&xi, &xi, &invn, &n}; launch1d(K.scale_vec, n, 256, asi);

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
    float scale = sqrtf(fmaxf(1.0f, (float)R / (float)C));
    void *aur[] = {&wpr, &xr, &lr_m, &wd_m, &scale, &n}; launch1d(K.muon_apply_update, n, 256, aur);
    void *aui[] = {&wpi, &xi, &lr_m, &wd_m, &scale, &n}; launch1d(K.muon_apply_update, n, 256, aui);
}

static void model_muon_step(Model *M, Workspace *W, float lr_adam, float lr_muon, float wd, int step) {
    int n = (int)M->n_params;
    gpu_zero(W->d_gnorm, 1);
    void *ag[] = {&M->g, &M->g, &W->d_gnorm, &n};
    launch_grid(K.dot_reduce_partial, 128, 1, 256, ag);
    float gnorm2 = 0.0f;
    CU_CHK(G.cuMemcpyDtoH(&gnorm2, W->d_gnorm, sizeof(float)));
    float gnorm = sqrtf(gnorm2);
    float gscale = (gnorm > 1.0f) ? (1.0f / gnorm) : 1.0f;

    /* 1. AdamW on all non-2D params (embeddings, norms, conv taps, rotors, Bessel, gates, biases) */
    float b1 = 0.9f, b2 = 0.95f;
    float bc1 = 1.0f - powf(b1, (float)step);
    float bc2 = 1.0f - powf(b2, (float)step);
    void *aa[] = {&M->p, &M->g, &M->m, &M->v, &M->muon_mask, &lr_adam, &wd, &b1, &b2, &bc1, &bc2, &gscale, &n};
    launch1d(K.adamw_step_masked, n, 256, aa);

    /* 2. Complex Unitary Polar Muon (or Real Stiefel Muon) on all 2D weight matrices */
    ModelCfg cfg = M->cfg;
    int D = cfg.dim, F = cfg.ffn_dim;
    float mu = 0.95f, wd_m = 0.01f;
    for (int l = 0; l < cfg.n_layers; l++) {
        LayerOff *o = &M->L[l];
        if (!cfg.is_cx) {
            #define MR(off, r, c) muon_polar_real(W, ptr_off(M->p, off), ptr_off(M->g, off), ptr_off(M->m, off), (r), (c), mu, gscale, lr_muon, wd_m)
            MR(o->wqr, D, D); MR(o->wkr, D, D); MR(o->wvr, D, D); MR(o->wor, D, D);
            MR(o->w1r, F, D); MR(o->w2r, F, D); MR(o->w3r, D, F);
            #undef MR
        } else {
            #define MC(or_, oi_, r, c) muon_polar_cx(W, ptr_off(M->p, or_), ptr_off(M->p, oi_), ptr_off(M->g, or_), ptr_off(M->g, oi_), ptr_off(M->m, or_), ptr_off(M->m, oi_), (r), (c), mu, gscale, lr_muon, wd_m)
            MC(o->wqr, o->wqi, D, D); MC(o->wkr, o->wki, D, D); MC(o->wvr, o->wvi, D, D); MC(o->wor, o->woi, D, D);
            MC(o->w1r, o->w1i, F, D); MC(o->w2r, o->w2i, F, D); MC(o->w3r, o->w3i, D, F);
            #undef MC
        }
    }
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

/* -------------------------------------------------------------------------
   Verification suite: causality, U(1) equivariance, T=1024, central finite-diff gradcheck
   ------------------------------------------------------------------------- */
static void run_verify(void) {
    /* Use strict IEEE fp32 GEMM (disable 10-bit TF32) for finite-difference gradcheck accuracy */
    BLAS_CHK(G.cublasSetMathMode(G.blas, 0));
    printf("=== Pure C + SM %d.%d PTX Verification & Finite-Diff Gradcheck ===\n", G.sm_major, G.sm_minor);
    printf("%-16s %9s %10s %10s %10s %10s\n", "Arm", "Params", "CausalErr", "U1EqErr", "MaxGradErr", "Finite1024");
    printf("------------------------------------------------------------------------\n");

    int B = 2, T = 24;
    int *hx = (int *)malloc((size_t)B * T * sizeof(int));
    int *hy = (int *)malloc((size_t)B * T * sizeof(int));
    Rng rng = {42};
    for (int i = 0; i < B * T; i++) {
        hx[i] = (int)(rng_u64(&rng) % VOCAB);
        hy[i] = (int)(rng_u64(&rng) % VOCAB);
    }

    int *hlong = (int *)malloc(1024 * sizeof(int));
    for (int i = 0; i < 1024; i++) hlong[i] = (int)(rng_u64(&rng) % VOCAB);

    for (int a = 0; a < ARM_COUNT; a++) {
        ModelCfg cfg = make_cfg((ArmKind)a, 3, 0);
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
        for (int b = 0; b < B; b++) for (int t = 12; t < T; t++) hx2[b * T + t] = (hx2[b * T + t] + 13) % VOCAB;
        CU_CHK(G.cuMemcpyHtoD(W.d_idx, hx2, (size_t)B * T * sizeof(int)));
        model_forward(&M, &W, B, T, cfg.default_K, 0, NULL);
        CU_CHK(G.cuMemcpyDtoH(lb, W.logits, (size_t)B * T * VOCAB * sizeof(float)));
        float causal_err = 0.0f;
        for (int b = 0; b < B; b++) for (int t = 0; t < 12; t++) for (int v = 0; v < VOCAB; v++) {
            float d = fabsf(la[(b * T + t) * VOCAB + v] - lb[(b * T + t) * VOCAB + v]);
            if (d > causal_err) causal_err = d;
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
        size_t probes[80];
        int np = 0;
        probes[np++] = M.emb_r + (size_t)hx[0] * cfg.dim + 3;
        if (cfg.is_cx) probes[np++] = M.emb_i + (size_t)hx[1] * cfg.dim + 5;
        probes[np++] = M.norm_f + 2;
        if (cfg.looped) { probes[np++] = M.step_h; probes[np++] = M.inj_alpha; }
        LayerOff *o = &M.L[0];
        probes[np++] = o->norm1 + 1; probes[np++] = o->norm2 + 2;
        if (cfg.use_conv4) { probes[np++] = o->conv_r + 1; probes[np++] = o->conv_i + 5; }
        probes[np++] = o->wqr + 7;   probes[np++] = o->wkr + 11;
        probes[np++] = o->wvr + 13;  probes[np++] = o->wor + 17;
        probes[np++] = o->w1r + 19;  probes[np++] = o->w2r + 23; probes[np++] = o->w3r + 29;
        if (cfg.is_cx) {
            probes[np++] = o->wqi + 5; probes[np++] = o->woi + 9;
            probes[np++] = o->w1i + 7;
            if (!cfg.use_split_glu) probes[np++] = o->gate_b + 3;
        }
        if (cfg.mixer_mode == 0) { probes[np++] = o->q_norm + 3; probes[np++] = o->k_norm + 4; }
        else { probes[np++] = o->head_norm + 5; }
        if ((cfg.mixer_mode == 2 || cfg.mixer_mode == 4) && !cfg.fixed_rg) probes[np++] = o->raw_gamma + 4;
        if ((cfg.mixer_mode == 3 || cfg.mixer_mode == 4) && !cfg.fixed_rg) probes[np++] = o->omega + 4;
        if (cfg.mixer_mode == 5 || cfg.mixer_mode == 7 || cfg.mixer_mode == 8 || cfg.mixer_mode == 9
            || (cfg.mixer_mode >= 10 && cfg.ortho_rot > 0)) {
            int r_h = (cfg.ortho_rot == 2) ? (cfg.n_heads - 1) : 0;
            int P = (cfg.mixer_mode == 9 || cfg.mixer_mode == 14) ? (DH32 / 2) : (DH / 2);
            probes[np++] = o->raw_gamma + (size_t)r_h * P + 2;
            probes[np++] = o->omega + ((size_t)r_h * P + 1) * 3 + 2;
            probes[np++] = o->eta + ((size_t)r_h * P + 2) * 3 + 1;
        }
        if (cfg.mixer_mode == 6 || cfg.mixer_mode == 7) {
            probes[np++] = o->ctrl_w + 11;
            probes[np++] = o->ctrl_b + 1;
            probes[np++] = o->ctrl_b + cfg.n_heads + 1;
            probes[np++] = o->ctrl_b + 2 * cfg.n_heads + 1;
        } else if (cfg.mixer_mode == 8) {
            probes[np++] = o->ctrl_w + 11;
            probes[np++] = o->ctrl_b + 1;
            probes[np++] = o->ctrl_b + 4;
            probes[np++] = o->ctrl_b + 6;
        } else if (cfg.mixer_mode >= 10) {
            probes[np++] = o->ctrl_w + 11;
            if (cfg.phase_gate) probes[np++] = o->ctrl_wi + 13;
            probes[np++] = o->ctrl_b + 1;
            if (cfg.use_house) probes[np++] = o->ctrl_b + cfg.n_heads + 1;
        }
        if (cfg.use_sharp) {
            probes[np++] = o->q_sharp + 1;
            probes[np++] = o->k_sharp + 1;
        }
        if (cfg.use_ema || cfg.use_holo) {
            probes[np++] = o->ema_zr + 19;
            probes[np++] = o->ema_zi + 23;
        }
        if (cfg.use_ema) {
            probes[np++] = o->ema_alpha + 3;
            probes[np++] = o->ema_beta + 1;
            probes[np++] = o->ema_gain + 1;
        }
        if (cfg.use_geo) {
            probes[np++] = o->geo_pole + 7;
            probes[np++] = o->geo_gamma + 1;
        }
        if (cfg.use_holo) {
            probes[np++] = o->bessel_c + 13;
            probes[np++] = o->bessel_r + 17;
            if (cfg.use_holo == 2) probes[np++] = o->bessel_cgain + 1;
            probes[np++] = o->s_pole + 9;
            probes[np++] = o->holo_gain + 1;
        }
        if (cfg.use_v0_skip && cfg.n_layers >= 2) {
            probes[np++] = M.L[1].vlam;
        }
        if (cfg.use_loc_boltz) {
            probes[np++] = o->loc_omega + 7;
            probes[np++] = o->loc_beta + 1;
            probes[np++] = o->loc_gamma + 1;
            probes[np++] = o->loc_gain + 1;
        }

        float max_gerr = 0.0f;
        const float eps = 2e-3f;
        float *hlog_fd = (float *)malloc((size_t)B * T * VOCAB * sizeof(float));
        int nBTD_v = B * T * cfg.dim;
        float *hfr = v_mu > 0.0f ? (float *)malloc((size_t)nBTD_v * sizeof(float)) : NULL;
        float *hfi = v_mu > 0.0f ? (float *)malloc((size_t)nBTD_v * sizeof(float)) : NULL;
        float *hir = v_mu > 0.0f ? (float *)malloc((size_t)nBTD_v * sizeof(float)) : NULL;
        float *hii = v_mu > 0.0f ? (float *)malloc((size_t)nBTD_v * sizeof(float)) : NULL;
        for (int pi = 0; pi < np; pi++) {
            size_t idx = probes[pi];
            float orig = hp[idx];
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
            }
            CU_CHK(G.cuMemcpyHtoD(ptr_off(M.p, idx), &orig, sizeof(float)));

            float fd = (float)((losses[0] - losses[1]) / (2.0 * (double)eps));
            float an = hg[idx];
            float denom = fmaxf(fmaxf(fabsf(fd), fabsf(an)), 1e-2f);
            float rel = fabsf(fd - an) / denom;
            if (rel > max_gerr) max_gerr = rel;
            if (rel > 0.02f) {
                fprintf(stderr, "  WARN [%s] probe %d (off=%zu): an=%.6f fd=%.6f rel=%.4f\n",
                        ARM_NAMES[a], pi, idx, an, fd, rel);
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

        if (causal_err > 1e-5f || (u1_err > 1e-4f) || max_gerr > 0.05f || !fin) {
            fprintf(stderr, "VERIFICATION FAILED for %s!\n", ARM_NAMES[a]);
            exit(1);
        }
        ws_free(&W);
        model_free(&M);
    }
    free(hx); free(hy); free(hlong);
    printf("\nALL %d ARMS PASSED causality, U(1) equivariance, gradcheck, and T=1024 stability!\n", ARM_COUNT);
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
    char gen[256];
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
                          int var_K, int big, float contract_mu, int use_muon, float muon_lr,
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
    } else if (strcmp(dataset, "blood_sft") == 0) {
        snprintf(p_tr,  sizeof(p_tr),  "%s/blood_sft_v1.bin",   data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/blood_val.bin",      data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/fw_val.bin",         data_dir);
    } else {
        snprintf(p_tr,  sizeof(p_tr),  "%s/sh_train.bin", data_dir);
        snprintf(p_va,  sizeof(p_va),  "%s/sh_val.bin",   data_dir);
        snprintf(p_ood, sizeof(p_ood), "%s/ts_val.bin",   data_dir);
    }
    ByteData tr = data_open(p_tr), va = data_open(p_va), ood = data_open(p_ood);

    ModelCfg cfg = make_cfg(kind, K_train, big);
    Model M; model_init(&M, cfg, (uint64_t)seed * 1009ULL + 17ULL);
    if (load_path && load_path[0]) model_load(&M, load_path);
    int max_K = cfg.looped ? 12 : cfg.default_K;
    Workspace W; ws_init(&W, cfg, B, T, cfg.default_K);

    int *hx = (int *)malloc((size_t)B * T * sizeof(int));
    int *hy = (int *)malloc((size_t)B * T * sizeof(int));
    Rng rng = {(uint64_t)seed * 10007ULL + 13ULL};

    int warmup = (steps / 15 > 20) ? (steps / 15) : 20;
    double t0 = now_sec();
    float last_bpb = 0.0f;

    for (int step = 1; step <= steps; step++) {
        float cur_lr;
        if (step <= warmup) {
            cur_lr = lr * ((float)step / (float)warmup);
        } else {
            float prog = (float)(step - warmup) / (float)(steps - warmup > 1 ? steps - warmup : 1);
            cur_lr = lr * (0.1f + 0.45f * (1.0f + cosf(3.14159265358979323846f * prog)));
        }
        int K_cur = cfg.default_K;
        if (cfg.looped && var_K && cfg.default_K >= 2) {
            /* Variable loop schedule (clue B3): sample K uniformly in [2, K_train] */
            K_cur = 2 + (int)(rng_u64(&rng) % (uint64_t)(cfg.default_K - 1));
        }
        float ce_sum = 0.0f;
        int bad_step = 0;
        for (int ga = 0; ga < grad_accum; ga++) {
            sample_batch(&tr, B, T, &rng, hx, hy);
            CU_CHK(G.cuMemcpyHtoD(W.d_idx, hx, (size_t)B * T * sizeof(int)));
            CU_CHK(G.cuMemcpyHtoD(W.d_tgt, hy, (size_t)B * T * sizeof(int)));
            model_forward(&M, &W, B, T, K_cur, 1, NULL);
            float ce_loss = 0.0f;
            float tot_loss = model_loss_and_backward_acc(&M, &W, B, T, K_cur, B * T, contract_mu, &ce_loss, ga == 0, grad_accum);
            if (!isfinite(tot_loss)) {
                printf("[%s s=%d] NaN/Inf at step %d!\n", ARM_NAMES[kind], seed, step);
                last_bpb = NAN;
                bad_step = 1;
                break;
            }
            ce_sum += ce_loss;
        }
        if (bad_step) break;
        if (use_muon) {
            float m_lr = (muon_lr > 0.0f ? muon_lr : 5.0f * lr) * (cur_lr / lr);
            model_muon_step(&M, &W, cur_lr, m_lr, 0.05f, step);
        } else {
            model_adamw_step(&M, &W, cur_lr, 0.05f, step);
        }
        last_bpb = (float)((double)(ce_sum / (float)grad_accum) / LN2);

        if (step % (steps / 5 > 0 ? steps / 5 : 1) == 0 || step == steps) {
            CU_CHK(G.cuCtxSynchronize());
            double dt = now_sec() - t0;
            double toks = (double)step * B * T * grad_accum / dt;
            printf("[%-18s s=%d] step %4d/%d  train_bpb=%.4f  %6.1fk tok/s  %5.1fs\n",
                   ARM_NAMES[kind], seed, step, steps, last_bpb, toks / 1e3, dt);
            fflush(stdout);
            if (save_path && save_path[0]) {
                model_save(&M, save_path);
            }
            fflush(stdout);
        }
    }
    CU_CHK(G.cuCtxSynchronize());
    double train_sec = now_sec() - t0;
    double tok_s = (double)steps * B * T * grad_accum / (train_sec > 1e-6 ? train_sec : 1e-6);

    /* Free train workspace, allocate eval workspace supporting 4x length cleanly within 8GB VRAM */
    ws_free(&W);
    int eval_B = (cfg.dim >= 256) ? 4 : ((cfg.n_layers >= 6 && cfg.dim >= 160) ? 8 : 16);
    if (T >= 512 && eval_B > 4) eval_B = 4;
    Workspace We; ws_init(&We, cfg, eval_B, T * 4, max_K);

    int b1 = eval_B;
    int b2 = (eval_B < 8) ? eval_B : 8;
    int b4 = (eval_B < 4) ? eval_B : 4;
    double val_bpb = 0, val_q1 = 0, val_q4 = 0;
    double bpb_512 = 0, bpb_512_t = 0, bpb_1024 = 0, bpb_1024_t = 0, ood_bpb = 0;
    eval_windows(&M, &We, &va,  512 / b1, b1, T,     cfg.default_K, 101, 0,     &val_bpb,  NULL,       &val_q1, &val_q4);
    eval_windows(&M, &We, &va,  128 / b2, b2, T * 2, cfg.default_K, 202, T,     &bpb_512,  &bpb_512_t, NULL,    NULL);
    eval_windows(&M, &We, &va,   32 / b4, b4, T * 4, cfg.default_K, 303, T * 2, &bpb_1024, &bpb_1024_t,NULL,    NULL);
    eval_windows(&M, &We, &ood, 256 / b1, b1, T,     cfg.default_K, 404, 0,     &ood_bpb,  NULL,       NULL,    NULL);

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
    }

    char sample[256];
    generate_sample(&M, &We, cfg.default_K, dataset, sample, sizeof(sample));

    printf("==> %-18s s=%d params=%7zu | val=%.4f (q1=%.3f->q4=%.3f) | 512t=%.4f 1024t=%.4f | ood=%.3f | entS=%5.1f%%/p%4.0f%%(%+.3f) entL=%5.1f%%/p%4.0f%%(%+.3f) | %.1fs (%.0fk/s)\n",
           ARM_NAMES[kind], seed, M.n_params, val_bpb, val_q1, val_q4, bpb_512_t, bpb_1024_t, ood_bpb,
           ent_s_acc, ent_s_pacc, ent_s_bits, ent_l_acc, ent_l_pacc, ent_l_bits, train_sec, tok_s / 1e3);
    eval_coherence_prompts(&M, &We, cfg.default_K, ARM_NAMES[kind], seed, M.n_params, steps, dataset, samples_path);
    fflush(stdout);

    FILE *of = fopen(out_path, "a");
    if (of) {
        fprintf(of,
            "{\"arm\":\"%s\",\"opt\":\"%s\",\"dataset\":\"%s\",\"seed\":%d,\"params\":%zu,\"steps\":%d,\"tokens\":%d,"
            "\"K_train\":%d,\"contract_mu\":%.4f,\"train_sec\":%.2f,\"tok_per_sec\":%.1f,\"train_bpb\":%.5f,"
            "\"val_bpb\":%.5f,\"val_q1\":%.5f,\"val_q4\":%.5f,"
            "\"bpb_512\":%.5f,\"bpb_512_tail\":%.5f,\"bpb_1024\":%.5f,\"bpb_1024_tail\":%.5f,"
            "\"ood_bpb\":%.5f,\"ent_short_acc\":%.2f,\"ent_short_pacc\":%.2f,\"ent_short_bits\":%.5f,"
            "\"ent_long_acc\":%.2f,\"ent_long_pacc\":%.2f,\"ent_long_bits\":%.5f,"
            "\"contract_ratio\":%.5f,\"lyapunov\":%.5f,\"kick_rec_pct\":%.2f,\"by_K\":%s,\"sample\":\"%s\"}\n",
            ARM_NAMES[kind], use_muon ? "muon" : "adamw", dataset, seed, M.n_params, steps, steps * B * T * grad_accum,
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
        if (use_muon) {
            float m_lr = (muon_lr > 0.0f) ? muon_lr : 0.015f;
            model_muon_step(&M, &W, 3e-3f, m_lr, 0.01f, step);
        } else {
            model_adamw_step(&M, &W, 3e-3f, 0.01f, step);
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
    const char *base_dir = "/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm";
    char cu_path[512], ptx_path[512], data_dir[512], out_path[512];
    snprintf(cu_path,  sizeof(cu_path),  "%s/src/kernels.cu", base_dir);
    snprintf(ptx_path, sizeof(ptx_path), "%s/src/kernels.ptx", base_dir);
    snprintf(data_dir, sizeof(data_dir), "%s/data", base_dir);

    gpu_init();
    kernels_load(cu_path, ptx_path);

    if (strcmp(argv[1], "verify") == 0) {
        run_verify();
        return 0;
    }

    int steps = 1500, B = 64, T = 256, grad_accum = 1, K_train = 4, n_pairs = 16, var_K = 0, big = 0, use_muon = 0, max_tokens = 256, stop_brace = 0;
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
        else if (strcmp(argv[i], "--grad-accum") == 0 && i + 1 < argc) grad_accum = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--K-train") == 0 && i + 1 < argc) K_train = atoi(argv[++i]);
        else if (strcmp(argv[i], "--pairs") == 0 && i + 1 < argc) n_pairs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--contract-mu") == 0 && i + 1 < argc) contract_mu = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--var-K") == 0) var_K = 1;
        else if (strcmp(argv[i], "--big") == 0) big = 1;
        else if (strcmp(argv[i], "--opt") == 0 && i + 1 < argc) { use_muon = (strcmp(argv[++i], "muon") == 0); }
        else if (strcmp(argv[i], "--muon-lr") == 0 && i + 1 < argc) muon_lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--dataset") == 0 && i + 1 < argc) dataset = argv[++i];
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
    if (n_arms == 0) { for (int a = 0; a < ARM_COUNT; a++) arms[n_arms++] = (ArmKind)a; }
    if (n_seeds == 0) { seeds[n_seeds++] = 0; }

    if (strcmp(argv[1], "bench") == 0) {
        for (int s = 0; s < n_seeds; s++)
            for (int a = 0; a < n_arms; a++)
                run_bench_arm(arms[a], steps, B, T, grad_accum, lr, seeds[s], K_train, var_K, big, contract_mu, use_muon, muon_lr, dataset, data_dir, out_path, samples_path, load_path, save_path);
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
        if (arm_supports_stream(cfg)) {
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
        model_forward(&M, &W, B, T, cfg.default_K, 1, NULL);
        model_loss_and_backward_acc(&M, &W, B, T, cfg.default_K, B * T, 0.0f, &ce, 1, 1);
        model_muon_step(&M, &W, 1.8e-3f, 0.015f, 0.05f, 1);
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
            model_muon_step(&M, &W, 1.8e-3f, 0.015f, 0.05f, it + 2);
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
