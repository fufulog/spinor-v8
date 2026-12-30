/* =========================================================================
   mega_stream.h: Single-Launch Persistent Cooperative Megakernel Host Driver
   Zero dependencies beyond fast_stream.h + libcuda.so.1.
   ========================================================================= */
#ifndef MEGA_STREAM_H
#define MEGA_STREAM_H

#include "fast_stream.h"

typedef struct {
    CUdeviceptr Wqkv, Wo, W12, W3;
    CUdeviceptr s_qkv, s_o, s_12, s_3;
    CUdeviceptr norm1, norm2, conv_r, conv_i;
    CUdeviceptr ctrl_b, head_norm;
    CUdeviceptr sl2c_Rr, sl2c_Ri;
    CUdeviceptr zhr, zhi, ema_alpha, ema_beta, ema_gain;
    CUdeviceptr bessel_K, bessel_c, rv_pre, bessel_cgain;
    CUdeviceptr shr_pre, shi_pre, holo_gain;
    CUdeviceptr phr_pre, phi_pre, geo_g;
    CUdeviceptr qsh_half, ksh_half;
    CUdeviceptr loc_omega, loc_beta, loc_gamma, loc_gain, vlam;
    CUdeviceptr conv_st_r, conv_st_i;
    CUdeviceptr ortho_mr, ortho_mi;
    CUdeviceptr ema_rr, ema_ri;
    CUdeviceptr holo_state;
    CUdeviceptr loc_kv;
} MegaLayerDevHost;

typedef struct {
    int n_layers, D, H, F, F_pad, use_rotor, prec, kv_fp16;
    CUdeviceptr emb_r, emb_i, norm_f;
    CUdeviceptr Wlm, s_lm;
    MegaLayerDevHost L[16];
    CUdeviceptr d_tok, d_pos;
    CUdeviceptr bar_arrived, bar_gen;
    CUdeviceptr cur_r, cur_i, mid_r, mid_i, m1_r, m1_i;
    CUdeviceptr qr, qi, kr, ki, vr, vi, v0_r, v0_i;
    CUdeviceptr qnr, qni, knr, kni, vnr, vni, psir, psii, ctrl_sig;
    CUdeviceptr yc0_r, yc0_i, yc1_r, yc1_i, yc2_r, yc2_i;
    CUdeviceptr loc_peak, loc_z, loc_ar, loc_ai;
    CUdeviceptr s_r, s_i, logits;
} MegaModelDevHost;

typedef struct {
    CUmodule mod;
    CUfunction pack_kv_f32, pack_kv_f16, unpack_kv_f32, unpack_kv_f16;
    CUfunction mega_step[3];
    CUresult (*cuLaunchCooperativeKernel)(CUfunction, unsigned, unsigned, unsigned,
                                          unsigned, unsigned, unsigned,
                                          unsigned, CUstream, void **);
    int loaded;
} MegaKernels;

static MegaKernels MK;

static void mega_kernels_load(const char *cu_path, const char *ptx_path) {
    if (MK.loaded) return;
    MK.cuLaunchCooperativeKernel = sym_req(G.h_cuda, "cuLaunchCooperativeKernel");
    MK.mod = gpu_compile_ptx_file(cu_path, ptx_path);
    MK.pack_kv_f32   = gpu_fn(MK.mod, "pack_loc_kv_f32");
    MK.pack_kv_f16   = gpu_fn(MK.mod, "pack_loc_kv_f16");
    MK.unpack_kv_f32 = gpu_fn(MK.mod, "unpack_loc_kv_f32");
    MK.unpack_kv_f16 = gpu_fn(MK.mod, "unpack_loc_kv_f16");
    MK.mega_step[0]  = gpu_fn(MK.mod, "mega_step_f32");
    MK.mega_step[1]  = gpu_fn(MK.mod, "mega_step_f16");
    MK.mega_step[2]  = gpu_fn(MK.mod, "mega_step_i8");
    MK.loaded = 1;
}

typedef struct {
    FastEngine *E;
    StreamState *ST;
    int kv_fp16;
    CUdeviceptr d_desc;
    CUdeviceptr bar_arrived, bar_gen;
    CUdeviceptr loc_peak, loc_z, loc_ar, loc_ai;
    CUdeviceptr loc_kv[MAX_LAYERS];
} MegaEngine;

static void mega_init(MegaEngine *ME, FastEngine *E, StreamState *ST) {
    memset(ME, 0, sizeof *ME);
    ME->E = E;
    ME->ST = ST;
    ME->kv_fp16 = (E->prec != FAST_PREC_F32) ? 1 : 0;
    Model *M = E->M;
    ModelCfg c = E->cfg;
    int D = c.dim, H = c.n_heads;

    ME->bar_arrived = gpu_alloc(sizeof(int));
    ME->bar_gen     = gpu_alloc(sizeof(int));
    gpu_zero(ME->bar_arrived, 1);
    gpu_zero(ME->bar_gen, 1);

    ME->loc_peak = gpu_alloc((size_t)(H * 2) * sizeof(float));
    ME->loc_z    = gpu_alloc((size_t)(H * 2) * sizeof(float));
    ME->loc_ar   = gpu_alloc((size_t)(H * 2 * DH32) * sizeof(float));
    ME->loc_ai   = gpu_alloc((size_t)(H * 2 * DH32) * sizeof(float));

    MegaModelDevHost desc;
    memset(&desc, 0, sizeof desc);
    desc.n_layers = c.n_layers;
    desc.D = D; desc.H = H; desc.F = c.ffn_dim; desc.F_pad = E->F_pad;
    desc.use_rotor = c.ortho_rot;
    desc.prec = E->prec;
    desc.kv_fp16 = ME->kv_fp16;
    desc.emb_r = ptr_off(M->p, M->emb_r);
    desc.emb_i = ptr_off(M->p, M->emb_i);
    desc.norm_f = ptr_off(M->p, M->norm_f);
    desc.Wlm = E->Wlm;
    desc.s_lm = E->s_lm;

    size_t kv_elems = (size_t)(H * STREAM_LOC_W * DH32);
    size_t kv_bytes = kv_elems * (ME->kv_fp16 ? 8 : 16);
    for (int l = 0; l < c.n_layers; l++) {
        LayerOff *o = &M->L[l];
        FastLayerWeights *fl = &E->L[l];
        StreamLayerState *sl = &ST->L[l];
        ME->loc_kv[l] = gpu_alloc(kv_bytes);
        gpu_zero(ME->loc_kv[l], kv_bytes / 4);

        MegaLayerDevHost *dl = &desc.L[l];
        dl->Wqkv = fl->Wqkv; dl->Wo = fl->Wo; dl->W12 = fl->W12; dl->W3 = fl->W3;
        dl->s_qkv = fl->s_qkv; dl->s_o = fl->s_o; dl->s_12 = fl->s_12; dl->s_3 = fl->s_3;
        dl->norm1 = ptr_off(M->p, o->norm1);
        dl->norm2 = ptr_off(M->p, o->norm2);
        dl->conv_r = ptr_off(M->p, o->conv_r);
        dl->conv_i = ptr_off(M->p, o->conv_i);
        dl->ctrl_b = ptr_off(M->p, o->ctrl_b);
        dl->head_norm = ptr_off(M->p, o->head_norm);
        dl->sl2c_Rr = M->sl2c_Rr[l]; dl->sl2c_Ri = M->sl2c_Ri[l];
        dl->zhr = fl->zhr; dl->zhi = fl->zhi;
        dl->ema_alpha = fl->ema_alpha; dl->ema_beta = fl->ema_beta;
        dl->ema_gain = ptr_off(M->p, o->ema_gain);
        dl->bessel_K = M->bessel_K[l];
        dl->bessel_c = ptr_off(M->p, o->bessel_c);
        dl->rv_pre = fl->rv_pre;
        dl->bessel_cgain = ptr_off(M->p, o->bessel_cgain);
        dl->shr_pre = fl->shr_pre; dl->shi_pre = fl->shi_pre;
        dl->holo_gain = ptr_off(M->p, o->holo_gain);
        dl->phr_pre = fl->phr_pre; dl->phi_pre = fl->phi_pre; dl->geo_g = fl->geo_g;
        dl->qsh_half = fl->qsh_half; dl->ksh_half = fl->ksh_half;
        dl->loc_omega = ptr_off(M->p, o->loc_omega);
        dl->loc_beta = fl->loc_beta; dl->loc_gamma = fl->loc_gamma;
        dl->loc_gain = ptr_off(M->p, o->loc_gain);
        dl->vlam = fl->vlam;
        dl->conv_st_r = sl->conv_r; dl->conv_st_i = sl->conv_i;
        dl->ortho_mr = sl->ortho_mr; dl->ortho_mi = sl->ortho_mi;
        dl->ema_rr = sl->ema_rr; dl->ema_ri = sl->ema_ri;
        dl->holo_state = sl->holo_state;
        dl->loc_kv = ME->loc_kv[l];
    }

    desc.d_tok = E->d_tok; desc.d_pos = E->d_pos;
    desc.bar_arrived = ME->bar_arrived; desc.bar_gen = ME->bar_gen;
    desc.cur_r = E->cur_r; desc.cur_i = E->cur_i;
    desc.mid_r = E->mid_r; desc.mid_i = E->mid_i;
    desc.m1_r  = E->m1_r;  desc.m1_i  = E->m1_i;
    desc.qr = E->qr; desc.qi = E->qi;
    desc.kr = E->kr; desc.ki = E->ki;
    desc.vr = E->vr; desc.vi = E->vi;
    desc.v0_r = E->v0_r; desc.v0_i = E->v0_i;
    desc.qnr = E->qnr; desc.qni = E->qni;
    desc.knr = E->knr; desc.kni = E->kni;
    desc.vnr = E->vnr; desc.vni = E->vni;
    desc.psir = E->psir; desc.psii = E->psii;
    desc.ctrl_sig = E->ctrl_sig;
    desc.yc0_r = E->yc_r[0]; desc.yc0_i = E->yc_i[0];
    desc.yc1_r = E->yc_r[1]; desc.yc1_i = E->yc_i[1];
    desc.yc2_r = E->yc_r[2]; desc.yc2_i = E->yc_i[2];
    desc.loc_peak = ME->loc_peak; desc.loc_z = ME->loc_z;
    desc.loc_ar = ME->loc_ar; desc.loc_ai = ME->loc_ai;
    desc.s_r = E->s_r; desc.s_i = E->s_i; desc.logits = E->logits;

    ME->d_desc = gpu_alloc(sizeof desc);
    CU_CHK(G.cuMemcpyHtoD(ME->d_desc, &desc, sizeof desc));
}

/* Sync planar ST->loc_* <-> packed ME->loc_kv and ST->pos -> d_pos */
static void mega_sync_in(MegaEngine *ME) {
    ModelCfg c = ME->E->cfg;
    int n = c.n_heads * STREAM_LOC_W * DH32;
    for (int l = 0; l < c.n_layers; l++) {
        StreamLayerState *sl = &ME->ST->L[l];
        void *a[] = {&sl->loc_kr, &sl->loc_ki, &sl->loc_vr, &sl->loc_vi, &ME->loc_kv[l], &n};
        launch_s(ME->kv_fp16 ? MK.pack_kv_f16 : MK.pack_kv_f32,
                 (unsigned)((n + 255) / 256), 1, 256, a, ME->E->stream);
    }
    int p = ME->ST->pos;
    CU_CHK(FC.cuMemcpyHtoDAsync(ME->E->d_pos, &p, sizeof(int), ME->E->stream));
    CU_CHK(FC.cuStreamSynchronize(ME->E->stream));
}

static void mega_sync_out(MegaEngine *ME) {
    ModelCfg c = ME->E->cfg;
    int n = c.n_heads * STREAM_LOC_W * DH32;
    for (int l = 0; l < c.n_layers; l++) {
        StreamLayerState *sl = &ME->ST->L[l];
        void *a[] = {&ME->loc_kv[l], &sl->loc_kr, &sl->loc_ki, &sl->loc_vr, &sl->loc_vi, &n};
        launch_s(ME->kv_fp16 ? MK.unpack_kv_f16 : MK.unpack_kv_f32,
                 (unsigned)((n + 255) / 256), 1, 256, a, ME->E->stream);
    }
    CU_CHK(FC.cuStreamSynchronize(ME->E->stream));
}

/* Single causal byte via ONE persistent cooperative megakernel launch! */
static void mega_step_t1(MegaEngine *ME, int tok, float *host_logits) {
    FastEngine *E = ME->E;
    unsigned grid = (unsigned)(5 * E->cfg.n_heads);
    int do_argmax = 0, n_steps = 1;
    void *args[] = {&ME->d_desc, &do_argmax, &n_steps};
    CU_CHK(FC.cuMemcpyHtoDAsync(E->d_tok, &tok, sizeof(int), E->stream));
    CU_CHK(MK.cuLaunchCooperativeKernel(MK.mega_step[E->prec], grid, 1, 1, 256, 1, 1, 0, E->stream, args));
    if (host_logits) CU_CHK(FC.cuMemcpyDtoHAsync(host_logits, E->logits, VOCAB * sizeof(float), E->stream));
    CU_CHK(FC.cuStreamSynchronize(E->stream));
    ME->ST->pos += 1;
}

/* Single causal byte with GPU argmax (returns emitted byte; host synced every byte!) */
static int mega_step_t1_greedy(MegaEngine *ME) {
    FastEngine *E = ME->E;
    unsigned grid = (unsigned)(5 * E->cfg.n_heads);
    int do_argmax = 1, n_steps = 1, out_tok = 0;
    void *args[] = {&ME->d_desc, &do_argmax, &n_steps};
    CU_CHK(MK.cuLaunchCooperativeKernel(MK.mega_step[E->prec], grid, 1, 1, 256, 1, 1, 0, E->stream, args));
    CU_CHK(FC.cuMemcpyDtoHAsync(&out_tok, E->d_tok, sizeof(int), E->stream));
    CU_CHK(FC.cuStreamSynchronize(E->stream));
    ME->ST->pos += 1;
    return out_tok;
}

/* Multi-step on-device causal greedy (pure sequential autoregressive on GPU, zero host round-trip!) */
static void mega_run_greedy_n(MegaEngine *ME, int n_steps) {
    FastEngine *E = ME->E;
    unsigned grid = (unsigned)(5 * E->cfg.n_heads);
    int do_argmax = 1;
    void *args[] = {&ME->d_desc, &do_argmax, &n_steps};
    CU_CHK(MK.cuLaunchCooperativeKernel(MK.mega_step[E->prec], grid, 1, 1, 256, 1, 1, 0, E->stream, args));
    CU_CHK(FC.cuStreamSynchronize(E->stream));
    ME->ST->pos += n_steps;
}

#endif
