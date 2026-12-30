/* =========================================================================
   ridge_gpu.h: GPU-Native Complex Spinor Ridge Working Memory Integrated
   into the FP16 CUDA-Graph Streaming Engine & FP16-TC Speculative Verifier

   Features:
     - 128 KiB (H=8) / 64 KiB (H=4) L2-resident Hermitian (G, B) state on GPU
     - Zero CUDA-Graph recapture on shard swap (128 KiB D2D) or parameter change
     - T=1 fused CUDA Graphs:
         * g_t1_read:    full FP16 parent + Ridge PCG + single-pass dual LM head
         * g_t1_argmax:  same + GPU argmax -> d_tok (autonomous frozen-shard decode)
         * g_t1_online:  same + GPU softmax/GPS-residual + rank-1 (G, B) update
     - T=4..64 FP16-TC CUDA Graphs:
         * g_tc[spec][pidx]: full FP16-TC chunk + ridge_solve_add_chunk + TC-LM
         * ridge_gpu_commit_chunk: single-kernel register-batched rank-A commit
     - Seamless CPU RidgeStats <-> GPU float2 interop for provenance ledger
   ========================================================================= */
#ifndef SPINOR_RIDGE_GPU_H
#define SPINOR_RIDGE_GPU_H

#include "tc_stream.h"
#include "ridge_memory.h"

typedef struct {
    float lambda;
    float alpha;
    float gamma;
    float weight;
    int K;
    int enabled;
    int use_adj_res;
    int pad;
} GpuRidgeParams;

typedef struct {
    CUmodule mod;
    CUfunction pack_emb_T;
    CUfunction zero_state;
    CUfunction merge_shards;
    CUfunction solve_only;
    CUfunction norm_solve_t1;
    CUfunction dual_lm_t1_f16;
    CUfunction update_t1;
    CUfunction solve_add_chunk;
    CUfunction commit_chunk;
    int loaded;
} RidgeGpuKernels;

static RidgeGpuKernels RK;

static void ridge_gpu_kernels_load(const char *cu_path, const char *ptx_path) {
    if (RK.loaded) return;
    RK.mod             = gpu_compile_ptx_file(cu_path, ptx_path);
    RK.pack_emb_T      = gpu_fn(RK.mod, "ridge_pack_emb_T");
    RK.zero_state      = gpu_fn(RK.mod, "ridge_zero_state");
    RK.merge_shards    = gpu_fn(RK.mod, "ridge_merge_shards");
    RK.solve_only      = gpu_fn(RK.mod, "ridge_solve_only");
    RK.norm_solve_t1   = gpu_fn(RK.mod, "ridge_norm_solve_t1");
    RK.dual_lm_t1_f16  = gpu_fn(RK.mod, "ridge_dual_lm_t1_f16");
    RK.update_t1       = gpu_fn(RK.mod, "ridge_update_t1");
    RK.solve_add_chunk = gpu_fn(RK.mod, "ridge_solve_add_chunk");
    RK.commit_chunk    = gpu_fn(RK.mod, "ridge_commit_chunk");
    RK.loaded = 1;
}

typedef struct {
    CUdeviceptr G; /* float2[H * 1024] */
    CUdeviceptr B; /* float2[H * 1024] */
    int H;
} GpuRidgeShard;

/* Host FP16 <-> FP32 conversion helpers for CPU RidgeStats <-> GPU FP16 half2 interop */
static inline uint16_t rg_f32_to_f16(float f) {
    if (f > 65504.0f) f = 65504.0f;
    if (f < -65504.0f) f = -65504.0f;
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_m = (mant + (1u << (shift - 1))) >> shift;
        return (uint16_t)(sign | half_m);
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7bffu);
    }
    uint32_t h = sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13);
    return (uint16_t)h;
}

static inline float rg_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3ffu;
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &u, 4);
    return f;
}

static inline uint32_t rg_pack_f16x2(float a, float b) {
    return (uint32_t)rg_f32_to_f16(a) | ((uint32_t)rg_f32_to_f16(b) << 16);
}

static void gpu_ridge_shard_alloc(GpuRidgeShard *sh, int H) {
    size_t mat_bytes = (size_t)H * 1024 * sizeof(uint32_t); /* FP16 half2: 4 KiB/head -> 64 KiB total (H=8)! */
    sh->G = gpu_alloc(mat_bytes);
    sh->B = gpu_alloc(mat_bytes);
    sh->H = H;
    int total = H * 1024;
    void *a[] = {&sh->G, &sh->B, &H};
    launch_s(RK.zero_state, (unsigned)((total + 255) / 256), 1, 256, a, NULL);
    CU_CHK(G.cuCtxSynchronize());
}

static void gpu_ridge_shard_free(GpuRidgeShard *sh) {
    if (sh->G) G.cuMemFree(sh->G);
    if (sh->B) G.cuMemFree(sh->B);
    memset(sh, 0, sizeof *sh);
}

typedef struct {
    FastEngine *E;
    TcVerifier *TV;
    int H, D;

    /* Active 128 KiB (H=8) / 64 KiB (H=4) working memory state */
    CUdeviceptr G;            /* float2[H * 1024] */
    CUdeviceptr B;            /* float2[H * 1024] */
    CUdeviceptr emb_T;        /* float2[H * 32 * 256] coalesced vocab embeddings */
    CUdeviceptr d_params;     /* GpuRidgeParams */
    GpuRidgeParams h_params;

    /* T=1 scratch */
    CUdeviceptr psi_r, psi_i;
    CUdeviceptr phi_r, phi_i;
    CUdeviceptr dpsi_r, dpsi_i;
    CUdeviceptr res_norm;     /* float[H] */
    CUdeviceptr logits_base;  /* float[256] */
    CUdeviceptr d_target;     /* int[1] for fused T=1 online update */

    /* Chunk scratch (T <= FAST_MAX_T) */
    CUdeviceptr c_phi_r, c_phi_i;   /* float[FAST_MAX_T * D] */
    CUdeviceptr x_adj_f16;          /* uint16[FAST_MAX_T * 2 * D] */
    CUdeviceptr c_logits_base;      /* float[FAST_MAX_T * 256] */
    CUdeviceptr c_targets;          /* int[FAST_MAX_T] */

    /* Captured CUDA graphs */
    StreamState *graph_st;
    CUgraphExec g_t1_read;
    CUgraphExec g_t1_argmax;
    CUgraphExec g_t1_online;
    CUgraphExec g_t1_upd_only;
    CUgraphExec g_tc[2][2][7]; /* [dual_base][spec][pow2_idx] */
    int want_cert_t1;
} RidgeGpuEngine;

static void ridge_gpu_destroy_graphs(RidgeGpuEngine *RG) {
    if (RG->g_t1_read)     { FC.cuGraphExecDestroy(RG->g_t1_read);     RG->g_t1_read = NULL; }
    if (RG->g_t1_argmax)   { FC.cuGraphExecDestroy(RG->g_t1_argmax);   RG->g_t1_argmax = NULL; }
    if (RG->g_t1_online)   { FC.cuGraphExecDestroy(RG->g_t1_online);   RG->g_t1_online = NULL; }
    if (RG->g_t1_upd_only) { FC.cuGraphExecDestroy(RG->g_t1_upd_only); RG->g_t1_upd_only = NULL; }
    for (int db = 0; db < 2; db++)
        for (int sp = 0; sp < 2; sp++)
            for (int k = 0; k < 7; k++)
                if (RG->g_tc[db][sp][k]) {
                    FC.cuGraphExecDestroy(RG->g_tc[db][sp][k]);
                    RG->g_tc[db][sp][k] = NULL;
                }
    RG->graph_st = NULL;
}

static void ridge_gpu_set_params(RidgeGpuEngine *RG, float lambda, float alpha, float gamma,
                                 float weight, int K, int enabled, int use_adj_res) {
    RG->h_params.lambda      = lambda;
    RG->h_params.alpha       = alpha;
    RG->h_params.gamma       = gamma;
    RG->h_params.weight      = weight;
    RG->h_params.K           = K;
    RG->h_params.enabled     = enabled;
    RG->h_params.use_adj_res = use_adj_res;
    RG->h_params.pad         = 0;
    CU_CHK(FC.cuMemcpyHtoDAsync(RG->d_params, &RG->h_params, sizeof(GpuRidgeParams), RG->E->stream));
}

static void ridge_gpu_init(RidgeGpuEngine *RG, FastEngine *E, TcVerifier *TV) {
    if (E->prec != FAST_PREC_F16) {
        fprintf(stderr, "ridge_gpu_init requires FAST_PREC_F16 (FP16 oracle)\n");
        exit(1);
    }
    memset(RG, 0, sizeof *RG);
    RG->E = E;
    RG->TV = TV;
    RG->H = E->cfg.n_heads;
    RG->D = E->cfg.dim;
    int H = RG->H, D = RG->D;

    size_t mat_bytes = (size_t)H * 1024 * sizeof(uint32_t); /* FP16 half2: 64 KiB total (H=8), 32 KiB (H=4) */
    RG->G        = gpu_alloc(mat_bytes);
    RG->B        = gpu_alloc(mat_bytes);
    RG->emb_T    = gpu_alloc((size_t)H * DH32 * VOCAB * sizeof(uint32_t));
    RG->d_params = gpu_alloc(sizeof(GpuRidgeParams));

    RG->psi_r       = gpu_alloc((size_t)D * sizeof(float));
    RG->psi_i       = gpu_alloc((size_t)D * sizeof(float));
    RG->phi_r       = gpu_alloc((size_t)D * sizeof(float));
    RG->phi_i       = gpu_alloc((size_t)D * sizeof(float));
    RG->dpsi_r      = gpu_alloc((size_t)D * sizeof(float));
    RG->dpsi_i      = gpu_alloc((size_t)D * sizeof(float));
    RG->res_norm    = gpu_alloc((size_t)H * sizeof(float));
    RG->logits_base = gpu_alloc(VOCAB * sizeof(float));
    RG->d_target    = gpu_alloc(sizeof(int));

    RG->c_phi_r       = gpu_alloc((size_t)FAST_MAX_T * (size_t)D * sizeof(float));
    RG->c_phi_i       = gpu_alloc((size_t)FAST_MAX_T * (size_t)D * sizeof(float));
    RG->x_adj_f16     = gpu_alloc((size_t)FAST_MAX_T * (size_t)(2 * D) * sizeof(uint16_t));
    RG->c_logits_base = gpu_alloc((size_t)FAST_MAX_T * VOCAB * sizeof(float));
    RG->c_targets     = gpu_alloc((size_t)FAST_MAX_T * sizeof(int));

    /* Pack coalesced emb_T[H, 32, 256] once */
    Model *M = E->M;
    CUdeviceptr er = ptr_off(M->p, M->emb_r), ei = ptr_off(M->p, M->emb_i);
    void *ap[] = {&er, &ei, &RG->emb_T, &H};
    launch_s(RK.pack_emb_T, (unsigned)H, DH32, VOCAB, ap, E->stream);

    /* Zero state & default locked M3 params (lambda=30, alpha=4, K=4) */
    int total = H * 1024;
    void *az[] = {&RG->G, &RG->B, &H};
    launch_s(RK.zero_state, (unsigned)((total + 255) / 256), 1, 256, az, E->stream);
    ridge_gpu_set_params(RG, 30.0f, 4.0f, 1.0f, 1.0f, 4, 1, 0);
    CU_CHK(FC.cuStreamSynchronize(E->stream));
}

static void ridge_gpu_free(RidgeGpuEngine *RG) {
    ridge_gpu_destroy_graphs(RG);
    if (RG->G) G.cuMemFree(RG->G);
    if (RG->B) G.cuMemFree(RG->B);
    if (RG->emb_T) G.cuMemFree(RG->emb_T);
    if (RG->d_params) G.cuMemFree(RG->d_params);
    if (RG->psi_r) G.cuMemFree(RG->psi_r);
    if (RG->psi_i) G.cuMemFree(RG->psi_i);
    if (RG->phi_r) G.cuMemFree(RG->phi_r);
    if (RG->phi_i) G.cuMemFree(RG->phi_i);
    if (RG->dpsi_r) G.cuMemFree(RG->dpsi_r);
    if (RG->dpsi_i) G.cuMemFree(RG->dpsi_i);
    if (RG->res_norm) G.cuMemFree(RG->res_norm);
    if (RG->logits_base) G.cuMemFree(RG->logits_base);
    if (RG->d_target) G.cuMemFree(RG->d_target);
    if (RG->c_phi_r) G.cuMemFree(RG->c_phi_r);
    if (RG->c_phi_i) G.cuMemFree(RG->c_phi_i);
    if (RG->x_adj_f16) G.cuMemFree(RG->x_adj_f16);
    if (RG->c_logits_base) G.cuMemFree(RG->c_logits_base);
    if (RG->c_targets) G.cuMemFree(RG->c_targets);
    memset(RG, 0, sizeof *RG);
}

static void ridge_gpu_zero(RidgeGpuEngine *RG) {
    int H = RG->H, total = H * 1024;
    void *az[] = {&RG->G, &RG->B, &H};
    launch_s(RK.zero_state, (unsigned)((total + 255) / 256), 1, 256, az, RG->E->stream);
}

static void ridge_gpu_save_shard(RidgeGpuEngine *RG, GpuRidgeShard *dst) {
    size_t mat_bytes = (size_t)RG->H * 1024 * sizeof(uint32_t);
    CU_CHK(FC.cuMemcpyDtoDAsync(dst->G, RG->G, mat_bytes, RG->E->stream));
    CU_CHK(FC.cuMemcpyDtoDAsync(dst->B, RG->B, mat_bytes, RG->E->stream));
}

static void ridge_gpu_load_shard(RidgeGpuEngine *RG, const GpuRidgeShard *src) {
    size_t mat_bytes = (size_t)RG->H * 1024 * sizeof(uint32_t);
    CU_CHK(FC.cuMemcpyDtoDAsync(RG->G, src->G, mat_bytes, RG->E->stream));
    CU_CHK(FC.cuMemcpyDtoDAsync(RG->B, src->B, mat_bytes, RG->E->stream));
}

static void ridge_gpu_merge_shards(RidgeGpuEngine *RG, const GpuRidgeShard *a, const GpuRidgeShard *b,
                                   GpuRidgeShard *dst, float wa, float wb) {
    int H = RG->H, total = H * 1024;
    void *args[] = {(void*)&a->G, (void*)&a->B, (void*)&b->G, (void*)&b->B,
                    &dst->G, &dst->B, &wa, &wb, &H};
    launch_s(RK.merge_shards, (unsigned)((total + 255) / 256), 1, 256, args, RG->E->stream);
}

static void ridge_gpu_upload_cpu_stats(RidgeGpuEngine *RG, const RidgeStats *head_st) {
    int H = RG->H;
    size_t n_cx = (size_t)H * 1024;
    uint32_t *hG = (uint32_t *)malloc(n_cx * sizeof(uint32_t));
    uint32_t *hB = (uint32_t *)malloc(n_cx * sizeof(uint32_t));
    for (int h = 0; h < H; h++) {
        for (int i = 0; i < 1024; i++) {
            size_t dst = (size_t)h * 1024 + i;
            hG[dst] = rg_pack_f16x2(head_st[h].Gr[i], head_st[h].Gi[i]);
            hB[dst] = rg_pack_f16x2(head_st[h].Br[i], head_st[h].Bi[i]);
        }
    }
    CU_CHK(FC.cuMemcpyHtoDAsync(RG->G, hG, n_cx * sizeof(uint32_t), RG->E->stream));
    CU_CHK(FC.cuMemcpyHtoDAsync(RG->B, hB, n_cx * sizeof(uint32_t), RG->E->stream));
    CU_CHK(FC.cuStreamSynchronize(RG->E->stream));
    free(hG); free(hB);
}

static void ridge_gpu_download_cpu_stats(RidgeGpuEngine *RG, RidgeStats *head_st) {
    int H = RG->H;
    size_t n_cx = (size_t)H * 1024;
    uint32_t *hG = (uint32_t *)malloc(n_cx * sizeof(uint32_t));
    uint32_t *hB = (uint32_t *)malloc(n_cx * sizeof(uint32_t));
    CU_CHK(FC.cuMemcpyDtoHAsync(hG, RG->G, n_cx * sizeof(uint32_t), RG->E->stream));
    CU_CHK(FC.cuMemcpyDtoHAsync(hB, RG->B, n_cx * sizeof(uint32_t), RG->E->stream));
    CU_CHK(FC.cuStreamSynchronize(RG->E->stream));
    for (int h = 0; h < H; h++) {
        ridge_stats_init(&head_st[h], 32, 32);
        for (int i = 0; i < 1024; i++) {
            uint32_t g = hG[(size_t)h * 1024 + i];
            uint32_t b = hB[(size_t)h * 1024 + i];
            head_st[h].Gr[i] = rg_f16_to_f32((uint16_t)(g & 0xffffu));
            head_st[h].Gi[i] = rg_f16_to_f32((uint16_t)(g >> 16));
            head_st[h].Br[i] = rg_f16_to_f32((uint16_t)(b & 0xffffu));
            head_st[h].Bi[i] = rg_f16_to_f32((uint16_t)(b >> 16));
        }
    }
    free(hG); free(hB);
}

/* =========================================================================
   Record T=1 Parent Layers + Fused GPU Ridge PCG + Single-Pass Dual LM Head
   ========================================================================= */
static void ridge_record_t1_ops(RidgeGpuEngine *RG, StreamState *ST, int with_argmax, int with_online_upd) {
    FastEngine *E = RG->E;
    Model *M = E->M; ModelCfg c = E->cfg;
    int D = c.dim, H = c.n_heads, F = c.ffn_dim, F_pad = E->F_pad, prec = E->prec, use_rot = c.ortho_rot;
    CUstream s = E->stream, sloc = E->stream_loc;

    {
        LayerOff *o0 = &M->L[0];
        CUdeviceptr er=ptr_off(M->p,M->emb_r), ei=ptr_off(M->p,M->emb_i), nw1=ptr_off(M->p,o0->norm1);
        CUdeviceptr cr=ptr_off(M->p,o0->conv_r), ci=ptr_off(M->p,o0->conv_i);
        void *a0[] = {&E->d_tok,&E->d_pos,&er,&ei,&nw1,&cr,&ci,&ST->L[0].conv_r,&ST->L[0].conv_i,
                      &E->cur_r,&E->cur_i,&E->m1_r,&E->m1_i,&D};
        launch_s(FK.embed_norm1_conv8_t1, 1, 1, (unsigned)D, a0, s);
    }
    for (int l = 0; l < c.n_layers; l++) {
        LayerOff *o = &M->L[l]; FastLayerWeights *fl = &E->L[l];
        FastLayerCache *lc = &E->C[l]; StreamLayerState *sl = &ST->L[l];
        if (l > 0) {
            CUdeviceptr nw1=ptr_off(M->p,o->norm1), cr=ptr_off(M->p,o->conv_r), ci=ptr_off(M->p,o->conv_i);
            void *an[] = {&E->d_pos,&E->cur_r,&E->cur_i,&nw1,&cr,&ci,&sl->conv_r,&sl->conv_i,&E->m1_r,&E->m1_i,&D};
            launch_s(FK.norm1_conv8_t1, 1, 1, (unsigned)D, an, s);
        }
        CUdeviceptr cb = ptr_off(M->p, o->ctrl_b);
        unsigned gx_qkv = (unsigned)((3*D+H+3)/4);
        void *aq[] = {&E->m1_r,&E->m1_i,&fl->Wqkv,&fl->s_qkv,&cb,&E->v0_r,&E->v0_i,&fl->vlam,
                      &E->qr,&E->qi,&E->kr,&E->ki,&E->vr,&E->vi,&E->v0_r,&E->v0_i,&E->ctrl_sig,&D,&H,&l};
        launch_s(FK.qkv_ctrl_t1[prec], gx_qkv, 1, 128, aq, s);

        void *ap[] = {&E->qr,&E->qi,&E->kr,&E->ki,&E->vr,&E->vi,&fl->qsh_half,&fl->ksh_half,
                      &fl->phr_pre,&fl->phi_pre,&fl->geo_g,&E->qnr,&E->qni,&E->knr,&E->kni,
                      &E->vnr,&E->vni,&E->psir,&E->psii,&H};
        launch_s(FK.prep_qkv_heads_t1, (unsigned)H, 1, DH32, ap, s);

        CU_CHK(FC.cuEventRecord(E->ev_prep, s));
        CU_CHK(FC.cuStreamWaitEvent(sloc, E->ev_prep, 0));

        CUdeviceptr egn=ptr_off(M->p,o->ema_gain), rc=ptr_off(M->p,o->bessel_c), cg=ptr_off(M->p,o->bessel_cgain);
        CUdeviceptr hgn=ptr_off(M->p,o->holo_gain);
        void *a3c[] = {&E->d_pos,&E->psir,&E->psii,&E->qnr,&E->qni,&E->knr,&E->kni,&E->vnr,&E->vni,&E->ctrl_sig,
                       &M->sl2c_Rr[l],&M->sl2c_Ri[l],&use_rot,&sl->ortho_mr,&sl->ortho_mi,
                       &fl->zhr,&fl->zhi,&fl->ema_alpha,&fl->ema_beta,&egn,&sl->ema_rr,&sl->ema_ri,
                       &M->bessel_K[l],&rc,&fl->rv_pre,&cg,&fl->shr_pre,&fl->shi_pre,&hgn,&sl->holo_state,
                       &E->yc_r[0],&E->yc_i[0],&E->yc_r[1],&E->yc_i[1],&E->yc_r[2],&E->yc_i[2],&H};
        launch_s(FK.recur_3comp_t1, 3, (unsigned)H, 256, a3c, s);

        CUdeviceptr lom = ptr_off(M->p, o->loc_omega);
        void *al4[] = {&E->d_pos,&E->qnr,&E->qni,&E->knr,&E->kni,&E->vnr,&E->vni,
                       &lom,&fl->loc_beta,&fl->loc_gamma,&lc->loc_kv,
                       &E->loc_peak,&E->loc_z,&E->loc_ar,&E->loc_ai};
        launch_s(FK.local_t1_split4[E->kv_fp16], FAST_LOC_SPLITS, (unsigned)H, 256, al4, sloc);

        CU_CHK(FC.cuEventRecord(E->ev_loc, sloc));
        CU_CHK(FC.cuStreamWaitEvent(s, E->ev_loc, 0));

        CUdeviceptr lgn = ptr_off(M->p, o->loc_gain), hn = ptr_off(M->p, o->head_norm);
        unsigned gx_d = (unsigned)((D+3)/4);
        void *awo[] = {&E->yc_r[0],&E->yc_i[0],&E->yc_r[1],&E->yc_i[1],&E->yc_r[2],&E->yc_i[2],
                       &E->loc_peak,&E->loc_z,&E->loc_ar,&E->loc_ai,&lgn,&hn,
                       &fl->Wo,&fl->s_o,&E->cur_r,&E->cur_i,&E->mid_r,&E->mid_i,&D,&H};
        launch_s(FK.headnorm_wo_res_t1[prec], gx_d, 1, 128, awo, s);

        CUdeviceptr nw2 = ptr_off(M->p, o->norm2);
        unsigned gx_f = (unsigned)((F_pad+3)/4);
        void *af[] = {&E->mid_r,&E->mid_i,&nw2,&fl->W12,&fl->s_12,&E->s_r,&E->s_i,&D,&F,&F_pad};
        launch_s(FK.norm2_w12_swiglu_t1[prec], gx_f, 1, 128, af, s);

        void *a3[] = {&E->s_r,&E->s_i,&fl->W3,&fl->s_3,&E->mid_r,&E->mid_i,&E->cur_r,&E->cur_i,&D,&F_pad};
        launch_s(FK.w3_res_t1[prec], gx_d, 1, 128, a3, s);
    }

    /* Fused Final RMSNorm + Head-Norm phi + Complex PCG + B*u_K */
    CUdeviceptr nf = ptr_off(M->p, M->norm_f);
    CUdeviceptr rn_ptr = RG->want_cert_t1 ? RG->res_norm : 0;
    void *arn[] = {&E->cur_r,&E->cur_i,&nf,&RG->G,&RG->B,&RG->d_params,
                   &RG->psi_r,&RG->psi_i,&RG->phi_r,&RG->phi_i,&RG->dpsi_r,&RG->dpsi_i,&rn_ptr,&H};
    launch_s(RK.norm_solve_t1, (unsigned)H, 1, 256, arn, s);

    /* Single-pass FP16 LM head -> logits_base & E->logits (adjusted) + d_pos++ */
    void *alm[] = {&RG->psi_r,&RG->psi_i,&RG->dpsi_r,&RG->dpsi_i,&E->Wlm,&RG->d_params,
                   &RG->logits_base,&E->logits,&E->d_pos,&D};
    launch_s(RK.dual_lm_t1_f16, (VOCAB+3)/4, 1, 128, alm, s);

    if (with_argmax) {
        void *aa[] = {&E->logits, &E->d_tok};
        launch_s(FK.argmax256_to_tok, 1, 1, 256, aa, s);
    }
    if (with_online_upd) {
        CUdeviceptr tgt_ptr = with_argmax ? E->d_tok : RG->d_target;
        void *au[] = {&tgt_ptr,&RG->logits_base,&E->logits,&RG->emb_T,
                      &RG->phi_r,&RG->phi_i,&RG->G,&RG->B,&RG->d_params,&H};
        launch_s(RK.update_t1, (unsigned)H, 1, 256, au, s);
    }
}

static void ridge_gpu_bind_t1_graphs(RidgeGpuEngine *RG, StreamState *ST) {
    if (RG->graph_st == ST && RG->g_t1_read) return;
    ridge_gpu_destroy_graphs(RG);
    FastEngine *E = RG->E;
    CU_CHK(FC.cuStreamSynchronize(E->stream));
    CU_CHK(FC.cuStreamSynchronize(E->stream_loc));

    CUgraph g = NULL;
    CU_CHK(FC.cuStreamBeginCapture(E->stream, 0));
    ridge_record_t1_ops(RG, ST, 0, 0);
    CU_CHK(FC.cuStreamEndCapture(E->stream, &g));
    CU_CHK(FC.cuGraphInstantiateWithFlags(&RG->g_t1_read, g, 0));
    CU_CHK(FC.cuGraphDestroy(g));

    g = NULL;
    CU_CHK(FC.cuStreamBeginCapture(E->stream, 0));
    ridge_record_t1_ops(RG, ST, 1, 0);
    CU_CHK(FC.cuStreamEndCapture(E->stream, &g));
    CU_CHK(FC.cuGraphInstantiateWithFlags(&RG->g_t1_argmax, g, 0));
    CU_CHK(FC.cuGraphDestroy(g));

    g = NULL;
    CU_CHK(FC.cuStreamBeginCapture(E->stream, 0));
    ridge_record_t1_ops(RG, ST, 0, 1);
    CU_CHK(FC.cuStreamEndCapture(E->stream, &g));
    CU_CHK(FC.cuGraphInstantiateWithFlags(&RG->g_t1_online, g, 0));
    CU_CHK(FC.cuGraphDestroy(g));

    /* Update-only graph (useful when updating after observing external token) */
    g = NULL;
    int H = RG->H;
    CU_CHK(FC.cuStreamBeginCapture(E->stream, 0));
    {
        void *au[] = {&RG->d_target,&RG->logits_base,&E->logits,&RG->emb_T,
                      &RG->phi_r,&RG->phi_i,&RG->G,&RG->B,&RG->d_params,&H};
        launch_s(RK.update_t1, (unsigned)H, 1, 256, au, E->stream);
    }
    CU_CHK(FC.cuStreamEndCapture(E->stream, &g));
    CU_CHK(FC.cuGraphInstantiateWithFlags(&RG->g_t1_upd_only, g, 0));
    CU_CHK(FC.cuGraphDestroy(g));

    RG->graph_st = ST;
}

static void ridge_gpu_step_t1(RidgeGpuEngine *RG, StreamState *ST, int tok,
                              float *host_logits_adj, float *host_logits_base) {
    ridge_gpu_bind_t1_graphs(RG, ST);
    FastEngine *E = RG->E;
    CU_CHK(FC.cuMemcpyHtoDAsync(E->d_tok, &tok, sizeof(int), E->stream));
    CU_CHK(FC.cuGraphLaunch(RG->g_t1_read, E->stream));
    if (host_logits_adj)
        CU_CHK(FC.cuMemcpyDtoHAsync(host_logits_adj, E->logits, VOCAB * sizeof(float), E->stream));
    if (host_logits_base)
        CU_CHK(FC.cuMemcpyDtoHAsync(host_logits_base, RG->logits_base, VOCAB * sizeof(float), E->stream));
    CU_CHK(FC.cuStreamSynchronize(E->stream));
    ST->pos += 1;
}

/* Single fused T=1 CUDA-Graph step + online GPU Ridge update on observed target_tok! */
static void ridge_gpu_step_online_t1(RidgeGpuEngine *RG, StreamState *ST, int tok, int target_tok,
                                     float *host_logits_adj) {
    ridge_gpu_bind_t1_graphs(RG, ST);
    FastEngine *E = RG->E;
    CU_CHK(FC.cuMemcpyHtoDAsync(E->d_tok, &tok, sizeof(int), E->stream));
    CU_CHK(FC.cuMemcpyHtoDAsync(RG->d_target, &target_tok, sizeof(int), E->stream));
    CU_CHK(FC.cuGraphLaunch(RG->g_t1_online, E->stream));
    if (host_logits_adj)
        CU_CHK(FC.cuMemcpyDtoHAsync(host_logits_adj, E->logits, VOCAB * sizeof(float), E->stream));
    CU_CHK(FC.cuStreamSynchronize(E->stream));
    ST->pos += 1;
}

/* Update GPU Ridge state after external token observation (uses g_t1_upd_only graph) */
static void ridge_gpu_update_t1_after(RidgeGpuEngine *RG, StreamState *ST, int target_tok) {
    ridge_gpu_bind_t1_graphs(RG, ST);
    FastEngine *E = RG->E;
    CU_CHK(FC.cuMemcpyHtoDAsync(RG->d_target, &target_tok, sizeof(int), E->stream));
    CU_CHK(FC.cuGraphLaunch(RG->g_t1_upd_only, E->stream));
    CU_CHK(FC.cuStreamSynchronize(E->stream));
}

/* =========================================================================
   Record FP16-TC Chunk Ops + GPU Complex Spinor Ridge + TC-LM Head
   ========================================================================= */
static void ridge_record_tc_chunk_ops(RidgeGpuEngine *RG, StreamState *ST, int T,
                                      int speculative, int dual_base) {
    TcVerifier *TV = RG->TV;
    FastEngine *E = RG->E;
    Model *M = E->M; ModelCfg c = E->cfg;
    int D = c.dim, H = c.n_heads, F = c.ffn_dim, N_qkv = 3 * D + H, use_rot = c.ortho_rot;
    CUstream s = E->stream, sloc = E->stream_loc;
    BLAS_CHK(TK.setStream(G.blas, s));

    {
        CUdeviceptr er=ptr_off(M->p,M->emb_r), ei=ptr_off(M->p,M->emb_i), nw1=ptr_off(M->p,M->L[0].norm1);
        void *ae[] = {&E->c_tok,&er,&ei,&nw1,&E->c_cur_r,&E->c_cur_i,&E->C[0].n1_r,&E->C[0].n1_i,&T,&D};
        launch_s(FK.embed_norm1_chunk, (unsigned)T, 1, (unsigned)D, ae, s);
    }
    int rslot = -1, tstart = 0;
    CUdeviceptr null_p = 0;

    for (int l = 0; l < c.n_layers; l++) {
        LayerOff *o = &M->L[l]; FastLayerWeights *fl = &E->L[l];
        FastLayerCache *lc = &E->C[l]; StreamLayerState *sl = &ST->L[l];
        TcLayerWeights *tl = &TV->L[l];

        CUdeviceptr cr=ptr_off(M->p,o->conv_r), ci=ptr_off(M->p,o->conv_i);
        void *ac[] = {&lc->n1_r,&lc->n1_i,&cr,&ci,&sl->conv_r,&sl->conv_i,&TV->x_f16,
                      &lc->snap_conv_r,&lc->snap_conv_i,&speculative,&T,&D,&E->d_pos};
        launch_s(TK.conv8_to_f16, 1, 1, (unsigned)D, ac, s);

        tc_gemm(tl->B_qkv, TV->x_f16, TV->y_qkv_f32, T, 2 * N_qkv, 2 * D);

        CUdeviceptr cb = ptr_off(M->p, o->ctrl_b), lom = ptr_off(M->p, o->loc_omega);
        void *ap[] = {&TV->y_qkv_f32,&cb,&E->c_v0_r,&E->c_v0_i,&fl->vlam,&l,
                      &fl->qsh_half,&fl->ksh_half,&fl->phr_pre,&fl->phi_pre,&fl->geo_g,&lom,
                      &lc->qnr,&lc->qni,&lc->knr,&lc->kni,&lc->vnr,&lc->vni,
                      &lc->psir,&lc->psii,&lc->qrot_r,&lc->qrot_i,&lc->krot_r,&lc->krot_i,
                      &lc->ctrl_sig,&T,&H,&E->d_pos};
        launch_s(TK.unpack_qkv_prep, (unsigned)T, (unsigned)H, DH32, ap, s);

        CU_CHK(FC.cuEventRecord(E->ev_prep, s));
        CU_CHK(FC.cuStreamWaitEvent(sloc, E->ev_prep, 0));

        CUdeviceptr egn=ptr_off(M->p,o->ema_gain), rc=ptr_off(M->p,o->bessel_c), cg=ptr_off(M->p,o->bessel_cgain);
        CUdeviceptr hgn=ptr_off(M->p,o->holo_gain);
        void *a3c[] = {&lc->psir,&lc->psii,&lc->qnr,&lc->qni,&lc->knr,&lc->kni,&lc->vnr,&lc->vni,&lc->ctrl_sig,
                       &M->sl2c_Rr[l],&M->sl2c_Ri[l],&use_rot,&sl->ortho_mr,&sl->ortho_mi,
                       &fl->zhr,&fl->zhi,&fl->ema_alpha,&fl->ema_beta,&egn,&sl->ema_rr,&sl->ema_ri,
                       &M->bessel_K[l],&rc,&fl->rv_pre,&cg,&fl->shr_pre,&fl->shi_pre,&hgn,&sl->holo_state,
                       &E->c_yc_r[0],&E->c_yc_i[0],&E->c_yc_r[1],&E->c_yc_i[1],&E->c_yc_r[2],&E->c_yc_i[2],
                       &lc->snap_ortho_mr,&lc->snap_ortho_mi,&lc->snap_ema_rr,&lc->snap_ema_ri,&lc->snap_holo,
                       &speculative,&rslot,&tstart,&T,&H,&E->d_pos};
        launch_s(FK.recur_3comp_chunk_w1, 3, (unsigned)H, 256, a3c, s);

        CUdeviceptr lgn = ptr_off(M->p, o->loc_gain);
        void *aloc[] = {&lc->qrot_r,&lc->qrot_i,&lc->krot_r,&lc->krot_i,&lc->vnr,&lc->vni,
                        &fl->loc_beta,&fl->loc_gamma,&lgn,&lc->loc_kv,
                        &E->c_yc_r[3],&E->c_yc_i[3],&T,&H,&E->d_pos};
        if (T >= 32) launch_s(FK.local_chunk_ro[E->kv_fp16], (unsigned)((T + 7) / 8), (unsigned)H, 256, aloc, sloc);
        else         launch_s(FK.local_chunk_ro_split[E->kv_fp16], (unsigned)T, (unsigned)H, 256, aloc, sloc);
        if (!speculative) {
            int ncomm = ((T < STREAM_LOC_W) ? T : STREAM_LOC_W) * D;
            void *acm[] = {&lc->krot_r,&lc->krot_i,&lc->vnr,&lc->vni,&lc->loc_kv,&T,&H,&E->d_pos};
            launch_s(FK.commit_loc_ring[E->kv_fp16], (unsigned)((ncomm+255)/256), 1, 256, acm, sloc);
        }

        CU_CHK(FC.cuEventRecord(E->ev_loc, sloc));
        CU_CHK(FC.cuStreamWaitEvent(s, E->ev_loc, 0));

        CUdeviceptr hn = ptr_off(M->p, o->head_norm);
        void *as4[] = {&E->c_yc_r[0],&E->c_yc_i[0],&E->c_yc_r[1],&E->c_yc_i[1],
                       &E->c_yc_r[2],&E->c_yc_i[2],&E->c_yc_r[3],&E->c_yc_i[3],
                       &hn,&TV->x_f16,&T,&H};
        launch_s(TK.sum4_hn_f16, (unsigned)T, (unsigned)H, DH32, as4, s);

        tc_gemm(tl->B_o, TV->x_f16, TV->y_o_f32, T, 2 * D, 2 * D);

        CUdeviceptr nw2 = ptr_off(M->p, o->norm2);
        void *arn2[] = {&TV->y_o_f32,&E->c_cur_r,&E->c_cur_i,&nw2,&E->c_mid_r,&E->c_mid_i,
                        &TV->x_f16,&null_p,&null_p,&T,&D};
        launch_s(TK.res_norm_f16, (unsigned)T, 1, (unsigned)D, arn2, s);

        tc_gemm(tl->B_12, TV->x_f16, TV->y_12_f32, T, 4 * F, 2 * D);

        void *asw[] = {&TV->y_12_f32,&TV->x_f16,&T,&F};
        launch_s(TK.swiglu_f16, (unsigned)((T * F + 255) / 256), 1, 256, asw, s);

        tc_gemm(tl->B_3, TV->x_f16, TV->y_3_f32, T, 2 * D, 2 * F);

        if (l + 1 < c.n_layers) {
            CUdeviceptr nw1_next = ptr_off(M->p, M->L[l + 1].norm1);
            void *arn1[] = {&TV->y_3_f32,&E->c_mid_r,&E->c_mid_i,&nw1_next,&E->c_cur_r,&E->c_cur_i,
                            &null_p,&E->C[l + 1].n1_r,&E->C[l + 1].n1_i,&T,&D};
            launch_s(TK.res_norm_f16, (unsigned)T, 1, (unsigned)D, arn1, s);
        } else {
            CUdeviceptr nf = ptr_off(M->p, M->norm_f);
            void *arnf[] = {&TV->y_3_f32,&E->c_mid_r,&E->c_mid_i,&nf,&E->c_cur_r,&E->c_cur_i,
                            &TV->x_f16,&null_p,&null_p,&T,&D};
            launch_s(TK.res_norm_f16, (unsigned)T, 1, (unsigned)D, arnf, s);
        }
    }

    /* Insert parallel GPU Complex Spinor Ridge: grid = (H, T) -> x_adj_f16 */
    void *ars[] = {&TV->x_f16,&RG->G,&RG->B,&RG->d_params,
                   &RG->c_phi_r,&RG->c_phi_i,&RG->x_adj_f16,&H,&T};
    launch_s(RK.solve_add_chunk, (unsigned)H, (unsigned)T, 256, ars, s);

    /* Single TC-LM head on x_adj_f16 -> E->c_logits */
    tc_gemm(TV->B_lm, RG->x_adj_f16, E->c_logits, T, VOCAB, 2 * D);
    if (dual_base) {
        tc_gemm(TV->B_lm, TV->x_f16, RG->c_logits_base, T, VOCAB, 2 * D);
    }
    if (!speculative) {
        void *aadv[] = {&E->d_pos, &T};
        launch_s(TK.advance_pos, 1, 1, 1, aadv, s);
    }
    BLAS_CHK(TK.setStream(G.blas, NULL));
}

static void ridge_gpu_tc_chunk(RidgeGpuEngine *RG, StreamState *ST, const int *tokens, int T,
                               float *host_logits_adj, int speculative, int dual_base) {
    FastEngine *E = RG->E;
    if (RG->graph_st != ST) ridge_gpu_bind_t1_graphs(RG, ST);
    int sp = speculative ? 1 : 0;
    int db = dual_base ? 1 : 0;
    int pidx = pow2_idx(T);
    CU_CHK(FC.cuMemcpyHtoDAsync(E->c_tok, tokens, (size_t)T * sizeof(int), E->stream));
    if (pidx >= 0) {
        if (!RG->g_tc[db][sp][pidx]) {
            CU_CHK(FC.cuStreamSynchronize(E->stream));
            CUgraph g = NULL;
            CU_CHK(FC.cuStreamBeginCapture(E->stream, 0));
            ridge_record_tc_chunk_ops(RG, ST, T, sp, db);
            CU_CHK(FC.cuStreamEndCapture(E->stream, &g));
            CU_CHK(FC.cuGraphInstantiateWithFlags(&RG->g_tc[db][sp][pidx], g, 0));
            CU_CHK(FC.cuGraphDestroy(g));
        }
        CU_CHK(FC.cuGraphLaunch(RG->g_tc[db][sp][pidx], E->stream));
    } else {
        ridge_record_tc_chunk_ops(RG, ST, T, sp, db);
    }
    if (host_logits_adj) {
        CU_CHK(FC.cuMemcpyDtoHAsync(host_logits_adj, E->c_logits, (size_t)T * VOCAB * sizeof(float), E->stream));
    }
    CU_CHK(FC.cuStreamSynchronize(E->stream));
    if (!speculative) ST->pos += T;
}

/* Register-batched rank-A GPU Ridge commit after A bytes accepted/prefilled */
static void ridge_gpu_commit_chunk(RidgeGpuEngine *RG, const int *targets, int A, int use_base_logits) {
    if (A <= 0) return;
    FastEngine *E = RG->E;
    int H = RG->H;
    CU_CHK(FC.cuMemcpyHtoDAsync(RG->c_targets, targets, (size_t)A * sizeof(int), E->stream));
    CUdeviceptr lsrc = use_base_logits ? RG->c_logits_base : E->c_logits;
    void *ac[] = {&RG->c_targets,&lsrc,&RG->emb_T,&RG->c_phi_r,&RG->c_phi_i,
                  &RG->G,&RG->B,&RG->d_params,&H,&A};
    launch_s(RK.commit_chunk, (unsigned)H, 1, 256, ac, E->stream);
    CU_CHK(FC.cuStreamSynchronize(E->stream));
}

/* Compile a document span into a 128 KiB GPU Ridge shard using T=64 FP16-TC + register-batched commit */
static void ridge_gpu_compile_shard(RidgeGpuEngine *RG, StreamState *ST, const uint8_t *doc, int len,
                                    GpuRidgeShard *dst_shard) {
    FastEngine *E = RG->E;
    stream_state_reset(ST);
    fast_sync_state_in(E, ST);
    ridge_gpu_zero(RG);
    /* Temporarily disable Ridge logit injection and force gamma=1, weight=1 for clean shard compilation */
    GpuRidgeParams saved = RG->h_params;
    ridge_gpu_set_params(RG, saved.lambda, saved.alpha, 1.0f, 1.0f, saved.K, 0, 0);

    int toks[64], tgts[64];
    int n_steps = len - 1;
    for (int pos = 0; pos < n_steps; pos += 64) {
        int chunk = (n_steps - pos < 64) ? (n_steps - pos) : 64;
        for (int j = 0; j < chunk; j++) {
            toks[j] = doc[pos + j];
            tgts[j] = doc[pos + j + 1];
        }
        /* With enabled=0, E->c_logits IS exact base logits -> dual_base=0! */
        ridge_gpu_tc_chunk(RG, ST, toks, chunk, NULL, 0, 0);
        ridge_gpu_commit_chunk(RG, tgts, chunk, 0);
    }
    ridge_gpu_save_shard(RG, dst_shard);
    ridge_gpu_set_params(RG, saved.lambda, saved.alpha, saved.gamma, saved.weight,
                         saved.K, saved.enabled, saved.use_adj_res);
    CU_CHK(FC.cuStreamSynchronize(E->stream));
}

#endif
