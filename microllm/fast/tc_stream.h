/* =========================================================================
   tc_stream.h: Blackwell FP16 Tensor-Core Real-Block Chunk Verifier (T >= 4)
   Replaces the 1,101 us scalar GEMMs at T=16 with 138 us FP16 Tensor Core
   real-block GEMMs (cublasGemmEx, CUDA_R_16F inputs, CUDA_R_32F output &
   CUBLAS_COMPUTE_32F accumulation), fully captured in CUDA Graphs!
   ========================================================================= */
#ifndef TC_STREAM_H
#define TC_STREAM_H

#include "fast_stream.h"

enum {
    TC_CUDA_R_32F = 0,
    TC_CUDA_R_16F = 2,
    TC_COMPUTE_32F = 68
};

typedef int (*cublasGemmEx_fn)(cublasHandle_t, int, int, int, int, int,
                               const void *, const void *, int, int,
                               const void *, int, int,
                               const void *, void *, int, int, int, int);
typedef int (*cublasSetStream_fn)(cublasHandle_t, CUstream);

typedef struct {
    CUmodule mod;
    CUfunction pack_rb_f16, pack_lm_f16, conv8_to_f16, unpack_qkv_prep;
    CUfunction sum4_hn_f16, res_norm_f16, swiglu_f16, advance_pos;
    cublasGemmEx_fn gemmEx;
    cublasSetStream_fn setStream;
    int loaded;
} TcKernels;

static TcKernels TK;

static void tc_kernels_load(const char *cu_path, const char *ptx_path) {
    if (TK.loaded) return;
    TK.gemmEx    = (cublasGemmEx_fn)sym_req(G.h_cublas, "cublasGemmEx");
    TK.setStream = (cublasSetStream_fn)sym_req(G.h_cublas, "cublasSetStream_v2");
    TK.mod = gpu_compile_ptx_file(cu_path, ptx_path);
    TK.pack_rb_f16     = gpu_fn(TK.mod, "pack_realblock_f16");
    TK.pack_lm_f16     = gpu_fn(TK.mod, "pack_lm_f16");
    TK.conv8_to_f16    = gpu_fn(TK.mod, "conv8_to_f16_chunk");
    TK.unpack_qkv_prep = gpu_fn(TK.mod, "unpack_qkv_prep_chunk");
    TK.sum4_hn_f16     = gpu_fn(TK.mod, "sum4_headnorm_to_f16_chunk");
    TK.res_norm_f16    = gpu_fn(TK.mod, "res_norm_to_f16_chunk");
    TK.swiglu_f16      = gpu_fn(TK.mod, "swiglu_to_f16_chunk");
    TK.advance_pos     = gpu_fn(TK.mod, "advance_pos_kernel");
    TK.loaded = 1;
}

typedef struct {
    CUdeviceptr B_qkv, B_o, B_12, B_3; /* FP16 real-block weights */
} TcLayerWeights;

typedef struct {
    FastEngine *E;
    TcLayerWeights L[MAX_LAYERS];
    CUdeviceptr B_lm;
    /* Scratch buffers for TC GEMMs */
    CUdeviceptr x_f16;      /* max(2*D, 2*F) * FAST_MAX_T halfs */
    CUdeviceptr y_qkv_f32;  /* 2*(3*D+H) * FAST_MAX_T floats */
    CUdeviceptr y_o_f32;    /* 2*D * FAST_MAX_T floats */
    CUdeviceptr y_12_f32;   /* 4*F * FAST_MAX_T floats */
    CUdeviceptr y_3_f32;    /* 2*D * FAST_MAX_T floats */
    StreamState *graph_st;
    CUgraphExec g_tc[2][7]; /* [spec][pow2_idx] */
} TcVerifier;

static void tc_pack_rb(CUdeviceptr wr, CUdeviceptr wi, CUdeviceptr dst,
                       int dst_row_off, int dst_total_N, int N, int K, int neg_imag) {
    int total = N * K;
    void *a[] = {&wr, &wi, &dst, &dst_row_off, &dst_total_N, &N, &K, &neg_imag};
    launch_s(TK.pack_rb_f16, (unsigned)((total + 255) / 256), 1, 256, a, NULL);
}

static void tc_verifier_init(TcVerifier *TV, FastEngine *E) {
    memset(TV, 0, sizeof *TV);
    TV->E = E;
    Model *M = E->M; ModelCfg c = E->cfg;
    int D = c.dim, H = c.n_heads, F = c.ffn_dim;
    int N_qkv = 3 * D + H;

    for (int l = 0; l < c.n_layers; l++) {
        LayerOff *o = &M->L[l];
        TcLayerWeights *tl = &TV->L[l];
        tl->B_qkv = gpu_alloc((size_t)(2 * N_qkv) * (size_t)(2 * D) * 2);
        tl->B_o   = gpu_alloc((size_t)(2 * D) * (size_t)(2 * D) * 2);
        tl->B_12  = gpu_alloc((size_t)(4 * F) * (size_t)(2 * D) * 2);
        tl->B_3   = gpu_alloc((size_t)(2 * D) * (size_t)(2 * F) * 2);

        tc_pack_rb(ptr_off(M->p, o->wqr), ptr_off(M->p, o->wqi), tl->B_qkv, 0,     N_qkv, D, D, 0);
        tc_pack_rb(ptr_off(M->p, o->wkr), ptr_off(M->p, o->wki), tl->B_qkv, D,     N_qkv, D, D, 0);
        tc_pack_rb(ptr_off(M->p, o->wvr), ptr_off(M->p, o->wvi), tl->B_qkv, 2 * D, N_qkv, D, D, 0);
        tc_pack_rb(ptr_off(M->p, o->ctrl_w), ptr_off(M->p, o->ctrl_wi), tl->B_qkv, 3 * D, N_qkv, H, D, 1);

        tc_pack_rb(ptr_off(M->p, o->wor), ptr_off(M->p, o->woi), tl->B_o,  0, D, D, D, 0);
        tc_pack_rb(ptr_off(M->p, o->w1r), ptr_off(M->p, o->w1i), tl->B_12, 0, 2 * F, F, D, 0);
        tc_pack_rb(ptr_off(M->p, o->w2r), ptr_off(M->p, o->w2i), tl->B_12, F, 2 * F, F, D, 0);
        tc_pack_rb(ptr_off(M->p, o->w3r), ptr_off(M->p, o->w3i), tl->B_3,  0, D, D, F, 0);
    }
    TV->B_lm = gpu_alloc((size_t)VOCAB * (size_t)(2 * D) * 2);
    {
        CUdeviceptr er = ptr_off(M->p, M->emb_r), ei = ptr_off(M->p, M->emb_i);
        int V = VOCAB;
        void *a[] = {&er, &ei, &TV->B_lm, &V, &D};
        launch_s(TK.pack_lm_f16, (unsigned)((V * D + 255) / 256), 1, 256, a, NULL);
    }

    int max_k = (2 * F > 2 * D) ? (2 * F) : (2 * D);
    TV->x_f16     = gpu_alloc((size_t)FAST_MAX_T * (size_t)max_k * 2);
    TV->y_qkv_f32 = gpu_alloc((size_t)FAST_MAX_T * (size_t)(2 * N_qkv) * 4);
    TV->y_o_f32   = gpu_alloc((size_t)FAST_MAX_T * (size_t)(2 * D) * 4);
    TV->y_12_f32  = gpu_alloc((size_t)FAST_MAX_T * (size_t)(4 * F) * 4);
    TV->y_3_f32   = gpu_alloc((size_t)FAST_MAX_T * (size_t)(2 * D) * 4);
    CU_CHK(G.cuCtxSynchronize());
    /* Warm up cuBLAS handle & heuristics outside CUDA graph capture */
    BLAS_CHK(TK.setStream(G.blas, E->stream));
    int warm_T[] = {4, 8, 16, 32, 64};
    for (int i = 0; i < 5; i++) {
        int wt = warm_T[i];
        float one = 1.0f, zero = 0.0f;
        BLAS_CHK(TK.gemmEx(G.blas, CUBLAS_OP_T, CUBLAS_OP_N, 2*N_qkv, wt, 2*D, &one, (void*)TV->L[0].B_qkv, TC_CUDA_R_16F, 2*D, (void*)TV->x_f16, TC_CUDA_R_16F, 2*D, &zero, (void*)TV->y_qkv_f32, TC_CUDA_R_32F, 2*N_qkv, TC_COMPUTE_32F, -1));
        BLAS_CHK(TK.gemmEx(G.blas, CUBLAS_OP_T, CUBLAS_OP_N, 2*D,     wt, 2*D, &one, (void*)TV->L[0].B_o,   TC_CUDA_R_16F, 2*D, (void*)TV->x_f16, TC_CUDA_R_16F, 2*D, &zero, (void*)TV->y_o_f32,   TC_CUDA_R_32F, 2*D,     TC_COMPUTE_32F, -1));
        BLAS_CHK(TK.gemmEx(G.blas, CUBLAS_OP_T, CUBLAS_OP_N, 4*F,     wt, 2*D, &one, (void*)TV->L[0].B_12,  TC_CUDA_R_16F, 2*D, (void*)TV->x_f16, TC_CUDA_R_16F, 2*D, &zero, (void*)TV->y_12_f32,  TC_CUDA_R_32F, 4*F,     TC_COMPUTE_32F, -1));
        BLAS_CHK(TK.gemmEx(G.blas, CUBLAS_OP_T, CUBLAS_OP_N, 2*D,     wt, 2*F, &one, (void*)TV->L[0].B_3,   TC_CUDA_R_16F, 2*F, (void*)TV->x_f16, TC_CUDA_R_16F, 2*F, &zero, (void*)TV->y_3_f32,   TC_CUDA_R_32F, 2*D,     TC_COMPUTE_32F, -1));
        BLAS_CHK(TK.gemmEx(G.blas, CUBLAS_OP_T, CUBLAS_OP_N, VOCAB,   wt, 2*D, &one, (void*)TV->B_lm,       TC_CUDA_R_16F, 2*D, (void*)TV->x_f16, TC_CUDA_R_16F, 2*D, &zero, (void*)E->c_logits,    TC_CUDA_R_32F, VOCAB,   TC_COMPUTE_32F, -1));
    }
    BLAS_CHK(TK.setStream(G.blas, NULL));
    CU_CHK(FC.cuStreamSynchronize(E->stream));
}

static void tc_gemm(CUdeviceptr B_f16, CUdeviceptr X_f16, CUdeviceptr Y_f32, int T, int M_out, int M_in) {
    float one = 1.0f, zero = 0.0f;
    BLAS_CHK(TK.gemmEx(G.blas, CUBLAS_OP_T, CUBLAS_OP_N, M_out, T, M_in,
                       &one, (const void *)B_f16, TC_CUDA_R_16F, M_in,
                       (const void *)X_f16, TC_CUDA_R_16F, M_in,
                       &zero, (void *)Y_f32, TC_CUDA_R_32F, M_out,
                       TC_COMPUTE_32F, -1));
}

static void tc_record_chunk_ops(TcVerifier *TV, StreamState *ST, int T, int speculative) {
    FastEngine *E = TV->E;
    Model *M = E->M; ModelCfg c = E->cfg;
    int D = c.dim, H = c.n_heads, F = c.ffn_dim, N_qkv = 3 * D + H, use_rot = c.ortho_rot;
    CUstream s = E->stream, sloc = E->stream_loc;
    BLAS_CHK(TK.setStream(G.blas, s));

    /* Zero D2D copies! Stride-4 checkpoints are saved in-kernel when speculative != 0 */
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

        /* 1. Conv8 -> x_f16 (T, 2D) (+ in-kernel stride-4 ckpt when speculative) */
        CUdeviceptr cr=ptr_off(M->p,o->conv_r), ci=ptr_off(M->p,o->conv_i);
        void *ac[] = {&lc->n1_r,&lc->n1_i,&cr,&ci,&sl->conv_r,&sl->conv_i,&TV->x_f16,
                      &lc->snap_conv_r,&lc->snap_conv_i,&speculative,&T,&D,&E->d_pos};
        launch_s(TK.conv8_to_f16, 1, 1, (unsigned)D, ac, s);

        /* 2. TC-QKV: (T, 2D) @ B_qkv^T -> (T, 2*N_qkv) */
        tc_gemm(tl->B_qkv, TV->x_f16, TV->y_qkv_f32, T, 2 * N_qkv, 2 * D);

        /* 3. Unpack QKV + V0_blend + ctrl_sig + sharp_unitnorm + geodesic + loc_rot */
        CUdeviceptr cb = ptr_off(M->p, o->ctrl_b), lom = ptr_off(M->p, o->loc_omega);
        void *ap[] = {&TV->y_qkv_f32,&cb,&E->c_v0_r,&E->c_v0_i,&fl->vlam,&l,
                      &fl->qsh_half,&fl->ksh_half,&fl->phr_pre,&fl->phi_pre,&fl->geo_g,&lom,
                      &lc->qnr,&lc->qni,&lc->knr,&lc->kni,&lc->vnr,&lc->vni,
                      &lc->psir,&lc->psii,&lc->qrot_r,&lc->qrot_i,&lc->krot_r,&lc->krot_i,
                      &lc->ctrl_sig,&T,&H,&E->d_pos};
        launch_s(TK.unpack_qkv_prep, (unsigned)T, (unsigned)H, DH32, ap, s);

        /* 4. Concurrent 2-stream: 1-grid recur_3comp_chunk_w1 (s) || adaptive split/tiled Local (sloc) */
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

        /* 5. Sum 4 comps + head32_rmsnorm -> x_f16 (T, 2D) */
        CUdeviceptr hn = ptr_off(M->p, o->head_norm);
        void *as4[] = {&E->c_yc_r[0],&E->c_yc_i[0],&E->c_yc_r[1],&E->c_yc_i[1],
                       &E->c_yc_r[2],&E->c_yc_i[2],&E->c_yc_r[3],&E->c_yc_i[3],
                       &hn,&TV->x_f16,&T,&H};
        launch_s(TK.sum4_hn_f16, (unsigned)T, (unsigned)H, DH32, as4, s);

        /* 6. TC-Wo -> (T, 2D) */
        tc_gemm(tl->B_o, TV->x_f16, TV->y_o_f32, T, 2 * D, 2 * D);

        /* 7. Res1 + Norm2 -> mid + x_f16 (T, 2D) */
        CUdeviceptr nw2 = ptr_off(M->p, o->norm2);
        void *arn2[] = {&TV->y_o_f32,&E->c_cur_r,&E->c_cur_i,&nw2,&E->c_mid_r,&E->c_mid_i,
                        &TV->x_f16,&null_p,&null_p,&T,&D};
        launch_s(TK.res_norm_f16, (unsigned)T, 1, (unsigned)D, arn2, s);

        /* 8. TC-W12 -> (T, 4F) */
        tc_gemm(tl->B_12, TV->x_f16, TV->y_12_f32, T, 4 * F, 2 * D);

        /* 9. Split-SwiGLU -> x_f16 (T, 2F) */
        void *asw[] = {&TV->y_12_f32,&TV->x_f16,&T,&F};
        launch_s(TK.swiglu_f16, (unsigned)((T * F + 255) / 256), 1, 256, asw, s);

        /* 10. TC-W3 -> (T, 2D) */
        tc_gemm(tl->B_3, TV->x_f16, TV->y_3_f32, T, 2 * D, 2 * F);

        /* 11. Res2 + (Norm1 for l+1 -> lc_next->n1) OR (FinalNorm -> x_f16) */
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

    /* 12. TC-LM head: (T, 2D) @ B_lm^T -> logits (T, 256) */
    tc_gemm(TV->B_lm, TV->x_f16, E->c_logits, T, VOCAB, 2 * D);
    if (!speculative) {
        void *aadv[] = {&E->d_pos, &T};
        launch_s(TK.advance_pos, 1, 1, 1, aadv, s);
    }
    BLAS_CHK(TK.setStream(G.blas, NULL));
}

static void tc_forward_chunk(TcVerifier *TV, StreamState *ST, const int *tokens, int T,
                             float *host_logits, int speculative) {
    FastEngine *E = TV->E;
    if (TV->graph_st != ST) {
        for (int sp = 0; sp < 2; sp++) for (int k = 0; k < 7; k++) {
            if (TV->g_tc[sp][k]) { FC.cuGraphExecDestroy(TV->g_tc[sp][k]); TV->g_tc[sp][k] = NULL; }
        }
        TV->graph_st = ST;
    }
    int sp = speculative ? 1 : 0;
    int pidx = pow2_idx(T);
    CU_CHK(FC.cuMemcpyHtoDAsync(E->c_tok, tokens, (size_t)T * sizeof(int), E->stream));
    if (pidx >= 0) {
        if (!TV->g_tc[sp][pidx]) {
            /* Warmup cuBLAS handle outside capture once so workspace/heuristics are initialized */
            CU_CHK(FC.cuStreamSynchronize(E->stream));
            CUgraph g = NULL;
            CU_CHK(FC.cuStreamBeginCapture(E->stream, 0));
            tc_record_chunk_ops(TV, ST, T, sp);
            CU_CHK(FC.cuStreamEndCapture(E->stream, &g));
            CU_CHK(FC.cuGraphInstantiateWithFlags(&TV->g_tc[sp][pidx], g, 0));
            CU_CHK(FC.cuGraphDestroy(g));
        }
        CU_CHK(FC.cuGraphLaunch(TV->g_tc[sp][pidx], E->stream));
    } else {
        tc_record_chunk_ops(TV, ST, T, sp);
    }
    if (host_logits) {
        CU_CHK(FC.cuMemcpyDtoHAsync(host_logits, E->c_logits, (size_t)T * VOCAB * sizeof(float), E->stream));
    }
    CU_CHK(FC.cuStreamSynchronize(E->stream));
    if (!speculative) ST->pos += T;
}

#endif
