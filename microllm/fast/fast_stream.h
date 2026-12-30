/* =========================================================================
   fast_stream.h (v2): High-Occupancy, L2-Resident, 2-Stream Fork/Join
   CUDA-Graphed Streaming Engine for Spinor (T=1 AND T=4/8/16/32/64!)
   ========================================================================= */
#ifndef FAST_STREAM_H
#define FAST_STREAM_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef void *CUgraph;
typedef void *CUgraphExec;
typedef void *CUevent;

enum { FAST_PREC_F32 = 0, FAST_PREC_F16 = 1, FAST_PREC_I8 = 2 };
enum { FAST_MAX_T = 64, FAST_LOC_SPLITS = 4, FAST_MAX_CKPTS = 16 };

typedef struct {
    CUresult (*cuStreamCreate)(CUstream *, unsigned int);
    CUresult (*cuStreamDestroy)(CUstream);
    CUresult (*cuStreamSynchronize)(CUstream);
    CUresult (*cuStreamBeginCapture)(CUstream, int);
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph *);
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec *, CUgraph, unsigned long long);
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream);
    CUresult (*cuGraphDestroy)(CUgraph);
    CUresult (*cuGraphExecDestroy)(CUgraphExec);
    CUresult (*cuEventCreate)(CUevent *, unsigned int);
    CUresult (*cuEventDestroy)(CUevent);
    CUresult (*cuEventRecord)(CUevent, CUstream);
    CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned int);
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
    CUresult (*cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
    CUresult (*cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
    int loaded;
} FastCudaApi;

static FastCudaApi FC;

static void fast_cuda_api_init(void) {
    if (FC.loaded) return;
    FC.cuStreamCreate  = sym_req(G.h_cuda, "cuStreamCreate");
    FC.cuStreamDestroy = sym_req(G.h_cuda, "cuStreamDestroy_v2");
    FC.cuStreamSynchronize = sym_req(G.h_cuda, "cuStreamSynchronize");
    FC.cuStreamBeginCapture = sym_req(G.h_cuda, "cuStreamBeginCapture_v2");
    FC.cuStreamEndCapture = sym_req(G.h_cuda, "cuStreamEndCapture");
    FC.cuGraphInstantiateWithFlags = sym_req(G.h_cuda, "cuGraphInstantiateWithFlags");
    FC.cuGraphLaunch = sym_req(G.h_cuda, "cuGraphLaunch");
    FC.cuGraphDestroy = sym_req(G.h_cuda, "cuGraphDestroy");
    FC.cuGraphExecDestroy = sym_req(G.h_cuda, "cuGraphExecDestroy");
    FC.cuEventCreate = sym_req(G.h_cuda, "cuEventCreate");
    FC.cuEventDestroy = sym_req(G.h_cuda, "cuEventDestroy_v2");
    FC.cuEventRecord = sym_req(G.h_cuda, "cuEventRecord");
    FC.cuStreamWaitEvent = sym_req(G.h_cuda, "cuStreamWaitEvent");
    FC.cuMemcpyHtoDAsync = sym_req(G.h_cuda, "cuMemcpyHtoDAsync_v2");
    FC.cuMemcpyDtoHAsync = sym_req(G.h_cuda, "cuMemcpyDtoHAsync_v2");
    FC.cuMemcpyDtoDAsync = sym_req(G.h_cuda, "cuMemcpyDtoDAsync_v2");
    FC.loaded = 1;
}

typedef struct {
    CUmodule mod;
    CUfunction pack_cx_f32, pack_cx_f16, pack_cx_i8, precompute_static_params;
    CUfunction pack_kv_f32, pack_kv_f16, unpack_kv_f32, unpack_kv_f16;
    CUfunction embed_norm1_conv8_t1, norm1_conv8_t1, prep_qkv_heads_t1, recur_3comp_t1;
    CUfunction local_t1_split4[2];
    CUfunction qkv_ctrl_t1[3], headnorm_wo_res_t1[3], norm2_w12_swiglu_t1[3], w3_res_t1[3], final_lm_t1[3];
    CUfunction argmax256_to_tok;
    CUfunction embed_norm1_chunk, norm1_chunk, conv8_chunk, prep_qkv_heads_chunk;
    CUfunction recur_3comp_chunk_w1, recur_3comp_chunk_w0, ortho_ema_chunk, holo_fast_chunk;
    CUfunction local_chunk_ro[2], local_chunk_ro_split[2], commit_loc_ring[2], sum4_headnorm_chunk;
    CUfunction qkv_ctrl_chunk[3], wo_res_chunk[3], w12_swiglu_chunk[3], w3_res_chunk[3], lm_chunk[3];
    int loaded;
} FastKernels;

static FastKernels FK;

static void fast_kernels_load(const char *cu_path, const char *ptx_path) {
    if (FK.loaded) return;
    fast_cuda_api_init();
    FK.mod = gpu_compile_ptx_file(cu_path, ptx_path);
    FK.pack_cx_f32 = gpu_fn(FK.mod, "pack_cx_f32");
    FK.pack_cx_f16 = gpu_fn(FK.mod, "pack_cx_f16");
    FK.pack_cx_i8  = gpu_fn(FK.mod, "pack_cx_i8");
    FK.precompute_static_params = gpu_fn(FK.mod, "precompute_static_params");
    FK.pack_kv_f32   = gpu_fn(FK.mod, "pack_loc_kv_f32");
    FK.pack_kv_f16   = gpu_fn(FK.mod, "pack_loc_kv_f16");
    FK.unpack_kv_f32 = gpu_fn(FK.mod, "unpack_loc_kv_f32");
    FK.unpack_kv_f16 = gpu_fn(FK.mod, "unpack_loc_kv_f16");

    FK.embed_norm1_conv8_t1 = gpu_fn(FK.mod, "embed_norm1_conv8_t1");
    FK.norm1_conv8_t1       = gpu_fn(FK.mod, "norm1_conv8_t1");
    FK.prep_qkv_heads_t1    = gpu_fn(FK.mod, "prep_qkv_heads_t1");
    FK.recur_3comp_t1       = gpu_fn(FK.mod, "recur_3comp_t1");
    FK.local_t1_split4[0]   = gpu_fn(FK.mod, "local_t1_split4_f32");
    FK.local_t1_split4[1]   = gpu_fn(FK.mod, "local_t1_split4_f16");
    FK.argmax256_to_tok     = gpu_fn(FK.mod, "argmax256_to_tok");

    FK.qkv_ctrl_t1[0]        = gpu_fn(FK.mod, "qkv_ctrl_t1_f32");
    FK.qkv_ctrl_t1[1]        = gpu_fn(FK.mod, "qkv_ctrl_t1_f16");
    FK.qkv_ctrl_t1[2]        = gpu_fn(FK.mod, "qkv_ctrl_t1_i8");
    FK.headnorm_wo_res_t1[0] = gpu_fn(FK.mod, "headnorm_wo_res_t1_f32");
    FK.headnorm_wo_res_t1[1] = gpu_fn(FK.mod, "headnorm_wo_res_t1_f16");
    FK.headnorm_wo_res_t1[2] = gpu_fn(FK.mod, "headnorm_wo_res_t1_i8");
    FK.norm2_w12_swiglu_t1[0]= gpu_fn(FK.mod, "norm2_w12_swiglu_t1_f32");
    FK.norm2_w12_swiglu_t1[1]= gpu_fn(FK.mod, "norm2_w12_swiglu_t1_f16");
    FK.norm2_w12_swiglu_t1[2]= gpu_fn(FK.mod, "norm2_w12_swiglu_t1_i8");
    FK.w3_res_t1[0]          = gpu_fn(FK.mod, "w3_res_t1_f32");
    FK.w3_res_t1[1]          = gpu_fn(FK.mod, "w3_res_t1_f16");
    FK.w3_res_t1[2]          = gpu_fn(FK.mod, "w3_res_t1_i8");
    FK.final_lm_t1[0]        = gpu_fn(FK.mod, "final_lm_t1_f32");
    FK.final_lm_t1[1]        = gpu_fn(FK.mod, "final_lm_t1_f16");
    FK.final_lm_t1[2]        = gpu_fn(FK.mod, "final_lm_t1_i8");

    FK.embed_norm1_chunk    = gpu_fn(FK.mod, "embed_norm1_chunk");
    FK.norm1_chunk          = gpu_fn(FK.mod, "norm1_chunk");
    FK.conv8_chunk          = gpu_fn(FK.mod, "conv8_chunk");
    FK.prep_qkv_heads_chunk = gpu_fn(FK.mod, "prep_qkv_heads_chunk");
    FK.recur_3comp_chunk_w1 = gpu_fn(FK.mod, "recur_3comp_chunk_w1");
    FK.recur_3comp_chunk_w0 = gpu_fn(FK.mod, "recur_3comp_chunk_w0");
    FK.ortho_ema_chunk      = gpu_fn(FK.mod, "ortho_ema_chunk");
    FK.holo_fast_chunk      = gpu_fn(FK.mod, "holo_fast_chunk");
    FK.local_chunk_ro[0]    = gpu_fn(FK.mod, "local_chunk_ro_f32");
    FK.local_chunk_ro[1]    = gpu_fn(FK.mod, "local_chunk_ro_f16");
    FK.local_chunk_ro_split[0] = gpu_fn(FK.mod, "local_chunk_ro_split_f32");
    FK.local_chunk_ro_split[1] = gpu_fn(FK.mod, "local_chunk_ro_split_f16");
    FK.commit_loc_ring[0]   = gpu_fn(FK.mod, "commit_loc_ring_f32");
    FK.commit_loc_ring[1]   = gpu_fn(FK.mod, "commit_loc_ring_f16");
    FK.sum4_headnorm_chunk  = gpu_fn(FK.mod, "sum4_headnorm_chunk");

    FK.qkv_ctrl_chunk[0]    = gpu_fn(FK.mod, "qkv_ctrl_chunk_f32");
    FK.qkv_ctrl_chunk[1]    = gpu_fn(FK.mod, "qkv_ctrl_chunk_f16");
    FK.qkv_ctrl_chunk[2]    = gpu_fn(FK.mod, "qkv_ctrl_chunk_i8");
    FK.wo_res_chunk[0]      = gpu_fn(FK.mod, "wo_res_chunk_f32");
    FK.wo_res_chunk[1]      = gpu_fn(FK.mod, "wo_res_chunk_f16");
    FK.wo_res_chunk[2]      = gpu_fn(FK.mod, "wo_res_chunk_i8");
    FK.w12_swiglu_chunk[0]  = gpu_fn(FK.mod, "w12_swiglu_chunk_f32");
    FK.w12_swiglu_chunk[1]  = gpu_fn(FK.mod, "w12_swiglu_chunk_f16");
    FK.w12_swiglu_chunk[2]  = gpu_fn(FK.mod, "w12_swiglu_chunk_i8");
    FK.w3_res_chunk[0]      = gpu_fn(FK.mod, "w3_res_chunk_f32");
    FK.w3_res_chunk[1]      = gpu_fn(FK.mod, "w3_res_chunk_f16");
    FK.w3_res_chunk[2]      = gpu_fn(FK.mod, "w3_res_chunk_i8");
    FK.lm_chunk[0]          = gpu_fn(FK.mod, "lm_chunk_f32");
    FK.lm_chunk[1]          = gpu_fn(FK.mod, "lm_chunk_f16");
    FK.lm_chunk[2]          = gpu_fn(FK.mod, "lm_chunk_i8");
    FK.loaded = 1;
}

static void launch_s(CUfunction fn, unsigned gx, unsigned gy, unsigned bx, void **args, CUstream s) {
    CU_CHK(G.cuLaunchKernel(fn, gx, gy, 1, bx, 1, 1, 0, s, args, NULL));
}

typedef struct {
    CUdeviceptr Wqkv, Wo, W12, W3;
    CUdeviceptr s_qkv, s_o, s_12, s_3;
    CUdeviceptr zhr, zhi, ema_alpha, ema_beta;
    CUdeviceptr rv_pre, shr_pre, shi_pre;
    CUdeviceptr phr_pre, phi_pre, geo_g;
    CUdeviceptr qsh_half, ksh_half, loc_beta, loc_gamma, vlam;
} FastLayerWeights;

typedef struct {
    CUdeviceptr loc_kv; /* packed float4 (FP32) or uint2 half4 (FP16/INT8) */
    CUdeviceptr n1_r, n1_i;
    CUdeviceptr psir, psii, qnr, qni, knr, kni, vnr, vni;
    CUdeviceptr qrot_r, qrot_i, krot_r, krot_i;
    CUdeviceptr ctrl_sig;
    CUdeviceptr snap_conv_r, snap_conv_i;
    CUdeviceptr snap_ortho_mr, snap_ortho_mi;
    CUdeviceptr snap_ema_rr, snap_ema_ri;
    CUdeviceptr snap_holo;
} FastLayerCache;

typedef struct {
    Model *M;
    ModelCfg cfg;
    int prec, kv_fp16, F_pad;
    CUstream stream, stream_loc, stream_holo;
    CUevent ev_prep, ev_loc, ev_holo;
    FastLayerWeights L[MAX_LAYERS];
    CUdeviceptr Wlm, s_lm;

    /* T=1 scratch */
    CUdeviceptr d_tok, d_pos;
    CUdeviceptr cur_r, cur_i, mid_r, mid_i, m1_r, m1_i;
    CUdeviceptr qr, qi, kr, ki, vr, vi, v0_r, v0_i;
    CUdeviceptr qnr, qni, knr, kni, vnr, vni, psir, psii, ctrl_sig;
    CUdeviceptr yc_r[3], yc_i[3];
    CUdeviceptr loc_peak, loc_z, loc_ar, loc_ai;
    CUdeviceptr s_r, s_i, logits;

    /* Chunk scratch (T <= FAST_MAX_T) */
    CUdeviceptr c_tok;
    CUdeviceptr c_cur_r, c_cur_i, c_mid_r, c_mid_i, c_m1_r, c_m1_i;
    CUdeviceptr c_qr, c_qi, c_kr, c_ki, c_vr, c_vi, c_v0_r, c_v0_i;
    CUdeviceptr c_yc_r[4], c_yc_i[4], c_yn_r, c_yn_i, c_n2_r, c_n2_i, c_s_r, c_s_i;
    CUdeviceptr c_logits;
    FastLayerCache C[MAX_LAYERS];

    /* Captured CUDA Graphs bound to a specific StreamState */
    StreamState *graph_st;
    CUgraphExec g_step, g_step_argmax;
    /* Captured chunk graphs for T=4, 8, 16, 32, 64 (speculative=0 and speculative=1) */
    CUgraphExec g_chunk[2][7]; /* idx: 0->1,1->2,2->4,3->8,4->16,5->32,6->64 */
} FastEngine;

static void pack_matrix(int prec, CUdeviceptr wr, CUdeviceptr wi,
                        CUdeviceptr dst, CUdeviceptr scales,
                        int out_rows, int in_cols, int in_pad, int neg_imag) {
    int total = out_rows * in_pad;
    if (prec == FAST_PREC_F32) {
        void *a[] = {&wr, &wi, &dst, &out_rows, &in_cols, &in_pad, &neg_imag};
        launch_s(FK.pack_cx_f32, (unsigned)((total + 255) / 256), 1, 256, a, NULL);
    } else if (prec == FAST_PREC_F16) {
        void *a[] = {&wr, &wi, &dst, &out_rows, &in_cols, &in_pad, &neg_imag};
        launch_s(FK.pack_cx_f16, (unsigned)((total + 255) / 256), 1, 256, a, NULL);
    } else {
        void *a[] = {&wr, &wi, &dst, &scales, &out_rows, &in_cols, &in_pad, &neg_imag};
        launch_s(FK.pack_cx_i8, (unsigned)out_rows, 1, 128, a, NULL);
    }
}

static size_t elem_bytes(int prec) { return (prec == FAST_PREC_F32) ? 8 : (prec == FAST_PREC_F16 ? 4 : 2); }

static void fast_engine_init(FastEngine *E, Model *M, StreamState *ST_prebuild, int prec) {
    memset(E, 0, sizeof *E);
    E->M = M; E->cfg = M->cfg; E->prec = prec;
    E->kv_fp16 = (prec != FAST_PREC_F32) ? 1 : 0;
    ModelCfg c = M->cfg;
    int D = c.dim, H = c.n_heads, F = c.ffn_dim;
    int F_pad = (F + 31) & ~31;
    E->F_pad = F_pad;
    size_t eb = elem_bytes(prec);

    stream_prebuild_model(M, ST_prebuild);
    CU_CHK(FC.cuStreamCreate(&E->stream, 0));
    CU_CHK(FC.cuStreamCreate(&E->stream_holo, 1));
    CU_CHK(FC.cuStreamCreate(&E->stream_loc, 1));
    CU_CHK(FC.cuEventCreate(&E->ev_prep, 2)); /* CU_EVENT_DISABLE_TIMING = 2 */
    CU_CHK(FC.cuEventCreate(&E->ev_holo, 2));
    CU_CHK(FC.cuEventCreate(&E->ev_loc,  2));

    for (int l = 0; l < c.n_layers; l++) {
        LayerOff *o = &M->L[l];
        FastLayerWeights *fl = &E->L[l];
        int qkv_rows = 3 * D + H;
        fl->Wqkv = gpu_alloc((size_t)qkv_rows * (size_t)D * eb);
        fl->Wo   = gpu_alloc((size_t)D * (size_t)D * eb);
        fl->W12  = gpu_alloc((size_t)(2 * F) * (size_t)D * eb);
        fl->W3   = gpu_alloc((size_t)D * (size_t)F_pad * eb);
        if (prec == FAST_PREC_I8) {
            fl->s_qkv = gpu_alloc((size_t)qkv_rows * sizeof(float));
            fl->s_o   = gpu_alloc((size_t)D * sizeof(float));
            fl->s_12  = gpu_alloc((size_t)(2 * F) * sizeof(float));
            fl->s_3   = gpu_alloc((size_t)D * sizeof(float));
        }
        size_t rs = (size_t)D * eb;
        pack_matrix(prec, ptr_off(M->p, o->wqr), ptr_off(M->p, o->wqi), fl->Wqkv, fl->s_qkv, D, D, D, 0);
        pack_matrix(prec, ptr_off(M->p, o->wkr), ptr_off(M->p, o->wki), fl->Wqkv + (size_t)D*rs,
                    prec==FAST_PREC_I8 ? fl->s_qkv+(size_t)D*4 : 0, D, D, D, 0);
        pack_matrix(prec, ptr_off(M->p, o->wvr), ptr_off(M->p, o->wvi), fl->Wqkv + (size_t)(2*D)*rs,
                    prec==FAST_PREC_I8 ? fl->s_qkv+(size_t)(2*D)*4 : 0, D, D, D, 0);
        pack_matrix(prec, ptr_off(M->p, o->ctrl_w), ptr_off(M->p, o->ctrl_wi), fl->Wqkv + (size_t)(3*D)*rs,
                    prec==FAST_PREC_I8 ? fl->s_qkv+(size_t)(3*D)*4 : 0, H, D, D, 1);
        pack_matrix(prec, ptr_off(M->p, o->wor), ptr_off(M->p, o->woi), fl->Wo, fl->s_o, D, D, D, 0);

        CUdeviceptr tmp1 = gpu_alloc((size_t)F*(size_t)D*eb), tmp2 = gpu_alloc((size_t)F*(size_t)D*eb);
        CUdeviceptr ts1 = (prec==FAST_PREC_I8) ? gpu_alloc((size_t)F*4) : 0;
        CUdeviceptr ts2 = (prec==FAST_PREC_I8) ? gpu_alloc((size_t)F*4) : 0;
        pack_matrix(prec, ptr_off(M->p, o->w1r), ptr_off(M->p, o->w1i), tmp1, ts1, F, D, D, 0);
        pack_matrix(prec, ptr_off(M->p, o->w2r), ptr_off(M->p, o->w2i), tmp2, ts2, F, D, D, 0);
        for (int f = 0; f < F; f++) {
            CU_CHK(G.cuMemcpyDtoD(fl->W12 + (size_t)(2*f)*rs,   tmp1 + (size_t)f*rs, rs));
            CU_CHK(G.cuMemcpyDtoD(fl->W12 + (size_t)(2*f+1)*rs, tmp2 + (size_t)f*rs, rs));
            if (prec == FAST_PREC_I8) {
                CU_CHK(G.cuMemcpyDtoD(fl->s_12 + (size_t)(2*f)*4,   ts1 + (size_t)f*4, 4));
                CU_CHK(G.cuMemcpyDtoD(fl->s_12 + (size_t)(2*f+1)*4, ts2 + (size_t)f*4, 4));
            }
        }
        G.cuMemFree(tmp1); G.cuMemFree(tmp2);
        if (ts1) G.cuMemFree(ts1);
        if (ts2) G.cuMemFree(ts2);
        pack_matrix(prec, ptr_off(M->p, o->w3r), ptr_off(M->p, o->w3i), fl->W3, fl->s_3, D, F, F_pad, 0);

        fl->zhr = gpu_alloc((size_t)(H*EMA_M*DH32)*4); fl->zhi = gpu_alloc((size_t)(H*EMA_M*DH32)*4);
        fl->ema_alpha = gpu_alloc((size_t)(H*EMA_M)*4); fl->ema_beta = gpu_alloc((size_t)H*4);
        fl->rv_pre = gpu_alloc((size_t)(H*64)*4);
        fl->shr_pre = gpu_alloc((size_t)D*4); fl->shi_pre = gpu_alloc((size_t)D*4);
        fl->phr_pre = gpu_alloc((size_t)D*4); fl->phi_pre = gpu_alloc((size_t)D*4);
        fl->geo_g = gpu_alloc((size_t)H*4); fl->qsh_half = gpu_alloc((size_t)H*4);
        fl->ksh_half = gpu_alloc((size_t)H*4); fl->loc_beta = gpu_alloc((size_t)H*4);
        fl->loc_gamma = gpu_alloc((size_t)H*4); fl->vlam = gpu_alloc(4);

        CUdeviceptr ezr=ptr_off(M->p,o->ema_zr), ezi=ptr_off(M->p,o->ema_zi);
        CUdeviceptr eal=ptr_off(M->p,o->ema_alpha), ebe=ptr_off(M->p,o->ema_beta);
        CUdeviceptr brr=ptr_off(M->p,o->bessel_r), sp=ptr_off(M->p,o->s_pole);
        CUdeviceptr gp=ptr_off(M->p,o->geo_pole), gg=ptr_off(M->p,o->geo_gamma);
        CUdeviceptr qs=ptr_off(M->p,o->q_sharp), ks=ptr_off(M->p,o->k_sharp);
        CUdeviceptr lb=ptr_off(M->p,o->loc_beta), lg=ptr_off(M->p,o->loc_gamma);
        CUdeviceptr vl=(c.use_v0_skip && l>=1) ? ptr_off(M->p,o->vlam) : fl->vlam;
        int has_vlam=(c.use_v0_skip && l>=1) ? 1 : 0;
        void *ap[] = {&ezr,&ezi,&eal,&ebe,&brr,&sp,&gp,&gg,&qs,&ks,&lb,&lg,&vl,&has_vlam,
                      &fl->zhr,&fl->zhi,&fl->ema_alpha,&fl->ema_beta,&fl->rv_pre,
                      &fl->shr_pre,&fl->shi_pre,&fl->phr_pre,&fl->phi_pre,&fl->geo_g,
                      &fl->qsh_half,&fl->ksh_half,&fl->loc_beta,&fl->loc_gamma,&fl->vlam,&H};
        launch_s(FK.precompute_static_params, (unsigned)H, 1, DH32, ap, NULL);
    }

    E->Wlm = gpu_alloc((size_t)VOCAB*(size_t)D*eb);
    if (prec == FAST_PREC_I8) E->s_lm = gpu_alloc((size_t)VOCAB*4);
    pack_matrix(prec, ptr_off(M->p, M->emb_r), ptr_off(M->p, M->emb_i), E->Wlm, E->s_lm, VOCAB, D, D, 1);

    E->d_tok = gpu_alloc(4); E->d_pos = gpu_alloc(4);
    size_t df = (size_t)D * 4;
    E->cur_r = gpu_alloc(df); E->cur_i = gpu_alloc(df);
    E->mid_r = gpu_alloc(df); E->mid_i = gpu_alloc(df);
    E->m1_r  = gpu_alloc(df); E->m1_i  = gpu_alloc(df);
    E->qr = gpu_alloc(df); E->qi = gpu_alloc(df);
    E->kr = gpu_alloc(df); E->ki = gpu_alloc(df);
    E->vr = gpu_alloc(df); E->vi = gpu_alloc(df);
    E->v0_r = gpu_alloc(df); E->v0_i = gpu_alloc(df);
    E->qnr = gpu_alloc(df); E->qni = gpu_alloc(df);
    E->knr = gpu_alloc(df); E->kni = gpu_alloc(df);
    E->vnr = gpu_alloc(df); E->vni = gpu_alloc(df);
    E->psir = gpu_alloc(df); E->psii = gpu_alloc(df);
    E->ctrl_sig = gpu_alloc((size_t)H * 4);
    for (int k = 0; k < 3; k++) { E->yc_r[k] = gpu_alloc(df); E->yc_i[k] = gpu_alloc(df); }
    E->loc_peak = gpu_alloc((size_t)(H * FAST_LOC_SPLITS) * 4);
    E->loc_z    = gpu_alloc((size_t)(H * FAST_LOC_SPLITS) * 4);
    E->loc_ar   = gpu_alloc((size_t)(H * FAST_LOC_SPLITS * DH32) * 4);
    E->loc_ai   = gpu_alloc((size_t)(H * FAST_LOC_SPLITS * DH32) * 4);
    E->s_r = gpu_alloc((size_t)F_pad * 4); E->s_i = gpu_alloc((size_t)F_pad * 4);
    E->logits = gpu_alloc(VOCAB * 4);

    size_t tdf = (size_t)FAST_MAX_T * (size_t)D * 4;
    size_t tff = (size_t)FAST_MAX_T * (size_t)F_pad * 4;
    size_t thf = (size_t)FAST_MAX_T * (size_t)H * 4;
    E->c_tok = gpu_alloc((size_t)FAST_MAX_T * 4);
    E->c_cur_r = gpu_alloc(tdf); E->c_cur_i = gpu_alloc(tdf);
    E->c_mid_r = gpu_alloc(tdf); E->c_mid_i = gpu_alloc(tdf);
    E->c_m1_r  = gpu_alloc(tdf); E->c_m1_i  = gpu_alloc(tdf);
    E->c_qr = gpu_alloc(tdf); E->c_qi = gpu_alloc(tdf);
    E->c_kr = gpu_alloc(tdf); E->c_ki = gpu_alloc(tdf);
    E->c_vr = gpu_alloc(tdf); E->c_vi = gpu_alloc(tdf);
    E->c_v0_r = gpu_alloc(tdf); E->c_v0_i = gpu_alloc(tdf);
    for (int k = 0; k < 4; k++) { E->c_yc_r[k] = gpu_alloc(tdf); E->c_yc_i[k] = gpu_alloc(tdf); }
    E->c_yn_r = gpu_alloc(tdf); E->c_yn_i = gpu_alloc(tdf);
    E->c_n2_r = gpu_alloc(tdf); E->c_n2_i = gpu_alloc(tdf);
    E->c_s_r  = gpu_alloc(tff); E->c_s_i  = gpu_alloc(tff);
    E->c_logits = gpu_alloc((size_t)FAST_MAX_T * VOCAB * 4);

    size_t kv_bytes = (size_t)(H * STREAM_LOC_W * DH32) * (E->kv_fp16 ? 8 : 16);
    for (int l = 0; l < c.n_layers; l++) {
        FastLayerCache *lc = &E->C[l];
        lc->loc_kv = gpu_alloc(kv_bytes); gpu_zero(lc->loc_kv, kv_bytes / 4);
        lc->n1_r = gpu_alloc(tdf); lc->n1_i = gpu_alloc(tdf);
        lc->psir = gpu_alloc(tdf); lc->psii = gpu_alloc(tdf);
        lc->qnr  = gpu_alloc(tdf); lc->qni  = gpu_alloc(tdf);
        lc->knr  = gpu_alloc(tdf); lc->kni  = gpu_alloc(tdf);
        lc->vnr  = gpu_alloc(tdf); lc->vni  = gpu_alloc(tdf);
        lc->qrot_r = gpu_alloc(tdf); lc->qrot_i = gpu_alloc(tdf);
        lc->krot_r = gpu_alloc(tdf); lc->krot_i = gpu_alloc(tdf);
        lc->ctrl_sig = gpu_alloc(thf);
        lc->snap_conv_r = gpu_alloc((size_t)FAST_MAX_CKPTS*(size_t)(8*D)*4);
        lc->snap_conv_i = gpu_alloc((size_t)FAST_MAX_CKPTS*(size_t)(8*D)*4);
        lc->snap_ortho_mr = gpu_alloc((size_t)FAST_MAX_CKPTS*(size_t)(H*DH32*DH32)*4);
        lc->snap_ortho_mi = gpu_alloc((size_t)FAST_MAX_CKPTS*(size_t)(H*DH32*DH32)*4);
        lc->snap_ema_rr = gpu_alloc((size_t)FAST_MAX_CKPTS*(size_t)(H*EMA_M*DH32)*4);
        lc->snap_ema_ri = gpu_alloc((size_t)FAST_MAX_CKPTS*(size_t)(H*EMA_M*DH32)*4);
        lc->snap_holo   = gpu_alloc((size_t)FAST_MAX_CKPTS*(size_t)(H*128)*4);
    }
    CU_CHK(G.cuCtxSynchronize());
}

/* Sync planar ST->loc_* <-> packed E->C[l].loc_kv and ST->pos -> d_pos */
static void fast_sync_state_in(FastEngine *E, const StreamState *ST) {
    ModelCfg c = E->cfg;
    int n = c.n_heads * STREAM_LOC_W * DH32;
    for (int l = 0; l < c.n_layers; l++) {
        const StreamLayerState *sl = &ST->L[l];
        void *a[] = {(void*)&sl->loc_kr,(void*)&sl->loc_ki,(void*)&sl->loc_vr,(void*)&sl->loc_vi,&E->C[l].loc_kv,&n};
        launch_s(E->kv_fp16 ? FK.pack_kv_f16 : FK.pack_kv_f32, (unsigned)((n+255)/256), 1, 256, a, E->stream);
    }
    int p = ST->pos;
    CU_CHK(FC.cuMemcpyHtoDAsync(E->d_pos, &p, sizeof(int), E->stream));
    CU_CHK(FC.cuStreamSynchronize(E->stream));
}

static void fast_sync_state_out(FastEngine *E, StreamState *ST) {
    ModelCfg c = E->cfg;
    int n = c.n_heads * STREAM_LOC_W * DH32;
    for (int l = 0; l < c.n_layers; l++) {
        StreamLayerState *sl = &ST->L[l];
        void *a[] = {&E->C[l].loc_kv, &sl->loc_kr, &sl->loc_ki, &sl->loc_vr, &sl->loc_vi, &n};
        launch_s(E->kv_fp16 ? FK.unpack_kv_f16 : FK.unpack_kv_f32, (unsigned)((n+255)/256), 1, 256, a, E->stream);
    }
    CU_CHK(FC.cuStreamSynchronize(E->stream));
}

static void fast_record_t1_ops(FastEngine *E, StreamState *ST, int with_argmax) {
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

        /* Fork: run recur_3comp_t1 on s AND 4-way split-K Local on sloc CONCURRENTLY! */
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

        /* Join sloc -> s */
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
    CUdeviceptr nf = ptr_off(M->p, M->norm_f);
    void *alm[] = {&E->cur_r,&E->cur_i,&nf,&E->Wlm,&E->s_lm,&E->logits,&E->d_pos,&D};
    launch_s(FK.final_lm_t1[prec], (VOCAB+3)/4, 1, 128, alm, s);
    if (with_argmax) {
        void *aa[] = {&E->logits, &E->d_tok};
        launch_s(FK.argmax256_to_tok, 1, 1, 256, aa, s);
    }
}

static void fast_snapshot_nonring(FastEngine *E, const StreamState *ST, CUstream s) {
    ModelCfg c = E->cfg; int D = c.dim, H = c.n_heads;
    for (int l = 0; l < c.n_layers; l++) {
        const StreamLayerState *sl = &ST->L[l]; FastLayerCache *lc = &E->C[l];
        CU_CHK(FC.cuMemcpyDtoDAsync(lc->snap_conv_r, sl->conv_r, (size_t)(8*D)*4, s));
        CU_CHK(FC.cuMemcpyDtoDAsync(lc->snap_conv_i, sl->conv_i, (size_t)(8*D)*4, s));
        CU_CHK(FC.cuMemcpyDtoDAsync(lc->snap_ortho_mr, sl->ortho_mr, (size_t)(H*DH32*DH32)*4, s));
        CU_CHK(FC.cuMemcpyDtoDAsync(lc->snap_ortho_mi, sl->ortho_mi, (size_t)(H*DH32*DH32)*4, s));
        CU_CHK(FC.cuMemcpyDtoDAsync(lc->snap_ema_rr, sl->ema_rr, (size_t)(H*EMA_M*DH32)*4, s));
        CU_CHK(FC.cuMemcpyDtoDAsync(lc->snap_ema_ri, sl->ema_ri, (size_t)(H*EMA_M*DH32)*4, s));
        CU_CHK(FC.cuMemcpyDtoDAsync(lc->snap_holo, sl->holo_state, (size_t)(H*128)*4, s));
    }
}

static void fast_restore_nonring(FastEngine *E, StreamState *ST, CUstream s) {
    ModelCfg c = E->cfg; int D = c.dim, H = c.n_heads;
    for (int l = 0; l < c.n_layers; l++) {
        StreamLayerState *sl = &ST->L[l]; const FastLayerCache *lc = &E->C[l];
        CU_CHK(FC.cuMemcpyDtoDAsync(sl->conv_r, lc->snap_conv_r, (size_t)(8*D)*4, s));
        CU_CHK(FC.cuMemcpyDtoDAsync(sl->conv_i, lc->snap_conv_i, (size_t)(8*D)*4, s));
        CU_CHK(FC.cuMemcpyDtoDAsync(sl->ortho_mr, lc->snap_ortho_mr, (size_t)(H*DH32*DH32)*4, s));
        CU_CHK(FC.cuMemcpyDtoDAsync(sl->ortho_mi, lc->snap_ortho_mi, (size_t)(H*DH32*DH32)*4, s));
        CU_CHK(FC.cuMemcpyDtoDAsync(sl->ema_rr, lc->snap_ema_rr, (size_t)(H*EMA_M*DH32)*4, s));
        CU_CHK(FC.cuMemcpyDtoDAsync(sl->ema_ri, lc->snap_ema_ri, (size_t)(H*EMA_M*DH32)*4, s));
        CU_CHK(FC.cuMemcpyDtoDAsync(sl->holo_state, lc->snap_holo, (size_t)(H*128)*4, s));
    }
}

static void fast_record_chunk_ops(FastEngine *E, StreamState *ST, int T, int speculative) {
    Model *M = E->M; ModelCfg c = E->cfg;
    int D = c.dim, H = c.n_heads, F = c.ffn_dim, F_pad = E->F_pad, prec = E->prec, use_rot = c.ortho_rot;
    unsigned gy_t = (unsigned)((T + 7) / 8);
    CUstream s = E->stream, sloc = E->stream_loc;

    /* Zero D2D copies! Stride-4 checkpoints are saved in-kernel when speculative != 0 */
    {
        CUdeviceptr er=ptr_off(M->p,M->emb_r), ei=ptr_off(M->p,M->emb_i), nw1=ptr_off(M->p,M->L[0].norm1);
        void *ae[] = {&E->c_tok,&er,&ei,&nw1,&E->c_cur_r,&E->c_cur_i,&E->C[0].n1_r,&E->C[0].n1_i,&T,&D};
        launch_s(FK.embed_norm1_chunk, (unsigned)T, 1, (unsigned)D, ae, s);
    }
    int wout = 1, rslot = -1, tstart = 0;
    for (int l = 0; l < c.n_layers; l++) {
        LayerOff *o = &M->L[l]; FastLayerWeights *fl = &E->L[l];
        FastLayerCache *lc = &E->C[l]; StreamLayerState *sl = &ST->L[l];
        if (l > 0) {
            CUdeviceptr nw1 = ptr_off(M->p, o->norm1);
            void *an1[] = {&E->c_cur_r,&E->c_cur_i,&nw1,&lc->n1_r,&lc->n1_i,&T,&D};
            launch_s(FK.norm1_chunk, (unsigned)T, 1, (unsigned)D, an1, s);
        }
        CUdeviceptr cr=ptr_off(M->p,o->conv_r), ci=ptr_off(M->p,o->conv_i);
        void *ac[] = {&lc->n1_r,&lc->n1_i,&cr,&ci,&sl->conv_r,&sl->conv_i,&E->c_m1_r,&E->c_m1_i,
                      &lc->snap_conv_r,&lc->snap_conv_i,&speculative,&rslot,&tstart,&T,&D,&E->d_pos,&wout};
        launch_s(FK.conv8_chunk, 1, 1, (unsigned)D, ac, s);

        CUdeviceptr cb = ptr_off(M->p, o->ctrl_b);
        unsigned gx_qkv = (unsigned)((3*D+H+3)/4);
        void *aq[] = {&E->c_m1_r,&E->c_m1_i,&fl->Wqkv,&fl->s_qkv,&cb,&E->c_v0_r,&E->c_v0_i,&fl->vlam,
                      &E->c_qr,&E->c_qi,&E->c_kr,&E->c_ki,&E->c_vr,&E->c_vi,&E->c_v0_r,&E->c_v0_i,
                      &lc->ctrl_sig,&T,&D,&H,&l};
        launch_s(FK.qkv_ctrl_chunk[prec], gx_qkv, gy_t, 128, aq, s);

        CUdeviceptr lom = ptr_off(M->p, o->loc_omega);
        void *ap[] = {&E->c_qr,&E->c_qi,&E->c_kr,&E->c_ki,&E->c_vr,&E->c_vi,
                      &fl->qsh_half,&fl->ksh_half,&fl->phr_pre,&fl->phi_pre,&fl->geo_g,&lom,
                      &lc->qnr,&lc->qni,&lc->knr,&lc->kni,&lc->vnr,&lc->vni,
                      &lc->psir,&lc->psii,&lc->qrot_r,&lc->qrot_i,&lc->krot_r,&lc->krot_i,&T,&H,&E->d_pos};
        launch_s(FK.prep_qkv_heads_chunk, (unsigned)T, (unsigned)H, DH32, ap, s);

        /* Fork: 1-grid recur_3comp_chunk_w1 (s) || adaptive split/tiled Local (sloc)! */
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
                       &hn,&E->c_yn_r,&E->c_yn_i,&T,&H};
        launch_s(FK.sum4_headnorm_chunk, (unsigned)T, (unsigned)H, DH32, as4, s);

        unsigned gx_d = (unsigned)((D+3)/4);
        void *awo[] = {&E->c_yn_r,&E->c_yn_i,&fl->Wo,&fl->s_o,&E->c_cur_r,&E->c_cur_i,&E->c_mid_r,&E->c_mid_i,&T,&D};
        launch_s(FK.wo_res_chunk[prec], gx_d, gy_t, 128, awo, s);

        CUdeviceptr nw2 = ptr_off(M->p, o->norm2);
        void *an2[] = {&E->c_mid_r,&E->c_mid_i,&nw2,&E->c_n2_r,&E->c_n2_i,&T,&D};
        launch_s(FK.norm1_chunk, (unsigned)T, 1, (unsigned)D, an2, s);

        unsigned gx_f = (unsigned)((F_pad+3)/4);
        void *af[] = {&E->c_n2_r,&E->c_n2_i,&fl->W12,&fl->s_12,&E->c_s_r,&E->c_s_i,&T,&D,&F,&F_pad};
        launch_s(FK.w12_swiglu_chunk[prec], gx_f, gy_t, 128, af, s);

        void *aw3[] = {&E->c_s_r,&E->c_s_i,&fl->W3,&fl->s_3,&E->c_mid_r,&E->c_mid_i,&E->c_cur_r,&E->c_cur_i,&T,&D,&F_pad};
        launch_s(FK.w3_res_chunk[prec], gx_d, gy_t, 128, aw3, s);
    }
    CUdeviceptr nf = ptr_off(M->p, M->norm_f);
    void *anf[] = {&E->c_cur_r,&E->c_cur_i,&nf,&E->c_n2_r,&E->c_n2_i,&T,&D};
    launch_s(FK.norm1_chunk, (unsigned)T, 1, (unsigned)D, anf, s);
    int adv = speculative ? 0 : 1;
    void *alm[] = {&E->c_n2_r,&E->c_n2_i,&E->Wlm,&E->s_lm,&E->c_logits,&E->d_pos,&T,&D,&adv};
    launch_s(FK.lm_chunk[prec], (VOCAB+3)/4, gy_t, 128, alm, s);
}

static void fast_destroy_graphs(FastEngine *E) {
    if (E->g_step) { FC.cuGraphExecDestroy(E->g_step); E->g_step = NULL; }
    if (E->g_step_argmax) { FC.cuGraphExecDestroy(E->g_step_argmax); E->g_step_argmax = NULL; }
    for (int s = 0; s < 2; s++) for (int k = 0; k < 7; k++) {
        if (E->g_chunk[s][k]) { FC.cuGraphExecDestroy(E->g_chunk[s][k]); E->g_chunk[s][k] = NULL; }
    }
    E->graph_st = NULL;
}

static void fast_bind_graph(FastEngine *E, StreamState *ST) {
    if (E->graph_st == ST && E->g_step) return;
    fast_destroy_graphs(E);
    CU_CHK(FC.cuStreamSynchronize(E->stream));
    CU_CHK(FC.cuStreamSynchronize(E->stream_loc));
    CUgraph g1 = NULL, g2 = NULL;

    CU_CHK(FC.cuStreamBeginCapture(E->stream, 0));
    fast_record_t1_ops(E, ST, 0);
    CU_CHK(FC.cuStreamEndCapture(E->stream, &g1));
    CU_CHK(FC.cuGraphInstantiateWithFlags(&E->g_step, g1, 0));
    CU_CHK(FC.cuGraphDestroy(g1));

    CU_CHK(FC.cuStreamBeginCapture(E->stream, 0));
    fast_record_t1_ops(E, ST, 1);
    CU_CHK(FC.cuStreamEndCapture(E->stream, &g2));
    CU_CHK(FC.cuGraphInstantiateWithFlags(&E->g_step_argmax, g2, 0));
    CU_CHK(FC.cuGraphDestroy(g2));

    E->graph_st = ST;
}

static int pow2_idx(int T) {
    if (T==1) return 0;
    if (T==2) return 1;
    if (T==4) return 2;
    if (T==8) return 3;
    if (T==16) return 4;
    if (T==32) return 5;
    if (T==64) return 6;
    return -1;
}

static void fast_step_t1(FastEngine *E, StreamState *ST, int tok, float *host_logits) {
    fast_bind_graph(E, ST);
    CU_CHK(FC.cuMemcpyHtoDAsync(E->d_tok, &tok, sizeof(int), E->stream));
    CU_CHK(FC.cuGraphLaunch(E->g_step, E->stream));
    if (host_logits) CU_CHK(FC.cuMemcpyDtoHAsync(host_logits, E->logits, VOCAB * sizeof(float), E->stream));
    CU_CHK(FC.cuStreamSynchronize(E->stream));
    ST->pos += 1;
}

static int fast_step_t1_greedy(FastEngine *E, StreamState *ST) {
    fast_bind_graph(E, ST);
    int out_tok = 0;
    CU_CHK(FC.cuGraphLaunch(E->g_step_argmax, E->stream));
    CU_CHK(FC.cuMemcpyDtoHAsync(&out_tok, E->d_tok, sizeof(int), E->stream));
    CU_CHK(FC.cuStreamSynchronize(E->stream));
    ST->pos += 1;
    return out_tok;
}

/* CUDA-graphed chunk forward for power-of-2 T in {1,2,4,8,16,32,64} (direct fallback for other T) */
static void fast_forward_chunk(FastEngine *E, StreamState *ST, const int *tokens, int T,
                               float *host_logits, int speculative) {
    fast_bind_graph(E, ST);
    int sp = speculative ? 1 : 0;
    int pidx = pow2_idx(T);
    CU_CHK(FC.cuMemcpyHtoDAsync(E->c_tok, tokens, (size_t)T * sizeof(int), E->stream));
    if (pidx >= 0) {
        if (!E->g_chunk[sp][pidx]) {
            CUgraph g = NULL;
            CU_CHK(FC.cuStreamBeginCapture(E->stream, 0));
            fast_record_chunk_ops(E, ST, T, sp);
            CU_CHK(FC.cuStreamEndCapture(E->stream, &g));
            CU_CHK(FC.cuGraphInstantiateWithFlags(&E->g_chunk[sp][pidx], g, 0));
            CU_CHK(FC.cuGraphDestroy(g));
        }
        CU_CHK(FC.cuGraphLaunch(E->g_chunk[sp][pidx], E->stream));
    } else {
        fast_record_chunk_ops(E, ST, T, sp);
    }
    if (host_logits) {
        CU_CHK(FC.cuMemcpyDtoHAsync(host_logits, E->c_logits, (size_t)T * VOCAB * sizeof(float), E->stream));
    }
    CU_CHK(FC.cuStreamSynchronize(E->stream));
    if (!speculative) ST->pos += T;
}

/* Zero-D2D-copy stride-4 transactional commit!
   If A == T: zero restore, zero replay, only commit_loc_ring (~3 us!).
   If A < T: load stride-4 checkpoint slot=(A>>2) directly inside conv8 & recur_3comp
   and replay ONLY rem=(A&3) (0..3) steps! Zero 56x D2D copies! */
static void fast_commit_speculative(FastEngine *E, StreamState *ST, int A, int T) {
    Model *M = E->M; ModelCfg c = E->cfg;
    int D = c.dim, H = c.n_heads, use_rot = c.ortho_rot;
    CUstream s = E->stream, sloc = E->stream_loc;

    if (A < T) {
        int rslot = A >> 2;
        int tstart = rslot << 2;
        int save0 = 0, wout = 0;
        for (int l = 0; l < c.n_layers; l++) {
            LayerOff *o = &M->L[l]; FastLayerWeights *fl = &E->L[l];
            FastLayerCache *lc = &E->C[l]; StreamLayerState *sl = &ST->L[l];
            CUdeviceptr cr=ptr_off(M->p,o->conv_r), ci=ptr_off(M->p,o->conv_i);
            void *ac[] = {&lc->n1_r,&lc->n1_i,&cr,&ci,&sl->conv_r,&sl->conv_i,&E->c_m1_r,&E->c_m1_i,
                          &lc->snap_conv_r,&lc->snap_conv_i,&save0,&rslot,&tstart,&A,&D,&E->d_pos,&wout};
            launch_s(FK.conv8_chunk, 1, 1, (unsigned)D, ac, s);

            CUdeviceptr egn=ptr_off(M->p,o->ema_gain), rc=ptr_off(M->p,o->bessel_c), cg=ptr_off(M->p,o->bessel_cgain);
            CUdeviceptr hgn=ptr_off(M->p,o->holo_gain);
            void *a3c[] = {&lc->psir,&lc->psii,&lc->qnr,&lc->qni,&lc->knr,&lc->kni,&lc->vnr,&lc->vni,&lc->ctrl_sig,
                           &M->sl2c_Rr[l],&M->sl2c_Ri[l],&use_rot,&sl->ortho_mr,&sl->ortho_mi,
                           &fl->zhr,&fl->zhi,&fl->ema_alpha,&fl->ema_beta,&egn,&sl->ema_rr,&sl->ema_ri,
                           &M->bessel_K[l],&rc,&fl->rv_pre,&cg,&fl->shr_pre,&fl->shi_pre,&hgn,&sl->holo_state,
                           &E->c_yc_r[0],&E->c_yc_i[0],&E->c_yc_r[1],&E->c_yc_i[1],&E->c_yc_r[2],&E->c_yc_i[2],
                           &lc->snap_ortho_mr,&lc->snap_ortho_mi,&lc->snap_ema_rr,&lc->snap_ema_ri,&lc->snap_holo,
                           &save0,&rslot,&tstart,&A,&H,&E->d_pos};
            launch_s(FK.recur_3comp_chunk_w0, 3, (unsigned)H, 256, a3c, s);
        }
    }
    if (A > 0) {
        int ncomm = ((A < STREAM_LOC_W) ? A : STREAM_LOC_W) * D;
        for (int l = 0; l < c.n_layers; l++) {
            FastLayerCache *lc = &E->C[l];
            void *acm[] = {&lc->krot_r,&lc->krot_i,&lc->vnr,&lc->vni,&lc->loc_kv,&A,&H,&E->d_pos};
            launch_s(FK.commit_loc_ring[E->kv_fp16], (unsigned)((ncomm+255)/256), 1, 256, acm, sloc);
        }
        CU_CHK(FC.cuEventRecord(E->ev_loc, sloc));
        CU_CHK(FC.cuStreamWaitEvent(s, E->ev_loc, 0));
    }
    int new_pos = ST->pos + A;
    CU_CHK(FC.cuMemcpyHtoDAsync(E->d_pos, &new_pos, sizeof(int), s));
    CU_CHK(FC.cuStreamSynchronize(s));
    ST->pos = new_pos;
}

#endif
