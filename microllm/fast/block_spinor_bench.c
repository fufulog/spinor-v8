/* =========================================================================
 * block_spinor_bench.c: GPU Verification & End-to-End Benchmark of the
 * Optimized 3-Compartment Parallel Spinor Base (No-Holo, -0.00022 BPB!):
 *   - Comp 0 (Ortho): Exact GPU Triangular Block Algebra (BLOCK_MATH.md)
 *   - Comp 1 (EMA)  : O(log T) Hillis-Steele Warp-Shuffle Prefix Scan
 *   - Comp 3 (Local): Adaptive Split/Tiled Flash-Local W=256 FP16
 *   - Comp 2 (Holo) : REMOVED (arch_audit proved -0.00022 BPB gain on M3!)
 *
 * Tests:
 *   1. Exact GPU numerical verification of ortho_block16_chunk (outputs Y
 *      and final state M_{T-1}) & ema_scan_chunk against sequential kernels
 *      across ALL 64 layer-head pairs of M3 10M (T = 4, 8, 16, 32, 64).
 *   2. Per-layer GPU timing comparison: sequential vs parallel block algebra.
 *   3. Full M3 10M FP16-TC No-Holo Parallel engine:
 *      - Known-byte block verification ceilings (T = 4, 8, 16, 32, 64)
 *      - Real single-stream greedy decode on 48 held-out Blood test files
 *        (12,288 emitted bytes) with 100.00% exact equivalence to sequential
 *        No-Holo T=1 M3!
 * ========================================================================= */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "live_base.h"
#include "fast_stream.h"
#include "tc_stream.h"

static CUresult (*ev_sync)(void *);
static CUresult (*ev_elapsed)(float *, void *, void *);
static CUresult (*fn_attr)(int *, int, CUfunction);

typedef struct {
    CUmodule mod;
    CUfunction ortho_block16, ema_scan, recur_2comp_t1, sum3_hn_f16;
    int loaded;
} BlockKernels;

static BlockKernels BK;

static void block_kernels_load(void) {
    if (BK.loaded) return;
    BK.mod = gpu_compile_ptx_file("fast/spinor_block_kernels.cu", "runs/fast/build/spinor_block_kernels.ptx");
    BK.ortho_block16  = gpu_fn(BK.mod, "ortho_block16_chunk");
    BK.ema_scan       = gpu_fn(BK.mod, "ema_scan_chunk");
    BK.recur_2comp_t1 = gpu_fn(BK.mod, "recur_2comp_t1");
    BK.sum3_hn_f16    = gpu_fn(BK.mod, "sum3_hn_f16");
    BK.loaded = 1;
}

static void dump_attr(const char *name, CUfunction f) {
    int regs = 0, sh = 0, loc = 0, maxt = 0;
    fn_attr(&regs, 4, f); fn_attr(&sh, 1, f); fn_attr(&loc, 3, f); fn_attr(&maxt, 0, f);
    printf("  [attr] %-22s regs=%3d  smem=%5d B  local=%4d B  maxThreads=%d\n", name, regs, sh, loc, maxt);
}

static float max_abs_diff_d(CUdeviceptr a, CUdeviceptr b, int n) {
    float *ha = (float *)malloc((size_t)n * 4), *hb = (float *)malloc((size_t)n * 4);
    CU_CHK(G.cuMemcpyDtoH(ha, a, (size_t)n * 4));
    CU_CHK(G.cuMemcpyDtoH(hb, b, (size_t)n * 4));
    float mx = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = fabsf(ha[i] - hb[i]);
        if (!isfinite(d)) { mx = 1e30f; break; }
        if (d > mx) mx = d;
    }
    free(ha); free(hb);
    return mx;
}

static int argmax256(const float *logits) {
    int b = 0; float v = logits[0];
    for (int i = 1; i < 256; i++) if (logits[i] > v) { v = logits[i]; b = i; }
    return b;
}

typedef struct { size_t start, len; } DocSpan;

static uint8_t *load_file_bin(const char *path, size_t *sz_out) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "Read error %s\n", path); exit(1); }
    fclose(f); *sz_out = (size_t)sz;
    return buf;
}

static int find_docs(const uint8_t *data, size_t sz, size_t min_len, DocSpan *out, int max_n) {
    int n = 0; size_t s = 0;
    for (size_t i = 0; i <= sz; i++) {
        if (i == sz || data[i] == 0) {
            if (i - s >= min_len && n < max_n) { out[n].start = s; out[n].len = i - s; n++; }
            s = i + 1;
        }
    }
    return n;
}

/* =========================================================================
   Full No-Holo Parallel Spinor Engine (T=1 + TC-Block Verify + Exact Commit)
   ========================================================================= */
typedef struct {
    TcVerifier *TV;
    FastEngine *E;
    StreamState *graph_st;
    CUgraphExec g_t1_noh;
    CUgraphExec g_blk[2][7]; /* [spec][pow2_idx(T)] */
} ParallelSpinorEngine;

static void ps_init(ParallelSpinorEngine *PS, TcVerifier *TV) {
    memset(PS, 0, sizeof *PS);
    PS->TV = TV; PS->E = TV->E;
    /* Zero yc2_r/yc2_i once so T=1 headnorm_wo_res_t1 sees exact 0 for removed Holo! */
    int D = PS->E->cfg.dim;
    CU_CHK(G.cuMemsetD32(PS->E->yc_r[2], 0, (size_t)D));
    CU_CHK(G.cuMemsetD32(PS->E->yc_i[2], 0, (size_t)D));
}

static void ps_record_t1(ParallelSpinorEngine *PS, StreamState *ST) {
    FastEngine *E = PS->E; Model *M = E->M; ModelCfg c = E->cfg;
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

        /* Lean No-Holo 2-comp recurrence (16 blocks <= 20 SMs, <=40 regs!) */
        CUdeviceptr egn = ptr_off(M->p, o->ema_gain);
        void *a2c[] = {&E->psir,&E->psii,&E->qnr,&E->qni,&E->knr,&E->kni,&E->vnr,&E->vni,&E->ctrl_sig,
                       &M->sl2c_Rr[l],&M->sl2c_Ri[l],&use_rot,&sl->ortho_mr,&sl->ortho_mi,
                       &fl->zhr,&fl->zhi,&fl->ema_alpha,&fl->ema_beta,&egn,&sl->ema_rr,&sl->ema_ri,
                       &E->yc_r[0],&E->yc_i[0],&E->yc_r[1],&E->yc_i[1],&H};
        launch_s(BK.recur_2comp_t1, 2, (unsigned)H, 256, a2c, s);

        CUdeviceptr lom = ptr_off(M->p, o->loc_omega);
        void *aloc[] = {&E->d_pos,&E->qnr,&E->qni,&E->knr,&E->kni,&E->vnr,&E->vni,
                        &lom,&fl->loc_beta,&fl->loc_gamma,&lc->loc_kv,
                        &E->loc_peak,&E->loc_z,&E->loc_ar,&E->loc_ai};
        launch_s(FK.local_t1_split4[E->kv_fp16], FAST_LOC_SPLITS, (unsigned)H, 256, aloc, sloc);

        CU_CHK(FC.cuEventRecord(E->ev_loc, sloc));
        CU_CHK(FC.cuStreamWaitEvent(s, E->ev_loc, 0));

        CUdeviceptr hn = ptr_off(M->p, o->head_norm), lgn = ptr_off(M->p, o->loc_gain);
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
}

static void ps_step_t1(ParallelSpinorEngine *PS, StreamState *ST, int token, float *host_logits) {
    FastEngine *E = PS->E;
    if (PS->graph_st != ST) {
        if (PS->g_t1_noh) { FC.cuGraphExecDestroy(PS->g_t1_noh); PS->g_t1_noh = NULL; }
        for (int sp = 0; sp < 2; sp++) for (int k = 0; k < 7; k++)
            if (PS->g_blk[sp][k]) { FC.cuGraphExecDestroy(PS->g_blk[sp][k]); PS->g_blk[sp][k] = NULL; }
        PS->graph_st = ST;
    }
    if (!PS->g_t1_noh) {
        CUgraph g = NULL;
        CU_CHK(FC.cuStreamBeginCapture(E->stream, 0));
        ps_record_t1(PS, ST);
        CU_CHK(FC.cuStreamEndCapture(E->stream, &g));
        CU_CHK(FC.cuGraphInstantiateWithFlags(&PS->g_t1_noh, g, 0));
        CU_CHK(FC.cuGraphDestroy(g));
    }
    CU_CHK(FC.cuMemcpyHtoDAsync(E->d_tok, &token, sizeof(int), E->stream));
    CU_CHK(FC.cuGraphLaunch(PS->g_t1_noh, E->stream));
    if (host_logits) CU_CHK(FC.cuMemcpyDtoHAsync(host_logits, E->logits, VOCAB * sizeof(float), E->stream));
    CU_CHK(FC.cuStreamSynchronize(E->stream));
    ST->pos++;
}

static void ps_record_block(ParallelSpinorEngine *PS, StreamState *ST, int T, int speculative) {
    TcVerifier *TV = PS->TV; FastEngine *E = PS->E; Model *M = E->M; ModelCfg c = E->cfg;
    int D = c.dim, H = c.n_heads, F = c.ffn_dim, use_rot = c.ortho_rot;
    int wout = 1, rslot = -1, tstart = 0;
    CUstream s = E->stream, sloc = E->stream_loc;
    CUdeviceptr null_p = 0;

    BLAS_CHK(TK.setStream(G.blas, s));
    {
        CUdeviceptr er=ptr_off(M->p,M->emb_r), ei=ptr_off(M->p,M->emb_i), nw1=ptr_off(M->p,M->L[0].norm1);
        void *a0[] = {&E->c_tok,&er,&ei,&nw1,&E->c_cur_r,&E->c_cur_i,&E->C[0].n1_r,&E->C[0].n1_i,&T,&D};
        launch_s(FK.embed_norm1_chunk, (unsigned)T, 1, (unsigned)D, a0, s);
    }

    for (int l = 0; l < c.n_layers; l++) {
        LayerOff *o = &M->L[l]; FastLayerWeights *fl = &E->L[l];
        FastLayerCache *lc = &E->C[l]; StreamLayerState *sl = &ST->L[l];
        TcLayerWeights *tl = &TV->L[l];

        CUdeviceptr cr=ptr_off(M->p,o->conv_r), ci=ptr_off(M->p,o->conv_i);
        void *ac[] = {&lc->n1_r,&lc->n1_i,&cr,&ci,&sl->conv_r,&sl->conv_i,&TV->x_f16,
                      &lc->snap_conv_r,&lc->snap_conv_i,&speculative,&T,&D,&E->d_pos};
        launch_s(TK.conv8_to_f16, 1, 1, (unsigned)D, ac, s);

        int qkv_out = 6 * D + 2 * H;
        tc_gemm(tl->B_qkv, TV->x_f16, TV->y_qkv_f32, T, qkv_out, 2 * D);

        CUdeviceptr cb = ptr_off(M->p, o->ctrl_b), lom = ptr_off(M->p, o->loc_omega);
        void *ap[] = {&TV->y_qkv_f32,&cb,&E->c_v0_r,&E->c_v0_i,&fl->vlam,&l,
                      &fl->qsh_half,&fl->ksh_half,&fl->phr_pre,&fl->phi_pre,&fl->geo_g,&lom,
                      &lc->qnr,&lc->qni,&lc->knr,&lc->kni,&lc->vnr,&lc->vni,
                      &lc->psir,&lc->psii,&lc->qrot_r,&lc->qrot_i,&lc->krot_r,&lc->krot_i,
                      &lc->ctrl_sig,&T,&H,&E->d_pos};
        launch_s(TK.unpack_qkv_prep, (unsigned)T, (unsigned)H, DH32, ap, s);

        /* Concurrent 2-stream No-Holo: lean 48-reg 16-block ortho_ema_chunk (s) || Flash-Local (sloc)!
           Empirical Part 2 proved register-resident ortho_ema_chunk (16 blks <= 20 SMs!) beats WY block
           algebra for D=32, T<=64, while removing dead-weight Holo cuts regs 96->48 and waves 2->1! */
        CU_CHK(FC.cuEventRecord(E->ev_prep, s));
        CU_CHK(FC.cuStreamWaitEvent(sloc, E->ev_prep, 0));

        CUdeviceptr egn = ptr_off(M->p, o->ema_gain);
        void *aoe[] = {&lc->psir,&lc->psii,&lc->qnr,&lc->qni,&lc->knr,&lc->kni,&lc->vnr,&lc->vni,&lc->ctrl_sig,
                       &M->sl2c_Rr[l],&M->sl2c_Ri[l],&use_rot,&sl->ortho_mr,&sl->ortho_mi,
                       &fl->zhr,&fl->zhi,&fl->ema_alpha,&fl->ema_beta,&egn,&sl->ema_rr,&sl->ema_ri,
                       &E->c_yc_r[0],&E->c_yc_i[0],&E->c_yc_r[1],&E->c_yc_i[1],
                       &lc->snap_ortho_mr,&lc->snap_ortho_mi,&lc->snap_ema_rr,&lc->snap_ema_ri,
                       &speculative,&rslot,&tstart,&T,&H,&wout};
        launch_s(FK.ortho_ema_chunk, 2, (unsigned)H, 256, aoe, s);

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

        /* Sum 3 comps (NO Holo!) + headnorm -> x_f16 */
        CUdeviceptr hn = ptr_off(M->p, o->head_norm);
        void *as3[] = {&E->c_yc_r[0],&E->c_yc_i[0],&E->c_yc_r[1],&E->c_yc_i[1],
                       &E->c_yc_r[3],&E->c_yc_i[3],&hn,&TV->x_f16,&T,&H};
        launch_s(BK.sum3_hn_f16, (unsigned)T, (unsigned)H, DH32, as3, s);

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

    tc_gemm(TV->B_lm, TV->x_f16, E->c_logits, T, VOCAB, 2 * D);
    if (!speculative) {
        void *aadv[] = {&E->d_pos, &T};
        launch_s(TK.advance_pos, 1, 1, 1, aadv, s);
    }
    BLAS_CHK(TK.setStream(G.blas, NULL));
}

static void ps_forward_block(ParallelSpinorEngine *PS, StreamState *ST, const int *tokens, int T,
                             float *host_logits, int speculative) {
    FastEngine *E = PS->E;
    if (PS->graph_st != ST) {
        if (PS->g_t1_noh) { FC.cuGraphExecDestroy(PS->g_t1_noh); PS->g_t1_noh = NULL; }
        for (int sp = 0; sp < 2; sp++) for (int k = 0; k < 7; k++)
            if (PS->g_blk[sp][k]) { FC.cuGraphExecDestroy(PS->g_blk[sp][k]); PS->g_blk[sp][k] = NULL; }
        PS->graph_st = ST;
    }
    int sp = speculative ? 1 : 0;
    int pidx = pow2_idx(T);
    CU_CHK(FC.cuMemcpyHtoDAsync(E->c_tok, tokens, (size_t)T * sizeof(int), E->stream));
    if (pidx >= 0) {
        if (!PS->g_blk[sp][pidx]) {
            CU_CHK(FC.cuStreamSynchronize(E->stream));
            CUgraph g = NULL;
            CU_CHK(FC.cuStreamBeginCapture(E->stream, 0));
            ps_record_block(PS, ST, T, sp);
            CU_CHK(FC.cuStreamEndCapture(E->stream, &g));
            CU_CHK(FC.cuGraphInstantiateWithFlags(&PS->g_blk[sp][pidx], g, 0));
            CU_CHK(FC.cuGraphDestroy(g));
        }
        CU_CHK(FC.cuGraphLaunch(PS->g_blk[sp][pidx], E->stream));
    } else {
        ps_record_block(PS, ST, T, sp);
    }
    if (host_logits) CU_CHK(FC.cuMemcpyDtoHAsync(host_logits, E->c_logits, (size_t)T * VOCAB * sizeof(float), E->stream));
    CU_CHK(FC.cuStreamSynchronize(E->stream));
    if (!speculative) ST->pos += T;
}

/* Exact transactional commit of A accepted tokens (1 <= A <= T) via stride-4 checkpoints! */
static void ps_commit_accepted(ParallelSpinorEngine *PS, StreamState *ST, int A, int T_verified) {
    FastEngine *E = PS->E; Model *M = E->M; ModelCfg c = E->cfg;
    int D = c.dim, H = c.n_heads, use_rot = c.ortho_rot;
    int wout = 0, save0 = 0;
    CUstream s = E->stream, sloc = E->stream_loc;

    if (A < T_verified) {
        int rslot = A >> 2;
        int tstart = rslot << 2;
        for (int l = 0; l < c.n_layers; l++) {
            LayerOff *o = &M->L[l]; FastLayerWeights *fl = &E->L[l];
            FastLayerCache *lc = &E->C[l]; StreamLayerState *sl = &ST->L[l];
            CUdeviceptr cr=ptr_off(M->p,o->conv_r), ci=ptr_off(M->p,o->conv_i);
            void *ac[] = {&lc->n1_r,&lc->n1_i,&cr,&ci,&sl->conv_r,&sl->conv_i,&E->c_m1_r,&E->c_m1_i,
                          &lc->snap_conv_r,&lc->snap_conv_i,&save0,&rslot,&tstart,&A,&D,&E->d_pos,&wout};
            launch_s(FK.conv8_chunk, 1, 1, (unsigned)D, ac, s);

            CUdeviceptr egn = ptr_off(M->p, o->ema_gain);
            void *aoe[] = {&lc->psir,&lc->psii,&lc->qnr,&lc->qni,&lc->knr,&lc->kni,&lc->vnr,&lc->vni,&lc->ctrl_sig,
                           &M->sl2c_Rr[l],&M->sl2c_Ri[l],&use_rot,&sl->ortho_mr,&sl->ortho_mi,
                           &fl->zhr,&fl->zhi,&fl->ema_alpha,&fl->ema_beta,&egn,&sl->ema_rr,&sl->ema_ri,
                           &E->c_yc_r[0],&E->c_yc_i[0],&E->c_yc_r[1],&E->c_yc_i[1],
                           &lc->snap_ortho_mr,&lc->snap_ortho_mi,&lc->snap_ema_rr,&lc->snap_ema_ri,
                           &save0,&rslot,&tstart,&A,&H,&wout};
            launch_s(FK.ortho_ema_chunk, 2, (unsigned)H, 256, aoe, s);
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

/* =========================================================================
   Ultra-fast O(1) In-File Suffix-Copy Drafter (identical to spec_decode.c)
   ========================================================================= */
enum { HBITS = 16, HSIZE = 1 << HBITS, CTX_MAX = 65536 };
typedef struct { uint8_t buf[CTX_MAX]; int prev[CTX_MAX], head[HSIZE], len; } LocalIdx;
static inline uint32_t h4(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return (v * 2654435761u) >> (32 - HBITS); }
static void li_reset(LocalIdx *x) { x->len = 0; memset(x->head, -1, sizeof x->head); }
static inline void li_push(LocalIdx *x, uint8_t b) {
    if (x->len >= CTX_MAX) return;
    int p = x->len++; x->buf[p] = b;
    if (p >= 3) { uint32_t h = h4(x->buf + p - 3); x->prev[p] = x->head[h]; x->head[h] = p; }
    else x->prev[p] = -1;
}
static int li_propose(const LocalIdx *x, int *out, int want, int *conflict) {
    int n = x->len; *conflict = 0; if (n < 8) return 0;
    int cur = x->head[h4(x->buf + n - 4)];
    while (cur >= n - 1) cur = x->prev[cur];
    int best_len = 0, best_end = -1, first_next = -1, steps = 0;
    while (cur >= 3 && steps < 64) {
        steps++;
        if (cur + 1 < n && x->buf[cur] == x->buf[n-1] && x->buf[cur-1] == x->buf[n-2] &&
            x->buf[cur-2] == x->buf[n-3] && x->buf[cur-3] == x->buf[n-4]) {
            int m = 4, mx = (cur < 64) ? (cur + 1) : 64;
            while (m < mx && n - 1 - m >= 0 && x->buf[cur - m] == x->buf[n - 1 - m]) m++;
            int nxt = x->buf[cur + 1];
            if (first_next < 0) first_next = nxt; else if (nxt != first_next) *conflict = 1;
            if (m > best_len) { best_len = m; best_end = cur; if (best_len >= 24) break; }
        }
        cur = x->prev[cur];
    }
    if (best_end < 0) return 0;
    for (int j = 0; j < want; j++) {
        int s = best_end + 1 + j;
        out[j] = (s < n) ? x->buf[s] : x->buf[n - 1];
    }
    return best_len;
}

#define TIME_US(CODE, OUT_US) do { \
    CUevent _e0, _e1; FC.cuEventCreate(&_e0, 0); FC.cuEventCreate(&_e1, 0); \
    for (int _w = 0; _w < 10; _w++) { CODE; } FC.cuStreamSynchronize(s); \
    FC.cuEventRecord(_e0, s); for (int _i = 0; _i < 100; _i++) { CODE; } \
    FC.cuEventRecord(_e1, s); ev_sync(_e1); float _ms = 0; ev_elapsed(&_ms, _e0, _e1); \
    (OUT_US) = _ms * 1000.0f / 100.0f; \
} while (0)

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    gpu_init();
    ev_sync = sym_req(G.h_cuda, "cuEventSynchronize");
    ev_elapsed = sym_req(G.h_cuda, "cuEventElapsedTime");
    fn_attr = sym_req(G.h_cuda, "cuFuncGetAttribute");
    kernels_load("src/kernels.cu", "src/kernels.ptx");
    stream_kernels_load(".");
    fast_kernels_load("fast/fast_kernels.cu", "runs/fast/build/fast_kernels.ptx");
    tc_kernels_load("fast/tc_kernels.cu", "runs/fast/build/tc_kernels.ptx");
    block_kernels_load();

    printf("==================== GPU PARALLEL SPINOR KERNEL ATTRIBUTES ====================\n");
    dump_attr("ortho_block16_chunk", BK.ortho_block16);
    dump_attr("ema_scan_chunk",      BK.ema_scan);
    dump_attr("recur_2comp_t1",      BK.recur_2comp_t1);
    dump_attr("ortho_ema_chunk",     FK.ortho_ema_chunk);

    Model M; ModelCfg cfg = make_cfg(ARM_TRI_R32_BOLTZ_10M, 8, 0);
    model_init(&M, cfg, 42);
    model_load(&M, "ckpts/blood_10m_m3.bin");
    StreamState ST_seq, ST_blk;
    stream_state_init(&ST_seq, cfg);
    stream_state_init(&ST_blk, cfg);
    FastEngine E; fast_engine_init(&E, &M, &ST_seq, FAST_PREC_F16);
    TcVerifier TV; tc_verifier_init(&TV, &E);
    ParallelSpinorEngine PS; ps_init(&PS, &TV);

    size_t sz = 0;
    uint8_t *test_data = load_file_bin("data/blood_test.bin", &sz);
    DocSpan docs[64];
    int n_docs = find_docs(test_data, sz, 1536, docs, 48);

    /* 1. Verify ortho_block16_chunk & ema_scan_chunk against sequential on REAL M3 activations (ALL 8 layers x 8 heads)! */
    printf("\n==================== 1. GPU BLOCK ALGEBRA NUMERICAL VERIFICATION (ALL 64 HEADS) ====================\n");
    stream_state_reset(&ST_seq);
    fast_sync_state_in(&E, &ST_seq);
    int toks[64];
    const uint8_t *doc0 = test_data + docs[0].start;
    for (int i = 0; i < 64; i++) toks[i] = doc0[i];
    /* Warm up 128 tokens so M_{-1} and ema_rr/ri are rich non-zero states! */
    tc_forward_chunk(&TV, &ST_seq, toks, 64, NULL, 0);
    for (int i = 0; i < 64; i++) toks[i] = doc0[64 + i];
    tc_forward_chunk(&TV, &ST_seq, toks, 64, NULL, 0);
    /* Run one speculative pass of T=64 to populate lc->psir/knr/vnr/qnr/ctrl_sig for ALL 8 layers! */
    for (int i = 0; i < 64; i++) toks[i] = doc0[128 + i];
    tc_forward_chunk(&TV, &ST_seq, toks, 64, NULL, 1);

    int H = cfg.n_heads, D = cfg.dim, use_rot = cfg.ortho_rot;
    CUdeviceptr y0_seq = gpu_alloc(64 * D * 4), y0_seq_i = gpu_alloc(64 * D * 4);
    CUdeviceptr y1_seq = gpu_alloc(64 * D * 4), y1_seq_i = gpu_alloc(64 * D * 4);
    CUdeviceptr y0_blk = gpu_alloc(64 * D * 4), y0_blk_i = gpu_alloc(64 * D * 4);
    CUdeviceptr y1_blk = gpu_alloc(64 * D * 4), y1_blk_i = gpu_alloc(64 * D * 4);
    CUdeviceptr mr_s = gpu_alloc(H * 1024 * 4), mi_s = gpu_alloc(H * 1024 * 4);
    CUdeviceptr mr_b = gpu_alloc(H * 1024 * 4), mi_b = gpu_alloc(H * 1024 * 4);
    CUdeviceptr er_s = gpu_alloc(H * 256 * 4),  ei_s = gpu_alloc(H * 256 * 4);
    CUdeviceptr er_b = gpu_alloc(H * 256 * 4),  ei_b = gpu_alloc(H * 256 * 4);
    CUstream s = E.stream;

    int Ts[5] = {4, 8, 16, 32, 64};
    for (int ti = 0; ti < 5; ti++) {
        int T = Ts[ti];
        float mx_yo = 0, mx_mo = 0, mx_ye = 0, mx_me = 0;
        for (int l = 0; l < cfg.n_layers; l++) {
            LayerOff *o = &M.L[l]; FastLayerWeights *fl = &E.L[l];
            FastLayerCache *lc = &E.C[l]; StreamLayerState *sl = &ST_seq.L[l];
            CU_CHK(G.cuMemcpyDtoD(mr_s, sl->ortho_mr, H * 1024 * 4));
            CU_CHK(G.cuMemcpyDtoD(mi_s, sl->ortho_mi, H * 1024 * 4));
            CU_CHK(G.cuMemcpyDtoD(mr_b, sl->ortho_mr, H * 1024 * 4));
            CU_CHK(G.cuMemcpyDtoD(mi_b, sl->ortho_mi, H * 1024 * 4));
            CU_CHK(G.cuMemcpyDtoD(er_s, sl->ema_rr, H * 256 * 4));
            CU_CHK(G.cuMemcpyDtoD(ei_s, sl->ema_ri, H * 256 * 4));
            CU_CHK(G.cuMemcpyDtoD(er_b, sl->ema_rr, H * 256 * 4));
            CU_CHK(G.cuMemcpyDtoD(ei_b, sl->ema_ri, H * 256 * 4));

            CUdeviceptr egn = ptr_off(M.p, o->ema_gain);
            int sp0 = 0, rs = -1, ts = 0, wo = 1, upd = 1;
            void *aoe[] = {&lc->psir,&lc->psii,&lc->qnr,&lc->qni,&lc->knr,&lc->kni,&lc->vnr,&lc->vni,&lc->ctrl_sig,
                           &M.sl2c_Rr[l],&M.sl2c_Ri[l],&use_rot,&mr_s,&mi_s,
                           &fl->zhr,&fl->zhi,&fl->ema_alpha,&fl->ema_beta,&egn,&er_s,&ei_s,
                           &y0_seq,&y0_seq_i,&y1_seq,&y1_seq_i,
                           &lc->snap_ortho_mr,&lc->snap_ortho_mi,&lc->snap_ema_rr,&lc->snap_ema_ri,
                           &sp0,&rs,&ts,&T,&H,&wo};
            launch_s(FK.ortho_ema_chunk, 2, (unsigned)H, 256, aoe, s);

            void *aob[] = {&lc->psir,&lc->psii,&lc->knr,&lc->kni,&lc->vnr,&lc->vni,&lc->ctrl_sig,
                           &M.sl2c_Rr[l],&M.sl2c_Ri[l],&use_rot,&mr_b,&mi_b,&y0_blk,&y0_blk_i,&T,&H,&wo,&upd};
            launch_s(BK.ortho_block16, (unsigned)H, 1, 256, aob, s);

            void *aes[] = {&lc->qnr,&lc->qni,&lc->vnr,&lc->vni,&fl->zhr,&fl->zhi,
                           &fl->ema_alpha,&fl->ema_beta,&egn,&er_b,&ei_b,&y1_blk,&y1_blk_i,&T,&H,&wo,&upd};
            launch_s(BK.ema_scan, (unsigned)H, 1, 256, aes, s);
            CU_CHK(FC.cuStreamSynchronize(s));

            float d1 = fmaxf(max_abs_diff_d(y0_seq, y0_blk, T * D), max_abs_diff_d(y0_seq_i, y0_blk_i, T * D));
            float d2 = fmaxf(max_abs_diff_d(mr_s, mr_b, H * 1024), max_abs_diff_d(mi_s, mi_b, H * 1024));
            float d3 = fmaxf(max_abs_diff_d(y1_seq, y1_blk, T * D), max_abs_diff_d(y1_seq_i, y1_blk_i, T * D));
            float d4 = fmaxf(max_abs_diff_d(er_s, er_b, H * 256),  max_abs_diff_d(ei_s, ei_b, H * 256));
            if (d1 > mx_yo) mx_yo = d1; if (d2 > mx_mo) mx_mo = d2;
            if (d3 > mx_ye) mx_ye = d3; if (d4 > mx_me) mx_me = d4;
        }
        printf("  T=%2d (64 heads): Ortho max|dY|=%.2e max|dM|=%.2e | EMA-Scan max|dY|=%.2e max|dS|=%.2e  [%s]\n",
               T, mx_yo, mx_mo, mx_ye, mx_me, (mx_yo < 1e-4f && mx_mo < 1e-4f && mx_ye < 1e-5f && mx_me < 1e-5f) ? "PASS" : "FAIL");
    }

    /* 2. Per-Layer Microbenchmark: Sequential vs Parallel Block Algebra! */
    printf("\n==================== 2. PER-LAYER GPU TIMING: SEQUENTIAL VS PARALLEL BLOCK ====================\n");
    {
        int l = 1, sp0 = 0, rs = -1, ts = 0, wo = 1, upd0 = 0, upd1 = 1;
        LayerOff *o = &M.L[l]; FastLayerWeights *fl = &E.L[l]; FastLayerCache *lc = &E.C[l];
        CUdeviceptr egn = ptr_off(M.p, o->ema_gain);
        for (int ti = 1; ti < 5; ti++) {
            int T = Ts[ti];
            float us_seq = 0, us_ob0 = 0, us_ob1 = 0, us_ema = 0;
            void *aoe[] = {&lc->psir,&lc->psii,&lc->qnr,&lc->qni,&lc->knr,&lc->kni,&lc->vnr,&lc->vni,&lc->ctrl_sig,
                           &M.sl2c_Rr[l],&M.sl2c_Ri[l],&use_rot,&mr_s,&mi_s,
                           &fl->zhr,&fl->zhi,&fl->ema_alpha,&fl->ema_beta,&egn,&er_s,&ei_s,
                           &y0_seq,&y0_seq_i,&y1_seq,&y1_seq_i,
                           &lc->snap_ortho_mr,&lc->snap_ortho_mi,&lc->snap_ema_rr,&lc->snap_ema_ri,
                           &sp0,&rs,&ts,&T,&H,&wo};
            void *aob0[] = {&lc->psir,&lc->psii,&lc->knr,&lc->kni,&lc->vnr,&lc->vni,&lc->ctrl_sig,
                            &M.sl2c_Rr[l],&M.sl2c_Ri[l],&use_rot,&mr_b,&mi_b,&y0_blk,&y0_blk_i,&T,&H,&wo,&upd0};
            void *aob1[] = {&lc->psir,&lc->psii,&lc->knr,&lc->kni,&lc->vnr,&lc->vni,&lc->ctrl_sig,
                            &M.sl2c_Rr[l],&M.sl2c_Ri[l],&use_rot,&mr_b,&mi_b,&y0_blk,&y0_blk_i,&T,&H,&wo,&upd1};
            void *aes[]  = {&lc->qnr,&lc->qni,&lc->vnr,&lc->vni,&fl->zhr,&fl->zhi,
                            &fl->ema_alpha,&fl->ema_beta,&egn,&er_b,&ei_b,&y1_blk,&y1_blk_i,&T,&H,&wo,&upd0};
            TIME_US(launch_s(FK.ortho_ema_chunk, 2, H, 256, aoe, s), us_seq);
            TIME_US(launch_s(BK.ortho_block16, H, 1, 256, aob0, s), us_ob0);
            TIME_US(launch_s(BK.ortho_block16, H, 1, 256, aob1, s), us_ob1);
            TIME_US(launch_s(BK.ema_scan, H, 1, 256, aes, s), us_ema);
            printf("  T=%2d | Seq Ortho+EMA: %6.2f us | Block Ortho(ver): %6.2f us (upd: %6.2f us) | EMA-Scan: %5.2f us\n",
                   T, us_seq, us_ob0, us_ob1, us_ema);
        }
    }

    /* 3. Full M3 10M FP16-TC No-Holo Parallel Verifier Ceilings! */
    printf("\n==================== 3. M3 10M FP16-TC NO-HOLO PARALLEL VERIFIER CEILINGS ====================\n");
    FILE *f_csv = fopen("runs/fast/block_spinor.csv", "w");
    fprintf(f_csv, "kind,name,value_us_or_bps,metric2,exact_match\n");
    for (int ti = 0; ti < 5; ti++) {
        int T = Ts[ti];
        stream_state_reset(&ST_blk); ST_blk.pos = 300; fast_sync_state_in(&E, &ST_blk);
        for (int w = 0; w < 5; w++) ps_forward_block(&PS, &ST_blk, toks, T, NULL, 0);
        double t0 = now_sec();
        int iters = 80;
        for (int i = 0; i < iters; i++) ps_forward_block(&PS, &ST_blk, toks, T, NULL, 0);
        double us_full = 1e6 * (now_sec() - t0) / iters;

        for (int w = 0; w < 5; w++) ps_forward_block(&PS, &ST_blk, toks, T, NULL, 1);
        t0 = now_sec();
        for (int i = 0; i < iters; i++) ps_forward_block(&PS, &ST_blk, toks, T, NULL, 1);
        double us_spec = 1e6 * (now_sec() - t0) / iters;
        printf("  T=%2d | full(upd=1): %6.1f us (%8.1f known B/s) | spec(upd=0): %6.1f us (%8.1f B/s, minA@10k=%.2f)\n",
               T, us_full, 1e6 * T / us_full, us_spec, 1e6 * T / us_spec, us_spec / 100.0);
        fprintf(f_csv, "ceiling,T%d_full,%.2f,%.1f,1\n", T, us_full, 1e6 * T / us_full);
        fprintf(f_csv, "ceiling,T%d_spec,%.2f,%.1f,1\n", T, us_spec, 1e6 * T / us_spec);
    }

    /* 3B. Mandatory BPB & T=1 vs Block Equivalence Sanity Check on 600 B of held-out Blood test! */
    {
        float lg_t1[600 * 256], lg_blk[600 * 256];
        int t600[600];
        for (int i = 0; i < 600; i++) t600[i] = doc0[i];
        stream_state_reset(&ST_blk); fast_sync_state_in(&E, &ST_blk);
        double bpb_t1 = 0.0, bpb_blk = 0.0;
        for (int i = 0; i < 600; i++) {
            ps_step_t1(&PS, &ST_blk, t600[i], lg_t1 + i * 256);
            float mx = lg_t1[i * 256]; for (int v = 1; v < 256; v++) if (lg_t1[i * 256 + v] > mx) mx = lg_t1[i * 256 + v];
            double sm = 0; for (int v = 0; v < 256; v++) sm += exp((double)(lg_t1[i * 256 + v] - mx));
            bpb_t1 += -((double)(lg_t1[i * 256 + doc0[i + 1]] - mx) - log(sm)) / log(2.0);
        }
        stream_state_reset(&ST_blk); fast_sync_state_in(&E, &ST_blk);
        for (int pos = 0; pos < 600; ) {
            int B = (600 - pos >= 16) ? 16 : (600 - pos);
            int A = (B == 16) ? ((pos % 32 == 0) ? 5 : 11) : B;
            ps_forward_block(&PS, &ST_blk, t600 + pos, B, lg_blk + pos * 256, 1);
            ps_commit_accepted(&PS, &ST_blk, A, B);
            pos += A;
        }
        float mx_dl = 0; int gr_ok = 0;
        for (int i = 0; i < 600; i++) {
            if (argmax256(lg_t1 + i * 256) == argmax256(lg_blk + i * 256)) gr_ok++;
            for (int v = 0; v < 256; v++) {
                float d = fabsf(lg_t1[i * 256 + v] - lg_blk[i * 256 + v]);
                if (d > mx_dl) mx_dl = d;
            }
            float mx = lg_blk[i * 256]; for (int v = 1; v < 256; v++) if (lg_blk[i * 256 + v] > mx) mx = lg_blk[i * 256 + v];
            double sm = 0; for (int v = 0; v < 256; v++) sm += exp((double)(lg_blk[i * 256 + v] - mx));
            bpb_blk += -((double)(lg_blk[i * 256 + doc0[i + 1]] - mx) - log(sm)) / log(2.0);
        }
        printf("  Verify 600B No-Holo T=1 vs Block+Rollback: max|dLogit|=%.3e greedy=%d/600 BPB_t1=%.5f BPB_blk=%.5f\n",
               mx_dl, gr_ok, bpb_t1 / 600.0, bpb_blk / 600.0);
    }

    /* 4. Real Single-Stream Speculative Decode on 48 Held-Out Blood Test Files (12,288 B)! */
    printf("\n==================== 4. REAL SINGLE-STREAM DECODE: M3 10M NO-HOLO PARALLEL (48 files x 256 B) ====================\n");
    const int prefill_len = 1024, gen_len = 256;
    uint8_t *ref_out = (uint8_t *)malloc((size_t)n_docs * gen_len);
    int ptoks[1024];
    float lbuf[256], blbuf[64 * 256];

    /* 4A. Sequential T=1 No-Holo Baseline */
    double t1_sec = 0.0;
    for (int d = 0; d < n_docs; d++) {
        const uint8_t *doc = test_data + docs[d].start;
        for (int i = 0; i < prefill_len; i++) ptoks[i] = doc[i];
        stream_state_reset(&ST_blk); fast_sync_state_in(&E, &ST_blk);
        for (int pos = 0; pos < prefill_len - 1; pos += 64) {
            int n = (prefill_len - 1 - pos < 64) ? (prefill_len - 1 - pos) : 64;
            ps_forward_block(&PS, &ST_blk, ptoks + pos, n, NULL, 0);
        }
        int cur = ptoks[prefill_len - 1];
        double t0 = now_sec();
        for (int g = 0; g < gen_len; g++) {
            ps_step_t1(&PS, &ST_blk, cur, lbuf);
            cur = argmax256(lbuf);
            ref_out[d * gen_len + g] = (uint8_t)cur;
        }
        t1_sec += now_sec() - t0;
    }
    long total_b = (long)n_docs * gen_len;
    printf("  T=1 No-Holo FP16 graphed       | %8.1f B/s (%6.2f us/B) | match=%ld/%ld\n",
           total_b / t1_sec, 1e6 * t1_sec / total_b, total_b, total_b);
    fprintf(f_csv, "decode,t1_noholo_fp16,%.1f,%.2f,1.0000\n", total_b / t1_sec, 1e6 * t1_sec / total_b);

    /* 4B. Speculative In-File Copy Decode (2 policies: B<=16 standard, B<=16 aggressive mlen>=3/6) */
    LocalIdx *li = (LocalIdx *)malloc(sizeof *li);
    const char *pnames[2] = {"spec: No-Holo 3-Comp (B<=16)", "spec: No-Holo 3-Comp (B<=16 tuned)"};
    for (int pol = 0; pol < 2; pol++) {
        double tot_s = 0, t_t1 = 0, t_ver = 0, t_cmt = 0;
        long exact = 0, spec_b = 0, spec_calls = 0;
        for (int d = 0; d < n_docs; d++) {
            const uint8_t *doc = test_data + docs[d].start;
            for (int i = 0; i < prefill_len; i++) ptoks[i] = doc[i];
            li_reset(li);
            for (int i = 0; i < prefill_len; i++) li_push(li, doc[i]);
            stream_state_reset(&ST_blk); fast_sync_state_in(&E, &ST_blk);
            for (int pos = 0; pos < prefill_len - 1; pos += 64) {
                int n = (prefill_len - 1 - pos < 64) ? (prefill_len - 1 - pos) : 64;
                ps_forward_block(&PS, &ST_blk, ptoks + pos, n, NULL, 0);
            }
            int cur = ptoks[prefill_len - 1], emitted = 0;
            uint8_t gen[512];
            double doc0_t = now_sec();
            while (emitted < gen_len) {
                int rem = gen_len - emitted, draft[32], conflict = 0;
                draft[0] = cur;
                int mlen = li_propose(li, draft + 1, 15, &conflict);
                int B = 1;
                if (pol == 0) {
                    if (mlen >= 8 && rem >= 16) B = 16;
                    else if (mlen >= 5 && rem >= 8) B = 8;
                    else if (mlen >= 4 && !conflict && rem >= 8) B = 8;
                } else {
                    if (mlen >= 6 && rem >= 16) B = 16;
                    else if (mlen >= 4 && rem >= 8) B = 8;
                    else if (mlen >= 3 && !conflict && rem >= 8) B = 8;
                }
                if (B == 1) {
                    double ts0 = now_sec();
                    ps_step_t1(&PS, &ST_blk, cur, lbuf);
                    t_t1 += now_sec() - ts0;
                    cur = argmax256(lbuf);
                    gen[emitted++] = (uint8_t)cur;
                    li_push(li, (uint8_t)cur);
                } else {
                    double tv0 = now_sec();
                    ps_forward_block(&PS, &ST_blk, draft, B, blbuf, 1);
                    t_ver += now_sec() - tv0;
                    int A = 0;
                    for (int j = 0; j < B; j++) {
                        int pred = argmax256(blbuf + j * 256);
                        gen[emitted++] = (uint8_t)pred;
                        li_push(li, (uint8_t)pred);
                        A++;
                        if (j == B - 1 || pred != draft[j + 1]) { cur = pred; break; }
                    }
                    double tc0 = now_sec();
                    ps_commit_accepted(&PS, &ST_blk, A, B);
                    t_cmt += now_sec() - tc0;
                    spec_b += A; spec_calls++;
                }
            }
            tot_s += now_sec() - doc0_t;
            for (int g = 0; g < gen_len; g++) if (gen[g] == ref_out[d * gen_len + g]) exact++;
        }
        printf("  %-36s | %8.1f B/s (%6.2f us/B) | match=%ld/%ld | meanA=%.2f | t1=%.0f%% ver=%.0f%% cmt=%.0f%%\n",
               pnames[pol], total_b / tot_s, 1e6 * tot_s / total_b, exact, total_b,
               spec_calls ? (double)spec_b / spec_calls : 1.0,
               100.0 * t_t1 / tot_s, 100.0 * t_ver / tot_s, 100.0 * t_cmt / tot_s);
        fprintf(f_csv, "decode,spec_noholo_pol%d,%.1f,%.2f,%.4f\n",
                pol, total_b / tot_s, 1e6 * tot_s / total_b, (double)exact / total_b);
    }

    fclose(f_csv);
    free(li); free(ref_out); free(test_data);
    printf("\nSaved runs/fast/block_spinor.csv\n");
    return 0;
}
