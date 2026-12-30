/* =========================================================================
   verify_and_bench.c (v2):
     1. Strict IEEE-FP32 oracle verification of T=1 CUDA-graphed + T=16
        speculative rollback (A<T, including pos0=0 and ring wraps!) for
        FP32 exact, FP16 L2-resident, and INT8 L2-resident.
     2. 16,368-byte held-out validation BPB accuracy audit.
     3. Real single-stream causal decode speed (T=1) & CUDA-graphed block
        verifier ceiling (T=4,8,16,32,64) for M3 10M AND Spinor 1.5M!
   ========================================================================= */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "live_base.h"
#include "fast_stream.h"

static double bpb_from_logits(const float *logits, int target) {
    float mx = logits[0];
    for (int i = 1; i < 256; i++) if (logits[i] > mx) mx = logits[i];
    double s = 0.0;
    for (int i = 0; i < 256; i++) s += exp((double)(logits[i] - mx));
    return -((double)(logits[target] - mx) - log(s)) / log(2.0);
}

static int argmax256(const float *logits) {
    int b = 0; float v = logits[0];
    for (int i = 1; i < 256; i++) if (logits[i] > v) { v = logits[i]; b = i; }
    return b;
}

static double max_state_diff(const StreamState *a, const StreamState *b) {
    ModelCfg c = a->cfg;
    int D = c.dim, H = c.n_heads;
    size_t sz_loc = (size_t)(H * STREAM_LOC_W * DH32);
    float *pa = malloc(sz_loc * sizeof(float)), *pb = malloc(sz_loc * sizeof(float));
    double md = 0.0;
    for (int l = 0; l < c.n_layers; l++) {
        struct { CUdeviceptr u, v; size_t n; } chk[] = {
            {a->L[l].conv_r, b->L[l].conv_r, (size_t)(8 * D)},
            {a->L[l].conv_i, b->L[l].conv_i, (size_t)(8 * D)},
            {a->L[l].ortho_mr, b->L[l].ortho_mr, (size_t)(H * DH32 * DH32)},
            {a->L[l].ortho_mi, b->L[l].ortho_mi, (size_t)(H * DH32 * DH32)},
            {a->L[l].ema_rr, b->L[l].ema_rr, (size_t)(H * EMA_M * DH32)},
            {a->L[l].ema_ri, b->L[l].ema_ri, (size_t)(H * EMA_M * DH32)},
            {a->L[l].holo_state, b->L[l].holo_state, (size_t)(H * 128)},
            {a->L[l].loc_kr, b->L[l].loc_kr, sz_loc},
            {a->L[l].loc_ki, b->L[l].loc_ki, sz_loc},
            {a->L[l].loc_vr, b->L[l].loc_vr, sz_loc},
            {a->L[l].loc_vi, b->L[l].loc_vi, sz_loc},
        };
        for (int k = 0; k < 11; k++) {
            CU_CHK(G.cuMemcpyDtoH(pa, chk[k].u, chk[k].n * sizeof(float)));
            CU_CHK(G.cuMemcpyDtoH(pb, chk[k].v, chk[k].n * sizeof(float)));
            for (size_t i = 0; i < chk[k].n; i++) {
                double d = fabs((double)pa[i] - (double)pb[i]);
                if (d > md) md = d;
            }
        }
    }
    free(pa); free(pb);
    return md;
}

static void bench_model(const char *tag, ArmKind arm, int k_train, int big,
                        const char *ckpt_path, const uint8_t *val_bytes, int do_bpb) {
    printf("\n==================== %s (%s) ====================\n", tag, ckpt_path);
    Model M;
    ModelCfg cfg = make_cfg(arm, k_train, big);
    model_init(&M, cfg, 42);
    model_load(&M, ckpt_path);
    Workspace W;
    ws_init(&W, cfg, 1, 512, cfg.default_K);
    StreamState st_ref, st_ref_600, st_fast;
    stream_state_init(&st_ref, cfg);
    stream_state_init(&st_ref_600, cfg);
    stream_state_init(&st_fast, cfg);

    /* Strict IEEE-FP32 oracle over 600 bytes (crosses 256-byte ring boundary twice) */
    BLAS_CHK(G.cublasSetMathMode(G.blas, 0));
    int N_VER = 600, toks[600];
    for (int i = 0; i < N_VER; i++) toks[i] = val_bytes[i];
    float *ref_logits = malloc((size_t)N_VER * 256 * sizeof(float));
    stream_state_reset(&st_ref);
    for (int pos = 0; pos < N_VER; pos += 128) {
        int n = (N_VER - pos < 128) ? (N_VER - pos) : 128;
        model_stream_chunk(&M, &W, &st_ref, toks + pos, n);
        CU_CHK(G.cuMemcpyDtoH(ref_logits + (size_t)pos * 256, W.logits, (size_t)n * 256 * sizeof(float)));
    }
    stream_state_copy(&st_ref_600, &st_ref);
    double ref_bpb = 0.0;
    for (int i = 0; i < N_VER - 1; i++) ref_bpb += bpb_from_logits(ref_logits + (size_t)i * 256, toks[i + 1]);
    ref_bpb /= (N_VER - 1);

    /* Reference speed with original default TF32 math */
    BLAS_CHK(G.cublasSetMathMode(G.blas, CUBLAS_TF32_TENSOR_OP_MATH));
    stream_state_reset(&st_ref);
    model_stream_chunk(&M, &W, &st_ref, toks, 512);
    int cur_tok = toks[511];
    float lbuf[256];
    for (int i = 0; i < 16; i++) {
        model_stream_chunk(&M, &W, &st_ref, &cur_tok, 1);
        CU_CHK(G.cuMemcpyDtoH(lbuf, W.logits, 256 * sizeof(float)));
        cur_tok = argmax256(lbuf);
    }
    double t0 = now_sec();
    int ref_steps = 256;
    for (int i = 0; i < ref_steps; i++) {
        model_stream_chunk(&M, &W, &st_ref, &cur_tok, 1);
        CU_CHK(G.cuMemcpyDtoH(lbuf, W.logits, 256 * sizeof(float)));
        cur_tok = argmax256(lbuf);
    }
    double ref_dt = now_sec() - t0;
    printf("[REF  ] T=1 causal: %8.1f B/s (%7.2f us/B) | 600B strict-FP32 BPB = %.6f\n",
           ref_steps / ref_dt, 1e6 * ref_dt / ref_steps, ref_bpb);

    const char *pnames[3] = {"FP32", "FP16", "INT8"};
    FastEngine E[3];
    for (int p = 0; p < 3; p++) {
        fast_engine_init(&E[p], &M, &st_ref_600, p);

        /* Verify T=1 CUDA-graphed against strict-FP32 oracle over 600 bytes */
        stream_state_reset(&st_fast);
        fast_sync_state_in(&E[p], &st_fast);
        double max_ldiff = 0.0, bpb = 0.0;
        int greedy_match = 0;
        for (int i = 0; i < N_VER; i++) {
            fast_step_t1(&E[p], &st_fast, toks[i], lbuf);
            const float *rl = ref_logits + (size_t)i * 256;
            for (int v = 0; v < 256; v++) {
                double d = fabs((double)lbuf[v] - (double)rl[v]);
                if (d > max_ldiff) max_ldiff = d;
            }
            if (argmax256(lbuf) == argmax256(rl)) greedy_match++;
            if (i < N_VER - 1) bpb += bpb_from_logits(lbuf, toks[i + 1]);
        }
        bpb /= (N_VER - 1);
        fast_sync_state_out(&E[p], &st_fast);
        double st_diff = max_state_diff(&st_ref_600, &st_fast);

        /* Verify CUDA-graphed chunk + exact zero-GEMM speculative rollback (A < T)! */
        stream_state_reset(&st_fast);
        fast_sync_state_in(&E[p], &st_fast);
        float *clog = malloc((size_t)FAST_MAX_T * 256 * sizeof(float));
        double chunk_ldiff = 0.0;
        int pos = 0, step_idx = 0;
        while (pos < N_VER) {
            int T = (N_VER - pos < 16) ? (N_VER - pos) : 16;
            int A = (step_idx % 3 == 0 && T > 5) ? 5 : ((step_idx % 3 == 1 && T > 11) ? 11 : T);
            int spec = (A < T) ? 1 : 0;
            fast_forward_chunk(&E[p], &st_fast, toks + pos, T, clog, spec);
            for (int t = 0; t < A; t++) {
                const float *rl = ref_logits + (size_t)(pos + t) * 256;
                const float *cl = clog + (size_t)t * 256;
                for (int v = 0; v < 256; v++) {
                    double d = fabs((double)cl[v] - (double)rl[v]);
                    if (d > chunk_ldiff) chunk_ldiff = d;
                }
            }
            if (spec) fast_commit_speculative(&E[p], &st_fast, A, T);
            pos += A;
            step_idx++;
        }
        fast_sync_state_out(&E[p], &st_fast);
        double roll_sdiff = max_state_diff(&st_ref_600, &st_fast);

        /* Benchmark T=1 causal decode (with 1 KB logit D2H + CPU argmax, AND 4B GPU argmax) */
        stream_state_reset(&st_fast);
        fast_sync_state_in(&E[p], &st_fast);
        for (int k = 0; k < 512; k += 64) fast_forward_chunk(&E[p], &st_fast, toks + k, 64, NULL, 0);
        cur_tok = toks[511];
        for (int i = 0; i < 64; i++) { fast_step_t1(&E[p], &st_fast, cur_tok, lbuf); cur_tok = argmax256(lbuf); }
        int steps = 2048;
        t0 = now_sec();
        for (int i = 0; i < steps; i++) {
            fast_step_t1(&E[p], &st_fast, cur_tok, lbuf);
            cur_tok = argmax256(lbuf);
        }
        double dt_host = now_sec() - t0;

        CU_CHK(FC.cuMemcpyHtoDAsync(E[p].d_tok, &cur_tok, sizeof(int), E[p].stream));
        CU_CHK(FC.cuStreamSynchronize(E[p].stream));
        for (int i = 0; i < 64; i++) cur_tok = fast_step_t1_greedy(&E[p], &st_fast);
        t0 = now_sec();
        for (int i = 0; i < steps; i++) cur_tok = fast_step_t1_greedy(&E[p], &st_fast);
        double dt_gpu = now_sec() - t0;

        printf("[%s ] T=1+1KB: %8.1f B/s (%6.2f us) | T=1+4B: %8.1f B/s (%6.2f us) | "
               "|dL|=%.2e |dS|=%.2e | chunk|dL|=%.2e roll|dS|=%.2e | greedy=%d/%d BPB=%.6f\n",
               pnames[p], steps / dt_host, 1e6 * dt_host / steps,
               steps / dt_gpu, 1e6 * dt_gpu / steps,
               max_ldiff, st_diff, chunk_ldiff, roll_sdiff, greedy_match, N_VER, bpb);

        /* CUDA-graphed block verification ceilings T = 4, 8, 16, 32, 64 */
        int Ts[] = {4, 8, 16, 32, 64};
        printf("  [%s graphed chunk ceiling]", pnames[p]);
        for (int ti = 0; ti < 5; ti++) {
            int T = Ts[ti];
            stream_state_reset(&st_fast);
            fast_sync_state_in(&E[p], &st_fast);
            for (int k = 0; k < 512; k += 64) fast_forward_chunk(&E[p], &st_fast, toks + k, 64, NULL, 0);
            for (int r = 0; r < 10; r++) fast_forward_chunk(&E[p], &st_fast, toks, T, clog, 0);
            int iters = 100;
            t0 = now_sec();
            for (int r = 0; r < iters; r++) fast_forward_chunk(&E[p], &st_fast, toks, T, clog, 0);
            double dt = now_sec() - t0;
            printf("  T=%d: %.0f B/s (%.0f us)", T, (iters * T) / dt, 1e6 * dt / iters);
        }
        printf("\n");
        free(clog);
    }

    if (do_bpb) {
        int n_win = 16, win_len = 2048, score_start = 1024, scored = 0;
        double sum_bpb[4] = {0, 0, 0, 0};
        int gmatch[3] = {0, 0, 0};
        float *rlog = malloc((size_t)win_len * 256 * sizeof(float));
        float *clog = malloc(64 * 256 * sizeof(float));
        BLAS_CHK(G.cublasSetMathMode(G.blas, 0));
        for (int w = 0; w < n_win; w++) {
            const uint8_t *buf = val_bytes + (size_t)w * 4096;
            int wtoks[2048];
            for (int i = 0; i < win_len; i++) wtoks[i] = buf[i];
            stream_state_reset(&st_ref);
            for (int pos = 0; pos < win_len; pos += 64) {
                model_stream_chunk(&M, &W, &st_ref, wtoks + pos, 64);
                CU_CHK(G.cuMemcpyDtoH(rlog + (size_t)pos * 256, W.logits, 64 * 256 * sizeof(float)));
            }
            for (int i = score_start; i < win_len - 1; i++) sum_bpb[0] += bpb_from_logits(rlog + (size_t)i * 256, wtoks[i + 1]);
            for (int p = 0; p < 3; p++) {
                stream_state_reset(&st_fast);
                fast_sync_state_in(&E[p], &st_fast);
                for (int pos = 0; pos < win_len; pos += 64) {
                    fast_forward_chunk(&E[p], &st_fast, wtoks + pos, 64, clog, 0);
                    for (int j = 0; j < 64; j++) {
                        int i = pos + j;
                        if (i >= score_start && i < win_len - 1) {
                            sum_bpb[p + 1] += bpb_from_logits(clog + (size_t)j * 256, wtoks[i + 1]);
                            if (argmax256(clog + (size_t)j * 256) == argmax256(rlog + (size_t)i * 256)) gmatch[p]++;
                        }
                    }
                }
            }
            scored += (win_len - 1 - score_start);
        }
        printf("[VAL BPB AUDIT, %d windows, %d scored bytes, strict-FP32 ref]\n", n_win, scored);
        printf("  REF  : %.6f BPB\n", sum_bpb[0] / scored);
        for (int p = 0; p < 3; p++) {
            printf("  %-4s : %.6f BPB (delta %+.6f BPB, greedy %d/%d = %.2f%%)\n",
                   pnames[p], sum_bpb[p+1]/scored, (sum_bpb[p+1]-sum_bpb[0])/scored,
                   gmatch[p], scored, 100.0 * gmatch[p] / scored);
        }
        free(rlog); free(clog);
    }

    free(ref_logits);
    stream_state_free(&st_ref);
    stream_state_free(&st_ref_600);
    stream_state_free(&st_fast);
    ws_free(&W);
}

int main(void) {
    gpu_init();
    kernels_load("src/kernels.cu", "src/kernels.ptx");
    stream_kernels_load(".");
    fast_kernels_load("fast/fast_kernels.cu", "runs/fast/build/fast_kernels.ptx");

    ByteData val = data_open("data/blood_val.bin");
    bench_model("M3 10M (8L x Dc=256, H=8, F=448)", ARM_TRI_R32_BOLTZ_10M, 8, 0, "ckpts/blood_10m_m3.bin", val.data, 1);
    bench_model("Spinor 1.5M (4L x Dc=128, H=4, F=272)", ARM_TRI_R32_BOLTZ, 4, 1, "ckpts/blood_1p5m_boltz256.bin", val.data, 1);
    data_close(&val);
    return 0;
}
