/* =========================================================================
   bench_mega.c: Verify and benchmark the Single-Launch Persistent Cooperative
   Megakernel (FP32 exact, FP16 L2-resident, INT8 L2-resident) against exact
   reference model_stream_chunk (with CUBLAS_DEFAULT_MATH = strict IEEE FP32
   for bit-tight oracle verification!) on M3 10M AND Spinor 1.5M!
   ========================================================================= */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "live_base.h"
#include "mega_stream.h"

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

static void run_model(const char *tag, ArmKind arm, int k_train, int big,
                      const char *ckpt_path, const uint8_t *val_bytes) {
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

    /* Strict FP32 reference (disable TF32 on cuBLAS!) over 600 bytes */
    BLAS_CHK(G.cublasSetMathMode(G.blas, 0)); /* CUBLAS_DEFAULT_MATH = strict FP32 */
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

    /* Re-enable TF32 for reference speed baseline (original default) */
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
    for (int i = 0; i < 256; i++) {
        model_stream_chunk(&M, &W, &st_ref, &cur_tok, 1);
        CU_CHK(G.cuMemcpyDtoH(lbuf, W.logits, 256 * sizeof(float)));
        cur_tok = argmax256(lbuf);
    }
    double ref_dt = now_sec() - t0;
    printf("[REF   ] T=1 causal: %8.1f B/s (%7.2f us/B) | 600B strict-FP32 BPB=%.6f\n",
           256.0 / ref_dt, 1e6 * ref_dt / 256.0, ref_bpb);

    const char *pnames[3] = {"FP32", "FP16", "INT8"};
    for (int p = 0; p < 3; p++) {
        FastEngine E;
        fast_engine_init(&E, &M, &st_ref_600, p);
        MegaEngine ME;
        mega_init(&ME, &E, &st_fast);

        /* Verify 600 bytes against strict-FP32 reference (including exact state diff!) */
        stream_state_reset(&st_fast);
        mega_sync_in(&ME);
        double max_ldiff = 0.0, bpb = 0.0;
        int greedy_ok = 0;
        for (int i = 0; i < N_VER; i++) {
            mega_step_t1(&ME, toks[i], lbuf);
            const float *rl = ref_logits + (size_t)i * 256;
            for (int v = 0; v < 256; v++) {
                double d = fabs((double)lbuf[v] - (double)rl[v]);
                if (d > max_ldiff) max_ldiff = d;
            }
            if (argmax256(lbuf) == argmax256(rl)) greedy_ok++;
            if (i < N_VER - 1) bpb += bpb_from_logits(lbuf, toks[i + 1]);
        }
        bpb /= (N_VER - 1);
        mega_sync_out(&ME);
        double st_diff = max_state_diff(&st_ref_600, &st_fast);

        /* Benchmark 1: T=1 single-stream with full 256-logit D2H + CPU argmax every byte */
        stream_state_reset(&st_fast);
        mega_sync_in(&ME);
        for (int i = 0; i < 512; i++) mega_step_t1(&ME, toks[i], NULL);
        cur_tok = toks[511];
        for (int i = 0; i < 64; i++) { mega_step_t1(&ME, cur_tok, lbuf); cur_tok = argmax256(lbuf); }
        int steps = 2048;
        t0 = now_sec();
        for (int i = 0; i < steps; i++) {
            mega_step_t1(&ME, cur_tok, lbuf);
            cur_tok = argmax256(lbuf);
        }
        double dt_d2h = now_sec() - t0;

        /* Benchmark 2: T=1 single-stream with GPU argmax (4B D2H every byte, host-synced every byte) */
        CU_CHK(FC.cuMemcpyHtoDAsync(E.d_tok, &cur_tok, sizeof(int), E.stream));
        CU_CHK(FC.cuStreamSynchronize(E.stream));
        for (int i = 0; i < 64; i++) cur_tok = mega_step_t1_greedy(&ME);
        t0 = now_sec();
        for (int i = 0; i < steps; i++) cur_tok = mega_step_t1_greedy(&ME);
        double dt_1sync = now_sec() - t0;

        /* Benchmark 3: Pure GPU-resident causal chain (64 sequential dependent bytes inside 1 launch,
           still 100% causal byte-by-byte autoregressive, removes 6 us host launch/sync!) */
        for (int r = 0; r < 4; r++) mega_run_greedy_n(&ME, 64);
        t0 = now_sec();
        for (int r = 0; r < 32; r++) mega_run_greedy_n(&ME, 64);
        double dt_chain = now_sec() - t0;

        printf("[MEGA %s] +1KB_D2H: %8.1f B/s (%6.2f us) | +4B_sync: %8.1f B/s (%6.2f us) | "
               "GPU_chain64: %8.1f B/s (%6.2f us)\n",
               pnames[p],
               steps / dt_d2h,   1e6 * dt_d2h / steps,
               steps / dt_1sync, 1e6 * dt_1sync / steps,
               (32 * 64) / dt_chain, 1e6 * dt_chain / (32 * 64));
        printf("            verify 600B: max|dLogit|=%.2e max|dState|=%.2e greedy=%d/%d BPB=%.6f (d=%+.6f)\n",
               max_ldiff, st_diff, greedy_ok, N_VER, bpb, bpb - ref_bpb);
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
    mega_kernels_load("fast/mega_kernels.cu", "runs/fast/build/mega_kernels.ptx");

    ByteData val = data_open("data/blood_val.bin");
    run_model("M3 10M (8L x Dc=256, H=8, F=448)", ARM_TRI_R32_BOLTZ_10M, 8, 0, "ckpts/blood_10m_m3.bin", val.data);
    run_model("Spinor 1.5M (4L x Dc=128, H=4, F=272)", ARM_TRI_R32_BOLTZ, 4, 1, "ckpts/blood_1p5m_boltz256.bin", val.data);
    data_close(&val);
    return 0;
}
