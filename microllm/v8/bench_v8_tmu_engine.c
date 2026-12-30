/* End-to-End Verification & Benchmark of Live 12-Layer V8_TMU_KV Engine:
 * Hot 1 KB Exact FP16 Tensor-Core Ring + Cold 8 KB / 32 KB / 64 KB Hardware BC5_SNORM TMU!
 *
 * Tests:
 *   1. Exact 1K regression check (TMU off): T1 vs T16 max_abs == 0.000000.
 *   2. Exact 8K live BPB & accuracy on blood_test.bin (4 x 8 KB = 32,768 B) with REAL hardware
 *      CU_AD_FORMAT_BC5_SNORM tex2D<float4> TMU vs lossless 8K FP16 baseline (0.49780)!
 *   3. Exact live T=16 prefill speed (B/s), T=1 streaming decode speed (B/s), and VRAM footprint
 *      at 8 KB, 32 KB, and 64 KB full 12-layer context on RTX 5050 SM 12.0!
 *
 * Build:
 *   gcc -O3 -march=native -Wall -Wno-unused-function -Wno-unused-variable -Isrc -Iv8 -Iruns/v6/build \
 *       v8/bench_v8_tmu_engine.c -o runs/v8/build/bench_v8_tmu_engine -ldl -lm -lpthread
 */
#define _DEFAULT_SOURCE
#include "v8_shared.h"
#include "v8_engine.h"

static double bpb_from_logits(const float *logits, int tgt, int *am_out) {
    float mx = logits[0]; int am = 0;
    for (int v = 1; v < 256; v++) { if (logits[v] > mx) { mx = logits[v]; am = v; } }
    double s = 0.0;
    for (int v = 0; v < 256; v++) s += exp((double)(logits[v] - mx));
    if (am_out) *am_out = am;
    return ((double)mx + log(s) - (double)logits[tgt]) / log(2.0);
}

int main(int argc, char **argv) {
    const char *ckpt = (argc > 1) ? argv[1] : "runs/v8/pretrain_12l_27m/v8_base_8k.bin";
    const char *dpath = (argc > 2) ? argv[2] : "data/blood_test.bin";
    g_loc_w_override = VW;
    init_driver();
    Model m; from_ckpt(&m, ckpt);
    m.cfg.loc_w = VW;
    VEngine e; vinit(&e, &m);
    ByteData td = data_open(dpath);

    printf("[V8_TMU_KV] Hot VW=%d VR=%d VS=%d VS_TOT=%d (VTMU_SPLITS=%d) | VState=%.2f MiB VWeights=%.2f MiB\n",
           VW, VR, VS, VS_TOT, VTMU_SPLITS,
           (double)sizeof(VState) / (1024.0 * 1024.0), (double)sizeof(VWeights) / (1024.0 * 1024.0));

    /* 1. 1K TMU-off T1 vs T16 bit-exactness check */
    float *l1 = malloc(256 * 256 * sizeof(float));
    float *l16 = malloc(256 * 256 * sizeof(float));
    vreset(&e, 1);
    for (int i = 0; i < 256; i++) { int tok = td.data[i]; vrun(&e, &tok, 1, l1 + i * 256, NULL); }
    vreset(&e, 1);
    for (int i = 0; i < 256; i += 16) {
        int blk[16]; for (int j = 0; j < 16; j++) blk[j] = td.data[i + j];
        vrun(&e, blk, 16, l16 + i * 256, NULL);
    }
    float max_diff = 0.0f;
    for (int i = 0; i < 256 * 256; i++) {
        float d = fabsf(l1[i] - l16[i]); if (d > max_diff) max_diff = d;
    }
    printf("[1] 1K TMU-off parity: T1-vs-T16 max_abs=%.6f (expect 0.000000)\n", max_diff);
    free(l1); free(l16);

    /* 2. Real 8 KB Hardware TMU BC5_SNORM BPB + T1 vs T16 parity on blood_test.bin (4 x 8 KB) */
    vtmu_enable(&e, 8192, 8192);
    const int T = 8192, n_docs = 4;
    assert(td.len > (size_t)T);
    size_t stride = (td.len - (size_t)T - 1) / (size_t)(n_docs - 1);
    float *logits = malloc(16 * 256 * sizeof(float));
    double bpb_all = 0, bpb_1k = 0, bpb_1k4k = 0, bpb_4k8k = 0;
    long long n_all = 0, n_1k = 0, n_1k4k = 0, n_4k8k = 0, hit_all = 0, hit_4k8k = 0;
    double t0 = now_sec();
    for (int di = 0; di < n_docs; di++) {
        size_t off = (size_t)di * stride;
        vreset(&e, 1);
        for (int pos = 0; pos < T; pos += 16) {
            int blk[16]; for (int j = 0; j < 16; j++) blk[j] = td.data[off + pos + j];
            vrun(&e, blk, 16, logits, NULL);
            for (int j = 0; j < 16; j++) {
                int p = pos + j, tgt = td.data[off + p + 1], am = 0;
                double loss = bpb_from_logits(logits + j * 256, tgt, &am);
                bpb_all += loss; n_all++; if (am == tgt) hit_all++;
                if (p < 1024) { bpb_1k += loss; n_1k++; }
                else if (p < 4096) { bpb_1k4k += loss; n_1k4k++; }
                else { bpb_4k8k += loss; n_4k8k++; if (am == tgt) hit_4k8k++; }
            }
        }
    }
    double dt_8k = now_sec() - t0;
    printf("[2] LIVE HW-TMU 8K BPB (4x8KB blood_test.bin, T16): all=%.5f | 0-1K=%.5f | 1K-4K=%.5f | 4K-8K=%.5f | acc=%.2f%% (4K-8K=%.2f%%) | %.2fs (%.0f B/s)\n",
           bpb_all / n_all, bpb_1k / n_1k, bpb_1k4k / n_1k4k, bpb_4k8k / n_4k8k,
           100.0 * hit_all / n_all, 100.0 * hit_4k8k / n_4k8k, dt_8k, (double)(n_docs * T) / dt_8k);

    /* Quick T1 vs T16 parity check at pos 2048..2112 (approx AND exact-cold modes!) */
    float *t1_log = malloc(64 * 256 * sizeof(float));
    float *t16_log = malloc(64 * 256 * sizeof(float));
    float *ex_t1 = malloc(64 * 256 * sizeof(float));
    float *ex_t16 = malloc(64 * 256 * sizeof(float));
    vtmu_set_exact(&e, 0);
    vreset(&e, 1);
    vprefill(&e, td.data, 2048, 16);
    for (int i = 0; i < 64; i++) { int tok = td.data[2048 + i]; vrun(&e, &tok, 1, t1_log + i * 256, NULL); }
    vreset(&e, 1);
    vprefill(&e, td.data, 2048, 16);
    for (int i = 0; i < 64; i += 16) {
        int blk[16]; for (int j = 0; j < 16; j++) blk[j] = td.data[2048 + i + j];
        vrun(&e, blk, 16, t16_log + i * 256, NULL);
    }
    vtmu_set_exact(&e, 1);
    vreset(&e, 1);
    vprefill(&e, td.data, 2048, 16);
    for (int i = 0; i < 64; i++) { int tok = td.data[2048 + i]; vrun(&e, &tok, 1, ex_t1 + i * 256, NULL); }
    vreset(&e, 1);
    vprefill(&e, td.data, 2048, 16);
    for (int i = 0; i < 64; i += 16) {
        int blk[16]; for (int j = 0; j < 16; j++) blk[j] = td.data[2048 + i + j];
        vrun(&e, blk, 16, ex_t16 + i * 256, NULL);
    }
    vtmu_set_exact(&e, 0);
    float tmu_t1_t16 = 0.0f, ex_t1_t16 = 0.0f, approx_vs_ex = 0.0f;
    for (int i = 0; i < 64 * 256; i++) {
        float d1 = fabsf(t1_log[i] - t16_log[i]); if (d1 > tmu_t1_t16) tmu_t1_t16 = d1;
        float d2 = fabsf(ex_t1[i] - ex_t16[i]);   if (d2 > ex_t1_t16)  ex_t1_t16 = d2;
        float d3 = fabsf(t1_log[i] - ex_t1[i]);   if (d3 > approx_vs_ex) approx_vs_ex = d3;
    }
    printf("[2b] LIVE HW-TMU Cold-Range (pos 2048..2112): approx T1-vs-T16=%.6f | exact-cold T1-vs-T16=%.6f | approx-vs-exact=%.6f\n\n",
           tmu_t1_t16, ex_t1_t16, approx_vs_ex);
    free(t1_log); free(t16_log); free(ex_t1); free(ex_t16);

    /* 3. Live 12-Layer Prefill & Streaming Decode Throughput Benchmark across 8 KB, 32 KB, 64 KB! */
    int ctxs[3] = {8192, 32768, 65536};
    printf("Context | Total Engine VRAM (vs FP16) | Prefill T=16 (ms / B/s)   | Decode T=1 @ full ctx (B/s / ms/tok)\n");
    printf("--------------------------------------------------------------------------------------------------------\n");
    for (int ci = 0; ci < 3; ci++) {
        int C = ctxs[ci];
        vtmu_enable(&e, C, C);
        /* Warmup CUDA graphs */
        vreset(&e, 1);
        vprefill(&e, td.data, 32, 16);
        int dummy = td.data[32]; vrun(&e, &dummy, 1, logits, NULL);

        /* Prefill C - 256 bytes */
        int pref_n = C - 256;
        vreset(&e, 1);
        double tp0 = now_sec();
        vprefill(&e, td.data, pref_n, 16);
        double dt_p = now_sec() - tp0;

        /* Stream-decode 256 bytes right at full context depth C-256..C! */
        double td0 = now_sec();
        for (int i = 0; i < 256; i++) {
            int tok = td.data[(pref_n + i) % (int)td.len];
            vrun(&e, &tok, 1, logits, NULL);
        }
        double dt_d = now_sec() - td0;

        double vram_tmu = ((double)sizeof(VState) + 12.0 * 2.0 * (double)C * 256.0 + 12.0 * 8.0 * (double)C * 4.0) / (1024.0 * 1024.0);
        double vram_fp16 = ((double)sizeof(VState) + 12.0 * 2.0 * (double)C * 256.0 * 4.0) / (1024.0 * 1024.0);
        printf("%5d KB | %6.1f MiB (vs %6.1f MiB) | %7.1f ms (%8.0f B/s) | %8.0f B/s (%5.3f ms/tok)\n",
               C / 1024, vram_tmu, vram_fp16,
               dt_p * 1e3, (double)pref_n / dt_p,
               256.0 / dt_d, dt_d * 1e3 / 256.0);
    }

    vtmu_free(&e);
    free(logits); data_close(&td); model_free(&m);
    return 0;
}
