// Live RTX 5050 GPU Experiment: Orthogonal Post-Copy Residual Complex Spinor Ridge
// coupled with Exact Copy + TransCopy-40 on M3 10M FP16.
// Fits tangent heads STRICTLY on 32 blood_val.bin files; evaluates all 6 arms
// apples-to-apples on 48 locked held-out blood_test.bin files (98,256 bytes).
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ridge_reference.h"
#include "dual_bridge.h"

static double bpb_prob(double p) {
    if (p < 1e-12) p = 1e-12;
    return -log2(p);
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    gpu_init();
    kernels_load("src/kernels.cu", "runs/v10/build/kernels.ptx");
    fast_kernels_load("fast/fast_kernels.cu", "runs/v10/build/fast.ptx");
    tc_kernels_load("fast/tc_kernels.cu", "runs/v10/build/tc.ptx");
    ridge_gpu_kernels_load("fast/ridge_kernels.cu", "runs/v10/build/ridge.ptx");

    ModelCfg cfg = make_cfg(ARM_TRI_R32_BOLTZ_10M, 8, 0);
    Model M;
    model_init(&M, cfg, 42);
    model_load(&M, "ckpts/blood_10m_m3.bin");
    StreamState ST;
    stream_state_init(&ST, cfg);
    FastEngine E;
    fast_engine_init(&E, &M, &ST, FAST_PREC_F16);
    TcVerifier TV;
    tc_verifier_init(&TV, &E);
    RidgeGpuEngine RG;
    ridge_gpu_init(&RG, &E, &TV);

    // 1. Load disjoint blood_val.bin (32 docs) and locked blood_test.bin (48 docs)
    size_t val_sz = 0, test_sz = 0;
    uint8_t *val_data  = load_file_bin("data/blood_val.bin",  &val_sz);
    uint8_t *test_data = load_file_bin("data/blood_test.bin", &test_sz);
    enum { NVAL = 32, NTEST = 48, NSTEPS = 2047 };
    DocSpan vdocs[NVAL], tdocs[NTEST];
    assert(find_docs(val_data,  val_sz,  NSTEPS + 1, vdocs, NVAL)  == NVAL);
    assert(find_docs(test_data, test_sz, NSTEPS + 1, tdocs, NTEST) == NTEST);

    // 2. Collect M3 FP16 base logits on blood_val.bin using fast T=64 chunks (<2s on GPU!)
    double t0 = now_sec();
    float *val_logits = malloc((size_t)NVAL * NSTEPS * 256 * sizeof(float));
    assert(val_logits);
    const uint8_t *vptrs[NVAL];
    ridge_gpu_set_params(&RG, 30.0f, 4.0f, 1.0f, 1.0f, 4, 0, 0);
    CU_CHK(FC.cuStreamSynchronize(E.stream));

    int toks[64];
    for (int d = 0; d < NVAL; d++) {
        vptrs[d] = val_data + vdocs[d].start;
        stream_state_reset(&ST);
        fast_sync_state_in(&E, &ST);
        ridge_gpu_zero(&RG);
        for (int pos = 0; pos < NSTEPS; pos += 64) {
            int ch = (NSTEPS - pos < 64) ? (NSTEPS - pos) : 64;
            for (int j = 0; j < ch; j++) toks[j] = vptrs[d][pos + j];
            float *dst = val_logits + ((size_t)d * NSTEPS + pos) * 256;
            ridge_gpu_tc_chunk(&RG, &ST, toks, ch, dst, 0, 0);
        }
    }
    printf("M3 FP16 val prefill (%d docs x %d B) done in %.2fs\n", NVAL, NSTEPS, now_sec() - t0);

    // Fit v9 g24 and TransCopy-40 heads STRICTLY on blood_val.bin!
    DualTcCtx *tc_g24 = dual_tc_create(0);
    DualTcCtx *tc_g40 = dual_tc_create(1);
    dual_tc_fit(tc_g24, vptrs, NVAL, NSTEPS, val_logits);
    dual_tc_fit(tc_g40, vptrs, NVAL, NSTEPS, val_logits);
    free(val_logits);

    // 3. Evaluate all 6 locked arms on 48 held-out blood_test.bin files (98,256 B) LIVE ON GPU!
    // Arm 0: base_fp16         (unmodified M3 FP16)
    // Arm 1: gpu_ridge         (64 KiB FP16 GPU Complex Spinor Ridge, K=4, adj-res)
    // Arm 2: v9_g24            (exact contiguous copy g24 on M3 base)
    // Arm 3: transcopy_g40     (TransCopy-40 on M3 base)
    // Arm 4: naive_dual        (independent GPU Ridge + TransCopy-40)
    // Arm 5: ortho_dual        (ORTHOGONAL post-copy residual GPU Ridge + TransCopy-40!)
    double bpb[6][NTEST];
    memset(bpb, 0, sizeof bpb);
    double sum_bpb[6] = {0};
    double res_pre_sq = 0.0, res_post_sq = 0.0; // track residual energy reduction!

    // Pass A: Arms 0, 2, 3 share exact same base_fp16 GPU T=1 trajectory (zero redundant GPU work!)
    printf("\nRunning Pass A (base_fp16 + v9_g24 + transcopy_g40) on 48 locked test files...\n");
    ridge_gpu_set_params(&RG, 30.0f, 4.0f, 1.0f, 1.0f, 4, 0, 0);
    CU_CHK(FC.cuStreamSynchronize(E.stream));
    t0 = now_sec();
    for (int d = 0; d < NTEST; d++) {
        const uint8_t *doc = test_data + tdocs[d].start;
        stream_state_reset(&ST);
        fast_sync_state_in(&E, &ST);
        ridge_gpu_zero(&RG);
        dual_tc_reset_doc(tc_g24);
        dual_tc_reset_doc(tc_g40);
        for (int t = 0; t < NSTEPS; t++) {
            float lbuf[256];
            ridge_gpu_step_t1(&RG, &ST, doc[t], lbuf, NULL);
            int y = doc[t + 1];
            double p0[256], q24g[256], q24r[256], q40g[256], q40r[256];
            dual_tc_step(tc_g24, doc[t], lbuf, p0, q24g, q24r);
            dual_tc_step(tc_g40, doc[t], lbuf, p0, q40g, q40r);
            bpb[0][d] += bpb_prob(p0[y]);
            bpb[2][d] += bpb_prob(q24g[y]);
            bpb[3][d] += bpb_prob(q40g[y]);
            dual_tc_observe(tc_g24, y);
            dual_tc_observe(tc_g40, y);
        }
        for (int a = 0; a < 4; a++) if (a != 1) { bpb[a][d] /= NSTEPS; sum_bpb[a] += bpb[a][d]; }
    }
    printf("Pass A done in %.2fs\n", now_sec() - t0);

    // Pass B: Arms 1 (gpu_ridge) & 4 (naive_dual) share exact same independent GPU Ridge trajectory!
    printf("Running Pass B (gpu_ridge + naive_dual) on 48 locked test files...\n");
    ridge_gpu_set_params(&RG, 30.0f, 4.0f, 1.0f, 1.0f, 4, 1, 1);
    CU_CHK(FC.cuStreamSynchronize(E.stream));
    t0 = now_sec();
    for (int d = 0; d < NTEST; d++) {
        const uint8_t *doc = test_data + tdocs[d].start;
        stream_state_reset(&ST);
        fast_sync_state_in(&E, &ST);
        ridge_gpu_zero(&RG);
        dual_tc_reset_doc(tc_g40);
        for (int t = 0; t < NSTEPS; t++) {
            float lbuf[256];
            int y = doc[t + 1];
            ridge_gpu_step_online_t1(&RG, &ST, doc[t], y, lbuf);
            double pr[256], qg[256], qr[256];
            dual_tc_step(tc_g40, doc[t], lbuf, pr, qg, qr);
            bpb[1][d] += bpb_prob(pr[y]);
            bpb[4][d] += bpb_prob(qg[y]);
            dual_tc_observe(tc_g40, y);
        }
        bpb[1][d] /= NSTEPS; sum_bpb[1] += bpb[1][d];
        bpb[4][d] /= NSTEPS; sum_bpb[4] += bpb[4][d];
    }
    printf("Pass B done in %.2fs\n", now_sec() - t0);

    // Pass C: Arm 5 (ORTHOGONAL POST-COPY RESIDUAL GPU COMPLEX SPINOR RIDGE + TransCopy-40!)
    // GPU ridge_update_t1 receives log(q_dual) so r_t = E_{y_t} - E_{q_dual}[E_v] is strictly
    // orthogonal to discrete exact+transductive copy memory!
    printf("Running Pass C (ortho_dual: Post-Copy Residual GPU Ridge + TransCopy-40) on 48 locked test files...\n");
    ridge_gpu_set_params(&RG, 30.0f, 4.0f, 1.0f, 1.0f, 4, 1, 1);
    CU_CHK(FC.cuStreamSynchronize(E.stream));
    t0 = now_sec();
    for (int d = 0; d < NTEST; d++) {
        const uint8_t *doc = test_data + tdocs[d].start;
        stream_state_reset(&ST);
        fast_sync_state_in(&E, &ST);
        ridge_gpu_zero(&RG);
        dual_tc_reset_doc(tc_g40);
        for (int t = 0; t < NSTEPS; t++) {
            float lbuf[256], lpost[256];
            int y = doc[t + 1];
            ridge_gpu_step_t1(&RG, &ST, doc[t], lbuf, NULL);
            double pr[256], qg[256], qr[256];
            dual_tc_step(tc_g40, doc[t], lbuf, pr, qg, qr);
            bpb[5][d] += bpb_prob(qg[y]);
            res_pre_sq  += (1.0 - pr[y]) * (1.0 - pr[y]);
            res_post_sq += (1.0 - qg[y]) * (1.0 - qg[y]);
            for (int v = 0; v < 256; v++) lpost[v] = (float)log(fmax(qg[v], 1e-12));
            CU_CHK(FC.cuMemcpyHtoDAsync(E.logits, lpost, 256 * sizeof(float), E.stream));
            ridge_gpu_update_t1_after(&RG, &ST, y);
            dual_tc_observe(tc_g40, y);
        }
        bpb[5][d] /= NSTEPS; sum_bpb[5] += bpb[5][d];
    }
    printf("Pass C done in %.2fs  (post-copy surprise energy ratio: %.3f)\n",
           now_sec() - t0, res_post_sq / res_pre_sq);

    // Write per-file locked test CSV
    FILE *csv = fopen("runs/v10/gpu_ortho_dual_test.csv", "w");
    assert(csv);
    fputs("doc,base_fp16,gpu_ridge,v9_g24,transcopy_g40,naive_dual,ortho_dual\n", csv);
    for (int d = 0; d < NTEST; d++) {
        fprintf(csv, "%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f\n",
                d, bpb[0][d], bpb[1][d], bpb[2][d], bpb[3][d], bpb[4][d], bpb[5][d]);
    }
    assert(!fclose(csv));

    static const char *names[6] = {
        "base_fp16", "gpu_ridge_64k", "v9_g24", "transcopy_g40", "naive_dual", "ortho_dual"
    };
    printf("\n=== M3 10M LIVE GPU LOCKED TEST SUMMARY (48 files x 2,047 B = 98,256 B) ===\n");
    double m0 = sum_bpb[0] / NTEST;
    for (int a = 0; a < 6; a++) {
        double ma = sum_bpb[a] / NTEST;
        int w_base = 0, w_tc = 0, w_nd = 0;
        for (int d = 0; d < NTEST; d++) {
            if (bpb[a][d] < bpb[0][d]) w_base++;
            if (bpb[a][d] < bpb[3][d]) w_tc++;
            if (bpb[a][d] < bpb[4][d]) w_nd++;
        }
        printf("  %-15s : %.6f BPB  (vs base %+.6f, %2d/48 | vs tc40 %+.6f, %2d/48 | vs naive %+.6f, %2d/48)\n",
               names[a], ma, m0 - ma, w_base,
               (sum_bpb[3] / NTEST) - ma, w_tc,
               (sum_bpb[4] / NTEST) - ma, w_nd);
    }

    dual_tc_free(tc_g24);
    dual_tc_free(tc_g40);
    free(val_data);
    free(test_data);
    return 0;
}
