/* Step 3A (Parzival Survival-Threshold Cold-TMU Gate) + Step 4 Route 2 Speed Gate:
 *   1. Evaluates 16 distinct NUL-delimited 8 KiB blood_test.bin records (131,072 B, exact
 *      Astra protocol) across survival thresholds tau in {-2.0(off), -0.05, 0.0, 0.05, 0.10, 0.20, 0.30}.
 *   2. Measures exact 64 KiB streaming T=1 decode speed on RTX 5050 for:
 *        - Dense cold BC5 (--exact-cold, zero break, zero Lazy-V)  [CRITICAL Route 2 baseline!]
 *        - Approx pruned BC5 (1.10 break + Lazy-V)
 *        - Parzival survival-threshold gated BC5 (tau = 0.0, 0.10, 0.20, 0.30)
 */
#define _DEFAULT_SOURCE
#include "v8_shared.h"
#include "v8_engine.h"

static double bpb_from_logits(const float *logits, int tgt, int *am_out) {
    float mx = logits[0]; int am = 0;
    for (int v = 1; v < 256; v++) if (logits[v] > mx) { mx = logits[v]; am = v; }
    double s = 0.0;
    for (int v = 0; v < 256; v++) s += exp((double)(logits[v] - mx));
    if (am_out) *am_out = am;
    return ((double)mx + log(s) - (double)logits[tgt]) / log(2.0);
}

static void vtmu_set_surv_tau(VEngine *e, float tau) {
    int bits = 0;
    memcpy(&bits, &tau, sizeof bits);
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    CU_CHK(G.cuMemcpyHtoD(e->tmu_dev + offsetof(VTMUDev, committed), &bits, sizeof bits));
}

int main(int argc, char **argv) {
    const char *ckpt = (argc > 1) ? argv[1] : "runs/v8/pretrain_12l_27m/v8_base_8k.bin";
    const char *dpath = (argc > 2) ? argv[2] : "data/blood_test.bin";
    g_loc_w_override = VW;
    g_v8_cu_override = "runs/v8/build/v8_stream_surv.cu";
    g_v8_ptx_override = "runs/v8/build/v8_stream_surv.ptx";
    init_driver();
    Model m; from_ckpt(&m, ckpt);
    m.cfg.loc_w = VW;
    VEngine e; vinit(&e, &m);
    ByteData td = data_open(dpath);

    /* Collect 16 distinct >= 8193 B NUL-delimited records from blood_test.bin */
    size_t recs[16];
    int n_recs = 0;
    size_t cur = 0;
    while (cur < td.len && n_recs < 16) {
        size_t end = cur;
        while (end < td.len && td.data[end] != 0) end++;
        if (end - cur >= 8193) recs[n_recs++] = cur;
        cur = end + 1;
    }
    printf("[PARZIVAL-3A] ckpt=%s | %d distinct >=8KiB records (%d bytes)\n", ckpt, n_recs, n_recs * 8192);

    vtmu_enable(&e, 8192, 8192);
    float *logits = malloc(16 * 256 * sizeof(float));
    const float taus[7] = {-2.0f, -0.05f, 0.0f, 0.05f, 0.10f, 0.20f, 0.30f};
    double base_tail[16];

    printf("\n%-12s | all BPB  | 4K-8K tail | Δtail vs off | worse/16 | 4K-8K acc\n", "surv_tau");
    printf("-------------------------------------------------------------------------\n");
    for (int ti = 0; ti < 7; ti++) {
        vtmu_set_exact(&e, 0);
        vtmu_set_surv_tau(&e, taus[ti]);
        double b_all = 0, b_tail = 0;
        long long n_all = 0, n_tail = 0, h_tail = 0;
        int worse = 0;
        for (int di = 0; di < n_recs; di++) {
            size_t off = recs[di];
            double doc_tail = 0;
            vreset(&e, 1);
            for (int pos = 0; pos < 8192; pos += 16) {
                int blk[16]; for (int j = 0; j < 16; j++) blk[j] = td.data[off + pos + j];
                vrun(&e, blk, 16, logits, NULL);
                for (int j = 0; j < 16; j++) {
                    int p = pos + j, tgt = td.data[off + p + 1], am = 0;
                    double loss = bpb_from_logits(logits + j * 256, tgt, &am);
                    b_all += loss; n_all++;
                    if (p >= 4096) { b_tail += loss; doc_tail += loss; n_tail++; if (am == tgt) h_tail++; }
                }
            }
            doc_tail /= 4096.0;
            if (ti == 0) base_tail[di] = doc_tail;
            else if (doc_tail > base_tail[di]) worse++;
        }
        double mt = b_tail / n_tail;
        double bt0 = 0; for (int di = 0; di < n_recs; di++) bt0 += base_tail[di]; bt0 /= n_recs;
        printf("tau=%+6.2f   | %.6f | %.6f   | %+.6f    | %2d / %2d  | %6.2f%%\n",
               taus[ti], b_all / n_all, mt, mt - bt0, worse, n_recs, 100.0 * h_tail / n_tail);
        fflush(stdout);
    }

    /* 2. Exact 64 KiB T=1 decode throughput: Dense (--exact-cold) vs Approx vs Survival-Gated! */
    printf("\n=== 64 KiB STREAMING DECODE SPEED (Dense vs Approx vs Parzival Survival Gate) ===\n");
    vtmu_enable(&e, 65536, 65536);
    vtmu_set_exact(&e, 0);
    vtmu_set_surv_tau(&e, -2.0f);
    vreset(&e, 1);
    vprefill(&e, td.data, 65280, 16);
    CUdeviceptr d_snap = gpu_alloc(sizeof(VState));
    CU_CHK(FC.cuMemcpyDtoDAsync(d_snap, e.s, sizeof(VState), e.stream));
    CU_CHK(FC.cuStreamSynchronize(e.stream));

    struct { const char *name; int exact; float tau; } sarms[6] = {
        {"Dense BC5 (--exact-cold)",     1, -2.0f},
        {"Approx BC5 (break+LazyV)",     0, -2.0f},
        {"Parzival surv tau=0.00",       0,  0.00f},
        {"Parzival surv tau=0.10",       0,  0.10f},
        {"Parzival surv tau=0.20",       0,  0.20f},
        {"Parzival surv tau=0.30",       0,  0.30f},
    };
    for (int si = 0; si < 6; si++) {
        CU_CHK(FC.cuMemcpyDtoDAsync(e.s, d_snap, sizeof(VState), e.stream));
        CU_CHK(FC.cuStreamSynchronize(e.stream));
        vtmu_sync_pos(&e, 65280);
        vtmu_set_exact(&e, sarms[si].exact);
        vtmu_set_surv_tau(&e, sarms[si].tau);
        int warm = td.data[65280]; vrun(&e, &warm, 1, logits, NULL);
        double t0 = now_sec();
        for (int i = 1; i < 256; i++) {
            int tok = td.data[(65280 + i) % (int)td.len];
            vrun(&e, &tok, 1, logits, NULL);
        }
        double dt = now_sec() - t0;
        printf("  %-26s: %6.1f B/s (%5.3f ms/tok)\n", sarms[si].name, 255.0 / dt, dt * 1e3 / 255.0);
        fflush(stdout);
    }

    G.cuMemFree(d_snap);
    vtmu_free(&e);
    free(logits); data_close(&td); model_free(&m);
    return 0;
}
