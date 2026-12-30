// Verify bit-exact / FP16 parity between engine_v8 (trainer forward) and v8_stream.ptx (CUDA-graph T=16/T=1 streaming)
// Build: clang -std=c11 -O3 -march=native -Isrc -Iruns/v6/build v8/check_v8_stream_parity.c -ldl -lm -o runs/v8/build/check_v8_stream_parity
#define _DEFAULT_SOURCE
#include "v8_shared.h"
#include "v8_engine.h"

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <v8_ckpt.bin> [T=256]\n", argv[0]); return 1; }
    int T = (argc >= 3) ? atoi(argv[2]) : 256;
    if (T < 16 || (T % 16) != 0) { fprintf(stderr, "T must be multiple of 16\n"); return 1; }
    g_loc_w_override = VW;
    if (T >= 2048) g_grad_ckpt = 1;
    init_driver();
    Model m; from_ckpt(&m, argv[1]);
    m.cfg.loc_w = VW;
    VEngine e; vinit(&e, &m);
    printf("[V8 STREAM INFO] VW=%d VR=%d VS=%d sizeof(VState)=%.2f MiB sizeof(VWeights)=%.2f MiB\n",
           VW, VR, VS, (double)sizeof(VState) / (1024.0 * 1024.0), (double)sizeof(VWeights) / (1024.0 * 1024.0));

    // 1. Run trainer forward on T bytes of real Blood code from blood_val.bin
    ByteData va = data_open("data/blood_val.bin");
    int *hx = malloc((size_t)T * sizeof(int));
    uint8_t *raw = malloc((size_t)T);
    for (int i = 0; i < T; i++) { raw[i] = va.data[i]; hx[i] = (int)raw[i]; }

    Workspace W; ws_init(&W, m.cfg, 1, T, m.cfg.default_K);
    CU_CHK(G.cuMemcpyHtoD(W.d_idx, hx, (size_t)T * sizeof(int)));
    model_forward(&m, &W, 1, T, m.cfg.default_K, 0, NULL);
    float *ref_log = malloc((size_t)T * 256 * sizeof(float));
    CU_CHK(G.cuMemcpyDtoH(ref_log, W.logits, (size_t)T * 256 * sizeof(float)));

    // 2. Run CUDA-graph VEngine T=1 step-by-step and T=16 chunked
    float *t1_log = malloc((size_t)T * 256 * sizeof(float));
    float *t16_log = malloc((size_t)T * 256 * sizeof(float));

    vreset(&e, 1);
    double t0 = now_sec();
    for (int i = 0; i < T; i++) {
        int tok = raw[i];
        vrun(&e, &tok, 1, t1_log + (size_t)i * 256, NULL);
    }
    double dt_t1 = (now_sec() - t0) * 1e3;

    vreset(&e, 1);
    double t1 = now_sec();
    for (int off = 0; off < T; off += 16) {
        int blk[16];
        for (int j = 0; j < 16; j++) blk[j] = raw[off + j];
        vrun(&e, blk, 16, t16_log + (size_t)off * 256, NULL);
    }
    double dt_t16 = (now_sec() - t1) * 1e3;

    // Compare T=1 vs T=16, and T=1 vs trainer
    float max_t1_t16 = 0.0f, max_ref_t1 = 0.0f;
    int mis_t1_t16 = 0, mis_ref_t1 = 0;
    for (int i = 0; i < T; i++) {
        int a_ref = 0, a_t1 = 0, a_t16 = 0;
        for (int v = 0; v < 256; v++) {
            float r = ref_log[i * 256 + v], x = t1_log[i * 256 + v], y = t16_log[i * 256 + v];
            if (fabsf(x - y) > max_t1_t16) max_t1_t16 = fabsf(x - y);
            if (fabsf(r - x) > max_ref_t1) max_ref_t1 = fabsf(r - x);
            if (r > ref_log[i * 256 + a_ref]) a_ref = v;
            if (x > t1_log[i * 256 + a_t1]) a_t1 = v;
            if (y > t16_log[i * 256 + a_t16]) a_t16 = v;
        }
        if (a_t1 != a_t16) mis_t1_t16++;
        if (a_ref != a_t1) mis_ref_t1++;
    }
    printf("[V8 STREAM PARITY] T=%d (VW=%d) | T1-vs-T16: max_abs=%.6f greedy_mis=%d/%d | Ref-vs-T1: max_abs=%.4f greedy_mis=%d/%d | T1=%.2f ms (%.0f B/s) T16=%.2f ms (%.0f B/s)\n",
           T, VW, max_t1_t16, mis_t1_t16, T, max_ref_t1, mis_ref_t1, T,
           dt_t1, T / (dt_t1 * 1e-3), dt_t16, T / (dt_t16 * 1e-3));
    free(hx); free(raw); free(ref_log); free(t1_log); free(t16_log);
    ws_free(&W); data_close(&va); model_free(&m);
    return (mis_t1_t16 == 0 && mis_ref_t1 <= (T / 64 + 2)) ? 0 : 1;
}
