/* Real 12-Layer End-to-End 8 KB blood_test.bin BPB & Greedy-Match Evaluator
 * for BC5_SNORM Hardware Texture KV Compression vs Exact FP16.
 *
 * Build:
 *   gcc -O3 -march=native -DV8_CTX8K -Isrc -Iv8 v8/eval_bc5_bpb.c -o runs/v8/build/eval_bc5_bpb -ldl -lm -lpthread
 * Run:
 *   ./runs/v8/build/eval_bc5_bpb <ckpt.bin> <ptx_path> [n_docs=4] [step_mode=1] [data=data/blood_test.bin]
 *     step_mode=16 (fast chunked, valid for FP16 & BC5-C) or step_mode=1 (streaming, required for BC5-A & Hybrid)
 */
#define _DEFAULT_SOURCE
#include "v8_shared.h"
#include "v8_engine.h"

static double logsumexp256(const float *logits, int tgt, int *argmax_out) {
    float mx = logits[0];
    int am = 0;
    for (int v = 1; v < 256; v++) {
        if (logits[v] > mx) { mx = logits[v]; am = v; }
    }
    double s = 0.0;
    for (int v = 0; v < 256; v++) s += exp((double)(logits[v] - mx));
    if (argmax_out) *argmax_out = am;
    return ((double)mx + log(s) - (double)logits[tgt]) / log(2.0);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <ckpt.bin> <cu_path> <ptx_path> [n_docs=4] [step_mode=1] [data=data/blood_test.bin]\n", argv[0]);
        return 1;
    }
    const char *ckpt = argv[1];
    const char *cu   = argv[2];
    const char *ptx  = argv[3];
    int n_docs    = (argc >= 5) ? atoi(argv[4]) : 4;
    int step_mode = (argc >= 6) ? atoi(argv[5]) : 1;
    const char *dpath = (argc >= 7) ? argv[6] : "data/blood_test.bin";
    if (step_mode != 1 && step_mode != 16) { fprintf(stderr, "step_mode must be 1 or 16\n"); return 1; }

    g_loc_w_override = VW;
    g_v8_cu_override = cu;
    g_v8_ptx_override = ptx;
    init_driver();
    Model m; from_ckpt(&m, ckpt);
    m.cfg.loc_w = VW;
    VEngine e; vinit(&e, &m);

    ByteData td = data_open(dpath);
    const int T = 8192;
    size_t stride = (td.len > (size_t)T * (size_t)n_docs) ? ((td.len - (size_t)T) / (size_t)(n_docs > 1 ? n_docs - 1 : 1)) : (size_t)T;
    float *logits = (float *)malloc((size_t)step_mode * 256 * sizeof(float));
    assert(logits);

    double bpb_all = 0, bpb_1k = 0, bpb_1k4k = 0, bpb_4k8k = 0;
    long long n_all = 0, n_1k = 0, n_1k4k = 0, n_4k8k = 0, hit_all = 0, hit_4k8k = 0;
    double t0 = now_sec();

    for (int di = 0; di < n_docs; di++) {
        size_t off = (size_t)di * stride;
        if (off + (size_t)T + 1 > td.len) off = td.len - (size_t)T - 1;
        vreset(&e, 1);
        for (int pos = 0; pos < T; pos += step_mode) {
            int blk[16];
            for (int j = 0; j < step_mode; j++) blk[j] = (int)td.data[off + (size_t)pos + (size_t)j];
            vrun(&e, blk, step_mode, logits, NULL);
            for (int j = 0; j < step_mode; j++) {
                int p = pos + j;
                int tgt = (int)td.data[off + (size_t)p + 1];
                int am = 0;
                double loss = logsumexp256(logits + (size_t)j * 256, tgt, &am);
                bpb_all += loss; n_all++;
                if (am == tgt) hit_all++;
                if (p < 1024) { bpb_1k += loss; n_1k++; }
                else if (p < 4096) { bpb_1k4k += loss; n_1k4k++; }
                else { bpb_4k8k += loss; n_4k8k++; if (am == tgt) hit_4k8k++; }
            }
        }
    }
    double dt = now_sec() - t0;
    printf("[BC5 12L-8K BPB] ptx=%s docs=%d mode=T%d | all=%.5f | 0-1K=%.5f | 1K-4K=%.5f | 4K-8K=%.5f | acc=%.2f%% (4K-8K=%.2f%%) | %.1fs\n",
           ptx, n_docs, step_mode,
           bpb_all / n_all, bpb_1k / n_1k, bpb_1k4k / n_1k4k, bpb_4k8k / n_4k8k,
           100.0 * hit_all / n_all, 100.0 * hit_4k8k / n_4k8k, dt);

    free(logits);
    data_close(&td);
    model_free(&m);
    return 0;
}
