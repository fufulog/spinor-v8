/* Stand-alone scorer. Use the same model, PTX and loader as the actual
 * checkpoint. Keep this outside both training binaries. Run from microllm. */
#define main training_main
#ifdef SCORE_V5
#include "../../src/engine_v2.c"
#else
#include "../../src/engine.c"
#endif
#undef main

#include "probe.h"
enum { BATCH = 4 };

static void score(Model *m, Workspace *w, const ByteData *data, Row *rows, int b, FILE *out,
                  int perturb, int paths) {
    static int x[BATCH * SEQ];
    static float logits[BATCH * SEQ * VOCAB];
    static PathRow tree[BATCH];
    for (int i = 0; i < b; i++) {
        for (int j = 0; j < SEQ; j++)
            x[i * SEQ + j] = data->data[rows[i].window_start + j];
        if (perturb)
            for (int j = SEQ - SCORED / 2; j < SEQ; j++)
                x[i * SEQ + j] ^= 0x5a; // keep the original labels for comparison
    }
    CU_CHK(G.cuMemcpyHtoD(w->d_idx, x, (size_t)b * SEQ * sizeof(int)));
    model_forward(m, w, b, SEQ, m->cfg.default_K, 0, NULL);
    CU_CHK(G.cuMemcpyDtoH(logits, w->logits, (size_t)b * SEQ * VOCAB * sizeof(float)));
    for (int i = 0; i < b; i++) {
        tree[i].file_start = rows[i].file_start;
        tree[i].window_start = rows[i].window_start;
        for (int t = SEQ - SCORED; t < SEQ; t++) {
            const float *z = logits + (i * SEQ + t) * VOCAB;
            float peak = z[0];
            for (int j = 1; j < VOCAB; j++)
                if (z[j] > peak)
                    peak = z[j];
            double sum = 0, mass[VOCAB];
            for (int j = 0; j < VOCAB; j++) {
                mass[j] = exp((double)z[j] - peak);
                sum += mass[j];
            }
            const int target = data->data[rows[i].window_start + t + 1];
            double loss = (log(sum) + ((double)peak - z[target])) / LN2;
            if (!isfinite(loss) || loss < 0) {
                fprintf(stderr, "Invalid logits\n");
                exit(1);
            }
            rows[i].bits[t - (SEQ - SCORED)] = (float)loss;
            if (paths) {
                // Compute each conditional from the two whole subtrees.
                // Check against the unmodified 256-way cross entropy.
                double total = 0;
                int start = 0;
                for (int k = 0; k < 8; k++) {
                    int half = 128 >> k;
                    double left = 0, right = 0;
                    for (int j = start; j < start + half; j++) {
                        left += mass[j];
                        right += mass[j + half];
                    }
                    float l = (float)(log(right) - log(left));
                    tree[i].logit[t - (SEQ - SCORED)][k] = l;
                    total += log1p(exp((target & half) ? -(double)l : (double)l));
                    if (target & half)
                        start += half;
                }
                if (!isfinite(total) || fabs(total / LN2 - loss) > 1e-5) {
                    fprintf(stderr, "Conditional loss mismatch\n");
                    exit(1);
                }
            }
        }
    }
    if (out && (paths ? fwrite(tree, sizeof(PathRow), b, out)
                      : fwrite(rows, sizeof(Row), b, out)) != (size_t)b) {
        perror("scores");
        exit(1);
    }
}

/* Check the stored losses independently of the CPU cache. Perturb every
 * input from byte 1536 on, including the *target* of the last checked logit. */
static int check_prefix(Model *m, Workspace *w, const ByteData *data, const char *path) {
    FILE *in = fopen(path, "rb");
    Row ref[BATCH], rows[BATCH];
    if (!in)
        return 1;
    size_t got = fread(ref, sizeof(Row), BATCH, in);
    fclose(in);
    if (got != BATCH)
        return 1;
    for (int i = 0; i < BATCH; i++) {
        if ((size_t)ref[i].window_start + SEQ >= data->len)
            return 1;
        rows[i] = ref[i];
    }
    float max_diff = 0;
    for (int perturb = 0; perturb <= 1; perturb++) {
        score(m, w, data, rows, BATCH, NULL, perturb, 0);
        for (int i = 0; i < BATCH; i++)
            for (int j = 0; j < (perturb ? SCORED / 2 : SCORED); j++) {
                if (!isfinite(ref[i].bits[j]))
                    return 1;
                max_diff = fmaxf(max_diff, fabsf(ref[i].bits[j] - rows[i].bits[j]));
            }
    }
    fprintf(stderr, "Rescore and future perturbation max delta %.8g bpb\n", max_diff);
    return max_diff > 1e-4f;
}

int main(int argc, char **argv) {
    int check = argc == 3 && strcmp(argv[1], "--check") == 0;
    int paths = argc == 4 && strcmp(argv[1], "--paths") == 0;
    int train = paths && strcmp(argv[2], "train") == 0;
    int test = paths && strcmp(argv[2], "test") == 0;
    if ((argc != 2 && !check && !paths) ||
        (paths && !train && !test && strcmp(argv[2], "val"))) {
        fprintf(stderr, "usage: %s [--check | --paths train|val|test] scores-file\n", argv[0]);
        return 2;
    }
    ByteData data = data_open(train ? "data/blood_train.bin"
                                   : test ? "data/blood_test.bin" : "data/blood_val.bin");
    if (data.len >= UINT32_MAX)
        return 1;
    gpu_init();
#ifdef SCORE_V5
    g_gemmEx = (cublasGemmEx_fn)sym_req(G.h_cublas, "cublasGemmEx");
    g_fp16 = 1; /* The V5 engine uses the same flag for --bf16. */
    kernels_load("src/kernels_v2.cu", "src/kernels_v2.ptx");
    ModelCfg cfg = make_cfg(ARM_V5_W1024_CHAMP, 4, 1);
    const char *ckpt = "ckpts/blood_v5_w1024_memory.bin";
#else
    kernels_load("src/kernels.cu", "src/kernels.ptx");
    ModelCfg cfg = make_cfg(ARM_TRI_R32_BOLTZ_10M, 8, 0);
    const char *ckpt = "ckpts/blood_10m_m3.bin";
#endif
    Model m;
    model_init(&m, cfg, 42);
    model_load(&m, ckpt);
    Workspace w;
    ws_init(&w, cfg, BATCH, SEQ, cfg.default_K);
    if (check) {
        int status = check_prefix(&m, &w, &data, argv[2]);
        ws_free(&w);
        model_free(&m);
        data_close(&data);
        return status;
    }
    FILE *out = fopen(argv[argc - 1], "wbx");
    if (!out) {
        perror(argv[argc - 1]);
        return 1;
    }
    Row rows[BATCH];
    size_t n = 0, docs = 0;
    double start = now_sec();
    for (size_t f = 0; f < data.len;) {
        const uint8_t *nul = memchr(data.data + f, 0, data.len - f);
        size_t end = nul ? (size_t)(nul - data.data) : data.len;
        /* Use non-overlapping targets. Reserve at least SEQ bytes for the
         * external store. Align the last target with the last source byte. */
        if (end - f >= 2 * SEQ + 1) {
            docs++;
            for (size_t off = f + SEQ + (end - f - 1) % SEQ; off + SEQ < end; off += SEQ) {
                rows[n % BATCH].file_start = (uint32_t)f;
                rows[n % BATCH].window_start = (uint32_t)off;
                n++;
                if (n % BATCH == 0)
                    score(&m, &w, &data, rows, BATCH, out, 0, paths);
                if (n == BATCH || n % 256 == 0)
                    fprintf(stderr, "%zu windows, %.1f kB/s\n", n,
                            n * SEQ / 1000.0 / (now_sec() - start));
            }
        }
        if (train && n >= TRAIN_WINDOWS)
            break;
        f = end + 1;
    }
    if (n % BATCH)
        score(&m, &w, &data, rows, n % BATCH, out, 0, paths);
    if (fclose(out)) {
        perror("scores");
        return 1;
    }
    fprintf(stderr, "%zu files, %zu windows, %zu targets, %.2f seconds\n", docs, n, n * SCORED,
            now_sec() - start);
    ws_free(&w);
    model_free(&m);
    data_close(&data);
    return 0;
}
