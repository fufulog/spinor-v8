// Phase 3 Verification & Benchmark: Live CUDA-Graph Streaming Clue Sheet 2
// Far-History Attention + SPD-Guarded L=2,048 Prior-Anchored Forgetting.
// Usage: stream_far_bench CHECKPOINT val|test [out.csv] [v7_10k|v7_4k]
#include "../v6/shared.h"
#include "../fast/v6_engine.h"
#include "../v6/woodbury_merge.h"

enum { MAX_F = 16, EVAL_LEN = 4096 };

// Empirical >10% far-mass head masks from v7/audit_far_attn.c:
// V7-10K (6 heads): L1 H0, L2 H0, L3 H0, L5 H1, L5 H6, L5 H7
static uint64_t mask_v7_10k(void) {
    return (1ULL << (1*8+0)) | (1ULL << (2*8+0)) | (1ULL << (3*8+0))
         | (1ULL << (5*8+1)) | (1ULL << (5*8+6)) | (1ULL << (5*8+7));
}
// V7-4K (10 heads): adds L1 H1, L3 H1, L3 H2, L4 H2
static uint64_t mask_v7_4k(void) {
    return mask_v7_10k()
         | (1ULL << (1*8+1)) | (1ULL << (3*8+1)) | (1ULL << (3*8+2)) | (1ULL << (4*8+2));
}

static double score_file_stream(VEngine *e, const uint8_t *buf, int len, int block,
                                double *b0_1k, double *bfar) {
    vreset(e, 1);
    float logits[VT * 256];
    int tok[VT];
    double s_all = 0.0, s_0 = 0.0, s_f = 0.0;
    int n_0 = 0, n_f = 0;
    for (int j = 0; j < len; j += block) {
        int t = (len - j < block) ? (len - j) : block;
        for (int i = 0; i < t; i++) tok[i] = buf[j + i];
        vrun(e, tok, t, logits, NULL);
        for (int i = 0; i < t; i++) {
            const float *lg = logits + i * 256;
            float mx = lg[0];
            for (int v = 1; v < 256; v++) if (lg[v] > mx) mx = lg[v];
            double sm = 0.0;
            for (int v = 0; v < 256; v++) sm += exp((double)(lg[v] - mx));
            double b = ((double)(mx - lg[buf[j + i + 1]]) + log(sm)) / LN2;
            s_all += b;
            if (j + i < 1024) { s_0 += b; n_0++; }
            else { s_f += b; n_f++; }
        }
    }
    if (b0_1k) *b0_1k = n_0 ? s_0 / n_0 : 0.0;
    if (bfar)  *bfar  = n_f ? s_f / n_f : 0.0;
    return s_all / len;
}

static void check_t1_vs_t16_and_reject(VEngine *e, const uint8_t *buf, int len, const char *tag) {
    float *l1 = malloc((size_t)len * 256 * sizeof(float));
    float *l16 = malloc((size_t)len * 256 * sizeof(float));
    assert(l1 && l16);
    vreset(e, 1);
    for (int j = 0; j < len; j++) {
        int tk = buf[j];
        vrun(e, &tk, 1, l1 + (size_t)j * 256, NULL);
    }
    vreset(e, 1);
    int tok[VT];
    for (int j = 0; j < len; j += VT) {
        int t = (len - j < VT) ? (len - j) : VT;
        for (int i = 0; i < t; i++) tok[i] = buf[j + i];
        vrun(e, tok, t, l16 + (size_t)j * 256, NULL);
    }
    float max_abs = 0.0f;
    int mism = 0;
    for (int j = 0; j < len; j++) {
        int b1 = 0, b16 = 0;
        for (int v = 0; v < 256; v++) {
            float d = fabsf(l1[(size_t)j * 256 + v] - l16[(size_t)j * 256 + v]);
            if (d > max_abs) max_abs = d;
            if (l1[(size_t)j * 256 + v] > l1[(size_t)j * 256 + b1]) b1 = v;
            if (l16[(size_t)j * 256 + v] > l16[(size_t)j * 256 + b16]) b16 = v;
        }
        if (b1 != b16) mism++;
    }
    // Forced rejection test past pos=1536 (inside far-history active zone!)
    int rej_fail = 0;
    int base_len = 1530;
    vreset(e, 1);
    vprefill(e, buf, base_len, VT);
    int ref_out[32];
    for (int j = 0; j < 32; j++) {
        int tk = (j == 0) ? buf[base_len] : ref_out[j - 1];
        int ans = 0;
        vrun(e, &tk, 1, NULL, &ans);
        ref_out[j] = ans;
    }
    for (int cut = 1; cut < VT; cut++) {
        vreset(e, 1);
        vprefill(e, buf, base_len, VT);
        int draft[VT], out[VT];
        draft[0] = buf[base_len];
        for (int i = 1; i < VT; i++) draft[i] = (i == cut) ? ((ref_out[i - 1] + 1) & 255) : ref_out[i - 1];
        int acc = vspec(e, draft, VT, out);
        if (acc != cut) { rej_fail++; continue; }
        for (int i = 0; i < acc; i++) if (out[i] != ref_out[i]) rej_fail++;
        for (int j = acc; j < 32; j++) {
            int tk = ref_out[j - 1], ans = 0;
            vrun(e, &tk, 1, NULL, &ans);
            if (ans != ref_out[j]) rej_fail++;
        }
    }
    printf("  [parity %-18s] len=%d T1-v-T16 max_abs=%.3e greedy_mism=%d/%d forced_rej_fail=%d\n",
           tag, len, max_abs, mism, len, rej_fail);
    free(l1); free(l16);
}

static double bench_t1_bps(VEngine *e, const uint8_t *buf, int prefill_len, int gen_len) {
    vreset(e, 1);
    vprefill(e, buf, prefill_len, VT);
    int tok = buf[prefill_len], ans = 0;
    vrun(e, &tok, 1, NULL, &ans); // warmup graph
    double t0 = now_sec();
    for (int i = 0; i < gen_len; i++) {
        vrun(e, &ans, 1, NULL, &ans);
    }
    double dt = now_sec() - t0;
    return (double)gen_len / dt;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: stream_far_bench CHECKPOINT val|test [out.csv] [v7_10k|v7_4k]\n");
        return 1;
    }
    const char *ckpt = argv[1];
    const char *split = argv[2];
    const char *csv_path = argc > 3 ? argv[3] : NULL;
    int is_4k = (argc > 4 && strcmp(argv[4], "v7_4k") == 0);
    uint64_t mask = is_4k ? mask_v7_4k() : mask_v7_10k();

    init_driver();
    Model m; from_ckpt(&m, ckpt);
    VEngine e; vinit(&e, &m);

    ByteData bd = open_split(split);
    const uint8_t *files[MAX_F];
    int nf = 0;
    for (size_t off = 0; off < bd.len && nf < MAX_F; ) {
        size_t end = off;
        while (end < bd.len && bd.data[end] != 0) end++;
        if (end - off >= EVAL_LEN + 1) files[nf++] = bd.data + off;
        off = end + 1;
    }
    assert(nf >= 4);
    FILE *csv = csv_path ? fopen(csv_path, "w") : NULL;
    if (csv) fprintf(csv, "arm,split,mode,k_top,h_far,horizon,bpb_all,bpb_0_1k,bpb_far,t1_bps_at_2k,t1_bps_at_4k\n");

    struct { const char *name; int mode, k, h, hor; } arms[] = {
        {"base_win1024",      0, 0, 1024,    0},
        {"base_L2k",          0, 0, 1024, 2048},
        {"far_nt_4k_k4",      1, 4, 4096,    0},
        {"far_tail_4k_k4",    2, 4, 4096,    0},
        {"far_tail_4k_k8",    2, 8, 4096,    0},
        {"far_tail_4k_k8_L2k",2, 8, 4096, 2048},
    };
    int na = (int)(sizeof(arms) / sizeof(arms[0]));

    printf("=== PHASE 3 STREAMING CLUE2 + L=2K BENCH (ckpt=%s split=%s mask=%s nf=%d len=%d) ===\n",
           ckpt, split, is_4k ? "v7_4k(10H)" : "v7_10k(6H)", nf, EVAL_LEN);
    for (int ai = 0; ai < na; ai++) {
        vset_horizon(&e, arms[ai].hor);
        vfar_enable(&e, arms[ai].mode, arms[ai].k, arms[ai].h, arms[ai].mode ? mask : 0ULL);
        if (ai == 0 || ai == 3 || ai == 5) {
            check_t1_vs_t16_and_reject(&e, files[0], 1600, arms[ai].name);
        }
        double sa = 0, s0 = 0, sf = 0;
        for (int fi = 0; fi < nf; fi++) {
            double b0 = 0, bf = 0;
            sa += score_file_stream(&e, files[fi], EVAL_LEN, VT, &b0, &bf);
            s0 += b0; sf += bf;
        }
        sa /= nf; s0 /= nf; sf /= nf;
        double bps2k = bench_t1_bps(&e, files[0], 2048, 256);
        double bps4k = bench_t1_bps(&e, files[0], 3800, 256);
        printf("  %-20s all=%.5f 0-1K=%.5f far=%.5f | T=1@2K=%7.1f B/s  T=1@4K=%7.1f B/s\n",
               arms[ai].name, sa, s0, sf, bps2k, bps4k);
        if (csv) fprintf(csv, "%s,%s,%d,%d,%d,%d,%.7f,%.7f,%.7f,%.2f,%.2f\n",
                         arms[ai].name, split, arms[ai].mode, arms[ai].k, arms[ai].h, arms[ai].hor,
                         sa, s0, sf, bps2k, bps4k);
    }
    if (csv) fclose(csv);
    return 0;
}
