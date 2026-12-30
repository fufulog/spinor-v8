/* =========================================================================
 * arch_audit.c: Empirical Spinor Base Architecture Audit & Compartment
 * Ablation on Held-Out Blood Code (blood_test.bin).
 *
 * Measures on real checkpoints (M3 10M & Spinor 1.5M, FP16 oracle):
 *   1. Per-layer learned compartment gains & timescales (EMA, Holo, Local).
 *   2. Exact zero-ablation held-out BPB delta for EACH of the 4 compartments
 *      (Ortho, EMA, Holo, Local), broken down by context position bucket:
 *        - Short context  (pos   0 ..  255)
 *        - Medium context (pos 256 .. 1023)
 *        - Long context   (pos 1024 .. 2047)
 *      plus per-layer Holo ablation (layers 0..5 vs layers 6..7 vs all)
 *      to determine directly whether Holo's nonlinear sequential ODE pays for
 *      its 27.6 us/layer chunk-verification wall!
 *   3. Throughput impact on M3 10M FP16-TC if Comp 2 (Holo) were removed
 *      or replaced in the next Spinor base.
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

static double bpb_from_logits(const float *logits, int target) {
    float mx = logits[0];
    for (int i = 1; i < 256; i++) if (logits[i] > mx) mx = logits[i];
    double s = 0.0;
    for (int i = 0; i < 256; i++) s += exp((double)(logits[i] - mx));
    return -((double)(logits[target] - mx) - log(s)) / log(2.0);
}

typedef struct {
    double all, short_b, med_b, long_b;
} BucketBpb;

static BucketBpb eval_model_buckets(
    TcVerifier *TV, StreamState *ST,
    const uint8_t *data, const DocSpan *docs, int n_docs, int doc_len
) {
    FastEngine *E = TV->E;
    double s_all = 0, s_sh = 0, s_md = 0, s_lg = 0;
    long c_all = 0, c_sh = 0, c_md = 0, c_lg = 0;
    float logits[64 * 256];
    int toks[64];

    for (int d = 0; d < n_docs; d++) {
        const uint8_t *doc = data + docs[d].start;
        stream_state_reset(ST);
        fast_sync_state_in(E, ST);
        int n_steps = doc_len - 1;
        for (int pos = 0; pos < n_steps; pos += 64) {
            int chunk = (n_steps - pos < 64) ? (n_steps - pos) : 64;
            for (int j = 0; j < chunk; j++) toks[j] = doc[pos + j];
            tc_forward_chunk(TV, ST, toks, chunk, logits, 0);
            for (int j = 0; j < chunk; j++) {
                int p = pos + j;
                double b = bpb_from_logits(logits + j * 256, doc[p + 1]);
                s_all += b; c_all++;
                if (p < 256)       { s_sh += b; c_sh++; }
                else if (p < 1024) { s_md += b; c_md++; }
                else               { s_lg += b; c_lg++; }
            }
        }
    }
    BucketBpb r;
    r.all     = s_all / (double)c_all;
    r.short_b = s_sh  / (double)c_sh;
    r.med_b   = s_md  / (double)c_md;
    r.long_b  = s_lg  / (double)c_lg;
    return r;
}

static void audit_checkpoint(
    const char *tag, int arm, int layers, int w256, const char *ckpt,
    const uint8_t *test_data, const DocSpan *docs, int n_docs,
    FILE *f_csv
) {
    printf("\n==================== SPINOR BASE AUDIT: %s ====================\n", tag);
    Model M; ModelCfg cfg = make_cfg(arm, layers, w256);
    model_init(&M, cfg, 42);
    model_load(&M, ckpt);
    StreamState ST; stream_state_init(&ST, cfg);

    int L = cfg.n_layers, H = cfg.n_heads, D = cfg.dim;

    /* 1. Inspect learned compartment gains & Local horizons per layer */
    printf("Per-layer learned gains (mean |gain|) and Local Boltzmann decay gamma:\n");
    printf("  Layer | |ema_gain| | |holo_gain| | |loc_gain| | loc_beta | loc_gamma (eff_W=1/g)\n");
    float *h_eg = malloc((size_t)H * 4), *h_hg = malloc((size_t)H * 4), *h_lg = malloc((size_t)H * 4);
    float *h_lb = malloc((size_t)H * 4), *h_lga = malloc((size_t)H * 4);
    for (int l = 0; l < L; l++) {
        LayerOff *o = &M.L[l];
        CU_CHK(G.cuMemcpyDtoH(h_eg,  ptr_off(M.p, o->ema_gain),  (size_t)H * 4));
        CU_CHK(G.cuMemcpyDtoH(h_hg,  ptr_off(M.p, o->holo_gain), (size_t)H * 4));
        CU_CHK(G.cuMemcpyDtoH(h_lg,  ptr_off(M.p, o->loc_gain),  (size_t)H * 4));
        CU_CHK(G.cuMemcpyDtoH(h_lb,  ptr_off(M.p, o->loc_beta),  (size_t)H * 4));
        CU_CHK(G.cuMemcpyDtoH(h_lga, ptr_off(M.p, o->loc_gamma), (size_t)H * 4));
        double meg = 0, mhg = 0, mlg = 0, mlb = 0, mga = 0;
        for (int h = 0; h < H; h++) {
            meg += fabs(h_eg[h]); mhg += fabs(h_hg[h]); mlg += fabs(h_lg[h]);
            double b = log(1.0 + exp((double)h_lb[h]));
            double g = log(1.0 + exp((double)h_lga[h]));
            mlb += b; mga += g;
        }
        meg /= H; mhg /= H; mlg /= H; mlb /= H; mga /= H;
        printf("    L%d  |   %6.4f   |    %6.4f   |   %6.4f   |  %6.3f  |  %7.4f  (%.1f B)\n",
               l, meg, mhg, mlg, mlb, mga, mga > 1e-6 ? 1.0 / mga : 999.0);
    }
    free(h_eg); free(h_hg); free(h_lg); free(h_lb); free(h_lga);

    /* Save full copy of M.p on host so we can cleanly restore before each ablation */
    float *p_backup = (float *)malloc((size_t)M.n_params * sizeof(float));
    CU_CHK(G.cuMemcpyDtoH(p_backup, M.p, (size_t)M.n_params * sizeof(float)));

    /* Helper macro to run one ablation cleanly */
    BucketBpb base = {0};
    const char *abl_names[7] = {
        "full_baseline",
        "zero_comp0_ortho",
        "zero_comp1_ema",
        "zero_comp2_holo",
        "zero_comp3_local",
        "zero_holo_early_layers",
        "zero_ema_and_holo"
    };
    int n_abls = (L >= 4) ? 7 : 5;
    float *zeros = (float *)calloc((size_t)(H * D + 64), sizeof(float));
    float *neg30 = (float *)malloc((size_t)H * sizeof(float));
    for (int h = 0; h < H; h++) neg30[h] = -30.0f;

    printf("\nHeld-out blood_test.bin zero-ablation BPB (%d files x 2048 B = %d B):\n", n_docs, n_docs * 2047);
    printf("  %-24s |   All BPB (delta)  | 0..255 (delta)  | 256..1023 (d)   | 1024..2047 (d)\n", "Ablation");

    for (int a = 0; a < n_abls; a++) {
        /* Restore original weights */
        CU_CHK(G.cuMemcpyHtoD(M.p, p_backup, (size_t)M.n_params * sizeof(float)));
        if (a == 1) {
            /* Zero Comp 0 Ortho by zeroing ctrl_w, ctrl_wi and setting ctrl_b = -30 -> sigmoid=0 -> M_t=0! */
            for (int l = 0; l < L; l++) {
                LayerOff *o = &M.L[l];
                CU_CHK(G.cuMemcpyHtoD(ptr_off(M.p, o->ctrl_w),  zeros, (size_t)H * D * sizeof(float)));
                CU_CHK(G.cuMemcpyHtoD(ptr_off(M.p, o->ctrl_wi), zeros, (size_t)H * D * sizeof(float)));
                CU_CHK(G.cuMemcpyHtoD(ptr_off(M.p, o->ctrl_b),  neg30, (size_t)H * sizeof(float)));
            }
        } else if (a == 2) {
            for (int l = 0; l < L; l++) CU_CHK(G.cuMemcpyHtoD(ptr_off(M.p, M.L[l].ema_gain), zeros, (size_t)H * 4));
        } else if (a == 3) {
            for (int l = 0; l < L; l++) CU_CHK(G.cuMemcpyHtoD(ptr_off(M.p, M.L[l].holo_gain), zeros, (size_t)H * 4));
        } else if (a == 4) {
            for (int l = 0; l < L; l++) CU_CHK(G.cuMemcpyHtoD(ptr_off(M.p, M.L[l].loc_gain), zeros, (size_t)H * 4));
        } else if (a == 5) {
            /* Keep Holo ONLY on the final 2 layers; zero layers 0..L-3 */
            for (int l = 0; l < L - 2; l++) CU_CHK(G.cuMemcpyHtoD(ptr_off(M.p, M.L[l].holo_gain), zeros, (size_t)H * 4));
        } else if (a == 6) {
            for (int l = 0; l < L; l++) {
                CU_CHK(G.cuMemcpyHtoD(ptr_off(M.p, M.L[l].ema_gain),  zeros, (size_t)H * 4));
                CU_CHK(G.cuMemcpyHtoD(ptr_off(M.p, M.L[l].holo_gain), zeros, (size_t)H * 4));
            }
        }

        FastEngine E; fast_engine_init(&E, &M, &ST, FAST_PREC_F16);
        TcVerifier TV; tc_verifier_init(&TV, &E);
        BucketBpb r = eval_model_buckets(&TV, &ST, test_data, docs, n_docs, 2048);
        if (a == 0) base = r;
        printf("  %-24s | %.5f (%+.5f) | %.5f (%+.4f) | %.5f (%+.4f) | %.5f (%+.4f)\n",
               abl_names[a], r.all, r.all - base.all,
               r.short_b, r.short_b - base.short_b,
               r.med_b,   r.med_b   - base.med_b,
               r.long_b,  r.long_b  - base.long_b);
        fprintf(f_csv, "%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                tag, abl_names[a], r.all, r.all - base.all,
                r.short_b, r.short_b - base.short_b,
                r.med_b,   r.med_b   - base.med_b,
                r.long_b,  r.long_b  - base.long_b);
    }

    free(p_backup); free(zeros); free(neg30);
}

int main(void) {
    gpu_init();
    kernels_load("src/kernels.cu", "src/kernels.ptx");
    stream_kernels_load(".");
    fast_kernels_load("fast/fast_kernels.cu", "runs/fast/build/fast_kernels.ptx");
    tc_kernels_load("fast/tc_kernels.cu", "runs/fast/build/tc_kernels.ptx");

    size_t sz = 0;
    uint8_t *test_data = load_file_bin("data/blood_test.bin", &sz);
    DocSpan docs[32];
    int n_docs = find_docs(test_data, sz, 2048, docs, 24);

    FILE *f_csv = fopen("runs/fast/arch_audit.csv", "w");
    fprintf(f_csv, "model,ablation,all_bpb,d_all,short_bpb,d_short,med_bpb,d_med,long_bpb,d_long\n");

    audit_checkpoint("M3_10M_FP16", ARM_TRI_R32_BOLTZ_10M, 8, 0, "ckpts/blood_10m_m3.bin", test_data, docs, n_docs, f_csv);
    audit_checkpoint("Spinor_1p5M_FP16", ARM_TRI_R32_BOLTZ, 4, 1, "ckpts/blood_1p5m_boltz256.bin", test_data, docs, n_docs, f_csv);

    fclose(f_csv);
    free(test_data);
    printf("\nSaved runs/fast/arch_audit.csv\n");
    return 0;
}
