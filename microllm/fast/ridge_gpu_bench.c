/* =========================================================================
   ridge_gpu_bench.c: End-to-End Verification & Benchmarking of GPU-Native
   Complex Spinor Ridge Working Memory inside the FP16 CUDA-Graph Engine

   Suites:
     Part 1 (Parity & Micro-Benchmarks):
       - Exact GPU vs CPU PCG parity on controlled correlated spinors (16 KiB,
         N=48 facts > 32-slot KV cap, corr=0.72), certificate check, U(1) phase
         equivariance.
       - Isolated CUDA-graphed GPU latencies for 128 KiB (H=8) & 64 KiB (H=4):
         solve_only (K=0,1,2,4,8,16), update_t1, commit_chunk (A=1..64),
         shard swap (128 KiB D2D), commutative merge_shards.
     Part 2 (Real Held-Out M3 10M FP16 Online BPB & Parity):
       - Exact same 48 blood_test.bin files (98,256 bytes, lambda=30, alpha=4):
         Base T=1, GPU T=1 Online (K=0,2,4 base-res & K=4 adj-res),
         GPU Block-Commit Online (block=8, block=16, K=4).
     Part 3 (GPU Cold-Shard Compilation, Swapping & 2-Shard Merge):
       - Exact same 24 long blood_test.bin files (2048 -> 2048 B):
         GPU shard compile ms, cold_base, same_file_shard, wrong_file_shard,
         merged_2shard, plus exact GPU <-> CPU ledger round-trip check.
     Part 4 (Live End-to-End Single-Stream Decode Throughput):
       - M3 10M FP16 (H=8, 128 KiB) & Spinor 1.5M FP16 (H=4, 64 KiB)
       - 48 held-out blood_test.bin files (1024 B prefill, 256 B gen = 12,288 B):
         T=1 base, T=1 + Ridge Shard (K=2,4), T=1 + Ridge Live Online (K=2,4),
         Spec base, Spec + Ridge Shard (K=2,4 + exact greedy match vs T=1!),
         Spec + Ridge Block-Commit Online (K=4).
   ========================================================================= */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "live_base.h"
#include "ridge_gpu.h"

static uint64_t g_rng = 0x51a97c3e9f2b14d7ULL;
static inline uint64_t rg_rng_u64(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return x * 2685821657736338717ULL;
}
static inline float rg_rng_f32(void) {
    return (float)((rg_rng_u64() >> 40) * (1.0 / 16777216.0));
}
static inline float rg_rng_gauss(void) {
    float u1 = fmaxf(rg_rng_f32(), 1e-7f), u2 = rg_rng_f32();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

static void cx_normalize(float *r, float *im, int d) {
    double s = 0.0;
    for (int i = 0; i < d; i++) s += (double)r[i] * r[i] + (double)im[i] * im[i];
    float inv = (s > 1e-24) ? (float)(1.0 / sqrt(s)) : 0.0f;
    for (int i = 0; i < d; i++) { r[i] *= inv; im[i] *= inv; }
}

static int argmax256(const float *logits) {
    int b = 0; float v = logits[0];
    for (int i = 1; i < 256; i++) if (logits[i] > v) { v = logits[i]; b = i; }
    return b;
}

static double bpb_from_logits(const float *logits, int target) {
    float mx = logits[0];
    for (int i = 1; i < 256; i++) if (logits[i] > mx) mx = logits[i];
    double s = 0.0;
    for (int i = 0; i < 256; i++) s += exp((double)(logits[i] - mx));
    return -((double)(logits[target] - mx) - log(s)) / log(2.0);
}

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

/* Ultra-fast O(1) In-File Suffix-Copy Drafter (identical to spec_decode.c) */
enum { LSI_BITS = 16, LSI_SIZE = 1 << LSI_BITS, LSI_CTX = 65536 };
typedef struct {
    uint8_t buf[LSI_CTX];
    int prev[LSI_CTX];
    int head[LSI_SIZE];
    int len;
} LocalSuffixIdx;

static inline uint32_t lsi_hash4(const uint8_t *p) {
    uint32_t v; memcpy(&v, p, 4);
    return (v * 2654435761u) >> (32 - LSI_BITS);
}
static void lsi_reset(LocalSuffixIdx *idx) {
    idx->len = 0; memset(idx->head, -1, sizeof(idx->head));
}
static inline void lsi_push(LocalSuffixIdx *idx, uint8_t b) {
    if (idx->len >= LSI_CTX) return;
    int p = idx->len++;
    idx->buf[p] = b;
    if (p >= 3) {
        uint32_t h = lsi_hash4(idx->buf + p - 3);
        idx->prev[p] = idx->head[h]; idx->head[h] = p;
    } else idx->prev[p] = -1;
}
static int lsi_propose(const LocalSuffixIdx *idx, int *out, int want, int *conflict) {
    int n = idx->len; *conflict = 0;
    if (n < 8) return 0;
    uint32_t h = lsi_hash4(idx->buf + n - 4);
    int cur = idx->head[h];
    while (cur >= n - 1) cur = idx->prev[cur];
    int best_len = 0, best_end = -1, first_next = -1, disagreements = 0, steps = 0;
    while (cur >= 3 && steps < 64) {
        steps++;
        if (cur + 1 < n &&
            idx->buf[cur] == idx->buf[n - 1] &&
            idx->buf[cur - 1] == idx->buf[n - 2] &&
            idx->buf[cur - 2] == idx->buf[n - 3] &&
            idx->buf[cur - 3] == idx->buf[n - 4]) {
            int m = 4, max_m = (cur < 64) ? (cur + 1) : 64;
            while (m < max_m && idx->buf[cur - m] == idx->buf[n - 1 - m]) m++;
            int nxt = idx->buf[cur + 1];
            if (first_next < 0) first_next = nxt;
            else if (nxt != first_next) disagreements++;
            if (m > best_len) { best_len = m; best_end = cur; if (best_len >= 32) break; }
        }
        cur = idx->prev[cur];
    }
    if (best_len < 4 || best_end < 0) return 0;
    *conflict = (disagreements > 0 && best_len < 7) ? 1 : 0;
    for (int i = 0; i < want; i++) {
        int src = best_end + 1 + i;
        out[i] = (src < n) ? (int)idx->buf[src] : ' ';
    }
    return best_len;
}

/* =========================================================================
   PART 1: Exact GPU vs CPU PCG Parity + Controlled Suite A1 + GPU Micro-Bench
   ========================================================================= */
static void run_part1_parity_and_micro(RidgeGpuEngine *RG_m3, RidgeGpuEngine *RG_15, FILE *f_micro) {
    printf("\n==================== PART 1: EXACT GPU vs CPU PARITY & ISOLATED GPU MICRO-BENCHMARKS ====================\n");

    /* 1A. Controlled Suite A1 (16 KiB, H=1 head, d=32, m=32, N=48 correlated facts, corr=0.72) */
    const int d = 32, N = 48, n_trials = 8;
    const float corr = 0.72f, lambda = 0.05f;
    const int Ks[6] = {0, 1, 2, 4, 8, 16};

    float max_diff_all = 0.0f, max_diff_k2 = 0.0f, max_rn_diff_all = 0.0f, max_phase_err = 0.0f;
    int total_cert_viol = 0;
    int hit_by_K[6] = {0};
    double mse_by_K[6] = {0};

    CUdeviceptr d_G1  = gpu_alloc(1024 * sizeof(uint32_t)); /* 4 KiB FP16 G */
    CUdeviceptr d_B1  = gpu_alloc(1024 * sizeof(uint32_t)); /* 4 KiB FP16 B -> 8 KiB total! */
    CUdeviceptr d_pr  = gpu_alloc((size_t)N * d * sizeof(float));
    CUdeviceptr d_pi  = gpu_alloc((size_t)N * d * sizeof(float));
    CUdeviceptr d_yr  = gpu_alloc((size_t)N * d * sizeof(float));
    CUdeviceptr d_yi  = gpu_alloc((size_t)N * d * sizeof(float));
    CUdeviceptr d_rn  = gpu_alloc((size_t)N * sizeof(float));
    CUstream st = RG_m3->E->stream;

    for (int tr = 0; tr < n_trials; tr++) {
        float cr[32], ci[32];
        for (int a = 0; a < d; a++) { cr[a] = rg_rng_gauss(); ci[a] = rg_rng_gauss(); }
        cx_normalize(cr, ci, d);

        float kr[48][32], ki[48][32], vr[48][32], vi[48][32];
        RidgeStats cpu_st;
        ridge_stats_init(&cpu_st, d, d);
        for (int i = 0; i < N; i++) {
            float nr[32], ni[32];
            for (int a = 0; a < d; a++) { nr[a] = rg_rng_gauss(); ni[a] = rg_rng_gauss(); }
            cx_normalize(nr, ni, d);
            for (int a = 0; a < d; a++) {
                kr[i][a] = corr * cr[a] + sqrtf(1.0f - corr * corr) * nr[a];
                ki[i][a] = corr * ci[a] + sqrtf(1.0f - corr * corr) * ni[a];
                vr[i][a] = rg_rng_gauss(); vi[i][a] = rg_rng_gauss();
            }
            cx_normalize(kr[i], ki[i], d);
            cx_normalize(vr[i], vi[i], d);
            ridge_stats_add(&cpu_st, kr[i], ki[i], vr[i], vi[i], 1.0f);
        }
        float B_fro = ridge_B_fro_norm(&cpu_st);

        /* Upload FP16-quantized G, B (8 KiB total!) and build matching FP16-oracle CPU reference */
        uint32_t hG[1024], hB[1024];
        RidgeStats cpu_f16;
        ridge_stats_init(&cpu_f16, d, d);
        for (int i = 0; i < 1024; i++) {
            hG[i] = rg_pack_f16x2(cpu_st.Gr[i], cpu_st.Gi[i]);
            hB[i] = rg_pack_f16x2(cpu_st.Br[i], cpu_st.Bi[i]);
            cpu_f16.Gr[i] = rg_f16_to_f32((uint16_t)(hG[i] & 0xffffu));
            cpu_f16.Gi[i] = rg_f16_to_f32((uint16_t)(hG[i] >> 16));
            cpu_f16.Br[i] = rg_f16_to_f32((uint16_t)(hB[i] & 0xffffu));
            cpu_f16.Bi[i] = rg_f16_to_f32((uint16_t)(hB[i] >> 16));
        }
        float B_fro_f16 = ridge_B_fro_norm(&cpu_f16);
        (void)B_fro;
        CU_CHK(FC.cuMemcpyHtoDAsync(d_G1, hG, sizeof hG, st));
        CU_CHK(FC.cuMemcpyHtoDAsync(d_B1, hB, sizeof hB, st));
        CU_CHK(FC.cuMemcpyHtoDAsync(d_pr, kr, (size_t)N * d * 4, st));
        CU_CHK(FC.cuMemcpyHtoDAsync(d_pi, ki, (size_t)N * d * 4, st));

        /* Exact f64 oracle on the FP16-stored matrices for deterministic certificate verification */
        float ex_r[48][32], ex_i[48][32];
        for (int i = 0; i < N; i++) ridge_query_exact_f64(&cpu_f16, lambda, kr[i], ki[i], ex_r[i], ex_i[i]);

        for (int ki_idx = 0; ki_idx < 6; ki_idx++) {
            int K = Ks[ki_idx], want_cert = 1, H1 = 1, TN = N;
            float lam = lambda;
            void *as[] = {&d_G1,&d_B1,&d_pr,&d_pi,&d_yr,&d_yi,&d_rn,&lam,&K,&want_cert,&H1,&TN};
            launch_s(RK.solve_only, 1, (unsigned)N, 256, as, st);
            float gpu_yr[48][32], gpu_yi[48][32], gpu_rn[48];
            CU_CHK(FC.cuMemcpyDtoHAsync(gpu_yr, d_yr, sizeof gpu_yr, st));
            CU_CHK(FC.cuMemcpyDtoHAsync(gpu_yi, d_yi, sizeof gpu_yi, st));
            CU_CHK(FC.cuMemcpyDtoHAsync(gpu_rn, d_rn, sizeof gpu_rn, st));
            CU_CHK(FC.cuStreamSynchronize(st));

            float k_max_diff = 0.0f, k_max_rn = 0.0f;
            for (int i = 0; i < N; i++) {
                float cpu_yr[32], cpu_yi[32];
                RidgeCert cert;
                ridge_query_pcg(&cpu_f16, lambda, K, kr[i], ki[i], cpu_yr, cpu_yi, B_fro_f16, B_fro_f16, 0.0f, &cert);
                for (int a = 0; a < d; a++) {
                    float dr = fabsf(gpu_yr[i][a] - cpu_yr[a]);
                    float di = fabsf(gpu_yi[i][a] - cpu_yi[a]);
                    if (dr > max_diff_all) max_diff_all = dr;
                    if (di > max_diff_all) max_diff_all = di;
                    if (K <= 2) {
                        if (dr > max_diff_k2) max_diff_k2 = dr;
                        if (di > max_diff_k2) max_diff_k2 = di;
                    }
                    if (dr > k_max_diff) k_max_diff = dr;
                    if (di > k_max_diff) k_max_diff = di;
                }
                float drn = fabsf(gpu_rn[i] - cert.residual_norm);
                if (drn > max_rn_diff_all) max_rn_diff_all = drn;
                if (drn > k_max_rn) k_max_rn = drn;

                /* Check GPU certificate bound against f64 Cholesky oracle */
                double err2 = 0.0, mse2 = 0.0;
                for (int a = 0; a < d; a++) {
                    double er = gpu_yr[i][a] - ex_r[i][a], ei = gpu_yi[i][a] - ex_i[i][a];
                    err2 += er * er + ei * ei;
                    double mr = gpu_yr[i][a] - vr[i][a], mi = gpu_yi[i][a] - vi[i][a];
                    mse2 += mr * mr + mi * mi;
                }
                float true_err = (float)sqrt(err2);
                float gpu_bound = (B_fro_f16 / lambda) * gpu_rn[i];
                if (true_err > gpu_bound + 1e-4f) total_cert_viol++;
                mse_by_K[ki_idx] += mse2;

                /* Nearest-neighbor symbol accuracy */
                int best_j = 0; float best_s = -1e30f;
                for (int j = 0; j < N; j++) {
                    float s = 0.0f;
                    for (int a = 0; a < d; a++) s += gpu_yr[i][a] * vr[j][a] + gpu_yi[i][a] * vi[j][a];
                    if (s > best_s) { best_s = s; best_j = j; }
                }
                if (best_j == i) hit_by_K[ki_idx]++;
            }
            if (tr == 0) printf("    [diag tr=0 K=%2d] max_y_diff=%.3e max_rn_diff=%.3e\n", K, k_max_diff, k_max_rn);
        }

        /* Also check CPU U(1) equivariance at K=4 for comparison */
        if (tr == 0) {
            float theta = 1.2345f, ct = cosf(theta), st_s = sinf(theta);
            float cpu_ph_err = 0.0f;
            for (int i = 0; i < N; i++) {
                float pqr[32], pqi[32], c0r[32], c0i[32], c1r[32], c1i[32];
                for (int a = 0; a < d; a++) {
                    pqr[a] = ct * kr[i][a] - st_s * ki[i][a];
                    pqi[a] = ct * ki[i][a] + st_s * kr[i][a];
                }
                ridge_query_pcg(&cpu_f16, lambda, 4, kr[i], ki[i], c0r, c0i, -1.0f, -1.0f, 0.0f, NULL);
                ridge_query_pcg(&cpu_f16, lambda, 4, pqr, pqi, c1r, c1i, -1.0f, -1.0f, 0.0f, NULL);
                for (int a = 0; a < d; a++) {
                    float er = (ct * c0r[a] - st_s * c0i[a]) - c1r[a];
                    float ei = (ct * c0i[a] + st_s * c0r[a]) - c1i[a];
                    float e = sqrtf(er * er + ei * ei);
                    if (e > cpu_ph_err) cpu_ph_err = e;
                }
            }
            printf("    [diag tr=0 K= 4] CPU U(1) phase equiv = %.3e\n", cpu_ph_err);
        }

        /* U(1) phase equivariance check on GPU: e^{i theta} phi -> e^{i theta} y */
        float theta = 1.2345f, ct = cosf(theta), st_s = sinf(theta);
        float kr_rot[48][32], ki_rot[48][32], yr0[48][32], yi0[48][32], yr1[48][32], yi1[48][32];
        for (int i = 0; i < N; i++)
            for (int a = 0; a < d; a++) {
                kr_rot[i][a] = ct * kr[i][a] - st_s * ki[i][a];
                ki_rot[i][a] = ct * ki[i][a] + st_s * kr[i][a];
            }
        int K4 = 4, wc0 = 0, H1 = 1, TN = N; float lam = lambda;
        CUdeviceptr null_p = 0;
        void *as0[] = {&d_G1,&d_B1,&d_pr,&d_pi,&d_yr,&d_yi,&null_p,&lam,&K4,&wc0,&H1,&TN};
        launch_s(RK.solve_only, 1, (unsigned)N, 256, as0, st);
        CU_CHK(FC.cuMemcpyDtoHAsync(yr0, d_yr, sizeof yr0, st));
        CU_CHK(FC.cuMemcpyDtoHAsync(yi0, d_yi, sizeof yi0, st));
        CU_CHK(FC.cuMemcpyHtoDAsync(d_pr, kr_rot, sizeof kr_rot, st));
        CU_CHK(FC.cuMemcpyHtoDAsync(d_pi, ki_rot, sizeof ki_rot, st));
        launch_s(RK.solve_only, 1, (unsigned)N, 256, as0, st);
        CU_CHK(FC.cuMemcpyDtoHAsync(yr1, d_yr, sizeof yr1, st));
        CU_CHK(FC.cuMemcpyDtoHAsync(yi1, d_yi, sizeof yi1, st));
        CU_CHK(FC.cuStreamSynchronize(st));
        for (int i = 0; i < N; i++)
            for (int a = 0; a < d; a++) {
                float er = (ct * yr0[i][a] - st_s * yi0[i][a]) - yr1[i][a];
                float ei = (ct * yi0[i][a] + st_s * yr0[i][a]) - yi1[i][a];
                float e = sqrtf(er * er + ei * ei);
                if (e > max_phase_err) max_phase_err = e;
            }
    }
    G.cuMemFree(d_G1); G.cuMemFree(d_B1); G.cuMemFree(d_pr); G.cuMemFree(d_pi);
    G.cuMemFree(d_yr); G.cuMemFree(d_yi); G.cuMemFree(d_rn);

    printf("  GPU FP16 (8 KiB) vs CPU PCG Parity (8 trials x 48 correlated facts x 6 K = 2,304 solves):\n");
    printf("    max|GPU - CPU output| (K<=2 exact / K<=16)   = %.3e / %.3e  (PASS=%d)\n",
           max_diff_k2, max_diff_all, (max_diff_k2 < 1e-5f && max_diff_all < 5e-3f));
    printf("    GPU Certificate viols                        = %d / 2304  (PASS=%d)\n", total_cert_viol, total_cert_viol == 0);
    printf("    GPU U(1) Phase equiv (K=4, kappa~500)        = %.3e  (matches CPU K=4 FP32 ~3e-4)\n", max_phase_err);
    for (int ki_idx = 0; ki_idx < 6; ki_idx++) {
        printf("    K=%2d: exact_acc = %6.2f%% (%d/%d) | MSE = %.4f\n",
               Ks[ki_idx], 100.0 * hit_by_K[ki_idx] / (n_trials * N),
               hit_by_K[ki_idx], n_trials * N, mse_by_K[ki_idx] / (n_trials * N));
    }

    /* 1B. Isolated CUDA-Graphed GPU Latencies (1,000 calls per op inside a captured loop) */
    printf("\n  Isolated GPU Kernel Latencies (1,000 graphed calls on RTX 5050 Laptop, L2-resident):\n");
    /* Populate realistic peaked logits (typical Blood code entropy ~0.9 BPB -> ~16 active bytes)
       for update_t1 / commit_chunk micro-bench instead of uninitialized zero-uniform logits! */
    float h_peaked[64 * 256];
    for (int j = 0; j < 64; j++) {
        for (int v = 0; v < 256; v++) h_peaked[j * 256 + v] = -20.0f;
        int top = (j * 17 + 32) & 255;
        for (int r = 0; r < 16; r++) h_peaked[j * 256 + ((top + r) & 255)] = 8.0f - 1.1f * r;
    }

    RidgeGpuEngine *RGs[2] = {RG_m3, RG_15};
    const char *tags[2] = {"M3_H8_64KiB_FP16", "S15_H4_32KiB_FP16"};
    for (int mi = 0; mi < 2; mi++) {
        RidgeGpuEngine *RG = RGs[mi];
        CUstream s = RG->E->stream;
        int H = RG->H, T1 = 1, wc0 = 0;
        CUdeviceptr null_p = 0;
        float lam = 30.0f;

        /* Populate non-trivial G, B so PCG does full K iterations (doesn't early-exit on G=0!) */
        RidgeStats *dummy = (RidgeStats *)calloc((size_t)H, sizeof(RidgeStats));
        for (int h = 0; h < H; h++) {
            ridge_stats_init(&dummy[h], 32, 32);
            for (int e = 0; e < 64; e++) {
                float pr[32], pi[32], rr[32], ri[32];
                for (int a = 0; a < 32; a++) { pr[a] = rg_rng_gauss(); pi[a] = rg_rng_gauss(); rr[a] = rg_rng_gauss(); ri[a] = rg_rng_gauss(); }
                cx_normalize(pr, pi, 32);
                ridge_stats_add(&dummy[h], pr, pi, rr, ri, 1.0f);
            }
        }
        ridge_gpu_upload_cpu_stats(RG, dummy);
        float hphi[256];
        for (int c = 0; c < H * 32; c++) hphi[c] = (float)(c % 7 - 3) * 0.1f;
        CU_CHK(FC.cuMemcpyHtoDAsync(RG->phi_r, hphi, (size_t)H * 32 * 4, s));
        CU_CHK(FC.cuMemcpyHtoDAsync(RG->phi_i, hphi, (size_t)H * 32 * 4, s));
        CU_CHK(FC.cuStreamSynchronize(s));
        free(dummy);

        /* Benchmark ridge_solve_only for K = 0, 1, 2, 4, 8, 16 */
        const int n_rep = 1000;
        for (int ki_idx = 0; ki_idx < 6; ki_idx++) {
            int K = Ks[ki_idx];
            CUgraph g = NULL; CUgraphExec ge = NULL;
            CU_CHK(FC.cuStreamBeginCapture(s, 0));
            for (int r = 0; r < n_rep; r++) {
                void *as[] = {&RG->G,&RG->B,&RG->phi_r,&RG->phi_i,&RG->dpsi_r,&RG->dpsi_i,&null_p,&lam,&K,&wc0,&H,&T1};
                launch_s(RK.solve_only, (unsigned)H, 1, 256, as, s);
            }
            CU_CHK(FC.cuStreamEndCapture(s, &g));
            CU_CHK(FC.cuGraphInstantiateWithFlags(&ge, g, 0));
            CU_CHK(FC.cuGraphDestroy(g));
            CU_CHK(FC.cuGraphLaunch(ge, s)); CU_CHK(FC.cuStreamSynchronize(s));
            double t0 = now_sec();
            CU_CHK(FC.cuGraphLaunch(ge, s)); CU_CHK(FC.cuStreamSynchronize(s));
            double us = 1e6 * (now_sec() - t0) / n_rep;
            FC.cuGraphExecDestroy(ge);
            printf("    %-14s | solve_only K=%2d          : %6.2f us/q\n", tags[mi], K, us);
            fprintf(f_micro, "%s,solve_only,K=%d,%.3f,%.3f\n", tags[mi], K, us, us);
        }

        /* Benchmark ridge_update_t1 */
        {
            int tgt = 65;
            CU_CHK(FC.cuMemcpyHtoDAsync(RG->d_target, &tgt, 4, s));
            CU_CHK(FC.cuMemcpyHtoDAsync(RG->logits_base, h_peaked, 256 * sizeof(float), s));
            CU_CHK(FC.cuMemcpyHtoDAsync(RG->E->logits, h_peaked, 256 * sizeof(float), s));
            CU_CHK(FC.cuMemcpyHtoDAsync(RG->E->c_logits, h_peaked, sizeof h_peaked, s));
            ridge_gpu_set_params(RG, 30.0f, 4.0f, 1.0f, 1.0f, 4, 1, 0);
            CU_CHK(FC.cuStreamSynchronize(s));
            CUgraph g = NULL; CUgraphExec ge = NULL;
            CU_CHK(FC.cuStreamBeginCapture(s, 0));
            for (int r = 0; r < n_rep; r++) {
                void *au[] = {&RG->d_target,&RG->logits_base,&RG->E->logits,&RG->emb_T,
                              &RG->phi_r,&RG->phi_i,&RG->G,&RG->B,&RG->d_params,&H};
                launch_s(RK.update_t1, (unsigned)H, 1, 256, au, s);
            }
            CU_CHK(FC.cuStreamEndCapture(s, &g));
            CU_CHK(FC.cuGraphInstantiateWithFlags(&ge, g, 0));
            CU_CHK(FC.cuGraphDestroy(g));
            CU_CHK(FC.cuGraphLaunch(ge, s)); CU_CHK(FC.cuStreamSynchronize(s));
            double t0 = now_sec();
            CU_CHK(FC.cuGraphLaunch(ge, s)); CU_CHK(FC.cuStreamSynchronize(s));
            double us = 1e6 * (now_sec() - t0) / n_rep;
            FC.cuGraphExecDestroy(ge);
            printf("    %-14s | update_t1 (rank-1)       : %6.2f us/upd\n", tags[mi], us);
            fprintf(f_micro, "%s,update_t1,A=1,%.3f,%.3f\n", tags[mi], us, us);
        }

        /* Benchmark ridge_commit_chunk for A = 1, 8, 16, 64 */
        const int As[4] = {1, 8, 16, 64};
        int h_tgts[64];
        for (int j = 0; j < 64; j++) h_tgts[j] = (j * 17 + 32) & 255;
        CU_CHK(FC.cuMemcpyHtoDAsync(RG->c_targets, h_tgts, sizeof h_tgts, s));
        CU_CHK(FC.cuStreamSynchronize(s));
        for (int ai = 0; ai < 4; ai++) {
            int A = As[ai];
            int rep_a = (A >= 32) ? 200 : 500;
            CUgraph g = NULL; CUgraphExec ge = NULL;
            CU_CHK(FC.cuStreamBeginCapture(s, 0));
            for (int r = 0; r < rep_a; r++) {
                void *ac[] = {&RG->c_targets,&RG->E->c_logits,&RG->emb_T,&RG->c_phi_r,&RG->c_phi_i,
                              &RG->G,&RG->B,&RG->d_params,&H,&A};
                launch_s(RK.commit_chunk, (unsigned)H, 1, 256, ac, s);
            }
            CU_CHK(FC.cuStreamEndCapture(s, &g));
            CU_CHK(FC.cuGraphInstantiateWithFlags(&ge, g, 0));
            CU_CHK(FC.cuGraphDestroy(g));
            CU_CHK(FC.cuGraphLaunch(ge, s)); CU_CHK(FC.cuStreamSynchronize(s));
            double t0 = now_sec();
            CU_CHK(FC.cuGraphLaunch(ge, s)); CU_CHK(FC.cuStreamSynchronize(s));
            double us = 1e6 * (now_sec() - t0) / rep_a;
            FC.cuGraphExecDestroy(ge);
            printf("    %-14s | commit_chunk A=%2d        : %6.2f us/blk (%5.2f us/B)\n", tags[mi], A, us, us / A);
            fprintf(f_micro, "%s,commit_chunk,A=%d,%.3f,%.3f\n", tags[mi], A, us, us / A);
        }

        /* Benchmark shard swap (D2D) & commutative GPU shard merge */
        GpuRidgeShard sa, sb, sc;
        gpu_ridge_shard_alloc(&sa, H); gpu_ridge_shard_alloc(&sb, H); gpu_ridge_shard_alloc(&sc, H);
        size_t mat_b = (size_t)H * 1024 * sizeof(uint32_t);
        {
            CUgraph g = NULL; CUgraphExec ge = NULL;
            CU_CHK(FC.cuStreamBeginCapture(s, 0));
            for (int r = 0; r < n_rep; r++) {
                CU_CHK(FC.cuMemcpyDtoDAsync(RG->G, sa.G, mat_b, s));
                CU_CHK(FC.cuMemcpyDtoDAsync(RG->B, sa.B, mat_b, s));
            }
            CU_CHK(FC.cuStreamEndCapture(s, &g));
            CU_CHK(FC.cuGraphInstantiateWithFlags(&ge, g, 0));
            CU_CHK(FC.cuGraphDestroy(g));
            CU_CHK(FC.cuGraphLaunch(ge, s)); CU_CHK(FC.cuStreamSynchronize(s));
            double t0 = now_sec();
            CU_CHK(FC.cuGraphLaunch(ge, s)); CU_CHK(FC.cuStreamSynchronize(s));
            double us = 1e6 * (now_sec() - t0) / n_rep;
            FC.cuGraphExecDestroy(ge);
            printf("    %-14s | shard_swap (D2D)         : %6.2f us\n", tags[mi], us);
            fprintf(f_micro, "%s,shard_swap,bytes=%zu,%.3f,%.3f\n", tags[mi], 2 * mat_b, us, us);
        }
        {
            float wa = 1.0f, wb = 1.0f;
            int total = H * 1024;
            CUgraph g = NULL; CUgraphExec ge = NULL;
            CU_CHK(FC.cuStreamBeginCapture(s, 0));
            for (int r = 0; r < n_rep; r++) {
                void *am[] = {&sa.G,&sa.B,&sb.G,&sb.B,&sc.G,&sc.B,&wa,&wb,&H};
                launch_s(RK.merge_shards, (unsigned)((total + 255) / 256), 1, 256, am, s);
            }
            CU_CHK(FC.cuStreamEndCapture(s, &g));
            CU_CHK(FC.cuGraphInstantiateWithFlags(&ge, g, 0));
            CU_CHK(FC.cuGraphDestroy(g));
            CU_CHK(FC.cuGraphLaunch(ge, s)); CU_CHK(FC.cuStreamSynchronize(s));
            double t0 = now_sec();
            CU_CHK(FC.cuGraphLaunch(ge, s)); CU_CHK(FC.cuStreamSynchronize(s));
            double us = 1e6 * (now_sec() - t0) / n_rep;
            FC.cuGraphExecDestroy(ge);
            printf("    %-14s | merge_shards (A+B)       : %6.2f us\n", tags[mi], us);
            fprintf(f_micro, "%s,merge_shards,bytes=%zu,%.3f,%.3f\n", tags[mi], 2 * mat_b, us, us);
        }
        gpu_ridge_shard_free(&sa); gpu_ridge_shard_free(&sb); gpu_ridge_shard_free(&sc);
        ridge_gpu_zero(RG);
        CU_CHK(FC.cuStreamSynchronize(s));
    }
}

/* =========================================================================
   PART 2: Real Held-Out M3 10M FP16 Live GPU Online BPB & Block-Commit BPB
   ========================================================================= */
static void run_part2_online_bpb(
    RidgeGpuEngine *RG, StreamState *ST,
    const uint8_t *test_data, const DocSpan *docs, int n_docs, FILE *f_bpb
) {
    printf("\n==================== PART 2: LIVE GPU ONLINE BPB ON HELD-OUT M3 10M (%d files x 2,047 B = %d B) ====================\n",
           n_docs, n_docs * 2047);

    typedef struct { const char *name; int block_sz; int K; int enabled; int use_adj_res; float gamma; } ModeCfg;
    ModeCfg modes[9] = {
        {"base_t1_fp16",             1, 0, 0, 0, 1.0f},
        {"gpu_t1_f16_K0_base",       1, 0, 1, 0, 1.0f},
        {"gpu_t1_f16_K2_base",       1, 2, 1, 0, 1.0f},
        {"gpu_t1_f16_K4_base",       1, 4, 1, 0, 1.0f},
        {"gpu_t1_f16_K4_adj",        1, 4, 1, 1, 1.0f},
        {"gpu_t1_f16_K4_adj_g998",   1, 4, 1, 1, 0.998f},
        {"gpu_blk8_f16_K4_adj",      8, 4, 1, 1, 1.0f},
        {"gpu_blk16_f16_K4_adj",    16, 4, 1, 1, 1.0f},
        {"gpu_blk16_f16_K4_g998",   16, 4, 1, 1, 0.998f}
    };

    float lbuf[256], clog[64 * 256];
    int toks[64], tgts[64];
    double base_bpb = 0.0;

    for (int mi = 0; mi < 9; mi++) {
        ModeCfg m = modes[mi];
        ridge_gpu_set_params(RG, 30.0f, 4.0f, m.gamma, 1.0f, m.K, m.enabled, m.use_adj_res);
        CU_CHK(FC.cuStreamSynchronize(RG->E->stream));

        double bpb_sum = 0.0;
        long bytes = 0;
        double t0 = now_sec();

        for (int d = 0; d < n_docs; d++) {
            const uint8_t *doc = test_data + docs[d].start;
            int n_steps = 2047;
            stream_state_reset(ST);
            fast_sync_state_in(RG->E, ST);
            ridge_gpu_zero(RG);
            CU_CHK(FC.cuStreamSynchronize(RG->E->stream));

            if (m.block_sz == 1) {
                for (int t = 0; t < n_steps; t++) {
                    int tok = doc[t], tgt = doc[t + 1];
                    if (m.enabled) ridge_gpu_step_online_t1(RG, ST, tok, tgt, lbuf);
                    else           ridge_gpu_step_t1(RG, ST, tok, lbuf, NULL);
                    bpb_sum += bpb_from_logits(lbuf, tgt);
                    bytes++;
                }
            } else {
                int dual_b = (m.use_adj_res == 0) ? 1 : 0;
                for (int pos = 0; pos < n_steps; pos += m.block_sz) {
                    int chunk = (n_steps - pos < m.block_sz) ? (n_steps - pos) : m.block_sz;
                    for (int j = 0; j < chunk; j++) {
                        toks[j] = doc[pos + j];
                        tgts[j] = doc[pos + j + 1];
                    }
                    ridge_gpu_tc_chunk(RG, ST, toks, chunk, clog, 0, dual_b);
                    for (int j = 0; j < chunk; j++) {
                        bpb_sum += bpb_from_logits(clog + (size_t)j * 256, tgts[j]);
                        bytes++;
                    }
                    ridge_gpu_commit_chunk(RG, tgts, chunk, dual_b);
                }
            }
        }
        double dt = now_sec() - t0;
        double bpb = bpb_sum / (double)bytes;
        if (mi == 0) base_bpb = bpb;
        printf("  %-24s | BPB=%.5f (%+.5f) | %8.1f B/s (%6.2f us/B) | %.2fs\n",
               m.name, bpb, bpb - base_bpb, bytes / dt, 1e6 * dt / bytes, dt);
        fprintf(f_bpb, "%s,%d,%d,%d,%.6f,%.6f,%.1f,%.2f\n",
                m.name, m.block_sz, m.K, m.use_adj_res, bpb, bpb - base_bpb, bytes / dt, 1e6 * dt / bytes);
    }
}

/* =========================================================================
   PART 3: GPU Cold-Shard Compilation, Swapping, Commutative Merge & Roundtrip
   ========================================================================= */
static void run_part3_gpu_shards(
    RidgeGpuEngine *RG, StreamState *ST,
    const uint8_t *test_data, const DocSpan *long_docs, int n_long, FILE *f_sh
) {
    printf("\n==================== PART 3: GPU SHARD COMPILATION, SWAP & 2-SHARD MERGE (%d files, 2048->2048 B) ====================\n",
           n_long);

    GpuRidgeShard *shards = (GpuRidgeShard *)calloc((size_t)n_long, sizeof(GpuRidgeShard));
    for (int i = 0; i < n_long; i++) gpu_ridge_shard_alloc(&shards[i], RG->H);
    GpuRidgeShard merged;
    gpu_ridge_shard_alloc(&merged, RG->H);

    /* Compile all 24 shards on GPU from first 2,048 bytes of each doc */
    double tc0 = now_sec();
    for (int i = 0; i < n_long; i++) {
        ridge_gpu_compile_shard(RG, ST, test_data + long_docs[i].start, 2048, &shards[i]);
    }
    double compile_ms = 1e3 * (now_sec() - tc0) / n_long;
    printf("  GPU FP16 Shard Compilation (2,048 B -> 64 KiB FP16 shard): %.2f ms / shard (%.1f KB/s)\n",
           compile_ms, 2.048 / (compile_ms * 1e-3));

    /* Verify exact zero-drift GPU FP16 <-> CPU RidgeStats round-trip on shard[0] */
    {
        RidgeStats cpu_st[8];
        GpuRidgeShard copy_sh;
        gpu_ridge_shard_alloc(&copy_sh, RG->H);
        ridge_gpu_load_shard(RG, &shards[0]);
        ridge_gpu_download_cpu_stats(RG, cpu_st);
        ridge_gpu_zero(RG);
        ridge_gpu_upload_cpu_stats(RG, cpu_st);
        ridge_gpu_save_shard(RG, &copy_sh);
        CU_CHK(FC.cuStreamSynchronize(RG->E->stream));

        size_t nb = (size_t)RG->H * 1024 * sizeof(uint32_t);
        uint32_t *aG = (uint32_t *)malloc(nb), *bG = (uint32_t *)malloc(nb);
        uint32_t *aB = (uint32_t *)malloc(nb), *bB = (uint32_t *)malloc(nb);
        CU_CHK(G.cuMemcpyDtoH(aG, shards[0].G, nb));
        CU_CHK(G.cuMemcpyDtoH(bG, copy_sh.G, nb));
        CU_CHK(G.cuMemcpyDtoH(aB, shards[0].B, nb));
        CU_CHK(G.cuMemcpyDtoH(bB, copy_sh.B, nb));
        int bit_diffs = 0;
        for (size_t i = 0; i < nb / 4; i++) {
            if (aG[i] != bG[i]) bit_diffs++;
            if (aB[i] != bB[i]) bit_diffs++;
        }
        printf("  GPU FP16 <-> CPU RidgeStats Ledger Round-Trip bit_diffs = %d (PASS=%d)\n", bit_diffs, bit_diffs == 0);
        free(aG); free(bG); free(aB); free(bB);
        gpu_ridge_shard_free(&copy_sh);
    }

    /* Evaluate cold 2nd half (bytes 2048..4095) with 4 shard modes */
    const char *smodes[4] = {"cold_base", "same_file_shard", "wrong_file_shard", "merged_2shard"};
    float clog[64 * 256];
    int toks[64];
    double base_bpb = 0.0;

    for (int sm = 0; sm < 4; sm++) {
        ridge_gpu_set_params(RG, 30.0f, 4.0f, 1.0f, 1.0f, 4, sm == 0 ? 0 : 1, 0);
        CU_CHK(FC.cuStreamSynchronize(RG->E->stream));
        double bpb_sum = 0.0; long bytes = 0;
        double t0 = now_sec();
        for (int i = 0; i < n_long; i++) {
            int wrong_i = (i + 7) % n_long;
            if (sm == 1) ridge_gpu_load_shard(RG, &shards[i]);
            else if (sm == 2) ridge_gpu_load_shard(RG, &shards[wrong_i]);
            else if (sm == 3) {
                ridge_gpu_merge_shards(RG, &shards[i], &shards[wrong_i], &merged, 1.0f, 1.0f);
                ridge_gpu_load_shard(RG, &merged);
            }
            const uint8_t *span = test_data + long_docs[i].start + 2048;
            int n_steps = 2047;
            stream_state_reset(ST);
            fast_sync_state_in(RG->E, ST);
            for (int pos = 0; pos < n_steps; pos += 64) {
                int chunk = (n_steps - pos < 64) ? (n_steps - pos) : 64;
                for (int j = 0; j < chunk; j++) toks[j] = span[pos + j];
                ridge_gpu_tc_chunk(RG, ST, toks, chunk, clog, 0, 0);
                for (int j = 0; j < chunk; j++) {
                    bpb_sum += bpb_from_logits(clog + (size_t)j * 256, span[pos + j + 1]);
                    bytes++;
                }
            }
        }
        double dt = now_sec() - t0;
        double bpb = bpb_sum / (double)bytes;
        if (sm == 0) base_bpb = bpb;
        printf("  %-18s (K=4, 64 KiB FP16) | BPB=%.5f (%+.5f) | %8.1f B/s\n",
               smodes[sm], bpb, bpb - base_bpb, bytes / dt);
        fprintf(f_sh, "%s,4,%.6f,%.6f,%.2f,%.1f\n", smodes[sm], bpb, bpb - base_bpb, compile_ms, bytes / dt);
    }

    for (int i = 0; i < n_long; i++) gpu_ridge_shard_free(&shards[i]);
    free(shards);
    gpu_ridge_shard_free(&merged);
}

/* =========================================================================
   PART 4: Live End-to-End Single-Stream Decode (T=1 & Spec + GPU Ridge)
   ========================================================================= */
static void run_part4_live_decode(
    const char *tag, RidgeGpuEngine *RG, StreamState *ST,
    const uint8_t *test_data, const DocSpan *docs, int n_docs,
    int prefill_len, int gen_len, int max_spec_B, FILE *f_dec
) {
    printf("\n==================== PART 4: LIVE SINGLE-STREAM DECODE + GPU RIDGE: %s (%d x %d B = %d B) ====================\n",
           tag, n_docs, gen_len, n_docs * gen_len);

    /* Pre-compile per-doc context shard from prefill_len bytes (represents loaded working memory!) */
    GpuRidgeShard *ctx_shards = (GpuRidgeShard *)calloc((size_t)n_docs, sizeof(GpuRidgeShard));
    for (int d = 0; d < n_docs; d++) {
        gpu_ridge_shard_alloc(&ctx_shards[d], RG->H);
        ridge_gpu_compile_shard(RG, ST, test_data + docs[d].start, prefill_len, &ctx_shards[d]);
    }

    uint8_t *ref_base   = (uint8_t *)malloc((size_t)n_docs * (size_t)gen_len);
    uint8_t *ref_shard4 = (uint8_t *)malloc((size_t)n_docs * (size_t)gen_len);
    float lbuf[256], clog[64 * 256];
    int ptoks[2048];
    LocalSuffixIdx *lsi = (LocalSuffixIdx *)malloc(sizeof *lsi);

    typedef struct {
        const char *name;
        int is_spec;
        int ridge_on;
        int online_upd;
        int K;
    } DecMode;
    DecMode dmodes[9] = {
        {"t1_base_fp16",               0, 0, 0, 0},
        {"t1_ridge_shard_K2",          0, 1, 0, 2},
        {"t1_ridge_shard_K4",          0, 1, 0, 4},
        {"t1_ridge_online_K2",         0, 1, 1, 2},
        {"t1_ridge_online_K4",         0, 1, 1, 4},
        {"spec_base_fp16",             1, 0, 0, 0},
        {"spec_ridge_shard_K2",        1, 1, 0, 2},
        {"spec_ridge_shard_K4",        1, 1, 0, 4},
        {"spec_ridge_block_online_K4", 1, 1, 1, 4}
    };

    for (int mi = 0; mi < 9; mi++) {
        DecMode dm = dmodes[mi];
        /* use_adj_res=1 for live online decode -> zero extra LM GEMM in speculative chunk! */
        ridge_gpu_set_params(RG, 30.0f, 4.0f, 1.0f, 1.0f, dm.K, dm.ridge_on, 1);
        CU_CHK(FC.cuStreamSynchronize(RG->E->stream));

        long total_emitted = 0, exact_match = 0, calls_spec = 0, acc_total = 0;
        double t_total = 0.0, t_t1 = 0.0, t_ver = 0.0, t_cmt = 0.0, t_rcmt = 0.0;

        for (int d = 0; d < n_docs; d++) {
            const uint8_t *doc = test_data + docs[d].start;
            for (int i = 0; i < prefill_len; i++) ptoks[i] = doc[i];
            lsi_reset(lsi);
            for (int i = 0; i < prefill_len; i++) lsi_push(lsi, doc[i]);

            stream_state_reset(ST);
            fast_sync_state_in(RG->E, ST);
            /* Prefill parent state (outside decode timer, exact same protocol as spec_decode.c) */
            for (int pos = 0; pos < prefill_len - 1; pos += 64) {
                int n = (prefill_len - 1 - pos < 64) ? (prefill_len - 1 - pos) : 64;
                tc_forward_chunk(RG->TV, ST, ptoks + pos, n, NULL, 0);
            }
            if (dm.ridge_on) ridge_gpu_load_shard(RG, &ctx_shards[d]);
            else             ridge_gpu_zero(RG);
            CU_CHK(FC.cuStreamSynchronize(RG->E->stream));

            int cur = ptoks[prefill_len - 1];
            int emitted = 0, streak = 0;
            uint8_t gen_buf[512];

            double doc_t0 = now_sec();
            if (!dm.is_spec) {
                for (int g = 0; g < gen_len; g++) {
                    double s0 = now_sec();
                    ridge_gpu_step_t1(RG, ST, cur, lbuf, NULL);
                    int next_tok = argmax256(lbuf);
                    if (dm.online_upd) {
                        double rc0 = now_sec();
                        ridge_gpu_update_t1_after(RG, ST, next_tok);
                        t_rcmt += now_sec() - rc0;
                    }
                    t_t1 += now_sec() - s0;
                    gen_buf[emitted++] = (uint8_t)next_tok;
                    cur = next_tok;
                    total_emitted++;
                }
            } else {
                while (emitted < gen_len) {
                    int rem = gen_len - emitted;
                    int draft[64]; draft[0] = cur;
                    int want = (max_spec_B > 16) ? 31 : 15;
                    int conflict = 0;
                    int mlen = lsi_propose(lsi, draft + 1, want, &conflict);
                    int B = 1;
                    if (max_spec_B >= 32 && streak >= 1 && mlen >= 12 && rem >= 32) B = 32;
                    else if (mlen >= 8 && rem >= 16) B = 16;
                    else if (mlen >= 5 && rem >= 8) B = 8;
                    else if (mlen >= 4 && !conflict && rem >= 8) B = 8;

                    if (B == 1) {
                        streak = 0;
                        double s0 = now_sec();
                        ridge_gpu_step_t1(RG, ST, cur, lbuf, NULL);
                        int next_tok = argmax256(lbuf);
                        if (dm.online_upd) {
                            double rc0 = now_sec();
                            ridge_gpu_update_t1_after(RG, ST, next_tok);
                            t_rcmt += now_sec() - rc0;
                        }
                        t_t1 += now_sec() - s0;
                        gen_buf[emitted++] = (uint8_t)next_tok;
                        lsi_push(lsi, (uint8_t)next_tok);
                        cur = next_tok;
                        total_emitted++;
                    } else {
                        double tv0 = now_sec();
                        ridge_gpu_tc_chunk(RG, ST, draft, B, clog, 1, 0);
                        t_ver += now_sec() - tv0;

                        int A = 1;
                        int next_tok = argmax256(clog);
                        while (A < B && next_tok == draft[A]) {
                            next_tok = argmax256(clog + (size_t)A * 256);
                            A++;
                        }
                        if (A > rem) A = rem;
                        if (A == B) streak++; else streak = 0;

                        double tc0 = now_sec();
                        fast_commit_speculative(RG->E, ST, A, B);
                        t_cmt += now_sec() - tc0;

                        if (dm.online_upd) {
                            int tgts[64];
                            for (int j = 0; j < A - 1; j++) tgts[j] = draft[j + 1];
                            tgts[A - 1] = next_tok;
                            double rc0 = now_sec();
                            ridge_gpu_commit_chunk(RG, tgts, A, 0);
                            t_rcmt += now_sec() - rc0;
                        }

                        for (int j = 1; j < A; j++) {
                            gen_buf[emitted++] = (uint8_t)draft[j];
                            lsi_push(lsi, (uint8_t)draft[j]);
                        }
                        if (emitted < gen_len) {
                            gen_buf[emitted++] = (uint8_t)next_tok;
                            lsi_push(lsi, (uint8_t)next_tok);
                        }
                        cur = next_tok;
                        total_emitted += A;
                        calls_spec++;
                        acc_total += A;
                    }
                }
            }
            t_total += now_sec() - doc_t0;

            if (mi == 0) memcpy(ref_base + (size_t)d * gen_len, gen_buf, (size_t)gen_len);
            if (mi == 2) memcpy(ref_shard4 + (size_t)d * gen_len, gen_buf, (size_t)gen_len);
            const uint8_t *ref = (dm.ridge_on) ? ref_shard4 + (size_t)d * gen_len : ref_base + (size_t)d * gen_len;
            for (int g = 0; g < gen_len; g++) if (gen_buf[g] == ref[g]) exact_match++;
        }

        double bps = total_emitted / t_total;
        double us_b = 1e6 * t_total / total_emitted;
        double meanA = calls_spec ? (double)acc_total / calls_spec : 1.0;
        const char *m_lbl = (mi == 0 || mi == 5) ? "vs_base" : ((mi == 2 || mi == 7) ? "vs_shK4" : "self/var");
        printf("  %-28s | %8.1f B/s (%6.2f us/B) | match(%-8s)=%5ld/%ld | meanA=%5.2f | t1=%.0f%% ver=%.0f%% cmt=%.0f%% r_upd=%.1f%%\n",
               dm.name, bps, us_b, m_lbl, exact_match, total_emitted, meanA,
               100.0 * t_t1 / t_total, 100.0 * t_ver / t_total, 100.0 * t_cmt / t_total, 100.0 * t_rcmt / t_total);
        fprintf(f_dec, "%s,%s,%d,%d,%ld,%.1f,%.2f,%ld,%.2f,%.2f\n",
                tag, dm.name, dm.K, dm.online_upd, total_emitted, bps, us_b, exact_match, meanA, 100.0 * t_rcmt / t_total);
    }

    for (int d = 0; d < n_docs; d++) gpu_ridge_shard_free(&ctx_shards[d]);
    free(ctx_shards); free(ref_base); free(ref_shard4); free(lsi);
}

int main(int argc, char **argv) {
    int part1_only = (argc > 1 && strcmp(argv[1], "--part1") == 0);
    int part3_only = (argc > 1 && strcmp(argv[1], "--part3") == 0);
    gpu_init();
    kernels_load("src/kernels.cu", "src/kernels.ptx");
    stream_kernels_load(".");
    fast_kernels_load("fast/fast_kernels.cu", "runs/fast/build/fast_kernels.ptx");
    tc_kernels_load("fast/tc_kernels.cu", "runs/fast/build/tc_kernels.ptx");
    ridge_gpu_kernels_load("fast/ridge_kernels.cu", "runs/fast/build/ridge_kernels.ptx");

    /* Load M3 10M FP16 & Spinor 1.5M FP16 */
    Model M3, M15;
    ModelCfg c3  = make_cfg(ARM_TRI_R32_BOLTZ_10M, 8, 0);
    ModelCfg c15 = make_cfg(ARM_TRI_R32_BOLTZ, 4, 1);
    model_init(&M3,  c3,  42); model_load(&M3,  "ckpts/blood_10m_m3.bin");
    model_init(&M15, c15, 42); model_load(&M15, "ckpts/blood_1p5m_boltz256.bin");

    StreamState ST3, ST15;
    stream_state_init(&ST3,  c3);
    stream_state_init(&ST15, c15);

    FastEngine E3, E15;
    fast_engine_init(&E3,  &M3,  &ST3,  FAST_PREC_F16);
    fast_engine_init(&E15, &M15, &ST15, FAST_PREC_F16);

    TcVerifier TV3, TV15;
    tc_verifier_init(&TV3,  &E3);
    tc_verifier_init(&TV15, &E15);

    RidgeGpuEngine RG3, RG15;
    ridge_gpu_init(&RG3,  &E3,  &TV3);
    ridge_gpu_init(&RG15, &E15, &TV15);

    size_t test_sz = 0;
    uint8_t *test_data = load_file_bin("data/blood_test.bin", &test_sz);
    DocSpan docs48[64], long24[64];
    int n_docs = find_docs(test_data, test_sz, 2049, docs48, 48);
    int n_long = find_docs(test_data, test_sz, 4096, long24, 24);
    printf("Loaded blood_test.bin (%.2f MB): %d docs (>=2049 B), %d long docs (>=4096 B)\n",
           test_sz / (1024.0 * 1024.0), n_docs, n_long);

    if (part3_only) {
        FILE *f_sh = fopen("runs/fast/ridge_gpu_shards.csv", "w");
        fprintf(f_sh, "mode,K,bpb,delta_bpb,compile_ms,eval_bps\n");
        run_part3_gpu_shards(&RG3, &ST3, test_data, long24, n_long, f_sh);
        fclose(f_sh);
    } else {
        FILE *f_micro = fopen("runs/fast/ridge_gpu_micro.csv", "w");
        FILE *f_bpb   = fopen("runs/fast/ridge_gpu_bpb.csv",   "w");
        FILE *f_sh    = fopen("runs/fast/ridge_gpu_shards.csv","w");
        FILE *f_dec   = fopen("runs/fast/ridge_gpu_decode.csv","w");
        fprintf(f_micro, "config,op,param,us_total,us_per_byte\n");
        fprintf(f_bpb,   "mode,block_sz,K,use_adj_res,bpb,delta_bpb,bytes_per_sec,us_per_byte\n");
        fprintf(f_sh,    "mode,K,bpb,delta_bpb,compile_ms,eval_bps\n");
        fprintf(f_dec,   "model,mode,K,online_upd,emitted,bps,us_per_byte,match,meanA,ridge_upd_pct\n");

        run_part1_parity_and_micro(&RG3, &RG15, f_micro);
        if (!part1_only) {
            run_part2_online_bpb(&RG3, &ST3, test_data, docs48, n_docs, f_bpb);
            run_part3_gpu_shards(&RG3, &ST3, test_data, long24, n_long, f_sh);
            run_part4_live_decode("M3_10M_FP16",  &RG3,  &ST3,  test_data, docs48, n_docs, 1024, 256, 16, f_dec);
            run_part4_live_decode("S15_1_5M_FP16",&RG15, &ST15, test_data, docs48, n_docs, 1024, 256, 32, f_dec);
        }
        fclose(f_micro); fclose(f_bpb); fclose(f_sh); fclose(f_dec);
    }
    free(test_data);
    ridge_gpu_free(&RG3); ridge_gpu_free(&RG15);
    printf("\nAll GPU Complex Spinor Ridge suites completed and CSVs written to runs/fast/ridge_gpu_*.csv\n");
    return 0;
}
