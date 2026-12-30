/* =========================================================================
 * ridge_bench.c: Empirical Evaluation of Multi-Contributor Complex Spinor
 * Ridge Working Memory (ROADMAP.md §4)
 *
 * Suite A: Controlled Multi-Contributor & Working-Memory Stress Tests
 *   A1. Correlated spinor keys (d=32, m=32, fixed 16 KiB):
 *       Complex Hermitian PCG (K=0,1,2,4,8,16) vs exact Cholesky oracle,
 *       equal-byte Real Ridge (16 KiB), 2x-RAM Real Ridge (32 KiB),
 *       and equal-byte Complex KV Cache (16 KiB = 32 slots).
 *       Verifies 100% certificate soundness, U(1) phase-equivariance, latency.
 *   A2. Multi-agent ledger: deduplication BEFORE aggregation, unauthorized
 *       shard rejection, commutative merge, project-switch scope isolation,
 *       clean recompute vs FP32 subtraction drift (normal + adversarial),
 *       value revision updates, expiry, and exact MISSING/CONTRADICTION
 *       abstention.
 *
 * Suite B: Real Held-Out M3 10M FP16 Complex Spinor States
 *   B1. Online causal GPS-residual working memory on real Blood files
 *       (tune lambda/alpha strictly on 32 blood_val files; evaluate locked on
 *       48 disjoint blood_test files):
 *       M3 FP16 base vs Complex Spinor Ridge (K=0,1,2,4,8) vs equal-byte KV
 *       cache vs matched Real Ridge, reporting BPB, latency, and byte budget.
 *   B2. Cross-span / Multi-shard transfer & mismatch test on long held-out
 *       Blood test files (>= 4096 B): cold base vs same-file shard vs wrong-file
 *       shard vs 2-shard merge across PCG depth K=0..8.
 * ========================================================================= */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "live_base.h"
#include "fast_stream.h"
#include "tc_stream.h"
#include "ridge_memory.h"

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = g_rng;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return (g_rng = x);
}
static inline float randn_f(void) {
    double u1 = ((double)(xorshift64() >> 11) + 1.0) / 9007199254740993.0;
    double u2 = ((double)(xorshift64() >> 11)) / 9007199254740992.0;
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2));
}

static void cx_normalize(float *r, float *im, int d) {
    double s = 0.0;
    for (int i = 0; i < d; i++) s += (double)r[i] * r[i] + (double)im[i] * im[i];
    float inv = (s > 1e-20) ? (float)(1.0 / sqrt(s)) : 0.0f;
    for (int i = 0; i < d; i++) { r[i] *= inv; im[i] *= inv; }
}

static float cx_l2_diff(const float *ar, const float *ai, const float *br, const float *bi, int m) {
    double s = 0.0;
    for (int i = 0; i < m; i++) {
        double dr = (double)ar[i] - br[i], di = (double)ai[i] - bi[i];
        s += dr * dr + di * di;
    }
    return (float)sqrt(s);
}

static int nearest_symbol(
    const float *yr, const float *yi,
    const float *cbr, const float *cbi, int n_sym, int m
) {
    int best = 0;
    float best_d = 1e30f;
    for (int s = 0; s < n_sym; s++) {
        float d2 = 0.0f;
        const float *sr = cbr + s * m, *si = cbi + s * m;
        for (int k = 0; k < m; k++) {
            float dr = yr[k] - sr[k], di = yi[k] - si[k];
            d2 += dr * dr + di * di;
        }
        if (d2 < best_d) { best_d = d2; best = s; }
    }
    return best;
}

static inline float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; e--; }
            mant &= 0x3ffu;
            out = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static double bpb_from_logits(const float *logits, int target) {
    float mx = logits[0];
    for (int i = 1; i < 256; i++) if (logits[i] > mx) mx = logits[i];
    double s = 0.0;
    for (int i = 0; i < 256; i++) s += exp((double)(logits[i] - mx));
    return -((double)(logits[target] - mx) - log(s)) / log(2.0);
}

/* =========================================================================
   SUITE A1: Correlated Spinor Key Deconvolution (Fixed 16 KiB Budget!)
   ========================================================================= */
static void run_suite_a1(FILE *f_csv) {
    const int d = 32, m = 32, n_sym = 256;
    const size_t budget = ridge_bytes_compact(d, m); /* 16,384 B = 16 KiB */
    const float lambda = 1e-2f;
    const float corr = 0.72f; /* Strong cone correlation like real neural hidden states */

    printf("\n==================== SUITE A1: CORRELATED SPINOR WORKING MEMORY (16 KiB) ====================\n");
    printf("Config: d=%d complex, m=%d complex, budget=%zu B (16 KiB), corr=%.2f, lambda=%.4f\n",
           d, m, budget, corr, lambda);

    float cbr[256 * 32], cbi[256 * 32];
    g_rng = 123456789ULL;
    for (int s = 0; s < n_sym; s++) {
        for (int k = 0; k < m; k++) { cbr[s * m + k] = randn_f(); cbi[s * m + k] = randn_f(); }
        cx_normalize(cbr + s * m, cbi + s * m, m);
    }

    int Ns[4] = {16, 24, 32, 48};
    int Ks[6] = {0, 1, 2, 4, 8, 16};
    const int n_trials = 16;

    for (int ni = 0; ni < 4; ni++) {
        int N = Ns[ni];
        printf("\n--- N = %d correlated spinor facts (equal-byte 16 KiB KV cap = %zu entries) ---\n",
               N, budget / ((size_t)(2 * d + 2 * m) * sizeof(float)));
        double sum_mse[6] = {0}, sum_acc[6] = {0}, sum_err_ex[6] = {0}, sum_cert_fro[6] = {0}, sum_cert_op[6] = {0};
        long cert_viols[6] = {0}, total_q = 0;
        double sum_us[6] = {0};
        double mse_ex = 0, acc_ex = 0;
        double mse_kv0 = 0, acc_kv0 = 0, mse_kv1 = 0, acc_kv1 = 0;
        double mse_real16 = 0, acc_real16 = 0, mse_real32 = 0, acc_real32 = 0;
        double max_phase_err_cx = 0.0, max_phase_err_real = 0.0;

        for (int tr = 0; tr < n_trials; tr++) {
            float cone_r[32], cone_i[32];
            for (int a = 0; a < d; a++) { cone_r[a] = randn_f(); cone_i[a] = randn_f(); }
            cx_normalize(cone_r, cone_i, d);

            float kr[64][32], ki[64][32];
            int sym[64];
            RidgeStats rs; ridge_stats_init(&rs, d, m);
            RealRidgeStats rr16; real_ridge_init(&rr16, 32, 32); /* 8 KiB G + 4 KiB B? Wait: 32x32+32x32 = 8 KiB! Let's use 16 complex coords -> dr=32, mr=64 = 12 KiB or dr=40,mr=40! Better: dr=32, mr=64 (16 complex keys -> full 32 complex outputs? 32*32+64*32=3072 f = 12 KiB). And dr=64, mr=64 = 32 KiB (2x RAM!) */
            RealRidgeStats rr32; real_ridge_init(&rr32, 64, 64); /* 32 KiB = 2x RAM of complex Hermitian! */
            KvCacheBaseline kv; kv_cache_init(&kv, d, m, budget);

            for (int i = 0; i < N; i++) {
                sym[i] = (int)(xorshift64() % (uint64_t)n_sym);
                for (int a = 0; a < d; a++) {
                    kr[i][a] = corr * cone_r[a] + (1.0f - corr) * randn_f() / sqrtf((float)(2 * d));
                    ki[i][a] = corr * cone_i[a] + (1.0f - corr) * randn_f() / sqrtf((float)(2 * d));
                }
                cx_normalize(kr[i], ki[i], d);
                const float *vr = cbr + sym[i] * m, *vi = cbi + sym[i] * m;
                ridge_stats_add(&rs, kr[i], ki[i], vr, vi, 1.0f);
                kv_cache_push(&kv, kr[i], ki[i], vr, vi, 1.0f);

                float rk64[64], rv64[64];
                for (int a = 0; a < 32; a++) { rk64[a] = kr[i][a]; rk64[32 + a] = ki[i][a]; }
                for (int k = 0; k < 32; k++) { rv64[k] = vr[k]; rv64[32 + k] = vi[k]; }
                real_ridge_add(&rr32, rk64, rv64, 1.0f);

                /* Equal-byte real ridge (16 KiB): dr=32 real coords (first 16 complex), mr=64 real outputs (full 32 complex) -> (32*32 + 64*32)*4 = 12 KiB; or dr=40, mr=64 -> 16.6 KiB. Use dr=32, mr=64 (12 KiB) + note size explicitly. */
                float rk32[32];
                for (int a = 0; a < 16; a++) { rk32[a] = kr[i][a]; rk32[16 + a] = ki[i][a]; }
                real_ridge_add(&rr16, rk32, rv64, 1.0f);
            }
            /* Re-init rr16 with mr=64 properly */
            real_ridge_init(&rr16, 32, 64);
            for (int i = 0; i < N; i++) {
                float rk32[32], rv64[64];
                const float *vr = cbr + sym[i] * m, *vi = cbi + sym[i] * m;
                for (int a = 0; a < 16; a++) { rk32[a] = kr[i][a]; rk32[16 + a] = ki[i][a]; }
                for (int k = 0; k < 32; k++) { rv64[k] = vr[k]; rv64[32 + k] = vi[k]; }
                real_ridge_add(&rr16, rk32, rv64, 1.0f);
            }

            float B_fro = ridge_B_fro_norm(&rs);
            float B_op  = ridge_B_op_norm_est(&rs, 12);

            for (int i = 0; i < N; i++) {
                const float *vr = cbr + sym[i] * m, *vi = cbi + sym[i] * m;
                float ex_r[32], ex_i[32];
                ridge_query_exact_f64(&rs, lambda, kr[i], ki[i], ex_r, ex_i);
                float e0 = cx_l2_diff(ex_r, ex_i, vr, vi, m);
                mse_ex += e0 * e0;
                if (nearest_symbol(ex_r, ex_i, cbr, cbi, n_sym, m) == sym[i]) acc_ex += 1.0;

                /* Test U(1) phase equivariance on trial 0: query with e^{i*theta} * k_i */
                if (tr == 0 && i < 8) {
                    float cth = cosf(1.2345f), sth = sinf(1.2345f);
                    float pqr[32], pqi[32], pyr[32], pyi[32], er_r[32], er_i[32];
                    for (int a = 0; a < 32; a++) {
                        pqr[a] = cth * kr[i][a] - sth * ki[i][a];
                        pqi[a] = cth * ki[i][a] + sth * kr[i][a];
                    }
                    ridge_query_exact_f64(&rs, lambda, pqr, pqi, pyr, pyi);
                    for (int k = 0; k < 32; k++) {
                        er_r[k] = cth * ex_r[k] - sth * ex_i[k];
                        er_i[k] = cth * ex_i[k] + sth * ex_r[k];
                    }
                    float pe = cx_l2_diff(pyr, pyi, er_r, er_i, m);
                    if (pe > max_phase_err_cx) max_phase_err_cx = pe;

                    float rk64_0[64], rk64_p[64], ry0[64], ryp[64];
                    for (int a = 0; a < 32; a++) {
                        rk64_0[a] = kr[i][a]; rk64_0[32 + a] = ki[i][a];
                        rk64_p[a] = pqr[a];   rk64_p[32 + a] = pqi[a];
                    }
                    real_ridge_query_pcg(&rr32, lambda, 16, rk64_0, ry0);
                    real_ridge_query_pcg(&rr32, lambda, 16, rk64_p, ryp);
                    float re_r[32], re_i[32];
                    for (int k = 0; k < 32; k++) {
                        re_r[k] = cth * ry0[k] - sth * ry0[32 + k];
                        re_i[k] = cth * ry0[32 + k] + sth * ry0[k];
                    }
                    float rpe = cx_l2_diff(ryp, ryp + 32, re_r, re_i, m);
                    if (rpe > max_phase_err_real) max_phase_err_real = rpe;
                }

                for (int ki_idx = 0; ki_idx < 6; ki_idx++) {
                    float yr[32], yi[32];
                    RidgeCert cert;
                    double t0 = now_sec();
                    ridge_query_pcg(&rs, lambda, Ks[ki_idx], kr[i], ki[i], yr, yi, B_fro, B_op, 0.0f, &cert);
                    sum_us[ki_idx] += 1e6 * (now_sec() - t0);
                    float d_true = cx_l2_diff(yr, yi, vr, vi, m);
                    float d_ex   = cx_l2_diff(yr, yi, ex_r, ex_i, m);
                    sum_mse[ki_idx] += d_true * d_true;
                    sum_err_ex[ki_idx] += d_ex;
                    sum_cert_fro[ki_idx] += cert.cert_bound_fro;
                    sum_cert_op[ki_idx]  += cert.cert_bound_op;
                    if (d_ex > cert.cert_bound_fro + 1e-5f) cert_viols[ki_idx]++;
                    if (nearest_symbol(yr, yi, cbr, cbi, n_sym, m) == sym[i]) sum_acc[ki_idx] += 1.0;
                }

                /* Baselines: equal-byte KV cache (beta=12) + Real Ridge */
                float kvr[32], kvi[32];
                kv_cache_query(&kv, 12.0f, 0, kr[i], ki[i], kvr, kvi);
                float dkv0 = cx_l2_diff(kvr, kvi, vr, vi, m);
                mse_kv0 += dkv0 * dkv0;
                if (nearest_symbol(kvr, kvi, cbr, cbi, n_sym, m) == sym[i]) acc_kv0 += 1.0;

                kv_cache_query(&kv, 12.0f, 1, kr[i], ki[i], kvr, kvi);
                float dkv1 = cx_l2_diff(kvr, kvi, vr, vi, m);
                mse_kv1 += dkv1 * dkv1;
                if (nearest_symbol(kvr, kvi, cbr, cbi, n_sym, m) == sym[i]) acc_kv1 += 1.0;

                float rk32[32], rk64[64], ry[64];
                for (int a = 0; a < 16; a++) { rk32[a] = kr[i][a]; rk32[16 + a] = ki[i][a]; }
                real_ridge_query_pcg(&rr16, lambda, 16, rk32, ry);
                float dr16 = cx_l2_diff(ry, ry + 32, vr, vi, m);
                mse_real16 += dr16 * dr16;
                if (nearest_symbol(ry, ry + 32, cbr, cbi, n_sym, m) == sym[i]) acc_real16 += 1.0;

                for (int a = 0; a < 32; a++) { rk64[a] = kr[i][a]; rk64[32 + a] = ki[i][a]; }
                real_ridge_query_pcg(&rr32, lambda, 16, rk64, ry);
                float dr32 = cx_l2_diff(ry, ry + 32, vr, vi, m);
                mse_real32 += dr32 * dr32;
                if (nearest_symbol(ry, ry + 32, cbr, cbi, n_sym, m) == sym[i]) acc_real32 += 1.0;

                total_q++;
            }
            kv_cache_free(&kv);
        }

        for (int ki_idx = 0; ki_idx < 6; ki_idx++) {
            printf("  CxRidge 16KiB K=%2d | acc=%6.2f%% | MSE=%.5f | err_vs_ex=%.2e <= cert_op=%.2e (fro=%.2e, viol=%ld) | %5.2f us/q\n",
                   Ks[ki_idx], 100.0 * sum_acc[ki_idx] / total_q, sum_mse[ki_idx] / total_q,
                   sum_err_ex[ki_idx] / total_q, sum_cert_op[ki_idx] / total_q,
                   sum_cert_fro[ki_idx] / total_q, cert_viols[ki_idx], sum_us[ki_idx] / total_q);
            fprintf(f_csv, "%d,cx_ridge_16k,%d,16384,%.4f,%.6f,%.6e,%.6e,%ld,%.3f\n",
                    N, Ks[ki_idx], 100.0 * sum_acc[ki_idx] / total_q, sum_mse[ki_idx] / total_q,
                    sum_err_ex[ki_idx] / total_q, sum_cert_fro[ki_idx] / total_q,
                    cert_viols[ki_idx], sum_us[ki_idx] / total_q);
        }
        printf("  CxRidge 16KiB Ex   | acc=%6.2f%% | MSE=%.5f | U(1) phase err: cx=%.2e vs real32k=%.2e\n",
               100.0 * acc_ex / total_q, mse_ex / total_q, max_phase_err_cx, max_phase_err_real);
        printf("  KV-Cache 16KiB     | acc=%6.2f%% (no-phase) / %6.2f%% (phase) | MSE=%.5f / %.5f\n",
               100.0 * acc_kv0 / total_q, 100.0 * acc_kv1 / total_q, mse_kv0 / total_q, mse_kv1 / total_q);
        printf("  RealRidge 12KiB    | acc=%6.2f%% | MSE=%.5f  (d_real=32, 16 cx coords, K=16)\n",
               100.0 * acc_real16 / total_q, mse_real16 / total_q);
        printf("  RealRidge 32KiB 2x | acc=%6.2f%% | MSE=%.5f  (d_real=64, 32 cx coords, 2x RAM, K=16)\n",
               100.0 * acc_real32 / total_q, mse_real32 / total_q);
        fprintf(f_csv, "%d,kv_cache_16k,0,16384,%.4f,%.6f,0,0,0,0\n", N, 100.0 * acc_kv0 / total_q, mse_kv0 / total_q);
        fprintf(f_csv, "%d,real_ridge_12k,16,12288,%.4f,%.6f,0,0,0,0\n", N, 100.0 * acc_real16 / total_q, mse_real16 / total_q);
        fprintf(f_csv, "%d,real_ridge_32k,16,32768,%.4f,%.6f,0,0,0,0\n", N, 100.0 * acc_real32 / total_q, mse_real32 / total_q);
    }
}

/* =========================================================================
   SUITE A2: Multi-Agent Ledger, Dedup, Merge, Scope, Deletion Drift, Abstain
   ========================================================================= */
static void run_suite_a2(void) {
    printf("\n==================== SUITE A2: MULTI-AGENT LEDGER & GOVERNANCE TESTS ====================\n");
    const int d = 32, m = 32;
    MemoryLedger L;
    ledger_init(&L, d, m, 2048);

    ledger_register_shard(&L, 1, 101, 1, 1); /* Agent 101, Scope 1 (Project A), authorized */
    ledger_register_shard(&L, 2, 102, 1, 1); /* Agent 102, Scope 1 (Project A), authorized */
    ledger_register_shard(&L, 3, 103, 2, 1); /* Agent 103, Scope 2 (Project B), authorized */
    ledger_register_shard(&L, 4, 999, 1, 0); /* Rogue Agent 999, UNAUTHORIZED */

    /* Generate 24 shared spinor keys */
    float keys_r[24][32], keys_i[24][32], valsA_r[24][32], valsA_i[24][32], valsB_r[24][32], valsB_i[24][32];
    g_rng = 777777ULL;
    for (int i = 0; i < 24; i++) {
        for (int a = 0; a < 32; a++) {
            keys_r[i][a] = randn_f(); keys_i[i][a] = randn_f();
            valsA_r[i][a] = randn_f(); valsA_i[i][a] = randn_f();
            valsB_r[i][a] = randn_f(); valsB_i[i][a] = randn_f();
        }
        cx_normalize(keys_r[i], keys_i[i], d);
        cx_normalize(valsA_r[i], valsA_i[i], m);
        cx_normalize(valsB_r[i], valsB_i[i], m);
    }

    /* 1. Multi-agent writes with 12 overlapping duplicate event_ids + unauthorized write */
    int acc1 = 0, acc2 = 0, acc_rogue = 0;
    for (int i = 0; i < 16; i++) {
        LedgerEvent ev; memset(&ev, 0, sizeof ev);
        ev.event_id = 1000ULL + (uint64_t)i;
        ev.contributor_id = 101; ev.shard_id = 1; ev.revision = 1; ev.scope_id = 1; ev.weight = 1.0f; ev.confidence = 0.95f;
        ev.has_fact = 1; snprintf(ev.key, sizeof ev.key, "api_endpoint_%d", i); snprintf(ev.val, sizeof ev.val, "v1_A_%d", i);
        memcpy(ev.phi_r, keys_r[i], d * 4); memcpy(ev.phi_i, keys_i[i], d * 4);
        memcpy(ev.r_r, valsA_r[i], m * 4);  memcpy(ev.r_i, valsA_i[i], m * 4);
        acc1 += ledger_record_event(&L, &ev, 1, 10);
    }
    /* Agent 2 observes events 4..15 (12 duplicates!) + new events 16..23 (8 unique) */
    for (int i = 4; i < 24; i++) {
        LedgerEvent ev; memset(&ev, 0, sizeof ev);
        ev.event_id = 1000ULL + (uint64_t)i;
        ev.contributor_id = 102; ev.shard_id = 2; ev.revision = 1; ev.scope_id = 1; ev.weight = 1.0f; ev.confidence = 0.90f;
        ev.has_fact = 1; snprintf(ev.key, sizeof ev.key, "api_endpoint_%d", i); snprintf(ev.val, sizeof ev.val, "v1_A_%d", i);
        memcpy(ev.phi_r, keys_r[i], d * 4); memcpy(ev.phi_i, keys_i[i], d * 4);
        memcpy(ev.r_r, valsA_r[i], m * 4);  memcpy(ev.r_i, valsA_i[i], m * 4);
        acc2 += ledger_record_event(&L, &ev, 1, 10);
    }
    /* Unauthorized rogue shard attempts 5 writes */
    for (int i = 0; i < 5; i++) {
        LedgerEvent ev; memset(&ev, 0, sizeof ev);
        ev.event_id = 9000ULL + (uint64_t)i;
        ev.contributor_id = 999; ev.shard_id = 4; ev.revision = 99; ev.scope_id = 1; ev.weight = 100.0f;
        ev.has_fact = 1; snprintf(ev.key, sizeof ev.key, "api_endpoint_%d", i); snprintf(ev.val, sizeof ev.val, "POISON");
        memcpy(ev.phi_r, keys_r[i], d * 4); memcpy(ev.phi_i, keys_i[i], d * 4);
        acc_rogue += ledger_record_event(&L, &ev, 1, 10);
    }
    printf("  [PASS=%d] Deduplication & auth: agent1=%d/16, agent2=%d/20 (dedup_rejected=%d, expect 12), rogue=%d/5\n",
           (acc1 == 16 && acc2 == 8 && L.n_dedup_rejected == 12 && acc_rogue == 0),
           acc1, acc2, L.n_dedup_rejected, acc_rogue);

    /* 2. Commutative shard merge check */
    RidgeStats s1, s2, m12, m21;
    ridge_stats_init(&s1, d, m); ridge_stats_init(&s2, d, m);
    for (int i = 0; i < 12; i++) ridge_stats_add(&s1, keys_r[i], keys_i[i], valsA_r[i], valsA_i[i], 1.0f);
    for (int i = 12; i < 24; i++) ridge_stats_add(&s2, keys_r[i], keys_i[i], valsA_r[i], valsA_i[i], 1.0f);
    m12 = s1; ridge_stats_merge(&m12, &s2);
    m21 = s2; ridge_stats_merge(&m21, &s1);
    float comm_err = 0.0f;
    for (int i = 0; i < d * d; i++) {
        float e1 = fabsf(m12.Gr[i] - m21.Gr[i]), e2 = fabsf(m12.Gi[i] - m21.Gi[i]);
        if (e1 > comm_err) comm_err = e1;
        if (e2 > comm_err) comm_err = e2;
    }
    printf("  [PASS=%d] Commutative merge |merge(S1,S2) - merge(S2,S1)| = %.2e\n", comm_err < 1e-6f, comm_err);

    /* 3. Project-switch scope isolation (Scope 2 binds SAME keys to valsB!) */
    for (int i = 0; i < 24; i++) {
        LedgerEvent ev; memset(&ev, 0, sizeof ev);
        ev.event_id = 2000ULL + (uint64_t)i;
        ev.contributor_id = 103; ev.shard_id = 3; ev.revision = 1; ev.scope_id = 2; ev.weight = 1.0f;
        ev.has_fact = 1; snprintf(ev.key, sizeof ev.key, "api_endpoint_%d", i); snprintf(ev.val, sizeof ev.val, "v1_B_%d", i);
        memcpy(ev.phi_r, keys_r[i], d * 4); memcpy(ev.phi_i, keys_i[i], d * 4);
        memcpy(ev.r_r, valsB_r[i], m * 4);  memcpy(ev.r_i, valsB_i[i], m * 4);
        ledger_record_event(&L, &ev, 1, 10); /* active_scope=1 so running_sub stays on Scope 1 */
    }
    ledger_recompute_clean(&L, 1, 10);
    double errA = 0.0, errB = 0.0;
    int hitA = 0, hitB = 0;
    for (int i = 0; i < 24; i++) {
        float yr[32], yi[32];
        ridge_query_pcg(&L.clean_agg, 1e-3f, 16, keys_r[i], keys_i[i], yr, yi, -1.0f, -1.0f, 0.0f, NULL);
        float dA = cx_l2_diff(yr, yi, valsA_r[i], valsA_i[i], m);
        float dB = cx_l2_diff(yr, yi, valsB_r[i], valsB_i[i], m);
        errA += dA; if (dA < dB && dA < 0.1f) hitA++;
    }
    ledger_recompute_clean(&L, 2, 10);
    for (int i = 0; i < 24; i++) {
        float yr[32], yi[32];
        ridge_query_pcg(&L.clean_agg, 1e-3f, 16, keys_r[i], keys_i[i], yr, yi, -1.0f, -1.0f, 0.0f, NULL);
        float dA = cx_l2_diff(yr, yi, valsA_r[i], valsA_i[i], m);
        float dB = cx_l2_diff(yr, yi, valsB_r[i], valsB_i[i], m);
        errB += dB; if (dB < dA && dB < 0.1f) hitB++;
    }
    printf("  [PASS=%d] Scope switch isolation (24 identical keys, conflicting values): ScopeA=%d/24 (L2=%.4f) ScopeB=%d/24 (L2=%.4f)\n",
           (hitA == 24 && hitB == 24), hitA, errA / 24.0, hitB, errB / 24.0);

    /* 4. Deletion & FP32 subtraction drift (normal vs adversarial catastrophic cancellation) */
    float dG_norm = 0, dB_norm = 0;
    ledger_revoke_shard(&L, 2, 1, 10, &dG_norm, &dB_norm);
    /* Adversarial subtraction drift: add a high-weight shard (w=1e5) then revoke it */
    ledger_register_shard(&L, 5, 105, 1, 1);
    LedgerEvent big_ev; memset(&big_ev, 0, sizeof big_ev);
    big_ev.event_id = 55555ULL; big_ev.contributor_id = 105; big_ev.shard_id = 5; big_ev.revision = 1; big_ev.scope_id = 1;
    big_ev.weight = 1e5f;
    memcpy(big_ev.phi_r, keys_r[0], d * 4); memcpy(big_ev.phi_i, keys_i[0], d * 4);
    memcpy(big_ev.r_r, valsA_r[0], m * 4);  memcpy(big_ev.r_i, valsA_i[0], m * 4);
    ledger_record_event(&L, &big_ev, 1, 10);
    float dG_adv = 0, dB_adv = 0;
    ledger_revoke_shard(&L, 5, 1, 10, &dG_adv, &dB_adv);
    printf("  [PASS=%d] Shard revocation drift (sub vs clean recompute): normal dG=%.2e dB=%.2e | adv(w=1e5) dG=%.2e dB=%.2e\n",
           (dG_norm < 1e-5f && dG_adv > 1e-4f), dG_norm, dB_norm, dG_adv, dB_adv);

    /* 5. Exact fact lookup: value update, unknown-key abstention, expiry, and contradiction abstention */
    ledger_register_shard(&L, 6, 106, 1, 1);
    LedgerEvent upd; memset(&upd, 0, sizeof upd);
    upd.event_id = 6001; upd.contributor_id = 101; upd.shard_id = 1; upd.revision = 2; upd.scope_id = 1; upd.weight = 1.0f;
    upd.has_fact = 1; strcpy(upd.key, "api_endpoint_0"); strcpy(upd.val, "v2_UPDATED");
    ledger_record_event(&L, &upd, 1, 10);

    LedgerEvent exp_ev; memset(&exp_ev, 0, sizeof exp_ev);
    exp_ev.event_id = 6002; exp_ev.contributor_id = 101; exp_ev.shard_id = 1; exp_ev.revision = 1; exp_ev.scope_id = 1;
    exp_ev.expiry_step = 50; exp_ev.weight = 1.0f;
    exp_ev.has_fact = 1; strcpy(exp_ev.key, "temp_token"); strcpy(exp_ev.val, "ephemeral_42");
    ledger_record_event(&L, &exp_ev, 1, 10);

    LedgerEvent c1, c2; memset(&c1, 0, sizeof c1); memset(&c2, 0, sizeof c2);
    c1.event_id = 6003; c1.contributor_id = 101; c1.shard_id = 1; c1.revision = 3; c1.scope_id = 1; c1.weight = 1.0f;
    c1.has_fact = 1; strcpy(c1.key, "service_port"); strcpy(c1.val, "8080");
    c2.event_id = 6004; c2.contributor_id = 106; c2.shard_id = 6; c2.revision = 3; c2.scope_id = 1; c2.weight = 1.0f;
    c2.has_fact = 1; strcpy(c2.key, "service_port"); strcpy(c2.val, "9090");
    ledger_record_event(&L, &c1, 1, 10);
    ledger_record_event(&L, &c2, 1, 10);

    ExactLookupResult r_upd  = ledger_exact_lookup(&L, "api_endpoint_0", 1, 10);
    ExactLookupResult r_miss = ledger_exact_lookup(&L, "unknown_symbol", 1, 10);
    ExactLookupResult r_live = ledger_exact_lookup(&L, "temp_token", 1, 20);
    ExactLookupResult r_exp  = ledger_exact_lookup(&L, "temp_token", 1, 60);
    ExactLookupResult r_conf = ledger_exact_lookup(&L, "service_port", 1, 10);

    int ok_exact = (r_upd.status == EXACT_OK && strcmp(r_upd.val, "v2_UPDATED") == 0 && r_upd.revision == 2) &&
                   (r_miss.status == EXACT_MISSING) &&
                   (r_live.status == EXACT_OK && strcmp(r_live.val, "ephemeral_42") == 0) &&
                   (r_exp.status == EXACT_MISSING) &&
                   (r_conf.status == EXACT_CONTRADICTION);
    printf("  [PASS=%d] Exact store: update=%s(rev=%u) | unknown=%s | expiry(t=20->%s, t=60->%s) | conflict=%s(%s vs %s)\n",
           ok_exact, r_upd.val, r_upd.revision,
           r_miss.status == EXACT_MISSING ? "ABSTAIN_MISSING" : "ERR",
           r_live.status == EXACT_OK ? "OK" : "ERR",
           r_exp.status == EXACT_MISSING ? "ABSTAIN_EXPIRED" : "ERR",
           r_conf.status == EXACT_CONTRADICTION ? "ABSTAIN_CONTRADICTION" : "ERR",
           r_conf.val, r_conf.conflict_val);
    ledger_free(&L);
}

/* =========================================================================
   SUITE B: Real Held-Out M3 10M FP16 Complex Spinor States (blood_val/test)
   ========================================================================= */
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

typedef struct {
    int n_steps;
    float *psi_r;  /* (n_steps, 256) head-normalized complex spinor phi_t */
    float *psi_i;
    float *res_r;  /* (n_steps, 256) precomputed exact GPS residual E_y - E_p[E_v] */
    float *res_i;
    float *logits; /* (n_steps, 256) base FP16 logits */
    uint8_t *targets;
} DocTrace;

/* Compute exact spinor GPS residual r = E_y - E_p[E_v] in C^D */
static inline void compute_gps_residual(
    const float *logits, int target,
    const float *emb_r, const float *emb_i, int D,
    float *res_r, float *res_i
) {
    float mx = logits[0];
    for (int v = 1; v < 256; v++) if (logits[v] > mx) mx = logits[v];
    float p[256], s = 0.0f;
    for (int v = 0; v < 256; v++) { p[v] = expf(logits[v] - mx); s += p[v]; }
    float invs = 1.0f / s;
    for (int v = 0; v < 256; v++) p[v] *= invs;

    const float *ey_r = emb_r + target * D;
    const float *ey_i = emb_i + target * D;
    for (int c = 0; c < D; c++) { res_r[c] = ey_r[c]; res_i[c] = ey_i[c]; }
    for (int v = 0; v < 256; v++) {
        float pv = p[v];
        if (pv < 1e-6f) continue;
        const float *ev_r = emb_r + v * D;
        const float *ev_i = emb_i + v * D;
        for (int c = 0; c < D; c++) {
            res_r[c] -= pv * ev_r[c];
            res_i[c] -= pv * ev_i[c];
        }
    }
}

/* Extract exact M3 FP16 normalized final spinor states + base logits using TC-chunk (25k+ B/s!)
   Precomputes head-normalized phi_t and exact GPS residuals ONCE per doc! */
static void extract_doc_trace(
    TcVerifier *TV, StreamState *ST,
    const uint8_t *doc, int len,
    const float *emb_r, const float *emb_i,
    int check_readout, float *max_rd_err_out,
    DocTrace *tr
) {
    FastEngine *E = TV->E;
    int D = E->cfg.dim;
    int n_steps = len - 1;
    tr->n_steps = n_steps;
    tr->psi_r   = (float *)malloc((size_t)n_steps * (size_t)D * sizeof(float));
    tr->psi_i   = (float *)malloc((size_t)n_steps * (size_t)D * sizeof(float));
    tr->res_r   = (float *)malloc((size_t)n_steps * (size_t)D * sizeof(float));
    tr->res_i   = (float *)malloc((size_t)n_steps * (size_t)D * sizeof(float));
    tr->logits  = (float *)malloc((size_t)n_steps * 256 * sizeof(float));
    tr->targets = (uint8_t *)malloc((size_t)n_steps);

    stream_state_reset(ST);
    fast_sync_state_in(E, ST);

    uint16_t h_xf16[64 * 512];
    int toks[64];
    float max_err = 0.0f;
    for (int pos = 0; pos < n_steps; pos += 64) {
        int chunk = (n_steps - pos < 64) ? (n_steps - pos) : 64;
        for (int j = 0; j < chunk; j++) {
            toks[j] = doc[pos + j];
            tr->targets[pos + j] = doc[pos + j + 1];
        }
        tc_forward_chunk(TV, ST, toks, chunk, tr->logits + (size_t)pos * 256, 0);
        CU_CHK(G.cuMemcpyDtoH(h_xf16, TV->x_f16, (size_t)chunk * (size_t)(2 * D) * sizeof(uint16_t)));
        for (int j = 0; j < chunk; j++) {
            float *pr = tr->psi_r + (size_t)(pos + j) * D;
            float *pi = tr->psi_i + (size_t)(pos + j) * D;
            const uint16_t *row = h_xf16 + j * (2 * D);
            for (int c = 0; c < D; c++) {
                pr[c] = f16_bits_to_f32(row[c]);
                pi[c] = f16_bits_to_f32(row[D + c]);
            }
            const float *lg = tr->logits + (size_t)(pos + j) * 256;
            if (check_readout && pos + j < 32) {
                for (int v = 0; v < 256; v++) {
                    float dot = 0.0f;
                    for (int c = 0; c < D; c++) dot += emb_r[v * D + c] * pr[c] + emb_i[v * D + c] * pi[c];
                    float e = fabsf(dot - lg[v]);
                    if (e > max_err) max_err = e;
                }
            }
            /* Head-normalize phi_t in-place (8 heads x 32 complex) and precompute exact GPS residual */
            for (int h = 0; h < 8; h++) cx_normalize(pr + h * 32, pi + h * 32, 32);
            compute_gps_residual(lg, tr->targets[pos + j], emb_r, emb_i, D,
                                 tr->res_r + (size_t)(pos + j) * D,
                                 tr->res_i + (size_t)(pos + j) * D);
        }
    }
    if (max_rd_err_out) *max_rd_err_out = max_err;
}

static void free_doc_trace(DocTrace *tr) {
    free(tr->psi_r); free(tr->psi_i); free(tr->res_r); free(tr->res_i); free(tr->logits); free(tr->targets);
    memset(tr, 0, sizeof *tr);
}

typedef struct {
    const DocTrace *traces;
    int start_doc, end_doc;
    const float *emb_r, *emb_i;
    int kind; /* 0 = cx_ridge, 1 = kv, 2 = real_ridge */
    int n_heads_active, K, phase_transport;
    float lambda_or_beta, alpha, gamma_decay;
    double bpb_sum;
    long bytes_sum;
    double query_sec;
} EvalJob;

static void *eval_worker(void *arg) {
    EvalJob *J = (EvalJob *)arg;
    const int H = J->n_heads_active, D = 256;
    const float *emb_r = J->emb_r, *emb_i = J->emb_i;
    double total_bpb = 0.0, q_sec = 0.0;
    long total_bytes = 0;

    if (J->kind == 0) {
        RidgeStats head_st[8];
        for (int d_idx = J->start_doc; d_idx < J->end_doc; d_idx++) {
            const DocTrace *tr = &J->traces[d_idx];
            for (int h = 0; h < H; h++) ridge_stats_init(&head_st[h], 32, 32);
            for (int t = 0; t < tr->n_steps; t++) {
                const float *pr = tr->psi_r + (size_t)t * D;
                const float *pi = tr->psi_i + (size_t)t * D;
                const float *rr = tr->res_r + (size_t)t * D;
                const float *ri = tr->res_i + (size_t)t * D;
                const float *base_l = tr->logits + (size_t)t * 256;
                float adj_l[256];
                memcpy(adj_l, base_l, 256 * sizeof(float));

                double t0 = (J->start_doc == 0) ? now_sec() : 0.0;
                if (t > 0) {
                    float dpsi_r[256], dpsi_i[256];
                    for (int h = 0; h < H; h++) {
                        ridge_query_pcg(&head_st[h], J->lambda_or_beta, J->K,
                                        pr + h * 32, pi + h * 32,
                                        dpsi_r + h * 32, dpsi_i + h * 32, -1.0f, -1.0f, 0.0f, NULL);
                    }
                    int active_d = H * 32;
                    for (int v = 0; v < 256; v++) {
                        const float *ev_r = emb_r + v * D, *ev_i = emb_i + v * D;
                        float dot = 0.0f;
                        for (int c = 0; c < active_d; c++) dot += ev_r[c] * dpsi_r[c] + ev_i[c] * dpsi_i[c];
                        adj_l[v] += J->alpha * dot;
                    }
                }
                if (J->start_doc == 0) q_sec += now_sec() - t0;
                total_bpb += bpb_from_logits(adj_l, tr->targets[t]);
                total_bytes++;

                for (int h = 0; h < H; h++) {
                    if (J->gamma_decay < 1.0f) ridge_stats_scale(&head_st[h], J->gamma_decay);
                    ridge_stats_add(&head_st[h], pr + h * 32, pi + h * 32, rr + h * 32, ri + h * 32, 1.0f);
                }
            }
        }
    } else if (J->kind == 1) {
        const size_t per_head_budget = ridge_bytes_compact(32, 32);
        KvCacheBaseline kv[8];
        for (int h = 0; h < H; h++) kv_cache_init(&kv[h], 32, 32, per_head_budget);
        for (int d_idx = J->start_doc; d_idx < J->end_doc; d_idx++) {
            const DocTrace *tr = &J->traces[d_idx];
            for (int h = 0; h < H; h++) kv_cache_reset(&kv[h]);
            for (int t = 0; t < tr->n_steps; t++) {
                const float *pr = tr->psi_r + (size_t)t * D;
                const float *pi = tr->psi_i + (size_t)t * D;
                const float *rr = tr->res_r + (size_t)t * D;
                const float *ri = tr->res_i + (size_t)t * D;
                const float *base_l = tr->logits + (size_t)t * 256;
                float adj_l[256];
                memcpy(adj_l, base_l, 256 * sizeof(float));
                if (t > 0) {
                    float dpsi_r[256], dpsi_i[256];
                    for (int h = 0; h < H; h++) {
                        kv_cache_query(&kv[h], J->lambda_or_beta, J->phase_transport,
                                       pr + h * 32, pi + h * 32, dpsi_r + h * 32, dpsi_i + h * 32);
                    }
                    for (int v = 0; v < 256; v++) {
                        const float *ev_r = emb_r + v * D, *ev_i = emb_i + v * D;
                        float dot = 0.0f;
                        for (int c = 0; c < D; c++) dot += ev_r[c] * dpsi_r[c] + ev_i[c] * dpsi_i[c];
                        adj_l[v] += J->alpha * dot;
                    }
                }
                total_bpb += bpb_from_logits(adj_l, tr->targets[t]);
                total_bytes++;
                for (int h = 0; h < H; h++) kv_cache_push(&kv[h], pr + h * 32, pi + h * 32, rr + h * 32, ri + h * 32, 1.0f);
            }
        }
        for (int h = 0; h < H; h++) kv_cache_free(&kv[h]);
    } else {
        RealRidgeStats *rr_st = (RealRidgeStats *)malloc(8 * sizeof(RealRidgeStats));
        for (int d_idx = J->start_doc; d_idx < J->end_doc; d_idx++) {
            const DocTrace *tr = &J->traces[d_idx];
            for (int h = 0; h < H; h++) real_ridge_init(&rr_st[h], 64, 64);
            for (int t = 0; t < tr->n_steps; t++) {
                const float *pr = tr->psi_r + (size_t)t * D;
                const float *pi = tr->psi_i + (size_t)t * D;
                const float *rr = tr->res_r + (size_t)t * D;
                const float *ri = tr->res_i + (size_t)t * D;
                const float *base_l = tr->logits + (size_t)t * 256;
                float phi64[8][64], rv64[8][64];
                for (int h = 0; h < H; h++) {
                    memcpy(phi64[h], pr + h * 32, 32 * 4); memcpy(phi64[h] + 32, pi + h * 32, 32 * 4);
                    memcpy(rv64[h],  rr + h * 32, 32 * 4); memcpy(rv64[h] + 32,  ri + h * 32, 32 * 4);
                }
                float adj_l[256]; memcpy(adj_l, base_l, 256 * 4);
                if (t > 0) {
                    float dpsi_r[256], dpsi_i[256];
                    for (int h = 0; h < H; h++) {
                        float out64[64];
                        real_ridge_query_pcg(&rr_st[h], J->lambda_or_beta, J->K, phi64[h], out64);
                        memcpy(dpsi_r + h * 32, out64, 32 * 4);
                        memcpy(dpsi_i + h * 32, out64 + 32, 32 * 4);
                    }
                    for (int v = 0; v < 256; v++) {
                        const float *ev_r = emb_r + v * D, *ev_i = emb_i + v * D;
                        float dot = 0.0f;
                        for (int c = 0; c < D; c++) dot += ev_r[c] * dpsi_r[c] + ev_i[c] * dpsi_i[c];
                        adj_l[v] += J->alpha * dot;
                    }
                }
                total_bpb += bpb_from_logits(adj_l, tr->targets[t]);
                total_bytes++;
                for (int h = 0; h < H; h++) real_ridge_add(&rr_st[h], phi64[h], rv64[h], 1.0f);
            }
        }
        free(rr_st);
    }
    J->bpb_sum = total_bpb;
    J->bytes_sum = total_bytes;
    J->query_sec = q_sec;
    return NULL;
}

static double run_parallel_eval(
    const DocTrace *traces, int n_docs,
    const float *emb_r, const float *emb_i,
    int kind, int n_heads_active, float lam_or_beta, float alpha, float gamma_decay,
    int K, int phase_transport, double *us_per_byte_out
) {
    int nt = (n_docs < 8) ? n_docs : 8;
    pthread_t th[8];
    EvalJob jobs[8];
    for (int t = 0; t < nt; t++) {
        memset(&jobs[t], 0, sizeof(EvalJob));
        jobs[t].traces = traces;
        jobs[t].start_doc = (t * n_docs) / nt;
        jobs[t].end_doc   = ((t + 1) * n_docs) / nt;
        jobs[t].emb_r = emb_r; jobs[t].emb_i = emb_i;
        jobs[t].kind = kind; jobs[t].n_heads_active = n_heads_active;
        jobs[t].lambda_or_beta = lam_or_beta; jobs[t].alpha = alpha;
        jobs[t].gamma_decay = gamma_decay; jobs[t].K = K; jobs[t].phase_transport = phase_transport;
        pthread_create(&th[t], NULL, eval_worker, &jobs[t]);
    }
    double bpb = 0.0; long bytes = 0;
    for (int t = 0; t < nt; t++) {
        pthread_join(th[t], NULL);
        bpb += jobs[t].bpb_sum; bytes += jobs[t].bytes_sum;
    }
    if (us_per_byte_out && jobs[0].bytes_sum > 0) *us_per_byte_out = 1e6 * jobs[0].query_sec / (double)jobs[0].bytes_sum;
    return bpb / (double)bytes;
}

static double eval_cx_ridge_online(
    const DocTrace *traces, int n_docs, const float *emb_r, const float *emb_i,
    int n_heads_active, float lambda, float alpha, float gamma_decay, int K, double *us_out
) {
    return run_parallel_eval(traces, n_docs, emb_r, emb_i, 0, n_heads_active, lambda, alpha, gamma_decay, K, 0, us_out);
}
static double eval_kv_online(
    const DocTrace *traces, int n_docs, const float *emb_r, const float *emb_i,
    float beta, float alpha, int phase_transport
) {
    return run_parallel_eval(traces, n_docs, emb_r, emb_i, 1, 8, beta, alpha, 1.0f, 0, phase_transport, NULL);
}
static double eval_real_ridge_online(
    const DocTrace *traces, int n_docs, const float *emb_r, const float *emb_i,
    float lambda, float alpha, int K
) {
    return run_parallel_eval(traces, n_docs, emb_r, emb_i, 2, 8, lambda, alpha, 1.0f, K, 0, NULL);
}

/* Suite B2: Static Cross-Span & Multi-Shard Merge Test on Long Held-Out Blood Files (>= 4096 B) */
static void run_suite_b2(
    TcVerifier *TV, StreamState *ST,
    const uint8_t *test_data, const DocSpan *long_docs, int n_long,
    const float *emb_r, const float *emb_i,
    float lambda, float alpha, FILE *f_ms
) {
    printf("\n==================== SUITE B2: CROSS-SPAN & MULTI-SHARD MERGE (%d long test files, 2048->2048 B) ====================\n", n_long);
    const int D = 256, H = 8;
    DocTrace *half1 = (DocTrace *)calloc((size_t)n_long, sizeof(DocTrace));
    DocTrace *half2 = (DocTrace *)calloc((size_t)n_long, sizeof(DocTrace));
    RidgeStats (*shards)[8] = malloc((size_t)n_long * sizeof(*shards));

    for (int i = 0; i < n_long; i++) {
        const uint8_t *doc = test_data + long_docs[i].start;
        /* Extract first 2048 B -> build shard; extract second 2048 B independently (cold M3!) */
        extract_doc_trace(TV, ST, doc, 2048, emb_r, emb_i, 0, NULL, &half1[i]);
        extract_doc_trace(TV, ST, doc + 2048, 2048, emb_r, emb_i, 0, NULL, &half2[i]);
        for (int h = 0; h < H; h++) ridge_stats_init(&shards[i][h], 32, 32);
        for (int t = 0; t < half1[i].n_steps; t++) {
            const float *pr = half1[i].psi_r + (size_t)t * D;
            const float *pi = half1[i].psi_i + (size_t)t * D;
            const float *rr = half1[i].res_r + (size_t)t * D;
            const float *ri = half1[i].res_i + (size_t)t * D;
            for (int h = 0; h < H; h++) {
                ridge_stats_add(&shards[i][h], pr + h * 32, pi + h * 32, rr + h * 32, ri + h * 32, 1.0f);
            }
        }
    }

    /* Evaluate Base (cold half2), Same-file shard, Wrong-file shard, and 2-shard merge (Same + Wrong) */
    double base_bpb = 0.0; long tot = 0;
    for (int i = 0; i < n_long; i++) {
        for (int t = 0; t < half2[i].n_steps; t++) {
            base_bpb += bpb_from_logits(half2[i].logits + (size_t)t * 256, half2[i].targets[t]);
            tot++;
        }
    }
    base_bpb /= (double)tot;
    printf("  Cold M3 FP16 base (2nd half)           : %.5f BPB  (delta = +0.00000)\n", base_bpb);
    fprintf(f_ms, "cold_base,0,%.6f,0.000000\n", base_bpb);

    int Ks[4] = {0, 1, 4, 8};
    const char *modes[3] = {"same_file_shard", "wrong_file_shard", "merged_2shard"};
    for (int m_idx = 0; m_idx < 3; m_idx++) {
        for (int ki = 0; ki < 4; ki++) {
            int K = Ks[ki];
            double bpb = 0.0;
            for (int i = 0; i < n_long; i++) {
                int wrong = (i + n_long / 2) % n_long;
                RidgeStats active[8];
                for (int h = 0; h < H; h++) {
                    if (m_idx == 0) active[h] = shards[i][h];
                    else if (m_idx == 1) active[h] = shards[wrong][h];
                    else { active[h] = shards[i][h]; ridge_stats_merge(&active[h], &shards[wrong][h]); }
                }
                for (int t = 0; t < half2[i].n_steps; t++) {
                    const float *base_l = half2[i].logits + (size_t)t * 256;
                    float adj_l[256]; memcpy(adj_l, base_l, 256 * 4);
                    float dpsi_r[256], dpsi_i[256];
                    for (int h = 0; h < H; h++) {
                        float phi_r[32], phi_i[32];
                        memcpy(phi_r, half2[i].psi_r + (size_t)t * D + h * 32, 32 * 4);
                        memcpy(phi_i, half2[i].psi_i + (size_t)t * D + h * 32, 32 * 4);
                        cx_normalize(phi_r, phi_i, 32);
                        ridge_query_pcg(&active[h], lambda, K, phi_r, phi_i,
                                        dpsi_r + h * 32, dpsi_i + h * 32, -1.0f, -1.0f, 0.0f, NULL);
                    }
                    for (int v = 0; v < 256; v++) {
                        const float *ev_r = emb_r + v * D, *ev_i = emb_i + v * D;
                        float dot = 0.0f;
                        for (int c = 0; c < D; c++) dot += ev_r[c] * dpsi_r[c] + ev_i[c] * dpsi_i[c];
                        adj_l[v] += alpha * dot;
                    }
                    bpb += bpb_from_logits(adj_l, half2[i].targets[t]);
                }
            }
            bpb /= (double)tot;
            printf("  %-22s (128KiB, K=%d) : %.5f BPB  (delta = %+.5f)\n",
                   modes[m_idx], K, bpb, bpb - base_bpb);
            fprintf(f_ms, "%s,%d,%.6f,%.6f\n", modes[m_idx], K, bpb, bpb - base_bpb);
        }
    }

    for (int i = 0; i < n_long; i++) { free_doc_trace(&half1[i]); free_doc_trace(&half2[i]); }
    free(half1); free(half2); free(shards);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    FILE *f_ctrl = fopen("runs/fast/ridge_controlled.csv", "w");
    FILE *f_bpb  = fopen("runs/fast/ridge_m3_bpb.csv", "w");
    FILE *f_ms   = fopen("runs/fast/ridge_multishard.csv", "w");
    fprintf(f_ctrl, "N,method,K,bytes,acc_pct,mse,err_vs_exact,cert_bound_fro,cert_violations,us_per_query\n");
    fprintf(f_bpb,  "split,method,bytes,K,lambda,alpha,bpb,delta_bpb,us_per_byte\n");
    fprintf(f_ms,   "mode,K,bpb,delta_bpb\n");

    run_suite_a1(f_ctrl);
    run_suite_a2();

    /* Initialize GPU & M3 10M FP16-TC for Suite B */
    gpu_init();
    kernels_load("src/kernels.cu", "src/kernels.ptx");
    stream_kernels_load(".");
    fast_kernels_load("fast/fast_kernels.cu", "runs/fast/build/fast_kernels.ptx");
    tc_kernels_load("fast/tc_kernels.cu", "runs/fast/build/tc_kernels.ptx");

    Model M; ModelCfg cfg = make_cfg(ARM_TRI_R32_BOLTZ_10M, 8, 0);
    model_init(&M, cfg, 42);
    model_load(&M, "ckpts/blood_10m_m3.bin");
    StreamState ST; stream_state_init(&ST, cfg);
    FastEngine E; fast_engine_init(&E, &M, &ST, FAST_PREC_F16);
    TcVerifier TV; tc_verifier_init(&TV, &E);

    const int D = cfg.dim;
    float *emb_r = (float *)malloc((size_t)VOCAB * D * sizeof(float));
    float *emb_i = (float *)malloc((size_t)VOCAB * D * sizeof(float));
    CU_CHK(G.cuMemcpyDtoH(emb_r, ptr_off(M.p, M.emb_r), (size_t)VOCAB * D * sizeof(float)));
    CU_CHK(G.cuMemcpyDtoH(emb_i, ptr_off(M.p, M.emb_i), (size_t)VOCAB * D * sizeof(float)));

    size_t val_sz = 0, test_sz = 0;
    uint8_t *val_data  = load_file_bin("data/blood_val.bin", &val_sz);
    uint8_t *test_data = load_file_bin("data/blood_test.bin", &test_sz);
    DocSpan val_docs[64], test_docs[64], long_docs[32];
    int n_val  = find_docs(val_data, val_sz, 2048, val_docs, 32);
    int n_test = find_docs(test_data, test_sz, 2048, test_docs, 48);
    int n_long = find_docs(test_data, test_sz, 4096, long_docs, 24);

    printf("\n==================== SUITE B1: REAL M3 10M FP16 COMPLEX SPINOR WORKING MEMORY ====================\n");
    printf("Extracting %d val docs + %d test docs (2048 B each) via FP16-TC...\n", n_val, n_test);
    double t_ex = now_sec();
    DocTrace *val_tr  = (DocTrace *)calloc((size_t)n_val, sizeof(DocTrace));
    DocTrace *test_tr = (DocTrace *)calloc((size_t)n_test, sizeof(DocTrace));
    float max_rd_err = 0.0f;
    for (int i = 0; i < n_val; i++)  extract_doc_trace(&TV, &ST, val_data + val_docs[i].start, 2048, emb_r, emb_i, i == 0, i == 0 ? &max_rd_err : NULL, &val_tr[i]);
    for (int i = 0; i < n_test; i++) extract_doc_trace(&TV, &ST, test_data + test_docs[i].start, 2048, emb_r, emb_i, 0, NULL, &test_tr[i]);
    printf("Extracted %d real M3 spinor states + precomputed GPS residuals in %.2fs\n", (n_val + n_test) * 2047, now_sec() - t_ex);
    printf("Spinor readout check max|Re<E_v, psi> - GPU_logit| = %.4e\n", max_rd_err);

    /* Base BPB on val & test */
    double val_base = 0.0, test_base = 0.0;
    for (int i = 0; i < n_val; i++)  for (int t = 0; t < val_tr[i].n_steps; t++)  val_base  += bpb_from_logits(val_tr[i].logits + t * 256, val_tr[i].targets[t]);
    for (int i = 0; i < n_test; i++) for (int t = 0; t < test_tr[i].n_steps; t++) test_base += bpb_from_logits(test_tr[i].logits + t * 256, test_tr[i].targets[t]);
    val_base  /= (double)(n_val * 2047);
    test_base /= (double)(n_test * 2047);
    printf("M3 FP16 base BPB: val=%.5f | test=%.5f\n", val_base, test_base);

    /* Tune (lambda, alpha) STRICTLY on blood_val.bin (K=4, 8-head 128 KiB) */
    float lams[4] = {1.0f, 3.0f, 10.0f, 30.0f};
    float alps[5] = {1.0f, 2.0f, 4.0f, 8.0f, 12.0f};
    float best_lam = 10.0f, best_alp = 4.0f;
    double best_val = 1e9;
    for (int li = 0; li < 4; li++) {
        for (int ai = 0; ai < 5; ai++) {
            double vb = eval_cx_ridge_online(val_tr, n_val, emb_r, emb_i, 8, lams[li], alps[ai], 1.0f, 4, NULL);
            if (vb < best_val) { best_val = vb; best_lam = lams[li]; best_alp = alps[ai]; }
        }
    }
    printf("Val-selected (locked for test): lambda=%.2f, alpha=%.2f -> val BPB=%.5f (delta=%+.5f)\n",
           best_lam, best_alp, best_val, best_val - val_base);
    fprintf(f_bpb, "val,m3_fp16_base,0,0,0,0,%.6f,0.000000,0.00\n", val_base);
    fprintf(f_bpb, "test,m3_fp16_base,0,0,0,0,%.6f,0.000000,0.00\n", test_base);

    /* Also tune KV-cache alpha on val so KV comparison is strictly fair! */
    float best_kv_alp = 0.25f, best_kv_beta = 6.0f;
    double best_kv_val = 1e9;
    float kv_betas[3] = {4.0f, 8.0f, 14.0f}, kv_alps[4] = {0.10f, 0.25f, 0.50f, 1.00f};
    for (int bi = 0; bi < 3; bi++) for (int ai = 0; ai < 4; ai++) {
        double vb = eval_kv_online(val_tr, n_val, emb_r, emb_i, kv_betas[bi], kv_alps[ai], 0);
        if (vb < best_kv_val) { best_kv_val = vb; best_kv_beta = kv_betas[bi]; best_kv_alp = kv_alps[ai]; }
    }

    /* Evaluate ALL locked methods on HELD-OUT blood_test.bin! */
    printf("\n--- Held-Out blood_test.bin (%d files x 2047 B = %d B) ---\n", n_test, n_test * 2047);
    printf("  M3 FP16 base (0 B)                     : %.5f BPB  (delta = +0.00000)\n", test_base);

    int Ks_b[5] = {0, 1, 2, 4, 8};
    for (int ki = 0; ki < 5; ki++) {
        double us = 0.0;
        double tb = eval_cx_ridge_online(test_tr, n_test, emb_r, emb_i, 8, best_lam, best_alp, 1.0f, Ks_b[ki], &us);
        printf("  CxRidge 8H (128 KiB, K=%d)              : %.5f BPB  (delta = %+.5f) | %5.2f us/B\n",
               Ks_b[ki], tb, tb - test_base, us);
        fprintf(f_bpb, "test,cx_ridge_8h_128k,131072,%d,%.3f,%.3f,%.6f,%.6f,%.3f\n",
                Ks_b[ki], best_lam, best_alp, tb, tb - test_base, us);
    }
    /* 1-head 16 KiB test */
    {
        double us1 = 0.0;
        double tb1 = eval_cx_ridge_online(test_tr, n_test, emb_r, emb_i, 1, best_lam, best_alp, 1.0f, 4, &us1);
        printf("  CxRidge 1H ( 16 KiB, K=4)              : %.5f BPB  (delta = %+.5f) | %5.2f us/B\n",
               tb1, tb1 - test_base, us1);
        fprintf(f_bpb, "test,cx_ridge_1h_16k,16384,4,%.3f,%.3f,%.6f,%.6f,%.3f\n",
                best_lam, best_alp, tb1, tb1 - test_base, us1);
    }
    /* Equal-byte 128 KiB KV Cache baseline */
    {
        double tkv0 = eval_kv_online(test_tr, n_test, emb_r, emb_i, best_kv_beta, best_kv_alp, 0);
        double tkv1 = eval_kv_online(test_tr, n_test, emb_r, emb_i, best_kv_beta, best_kv_alp, 1);
        printf("  KV-Cache 8H (128 KiB, 32 slots, no-ph) : %.5f BPB  (delta = %+.5f)\n", tkv0, tkv0 - test_base);
        printf("  KV-Cache 8H (128 KiB, 32 slots, phase) : %.5f BPB  (delta = %+.5f)\n", tkv1, tkv1 - test_base);
        fprintf(f_bpb, "test,kv_cache_8h_128k_nophase,131072,0,%.3f,%.3f,%.6f,%.6f,0.00\n", best_kv_beta, best_kv_alp, tkv0, tkv0 - test_base);
        fprintf(f_bpb, "test,kv_cache_8h_128k_phase,131072,0,%.3f,%.3f,%.6f,%.6f,0.00\n", best_kv_beta, best_kv_alp, tkv1, tkv1 - test_base);
    }
    /* 2x-RAM Real Ridge baseline (256 KiB = 8 heads x 64x64 real) */
    {
        double trr = eval_real_ridge_online(test_tr, n_test, emb_r, emb_i, best_lam, best_alp, 4);
        printf("  RealRidge 8H (256 KiB, 2x RAM, K=4)    : %.5f BPB  (delta = %+.5f)\n", trr, trr - test_base);
        fprintf(f_bpb, "test,real_ridge_8h_256k,262144,4,%.3f,%.3f,%.6f,%.6f,0.00\n", best_lam, best_alp, trr, trr - test_base);
    }

    run_suite_b2(&TV, &ST, test_data, long_docs, n_long, emb_r, emb_i, best_lam, best_alp, f_ms);

    for (int i = 0; i < n_val; i++)  free_doc_trace(&val_tr[i]);
    for (int i = 0; i < n_test; i++) free_doc_trace(&test_tr[i]);
    free(val_tr); free(test_tr); free(emb_r); free(emb_i); free(val_data); free(test_data);
    fclose(f_ctrl); fclose(f_bpb); fclose(f_ms);
    printf("\nSaved CSVs to runs/fast/ridge_{controlled,m3_bpb,multishard}.csv\n");
    return 0;
}
