/* CPU Verification of Certified Post-Decode BC5_SNORM Bounds (Step 4 Route 2 Prep):
 *   1. Reproduces Astra's exact adversarial unit-norm quad (ideal dot = 1024/889 = 1.151856,
 *      SM120 HW TMU dot = 1.171910763 > 1.10) and confirms naive 1.10 FAILS while our
 *      certified post-decode norm bound B_row + delta_tmu PASSES with 0 violations.
 *   2. Stress-tests 100,000 adversarial & random unit-norm 4x64 quads (spikes, antipodal,
 *      near-zero, dense uniform) verifying 0/100,000 violations even under worst-case
 *      per-scalar TMU interpolation perturbation |err| <= delta_tmu.
 *   3. Compares certified upper bound tightness (Naive 1.10 [UNSOUND] vs Worst-case 1.436
 *      vs Per-Quad Certified Norm B_q vs Per-64Tok Block B_64 vs BC5 Endpoint Box Bound).
 *
 * Build & KRAMPUS check:
 *   ftlc -O3 microllm/v8/test_certified_bc5.c -lm -o microllm/runs/v8/build/test_certified_bc5
 *   ftlc-plugins microllm/v8/test_certified_bc5.c /media/joseph/LinuxD/Projects/Repos/krampus/on.cpp -lm -o /tmp/kr_cert_bc5
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t rng_s = 0x9e3779b97f4a7c15ULL;
static uint64_t xorshift64(void) {
    uint64_t x = rng_s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_s = x;
    return x;
}
static double urand(void) { return (double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0); }
static double nrand(void) {
    double u1 = urand(); if (u1 < 1e-12) u1 = 1e-12;
    double u2 = urand();
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static int clamp_i(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* Exact BC4_SNORM 4x4 encoder matching v8_stream.cu v6_tmu_pack_4 (8-value mode e0 > e1). */
static void bc4_encode_4x4(const float v[16], int8_t *e0_out, int8_t *e1_out, uint8_t codes[16]) {
    float mn = v[0], mx = v[0];
    for (int i = 1; i < 16; i++) {
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
    }
    float cmx = mx > 1.0f ? 1.0f : (mx < -1.0f ? -1.0f : mx);
    float cmn = mn > 1.0f ? 1.0f : (mn < -1.0f ? -1.0f : mn);
    int e0 = clamp_i((int)lrintf(cmx * 127.0f), -127, 127);
    int e1 = clamp_i((int)lrintf(cmn * 127.0f), -127, 127);
    if (e0 == e1) { if (e0 < 127) e0++; else e1--; }
    if (e0 < e1) { int t = e0; e0 = e1; e1 = t; }
    *e0_out = (int8_t)e0;
    *e1_out = (int8_t)e1;
    float a0 = (float)e0 / 127.0f, a1 = (float)e1 / 127.0f;
    float span = a0 - a1;
    float inv7 = (span > 1e-7f) ? (7.0f / span) : 0.0f;
    static const uint8_t step2code[8] = {0, 2, 3, 4, 5, 6, 7, 1};
    for (int i = 0; i < 16; i++) {
        float x = v[i] > a0 ? a0 : (v[i] < a1 ? a1 : v[i]);
        int st = clamp_i((int)lrintf((a0 - x) * inv7), 0, 7);
        codes[i] = step2code[st];
    }
}

static double bc4_decode_ideal(int8_t e0, int8_t e1, uint8_t c) {
    double a0 = (e0 == -128) ? -1.0 : ((double)e0 / 127.0);
    double a1 = (e1 == -128) ? -1.0 : ((double)e1 / 127.0);
    if (c == 0) return a0;
    if (c == 1) return a1;
    int s = (int)c - 1; /* 1..6 */
    return ((double)(7 - s) * a0 + (double)s * a1) / 7.0;
}

/* Certified per-quad stats for 4 rows x 64 real scalars (16 BC4 blocks: 8 Re + 8 Im). */
typedef struct {
    double true_max_dot;       /* max_{row} <q, k_hat_ideal> */
    double adv_tmu_max_dot;    /* max_{row} <q, k_hat_worst_tmu> (adversarial +delta_tmu along sign(q)) */
    double cert_norm_ub;       /* ||q||_2 * B_quad (certified post-decode norm + delta_tmu) */
    double cert_box_ub;        /* signed-split endpoint box bound using ONLY BC4 (e0, e1) + delta_tmu */
    double b_quad;             /* max_{row} certified ||k_hat||_2 */
} QuadCert;

static QuadCert eval_quad(const float q[64], const float k_rows[4][64], double delta_tmu) {
    double q_norm2 = 0.0;
    for (int d = 0; d < 64; d++) q_norm2 += (double)q[d] * (double)q[d];
    double q_norm = sqrt(q_norm2);

    double dec[4][64];
    double box_ub = 0.0;
    /* 16 BC4 blocks: plane p in {0=Re, 1=Im}, ch-group g in {0..7} covering 4 channels x 4 rows */
    for (int p = 0; p < 2; p++) {
        for (int g = 0; g < 8; g++) {
            float blk[16];
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++)
                    blk[r * 4 + c] = k_rows[r][p * 32 + g * 4 + c];
            int8_t e0, e1;
            uint8_t codes[16];
            bc4_encode_4x4(blk, &e0, &e1, codes);
            double a0 = (double)e0 / 127.0 + delta_tmu;
            double a1 = (double)e1 / 127.0 - delta_tmu;
            if (a0 > 1.0) a0 = 1.0;
            if (a1 < -1.0) a1 = -1.0;
            for (int c = 0; c < 4; c++) {
                double qv = (double)q[p * 32 + g * 4 + c];
                box_ub += (qv >= 0.0) ? (qv * a0) : (qv * a1);
            }
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++)
                    dec[r][p * 32 + g * 4 + c] = bc4_decode_ideal(e0, e1, codes[r * 4 + c]);
        }
    }

    QuadCert out = {-1e30, -1e30, 0.0, box_ub, 0.0};
    for (int r = 0; r < 4; r++) {
        double dot_id = 0.0, dot_adv = 0.0, n2_ub = 0.0;
        for (int d = 0; d < 64; d++) {
            double kd = dec[r][d];
            double qd = (double)q[d];
            dot_id += qd * kd;
            /* Worst-case hardware TMU perturbation <= delta_tmu aligned with sign(qd) */
            double kd_adv = kd + ((qd >= 0.0) ? delta_tmu : -delta_tmu);
            if (kd_adv > 1.0) kd_adv = 1.0;
            if (kd_adv < -1.0) kd_adv = -1.0;
            dot_adv += qd * kd_adv;
            double abs_ub = fabs(kd) + delta_tmu;
            if (abs_ub > 1.0) abs_ub = 1.0;
            n2_ub += abs_ub * abs_ub;
        }
        double n_ub = sqrt(n2_ub);
        if (dot_id > out.true_max_dot) out.true_max_dot = dot_id;
        if (dot_adv > out.adv_tmu_max_dot) out.adv_tmu_max_dot = dot_adv;
        if (n_ub > out.b_quad) out.b_quad = n_ub;
    }
    out.cert_norm_ub = q_norm * out.b_quad;
    return out;
}

static void normalize64(float x[64]) {
    double s = 0.0;
    for (int d = 0; d < 64; d++) s += (double)x[d] * (double)x[d];
    double inv = (s > 1e-30) ? (1.0 / sqrt(s)) : 0.0;
    for (int d = 0; d < 64; d++) x[d] = (float)((double)x[d] * inv);
}

int main(void) {
    /* Conservative hardware TMU interpolation slack (SM120 observed 0.002507; 1/254 = 0.003937).
       On GPU we will exhaustively measure exact delta_tmu* over all 524,288 BC4 states! */
    const double delta_tmu = 1.0 / 254.0;

    /* 1. Astra's exact adversarial unit-norm counterexample */
    float q_adv[64], k_adv[4][64];
    for (int d = 0; d < 64; d++) q_adv[d] = 0.125f;
    for (int r = 0; r < 4; r++) {
        for (int p = 0; p < 2; p++) {
            for (int i = 0; i < 32; i++) {
                float a = (r == 1) ? -0.125f : ((r == 2) ? (((i % 4) == 0) ? 0.25f : 0.0f) : 0.125f);
                k_adv[r][p * 32 + i] = a;
            }
        }
    }
    QuadCert ac = eval_quad(q_adv, k_adv, delta_tmu);
    printf("[1] ASTRA ADVERSARIAL QUAD (delta_tmu=%.6f):\n", delta_tmu);
    printf("    ideal_dot=%.9f | worst_tmu_dot=%.9f (SM120 actual=1.171910763)\n",
           ac.true_max_dot, ac.adv_tmu_max_dot);
    printf("    naive_1.10=%s | cert_norm_ub=%.9f (%s) | cert_box_ub=%.9f (%s)\n\n",
           (1.10 >= ac.adv_tmu_max_dot) ? "OK" : "FAIL(UNSOUND)",
           ac.cert_norm_ub, (ac.cert_norm_ub >= ac.adv_tmu_max_dot) ? "SOUND" : "FAIL",
           ac.cert_box_ub,  (ac.cert_box_ub  >= ac.adv_tmu_max_dot) ? "SOUND" : "FAIL");

    /* 2. Stress test 100,000 adversarial & random unit-norm quads */
    int n_trials = 100000;
    int viol_110 = 0, viol_norm = 0, viol_box = 0;
    double sum_b = 0.0, max_b = 0.0, sum_box = 0.0, sum_true = 0.0;
    for (int t = 0; t < n_trials; t++) {
        float q[64], kr[4][64];
        int mode = t % 4;
        for (int d = 0; d < 64; d++) q[d] = (float)nrand();
        normalize64(q);
        for (int r = 0; r < 4; r++) {
            if (mode == 0) {
                /* Gaussian isotropic unit vectors */
                for (int d = 0; d < 64; d++) kr[r][d] = (float)nrand();
            } else if (mode == 1) {
                /* Temporally smooth (realistic Spinor KV: row r = row 0 + small drift) */
                if (r == 0) { for (int d = 0; d < 64; d++) kr[r][d] = (float)nrand(); }
                else { for (int d = 0; d < 64; d++) kr[r][d] = kr[r - 1][d] + 0.15f * (float)nrand(); }
            } else if (mode == 2) {
                /* Adversarial spike + uniform aligned with q */
                for (int d = 0; d < 64; d++) {
                    if (r == 0) kr[r][d] = q[d];
                    else if (r == 1) kr[r][d] = -q[d];
                    else if (r == 2) kr[r][d] = ((d % 4) == 0) ? (2.0f * q[d]) : 0.0f;
                    else kr[r][d] = q[d];
                }
            } else {
                /* Sparse k-hot spikes (high crest factor) */
                for (int d = 0; d < 64; d++) kr[r][d] = (urand() < 0.12) ? (float)nrand() : 0.0f;
                kr[r][t % 64] += 1.0f;
            }
            normalize64(kr[r]);
        }
        QuadCert c = eval_quad(q, kr, delta_tmu);
        if (1.10 < c.adv_tmu_max_dot) viol_110++;
        if (c.cert_norm_ub + 1e-12 < c.adv_tmu_max_dot) viol_norm++;
        if (c.cert_box_ub  + 1e-12 < c.adv_tmu_max_dot) viol_box++;
        sum_b += c.b_quad;
        if (c.b_quad > max_b) max_b = c.b_quad;
        sum_box += c.cert_box_ub;
        sum_true += c.true_max_dot;
    }
    printf("[2] 100,000 STRESS QUADS (25K Gauss + 25K Smooth + 25K Adv + 25K Sparse):\n");
    printf("    Violations: naive_1.10=%d | cert_norm_ub=%d | cert_box_ub=%d\n",
           viol_110, viol_norm, viol_box);
    printf("    Mean values: true_max_dot=%.4f | cert_norm_ub=%.4f (max B=%.4f) | cert_box_ub=%.4f\n",
           sum_true / n_trials, sum_b / n_trials, max_b, sum_box / n_trials);

    /* 3. Specifically inspect smooth realistic KV (mode 1) for box vs norm tightness! */
    double s_true = 0, s_norm = 0, s_box = 0;
    int n_sm = 20000;
    for (int t = 0; t < n_sm; t++) {
        float q[64], kr[4][64];
        for (int d = 0; d < 64; d++) { q[d] = (float)nrand(); kr[0][d] = (float)nrand(); }
        normalize64(q); normalize64(kr[0]);
        for (int r = 1; r < 4; r++) {
            for (int d = 0; d < 64; d++) kr[r][d] = kr[r - 1][d] + 0.15f * (float)nrand();
            normalize64(kr[r]);
        }
        QuadCert c = eval_quad(q, kr, delta_tmu);
        s_true += c.true_max_dot; s_norm += c.cert_norm_ub; s_box += c.cert_box_ub;
    }
    printf("[3] 20,000 SMOOTH REALISTIC KV QUADS (random q):\n");
    printf("    mean true_max_dot=%.4f | mean cert_norm_ub=%.4f | mean cert_box_ub=%.4f\n",
           s_true / n_sm, s_norm / n_sm, s_box / n_sm);
    return (viol_norm == 0 && viol_box == 0) ? 0 : 1;
}
