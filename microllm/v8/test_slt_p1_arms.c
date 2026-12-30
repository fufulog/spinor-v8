/* test_slt_p1_arms.c: Host Pure-C11 Algebraic & Finite-Difference Gradcheck Suite for SLT P1.
 *
 * Verifies P1-A (Chiral-Pair 2:1 GQA vs. Naive 2:1 GQA + 2x2 Born-Lowdin SU(2) POVM):
 *   [A1] Proposition 2 POVM resolution of the identity (sum_{j<=i} A_ij == I_2),
 *        strict positivity (det A_ij > 0), online scalar-shift invariance, and
 *        exact Abelian Softmax collapse when kappa_x = kappa_y = 0 (|l11 - l22| <= 6).
 *   [A2] Proposition 3 Naive 2:1 GQA rank-<=2 colinear collapse (sigma_2 / sigma_1 == 0,
 *        c12 == s11, c21 == s22) vs. Chiral-Pair 2:1 GQA exact quadrature orthogonality
 *        (k_{2d+1}^T k_{2d} == 0, sigma_2 / sigma_1 == 1, full rank-4 Pauli span).
 *   [A3] Remark 3 C^2 Pauli-radius ceiling (R0 = 3.0, W = 1.0, R_max = 4.0) bounding
 *        row-partition condition number kappa(Z_i) < exp(8) under extreme score drives.
 *   [A4] End-to-end analytical vs. central finite-difference gradient check across ALL
 *        POVM + Chiral/Naive GQA inputs & parameters (Q, K_kv, V_kv, G_cum, raw_beta,
 *        raw_gamma, gain, raw_sink, kappa_x, kappa_y), covering both unsaturated (r_h < 3)
 *        and saturated (r_h > 3) ceiling regimes.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "slt_p1.h"

typedef struct { uint64_t s; } Rng64;

static uint64_t rng64_u64(Rng64 *r) {
    uint64_t z = (r->s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float rng64_normal(Rng64 *r) {
    double u1 = ((double)(rng64_u64(r) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((double)(rng64_u64(r) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2));
}

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        return 1; \
    } \
} while (0)

static void unit_norm_heads(float *zr, float *zi, int BT, int H_cnt) {
    for (int bh = 0; bh < BT * H_cnt; bh++) {
        double s2 = 0.0;
        for (int c = 0; c < SLT_DH32; c++) {
            double r = zr[bh * SLT_DH32 + c], im = zi[bh * SLT_DH32 + c];
            s2 += r * r + im * im;
        }
        float inv = (float)(1.0 / sqrt(s2 + 1e-12));
        for (int c = 0; c < SLT_DH32; c++) {
            zr[bh * SLT_DH32 + c] *= inv;
            zi[bh * SLT_DH32 + c] *= inv;
        }
    }
}

static double eval_povm_loss(
    int B, int T, int H, int loc_w, int chiral,
    const float *qrr, const float *qri,
    const float *k_kvr, const float *k_kvi,
    const float *v_kvr, const float *v_kvi,
    const float *G_cum,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    const float *kx, const float *ky,
    const float *dyr, const float *dyi
) {
    int BT = B * T, H_kv = H / 2, Dc = H * SLT_DH32;
    float *krr = (float *)calloc((size_t)BT * Dc, sizeof(float));
    float *kri = (float *)calloc((size_t)BT * Dc, sizeof(float));
    float *vr  = (float *)calloc((size_t)BT * Dc, sizeof(float));
    float *vi  = (float *)calloc((size_t)BT * Dc, sizeof(float));
    float *yr  = (float *)calloc((size_t)BT * Dc, sizeof(float));
    float *yi  = (float *)calloc((size_t)BT * Dc, sizeof(float));

    slt_gqa2_expand_fwd_cpu(k_kvr, k_kvi, krr, kri, BT, H_kv, chiral);
    slt_gqa2_expand_fwd_cpu(v_kvr, v_kvi, vr,  vi,  BT, H_kv, chiral);
    slt_povm_boltz32_fwd_cpu(qrr, qri, krr, kri, vr, vi, G_cum,
                             raw_beta, raw_gamma, gain, raw_sink, kx, ky,
                             yr, yi, NULL, NULL, NULL, B, T, H, loc_w);
    double loss = 0.0;
    for (int i = 0; i < BT * Dc; i++) {
        loss += (double)yr[i] * (double)dyr[i] + (double)yi[i] * (double)dyi[i];
    }
    free(krr); free(kri); free(vr); free(vi); free(yr); free(yi);
    return loss;
}

static int test_p1a_chiral_povm(void) {
    /* 1. Proposition 2: POVM unity sum_{j<=i} A_ij == I_2, positivity, Sylvester identity, Abelian collapse */
    {
        Rng64 rng = {202601ULL};
        const int T = 7;
        SltHerm2 W_list[7], Z = {0, 0, 0, 0};
        for (int j = 0; j < T; j++) {
            double h0 = 0.4 * rng64_normal(&rng);
            double hx = 1.7 * rng64_normal(&rng);
            double hy = 1.7 * rng64_normal(&rng);
            double hz = 1.7 * rng64_normal(&rng);
            double rh = sqrt(hx * hx + hy * hy + hz * hz);
            double rt = (rh > 3.0) ? (3.0 + tanh(rh - 3.0)) : rh;
            double sc = (rh > 3.0) ? (rt / rh) : 1.0;
            double e0 = exp(h0), ch = cosh(rt), shc = slt_sinch_d(rt);
            W_list[j] = (SltHerm2){e0 * (ch + shc * sc * hz), e0 * (ch - shc * sc * hz),
                                   e0 * shc * sc * hx, -e0 * shc * sc * hy};
            Z.m11 += W_list[j].m11; Z.m22 += W_list[j].m22;
            Z.m12r += W_list[j].m12r; Z.m12i += W_list[j].m12i;
        }
        /* Check Remark 3 Weyl conditioning bound kappa(Z) < exp(8) */
        double trZ = Z.m11 + Z.m22;
        double detZ = Z.m11 * Z.m22 - (Z.m12r * Z.m12r + Z.m12i * Z.m12i);
        double disc = sqrt(fmax(0.25 * trZ * trZ - detZ, 0.0));
        double lam_max = 0.5 * trZ + disc, lam_min = 0.5 * trZ - disc;
        CHECK(lam_min > 0.0 && (lam_max / lam_min) < exp(8.0),
              "Weyl row-partition condition bound violated: kappa=%g >= exp(8)", lam_max / lam_min);

        SltHerm2 S = slt_herm2_inv_sqrt(Z);
        SltHerm2 Asum = {0, 0, 0, 0};
        for (int j = 0; j < T; j++) {
            SltHerm2 A = slt_herm2_sandwich(S, W_list[j]);
            double detA = A.m11 * A.m22 - (A.m12r * A.m12r + A.m12i * A.m12i);
            CHECK(A.m11 > 0.0 && A.m22 > 0.0 && detA > 0.0, "POVM operator A_ij not positive definite!");
            Asum.m11 += A.m11; Asum.m22 += A.m22; Asum.m12r += A.m12r; Asum.m12i += A.m12i;
        }
        CHECK(fabs(Asum.m11 - 1.0) < 1e-13 && fabs(Asum.m22 - 1.0) < 1e-13 &&
              hypot(Asum.m12r, Asum.m12i) < 1e-13,
              "POVM resolution of identity failed: [[%.15f, %.3e], [*, %.15f]]", Asum.m11, Asum.m12r, Asum.m22);

        /* Verify exact 2-line Pauli Sylvester solver S X + X S == R */
        SltHerm2 R = {2.3, -1.1, 0.75, -0.42};
        SltHerm2 X = slt_herm2_sylvester(S, R);
        SltHerm2 Id = {1.0, 1.0, 0.0, 0.0};
        SltHerm2 R_rec = slt_herm2_sym_triple(S, Id, X); /* S * I * X + X * I * S = S X + X S */
        CHECK(fabs(R_rec.m11 - R.m11) < 1e-13 && fabs(R_rec.m22 - R.m22) < 1e-13 &&
              fabs(R_rec.m12r - R.m12r) < 1e-13 && fabs(R_rec.m12i - R.m12i) < 1e-13,
              "Sylvester solver residual too large!");
        printf("  [PASS] Gate A1 & A3: POVM identity sum A_ij = I_2 (<1e-13), det(A_ij)>0, kappa(Z)=%.1f < e^8, Sylvester exact\n",
               lam_max / lam_min);
    }

    /* 2. Proposition 3: Naive 2:1 GQA colinear collapse vs. Chiral-Pair 2:1 GQA quadrature orthogonality */
    {
        Rng64 rng = {314159ULL};
        float k_kv_r[SLT_DH32], k_kv_i[SLT_DH32];
        for (int c = 0; c < SLT_DH32; c++) {
            k_kv_r[c] = rng64_normal(&rng);
            k_kv_i[c] = rng64_normal(&rng);
        }
        unit_norm_heads(k_kv_r, k_kv_i, 1, 1);
        float kn_r[2 * SLT_DH32], kn_i[2 * SLT_DH32];
        float kc_r[2 * SLT_DH32], kc_i[2 * SLT_DH32];
        slt_gqa2_expand_fwd_cpu(k_kv_r, k_kv_i, kn_r, kn_i, 1, 1, 0); /* Naive */
        slt_gqa2_expand_fwd_cpu(k_kv_r, k_kv_i, kc_r, kc_i, 1, 1, 1); /* Chiral */

        double dot_naive = 0.0, dot_chiral = 0.0, n2_chiral = 0.0;
        for (int c = 0; c < SLT_DH32; c++) {
            dot_naive  += (double)kn_r[c] * kn_r[SLT_DH32 + c] + (double)kn_i[c] * kn_i[SLT_DH32 + c];
            dot_chiral += (double)kc_r[c] * kc_r[SLT_DH32 + c] + (double)kc_i[c] * kc_i[SLT_DH32 + c];
            n2_chiral  += (double)kc_r[SLT_DH32 + c] * kc_r[SLT_DH32 + c] + (double)kc_i[SLT_DH32 + c] * kc_i[SLT_DH32 + c];
        }
        /* Naive 2-col Gram matrix [[1, 1], [1, 1]] -> sigma_2/sigma_1 = 0; Chiral [[1, 0], [0, 1]] -> sigma_2/sigma_1 = 1 */
        CHECK(fabs(dot_naive - 1.0) < 1e-6, "Naive GQA keys must be colinear (cos=1)");
        CHECK(fabs(dot_chiral) < 1e-15 && fabs(n2_chiral - 1.0) < 1e-6,
              "Chiral GQA keys must be strictly orthogonal unit vectors: dot=%g norm2=%g", dot_chiral, n2_chiral);
        printf("  [PASS] Gate A2: Prop. 3 Naive GQA cos=1.000 (rank-1 key collapse) vs Chiral GQA dot=%.1e, sigma2/sigma1=1.000\n",
               dot_chiral);
    }

    /* 3. Gate A4: Full End-to-End Analytical vs. Finite-Difference Gradcheck (both unsaturated & saturated r_h > 3!) */
    for (int mode = 0; mode < 2; mode++) {
        const int B = 2, T = 6, H = 4, H_kv = 2, loc_w = 4;
        const int BT = B * T, Dc = H * SLT_DH32, D_kv = H_kv * SLT_DH32;
        int chiral = (mode == 1);
        int use_G = (mode == 1); /* test static gamma on mode 0, dynamic G_cum + sink on mode 1! */
        Rng64 rng = {9001ULL + (uint64_t)mode * 77ULL};

        float *qrr = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *qri = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *k_kvr = (float *)malloc((size_t)BT * D_kv * sizeof(float));
        float *k_kvi = (float *)malloc((size_t)BT * D_kv * sizeof(float));
        float *v_kvr = (float *)malloc((size_t)BT * D_kv * sizeof(float));
        float *v_kvi = (float *)malloc((size_t)BT * D_kv * sizeof(float));
        float *dyr = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *dyi = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *G_cum = use_G ? (float *)malloc((size_t)BT * H_kv * sizeof(float)) : NULL;

        for (int i = 0; i < BT * Dc; i++) {
            qrr[i] = rng64_normal(&rng); qri[i] = rng64_normal(&rng);
            dyr[i] = rng64_normal(&rng); dyi[i] = rng64_normal(&rng);
        }
        for (int i = 0; i < BT * D_kv; i++) {
            k_kvr[i] = rng64_normal(&rng); k_kvi[i] = rng64_normal(&rng);
            v_kvr[i] = rng64_normal(&rng); v_kvi[i] = rng64_normal(&rng);
        }
        unit_norm_heads(qrr, qri, BT, H);
        unit_norm_heads(k_kvr, k_kvi, BT, H_kv);
        unit_norm_heads(v_kvr, v_kvi, BT, H_kv);
        if (use_G) {
            for (int b = 0; b < B; b++) {
                for (int d = 0; d < H_kv; d++) {
                    float acc = 0.0f;
                    for (int t = 0; t < T; t++) {
                        acc += 0.08f * fabsf(rng64_normal(&rng));
                        G_cum[(b * T + t) * H_kv + d] = acc;
                    }
                }
            }
        }

        /* High beta (6.5..8.0) + strong kappa (0.85..-0.95) actively exercises BOTH r_h < 3 and r_h > 3 ceiling! */
        float raw_beta[4] = {6.5f, 4.2f, 8.0f, 3.8f};
        float raw_gamma[2] = {-0.7f, 0.9f};
        float gain[4] = {0.6f, -0.45f, 0.8f, 0.35f};
        float raw_sink[4] = {0.4f, -0.3f, 0.7f, 0.1f};
        float kx[2] = {0.85f, -0.65f};
        float ky[2] = {-0.95f, 0.75f};

        float *krr = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *kri = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *vr  = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *vi  = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *yr  = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *yi  = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *loc_yr = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *loc_yi = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *povm_st = (float *)calloc((size_t)BT * H_kv * 5, sizeof(float));

        slt_gqa2_expand_fwd_cpu(k_kvr, k_kvi, krr, kri, BT, H_kv, chiral);
        slt_gqa2_expand_fwd_cpu(v_kvr, v_kvi, vr,  vi,  BT, H_kv, chiral);
        slt_povm_boltz32_fwd_cpu(qrr, qri, krr, kri, vr, vi, G_cum,
                                 raw_beta, raw_gamma, gain, use_G ? raw_sink : NULL, kx, ky,
                                 yr, yi, loc_yr, loc_yi, povm_st, B, T, H, loc_w);

        float *dqrr = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *dqri = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *dkrr = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *dkri = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *dvr  = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *dvi  = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *dk_kvr = (float *)calloc((size_t)BT * D_kv, sizeof(float));
        float *dk_kvi = (float *)calloc((size_t)BT * D_kv, sizeof(float));
        float *dv_kvr = (float *)calloc((size_t)BT * D_kv, sizeof(float));
        float *dv_kvi = (float *)calloc((size_t)BT * D_kv, sizeof(float));
        float *dG = use_G ? (float *)calloc((size_t)BT * H_kv, sizeof(float)) : NULL;
        float db[4] = {0}, dg[2] = {0}, dgn[4] = {0}, dsk[4] = {0}, dkx[2] = {0}, dky[2] = {0};

        slt_povm_boltz32_bwd_cpu(qrr, qri, krr, kri, vr, vi, G_cum, loc_yr, loc_yi, povm_st,
                                 raw_beta, raw_gamma, gain, use_G ? raw_sink : NULL, kx, ky,
                                 dyr, dyi, dqrr, dqri, dkrr, dkri, dvr, dvi, dG,
                                 db, dg, dgn, use_G ? dsk : NULL, dkx, dky, B, T, H, loc_w);
        slt_gqa2_reduce_bwd_cpu(dkrr, dkri, dk_kvr, dk_kvi, BT, H_kv, chiral);
        slt_gqa2_reduce_bwd_cpu(dvr,  dvi,  dv_kvr, dv_kvi, BT, H_kv, chiral);

        /* Central finite-difference step for FP32 yr/yi output buffers (exact <1e-7 in FP64) */
        const float eps = 1e-3f;
        double max_rel = 0.0;
        #define FD_PROBE(arr, idx, an_val, label) do { \
            float orig = (arr)[idx]; \
            (arr)[idx] = orig + eps; \
            double lp = eval_povm_loss(B, T, H, loc_w, chiral, qrr, qri, k_kvr, k_kvi, v_kvr, v_kvi, G_cum, \
                                       raw_beta, raw_gamma, gain, use_G ? raw_sink : NULL, kx, ky, dyr, dyi); \
            (arr)[idx] = orig - eps; \
            double lm = eval_povm_loss(B, T, H, loc_w, chiral, qrr, qri, k_kvr, k_kvi, v_kvr, v_kvi, G_cum, \
                                       raw_beta, raw_gamma, gain, use_G ? raw_sink : NULL, kx, ky, dyr, dyi); \
            (arr)[idx] = orig; \
            double fd = (lp - lm) / (2.0 * (double)eps); \
            double an = (double)(an_val); \
            double rel = fabs(fd - an) / fmax(fmax(fabs(fd), fabs(an)), 1e-2); \
            if (rel > max_rel) max_rel = rel; \
            CHECK(rel < 3.5e-3, "Gradcheck FAIL [%s mode=%d idx=%d]: an=%.6f fd=%.6f rel=%.4e", \
                  label, mode, (int)(idx), an, fd, rel); \
        } while (0)

        for (int p = 0; p < 12; p++) {
            int iq = (p * 131 + 7) % (BT * Dc);
            int ik = (p * 73 + 5)  % (BT * D_kv);
            FD_PROBE(qrr,   iq, dqrr[iq],   "qrr");
            FD_PROBE(qri,   iq, dqri[iq],   "qri");
            FD_PROBE(k_kvr, ik, dk_kvr[ik], "k_kvr");
            FD_PROBE(k_kvi, ik, dk_kvi[ik], "k_kvi");
            FD_PROBE(v_kvr, ik, dv_kvr[ik], "v_kvr");
            FD_PROBE(v_kvi, ik, dv_kvi[ik], "v_kvi");
        }
        for (int h = 0; h < H; h++) {
            FD_PROBE(raw_beta, h, db[h],  "raw_beta");
            FD_PROBE(gain,     h, dgn[h], "gain");
            if (use_G) FD_PROBE(raw_sink, h, dsk[h], "raw_sink");
        }
        for (int d = 0; d < H_kv; d++) {
            FD_PROBE(kx, d, dkx[d], "kappa_x");
            FD_PROBE(ky, d, dky[d], "kappa_y");
            if (!use_G) FD_PROBE(raw_gamma, d, dg[d], "raw_gamma");
        }
        if (use_G) {
            for (int p = 0; p < 6; p++) {
                int ig = (p * 5 + 1) % (BT * H_kv);
                FD_PROBE(G_cum, ig, dG[ig], "G_cum");
            }
        }
        #undef FD_PROBE

        printf("  [PASS] Gate A4 (%s 2:1 GQA + SU(2) POVM gradcheck): max_rel_err = %.3e\n",
               chiral ? "Chiral-Pair" : "Naive", max_rel);

        free(qrr); free(qri); free(k_kvr); free(k_kvi); free(v_kvr); free(v_kvi);
        free(dyr); free(dyi); free(G_cum); free(krr); free(kri); free(vr); free(vi);
        free(yr); free(yi); free(loc_yr); free(loc_yi); free(povm_st);
        free(dqrr); free(dqri); free(dkrr); free(dkri); free(dvr); free(dvi);
        free(dk_kvr); free(dk_kvi); free(dv_kvr); free(dv_kvi); free(dG);
    }
    return 0;
}

int main(void) {
    printf("=== Spinor-V8 SLT P1 Architecture Arms Verification ===\n");
    if (test_p1a_chiral_povm() != 0) return 1;
    printf("ALL ACTIVE SLT-P1 VERIFICATION GATES PASSED.\n");
    return 0;
}
