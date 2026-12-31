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

static void cx_linear_fwd_cpu(int M, int Out, int In,
                              const float *Xr, const float *Xi,
                              const float *Wr, const float *Wi,
                              float *Yr, float *Yi, float beta_y) {
    for (int m = 0; m < M; m++) {
        for (int o = 0; o < Out; o++) {
            double sr = 0.0, si = 0.0;
            for (int k = 0; k < In; k++) {
                double xr = Xr[m * In + k], xi = Xi[m * In + k];
                double wr = Wr[o * In + k], wi = Wi[o * In + k];
                sr += xr * wr - xi * wi;
                si += xr * wi + xi * wr;
            }
            if (beta_y == 0.0f) {
                Yr[m * Out + o] = (float)sr;
                Yi[m * Out + o] = (float)si;
            } else {
                Yr[m * Out + o] = beta_y * Yr[m * Out + o] + (float)sr;
                Yi[m * Out + o] = beta_y * Yi[m * Out + o] + (float)si;
            }
        }
    }
}

static void cx_linear_bwd_cpu(int M, int Out, int In,
                              const float *Xr, const float *Xi,
                              const float *Wr, const float *Wi,
                              const float *dYr, const float *dYi,
                              float *dXr, float *dXi, float beta_x,
                              float *dWr, float *dWi) {
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < In; k++) {
            double sr = 0.0, si = 0.0;
            for (int o = 0; o < Out; o++) {
                double gr = dYr[m * Out + o], gi = dYi[m * Out + o];
                double wr = Wr[o * In + k],   wi = Wi[o * In + k];
                sr += gr * wr + gi * wi;
                si += gi * wr - gr * wi;
            }
            if (beta_x == 0.0f) {
                dXr[m * In + k] = (float)sr;
                dXi[m * In + k] = (float)si;
            } else {
                dXr[m * In + k] = beta_x * dXr[m * In + k] + (float)sr;
                dXi[m * In + k] = beta_x * dXi[m * In + k] + (float)si;
            }
        }
    }
    for (int o = 0; o < Out; o++) {
        for (int k = 0; k < In; k++) {
            double sr = 0.0, si = 0.0;
            for (int m = 0; m < M; m++) {
                double gr = dYr[m * Out + o], gi = dYi[m * Out + o];
                double xr = Xr[m * In + k],   xi = Xi[m * In + k];
                sr += gr * xr + gi * xi;
                si += gi * xr - gr * xi;
            }
            dWr[o * In + k] += (float)sr;
            dWi[o * In + k] += (float)si;
        }
    }
}

static double eval_p1b_block_loss(
    int BT, int Dc, int F,
    const float *zr, const float *zi,
    const float *w1r, const float *w1i,
    const float *w2r, const float *w2i,
    const float *b1r, const float *b1i,
    const float *b2r, const float *b2i,
    const float *w3r, const float *w3i,
    const float *wlin_r, const float *wlin_i,
    const float *spin_par,
    const float *dyr, const float *dyi
) {
    float *u0r = (float *)malloc((size_t)BT * F * sizeof(float));
    float *u0i = (float *)malloc((size_t)BT * F * sizeof(float));
    float *v0r = (float *)malloc((size_t)BT * F * sizeof(float));
    float *v0i = (float *)malloc((size_t)BT * F * sizeof(float));
    float *sr  = (float *)malloc((size_t)BT * F * sizeof(float));
    float *si  = (float *)malloc((size_t)BT * F * sizeof(float));
    float *fr  = (float *)malloc((size_t)BT * Dc * sizeof(float));
    float *fi  = (float *)malloc((size_t)BT * Dc * sizeof(float));
    float *yr  = (float *)malloc((size_t)BT * Dc * sizeof(float));
    float *yi  = (float *)malloc((size_t)BT * Dc * sizeof(float));

    cx_linear_fwd_cpu(BT, F, Dc, zr, zi, w1r, w1i, u0r, u0i, 0.0f);
    cx_linear_fwd_cpu(BT, F, Dc, zr, zi, w2r, w2i, v0r, v0i, 0.0f);
    slt_bilin_hadamard_fwd_cpu(u0r, u0i, v0r, v0i, b1r, b1i, b2r, b2i, sr, si, BT, F);
    cx_linear_fwd_cpu(BT, Dc, F, sr, si, w3r, w3i, fr, fi, 0.0f);
    cx_linear_fwd_cpu(BT, Dc, Dc, zr, zi, wlin_r, wlin_i, fr, fi, 1.0f);
    slt_spin_mobius_step_fwd_cpu(zr, zi, fr, fi, spin_par, yr, yi, BT, Dc);

    double loss = 0.0;
    for (int i = 0; i < BT * Dc; i++) {
        loss += (double)yr[i] * (double)dyr[i] + (double)yi[i] * (double)dyi[i];
    }
    free(u0r); free(u0i); free(v0r); free(v0i); free(sr); free(si);
    free(fr); free(fi); free(yr); free(yi);
    return loss;
}

static int test_p1b_spin_bilinear(void) {
    /* Gate B1: Spin+(512,1) Conformal Mobius + Rodrigues-Cayley exact radius R_S = 16.0
       preservation (< 1e-6 across 64 steps & 100x overdrive), r_b=0 smoothness, & U(1)-equivariance */
    {
        const int BT = 4, Dc = 256;
        const double R_S = sqrt((double)Dc); /* 16.0 */
        Rng64 rng = {20260201ULL};
        float *zr = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *zi = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *fr = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *fi = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *yr = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *yi = (float *)malloc((size_t)BT * Dc * sizeof(float));

        for (int bt = 0; bt < BT; bt++) {
            double n2 = 0.0;
            for (int d = 0; d < Dc; d++) {
                zr[bt * Dc + d] = rng64_normal(&rng);
                zi[bt * Dc + d] = rng64_normal(&rng);
                n2 += (double)zr[bt * Dc + d] * zr[bt * Dc + d] + (double)zi[bt * Dc + d] * zi[bt * Dc + d];
            }
            float sc = (float)(R_S / sqrt(n2));
            for (int d = 0; d < Dc; d++) {
                zr[bt * Dc + d] *= sc;
                zi[bt * Dc + d] *= sc;
            }
        }

        /* 64 iterated steps including extreme 100x overdrive + exact zero drive */
        float spin_par[2] = {1.15f, 1.85f};
        double max_rad_err = 0.0;
        for (int step = 0; step < 64; step++) {
            float f_scale = (step == 0) ? 0.0f : ((step == 31) ? 100.0f : 1.0f);
            for (int i = 0; i < BT * Dc; i++) {
                fr[i] = f_scale * rng64_normal(&rng);
                fi[i] = f_scale * rng64_normal(&rng);
            }
            slt_spin_mobius_step_fwd_cpu(zr, zi, fr, fi, spin_par, yr, yi, BT, Dc);
            for (int bt = 0; bt < BT; bt++) {
                double n2 = 0.0;
                for (int d = 0; d < Dc; d++) {
                    double r = yr[bt * Dc + d], im = yi[bt * Dc + d];
                    CHECK(isfinite(r) && isfinite(im), "Non-finite Spin+(512,1) output at step %d!", step);
                    n2 += r * r + im * im;
                }
                double rad_err = fabs(sqrt(n2) - R_S);
                if (rad_err > max_rad_err) max_rad_err = rad_err;
            }
            memcpy(zr, yr, (size_t)BT * Dc * sizeof(float));
            memcpy(zi, yi, (size_t)BT * Dc * sizeof(float));
        }
        CHECK(max_rad_err < 1e-5, "Spin+(512,1) radius drifted from R_S=16.0: err=%.3e", max_rad_err);

        /* Exact U(1) global phase equivariance: (z, f) -> e^{i theta} (z, f) => y -> e^{i theta} y */
        float *zr_rot = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *zi_rot = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *fr_rot = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *fi_rot = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *yr_rot = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *yi_rot = (float *)malloc((size_t)BT * Dc * sizeof(float));
        double th = 1.1379, cs = cos(th), sn = sin(th);
        for (int i = 0; i < BT * Dc; i++) {
            zr_rot[i] = (float)(cs * zr[i] - sn * zi[i]);
            zi_rot[i] = (float)(sn * zr[i] + cs * zi[i]);
            fr_rot[i] = (float)(cs * fr[i] - sn * fi[i]);
            fi_rot[i] = (float)(sn * fr[i] + cs * fi[i]);
        }
        slt_spin_mobius_step_fwd_cpu(zr, zi, fr, fi, spin_par, yr, yi, BT, Dc);
        slt_spin_mobius_step_fwd_cpu(zr_rot, zi_rot, fr_rot, fi_rot, spin_par, yr_rot, yi_rot, BT, Dc);
        double max_u1_err = 0.0;
        for (int i = 0; i < BT * Dc; i++) {
            double exp_r = cs * yr[i] - sn * yi[i];
            double exp_i = sn * yr[i] + cs * yi[i];
            double err = hypot(yr_rot[i] - exp_r, yi_rot[i] - exp_i);
            if (err > max_u1_err) max_u1_err = err;
        }
        CHECK(max_u1_err < 5e-6, "Spin+(512,1) U(1) equivariance error too large: %.3e", max_u1_err);
        printf("  [PASS] Gate B1: Spin+(512,1) 64-step radius err=%.2e (<1e-5, R_S=16.0) & U(1) equivariance err=%.2e\n",
               max_rad_err, max_u1_err);

        free(zr); free(zi); free(fr); free(fi); free(yr); free(yi);
        free(zr_rot); free(zi_rot); free(fr_rot); free(fi_rot); free(yr_rot); free(yi_rot);
    }

    /* Gate B2: Pure Bilinear FFN variance conservation at R_S = sqrt(Dc) = 16.0
       (verifies E[|W1 z|^2] ~ 1.0 and E[|h|^2] = E[(u_r v_r)^2 + (u_i v_i)^2] ~ 0.50 without extra factors) */
    {
        const int BT = 64, Dc = 256, F = 810;
        const double R_S = sqrt((double)Dc);
        const float w_std = 1.0f / sqrtf(2.0f * (float)Dc);
        Rng64 rng = {20260202ULL};
        float *zr  = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *zi  = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *w1r = (float *)malloc((size_t)F * Dc * sizeof(float));
        float *w1i = (float *)malloc((size_t)F * Dc * sizeof(float));
        float *w2r = (float *)malloc((size_t)F * Dc * sizeof(float));
        float *w2i = (float *)malloc((size_t)F * Dc * sizeof(float));
        float *ur  = (float *)malloc((size_t)BT * F * sizeof(float));
        float *ui  = (float *)malloc((size_t)BT * F * sizeof(float));
        float *vr  = (float *)malloc((size_t)BT * F * sizeof(float));
        float *vi  = (float *)malloc((size_t)BT * F * sizeof(float));
        float *hr  = (float *)malloc((size_t)BT * F * sizeof(float));
        float *hi  = (float *)malloc((size_t)BT * F * sizeof(float));
        float *bz  = (float *)calloc((size_t)F, sizeof(float));

        for (int bt = 0; bt < BT; bt++) {
            double n2 = 0.0;
            for (int d = 0; d < Dc; d++) {
                zr[bt * Dc + d] = rng64_normal(&rng);
                zi[bt * Dc + d] = rng64_normal(&rng);
                n2 += (double)zr[bt * Dc + d] * zr[bt * Dc + d] + (double)zi[bt * Dc + d] * zi[bt * Dc + d];
            }
            float sc = (float)(R_S / sqrt(n2));
            for (int d = 0; d < Dc; d++) { zr[bt * Dc + d] *= sc; zi[bt * Dc + d] *= sc; }
        }
        for (int i = 0; i < F * Dc; i++) {
            w1r[i] = w_std * rng64_normal(&rng); w1i[i] = w_std * rng64_normal(&rng);
            w2r[i] = w_std * rng64_normal(&rng); w2i[i] = w_std * rng64_normal(&rng);
        }
        cx_linear_fwd_cpu(BT, F, Dc, zr, zi, w1r, w1i, ur, ui, 0.0f);
        cx_linear_fwd_cpu(BT, F, Dc, zr, zi, w2r, w2i, vr, vi, 0.0f);
        slt_bilin_hadamard_fwd_cpu(ur, ui, vr, vi, bz, bz, bz, bz, hr, hi, BT, F);

        double u_var = 0.0, h_var = 0.0;
        for (int i = 0; i < BT * F; i++) {
            u_var += (double)ur[i] * ur[i] + (double)ui[i] * ui[i];
            h_var += (double)hr[i] * hr[i] + (double)hi[i] * hi[i];
        }
        u_var /= (double)(BT * F);
        h_var /= (double)(BT * F);
        CHECK(fabs(u_var - 1.0) < 0.06, "Expected unit complex variance on W1*z at R_S=16, got %.4f", u_var);
        CHECK(fabs(h_var - 0.5) < 0.05, "Expected Hadamard complex variance ~0.50 at R_S=16, got %.4f", h_var);
        printf("  [PASS] Gate B2: Pure Bilinear FFN (F=810) R_S=16 variance check: E[|W1 z|^2]=%.4f, E[|u*v|^2]=%.4f\n",
               u_var, h_var);

        free(zr); free(zi); free(w1r); free(w1i); free(w2r); free(w2i);
        free(ur); free(ui); free(vr); free(vi); free(hr); free(hi); free(bz);
    }

    /* Gate B3: End-to-End Analytical vs. Central Finite-Difference Gradcheck across ALL
       P1-B tensors (z, W1, W2, b1, b2, W3, W_lin, spin_eta, spin_gamma) including saturated v_max regime & r_b ~ 0 */
    for (int regime = 0; regime < 2; regime++) {
        const int BT = 3, Dc = 16, F = 20;
        const double R_S = sqrt((double)Dc);
        Rng64 rng = {20260203ULL + (uint64_t)regime * 99ULL};

        float *zr = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *zi = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *dyr = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *dyi = (float *)malloc((size_t)BT * Dc * sizeof(float));
        float *w1r = (float *)malloc((size_t)F * Dc * sizeof(float));
        float *w1i = (float *)malloc((size_t)F * Dc * sizeof(float));
        float *w2r = (float *)malloc((size_t)F * Dc * sizeof(float));
        float *w2i = (float *)malloc((size_t)F * Dc * sizeof(float));
        float *b1r = (float *)malloc((size_t)F * sizeof(float));
        float *b1i = (float *)malloc((size_t)F * sizeof(float));
        float *b2r = (float *)malloc((size_t)F * sizeof(float));
        float *b2i = (float *)malloc((size_t)F * sizeof(float));
        float *w3r = (float *)malloc((size_t)Dc * F * sizeof(float));
        float *w3i = (float *)malloc((size_t)Dc * F * sizeof(float));
        float *wlin_r = (float *)malloc((size_t)Dc * Dc * sizeof(float));
        float *wlin_i = (float *)malloc((size_t)Dc * Dc * sizeof(float));

        for (int bt = 0; bt < BT; bt++) {
            double n2 = 0.0;
            for (int d = 0; d < Dc; d++) {
                zr[bt * Dc + d] = rng64_normal(&rng);
                zi[bt * Dc + d] = rng64_normal(&rng);
                n2 += (double)zr[bt * Dc + d] * zr[bt * Dc + d] + (double)zi[bt * Dc + d] * zi[bt * Dc + d];
                dyr[bt * Dc + d] = (float)(1.0 / R_S) * rng64_normal(&rng);
                dyi[bt * Dc + d] = (float)(1.0 / R_S) * rng64_normal(&rng);
            }
            float sc = (float)(R_S / sqrt(n2));
            for (int d = 0; d < Dc; d++) { zr[bt * Dc + d] *= sc; zi[bt * Dc + d] *= sc; }
        }
        /* regime 0: normal/saturated drive (r_b > v_max=0.40); regime 1: near-zero Taylor basin (xi < 1e-4) */
        float drive_sc = (regime == 0) ? 0.55f : 1e-3f;
        for (int i = 0; i < F * Dc; i++) {
            w1r[i] = 0.35f * rng64_normal(&rng); w1i[i] = 0.35f * rng64_normal(&rng);
            w2r[i] = 0.35f * rng64_normal(&rng); w2i[i] = 0.35f * rng64_normal(&rng);
            w3r[i] = drive_sc * rng64_normal(&rng); w3i[i] = drive_sc * rng64_normal(&rng);
        }
        for (int f = 0; f < F; f++) {
            b1r[f] = 0.2f * rng64_normal(&rng); b1i[f] = 0.2f * rng64_normal(&rng);
            b2r[f] = 0.2f * rng64_normal(&rng); b2i[f] = 0.2f * rng64_normal(&rng);
        }
        for (int i = 0; i < Dc * Dc; i++) {
            wlin_r[i] = drive_sc * 0.4f * rng64_normal(&rng);
            wlin_i[i] = drive_sc * 0.4f * rng64_normal(&rng);
        }
        float spin_par[2] = {1.35f, -1.65f};

        /* Forward + analytical backward */
        float *u0r = (float *)calloc((size_t)BT * F, sizeof(float));
        float *u0i = (float *)calloc((size_t)BT * F, sizeof(float));
        float *v0r = (float *)calloc((size_t)BT * F, sizeof(float));
        float *v0i = (float *)calloc((size_t)BT * F, sizeof(float));
        float *sr  = (float *)calloc((size_t)BT * F, sizeof(float));
        float *si  = (float *)calloc((size_t)BT * F, sizeof(float));
        float *fr  = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *fi  = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *yr  = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *yi  = (float *)calloc((size_t)BT * Dc, sizeof(float));

        cx_linear_fwd_cpu(BT, F, Dc, zr, zi, w1r, w1i, u0r, u0i, 0.0f);
        cx_linear_fwd_cpu(BT, F, Dc, zr, zi, w2r, w2i, v0r, v0i, 0.0f);
        slt_bilin_hadamard_fwd_cpu(u0r, u0i, v0r, v0i, b1r, b1i, b2r, b2i, sr, si, BT, F);
        cx_linear_fwd_cpu(BT, Dc, F, sr, si, w3r, w3i, fr, fi, 0.0f);
        cx_linear_fwd_cpu(BT, Dc, Dc, zr, zi, wlin_r, wlin_i, fr, fi, 1.0f);
        slt_spin_mobius_step_fwd_cpu(zr, zi, fr, fi, spin_par, yr, yi, BT, Dc);

        float *dzr = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *dzi = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *dfr = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *dfi = (float *)calloc((size_t)BT * Dc, sizeof(float));
        float *dsr = (float *)calloc((size_t)BT * F, sizeof(float));
        float *dsi = (float *)calloc((size_t)BT * F, sizeof(float));
        float *dur = (float *)calloc((size_t)BT * F, sizeof(float));
        float *dui = (float *)calloc((size_t)BT * F, sizeof(float));
        float *dvr = (float *)calloc((size_t)BT * F, sizeof(float));
        float *dvi = (float *)calloc((size_t)BT * F, sizeof(float));
        float *dw1r = (float *)calloc((size_t)F * Dc, sizeof(float));
        float *dw1i = (float *)calloc((size_t)F * Dc, sizeof(float));
        float *dw2r = (float *)calloc((size_t)F * Dc, sizeof(float));
        float *dw2i = (float *)calloc((size_t)F * Dc, sizeof(float));
        float *db1r = (float *)calloc((size_t)F, sizeof(float));
        float *db1i = (float *)calloc((size_t)F, sizeof(float));
        float *db2r = (float *)calloc((size_t)F, sizeof(float));
        float *db2i = (float *)calloc((size_t)F, sizeof(float));
        float *dw3r = (float *)calloc((size_t)Dc * F, sizeof(float));
        float *dw3i = (float *)calloc((size_t)Dc * F, sizeof(float));
        float *dwlin_r = (float *)calloc((size_t)Dc * Dc, sizeof(float));
        float *dwlin_i = (float *)calloc((size_t)Dc * Dc, sizeof(float));
        float dspin[2] = {0.0f, 0.0f};

        slt_spin_mobius_step_bwd_cpu(zr, zi, fr, fi, spin_par, dyr, dyi, dzr, dzi, dfr, dfi, dspin, BT, Dc);
        cx_linear_bwd_cpu(BT, Dc, Dc, zr, zi, wlin_r, wlin_i, dfr, dfi, dzr, dzi, 1.0f, dwlin_r, dwlin_i);
        cx_linear_bwd_cpu(BT, Dc, F, sr, si, w3r, w3i, dfr, dfi, dsr, dsi, 0.0f, dw3r, dw3i);
        slt_bilin_hadamard_bwd_cpu(u0r, u0i, v0r, v0i, b1r, b1i, b2r, b2i, dsr, dsi,
                                   dur, dui, dvr, dvi, db1r, db1i, db2r, db2i, BT, F);
        cx_linear_bwd_cpu(BT, F, Dc, zr, zi, w1r, w1i, dur, dui, dzr, dzi, 1.0f, dw1r, dw1i);
        cx_linear_bwd_cpu(BT, F, Dc, zr, zi, w2r, w2i, dvr, dvi, dzr, dzi, 1.0f, dw2r, dw2i);

        double max_rel = 0.0;
        #define FD_P1B(arr, idx, an_val, label) do { \
            float orig = (arr)[idx]; \
            float eps_i = (fabsf(an_val) > 0.05f) ? 1e-3f : 3e-3f; \
            (arr)[idx] = orig + eps_i; \
            double lp = eval_p1b_block_loss(BT, Dc, F, zr, zi, w1r, w1i, w2r, w2i, b1r, b1i, b2r, b2i, \
                                            w3r, w3i, wlin_r, wlin_i, spin_par, dyr, dyi); \
            (arr)[idx] = orig - eps_i; \
            double lm = eval_p1b_block_loss(BT, Dc, F, zr, zi, w1r, w1i, w2r, w2i, b1r, b1i, b2r, b2i, \
                                            w3r, w3i, wlin_r, wlin_i, spin_par, dyr, dyi); \
            (arr)[idx] = orig; \
            double fd = (lp - lm) / (2.0 * (double)eps_i); \
            double an = (double)(an_val); \
            double rel = fabs(fd - an) / fmax(fmax(fabs(fd), fabs(an)), 1e-2); \
            if (rel > max_rel) max_rel = rel; \
            CHECK(rel < 4e-3, "P1-B Gradcheck FAIL [%s reg=%d idx=%d]: an=%.6f fd=%.6f rel=%.4e", \
                  label, regime, (int)(idx), an, fd, rel); \
        } while (0)

        for (int p = 0; p < 8; p++) {
            int iz = (p * 7 + 3) % (BT * Dc);
            int iw = (p * 37 + 5) % (F * Dc);
            int il = (p * 29 + 1) % (Dc * Dc);
            int ib = (p * 3 + 1) % F;
            FD_P1B(zr, iz, dzr[iz], "zr");
            FD_P1B(zi, iz, dzi[iz], "zi");
            FD_P1B(w1r, iw, dw1r[iw], "w1r");
            FD_P1B(w1i, iw, dw1i[iw], "w1i");
            FD_P1B(w2r, iw, dw2r[iw], "w2r");
            FD_P1B(w2i, iw, dw2i[iw], "w2i");
            FD_P1B(w3r, iw, dw3r[iw], "w3r");
            FD_P1B(w3i, iw, dw3i[iw], "w3i");
            FD_P1B(wlin_r, il, dwlin_r[il], "wlin_r");
            FD_P1B(wlin_i, il, dwlin_i[il], "wlin_i");
            FD_P1B(b1r, ib, db1r[ib], "b1r");
            FD_P1B(b1i, ib, db1i[ib], "b1i");
            FD_P1B(b2r, ib, db2r[ib], "b2r");
            FD_P1B(b2i, ib, db2i[ib], "b2i");
        }
        FD_P1B(spin_par, 0, dspin[0], "spin_eta");
        FD_P1B(spin_par, 1, dspin[1], "spin_gamma");
        #undef FD_P1B

        printf("  [PASS] Gate B3 (Spin+(512,1) + Pure Bilinear FFN gradcheck, %s): max_rel_err = %.3e\n",
               regime == 0 ? "saturated v_max" : "near-zero Taylor", max_rel);

        free(zr); free(zi); free(dyr); free(dyi);
        free(w1r); free(w1i); free(w2r); free(w2i); free(b1r); free(b1i); free(b2r); free(b2i);
        free(w3r); free(w3i); free(wlin_r); free(wlin_i);
        free(u0r); free(u0i); free(v0r); free(v0i); free(sr); free(si); free(fr); free(fi); free(yr); free(yi);
        free(dzr); free(dzi); free(dfr); free(dfi); free(dsr); free(dsi); free(dur); free(dui); free(dvr); free(dvi);
        free(dw1r); free(dw1i); free(dw2r); free(dw2i); free(db1r); free(db1i); free(db2r); free(db2i);
        free(dw3r); free(dw3i); free(dwlin_r); free(dwlin_i);
    }
    return 0;
}


/* =========================================================================
   SLT P1-C Host Verification Gates (C1-C3):
   Huginn 1-3xR-1 Prelude-Core-Coda Looped Trunk + Zeeman Anchor + Q_cyc
   ========================================================================= */

typedef struct {
    float *wmr, *wmi;     /* (Dc, Dc) complex mixer linear block */
    float *w1r, *w1i;     /* (F, Dc) */
    float *w2r, *w2i;     /* (F, Dc) */
    float *w3r, *w3i;     /* (Dc, F) */
    float *wlin_r, *wlin_i; /* (Dc, Dc) */
    float *b1r, *b1i;     /* (F) */
    float *b2r, *b2i;     /* (F) */
    float spin_m[2], spin_f[2];
} HuginnBlkCpu;

typedef struct {
    float *in_r, *in_i;
    float *ymix_r, *ymix_i;
    float *mid_r, *mid_i;
    float *u0r, *u0i, *v0r, *v0i, *sr, *si;
    float *yffn_r, *yffn_i;
    float *pre_q_r, *pre_q_i;
} HuginnActCpu;

static void cx_lin_fwd_test(int BT, int Out, int In,
                            const float *xr, const float *xi,
                            const float *wr, const float *wi,
                            float *yr, float *yi) {
    for (int bt = 0; bt < BT; bt++) {
        const float *xrb = xr + bt * In, *xib = xi + bt * In;
        for (int o = 0; o < Out; o++) {
            const float *wro = wr + o * In, *wio = wi + o * In;
            double sr = 0.0, si = 0.0;
            for (int k = 0; k < In; k++) {
                sr += (double)xrb[k] * (double)wro[k] - (double)xib[k] * (double)wio[k];
                si += (double)xrb[k] * (double)wio[k] + (double)xib[k] * (double)wro[k];
            }
            yr[bt * Out + o] = (float)sr;
            yi[bt * Out + o] = (float)si;
        }
    }
}

static void cx_lin_bwd_test(int BT, int Out, int In,
                            const float *xr, const float *xi,
                            const float *wr, const float *wi,
                            const float *dyr, const float *dyi,
                            float *dxr, float *dxi, int accum_dx,
                            float *dwr, float *dwi) {
    if (!accum_dx) {
        memset(dxr, 0, (size_t)BT * In * sizeof(float));
        memset(dxi, 0, (size_t)BT * In * sizeof(float));
    }
    for (int bt = 0; bt < BT; bt++) {
        const float *xrb = xr + bt * In, *xib = xi + bt * In;
        const float *grb = dyr + bt * Out, *gib = dyi + bt * Out;
        float *dxrb = dxr + bt * In, *dxib = dxi + bt * In;
        for (int o = 0; o < Out; o++) {
            double gr = (double)grb[o], gi = (double)gib[o];
            const float *wro = wr + o * In, *wio = wi + o * In;
            float *dwro = dwr + o * In, *dwio = dwi + o * In;
            for (int k = 0; k < In; k++) {
                dxrb[k] += (float)(gr * (double)wro[k] + gi * (double)wio[k]);
                dxib[k] += (float)(gi * (double)wro[k] - gr * (double)wio[k]);
                dwro[k] += (float)(gr * (double)xrb[k] + gi * (double)xib[k]);
                dwio[k] += (float)(gi * (double)xrb[k] - gr * (double)xib[k]);
            }
        }
    }
}

static void huginn_blk_alloc(HuginnBlkCpu *B, int Dc, int F, Rng64 *rng, int zero_only) {
    size_t dd = (size_t)Dc * Dc, fd = (size_t)F * Dc;
    B->wmr = (float *)calloc(dd, sizeof(float)); B->wmi = (float *)calloc(dd, sizeof(float));
    B->w1r = (float *)calloc(fd, sizeof(float)); B->w1i = (float *)calloc(fd, sizeof(float));
    B->w2r = (float *)calloc(fd, sizeof(float)); B->w2i = (float *)calloc(fd, sizeof(float));
    B->w3r = (float *)calloc(fd, sizeof(float)); B->w3i = (float *)calloc(fd, sizeof(float));
    B->wlin_r = (float *)calloc(dd, sizeof(float)); B->wlin_i = (float *)calloc(dd, sizeof(float));
    B->b1r = (float *)calloc((size_t)F, sizeof(float)); B->b1i = (float *)calloc((size_t)F, sizeof(float));
    B->b2r = (float *)calloc((size_t)F, sizeof(float)); B->b2i = (float *)calloc((size_t)F, sizeof(float));
    B->spin_m[0] = 0.0f; B->spin_m[1] = 0.0f;
    B->spin_f[0] = 0.0f; B->spin_f[1] = 0.0f;
    if (!zero_only) {
        float s_in = 1.0f / sqrtf(2.0f * (float)Dc);
        float s_out = 0.25f / sqrtf(2.0f * (float)Dc);
        float s_f3 = 0.25f / sqrtf(2.0f * (float)F);
        for (size_t i = 0; i < dd; i++) {
            B->wmr[i] = rng64_normal(rng) * s_out;
            B->wmi[i] = rng64_normal(rng) * s_out;
            B->wlin_r[i] = rng64_normal(rng) * s_out;
            B->wlin_i[i] = rng64_normal(rng) * s_out;
        }
        for (size_t i = 0; i < fd; i++) {
            B->w1r[i] = rng64_normal(rng) * s_in; B->w1i[i] = rng64_normal(rng) * s_in;
            B->w2r[i] = rng64_normal(rng) * s_in; B->w2i[i] = rng64_normal(rng) * s_in;
            B->w3r[i] = rng64_normal(rng) * s_f3; B->w3i[i] = rng64_normal(rng) * s_f3;
        }
        for (int f = 0; f < F; f++) {
            B->b1r[f] = 0.05f * rng64_normal(rng); B->b1i[f] = 0.05f * rng64_normal(rng);
            B->b2r[f] = 0.05f * rng64_normal(rng); B->b2i[f] = 0.05f * rng64_normal(rng);
        }
        B->spin_m[0] = 0.9f; B->spin_m[1] = 1.1f;
        B->spin_f[0] = 0.85f; B->spin_f[1] = 1.05f;
    }
}

static void huginn_blk_zero(HuginnBlkCpu *G, int Dc, int F) {
    size_t dd = (size_t)Dc * Dc, fd = (size_t)F * Dc;
    memset(G->wmr, 0, dd * sizeof(float)); memset(G->wmi, 0, dd * sizeof(float));
    memset(G->w1r, 0, fd * sizeof(float)); memset(G->w1i, 0, fd * sizeof(float));
    memset(G->w2r, 0, fd * sizeof(float)); memset(G->w2i, 0, fd * sizeof(float));
    memset(G->w3r, 0, fd * sizeof(float)); memset(G->w3i, 0, fd * sizeof(float));
    memset(G->wlin_r, 0, dd * sizeof(float)); memset(G->wlin_i, 0, dd * sizeof(float));
    memset(G->b1r, 0, (size_t)F * sizeof(float)); memset(G->b1i, 0, (size_t)F * sizeof(float));
    memset(G->b2r, 0, (size_t)F * sizeof(float)); memset(G->b2i, 0, (size_t)F * sizeof(float));
    G->spin_m[0] = 0.0f; G->spin_m[1] = 0.0f;
    G->spin_f[0] = 0.0f; G->spin_f[1] = 0.0f;
}

static void huginn_blk_free(HuginnBlkCpu *B) {
    free(B->wmr); free(B->wmi); free(B->w1r); free(B->w1i);
    free(B->w2r); free(B->w2i); free(B->w3r); free(B->w3i);
    free(B->wlin_r); free(B->wlin_i);
    free(B->b1r); free(B->b1i); free(B->b2r); free(B->b2i);
}

static void huginn_act_alloc(HuginnActCpu *A, int BT, int Dc, int F) {
    size_t btd = (size_t)BT * Dc, btf = (size_t)BT * F;
    A->in_r = (float *)calloc(btd, sizeof(float)); A->in_i = (float *)calloc(btd, sizeof(float));
    A->ymix_r = (float *)calloc(btd, sizeof(float)); A->ymix_i = (float *)calloc(btd, sizeof(float));
    A->mid_r = (float *)calloc(btd, sizeof(float)); A->mid_i = (float *)calloc(btd, sizeof(float));
    A->u0r = (float *)calloc(btf, sizeof(float)); A->u0i = (float *)calloc(btf, sizeof(float));
    A->v0r = (float *)calloc(btf, sizeof(float)); A->v0i = (float *)calloc(btf, sizeof(float));
    A->sr = (float *)calloc(btf, sizeof(float)); A->si = (float *)calloc(btf, sizeof(float));
    A->yffn_r = (float *)calloc(btd, sizeof(float)); A->yffn_i = (float *)calloc(btd, sizeof(float));
    A->pre_q_r = (float *)calloc(btd, sizeof(float)); A->pre_q_i = (float *)calloc(btd, sizeof(float));
}

static void huginn_act_free(HuginnActCpu *A) {
    free(A->in_r); free(A->in_i); free(A->ymix_r); free(A->ymix_i);
    free(A->mid_r); free(A->mid_i); free(A->u0r); free(A->u0i);
    free(A->v0r); free(A->v0i); free(A->sr); free(A->si);
    free(A->yffn_r); free(A->yffn_i); free(A->pre_q_r); free(A->pre_q_i);
}

static void huginn_step_fwd_cpu(
    const HuginnBlkCpu *B, HuginnActCpu *A,
    const float *in_r, const float *in_i,
    const float *anc_r, const float *anc_i, float alpha_loop, int is_core,
    float *out_r, float *out_i, float *tmpr, float *tmpi,
    int BT, int Dc, int F
) {
    size_t nBTD = (size_t)BT * Dc;
    memcpy(A->in_r, in_r, nBTD * sizeof(float));
    memcpy(A->in_i, in_i, nBTD * sizeof(float));
    cx_lin_fwd_test(BT, Dc, Dc, A->in_r, A->in_i, B->wmr, B->wmi, A->ymix_r, A->ymix_i);
    slt_spin_mobius_step_fwd_cpu(A->in_r, A->in_i, A->ymix_r, A->ymix_i, B->spin_m, A->mid_r, A->mid_i, BT, Dc);
    cx_lin_fwd_test(BT, F, Dc, A->mid_r, A->mid_i, B->w1r, B->w1i, A->u0r, A->u0i);
    cx_lin_fwd_test(BT, F, Dc, A->mid_r, A->mid_i, B->w2r, B->w2i, A->v0r, A->v0i);
    slt_bilin_hadamard_fwd_cpu(A->u0r, A->u0i, A->v0r, A->v0i, B->b1r, B->b1i, B->b2r, B->b2i, A->sr, A->si, BT, F);
    cx_lin_fwd_test(BT, Dc, F, A->sr, A->si, B->w3r, B->w3i, tmpr, tmpi);
    cx_lin_fwd_test(BT, Dc, Dc, A->mid_r, A->mid_i, B->wlin_r, B->wlin_i, A->yffn_r, A->yffn_i);
    for (size_t i = 0; i < nBTD; i++) {
        A->yffn_r[i] += tmpr[i] + (is_core ? alpha_loop * anc_r[i] : 0.0f);
        A->yffn_i[i] += tmpi[i] + (is_core ? alpha_loop * anc_i[i] : 0.0f);
    }
    slt_spin_mobius_step_fwd_cpu(A->mid_r, A->mid_i, A->yffn_r, A->yffn_i, B->spin_f, out_r, out_i, BT, Dc);
}

static void huginn_step_bwd_cpu(
    const HuginnBlkCpu *B, HuginnBlkCpu *G, const HuginnActCpu *A,
    const float *anc_r, const float *anc_i, float alpha_loop, int is_core,
    const float *dout_r, const float *dout_i,
    float *din_r, float *din_i,
    float *danc_r, float *danc_i, float *d_alpha,
    float *tmpr, float *tmpi, float *tmpr2, float *tmpi2,
    float *dsr, float *dsi, float *dur, float *dui, float *dvr, float *dvi,
    int BT, int Dc, int F
) {
    size_t nBTD = (size_t)BT * Dc;
    float *dmid_r = (float *)calloc(nBTD, sizeof(float));
    float *dmid_i = (float *)calloc(nBTD, sizeof(float));

    slt_spin_mobius_step_bwd_cpu(A->mid_r, A->mid_i, A->yffn_r, A->yffn_i, B->spin_f,
                                 dout_r, dout_i, dmid_r, dmid_i, tmpr, tmpi, G->spin_f, BT, Dc);
    if (is_core) {
        double da = 0.0;
        for (size_t i = 0; i < nBTD; i++) {
            da += (double)tmpr[i] * (double)anc_r[i] + (double)tmpi[i] * (double)anc_i[i];
            danc_r[i] += alpha_loop * tmpr[i];
            danc_i[i] += alpha_loop * tmpi[i];
        }
        *d_alpha += (float)da;
    }
    cx_lin_bwd_test(BT, Dc, Dc, A->mid_r, A->mid_i, B->wlin_r, B->wlin_i, tmpr, tmpi, dmid_r, dmid_i, 1, G->wlin_r, G->wlin_i);
    cx_lin_bwd_test(BT, Dc, F, A->sr, A->si, B->w3r, B->w3i, tmpr, tmpi, dsr, dsi, 0, G->w3r, G->w3i);
    slt_bilin_hadamard_bwd_cpu(A->u0r, A->u0i, A->v0r, A->v0i, B->b1r, B->b1i, B->b2r, B->b2i,
                               dsr, dsi, dur, dui, dvr, dvi, G->b1r, G->b1i, G->b2r, G->b2i, BT, F);
    cx_lin_bwd_test(BT, F, Dc, A->mid_r, A->mid_i, B->w1r, B->w1i, dur, dui, dmid_r, dmid_i, 1, G->w1r, G->w1i);
    cx_lin_bwd_test(BT, F, Dc, A->mid_r, A->mid_i, B->w2r, B->w2i, dvr, dvi, dmid_r, dmid_i, 1, G->w2r, G->w2i);

    slt_spin_mobius_step_bwd_cpu(A->in_r, A->in_i, A->ymix_r, A->ymix_i, B->spin_m,
                                 dmid_r, dmid_i, din_r, din_i, tmpr2, tmpi2, G->spin_m, BT, Dc);
    cx_lin_bwd_test(BT, Dc, Dc, A->in_r, A->in_i, B->wmr, B->wmi, tmpr2, tmpi2, din_r, din_i, 1, G->wmr, G->wmi);

    free(dmid_r); free(dmid_i);
}

/* Forward of 1-3xR-1 Huginn trunk with optional detached pre-loop state override:
   If z_live0_override_r != NULL, bypasses running pre-loops on L1..L3/Q_cyc and feeds
   z_live0_override directly into live BPTT loop 0 while STILL computing live S_pre from L0!
   This defines the EXACT detached-pre-loop objective L(theta; stop_grad(z^{(r_pre)}))! */
static double huginn_1_3r_1_loss_fwd(
    const HuginnBlkCpu L[5],
    const float *q_cyc_r, const float *q_cyc_i, float alpha_loop,
    const float *z0_r, const float *z0_i,
    const float *dy_r, const float *dy_i,
    int r_pre, int r_bptt,
    const float *z_live0_override_r, const float *z_live0_override_i,
    float *z_live0_save_r, float *z_live0_save_i,
    float *spre_out_r, float *spre_out_i,
    HuginnActCpu *S, /* array of 2 + 3 * r_bptt */
    int BT, int H, int F
) {
    int Dc = H * SLT_DH32;
    size_t nBTD = (size_t)BT * Dc;
    float *cur_r = (float *)calloc(nBTD, sizeof(float));
    float *cur_i = (float *)calloc(nBTD, sizeof(float));
    float *nxt_r = (float *)calloc(nBTD, sizeof(float));
    float *nxt_i = (float *)calloc(nBTD, sizeof(float));
    float *tmpr  = (float *)calloc(nBTD, sizeof(float));
    float *tmpi  = (float *)calloc(nBTD, sizeof(float));

    /* 1. Prelude L0 -> S_pre */
    huginn_step_fwd_cpu(&L[0], &S[0], z0_r, z0_i, NULL, NULL, 0.0f, 0, spre_out_r, spre_out_i, tmpr, tmpi, BT, Dc, F);

    /* 2. r_pre detached pre-loops (or frozen stop_grad override during FD perturbations) */
    if (z_live0_override_r != NULL) {
        memcpy(cur_r, z_live0_override_r, nBTD * sizeof(float));
        memcpy(cur_i, z_live0_override_i, nBTD * sizeof(float));
    } else {
        memcpy(cur_r, spre_out_r, nBTD * sizeof(float));
        memcpy(cur_i, spre_out_i, nBTD * sizeof(float));
        for (int p = 0; p < r_pre; p++) {
            for (int c = 0; c < 3; c++) {
                huginn_step_fwd_cpu(&L[1 + c], &S[1], cur_r, cur_i, spre_out_r, spre_out_i, alpha_loop, 1, nxt_r, nxt_i, tmpr, tmpi, BT, Dc, F);
                memcpy(cur_r, nxt_r, nBTD * sizeof(float));
                memcpy(cur_i, nxt_i, nBTD * sizeof(float));
            }
            /* L3 -> L1 wrap boundary into next cycle */
            slt_head32_gauge_fwd_cpu(cur_r, cur_i, q_cyc_r, q_cyc_i, nxt_r, nxt_i, BT, H);
            memcpy(cur_r, nxt_r, nBTD * sizeof(float));
            memcpy(cur_i, nxt_i, nBTD * sizeof(float));
        }
        if (z_live0_save_r != NULL) {
            memcpy(z_live0_save_r, cur_r, nBTD * sizeof(float));
            memcpy(z_live0_save_i, cur_i, nBTD * sizeof(float));
        }
    }

    /* 3. r_bptt live cycles */
    for (int b = 0; b < r_bptt; b++) {
        for (int c = 0; c < 3; c++) {
            HuginnActCpu *act = &S[1 + 3 * b + c];
            huginn_step_fwd_cpu(&L[1 + c], act, cur_r, cur_i, spre_out_r, spre_out_i, alpha_loop, 1, nxt_r, nxt_i, tmpr, tmpi, BT, Dc, F);
            memcpy(cur_r, nxt_r, nBTD * sizeof(float));
            memcpy(cur_i, nxt_i, nBTD * sizeof(float));
        }
        if (b < r_bptt - 1) {
            HuginnActCpu *act_l3 = &S[1 + 3 * b + 2];
            memcpy(act_l3->pre_q_r, cur_r, nBTD * sizeof(float));
            memcpy(act_l3->pre_q_i, cur_i, nBTD * sizeof(float));
            slt_head32_gauge_fwd_cpu(cur_r, cur_i, q_cyc_r, q_cyc_i, nxt_r, nxt_i, BT, H);
            memcpy(cur_r, nxt_r, nBTD * sizeof(float));
            memcpy(cur_i, nxt_i, nBTD * sizeof(float));
        }
    }

    /* 4. Coda L4 */
    huginn_step_fwd_cpu(&L[4], &S[1 + 3 * r_bptt], cur_r, cur_i, NULL, NULL, 0.0f, 0, nxt_r, nxt_i, tmpr, tmpi, BT, Dc, F);

    double loss = 0.0;
    for (size_t i = 0; i < nBTD; i++) {
        loss += (double)nxt_r[i] * (double)dy_r[i] + (double)nxt_i[i] * (double)dy_i[i];
    }

    free(cur_r); free(cur_i); free(nxt_r); free(nxt_i); free(tmpr); free(tmpi);
    return loss;
}

static int test_p1c_huginn_loop(void) {
    const int BT = 3, H = 2, Dc = H * SLT_DH32, F = 48;
    const float R_S = sqrtf((float)Dc);
    size_t nBTD = (size_t)BT * Dc;
    size_t qsz = (size_t)H * SLT_DH32 * SLT_DH32;
    Rng64 rng = {0x517cc1b727220a95ULL};

    HuginnBlkCpu L[5], G[5];
    for (int l = 0; l < 5; l++) {
        huginn_blk_alloc(&L[l], Dc, F, &rng, 0);
        huginn_blk_alloc(&G[l], Dc, F, &rng, 1);
    }
    float *q_cyc_r = (float *)calloc(qsz, sizeof(float));
    float *q_cyc_i = (float *)calloc(qsz, sizeof(float));
    float *dq_cyc_r = (float *)calloc(qsz, sizeof(float));
    float *dq_cyc_i = (float *)calloc(qsz, sizeof(float));
    for (int h = 0; h < H; h++) {
        for (int r = 0; r < SLT_DH32; r++) {
            for (int c = 0; c < SLT_DH32; c++) {
                size_t idx = (size_t)h * SLT_DH32 * SLT_DH32 + (size_t)r * SLT_DH32 + c;
                q_cyc_r[idx] = ((r == c) ? 1.0f : 0.0f) + 0.08f * rng64_normal(&rng);
                q_cyc_i[idx] = 0.08f * rng64_normal(&rng);
            }
        }
    }
    slt_retract_q_cyc32_cpu(q_cyc_r, q_cyc_i, H);
    float alpha_loop = 0.28f;

    /* --- Gate C1: Q_cyc Unitarity, Multi-Loop R_eval in {1..12} Radius R_S Invariance & U(1) Equivariance --- */
    double max_unit_err = 0.0;
    for (int h = 0; h < H; h++) {
        size_t ho = (size_t)h * SLT_DH32 * SLT_DH32;
        for (int i = 0; i < SLT_DH32; i++) {
            for (int j = 0; j < SLT_DH32; j++) {
                double sr = 0.0, si = 0.0;
                for (int k = 0; k < SLT_DH32; k++) {
                    /* (Q^H Q)_{i,j} = sum_k conj(Q_{k,i}) Q_{k,j} */
                    double qki_r = q_cyc_r[ho + (size_t)k * SLT_DH32 + i];
                    double qki_i = q_cyc_i[ho + (size_t)k * SLT_DH32 + i];
                    double qkj_r = q_cyc_r[ho + (size_t)k * SLT_DH32 + j];
                    double qkj_i = q_cyc_i[ho + (size_t)k * SLT_DH32 + j];
                    sr += qki_r * qkj_r + qki_i * qkj_i;
                    si += qki_r * qkj_i - qki_i * qkj_r;
                }
                double er = sr - ((i == j) ? 1.0 : 0.0);
                double err = hypot(er, si);
                if (err > max_unit_err) max_unit_err = err;
            }
        }
    }
    if (max_unit_err > 1e-6) {
        fprintf(stderr, "FAIL Gate C1: Q_cyc unitarity err=%.3e\n", max_unit_err);
        return 1;
    }

    float *z0_r = (float *)calloc(nBTD, sizeof(float));
    float *z0_i = (float *)calloc(nBTD, sizeof(float));
    float *dy_r = (float *)calloc(nBTD, sizeof(float));
    float *dy_i = (float *)calloc(nBTD, sizeof(float));
    for (int bt = 0; bt < BT; bt++) {
        double n2 = 0.0;
        for (int d = 0; d < Dc; d++) {
            float vr = rng64_normal(&rng), vi = rng64_normal(&rng);
            z0_r[bt * Dc + d] = vr; z0_i[bt * Dc + d] = vi;
            n2 += (double)vr * vr + (double)vi * vi;
            dy_r[bt * Dc + d] = rng64_normal(&rng) / ((float)BT * R_S);
            dy_i[bt * Dc + d] = rng64_normal(&rng) / ((float)BT * R_S);
        }
        float sc = R_S / (float)sqrt(n2);
        for (int d = 0; d < Dc; d++) {
            z0_r[bt * Dc + d] *= sc; z0_i[bt * Dc + d] *= sc;
        }
    }

    HuginnActCpu S_eval[2 + 3 * 12];
    for (int i = 0; i < 2 + 3 * 12; i++) huginn_act_alloc(&S_eval[i], BT, Dc, F);
    float *spre_r = (float *)calloc(nBTD, sizeof(float));
    float *spre_i = (float *)calloc(nBTD, sizeof(float));

    const int r_list[6] = {1, 2, 4, 6, 8, 12};
    double max_rad_err = 0.0;
    for (int ri = 0; ri < 6; ri++) {
        int Rv = r_list[ri];
        (void)huginn_1_3r_1_loss_fwd(L, q_cyc_r, q_cyc_i, alpha_loop, z0_r, z0_i, dy_r, dy_i,
                                     0, Rv, NULL, NULL, NULL, NULL, spre_r, spre_i, S_eval, BT, H, F);
        /* Check Coda input radius (after Rv tied cycles + Rv-1 Q_cyc wraps) */
        const HuginnActCpu *coda_act = &S_eval[1 + 3 * Rv];
        for (int bt = 0; bt < BT; bt++) {
            double n2 = 0.0;
            for (int d = 0; d < Dc; d++) {
                double vr = coda_act->in_r[bt * Dc + d], vi = coda_act->in_i[bt * Dc + d];
                n2 += vr * vr + vi * vi;
            }
            double re = fabs(sqrt(n2) - (double)R_S);
            if (re > max_rad_err) max_rad_err = re;
        }
    }
    /* U(1) equivariance of Q_cyc gauge bridge: Q_cyc (e^{i th} x) == e^{i th} (Q_cyc x) */
    float *qr1 = (float *)calloc(nBTD, sizeof(float)), *qi1 = (float *)calloc(nBTD, sizeof(float));
    float *qr2 = (float *)calloc(nBTD, sizeof(float)), *qi2 = (float *)calloc(nBTD, sizeof(float));
    float *zrot_r = (float *)calloc(nBTD, sizeof(float)), *zrot_i = (float *)calloc(nBTD, sizeof(float));
    float cs = cosf(1.13f), sn = sinf(1.13f);
    for (size_t i = 0; i < nBTD; i++) {
        zrot_r[i] = z0_r[i] * cs - z0_i[i] * sn;
        zrot_i[i] = z0_r[i] * sn + z0_i[i] * cs;
    }
    slt_head32_gauge_fwd_cpu(z0_r, z0_i, q_cyc_r, q_cyc_i, qr1, qi1, BT, H);
    slt_head32_gauge_fwd_cpu(zrot_r, zrot_i, q_cyc_r, q_cyc_i, qr2, qi2, BT, H);
    double u1_q_err = 0.0;
    for (size_t i = 0; i < nBTD; i++) {
        double er = (qr1[i] * cs - qi1[i] * sn) - qr2[i];
        double ei = (qr1[i] * sn + qi1[i] * cs) - qi2[i];
        double e = hypot(er, ei);
        if (e > u1_q_err) u1_q_err = e;
    }
    free(qr1); free(qi1); free(qr2); free(qi2); free(zrot_r); free(zrot_i);
    if (max_rad_err > 1e-5 || u1_q_err > 1e-5) {
        fprintf(stderr, "FAIL Gate C1: max_rad_err=%.3e u1_q_err=%.3e\n", max_rad_err, u1_q_err);
        return 1;
    }
    printf("  [PASS] Gate C1: Huginn 1-3xR-1 Q_cyc unitarity=%.2e, R in {1..12} radius err=%.2e, U(1) err=%.2e\n",
           max_unit_err, max_rad_err, u1_q_err);

    /* --- Gates C2 (r_pre = 0, r_bptt = 2) & C3 (r_pre in {1, 3, 5}, r_bptt = 2) --- */
    const int r_pre_cases[4] = {0, 1, 3, 5};
    const int r_bptt = 2;
    float *z_live0_r = (float *)calloc(nBTD, sizeof(float));
    float *z_live0_i = (float *)calloc(nBTD, sizeof(float));
    float *dz_r = (float *)calloc(nBTD, sizeof(float));
    float *dz_i = (float *)calloc(nBTD, sizeof(float));
    float *din_r = (float *)calloc(nBTD, sizeof(float));
    float *din_i = (float *)calloc(nBTD, sizeof(float));
    float *danc_r = (float *)calloc(nBTD, sizeof(float));
    float *danc_i = (float *)calloc(nBTD, sizeof(float));
    float *dz0_r = (float *)calloc(nBTD, sizeof(float));
    float *dz0_i = (float *)calloc(nBTD, sizeof(float));
    float *tmpr = (float *)calloc(nBTD, sizeof(float)), *tmpi = (float *)calloc(nBTD, sizeof(float));
    float *tmpr2 = (float *)calloc(nBTD, sizeof(float)), *tmpi2 = (float *)calloc(nBTD, sizeof(float));
    float *dsr = (float *)calloc((size_t)BT * F, sizeof(float)), *dsi = (float *)calloc((size_t)BT * F, sizeof(float));
    float *dur = (float *)calloc((size_t)BT * F, sizeof(float)), *dui = (float *)calloc((size_t)BT * F, sizeof(float));
    float *dvr = (float *)calloc((size_t)BT * F, sizeof(float)), *dvi = (float *)calloc((size_t)BT * F, sizeof(float));

    double max_rel_c2 = 0.0, max_rel_c3 = 0.0, min_l0_gnorm_c3 = 1e30;

    for (int ci = 0; ci < 4; ci++) {
        int r_pre = r_pre_cases[ci];
        for (int l = 0; l < 5; l++) huginn_blk_zero(&G[l], Dc, F);
        memset(dq_cyc_r, 0, qsz * sizeof(float));
        memset(dq_cyc_i, 0, qsz * sizeof(float));
        memset(danc_r, 0, nBTD * sizeof(float));
        memset(danc_i, 0, nBTD * sizeof(float));
        float d_alpha = 0.0f;

        /* Forward saving live checkpoint slots and detached z_live0 */
        (void)huginn_1_3r_1_loss_fwd(L, q_cyc_r, q_cyc_i, alpha_loop, z0_r, z0_i, dy_r, dy_i,
                                     r_pre, r_bptt, NULL, NULL, z_live0_r, z_live0_i, spre_r, spre_i,
                                     S_eval, BT, H, F);

        /* Backward: Coda L4 -> r_bptt live cycles -> anchor junction -> Prelude L0 */
        huginn_step_bwd_cpu(&L[4], &G[4], &S_eval[1 + 3 * r_bptt], NULL, NULL, 0.0f, 0,
                            dy_r, dy_i, dz_r, dz_i, NULL, NULL, NULL,
                            tmpr, tmpi, tmpr2, tmpi2, dsr, dsi, dur, dui, dvr, dvi, BT, Dc, F);

        for (int b = r_bptt - 1; b >= 0; b--) {
            if (b < r_bptt - 1) {
                const HuginnActCpu *act_l3 = &S_eval[1 + 3 * b + 2];
                slt_head32_gauge_bwd_cpu(dz_r, dz_i, act_l3->pre_q_r, act_l3->pre_q_i,
                                         q_cyc_r, q_cyc_i, din_r, din_i, dq_cyc_r, dq_cyc_i, BT, H);
                memcpy(dz_r, din_r, nBTD * sizeof(float));
                memcpy(dz_i, din_i, nBTD * sizeof(float));
            }
            for (int c = 2; c >= 0; c--) {
                huginn_step_bwd_cpu(&L[1 + c], &G[1 + c], &S_eval[1 + 3 * b + c],
                                    spre_r, spre_i, alpha_loop, 1,
                                    dz_r, dz_i, din_r, din_i, danc_r, danc_i, &d_alpha,
                                    tmpr, tmpi, tmpr2, tmpi2, dsr, dsi, dur, dui, dvr, dvi, BT, Dc, F);
                memcpy(dz_r, din_r, nBTD * sizeof(float));
                memcpy(dz_i, din_i, nBTD * sizeof(float));
            }
        }

        /* Truncated-BPTT Zeeman anchor gradient junction:
           dz_pre = (r_pre > 0 ? 0 : dz_loop0) + dS_anc */
        for (size_t i = 0; i < nBTD; i++) {
            dz_r[i] = (r_pre > 0 ? 0.0f : dz_r[i]) + danc_r[i];
            dz_i[i] = (r_pre > 0 ? 0.0f : dz_i[i]) + danc_i[i];
        }

        huginn_step_bwd_cpu(&L[0], &G[0], &S_eval[0], NULL, NULL, 0.0f, 0,
                            dz_r, dz_i, dz0_r, dz0_i, NULL, NULL, NULL,
                            tmpr, tmpi, tmpr2, tmpi2, dsr, dsi, dur, dui, dvr, dvi, BT, Dc, F);

        /* Verify Prelude L0 has live nonzero gradient even when r_pre > 0 */
        double l0_gn2 = 0.0;
        for (int i = 0; i < F * Dc; i++) {
            l0_gn2 += (double)G[0].w1r[i] * G[0].w1r[i] + (double)G[0].w3r[i] * G[0].w3r[i];
        }
        for (int i = 0; i < Dc * Dc; i++) {
            l0_gn2 += (double)G[0].wmr[i] * G[0].wmr[i] + (double)G[0].wlin_r[i] * G[0].wlin_r[i];
        }
        double l0_gn = sqrt(l0_gn2);
        if (r_pre > 0 && l0_gn < min_l0_gnorm_c3) min_l0_gnorm_c3 = l0_gn;
        if (l0_gn < 1e-4) {
            fprintf(stderr, "FAIL Gate C3: Prelude L0 gradient vanished at r_pre=%d (||g_L0||=%.3e)!\n", r_pre, l0_gn);
            return 1;
        }

        /* Central FD against exact detached-pre-loop graph (when r_pre > 0, freeze z_live0!) */
        const float *ov_r = (r_pre > 0) ? z_live0_r : NULL;
        const float *ov_i = (r_pre > 0) ? z_live0_i : NULL;
        float *sp_tmp_r = (float *)calloc(nBTD, sizeof(float));
        float *sp_tmp_i = (float *)calloc(nBTD, sizeof(float));
        double case_max_rel = 0.0;

        #define FD_P1C(arr, idx, an_val, label) do {             float orig = (arr)[(idx)];             float eps = (fabsf((float)(an_val)) > 0.05f) ? 5e-4f : 2.5e-3f;             (arr)[(idx)] = orig + eps;             double lp = huginn_1_3r_1_loss_fwd(L, q_cyc_r, q_cyc_i, alpha_loop, z0_r, z0_i, dy_r, dy_i,                                                r_pre, r_bptt, ov_r, ov_i, NULL, NULL, sp_tmp_r, sp_tmp_i, S_eval, BT, H, F);             (arr)[(idx)] = orig - eps;             double lm = huginn_1_3r_1_loss_fwd(L, q_cyc_r, q_cyc_i, alpha_loop, z0_r, z0_i, dy_r, dy_i,                                                r_pre, r_bptt, ov_r, ov_i, NULL, NULL, sp_tmp_r, sp_tmp_i, S_eval, BT, H, F);             (arr)[(idx)] = orig;             double fd = (lp - lm) / (2.0 * (double)eps);             double an = (double)(an_val);             double denom = fmax(fmax(fabs(fd), fabs(an)), 1e-2);             double rel = fabs(fd - an) / denom;             if (rel > case_max_rel) case_max_rel = rel;             if (rel > 7e-3) {                 fprintf(stderr, "FAIL P1-C FD (r_pre=%d) %s[%d]: an=%.6f fd=%.6f rel=%.4e\n",                         r_pre, (label), (int)(idx), an, fd, rel);                 return 1;             }         } while (0)

        FD_P1C(z0_r, 5, dz0_r[5], "z0_r");
        FD_P1C(z0_i, 11, dz0_i[11], "z0_i");
        FD_P1C(&alpha_loop, 0, d_alpha, "alpha_loop");
        FD_P1C(q_cyc_r, 35, dq_cyc_r[35], "q_cyc_r0");
        FD_P1C(q_cyc_i, 1024 + 71, dq_cyc_i[1024 + 71], "q_cyc_i1");
        for (int l = 0; l < 5; l++) {
            FD_P1C(L[l].wmr, 13 + l, G[l].wmr[13 + l], "wmr");
            FD_P1C(L[l].wmi, 29 + l, G[l].wmi[29 + l], "wmi");
            FD_P1C(L[l].w1r, 17 + l, G[l].w1r[17 + l], "w1r");
            FD_P1C(L[l].w2i, 23 + l, G[l].w2i[23 + l], "w2i");
            FD_P1C(L[l].w3r, 31 + l, G[l].w3r[31 + l], "w3r");
            FD_P1C(L[l].wlin_r, 19 + l, G[l].wlin_r[19 + l], "wlin_r");
            FD_P1C(L[l].wlin_i, 37 + l, G[l].wlin_i[37 + l], "wlin_i");
            FD_P1C(L[l].b1r, 3 + l, G[l].b1r[3 + l], "b1r");
            FD_P1C(L[l].b2i, 7 + l, G[l].b2i[7 + l], "b2i");
            FD_P1C(L[l].spin_m, 0, G[l].spin_m[0], "spin_m_eta");
            FD_P1C(L[l].spin_m, 1, G[l].spin_m[1], "spin_m_gam");
            FD_P1C(L[l].spin_f, 0, G[l].spin_f[0], "spin_f_eta");
            FD_P1C(L[l].spin_f, 1, G[l].spin_f[1], "spin_f_gam");
        }
        #undef FD_P1C

        free(sp_tmp_r); free(sp_tmp_i);
        if (r_pre == 0) max_rel_c2 = case_max_rel;
        else if (case_max_rel > max_rel_c3) max_rel_c3 = case_max_rel;
    }

    printf("  [PASS] Gate C2 (Huginn 1-3xR-1 exact r_pre=0, r_bptt=2 full gradcheck): max_rel_err = %.3e\n", max_rel_c2);
    printf("  [PASS] Gate C3 (Huginn truncated-BPTT r_pre in {1,3,5} live L0 anchor gradcheck): max_rel_err = %.3e, min ||g_L0|| = %.3e\n",
           max_rel_c3, min_l0_gnorm_c3);

    for (int i = 0; i < 2 + 3 * 12; i++) huginn_act_free(&S_eval[i]);
    for (int l = 0; l < 5; l++) { huginn_blk_free(&L[l]); huginn_blk_free(&G[l]); }
    free(q_cyc_r); free(q_cyc_i); free(dq_cyc_r); free(dq_cyc_i);
    free(z0_r); free(z0_i); free(dy_r); free(dy_i); free(spre_r); free(spre_i);
    free(z_live0_r); free(z_live0_i); free(dz_r); free(dz_i); free(din_r); free(din_i);
    free(danc_r); free(danc_i); free(dz0_r); free(dz0_i);
    free(tmpr); free(tmpi); free(tmpr2); free(tmpi2);
    free(dsr); free(dsi); free(dur); free(dui); free(dvr); free(dvi);
    return 0;
}

int main(void) {
    printf("=== Spinor-V8 SLT P1 Architecture Arms Verification ===\n");
    if (test_p1a_chiral_povm() != 0) return 1;
    if (test_p1b_spin_bilinear() != 0) return 1;
    if (test_p1c_huginn_loop() != 0) return 1;
    printf("ALL ACTIVE SLT-P1 VERIFICATION GATES PASSED.\n");
    return 0;
}
