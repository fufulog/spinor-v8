/* slt_p1.h: Spinor Loop Transformer P1 Architecture Mechanisms (Pure-C11 CPU Reference & Helpers).
 *
 * Implements bit-structure-matched CPU FP32/FP64 forward & analytical backward kernels for:
 *   - P1-A: Chiral-Pair 2:1 GQA (k_{2d+1} = i k_{2d}, v_{2d+1} = i v_{2d}) vs. Naive 2:1 GQA
 *           coupled via 2x2 Hermitian Born-Lowdin SU(2) POVM matrix Softmax (Eqs. 5.9-5.13)
 *           with C^2 Pauli-radius ceiling (R0 = 3.0, W = 1.0, R_max = 4.0, Remark 3)
 *           and exact 2-line Pauli closed-form backward Sylvester solver S_i X_i + X_i S_i = R_i.
 */
#ifndef SLT_P1_H
#define SLT_P1_H

#include <math.h>
#include <stddef.h>
#include <string.h>

#define SLT_DH32 32
#define SLT_PAU_R0 3.0
#define SLT_PAU_W  1.0

static inline double slt_softplus_d(double x) {
    return (x > 20.0) ? x : log1p(exp(x));
}

static inline double slt_sigmoid_d(double x) {
    return 1.0 / (1.0 + exp(-x));
}

static inline double slt_sinch_d(double r) {
    double r2 = r * r;
    if (r2 < 1e-4) return 1.0 + r2 * (1.0 / 6.0 + r2 * (1.0 / 120.0));
    return sinh(r) / r;
}

/* (cosh(r) - sinh(r)/r) / r^2, globally C^inf across r = 0 */
static inline double slt_psih_d(double r) {
    double r2 = r * r;
    if (r2 < 1e-4) return (1.0 / 3.0) + r2 * ((1.0 / 30.0) + r2 * (1.0 / 840.0));
    double shc = sinh(r) / r;
    return (cosh(r) - shc) / r2;
}

/* 2x2 Hermitian matrix M = [[m11, m12r + i m12i], [m12r - i m12i, m22]] */
typedef struct {
    double m11, m22, m12r, m12i;
} SltHerm2;

/* Exact closed-form S = Z^{-1/2} for Z in Herm_+(2) (Eq. 5.10) */
static inline SltHerm2 slt_herm2_inv_sqrt(SltHerm2 Z) {
    double det = Z.m11 * Z.m22 - (Z.m12r * Z.m12r + Z.m12i * Z.m12i);
    if (det < 1e-30) det = 1e-30;
    double d = sqrt(det);
    double tr = Z.m11 + Z.m22;
    double s = sqrt(fmax(tr + 2.0 * d, 1e-30));
    double inv = 1.0 / (d * s);
    SltHerm2 S;
    S.m11  =  (Z.m22 + d) * inv;
    S.m22  =  (Z.m11 + d) * inv;
    S.m12r = -Z.m12r * inv;
    S.m12i = -Z.m12i * inv;
    return S;
}

/* Congruence sandwich S * M * S in Herm(2) for S, M in Herm(2) */
static inline SltHerm2 slt_herm2_sandwich(SltHerm2 S, SltHerm2 M) {
    /* First P = M * S (general 2x2 complex) */
    double p11r = M.m11 * S.m11 + M.m12r * S.m12r + M.m12i * S.m12i;
    double p11i = M.m12i * S.m12r - M.m12r * S.m12i; /* 0 when M=S, nonzero in general! */
    /* Wait: M_12 * S_21 = (m12r + i m12i)*(s12r - i s12i) -> re = m12r*s12r + m12i*s12i, im = m12i*s12r - m12r*s12i */
    double p12r = M.m11 * S.m12r + M.m12r * S.m22;
    double p12i = M.m11 * S.m12i + M.m12i * S.m22;
    double p21r = M.m12r * S.m11 + M.m22 * S.m12r;
    double p21i = -M.m12i * S.m11 - M.m22 * S.m12i;
    double p22r = (M.m12r * S.m12r + M.m12i * S.m12i) + M.m22 * S.m22;
    double p22i = (M.m12r * S.m12i - M.m12i * S.m12r);

    /* Out = S * P (Hermitian by construction) */
    SltHerm2 O;
    O.m11  = (S.m11 * p11r) + (S.m12r * p21r - S.m12i * p21i);
    O.m22  = (S.m12r * p12r + S.m12i * p12i) + (S.m22 * p22r);
    O.m12r = (S.m11 * p12r) + (S.m12r * p22r - S.m12i * p22i);
    O.m12i = (S.m11 * p12i) + (S.m12r * p22i + S.m12i * p22r);
    (void)p11i;
    return O;
}

/* Symmetric triple product R = W * S * A + A * S * W in Herm(2) */
static inline SltHerm2 slt_herm2_sym_triple(SltHerm2 W, SltHerm2 S, SltHerm2 A) {
    /* First Q = S * A (2x2 complex) */
    double q11r = S.m11 * A.m11 + S.m12r * A.m12r + S.m12i * A.m12i;
    double q11i = S.m12i * A.m12r - S.m12r * A.m12i;
    double q12r = S.m11 * A.m12r + S.m12r * A.m22;
    double q12i = S.m11 * A.m12i + S.m12i * A.m22;
    double q21r = S.m12r * A.m11 + S.m22 * A.m12r;
    double q21i = -S.m12i * A.m11 - S.m22 * A.m12i;
    double q22r = (S.m12r * A.m12r + S.m12i * A.m12i) + S.m22 * A.m22;
    double q22i = (S.m12r * A.m12i - S.m12i * A.m12r);

    /* T = W * Q; then R = T + T^H */
    double t11r = W.m11 * q11r + (W.m12r * q21r - W.m12i * q21i);
    double t22r = (W.m12r * q12r + W.m12i * q12i) + W.m22 * q22r;
    double t12r = W.m11 * q12r + (W.m12r * q22r - W.m12i * q22i);
    double t12i = W.m11 * q12i + (W.m12r * q22i + W.m12i * q22r);
    double t21r = (W.m12r * q11r + W.m12i * q11i) + W.m22 * q21r;
    double t21i = (W.m12r * q11i - W.m12i * q11r) + W.m22 * q21i;

    SltHerm2 R;
    R.m11  = 2.0 * t11r;
    R.m22  = 2.0 * t22r;
    R.m12r = t12r + t21r;
    R.m12i = t12i - t21i;
    return R;
}

/* Exact 2-line Pauli closed-form solution X in Herm(2) to S X + X S = R (S in Herm_+(2)) */
static inline SltHerm2 slt_herm2_sylvester(SltHerm2 S, SltHerm2 R) {
    /* M = tau*I + x*sigma_1 + y*sigma_2 + z*sigma_3  <=>  m12 = x - i*y */
    double tS = 0.5 * (S.m11 + S.m22);
    double sx = S.m12r, sy = -S.m12i, sz = 0.5 * (S.m11 - S.m22);
    double detS = fmax(tS * tS - (sx * sx + sy * sy + sz * sz), 1e-30);

    double tR = 0.5 * (R.m11 + R.m22);
    double rx = R.m12r, ry = -R.m12i, rz = 0.5 * (R.m11 - R.m22);

    double s_dot_r = sx * rx + sy * ry + sz * rz;
    double tX = (tS * tR - s_dot_r) / (2.0 * detS);
    double inv2tS = 1.0 / fmax(2.0 * tS, 1e-30);
    double xx = (rx - 2.0 * tX * sx) * inv2tS;
    double xy = (ry - 2.0 * tX * sy) * inv2tS;
    double xz = (rz - 2.0 * tX * sz) * inv2tS;

    SltHerm2 X;
    X.m11  = tX + xz;
    X.m22  = tX - xz;
    X.m12r = xx;
    X.m12i = -xy;
    return X;
}

/* Expand H_kv baseband heads -> H = 2 * H_kv heads:
 * chiral == 0 (Naive 2:1 GQA):  out_{2d} = kv_d,  out_{2d+1} = kv_d
 * chiral == 1 (Chiral 2:1 GQA): out_{2d} = kv_d,  out_{2d+1} = i * kv_d = (-kvi, +kvr)
 */
static inline void slt_gqa2_expand_fwd_cpu(
    const float *kvr, const float *kvi, float *outr, float *outi,
    int BT, int H_kv, int chiral
) {
    int Dc = 2 * H_kv * SLT_DH32;
    int D_kv = H_kv * SLT_DH32;
    for (int bt = 0; bt < BT; bt++) {
        for (int d = 0; d < H_kv; d++) {
            for (int c = 0; c < SLT_DH32; c++) {
                int src = bt * D_kv + d * SLT_DH32 + c;
                int dst0 = bt * Dc + (2 * d) * SLT_DH32 + c;
                int dst1 = dst0 + SLT_DH32;
                float vr = kvr[src], vi = kvi[src];
                outr[dst0] = vr; outi[dst0] = vi;
                if (chiral) {
                    outr[dst1] = -vi; outi[dst1] = vr;
                } else {
                    outr[dst1] = vr;  outi[dst1] = vi;
                }
            }
        }
    }
}

static inline void slt_gqa2_reduce_bwd_cpu(
    const float *d_full_r, const float *d_full_i, float *d_kvr, float *d_kvi,
    int BT, int H_kv, int chiral
) {
    int Dc = 2 * H_kv * SLT_DH32;
    int D_kv = H_kv * SLT_DH32;
    for (int bt = 0; bt < BT; bt++) {
        for (int d = 0; d < H_kv; d++) {
            for (int c = 0; c < SLT_DH32; c++) {
                int dst = bt * D_kv + d * SLT_DH32 + c;
                int src0 = bt * Dc + (2 * d) * SLT_DH32 + c;
                int src1 = src0 + SLT_DH32;
                float g0r = d_full_r[src0], g0i = d_full_i[src0];
                float g1r = d_full_r[src1], g1i = d_full_i[src1];
                if (chiral) {
                    d_kvr[dst] = g0r + g1i;
                    d_kvi[dst] = g0i - g1r;
                } else {
                    d_kvr[dst] = g0r + g1r;
                    d_kvi[dst] = g0i + g1i;
                }
            }
        }
    }
}

/* Forward 2x2 Born-Lowdin SU(2) POVM Local Boltzmann Attention (CPU reference, double accum) */
static inline void slt_povm_boltz32_fwd_cpu(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,      /* optional (B, T, H_kv) doublet cumulative decay */
    const float *raw_beta,   /* (H) */
    const float *raw_gamma,  /* (H_kv) */
    const float *gain,       /* (H) */
    const float *raw_sink,   /* optional (H) */
    const float *kappa_x,    /* (H_kv) */
    const float *kappa_y,    /* (H_kv) */
    float *yr, float *yi,    /* ADDS onto yr, yi (B, T, H * 32) */
    float *loc_yr, float *loc_yi,
    float *povm_st,          /* (B, T, H_kv, 5): [m_i, S11, S22, S12r, S12i] */
    int B, int T, int H, int loc_w
) {
    int H_kv = H / 2;
    int Dc = H * SLT_DH32;
    for (int b = 0; b < B; b++) {
        for (int d = 0; d < H_kv; d++) {
            int h1 = 2 * d, h2 = 2 * d + 1;
            double beta1 = slt_softplus_d(raw_beta[h1]);
            double beta2 = slt_softplus_d(raw_beta[h2]);
            double beta12 = sqrt(beta1 * beta2);
            double gamma = 0.05 * slt_softplus_d(raw_gamma[d]);
            double gn1 = gain[h1], gn2 = gain[h2];
            double kx = kappa_x[d], ky = kappa_y[d];

            for (int t = 0; t < T; t++) {
                int j_min = (t - loc_w + 1 > 0) ? (t - loc_w + 1) : 0;
                int off_t1 = (b * T + t) * Dc + h1 * SLT_DH32;
                int off_t2 = (b * T + t) * Dc + h2 * SLT_DH32;
                double G_t = G_cum ? G_cum[(b * T + t) * H_kv + d] : 0.0;

                double m_val = raw_sink ? fmax((double)raw_sink[h1], (double)raw_sink[h2]) : -1e30;
                SltHerm2 Z = {0.0, 0.0, 0.0, 0.0};
                if (raw_sink) {
                    Z.m11 = exp((double)raw_sink[h1] - m_val);
                    Z.m22 = exp((double)raw_sink[h2] - m_val);
                }
                double M11_1r[SLT_DH32] = {0}, M11_1i[SLT_DH32] = {0};
                double M11_2r[SLT_DH32] = {0}, M11_2i[SLT_DH32] = {0};
                double M22_1r[SLT_DH32] = {0}, M22_1i[SLT_DH32] = {0};
                double M22_2r[SLT_DH32] = {0}, M22_2i[SLT_DH32] = {0};
                double Mxr_1r[SLT_DH32] = {0}, Mxr_1i[SLT_DH32] = {0};
                double Mxr_2r[SLT_DH32] = {0}, Mxr_2i[SLT_DH32] = {0};
                double Mxi_1r[SLT_DH32] = {0}, Mxi_1i[SLT_DH32] = {0};
                double Mxi_2r[SLT_DH32] = {0}, Mxi_2i[SLT_DH32] = {0};

                for (int j = j_min; j <= t; j++) {
                    int off_j1 = (b * T + j) * Dc + h1 * SLT_DH32;
                    int off_j2 = (b * T + j) * Dc + h2 * SLT_DH32;
                    double s11 = 0.0, s22 = 0.0, c12 = 0.0, c21 = 0.0;
                    for (int c = 0; c < SLT_DH32; c++) {
                        double q1r = qrr[off_t1 + c], q1i = qri[off_t1 + c];
                        double q2r = qrr[off_t2 + c], q2i = qri[off_t2 + c];
                        double k1r = krr[off_j1 + c], k1i = kri[off_j1 + c];
                        double k2r = krr[off_j2 + c], k2i = kri[off_j2 + c];
                        s11 += q1r * k1r + q1i * k1i;
                        s22 += q2r * k2r + q2i * k2i;
                        c12 += q1r * k2r + q1i * k2i;
                        c21 += q2r * k1r + q2i * k1i;
                    }
                    double pen = G_cum ? (G_t - G_cum[(b * T + j) * H_kv + d]) : (gamma * (double)(t - j));
                    double l11 = beta1 * s11, l22 = beta2 * s22;
                    double h0 = 0.5 * (l11 + l22) - pen;
                    double hx = 0.5 * beta12 * kx * (c12 + c21);
                    double hy = 0.5 * beta12 * ky * (c12 - c21);
                    double hz = 0.5 * (l11 - l22);
                    double rh = sqrt(hx * hx + hy * hy + hz * hz);
                    double r_til = rh, xi_sc = 1.0;
                    if (rh > SLT_PAU_R0) {
                        r_til = SLT_PAU_R0 + SLT_PAU_W * tanh((rh - SLT_PAU_R0) / SLT_PAU_W);
                        xi_sc = r_til / rh;
                    }
                    double thx = xi_sc * hx, thy = xi_sc * hy, thz = xi_sc * hz;

                    double mu_ij = h0 + r_til;
                    double m_new = fmax(m_val, mu_ij);
                    double e_old = exp(m_val - m_new);
                    double e0 = exp(h0 - m_new);
                    double ch = cosh(r_til), shc = slt_sinch_d(r_til);
                    double w11  = e0 * (ch + shc * thz);
                    double w22  = e0 * (ch - shc * thz);
                    double w12r = e0 * shc * thx;
                    double w12i = -e0 * shc * thy;

                    Z.m11  = Z.m11  * e_old + w11;
                    Z.m22  = Z.m22  * e_old + w22;
                    Z.m12r = Z.m12r * e_old + w12r;
                    Z.m12i = Z.m12i * e_old + w12i;

                    for (int c = 0; c < SLT_DH32; c++) {
                        double v1r = vr[off_j1 + c], v1i = vi[off_j1 + c];
                        double v2r = vr[off_j2 + c], v2i = vi[off_j2 + c];
                        M11_1r[c] = M11_1r[c] * e_old + w11  * v1r; M11_1i[c] = M11_1i[c] * e_old + w11  * v1i;
                        M11_2r[c] = M11_2r[c] * e_old + w11  * v2r; M11_2i[c] = M11_2i[c] * e_old + w11  * v2i;
                        M22_1r[c] = M22_1r[c] * e_old + w22  * v1r; M22_1i[c] = M22_1i[c] * e_old + w22  * v1i;
                        M22_2r[c] = M22_2r[c] * e_old + w22  * v2r; M22_2i[c] = M22_2i[c] * e_old + w22  * v2i;
                        Mxr_1r[c] = Mxr_1r[c] * e_old + w12r * v1r; Mxr_1i[c] = Mxr_1i[c] * e_old + w12r * v1i;
                        Mxr_2r[c] = Mxr_2r[c] * e_old + w12r * v2r; Mxr_2i[c] = Mxr_2i[c] * e_old + w12r * v2i;
                        Mxi_1r[c] = Mxi_1r[c] * e_old + w12i * v1r; Mxi_1i[c] = Mxi_1i[c] * e_old + w12i * v1i;
                        Mxi_2r[c] = Mxi_2r[c] * e_old + w12i * v2r; Mxi_2i[c] = Mxi_2i[c] * e_old + w12i * v2i;
                    }
                    m_val = m_new;
                }

                SltHerm2 S = slt_herm2_inv_sqrt(Z);
                if (povm_st) {
                    int pst = ((b * T + t) * H_kv + d) * 5;
                    povm_st[pst + 0] = (float)m_val;
                    povm_st[pst + 1] = (float)S.m11;
                    povm_st[pst + 2] = (float)S.m22;
                    povm_st[pst + 3] = (float)S.m12r;
                    povm_st[pst + 4] = (float)S.m12i;
                }

                for (int c = 0; c < SLT_DH32; c++) {
                    /* sum_j w11 * u1 = S11 * M11_1 + S12 * M11_2 */
                    double wu11_r = S.m11 * M11_1r[c] + (S.m12r * M11_2r[c] - S.m12i * M11_2i[c]);
                    double wu11_i = S.m11 * M11_1i[c] + (S.m12r * M11_2i[c] + S.m12i * M11_2r[c]);
                    /* W12 * V1 = (Mxr_1 - Mxi_1_im) + i(...) where W12 = w12r + i w12i */
                    double w12v1_r = Mxr_1r[c] - Mxi_1i[c], w12v1_i = Mxr_1i[c] + Mxi_1r[c];
                    double w12v2_r = Mxr_2r[c] - Mxi_2i[c], w12v2_i = Mxr_2i[c] + Mxi_2r[c];
                    /* sum_j w12 * u2 = S12^* * (W12*V1) + S22 * (W12*V2) */
                    double wu12_r = (S.m12r * w12v1_r + S.m12i * w12v1_i) + S.m22 * w12v2_r;
                    double wu12_i = (S.m12r * w12v1_i - S.m12i * w12v1_r) + S.m22 * w12v2_i;

                    /* W21 * V1 where W21 = w12^* = w12r - i w12i */
                    double w21v1_r = Mxr_1r[c] + Mxi_1i[c], w21v1_i = Mxr_1i[c] - Mxi_1r[c];
                    double w21v2_r = Mxr_2r[c] + Mxi_2i[c], w21v2_i = Mxr_2i[c] - Mxi_2r[c];
                    /* sum_j w21 * u1 = S11 * (W21*V1) + S12 * (W21*V2) */
                    double wu21_r = S.m11 * w21v1_r + (S.m12r * w21v2_r - S.m12i * w21v2_i);
                    double wu21_i = S.m11 * w21v1_i + (S.m12r * w21v2_i + S.m12i * w21v2_r);
                    /* sum_j w22 * u2 = S12^* * M22_1 + S22 * M22_2 */
                    double wu22_r = (S.m12r * M22_1r[c] + S.m12i * M22_1i[c]) + S.m22 * M22_2r[c];
                    double wu22_i = (S.m12r * M22_1i[c] - S.m12i * M22_1r[c]) + S.m22 * M22_2i[c];

                    double qm1_r = wu11_r + wu12_r, qm1_i = wu11_i + wu12_i;
                    double qm2_r = wu21_r + wu22_r, qm2_i = wu21_i + wu22_i;

                    double o1_r = S.m11 * qm1_r + (S.m12r * qm2_r - S.m12i * qm2_i);
                    double o1_i = S.m11 * qm1_i + (S.m12r * qm2_i + S.m12i * qm2_r);
                    double o2_r = (S.m12r * qm1_r + S.m12i * qm1_i) + S.m22 * qm2_r;
                    double o2_i = (S.m12r * qm1_i - S.m12i * qm1_r) + S.m22 * qm2_i;

                    if (loc_yr && loc_yi) {
                        loc_yr[off_t1 + c] = (float)o1_r; loc_yi[off_t1 + c] = (float)o1_i;
                        loc_yr[off_t2 + c] = (float)o2_r; loc_yi[off_t2 + c] = (float)o2_i;
                    }
                    yr[off_t1 + c] += (float)(gn1 * o1_r); yi[off_t1 + c] += (float)(gn1 * o1_i);
                    yr[off_t2 + c] += (float)(gn2 * o2_r); yi[off_t2 + c] += (float)(gn2 * o2_i);
                }
            }
        }
    }
}

/* Analytical backward pass for 2x2 Born-Lowdin SU(2) POVM Local Boltzmann Attention */
static inline void slt_povm_boltz32_bwd_cpu(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_yr, const float *loc_yi,
    const float *povm_st,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    const float *kappa_x, const float *kappa_y,
    const float *dyr, const float *dyi,
    float *dqrr, float *dqri,
    float *dkrr, float *dkri,
    float *dvr,  float *dvi,   /* ADDS onto dvr, dvi */
    float *dG_cum,
    float *d_raw_beta, float *d_raw_gamma, float *d_gain, float *d_raw_sink,
    float *d_kappa_x, float *d_kappa_y,
    int B, int T, int H, int loc_w
) {
    int H_kv = H / 2;
    int Dc = H * SLT_DH32;
    memset(dqrr, 0, (size_t)B * T * Dc * sizeof(float));
    memset(dqri, 0, (size_t)B * T * Dc * sizeof(float));
    memset(dkrr, 0, (size_t)B * T * Dc * sizeof(float));
    memset(dkri, 0, (size_t)B * T * Dc * sizeof(float));
    if (dG_cum) memset(dG_cum, 0, (size_t)B * T * H_kv * sizeof(float));

    for (int b = 0; b < B; b++) {
        for (int d = 0; d < H_kv; d++) {
            int h1 = 2 * d, h2 = 2 * d + 1;
            double rb1 = raw_beta[h1], rb2 = raw_beta[h2], rg = raw_gamma[d];
            double beta1 = slt_softplus_d(rb1), beta2 = slt_softplus_d(rb2);
            double beta12 = sqrt(beta1 * beta2);
            double gamma = 0.05 * slt_softplus_d(rg);
            double gn1 = gain[h1], gn2 = gain[h2];
            double kx = kappa_x[d], ky = kappa_y[d];

            double db1_acc = 0.0, db2_acc = 0.0, dgam_acc = 0.0;
            double dgn1_acc = 0.0, dgn2_acc = 0.0, dsk1_acc = 0.0, dsk2_acc = 0.0;
            double dkx_acc = 0.0, dky_acc = 0.0;

            for (int t = 0; t < T; t++) {
                int j_min = (t - loc_w + 1 > 0) ? (t - loc_w + 1) : 0;
                int off_t1 = (b * T + t) * Dc + h1 * SLT_DH32;
                int off_t2 = (b * T + t) * Dc + h2 * SLT_DH32;
                int pst = ((b * T + t) * H_kv + d) * 5;
                double m_i = povm_st[pst + 0];
                SltHerm2 S = {povm_st[pst + 1], povm_st[pst + 2], povm_st[pst + 3], povm_st[pst + 4]};
                double G_t = G_cum ? G_cum[(b * T + t) * H_kv + d] : 0.0;

                double g1r[SLT_DH32], g1i[SLT_DH32], g2r[SLT_DH32], g2i[SLT_DH32];
                for (int c = 0; c < SLT_DH32; c++) {
                    double dy1r = dyr[off_t1 + c], dy1i = dyi[off_t1 + c];
                    double dy2r = dyr[off_t2 + c], dy2i = dyi[off_t2 + c];
                    dgn1_acc += dy1r * loc_yr[off_t1 + c] + dy1i * loc_yi[off_t1 + c];
                    dgn2_acc += dy2r * loc_yr[off_t2 + c] + dy2i * loc_yi[off_t2 + c];
                    g1r[c] = gn1 * dy1r; g1i[c] = gn1 * dy1i;
                    g2r[c] = gn2 * dy2r; g2i[c] = gn2 * dy2i;
                }

                /* Pass 1: Accumulate R_i = sum_j (W_ij S_i Abar_ij + Abar_ij S_i W_ij) */
                SltHerm2 R = {0.0, 0.0, 0.0, 0.0};
                for (int j = j_min; j <= t; j++) {
                    int off_j1 = (b * T + j) * Dc + h1 * SLT_DH32;
                    int off_j2 = (b * T + j) * Dc + h2 * SLT_DH32;
                    double s11 = 0.0, s22 = 0.0, c12 = 0.0, c21 = 0.0;
                    double gv11 = 0.0, gv22 = 0.0, gv12r = 0.0, gv21r = 0.0, gv12i = 0.0, gv21i = 0.0;
                    for (int c = 0; c < SLT_DH32; c++) {
                        double q1r = qrr[off_t1 + c], q1i = qri[off_t1 + c];
                        double q2r = qrr[off_t2 + c], q2i = qri[off_t2 + c];
                        double k1r = krr[off_j1 + c], k1i = kri[off_j1 + c];
                        double k2r = krr[off_j2 + c], k2i = kri[off_j2 + c];
                        s11 += q1r * k1r + q1i * k1i;
                        s22 += q2r * k2r + q2i * k2i;
                        c12 += q1r * k2r + q1i * k2i;
                        c21 += q2r * k1r + q2i * k1i;

                        double v1r = vr[off_j1 + c], v1i = vi[off_j1 + c];
                        double v2r = vr[off_j2 + c], v2i = vi[off_j2 + c];
                        gv11  += g1r[c] * v1r + g1i[c] * v1i;
                        gv22  += g2r[c] * v2r + g2i[c] * v2i;
                        gv12r += g1r[c] * v2r + g1i[c] * v2i;
                        gv21r += g2r[c] * v1r + g2i[c] * v1i;
                        gv12i += g1i[c] * v2r - g1r[c] * v2i;
                        gv21i += g2i[c] * v1r - g2r[c] * v1i;
                    }
                    double pen = G_cum ? (G_t - G_cum[(b * T + j) * H_kv + d]) : (gamma * (double)(t - j));
                    double l11 = beta1 * s11, l22 = beta2 * s22;
                    double h0 = 0.5 * (l11 + l22) - pen;
                    double hx = 0.5 * beta12 * kx * (c12 + c21);
                    double hy = 0.5 * beta12 * ky * (c12 - c21);
                    double hz = 0.5 * (l11 - l22);
                    double rh = sqrt(hx * hx + hy * hy + hz * hz);
                    double r_til = (rh > SLT_PAU_R0) ? (SLT_PAU_R0 + SLT_PAU_W * tanh((rh - SLT_PAU_R0) / SLT_PAU_W)) : rh;
                    double xi_sc = (rh > SLT_PAU_R0) ? (r_til / rh) : 1.0;
                    double e0 = exp(h0 - m_i), ch = cosh(r_til), shc = slt_sinch_d(r_til);
                    SltHerm2 W = {
                        e0 * (ch + shc * xi_sc * hz),
                        e0 * (ch - shc * xi_sc * hz),
                        e0 * shc * xi_sc * hx,
                        -e0 * shc * xi_sc * hy
                    };
                    SltHerm2 Abar = {gv11, gv22, 0.5 * (gv12r + gv21r), 0.5 * (gv12i - gv21i)};
                    SltHerm2 Rt = slt_herm2_sym_triple(W, S, Abar);
                    R.m11 += Rt.m11; R.m22 += Rt.m22; R.m12r += Rt.m12r; R.m12i += Rt.m12i;
                }

                /* Solve S_i X_i + X_i S_i = R_i and form B_i = S_i X_i S_i, Zbar_i = -S_i B_i S_i */
                SltHerm2 X = slt_herm2_sylvester(S, R);
                SltHerm2 B_mid = slt_herm2_sandwich(S, X);
                SltHerm2 Zbar_pos = slt_herm2_sandwich(S, B_mid);
                SltHerm2 Zbar = {-Zbar_pos.m11, -Zbar_pos.m22, -Zbar_pos.m12r, -Zbar_pos.m12i};
                if (raw_sink) {
                    dsk1_acc += exp((double)raw_sink[h1] - m_i) * Zbar.m11;
                    dsk2_acc += exp((double)raw_sink[h2] - m_i) * Zbar.m22;
                }

                /* Pass 2: Accumulate gradients wrt Q, K, V, beta, gamma/G_cum, kappa_x, kappa_y */
                for (int j = j_min; j <= t; j++) {
                    int off_j1 = (b * T + j) * Dc + h1 * SLT_DH32;
                    int off_j2 = (b * T + j) * Dc + h2 * SLT_DH32;
                    double s11 = 0.0, s22 = 0.0, c12 = 0.0, c21 = 0.0;
                    double gv11 = 0.0, gv22 = 0.0, gv12r = 0.0, gv21r = 0.0, gv12i = 0.0, gv21i = 0.0;
                    for (int c = 0; c < SLT_DH32; c++) {
                        double q1r = qrr[off_t1 + c], q1i = qri[off_t1 + c];
                        double q2r = qrr[off_t2 + c], q2i = qri[off_t2 + c];
                        double k1r = krr[off_j1 + c], k1i = kri[off_j1 + c];
                        double k2r = krr[off_j2 + c], k2i = kri[off_j2 + c];
                        s11 += q1r * k1r + q1i * k1i;
                        s22 += q2r * k2r + q2i * k2i;
                        c12 += q1r * k2r + q1i * k2i;
                        c21 += q2r * k1r + q2i * k1i;

                        double v1r = vr[off_j1 + c], v1i = vi[off_j1 + c];
                        double v2r = vr[off_j2 + c], v2i = vi[off_j2 + c];
                        gv11  += g1r[c] * v1r + g1i[c] * v1i;
                        gv22  += g2r[c] * v2r + g2i[c] * v2i;
                        gv12r += g1r[c] * v2r + g1i[c] * v2i;
                        gv21r += g2r[c] * v1r + g2i[c] * v1i;
                        gv12i += g1i[c] * v2r - g1r[c] * v2i;
                        gv21i += g2i[c] * v1r - g2r[c] * v1i;
                    }
                    double del = (double)(t - j);
                    double pen = G_cum ? (G_t - G_cum[(b * T + j) * H_kv + d]) : (gamma * del);
                    double l11 = beta1 * s11, l22 = beta2 * s22;
                    double h0 = 0.5 * (l11 + l22) - pen;
                    double hx = 0.5 * beta12 * kx * (c12 + c21);
                    double hy = 0.5 * beta12 * ky * (c12 - c21);
                    double hz = 0.5 * (l11 - l22);
                    double rh = sqrt(hx * hx + hy * hy + hz * hz);
                    double r_til = rh, xi_sc = 1.0, dphi = 1.0;
                    if (rh > SLT_PAU_R0) {
                        double th = tanh((rh - SLT_PAU_R0) / SLT_PAU_W);
                        r_til = SLT_PAU_R0 + SLT_PAU_W * th;
                        xi_sc = r_til / rh;
                        dphi = 1.0 - th * th;
                    }
                    double thx = xi_sc * hx, thy = xi_sc * hy, thz = xi_sc * hz;
                    double e0 = exp(h0 - m_i), ch = cosh(r_til), shc = slt_sinch_d(r_til);
                    double u0 = e0 * ch, ux = e0 * shc * thx, uy = e0 * shc * thy, uz = e0 * shc * thz;
                    SltHerm2 W = {u0 + uz, u0 - uz, ux, -uy};

                    /* Value gradients: dV_j += A_ij * G_i */
                    SltHerm2 A = slt_herm2_sandwich(S, W);
                    for (int c = 0; c < SLT_DH32; c++) {
                        dvr[off_j1 + c] += (float)(A.m11 * g1r[c] + (A.m12r * g2r[c] - A.m12i * g2i[c]));
                        dvi[off_j1 + c] += (float)(A.m11 * g1i[c] + (A.m12r * g2i[c] + A.m12i * g2r[c]));
                        dvr[off_j2 + c] += (float)((A.m12r * g1r[c] + A.m12i * g1i[c]) + A.m22 * g2r[c]);
                        dvi[off_j2 + c] += (float)((A.m12r * g1i[c] - A.m12i * g1r[c]) + A.m22 * g2i[c]);
                    }

                    if (t == 0 && !raw_sink) continue; /* exact boundary identity A_11 == I_2 -> dW_11 == 0 */

                    SltHerm2 Abar = {gv11, gv22, 0.5 * (gv12r + gv21r), 0.5 * (gv12i - gv21i)};
                    SltHerm2 SAbarS = slt_herm2_sandwich(S, Abar);
                    SltHerm2 Wbar = {
                        SAbarS.m11  + Zbar.m11,
                        SAbarS.m22  + Zbar.m22,
                        SAbarS.m12r + Zbar.m12r,
                        SAbarS.m12i + Zbar.m12i
                    };

                    double gu0 = Wbar.m11 + Wbar.m22;
                    double gux = 2.0 * Wbar.m12r;
                    double guy = -2.0 * Wbar.m12i;
                    double guz = Wbar.m11 - Wbar.m22;

                    double gh0 = gu0 * u0 + gux * ux + guy * uy + guz * uz;
                    double gu_dot_th = gux * thx + guy * thy + guz * thz;
                    double radial = gu0 * shc + gu_dot_th * slt_psih_d(r_til);
                    double gthx = e0 * (shc * gux + radial * thx);
                    double gthy = e0 * (shc * guy + radial * thy);
                    double gthz = e0 * (shc * guz + radial * thz);

                    double ghx = gthx, ghy = gthy, ghz = gthz;
                    if (rh > SLT_PAU_R0) {
                        double g_dot_h = gthx * hx + gthy * hy + gthz * hz;
                        double cr = ((dphi - xi_sc) / (rh * rh)) * g_dot_h;
                        ghx = xi_sc * gthx + cr * hx;
                        ghy = xi_sc * gthy + cr * hy;
                        ghz = xi_sc * gthz + cr * hz;
                    }

                    double gl11 = 0.5 * (gh0 + ghz);
                    double gl22 = 0.5 * (gh0 - ghz);
                    double gpen = -gh0;
                    if (G_cum && dG_cum) {
                        dG_cum[(b * T + t) * H_kv + d] += (float)gpen;
                        dG_cum[(b * T + j) * H_kv + d] -= (float)gpen;
                    } else {
                        dgam_acc += gpen * del;
                    }

                    dkx_acc += ghx * 0.5 * beta12 * (c12 + c21);
                    dky_acc += ghy * 0.5 * beta12 * (c12 - c21);
                    double gc12 = 0.5 * beta12 * (kx * ghx + ky * ghy);
                    double gc21 = 0.5 * beta12 * (kx * ghx - ky * ghy);
                    double gb12 = 0.5 * (ghx * kx * (c12 + c21) + ghy * ky * (c12 - c21));

                    db1_acc += gl11 * s11 + gb12 * 0.5 * sqrt(beta2 / fmax(beta1, 1e-30));
                    db2_acc += gl22 * s22 + gb12 * 0.5 * sqrt(beta1 / fmax(beta2, 1e-30));

                    double gs11 = beta1 * gl11, gs22 = beta2 * gl22;
                    for (int c = 0; c < SLT_DH32; c++) {
                        double q1r = qrr[off_t1 + c], q1i = qri[off_t1 + c];
                        double q2r = qrr[off_t2 + c], q2i = qri[off_t2 + c];
                        double k1r = krr[off_j1 + c], k1i = kri[off_j1 + c];
                        double k2r = krr[off_j2 + c], k2i = kri[off_j2 + c];
                        dqrr[off_t1 + c] += (float)(gs11 * k1r + gc12 * k2r);
                        dqri[off_t1 + c] += (float)(gs11 * k1i + gc12 * k2i);
                        dqrr[off_t2 + c] += (float)(gc21 * k1r + gs22 * k2r);
                        dqri[off_t2 + c] += (float)(gc21 * k1i + gs22 * k2i);
                        dkrr[off_j1 + c] += (float)(gs11 * q1r + gc21 * q2r);
                        dkri[off_j1 + c] += (float)(gs11 * q1i + gc21 * q2i);
                        dkrr[off_j2 + c] += (float)(gc12 * q1r + gs22 * q2r);
                        dkri[off_j2 + c] += (float)(gc12 * q1i + gs22 * q2i);
                    }
                }
            }

            d_gain[h1]     += (float)dgn1_acc;
            d_gain[h2]     += (float)dgn2_acc;
            d_raw_beta[h1] += (float)(db1_acc * slt_sigmoid_d(rb1));
            d_raw_beta[h2] += (float)(db2_acc * slt_sigmoid_d(rb2));
            if (!G_cum) d_raw_gamma[d] += (float)(dgam_acc * 0.05 * slt_sigmoid_d(rg));
            if (raw_sink && d_raw_sink) {
                d_raw_sink[h1] += (float)dsk1_acc;
                d_raw_sink[h2] += (float)dsk2_acc;
            }
            d_kappa_x[d] += (float)dkx_acc;
            d_kappa_y[d] += (float)dky_acc;
        }
    }
}

#endif /* SLT_P1_H */
