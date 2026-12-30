// Shared Exact Dual Woodbury / Kalman algebraic fusion for V6 FP16 VMemory (P, A).
// Include fast/v6_layout.h before this header. Pure CPU FP64 math -> IEEE FP16.
#pragma once
#include <math.h>
#include <string.h>

typedef struct { double r, i; } WbC64;
typedef struct { WbC64 a[32][32]; } WbMat;

static inline WbC64 wbc_add(WbC64 a, WbC64 b) { return (WbC64){a.r + b.r, a.i + b.i}; }
static inline WbC64 wbc_sub(WbC64 a, WbC64 b) { return (WbC64){a.r - b.r, a.i - b.i}; }
static inline WbC64 wbc_mul(WbC64 a, WbC64 b) { return (WbC64){a.r*b.r - a.i*b.i, a.r*b.i + a.i*b.r}; }
static inline WbC64 wbc_conj(WbC64 a) { return (WbC64){a.r, -a.i}; }
static inline WbC64 wbc_scale(WbC64 a, double s) { return (WbC64){a.r * s, a.i * s}; }
static inline double wbc_abs2(WbC64 a) { return a.r*a.r + a.i*a.i; }
static inline WbC64 wbc_div(WbC64 a, WbC64 b) {
    double d = wbc_abs2(b);
    return (WbC64){(a.r*b.r + a.i*b.i) / d, (a.i*b.r - a.r*b.i) / d};
}
static inline WbC64 wb_unpack(VP u) {
    _Float16 f[2]; memcpy(f, &u, sizeof f);
    return (WbC64){(double)f[0], (double)f[1]};
}
static inline VP wb_pack(WbC64 z) {
    _Float16 f[2] = {(_Float16)z.r, (_Float16)z.i};
    VP u; memcpy(&u, f, sizeof u);
    return u;
}
static void wb_mul(const WbMat *X, const WbMat *Y, WbMat *Z) {
    WbMat tmp;
    for (int i = 0; i < 32; i++)
        for (int j = 0; j < 32; j++) {
            WbC64 s = {0, 0};
            for (int k = 0; k < 32; k++) s = wbc_add(s, wbc_mul(X->a[i][k], Y->a[k][j]));
            tmp.a[i][j] = s;
        }
    *Z = tmp;
}
static void wb_conjT(const WbMat *X, WbMat *Y) {
    WbMat tmp;
    for (int i = 0; i < 32; i++)
        for (int j = 0; j < 32; j++) tmp.a[i][j] = wbc_conj(X->a[j][i]);
    *Y = tmp;
}
static void wb_hermitize(WbMat *X) {
    for (int i = 0; i < 32; i++) {
        X->a[i][i].i = 0.0;
        for (int j = i + 1; j < 32; j++) {
            double r = 0.5 * (X->a[i][j].r + X->a[j][i].r);
            double im = 0.5 * (X->a[i][j].i - X->a[j][i].i);
            X->a[i][j] = (WbC64){r, im};
            X->a[j][i] = (WbC64){r, -im};
        }
    }
}
static int wb_solve(const WbMat *M_in, const WbMat *RHS, WbMat *X) {
    WbMat M = *M_in, B = *RHS;
    for (int col = 0; col < 32; col++) {
        int piv = col;
        double best = wbc_abs2(M.a[col][col]);
        for (int r = col + 1; r < 32; r++) {
            double v = wbc_abs2(M.a[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-30) return 0;
        if (piv != col) {
            for (int j = 0; j < 32; j++) {
                WbC64 t = M.a[col][j]; M.a[col][j] = M.a[piv][j]; M.a[piv][j] = t;
                t = B.a[col][j]; B.a[col][j] = B.a[piv][j]; B.a[piv][j] = t;
            }
        }
        WbC64 diag = M.a[col][col];
        for (int r = col + 1; r < 32; r++) {
            WbC64 f = wbc_div(M.a[r][col], diag);
            M.a[r][col] = (WbC64){0, 0};
            for (int j = col + 1; j < 32; j++) M.a[r][j] = wbc_sub(M.a[r][j], wbc_mul(f, M.a[col][j]));
            for (int j = 0; j < 32; j++) B.a[r][j] = wbc_sub(B.a[r][j], wbc_mul(f, B.a[col][j]));
        }
    }
    for (int r = 31; r >= 0; r--) {
        for (int j = 0; j < 32; j++) {
            WbC64 s = B.a[r][j];
            for (int k = r + 1; k < 32; k++) s = wbc_sub(s, wbc_mul(M.a[r][k], X->a[k][j]));
            X->a[r][j] = wbc_div(s, M.a[r][r]);
        }
    }
    return 1;
}
static int wb_chol_solve(const WbMat *H, const WbMat *RHS, WbMat *X) {
    WbMat L; memset(&L, 0, sizeof L);
    for (int i = 0; i < 32; i++) {
        for (int j = 0; j <= i; j++) {
            WbC64 s = H->a[i][j];
            for (int k = 0; k < j; k++) s = wbc_sub(s, wbc_mul(L.a[i][k], wbc_conj(L.a[j][k])));
            if (i == j) {
                if (s.r <= 1e-24) return 0;
                L.a[i][i] = (WbC64){sqrt(s.r), 0.0};
            } else {
                L.a[i][j] = wbc_scale(s, 1.0 / L.a[j][j].r);
            }
        }
    }
    WbMat Y;
    for (int j = 0; j < 32; j++) {
        for (int i = 0; i < 32; i++) {
            WbC64 s = RHS->a[i][j];
            for (int k = 0; k < i; k++) s = wbc_sub(s, wbc_mul(L.a[i][k], Y.a[k][j]));
            Y.a[i][j] = wbc_scale(s, 1.0 / L.a[i][i].r);
        }
        for (int i = 31; i >= 0; i--) {
            WbC64 s = Y.a[i][j];
            for (int k = i + 1; k < 32; k++) s = wbc_sub(s, wbc_mul(wbc_conj(L.a[k][i]), X->a[k][j]));
            X->a[i][j] = wbc_scale(s, 1.0 / L.a[i][i].r);
        }
    }
    return 1;
}
static int wb_merge_memory_prior(const VMemory *m1, const VMemory *m2, double w1, double w2,
                                 const double lam[VH], const WbMat *A0_opt, VMemory *out) {
    for (int h = 0; h < VH; h++) {
        WbMat P1, A1, P2, A2;
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++) {
                P1.a[i][j] = wb_unpack(m1->P[h][i * 32 + j]);
                A1.a[i][j] = wb_unpack(m1->A[h][i * 32 + j]);
                P2.a[i][j] = wb_unpack(m2->P[h][i * 32 + j]);
                A2.a[i][j] = wb_unpack(m2->A[h][i * 32 + j]);
            }
        wb_hermitize(&P1); wb_hermitize(&P2);
        WbMat P1P2; wb_mul(&P1, &P2, &P1P2);
        double cp = (1.0 - w1 - w2) * lam[h];
        WbMat Mw;
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++) {
                WbC64 t = wbc_add(wbc_scale(P2.a[i][j], w1), wbc_scale(P1.a[i][j], w2));
                Mw.a[i][j] = wbc_add(t, wbc_scale(P1P2.a[i][j], cp));
            }
        WbMat X1, X2;
        if (fabs(cp) < 1e-15) {
            wb_hermitize(&Mw);
            if (!wb_chol_solve(&Mw, &P1, &X1) || !wb_chol_solve(&Mw, &P2, &X2)) {
                WbMat MwH; wb_conjT(&Mw, &MwH);
                if (!wb_solve(&Mw, &P1, &X1) || !wb_solve(&MwH, &P2, &X2)) return 0;
            }
        } else {
            WbMat MwH; wb_conjT(&Mw, &MwH);
            if (!wb_solve(&Mw, &P1, &X1) || !wb_solve(&MwH, &P2, &X2)) return 0;
        }
        WbMat Pw, T1, T2, T0, Aw;
        wb_mul(&P2, &X1, &Pw); wb_hermitize(&Pw);
        wb_mul(&A1, &X2, &T1); wb_mul(&A2, &X1, &T2);
        int has_t0 = (A0_opt != NULL && fabs(cp) >= 1e-15);
        if (has_t0) wb_mul(&A0_opt[h], &Pw, &T0);
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++) {
                WbC64 v = wbc_add(wbc_scale(T1.a[i][j], w1), wbc_scale(T2.a[i][j], w2));
                if (has_t0) v = wbc_add(v, wbc_scale(T0.a[i][j], cp));
                Aw.a[i][j] = v;
                if (!isfinite(Pw.a[i][j].r) || !isfinite(Pw.a[i][j].i) ||
                    !isfinite(Aw.a[i][j].r) || !isfinite(Aw.a[i][j].i)) return 0;
                out->P[h][i * 32 + j] = wb_pack(Pw.a[i][j]);
                out->A[h][i * 32 + j] = wb_pack(Aw.a[i][j]);
            }
    }
    return 1;
}

static inline int wb_merge_memory(const VMemory *m1, const VMemory *m2, double w1, double w2,
                                  const double lam[VH], VMemory *out) {
    return wb_merge_memory_prior(m1, m2, w1, w2, lam, NULL, out);
}

// Exact trust-weight shrinkage toward prior (lam^{-1} I, A0):
//   P_w^{-1} = w * G_1 + lam * I,   A_w P_w^{-1} = w * B_1 + lam * A0   (w in [0, 1]).
// Uses commuting HPD Q_w = w*I + (1-w)*lam*P_1:
//   P_w = Q_w^{-1} P_1,   A_w = A0 + w * (A_1 - A0) * Q_w^{-1}.
static int wb_shrink_memory(const VMemory *m1, double w, const double lam[VH],
                            const WbMat *A0_opt, VMemory *out) {
    if (w >= 1.0 - 1e-15) { *out = *m1; return 1; }
    for (int h = 0; h < VH; h++) {
        if (w <= 1e-15) {
            double il = 1.0 / lam[h];
            for (int i = 0; i < 32; i++)
                for (int j = 0; j < 32; j++) {
                    WbC64 pv = (i == j) ? (WbC64){il, 0.0} : (WbC64){0.0, 0.0};
                    WbC64 av = A0_opt ? A0_opt[h].a[i][j] : (WbC64){0.0, 0.0};
                    out->P[h][i * 32 + j] = wb_pack(pv);
                    out->A[h][i * 32 + j] = wb_pack(av);
                }
            continue;
        }
        WbMat P1, A1, Q, D_H, Pw, YH;
        double c = (1.0 - w) * lam[h];
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++) {
                P1.a[i][j] = wb_unpack(m1->P[h][i * 32 + j]);
                A1.a[i][j] = wb_unpack(m1->A[h][i * 32 + j]);
            }
        wb_hermitize(&P1);
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++) {
                Q.a[i][j] = wbc_scale(P1.a[i][j], c);
                if (i == j) Q.a[i][j].r += w;
                WbC64 a0 = A0_opt ? A0_opt[h].a[i][j] : (WbC64){0.0, 0.0};
                D_H.a[j][i] = wbc_conj(wbc_sub(A1.a[i][j], a0));
            }
        wb_hermitize(&Q);
        if (!wb_chol_solve(&Q, &P1, &Pw) || !wb_chol_solve(&Q, &D_H, &YH)) {
            if (!wb_solve(&Q, &P1, &Pw) || !wb_solve(&Q, &D_H, &YH)) return 0;
        }
        wb_hermitize(&Pw);
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++) {
                WbC64 a0 = A0_opt ? A0_opt[h].a[i][j] : (WbC64){0.0, 0.0};
                WbC64 av = wbc_add(a0, wbc_scale(wbc_conj(YH.a[j][i]), w));
                if (!isfinite(Pw.a[i][j].r) || !isfinite(Pw.a[i][j].i) ||
                    !isfinite(av.r) || !isfinite(av.i)) return 0;
                out->P[h][i * 32 + j] = wb_pack(Pw.a[i][j]);
                out->A[h][i * 32 + j] = wb_pack(av);
            }
    }
    return 1;
}
