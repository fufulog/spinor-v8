// Pure-CPU verification of Exact Dual Woodbury / Kalman Fusion for compiled
// 32x32 complex Hermitian RLS shards (P, A), including learned prior A0 != 0,
// convex harmonic fusion (w1+w2=1), exact union (w1=w2=1), multi-way merge,
// and IEEE binary16 (64 KiB VMemory) quantization error vs exact (G, B).
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { D = 32 };

typedef struct { double r, i; } C64;
static inline C64 c_add(C64 a, C64 b) { return (C64){a.r + b.r, a.i + b.i}; }
static inline C64 c_sub(C64 a, C64 b) { return (C64){a.r - b.r, a.i - b.i}; }
static inline C64 c_mul(C64 a, C64 b) { return (C64){a.r*b.r - a.i*b.i, a.r*b.i + a.i*b.r}; }
static inline C64 c_conj(C64 a) { return (C64){a.r, -a.i}; }
static inline C64 c_scale(C64 a, double s) { return (C64){a.r * s, a.i * s}; }
static inline double c_abs2(C64 a) { return a.r*a.r + a.i*a.i; }
static inline C64 c_div(C64 a, C64 b) {
    double d = c_abs2(b);
    return (C64){(a.r*b.r + a.i*b.i) / d, (a.i*b.r - a.r*b.i) / d};
}

// IEEE 754 binary16 round-to-nearest-even (exact bit-level software conversion)
static uint16_t f32_to_f16_bits(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        int shift = 14 - exp;
        uint32_t half = 1u << (shift - 1);
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t res = mant >> shift;
        if (rem > half || (rem == half && (res & 1u))) res++;
        return (uint16_t)(sign | res);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    uint32_t rem = mant & 0x1fffu;
    uint32_t res = (uint32_t)(exp << 10) | (mant >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) res++;
    return (uint16_t)(sign | res);
}
static float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; e--; }
            mant &= 0x3ffu;
            u = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &u, 4); return f;
}
static inline C64 q_f16(C64 z) {
    return (C64){(double)f16_bits_to_f32(f32_to_f16_bits((float)z.r)),
                 (double)f16_bits_to_f32(f32_to_f16_bits((float)z.i))};
}

typedef struct { C64 a[D][D]; } Mat;

static void mat_zero(Mat *m) { memset(m, 0, sizeof *m); }
static void mat_eye(Mat *m, double s) {
    mat_zero(m);
    for (int i = 0; i < D; i++) m->a[i][i] = (C64){s, 0.0};
}
static void mat_mul(const Mat *X, const Mat *Y, Mat *Z) {
    Mat tmp;
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) {
            C64 s = {0, 0};
            for (int k = 0; k < D; k++) s = c_add(s, c_mul(X->a[i][k], Y->a[k][j]));
            tmp.a[i][j] = s;
        }
    *Z = tmp;
}
static void mat_conjT(const Mat *X, Mat *Y) {
    Mat tmp;
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) tmp.a[i][j] = c_conj(X->a[j][i]);
    *Y = tmp;
}
static void mat_hermitize(Mat *X) {
    for (int i = 0; i < D; i++) {
        X->a[i][i].i = 0.0;
        for (int j = i + 1; j < D; j++) {
            double r = 0.5 * (X->a[i][j].r + X->a[j][i].r);
            double im = 0.5 * (X->a[i][j].i - X->a[j][i].i);
            X->a[i][j] = (C64){r, im};
            X->a[j][i] = (C64){r, -im};
        }
    }
}
static void mat_quant_f16(Mat *X) {
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) X->a[i][j] = q_f16(X->a[i][j]);
}

// Solve M * X = RHS via Gaussian elimination with partial pivoting (complex FP64)
static int mat_solve(const Mat *M_in, const Mat *RHS, Mat *X) {
    Mat M = *M_in;
    Mat B = *RHS;
    for (int col = 0; col < D; col++) {
        int piv = col;
        double best = c_abs2(M.a[col][col]);
        for (int r = col + 1; r < D; r++) {
            double v = c_abs2(M.a[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-30) return 0;
        if (piv != col) {
            for (int j = 0; j < D; j++) {
                C64 t = M.a[col][j]; M.a[col][j] = M.a[piv][j]; M.a[piv][j] = t;
                t = B.a[col][j]; B.a[col][j] = B.a[piv][j]; B.a[piv][j] = t;
            }
        }
        C64 diag = M.a[col][col];
        for (int r = col + 1; r < D; r++) {
            C64 f = c_div(M.a[r][col], diag);
            M.a[r][col] = (C64){0, 0};
            for (int j = col + 1; j < D; j++) M.a[r][j] = c_sub(M.a[r][j], c_mul(f, M.a[col][j]));
            for (int j = 0; j < D; j++) B.a[r][j] = c_sub(B.a[r][j], c_mul(f, B.a[col][j]));
        }
    }
    for (int r = D - 1; r >= 0; r--) {
        for (int j = 0; j < D; j++) {
            C64 s = B.a[r][j];
            for (int k = r + 1; k < D; k++) s = c_sub(s, c_mul(M.a[r][k], X->a[k][j]));
            X->a[r][j] = c_div(s, M.a[r][r]);
        }
    }
    return 1;
}

// Hermitian Cholesky solve: H * X = RHS (for H = H^H > 0)
static int mat_chol_solve(const Mat *H, const Mat *RHS, Mat *X) {
    Mat L; mat_zero(&L);
    for (int i = 0; i < D; i++) {
        for (int j = 0; j <= i; j++) {
            C64 s = H->a[i][j];
            for (int k = 0; k < j; k++) s = c_sub(s, c_mul(L.a[i][k], c_conj(L.a[j][k])));
            if (i == j) {
                if (s.r <= 1e-24) return 0;
                L.a[i][i] = (C64){sqrt(s.r), 0.0};
            } else {
                L.a[i][j] = c_scale(s, 1.0 / L.a[j][j].r);
            }
        }
    }
    Mat Y;
    for (int j = 0; j < D; j++) {
        for (int i = 0; i < D; i++) {
            C64 s = RHS->a[i][j];
            for (int k = 0; k < i; k++) s = c_sub(s, c_mul(L.a[i][k], Y.a[k][j]));
            Y.a[i][j] = c_scale(s, 1.0 / L.a[i][i].r);
        }
        for (int i = D - 1; i >= 0; i--) {
            C64 s = Y.a[i][j];
            for (int k = i + 1; k < D; k++) s = c_sub(s, c_mul(c_conj(L.a[k][i]), X->a[k][j]));
            X->a[i][j] = c_scale(s, 1.0 / L.a[i][i].r);
        }
    }
    return 1;
}

// Exact Dual Woodbury / Kalman fusion of two compiled shards (P1,A1) and (P2,A2):
// Target: P_w^{-1} = w1 G1 + w2 G2 + lam I,  A_w P_w^{-1} = w1 B1 + w2 B2 + lam A0
// where G_k = P_k^{-1} - lam I, B_k = A_k P_k^{-1} - lam A0.
// M_w = w1 P2 + w2 P1 + (1 - w1 - w2) * lam * P1 * P2
// P_w = P2 * M_w^{-1} * P1
// A_w = w1 A1 (M_w^H)^{-1} P2 + w2 A2 M_w^{-1} P1 + (1 - w1 - w2) * lam * A0 * P_w
static int merge_woodbury(
    const Mat *P1, const Mat *A1, const Mat *P2, const Mat *A2,
    double w1, double w2, double lam, const Mat *A0,
    Mat *Pw, Mat *Aw
) {
    Mat P1P2; mat_mul(P1, P2, &P1P2);
    double c_prior = (1.0 - w1 - w2) * lam;
    Mat Mw;
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) {
            C64 t = c_add(c_scale(P2->a[i][j], w1), c_scale(P1->a[i][j], w2));
            Mw.a[i][j] = c_add(t, c_scale(P1P2.a[i][j], c_prior));
        }
    Mat X1, X2; // X1 = Mw^{-1} P1,  X2 = (Mw^H)^{-1} P2
    if (fabs(c_prior) < 1e-15) {
        // Convex case w1+w2 == 1: Mw is strictly Hermitian PD! Use Cholesky!
        mat_hermitize(&Mw);
        if (!mat_chol_solve(&Mw, P1, &X1)) return 0;
        if (!mat_chol_solve(&Mw, P2, &X2)) return 0;
    } else {
        Mat MwH; mat_conjT(&Mw, &MwH);
        if (!mat_solve(&Mw, P1, &X1)) return 0;
        if (!mat_solve(&MwH, P2, &X2)) return 0;
    }
    mat_mul(P2, &X1, Pw);
    mat_hermitize(Pw);
    Mat T1, T2, T3;
    mat_mul(A1, &X2, &T1);
    mat_mul(A2, &X1, &T2);
    if (A0 && fabs(c_prior) > 1e-15) mat_mul(A0, Pw, &T3);
    else mat_zero(&T3);
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) {
            C64 s = c_add(c_scale(T1.a[i][j], w1), c_scale(T2.a[i][j], w2));
            Aw->a[i][j] = c_add(s, c_scale(T3.a[i][j], c_prior));
        }
    return 1;
}

// Naive precision-inversion merge (baseline to compare conditioning!)
static int merge_naive_inv(
    const Mat *P1, const Mat *A1, const Mat *P2, const Mat *A2,
    double w1, double w2, double lam, const Mat *A0,
    Mat *Pw, Mat *Aw
) {
    Mat I; mat_eye(&I, 1.0);
    Mat inv1, inv2;
    if (!mat_solve(P1, &I, &inv1)) return 0;
    if (!mat_solve(P2, &I, &inv2)) return 0;
    double c_prior = (1.0 - w1 - w2) * lam;
    Mat invW;
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) {
            C64 s = c_add(c_scale(inv1.a[i][j], w1), c_scale(inv2.a[i][j], w2));
            if (i == j) s.r += c_prior;
            invW.a[i][j] = s;
        }
    mat_hermitize(&invW);
    if (!mat_solve(&invW, &I, Pw)) return 0;
    Mat B1, B2, BW;
    mat_mul(A1, &inv1, &B1);
    mat_mul(A2, &inv2, &B2);
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) {
            C64 s = c_add(c_scale(B1.a[i][j], w1), c_scale(B2.a[i][j], w2));
            if (A0) s = c_add(s, c_scale(A0->a[i][j], c_prior));
            BW.a[i][j] = s;
        }
    mat_mul(&BW, Pw, Aw);
    return 1;
}

static uint64_t rng_s = 0x9e3779b97f4a7c15ULL;
static double randn(void) {
    // Box-Muller using splitmix64
    uint64_t z1 = (rng_s += 0x9e3779b97f4a7c15ULL);
    z1 = (z1 ^ (z1 >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z1 = (z1 ^ (z1 >> 27)) * 0x94d049bb133111ebULL;
    double u1 = ((z1 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    uint64_t z2 = (rng_s += 0x9e3779b97f4a7c15ULL);
    z2 = (z2 ^ (z2 >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z2 = (z2 ^ (z2 >> 27)) * 0x94d049bb133111ebULL;
    double u2 = ((z2 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static void gen_stream(int N, double corr, double lam, const Mat *A0, int quant_chunk,
                       Mat *G_out, Mat *B_out, Mat *P_rls, Mat *A_rls) {
    mat_zero(G_out); mat_zero(B_out);
    mat_eye(P_rls, 1.0 / lam);
    if (A0) *A_rls = *A0; else mat_zero(A_rls);
    C64 base[D];
    double bn = 0;
    for (int i = 0; i < D; i++) { base[i] = (C64){randn(), randn()}; bn += c_abs2(base[i]); }
    bn = 1.0 / sqrt(bn);
    for (int i = 0; i < D; i++) base[i] = c_scale(base[i], bn);

    for (int n = 0; n < N; n++) {
        C64 p[D], v[D];
        double pn = 0;
        for (int i = 0; i < D; i++) {
            C64 w = (C64){randn(), randn()};
            p[i] = c_add(c_scale(base[i], corr), c_scale(w, sqrt(1.0 - corr*corr) / sqrt(2.0 * D)));
            pn += c_abs2(p[i]);
            v[i] = (C64){0.3 * randn(), 0.3 * randn()};
        }
        pn = 1.0 / sqrt(pn);
        for (int i = 0; i < D; i++) p[i] = c_scale(p[i], pn);
        for (int i = 0; i < D; i++)
            for (int j = 0; j < D; j++) {
                G_out->a[i][j] = c_add(G_out->a[i][j], c_mul(p[i], c_conj(p[j])));
                B_out->a[i][j] = c_add(B_out->a[i][j], c_mul(v[i], c_conj(p[j])));
            }
        // Exact Sherman-Morrison RLS step (identical formula even for A0 != 0!)
        C64 u[D], ap[D];
        double d = 1.0;
        for (int i = 0; i < D; i++) {
            C64 su = {0, 0}, sa = {0, 0};
            for (int j = 0; j < D; j++) {
                su = c_add(su, c_mul(P_rls->a[i][j], p[j]));
                sa = c_add(sa, c_mul(A_rls->a[i][j], p[j]));
            }
            u[i] = su; ap[i] = sa;
            d += p[i].r * su.r + p[i].i * su.i;
        }
        double inv = 1.0 / d;
        for (int i = 0; i < D; i++) {
            C64 a_i = c_scale(u[i], -inv);
            C64 b_i = c_scale(c_sub(v[i], ap[i]), inv);
            for (int j = 0; j < D; j++) {
                P_rls->a[i][j] = c_add(P_rls->a[i][j], c_mul(a_i, c_conj(u[j])));
                A_rls->a[i][j] = c_add(A_rls->a[i][j], c_mul(b_i, c_conj(u[j])));
            }
        }
        if (quant_chunk > 0 && ((n + 1) % quant_chunk == 0)) {
            mat_quant_f16(P_rls);
            mat_quant_f16(A_rls);
        }
    }
}

static double mat_rel_err(const Mat *X, const Mat *Ref) {
    double d2 = 0, r2 = 0;
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) {
            d2 += c_abs2(c_sub(X->a[i][j], Ref->a[i][j]));
            r2 += c_abs2(Ref->a[i][j]);
        }
    return sqrt(d2 / (r2 + 1e-30));
}

static void solve_exact(const Mat *G, const Mat *B, double lam, const Mat *A0, Mat *P, Mat *A) {
    Mat H = *G, I, RHS = *B;
    mat_eye(&I, 1.0);
    for (int i = 0; i < D; i++) {
        H.a[i][i].r += lam;
        if (A0) for (int j = 0; j < D; j++) RHS.a[i][j] = c_add(RHS.a[i][j], c_scale(A0->a[i][j], lam));
    }
    mat_hermitize(&H);
    assert(mat_chol_solve(&H, &I, P));
    mat_mul(&RHS, P, A);
}

int main(void) {
    double lam = 3.5;
    Mat A0;
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) A0.a[i][j] = (C64){0.15 * randn(), 0.15 * randn()};

    printf("=== 1. Learned-Prior RLS Identity (A0 != 0, N=2032, corr=0.72) ===\n");
    Mat G1, B1, P1, A1, P1_ex, A1_ex;
    gen_stream(2032, 0.72, lam, &A0, 0, &G1, &B1, &P1, &A1);
    solve_exact(&G1, &B1, lam, &A0, &P1_ex, &A1_ex);
    double ep0 = mat_rel_err(&P1, &P1_ex), ea0 = mat_rel_err(&A1, &A1_ex);
    printf("  FP64 RLS(A0) vs Exact: rel(P)=%.3e  rel(A)=%.3e\n", ep0, ea0);
    assert(ep0 < 1e-11 && ea0 < 1e-11);

    printf("\n=== 2. Dual Woodbury Fusion vs Exact (G1+G2, B1+B2) ===\n");
    const double corrs[] = {0.0, 0.72, 0.95, 0.99};
    const int Ns[] = {64, 2032, 4096};
    for (int ci = 0; ci < 4; ci++) {
        for (int ni = 0; ni < 3; ni++) {
            double corr = corrs[ci];
            int N = Ns[ni];
            Mat g1, b1, p1, a1, g2, b2, p2, a2;
            gen_stream(N, corr, lam, &A0, 0, &g1, &b1, &p1, &a1);
            gen_stream(N, corr, lam, &A0, 0, &g2, &b2, &p2, &a2);
            // Exact merged (w1=1, w2=1) and convex (w1=0.7, w2=0.3)
            const double ws[2][2] = {{1.0, 1.0}, {0.7, 0.3}};
            const char *wn[2] = {"union(1,1)", "convex(.7,.3)"};
            for (int wi = 0; wi < 2; wi++) {
                double w1 = ws[wi][0], w2 = ws[wi][1];
                Mat Gw, Bw, Pw_ex, Aw_ex;
                for (int i = 0; i < D; i++)
                    for (int j = 0; j < D; j++) {
                        Gw.a[i][j] = c_add(c_scale(g1.a[i][j], w1), c_scale(g2.a[i][j], w2));
                        Bw.a[i][j] = c_add(c_scale(b1.a[i][j], w1), c_scale(b2.a[i][j], w2));
                    }
                solve_exact(&Gw, &Bw, lam, &A0, &Pw_ex, &Aw_ex);

                // FP64 exact check
                Mat Pw_wb, Aw_wb;
                assert(merge_woodbury(&p1, &a1, &p2, &a2, w1, w2, lam, &A0, &Pw_wb, &Aw_wb));
                double e64_p = mat_rel_err(&Pw_wb, &Pw_ex), e64_a = mat_rel_err(&Aw_wb, &Aw_ex);
                assert(e64_p < 1e-10 && e64_a < 1e-10);

                // Quantize BOTH input shards to native FP16 (64 KiB .srls format!)
                Mat p1h = p1, a1h = a1, p2h = p2, a2h = a2;
                mat_quant_f16(&p1h); mat_quant_f16(&a1h);
                mat_quant_f16(&p2h); mat_quant_f16(&a2h);
                Mat Pw_h_wb, Aw_h_wb, Pw_h_inv, Aw_h_inv;
                int ok_wb = merge_woodbury(&p1h, &a1h, &p2h, &a2h, w1, w2, lam, &A0, &Pw_h_wb, &Aw_h_wb);
                int ok_inv = merge_naive_inv(&p1h, &a1h, &p2h, &a2h, w1, w2, lam, &A0, &Pw_h_inv, &Aw_h_inv);
                double e16_wb_a = ok_wb ? mat_rel_err(&Aw_h_wb, &Aw_ex) : 999.0;
                double e16_wb_p = ok_wb ? mat_rel_err(&Pw_h_wb, &Pw_ex) : 999.0;
                double e16_inv_a = ok_inv ? mat_rel_err(&Aw_h_inv, &Aw_ex) : 999.0;
                double e16_inv_p = ok_inv ? mat_rel_err(&Pw_h_inv, &Pw_ex) : 999.0;
                printf("  corr=%.2f N=%4d %-13s | FP64=%.1e | FP16 Woodbury(P=%.2e, A=%.2e) vs NaiveInv(P=%.2e, A=%.2e)\n",
                       corr, N, wn[wi], fmax(e64_p, e64_a), e16_wb_p, e16_wb_a, e16_inv_p, e16_inv_a);
            }
        }
    }

    printf("\n=== 3. 8-Shard Associative Tree Merge in FP16 (N=2032 each, corr=0.72, A0=0) ===\n");
    Mat Gtot, Btot; mat_zero(&Gtot); mat_zero(&Btot);
    Mat Ps[8], As[8];
    for (int s = 0; s < 8; s++) {
        Mat gs, bs;
        gen_stream(2032, 0.72, lam, NULL, 16, &gs, &bs, &Ps[s], &As[s]);
        for (int i = 0; i < D; i++)
            for (int j = 0; j < D; j++) {
                Gtot.a[i][j] = c_add(Gtot.a[i][j], gs.a[i][j]);
                Btot.a[i][j] = c_add(Btot.a[i][j], bs.a[i][j]);
            }
    }
    Mat Ptot_ex, Atot_ex;
    solve_exact(&Gtot, &Btot, lam, NULL, &Ptot_ex, &Atot_ex);
    // Balanced binary tree merge, re-quantizing to FP16 after each merge!
    Mat Pt[8], At[8];
    for (int s = 0; s < 8; s++) { Pt[s] = Ps[s]; At[s] = As[s]; }
    for (int stride = 1; stride < 8; stride *= 2) {
        for (int s = 0; s < 8; s += 2 * stride) {
            Mat pm, am;
            assert(merge_woodbury(&Pt[s], &At[s], &Pt[s + stride], &At[s + stride], 1.0, 1.0, lam, NULL, &pm, &am));
            mat_quant_f16(&pm); mat_quant_f16(&am);
            Pt[s] = pm; At[s] = am;
        }
    }
    // Sequential fold merge ((0+1)+2)...+7
    Mat Pf = Ps[0], Af = As[0];
    for (int s = 1; s < 8; s++) {
        Mat pm, am;
        assert(merge_woodbury(&Pf, &Af, &Ps[s], &As[s], 1.0, 1.0, lam, NULL, &pm, &am));
        mat_quant_f16(&pm); mat_quant_f16(&am);
        Pf = pm; Af = am;
    }
    printf("  8-shard Tree FP16 merge vs Exact: rel(P)=%.3e  rel(A)=%.3e\n",
           mat_rel_err(&Pt[0], &Ptot_ex), mat_rel_err(&At[0], &Atot_ex));
    printf("  8-shard Fold FP16 merge vs Exact: rel(P)=%.3e  rel(A)=%.3e\n",
           mat_rel_err(&Pf, &Ptot_ex), mat_rel_err(&Af, &Atot_ex));
    printf("  Tree vs Fold associativity diff : rel(P)=%.3e  rel(A)=%.3e\n",
           mat_rel_err(&Pt[0], &Pf), mat_rel_err(&At[0], &Af));

    printf("\n=== 4. Extreme Conditioning Stress (FP16 near-singular P: lam=1.2, N=50000, corr=0.999) ===\n");
    {
        double lam_e = 1.2;
        Mat g1, b1, p1, a1, g2, b2, p2, a2;
        gen_stream(50000, 0.999, lam_e, NULL, 0, &g1, &b1, &p1, &a1);
        gen_stream(50000, 0.999, lam_e, NULL, 0, &g2, &b2, &p2, &a2);
        Mat Gw, Bw, Pw_ex, Aw_ex;
        for (int i = 0; i < D; i++)
            for (int j = 0; j < D; j++) {
                Gw.a[i][j] = c_add(g1.a[i][j], g2.a[i][j]);
                Bw.a[i][j] = c_add(b1.a[i][j], b2.a[i][j]);
            }
        solve_exact(&Gw, &Bw, lam_e, NULL, &Pw_ex, &Aw_ex);
        Mat p1h = p1, a1h = a1, p2h = p2, a2h = a2;
        mat_quant_f16(&p1h); mat_quant_f16(&a1h);
        mat_quant_f16(&p2h); mat_quant_f16(&a2h);
        Mat Pw_wb, Aw_wb, Pw_inv, Aw_inv;
        int ok_wb = merge_woodbury(&p1h, &a1h, &p2h, &a2h, 1.0, 1.0, lam_e, NULL, &Pw_wb, &Aw_wb);
        int ok_inv = merge_naive_inv(&p1h, &a1h, &p2h, &a2h, 1.0, 1.0, lam_e, NULL, &Pw_inv, &Aw_inv);
        printf("  union(1,1) FP16: Woodbury(ok=%d, P=%.3e, A=%.3e) vs NaiveInv(ok=%d, P=%.3e, A=%.3e)\n",
               ok_wb, ok_wb ? mat_rel_err(&Pw_wb, &Pw_ex) : -1.0, ok_wb ? mat_rel_err(&Aw_wb, &Aw_ex) : -1.0,
               ok_inv, ok_inv ? mat_rel_err(&Pw_inv, &Pw_ex) : -1.0, ok_inv ? mat_rel_err(&Aw_inv, &Aw_ex) : -1.0);
        // Also convex(0.5, 0.5) on extreme rank-1 spike (P1 has eigenvalue ~1e-5 -> FP16 underflow/zero!)
        Mat P_sp1, P_sp2, A_sp1, A_sp2;
        mat_eye(&P_sp1, 1.0 / lam_e); mat_eye(&P_sp2, 1.0 / lam_e);
        mat_zero(&A_sp1); mat_zero(&A_sp2);
        // Exact rank-1 spike along e_0 with weight 1e8 -> P[0][0] = 1e-8 < 2^-25 -> rounds to exact 0.0 in FP16!
        P_sp1.a[0][0] = (C64){1.0 / (1e8 + lam_e), 0.0};
        P_sp2.a[0][0] = (C64){1.0 / (5e2 + lam_e), 0.0};
        A_sp1.a[0][0] = (C64){0.8, 0.2};
        A_sp2.a[0][0] = (C64){-0.4, 0.5};
        Mat Psp1h = P_sp1, Psp2h = P_sp2, Asp1h = A_sp1, Asp2h = A_sp2;
        mat_quant_f16(&Psp1h); mat_quant_f16(&Psp2h);
        mat_quant_f16(&Asp1h); mat_quant_f16(&Asp2h);
        Mat Pc_wb, Ac_wb, Pc_inv, Ac_inv;
        int okc_wb = merge_woodbury(&Psp1h, &Asp1h, &Psp2h, &Asp2h, 0.5, 0.5, lam_e, NULL, &Pc_wb, &Ac_wb);
        int okc_inv = merge_naive_inv(&Psp1h, &Asp1h, &Psp2h, &Asp2h, 0.5, 0.5, lam_e, NULL, &Pc_inv, &Ac_inv);
        printf("  FP16 rank-1 spike (P1[0,0]=1e-8 -> %.1e in FP16): Woodbury ok=%d (A[0,0]=%.3f%+.3fi, P[0,0]=%.1e) vs NaiveInv ok=%d\n",
               Psp1h.a[0][0].r, okc_wb, Ac_wb.a[0][0].r, Ac_wb.a[0][0].i, Pc_wb.a[0][0].r, okc_inv);
        fflush(stdout);
        assert(okc_wb == 1 && okc_inv == 0);
        assert(fabs(Ac_wb.a[0][0].r - 0.8) < 1e-2 && fabs(Ac_wb.a[0][0].i - 0.2) < 1e-2);
    }
    printf("ALL EXACT MERGE & PRIOR TESTS PASSED.\n");
    return 0;
}
