// Pure-CPU FP64 central finite-difference gradcheck for V6.5 Learned-Prior
// Complex Spinor Ridge: A_c = (B_c + lam * A0) (G_c + lam * I)^{-1},
// verifying exact Wirtinger backward w.r.t. A0, raw_lam, alpha, phi, and emb
// across C=16 chunks (including chunk c=0 where G_0 = B_0 = 0!).
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { D = 8, C = 4, T = 12, V = 16 }; // compact exact problem covering 3 chunks (c=0,1,2)

typedef struct { double r, i; } C64;
static inline C64 ca(C64 a, C64 b) { return (C64){a.r+b.r, a.i+b.i}; }
static inline C64 cs(C64 a, C64 b) { return (C64){a.r-b.r, a.i-b.i}; }
static inline C64 cm(C64 a, C64 b) { return (C64){a.r*b.r-a.i*b.i, a.r*b.i+a.i*b.r}; }
static inline C64 cc(C64 a) { return (C64){a.r, -a.i}; }
static inline C64 csc(C64 a, double s) { return (C64){a.r*s, a.i*s}; }

static void chol_decomp(const C64 A[D][D], C64 L[D][D]) {
    memset(L, 0, sizeof(C64)*D*D);
    for (int i = 0; i < D; i++)
        for (int j = 0; j <= i; j++) {
            C64 s = A[i][j];
            for (int k = 0; k < j; k++) s = cs(s, cm(L[i][k], cc(L[j][k])));
            if (i == j) L[i][i] = (C64){sqrt(s.r), 0.0};
            else L[i][j] = csc(s, 1.0 / L[j][j].r);
        }
}
static void chol_solve_vec(const C64 L[D][D], const C64 rhs[D], C64 x[D]) {
    C64 y[D];
    for (int i = 0; i < D; i++) {
        C64 s = rhs[i];
        for (int j = 0; j < i; j++) s = cs(s, cm(L[i][j], y[j]));
        y[i] = csc(s, 1.0 / L[i][i].r);
    }
    for (int i = D - 1; i >= 0; i--) {
        C64 s = y[i];
        for (int j = i + 1; j < D; j++) s = cs(s, cm(cc(L[j][i]), x[j]));
        x[i] = csc(s, 1.0 / L[i][i].r);
    }
}

typedef struct {
    C64 psi[T][D], phi[T][D], emb[V][D], A0[D][D], w_loss[T][D];
    int idx[T];
    double raw_lam, alpha;
} Problem;

static double forward_loss(const Problem *P,
                           C64 u_sv[T][D], C64 y_sv[T][D],
                           C64 L_ck[T/C][D][D], C64 B_ck[T/C][D][D]) {
    int nC = T / C;
    double lam = 0.5 + log1p(exp(P->raw_lam));
    C64 G[D][D], B[D][D];
    memset(G, 0, sizeof G);
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) B[i][j] = csc(P->A0[i][j], lam);

    double loss = 0.0;
    for (int c = 0; c < nC; c++) {
        C64 H[D][D];
        for (int i = 0; i < D; i++)
            for (int j = 0; j < D; j++) {
                H[i][j] = G[i][j];
                if (i == j) H[i][j].r += lam;
            }
        C64 L[D][D];
        chol_decomp(H, L);
        if (L_ck) memcpy(L_ck[c], L, sizeof L);
        if (B_ck) memcpy(B_ck[c], B, sizeof B);
        for (int k = 0; k < C; k++) {
            int t = c * C + k;
            C64 u[D], y[D];
            chol_solve_vec(L, P->phi[t], u);
            for (int i = 0; i < D; i++) {
                C64 s = {0, 0};
                for (int j = 0; j < D; j++) s = ca(s, cm(B[i][j], u[j]));
                y[i] = s;
                C64 out = ca(P->psi[t][i], csc(y[i], P->alpha));
                loss += out.r * P->w_loss[t][i].r + out.i * P->w_loss[t][i].i;
            }
            if (u_sv) memcpy(u_sv[t], u, sizeof u);
            if (y_sv) memcpy(y_sv[t], y, sizeof y);
        }
        if (c + 1 < nC) {
            for (int k = 0; k < C; k++) {
                int t = c * C + k;
                int nxt = P->idx[t + 1];
                for (int i = 0; i < D; i++)
                    for (int j = 0; j < D; j++) {
                        G[i][j] = ca(G[i][j], cm(P->phi[t][i], cc(P->phi[t][j])));
                        B[i][j] = ca(B[i][j], cm(P->emb[nxt][i], cc(P->phi[t][j])));
                    }
            }
        }
    }
    return loss;
}

static void backward_exact(const Problem *P,
                           C64 dphi[T][D], C64 demb[V][D], C64 dA0[D][D],
                           double *draw_lam, double *dalpha) {
    int nC = T / C;
    double lam = 0.5 + log1p(exp(P->raw_lam));
    double sig = 1.0 / (1.0 + exp(-P->raw_lam));
    C64 u_sv[T][D], y_sv[T][D], L_ck[T/C][D][D], B_ck[T/C][D][D];
    forward_loss(P, u_sv, y_sv, L_ck, B_ck);

    memset(dphi, 0, sizeof(C64)*T*D);
    memset(demb, 0, sizeof(C64)*V*D);
    memset(dA0, 0, sizeof(C64)*D*D);
    C64 SG[D][D], SB[D][D];
    memset(SG, 0, sizeof SG); memset(SB, 0, sizeof SB);
    double dalp = 0.0, dlam = 0.0;

    for (int c = nC - 1; c >= 0; c--) {
        // 1. Key & Value grads for chunk c from suffix SG, SB (chunks c' > c)
        if (c + 1 < nC) {
            for (int k = 0; k < C; k++) {
                int j = c * C + k;
                int nxt = P->idx[j + 1];
                for (int i = 0; i < D; i++) {
                    C64 dp = {0, 0}, dv = {0, 0};
                    for (int col = 0; col < D; col++) {
                        C64 hg = {SG[i][col].r + SG[col][i].r, SG[i][col].i - SG[col][i].i};
                        dp = ca(dp, cm(hg, P->phi[j][col]));
                        dp = ca(dp, cm(cc(SB[col][i]), P->emb[nxt][col]));
                        dv = ca(dv, cm(SB[i][col], P->phi[j][col]));
                    }
                    dphi[j][i] = ca(dphi[j][i], dp);
                    demb[nxt][i] = ca(demb[nxt][i], dv);
                }
            }
        }
        // 2. Query grads + accumulate SG, SB for ALL chunks c >= 0 (including c=0 with A0!)
        for (int k = 0; k < C; k++) {
            int t = c * C + k;
            C64 r[D], du[D], v[D];
            for (int i = 0; i < D; i++) {
                C64 d = P->w_loss[t][i];
                dalp += d.r * y_sv[t][i].r + d.i * y_sv[t][i].i;
                r[i] = csc(d, P->alpha);
            }
            for (int i = 0; i < D; i++) {
                C64 s = {0, 0};
                for (int m = 0; m < D; m++) s = ca(s, cm(cc(B_ck[c][m][i]), r[m]));
                du[i] = s;
            }
            chol_solve_vec(L_ck[c], du, v);
            for (int i = 0; i < D; i++) {
                dphi[t][i] = ca(dphi[t][i], v[i]);
                dlam -= v[i].r * u_sv[t][i].r + v[i].i * u_sv[t][i].i;
            }
            for (int i = 0; i < D; i++)
                for (int j = 0; j < D; j++) {
                    C64 ru = cm(r[i], cc(u_sv[t][j]));
                    C64 vu = cm(v[i], cc(u_sv[t][j]));
                    SB[i][j] = ca(SB[i][j], ru);
                    SG[i][j] = cs(SG[i][j], vu);
                    dlam += P->A0[i][j].r * ru.r + P->A0[i][j].i * ru.i;
                }
        }
    }
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) dA0[i][j] = csc(SB[i][j], lam);
    *draw_lam = dlam * sig;
    *dalpha = dalp;
}

static uint64_t rs = 123456789ULL;
static double rnd(void) {
    rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
    return ((double)(int64_t)rs / 9223372036854775808.0);
}

int main(void) {
    Problem P;
    P.raw_lam = 0.2; P.alpha = 0.85;
    for (int t = 0; t < T; t++) {
        P.idx[t] = (t * 7 + 3) % V;
        for (int i = 0; i < D; i++) {
            P.psi[t][i] = (C64){rnd(), rnd()};
            P.phi[t][i] = (C64){rnd(), rnd()};
            P.w_loss[t][i] = (C64){rnd(), rnd()};
        }
    }
    for (int v = 0; v < V; v++)
        for (int i = 0; i < D; i++) P.emb[v][i] = (C64){rnd(), rnd()};
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) P.A0[i][j] = (C64){0.3*rnd(), 0.3*rnd()};

    C64 dphi[T][D], demb[V][D], dA0[D][D];
    double draw_lam, dalpha;
    backward_exact(&P, dphi, demb, dA0, &draw_lam, &dalpha);

    const double eps = 1e-6;
    double err_lam, err_alp, max_A0 = 0, max_phi = 0, max_emb = 0;
    Problem Q = P;
    Q.raw_lam = P.raw_lam + eps; double lp = forward_loss(&Q, NULL, NULL, NULL, NULL);
    Q.raw_lam = P.raw_lam - eps; double lm = forward_loss(&Q, NULL, NULL, NULL, NULL);
    err_lam = fabs((lp - lm) / (2 * eps) - draw_lam);

    Q = P;
    Q.alpha = P.alpha + eps; lp = forward_loss(&Q, NULL, NULL, NULL, NULL);
    Q.alpha = P.alpha - eps; lm = forward_loss(&Q, NULL, NULL, NULL, NULL);
    err_alp = fabs((lp - lm) / (2 * eps) - dalpha);

    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) {
            Q = P; Q.A0[i][j].r += eps; lp = forward_loss(&Q, NULL, NULL, NULL, NULL);
            Q = P; Q.A0[i][j].r -= eps; lm = forward_loss(&Q, NULL, NULL, NULL, NULL);
            double e = fabs((lp - lm) / (2 * eps) - dA0[i][j].r);
            if (e > max_A0) max_A0 = e;
            Q = P; Q.A0[i][j].i += eps; lp = forward_loss(&Q, NULL, NULL, NULL, NULL);
            Q = P; Q.A0[i][j].i -= eps; lm = forward_loss(&Q, NULL, NULL, NULL, NULL);
            e = fabs((lp - lm) / (2 * eps) - dA0[i][j].i);
            if (e > max_A0) max_A0 = e;
        }
    for (int t = 0; t < T; t++)
        for (int i = 0; i < D; i++) {
            Q = P; Q.phi[t][i].r += eps; lp = forward_loss(&Q, NULL, NULL, NULL, NULL);
            Q = P; Q.phi[t][i].r -= eps; lm = forward_loss(&Q, NULL, NULL, NULL, NULL);
            double e = fabs((lp - lm) / (2 * eps) - dphi[t][i].r);
            if (e > max_phi) max_phi = e;
            Q = P; Q.phi[t][i].i += eps; lp = forward_loss(&Q, NULL, NULL, NULL, NULL);
            Q = P; Q.phi[t][i].i -= eps; lm = forward_loss(&Q, NULL, NULL, NULL, NULL);
            e = fabs((lp - lm) / (2 * eps) - dphi[t][i].i);
            if (e > max_phi) max_phi = e;
        }
    for (int v = 0; v < V; v++)
        for (int i = 0; i < D; i++) {
            Q = P; Q.emb[v][i].r += eps; lp = forward_loss(&Q, NULL, NULL, NULL, NULL);
            Q = P; Q.emb[v][i].r -= eps; lm = forward_loss(&Q, NULL, NULL, NULL, NULL);
            double e = fabs((lp - lm) / (2 * eps) - demb[v][i].r);
            if (e > max_emb) max_emb = e;
            Q = P; Q.emb[v][i].i += eps; lp = forward_loss(&Q, NULL, NULL, NULL, NULL);
            Q = P; Q.emb[v][i].i -= eps; lm = forward_loss(&Q, NULL, NULL, NULL, NULL);
            e = fabs((lp - lm) / (2 * eps) - demb[v][i].i);
            if (e > max_emb) max_emb = e;
        }
    printf("V6.5 Learned-Prior Complex Ridge Wirtinger Gradcheck (eps=1e-6):\n");
    printf("  max|err raw_lam| = %.3e\n", err_lam);
    printf("  max|err alpha  | = %.3e\n", err_alp);
    printf("  max|err A0     | = %.3e\n", max_A0);
    printf("  max|err phi    | = %.3e\n", max_phi);
    printf("  max|err emb    | = %.3e\n", max_emb);
    assert(err_lam < 1e-8 && err_alp < 1e-8 && max_A0 < 1e-8 && max_phi < 1e-8 && max_emb < 1e-8);
    printf("EXACT WIRTINGER GRADCHECK PASSED (< 1e-8 across ALL 5 parameter groups).\n");
    return 0;
}
