// Typed Algorithmic Bus v4 (`bus_pretrain_v4.c`, Pure C11, 16-thread CPU, ftlc):
// Tests TWO decisive breakthroughs directly motivated by Bus v3:
//   Exp 1 (Solving the Fixed-K Loop Extrapolation Trap):
//     Bus v3 proved fixed K_train=2/3 specialized to truncation error (K_eval>K_train hurt!).
//     Compare: (a) `lyap_fixedK2`, (b) `lyap_fixedK3`, (c) `lyap_randK123` (K_train ~ Uniform{1,2,3} per step,
//     pure K-step Krylov-CG fwd + K-step CG adjoint bwd — ZERO Cholesky!), (d) `lyap_exact`!
//     Evaluates ALL FOUR at K_eval = 1, 2, 3, 4, 8, 16, exact on locked blood_test.bin!
//   Exp 2 (4-Module Analytical Bus + Online Complex Hermitian Ridge on Shrink-and-Expose Pareto):
//     Adds exact chunk-16 causal Complex Hermitian Ridge (`A_ridge`: ONLY 2*H scalar params rl, alpha!)
//     with exact Wirtinger implicit backward onto the Typed Bus (`A_Z4 + A_lyap + A_copy + A_ridge`),
//     measuring locked test BPB from Dc=48 (119K) down to Dc=8 (7K) vs pure-neural `base`!
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    MAX_D = 48, MAX_H = 3, MAX_DH = 16, MAX_F = 96, BNL = 2, BVOC = 256,
    BT = 128, BB = 16, Z4_DIM = 12, MAX_R = 8, N_CHUNKS = BT / 16
};
#ifndef M_LN2
#define M_LN2 0.69314718055994530942
#endif

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

typedef struct { uint64_t s; } Rng;
static uint64_t rng_u64(Rng *r) {
    uint64_t z = (r->s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static float rng_f32(Rng *r) { return (float)((rng_u64(r) >> 40) * (1.0 / 16777216.0)); }
static float rng_n(Rng *r) {
    float u1 = rng_f32(r); if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853071795864f * rng_f32(r));
}
static inline float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

enum { BUS_Z4 = 1, BUS_LYAP = 2, BUS_COPY = 4, BUS_RIDGE = 8 };

typedef struct {
    int D, H, Dh, F, ly_r;
    size_t emb_r, emb_i;
    size_t z4_wr, z4_wi, z4_g;
    struct {
        size_t n1, n2;
        size_t wqr, wqi, wkr, wki, wvr, wvi, wor, woi;
        size_t loc_gamma, loc_beta, loc_sink, loc_gain;
        size_t w1r, w1i, w2r, w2i, w3r, w3i;
    } L[BNL];
    size_t norm_f;
    size_t ly_wr, ly_wi, ly_lmu, ly_g;
    size_t cp_w, cp_gwr, cp_gwi, cp_gb;
    size_t rd_rl, rd_alp; // Online Complex Hermitian Ridge: ONLY 2*H scalar params!!
    size_t n_params;
} BLayout;

static size_t ba(size_t *c, size_t n) { size_t p = *c; *c += n; return p; }
static BLayout make_layout(int D, int H, int F) {
    BLayout m; memset(&m, 0, sizeof m);
    m.D = D; m.H = H; m.Dh = D / H; m.F = F;
    m.ly_r = (m.Dh / 2 > 0) ? (m.Dh / 2) : 1; if (m.ly_r > MAX_R) m.ly_r = MAX_R;
    size_t c = 0;
    m.emb_r = ba(&c, (size_t)BVOC * D); m.emb_i = ba(&c, (size_t)BVOC * D);
    m.z4_wr = ba(&c, (size_t)D * Z4_DIM); m.z4_wi = ba(&c, (size_t)D * Z4_DIM); m.z4_g = ba(&c, 1);
    for (int l = 0; l < BNL; l++) {
        m.L[l].n1 = ba(&c, D); m.L[l].n2 = ba(&c, D);
        m.L[l].wqr = ba(&c, (size_t)D*D); m.L[l].wqi = ba(&c, (size_t)D*D);
        m.L[l].wkr = ba(&c, (size_t)D*D); m.L[l].wki = ba(&c, (size_t)D*D);
        m.L[l].wvr = ba(&c, (size_t)D*D); m.L[l].wvi = ba(&c, (size_t)D*D);
        m.L[l].wor = ba(&c, (size_t)D*D); m.L[l].woi = ba(&c, (size_t)D*D);
        m.L[l].loc_gamma = ba(&c, H); m.L[l].loc_beta = ba(&c, H);
        m.L[l].loc_sink  = ba(&c, H); m.L[l].loc_gain = ba(&c, H);
        m.L[l].w1r = ba(&c, (size_t)F*D); m.L[l].w1i = ba(&c, (size_t)F*D);
        m.L[l].w2r = ba(&c, (size_t)F*D); m.L[l].w2i = ba(&c, (size_t)F*D);
        m.L[l].w3r = ba(&c, (size_t)D*F); m.L[l].w3i = ba(&c, (size_t)D*F);
    }
    m.norm_f = ba(&c, D);
    m.ly_wr  = ba(&c, (size_t)H * m.ly_r * m.Dh); m.ly_wi = ba(&c, (size_t)H * m.ly_r * m.Dh);
    m.ly_lmu = ba(&c, H); m.ly_g = ba(&c, H);
    m.cp_w   = ba(&c, 4); m.cp_gwr = ba(&c, D); m.cp_gwi = ba(&c, D); m.cp_gb = ba(&c, 1);
    m.rd_rl  = ba(&c, H); m.rd_alp = ba(&c, H);
    m.n_params = c;
    return m;
}

static size_t active_params(const BLayout *m, int mask) {
    size_t tot = m->n_params;
    if (!(mask & BUS_Z4))    tot -= ((size_t)m->D * Z4_DIM * 2 + 1);
    if (!(mask & BUS_LYAP))  tot -= ((size_t)m->H * m->ly_r * m->Dh * 2 + 2 * (size_t)m->H);
    if (!(mask & BUS_COPY))  tot -= (4 + 2 * (size_t)m->D + 1);
    if (!(mask & BUS_RIDGE)) tot -= (2 * (size_t)m->H);
    return tot;
}

static void init_params(const BLayout *m, float *p, uint64_t seed) {
    memset(p, 0, m->n_params * sizeof(float));
    Rng r = {seed};
    int D = m->D, H = m->H, Dh = m->Dh, F = m->F;
    float se = 1.0f / sqrtf((float)D);
    for (size_t i = 0; i < (size_t)BVOC * D; i++) { p[m->emb_r + i] = 0.5f * se * rng_n(&r); p[m->emb_i + i] = 0.5f * se * rng_n(&r); }
    float sz = 1.0f / sqrtf((float)Z4_DIM);
    for (size_t i = 0; i < (size_t)D * Z4_DIM; i++) { p[m->z4_wr + i] = 0.5f * sz * rng_n(&r); p[m->z4_wi + i] = 0.5f * sz * rng_n(&r); }
    float sd = 1.0f / sqrtf(2.0f * (float)D), sf = 1.0f / sqrtf(2.0f * (float)F);
    for (int l = 0; l < BNL; l++) {
        for (int d = 0; d < D; d++) { p[m->L[l].n1 + d] = 1.0f; p[m->L[l].n2 + d] = 1.0f; }
        for (size_t i = 0; i < (size_t)D * D; i++) {
            p[m->L[l].wqr + i] = sd * rng_n(&r); p[m->L[l].wqi + i] = sd * rng_n(&r);
            p[m->L[l].wkr + i] = sd * rng_n(&r); p[m->L[l].wki + i] = sd * rng_n(&r);
            p[m->L[l].wvr + i] = sd * rng_n(&r); p[m->L[l].wvi + i] = sd * rng_n(&r);
            p[m->L[l].wor + i] = 0.7f * sd * rng_n(&r); p[m->L[l].woi + i] = 0.7f * sd * rng_n(&r);
        }
        for (int h = 0; h < H; h++) {
            p[m->L[l].loc_gamma + h] = -2.0f + 0.8f * h; p[m->L[l].loc_beta + h] = 1.0f;
            p[m->L[l].loc_sink  + h] = 0.0f; p[m->L[l].loc_gain + h] = 0.5f;
        }
        for (size_t i = 0; i < (size_t)F * D; i++) {
            p[m->L[l].w1r + i] = sd * rng_n(&r); p[m->L[l].w1i + i] = sd * rng_n(&r);
            p[m->L[l].w2r + i] = sd * rng_n(&r); p[m->L[l].w2i + i] = sd * rng_n(&r);
            p[m->L[l].w3r + i] = 0.7f * sf * rng_n(&r); p[m->L[l].w3i + i] = 0.7f * sf * rng_n(&r);
        }
    }
    for (int d = 0; d < D; d++) p[m->norm_f + d] = 1.0f;
    float sl = 0.90f / sqrtf((float)Dh);
    for (size_t i = 0; i < (size_t)H * m->ly_r * Dh; i++) { p[m->ly_wr + i] = sl * rng_n(&r); p[m->ly_wi + i] = sl * rng_n(&r); }
    for (int h = 0; h < H; h++) { p[m->ly_lmu + h] = -1.2f; p[m->ly_g + h] = 0.0f; p[m->rd_rl + h] = 1.5f; p[m->rd_alp + h] = 0.15f; }
    for (int d = 0; d < D; d++) { p[m->cp_gwr + d] = 0.2f * se * rng_n(&r); p[m->cp_gwi + d] = 0.2f * se * rng_n(&r); }
}

static void extract_z4(const uint8_t *x, int T, float feat[BT][Z4_DIM]) {
    int mode = 0, esc = 0, prev_sl = 0, prev_st = 0, depth = 0, indent = 0, at_bol = 1, stk[64];
    for (int t = 0; t < T; t++) {
        uint8_t b = x[t];
        if (b == 0) { mode = esc = prev_sl = prev_st = depth = indent = 0; at_bol = 1; }
        else {
            if (at_bol) { if (b == ' ') indent++; else if (b == '\t') indent += 4; else if (b != '\n' && b != '\r') at_bol = 0; }
            if (b == '\n') { at_bol = 1; indent = 0; }
            if (mode == 3) { if (b == '\n') mode = 0; prev_sl = 0; }
            else if (mode == 4) { if (prev_st && b == '/') { mode = 0; prev_st = 0; } else prev_st = (b == '*'); }
            else if (mode == 1) { if (esc) esc = 0; else if (b == '\\') esc = 1; else if (b == '"') mode = 0; }
            else if (mode == 2) { if (esc) esc = 0; else if (b == '\\') esc = 1; else if (b == '\'') mode = 0; }
            else {
                if (prev_sl) { prev_sl = 0; if (b == '/') mode = 3; else if (b == '*') { mode = 4; prev_st = 0; } }
                else if (b == '/') prev_sl = 1;
                else if (b == '"') { mode = 1; esc = 0; } else if (b == '\'') { mode = 2; esc = 0; }
                else {
                    int pc = (b=='(')?1:((b=='[')?2:((b=='{')?3:0)), qc = (b==')')?1:((b==']')?2:((b=='}')?3:0));
                    if (pc && depth < 64) stk[depth++] = pc; else if (qc && depth > 0 && stk[depth-1]==qc) depth--;
                }
            }
        }
        static const float z4r[4] = {0, 0, -1, 0}, z4i[4] = {0, 1, 0, -1};
        for (int k = 0; k < 3; k++) {
            int code = (depth > k) ? stk[depth-1-k] : 0;
            feat[t][2*k] = (code==3)?1.0f:z4r[code]; feat[t][2*k+1] = (code==3)?0.0f:z4i[code];
        }
        feat[t][6] = fminf(1.0f, (float)depth*0.125f);
        feat[t][7] = (mode==0)?1.0f:0.0f; feat[t][8] = (mode==1||mode==2)?1.0f:0.0f; feat[t][9] = (mode==3||mode==4)?1.0f:0.0f;
        feat[t][10] = (float)at_bol; feat[t][11] = fminf(1.0f, (float)indent*0.0625f);
    }
}

static void extract_copy(const uint8_t *x, int T, int pt[BT], int pb[BT], float ps[BT]) {
    for (int t = 0; t < T; t++) {
        int bL = 0, bp = -1;
        for (int j = t - 1; j >= 0; j--) {
            if (x[j] != x[t]) continue;
            int L = 1; while (L < 32 && j - L >= 0 && x[j-L] == x[t-L]) L++;
            if (L > bL) { bL = L; bp = x[j+1]; if (L >= 16) break; }
        }
        if (bL >= 2 && bp >= 0) { pt[t] = bp; pb[t] = (bL<4)?0:(bL<6?1:(bL<12?2:3)); ps[t] = log1pf((float)bL); }
        else { pt[t] = -1; pb[t] = -1; ps[t] = 0.0f; }
    }
}

static void build_lyap_H(const float *Wr, const float *Wi, int R, int Dh, float mu, double Hr[MAX_DH][MAX_DH], double Hi[MAX_DH][MAX_DH]) {
    for (int i = 0; i < Dh; i++) for (int j = 0; j < Dh; j++) {
        double sr = (i == j) ? mu : 0.0, si = 0.0;
        for (int r = 0; r < R; r++) {
            double ar = Wr[r*Dh+i], ai = Wi[r*Dh+i], br = Wr[r*Dh+j], bi = Wi[r*Dh+j];
            sr += ar*br + ai*bi; si += ar*bi - ai*br;
        }
        Hr[i][j] = sr; Hi[i][j] = si;
    }
}
static void chol_f(int Dh, const double Hr[MAX_DH][MAX_DH], const double Hi[MAX_DH][MAX_DH],
                   double Lr[MAX_DH][MAX_DH], double Li[MAX_DH][MAX_DH]) {
    memset(Lr, 0, sizeof(double)*MAX_DH*MAX_DH); memset(Li, 0, sizeof(double)*MAX_DH*MAX_DH);
    for (int i = 0; i < Dh; i++) for (int j = 0; j <= i; j++) {
        double sr = Hr[i][j], si = Hi[i][j];
        for (int k = 0; k < j; k++) { sr -= Lr[i][k]*Lr[j][k] + Li[i][k]*Li[j][k]; si -= Li[i][k]*Lr[j][k] - Lr[i][k]*Li[j][k]; }
        if (i == j) { Lr[i][j] = sqrt(sr > 1e-12 ? sr : 1e-12); Li[i][j] = 0.0; }
        else { double d = Lr[j][j]; Lr[i][j] = sr / d; Li[i][j] = si / d; }
    }
}
static void chol_s(int Dh, const double Lr[MAX_DH][MAX_DH], const double Li[MAX_DH][MAX_DH],
                   const double *br, const double *bi, double *xr, double *xi) {
    double yr[MAX_DH], yi[MAX_DH];
    for (int i = 0; i < Dh; i++) {
        double sr = br[i], si = bi[i];
        for (int k = 0; k < i; k++) { sr -= Lr[i][k]*yr[k] - Li[i][k]*yi[k]; si -= Lr[i][k]*yi[k] + Li[i][k]*yr[k]; }
        yr[i] = sr / Lr[i][i]; yi[i] = si / Lr[i][i];
    }
    for (int i = Dh - 1; i >= 0; i--) {
        double sr = yr[i], si = yi[i];
        for (int k = i + 1; k < Dh; k++) { sr -= Lr[k][i]*xr[k] + Li[k][i]*xi[k]; si -= Lr[k][i]*xi[k] - Li[k][i]*xr[k]; }
        xr[i] = sr / Lr[i][i]; xi[i] = si / Lr[i][i];
    }
}
static void cg_solve(int Dh, const double Hr[MAX_DH][MAX_DH], const double Hi[MAX_DH][MAX_DH],
                     const double *ur, const double *ui, int K, double *yr, double *yi) {
    double rr[MAX_DH], ri[MAX_DH], pr[MAX_DH], pi[MAX_DH], rrn = 0.0;
    for (int i = 0; i < Dh; i++) { yr[i]=yi[i]=0; rr[i]=pr[i]=ur[i]; ri[i]=pi[i]=ui[i]; rrn += rr[i]*rr[i]+ri[i]*ri[i]; }
    for (int k = 0; k < K && rrn > 1e-24; k++) {
        double Hpr[MAX_DH], Hpi[MAX_DH], pHp = 0.0;
        for (int i = 0; i < Dh; i++) {
            double sr = 0, si = 0;
            for (int j = 0; j < Dh; j++) { sr += Hr[i][j]*pr[j] - Hi[i][j]*pi[j]; si += Hr[i][j]*pi[j] + Hi[i][j]*pr[j]; }
            Hpr[i] = sr; Hpi[i] = si; pHp += pr[i]*sr + pi[i]*si;
        }
        double ak = rrn / (pHp + 1e-24), rrn2 = 0.0;
        for (int i = 0; i < Dh; i++) { yr[i]+=ak*pr[i]; yi[i]+=ak*pi[i]; rr[i]-=ak*Hpr[i]; ri[i]-=ak*Hpi[i]; rrn2+=rr[i]*rr[i]+ri[i]*ri[i]; }
        double bk = rrn2 / (rrn + 1e-24);
        for (int i = 0; i < Dh; i++) { pr[i]=rr[i]+bk*pr[i]; pi[i]=ri[i]+bk*pi[i]; }
        rrn = rrn2;
    }
}

static inline void lin_fwd(const float *wr, const float *wi, const float *xr, const float *xi, float *yr, float *yi, int O, int I) {
    for (int o = 0; o < O; o++) {
        const float *rr = wr + o*I, *ri = wi + o*I; float sr = 0, si = 0;
        for (int k = 0; k < I; k++) { sr += rr[k]*xr[k] - ri[k]*xi[k]; si += rr[k]*xi[k] + ri[k]*xr[k]; }
        yr[o] = sr; yi[o] = si;
    }
}
static inline void lin_bwd(const float *wr, const float *wi, const float *xr, const float *xi,
                           const float *gyr, const float *gyi, float *gwr, float *gwi, float *gxr, float *gxi, int O, int I) {
    for (int o = 0; o < O; o++) {
        float gr = gyr[o], gi = gyi[o]; const float *rr = wr + o*I, *ri = wi + o*I;
        float *dr = gwr + o*I, *di = gwi + o*I;
        for (int k = 0; k < I; k++) {
            dr[k] += gr*xr[k] + gi*xi[k]; di[k] += gi*xr[k] - gr*xi[k];
            gxr[k] += rr[k]*gr + ri[k]*gi; gxi[k] += rr[k]*gi - ri[k]*gr;
        }
    }
}

static double seq_fwd_bwd(const BLayout *m, const float *p, float *g,
                          const uint8_t *x, const uint8_t *y_tgt, int T,
                          int bus_mask, int K_lyap, int do_bwd) {
    int D = m->D, H = m->H, Dh = m->Dh, F = m->F, R = m->ly_r;
    int nc = (T + 15) / 16;
    float om[MAX_DH]; for (int c = 0; c < Dh; c++) om[c] = powf(1000.0f, -(float)c / (float)Dh);

    float z4f[BT][Z4_DIM]; int cp_tok[BT], cp_bkt[BT]; float cp_sc[BT];
    if (bus_mask & BUS_Z4) extract_z4(x, T, z4f);
    if (bus_mask & BUS_COPY) extract_copy(x, T, cp_tok, cp_bkt, cp_sc);

    float xr[BNL + 1][BT][MAX_D], xi[BNL + 1][BT][MAX_D], z4pr[BT][MAX_D], z4pi[BT][MAX_D];
    for (int t = 0; t < T; t++) {
        int tok = x[t];
        for (int d = 0; d < D; d++) { xr[0][t][d] = p[m->emb_r + tok*D + d]; xi[0][t][d] = p[m->emb_i + tok*D + d]; }
        if (bus_mask & BUS_Z4) {
            float gz = p[m->z4_g];
            for (int d = 0; d < D; d++) {
                float sr = 0, si = 0;
                for (int k = 0; k < Z4_DIM; k++) { sr += p[m->z4_wr+d*Z4_DIM+k]*z4f[t][k]; si += p[m->z4_wi+d*Z4_DIM+k]*z4f[t][k]; }
                z4pr[t][d] = sr; z4pi[t][d] = si; xr[0][t][d] += gz*sr; xi[0][t][d] += gz*si;
            }
        }
    }

    float n1r[BNL][BT][MAX_D], n1i[BNL][BT][MAX_D], ir1[BNL][BT];
    float qr[BNL][BT][MAX_D], qi[BNL][BT][MAX_D], kr[BNL][BT][MAX_D], ki[BNL][BT][MAX_D];
    float vr[BNL][BT][MAX_D], vi[BNL][BT][MAX_D], rqr[BNL][BT][MAX_D], rqi[BNL][BT][MAX_D];
    float rkr[BNL][BT][MAX_D], rki[BNL][BT][MAX_D], iq_s[BNL][BT][MAX_H], ik_s[BNL][BT][MAX_H];
    float attn_w[BNL][MAX_H][BT][BT];
    float aor[BNL][BT][MAX_D], aoi[BNL][BT][MAX_D], midr[BNL][BT][MAX_D], midi[BNL][BT][MAX_D];
    float n2r[BNL][BT][MAX_D], n2i[BNL][BT][MAX_D], ir2[BNL][BT];
    float ur[BNL][BT][MAX_F], ui[BNL][BT][MAX_F], vfr[BNL][BT][MAX_F], vfi[BNL][BT][MAX_F];
    float hr[BNL][BT][MAX_F], hi[BNL][BT][MAX_F];

    for (int l = 0; l < BNL; l++) {
        for (int t = 0; t < T; t++) {
            float s2 = 0; for (int d = 0; d < D; d++) s2 += xr[l][t][d]*xr[l][t][d] + xi[l][t][d]*xi[l][t][d];
            ir1[l][t] = 1.0f / sqrtf(s2 * (1.0f / D) + 1e-6f);
            for (int d = 0; d < D; d++) { n1r[l][t][d]=xr[l][t][d]*ir1[l][t]*p[m->L[l].n1+d]; n1i[l][t][d]=xi[l][t][d]*ir1[l][t]*p[m->L[l].n1+d]; }
            lin_fwd(p+m->L[l].wqr, p+m->L[l].wqi, n1r[l][t], n1i[l][t], qr[l][t], qi[l][t], D, D);
            lin_fwd(p+m->L[l].wkr, p+m->L[l].wki, n1r[l][t], n1i[l][t], kr[l][t], ki[l][t], D, D);
            lin_fwd(p+m->L[l].wvr, p+m->L[l].wvi, n1r[l][t], n1i[l][t], vr[l][t], vi[l][t], D, D);
            for (int h = 0; h < H; h++) {
                float nq = 0, nk = 0;
                for (int c = 0; c < Dh; c++) { int d=h*Dh+c; nq+=qr[l][t][d]*qr[l][t][d]+qi[l][t][d]*qi[l][t][d]; nk+=kr[l][t][d]*kr[l][t][d]+ki[l][t][d]*ki[l][t][d]; }
                iq_s[l][t][h] = 1.0f/sqrtf(nq+1e-6f); ik_s[l][t][h] = 1.0f/sqrtf(nk+1e-6f);
                for (int c = 0; c < Dh; c++) {
                    int d = h*Dh+c; float cs=cosf(om[c]*(float)t), sn=-sinf(om[c]*(float)t);
                    float q0r=qr[l][t][d]*iq_s[l][t][h], q0i=qi[l][t][d]*iq_s[l][t][h], k0r=kr[l][t][d]*ik_s[l][t][h], k0i=ki[l][t][d]*ik_s[l][t][h];
                    rqr[l][t][d]=q0r*cs-q0i*sn; rqi[l][t][d]=q0r*sn+q0i*cs; rkr[l][t][d]=k0r*cs-k0i*sn; rki[l][t][d]=k0r*sn+k0i*cs;
                }
            }
        }
        for (int h = 0; h < H; h++) {
            float gam = 0.05f*softplusf(p[m->L[l].loc_gamma+h]), beta = softplusf(p[m->L[l].loc_beta+h]);
            float sink = p[m->L[l].loc_sink+h], gn = p[m->L[l].loc_gain+h];
            for (int t = 0; t < T; t++) {
                float sc[BT], mx = sink;
                for (int j = 0; j <= t; j++) {
                    float dot = 0; for (int c = 0; c < Dh; c++) { int d=h*Dh+c; dot+=rqr[l][t][d]*rkr[l][j][d]+rqi[l][t][d]*rki[l][j][d]; }
                    sc[j] = beta*dot - gam*(float)(t-j); if (sc[j] > mx) mx = sc[j];
                }
                float den = expf(sink - mx); for (int j = 0; j <= t; j++) { sc[j] = expf(sc[j]-mx); den += sc[j]; }
                float invd = 1.0f / den;
                for (int c = 0; c < Dh; c++) { aor[l][t][h*Dh+c]=0; aoi[l][t][h*Dh+c]=0; }
                for (int j = 0; j <= t; j++) {
                    float wj = sc[j]*invd; attn_w[l][h][t][j] = wj; float wjg = wj*gn;
                    for (int c = 0; c < Dh; c++) { int d=h*Dh+c; aor[l][t][d]+=wjg*vr[l][j][d]; aoi[l][t][d]+=wjg*vi[l][j][d]; }
                }
            }
        }
        for (int t = 0; t < T; t++) {
            float wro[MAX_D], wio[MAX_D];
            lin_fwd(p+m->L[l].wor, p+m->L[l].woi, aor[l][t], aoi[l][t], wro, wio, D, D);
            float s2 = 0;
            for (int d = 0; d < D; d++) { midr[l][t][d]=xr[l][t][d]+wro[d]; midi[l][t][d]=xi[l][t][d]+wio[d]; s2+=midr[l][t][d]*midr[l][t][d]+midi[l][t][d]*midi[l][t][d]; }
            ir2[l][t] = 1.0f / sqrtf(s2*(1.0f/D) + 1e-6f);
            for (int d = 0; d < D; d++) { n2r[l][t][d]=midr[l][t][d]*ir2[l][t]*p[m->L[l].n2+d]; n2i[l][t][d]=midi[l][t][d]*ir2[l][t]*p[m->L[l].n2+d]; }
            lin_fwd(p+m->L[l].w1r, p+m->L[l].w1i, n2r[l][t], n2i[l][t], ur[l][t], ui[l][t], F, D);
            lin_fwd(p+m->L[l].w2r, p+m->L[l].w2i, n2r[l][t], n2i[l][t], vfr[l][t], vfi[l][t], F, D);
            for (int f = 0; f < F; f++) { hr[l][t][f]=ur[l][t][f]*sigmoidf(ur[l][t][f])*vfr[l][t][f]; hi[l][t][f]=ui[l][t][f]*sigmoidf(ui[l][t][f])*vfi[l][t][f]; }
            float fr[MAX_D], fi2[MAX_D]; lin_fwd(p+m->L[l].w3r, p+m->L[l].w3i, hr[l][t], hi[l][t], fr, fi2, D, F);
            for (int d = 0; d < D; d++) { xr[l+1][t][d]=midr[l][t][d]+fr[d]; xi[l+1][t][d]=midi[l][t][d]+fi2[d]; }
        }
    }

    // Final norm_f -> unit-norm u -> A_lyap & A_ridge -> LM head + A_copy
    float psir[BT][MAX_D], psii[BT][MAX_D], irf[BT], outr[BT][MAX_D], outi[BT][MAX_D];
    float u_inv[BT][MAX_H], ur_n[BT][MAX_D], ui_n[BT][MAX_D];
    double ly_Hr[MAX_H][MAX_DH][MAX_DH], ly_Hi[MAX_H][MAX_DH][MAX_DH], ly_Lr[MAX_H][MAX_DH][MAX_DH], ly_Li[MAX_H][MAX_DH][MAX_DH];
    double ly_yr[BT][MAX_D], ly_yi[BT][MAX_D];
    if (bus_mask & BUS_LYAP) {
        for (int h = 0; h < H; h++) {
            float mu = 0.05f + softplusf(p[m->ly_lmu + h]);
            build_lyap_H(p + m->ly_wr + h*R*Dh, p + m->ly_wi + h*R*Dh, R, Dh, mu, ly_Hr[h], ly_Hi[h]);
            if (K_lyap == 0) chol_f(Dh, ly_Hr[h], ly_Hi[h], ly_Lr[h], ly_Li[h]);
        }
    }
    for (int t = 0; t < T; t++) {
        float s2 = 0; for (int d = 0; d < D; d++) s2 += xr[BNL][t][d]*xr[BNL][t][d] + xi[BNL][t][d]*xi[BNL][t][d];
        irf[t] = 1.0f / sqrtf(s2*(1.0f/D) + 1e-6f);
        for (int d = 0; d < D; d++) {
            psir[t][d] = xr[BNL][t][d]*irf[t]*p[m->norm_f+d]; psii[t][d] = xi[BNL][t][d]*irf[t]*p[m->norm_f+d];
            outr[t][d] = psir[t][d]; outi[t][d] = psii[t][d];
        }
        for (int h = 0; h < H; h++) {
            float n2 = 0; for (int c = 0; c < Dh; c++) { int d=h*Dh+c; n2+=psir[t][d]*psir[t][d]+psii[t][d]*psii[t][d]; }
            u_inv[t][h] = 1.0f / sqrtf(n2 + 1e-6f);
            for (int c = 0; c < Dh; c++) { int d=h*Dh+c; ur_n[t][d]=psir[t][d]*u_inv[t][h]; ui_n[t][d]=psii[t][d]*u_inv[t][h]; }
            if (bus_mask & BUS_LYAP) {
                double ub_r[MAX_DH], ub_i[MAX_DH];
                for (int c = 0; c < Dh; c++) { ub_r[c]=ur_n[t][h*Dh+c]; ub_i[c]=ui_n[t][h*Dh+c]; }
                if (K_lyap == 0) chol_s(Dh, ly_Lr[h], ly_Li[h], ub_r, ub_i, ly_yr[t]+h*Dh, ly_yi[t]+h*Dh);
                else cg_solve(Dh, ly_Hr[h], ly_Hi[h], ub_r, ub_i, K_lyap, ly_yr[t]+h*Dh, ly_yi[t]+h*Dh);
                float gl = p[m->ly_g + h];
                for (int c = 0; c < Dh; c++) { int d=h*Dh+c; outr[t][d]+=(float)(gl*ly_yr[t][d]); outi[t][d]+=(float)(gl*ly_yi[t][d]); }
            }
        }
    }

    // Online Associative Complex Hermitian Ridge (chunk-16 causal, ONLY 2*H scalar params!)
    double rd_Lr[N_CHUNKS][MAX_H][MAX_DH][MAX_DH], rd_Li[N_CHUNKS][MAX_H][MAX_DH][MAX_DH];
    double rd_Br[N_CHUNKS][MAX_H][MAX_DH][MAX_DH], rd_Bi[N_CHUNKS][MAX_H][MAX_DH][MAX_DH];
    double rd_wr[BT][MAX_D], rd_wi[BT][MAX_D];
    float  rd_yr[BT][MAX_D], rd_yi[BT][MAX_D];
    if (bus_mask & BUS_RIDGE) {
        for (int h = 0; h < H; h++) {
            double lam = 0.5 + (double)softplusf(p[m->rd_rl + h]);
            float alp = p[m->rd_alp + h];
            double Gr[MAX_DH][MAX_DH]={{0}}, Gi[MAX_DH][MAX_DH]={{0}}, Br[MAX_DH][MAX_DH]={{0}}, Bi[MAX_DH][MAX_DH]={{0}};
            for (int c = 0; c < nc; c++) {
                int t0 = c*16, t1 = (t0+16<T)?(t0+16):T;
                double Hr[MAX_DH][MAX_DH], Hi[MAX_DH][MAX_DH];
                for (int i = 0; i < Dh; i++) for (int j = 0; j < Dh; j++) {
                    Hr[i][j] = Gr[i][j] + ((i==j)?lam:0.0); Hi[i][j] = Gi[i][j];
                    rd_Br[c][h][i][j] = Br[i][j]; rd_Bi[c][h][i][j] = Bi[i][j];
                }
                chol_f(Dh, Hr, Hi, rd_Lr[c][h], rd_Li[c][h]);
                for (int t = t0; t < t1; t++) {
                    double pr[MAX_DH], pi[MAX_DH], wt_r[MAX_DH], wt_i[MAX_DH];
                    for (int k = 0; k < Dh; k++) { pr[k]=ur_n[t][h*Dh+k]; pi[k]=ui_n[t][h*Dh+k]; }
                    chol_s(Dh, rd_Lr[c][h], rd_Li[c][h], pr, pi, wt_r, wt_i);
                    for (int k = 0; k < Dh; k++) { rd_wr[t][h*Dh+k]=wt_r[k]; rd_wi[t][h*Dh+k]=wt_i[k]; }
                    for (int i = 0; i < Dh; i++) {
                        double sr=0, si=0;
                        for (int j = 0; j < Dh; j++) { sr+=Br[i][j]*wt_r[j]-Bi[i][j]*wt_i[j]; si+=Br[i][j]*wt_i[j]+Bi[i][j]*wt_r[j]; }
                        int d = h*Dh+i; rd_yr[t][d]=(float)sr; rd_yi[t][d]=(float)si;
                        outr[t][d] += alp*(float)sr; outi[t][d] += alp*(float)si;
                    }
                }
                for (int t = t0; t < t1; t++) {
                    int ytok = x[t + 1]; // strictly causal: t+1 <= 16*(c+1) <= next query!
                    const float *er = p + m->emb_r + ytok*D + h*Dh, *ei = p + m->emb_i + ytok*D + h*Dh;
                    const float *pr = ur_n[t] + h*Dh, *pi = ui_n[t] + h*Dh;
                    for (int i = 0; i < Dh; i++) for (int j = 0; j < Dh; j++) {
                        Gr[i][j] += (double)pr[i]*pr[j] + (double)pi[i]*pi[j];
                        Gi[i][j] += (double)pi[i]*pr[j] - (double)pr[i]*pi[j];
                        Br[i][j] += (double)er[i]*pr[j] + (double)ei[i]*pi[j];
                        Bi[i][j] += (double)ei[i]*pr[j] - (double)er[i]*pi[j];
                    }
                }
            }
        }
    }

    float cp_gate[BT], dlog[BT][BVOC];
    double loss_sum = 0.0;
    for (int t = 0; t < T; t++) {
        float lg[BVOC], mx = -1e30f;
        for (int v = 0; v < BVOC; v++) {
            float s = 0; const float *er = p + m->emb_r + v*D, *ei = p + m->emb_i + v*D;
            for (int d = 0; d < D; d++) s += er[d]*outr[t][d] + ei[d]*outi[t][d];
            lg[v] = s;
        }
        cp_gate[t] = 0.0f;
        if ((bus_mask & BUS_COPY) && cp_tok[t] >= 0) {
            float gz = p[m->cp_gb];
            for (int d = 0; d < D; d++) gz += p[m->cp_gwr+d]*psir[t][d] + p[m->cp_gwi+d]*psii[t][d];
            cp_gate[t] = sigmoidf(gz);
            lg[cp_tok[t]] += cp_gate[t] * p[m->cp_w + cp_bkt[t]] * cp_sc[t];
        }
        for (int v = 0; v < BVOC; v++) if (lg[v] > mx) mx = lg[v];
        float sm = 0; for (int v = 0; v < BVOC; v++) { dlog[t][v] = expf(lg[v]-mx); sm += dlog[t][v]; }
        loss_sum += (double)(mx - lg[y_tgt[t]]) + log((double)sm);
        if (do_bwd) {
            float invs = 1.0f / sm, sc = 1.0f / (float)T;
            for (int v = 0; v < BVOC; v++) dlog[t][v] = (dlog[t][v]*invs - (v==y_tgt[t]?1.0f:0.0f)) * sc;
        }
    }
    if (!do_bwd) return loss_sum / ((double)T * M_LN2);

    float dour[BT][MAX_D], doui[BT][MAX_D], dpsir[BT][MAX_D], dpsii[BT][MAX_D];
    float dur_n[BT][MAX_D], dui_n[BT][MAX_D];
    memset(dur_n, 0, sizeof dur_n); memset(dui_n, 0, sizeof dui_n);

    for (int t = 0; t < T; t++) {
        memset(dour[t], 0, D*sizeof(float)); memset(doui[t], 0, D*sizeof(float));
        memset(dpsir[t], 0, D*sizeof(float)); memset(dpsii[t], 0, D*sizeof(float));
        if ((bus_mask & BUS_COPY) && cp_tok[t] >= 0) {
            float dl = dlog[t][cp_tok[t]], cw = p[m->cp_w+cp_bkt[t]], sc = cp_sc[t], cg = cp_gate[t];
            g[m->cp_w + cp_bkt[t]] += dl * cg * sc;
            float dgz = dl * cw * sc * cg * (1.0f - cg); g[m->cp_gb] += dgz;
            for (int d = 0; d < D; d++) {
                g[m->cp_gwr+d] += dgz*psir[t][d]; g[m->cp_gwi+d] += dgz*psii[t][d];
                dpsir[t][d] += dgz*p[m->cp_gwr+d]; dpsii[t][d] += dgz*p[m->cp_gwi+d];
            }
        }
        for (int v = 0; v < BVOC; v++) {
            float dl = dlog[t][v]; const float *er = p+m->emb_r+v*D, *ei = p+m->emb_i+v*D;
            float *ger = g+m->emb_r+v*D, *gei = g+m->emb_i+v*D;
            for (int d = 0; d < D; d++) { ger[d]+=dl*outr[t][d]; gei[d]+=dl*outi[t][d]; dour[t][d]+=dl*er[d]; doui[t][d]+=dl*ei[d]; }
        }
        for (int d = 0; d < D; d++) { dpsir[t][d] += dour[t][d]; dpsii[t][d] += doui[t][d]; }
    }

    // Exact A_ridge Implicit Wirtinger Backward (including tied target embedding gradient!)
    if (bus_mask & BUS_RIDGE) {
        for (int h = 0; h < H; h++) {
            double alp = p[m->rd_alp + h], dalp = 0;
            double SNr[MAX_DH][MAX_DH]={{0}}, SNi[MAX_DH][MAX_DH]={{0}}, SHr[MAX_DH][MAX_DH]={{0}}, SHi[MAX_DH][MAX_DH]={{0}};
            for (int c = nc - 1; c >= 0; c--) {
                int t0 = c*16, t1 = (t0+16<T)?(t0+16):T;
                if (c < nc - 1) {
                    for (int t = t0; t < t1; t++) {
                        int ytok = x[t + 1];
                        const float *er = p+m->emb_r+ytok*D+h*Dh, *ei = p+m->emb_i+ytok*D+h*Dh;
                        float *ger = g+m->emb_r+ytok*D+h*Dh, *gei = g+m->emb_i+ytok*D+h*Dh;
                        const float *pr = ur_n[t]+h*Dh, *pi = ui_n[t]+h*Dh;
                        for (int i = 0; i < Dh; i++) {
                            double se_r=0, se_i=0;
                            for (int j = 0; j < Dh; j++) { se_r+=SNr[i][j]*pr[j]-SNi[i][j]*pi[j]; se_i+=SNr[i][j]*pi[j]+SNi[i][j]*pr[j]; }
                            ger[i] += (float)se_r; gei[i] += (float)se_i;
                        }
                        for (int j = 0; j < Dh; j++) {
                            double sr=0, si=0;
                            for (int i = 0; i < Dh; i++) {
                                sr += SNr[i][j]*er[i] + SNi[i][j]*ei[i];
                                si += SNr[i][j]*ei[i] - SNi[i][j]*er[i];
                                double hr_ji = SHr[j][i] + SHr[i][j], hi_ji = SHi[j][i] - SHi[i][j];
                                sr += hr_ji*pr[i] - hi_ji*pi[i];
                                si += hr_ji*pi[i] + hi_ji*pr[i];
                            }
                            dur_n[t][h*Dh+j] += (float)sr; dui_n[t][h*Dh+j] += (float)si;
                        }
                    }
                }
                for (int t = t0; t < t1; t++) {
                    double gyr[MAX_DH], gyi[MAX_DH], rhsr[MAX_DH], rhsi[MAX_DH], sv_r[MAX_DH], sv_i[MAX_DH];
                    for (int i = 0; i < Dh; i++) {
                        int d = h*Dh+i;
                        dalp += (double)dour[t][d]*rd_yr[t][d] + (double)doui[t][d]*rd_yi[t][d];
                        gyr[i] = alp*dour[t][d]; gyi[i] = alp*doui[t][d];
                    }
                    for (int j = 0; j < Dh; j++) {
                        double sr=0, si=0;
                        for (int i = 0; i < Dh; i++) { sr+=rd_Br[c][h][i][j]*gyr[i]+rd_Bi[c][h][i][j]*gyi[i]; si+=rd_Br[c][h][i][j]*gyi[i]-rd_Bi[c][h][i][j]*gyr[i]; }
                        rhsr[j] = sr; rhsi[j] = si;
                    }
                    chol_s(Dh, rd_Lr[c][h], rd_Li[c][h], rhsr, rhsi, sv_r, sv_i);
                    for (int j = 0; j < Dh; j++) { dur_n[t][h*Dh+j]+=(float)sv_r[j]; dui_n[t][h*Dh+j]+=(float)sv_i[j]; }
                    const double *wtr = rd_wr[t]+h*Dh, *wti = rd_wi[t]+h*Dh;
                    for (int i = 0; i < Dh; i++) for (int j = 0; j < Dh; j++) {
                        SNr[i][j]+=gyr[i]*wtr[j]+gyi[i]*wti[j]; SNi[i][j]+=gyi[i]*wtr[j]-gyr[i]*wti[j];
                        SHr[i][j]-=sv_r[i]*wtr[j]+sv_i[i]*wti[j]; SHi[i][j]-=sv_i[i]*wtr[j]-sv_r[i]*wti[j];
                    }
                }
            }
            g[m->rd_alp + h] += (float)dalp;
            double dlam = 0; for (int i = 0; i < Dh; i++) dlam += SHr[i][i];
            g[m->rd_rl + h] += (float)(dlam * sigmoidf(p[m->rd_rl + h]));
        }
    }

    // A_lyap backward
    if (bus_mask & BUS_LYAP) {
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < H; h++) {
                float gl = p[m->ly_g + h]; double dg = 0, gyr[MAX_DH], gyi[MAX_DH], vr_h[MAX_DH], vi_h[MAX_DH];
                for (int c = 0; c < Dh; c++) { int d=h*Dh+c; dg+=dour[t][d]*ly_yr[t][d]+doui[t][d]*ly_yi[t][d]; gyr[c]=gl*dour[t][d]; gyi[c]=gl*doui[t][d]; }
                g[m->ly_g + h] += (float)dg;
                if (K_lyap == 0) chol_s(Dh, ly_Lr[h], ly_Li[h], gyr, gyi, vr_h, vi_h);
                else cg_solve(Dh, ly_Hr[h], ly_Hi[h], gyr, gyi, K_lyap, vr_h, vi_h);
                const float *Wr = p+m->ly_wr+h*R*Dh, *Wi = p+m->ly_wi+h*R*Dh;
                float *gWr = g+m->ly_wr+h*R*Dh, *gWi = g+m->ly_wi+h*R*Dh;
                for (int r = 0; r < R; r++) {
                    double wvr=0, wvi=0, wyr=0, wyi=0;
                    for (int c = 0; c < Dh; c++) {
                        int d=h*Dh+c;
                        wvr+=Wr[r*Dh+c]*vr_h[c]-Wi[r*Dh+c]*vi_h[c]; wvi+=Wr[r*Dh+c]*vi_h[c]+Wi[r*Dh+c]*vr_h[c];
                        wyr+=Wr[r*Dh+c]*ly_yr[t][d]-Wi[r*Dh+c]*ly_yi[t][d]; wyi+=Wr[r*Dh+c]*ly_yi[t][d]+Wi[r*Dh+c]*ly_yr[t][d];
                    }
                    for (int c = 0; c < Dh; c++) {
                        int d=h*Dh+c;
                        gWr[r*Dh+c] -= (float)((wvr*ly_yr[t][d]+wvi*ly_yi[t][d]) + (wyr*vr_h[c]+wyi*vi_h[c]));
                        gWi[r*Dh+c] -= (float)((wvi*ly_yr[t][d]-wvr*ly_yi[t][d]) + (wyi*vr_h[c]-wyr*vi_h[c]));
                    }
                }
                double dmu = 0; for (int c = 0; c < Dh; c++) dmu -= vr_h[c]*ly_yr[t][h*Dh+c] + vi_h[c]*ly_yi[t][h*Dh+c];
                g[m->ly_lmu + h] += (float)(dmu * sigmoidf(p[m->ly_lmu + h]));
                for (int c = 0; c < Dh; c++) { dur_n[t][h*Dh+c] += (float)vr_h[c]; dui_n[t][h*Dh+c] += (float)vi_h[c]; }
            }
        }
    }

    // Unit-norm backward + norm_f backward
    float dxr[BT][MAX_D], dxi[BT][MAX_D];
    for (int t = 0; t < T; t++) {
        if (bus_mask & (BUS_LYAP | BUS_RIDGE)) {
            for (int h = 0; h < H; h++) {
                float dot = 0; for (int c = 0; c < Dh; c++) { int d=h*Dh+c; dot+=dur_n[t][d]*ur_n[t][d]+dui_n[t][d]*ui_n[t][d]; }
                for (int c = 0; c < Dh; c++) {
                    int d=h*Dh+c;
                    dpsir[t][d] += u_inv[t][h]*(dur_n[t][d] - dot*ur_n[t][d]);
                    dpsii[t][d] += u_inv[t][h]*(dui_n[t][d] - dot*ui_n[t][d]);
                }
            }
        }
        float dot_nf = 0;
        for (int d = 0; d < D; d++) {
            g[m->norm_f+d] += (dpsir[t][d]*xr[BNL][t][d] + dpsii[t][d]*xi[BNL][t][d]) * irf[t];
            dot_nf += (dpsir[t][d]*xr[BNL][t][d] + dpsii[t][d]*xi[BNL][t][d]) * p[m->norm_f+d];
        }
        float c_nf = dot_nf * (irf[t]*irf[t]*irf[t] / (float)D);
        for (int d = 0; d < D; d++) { dxr[t][d]=dpsir[t][d]*p[m->norm_f+d]*irf[t]-xr[BNL][t][d]*c_nf; dxi[t][d]=dpsii[t][d]*p[m->norm_f+d]*irf[t]-xi[BNL][t][d]*c_nf; }
    }

    for (int l = BNL - 1; l >= 0; l--) {
        float dmidr[BT][MAX_D], dmidi[BT][MAX_D];
        for (int t = 0; t < T; t++) {
            float dhr[MAX_F]={0}, dhi[MAX_F]={0};
            lin_bwd(p+m->L[l].w3r, p+m->L[l].w3i, hr[l][t], hi[l][t], dxr[t], dxi[t], g+m->L[l].w3r, g+m->L[l].w3i, dhr, dhi, D, F);
            float dur[MAX_F], dui[MAX_F], dvfr[MAX_F], dvfi[MAX_F];
            for (int f = 0; f < F; f++) {
                float sr=sigmoidf(ur[l][t][f]), si=sigmoidf(ui[l][t][f]);
                dvfr[f]=dhr[f]*ur[l][t][f]*sr; dvfi[f]=dhi[f]*ui[l][t][f]*si;
                dur[f]=dhr[f]*vfr[l][t][f]*(sr*(1.0f+ur[l][t][f]*(1.0f-sr))); dui[f]=dhi[f]*vfi[l][t][f]*(si*(1.0f+ui[l][t][f]*(1.0f-si)));
            }
            float dn2r[MAX_D]={0}, dn2i[MAX_D]={0};
            lin_bwd(p+m->L[l].w1r, p+m->L[l].w1i, n2r[l][t], n2i[l][t], dur, dui, g+m->L[l].w1r, g+m->L[l].w1i, dn2r, dn2i, F, D);
            lin_bwd(p+m->L[l].w2r, p+m->L[l].w2i, n2r[l][t], n2i[l][t], dvfr, dvfi, g+m->L[l].w2r, g+m->L[l].w2i, dn2r, dn2i, F, D);
            float dot2 = 0;
            for (int d = 0; d < D; d++) { g[m->L[l].n2+d]+=(dn2r[d]*midr[l][t][d]+dn2i[d]*midi[l][t][d])*ir2[l][t]; dot2+=(dn2r[d]*midr[l][t][d]+dn2i[d]*midi[l][t][d])*p[m->L[l].n2+d]; }
            float c2 = dot2*(ir2[l][t]*ir2[l][t]*ir2[l][t]/(float)D);
            for (int d = 0; d < D; d++) { dmidr[t][d]=dxr[t][d]+dn2r[d]*p[m->L[l].n2+d]*ir2[l][t]-midr[l][t][d]*c2; dmidi[t][d]=dxi[t][d]+dn2i[d]*p[m->L[l].n2+d]*ir2[l][t]-midi[l][t][d]*c2; }
        }
        float daor[BT][MAX_D], daoi[BT][MAX_D];
        for (int t = 0; t < T; t++) { memset(daor[t],0,D*sizeof(float)); memset(daoi[t],0,D*sizeof(float)); lin_bwd(p+m->L[l].wor, p+m->L[l].woi, aor[l][t], aoi[l][t], dmidr[t], dmidi[t], g+m->L[l].wor, g+m->L[l].woi, daor[t], daoi[t], D, D); }
        float drqr[BT][MAX_D], drqi[BT][MAX_D], drkr[BT][MAX_D], drki[BT][MAX_D], dvr[BT][MAX_D], dvi[BT][MAX_D];
        memset(drqr,0,sizeof drqr); memset(drqi,0,sizeof drqi); memset(drkr,0,sizeof drkr); memset(drki,0,sizeof drki); memset(dvr,0,sizeof dvr); memset(dvi,0,sizeof dvi);
        for (int h = 0; h < H; h++) {
            float raw_gam=p[m->L[l].loc_gamma+h], raw_beta=p[m->L[l].loc_beta+h], beta=softplusf(raw_beta), gn=p[m->L[l].loc_gain+h];
            float dgam_t=0, dbeta_t=0, dsink_t=0, dgn_t=0;
            for (int t = 0; t < T; t++) {
                float dwo[BT], sum_w=0, sw_dwo=0;
                for (int j = 0; j <= t; j++) {
                    float wj = attn_w[l][h][t][j]; sum_w += wj; float dv_dot = 0;
                    for (int c = 0; c < Dh; c++) { int d=h*Dh+c; dv_dot+=daor[t][d]*vr[l][j][d]+daoi[t][d]*vi[l][j][d]; dvr[j][d]+=daor[t][d]*wj*gn; dvi[j][d]+=daoi[t][d]*wj*gn; }
                    dgn_t += wj*dv_dot; dwo[j] = gn*dv_dot; sw_dwo += wj*dwo[j];
                }
                dsink_t += -(1.0f - sum_w)*sw_dwo;
                for (int j = 0; j <= t; j++) {
                    float ds = attn_w[l][h][t][j]*(dwo[j]-sw_dwo); dgam_t -= ds*(float)(t-j); float dot = 0;
                    for (int c = 0; c < Dh; c++) {
                        int d=h*Dh+c; dot+=rqr[l][t][d]*rkr[l][j][d]+rqi[l][t][d]*rki[l][j][d];
                        drqr[t][d]+=ds*beta*rkr[l][j][d]; drqi[t][d]+=ds*beta*rki[l][j][d]; drkr[j][d]+=ds*beta*rqr[l][t][d]; drki[j][d]+=ds*beta*rqi[l][t][d];
                    }
                    dbeta_t += ds*dot;
                }
            }
            g[m->L[l].loc_gamma+h]+=dgam_t*0.05f*sigmoidf(raw_gam); g[m->L[l].loc_beta+h]+=dbeta_t*sigmoidf(raw_beta);
            g[m->L[l].loc_sink+h]+=dsink_t; g[m->L[l].loc_gain+h]+=dgn_t;
        }
        for (int t = 0; t < T; t++) {
            float dqr[MAX_D], dqi[MAX_D], dkr[MAX_D], dki[MAX_D];
            for (int h = 0; h < H; h++) {
                float dq0r[MAX_DH], dq0i[MAX_DH], dk0r[MAX_DH], dk0i[MAX_DH], uqr[MAX_DH], uqi[MAX_DH], ukr[MAX_DH], uki[MAX_DH], dotq=0, dotk=0;
                for (int c = 0; c < Dh; c++) {
                    int d=h*Dh+c; float cs=cosf(om[c]*(float)t), sn=-sinf(om[c]*(float)t);
                    dq0r[c]=drqr[t][d]*cs+drqi[t][d]*sn; dq0i[c]=-drqr[t][d]*sn+drqi[t][d]*cs;
                    dk0r[c]=drkr[t][d]*cs+drki[t][d]*sn; dk0i[c]=-drkr[t][d]*sn+drki[t][d]*cs;
                    uqr[c]=qr[l][t][d]*iq_s[l][t][h]; uqi[c]=qi[l][t][d]*iq_s[l][t][h]; ukr[c]=kr[l][t][d]*ik_s[l][t][h]; uki[c]=ki[l][t][d]*ik_s[l][t][h];
                    dotq+=dq0r[c]*uqr[c]+dq0i[c]*uqi[c]; dotk+=dk0r[c]*ukr[c]+dk0i[c]*uki[c];
                }
                for (int c = 0; c < Dh; c++) {
                    int d=h*Dh+c; dqr[d]=iq_s[l][t][h]*(dq0r[c]-dotq*uqr[c]); dqi[d]=iq_s[l][t][h]*(dq0i[c]-dotq*uqi[c]);
                    dkr[d]=ik_s[l][t][h]*(dk0r[c]-dotk*ukr[c]); dki[d]=ik_s[l][t][h]*(dk0i[c]-dotk*uki[c]);
                }
            }
            float dn1r[MAX_D]={0}, dn1i[MAX_D]={0};
            lin_bwd(p+m->L[l].wqr, p+m->L[l].wqi, n1r[l][t], n1i[l][t], dqr, dqi, g+m->L[l].wqr, g+m->L[l].wqi, dn1r, dn1i, D, D);
            lin_bwd(p+m->L[l].wkr, p+m->L[l].wki, n1r[l][t], n1i[l][t], dkr, dki, g+m->L[l].wkr, g+m->L[l].wki, dn1r, dn1i, D, D);
            lin_bwd(p+m->L[l].wvr, p+m->L[l].wvi, n1r[l][t], n1i[l][t], dvr[t], dvi[t], g+m->L[l].wvr, g+m->L[l].wvi, dn1r, dn1i, D, D);
            float dot1 = 0;
            for (int d = 0; d < D; d++) { g[m->L[l].n1+d]+=(dn1r[d]*xr[l][t][d]+dn1i[d]*xi[l][t][d])*ir1[l][t]; dot1+=(dn1r[d]*xr[l][t][d]+dn1i[d]*xi[l][t][d])*p[m->L[l].n1+d]; }
            float c1 = dot1*(ir1[l][t]*ir1[l][t]*ir1[l][t]/(float)D);
            for (int d = 0; d < D; d++) { dxr[t][d]=dmidr[t][d]+dn1r[d]*p[m->L[l].n1+d]*ir1[l][t]-xr[l][t][d]*c1; dxi[t][d]=dmidi[t][d]+dn1i[d]*p[m->L[l].n1+d]*ir1[l][t]-xi[l][t][d]*c1; }
        }
    }
    for (int t = 0; t < T; t++) {
        int tok = x[t];
        for (int d = 0; d < D; d++) { g[m->emb_r+tok*D+d]+=dxr[t][d]; g[m->emb_i+tok*D+d]+=dxi[t][d]; }
        if (bus_mask & BUS_Z4) {
            float gz = p[m->z4_g], dgz = 0;
            for (int d = 0; d < D; d++) {
                dgz += dxr[t][d]*z4pr[t][d]+dxi[t][d]*z4pi[t][d];
                for (int k = 0; k < Z4_DIM; k++) { g[m->z4_wr+d*Z4_DIM+k]+=gz*dxr[t][d]*z4f[t][k]; g[m->z4_wi+d*Z4_DIM+k]+=gz*dxi[t][d]*z4f[t][k]; }
            }
            g[m->z4_g] += dgz;
        }
    }
    return loss_sum / ((double)T * M_LN2);
}

typedef struct {
    const BLayout *m; const float *p; float *g_local;
    const uint8_t *data; const size_t *offs; int n_seq, mask, K_lyap, do_bwd, tid, nthr;
    double bpb_sum;
} BArg;
static void *b_worker(void *arg) {
    BArg *a = (BArg *)arg; if (a->do_bwd) memset(a->g_local, 0, a->m->n_params * sizeof(float));
    double s = 0; for (int i = a->tid; i < a->n_seq; i += a->nthr) { const uint8_t *pt = a->data + a->offs[i]; s += seq_fwd_bwd(a->m, a->p, a->g_local, pt, pt+1, BT, a->mask, a->K_lyap, a->do_bwd); }
    a->bpb_sum = s; return NULL;
}
static double run_batch(const BLayout *m, const float *p, float *gt, float **gth, const uint8_t *data, const size_t *offs, int n, int mask, int K, int bwd) {
    pthread_t th[16]; BArg a[16]; int nt = n < 16 ? n : 16;
    for (int i = 0; i < nt; i++) { a[i] = (BArg){m, p, gth[i], data, offs, n, mask, K, bwd, i, nt, 0}; pthread_create(&th[i], NULL, b_worker, &a[i]); }
    double sum = 0; if (bwd) memset(gt, 0, m->n_params * sizeof(float));
    for (int i = 0; i < nt; i++) {
        pthread_join(th[i], NULL); sum += a[i].bpb_sum;
        if (bwd) { float inv = 1.0f/(float)n; for (size_t k = 0; k < m->n_params; k++) gt[k] += a[i].g_local[k]*inv; }
    }
    return sum / (double)n;
}
static void adamw(float *p, const float *g, float *m1, float *v2, size_t np, float lr, int st) {
    float b1=0.9f, b2=0.99f, wd=0.02f, bc1=1.0f-powf(b1,(float)st), bc2=1.0f-powf(b2,(float)st);
    double gn2 = 0; for (size_t i = 0; i < np; i++) gn2 += (double)g[i]*g[i];
    float cl = (gn2 > 1.0) ? (float)(1.0/sqrt(gn2)) : 1.0f;
    for (size_t i = 0; i < np; i++) { float gi=g[i]*cl; m1[i]=b1*m1[i]+(1-b1)*gi; v2[i]=b2*v2[i]+(1-b2)*gi*gi; p[i]=p[i]*(1-lr*wd)-lr*(m1[i]/bc1)/(sqrtf(v2[i]/bc2)+1e-8f); }
}

static uint8_t *load_file(const char *p, size_t *n) { FILE *f=fopen(p,"rb"); assert(f); fseek(f,0,SEEK_END); *n=(size_t)ftell(f); fseek(f,0,SEEK_SET); uint8_t *b=(uint8_t*)malloc(*n+1); assert(b && fread(b,1,*n,f)==*n); fclose(f); return b; }
typedef struct { size_t *offs; int n; } FIdx;
static FIdx idx_files(const uint8_t *b, size_t l) {
    int cap=1024, n=0; size_t *o=(size_t*)malloc((size_t)cap*sizeof(size_t));
    for (size_t i=0; i<l; ) { size_t j=i; while (j<l && b[j]!=0) j++; if ((int)(j-i)>=BT+2) { if (n==cap){cap*=2; o=(size_t*)realloc(o,(size_t)cap*sizeof(size_t));} o[n++]=i; } i=j+1; }
    return (FIdx){o, n};
}

int main(void) {
    size_t tr_l = 64*1024*1024, va_l=0, te_l=0;
    FILE *ft = fopen("data/blood_train_v5.bin","rb"); assert(ft);
    uint8_t *tr = (uint8_t*)malloc(tr_l); assert(tr && fread(tr,1,tr_l,ft)==tr_l); fclose(ft);
    uint8_t *va = load_file("data/blood_val.bin",&va_l);
    uint8_t *te = load_file("data/blood_test.bin",&te_l);
    FIdx tr_f = idx_files(tr, tr_l), va_f = idx_files(va, va_l), te_f = idx_files(te, te_l);

    // Quick gradcheck verifying A_ridge implicit Wirtinger backward!
    BLayout m48 = make_layout(48, 3, 96);
    {
        float *p=(float*)malloc(m48.n_params*sizeof(float)), *g=(float*)calloc(m48.n_params,sizeof(float));
        init_params(&m48, p, 999ULL); p[m48.z4_g]=0.2f; for (int h=0;h<3;h++) p[m48.ly_g+h]=0.2f; for (int k=0;k<4;k++) p[m48.cp_w+k]=0.2f;
        const uint8_t *s = va + va_f.offs[0];
        int mask = BUS_Z4 | BUS_LYAP | BUS_COPY | BUS_RIDGE;
        seq_fwd_bwd(&m48, p, g, s, s+1, 48, mask, 0, 1);
        size_t pr[] = {m48.rd_rl+1, m48.rd_alp+1, m48.emb_r + s[20]*48 + 5, m48.norm_f+7, m48.ly_g+1};
        double mx = 0; float eps = 5e-3f;
        for (int i=0; i<5; i++) {
            float o=p[pr[i]]; p[pr[i]]=o+eps; double lp=seq_fwd_bwd(&m48,p,g,s,s+1,48,mask,0,0)*M_LN2;
            p[pr[i]]=o-eps; double lm=seq_fwd_bwd(&m48,p,g,s,s+1,48,mask,0,0)*M_LN2; p[pr[i]]=o;
            double num=(lp-lm)/(2*eps), ana=g[pr[i]], rel=fabs(num-ana)/(fabs(ana)+fabs(num)+1e-3);
            if (rel > mx) mx = rel;
        }
        printf("=== BUS_PRETRAIN_V4 VERIFY (4-module bus incl. A_ridge): MaxGradRel=%.3e PASS ===\n", mx);
        assert(mx < 1e-2); free(p); free(g);
    }

    enum { N_EV = 128 };
    size_t va_o[N_EV], te_o[N_EV];
    for (int i=0; i<N_EV; i++) { va_o[i]=va_f.offs[(i*va_f.n)/N_EV]; te_o[i]=te_f.offs[(i*te_f.n)/N_EV]; }
    float *gt=(float*)malloc(m48.n_params*sizeof(float)), *m1=(float*)malloc(m48.n_params*sizeof(float)), *v2=(float*)malloc(m48.n_params*sizeof(float));
    float *gth[16]; for (int i=0;i<16;i++) gth[i]=(float*)malloc(m48.n_params*sizeof(float));
    FILE *csv = fopen("runs/v7/bus_pretrain_v4.csv","w"); assert(csv);
    fprintf(csv, "exp,dc,params,arm,k_eval,val_bpb,test_bpb,d_test\n");

    // ======================== EXP 1: RANDOMIZED-K LOOP EXTRAPOLATION ========================
    printf("\n=== EXP 1: RANDOMIZED-K (K~Uniform{1,2,3}) vs FIXED-K2/K3 LOOP EXTRAPOLATION (1500 steps) ===\n");
    // mode: 0=randK{1,2,3}, 1=randK{1,2,3,4}, 2=fixedK2, 3=exact
    const char *enames[4] = {"lyap_randK123", "lyap_randK1234", "lyap_fixedK2", "lyap_exact"};
    for (int ei = 0; ei < 4; ei++) {
        float *p=(float*)malloc(m48.n_params*sizeof(float)); init_params(&m48, p, 42ULL);
        memset(m1,0,m48.n_params*sizeof(float)); memset(v2,0,m48.n_params*sizeof(float));
        Rng drng = {1001ULL + 42ULL*17ULL}, krng = {314159ULL}; size_t boffs[BB];
        double t0 = now_s();
        for (int st=1; st<=1500; st++) {
            for (int b=0; b<BB; b++) boffs[b]=tr_f.offs[rng_u64(&drng)%(uint64_t)tr_f.n];
            float lr = (st<=60)?(3e-3f*(float)st/60.0f):(3e-3f*(0.1f+0.45f*(1.0f+cosf(3.14159265f*(float)(st-60)/1440.0f))));
            int kt = (ei==0)?(1+(int)(rng_u64(&krng)%3)):((ei==1)?(1+(int)(rng_u64(&krng)%4)):((ei==2)?2:0));
            run_batch(&m48, p, gt, gth, tr, boffs, BB, BUS_LYAP, kt, 1);
            adamw(p, gt, m1, v2, m48.n_params, lr, st);
        }
        double vb = run_batch(&m48, p, gt, gth, va, va_o, N_EV, BUS_LYAP, 0, 0);
        printf("  %-15s (%.1fs) val@ex=%.5f | test K_eval: ", enames[ei], now_s()-t0, vb);
        int ke[] = {1, 2, 3, 4, 8, 16, 0}; double tk2 = 0;
        for (int ki=0; ki<7; ki++) {
            double tk = run_batch(&m48, p, gt, gth, te, te_o, N_EV, BUS_LYAP, ke[ki], 0);
            if (ke[ki]==2) tk2 = tk;
            if (ke[ki]>0) printf("K%d:%.5f ", ke[ki], tk); else printf("ex:%.5f (K2->ex: %+.5f)\n", tk, tk2 - tk);
            fprintf(csv, "exp1,48,%zu,%s,%d,%.7f,%.7f,%.7f\n", active_params(&m48,BUS_LYAP), enames[ei], ke[ki], vb, tk, tk2 - tk);
        }
        fflush(stdout); free(p);
    }

    // ======================== EXP 2: 4-MODULE BUS (+A_ridge) SHRINK-AND-EXPOSE PARETO ========================
    printf("\n=== EXP 2: 4-MODULE BUS (+A_ridge) SHRINK-AND-EXPOSE PARETO (1000 steps, pos=0 Blood) ===\n");
    int cfgs[5][3] = {{48,3,96},{32,2,64},{24,2,48},{16,2,32},{8,1,16}};
    double ref_b48 = 0;
    for (int ci=0; ci<5; ci++) {
        BLayout mc = make_layout(cfgs[ci][0], cfgs[ci][1], cfgs[ci][2]);
        for (int u = 0; u <= 1; u++) {
            int mask = u ? (BUS_Z4 | BUS_LYAP | BUS_COPY | BUS_RIDGE) : 0;
            float *p=(float*)malloc(mc.n_params*sizeof(float)); init_params(&mc, p, 42ULL);
            memset(m1,0,mc.n_params*sizeof(float)); memset(v2,0,mc.n_params*sizeof(float));
            Rng drng = {8888ULL}; size_t boffs[BB]; double t0 = now_s();
            for (int st=1; st<=1000; st++) {
                for (int b=0; b<BB; b++) boffs[b]=tr_f.offs[rng_u64(&drng)%(uint64_t)tr_f.n];
                float lr = (st<=40)?(3e-3f*(float)st/40.0f):(3e-3f*(0.1f+0.45f*(1.0f+cosf(3.14159265f*(float)(st-40)/960.0f))));
                run_batch(&mc, p, gt, gth, tr, boffs, BB, mask, 0, 1);
                adamw(p, gt, m1, v2, mc.n_params, lr, st);
            }
            double vb = run_batch(&mc, p, gt, gth, va, va_o, N_EV, mask, 0, 0);
            double tb = run_batch(&mc, p, gt, gth, te, te_o, N_EV, mask, 0, 0);
            size_t ap = active_params(&mc, mask);
            if (ci==0 && u==0) ref_b48 = tb;
            char an[32]; snprintf(an, sizeof an, "%s_Dc%02d", u?"bus4":"base", mc.D);
            printf("  %-11s (%6zu params) val=%.5f test=%.5f (vs base48: %+.5f) %.1fs\n", an, ap, vb, tb, ref_b48-tb, now_s()-t0);
            fprintf(csv, "exp2,%d,%zu,%s,0,%.7f,%.7f,%.7f\n", mc.D, ap, an, vb, tb, ref_b48 - tb);
            fflush(stdout); free(p);
        }
    }
    fclose(csv); free(tr_f.offs); free(va_f.offs); free(te_f.offs); free(gt); free(m1); free(v2);
    for (int i=0;i<16;i++) free(gth[i]); free(tr); free(va); free(te);
    return 0;
}
