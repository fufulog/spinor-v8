// Typed Algorithmic Bus v3 (`bus_pretrain_v3.c`, Pure C11, 16-thread CPU, ftlc):
// Resolves 3 decisive scientific questions on real Blood code (blood_train_v5 -> blood_val -> locked blood_test):
//   Exp A: File-start-synchronized (pos=0) A_Z4 vs matched byte-hash placebo_Z4 (2 seeds, 1500 steps)
//          -> directly tests whether v2's A_Z4 test loss came from random mid-file parser desynchronization!
//   Exp B: True Looped-Transformer Extrapolation: train A_lyap with ONLY K_train=2 or K_train=3 Krylov-CG loops
//          (both forward AND O(1)-mem CG-adjoint backward — zero Cholesky!), evaluate at K_eval = 1,2,3,4,8,16,exact!
//   Exp C: Pillar B.4 "Shrink-and-Expose" Pareto Frontier: shrink neural core Dc=48 -> 32 -> 24 -> 16 -> 8
//          (119K down to 6.7K params!) WITH vs WITHOUT Typed Algorithmic Bus on identical pos=0 Blood files!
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
    BT = 128, BB = 16, Z4_DIM = 12, MAX_R = 8
};
#ifndef M_LN2
#define M_LN2 0.69314718055994530942
#endif

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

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

enum { BUS_Z4 = 1, BUS_LYAP = 2, BUS_COPY = 4, BUS_Z4_PLACEBO = 8 };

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
    size_t n_params;
} BLayout;

static size_t ba(size_t *c, size_t n) { size_t p = *c; *c += n; return p; }
static BLayout make_layout(int D, int H, int F) {
    assert(D <= MAX_D && H <= MAX_H && D % H == 0 && (D / H) <= MAX_DH && F <= MAX_F);
    BLayout m; memset(&m, 0, sizeof m);
    m.D = D; m.H = H; m.Dh = D / H; m.F = F;
    m.ly_r = (m.Dh / 2 > 0) ? (m.Dh / 2) : 1;
    if (m.ly_r > MAX_R) m.ly_r = MAX_R;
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
    m.n_params = c;
    return m;
}

static size_t active_params(const BLayout *m, int bus_mask) {
    size_t tot = m->n_params;
    if (!(bus_mask & (BUS_Z4 | BUS_Z4_PLACEBO))) tot -= ((size_t)m->D * Z4_DIM * 2 + 1);
    if (!(bus_mask & BUS_LYAP)) tot -= ((size_t)m->H * m->ly_r * m->Dh * 2 + 2 * (size_t)m->H);
    if (!(bus_mask & BUS_COPY)) tot -= (4 + 2 * (size_t)m->D + 1);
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
    p[m->z4_g] = 0.0f;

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
            p[m->L[l].loc_gamma + h] = -2.0f + 0.8f * h;
            p[m->L[l].loc_beta  + h] = 1.0f;
            p[m->L[l].loc_sink  + h] = 0.0f;
            p[m->L[l].loc_gain  + h] = 0.5f;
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
    for (int h = 0; h < H; h++) { p[m->ly_lmu + h] = -1.2f; p[m->ly_g + h] = 0.0f; }
    for (int k = 0; k < 4; k++) p[m->cp_w + k] = 0.0f;
    for (int d = 0; d < D; d++) { p[m->cp_gwr + d] = 0.2f * se * rng_n(&r); p[m->cp_gwi + d] = 0.2f * se * rng_n(&r); }
    p[m->cp_gb] = 0.0f;
}

static float g_z4_placebo_tbl[BVOC][Z4_DIM];
static void init_z4_placebo(void) {
    Rng r = {0xCAFEBABE12345678ULL};
    for (int v = 0; v < BVOC; v++) {
        float s2 = 0.0f;
        for (int k = 0; k < Z4_DIM; k++) { g_z4_placebo_tbl[v][k] = rng_n(&r); s2 += g_z4_placebo_tbl[v][k]*g_z4_placebo_tbl[v][k]; }
        float sc = 2.0f / sqrtf(s2 + 1e-8f);
        for (int k = 0; k < Z4_DIM; k++) g_z4_placebo_tbl[v][k] *= sc;
    }
}

static void extract_z4_features(const uint8_t *x, int T, int placebo, float feat[BT][Z4_DIM]) {
    if (placebo) {
        for (int t = 0; t < T; t++) memcpy(feat[t], g_z4_placebo_tbl[x[t]], Z4_DIM * sizeof(float));
        return;
    }
    int mode = 0, esc = 0, prev_sl = 0, prev_st = 0, depth = 0, indent = 0, at_bol = 1;
    int stk[64];
    for (int t = 0; t < T; t++) {
        uint8_t b = x[t];
        if (b == 0) { mode = esc = prev_sl = prev_st = depth = indent = 0; at_bol = 1; }
        else {
            if (at_bol) {
                if (b == ' ') indent++;
                else if (b == '\t') indent += 4;
                else if (b != '\n' && b != '\r') at_bol = 0;
            }
            if (b == '\n') { at_bol = 1; indent = 0; }
            if (mode == 3) { if (b == '\n') mode = 0; prev_sl = 0; }
            else if (mode == 4) { if (prev_st && b == '/') { mode = 0; prev_st = 0; } else prev_st = (b == '*'); }
            else if (mode == 1) { if (esc) esc = 0; else if (b == '\\') esc = 1; else if (b == '"') mode = 0; }
            else if (mode == 2) { if (esc) esc = 0; else if (b == '\\') esc = 1; else if (b == '\'') mode = 0; }
            else {
                if (prev_sl) { prev_sl = 0; if (b == '/') mode = 3; else if (b == '*') { mode = 4; prev_st = 0; } }
                else if (b == '/') prev_sl = 1;
                else if (b == '"') { mode = 1; esc = 0; }
                else if (b == '\'') { mode = 2; esc = 0; }
                else {
                    int pc = (b == '(') ? 1 : ((b == '[') ? 2 : ((b == '{') ? 3 : 0));
                    int qc = (b == ')') ? 1 : ((b == ']') ? 2 : ((b == '}') ? 3 : 0));
                    if (pc && depth < 64) stk[depth++] = pc;
                    else if (qc && depth > 0 && stk[depth - 1] == qc) depth--;
                }
            }
        }
        static const float z4r[4] = {0, 0, -1, 0}, z4i[4] = {0, 1, 0, -1};
        for (int k = 0; k < 3; k++) {
            int code = (depth > k) ? stk[depth - 1 - k] : 0;
            feat[t][2*k]     = (code == 3) ? 1.0f : z4r[code];
            feat[t][2*k + 1] = (code == 3) ? 0.0f : z4i[code];
        }
        feat[t][6]  = fminf(1.0f, (float)depth * 0.125f);
        feat[t][7]  = (mode == 0) ? 1.0f : 0.0f;
        feat[t][8]  = (mode == 1 || mode == 2) ? 1.0f : 0.0f;
        feat[t][9]  = (mode == 3 || mode == 4) ? 1.0f : 0.0f;
        feat[t][10] = (float)at_bol;
        feat[t][11] = fminf(1.0f, (float)indent * 0.0625f);
    }
}

static void extract_copy_preds(const uint8_t *x, int T, int pred_tok[BT], int pred_bkt[BT], float pred_sc[BT]) {
    for (int t = 0; t < T; t++) {
        int best_L = 0, best_p = -1;
        for (int j = t - 1; j >= 0; j--) {
            if (x[j] != x[t]) continue;
            int L = 1;
            while (L < 32 && j - L >= 0 && x[j - L] == x[t - L]) L++;
            if (L > best_L) { best_L = L; best_p = x[j + 1]; if (L >= 16) break; }
        }
        if (best_L >= 2 && best_p >= 0) {
            pred_tok[t] = best_p;
            pred_bkt[t] = (best_L < 4) ? 0 : (best_L < 6 ? 1 : (best_L < 12 ? 2 : 3));
            pred_sc[t]  = log1pf((float)best_L);
        } else {
            pred_tok[t] = -1; pred_bkt[t] = -1; pred_sc[t] = 0.0f;
        }
    }
}

static void build_lyap_H(const float *Wr, const float *Wi, int R, int Dh, float mu, float Hr[MAX_DH][MAX_DH], float Hi[MAX_DH][MAX_DH]) {
    for (int i = 0; i < Dh; i++) for (int j = 0; j < Dh; j++) {
        float sr = (i == j) ? mu : 0.0f, si = 0.0f;
        for (int r = 0; r < R; r++) {
            float ar = Wr[r*Dh+i], ai = Wi[r*Dh+i], br = Wr[r*Dh+j], bi = Wi[r*Dh+j];
            sr += ar*br + ai*bi; si += ar*bi - ai*br;
        }
        Hr[i][j] = sr; Hi[i][j] = si;
    }
}

static void chol_factor(int Dh, const float Hr[MAX_DH][MAX_DH], const float Hi[MAX_DH][MAX_DH],
                        float Lr[MAX_DH][MAX_DH], float Li[MAX_DH][MAX_DH]) {
    memset(Lr, 0, sizeof(float)*MAX_DH*MAX_DH); memset(Li, 0, sizeof(float)*MAX_DH*MAX_DH);
    for (int i = 0; i < Dh; i++) for (int j = 0; j <= i; j++) {
        double sr = Hr[i][j], si = Hi[i][j];
        for (int k = 0; k < j; k++) {
            sr -= (double)Lr[i][k]*Lr[j][k] + (double)Li[i][k]*Li[j][k];
            si -= (double)Li[i][k]*Lr[j][k] - (double)Lr[i][k]*Li[j][k];
        }
        if (i == j) { Lr[i][j] = (float)sqrt(sr > 1e-12 ? sr : 1e-12); Li[i][j] = 0.0f; }
        else { double d = Lr[j][j]; Lr[i][j] = (float)(sr / d); Li[i][j] = (float)(si / d); }
    }
}

static void chol_solve(int Dh, const float Lr[MAX_DH][MAX_DH], const float Li[MAX_DH][MAX_DH],
                       const float *br, const float *bi, float *xr, float *xi) {
    double yr[MAX_DH], yi[MAX_DH];
    for (int i = 0; i < Dh; i++) {
        double sr = br[i], si = bi[i];
        for (int k = 0; k < i; k++) {
            sr -= (double)Lr[i][k]*yr[k] - (double)Li[i][k]*yi[k];
            si -= (double)Lr[i][k]*yi[k] + (double)Li[i][k]*yr[k];
        }
        double d = Lr[i][i]; yr[i] = sr / d; yi[i] = si / d;
    }
    for (int i = Dh - 1; i >= 0; i--) {
        double sr = yr[i], si = yi[i];
        for (int k = i + 1; k < Dh; k++) {
            sr -= (double)Lr[k][i]*xr[k] + (double)Li[k][i]*xi[k];
            si -= (double)Lr[k][i]*xi[k] - (double)Li[k][i]*xr[k];
        }
        double d = Lr[i][i]; xr[i] = (float)(sr / d); xi[i] = (float)(si / d);
    }
}

static void krylov_cg(int Dh, const float Hr[MAX_DH][MAX_DH], const float Hi[MAX_DH][MAX_DH],
                      const float *ur, const float *ui, int K, float *yr, float *yi) {
    float rr[MAX_DH], ri[MAX_DH], pr[MAX_DH], pi[MAX_DH];
    float rr_n = 0.0f;
    for (int i = 0; i < Dh; i++) {
        yr[i] = 0; yi[i] = 0; rr[i] = pr[i] = ur[i]; ri[i] = pi[i] = ui[i];
        rr_n += rr[i]*rr[i] + ri[i]*ri[i];
    }
    for (int k = 0; k < K && rr_n > 1e-20f; k++) {
        float Hpr[MAX_DH], Hpi[MAX_DH], pHp = 0.0f;
        for (int i = 0; i < Dh; i++) {
            float sr = 0, si = 0;
            for (int j = 0; j < Dh; j++) { sr += Hr[i][j]*pr[j] - Hi[i][j]*pi[j]; si += Hr[i][j]*pi[j] + Hi[i][j]*pr[j]; }
            Hpr[i] = sr; Hpi[i] = si;
            pHp += pr[i]*sr + pi[i]*si;
        }
        float ak = rr_n / (pHp + 1e-20f), rr_new = 0.0f;
        for (int i = 0; i < Dh; i++) {
            yr[i] += ak * pr[i]; yi[i] += ak * pi[i];
            rr[i] -= ak * Hpr[i]; ri[i] -= ak * Hpi[i];
            rr_new += rr[i]*rr[i] + ri[i]*ri[i];
        }
        float bk = rr_new / (rr_n + 1e-20f);
        for (int i = 0; i < Dh; i++) { pr[i] = rr[i] + bk*pr[i]; pi[i] = ri[i] + bk*pi[i]; }
        rr_n = rr_new;
    }
}

static inline void lin_fwd(const float *wr, const float *wi, const float *xr, const float *xi,
                           float *yr, float *yi, int O, int I) {
    for (int o = 0; o < O; o++) {
        const float *rr = wr + o*I, *ri = wi + o*I;
        float sr = 0, si = 0;
        for (int k = 0; k < I; k++) { sr += rr[k]*xr[k] - ri[k]*xi[k]; si += rr[k]*xi[k] + ri[k]*xr[k]; }
        yr[o] = sr; yi[o] = si;
    }
}
static inline void lin_bwd(const float *wr, const float *wi, const float *xr, const float *xi,
                           const float *gyr, const float *gyi,
                           float *gwr, float *gwi, float *gxr, float *gxi, int O, int I) {
    for (int o = 0; o < O; o++) {
        float gr = gyr[o], gi = gyi[o];
        const float *rr = wr + o*I, *ri = wi + o*I;
        float *dr = gwr + o*I, *di = gwi + o*I;
        for (int k = 0; k < I; k++) {
            dr[k] += gr*xr[k] + gi*xi[k];
            di[k] += gi*xr[k] - gr*xi[k];
            gxr[k] += rr[k]*gr + ri[k]*gi;
            gxi[k] += rr[k]*gi - ri[k]*gr;
        }
    }
}

// K_lyap == 0 -> exact Cholesky forward & implicit adjoint; K_lyap > 0 -> K-step Krylov-CG forward & K-step CG implicit adjoint!
static double seq_fwd_bwd(const BLayout *m, const float *p, float *g,
                          const uint8_t *x, const uint8_t *y_tgt, int T,
                          int bus_mask, int K_lyap, float *logits_out, int do_bwd) {
    int D = m->D, H = m->H, Dh = m->Dh, F = m->F, R = m->ly_r;
    float om[MAX_DH];
    for (int c = 0; c < Dh; c++) om[c] = powf(1000.0f, -(float)c / (float)Dh);

    int use_z4 = (bus_mask & (BUS_Z4 | BUS_Z4_PLACEBO)) != 0;
    int z4_plc = (bus_mask & BUS_Z4_PLACEBO) != 0;
    int use_ly = (bus_mask & BUS_LYAP) != 0;

    float z4f[BT][Z4_DIM];
    int cp_tok[BT], cp_bkt[BT]; float cp_sc[BT];
    if (use_z4) extract_z4_features(x, T, z4_plc, z4f);
    if (bus_mask & BUS_COPY) extract_copy_preds(x, T, cp_tok, cp_bkt, cp_sc);

    float xr[BNL + 1][BT][MAX_D], xi[BNL + 1][BT][MAX_D];
    float z4pr[BT][MAX_D], z4pi[BT][MAX_D];
    for (int t = 0; t < T; t++) {
        int tok = x[t];
        for (int d = 0; d < D; d++) {
            xr[0][t][d] = p[m->emb_r + tok*D + d];
            xi[0][t][d] = p[m->emb_i + tok*D + d];
        }
        if (use_z4) {
            float gz = p[m->z4_g];
            for (int d = 0; d < D; d++) {
                float sr = 0, si = 0;
                for (int k = 0; k < Z4_DIM; k++) {
                    sr += p[m->z4_wr + d*Z4_DIM + k] * z4f[t][k];
                    si += p[m->z4_wi + d*Z4_DIM + k] * z4f[t][k];
                }
                z4pr[t][d] = sr; z4pi[t][d] = si;
                xr[0][t][d] += gz * sr; xi[0][t][d] += gz * si;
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
            float s2 = 0;
            for (int d = 0; d < D; d++) s2 += xr[l][t][d]*xr[l][t][d] + xi[l][t][d]*xi[l][t][d];
            ir1[l][t] = 1.0f / sqrtf(s2 * (1.0f / D) + 1e-6f);
            for (int d = 0; d < D; d++) {
                n1r[l][t][d] = xr[l][t][d] * ir1[l][t] * p[m->L[l].n1 + d];
                n1i[l][t][d] = xi[l][t][d] * ir1[l][t] * p[m->L[l].n1 + d];
            }
            lin_fwd(p + m->L[l].wqr, p + m->L[l].wqi, n1r[l][t], n1i[l][t], qr[l][t], qi[l][t], D, D);
            lin_fwd(p + m->L[l].wkr, p + m->L[l].wki, n1r[l][t], n1i[l][t], kr[l][t], ki[l][t], D, D);
            lin_fwd(p + m->L[l].wvr, p + m->L[l].wvi, n1r[l][t], n1i[l][t], vr[l][t], vi[l][t], D, D);
            for (int h = 0; h < H; h++) {
                float nq = 0, nk = 0;
                for (int c = 0; c < Dh; c++) {
                    int d = h*Dh + c;
                    nq += qr[l][t][d]*qr[l][t][d] + qi[l][t][d]*qi[l][t][d];
                    nk += kr[l][t][d]*kr[l][t][d] + ki[l][t][d]*ki[l][t][d];
                }
                iq_s[l][t][h] = 1.0f / sqrtf(nq + 1e-6f);
                ik_s[l][t][h] = 1.0f / sqrtf(nk + 1e-6f);
                for (int c = 0; c < Dh; c++) {
                    int d = h*Dh + c;
                    float cs = cosf(om[c] * (float)t), sn = -sinf(om[c] * (float)t);
                    float q0r = qr[l][t][d] * iq_s[l][t][h], q0i = qi[l][t][d] * iq_s[l][t][h];
                    float k0r = kr[l][t][d] * ik_s[l][t][h], k0i = ki[l][t][d] * ik_s[l][t][h];
                    rqr[l][t][d] = q0r*cs - q0i*sn; rqi[l][t][d] = q0r*sn + q0i*cs;
                    rkr[l][t][d] = k0r*cs - k0i*sn; rki[l][t][d] = k0r*sn + k0i*cs;
                }
            }
        }
        for (int h = 0; h < H; h++) {
            float gam = 0.05f * softplusf(p[m->L[l].loc_gamma + h]);
            float beta = softplusf(p[m->L[l].loc_beta + h]);
            float sink = p[m->L[l].loc_sink + h];
            float gn = p[m->L[l].loc_gain + h];
            for (int t = 0; t < T; t++) {
                float sc[BT], mx = sink;
                for (int j = 0; j <= t; j++) {
                    float dot = 0;
                    for (int c = 0; c < Dh; c++) {
                        int d = h*Dh + c;
                        dot += rqr[l][t][d]*rkr[l][j][d] + rqi[l][t][d]*rki[l][j][d];
                    }
                    sc[j] = beta * dot - gam * (float)(t - j);
                    if (sc[j] > mx) mx = sc[j];
                }
                float den = expf(sink - mx);
                for (int j = 0; j <= t; j++) { sc[j] = expf(sc[j] - mx); den += sc[j]; }
                float invd = 1.0f / den;
                for (int c = 0; c < Dh; c++) { aor[l][t][h*Dh+c] = 0; aoi[l][t][h*Dh+c] = 0; }
                for (int j = 0; j <= t; j++) {
                    float wj = sc[j] * invd;
                    attn_w[l][h][t][j] = wj;
                    float wjg = wj * gn;
                    for (int c = 0; c < Dh; c++) {
                        int d = h*Dh + c;
                        aor[l][t][d] += wjg * vr[l][j][d];
                        aoi[l][t][d] += wjg * vi[l][j][d];
                    }
                }
            }
        }
        for (int t = 0; t < T; t++) {
            float wr_o[MAX_D], wi_o[MAX_D];
            lin_fwd(p + m->L[l].wor, p + m->L[l].woi, aor[l][t], aoi[l][t], wr_o, wi_o, D, D);
            float s2 = 0;
            for (int d = 0; d < D; d++) {
                midr[l][t][d] = xr[l][t][d] + wr_o[d];
                midi[l][t][d] = xi[l][t][d] + wi_o[d];
                s2 += midr[l][t][d]*midr[l][t][d] + midi[l][t][d]*midi[l][t][d];
            }
            ir2[l][t] = 1.0f / sqrtf(s2 * (1.0f / D) + 1e-6f);
            for (int d = 0; d < D; d++) {
                n2r[l][t][d] = midr[l][t][d] * ir2[l][t] * p[m->L[l].n2 + d];
                n2i[l][t][d] = midi[l][t][d] * ir2[l][t] * p[m->L[l].n2 + d];
            }
            lin_fwd(p + m->L[l].w1r, p + m->L[l].w1i, n2r[l][t], n2i[l][t], ur[l][t], ui[l][t], F, D);
            lin_fwd(p + m->L[l].w2r, p + m->L[l].w2i, n2r[l][t], n2i[l][t], vfr[l][t], vfi[l][t], F, D);
            for (int f = 0; f < F; f++) {
                hr[l][t][f] = ur[l][t][f] * sigmoidf(ur[l][t][f]) * vfr[l][t][f];
                hi[l][t][f] = ui[l][t][f] * sigmoidf(ui[l][t][f]) * vfi[l][t][f];
            }
            float fr[MAX_D], fi2[MAX_D];
            lin_fwd(p + m->L[l].w3r, p + m->L[l].w3i, hr[l][t], hi[l][t], fr, fi2, D, F);
            for (int d = 0; d < D; d++) {
                xr[l+1][t][d] = midr[l][t][d] + fr[d];
                xi[l+1][t][d] = midi[l][t][d] + fi2[d];
            }
        }
    }

    float psir[BT][MAX_D], psii[BT][MAX_D], irf[BT];
    float outr[BT][MAX_D], outi[BT][MAX_D];
    float ly_inv[BT][MAX_H], ly_ur[BT][MAX_D], ly_ui[BT][MAX_D], ly_yr[BT][MAX_D], ly_yi[BT][MAX_D];
    float ly_Hr[MAX_H][MAX_DH][MAX_DH], ly_Hi[MAX_H][MAX_DH][MAX_DH];
    float ly_Lr[MAX_H][MAX_DH][MAX_DH], ly_Li[MAX_H][MAX_DH][MAX_DH];
    if (use_ly) {
        for (int h = 0; h < H; h++) {
            float mu = 0.05f + softplusf(p[m->ly_lmu + h]);
            build_lyap_H(p + m->ly_wr + h*R*Dh, p + m->ly_wi + h*R*Dh, R, Dh, mu, ly_Hr[h], ly_Hi[h]);
            if (K_lyap == 0) chol_factor(Dh, ly_Hr[h], ly_Hi[h], ly_Lr[h], ly_Li[h]);
        }
    }

    float cp_gate[BT];
    double loss_sum = 0.0;
    float dlog[BT][BVOC];

    for (int t = 0; t < T; t++) {
        float s2 = 0;
        for (int d = 0; d < D; d++) s2 += xr[BNL][t][d]*xr[BNL][t][d] + xi[BNL][t][d]*xi[BNL][t][d];
        irf[t] = 1.0f / sqrtf(s2 * (1.0f / D) + 1e-6f);
        for (int d = 0; d < D; d++) {
            psir[t][d] = xr[BNL][t][d] * irf[t] * p[m->norm_f + d];
            psii[t][d] = xi[BNL][t][d] * irf[t] * p[m->norm_f + d];
            outr[t][d] = psir[t][d]; outi[t][d] = psii[t][d];
        }
        if (use_ly) {
            for (int h = 0; h < H; h++) {
                float n2 = 0;
                for (int c = 0; c < Dh; c++) { int d = h*Dh+c; n2 += psir[t][d]*psir[t][d] + psii[t][d]*psii[t][d]; }
                ly_inv[t][h] = 1.0f / sqrtf(n2 + 1e-6f);
                for (int c = 0; c < Dh; c++) {
                    int d = h*Dh + c;
                    ly_ur[t][d] = psir[t][d] * ly_inv[t][h];
                    ly_ui[t][d] = psii[t][d] * ly_inv[t][h];
                }
                if (K_lyap == 0) chol_solve(Dh, ly_Lr[h], ly_Li[h], ly_ur[t]+h*Dh, ly_ui[t]+h*Dh, ly_yr[t]+h*Dh, ly_yi[t]+h*Dh);
                else krylov_cg(Dh, ly_Hr[h], ly_Hi[h], ly_ur[t]+h*Dh, ly_ui[t]+h*Dh, K_lyap, ly_yr[t]+h*Dh, ly_yi[t]+h*Dh);
                float gl = p[m->ly_g + h];
                for (int c = 0; c < Dh; c++) {
                    int d = h*Dh + c;
                    outr[t][d] += gl * ly_yr[t][d];
                    outi[t][d] += gl * ly_yi[t][d];
                }
            }
        }
        float lg[BVOC], mx = -1e30f;
        for (int v = 0; v < BVOC; v++) {
            float s = 0;
            const float *er = p + m->emb_r + v*D, *ei = p + m->emb_i + v*D;
            for (int d = 0; d < D; d++) s += er[d]*outr[t][d] + ei[d]*outi[t][d];
            lg[v] = s;
        }
        cp_gate[t] = 0.0f;
        if ((bus_mask & BUS_COPY) && cp_tok[t] >= 0) {
            float gz = p[m->cp_gb];
            for (int d = 0; d < D; d++) gz += p[m->cp_gwr + d]*psir[t][d] + p[m->cp_gwi + d]*psii[t][d];
            cp_gate[t] = sigmoidf(gz);
            lg[cp_tok[t]] += cp_gate[t] * p[m->cp_w + cp_bkt[t]] * cp_sc[t];
        }
        if (logits_out) memcpy(logits_out + t*BVOC, lg, sizeof lg);
        for (int v = 0; v < BVOC; v++) if (lg[v] > mx) mx = lg[v];
        float sm = 0;
        for (int v = 0; v < BVOC; v++) { dlog[t][v] = expf(lg[v] - mx); sm += dlog[t][v]; }
        float invs = 1.0f / sm;
        loss_sum += (double)(mx - lg[y_tgt[t]]) + log((double)sm);
        if (do_bwd) {
            float sc = 1.0f / (float)T;
            for (int v = 0; v < BVOC; v++) dlog[t][v] = (dlog[t][v] * invs - (v == y_tgt[t] ? 1.0f : 0.0f)) * sc;
        }
    }

    if (!do_bwd) return loss_sum / ((double)T * M_LN2);

    float dxr[BT][MAX_D], dxi[BT][MAX_D];
    for (int t = 0; t < T; t++) {
        float dour[MAX_D] = {0}, doui[MAX_D] = {0};
        float dpsir[MAX_D] = {0}, dpsii[MAX_D] = {0};
        if ((bus_mask & BUS_COPY) && cp_tok[t] >= 0) {
            float dl = dlog[t][cp_tok[t]];
            float cw = p[m->cp_w + cp_bkt[t]], sc = cp_sc[t], cg = cp_gate[t];
            g[m->cp_w + cp_bkt[t]] += dl * cg * sc;
            float dgz = dl * cw * sc * cg * (1.0f - cg);
            g[m->cp_gb] += dgz;
            for (int d = 0; d < D; d++) {
                g[m->cp_gwr + d] += dgz * psir[t][d];
                g[m->cp_gwi + d] += dgz * psii[t][d];
                dpsir[d] += dgz * p[m->cp_gwr + d];
                dpsii[d] += dgz * p[m->cp_gwi + d];
            }
        }
        for (int v = 0; v < BVOC; v++) {
            float dl = dlog[t][v];
            const float *er = p + m->emb_r + v*D, *ei = p + m->emb_i + v*D;
            float *ger = g + m->emb_r + v*D, *gei = g + m->emb_i + v*D;
            for (int d = 0; d < D; d++) {
                ger[d] += dl * outr[t][d]; gei[d] += dl * outi[t][d];
                dour[d] += dl * er[d];     doui[d] += dl * ei[d];
            }
        }
        for (int d = 0; d < D; d++) { dpsir[d] += dour[d]; dpsii[d] += doui[d]; }

        if (use_ly) {
            for (int h = 0; h < H; h++) {
                float gl = p[m->ly_g + h];
                float gyr[MAX_DH], gyi[MAX_DH], vr_h[MAX_DH], vi_h[MAX_DH];
                float dg = 0;
                for (int c = 0; c < Dh; c++) {
                    int d = h*Dh + c;
                    dg += dour[d]*ly_yr[t][d] + doui[d]*ly_yi[t][d];
                    gyr[c] = gl * dour[d]; gyi[c] = gl * doui[d];
                }
                g[m->ly_g + h] += dg;
                // O(1)-mem implicit adjoint: exact Cholesky if K_lyap==0, or K_lyap-step CG adjoint (zero Cholesky!)
                if (K_lyap == 0) chol_solve(Dh, ly_Lr[h], ly_Li[h], gyr, gyi, vr_h, vi_h);
                else krylov_cg(Dh, ly_Hr[h], ly_Hi[h], gyr, gyi, K_lyap, vr_h, vi_h);
                const float *Wr = p + m->ly_wr + h*R*Dh, *Wi = p + m->ly_wi + h*R*Dh;
                float *gWr = g + m->ly_wr + h*R*Dh, *gWi = g + m->ly_wi + h*R*Dh;
                for (int r = 0; r < R; r++) {
                    float wvr = 0, wvi = 0, wyr = 0, wyi = 0;
                    for (int c = 0; c < Dh; c++) {
                        int d = h*Dh + c;
                        wvr += Wr[r*Dh+c]*vr_h[c] - Wi[r*Dh+c]*vi_h[c];
                        wvi += Wr[r*Dh+c]*vi_h[c] + Wi[r*Dh+c]*vr_h[c];
                        wyr += Wr[r*Dh+c]*ly_yr[t][d] - Wi[r*Dh+c]*ly_yi[t][d];
                        wyi += Wr[r*Dh+c]*ly_yi[t][d] + Wi[r*Dh+c]*ly_yr[t][d];
                    }
                    for (int c = 0; c < Dh; c++) {
                        int d = h*Dh + c;
                        float yr_c = ly_yr[t][d], yi_c = ly_yi[t][d];
                        gWr[r*Dh+c] -= (wvr*yr_c + wvi*yi_c) + (wyr*vr_h[c] + wyi*vi_h[c]);
                        gWi[r*Dh+c] -= (wvi*yr_c - wvr*yi_c) + (wyi*vr_h[c] - wyr*vi_h[c]);
                    }
                }
                float dmu = 0;
                for (int c = 0; c < Dh; c++) { int d = h*Dh+c; dmu -= vr_h[c]*ly_yr[t][d] + vi_h[c]*ly_yi[t][d]; }
                g[m->ly_lmu + h] += dmu * sigmoidf(p[m->ly_lmu + h]);
                float dot = 0;
                for (int c = 0; c < Dh; c++) { int d = h*Dh+c; dot += vr_h[c]*ly_ur[t][d] + vi_h[c]*ly_ui[t][d]; }
                for (int c = 0; c < Dh; c++) {
                    int d = h*Dh + c;
                    dpsir[d] += ly_inv[t][h] * (vr_h[c] - dot * ly_ur[t][d]);
                    dpsii[d] += ly_inv[t][h] * (vi_h[c] - dot * ly_ui[t][d]);
                }
            }
        }
        float dot_nf = 0;
        for (int d = 0; d < D; d++) {
            float xr_d = xr[BNL][t][d], xi_d = xi[BNL][t][d];
            g[m->norm_f + d] += (dpsir[d]*xr_d + dpsii[d]*xi_d) * irf[t];
            dot_nf += (dpsir[d]*xr_d + dpsii[d]*xi_d) * p[m->norm_f + d];
        }
        float c_nf = dot_nf * (irf[t]*irf[t]*irf[t] / (float)D);
        for (int d = 0; d < D; d++) {
            dxr[t][d] = dpsir[d]*p[m->norm_f+d]*irf[t] - xr[BNL][t][d]*c_nf;
            dxi[t][d] = dpsii[d]*p[m->norm_f+d]*irf[t] - xi[BNL][t][d]*c_nf;
        }
    }

    for (int l = BNL - 1; l >= 0; l--) {
        float dmidr[BT][MAX_D], dmidi[BT][MAX_D];
        for (int t = 0; t < T; t++) {
            float dhr[MAX_F] = {0}, dhi[MAX_F] = {0};
            lin_bwd(p+m->L[l].w3r, p+m->L[l].w3i, hr[l][t], hi[l][t], dxr[t], dxi[t],
                    g+m->L[l].w3r, g+m->L[l].w3i, dhr, dhi, D, F);
            float dur[MAX_F], dui[MAX_F], dvfr[MAX_F], dvfi[MAX_F];
            for (int f = 0; f < F; f++) {
                float sr = sigmoidf(ur[l][t][f]), si = sigmoidf(ui[l][t][f]);
                float swr = ur[l][t][f]*sr, swi = ui[l][t][f]*si;
                dvfr[f] = dhr[f] * swr; dvfi[f] = dhi[f] * swi;
                dur[f] = dhr[f] * vfr[l][t][f] * (sr * (1.0f + ur[l][t][f] * (1.0f - sr)));
                dui[f] = dhi[f] * vfi[l][t][f] * (si * (1.0f + ui[l][t][f] * (1.0f - si)));
            }
            float dn2r[MAX_D] = {0}, dn2i[MAX_D] = {0};
            lin_bwd(p+m->L[l].w1r, p+m->L[l].w1i, n2r[l][t], n2i[l][t], dur, dui,
                    g+m->L[l].w1r, g+m->L[l].w1i, dn2r, dn2i, F, D);
            lin_bwd(p+m->L[l].w2r, p+m->L[l].w2i, n2r[l][t], n2i[l][t], dvfr, dvfi,
                    g+m->L[l].w2r, g+m->L[l].w2i, dn2r, dn2i, F, D);
            float dot2 = 0;
            for (int d = 0; d < D; d++) {
                g[m->L[l].n2 + d] += (dn2r[d]*midr[l][t][d] + dn2i[d]*midi[l][t][d]) * ir2[l][t];
                dot2 += (dn2r[d]*midr[l][t][d] + dn2i[d]*midi[l][t][d]) * p[m->L[l].n2 + d];
            }
            float c2 = dot2 * (ir2[l][t]*ir2[l][t]*ir2[l][t] / (float)D);
            for (int d = 0; d < D; d++) {
                dmidr[t][d] = dxr[t][d] + dn2r[d]*p[m->L[l].n2+d]*ir2[l][t] - midr[l][t][d]*c2;
                dmidi[t][d] = dxi[t][d] + dn2i[d]*p[m->L[l].n2+d]*ir2[l][t] - midi[l][t][d]*c2;
            }
        }
        float daor[BT][MAX_D], daoi[BT][MAX_D];
        for (int t = 0; t < T; t++) {
            memset(daor[t], 0, D * sizeof(float)); memset(daoi[t], 0, D * sizeof(float));
            lin_bwd(p+m->L[l].wor, p+m->L[l].woi, aor[l][t], aoi[l][t], dmidr[t], dmidi[t],
                    g+m->L[l].wor, g+m->L[l].woi, daor[t], daoi[t], D, D);
        }
        float drqr[BT][MAX_D], drqi[BT][MAX_D], drkr[BT][MAX_D], drki[BT][MAX_D], dvr[BT][MAX_D], dvi[BT][MAX_D];
        memset(drqr, 0, sizeof drqr); memset(drqi, 0, sizeof drqi);
        memset(drkr, 0, sizeof drkr); memset(drki, 0, sizeof drki);
        memset(dvr,  0, sizeof dvr);  memset(dvi,  0, sizeof dvi);
        for (int h = 0; h < H; h++) {
            float raw_gam = p[m->L[l].loc_gamma + h], raw_beta = p[m->L[l].loc_beta + h];
            float beta = softplusf(raw_beta), gn = p[m->L[l].loc_gain + h];
            float dgam_tot = 0, dbeta_tot = 0, dsink_tot = 0, dgn_tot = 0;
            for (int t = 0; t < T; t++) {
                float dwo[BT], sum_w = 0, sw_dwo = 0;
                for (int j = 0; j <= t; j++) {
                    float wj = attn_w[l][h][t][j]; sum_w += wj;
                    float dv_dot = 0;
                    for (int c = 0; c < Dh; c++) {
                        int d = h*Dh + c;
                        dv_dot += daor[t][d]*vr[l][j][d] + daoi[t][d]*vi[l][j][d];
                        dvr[j][d] += daor[t][d] * wj * gn;
                        dvi[j][d] += daoi[t][d] * wj * gn;
                    }
                    dgn_tot += wj * dv_dot;
                    dwo[j] = gn * dv_dot;
                    sw_dwo += wj * dwo[j];
                }
                float w_sink = 1.0f - sum_w;
                dsink_tot += -w_sink * sw_dwo;
                for (int j = 0; j <= t; j++) {
                    float ds = attn_w[l][h][t][j] * (dwo[j] - sw_dwo);
                    dgam_tot -= ds * (float)(t - j);
                    float dot = 0;
                    for (int c = 0; c < Dh; c++) {
                        int d = h*Dh + c;
                        dot += rqr[l][t][d]*rkr[l][j][d] + rqi[l][t][d]*rki[l][j][d];
                        drqr[t][d] += ds * beta * rkr[l][j][d];
                        drqi[t][d] += ds * beta * rki[l][j][d];
                        drkr[j][d] += ds * beta * rqr[l][t][d];
                        drki[j][d] += ds * beta * rqi[l][t][d];
                    }
                    dbeta_tot += ds * dot;
                }
            }
            g[m->L[l].loc_gamma + h] += dgam_tot * 0.05f * sigmoidf(raw_gam);
            g[m->L[l].loc_beta  + h] += dbeta_tot * sigmoidf(raw_beta);
            g[m->L[l].loc_sink  + h] += dsink_tot;
            g[m->L[l].loc_gain  + h] += dgn_tot;
        }
        for (int t = 0; t < T; t++) {
            float dqr[MAX_D], dqi[MAX_D], dkr[MAX_D], dki[MAX_D];
            for (int h = 0; h < H; h++) {
                float dq0r[MAX_DH], dq0i[MAX_DH], dk0r[MAX_DH], dk0i[MAX_DH], uqr[MAX_DH], uqi[MAX_DH], ukr[MAX_DH], uki[MAX_DH];
                float dotq = 0, dotk = 0;
                for (int c = 0; c < Dh; c++) {
                    int d = h*Dh + c;
                    float cs = cosf(om[c]*(float)t), sn = -sinf(om[c]*(float)t);
                    dq0r[c] =  drqr[t][d]*cs + drqi[t][d]*sn;
                    dq0i[c] = -drqr[t][d]*sn + drqi[t][d]*cs;
                    dk0r[c] =  drkr[t][d]*cs + drki[t][d]*sn;
                    dk0i[c] = -drkr[t][d]*sn + drki[t][d]*cs;
                    uqr[c] = qr[l][t][d]*iq_s[l][t][h]; uqi[c] = qi[l][t][d]*iq_s[l][t][h];
                    ukr[c] = kr[l][t][d]*ik_s[l][t][h]; uki[c] = ki[l][t][d]*ik_s[l][t][h];
                    dotq += dq0r[c]*uqr[c] + dq0i[c]*uqi[c];
                    dotk += dk0r[c]*ukr[c] + dk0i[c]*uki[c];
                }
                for (int c = 0; c < Dh; c++) {
                    int d = h*Dh + c;
                    dqr[d] = iq_s[l][t][h] * (dq0r[c] - dotq * uqr[c]);
                    dqi[d] = iq_s[l][t][h] * (dq0i[c] - dotq * uqi[c]);
                    dkr[d] = ik_s[l][t][h] * (dk0r[c] - dotk * ukr[c]);
                    dki[d] = ik_s[l][t][h] * (dk0i[c] - dotk * uki[c]);
                }
            }
            float dn1r[MAX_D] = {0}, dn1i[MAX_D] = {0};
            lin_bwd(p+m->L[l].wqr, p+m->L[l].wqi, n1r[l][t], n1i[l][t], dqr, dqi, g+m->L[l].wqr, g+m->L[l].wqi, dn1r, dn1i, D, D);
            lin_bwd(p+m->L[l].wkr, p+m->L[l].wki, n1r[l][t], n1i[l][t], dkr, dki, g+m->L[l].wkr, g+m->L[l].wki, dn1r, dn1i, D, D);
            lin_bwd(p+m->L[l].wvr, p+m->L[l].wvi, n1r[l][t], n1i[l][t], dvr[t], dvi[t], g+m->L[l].wvr, g+m->L[l].wvi, dn1r, dn1i, D, D);
            float dot1 = 0;
            for (int d = 0; d < D; d++) {
                g[m->L[l].n1 + d] += (dn1r[d]*xr[l][t][d] + dn1i[d]*xi[l][t][d]) * ir1[l][t];
                dot1 += (dn1r[d]*xr[l][t][d] + dn1i[d]*xi[l][t][d]) * p[m->L[l].n1 + d];
            }
            float c1 = dot1 * (ir1[l][t]*ir1[l][t]*ir1[l][t] / (float)D);
            for (int d = 0; d < D; d++) {
                dxr[t][d] = dmidr[t][d] + dn1r[d]*p[m->L[l].n1+d]*ir1[l][t] - xr[l][t][d]*c1;
                dxi[t][d] = dmidi[t][d] + dn1i[d]*p[m->L[l].n1+d]*ir1[l][t] - xi[l][t][d]*c1;
            }
        }
    }
    for (int t = 0; t < T; t++) {
        int tok = x[t];
        for (int d = 0; d < D; d++) {
            g[m->emb_r + tok*D + d] += dxr[t][d];
            g[m->emb_i + tok*D + d] += dxi[t][d];
        }
        if (use_z4) {
            float gz = p[m->z4_g], dgz = 0;
            for (int d = 0; d < D; d++) {
                dgz += dxr[t][d]*z4pr[t][d] + dxi[t][d]*z4pi[t][d];
                for (int k = 0; k < Z4_DIM; k++) {
                    g[m->z4_wr + d*Z4_DIM + k] += gz * dxr[t][d] * z4f[t][k];
                    g[m->z4_wi + d*Z4_DIM + k] += gz * dxi[t][d] * z4f[t][k];
                }
            }
            g[m->z4_g] += dgz;
        }
    }
    return loss_sum / ((double)T * M_LN2);
}

typedef struct {
    const BLayout *m; const float *p; float *g_local;
    const uint8_t *data; const size_t *offs;
    int n_seq, bus_mask, K_lyap, do_bwd, tid, nthr;
    double bpb_sum;
} BatchArg;

static void *batch_worker(void *arg) {
    BatchArg *ba = (BatchArg *)arg;
    if (ba->do_bwd) memset(ba->g_local, 0, ba->m->n_params * sizeof(float));
    double s = 0;
    for (int i = ba->tid; i < ba->n_seq; i += ba->nthr) {
        const uint8_t *ptr = ba->data + ba->offs[i];
        s += seq_fwd_bwd(ba->m, ba->p, ba->g_local, ptr, ptr + 1, BT, ba->bus_mask, ba->K_lyap, NULL, ba->do_bwd);
    }
    ba->bpb_sum = s;
    return NULL;
}

static double run_parallel_batch(const BLayout *m, const float *p, float *g_tot, float **g_thr,
                                 const uint8_t *data, const size_t *offs, int n_seq,
                                 int bus_mask, int K_lyap, int do_bwd) {
    pthread_t th[16]; BatchArg ba[16];
    int nthr = n_seq < 16 ? n_seq : 16;
    for (int i = 0; i < nthr; i++) {
        ba[i] = (BatchArg){m, p, g_thr[i], data, offs, n_seq, bus_mask, K_lyap, do_bwd, i, nthr, 0.0};
        pthread_create(&th[i], NULL, batch_worker, &ba[i]);
    }
    double sum = 0;
    if (do_bwd) memset(g_tot, 0, m->n_params * sizeof(float));
    for (int i = 0; i < nthr; i++) {
        pthread_join(th[i], NULL);
        sum += ba[i].bpb_sum;
        if (do_bwd) {
            float inv = 1.0f / (float)n_seq;
            for (size_t k = 0; k < m->n_params; k++) g_tot[k] += ba[i].g_local[k] * inv;
        }
    }
    return sum / (double)n_seq;
}

static void adamw_step(float *p, const float *g, float *m1, float *v2, size_t np, float lr, int step) {
    float b1 = 0.9f, b2 = 0.99f, wd = 0.02f;
    float bc1 = 1.0f - powf(b1, (float)step), bc2 = 1.0f - powf(b2, (float)step);
    double gn2 = 0;
    for (size_t i = 0; i < np; i++) gn2 += (double)g[i] * g[i];
    float clip = (gn2 > 1.0) ? (float)(1.0 / sqrt(gn2)) : 1.0f;
    for (size_t i = 0; i < np; i++) {
        float gi = g[i] * clip;
        m1[i] = b1 * m1[i] + (1.0f - b1) * gi;
        v2[i] = b2 * v2[i] + (1.0f - b2) * gi * gi;
        float mh = m1[i] / bc1, vh = v2[i] / bc2;
        p[i] = p[i] * (1.0f - lr * wd) - lr * mh / (sqrtf(vh) + 1e-8f);
    }
}

static uint8_t *load_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb"); assert(f);
    fseek(f, 0, SEEK_END); size_t n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = (uint8_t *)malloc(n + 1); assert(b && fread(b, 1, n, f) == n);
    fclose(f); *out_len = n; return b;
}

// Index all complete \0-delimited files with length >= BT+2 so pos=0 is strictly file-start synchronized!
typedef struct { size_t *offs; int n; } FileIdx;
static FileIdx index_files(const uint8_t *buf, size_t len) {
    int cap = 1024, n = 0;
    size_t *offs = (size_t *)malloc((size_t)cap * sizeof(size_t));
    for (size_t i = 0; i < len; ) {
        size_t j = i;
        while (j < len && buf[j] != 0) j++;
        if ((int)(j - i) >= BT + 2) {
            if (n == cap) { cap *= 2; offs = (size_t *)realloc(offs, (size_t)cap * sizeof(size_t)); }
            offs[n++] = i;
        }
        i = j + 1;
    }
    return (FileIdx){offs, n};
}

static void verify_dynamic_layout(const uint8_t *sample) {
    int dims[2][3] = {{48, 3, 96}, {16, 2, 32}};
    printf("=== BUS_PRETRAIN_V3 VERIFY ===\n");
    for (int di = 0; di < 2; di++) {
        BLayout m = make_layout(dims[di][0], dims[di][1], dims[di][2]);
        float *p = (float *)malloc(m.n_params * sizeof(float));
        float *g = (float *)calloc(m.n_params, sizeof(float));
        init_params(&m, p, 999ULL);
        p[m.z4_g] = 0.25f;
        for (int h = 0; h < m.H; h++) p[m.ly_g + h] = 0.2f;
        for (int k = 0; k < 4; k++) p[m.cp_w + k] = 0.2f;
        uint8_t x[BT], y[BT];
        memcpy(x, sample, 32); memcpy(x + 16, x + 2, 10); memcpy(y, x + 1, 31); y[31] = sample[32];
        int mask = BUS_Z4 | BUS_LYAP | BUS_COPY;
        seq_fwd_bwd(&m, p, g, x, y, 32, mask, 0, NULL, 1);
        size_t probes[] = {m.z4_g, m.ly_g, m.ly_lmu, m.ly_wr + 3, m.cp_w, m.L[0].wqr + 5};
        double max_rel = 0; float eps = 5e-3f;
        for (int i = 0; i < 6; i++) {
            float orig = p[probes[i]];
            p[probes[i]] = orig + eps; double lp = seq_fwd_bwd(&m, p, g, x, y, 32, mask, 0, NULL, 0)*M_LN2;
            p[probes[i]] = orig - eps; double lm = seq_fwd_bwd(&m, p, g, x, y, 32, mask, 0, NULL, 0)*M_LN2;
            p[probes[i]] = orig;
            double num = (lp - lm)/(2.0*eps), ana = (double)g[probes[i]];
            double rel = fabs(num - ana)/(fabs(ana) + fabs(num) + 1e-3);
            if (rel > max_rel) max_rel = rel;
        }
        printf("  Dc=%2d (H=%d, Dh=%2d, F=%2d, params=%6zu): MaxGradRel=%.3e PASS\n",
               m.D, m.H, m.Dh, m.F, m.n_params, max_rel);
        assert(max_rel < 1e-2);
        free(p); free(g);
    }
    fflush(stdout);
}

int main(void) {
    init_z4_placebo();
    size_t tr_len = 64 * 1024 * 1024, va_len = 0, te_len = 0;
    FILE *ft = fopen("data/blood_train_v5.bin", "rb"); assert(ft);
    uint8_t *tr = (uint8_t *)malloc(tr_len); assert(tr && fread(tr, 1, tr_len, ft) == tr_len); fclose(ft);
    uint8_t *va = load_file("data/blood_val.bin", &va_len);
    uint8_t *te = load_file("data/blood_test.bin", &te_len);

    FileIdx tr_f = index_files(tr, tr_len);
    FileIdx va_f = index_files(va, va_len);
    FileIdx te_f = index_files(te, te_len);
    printf("Indexed pos=0 complete Blood files (len>=%d): train=%d val=%d test=%d\n", BT + 2, tr_f.n, va_f.n, te_f.n);
    assert(tr_f.n >= 500 && va_f.n >= 128 && te_f.n >= 128);

    verify_dynamic_layout(va + va_f.offs[0]);

    enum { N_EVAL = 128 };
    size_t va_pos0[N_EVAL], te_pos0[N_EVAL];
    for (int i = 0; i < N_EVAL; i++) {
        va_pos0[i] = va_f.offs[(i * va_f.n) / N_EVAL];
        te_pos0[i] = te_f.offs[(i * te_f.n) / N_EVAL];
    }

    FILE *csv = fopen("runs/v7/bus_pretrain_v3.csv", "w"); assert(csv);
    fprintf(csv, "exp,seed,dc,params,arm,steps,k_tr,val_bpb,test_bpb,d_val,d_test,sec\n");

    BLayout m48 = make_layout(48, 3, 96);
    float *g_tot = (float *)malloc(m48.n_params * sizeof(float));
    float *g_thr[16];
    for (int i = 0; i < 16; i++) g_thr[i] = (float *)malloc(m48.n_params * sizeof(float));
    float *m1 = (float *)malloc(m48.n_params * sizeof(float));
    float *v2 = (float *)malloc(m48.n_params * sizeof(float));

    // ======================== EXP A: POS=0 SYNCHRONIZED A_Z4 vs PLACEBO_Z4 (2 SEEDS) ========================
    uint64_t seeds[2] = {42ULL, 137ULL};
    struct { const char *name; int mask; } z4_arms[3] = {
        {"base_pos0",       0},
        {"placebo_Z4_pos0", BUS_Z4_PLACEBO},
        {"plus_Z4_pos0",    BUS_Z4},
    };
    for (int si = 0; si < 2; si++) {
        uint64_t sd = seeds[si];
        printf("\n=== EXP A (seed=%llu): FILE-START SYNCHRONIZED (pos=0) A_Z4 vs PLACEBO (1500 steps) ===\n", (unsigned long long)sd);
        double bv = 0, bt = 0;
        for (int ai = 0; ai < 3; ai++) {
            float *p = (float *)malloc(m48.n_params * sizeof(float));
            init_params(&m48, p, sd);
            memset(m1, 0, m48.n_params * sizeof(float)); memset(v2, 0, m48.n_params * sizeof(float));
            Rng drng = {1001ULL + sd * 17ULL};
            size_t boffs[BB];
            double t0 = now_s();
            for (int st = 1; st <= 1500; st++) {
                for (int b = 0; b < BB; b++) boffs[b] = tr_f.offs[rng_u64(&drng) % (uint64_t)tr_f.n];
                float lr = (st <= 60) ? (3e-3f * (float)st / 60.0f)
                                      : (3e-3f * (0.1f + 0.45f * (1.0f + cosf(3.14159265f * (float)(st - 60) / 1440.0f))));
                run_parallel_batch(&m48, p, g_tot, g_thr, tr, boffs, BB, z4_arms[ai].mask, 0, 1);
                adamw_step(p, g_tot, m1, v2, m48.n_params, lr, st);
            }
            double dt = now_s() - t0;
            double vb = run_parallel_batch(&m48, p, g_tot, g_thr, va, va_pos0, N_EVAL, z4_arms[ai].mask, 0, 0);
            double tb = run_parallel_batch(&m48, p, g_tot, g_thr, te, te_pos0, N_EVAL, z4_arms[ai].mask, 0, 0);
            if (ai == 0) { bv = vb; bt = tb; }
            printf("  %-17s val=%.5f (%+.5f)  test=%.5f (%+.5f)  z4_g=%+.3f  %.1fs\n",
                   z4_arms[ai].name, vb, bv - vb, tb, bt - tb, p[m48.z4_g], dt);
            fprintf(csv, "expA,%llu,48,%zu,%s,1500,0,%.7f,%.7f,%.7f,%.7f,%.2f\n",
                    (unsigned long long)sd, active_params(&m48, z4_arms[ai].mask), z4_arms[ai].name, vb, tb, bv - vb, bt - tb, dt);
            fflush(stdout);
            free(p);
        }
    }

    // ======================== EXP B: TRUE LOOPED EXTRAPOLATION (TRAIN K=2,3 -> EVAL K=1..16) ========================
    printf("\n=== EXP B: TRUE LOOPED-TRANSFORMER EXTRAPOLATION (train K_tr=2, 3, exact -> eval K=1..16 on pos=0 test) ===\n");
    int k_trains[3] = {2, 3, 0};
    const char *k_names[3] = {"lyap_trainK2", "lyap_trainK3", "lyap_trainExact"};
    for (int ki = 0; ki < 3; ki++) {
        float *p = (float *)malloc(m48.n_params * sizeof(float));
        init_params(&m48, p, 42ULL);
        memset(m1, 0, m48.n_params * sizeof(float)); memset(v2, 0, m48.n_params * sizeof(float));
        Rng drng = {1001ULL + 42ULL * 17ULL};
        size_t boffs[BB];
        double t0 = now_s();
        for (int st = 1; st <= 1500; st++) {
            for (int b = 0; b < BB; b++) boffs[b] = tr_f.offs[rng_u64(&drng) % (uint64_t)tr_f.n];
            float lr = (st <= 60) ? (3e-3f * (float)st / 60.0f)
                                  : (3e-3f * (0.1f + 0.45f * (1.0f + cosf(3.14159265f * (float)(st - 60) / 1440.0f))));
            run_parallel_batch(&m48, p, g_tot, g_thr, tr, boffs, BB, BUS_LYAP, k_trains[ki], 1);
            adamw_step(p, g_tot, m1, v2, m48.n_params, lr, st);
        }
        double dt = now_s() - t0;
        double vb_tr = run_parallel_batch(&m48, p, g_tot, g_thr, va, va_pos0, N_EVAL, BUS_LYAP, k_trains[ki], 0);
        double tb_tr = run_parallel_batch(&m48, p, g_tot, g_thr, te, te_pos0, N_EVAL, BUS_LYAP, k_trains[ki], 0);
        printf("  %-16s (%.1fs) val=%.5f test@Ktr=%.5f | K_eval: ", k_names[ki], dt, vb_tr, tb_tr);
        int kevals[] = {1, 2, 3, 4, 8, 16, 0};
        for (int e = 0; e < 7; e++) {
            double tk = run_parallel_batch(&m48, p, g_tot, g_thr, te, te_pos0, N_EVAL, BUS_LYAP, kevals[e], 0);
            if (kevals[e] > 0) printf("K%d:%.5f ", kevals[e], tk);
            else printf("ex:%.5f\n", tk);
            fprintf(csv, "expB_K%d,42,48,%zu,%s,1500,%d,%.7f,%.7f,0,%.7f,%.2f\n",
                    kevals[e], active_params(&m48, BUS_LYAP), k_names[ki], k_trains[ki], vb_tr, tk, tb_tr - tk, dt);
        }
        fflush(stdout);
        free(p);
    }

    // ======================== EXP C: SHRINK-AND-EXPOSE PARETO FRONTIER (Dc=48 -> 32 -> 24 -> 16 -> 8) ========================
    printf("\n=== EXP C: SHRINK-AND-EXPOSE PARETO FRONTIER (1000 steps, pos=0 Blood files, base vs +ALL_BUS) ===\n");
    int cfgs[5][3] = {
        {48, 3, 96},
        {32, 2, 64},
        {24, 2, 48},
        {16, 2, 32},
        { 8, 1, 16},
    };
    double ref_base48_test = 0.0;
    for (int ci = 0; ci < 5; ci++) {
        BLayout mc = make_layout(cfgs[ci][0], cfgs[ci][1], cfgs[ci][2]);
        for (int use_bus = 0; use_bus <= 1; use_bus++) {
            int mask = use_bus ? (BUS_Z4 | BUS_LYAP | BUS_COPY) : 0;
            float *p = (float *)malloc(mc.n_params * sizeof(float));
            init_params(&mc, p, 42ULL);
            memset(m1, 0, mc.n_params * sizeof(float)); memset(v2, 0, mc.n_params * sizeof(float));
            Rng drng = {8888ULL};
            size_t boffs[BB];
            double t0 = now_s();
            for (int st = 1; st <= 1000; st++) {
                for (int b = 0; b < BB; b++) boffs[b] = tr_f.offs[rng_u64(&drng) % (uint64_t)tr_f.n];
                float lr = (st <= 40) ? (3e-3f * (float)st / 40.0f)
                                      : (3e-3f * (0.1f + 0.45f * (1.0f + cosf(3.14159265f * (float)(st - 40) / 960.0f))));
                run_parallel_batch(&mc, p, g_tot, g_thr, tr, boffs, BB, mask, 0, 1);
                adamw_step(p, g_tot, m1, v2, mc.n_params, lr, st);
            }
            double dt = now_s() - t0;
            double vb = run_parallel_batch(&mc, p, g_tot, g_thr, va, va_pos0, N_EVAL, mask, 0, 0);
            double tb = run_parallel_batch(&mc, p, g_tot, g_thr, te, te_pos0, N_EVAL, mask, 0, 0);
            size_t ap = active_params(&mc, mask);
            if (ci == 0 && use_bus == 0) ref_base48_test = tb;
            char aname[32]; snprintf(aname, sizeof aname, "%s_Dc%02d", use_bus ? "bus" : "base", mc.D);
            printf("  %-10s (%6zu params, %5.1fx smaller)  val=%.5f  test=%.5f (vs base_Dc48: %+.5f)  %.1fs\n",
                   aname, ap, (double)active_params(&m48, 0) / (double)ap, vb, tb, ref_base48_test - tb, dt);
            fprintf(csv, "expC,42,%d,%zu,%s,1000,0,%.7f,%.7f,0,%.7f,%.2f\n",
                    mc.D, ap, aname, vb, tb, ref_base48_test - tb, dt);
            fflush(stdout);
            free(p);
        }
    }

    fclose(csv);
    free(tr_f.offs); free(va_f.offs); free(te_f.offs);
    free(g_tot); free(m1); free(v2);
    for (int i = 0; i < 16; i++) free(g_thr[i]);
    free(tr); free(va); free(te);
    return 0;
}
