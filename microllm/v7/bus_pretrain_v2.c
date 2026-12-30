// Typed Algorithmic Bus v2 — Placebo-Controlled, Multi-Seed, Looped-K & 3-Stage Sequential Hot-Plug Benchmark
// Pure C11, 16-thread CPU data-parallel AdamW (ftlc-compiled, zero GPU needed).
// Architecture: 2-Layer Complex Spinor-Mini (Dc=48, H=3, Dh=16, F=96, T=128) + 3 Composable Bus Slots:
//   Slot 1 (Input Bus):     A_Z4   vs placebo_Z4   (exact 1,153 params: causal Z4 stack+lexer vs byte-hash noise)
//   Slot 2 (Post-norm Bus): A_lyap vs placebo_lyap (exact   774 params: contractive H^-1 fixed point vs 1-step s*W^H W)
//   Slot 3 (Readout Bus):   A_copy                 (exact   101 params: causal longest-suffix automaton + context gate)
// Exp 1: 1,500 steps (3.07M B), Seed 42 (all 7 arms + A_lyap K=1..16 loop curve & kappa(H)) + Seed 137 (4 key arms).
// Exp 2: Sequential 3-Stage Hot-Plug Compositional Chain from trained base_1500:
//        +300 plug A_Z4 -> +300 plug A_lyap -> +300 plug A_copy vs continuous base_2400 control,
//        verifying exact 0.00e+00 step-0 perturbation at EVERY plug-in and final backbone retention!
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    BD = 48, BH = 3, BDH = 16, BF = 96, BNL = 2, BVOC = 256,
    BT = 128, BB = 16, Z4_DIM = 12, LY_R = 8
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

// Bus feature mask bits
enum {
    BUS_Z4 = 1,
    BUS_LYAP = 2,
    BUS_COPY = 4,
    BUS_Z4_PLACEBO = 8,
    BUS_LYAP_PLACEBO = 16
};

typedef struct {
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
static BLayout make_layout(void) {
    BLayout m; memset(&m, 0, sizeof m);
    size_t c = 0;
    m.emb_r = ba(&c, BVOC * BD); m.emb_i = ba(&c, BVOC * BD);
    m.z4_wr = ba(&c, BD * Z4_DIM); m.z4_wi = ba(&c, BD * Z4_DIM); m.z4_g = ba(&c, 1);
    for (int l = 0; l < BNL; l++) {
        m.L[l].n1 = ba(&c, BD); m.L[l].n2 = ba(&c, BD);
        m.L[l].wqr = ba(&c, BD*BD); m.L[l].wqi = ba(&c, BD*BD);
        m.L[l].wkr = ba(&c, BD*BD); m.L[l].wki = ba(&c, BD*BD);
        m.L[l].wvr = ba(&c, BD*BD); m.L[l].wvi = ba(&c, BD*BD);
        m.L[l].wor = ba(&c, BD*BD); m.L[l].woi = ba(&c, BD*BD);
        m.L[l].loc_gamma = ba(&c, BH); m.L[l].loc_beta = ba(&c, BH);
        m.L[l].loc_sink  = ba(&c, BH); m.L[l].loc_gain = ba(&c, BH);
        m.L[l].w1r = ba(&c, BF*BD); m.L[l].w1i = ba(&c, BF*BD);
        m.L[l].w2r = ba(&c, BF*BD); m.L[l].w2i = ba(&c, BF*BD);
        m.L[l].w3r = ba(&c, BD*BF); m.L[l].w3i = ba(&c, BD*BF);
    }
    m.norm_f = ba(&c, BD);
    m.ly_wr  = ba(&c, BH * LY_R * BDH); m.ly_wi = ba(&c, BH * LY_R * BDH);
    m.ly_lmu = ba(&c, BH); m.ly_g = ba(&c, BH);
    m.cp_w   = ba(&c, 4); m.cp_gwr = ba(&c, BD); m.cp_gwi = ba(&c, BD); m.cp_gb = ba(&c, 1);
    m.n_params = c;
    return m;
}

static void init_params(const BLayout *m, float *p, uint64_t seed) {
    memset(p, 0, m->n_params * sizeof(float));
    Rng r = {seed};
    float se = 1.0f / sqrtf((float)BD);
    for (size_t i = 0; i < BVOC * BD; i++) { p[m->emb_r + i] = 0.5f * se * rng_n(&r); p[m->emb_i + i] = 0.5f * se * rng_n(&r); }
    float sz = 1.0f / sqrtf((float)Z4_DIM);
    for (size_t i = 0; i < BD * Z4_DIM; i++) { p[m->z4_wr + i] = 0.5f * sz * rng_n(&r); p[m->z4_wi + i] = 0.5f * sz * rng_n(&r); }
    p[m->z4_g] = 0.0f; // ZERO-INIT GATE -> exact 0.00e+00 hot-plug!

    float sd = 1.0f / sqrtf(2.0f * (float)BD), sf = 1.0f / sqrtf(2.0f * (float)BF);
    for (int l = 0; l < BNL; l++) {
        for (int d = 0; d < BD; d++) { p[m->L[l].n1 + d] = 1.0f; p[m->L[l].n2 + d] = 1.0f; }
        for (size_t i = 0; i < BD * BD; i++) {
            p[m->L[l].wqr + i] = sd * rng_n(&r); p[m->L[l].wqi + i] = sd * rng_n(&r);
            p[m->L[l].wkr + i] = sd * rng_n(&r); p[m->L[l].wki + i] = sd * rng_n(&r);
            p[m->L[l].wvr + i] = sd * rng_n(&r); p[m->L[l].wvi + i] = sd * rng_n(&r);
            p[m->L[l].wor + i] = 0.7f * sd * rng_n(&r); p[m->L[l].woi + i] = 0.7f * sd * rng_n(&r);
        }
        for (int h = 0; h < BH; h++) {
            p[m->L[l].loc_gamma + h] = -2.0f + 0.8f * h;
            p[m->L[l].loc_beta  + h] = 1.0f;
            p[m->L[l].loc_sink  + h] = 0.0f;
            p[m->L[l].loc_gain  + h] = 0.5f;
        }
        for (size_t i = 0; i < BF * BD; i++) {
            p[m->L[l].w1r + i] = sd * rng_n(&r); p[m->L[l].w1i + i] = sd * rng_n(&r);
            p[m->L[l].w2r + i] = sd * rng_n(&r); p[m->L[l].w2i + i] = sd * rng_n(&r);
            p[m->L[l].w3r + i] = 0.7f * sf * rng_n(&r); p[m->L[l].w3i + i] = 0.7f * sf * rng_n(&r);
        }
    }
    for (int d = 0; d < BD; d++) p[m->norm_f + d] = 1.0f;
    // Sharper initial W & mu_min=0.05 so H_h = W^H W + mu I has nontrivial condition number (~8-20) -> real Krylov K curve!
    float sl = 0.90f / sqrtf((float)BDH);
    for (size_t i = 0; i < BH * LY_R * BDH; i++) { p[m->ly_wr + i] = sl * rng_n(&r); p[m->ly_wi + i] = sl * rng_n(&r); }
    for (int h = 0; h < BH; h++) { p[m->ly_lmu + h] = -1.2f; p[m->ly_g + h] = 0.0f; } // ZERO-INIT GATE!
    for (int k = 0; k < 4; k++) p[m->cp_w + k] = 0.0f;
    for (int d = 0; d < BD; d++) { p[m->cp_gwr + d] = 0.2f * se * rng_n(&r); p[m->cp_gwi + d] = 0.2f * se * rng_n(&r); }
    p[m->cp_gb] = 0.0f;
}

// ============================================================================
// Analytical Bus Helper 1: Causal Z4 Stack + Blood Lexer vs Matched Placebo
// ============================================================================
static float g_z4_placebo_tbl[BVOC][Z4_DIM];
static void init_z4_placebo(void) {
    Rng r = {0xCAFEBABE12345678ULL};
    for (int v = 0; v < BVOC; v++) {
        float s2 = 0.0f;
        for (int k = 0; k < Z4_DIM; k++) { g_z4_placebo_tbl[v][k] = rng_n(&r); s2 += g_z4_placebo_tbl[v][k]*g_z4_placebo_tbl[v][k]; }
        // Match typical Z4 feature L2 norm (~2.0)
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

// ============================================================================
// Analytical Bus Helper 2: Causal Longest-Suffix Automaton inside [0..t-1]
// ============================================================================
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

// ============================================================================
// Analytical Bus Helper 3: Complex Hermitian 16x16 Cholesky, Krylov-CG & Cond#
// ============================================================================
static void build_lyap_H(const float *Wr, const float *Wi, float mu, float Hr[BDH][BDH], float Hi[BDH][BDH]) {
    for (int i = 0; i < BDH; i++) for (int j = 0; j < BDH; j++) {
        float sr = (i == j) ? mu : 0.0f, si = 0.0f;
        for (int r = 0; r < LY_R; r++) {
            float ar = Wr[r*BDH+i], ai = Wi[r*BDH+i], br = Wr[r*BDH+j], bi = Wi[r*BDH+j];
            sr += ar*br + ai*bi; si += ar*bi - ai*br;
        }
        Hr[i][j] = sr; Hi[i][j] = si;
    }
}

static void chol_factor16(const float Hr[BDH][BDH], const float Hi[BDH][BDH], float Lr[BDH][BDH], float Li[BDH][BDH]) {
    memset(Lr, 0, sizeof(float)*BDH*BDH); memset(Li, 0, sizeof(float)*BDH*BDH);
    for (int i = 0; i < BDH; i++) for (int j = 0; j <= i; j++) {
        double sr = Hr[i][j], si = Hi[i][j];
        for (int k = 0; k < j; k++) {
            sr -= (double)Lr[i][k]*Lr[j][k] + (double)Li[i][k]*Li[j][k];
            si -= (double)Li[i][k]*Lr[j][k] - (double)Lr[i][k]*Li[j][k];
        }
        if (i == j) { Lr[i][j] = (float)sqrt(sr > 1e-12 ? sr : 1e-12); Li[i][j] = 0.0f; }
        else { double d = Lr[j][j]; Lr[i][j] = (float)(sr / d); Li[i][j] = (float)(si / d); }
    }
}

static void chol_solve16(const float Lr[BDH][BDH], const float Li[BDH][BDH],
                         const float br[BDH], const float bi[BDH], float xr[BDH], float xi[BDH]) {
    double yr[BDH], yi[BDH];
    for (int i = 0; i < BDH; i++) {
        double sr = br[i], si = bi[i];
        for (int k = 0; k < i; k++) {
            sr -= (double)Lr[i][k]*yr[k] - (double)Li[i][k]*yi[k];
            si -= (double)Lr[i][k]*yi[k] + (double)Li[i][k]*yr[k];
        }
        double d = Lr[i][i]; yr[i] = sr / d; yi[i] = si / d;
    }
    for (int i = BDH - 1; i >= 0; i--) {
        double sr = yr[i], si = yi[i];
        for (int k = i + 1; k < BDH; k++) {
            sr -= (double)Lr[k][i]*xr[k] + (double)Li[k][i]*xi[k];
            si -= (double)Lr[k][i]*xi[k] - (double)Li[k][i]*xr[k];
        }
        double d = Lr[i][i]; xr[i] = (float)(sr / d); xi[i] = (float)(si / d);
    }
}

static double cond_hermitian16(const float Hr[BDH][BDH], const float Hi[BDH][BDH]) {
    // Power iteration for lambda_max(H) and inverse power iteration via Cholesky for lambda_min(H)
    float Lr[BDH][BDH], Li[BDH][BDH];
    chol_factor16(Hr, Hi, Lr, Li);
    float vr[BDH], vi[BDH], wr[BDH], wi[BDH];
    for (int i = 0; i < BDH; i++) { vr[i] = (float)(i + 1) * 0.1f; vi[i] = (float)(BDH - i) * 0.05f; }
    double lmax = 1.0;
    for (int it = 0; it < 30; it++) {
        double n2 = 0;
        for (int i = 0; i < BDH; i++) {
            float sr = 0, si = 0;
            for (int j = 0; j < BDH; j++) { sr += Hr[i][j]*vr[j] - Hi[i][j]*vi[j]; si += Hr[i][j]*vi[j] + Hi[i][j]*vr[j]; }
            wr[i] = sr; wi[i] = si; n2 += (double)sr*sr + (double)si*si;
        }
        lmax = sqrt(n2);
        for (int i = 0; i < BDH; i++) { vr[i] = (float)(wr[i]/lmax); vi[i] = (float)(wi[i]/lmax); }
    }
    for (int i = 0; i < BDH; i++) { vr[i] = (i & 1) ? 0.3f : -0.2f; vi[i] = 0.1f; }
    double inv_lmin = 1.0;
    for (int it = 0; it < 30; it++) {
        chol_solve16(Lr, Li, vr, vi, wr, wi);
        double n2 = 0;
        for (int i = 0; i < BDH; i++) n2 += (double)wr[i]*wr[i] + (double)wi[i]*wi[i];
        inv_lmin = sqrt(n2);
        for (int i = 0; i < BDH; i++) { vr[i] = (float)(wr[i]/inv_lmin); vi[i] = (float)(wi[i]/inv_lmin); }
    }
    return lmax * inv_lmin;
}

static void krylov_cg16(const float Hr[BDH][BDH], const float Hi[BDH][BDH],
                        const float ur[BDH], const float ui[BDH], int K, float yr[BDH], float yi[BDH]) {
    float rr[BDH], ri[BDH], pr[BDH], pi[BDH];
    float rr_n = 0.0f;
    for (int i = 0; i < BDH; i++) {
        yr[i] = 0; yi[i] = 0; rr[i] = pr[i] = ur[i]; ri[i] = pi[i] = ui[i];
        rr_n += rr[i]*rr[i] + ri[i]*ri[i];
    }
    for (int k = 0; k < K && rr_n > 1e-20f; k++) {
        float Hpr[BDH], Hpi[BDH], pHp = 0.0f;
        for (int i = 0; i < BDH; i++) {
            float sr = 0, si = 0;
            for (int j = 0; j < BDH; j++) { sr += Hr[i][j]*pr[j] - Hi[i][j]*pi[j]; si += Hr[i][j]*pi[j] + Hi[i][j]*pr[j]; }
            Hpr[i] = sr; Hpi[i] = si;
            pHp += pr[i]*sr + pi[i]*si;
        }
        float ak = rr_n / (pHp + 1e-20f), rr_new = 0.0f;
        for (int i = 0; i < BDH; i++) {
            yr[i] += ak * pr[i]; yi[i] += ak * pi[i];
            rr[i] -= ak * Hpr[i]; ri[i] -= ak * Hpi[i];
            rr_new += rr[i]*rr[i] + ri[i]*ri[i];
        }
        float bk = rr_new / (rr_n + 1e-20f);
        for (int i = 0; i < BDH; i++) { pr[i] = rr[i] + bk*pr[i]; pi[i] = ri[i] + bk*pi[i]; }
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

static double seq_fwd_bwd(const BLayout *m, const float *p, float *g,
                          const uint8_t *x, const uint8_t *y_tgt, int T,
                          int bus_mask, int K_lyap, float *logits_out, int do_bwd) {
    float om[BDH];
    for (int c = 0; c < BDH; c++) om[c] = powf(1000.0f, -(float)c / (float)BDH);

    int use_z4 = (bus_mask & (BUS_Z4 | BUS_Z4_PLACEBO)) != 0;
    int z4_plc = (bus_mask & BUS_Z4_PLACEBO) != 0;
    int use_ly = (bus_mask & BUS_LYAP) != 0;
    int use_lp = (bus_mask & BUS_LYAP_PLACEBO) != 0;

    float z4f[BT][Z4_DIM];
    int cp_tok[BT], cp_bkt[BT]; float cp_sc[BT];
    if (use_z4) extract_z4_features(x, T, z4_plc, z4f);
    if (bus_mask & BUS_COPY) extract_copy_preds(x, T, cp_tok, cp_bkt, cp_sc);

    float xr[BNL + 1][BT][BD], xi[BNL + 1][BT][BD];
    float z4pr[BT][BD], z4pi[BT][BD];
    for (int t = 0; t < T; t++) {
        int tok = x[t];
        for (int d = 0; d < BD; d++) {
            xr[0][t][d] = p[m->emb_r + tok*BD + d];
            xi[0][t][d] = p[m->emb_i + tok*BD + d];
        }
        if (use_z4) {
            float gz = p[m->z4_g];
            for (int d = 0; d < BD; d++) {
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

    float n1r[BNL][BT][BD], n1i[BNL][BT][BD], ir1[BNL][BT];
    float qr[BNL][BT][BD], qi[BNL][BT][BD], kr[BNL][BT][BD], ki[BNL][BT][BD];
    float vr[BNL][BT][BD], vi[BNL][BT][BD], rqr[BNL][BT][BD], rqi[BNL][BT][BD];
    float rkr[BNL][BT][BD], rki[BNL][BT][BD], iq_s[BNL][BT][BH], ik_s[BNL][BT][BH];
    float attn_w[BNL][BH][BT][BT];
    float aor[BNL][BT][BD], aoi[BNL][BT][BD], midr[BNL][BT][BD], midi[BNL][BT][BD];
    float n2r[BNL][BT][BD], n2i[BNL][BT][BD], ir2[BNL][BT];
    float ur[BNL][BT][BF], ui[BNL][BT][BF], vfr[BNL][BT][BF], vfi[BNL][BT][BF];
    float hr[BNL][BT][BF], hi[BNL][BT][BF];

    for (int l = 0; l < BNL; l++) {
        for (int t = 0; t < T; t++) {
            float s2 = 0;
            for (int d = 0; d < BD; d++) s2 += xr[l][t][d]*xr[l][t][d] + xi[l][t][d]*xi[l][t][d];
            ir1[l][t] = 1.0f / sqrtf(s2 * (1.0f / BD) + 1e-6f);
            for (int d = 0; d < BD; d++) {
                n1r[l][t][d] = xr[l][t][d] * ir1[l][t] * p[m->L[l].n1 + d];
                n1i[l][t][d] = xi[l][t][d] * ir1[l][t] * p[m->L[l].n1 + d];
            }
            lin_fwd(p + m->L[l].wqr, p + m->L[l].wqi, n1r[l][t], n1i[l][t], qr[l][t], qi[l][t], BD, BD);
            lin_fwd(p + m->L[l].wkr, p + m->L[l].wki, n1r[l][t], n1i[l][t], kr[l][t], ki[l][t], BD, BD);
            lin_fwd(p + m->L[l].wvr, p + m->L[l].wvi, n1r[l][t], n1i[l][t], vr[l][t], vi[l][t], BD, BD);
            for (int h = 0; h < BH; h++) {
                float nq = 0, nk = 0;
                for (int c = 0; c < BDH; c++) {
                    int d = h*BDH + c;
                    nq += qr[l][t][d]*qr[l][t][d] + qi[l][t][d]*qi[l][t][d];
                    nk += kr[l][t][d]*kr[l][t][d] + ki[l][t][d]*ki[l][t][d];
                }
                iq_s[l][t][h] = 1.0f / sqrtf(nq + 1e-6f);
                ik_s[l][t][h] = 1.0f / sqrtf(nk + 1e-6f);
                for (int c = 0; c < BDH; c++) {
                    int d = h*BDH + c;
                    float cs = cosf(om[c] * (float)t), sn = -sinf(om[c] * (float)t);
                    float q0r = qr[l][t][d] * iq_s[l][t][h], q0i = qi[l][t][d] * iq_s[l][t][h];
                    float k0r = kr[l][t][d] * ik_s[l][t][h], k0i = ki[l][t][d] * ik_s[l][t][h];
                    rqr[l][t][d] = q0r*cs - q0i*sn; rqi[l][t][d] = q0r*sn + q0i*cs;
                    rkr[l][t][d] = k0r*cs - k0i*sn; rki[l][t][d] = k0r*sn + k0i*cs;
                }
            }
        }
        for (int h = 0; h < BH; h++) {
            float gam = 0.05f * softplusf(p[m->L[l].loc_gamma + h]);
            float beta = softplusf(p[m->L[l].loc_beta + h]);
            float sink = p[m->L[l].loc_sink + h];
            float gn = p[m->L[l].loc_gain + h];
            for (int t = 0; t < T; t++) {
                float sc[BT], mx = sink;
                for (int j = 0; j <= t; j++) {
                    float dot = 0;
                    for (int c = 0; c < BDH; c++) {
                        int d = h*BDH + c;
                        dot += rqr[l][t][d]*rkr[l][j][d] + rqi[l][t][d]*rki[l][j][d];
                    }
                    sc[j] = beta * dot - gam * (float)(t - j);
                    if (sc[j] > mx) mx = sc[j];
                }
                float den = expf(sink - mx);
                for (int j = 0; j <= t; j++) { sc[j] = expf(sc[j] - mx); den += sc[j]; }
                float invd = 1.0f / den;
                for (int c = 0; c < BDH; c++) { aor[l][t][h*BDH+c] = 0; aoi[l][t][h*BDH+c] = 0; }
                for (int j = 0; j <= t; j++) {
                    float wj = sc[j] * invd;
                    attn_w[l][h][t][j] = wj;
                    float wjg = wj * gn;
                    for (int c = 0; c < BDH; c++) {
                        int d = h*BDH + c;
                        aor[l][t][d] += wjg * vr[l][j][d];
                        aoi[l][t][d] += wjg * vi[l][j][d];
                    }
                }
            }
        }
        for (int t = 0; t < T; t++) {
            float wr_o[BD], wi_o[BD];
            lin_fwd(p + m->L[l].wor, p + m->L[l].woi, aor[l][t], aoi[l][t], wr_o, wi_o, BD, BD);
            float s2 = 0;
            for (int d = 0; d < BD; d++) {
                midr[l][t][d] = xr[l][t][d] + wr_o[d];
                midi[l][t][d] = xi[l][t][d] + wi_o[d];
                s2 += midr[l][t][d]*midr[l][t][d] + midi[l][t][d]*midi[l][t][d];
            }
            ir2[l][t] = 1.0f / sqrtf(s2 * (1.0f / BD) + 1e-6f);
            for (int d = 0; d < BD; d++) {
                n2r[l][t][d] = midr[l][t][d] * ir2[l][t] * p[m->L[l].n2 + d];
                n2i[l][t][d] = midi[l][t][d] * ir2[l][t] * p[m->L[l].n2 + d];
            }
            lin_fwd(p + m->L[l].w1r, p + m->L[l].w1i, n2r[l][t], n2i[l][t], ur[l][t], ui[l][t], BF, BD);
            lin_fwd(p + m->L[l].w2r, p + m->L[l].w2i, n2r[l][t], n2i[l][t], vfr[l][t], vfi[l][t], BF, BD);
            for (int f = 0; f < BF; f++) {
                hr[l][t][f] = ur[l][t][f] * sigmoidf(ur[l][t][f]) * vfr[l][t][f];
                hi[l][t][f] = ui[l][t][f] * sigmoidf(ui[l][t][f]) * vfi[l][t][f];
            }
            float fr[BD], fi2[BD];
            lin_fwd(p + m->L[l].w3r, p + m->L[l].w3i, hr[l][t], hi[l][t], fr, fi2, BD, BF);
            for (int d = 0; d < BD; d++) {
                xr[l+1][t][d] = midr[l][t][d] + fr[d];
                xi[l+1][t][d] = midi[l][t][d] + fi2[d];
            }
        }
    }

    float psir[BT][BD], psii[BT][BD], irf[BT];
    float outr[BT][BD], outi[BT][BD];
    float ly_inv[BT][BH], ly_ur[BT][BD], ly_ui[BT][BD], ly_yr[BT][BD], ly_yi[BT][BD];
    float ly_zr[BT][BH][LY_R], ly_zi[BT][BH][LY_R], ly_mu[BH];
    float ly_Hr[BH][BDH][BDH], ly_Hi[BH][BDH][BDH], ly_Lr[BH][BDH][BDH], ly_Li[BH][BDH][BDH];
    if (use_ly || use_lp) {
        for (int h = 0; h < BH; h++) {
            ly_mu[h] = 0.05f + softplusf(p[m->ly_lmu + h]);
            if (use_ly) {
                build_lyap_H(p + m->ly_wr + h*LY_R*BDH, p + m->ly_wi + h*LY_R*BDH, ly_mu[h], ly_Hr[h], ly_Hi[h]);
                chol_factor16(ly_Hr[h], ly_Hi[h], ly_Lr[h], ly_Li[h]);
            }
        }
    }

    float cp_gate[BT];
    double loss_sum = 0.0;
    float dlog[BT][BVOC];

    for (int t = 0; t < T; t++) {
        float s2 = 0;
        for (int d = 0; d < BD; d++) s2 += xr[BNL][t][d]*xr[BNL][t][d] + xi[BNL][t][d]*xi[BNL][t][d];
        irf[t] = 1.0f / sqrtf(s2 * (1.0f / BD) + 1e-6f);
        for (int d = 0; d < BD; d++) {
            psir[t][d] = xr[BNL][t][d] * irf[t] * p[m->norm_f + d];
            psii[t][d] = xi[BNL][t][d] * irf[t] * p[m->norm_f + d];
            outr[t][d] = psir[t][d]; outi[t][d] = psii[t][d];
        }
        if (use_ly || use_lp) {
            for (int h = 0; h < BH; h++) {
                float n2 = 0;
                for (int c = 0; c < BDH; c++) { int d = h*BDH+c; n2 += psir[t][d]*psir[t][d] + psii[t][d]*psii[t][d]; }
                ly_inv[t][h] = 1.0f / sqrtf(n2 + 1e-6f);
                for (int c = 0; c < BDH; c++) {
                    int d = h*BDH + c;
                    ly_ur[t][d] = psir[t][d] * ly_inv[t][h];
                    ly_ui[t][d] = psii[t][d] * ly_inv[t][h];
                }
                if (use_ly) {
                    if (K_lyap == 0) chol_solve16(ly_Lr[h], ly_Li[h], ly_ur[t] + h*BDH, ly_ui[t] + h*BDH, ly_yr[t] + h*BDH, ly_yi[t] + h*BDH);
                    else krylov_cg16(ly_Hr[h], ly_Hi[h], ly_ur[t] + h*BDH, ly_ui[t] + h*BDH, K_lyap, ly_yr[t] + h*BDH, ly_yi[t] + h*BDH);
                } else {
                    // Placebo: 1-step Hermitian projection y = (1/(1+mu)) W^H (W u), exact same 774 params, NO inverse!
                    const float *Wr = p + m->ly_wr + h*LY_R*BDH, *Wi = p + m->ly_wi + h*LY_R*BDH;
                    float s = 1.0f / (1.0f + ly_mu[h]);
                    for (int r = 0; r < LY_R; r++) {
                        float sr = 0, si = 0;
                        for (int c = 0; c < BDH; c++) {
                            int d = h*BDH + c;
                            sr += Wr[r*BDH+c]*ly_ur[t][d] - Wi[r*BDH+c]*ly_ui[t][d];
                            si += Wr[r*BDH+c]*ly_ui[t][d] + Wi[r*BDH+c]*ly_ur[t][d];
                        }
                        ly_zr[t][h][r] = sr; ly_zi[t][h][r] = si;
                    }
                    for (int c = 0; c < BDH; c++) {
                        int d = h*BDH + c;
                        float sr = 0, si = 0;
                        for (int r = 0; r < LY_R; r++) {
                            sr += Wr[r*BDH+c]*ly_zr[t][h][r] + Wi[r*BDH+c]*ly_zi[t][h][r];
                            si += Wr[r*BDH+c]*ly_zi[t][h][r] - Wi[r*BDH+c]*ly_zr[t][h][r];
                        }
                        ly_yr[t][d] = s * sr; ly_yi[t][d] = s * si;
                    }
                }
                float gl = p[m->ly_g + h];
                for (int c = 0; c < BDH; c++) {
                    int d = h*BDH + c;
                    outr[t][d] += gl * ly_yr[t][d];
                    outi[t][d] += gl * ly_yi[t][d];
                }
            }
        }
        float lg[BVOC], mx = -1e30f;
        for (int v = 0; v < BVOC; v++) {
            float s = 0;
            const float *er = p + m->emb_r + v*BD, *ei = p + m->emb_i + v*BD;
            for (int d = 0; d < BD; d++) s += er[d]*outr[t][d] + ei[d]*outi[t][d];
            lg[v] = s;
        }
        cp_gate[t] = 0.0f;
        if ((bus_mask & BUS_COPY) && cp_tok[t] >= 0) {
            float gz = p[m->cp_gb];
            for (int d = 0; d < BD; d++) gz += p[m->cp_gwr + d]*psir[t][d] + p[m->cp_gwi + d]*psii[t][d];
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

    float dxr[BT][BD], dxi[BT][BD];
    for (int t = 0; t < T; t++) {
        float dour[BD] = {0}, doui[BD] = {0};
        float dpsir[BD] = {0}, dpsii[BD] = {0};
        if ((bus_mask & BUS_COPY) && cp_tok[t] >= 0) {
            float dl = dlog[t][cp_tok[t]];
            float cw = p[m->cp_w + cp_bkt[t]], sc = cp_sc[t], cg = cp_gate[t];
            g[m->cp_w + cp_bkt[t]] += dl * cg * sc;
            float dgz = dl * cw * sc * cg * (1.0f - cg);
            g[m->cp_gb] += dgz;
            for (int d = 0; d < BD; d++) {
                g[m->cp_gwr + d] += dgz * psir[t][d];
                g[m->cp_gwi + d] += dgz * psii[t][d];
                dpsir[d] += dgz * p[m->cp_gwr + d];
                dpsii[d] += dgz * p[m->cp_gwi + d];
            }
        }
        for (int v = 0; v < BVOC; v++) {
            float dl = dlog[t][v];
            const float *er = p + m->emb_r + v*BD, *ei = p + m->emb_i + v*BD;
            float *ger = g + m->emb_r + v*BD, *gei = g + m->emb_i + v*BD;
            for (int d = 0; d < BD; d++) {
                ger[d] += dl * outr[t][d]; gei[d] += dl * outi[t][d];
                dour[d] += dl * er[d];     doui[d] += dl * ei[d];
            }
        }
        for (int d = 0; d < BD; d++) { dpsir[d] += dour[d]; dpsii[d] += doui[d]; }

        if (use_ly) {
            for (int h = 0; h < BH; h++) {
                float gl = p[m->ly_g + h];
                float gyr[BDH], gyi[BDH], vr_h[BDH], vi_h[BDH];
                float dg = 0;
                for (int c = 0; c < BDH; c++) {
                    int d = h*BDH + c;
                    dg += dour[d]*ly_yr[t][d] + doui[d]*ly_yi[t][d];
                    gyr[c] = gl * dour[d]; gyi[c] = gl * doui[d];
                }
                g[m->ly_g + h] += dg;
                chol_solve16(ly_Lr[h], ly_Li[h], gyr, gyi, vr_h, vi_h);
                const float *Wr = p + m->ly_wr + h*LY_R*BDH, *Wi = p + m->ly_wi + h*LY_R*BDH;
                float *gWr = g + m->ly_wr + h*LY_R*BDH, *gWi = g + m->ly_wi + h*LY_R*BDH;
                for (int r = 0; r < LY_R; r++) {
                    float wvr = 0, wvi = 0, wyr = 0, wyi = 0;
                    for (int c = 0; c < BDH; c++) {
                        int d = h*BDH + c;
                        wvr += Wr[r*BDH+c]*vr_h[c] - Wi[r*BDH+c]*vi_h[c];
                        wvi += Wr[r*BDH+c]*vi_h[c] + Wi[r*BDH+c]*vr_h[c];
                        wyr += Wr[r*BDH+c]*ly_yr[t][d] - Wi[r*BDH+c]*ly_yi[t][d];
                        wyi += Wr[r*BDH+c]*ly_yi[t][d] + Wi[r*BDH+c]*ly_yr[t][d];
                    }
                    for (int c = 0; c < BDH; c++) {
                        int d = h*BDH + c;
                        float yr_c = ly_yr[t][d], yi_c = ly_yi[t][d];
                        gWr[r*BDH+c] -= (wvr*yr_c + wvi*yi_c) + (wyr*vr_h[c] + wyi*vi_h[c]);
                        gWi[r*BDH+c] -= (wvi*yr_c - wvr*yi_c) + (wyi*vr_h[c] - wyr*vi_h[c]);
                    }
                }
                float dmu = 0;
                for (int c = 0; c < BDH; c++) { int d = h*BDH+c; dmu -= vr_h[c]*ly_yr[t][d] + vi_h[c]*ly_yi[t][d]; }
                g[m->ly_lmu + h] += dmu * sigmoidf(p[m->ly_lmu + h]);
                float dot = 0;
                for (int c = 0; c < BDH; c++) { int d = h*BDH+c; dot += vr_h[c]*ly_ur[t][d] + vi_h[c]*ly_ui[t][d]; }
                for (int c = 0; c < BDH; c++) {
                    int d = h*BDH + c;
                    dpsir[d] += ly_inv[t][h] * (vr_h[c] - dot * ly_ur[t][d]);
                    dpsii[d] += ly_inv[t][h] * (vi_h[c] - dot * ly_ui[t][d]);
                }
            }
        } else if (use_lp) {
            for (int h = 0; h < BH; h++) {
                float gl = p[m->ly_g + h], s = 1.0f / (1.0f + ly_mu[h]);
                float gyr[BDH], gyi[BDH], qr_h[LY_R], qi_h[LY_R], dur_h[BDH] = {0}, dui_h[BDH] = {0};
                float dg = 0, gy_y = 0;
                for (int c = 0; c < BDH; c++) {
                    int d = h*BDH + c;
                    dg += dour[d]*ly_yr[t][d] + doui[d]*ly_yi[t][d];
                    gyr[c] = gl * dour[d]; gyi[c] = gl * doui[d];
                    gy_y += gyr[c]*ly_yr[t][d] + gyi[c]*ly_yi[t][d];
                }
                g[m->ly_g + h] += dg;
                g[m->ly_lmu + h] += (-s * gy_y) * sigmoidf(p[m->ly_lmu + h]);
                const float *Wr = p + m->ly_wr + h*LY_R*BDH, *Wi = p + m->ly_wi + h*LY_R*BDH;
                float *gWr = g + m->ly_wr + h*LY_R*BDH, *gWi = g + m->ly_wi + h*LY_R*BDH;
                for (int r = 0; r < LY_R; r++) {
                    float sr = 0, si = 0;
                    for (int c = 0; c < BDH; c++) {
                        sr += Wr[r*BDH+c]*gyr[c] - Wi[r*BDH+c]*gyi[c];
                        si += Wr[r*BDH+c]*gyi[c] + Wi[r*BDH+c]*gyr[c];
                    }
                    qr_h[r] = s * sr; qi_h[r] = s * si;
                    float szr = s * ly_zr[t][h][r], szi = s * ly_zi[t][h][r];
                    for (int c = 0; c < BDH; c++) {
                        int d = h*BDH + c;
                        float ur_c = ly_ur[t][d], ui_c = ly_ui[t][d];
                        gWr[r*BDH+c] += (qr_h[r]*ur_c + qi_h[r]*ui_c) + (szr*gyr[c] + szi*gyi[c]);
                        gWi[r*BDH+c] += (qi_h[r]*ur_c - qr_h[r]*ui_c) + (szi*gyr[c] - szr*gyi[c]);
                        dur_h[c] += Wr[r*BDH+c]*qr_h[r] + Wi[r*BDH+c]*qi_h[r];
                        dui_h[c] += Wr[r*BDH+c]*qi_h[r] - Wi[r*BDH+c]*qr_h[r];
                    }
                }
                float dot = 0;
                for (int c = 0; c < BDH; c++) { int d = h*BDH+c; dot += dur_h[c]*ly_ur[t][d] + dui_h[c]*ly_ui[t][d]; }
                for (int c = 0; c < BDH; c++) {
                    int d = h*BDH + c;
                    dpsir[d] += ly_inv[t][h] * (dur_h[c] - dot * ly_ur[t][d]);
                    dpsii[d] += ly_inv[t][h] * (dui_h[c] - dot * ly_ui[t][d]);
                }
            }
        }

        float dot_nf = 0;
        for (int d = 0; d < BD; d++) {
            float xr_d = xr[BNL][t][d], xi_d = xi[BNL][t][d];
            g[m->norm_f + d] += (dpsir[d]*xr_d + dpsii[d]*xi_d) * irf[t];
            dot_nf += (dpsir[d]*xr_d + dpsii[d]*xi_d) * p[m->norm_f + d];
        }
        float c_nf = dot_nf * (irf[t]*irf[t]*irf[t] / (float)BD);
        for (int d = 0; d < BD; d++) {
            dxr[t][d] = dpsir[d]*p[m->norm_f+d]*irf[t] - xr[BNL][t][d]*c_nf;
            dxi[t][d] = dpsii[d]*p[m->norm_f+d]*irf[t] - xi[BNL][t][d]*c_nf;
        }
    }

    for (int l = BNL - 1; l >= 0; l--) {
        float dmidr[BT][BD], dmidi[BT][BD];
        for (int t = 0; t < T; t++) {
            float dhr[BF] = {0}, dhi[BF] = {0};
            lin_bwd(p+m->L[l].w3r, p+m->L[l].w3i, hr[l][t], hi[l][t], dxr[t], dxi[t],
                    g+m->L[l].w3r, g+m->L[l].w3i, dhr, dhi, BD, BF);
            float dur[BF], dui[BF], dvfr[BF], dvfi[BF];
            for (int f = 0; f < BF; f++) {
                float sr = sigmoidf(ur[l][t][f]), si = sigmoidf(ui[l][t][f]);
                float swr = ur[l][t][f]*sr, swi = ui[l][t][f]*si;
                dvfr[f] = dhr[f] * swr; dvfi[f] = dhi[f] * swi;
                dur[f] = dhr[f] * vfr[l][t][f] * (sr * (1.0f + ur[l][t][f] * (1.0f - sr)));
                dui[f] = dhi[f] * vfi[l][t][f] * (si * (1.0f + ui[l][t][f] * (1.0f - si)));
            }
            float dn2r[BD] = {0}, dn2i[BD] = {0};
            lin_bwd(p+m->L[l].w1r, p+m->L[l].w1i, n2r[l][t], n2i[l][t], dur, dui,
                    g+m->L[l].w1r, g+m->L[l].w1i, dn2r, dn2i, BF, BD);
            lin_bwd(p+m->L[l].w2r, p+m->L[l].w2i, n2r[l][t], n2i[l][t], dvfr, dvfi,
                    g+m->L[l].w2r, g+m->L[l].w2i, dn2r, dn2i, BF, BD);
            float dot2 = 0;
            for (int d = 0; d < BD; d++) {
                g[m->L[l].n2 + d] += (dn2r[d]*midr[l][t][d] + dn2i[d]*midi[l][t][d]) * ir2[l][t];
                dot2 += (dn2r[d]*midr[l][t][d] + dn2i[d]*midi[l][t][d]) * p[m->L[l].n2 + d];
            }
            float c2 = dot2 * (ir2[l][t]*ir2[l][t]*ir2[l][t] / (float)BD);
            for (int d = 0; d < BD; d++) {
                dmidr[t][d] = dxr[t][d] + dn2r[d]*p[m->L[l].n2+d]*ir2[l][t] - midr[l][t][d]*c2;
                dmidi[t][d] = dxi[t][d] + dn2i[d]*p[m->L[l].n2+d]*ir2[l][t] - midi[l][t][d]*c2;
            }
        }
        float daor[BT][BD], daoi[BT][BD];
        for (int t = 0; t < T; t++) {
            memset(daor[t], 0, sizeof daor[t]); memset(daoi[t], 0, sizeof daoi[t]);
            lin_bwd(p+m->L[l].wor, p+m->L[l].woi, aor[l][t], aoi[l][t], dmidr[t], dmidi[t],
                    g+m->L[l].wor, g+m->L[l].woi, daor[t], daoi[t], BD, BD);
        }
        float drqr[BT][BD], drqi[BT][BD], drkr[BT][BD], drki[BT][BD], dvr[BT][BD], dvi[BT][BD];
        memset(drqr, 0, sizeof drqr); memset(drqi, 0, sizeof drqi);
        memset(drkr, 0, sizeof drkr); memset(drki, 0, sizeof drki);
        memset(dvr,  0, sizeof dvr);  memset(dvi,  0, sizeof dvi);
        for (int h = 0; h < BH; h++) {
            float raw_gam = p[m->L[l].loc_gamma + h], raw_beta = p[m->L[l].loc_beta + h];
            float beta = softplusf(raw_beta), gn = p[m->L[l].loc_gain + h];
            float dgam_tot = 0, dbeta_tot = 0, dsink_tot = 0, dgn_tot = 0;
            for (int t = 0; t < T; t++) {
                float dwo[BT], sum_w = 0, sw_dwo = 0;
                for (int j = 0; j <= t; j++) {
                    float wj = attn_w[l][h][t][j]; sum_w += wj;
                    float dv_dot = 0;
                    for (int c = 0; c < BDH; c++) {
                        int d = h*BDH + c;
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
                    for (int c = 0; c < BDH; c++) {
                        int d = h*BDH + c;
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
            float dqr[BD], dqi[BD], dkr[BD], dki[BD];
            for (int h = 0; h < BH; h++) {
                float dq0r[BDH], dq0i[BDH], dk0r[BDH], dk0i[BDH], uqr[BDH], uqi[BDH], ukr[BDH], uki[BDH];
                float dotq = 0, dotk = 0;
                for (int c = 0; c < BDH; c++) {
                    int d = h*BDH + c;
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
                for (int c = 0; c < BDH; c++) {
                    int d = h*BDH + c;
                    dqr[d] = iq_s[l][t][h] * (dq0r[c] - dotq * uqr[c]);
                    dqi[d] = iq_s[l][t][h] * (dq0i[c] - dotq * uqi[c]);
                    dkr[d] = ik_s[l][t][h] * (dk0r[c] - dotk * ukr[c]);
                    dki[d] = ik_s[l][t][h] * (dk0i[c] - dotk * uki[c]);
                }
            }
            float dn1r[BD] = {0}, dn1i[BD] = {0};
            lin_bwd(p+m->L[l].wqr, p+m->L[l].wqi, n1r[l][t], n1i[l][t], dqr, dqi, g+m->L[l].wqr, g+m->L[l].wqi, dn1r, dn1i, BD, BD);
            lin_bwd(p+m->L[l].wkr, p+m->L[l].wki, n1r[l][t], n1i[l][t], dkr, dki, g+m->L[l].wkr, g+m->L[l].wki, dn1r, dn1i, BD, BD);
            lin_bwd(p+m->L[l].wvr, p+m->L[l].wvi, n1r[l][t], n1i[l][t], dvr[t], dvi[t], g+m->L[l].wvr, g+m->L[l].wvi, dn1r, dn1i, BD, BD);
            float dot1 = 0;
            for (int d = 0; d < BD; d++) {
                g[m->L[l].n1 + d] += (dn1r[d]*xr[l][t][d] + dn1i[d]*xi[l][t][d]) * ir1[l][t];
                dot1 += (dn1r[d]*xr[l][t][d] + dn1i[d]*xi[l][t][d]) * p[m->L[l].n1 + d];
            }
            float c1 = dot1 * (ir1[l][t]*ir1[l][t]*ir1[l][t] / (float)BD);
            for (int d = 0; d < BD; d++) {
                dxr[t][d] = dmidr[t][d] + dn1r[d]*p[m->L[l].n1+d]*ir1[l][t] - xr[l][t][d]*c1;
                dxi[t][d] = dmidi[t][d] + dn1i[d]*p[m->L[l].n1+d]*ir1[l][t] - xi[l][t][d]*c1;
            }
        }
    }
    for (int t = 0; t < T; t++) {
        int tok = x[t];
        for (int d = 0; d < BD; d++) {
            g[m->emb_r + tok*BD + d] += dxr[t][d];
            g[m->emb_i + tok*BD + d] += dxi[t][d];
        }
        if (use_z4) {
            float gz = p[m->z4_g], dgz = 0;
            for (int d = 0; d < BD; d++) {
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

// ============================================================================
// Verification: Causality + Exact Gradcheck for BOTH Real & Placebo Modules
// ============================================================================
static void run_verify(const BLayout *m, const uint8_t *sample) {
    float *p = (float *)malloc(m->n_params * sizeof(float));
    float *g = (float *)calloc(m->n_params, sizeof(float));
    int T = 32;
    uint8_t x1[BT], x2[BT], y[BT];
    memcpy(x1, sample, T);
    memcpy(x1 + 16, x1 + 2, 10);
    memcpy(x2, x1, T); memcpy(y, x1 + 1, T - 1); y[T - 1] = sample[T];
    x2[T - 1] ^= 0x55;

    int masks[2] = { BUS_Z4 | BUS_LYAP | BUS_COPY, BUS_Z4_PLACEBO | BUS_LYAP_PLACEBO | BUS_COPY };
    const char *mnames[2] = { "REAL_BUS", "PLACEBO_BUS" };
    printf("=== BUS_PRETRAIN_V2 VERIFY ===\n");
    for (int mi = 0; mi < 2; mi++) {
        init_params(m, p, 12345ULL);
        p[m->z4_g] = 0.25f;
        for (int h = 0; h < BH; h++) p[m->ly_g + h] = 0.20f;
        for (int k = 0; k < 4; k++) p[m->cp_w + k] = 0.15f + 0.05f * k;
        float l1[BT * BVOC], l2[BT * BVOC];
        seq_fwd_bwd(m, p, g, x1, y, T, masks[mi], 0, l1, 0);
        seq_fwd_bwd(m, p, g, x2, y, T, masks[mi], 0, l2, 0);
        float max_c = 0;
        for (int t = 0; t < T - 1; t++)
            for (int v = 0; v < BVOC; v++) {
                float d = fabsf(l1[t*BVOC + v] - l2[t*BVOC + v]);
                if (d > max_c) max_c = d;
            }
        memset(g, 0, m->n_params * sizeof(float));
        seq_fwd_bwd(m, p, g, x1, y, T, masks[mi], 0, NULL, 1);
        size_t probes[] = {
            m->z4_g, m->z4_wr + 7*Z4_DIM + 2, m->z4_wi + 13*Z4_DIM + 6,
            m->ly_g + 1, m->ly_lmu + 1, m->ly_wr + 1*LY_R*BDH + 23, m->ly_wi + 2*LY_R*BDH + 41,
            m->cp_w + 0, m->cp_gb, m->cp_gwr + 7
        };
        const char *pnames[] = {"z4_g","z4_wr","z4_wi","ly_g","ly_lmu","ly_wr","ly_wi","cp_w0","cp_gb","cp_gwr"};
        double max_rel = 0.0; const char *worst = "";
        float eps = 5e-3f;
        for (int i = 0; i < 10; i++) {
            size_t idx = probes[i]; float orig = p[idx];
            p[idx] = orig + eps; double lp = seq_fwd_bwd(m, p, g, x1, y, T, masks[mi], 0, NULL, 0) * M_LN2;
            p[idx] = orig - eps; double lm = seq_fwd_bwd(m, p, g, x1, y, T, masks[mi], 0, NULL, 0) * M_LN2;
            p[idx] = orig;
            double num = (lp - lm) / (2.0 * eps), ana = (double)g[idx];
            double rel = fabs(num - ana) / (fabs(ana) + fabs(num) + 1e-3);
            if (rel > max_rel) { max_rel = rel; worst = pnames[i]; }
        }
        printf("  %-11s CausalErr=%.2e | MaxGradRel=%.3e (%s)\n", mnames[mi], max_c, max_rel, worst);
        fflush(stdout);
        assert(max_c == 0.0f && max_rel < 1e-2);
    }
    free(p); free(g);
}

typedef struct {
    const BLayout *m;
    const float *p;
    float *g_local;
    const uint8_t *data;
    const size_t *offs;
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

static void make_eval_offs(size_t flen, uint64_t seed, size_t *offs, int n) {
    Rng r = {seed};
    for (int i = 0; i < n; i++) offs[i] = (size_t)(rng_u64(&r) % (flen - BT - 2));
}

int main(void) {
    init_z4_placebo();
    BLayout m = make_layout();
    size_t tr_len = 64 * 1024 * 1024, va_len = 0, te_len = 0;
    FILE *ft = fopen("data/blood_train_v5.bin", "rb"); assert(ft);
    uint8_t *tr = (uint8_t *)malloc(tr_len); assert(tr && fread(tr, 1, tr_len, ft) == tr_len); fclose(ft);
    uint8_t *va = load_file("data/blood_val.bin", &va_len);
    uint8_t *te = load_file("data/blood_test.bin", &te_len);

    run_verify(&m, va + 4096);

    enum { N_EVAL = 128, STEPS = 1500, STAGE_STEPS = 300 };
    size_t va_offs[N_EVAL], te_offs[N_EVAL];
    make_eval_offs(va_len, 101ULL, va_offs, N_EVAL);
    make_eval_offs(te_len, 202ULL, te_offs, N_EVAL);

    float *g_tot = (float *)malloc(m.n_params * sizeof(float));
    float *g_thr[16];
    for (int i = 0; i < 16; i++) g_thr[i] = (float *)malloc(m.n_params * sizeof(float));
    float *m1 = (float *)malloc(m.n_params * sizeof(float));
    float *v2 = (float *)malloc(m.n_params * sizeof(float));
    float *p_base_s42 = (float *)malloc(m.n_params * sizeof(float));
    float *p_fresh    = (float *)malloc(m.n_params * sizeof(float));
    init_params(&m, p_fresh, 42ULL);

    FILE *csv = fopen("runs/v7/bus_pretrain_v2.csv", "w"); assert(csv);
    fprintf(csv, "exp,seed,arm,bus_mask,steps,val_bpb,test_bpb,d_val_vs_base,d_test_vs_base,sec\n");

    // ======================== EXP 1: PLACEBO-CONTROLLED + 2-SEED FACTORIAL ========================
    struct { const char *name; int mask; int K_tr; } arms7[7] = {
        {"base",         0,                             0},
        {"placebo_Z4",   BUS_Z4_PLACEBO,                0},
        {"plus_Z4",      BUS_Z4,                        0},
        {"placebo_lyap", BUS_LYAP_PLACEBO,              0},
        {"plus_lyap",    BUS_LYAP,                      0},
        {"plus_copy",    BUS_COPY,                      0},
        {"plus_ALL",     BUS_Z4 | BUS_LYAP | BUS_COPY,  0},
    };
    uint64_t seeds[2] = {42ULL, 137ULL};
    for (int si = 0; si < 2; si++) {
        uint64_t sd = seeds[si];
        printf("\n=== EXP 1 (seed=%llu): PLACEBO-CONTROLLED BUS PRE-TRAINING (%d steps = %.2fM B) ===\n",
               (unsigned long long)sd, STEPS, (double)STEPS * BB * BT / 1e6);
        double bv = 0, bt = 0;
        for (int ai = 0; ai < 7; ai++) {
            // For seed 2, run the 4 decisive arms (base, placebo_Z4, plus_Z4, plus_ALL) to save time
            if (si == 1 && !(ai == 0 || ai == 1 || ai == 2 || ai == 6)) continue;
            float *p = (float *)malloc(m.n_params * sizeof(float));
            init_params(&m, p, sd);
            memset(m1, 0, m.n_params * sizeof(float));
            memset(v2, 0, m.n_params * sizeof(float));
            Rng drng = {777ULL + sd * 13ULL};
            size_t boffs[BB];
            double t0 = now_s();
            for (int st = 1; st <= STEPS; st++) {
                for (int b = 0; b < BB; b++) boffs[b] = (size_t)(rng_u64(&drng) % (tr_len - BT - 2));
                float lr = (st <= 60) ? (3e-3f * (float)st / 60.0f)
                                      : (3e-3f * (0.1f + 0.45f * (1.0f + cosf(3.14159265f * (float)(st - 60) / (float)(STEPS - 60)))));
                run_parallel_batch(&m, p, g_tot, g_thr, tr, boffs, BB, arms7[ai].mask, arms7[ai].K_tr, 1);
                adamw_step(p, g_tot, m1, v2, m.n_params, lr, st);
            }
            double dt = now_s() - t0;
            double vb = run_parallel_batch(&m, p, g_tot, g_thr, va, va_offs, N_EVAL, arms7[ai].mask, 0, 0);
            double tb = run_parallel_batch(&m, p, g_tot, g_thr, te, te_offs, N_EVAL, arms7[ai].mask, 0, 0);
            if (ai == 0) {
                bv = vb; bt = tb;
                if (si == 0) memcpy(p_base_s42, p, m.n_params * sizeof(float));
            }
            printf("  %-13s val=%.5f (%+.5f)  test=%.5f (%+.5f)  %.1fs | g: z4=%.3f ly=(%.3f,%.3f,%.3f) cp=(%.2f,%.2f,%.2f,%.2f)\n",
                   arms7[ai].name, vb, bv - vb, tb, bt - tb, dt,
                   p[m.z4_g], p[m.ly_g], p[m.ly_g+1], p[m.ly_g+2],
                   p[m.cp_w], p[m.cp_w+1], p[m.cp_w+2], p[m.cp_w+3]);
            fflush(stdout);
            fprintf(csv, "exp1,%llu,%s,%d,%d,%.7f,%.7f,%.7f,%.7f,%.2f\n",
                    (unsigned long long)sd, arms7[ai].name, arms7[ai].mask, STEPS, vb, tb, bv - vb, bt - tb, dt);
            if (arms7[ai].mask == BUS_LYAP) {
                printf("    [A_lyap kappa(H)]: ");
                for (int h = 0; h < BH; h++) {
                    float Hr[BDH][BDH], Hi[BDH][BDH];
                    float mu = 0.05f + softplusf(p[m.ly_lmu + h]);
                    build_lyap_H(p + m.ly_wr + h*LY_R*BDH, p + m.ly_wi + h*LY_R*BDH, mu, Hr, Hi);
                    printf("h%d=%.1f(mu=%.2f) ", h, cond_hermitian16(Hr, Hi), mu);
                }
                printf("\n    [A_lyap K-loop curve on test]: ");
                int ks[] = {1, 2, 3, 4, 8, 16, 0};
                for (int ki = 0; ki < 7; ki++) {
                    double tk = run_parallel_batch(&m, p, g_tot, g_thr, te, te_offs, N_EVAL, BUS_LYAP, ks[ki], 0);
                    if (ks[ki] > 0) printf("K=%d:%.5f ", ks[ki], tk);
                    else printf("exact:%.5f\n", tk);
                }
                fflush(stdout);
            }
            free(p);
        }
    }

    // ======================== EXP 2: SEQUENTIAL 3-STAGE HOT-PLUG CHAIN ========================
    // From base_1500 (seed=42): plug A_Z4 (+300) -> plug A_lyap (+300) -> plug A_copy (+300)
    // vs continuous base_cont control on IDENTICAL batches at every stage!
    printf("\n=== EXP 2: SEQUENTIAL 3-STAGE HOT-PLUG COMPOSITIONAL CHAIN (+300 -> +300 -> +300 steps) ===\n");
    float *p_ctrl = (float *)malloc(m.n_params * sizeof(float));
    float *p_seq  = (float *)malloc(m.n_params * sizeof(float));
    float *m1_c = (float *)calloc(m.n_params, sizeof(float)), *v2_c = (float *)calloc(m.n_params, sizeof(float));
    float *m1_s = (float *)calloc(m.n_params, sizeof(float)), *v2_s = (float *)calloc(m.n_params, sizeof(float));
    memcpy(p_ctrl, p_base_s42, m.n_params * sizeof(float));
    memcpy(p_seq,  p_base_s42, m.n_params * sizeof(float));

    const char *snames[3] = {"stage1_plug_Z4", "stage2_plug_lyap", "stage3_plug_copy"};
    int smasks[3] = { BUS_Z4, BUS_Z4 | BUS_LYAP, BUS_Z4 | BUS_LYAP | BUS_COPY };
    int prev_mask = 0;
    for (int stg = 0; stg < 3; stg++) {
        int new_bit = smasks[stg] & ~prev_mask;
        if (new_bit & BUS_Z4)   memcpy(p_seq + m.z4_wr, p_fresh + m.z4_wr, (BD*Z4_DIM*2 + 1) * sizeof(float));
        if (new_bit & BUS_LYAP) memcpy(p_seq + m.ly_wr, p_fresh + m.ly_wr, (BH*LY_R*BDH*2 + 2*BH) * sizeof(float));
        if (new_bit & BUS_COPY) memcpy(p_seq + m.cp_w,  p_fresh + m.cp_w,  (4 + 2*BD + 1) * sizeof(float));
        // Assert exact 0.00e+00 step-0 preservation at THIS plug-in boundary!
        double v_before = run_parallel_batch(&m, p_seq, g_tot, g_thr, va, va_offs, N_EVAL, prev_mask, 0, 0);
        double v_after  = run_parallel_batch(&m, p_seq, g_tot, g_thr, va, va_offs, N_EVAL, smasks[stg], 0, 0);
        printf("  [%s] Step-0 plug perturbation |diff| = %.2e\n", snames[stg], fabs(v_after - v_before));
        assert(fabs(v_after - v_before) < 1e-6);
        prev_mask = smasks[stg];

        // Train BOTH control and sequential hot-plug on identical stage batches
        Rng drng_c = {50000ULL + (uint64_t)stg * 1000ULL}, drng_s = drng_c;
        size_t boffs[BB];
        double t0 = now_s();
        for (int st = 1; st <= STAGE_STEPS; st++) {
            int gstep = stg * STAGE_STEPS + st;
            float lr = 1.2e-3f * (0.2f + 0.8f * 0.5f * (1.0f + cosf(3.14159265f * (float)(st - 1) / (float)STAGE_STEPS)));
            for (int b = 0; b < BB; b++) boffs[b] = (size_t)(rng_u64(&drng_c) % (tr_len - BT - 2));
            run_parallel_batch(&m, p_ctrl, g_tot, g_thr, tr, boffs, BB, 0, 0, 1);
            adamw_step(p_ctrl, g_tot, m1_c, v2_c, m.n_params, lr, gstep);
            for (int b = 0; b < BB; b++) boffs[b] = (size_t)(rng_u64(&drng_s) % (tr_len - BT - 2));
            run_parallel_batch(&m, p_seq, g_tot, g_thr, tr, boffs, BB, smasks[stg], 0, 1);
            adamw_step(p_seq, g_tot, m1_s, v2_s, m.n_params, lr, gstep);
        }
        double dt = now_s() - t0;
        double vc = run_parallel_batch(&m, p_ctrl, g_tot, g_thr, va, va_offs, N_EVAL, 0, 0, 0);
        double tc = run_parallel_batch(&m, p_ctrl, g_tot, g_thr, te, te_offs, N_EVAL, 0, 0, 0);
        double vs = run_parallel_batch(&m, p_seq,  g_tot, g_thr, va, va_offs, N_EVAL, smasks[stg], 0, 0);
        double ts = run_parallel_batch(&m, p_seq,  g_tot, g_thr, te, te_offs, N_EVAL, smasks[stg], 0, 0);
        double ts_bb = run_parallel_batch(&m, p_seq, g_tot, g_thr, te, te_offs, N_EVAL, 0, 0, 0);
        int tot_st = STEPS + (stg + 1) * STAGE_STEPS;
        printf("  %-18s (step %4d): ctrl_test=%.5f | seq_test=%.5f (%+.5f) | backbone_only=%.5f (drift=%+.5f)  %.1fs\n",
               snames[stg], tot_st, tc, ts, tc - ts, ts_bb, tc - ts_bb, dt);
        fflush(stdout);
        fprintf(csv, "exp2,42,%s_ctrl,0,%d,%.7f,%.7f,0.0,0.0,%.2f\n", snames[stg], tot_st, vc, tc, dt);
        fprintf(csv, "exp2,42,%s,%d,%d,%.7f,%.7f,%.7f,%.7f,%.2f\n", snames[stg], smasks[stg], tot_st, vs, ts, vc - vs, tc - ts, dt);
    }

    fclose(csv);
    free(p_ctrl); free(p_seq); free(m1_c); free(v2_c); free(m1_s); free(v2_s);
    free(p_base_s42); free(p_fresh); free(g_tot); free(m1); free(v2);
    for (int i = 0; i < 16; i++) free(g_thr[i]);
    free(tr); free(va); free(te);
    return 0;
}
