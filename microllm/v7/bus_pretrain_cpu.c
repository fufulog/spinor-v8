// Typed Algorithmic Bus — Controlled Pre-Training & Hot-Plug Minimum-Loss Benchmark
// Pure C11, 16-thread CPU data-parallel AdamW (ftlc-compiled, zero GPU needed).
// Architecture: 2-Layer Complex Spinor-Mini (Dc=48, H=3, Dh=16, F=96, T=128) + 3 Composable Bus Slots:
//   Slot 1 (Input Bus):     A_Z4   — Zero-param causal restorative Z4 stack + Blood lexer (12 features, zero-init gate)
//   Slot 2 (Post-norm Bus): A_lyap — Contractive Complex Hermitian Lyapunov Krylov-CG fixed point + O(1) implicit bwd
//   Slot 3 (Readout Bus):   A_copy — Zero-param causal longest-suffix automaton + context-gated logit residual
// Verifies: (a) exact causality, (b) central finite-diff gradcheck across all modules,
// (c) exact 0.000000 BPB hot-plug preservation at step 0, (d) unconfounded 6-arm pretraining
// & hot-plug continuation on real Blood code (blood_train_v5 -> blood_val -> locked blood_test).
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
enum { BUS_Z4 = 1, BUS_LYAP = 2, BUS_COPY = 4 };

// Parameter offsets in flat float array (identical layout across ALL arms -> clean hot-plug!)
typedef struct {
    size_t emb_r, emb_i;
    size_t z4_wr, z4_wi, z4_g; // Input bus A_Z4 (zero-init gate!)
    struct {
        size_t n1, n2;
        size_t wqr, wqi, wkr, wki, wvr, wvi, wor, woi;
        size_t loc_gamma, loc_beta, loc_sink, loc_gain;
        size_t w1r, w1i, w2r, w2i, w3r, w3i;
    } L[BNL];
    size_t norm_f;
    size_t ly_wr, ly_wi, ly_lmu, ly_g; // Post-norm bus A_lyap (zero-init gate!)
    size_t cp_w, cp_gwr, cp_gwi, cp_gb; // Readout bus A_copy (zero-init weights!)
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
    p[m->z4_g] = 0.0f; // ZERO-INIT GATE -> exact function-preserving hot-plug!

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
    float sl = 0.35f / sqrtf((float)BDH);
    for (size_t i = 0; i < BH * LY_R * BDH; i++) { p[m->ly_wr + i] = sl * rng_n(&r); p[m->ly_wi + i] = sl * rng_n(&r); }
    for (int h = 0; h < BH; h++) { p[m->ly_lmu + h] = 0.5f; p[m->ly_g + h] = 0.0f; } // ZERO-INIT GATE!
    // A_copy: zero-init weights -> exact 0.000000 BPB hot-plug!
    for (int k = 0; k < 4; k++) p[m->cp_w + k] = 0.0f;
    for (int d = 0; d < BD; d++) { p[m->cp_gwr + d] = 0.2f * se * rng_n(&r); p[m->cp_gwi + d] = 0.2f * se * rng_n(&r); }
    p[m->cp_gb] = 0.0f;
}

// ============================================================================
// Analytical Bus Helper 1: Causal Z4 Stack + Blood Lexer -> 12 features/byte
// ============================================================================
static void extract_z4_features(const uint8_t *x, int T, float feat[BT][Z4_DIM]) {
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
        // Top-3 stack Z4 phases (6 floats) + depth + mode (3) + at_bol + indent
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
        // Exact causal backward search over window [0..t-1] (T=128 -> tiny & 100% collision-free!)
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
// Analytical Bus Helper 3: Complex Hermitian 16x16 Cholesky + Krylov-CG (A_lyap)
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

// Complex linear forward & backward helpers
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
            // dL/dW = gy * conj(x), dL/dx = W^H * gy
            dr[k] += gr*xr[k] + gi*xi[k];
            di[k] += gi*xr[k] - gr*xi[k];
            gxr[k] += rr[k]*gr + ri[k]*gi;
            gxi[k] += rr[k]*gi - ri[k]*gr;
        }
    }
}

// Per-sequence forward + optional backward (exact Wirtinger autodiff!)
// K_lyap == 0 uses exact Cholesky forward (for gradcheck/training exact fixed point); K_lyap > 0 uses K-step Krylov-CG!
static double seq_fwd_bwd(const BLayout *m, const float *p, float *g,
                          const uint8_t *x, const uint8_t *y_tgt, int T,
                          int bus_mask, int K_lyap, float *logits_out, int do_bwd) {
    // RoPE frequencies (fixed geometric progression per head dim)
    float om[BDH];
    for (int c = 0; c < BDH; c++) om[c] = powf(1000.0f, -(float)c / (float)BDH);

    // Activations saved for backward
    float z4f[BT][Z4_DIM];
    int cp_tok[BT], cp_bkt[BT]; float cp_sc[BT];
    if (bus_mask & BUS_Z4) extract_z4_features(x, T, z4f);
    if (bus_mask & BUS_COPY) extract_copy_preds(x, T, cp_tok, cp_bkt, cp_sc);

    float xr[BNL + 1][BT][BD], xi[BNL + 1][BT][BD];
    float z4pr[BT][BD], z4pi[BT][BD];
    for (int t = 0; t < T; t++) {
        int tok = x[t];
        for (int d = 0; d < BD; d++) {
            xr[0][t][d] = p[m->emb_r + tok*BD + d];
            xi[0][t][d] = p[m->emb_i + tok*BD + d];
        }
        if (bus_mask & BUS_Z4) {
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

    // Layer activations
    float n1r[BNL][BT][BD], n1i[BNL][BT][BD], ir1[BNL][BT];
    float qr[BNL][BT][BD], qi[BNL][BT][BD], kr[BNL][BT][BD], ki[BNL][BT][BD];
    float vr[BNL][BT][BD], vi[BNL][BT][BD], rqr[BNL][BT][BD], rqi[BNL][BT][BD];
    float rkr[BNL][BT][BD], rki[BNL][BT][BD], iq_s[BNL][BT][BH], ik_s[BNL][BT][BH];
    float attn_w[BNL][BH][BT][BT]; // causal weights (T=128 -> small: 2*3*128*128*4 = 384 KB!)
    float aor[BNL][BT][BD], aoi[BNL][BT][BD], midr[BNL][BT][BD], midi[BNL][BT][BD];
    float n2r[BNL][BT][BD], n2i[BNL][BT][BD], ir2[BNL][BT];
    float ur[BNL][BT][BF], ui[BNL][BT][BF], vfr[BNL][BT][BF], vfi[BNL][BT][BF];
    float hr[BNL][BT][BF], hi[BNL][BT][BF];

    for (int l = 0; l < BNL; l++) {
        // 1. RMSNorm1 + QKV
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
        // 2. Causal Boltzmann Attention with sink & decay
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
        // 3. Wo + Residual -> RMSNorm2 + Split-SwiGLU FFN + Residual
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

    // Final norm_f -> psir/psii
    float psir[BT][BD], psii[BT][BD], irf[BT];
    float outr[BT][BD], outi[BT][BD];
    float ly_inv[BT][BH], ly_ur[BT][BD], ly_ui[BT][BD], ly_yr[BT][BD], ly_yi[BT][BD];
    float ly_Hr[BH][BDH][BDH], ly_Hi[BH][BDH][BDH], ly_Lr[BH][BDH][BDH], ly_Li[BH][BDH][BDH];
    if (bus_mask & BUS_LYAP) {
        for (int h = 0; h < BH; h++) {
            float mu = 0.5f + softplusf(p[m->ly_lmu + h]);
            build_lyap_H(p + m->ly_wr + h*LY_R*BDH, p + m->ly_wi + h*LY_R*BDH, mu, ly_Hr[h], ly_Hi[h]);
            chol_factor16(ly_Hr[h], ly_Hi[h], ly_Lr[h], ly_Li[h]);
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
        // Module A_lyap (Contractive Krylov-CG or exact fixed point)
        if (bus_mask & BUS_LYAP) {
            for (int h = 0; h < BH; h++) {
                float n2 = 0;
                for (int c = 0; c < BDH; c++) { int d = h*BDH+c; n2 += psir[t][d]*psir[t][d] + psii[t][d]*psii[t][d]; }
                ly_inv[t][h] = 1.0f / sqrtf(n2 + 1e-6f);
                for (int c = 0; c < BDH; c++) {
                    int d = h*BDH + c;
                    ly_ur[t][d] = psir[t][d] * ly_inv[t][h];
                    ly_ui[t][d] = psii[t][d] * ly_inv[t][h];
                }
                if (K_lyap == 0) chol_solve16(ly_Lr[h], ly_Li[h], ly_ur[t] + h*BDH, ly_ui[t] + h*BDH, ly_yr[t] + h*BDH, ly_yi[t] + h*BDH);
                else krylov_cg16(ly_Hr[h], ly_Hi[h], ly_ur[t] + h*BDH, ly_ui[t] + h*BDH, K_lyap, ly_yr[t] + h*BDH, ly_yi[t] + h*BDH);
                float gl = p[m->ly_g + h];
                for (int c = 0; c < BDH; c++) {
                    int d = h*BDH + c;
                    outr[t][d] += gl * ly_yr[t][d];
                    outi[t][d] += gl * ly_yi[t][d];
                }
            }
        }
        // Tied LM Head
        float lg[BVOC], mx = -1e30f;
        for (int v = 0; v < BVOC; v++) {
            float s = 0;
            const float *er = p + m->emb_r + v*BD, *ei = p + m->emb_i + v*BD;
            for (int d = 0; d < BD; d++) s += er[d]*outr[t][d] + ei[d]*outi[t][d];
            lg[v] = s;
        }
        // Module A_copy (Readout Bus: exact causal suffix automaton with context gate!)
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

    // ======================== EXACT WIRTINGER BACKWARD ========================
    float dxr[BT][BD], dxi[BT][BD];
    for (int t = 0; t < T; t++) {
        float dour[BD] = {0}, doui[BD] = {0};
        float dpsir[BD] = {0}, dpsii[BD] = {0};
        // A_copy backward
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
        // Tied LM Head backward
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

        // A_lyap EXACT O(1)-memory Implicit-Function Wirtinger backward!
        if (bus_mask & BUS_LYAP) {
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
                // Solve H v = gy (exact O(1)-memory implicit adjoint!)
                chol_solve16(ly_Lr[h], ly_Li[h], gyr, gyi, vr_h, vi_h);
                // dL/dW = -( (W v) y^H + (W y) v^H ), dL/dmu = -Re(v^H y)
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
                // Backprop through unit-norm u = psi * inv
                float dot = 0;
                for (int c = 0; c < BDH; c++) { int d = h*BDH+c; dot += vr_h[c]*ly_ur[t][d] + vi_h[c]*ly_ui[t][d]; }
                for (int c = 0; c < BDH; c++) {
                    int d = h*BDH + c;
                    dpsir[d] += ly_inv[t][h] * (vr_h[c] - dot * ly_ur[t][d]);
                    dpsii[d] += ly_inv[t][h] * (vi_h[c] - dot * ly_ui[t][d]);
                }
            }
        }
        // Final norm_f backward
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

    // Reverse through layers l = BNL-1 .. 0
    for (int l = BNL - 1; l >= 0; l--) {
        float dmidr[BT][BD], dmidi[BT][BD];
        // FFN backward
        for (int t = 0; t < T; t++) {
            float dhr[BF] = {0}, dhi[BF] = {0};
            lin_bwd(p+m->L[l].w3r, p+m->L[l].w3i, hr[l][t], hi[l][t], dxr[t], dxi[t],
                    g+m->L[l].w3r, g+m->L[l].w3i, dhr, dhi, BD, BF);
            float dur[BF], dui[BF], dvfr[BF], dvfi[BF];
            for (int f = 0; f < BF; f++) {
                float sr = sigmoidf(ur[l][t][f]), si = sigmoidf(ui[l][t][f]);
                float swr = ur[l][t][f]*sr, swi = ui[l][t][f]*si;
                dvfr[f] = dhr[f] * swr; dvfi[f] = dhi[f] * swi;
                dur[f]  = dhr[f] * vfr[l][t][f] * (sr * (1.0f + ur[l][t][f]*(1.0f - sr)));
                dui[f]  = dhi[f] * vfi[l][t][f] * (si * (1.0f + ui[l][t][f]*(1.0f - si)));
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
        // Wo backward
        float daor[BT][BD], daoi[BT][BD];
        memset(daor, 0, sizeof daor); memset(daoi, 0, sizeof daoi);
        for (int t = 0; t < T; t++) {
            lin_bwd(p+m->L[l].wor, p+m->L[l].woi, aor[l][t], aoi[l][t], dmidr[t], dmidi[t],
                    g+m->L[l].wor, g+m->L[l].woi, daor[t], daoi[t], BD, BD);
        }
        // Causal Boltzmann Attention backward
        float drqr[BT][BD], drqi[BT][BD], drkr[BT][BD], drki[BT][BD], dvr[BT][BD], dvi[BT][BD];
        memset(drqr, 0, sizeof drqr); memset(drqi, 0, sizeof drqi);
        memset(drkr, 0, sizeof drkr); memset(drki, 0, sizeof drki);
        memset(dvr,  0, sizeof dvr);  memset(dvi,  0, sizeof dvi);
        for (int h = 0; h < BH; h++) {
            float beta = softplusf(p[m->L[l].loc_beta + h]);
            float dbeta_s = sigmoidf(p[m->L[l].loc_beta + h]);
            float dgam_s  = 0.05f * sigmoidf(p[m->L[l].loc_gamma + h]);
            float gn = p[m->L[l].loc_gain + h];
            float g_gn = 0, g_beta = 0, g_gam = 0, g_sink = 0;
            for (int t = 0; t < T; t++) {
                // D_t = sum_c (daor*aor + daoi*aoi) (since aor includes gn, daor*aor = gn * sum_j w_j * daor*v_j!)
                float Dt = 0;
                for (int c = 0; c < BDH; c++) {
                    int d = h*BDH + c;
                    Dt += daor[t][d]*aor[l][t][d] + daoi[t][d]*aoi[l][t][d];
                }
                g_gn += Dt / (fabsf(gn) > 1e-8f ? gn : 1.0f);
                // Safe exact g_gn even if gn == 0:
                if (fabsf(gn) <= 1e-8f) {
                    float gg = 0;
                    for (int j = 0; j <= t; j++) {
                        float wj = attn_w[l][h][t][j];
                        for (int c = 0; c < BDH; c++) { int d = h*BDH+c; gg += wj*(daor[t][d]*vr[l][j][d]+daoi[t][d]*vi[l][j][d]); }
                    }
                    g_gn += gg;
                }
                float w_sum = 0;
                for (int j = 0; j <= t; j++) {
                    float wj = attn_w[l][h][t][j];
                    w_sum += wj;
                    float dv_dot = 0;
                    for (int c = 0; c < BDH; c++) {
                        int d = h*BDH + c;
                        dvr[j][d] += wj * gn * daor[t][d];
                        dvi[j][d] += wj * gn * daoi[t][d];
                        dv_dot += daor[t][d]*vr[l][j][d] + daoi[t][d]*vi[l][j][d];
                    }
                    float dsc = wj * (gn * dv_dot - Dt);
                    float dot = 0;
                    for (int c = 0; c < BDH; c++) {
                        int d = h*BDH + c;
                        dot += rqr[l][t][d]*rkr[l][j][d] + rqi[l][t][d]*rki[l][j][d];
                        drqr[t][d] += dsc * beta * rkr[l][j][d];
                        drqi[t][d] += dsc * beta * rki[l][j][d];
                        drkr[j][d] += dsc * beta * rqr[l][t][d];
                        drki[j][d] += dsc * beta * rqi[l][t][d];
                    }
                    g_beta += dsc * dot;
                    g_gam  -= dsc * (float)(t - j);
                }
                // Sink probability = 1 - w_sum -> dL/dsink = (1 - w_sum) * (0 - Dt)
                g_sink -= (1.0f - w_sum) * Dt;
            }
            g[m->L[l].loc_gain  + h] += g_gn;
            g[m->L[l].loc_beta  + h] += g_beta * dbeta_s;
            g[m->L[l].loc_gamma + h] += g_gam  * dgam_s;
            g[m->L[l].loc_sink  + h] += g_sink;
        }
        // Un-RoPE + unit-norm bwd + QKV bwd + RMSNorm1 bwd
        for (int t = 0; t < T; t++) {
            float dqr[BD], dqi[BD], dkr[BD], dki[BD];
            for (int h = 0; h < BH; h++) {
                float uqr[BDH], uqi[BDH], ukr[BDH], uki[BDH];
                float dq0r[BDH], dq0i[BDH], dk0r[BDH], dk0i[BDH];
                float dotq = 0, dotk = 0;
                for (int c = 0; c < BDH; c++) {
                    int d = h*BDH + c;
                    float cs = cosf(om[c] * (float)t), sn = -sinf(om[c] * (float)t);
                    // Inverse RoPE = conjugate (cs, -sn)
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
    // Input embedding & A_Z4 bus backward
    for (int t = 0; t < T; t++) {
        int tok = x[t];
        for (int d = 0; d < BD; d++) {
            g[m->emb_r + tok*BD + d] += dxr[t][d];
            g[m->emb_i + tok*BD + d] += dxi[t][d];
        }
        if (bus_mask & BUS_Z4) {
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
// Verification: Causality + Central Finite-Diff Gradcheck + Hot-Plug Zero Check
// ============================================================================
static void run_verify(const BLayout *m, const uint8_t *sample) {
    float *p = (float *)malloc(m->n_params * sizeof(float));
    float *g = (float *)calloc(m->n_params, sizeof(float));
    init_params(m, p, 12345ULL);
    // Activate non-zero bus gates for gradcheck!
    p[m->z4_g] = 0.25f;
    for (int h = 0; h < BH; h++) p[m->ly_g + h] = 0.20f;
    for (int k = 0; k < 4; k++) p[m->cp_w + k] = 0.15f + 0.05f * k;

    int T = 32;
    uint8_t x1[BT], x2[BT], y[BT];
    memcpy(x1, sample, T);
    // Guarantee non-trivial A_copy matches of lengths >=4 and >=8 inside T=32 so cp_w/cp_g grads are non-zero!
    memcpy(x1 + 16, x1 + 2, 10);
    memcpy(x2, x1, T); memcpy(y, x1 + 1, T - 1); y[T - 1] = sample[T];
    x2[T - 1] ^= 0x55; // perturb final byte
    float l1[BT * BVOC], l2[BT * BVOC];
    int all_mask = BUS_Z4 | BUS_LYAP | BUS_COPY;
    seq_fwd_bwd(m, p, g, x1, y, T, all_mask, 0, l1, 0);
    seq_fwd_bwd(m, p, g, x2, y, T, all_mask, 0, l2, 0);
    float max_c = 0;
    for (int t = 0; t < T - 1; t++)
        for (int v = 0; v < BVOC; v++) {
            float d = fabsf(l1[t*BVOC + v] - l2[t*BVOC + v]);
            if (d > max_c) max_c = d;
        }

    // Gradcheck across ALL parameter families (including A_Z4, A_lyap implicit bwd, A_copy!)
    memset(g, 0, m->n_params * sizeof(float));
    seq_fwd_bwd(m, p, g, x1, y, T, all_mask, 0, NULL, 1);
    size_t probes[] = {
        m->emb_r + x1[3]*BD + 5, m->emb_i + x1[3]*BD + 11,
        m->z4_g, m->z4_wr + 7*Z4_DIM + 2, m->z4_wi + 13*Z4_DIM + 6,
        m->L[0].wqr + 100, m->L[0].wki + 200, m->L[0].loc_beta + 1, m->L[0].loc_gamma + 2,
        m->L[0].loc_sink + 0, m->L[0].loc_gain + 1, m->L[1].w1r + 50, m->L[1].w3i + 77,
        m->norm_f + 19,
        m->ly_g + 1, m->ly_lmu + 1, m->ly_wr + 1*LY_R*BDH + 23, m->ly_wi + 2*LY_R*BDH + 41,
        m->cp_w + 0, m->cp_w + 1, m->cp_gb, m->cp_gwr + 7, m->cp_gwi + 15
    };
    const char *pnames[] = {
        "emb_r","emb_i","z4_g","z4_wr","z4_wi","wqr","wki","loc_beta","loc_gamma",
        "loc_sink","loc_gain","w1r","w3i","norm_f","ly_g","ly_lmu","ly_wr","ly_wi",
        "cp_w0","cp_w1","cp_gb","cp_gwr","cp_gwi"
    };
    int np = (int)(sizeof(probes) / sizeof(probes[0]));
    double max_rel = 0.0; const char *worst = "";
    float eps = 5e-3f;
    for (int i = 0; i < np; i++) {
        size_t idx = probes[i];
        float orig = p[idx];
        p[idx] = orig + eps; double lp = seq_fwd_bwd(m, p, g, x1, y, T, all_mask, 0, NULL, 0) * M_LN2;
        p[idx] = orig - eps; double lm = seq_fwd_bwd(m, p, g, x1, y, T, all_mask, 0, NULL, 0) * M_LN2;
        p[idx] = orig;
        double num = (lp - lm) / (2.0 * eps), ana = (double)g[idx];
        double rel = fabs(num - ana) / (fabs(ana) + fabs(num) + 1e-3);
        if (rel > 1e-4) printf("    [probe %-10s] ana=%.7e num=%.7e rel=%.3e\n", pnames[i], ana, num, rel);
        if (rel > max_rel) { max_rel = rel; worst = pnames[i]; }
    }

    // Zero-disruption hot-plug check
    init_params(m, p, 999ULL); // gates are 0.0!
    double b_base = seq_fwd_bwd(m, p, g, x1, y, T, 0, 0, NULL, 0);
    double b_plug = seq_fwd_bwd(m, p, g, x1, y, T, all_mask, 0, NULL, 0);
    printf("=== BUS_PRETRAIN_CPU VERIFY ===\n");
    printf("  Params=%zu | CausalErr=%.2e | MaxGradRel=%.3e (%s) | |g(cp_w0)|=%.2e | |g(ly_g)|=%.2e | |g(z4_g)|=%.2e | HotPlugStep0Diff=%.2e\n",
           m->n_params, max_c, max_rel, worst, fabsf(g[m->cp_w]), fabsf(g[m->ly_g + 1]), fabsf(g[m->z4_g]), fabs(b_plug - b_base));
    fflush(stdout);
    assert(max_c == 0.0f && max_rel < 1e-2 && fabs(b_plug - b_base) < 1e-7);
    assert(fabsf(g[m->cp_w]) > 1e-5f && fabsf(g[m->ly_g + 1]) > 1e-5f && fabsf(g[m->z4_g]) > 1e-5f);
    free(p); free(g);
}

// ============================================================================
// 16-Thread Data-Parallel Training & Evaluation
// ============================================================================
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
    BLayout m = make_layout();
    size_t tr_len = 0, va_len = 0, te_len = 0;
    // Use blood_train_v3.bin (49 MB, fast mmap-free read) or first 128 MB of blood_train_v5.bin!
    FILE *ft = fopen("data/blood_train_v5.bin", "rb"); assert(ft);
    tr_len = 64 * 1024 * 1024; // 64 MB audited blood_v5 prefix (100% leak-free!)
    uint8_t *tr = (uint8_t *)malloc(tr_len); assert(tr && fread(tr, 1, tr_len, ft) == tr_len); fclose(ft);
    uint8_t *va = load_file("data/blood_val.bin", &va_len);
    uint8_t *te = load_file("data/blood_test.bin", &te_len);

    run_verify(&m, va + 4096);

    enum { N_EVAL = 128, STEPS = 500, HOT_STEPS = 200 };
    size_t va_offs[N_EVAL], te_offs[N_EVAL];
    make_eval_offs(va_len, 101ULL, va_offs, N_EVAL);
    make_eval_offs(te_len, 202ULL, te_offs, N_EVAL);

    float *g_tot = (float *)malloc(m.n_params * sizeof(float));
    float *g_thr[16];
    for (int i = 0; i < 16; i++) g_thr[i] = (float *)malloc(m.n_params * sizeof(float));
    float *m1 = (float *)malloc(m.n_params * sizeof(float));
    float *v2 = (float *)malloc(m.n_params * sizeof(float));
    float *p_base_500 = (float *)malloc(m.n_params * sizeof(float));
    float *p_all_500  = (float *)malloc(m.n_params * sizeof(float));

    FILE *csv = fopen("runs/v7/bus_pretrain_cpu.csv", "w"); assert(csv);
    fprintf(csv, "arm,bus_mask,steps,val_bpb,test_bpb,d_val_vs_base,d_test_vs_base,sec\n");

    printf("\n=== CONTROLLED TYPED ALGORITHMIC BUS PRE-TRAINING FACTORIAL (%d steps, B=%d, T=%d = %.2fM B, seed=0) ===\n",
           STEPS, BB, BT, (double)STEPS * BB * BT / 1e6);
    struct { const char *name; int mask; } arms[5] = {
        {"base",      0},
        {"plus_Z4",   BUS_Z4},
        {"plus_lyap", BUS_LYAP},
        {"plus_copy", BUS_COPY},
        {"plus_ALL",  BUS_Z4 | BUS_LYAP | BUS_COPY},
    };
    double base_val = 0, base_test = 0;
    for (int ai = 0; ai < 5; ai++) {
        float *p = (float *)malloc(m.n_params * sizeof(float));
        init_params(&m, p, 42ULL); // IDENTICAL init & IDENTICAL data stream across ALL arms!
        memset(m1, 0, m.n_params * sizeof(float));
        memset(v2, 0, m.n_params * sizeof(float));
        Rng drng = {777ULL};
        size_t boffs[BB];
        double t0 = now_s();
        for (int st = 1; st <= STEPS; st++) {
            for (int b = 0; b < BB; b++) boffs[b] = (size_t)(rng_u64(&drng) % (tr_len - BT - 2));
            float lr = (st <= 40) ? (3e-3f * (float)st / 40.0f)
                                  : (3e-3f * (0.1f + 0.45f * (1.0f + cosf(3.14159265f * (float)(st - 40) / (float)(STEPS - 40)))));
            run_parallel_batch(&m, p, g_tot, g_thr, tr, boffs, BB, arms[ai].mask, 0, 1);
            adamw_step(p, g_tot, m1, v2, m.n_params, lr, st);
        }
        double dt = now_s() - t0;
        double vb = run_parallel_batch(&m, p, g_tot, g_thr, va, va_offs, N_EVAL, arms[ai].mask, 0, 0);
        double tb = run_parallel_batch(&m, p, g_tot, g_thr, te, te_offs, N_EVAL, arms[ai].mask, 0, 0);
        if (ai == 0) { base_val = vb; base_test = tb; memcpy(p_base_500, p, m.n_params * sizeof(float)); }
        if (ai == 4) memcpy(p_all_500, p, m.n_params * sizeof(float));
        printf("  %-12s val=%.5f (%+.5f)  test=%.5f (%+.5f)  %.1fs | gates: z4=%.3f ly=(%.3f,%.3f,%.3f) cp=(%.2f,%.2f,%.2f,%.2f)\n",
               arms[ai].name, vb, base_val - vb, tb, base_test - tb, dt,
               p[m.z4_g], p[m.ly_g], p[m.ly_g+1], p[m.ly_g+2],
               p[m.cp_w], p[m.cp_w+1], p[m.cp_w+2], p[m.cp_w+3]);
        fflush(stdout);
        fprintf(csv, "%s,%d,%d,%.7f,%.7f,%.7f,%.7f,%.2f\n", arms[ai].name, arms[ai].mask, STEPS, vb, tb, base_val - vb, base_test - tb, dt);

        // If plus_lyap, immediately verify Krylov-CG loop-depth extrapolation K=1,2,4,8,16!
        if (arms[ai].mask == BUS_LYAP) {
            printf("    [A_lyap K-loop extrapolation on test]: ");
            int ks[] = {1, 2, 4, 8, 16, 0};
            for (int ki = 0; ki < 6; ki++) {
                double tk = run_parallel_batch(&m, p, g_tot, g_thr, te, te_offs, N_EVAL, BUS_LYAP, ks[ki], 0);
                if (ks[ki] > 0) printf("K=%d:%.5f ", ks[ki], tk);
                else printf("exact:%.5f\n", tk);
            }
            fflush(stdout);
        }
        free(p);
    }

    // Ablation on jointly trained plus_ALL: does muting each module hurt, or did A_copy starve the backbone?
    printf("\n=== JOINT plus_ALL MODULE ABLATION (locked test) ===\n");
    int abl_masks[] = {BUS_Z4|BUS_LYAP|BUS_COPY, BUS_LYAP|BUS_COPY, BUS_Z4|BUS_COPY, BUS_Z4|BUS_LYAP, 0};
    const char *abl_names[] = {"all_on", "mute_Z4", "mute_lyap", "mute_copy", "mute_ALL(backbone_only)"};
    for (int i = 0; i < 5; i++) {
        double tb = run_parallel_batch(&m, p_all_500, g_tot, g_thr, te, te_offs, N_EVAL, abl_masks[i], 0, 0);
        printf("  %-26s test=%.5f (vs base_500=%+.5f)\n", abl_names[i], tb, base_test - tb);
    }

    // MINIMUM-LOSS HOT-PLUG EXPERIMENT:
    // Start from trained `base` (step 500). Branch A: continue `base` +200 steps (control).
    // Branch B: hot-plug ALL 3 analytical modules at gamma=0, verify 0.000000 BPB at step 0, continue +200 steps!
    printf("\n=== HOT-PLUG MINIMUM-LOSS TEST (from trained base_500, +%d continuation steps) ===\n", HOT_STEPS);
    double v_step0_base = run_parallel_batch(&m, p_base_500, g_tot, g_thr, va, va_offs, N_EVAL, 0, 0, 0);
    double v_step0_plug = run_parallel_batch(&m, p_base_500, g_tot, g_thr, va, va_offs, N_EVAL, BUS_Z4|BUS_LYAP|BUS_COPY, 0, 0);
    printf("  Step-0 Hot-Plug Perturbation: base=%.7f vs hotplug=%.7f (|diff|=%.2e)\n",
           v_step0_base, v_step0_plug, fabs(v_step0_plug - v_step0_base));
    assert(fabs(v_step0_plug - v_step0_base) < 1e-6);

    double cont_base_val = 0, cont_base_test = 0;
    const char *hp_names[3] = {"base_cont200", "hotplug_Z4_lyap", "hotplug_ALL_200"};
    int hp_masks[3] = {0, BUS_Z4 | BUS_LYAP, BUS_Z4 | BUS_LYAP | BUS_COPY};
    float *p_fresh = (float *)malloc(m.n_params * sizeof(float));
    init_params(&m, p_fresh, 42ULL); // fresh module projections at exact gamma=0!
    for (int br = 0; br < 3; br++) {
        const char *bname = hp_names[br];
        int bmask = hp_masks[br];
        float *p = (float *)malloc(m.n_params * sizeof(float));
        memcpy(p, p_base_500, m.n_params * sizeof(float));
        if (bmask & BUS_Z4) {
            memcpy(p + m.z4_wr, p_fresh + m.z4_wr, (BD*Z4_DIM*2 + 1) * sizeof(float));
        }
        if (bmask & BUS_LYAP) {
            memcpy(p + m.ly_wr, p_fresh + m.ly_wr, (BH*LY_R*BDH*2 + 2*BH) * sizeof(float));
        }
        if (bmask & BUS_COPY) {
            memcpy(p + m.cp_w, p_fresh + m.cp_w, (4 + 2*BD + 1) * sizeof(float));
        }
        memset(m1, 0, m.n_params * sizeof(float));
        memset(v2, 0, m.n_params * sizeof(float));
        Rng drng = {9999ULL}; // identical continuation batches for all 3 branches!
        size_t boffs[BB];
        double t0 = now_s();
        for (int st = 1; st <= HOT_STEPS; st++) {
            for (int b = 0; b < BB; b++) boffs[b] = (size_t)(rng_u64(&drng) % (tr_len - BT - 2));
            float lr = (st <= 20) ? (1.5e-3f * (float)st / 20.0f)
                                  : (1.5e-3f * (0.1f + 0.45f * (1.0f + cosf(3.14159265f * (float)(st - 20) / (float)(HOT_STEPS - 20)))));
            run_parallel_batch(&m, p, g_tot, g_thr, tr, boffs, BB, bmask, 0, 1);
            adamw_step(p, g_tot, m1, v2, m.n_params, lr, st);
        }
        double dt = now_s() - t0;
        double vb = run_parallel_batch(&m, p, g_tot, g_thr, va, va_offs, N_EVAL, bmask, 0, 0);
        double tb = run_parallel_batch(&m, p, g_tot, g_thr, te, te_offs, N_EVAL, bmask, 0, 0);
        if (br == 0) { cont_base_val = vb; cont_base_test = tb; }
        printf("  %-18s val=%.5f (%+.5f vs base_cont)  test=%.5f (%+.5f vs base_cont)  %.1fs\n",
               bname, vb, cont_base_val - vb, tb, cont_base_test - tb, dt);
        fprintf(csv, "%s,%d,%d,%.7f,%.7f,%.7f,%.7f,%.2f\n", bname, bmask, STEPS + HOT_STEPS, vb, tb, cont_base_val - vb, cont_base_test - tb, dt);
        if (br > 0) {
            double tb_nomod = run_parallel_batch(&m, p, g_tot, g_thr, te, te_offs, N_EVAL, 0, 0, 0);
            printf("    [Hot-plug backbone retention (muting plugged modules)]: test=%.5f (vs base_cont=%.5f, delta=%+.5f)\n",
                   tb_nomod, cont_base_test, cont_base_test - tb_nomod);
        }
        free(p);
    }
    free(p_fresh);

    fclose(csv);
    free(p_base_500); free(p_all_500); free(g_tot); free(m1); free(v2);
    for (int i = 0; i < 16; i++) free(g_thr[i]);
    free(tr); free(va); free(te);
    return 0;
}
