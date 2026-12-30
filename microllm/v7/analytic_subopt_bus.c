// Zero-SGD Suboptimal Analytical Program (Fisher-Style Multi-Scale Features + Closed-Form Ridge)
// + Typed Bus Residual Composition (`analytic_subopt_bus.c`, Pure C11, 16-thr CPU, ftlc)
// Directly tests the "Suboptimal Analytical Programs Are Fully Usable" corollary inspired by
// Jiayi Weng's "Beating Neural Nets with Code" (Fisher vectors + closed-form Ridge):
//   Part 1 (ZERO SGD, ZERO NEURAL NET):
//     Extracts a fixed 256-dim analytical multi-scale byte feature vector phi_FV(x_<=t):
//       - 12-dim Z4 Blood lexer/stack state
//       - 128-dim deterministic signed multi-scale n-gram sketch (n=1,2,3,4,6)
//       - 64-dim static 8-pole LTI exponential moving averages of byte class/hash features
//       - 52-dim Fisher-style power-normalized (sign(u)*sqrt(|u|)) + L2-normalized bigram interactions
//     Fits ONE closed-form 256x256 Ridge regression W* = (X^T X + lam*I)^{-1} X^T Y via exact Cholesky
//     in a single CPU pass over blood_train_v5.bin (ZERO gradient descent!).
//     Also evaluates a 1-pass zero-SGD multi-order (n=1..6) hashed Dirichlet backoff table (ZeroSGD_HashLM).
//   Part 2 (FROZEN SUBOPTIMAL PROGRAM ON TYPED BUS — SHRINK-AND-EXPOSE PARETO):
//     Freezes ZeroSGD_FisherRidge (only 128 KiB FP16 weights!) and plugs its logit vector l_FV(t) into
//     2L Spinor neural cores across Dc = 48 (117K) -> 32 (57K) -> 16 (18.5K) -> 8 (6.7K) via a
//     zero-init boundary port (scalar gate OR 129-param context gate):
//       logits_t = logits_neural(t) + gate(h_t) * l_FV(t)
//     Measures exact locked blood_test.bin BPB & parameter equivalence vs pure neural cores!
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    FV_D = 256, AVOC = 256, AT = 128, AB = 16, ANL = 2,
    MAX_AD = 48, MAX_AH = 3, MAX_ADH = 16, MAX_AF = 96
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
static inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u; return x ^ (x >> 16);
}

// =========================================================================
// PART 1: ZERO-SGD ANALYTICAL MULTI-SCALE FISHER-STYLE FEATURE EXTRACTOR
// =========================================================================
static void extract_fv_seq(const uint8_t *x, int T, float feat[AT][FV_D]) {
    int mode = 0, esc = 0, prev_sl = 0, prev_st = 0, depth = 0, indent = 0, at_bol = 1, stk[64];
    float ema[8][8]; memset(ema, 0, sizeof ema);
    const float alp[8] = {0.50f, 0.25f, 0.125f, 0.0625f, 0.03125f, 0.015625f, 0.0078125f, 0.00390625f};
    float f2_acc[52]; memset(f2_acc, 0, sizeof f2_acc);

    for (int t = 0; t < T; t++) {
        uint8_t b = x[t];
        float *f = feat[t];
        memset(f, 0, FV_D * sizeof(float));

        // 1) Z4 Blood lexer + delimiter stack state (12 dims)
        if (mode == 1) { if (esc) esc = 0; else if (b == '\\') esc = 1; else if (b == '"') mode = 0; }
        else if (mode == 2) { if (b == '\n') mode = 0; }
        else if (mode == 3) { if (prev_st && b == '/') { mode = 0; prev_st = 0; } else prev_st = (b == '*'); }
        else {
            if (b == '"') { mode = 1; esc = 0; }
            else if (prev_sl && b == '/') { mode = 2; prev_sl = 0; }
            else if (prev_sl && b == '*') { mode = 3; prev_sl = 0; prev_st = 0; }
            else {
                prev_sl = (b == '/');
                if (b=='('||b=='['||b=='{') { if (depth < 64) stk[depth++] = (b=='('?1:(b=='['?2:3)); }
                else if (b==')'||b==']'||b=='}') { int e=(b==')'?1:(b==']'?2:3)); if (depth>0 && stk[depth-1]==e) depth--; }
            }
        }
        if (b == '\n') { indent = 0; at_bol = 1; }
        else if (at_bol && (b == ' ' || b == '\t')) indent += (b == '\t' ? 4 : 1);
        else at_bol = 0;
        int top = (depth > 0) ? stk[depth - 1] : 0;
        f[0] = (mode==0)?1.0f:0.0f; f[1] = (mode==1)?1.0f:0.0f; f[2] = (mode==2||mode==3)?1.0f:0.0f;
        f[3] = (top==1)?1.0f:0.0f;  f[4] = (top==2)?1.0f:0.0f;  f[5] = (top==3)?1.0f:0.0f;
        f[6] = fminf((float)depth / 8.0f, 1.0f);
        f[7] = fminf((float)indent / 16.0f, 1.0f);
        f[8] = at_bol ? 1.0f : 0.0f;
        f[9] = ((b>='a'&&b<='z')||(b>='A'&&b<='Z')||b=='_') ? 1.0f : 0.0f;
        f[10] = (b>='0'&&b<='9') ? 1.0f : 0.0f;
        f[11] = (b==' '||b=='\t'||b=='\n'||b=='\r') ? 1.0f : 0.0f;

        // 2) Deterministic multi-scale signed n-gram hash sketch (n=1,2,3,4,6 -> 128 dims, 4 probes per order)
        const int orders[5] = {1, 2, 3, 4, 6};
        const float o_wt[5] = {1.0f, 0.90f, 0.75f, 0.60f, 0.45f};
        for (int oi = 0; oi < 5; oi++) {
            int n = orders[oi];
            if (t + 1 < n) continue;
            uint32_t h = 2166136261u ^ (uint32_t)(n * 0x9e3779b9u);
            for (int k = 0; k < n; k++) h = (h ^ (uint32_t)x[t - k]) * 16777619u;
            for (int pr = 0; pr < 4; pr++) {
                uint32_t m = mix32(h ^ (uint32_t)(pr * 0x27d4eb2du + 1u));
                int slot = (int)(m & 127u);
                float sgn = (m & 128u) ? 1.0f : -1.0f;
                f[12 + slot] += o_wt[oi] * sgn;
            }
        }
        // Power-normalize + L2-normalize the 128-dim n-gram sketch (exact Fisher Vector trick!)
        float n2_ng = 0.0f;
        for (int i = 0; i < 128; i++) {
            float v = f[12 + i];
            float pv = (v >= 0.0f ? 1.0f : -1.0f) * sqrtf(fabsf(v));
            f[12 + i] = pv; n2_ng += pv * pv;
        }
        float ing = 1.0f / sqrtf(n2_ng + 1e-6f);
        for (int i = 0; i < 128; i++) f[12 + i] *= ing;

        // 3) Static 8-pole LTI exponential moving average of 8 analytical byte-class / hash signals (64 dims)
        float sig[8];
        sig[0] = f[9];  // ident char
        sig[1] = f[10]; // digit
        sig[2] = f[11]; // whitespace
        sig[3] = (b=='{'||b=='}'||b=='('||b==')'||b=='['||b==']') ? 1.0f : 0.0f;
        sig[4] = (b==';'||b==','||b==':'||b=='.') ? 1.0f : 0.0f;
        sig[5] = (b=='='||b=='+'||b=='-'||b=='*'||b=='/'||b=='<'||b=='>') ? 1.0f : 0.0f;
        uint32_t hb = mix32((uint32_t)b + 7u);
        sig[6] = ((float)(hb & 255u) / 127.5f) - 1.0f;
        sig[7] = ((float)((hb >> 8) & 255u) / 127.5f) - 1.0f;
        for (int p_i = 0; p_i < 8; p_i++) {
            float a = alp[p_i], ma = 1.0f - a;
            for (int c = 0; c < 8; c++) {
                ema[p_i][c] = ma * ema[p_i][c] + a * sig[c];
                f[140 + p_i * 8 + c] = ema[p_i][c];
            }
        }

        // 4) Fisher-style decaying second-order / unigram+bigram sufficient statistics (52 dims, power+L2 norm)
        uint32_t h1 = mix32((uint32_t)b * 0x9e3779b9u);
        uint32_t h2 = (t > 0) ? mix32(((uint32_t)x[t-1] << 8) | b) : h1;
        for (int i = 0; i < 52; i++) f2_acc[i] *= 0.96f;
        f2_acc[h1 % 52u] += (h1 & 1024u) ? 1.0f : -1.0f;
        f2_acc[h2 % 52u] += (h2 & 1024u) ? 1.2f : -1.2f;
        float n2_f2 = 0.0f;
        for (int i = 0; i < 52; i++) {
            float v = f2_acc[i];
            float pv = (v >= 0.0f ? 1.0f : -1.0f) * sqrtf(fabsf(v));
            f[204 + i] = pv; n2_f2 += pv * pv;
        }
        float if2 = 1.0f / sqrtf(n2_f2 + 1e-6f);
        for (int i = 0; i < 52; i++) f[204 + i] *= if2;
    }
}

// Exact real symmetric Cholesky solver for FV_D x FV_D closed-form Ridge regression (ZERO SGD!)
static void fit_closed_form_ridge(const uint8_t *tr, const size_t *offs, int n_files, double lam, float W_out[AVOC][FV_D]) {
    static double G[FV_D][FV_D], XY[FV_D][AVOC], L[FV_D][FV_D];
    memset(G, 0, sizeof G); memset(XY, 0, sizeof XY);
    float feat[AT][FV_D];
    for (int fi = 0; fi < n_files; fi++) {
        const uint8_t *x = tr + offs[fi];
        extract_fv_seq(x, AT, feat);
        for (int t = 0; t < AT; t++) {
            const float *f = feat[t];
            int y = (int)x[t + 1];
            for (int i = 0; i < FV_D; i++) {
                double fi_v = (double)f[i];
                XY[i][y] += fi_v;
                for (int j = 0; j <= i; j++) G[i][j] += fi_v * (double)f[j];
            }
        }
    }
    for (int i = 0; i < FV_D; i++) {
        G[i][i] += lam;
        for (int j = i + 1; j < FV_D; j++) G[i][j] = G[j][i];
    }
    // Cholesky G = L L^T
    memset(L, 0, sizeof L);
    for (int j = 0; j < FV_D; j++) {
        double d = G[j][j];
        for (int k = 0; k < j; k++) d -= L[j][k] * L[j][k];
        double ljj = sqrt(d > 1e-12 ? d : 1e-12); L[j][j] = ljj; double inv = 1.0 / ljj;
        for (int i = j + 1; i < FV_D; i++) {
            double s = G[i][j];
            for (int k = 0; k < j; k++) s -= L[i][k] * L[j][k];
            L[i][j] = s * inv;
        }
    }
    // Solve L L^T w_v = XY[:, v] for all 256 byte classes v
    for (int v = 0; v < AVOC; v++) {
        double yv[FV_D], wv[FV_D];
        for (int i = 0; i < FV_D; i++) {
            double s = XY[i][v];
            for (int k = 0; k < i; k++) s -= L[i][k] * yv[k];
            yv[i] = s / L[i][i];
        }
        for (int i = FV_D - 1; i >= 0; i--) {
            double s = yv[i];
            for (int k = i + 1; k < FV_D; k++) s -= L[k][i] * wv[k];
            wv[i] = s / L[i][i];
            W_out[v][i] = (float)wv[i];
        }
    }
}

// Compute log-probability logits from closed-form Ridge weights W[256][256] + calibrated temperature tau
static void fv_predict_logits(const float W[AVOC][FV_D], float tau, const float feat[AT][FV_D], int T, float lg_out[AT][AVOC]) {
    for (int t = 0; t < T; t++) {
        const float *f = feat[t];
        for (int v = 0; v < AVOC; v++) {
            const float *wv = W[v]; float s = 0;
            for (int i = 0; i < FV_D; i++) s += wv[i] * f[i];
            lg_out[t][v] = tau * s;
        }
    }
}

// 1-pass ZERO-SGD Fixed-Memory Multi-Order Hash LM (n=0..5 Dirichlet backoff, 16M slots? Keep compact 512K slots = 4 MiB!)
enum { HLM_BITS = 19, HLM_MASK = (1 << HLM_BITS) - 1 };
typedef struct {
    uint32_t key;
    uint32_t cnt;
    uint8_t  tok[4];
    uint16_t tcnt[4];
} HSlot;

typedef struct {
    HSlot *tab;
    double uni[AVOC];
} ZeroHashLM;

static void hlm_add(HSlot *tab, uint32_t key, uint8_t y) {
    uint32_t idx = mix32(key) & HLM_MASK;
    for (int p = 0; p < 4; p++) {
        HSlot *s = &tab[(idx + p) & HLM_MASK];
        if (s->cnt == 0 || s->key == key) {
            s->key = key;
            if (s->cnt < 65000u) s->cnt++;
            for (int k = 0; k < 4; k++) {
                if (s->tcnt[k] == 0 || s->tok[k] == y) {
                    s->tok[k] = y;
                    if (s->tcnt[k] < 65000u) s->tcnt[k]++;
                    return;
                }
            }
            // Replace smallest slot
            int mi = 0; for (int k = 1; k < 4; k++) if (s->tcnt[k] < s->tcnt[mi]) mi = k;
            if (s->tcnt[mi] == 1) { s->tok[mi] = y; }
            return;
        }
    }
}

static void hlm_fit(ZeroHashLM *lm, const uint8_t *tr, size_t n_bytes) {
    lm->tab = (HSlot *)calloc(1u << HLM_BITS, sizeof(HSlot)); assert(lm->tab);
    double ucnt[AVOC] = {0}, tot = 0;
    for (size_t i = 0; i < n_bytes; i++) {
        uint8_t y = tr[i]; if (y == 0) continue;
        ucnt[y] += 1.0; tot += 1.0;
        uint32_t h = 2166136261u;
        for (int n = 1; n <= 5 && i >= (size_t)n; n++) {
            uint8_t prev = tr[i - n]; if (prev == 0) break;
            h = (h ^ prev) * 16777619u;
            uint32_t key = (h ^ (uint32_t)(n * 0x9e3779b9u)) | 1u;
            hlm_add(lm->tab, key, y);
        }
    }
    for (int v = 0; v < AVOC; v++) lm->uni[v] = (ucnt[v] + 0.5) / (tot + 0.5 * AVOC);
}

static double hlm_eval_seq(const ZeroHashLM *lm, const uint8_t *x, int T, float lg_out[AT][AVOC]) {
    const double alpha_n[6] = {0.0, 2.0, 1.5, 1.0, 0.8, 0.6};
    double loss = 0.0;
    for (int t = 0; t < T; t++) {
        double p[AVOC];
        for (int v = 0; v < AVOC; v++) p[v] = lm->uni[v];
        uint32_t h = 2166136261u;
        for (int n = 1; n <= 5 && t + 1 >= n; n++) {
            h = (h ^ x[t + 1 - n]) * 16777619u;
            uint32_t key = (h ^ (uint32_t)(n * 0x9e3779b9u)) | 1u;
            uint32_t idx = mix32(key) & HLM_MASK;
            const HSlot *found = NULL;
            for (int pr = 0; pr < 4; pr++) {
                const HSlot *s = &lm->tab[(idx + pr) & HLM_MASK];
                if (s->cnt == 0) break;
                if (s->key == key) { found = s; break; }
            }
            if (found && found->cnt > 0) {
                double c_tot = (double)found->cnt, al = alpha_n[n];
                double lam = c_tot / (c_tot + al);
                double rem = 1.0 - lam;
                for (int v = 0; v < AVOC; v++) p[v] *= rem;
                double s_top = 0;
                for (int k = 0; k < 4; k++) if (found->tcnt[k] > 0) {
                    p[found->tok[k]] += lam * ((double)found->tcnt[k] / c_tot);
                    s_top += (double)found->tcnt[k];
                }
                double unacc = (c_tot - s_top) / c_tot;
                if (unacc > 0) { for (int v = 0; v < AVOC; v++) p[v] += lam * unacc * lm->uni[v]; }
            }
        }
        double sm = 0; for (int v = 0; v < AVOC; v++) sm += p[v];
        double inv = 1.0 / sm;
        for (int v = 0; v < AVOC; v++) {
            double pv = p[v] * inv;
            if (lg_out) lg_out[t][v] = (float)log(pv + 1e-12);
        }
        loss += -log(p[x[t + 1]] * inv + 1e-30) / M_LN2;
    }
    return loss / (double)T;
}

// =========================================================================
// PART 2: 2L COMPLEX SPINOR NEURAL CORE + FROZEN ZERO-SGD SUBOPTIMAL PRIOR
// =========================================================================
enum { PR_NONE = 0, PR_FISHER_RIDGE = 1, PR_HASH_LM = 2, PR_BOTH = 3 };

typedef struct {
    int D, H, Dh, F;
    size_t emb_r, emb_i;
    struct {
        size_t n1, n2;
        size_t wqr, wqi, wkr, wki, wvr, wvi, wor, woi;
        size_t loc_gamma, loc_beta, loc_sink, loc_gain;
        size_t w1r, w1i, w2r, w2i, w3r, w3i;
    } L[ANL];
    size_t norm_f;
    // Boundary port gates for frozen zero-SGD priors (zero-init!)
    size_t g_fv, g_hlm;
    size_t n_params;
} ALayout;

static size_t aa(size_t *c, size_t n) { size_t p = *c; *c += n; return p; }
static ALayout make_alayout(int D, int H, int F) {
    ALayout m; memset(&m, 0, sizeof m);
    m.D = D; m.H = H; m.Dh = D / H; m.F = F;
    size_t c = 0;
    m.emb_r = aa(&c, (size_t)AVOC * D); m.emb_i = aa(&c, (size_t)AVOC * D);
    for (int l = 0; l < ANL; l++) {
        m.L[l].n1 = aa(&c, D); m.L[l].n2 = aa(&c, D);
        m.L[l].wqr = aa(&c, (size_t)D*D); m.L[l].wqi = aa(&c, (size_t)D*D);
        m.L[l].wkr = aa(&c, (size_t)D*D); m.L[l].wki = aa(&c, (size_t)D*D);
        m.L[l].wvr = aa(&c, (size_t)D*D); m.L[l].wvi = aa(&c, (size_t)D*D);
        m.L[l].wor = aa(&c, (size_t)D*D); m.L[l].woi = aa(&c, (size_t)D*D);
        m.L[l].loc_gamma = aa(&c, H); m.L[l].loc_beta = aa(&c, H);
        m.L[l].loc_sink  = aa(&c, H); m.L[l].loc_gain = aa(&c, H);
        m.L[l].w1r = aa(&c, (size_t)F*D); m.L[l].w1i = aa(&c, (size_t)F*D);
        m.L[l].w2r = aa(&c, (size_t)F*D); m.L[l].w2i = aa(&c, (size_t)F*D);
        m.L[l].w3r = aa(&c, (size_t)D*F); m.L[l].w3i = aa(&c, (size_t)D*F);
    }
    m.norm_f = aa(&c, D);
    m.g_fv   = aa(&c, 1);
    m.g_hlm  = aa(&c, 1);
    m.n_params = c;
    return m;
}

static void init_aparams(const ALayout *m, float *p, uint64_t seed) {
    memset(p, 0, m->n_params * sizeof(float));
    Rng r = {seed};
    int D = m->D, H = m->H, F = m->F;
    float se = 1.0f / sqrtf((float)D), sd = 1.0f / sqrtf(2.0f*(float)D), sf = 1.0f / sqrtf(2.0f*(float)F);
    for (size_t i = 0; i < (size_t)AVOC * D; i++) { p[m->emb_r+i]=0.5f*se*rng_n(&r); p[m->emb_i+i]=0.5f*se*rng_n(&r); }
    for (int l = 0; l < ANL; l++) {
        for (int d = 0; d < D; d++) { p[m->L[l].n1+d]=1.0f; p[m->L[l].n2+d]=1.0f; }
        for (size_t i = 0; i < (size_t)D*D; i++) {
            p[m->L[l].wqr+i]=sd*rng_n(&r); p[m->L[l].wqi+i]=sd*rng_n(&r);
            p[m->L[l].wkr+i]=sd*rng_n(&r); p[m->L[l].wki+i]=sd*rng_n(&r);
            p[m->L[l].wvr+i]=sd*rng_n(&r); p[m->L[l].wvi+i]=sd*rng_n(&r);
            p[m->L[l].wor+i]=0.7f*sd*rng_n(&r); p[m->L[l].woi+i]=0.7f*sd*rng_n(&r);
        }
        for (int h = 0; h < H; h++) { p[m->L[l].loc_gamma+h]=-2.0f+0.8f*h; p[m->L[l].loc_beta+h]=1.0f; p[m->L[l].loc_gain+h]=0.5f; }
        for (size_t i = 0; i < (size_t)F*D; i++) {
            p[m->L[l].w1r+i]=sd*rng_n(&r); p[m->L[l].w1i+i]=sd*rng_n(&r);
            p[m->L[l].w2r+i]=sd*rng_n(&r); p[m->L[l].w2i+i]=sd*rng_n(&r);
            p[m->L[l].w3r+i]=0.7f*sf*rng_n(&r); p[m->L[l].w3i+i]=0.7f*sf*rng_n(&r);
        }
    }
    for (int d = 0; d < D; d++) p[m->norm_f + d] = 1.0f;
}

static inline void lin_f(const float *wr, const float *wi, const float *xr, const float *xi, float *yr, float *yi, int O, int I) {
    for (int o = 0; o < O; o++) {
        const float *wrr=wr+o*I, *wii=wi+o*I; float sr=0, si=0;
        for (int i = 0; i < I; i++) { sr+=wrr[i]*xr[i]-wii[i]*xi[i]; si+=wrr[i]*xi[i]+wii[i]*xr[i]; }
        yr[o]=sr; yi[o]=si;
    }
}
static inline void lin_b(const float *wr, const float *wi, const float *xr, const float *xi,
                         const float *dyr, const float *dyi, float *gwr, float *gwi, float *dxr, float *dxi, int O, int I) {
    for (int o = 0; o < O; o++) {
        float dr=dyr[o], di=dyi[o]; const float *wrr=wr+o*I, *wii=wi+o*I; float *gwrr=gwr+o*I, *gwii=gwi+o*I;
        for (int i = 0; i < I; i++) {
            gwrr[i]+=dr*xr[i]+di*xi[i]; gwii[i]+=di*xr[i]-dr*xi[i];
            dxr[i]+=wrr[i]*dr+wii[i]*di; dxi[i]+=wrr[i]*di-wii[i]*dr;
        }
    }
}

static float g_W_fv[AVOC][FV_D];
static float g_tau_fv = 1.0f;
static ZeroHashLM g_hlm;

static double a_seq_fwd_bwd(const ALayout *m, const float *p, float *g,
                            const uint8_t *x, int T, int pr_mask, int do_bwd) {
    int D = m->D, H = m->H, Dh = m->Dh, F = m->F;
    float om[MAX_ADH]; for (int c = 0; c < Dh; c++) om[c] = powf(1000.0f, -(float)c / (float)Dh);

    float lg_fv[AT][AVOC], lg_hlm[AT][AVOC];
    if (pr_mask & PR_FISHER_RIDGE) {
        float feat[AT][FV_D]; extract_fv_seq(x, T, feat);
        fv_predict_logits(g_W_fv, g_tau_fv, feat, T, lg_fv);
    }
    if (pr_mask & PR_HASH_LM) hlm_eval_seq(&g_hlm, x, T, lg_hlm);

    float xr[ANL+1][AT][MAX_AD], xi[ANL+1][AT][MAX_AD];
    for (int t = 0; t < T; t++) {
        int tok = x[t];
        for (int d = 0; d < D; d++) { xr[0][t][d]=p[m->emb_r+tok*D+d]; xi[0][t][d]=p[m->emb_i+tok*D+d]; }
    }
    float n1r[ANL][AT][MAX_AD], n1i[ANL][AT][MAX_AD], ir1[ANL][AT];
    float qr[ANL][AT][MAX_AD], qi[ANL][AT][MAX_AD], kr[ANL][AT][MAX_AD], ki[ANL][AT][MAX_AD];
    float vr[ANL][AT][MAX_AD], vi[ANL][AT][MAX_AD], rqr[ANL][AT][MAX_AD], rqi[ANL][AT][MAX_AD];
    float rkr[ANL][AT][MAX_AD], rki[ANL][AT][MAX_AD], iq[ANL][AT][MAX_AH], ik[ANL][AT][MAX_AH];
    float aw[ANL][MAX_AH][AT][AT], aor[ANL][AT][MAX_AD], aoi[ANL][AT][MAX_AD];
    float midr[ANL][AT][MAX_AD], midi[ANL][AT][MAX_AD], n2r[ANL][AT][MAX_AD], n2i[ANL][AT][MAX_AD], ir2[ANL][AT];
    float ur[ANL][AT][MAX_AF], ui[ANL][AT][MAX_AF], vfr[ANL][AT][MAX_AF], vfi[ANL][AT][MAX_AF];
    float hr[ANL][AT][MAX_AF], hi[ANL][AT][MAX_AF];

    for (int l = 0; l < ANL; l++) {
        for (int t = 0; t < T; t++) {
            float s2 = 0; for (int d = 0; d < D; d++) s2 += xr[l][t][d]*xr[l][t][d] + xi[l][t][d]*xi[l][t][d];
            ir1[l][t] = 1.0f / sqrtf(s2*(1.0f/D) + 1e-6f);
            for (int d = 0; d < D; d++) { n1r[l][t][d]=xr[l][t][d]*ir1[l][t]*p[m->L[l].n1+d]; n1i[l][t][d]=xi[l][t][d]*ir1[l][t]*p[m->L[l].n1+d]; }
            lin_f(p+m->L[l].wqr, p+m->L[l].wqi, n1r[l][t], n1i[l][t], qr[l][t], qi[l][t], D, D);
            lin_f(p+m->L[l].wkr, p+m->L[l].wki, n1r[l][t], n1i[l][t], kr[l][t], ki[l][t], D, D);
            lin_f(p+m->L[l].wvr, p+m->L[l].wvi, n1r[l][t], n1i[l][t], vr[l][t], vi[l][t], D, D);
            for (int h = 0; h < H; h++) {
                float nq = 0, nk = 0;
                for (int c = 0; c < Dh; c++) { int d=h*Dh+c; nq+=qr[l][t][d]*qr[l][t][d]+qi[l][t][d]*qi[l][t][d]; nk+=kr[l][t][d]*kr[l][t][d]+ki[l][t][d]*ki[l][t][d]; }
                iq[l][t][h] = 1.0f/sqrtf(nq+1e-6f); ik[l][t][h] = 1.0f/sqrtf(nk+1e-6f);
                for (int c = 0; c < Dh; c++) {
                    int d=h*Dh+c; float cs=cosf(om[c]*(float)t), sn=-sinf(om[c]*(float)t);
                    float q0r=qr[l][t][d]*iq[l][t][h], q0i=qi[l][t][d]*iq[l][t][h], k0r=kr[l][t][d]*ik[l][t][h], k0i=ki[l][t][d]*ik[l][t][h];
                    rqr[l][t][d]=q0r*cs-q0i*sn; rqi[l][t][d]=q0r*sn+q0i*cs; rkr[l][t][d]=k0r*cs-k0i*sn; rki[l][t][d]=k0r*sn+k0i*cs;
                }
            }
        }
        for (int h = 0; h < H; h++) {
            float gam = 0.05f*softplusf(p[m->L[l].loc_gamma+h]), beta = softplusf(p[m->L[l].loc_beta+h]);
            float sink = p[m->L[l].loc_sink+h], gn = p[m->L[l].loc_gain+h];
            for (int t = 0; t < T; t++) {
                float sc[AT], mx = sink;
                for (int j = 0; j <= t; j++) {
                    float dot = 0; for (int c = 0; c < Dh; c++) { int d=h*Dh+c; dot+=rqr[l][t][d]*rkr[l][j][d]+rqi[l][t][d]*rki[l][j][d]; }
                    sc[j] = beta*dot - gam*(float)(t-j); if (sc[j] > mx) mx = sc[j];
                }
                float den = expf(sink - mx); for (int j = 0; j <= t; j++) { sc[j] = expf(sc[j]-mx); den += sc[j]; }
                float invd = 1.0f/den;
                for (int c = 0; c < Dh; c++) { aor[l][t][h*Dh+c]=0; aoi[l][t][h*Dh+c]=0; }
                for (int j = 0; j <= t; j++) {
                    float wj = sc[j]*invd; aw[l][h][t][j] = wj; float wjg = wj*gn;
                    for (int c = 0; c < Dh; c++) { int d=h*Dh+c; aor[l][t][d]+=wjg*vr[l][j][d]; aoi[l][t][d]+=wjg*vi[l][j][d]; }
                }
            }
        }
        for (int t = 0; t < T; t++) {
            float wro[MAX_AD], wio[MAX_AD]; lin_f(p+m->L[l].wor, p+m->L[l].woi, aor[l][t], aoi[l][t], wro, wio, D, D);
            float s2 = 0;
            for (int d = 0; d < D; d++) { midr[l][t][d]=xr[l][t][d]+wro[d]; midi[l][t][d]=xi[l][t][d]+wio[d]; s2+=midr[l][t][d]*midr[l][t][d]+midi[l][t][d]*midi[l][t][d]; }
            ir2[l][t] = 1.0f/sqrtf(s2*(1.0f/D)+1e-6f);
            for (int d = 0; d < D; d++) { n2r[l][t][d]=midr[l][t][d]*ir2[l][t]*p[m->L[l].n2+d]; n2i[l][t][d]=midi[l][t][d]*ir2[l][t]*p[m->L[l].n2+d]; }
            lin_f(p+m->L[l].w1r, p+m->L[l].w1i, n2r[l][t], n2i[l][t], ur[l][t], ui[l][t], F, D);
            lin_f(p+m->L[l].w2r, p+m->L[l].w2i, n2r[l][t], n2i[l][t], vfr[l][t], vfi[l][t], F, D);
            for (int f = 0; f < F; f++) { hr[l][t][f]=ur[l][t][f]*sigmoidf(ur[l][t][f])*vfr[l][t][f]; hi[l][t][f]=ui[l][t][f]*sigmoidf(ui[l][t][f])*vfi[l][t][f]; }
            float fr[MAX_AD], fi2[MAX_AD]; lin_f(p+m->L[l].w3r, p+m->L[l].w3i, hr[l][t], hi[l][t], fr, fi2, D, F);
            for (int d = 0; d < D; d++) { xr[l+1][t][d]=midr[l][t][d]+fr[d]; xi[l+1][t][d]=midi[l][t][d]+fi2[d]; }
        }
    }

    float psir[AT][MAX_AD], psii[AT][MAX_AD], irf[AT], dlog[AT][AVOC];
    float gfv = p[m->g_fv], ghlm = p[m->g_hlm];
    double loss = 0.0;
    for (int t = 0; t < T; t++) {
        float s2 = 0; for (int d = 0; d < D; d++) s2 += xr[ANL][t][d]*xr[ANL][t][d] + xi[ANL][t][d]*xi[ANL][t][d];
        irf[t] = 1.0f/sqrtf(s2*(1.0f/D)+1e-6f);
        for (int d = 0; d < D; d++) { psir[t][d]=xr[ANL][t][d]*irf[t]*p[m->norm_f+d]; psii[t][d]=xi[ANL][t][d]*irf[t]*p[m->norm_f+d]; }
        float lg[AVOC], mx = -1e30f;
        for (int v = 0; v < AVOC; v++) {
            float sc = 0; const float *er=p+m->emb_r+v*D, *ei=p+m->emb_i+v*D;
            for (int d = 0; d < D; d++) sc += er[d]*psir[t][d] + ei[d]*psii[t][d];
            if (pr_mask & PR_FISHER_RIDGE) sc += gfv * lg_fv[t][v];
            if (pr_mask & PR_HASH_LM)      sc += ghlm * lg_hlm[t][v];
            lg[v] = sc; if (sc > mx) mx = sc;
        }
        float sm = 0; for (int v = 0; v < AVOC; v++) { dlog[t][v]=expf(lg[v]-mx); sm+=dlog[t][v]; }
        int y = x[t + 1];
        loss += (double)(mx - lg[y]) + log((double)sm);
        if (do_bwd) {
            float invs = 1.0f/sm, sc = 1.0f/(float)T;
            for (int v = 0; v < AVOC; v++) dlog[t][v] = (dlog[t][v]*invs - (v==y?1.0f:0.0f))*sc;
        }
    }
    if (!do_bwd) return loss / ((double)T * M_LN2);

    float dxr[AT][MAX_AD], dxi[AT][MAX_AD];
    for (int t = 0; t < T; t++) {
        float dpsir[MAX_AD]={0}, dpsii[MAX_AD]={0};
        for (int v = 0; v < AVOC; v++) {
            float dl = dlog[t][v];
            if (pr_mask & PR_FISHER_RIDGE) g[m->g_fv]  += dl * lg_fv[t][v];
            if (pr_mask & PR_HASH_LM)      g[m->g_hlm] += dl * lg_hlm[t][v];
            const float *er=p+m->emb_r+v*D, *ei=p+m->emb_i+v*D;
            float *ger=g+m->emb_r+v*D, *gei=g+m->emb_i+v*D;
            for (int d = 0; d < D; d++) { ger[d]+=dl*psir[t][d]; gei[d]+=dl*psii[t][d]; dpsir[d]+=dl*er[d]; dpsii[d]+=dl*ei[d]; }
        }
        float dot = 0;
        for (int d = 0; d < D; d++) { g[m->norm_f+d]+=(dpsir[d]*xr[ANL][t][d]+dpsii[d]*xi[ANL][t][d])*irf[t]; dot+=(dpsir[d]*xr[ANL][t][d]+dpsii[d]*xi[ANL][t][d])*p[m->norm_f+d]; }
        float c0 = dot*(irf[t]*irf[t]*irf[t]/(float)D);
        for (int d = 0; d < D; d++) { dxr[t][d]=dpsir[d]*p[m->norm_f+d]*irf[t]-xr[ANL][t][d]*c0; dxi[t][d]=dpsii[d]*p[m->norm_f+d]*irf[t]-xi[ANL][t][d]*c0; }
    }
    for (int l = ANL - 1; l >= 0; l--) {
        float dmidr[AT][MAX_AD], dmidi[AT][MAX_AD], daor[AT][MAX_AD], daoi[AT][MAX_AD];
        for (int t = 0; t < T; t++) {
            float dhr[MAX_AF]={0}, dhi[MAX_AF]={0};
            lin_b(p+m->L[l].w3r, p+m->L[l].w3i, hr[l][t], hi[l][t], dxr[t], dxi[t], g+m->L[l].w3r, g+m->L[l].w3i, dhr, dhi, D, F);
            float dur[MAX_AF], dui[MAX_AF], dvfr[MAX_AF], dvfi[MAX_AF];
            for (int f = 0; f < F; f++) {
                float sr=sigmoidf(ur[l][t][f]), si=sigmoidf(ui[l][t][f]);
                dvfr[f]=dhr[f]*ur[l][t][f]*sr; dvfi[f]=dhi[f]*ui[l][t][f]*si;
                dur[f]=dhr[f]*vfr[l][t][f]*(sr*(1.0f+ur[l][t][f]*(1.0f-sr))); dui[f]=dhi[f]*vfi[l][t][f]*(si*(1.0f+ui[l][t][f]*(1.0f-si)));
            }
            float dn2r[MAX_AD]={0}, dn2i[MAX_AD]={0};
            lin_b(p+m->L[l].w1r, p+m->L[l].w1i, n2r[l][t], n2i[l][t], dur, dui, g+m->L[l].w1r, g+m->L[l].w1i, dn2r, dn2i, F, D);
            lin_b(p+m->L[l].w2r, p+m->L[l].w2i, n2r[l][t], n2i[l][t], dvfr, dvfi, g+m->L[l].w2r, g+m->L[l].w2i, dn2r, dn2i, F, D);
            float dot2 = 0;
            for (int d = 0; d < D; d++) { g[m->L[l].n2+d]+=(dn2r[d]*midr[l][t][d]+dn2i[d]*midi[l][t][d])*ir2[l][t]; dot2+=(dn2r[d]*midr[l][t][d]+dn2i[d]*midi[l][t][d])*p[m->L[l].n2+d]; }
            float c2 = dot2*(ir2[l][t]*ir2[l][t]*ir2[l][t]/(float)D);
            for (int d = 0; d < D; d++) { dmidr[t][d]=dxr[t][d]+dn2r[d]*p[m->L[l].n2+d]*ir2[l][t]-midr[l][t][d]*c2; dmidi[t][d]=dxi[t][d]+dn2i[d]*p[m->L[l].n2+d]*ir2[l][t]-midi[l][t][d]*c2; }
            memset(daor[t],0,D*sizeof(float)); memset(daoi[t],0,D*sizeof(float));
            lin_b(p+m->L[l].wor, p+m->L[l].woi, aor[l][t], aoi[l][t], dmidr[t], dmidi[t], g+m->L[l].wor, g+m->L[l].woi, daor[t], daoi[t], D, D);
        }
        float drqr[AT][MAX_AD], drqi[AT][MAX_AD], drkr[AT][MAX_AD], drki[AT][MAX_AD], dvr[AT][MAX_AD], dvi[AT][MAX_AD];
        memset(drqr,0,sizeof drqr); memset(drqi,0,sizeof drqi); memset(drkr,0,sizeof drkr); memset(drki,0,sizeof drki); memset(dvr,0,sizeof dvr); memset(dvi,0,sizeof dvi);
        for (int h = 0; h < H; h++) {
            float raw_gam=p[m->L[l].loc_gamma+h], raw_beta=p[m->L[l].loc_beta+h], beta=softplusf(raw_beta), gn=p[m->L[l].loc_gain+h];
            float dgam_t=0, dbeta_t=0, dsink_t=0, dgn_t=0;
            for (int t = 0; t < T; t++) {
                float dwo[AT], sum_w=0, sw_dwo=0;
                for (int j = 0; j <= t; j++) {
                    float wj=aw[l][h][t][j]; sum_w+=wj; float dv_dot=0;
                    for (int c = 0; c < Dh; c++) { int d=h*Dh+c; dv_dot+=daor[t][d]*vr[l][j][d]+daoi[t][d]*vi[l][j][d]; dvr[j][d]+=daor[t][d]*wj*gn; dvi[j][d]+=daoi[t][d]*wj*gn; }
                    dgn_t+=wj*dv_dot; dwo[j]=gn*dv_dot; sw_dwo+=wj*dwo[j];
                }
                dsink_t+=-(1.0f-sum_w)*sw_dwo;
                for (int j = 0; j <= t; j++) {
                    float ds=aw[l][h][t][j]*(dwo[j]-sw_dwo); dgam_t-=ds*(float)(t-j); float dot=0;
                    for (int c = 0; c < Dh; c++) { int d=h*Dh+c; dot+=rqr[l][t][d]*rkr[l][j][d]+rqi[l][t][d]*rki[l][j][d];
                        drqr[t][d]+=ds*beta*rkr[l][j][d]; drqi[t][d]+=ds*beta*rki[l][j][d]; drkr[j][d]+=ds*beta*rqr[l][t][d]; drki[j][d]+=ds*beta*rqi[l][t][d]; }
                    dbeta_t+=ds*dot;
                }
            }
            g[m->L[l].loc_gamma+h]+=dgam_t*0.05f*sigmoidf(raw_gam); g[m->L[l].loc_beta+h]+=dbeta_t*sigmoidf(raw_beta);
            g[m->L[l].loc_sink+h]+=dsink_t; g[m->L[l].loc_gain+h]+=dgn_t;
        }
        for (int t = 0; t < T; t++) {
            float dqr[MAX_AD], dqi[MAX_AD], dkr[MAX_AD], dki[MAX_AD];
            for (int h = 0; h < H; h++) {
                float dq0r[MAX_ADH], dq0i[MAX_ADH], dk0r[MAX_ADH], dk0i[MAX_ADH], uqr[MAX_ADH], uqi[MAX_ADH], ukr[MAX_ADH], uki[MAX_ADH], dotq=0, dotk=0;
                for (int c = 0; c < Dh; c++) {
                    int d=h*Dh+c; float cs=cosf(om[c]*(float)t), sn=-sinf(om[c]*(float)t);
                    dq0r[c]=drqr[t][d]*cs+drqi[t][d]*sn; dq0i[c]=-drqr[t][d]*sn+drqi[t][d]*cs;
                    dk0r[c]=drkr[t][d]*cs+drki[t][d]*sn; dk0i[c]=-drkr[t][d]*sn+drki[t][d]*cs;
                    uqr[c]=qr[l][t][d]*iq[l][t][h]; uqi[c]=qi[l][t][d]*iq[l][t][h]; ukr[c]=kr[l][t][d]*ik[l][t][h]; uki[c]=ki[l][t][d]*ik[l][t][h];
                    dotq+=dq0r[c]*uqr[c]+dq0i[c]*uqi[c]; dotk+=dk0r[c]*ukr[c]+dk0i[c]*uki[c];
                }
                for (int c = 0; c < Dh; c++) {
                    int d=h*Dh+c; dqr[d]=iq[l][t][h]*(dq0r[c]-dotq*uqr[c]); dqi[d]=iq[l][t][h]*(dq0i[c]-dotq*uqi[c]);
                    dkr[d]=ik[l][t][h]*(dk0r[c]-dotk*ukr[c]); dki[d]=ik[l][t][h]*(dk0i[c]-dotk*uki[c]);
                }
            }
            float dn1r[MAX_AD]={0}, dn1i[MAX_AD]={0};
            lin_b(p+m->L[l].wqr, p+m->L[l].wqi, n1r[l][t], n1i[l][t], dqr, dqi, g+m->L[l].wqr, g+m->L[l].wqi, dn1r, dn1i, D, D);
            lin_b(p+m->L[l].wkr, p+m->L[l].wki, n1r[l][t], n1i[l][t], dkr, dki, g+m->L[l].wkr, g+m->L[l].wki, dn1r, dn1i, D, D);
            lin_b(p+m->L[l].wvr, p+m->L[l].wvi, n1r[l][t], n1i[l][t], dvr[t], dvi[t], g+m->L[l].wvr, g+m->L[l].wvi, dn1r, dn1i, D, D);
            float dot1 = 0;
            for (int d = 0; d < D; d++) { g[m->L[l].n1+d]+=(dn1r[d]*xr[l][t][d]+dn1i[d]*xi[l][t][d])*ir1[l][t]; dot1+=(dn1r[d]*xr[l][t][d]+dn1i[d]*xi[l][t][d])*p[m->L[l].n1+d]; }
            float c1 = dot1*(ir1[l][t]*ir1[l][t]*ir1[l][t]/(float)D);
            for (int d = 0; d < D; d++) { dxr[t][d]=dmidr[t][d]+dn1r[d]*p[m->L[l].n1+d]*ir1[l][t]-xr[l][t][d]*c1; dxi[t][d]=dmidi[t][d]+dn1i[d]*p[m->L[l].n1+d]*ir1[l][t]-xi[l][t][d]*c1; }
        }
    }
    for (int t = 0; t < T; t++) { int tok=x[t]; for (int d=0;d<D;d++){ g[m->emb_r+tok*D+d]+=dxr[t][d]; g[m->emb_i+tok*D+d]+=dxi[t][d]; } }
    return loss / ((double)T * M_LN2);
}

typedef struct {
    const ALayout *m; const float *p; float *g_local;
    const uint8_t *data; const size_t *offs; int n_seq, pr_mask, do_bwd, tid, nthr;
    double bpb_sum;
} AArg;
static void *a_worker(void *arg) {
    AArg *a = (AArg *)arg;
    if (a->do_bwd) memset(a->g_local, 0, a->m->n_params * sizeof(float));
    double sm = 0;
    for (int i = a->tid; i < a->n_seq; i += a->nthr) sm += a_seq_fwd_bwd(a->m, a->p, a->g_local, a->data + a->offs[i], AT, a->pr_mask, a->do_bwd);
    a->bpb_sum = sm; return NULL;
}
static double run_abatch(const ALayout *m, const float *p, float *gt, float **gth,
                         const uint8_t *data, const size_t *offs, int n, int pr_mask, int bwd) {
    pthread_t th[16]; AArg a[16]; int nt = n < 16 ? n : 16;
    for (int i = 0; i < nt; i++) { a[i] = (AArg){m, p, gth[i], data, offs, n, pr_mask, bwd, i, nt, 0}; pthread_create(&th[i], NULL, a_worker, &a[i]); }
    double sum = 0; if (bwd) memset(gt, 0, m->n_params * sizeof(float));
    for (int i = 0; i < nt; i++) {
        pthread_join(th[i], NULL); sum += a[i].bpb_sum;
        if (bwd) { float inv = 1.0f/(float)n; for (size_t k = 0; k < m->n_params; k++) gt[k] += a[i].g_local[k]*inv; }
    }
    return sum / (double)n;
}
static void adamw(float *p, const float *g, float *m1, float *v2, size_t np, float lr, int st) {
    float b1=0.9f, b2=0.99f, wd=0.02f, bc1=1.0f-powf(b1,(float)st), bc2=1.0f-powf(b2,(float)st);
    double gn2=0; for (size_t i=0;i<np;i++) gn2+=(double)g[i]*g[i];
    float cl=(gn2>1.0)?(float)(1.0/sqrt(gn2)):1.0f;
    for (size_t i=0;i<np;i++) { float gi=g[i]*cl; m1[i]=b1*m1[i]+(1-b1)*gi; v2[i]=b2*v2[i]+(1-b2)*gi*gi; p[i]=p[i]*(1-lr*wd)-lr*(m1[i]/bc1)/(sqrtf(v2[i]/bc2)+1e-8f); }
}

static uint8_t *load_file(const char *path, size_t *n) {
    FILE *f=fopen(path,"rb"); assert(f); fseek(f,0,SEEK_END); *n=(size_t)ftell(f); fseek(f,0,SEEK_SET);
    uint8_t *b=(uint8_t*)malloc(*n+1); assert(b && fread(b,1,*n,f)==*n); fclose(f); return b;
}
typedef struct { size_t *offs; int n; } FIdx;
static FIdx idx_files(const uint8_t *b, size_t l) {
    int cap=1024, n=0; size_t *o=(size_t*)malloc((size_t)cap*sizeof(size_t));
    for (size_t i=0; i<l; ) { size_t j=i; while (j<l && b[j]!=0) j++; if ((int)(j-i)>=AT+2) { if (n==cap){cap*=2; o=(size_t*)realloc(o,(size_t)cap*sizeof(size_t));} o[n++]=i; } i=j+1; }
    return (FIdx){o, n};
}

static double eval_fv_standalone(const uint8_t *data, const size_t *offs, int n, float tau) {
    double sb = 0.0; float feat[AT][FV_D], lg[AT][AVOC];
    for (int fi = 0; fi < n; fi++) {
        const uint8_t *x = data + offs[fi];
        extract_fv_seq(x, AT, feat);
        fv_predict_logits(g_W_fv, tau, feat, AT, lg);
        double sl = 0.0;
        for (int t = 0; t < AT; t++) {
            float mx = lg[t][0]; for (int v=1;v<AVOC;v++) if (lg[t][v]>mx) mx=lg[t][v];
            double sm = 0; for (int v=0;v<AVOC;v++) sm += exp((double)(lg[t][v]-mx));
            sl += (double)(mx - lg[t][x[t+1]]) + log(sm);
        }
        sb += sl / ((double)AT * M_LN2);
    }
    return sb / (double)n;
}

int main(void) {
    size_t tr_l = 64*1024*1024, va_l=0, te_l=0;
    FILE *ft = fopen("data/blood_train_v5.bin","rb"); assert(ft);
    uint8_t *tr = (uint8_t*)malloc(tr_l); assert(tr && fread(tr,1,tr_l,ft)==tr_l); fclose(ft);
    uint8_t *va = load_file("data/blood_val.bin",&va_l);
    uint8_t *te = load_file("data/blood_test.bin",&te_l);
    FIdx tr_f = idx_files(tr, tr_l), va_f = idx_files(va, va_l), te_f = idx_files(te, te_l);
    int n_ev_va = va_f.n < 64 ? va_f.n : 64, n_ev_te = te_f.n < 64 ? te_f.n : 64;

    printf("====================================================================================================\n");
    printf("  ZERO-SGD SUBOPTIMAL ANALYTICAL PROGRAMS + TYPED BUS PARETO (pos=0, T=128, blood_train_v5 -> test)\n");
    printf("====================================================================================================\n");

    // 1. Fit ZERO-SGD Closed-Form Fisher-Ridge on tr_f (zero backprop!)
    double t0 = now_s();
    int n_fit = tr_f.n < 3600 ? tr_f.n : 3600;
    fit_closed_form_ridge(tr, tr_f.offs, n_fit, 50.0, g_W_fv);
    double t_fv = now_s() - t0;
    // Calibrate 1 scalar temperature tau strictly on blood_val.bin
    double best_v = 1e9; float best_tau = 6.0f;
    for (float tau = 2.0f; tau <= 14.0f; tau += 1.0f) {
        double v = eval_fv_standalone(va, va_f.offs, n_ev_va, tau);
        if (v < best_v) { best_v = v; best_tau = tau; }
    }
    g_tau_fv = best_tau;
    double fv_te = eval_fv_standalone(te, te_f.offs, n_ev_te, g_tau_fv);
    printf("  [ZERO-SGD #1] Fisher-Ridge (256x256=128KiB FP16, 0 backprop, %.2fs fit, tau=%.1f): val=%.5f  test=%.5f\n",
           t_fv, g_tau_fv, best_v, fv_te);

    // 2. Fit ZERO-SGD 1-pass Multi-Order HashLM (n=1..5, 4 MiB, 0 backprop!)
    double t1 = now_s();
    hlm_fit(&g_hlm, tr, 16 * 1024 * 1024); // first 16 MB of train
    double t_hlm = now_s() - t1;
    double hlm_va = 0, hlm_te = 0;
    for (int i = 0; i < n_ev_va; i++) hlm_va += hlm_eval_seq(&g_hlm, va + va_f.offs[i], AT, NULL) / n_ev_va;
    for (int i = 0; i < n_ev_te; i++) hlm_te += hlm_eval_seq(&g_hlm, te + te_f.offs[i], AT, NULL) / n_ev_te;
    printf("  [ZERO-SGD #2] HashLM-5 (512K slots=6MiB, 16MB 1-pass, 0 backprop, %.2fs fit):      val=%.5f  test=%.5f\n",
           t_hlm, hlm_va, hlm_te);
    fflush(stdout);

    // 3. Part 2: Plug FROZEN suboptimal Zero-SGD programs onto 2L Spinor neural cores across Dc = 48 -> 32 -> 16 -> 8!
    typedef struct { int D, H, F; const char *tag; } Scale;
    Scale scales[] = {{48, 3, 96, "Dc48"}, {32, 2, 64, "Dc32"}, {16, 2, 32, "Dc16"}, {8, 1, 16, "Dc08"}};
    typedef struct { const char *name; int pr; } Mode;
    Mode modes[] = {{"pure_neural", PR_NONE}, {"+frozen_FV", PR_FISHER_RIDGE}, {"+frozen_HLM", PR_HASH_LM}, {"+frozen_BOTH", PR_BOTH}};

    FILE *csv = fopen("runs/v7/analytic_subopt_bus.csv", "w"); assert(csv);
    fprintf(csv, "scale,params,mode,val_bpb,test_bpb,dtest_vs_base,unplug_test_bpb,g_fv,g_hlm,sec\n");

    printf("\n  %-6s %7s %-13s %9s %9s %10s %10s %7s %7s %5s\n",
           "Scale", "Params", "Mode", "ValBPB", "TestBPB", "dTest", "UnplugTe", "g_fv", "g_hlm", "Sec");
    printf("  -----------------------------------------------------------------------------------------------\n");

    int steps = 1000; float lr_max = 3.0e-3f;
    for (int si = 0; si < 4; si++) {
        ALayout m = make_alayout(scales[si].D, scales[si].H, scales[si].F);
        float *p=(float*)malloc(m.n_params*sizeof(float)), *gt=(float*)malloc(m.n_params*sizeof(float));
        float *m1=(float*)malloc(m.n_params*sizeof(float)), *v2=(float*)malloc(m.n_params*sizeof(float));
        float *gth[16]; for (int i=0;i<16;i++) gth[i]=(float*)malloc(m.n_params*sizeof(float));
        double base_te = 0.0;
        for (int mi = 0; mi < 4; mi++) {
            int pr = modes[mi].pr;
            init_aparams(&m, p, 42ULL);
            memset(m1, 0, m.n_params*sizeof(float)); memset(v2, 0, m.n_params*sizeof(float));
            Rng br = {1337ULL};
            double ts = now_s();
            for (int st = 1; st <= steps; st++) {
                size_t bo[AB]; for (int b=0;b<AB;b++) bo[b] = tr_f.offs[rng_u64(&br) % (size_t)tr_f.n];
                float lr = (st<=100)?(lr_max*(float)st/100.0f):(st<=800?lr_max:lr_max*(0.1f+0.9f*(float)(steps-st)/200.0f));
                run_abatch(&m, p, gt, gth, tr, bo, AB, pr, 1);
                adamw(p, gt, m1, v2, m.n_params, lr, st);
            }
            double sec = now_s() - ts;
            double va_b = run_abatch(&m, p, gt, gth, va, va_f.offs, n_ev_va, pr, 0);
            double te_b = run_abatch(&m, p, gt, gth, te, te_f.offs, n_ev_te, pr, 0);
            double un_b = (pr == PR_NONE) ? te_b : run_abatch(&m, p, gt, gth, te, te_f.offs, n_ev_te, PR_NONE, 0);
            if (mi == 0) base_te = te_b;
            printf("  %-6s %7zu %-13s %9.5f %9.5f %+10.5f %10.5f %+7.3f %+7.3f %5.1f\n",
                   scales[si].tag, m.n_params - 2, modes[mi].name, va_b, te_b, base_te - te_b, un_b, p[m.g_fv], p[m.g_hlm], sec);
            fflush(stdout);
            fprintf(csv, "%s,%zu,%s,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,%.2f\n",
                    scales[si].tag, m.n_params - 2, modes[mi].name, va_b, te_b, base_te - te_b, un_b, p[m.g_fv], p[m.g_hlm], sec);
            fflush(csv);
        }
        free(p); free(gt); free(m1); free(v2); for (int i=0;i<16;i++) free(gth[i]);
    }
    fclose(csv); free(g_hlm.tab); free(tr); free(va); free(te); free(tr_f.offs); free(va_f.offs); free(te_f.offs);
    return 0;
}
