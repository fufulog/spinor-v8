// Minimal-Data Grokking via 10%-Checkpoint State-Relative Frontier Curriculum (ZPD),
// Self-Supervised Closed-Diamond Spin(4) Holonomy Dreaming (Zero Extra Labels!),
// and Label-Free Lie-Algebra Geometric Early-Exit Observability!
// Build: ftlc -O3 -pthread -o microllm/runs/v11/frontier_curriculum microllm/v11/frontier_curriculum.c -lm
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    G_N        = 48,   // |S_4 x Z_2| = 48 full 3D octahedral poses
    N_GEN      = 8,    // 8 primitive 3D physical moves (4 generators + exact inverses) generating ALL 48 poses!
    TOK_RESET  = 8,    // Krohn-Rhodes reset boundary token
    V_TOK      = 9,    // 8 primitive moves + 1 reset token
    D_ROT      = 16,   // continuous retrieved motion descriptor dim
    H_SP       = 8,    // Spin(4) = S^3 x S^3 heads with Krohn-Rhodes reset gates
    STATE_D    = H_SP * 4,
    HID_E      = 48,
    MAX_LEN    = 36,   // max episode sequence length (OOD K=32 + resets)
    N_TYPES    = 4,    // 4 distinct task families
    N_DIFFS    = 6,    // 6 difficulty tiers per task family -> 24 clusters
    N_WINS     = 10,   // 10% checkpoints w = 1..10
    NEW_PER_W  = 128,  // STRICT MINIMAL DATA: ONLY 128 new unique labeled episodes per 10% window!
    MAX_POOL   = N_WINS * NEW_PER_W, // ONLY 1,280 unique labeled episodes TOTAL across ALL 4 task types!
    STEPS_W    = 500,  // 5,000 total AdamW steps (100% matched across all curricula!)
    BSZ        = 32
};

static uint8_t G_MUL[G_N][G_N], G_INV[G_N];
static uint8_t GEN_G[N_GEN];     // group element ID in 0..47 for each primitive move 0..7
static uint8_t GEN_INV_T[N_GEN]; // inverse primitive token index in 0..7

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void init_s4z2(void) {
    uint8_t perms[24][4];
    int np = 0;
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 4; b++) if (b != a)
            for (int c = 0; c < 4; c++) if (c != a && c != b) {
                int d = 6 - a - b - c;
                perms[np][0] = (uint8_t)a; perms[np][1] = (uint8_t)b;
                perms[np][2] = (uint8_t)c; perms[np][3] = (uint8_t)d;
                np++;
            }
    assert(np == 24);
    for (int i = 0; i < 24; i++) {
        for (int j = 0; j < 24; j++) {
            uint8_t comp[4];
            for (int k = 0; k < 4; k++) comp[k] = perms[i][perms[j][k]];
            int pid = -1;
            for (int m = 0; m < 24; m++) if (!memcmp(comp, perms[m], 4)) { pid = m; break; }
            assert(pid >= 0);
            for (int sa = 0; sa < 2; sa++)
                for (int sb = 0; sb < 2; sb++)
                    G_MUL[2 * i + sa][2 * j + sb] = (uint8_t)(2 * pid + (sa ^ sb));
        }
    }
    for (int a = 0; a < G_N; a++) {
        int inv = -1;
        for (int b = 0; b < G_N; b++) if (G_MUL[a][b] == 0) { inv = b; break; }
        assert(inv >= 0);
        G_INV[a] = (uint8_t)inv;
    }
    // Select 4 distinct non-commuting physical octahedral generators + their exact inverses = 8 tokens:
    //   g0: 4-cycle (1 2 3 0) parity 0 (90-deg X)
    //   g1: 4-cycle (2 0 3 1) parity 0 (90-deg Y)
    //   g2: 3-cycle (1 2 0 3) parity 1 (120-deg rotary-reflection)
    //   g3: 3-cycle (0 2 3 1) parity 1 (skew rotary-reflection)
    const uint8_t target_p[4][4] = {{1,2,3,0}, {2,0,3,1}, {1,2,0,3}, {0,2,3,1}};
    const int target_s[4] = {0, 0, 1, 1};
    for (int k = 0; k < 4; k++) {
        int pid = -1;
        for (int m = 0; m < 24; m++) if (!memcmp(target_p[k], perms[m], 4)) { pid = m; break; }
        assert(pid >= 0);
        uint8_t g = (uint8_t)(2 * pid + target_s[k]);
        GEN_G[2 * k]     = g;
        GEN_G[2 * k + 1] = G_INV[g];
        GEN_INV_T[2 * k]     = (uint8_t)(2 * k + 1);
        GEN_INV_T[2 * k + 1] = (uint8_t)(2 * k);
    }
    // Verify via BFS that these 8 generators span ALL 48 elements of S_4 x Z_2 with small diameter!
    int dist[G_N];
    for (int i = 0; i < G_N; i++) dist[i] = -1;
    dist[0] = 0;
    int maxd = 0, seen = 1;
    for (int d = 0; d < 10; d++) {
        for (int g = 0; g < G_N; g++) if (dist[g] == d) {
            for (int t = 0; t < N_GEN; t++) {
                int ng = G_MUL[GEN_G[t]][g];
                if (dist[ng] < 0) { dist[ng] = d + 1; maxd = d + 1; seen++; }
            }
        }
    }
    assert(seen == G_N && maxd <= 4);
}

typedef struct { uint64_t s; } Rng;
static inline uint64_t rng_u64(Rng *r) {
    uint64_t x = r->s += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline float rng_f(Rng *r) { return (float)((rng_u64(r) >> 40) * (1.0 / 16777216.0)); }
static inline float rng_g(Rng *r) {
    float u = rng_f(r) + 1e-7f, v = rng_f(r);
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}

static inline void qmul(const float a[4], const float b[4], float c[4]) {
    c[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    c[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    c[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    c[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}
static inline void qmul_bwd(const float a[4], const float b[4], const float dc[4],
                            float da[4], float db[4]) {
    da[0] +=  dc[0]*b[0] + dc[1]*b[1] + dc[2]*b[2] + dc[3]*b[3];
    da[1] += -dc[0]*b[1] + dc[1]*b[0] - dc[2]*b[3] + dc[3]*b[2];
    da[2] += -dc[0]*b[2] + dc[1]*b[3] + dc[2]*b[0] - dc[3]*b[1];
    da[3] += -dc[0]*b[3] - dc[1]*b[2] + dc[2]*b[1] + dc[3]*b[0];

    db[0] +=  dc[0]*a[0] + dc[1]*a[1] + dc[2]*a[2] + dc[3]*a[3];
    db[1] += -dc[0]*a[1] + dc[1]*a[0] + dc[2]*a[3] - dc[3]*a[2];
    db[2] += -dc[0]*a[2] - dc[1]*a[3] + dc[2]*a[0] + dc[3]*a[1];
    db[3] += -dc[0]*a[3] + dc[1]*a[2] - dc[2]*a[1] + dc[3]*a[0];
}
static inline void qnorm_fwd(const float x[4], float y[4], float *invn) {
    float n2 = x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3] + 1e-12f;
    float iv = 1.0f / sqrtf(n2);
    *invn = iv;
    for (int i = 0; i < 4; i++) y[i] = x[i] * iv;
}
static inline void qnorm_bwd(const float y[4], float invn, const float dy[4], float dx[4]) {
    float dot = y[0]*dy[0] + y[1]*dy[1] + y[2]*dy[2] + y[3]*dy[3];
    for (int i = 0; i < 4; i++) dx[i] += (dy[i] - dot * y[i]) * invn;
}
static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

typedef struct {
    float tok_emb[V_TOK][D_ROT]; // 0..7 = physical 3D moves, 8 = RESET boundary
} Codebook;

static void init_codebook(Codebook *cb, uint64_t seed) {
    Rng r = {seed};
    for (int g = 0; g < V_TOK; g++) {
        float n2 = 0.0f;
        for (int d = 0; d < D_ROT; d++) { cb->tok_emb[g][d] = rng_g(&r); n2 += cb->tok_emb[g][d] * cb->tok_emb[g][d]; }
        float iv = 1.0f / sqrtf(n2 + 1e-12f);
        for (int d = 0; d < D_ROT; d++) cb->tok_emb[g][d] *= iv;
    }
}

typedef struct {
    int len, type, diff, target_g;
    float d_seq[MAX_LEN][D_ROT];
} Episode;

// 4 distinct skill families x 6 difficulty tiers D = 0..5:
//   Type 0 (S4Z2_WALK):   Multi-hop non-Abelian 3D pose composition (K = 2, 3, 4, 6, 8, 10)
//   Type 1 (KR_RESET):    Hierarchical reset-boundary episodes (1..2 resets, post-reset K = 1..6)
//   Type 2 (CONJ_COMM):   Inverses, conjugations h g h^-1, commutators [a,b] & nested brackets (len 2..10)
//   Type 3 (ASSOC_NOISY): Noisy continuous associative-retrieval walks (sigma = 0.03..0.18, len 2..7)
static void gen_episode(const Codebook *cb, Rng *r, int type, int diff, Episode *ep) {
    ep->type = type; ep->diff = diff;
    int toks[MAX_LEN], L = 0, g = 0;
    float noise_sd = 0.0f;

    if (type == 0) {
        static const int Ks[N_DIFFS] = {2, 3, 4, 6, 8, 10};
        L = Ks[diff];
        for (int t = 0; t < L; t++) {
            int mv = (int)(rng_u64(r) % N_GEN);
            toks[t] = mv; g = G_MUL[GEN_G[mv]][g];
        }
    } else if (type == 1) {
        static const int pre_L[N_DIFFS]  = {1, 2, 2, 3, 2, 3};
        static const int post_L[N_DIFFS] = {1, 2, 3, 4, 5, 6};
        for (int t = 0; t < pre_L[diff]; t++) toks[L++] = (int)(rng_u64(r) % N_GEN);
        toks[L++] = TOK_RESET;
        if (diff >= 4) {
            for (int t = 0; t < 2; t++) toks[L++] = (int)(rng_u64(r) % N_GEN);
            toks[L++] = TOK_RESET;
        }
        for (int t = 0; t < post_L[diff]; t++) toks[L++] = (int)(rng_u64(r) % N_GEN);
        g = 0;
        for (int t = 0; t < L; t++) g = (toks[t] == TOK_RESET) ? 0 : G_MUL[GEN_G[toks[t]]][g];
    } else if (type == 2) {
        int a = (int)(rng_u64(r) % N_GEN), b = (int)(rng_u64(r) % N_GEN);
        int c = (int)(rng_u64(r) % N_GEN), d = (int)(rng_u64(r) % N_GEN);
        if (diff == 0) {
            int s[2] = {a, GEN_INV_T[a]};
            for (int i = 0; i < 2; i++) toks[L++] = s[i];
        } else if (diff == 1) {
            int s[3] = {b, a, GEN_INV_T[b]};
            for (int i = 0; i < 3; i++) toks[L++] = s[i];
        } else if (diff == 2) {
            int s[4] = {a, b, GEN_INV_T[a], GEN_INV_T[b]};
            for (int i = 0; i < 4; i++) toks[L++] = s[i];
        } else if (diff == 3) {
            int s[5] = {a, b, GEN_INV_T[a], GEN_INV_T[b], c};
            for (int i = 0; i < 5; i++) toks[L++] = s[i];
        } else if (diff == 4) {
            int s[8] = {a, b, GEN_INV_T[a], GEN_INV_T[b], c, d, GEN_INV_T[c], GEN_INV_T[d]};
            for (int i = 0; i < 8; i++) toks[L++] = s[i];
        } else {
            int s[10] = {c, a, b, GEN_INV_T[a], GEN_INV_T[b], GEN_INV_T[c], d, a, b, c};
            for (int i = 0; i < 10; i++) toks[L++] = s[i];
        }
        g = 0;
        for (int t = 0; t < L; t++) g = G_MUL[GEN_G[toks[t]]][g];
    } else {
        static const int Ks[N_DIFFS] = {2, 3, 4, 5, 6, 7};
        static const float Sds[N_DIFFS] = {0.03f, 0.06f, 0.09f, 0.12f, 0.15f, 0.18f};
        L = Ks[diff]; noise_sd = Sds[diff];
        for (int t = 0; t < L; t++) {
            int mv = (int)(rng_u64(r) % N_GEN);
            toks[t] = mv; g = G_MUL[GEN_G[mv]][g];
        }
    }

    ep->len = L; ep->target_g = g;
    for (int t = 0; t < L; t++) {
        float n2 = 0.0f;
        for (int d = 0; d < D_ROT; d++) {
            float v = cb->tok_emb[toks[t]][d] + (noise_sd > 0.0f ? noise_sd * rng_g(r) : 0.0f);
            ep->d_seq[t][d] = v; n2 += v * v;
        }
        if (noise_sd > 0.0f) {
            float iv = 1.0f / sqrtf(n2 + 1e-12f);
            for (int d = 0; d < D_ROT; d++) ep->d_seq[t][d] *= iv;
        }
    }
}

// Strictly Held-Out Generalized Topic / OOD Benchmark (zero overlap with training regimes!):
//   OOD 0: Pure long zero-shot walk K = 32
//   OOD 1: Multi-reset long walk (8 -> RESET -> 10 -> RESET -> 16 = len 36!)
//   OOD 2: Cross-type hybrid (noisy prefix 6 -> RESET -> commutator + 16 noisy hops = len 27!)
static void gen_ood_episode(const Codebook *cb, Rng *r, int ood_kind, Episode *ep) {
    ep->type = 10 + ood_kind; ep->diff = 99;
    int toks[MAX_LEN], L = 0, g = 0;
    float noise_sd = 0.0f;
    if (ood_kind == 0) {
        L = 32;
        for (int t = 0; t < L; t++) toks[t] = (int)(rng_u64(r) % N_GEN);
    } else if (ood_kind == 1) {
        for (int t = 0; t < 8; t++)  toks[L++] = (int)(rng_u64(r) % N_GEN);
        toks[L++] = TOK_RESET;
        for (int t = 0; t < 10; t++) toks[L++] = (int)(rng_u64(r) % N_GEN);
        toks[L++] = TOK_RESET;
        for (int t = 0; t < 16; t++) toks[L++] = (int)(rng_u64(r) % N_GEN);
    } else {
        noise_sd = 0.08f;
        for (int t = 0; t < 6; t++) toks[L++] = (int)(rng_u64(r) % N_GEN);
        toks[L++] = TOK_RESET;
        int a = (int)(rng_u64(r) % N_GEN), b = (int)(rng_u64(r) % N_GEN);
        int s[4] = {a, b, GEN_INV_T[a], GEN_INV_T[b]};
        for (int i = 0; i < 4; i++) toks[L++] = s[i];
        for (int t = 0; t < 16; t++) toks[L++] = (int)(rng_u64(r) % N_GEN);
    }
    for (int t = 0; t < L; t++) g = (toks[t] == TOK_RESET) ? 0 : G_MUL[GEN_G[toks[t]]][g];
    ep->len = L; ep->target_g = g;
    for (int t = 0; t < L; t++) {
        float n2 = 0.0f;
        for (int d = 0; d < D_ROT; d++) {
            float v = cb->tok_emb[toks[t]][d] + (noise_sd > 0.0f ? noise_sd * rng_g(r) : 0.0f);
            ep->d_seq[t][d] = v; n2 += v * v;
        }
        if (noise_sd > 0.0f) {
            float iv = 1.0f / sqrtf(n2 + 1e-12f);
            for (int d = 0; d < D_ROT; d++) ep->d_seq[t][d] *= iv;
        }
    }
}

typedef struct {
    int np;
    int o_we, o_be, o_dyn, o_rst, o_s0, o_wro, o_bro;
    float *p, *g, *m, *v;
} SpinKR;

static void model_init(SpinKR *m, uint64_t seed) {
    memset(m, 0, sizeof *m);
    int off = 0;
    m->o_we  = off; off += HID_E * D_ROT;
    m->o_be  = off; off += HID_E;
    m->o_dyn = off; off += H_SP * 8 * (HID_E + 1);
    m->o_rst = off; off += H_SP * (HID_E + 1);
    m->o_s0  = off; off += STATE_D;
    m->o_wro = off; off += G_N * STATE_D;
    m->o_bro = off; off += G_N;
    m->np = off;

    m->p = calloc((size_t)m->np, sizeof(float));
    m->g = calloc((size_t)m->np, sizeof(float));
    m->m = calloc((size_t)m->np, sizeof(float));
    m->v = calloc((size_t)m->np, sizeof(float));
    assert(m->p && m->g && m->m && m->v);

    Rng r = {seed};
    float sc_we = 1.0f / sqrtf((float)D_ROT);
    for (int i = 0; i < HID_E * D_ROT; i++) m->p[m->o_we + i] = rng_g(&r) * sc_we;
    for (int i = 0; i < HID_E; i++) m->p[m->o_be + i] = rng_g(&r) * 0.2f;
    float sc_d = 1.0f / sqrtf((float)HID_E);
    for (int i = 0; i < H_SP * 8 * (HID_E + 1); i++) m->p[m->o_dyn + i] = rng_g(&r) * sc_d;
    for (int h = 0; h < H_SP; h++) {
        float *wr = m->p + m->o_rst + h * (HID_E + 1);
        for (int i = 0; i < HID_E; i++) wr[i] = rng_g(&r) * (0.2f * sc_d);
        wr[HID_E] = -2.5f;
    }
    for (int i = 0; i < STATE_D; i++) m->p[m->o_s0 + i] = rng_g(&r);
    float sc_ro = 1.0f / sqrtf((float)STATE_D);
    for (int i = 0; i < G_N * STATE_D; i++) m->p[m->o_wro + i] = rng_g(&r) * sc_ro;
}

static void model_free(SpinKR *m) { free(m->p); free(m->g); free(m->m); free(m->v); }

static void encode_step(const SpinKR *m, const float d[D_ROT], float hid[HID_E],
                        float ql[H_SP][4], float qr[H_SP][4], float inv_l[H_SP], float inv_r[H_SP],
                        float rgate[H_SP]) {
    const float *We = m->p + m->o_we, *be = m->p + m->o_be;
    for (int i = 0; i < HID_E; i++) {
        float z = be[i];
        for (int j = 0; j < D_ROT; j++) z += We[i * D_ROT + j] * d[j];
        hid[i] = tanhf(z);
    }
    for (int h = 0; h < H_SP; h++) {
        float rl[4], rr[4];
        for (int c = 0; c < 4; c++) {
            const float *wl = m->p + m->o_dyn + (h * 8 + c) * (HID_E + 1);
            const float *wr = m->p + m->o_dyn + (h * 8 + 4 + c) * (HID_E + 1);
            float zl = wl[HID_E], zr = wr[HID_E];
            for (int i = 0; i < HID_E; i++) { zl += wl[i] * hid[i]; zr += wr[i] * hid[i]; }
            rl[c] = zl; rr[c] = zr;
        }
        qnorm_fwd(rl, ql[h], &inv_l[h]);
        qnorm_fwd(rr, qr[h], &inv_r[h]);
        const float *wrs = m->p + m->o_rst + h * (HID_E + 1);
        float zr = wrs[HID_E];
        for (int i = 0; i < HID_E; i++) zr += wrs[i] * hid[i];
        rgate[h] = sigmoidf(zr);
    }
}

static void encode_bwd_rot(SpinKR *m, const float d[D_ROT], const float hid[HID_E],
                           const float ql[H_SP][4], const float qr[H_SP][4],
                           const float il[H_SP], const float ir[H_SP],
                           const float dql[H_SP][4], const float dqr[H_SP][4]) {
    float dhid[HID_E] = {0};
    for (int h = 0; h < H_SP; h++) {
        float drl[4] = {0}, drr[4] = {0};
        qnorm_bwd(ql[h], il[h], dql[h], drl);
        qnorm_bwd(qr[h], ir[h], dqr[h], drr);
        for (int c = 0; c < 4; c++) {
            float *gwl = m->g + m->o_dyn + (h * 8 + c) * (HID_E + 1);
            float *gwr = m->g + m->o_dyn + (h * 8 + 4 + c) * (HID_E + 1);
            const float *wl = m->p + m->o_dyn + (h * 8 + c) * (HID_E + 1);
            const float *wr = m->p + m->o_dyn + (h * 8 + 4 + c) * (HID_E + 1);
            gwl[HID_E] += drl[c]; gwr[HID_E] += drr[c];
            for (int i = 0; i < HID_E; i++) {
                gwl[i] += drl[c] * hid[i];
                gwr[i] += drr[c] * hid[i];
                dhid[i] += drl[c] * wl[i] + drr[c] * wr[i];
            }
        }
    }
    float *gWe = m->g + m->o_we, *gbe = m->g + m->o_be;
    for (int i = 0; i < HID_E; i++) {
        float dz = dhid[i] * (1.0f - hid[i] * hid[i]);
        gbe[i] += dz;
        for (int j = 0; j < D_ROT; j++) gWe[i * D_ROT + j] += dz * d[j];
    }
}

static float model_step_ep(SpinKR *m, const Episode *ep, int do_bwd, int *out_pred) {
    int L = ep->len;
    float hid[MAX_LEN][HID_E];
    float ql[MAX_LEN][H_SP][4], qr[MAX_LEN][H_SP][4], il[MAX_LEN][H_SP], ir[MAX_LEN][H_SP];
    float rg[MAX_LEN][H_SP];
    float st[MAX_LEN + 1][STATE_D], rot_s[MAX_LEN][H_SP][4], tmp_q[MAX_LEN][H_SP][4];
    float inv_st[MAX_LEN][H_SP], inv_s0[H_SP];

    for (int h = 0; h < H_SP; h++)
        qnorm_fwd(m->p + m->o_s0 + h * 4, st[0] + h * 4, &inv_s0[h]);

    for (int t = 0; t < L; t++) {
        encode_step(m, ep->d_seq[t], hid[t], ql[t], qr[t], il[t], ir[t], rg[t]);
        for (int h = 0; h < H_SP; h++) {
            float rc[4] = {qr[t][h][0], -qr[t][h][1], -qr[t][h][2], -qr[t][h][3]};
            qmul(ql[t][h], st[t] + h * 4, tmp_q[t][h]);
            qmul(tmp_q[t][h], rc, rot_s[t][h]);
            float r = rg[t][h], omr = 1.0f - r;
            float tilde[4];
            for (int c = 0; c < 4; c++) tilde[c] = omr * rot_s[t][h][c] + r * st[0][h * 4 + c];
            qnorm_fwd(tilde, st[t + 1] + h * 4, &inv_st[t][h]);
        }
    }

    const float *Wro = m->p + m->o_wro, *bro = m->p + m->o_bro;
    float logits[G_N], mx = -1e30f;
    int best = 0;
    for (int g = 0; g < G_N; g++) {
        float z = bro[g];
        for (int i = 0; i < STATE_D; i++) z += Wro[g * STATE_D + i] * st[L][i];
        logits[g] = z;
        if (z > mx) { mx = z; best = g; }
    }
    if (out_pred) *out_pred = best;
    float sum = 0.0f, prob[G_N];
    for (int g = 0; g < G_N; g++) { prob[g] = expf(logits[g] - mx); sum += prob[g]; }
    float iv = 1.0f / sum;
    for (int g = 0; g < G_N; g++) prob[g] *= iv;
    float loss = -logf(fmaxf(prob[ep->target_g], 1e-12f));
    if (!do_bwd) return loss;

    float ds[STATE_D] = {0}, ds0_acc[STATE_D] = {0};
    float *gWro = m->g + m->o_wro, *gbro = m->g + m->o_bro;
    for (int g = 0; g < G_N; g++) {
        float dl = prob[g] - (g == ep->target_g ? 1.0f : 0.0f);
        gbro[g] += dl;
        for (int i = 0; i < STATE_D; i++) {
            gWro[g * STATE_D + i] += dl * st[L][i];
            ds[i] += dl * Wro[g * STATE_D + i];
        }
    }

    for (int t = L - 1; t >= 0; t--) {
        float ds_prev[STATE_D] = {0};
        float dhid[HID_E] = {0};
        for (int h = 0; h < H_SP; h++) {
            float dtilde[4] = {0};
            qnorm_bwd(st[t + 1] + h * 4, inv_st[t][h], ds + h * 4, dtilde);
            float r = rg[t][h], omr = 1.0f - r;
            float drot[4], dr = 0.0f;
            for (int c = 0; c < 4; c++) {
                drot[c] = omr * dtilde[c];
                ds0_acc[h * 4 + c] += r * dtilde[c];
                dr += dtilde[c] * (st[0][h * 4 + c] - rot_s[t][h][c]);
            }
            float dzr = dr * r * (1.0f - r);
            float *gwrs = m->g + m->o_rst + h * (HID_E + 1);
            const float *wrs = m->p + m->o_rst + h * (HID_E + 1);
            gwrs[HID_E] += dzr;
            for (int i = 0; i < HID_E; i++) { gwrs[i] += dzr * hid[t][i]; dhid[i] += dzr * wrs[i]; }

            float rc[4] = {qr[t][h][0], -qr[t][h][1], -qr[t][h][2], -qr[t][h][3]};
            float dtmp[4] = {0}, drc[4] = {0}, dql[4] = {0}, dqr[4] = {0};
            qmul_bwd(tmp_q[t][h], rc, drot, dtmp, drc);
            dqr[0] = drc[0]; dqr[1] = -drc[1]; dqr[2] = -drc[2]; dqr[3] = -drc[3];
            qmul_bwd(ql[t][h], st[t] + h * 4, dtmp, dql, ds_prev + h * 4);
            float drl[4] = {0}, drr[4] = {0};
            qnorm_bwd(ql[t][h], il[t][h], dql, drl);
            qnorm_bwd(qr[t][h], ir[t][h], dqr, drr);
            for (int c = 0; c < 4; c++) {
                float *gwl = m->g + m->o_dyn + (h * 8 + c) * (HID_E + 1);
                float *gwr = m->g + m->o_dyn + (h * 8 + 4 + c) * (HID_E + 1);
                const float *wl = m->p + m->o_dyn + (h * 8 + c) * (HID_E + 1);
                const float *wr = m->p + m->o_dyn + (h * 8 + 4 + c) * (HID_E + 1);
                gwl[HID_E] += drl[c]; gwr[HID_E] += drr[c];
                for (int i = 0; i < HID_E; i++) {
                    gwl[i] += drl[c] * hid[t][i];
                    gwr[i] += drr[c] * hid[t][i];
                    dhid[i] += drl[c] * wl[i] + drr[c] * wr[i];
                }
            }
        }
        float *gWe = m->g + m->o_we, *gbe = m->g + m->o_be;
        for (int i = 0; i < HID_E; i++) {
            float dz = dhid[i] * (1.0f - hid[t][i] * hid[t][i]);
            gbe[i] += dz;
            for (int j = 0; j < D_ROT; j++) gWe[i * D_ROT + j] += dz * ep->d_seq[t][j];
        }
        memcpy(ds, ds_prev, sizeof ds);
    }
    for (int i = 0; i < STATE_D; i++) ds[i] += ds0_acc[i];
    for (int h = 0; h < H_SP; h++)
        qnorm_bwd(st[0] + h * 4, inv_s0[h], ds + h * 4, m->g + m->o_s0 + h * 4);
    return loss;
}

// ============================================================================
// SELF-SUPERVISED CLOSED-DIAMOND SPIN(4) HOLONOMY DREAMING (ZERO EXTRA LABELS!)
// Given two short dreamed generator paths w1 (len L1) and w2 (len L2) that the
// model's OWN inner eye confidently predicts land on the SAME pose g_hat,
// enforce ZERO SO(4) GAUGE HOLONOMY CURVATURE across ALL of S^3 (kills hidden
// SO(3) stabilizer errors that poison multi-hop OOD extrapolation!):
//   L_hol(w1, w2) = (1/H) sum_h (1 - <Q_L(w1), Q_L(w2)> * <Q_R(w1), Q_R(w2)>)
// ============================================================================
enum { MAX_D = 4 };
static float dream_diamond_step(SpinKR *m, const Codebook *cb,
                                const int *w1, int L1, const int *w2, int L2,
                                float weight, int do_bwd) {
    assert(L1 >= 1 && L1 <= MAX_D && L2 >= 1 && L2 <= MAX_D);
    float h1[MAX_D][HID_E], ql1[MAX_D][H_SP][4], qr1[MAX_D][H_SP][4], il1[MAX_D][H_SP], ir1[MAX_D][H_SP], rg1[MAX_D][H_SP];
    float h2[MAX_D][HID_E], ql2[MAX_D][H_SP][4], qr2[MAX_D][H_SP][4], il2[MAX_D][H_SP], ir2[MAX_D][H_SP], rg2[MAX_D][H_SP];
    for (int t = 0; t < L1; t++) encode_step(m, cb->tok_emb[w1[t]], h1[t], ql1[t], qr1[t], il1[t], ir1[t], rg1[t]);
    for (int t = 0; t < L2; t++) encode_step(m, cb->tok_emb[w2[t]], h2[t], ql2[t], qr2[t], il2[t], ir2[t], rg2[t]);

    // Composite path operators PL[t+1] = ql[t] * PL[t] (exact left action!)
    float PL1[MAX_D + 1][H_SP][4], PR1[MAX_D + 1][H_SP][4];
    float PL2[MAX_D + 1][H_SP][4], PR2[MAX_D + 1][H_SP][4];
    for (int h = 0; h < H_SP; h++) {
        PL1[0][h][0] = 1; PL1[0][h][1] = PL1[0][h][2] = PL1[0][h][3] = 0;
        PR1[0][h][0] = 1; PR1[0][h][1] = PR1[0][h][2] = PR1[0][h][3] = 0;
        PL2[0][h][0] = 1; PL2[0][h][1] = PL2[0][h][2] = PL2[0][h][3] = 0;
        PR2[0][h][0] = 1; PR2[0][h][1] = PR2[0][h][2] = PR2[0][h][3] = 0;
        for (int t = 0; t < L1; t++) {
            qmul(ql1[t][h], PL1[t][h], PL1[t + 1][h]);
            qmul(qr1[t][h], PR1[t][h], PR1[t + 1][h]);
        }
        for (int t = 0; t < L2; t++) {
            qmul(ql2[t][h], PL2[t][h], PL2[t + 1][h]);
            qmul(qr2[t][h], PR2[t][h], PR2[t + 1][h]);
        }
    }

    float loss = 0.0f, sc = weight / (float)H_SP;
    float dPL1[H_SP][4] = {{0}}, dPR1[H_SP][4] = {{0}};
    float dPL2[H_SP][4] = {{0}}, dPR2[H_SP][4] = {{0}};
    for (int h = 0; h < H_SP; h++) {
        float dL = 0.0f, dR = 0.0f;
        for (int c = 0; c < 4; c++) {
            dL += PL1[L1][h][c] * PL2[L2][h][c];
            dR += PR1[L1][h][c] * PR2[L2][h][c];
        }
        loss += sc * (1.0f - dL * dR);
        if (do_bwd) {
            for (int c = 0; c < 4; c++) {
                dPL1[h][c] = -sc * dR * PL2[L2][h][c];
                dPL2[h][c] = -sc * dR * PL1[L1][h][c];
                dPR1[h][c] = -sc * dL * PR2[L2][h][c];
                dPR2[h][c] = -sc * dL * PR1[L1][h][c];
            }
        }
    }
    if (!do_bwd) return loss;

    // Backprop through path 1
    for (int t = L1 - 1; t >= 0; t--) {
        float dql[H_SP][4] = {{0}}, dqr[H_SP][4] = {{0}};
        float nPL[H_SP][4] = {{0}}, nPR[H_SP][4] = {{0}};
        for (int h = 0; h < H_SP; h++) {
            qmul_bwd(ql1[t][h], PL1[t][h], dPL1[h], dql[h], nPL[h]);
            qmul_bwd(qr1[t][h], PR1[t][h], dPR1[h], dqr[h], nPR[h]);
        }
        encode_bwd_rot(m, cb->tok_emb[w1[t]], h1[t], ql1[t], qr1[t], il1[t], ir1[t], dql, dqr);
        memcpy(dPL1, nPL, sizeof dPL1);
        memcpy(dPR1, nPR, sizeof dPR1);
    }
    // Backprop through path 2
    for (int t = L2 - 1; t >= 0; t--) {
        float dql[H_SP][4] = {{0}}, dqr[H_SP][4] = {{0}};
        float nPL[H_SP][4] = {{0}}, nPR[H_SP][4] = {{0}};
        for (int h = 0; h < H_SP; h++) {
            qmul_bwd(ql2[t][h], PL2[t][h], dPL2[h], dql[h], nPL[h]);
            qmul_bwd(qr2[t][h], PR2[t][h], dPR2[h], dqr[h], nPR[h]);
        }
        encode_bwd_rot(m, cb->tok_emb[w2[t]], h2[t], ql2[t], qr2[t], il2[t], ir2[t], dql, dqr);
        memcpy(dPL2, nPL, sizeof dPL2);
        memcpy(dPR2, nPR, sizeof dPR2);
    }
    return loss;
}

// Helper: predict pose & confidence of a short generator walk (for label-free diamond discovery!)
static int eval_short_walk(const SpinKR *m, const float ql[N_GEN][H_SP][4],
                           const float qr[N_GEN][H_SP][4], const float rg[N_GEN][H_SP],
                           const float s0n[H_SP][4], const int *w, int L, float *out_conf) {
    float s[STATE_D];
    for (int h = 0; h < H_SP; h++) memcpy(s + h * 4, s0n[h], 16);
    for (int t = 0; t < L; t++) {
        int tok = w[t];
        for (int h = 0; h < H_SP; h++) {
            float rc[4] = {qr[tok][h][0], -qr[tok][h][1], -qr[tok][h][2], -qr[tok][h][3]};
            float tmp[4], rs[4], til[4], iv;
            qmul(ql[tok][h], s + h * 4, tmp); qmul(tmp, rc, rs);
            float r = rg[tok][h], omr = 1.0f - r;
            for (int c = 0; c < 4; c++) til[c] = omr * rs[c] + r * s0n[h][c];
            qnorm_fwd(til, s + h * 4, &iv);
        }
    }
    const float *Wro = m->p + m->o_wro, *bro = m->p + m->o_bro;
    float logits[G_N], mx = -1e30f;
    int best = 0;
    for (int g = 0; g < G_N; g++) {
        float z = bro[g];
        for (int i = 0; i < STATE_D; i++) z += Wro[g * STATE_D + i] * s[i];
        logits[g] = z;
        if (z > mx) { mx = z; best = g; }
    }
    float sum = 0.0f;
    for (int g = 0; g < G_N; g++) sum += expf(logits[g] - mx);
    *out_conf = 1.0f / sum;
    return best;
}

static void adamw_step(SpinKR *m, int step, float lr, float wd, float inv_bsz) {
    float b1 = 0.9f, b2 = 0.99f, eps = 1e-8f;
    float c1 = 1.0f / (1.0f - powf(b1, (float)step));
    float c2 = 1.0f / (1.0f - powf(b2, (float)step));
    for (int i = 0; i < m->np; i++) {
        float g = m->g[i] * inv_bsz;
        m->g[i] = 0.0f;
        m->m[i] = b1 * m->m[i] + (1.0f - b1) * g;
        m->v[i] = b2 * m->v[i] + (1.0f - b2) * g * g;
        float mh = m->m[i] * c1, vh = m->v[i] * c2;
        m->p[i] = m->p[i] * (1.0f - lr * wd) - lr * mh / (sqrtf(vh) + eps);
    }
}

// ============================================================================
// LABEL-FREE SPINOR GEOMETRIC OBSERVABLES (ZERO OOD PEEKING, ZERO CAYLEY TABLE!)
// ============================================================================
typedef struct {
    double diamond_hol;    // Label-free Closed-Diamond Holonomy Defect F(theta) (lower = true group!)
    double walk_conf;      // Mean confidence on dreamed 3-step inner-eye walks
    double comm_energy;    // Non-Abelian Lie-algebra commutator energy E[||q_a q_b - q_b q_a||^2]
    double gen_eff_rank;   // Spectral entropy effective rank of Lie-algebra log-generators in R^6
    double rst_contrast;   // Krohn-Rhodes reset-gate specialization contrast r(RESET) - mean r(moves)
    double core_vel_ratio; // Core-pathway shift fraction ||d_core|| / (||d_core|| + ||d_readout||)
    double core_dir_cos;   // Parameter-shift directional coherence cos(d_core_w, d_core_{w-1})
    double true_hol;       // Post-hoc ground-truth holonomy defect on true group relations (audit only!)
    double geom_score;     // Composite Label-Free Early-Exit Geometric Health Score!
} GeomObs;

static double sym6_eff_rank(double A[6][6]) {
    double M[6][6]; memcpy(M, A, sizeof M);
    for (int it = 0; it < 60; it++) {
        int p = 0, q = 1; double mx = 0.0;
        for (int i = 0; i < 6; i++)
            for (int j = i + 1; j < 6; j++)
                if (fabs(M[i][j]) > mx) { mx = fabs(M[i][j]); p = i; q = j; }
        if (mx < 1e-12) break;
        double tau = (M[q][q] - M[p][p]) / (2.0 * M[p][q]);
        double t = (tau >= 0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
        double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
        double app = M[p][p], aqq = M[q][q], apq = M[p][q];
        M[p][p] = c*c*app - 2*s*c*apq + s*s*aqq;
        M[q][q] = s*s*app + 2*s*c*apq + c*c*aqq;
        M[p][q] = M[q][p] = 0.0;
        for (int k = 0; k < 6; k++) if (k != p && k != q) {
            double akp = M[k][p], akq = M[k][q];
            M[k][p] = M[p][k] = c * akp - s * akq;
            M[k][q] = M[q][k] = s * akp + c * akq;
        }
    }
    double tr = 0.0, ev[6];
    for (int i = 0; i < 6; i++) { ev[i] = M[i][i] > 1e-15 ? M[i][i] : 0.0; tr += ev[i]; }
    if (tr <= 1e-15) return 0.0;
    double H = 0.0;
    for (int i = 0; i < 6; i++) if (ev[i] > 1e-15) { double p = ev[i] / tr; H -= p * log(p); }
    return exp(H);
}

static void measure_geometry(const SpinKR *m, const Codebook *cb,
                             const float *prev_p, const float *prev_delta,
                             float *cur_delta_out, GeomObs *obs) {
    memset(obs, 0, sizeof *obs);
    float ql[V_TOK][H_SP][4], qr[V_TOK][H_SP][4], rg[V_TOK][H_SP];
    float htmp[HID_E], il[H_SP], ir[H_SP], s0n[H_SP][4], ivs;
    for (int h = 0; h < H_SP; h++) qnorm_fwd(m->p + m->o_s0 + h * 4, s0n[h], &ivs);
    for (int g = 0; g < V_TOK; g++) encode_step(m, cb->tok_emb[g], htmp, ql[g], qr[g], il, ir, rg[g]);

    // 1. Reset gate contrast
    double r_rst = 0.0, r_mv = 0.0;
    for (int h = 0; h < H_SP; h++) r_rst += rg[TOK_RESET][h];
    for (int g = 0; g < N_GEN; g++) for (int h = 0; h < H_SP; h++) r_mv += rg[g][h];
    obs->rst_contrast = (r_rst / H_SP) - (r_mv / (N_GEN * H_SP));

    // 2. Non-Abelian Commutator Energy on the 8 generators
    double comm = 0.0;
    for (int a = 0; a < N_GEN; a++) {
        for (int b = 0; b < N_GEN; b++) {
            for (int h = 0; h < H_SP; h++) {
                float uL[4], vL[4], uR[4], vR[4];
                qmul(ql[b][h], ql[a][h], uL); qmul(ql[a][h], ql[b][h], vL);
                qmul(qr[b][h], qr[a][h], uR); qmul(qr[a][h], qr[b][h], vR);
                for (int c = 0; c < 4; c++) {
                    double dL = uL[c] - vL[c], dR = uR[c] - vR[c];
                    comm += dL * dL + dR * dR;
                }
            }
        }
    }
    obs->comm_energy = comm / (double)(N_GEN * N_GEN * H_SP);

    // 3. Label-Free Closed-Diamond Holonomy Defect F(theta):
    // Enumerate all 8^3 = 512 length-3 walks (ZERO ground-truth labels!), bucket by model's
    // own predicted pose g_hat, and measure SO(4) operator disagreement across distinct walks
    // landing in the same bucket! Also compute ground-truth holonomy on true buckets (audit only).
    int bucket_self[G_N][3], has_self[G_N] = {0};
    int bucket_true[G_N][3], has_true[G_N] = {0};
    double shol = 0.0, thol = 0.0, sconf = 0.0;
    int ns_pairs = 0, nt_pairs = 0;
    for (int a = 0; a < N_GEN; a++) {
        for (int b = 0; b < N_GEN; b++) {
            for (int c = 0; c < N_GEN; c++) {
                int w[3] = {a, b, c};
                float cf = 0.0f;
                int g_hat = eval_short_walk(m, ql, qr, rg, s0n, w, 3, &cf);
                sconf += cf;
                int g_true = G_MUL[GEN_G[c]][G_MUL[GEN_G[b]][GEN_G[a]]];
                if (has_self[g_hat]) {
                    shol += dream_diamond_step((SpinKR *)m, cb, bucket_self[g_hat], 3, w, 3, 1.0f, 0);
                    ns_pairs++;
                } else {
                    memcpy(bucket_self[g_hat], w, sizeof w); has_self[g_hat] = 1;
                }
                if (has_true[g_true]) {
                    thol += dream_diamond_step((SpinKR *)m, cb, bucket_true[g_true], 3, w, 3, 1.0f, 0);
                    nt_pairs++;
                } else {
                    memcpy(bucket_true[g_true], w, sizeof w); has_true[g_true] = 1;
                }
            }
        }
    }
    obs->walk_conf   = sconf / 512.0;
    obs->diamond_hol = ns_pairs > 0 ? shol / ns_pairs : 1.0;
    obs->true_hol    = nt_pairs > 0 ? thol / nt_pairs : 1.0;

    // 4. Generator Lie-algebra effective rank
    double er_sum = 0.0;
    for (int h = 0; h < H_SP; h++) {
        double G6[6][6] = {{0}};
        for (int g = 0; g < N_GEN; g++) {
            double v[6];
            double nl = sqrt(ql[g][h][1]*ql[g][h][1] + ql[g][h][2]*ql[g][h][2] + ql[g][h][3]*ql[g][h][3]) + 1e-12;
            double al = atan2(nl, fabs((double)ql[g][h][0])) * (ql[g][h][0] >= 0 ? 1.0 : -1.0);
            double nr = sqrt(qr[g][h][1]*qr[g][h][1] + qr[g][h][2]*qr[g][h][2] + qr[g][h][3]*qr[g][h][3]) + 1e-12;
            double ar = atan2(nr, fabs((double)qr[g][h][0])) * (qr[g][h][0] >= 0 ? 1.0 : -1.0);
            for (int c = 0; c < 3; c++) {
                v[c]     = (al / nl) * ql[g][h][c + 1];
                v[c + 3] = (ar / nr) * qr[g][h][c + 1];
            }
            for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) G6[i][j] += v[i] * v[j];
        }
        er_sum += sym6_eff_rank(G6);
    }
    obs->gen_eff_rank = er_sum / (double)H_SP;

    // 5. Parameter-shift core-pathway velocity & directional coherence
    if (prev_p) {
        double core_n2 = 0.0, ro_n2 = 0.0, dot = 0.0, prev_n2 = 0.0;
        for (int i = 0; i < m->np; i++) {
            float d = m->p[i] - prev_p[i];
            if (cur_delta_out) cur_delta_out[i] = d;
            if (i < m->o_s0) {
                core_n2 += (double)d * d;
                if (prev_delta) {
                    dot += (double)d * prev_delta[i];
                    prev_n2 += (double)prev_delta[i] * prev_delta[i];
                }
            } else if (i >= m->o_wro) {
                ro_n2 += (double)d * d;
            }
        }
        double cn = sqrt(core_n2), rn = sqrt(ro_n2);
        obs->core_vel_ratio = cn / (cn + rn + 1e-12);
        obs->core_dir_cos   = (prev_delta && prev_n2 > 1e-12 && core_n2 > 1e-12)
                              ? dot / (sqrt(core_n2) * sqrt(prev_n2)) : 0.0;
    }
    // Label-Free Geometric Health Score (ZERO OOD peeking, ZERO labels!):
    // Low Closed-Diamond Holonomy Defect * High Inner-Eye Confidence + Crystallized Reset Gate!
    obs->geom_score = (1.0 - obs->diamond_hol) * obs->walk_conf + 0.35 * obs->rst_contrast;
}

static void gradcheck(const Codebook *cb) {
    SpinKR m; model_init(&m, 999);
    Rng r = {12345};
    Episode ep; gen_episode(cb, &r, 1, 3, &ep);
    model_step_ep(&m, &ep, 1, NULL);
    float eps = 1e-3f, max_err = 0.0f;
    for (int i = 0; i < m.np; i += 19) {
        float orig = m.p[i];
        m.p[i] = orig + eps; float lp = model_step_ep(&m, &ep, 0, NULL);
        m.p[i] = orig - eps; float lm = model_step_ep(&m, &ep, 0, NULL);
        m.p[i] = orig;
        float err = fabsf((lp - lm) / (2.0f * eps) - m.g[i]);
        if (err > max_err) max_err = err;
    }
    printf("gradcheck SpinKR (np=%d, len=%d): max|err|=%.3e\n", m.np, ep.len, max_err);
    assert(max_err < 3e-3f);
    memset(m.g, 0, (size_t)m.np * sizeof(float));
    int w1[3] = {0, 2, 5}, w2[3] = {4, 1, 7};
    dream_diamond_step(&m, cb, w1, 3, w2, 3, 2.5f, 1);
    float derr = 0.0f;
    for (int i = 0; i < m.np; i += 19) {
        float orig = m.p[i];
        m.p[i] = orig + eps; float lp = dream_diamond_step(&m, cb, w1, 3, w2, 3, 2.5f, 0);
        m.p[i] = orig - eps; float lm = dream_diamond_step(&m, cb, w1, 3, w2, 3, 2.5f, 0);
        m.p[i] = orig;
        float err = fabsf((lp - lm) / (2.0f * eps) - m.g[i]);
        if (err > derr) derr = err;
    }
    printf("gradcheck Closed-Diamond Holonomy: max|err|=%.3e\n", derr);
    assert(derr < 3e-3f);
    model_free(&m);
}

enum { CUR_IID = 0, CUR_HARD = 1, CUR_STATIC = 2, CUR_ANTI = 3, CUR_ZPD = 4, CUR_ZPD_PREHOM = 5, CUR_ZPD_HOM = 6, N_CUR = 7 };
static const char *CUR_NAME[N_CUR] = {
    "uniform_iid", "hard_only", "static_stair", "anti_hard2easy", "dynamic_zpd", "zpd_ungated_hom", "zpd_gated_hom"
};

enum { N_SEEDS = 4, PROBE_N = 24, OOD_N = 256 };

typedef struct {
    const Codebook *cb;
    const Episode *probes;
    const Episode *oods;
    int cur, seed;
    double sec;
    GeomObs geom[N_WINS];
    double probe_acc[N_WINS];
    double ood_acc[N_WINS][3];
    double ood_mean[N_WINS];
} RunJob;

static void *run_curriculum(void *arg) {
    RunJob *jb = (RunJob *)arg;
    double t0 = now_s();
    SpinKR m;
    model_init(&m, 1000 + (uint64_t)(jb->seed * 97 + jb->cur * 7));
    Rng tr = {500001ULL + (uint64_t)jb->seed * 1337ULL + (uint64_t)jb->cur * 17ULL};

    Episode *pool = malloc((size_t)MAX_POOL * sizeof(Episode));
    float *prev_p = malloc((size_t)m.np * sizeof(float));
    float *prev_d = calloc((size_t)m.np, sizeof(float));
    float *cur_d  = calloc((size_t)m.np, sizeof(float));
    assert(pool && prev_p && prev_d && cur_d);
    memcpy(prev_p, m.p, (size_t)m.np * sizeof(float));

    int n_pool = 0;
    double cl_acc[N_TYPES][N_DIFFS] = {{0}}, cl_prev[N_TYPES][N_DIFFS] = {{0}};
    int global_step = 0;
    const int TOTAL_STEPS = N_WINS * STEPS_W;

    for (int w = 0; w < N_WINS; w++) {
        // 1. Cluster sampling distribution for this 10% window's NEW_PER_W = 128 episodes
        double wt[N_TYPES][N_DIFFS] = {{0}};
        if (jb->cur == CUR_IID) {
            for (int t = 0; t < N_TYPES; t++) for (int d = 0; d < N_DIFFS; d++) wt[t][d] = 1.0;
        } else if (jb->cur == CUR_HARD) {
            for (int t = 0; t < N_TYPES; t++) { wt[t][4] = 1.0; wt[t][5] = 1.0; }
        } else if (jb->cur == CUR_STATIC) {
            int d = (w * N_DIFFS) / N_WINS;
            if (d >= N_DIFFS) d = N_DIFFS - 1;
            for (int t = 0; t < N_TYPES; t++) {
                wt[t][d] = 0.80;
                if (d > 0) wt[t][d - 1] = 0.20;
            }
        } else if (jb->cur == CUR_ANTI) {
            int d = (N_DIFFS - 1) - (w * N_DIFFS) / N_WINS;
            if (d < 0) d = 0;
            for (int t = 0; t < N_TYPES; t++) wt[t][d] = 1.0;
        } else {
            // STATE-RELATIVE 10%-FRONTIER CURRICULUM (dynamic_zpd / zpd_holonomy)!
            if (w == 0) {
                for (int t = 0; t < N_TYPES; t++) { wt[t][0] = 0.70; wt[t][1] = 0.30; }
            } else {
                for (int t = 0; t < N_TYPES; t++) {
                    int d_star = N_DIFFS - 1;
                    for (int d = 0; d < N_DIFFS; d++) {
                        if (cl_acc[t][d] < 0.88) { d_star = d; break; }
                    }
                    for (int d = 0; d < N_DIFFS; d++) {
                        double a = cl_acc[t][d];
                        double prog = fmax(0.0, a - cl_prev[t][d]);
                        double zpd = 4.0 * a * (1.0 - a);
                        if (d == d_star)          wt[t][d] = 1.20 + 0.60 * zpd + 0.50 * prog;
                        else if (d == d_star + 1) wt[t][d] = (cl_acc[t][d_star] > 0.45 ? 0.55 : 0.10);
                        else if (d < d_star)      wt[t][d] = 0.08;
                        else                      wt[t][d] = 0.02;
                    }
                }
            }
        }
        double cdf[N_TYPES * N_DIFFS], tot = 0.0;
        for (int t = 0; t < N_TYPES; t++)
            for (int d = 0; d < N_DIFFS; d++) { tot += wt[t][d]; cdf[t * N_DIFFS + d] = tot; }
        for (int i = 0; i < N_TYPES * N_DIFFS; i++) cdf[i] /= tot;

        // 2. Acquire EXACTLY NEW_PER_W = 128 unique labeled episodes!
        int win_start = n_pool;
        for (int i = 0; i < NEW_PER_W; i++) {
            double u = rng_f(&tr);
            int idx = 0;
            while (idx < N_TYPES * N_DIFFS - 1 && u > cdf[idx]) idx++;
            gen_episode(jb->cb, &tr, idx / N_DIFFS, idx % N_DIFFS, &pool[n_pool++]);
        }

        // 3. Equal-step training (STEPS_W = 500)
        // Small inner-eye dream table keyed by model's own confident predicted pose (ZERO labels!)
        int d_walk[G_N][3], d_len[G_N];
        memset(d_len, 0, sizeof d_len);
        for (int s = 0; s < STEPS_W; s++) {
            global_step++;
            float p = (float)global_step / (float)TOTAL_STEPS;
            float lr = 0.015f * (global_step < 150 ? (float)global_step / 150.0f
                                                   : 0.02f + 0.98f * 0.5f * (1.0f + cosf(3.14159265f * p)));
            for (int b = 0; b < BSZ; b++) {
                int ei;
                if (w == 0 || (rng_u64(&tr) % 10) < 6)
                    ei = win_start + (int)(rng_u64(&tr) % NEW_PER_W);
                else
                    ei = (int)(rng_u64(&tr) % n_pool);
                model_step_ep(&m, &pool[ei], 1, NULL);
            }
            // Self-Supervised Closed-Diamond Spin(4) Holonomy Dreaming (ZERO extra labels!):
            //   zpd_ungated_hom: dreams prematurely starting at w>=1 (confirmation-bias ablation!)
            //   zpd_gated_hom:   FRONTIER-GATED — dreams ONLY once 10%-ckpt frontier verifies
            //                    short walks are mastered (cl_acc[0][0]>=0.85 && cl_acc[0][1]>=0.75)
            //                    and high inner-eye confidence (cf >= 0.90)!
            int dream_on = (jb->cur == CUR_ZPD_PREHOM && w >= 1) ||
                           (jb->cur == CUR_ZPD_HOM && cl_acc[0][0] >= 0.85 && cl_acc[0][1] >= 0.75);
            if (dream_on) {
                float cf_min = (jb->cur == CUR_ZPD_HOM) ? 0.90f : 0.72f;
                float d_wt   = (jb->cur == CUR_ZPD_HOM) ? 2.5f  : 4.0f;
                float ql_c[N_GEN][H_SP][4], qr_c[N_GEN][H_SP][4], rg_c[N_GEN][H_SP];
                float htmp[HID_E], il[H_SP], ir[H_SP], s0n[H_SP][4], ivs;
                for (int h = 0; h < H_SP; h++) qnorm_fwd(m.p + m.o_s0 + h * 4, s0n[h], &ivs);
                for (int t = 0; t < N_GEN; t++) encode_step(&m, jb->cb->tok_emb[t], htmp, ql_c[t], qr_c[t], il, ir, rg_c[t]);
                int dreamt = 0;
                for (int tr_i = 0; tr_i < 24 && dreamt < 6; tr_i++) {
                    int L = 2 + (int)(rng_u64(&tr) & 1);
                    int wk[3];
                    for (int k = 0; k < L; k++) wk[k] = (int)(rng_u64(&tr) % N_GEN);
                    float cf = 0.0f;
                    int g_hat = eval_short_walk(&m, ql_c, qr_c, rg_c, s0n, wk, L, &cf);
                    if (cf >= cf_min) {
                        if (d_len[g_hat] > 0) {
                            int same = (d_len[g_hat] == L && !memcmp(d_walk[g_hat], wk, (size_t)L * sizeof(int)));
                            if (!same) {
                                dream_diamond_step(&m, jb->cb, d_walk[g_hat], d_len[g_hat], wk, L, d_wt * cf, 1);
                                dreamt++;
                            }
                        }
                        memcpy(d_walk[g_hat], wk, (size_t)L * sizeof(int));
                        d_len[g_hat] = L;
                    }
                }
            }
            adamw_step(&m, global_step, lr, 1e-4f, 1.0f / (float)BSZ);
        }

        // 4. 10%-Checkpoint Diagnostic Cluster Grading (zero OOD leakage!)
        memcpy(cl_prev, cl_acc, sizeof cl_acc);
        int tot_ok = 0, tot_n = 0;
        for (int t = 0; t < N_TYPES; t++) {
            for (int d = 0; d < N_DIFFS; d++) {
                int ok = 0;
                const Episode *base = jb->probes + (t * N_DIFFS + d) * PROBE_N;
                for (int i = 0; i < PROBE_N; i++) {
                    int pred = -1;
                    model_step_ep(&m, &base[i], 0, &pred);
                    if (pred == base[i].target_g) ok++;
                }
                cl_acc[t][d] = (double)ok / PROBE_N;
                tot_ok += ok; tot_n += PROBE_N;
            }
        }
        jb->probe_acc[w] = (double)tot_ok / tot_n;

        // 5. Label-Free Spinor Geometric Observables (ZERO OOD peeking!)
        measure_geometry(&m, jb->cb, prev_p, (w > 0 ? prev_d : NULL), cur_d, &jb->geom[w]);
        memcpy(prev_p, m.p, (size_t)m.np * sizeof(float));
        memcpy(prev_d, cur_d, (size_t)m.np * sizeof(float));

        // 6. Strictly Held-Out Generalized Topic / OOD Accuracy
        double om = 0.0;
        for (int k = 0; k < 3; k++) {
            int ok = 0;
            const Episode *ob = jb->oods + k * OOD_N;
            for (int i = 0; i < OOD_N; i++) {
                int pred = -1;
                model_step_ep(&m, &ob[i], 0, &pred);
                if (pred == ob[i].target_g) ok++;
            }
            jb->ood_acc[w][k] = (double)ok / OOD_N;
            om += jb->ood_acc[w][k] / 3.0;
        }
        jb->ood_mean[w] = om;
    }

    jb->sec = now_s() - t0;
    free(pool); free(prev_p); free(prev_d); free(cur_d);
    model_free(&m);
    return NULL;
}

static double spearman_rho(const double *x, const double *y, int n) {
    double rx[64], ry[64]; assert(n <= 64);
    for (int i = 0; i < n; i++) {
        double bx = 1.0, tx = 0.0, by = 1.0, ty = 0.0;
        for (int j = 0; j < n; j++) {
            if (x[j] < x[i]) bx += 1.0; else if (x[j] == x[i]) tx += 1.0;
            if (y[j] < y[i]) by += 1.0; else if (y[j] == y[i]) ty += 1.0;
        }
        rx[i] = bx + 0.5 * (tx - 1.0);
        ry[i] = by + 0.5 * (ty - 1.0);
    }
    double mx = 0, my = 0;
    for (int i = 0; i < n; i++) { mx += rx[i]; my += ry[i]; }
    mx /= n; my /= n;
    double num = 0, dx2 = 0, dy2 = 0;
    for (int i = 0; i < n; i++) {
        double dx = rx[i] - mx, dy = ry[i] - my;
        num += dx * dy; dx2 += dx * dx; dy2 += dy * dy;
    }
    return num / sqrt(dx2 * dy2 + 1e-18);
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    init_s4z2();
    Codebook cb; init_codebook(&cb, 20261228ULL);
    gradcheck(&cb);

    Episode *probes = malloc((size_t)(N_TYPES * N_DIFFS * PROBE_N) * sizeof(Episode));
    Episode *oods   = malloc((size_t)(3 * OOD_N) * sizeof(Episode));
    assert(probes && oods);
    Rng pr = {777777ULL}, orng = {8888888ULL};
    for (int t = 0; t < N_TYPES; t++)
        for (int d = 0; d < N_DIFFS; d++)
            for (int i = 0; i < PROBE_N; i++)
                gen_episode(&cb, &pr, t, d, &probes[(t * N_DIFFS + d) * PROBE_N + i]);
    for (int k = 0; k < 3; k++)
        for (int i = 0; i < OOD_N; i++)
            gen_ood_episode(&cb, &orng, k, &oods[k * OOD_N + i]);

    double wall0 = now_s();
    RunJob jobs[N_CUR * N_SEEDS];
    pthread_t th[N_CUR * N_SEEDS];
    for (int c = 0; c < N_CUR; c++) {
        for (int s = 0; s < N_SEEDS; s++) {
            int idx = c * N_SEEDS + s;
            memset(&jobs[idx], 0, sizeof jobs[idx]);
            jobs[idx].cb = &cb; jobs[idx].probes = probes; jobs[idx].oods = oods;
            jobs[idx].cur = c; jobs[idx].seed = s;
            assert(!pthread_create(&th[idx], NULL, run_curriculum, &jobs[idx]));
        }
    }
    for (int i = 0; i < N_CUR * N_SEEDS; i++) assert(!pthread_join(th[i], NULL));

    FILE *csv = fopen("runs/v11/frontier_curriculum.csv", "w");
    assert(csv);
    fputs("curriculum,seed,pct,probe_acc,ood_k32,ood_reset36,ood_hybrid28,ood_mean,"
          "diamond_hol,walk_conf,comm_energy,gen_eff_rank,rst_contrast,core_vel_ratio,core_dir_cos,geom_score,true_hol\n", csv);

    printf("\n=== MINIMAL-DATA GROKKING (ONLY %d UNIQUE LABELED EPISODES TOTAL!) — %d CURRICULA x %d SEEDS (wall=%.2fs) ===\n",
           MAX_POOL, N_CUR, N_SEEDS, now_s() - wall0);
    printf("%-16s | Probe100 | OOD_K32  | OOD_Rst36| OOD_Hyb28| OOD_MEAN | Hol@30   | Geom@30 | TrueHol100\n", "Curriculum");
    printf("-----------------+----------+----------+----------+----------+----------+----------+---------+-----------\n");

    for (int c = 0; c < N_CUR; c++) {
        double p100 = 0, o0 = 0, o1 = 0, o2 = 0, om = 0, dh30 = 0, gs30 = 0, th100 = 0;
        for (int s = 0; s < N_SEEDS; s++) {
            RunJob *jb = &jobs[c * N_SEEDS + s];
            for (int w = 0; w < N_WINS; w++) {
                GeomObs *g = &jb->geom[w];
                fprintf(csv, "%s,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6e,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6e\n",
                        CUR_NAME[c], s, (w + 1) * 10, jb->probe_acc[w],
                        jb->ood_acc[w][0], jb->ood_acc[w][1], jb->ood_acc[w][2], jb->ood_mean[w],
                        g->diamond_hol, g->walk_conf, g->comm_energy, g->gen_eff_rank,
                        g->rst_contrast, g->core_vel_ratio, g->core_dir_cos, g->geom_score, g->true_hol);
            }
            p100 += jb->probe_acc[9] / N_SEEDS;
            o0   += jb->ood_acc[9][0] / N_SEEDS;
            o1   += jb->ood_acc[9][1] / N_SEEDS;
            o2   += jb->ood_acc[9][2] / N_SEEDS;
            om   += jb->ood_mean[9] / N_SEEDS;
            dh30 += jb->geom[2].diamond_hol / N_SEEDS;
            gs30 += jb->geom[2].geom_score / N_SEEDS;
            th100+= jb->geom[9].true_hol / N_SEEDS;
        }
        printf("%-16s |  %6.2f%% |  %6.2f%% |  %6.2f%% |  %6.2f%% |  %6.2f%% |  %.4f  |  %.4f |   %.4f\n",
               CUR_NAME[c], 100*p100, 100*o0, 100*o1, 100*o2, 100*om, dh30, gs30, th100);
    }

    printf("\n=== GEOMETRIC EARLY-EXIT OBSERVABILITY (LABEL-FREE GEOMETRY AT 10%%/20%%/30%%/40%% -> 100%% OOD) ===\n");
    enum { N_RUNS = N_CUR * N_SEEDS };
    double final_ood[N_RUNS];
    for (int i = 0; i < N_RUNS; i++) final_ood[i] = jobs[i].ood_mean[9];
    int ckpts[4] = {0, 1, 2, 3}; // 10%, 20%, 30%, 40%
    for (int ci = 0; ci < 4; ci++) {
        int w = ckpts[ci];
        double v_gs[N_RUNS], v_dh[N_RUNS], v_cf[N_RUNS], v_cm[N_RUNS], v_rk[N_RUNS], v_rs[N_RUNS], v_pr[N_RUNS];
        for (int i = 0; i < N_RUNS; i++) {
            v_gs[i] =  jobs[i].geom[w].geom_score;
            v_dh[i] = -jobs[i].geom[w].diamond_hol;
            v_cf[i] =  jobs[i].geom[w].walk_conf;
            v_cm[i] =  jobs[i].geom[w].comm_energy;
            v_rk[i] =  jobs[i].geom[w].gen_eff_rank;
            v_rs[i] =  jobs[i].geom[w].rst_contrast;
            v_pr[i] =  jobs[i].probe_acc[w];
        }
        printf("  @%2d%% ckpt | Spearman rho vs 100%% OOD (n=%d): GeomScore=%+.3f  -HolDef=%+.3f  WalkConf=%+.3f  CommE=%+.3f  EffRank=%+.3f  RstMI=%+.3f  (Probe=%+.3f)\n",
               (w + 1) * 10, N_RUNS,
               spearman_rho(v_gs, final_ood, N_RUNS), spearman_rho(v_dh, final_ood, N_RUNS),
               spearman_rho(v_cf, final_ood, N_RUNS), spearman_rho(v_cm, final_ood, N_RUNS),
               spearman_rho(v_rk, final_ood, N_RUNS), spearman_rho(v_rs, final_ood, N_RUNS),
               spearman_rho(v_pr, final_ood, N_RUNS));
    }

    // Concrete Early-Exit Compute Savings Test at 20% and 30% checkpoints!
    for (int w = 1; w <= 2; w++) {
        int order[N_RUNS], half = N_RUNS / 2;
        for (int i = 0; i < N_RUNS; i++) order[i] = i;
        for (int i = 0; i < N_RUNS; i++)
            for (int j = i + 1; j < N_RUNS; j++)
                if (jobs[order[j]].geom[w].geom_score > jobs[order[i]].geom[w].geom_score) {
                    int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
                }
        double kept_ood = 0, pruned_ood = 0, best_all = 0, best_kept = 0;
        for (int i = 0; i < N_RUNS; i++) if (final_ood[i] > best_all) best_all = final_ood[i];
        for (int i = 0; i < half; i++) {
            kept_ood += final_ood[order[i]] / half;
            if (final_ood[order[i]] > best_kept) best_kept = final_ood[order[i]];
        }
        for (int i = half; i < N_RUNS; i++) pruned_ood += final_ood[order[i]] / (N_RUNS - half);
        printf("  EARLY-EXIT @%2d%% (prune bottom 50%% by label-free GeomScore -> %.1f%% compute saved):\n",
               (w + 1) * 10, 50.0 * (1.0 - (w + 1) * 0.1));
        printf("    Kept top-%d mean 100%% OOD = %6.2f%% (best=%6.2f%%) vs Pruned bottom-%d mean 100%% OOD = %6.2f%% (global best=%6.2f%%)\n",
               half, 100*kept_ood, 100*best_kept, N_RUNS - half, 100*pruned_ood, 100*best_all);
    }

    assert(!fclose(csv));
    free(probes); free(oods);
    return 0;
}
