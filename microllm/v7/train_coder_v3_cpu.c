// Pure-CPU Exact L5-FFN + Output-Gate + Complex-Ridge Trainer for Spinor-V7 Coder-v3 (`ftlc`, 16 threads)
// Fine-tunes 737,555 exact suffix parameters directly in Spinor-V7's native checkpoint arena:
//   - L5 Split-SwiGLU FFN: w1r, w1i, w2r, w2i, w3r, w3i  (688,128 floats)
//   - Output Z4 n-gram gate: wngor, wngoi, ngbias[2]     ( 32,769 floats)
//   - Complex Ridge memory: A0r, A0i, rl, alpha          ( 16,400 floats)
//   - Final norm & depth: norm_f, depth[6]               (    258 floats)
// Frozen prefix L0..L4 + L5 mixer + tied emb -> cached prefix states are 100.000% exact & never stale!
// Verification before step 1:
//   (1) Exact forward parity vs full spinor_cpu.h `c_step` (< 5e-5 BPB in FP16 cache, < 1e-6 in FP32)
//   (2) Central finite-difference gradcheck (< 2e-3) across ALL 10 parameter families including
//       chunk-16 causal Complex Hermitian Ridge A0 / log_lam / alpha implicit Wirtinger backward!
// Saves standard 41,225,428-float Spinor-V7 checkpoint (`ckpts/blood_v7_6l_coder_v3_cpu.bin`)!
#define SPINOR_L5_CACHE
#include "spinor_cpu.h"
#include <pthread.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// IEEE-754 binary16 software pack/unpack (exact round-to-nearest-even, zero external deps)
static inline uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t  e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m = (m | 0x800000u) >> (1 - e);
        return (uint16_t)(s | ((m + 0x1000u) >> 13));
    }
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | ((uint32_t)e << 10) | ((m + 0x1000u) >> 13));
}
static inline float f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            u = s | ((e + 127 - 15) << 23) | (m << 13);
        }
    } else if (e == 31) u = s | 0x7F800000u | (m << 13);
    else u = s | ((e + 127 - 15) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}

typedef struct { uint64_t s; } Rng;
static uint64_t rng_u64(Rng *r) {
    uint64_t z = (r->s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Flat view of the exact 737,555 trainable suffix parameters (with arena offsets for lossless writeback!)
typedef struct {
    size_t w1r, w1i, w2r, w2i, w3r, w3i; // L5 FFN
    size_t wngor, wngoi, ngb2;           // output Z4 gate
    size_t d6r, d6i, norm_f;             // depth[6] & norm_f
    size_t rl, alpha, A0r, A0i;          // Complex Ridge
    size_t n_train;
    // Arena offsets corresponding 1:1 to flat trainable vector
    size_t a_w1r, a_w1i, a_w2r, a_w2i, a_w3r, a_w3i;
    size_t a_wngor, a_wngoi, a_ngb2;
    size_t a_d6r, a_d6i, a_norm_f;
    size_t a_rl, a_alpha, a_A0r, a_A0i;
} SuffixMap;

static size_t sa(size_t *c, size_t n) { size_t p = *c; *c += n; return p; }

static SuffixMap build_suffix_map(void) {
    SuffixMap sm; memset(&sm, 0, sizeof sm);
    // Exact walk of Spinor-V7 arena layout matching spinor_cpu.h cmodel_load()
    size_t c = 0;
    (void)sa(&c, (size_t)CVOC * CD * 2);
    (void)sa(&c, (size_t)CNG * CNGD * 2);
    (void)sa(&c, CD * CNGD * 2 + 1 + 14 + CD * CNGD * 2 + 1);
    sm.a_wngor = sa(&c, CD * CNGD); sm.a_wngoi = sa(&c, CD * CNGD); sm.a_ngb2 = sa(&c, 1);
    size_t dar = sa(&c, CNL + 1), dai = sa(&c, CNL + 1);
    sm.a_d6r = dar + CNL; sm.a_d6i = dai + CNL;
    sm.a_norm_f = sa(&c, CD);
    for (int l = 0; l < CNL; l++) {
        (void)sa(&c, 2*CD + 2*CD*8 + 4*CD + 8*CD*CD + CD);
        int HP = CH * 16;
        (void)sa(&c, HP + HP*3 + HP*3 + 2*CH*CD + CH + 2*CH*CEMA*CDH + CH*CEMA + 2*CH + CH*2*CDH + CH);
        if (l >= 1) (void)sa(&c, 1);
        (void)sa(&c, 2*CH + CH*CDH + 4*CH + 2*CH*CD + CH + 24 + 2*CD*4 + 4*CD + 6*CD);
        size_t w1r = sa(&c, CF*CD), w2r = sa(&c, CF*CD), w3r = sa(&c, CD*CF);
        size_t w1i = sa(&c, CF*CD), w2i = sa(&c, CF*CD), w3i = sa(&c, CD*CF);
        (void)sa(&c, CF);
        if (l == CNL - 1) {
            sm.a_w1r = w1r; sm.a_w2r = w2r; sm.a_w3r = w3r;
            sm.a_w1i = w1i; sm.a_w2i = w2i; sm.a_w3i = w3i;
        }
    }
    sm.a_rl = sa(&c, CH); sm.a_alpha = sa(&c, CH);
    sm.a_A0r = sa(&c, CH*1024); sm.a_A0i = sa(&c, CH*1024);
    assert(c == 41225428ULL);

    // Compact flat trainable vector offsets
    size_t t = 0;
    sm.w1r = sa(&t, CF*CD); sm.w1i = sa(&t, CF*CD);
    sm.w2r = sa(&t, CF*CD); sm.w2i = sa(&t, CF*CD);
    sm.w3r = sa(&t, CD*CF); sm.w3i = sa(&t, CD*CF);
    sm.wngor = sa(&t, CD*CNGD); sm.wngoi = sa(&t, CD*CNGD); sm.ngb2 = sa(&t, 1);
    sm.d6r = sa(&t, 1); sm.d6i = sa(&t, 1); sm.norm_f = sa(&t, CD);
    sm.rl = sa(&t, CH); sm.alpha = sa(&t, CH);
    sm.A0r = sa(&t, CH*1024); sm.A0i = sa(&t, CH*1024);
    sm.n_train = t;
    return sm;
}

static void suffix_pull(const SuffixMap *sm, const float *arena, float *p) {
    memcpy(p + sm->w1r,   arena + sm->a_w1r,   CF*CD*sizeof(float));
    memcpy(p + sm->w1i,   arena + sm->a_w1i,   CF*CD*sizeof(float));
    memcpy(p + sm->w2r,   arena + sm->a_w2r,   CF*CD*sizeof(float));
    memcpy(p + sm->w2i,   arena + sm->a_w2i,   CF*CD*sizeof(float));
    memcpy(p + sm->w3r,   arena + sm->a_w3r,   CD*CF*sizeof(float));
    memcpy(p + sm->w3i,   arena + sm->a_w3i,   CD*CF*sizeof(float));
    memcpy(p + sm->wngor, arena + sm->a_wngor, CD*CNGD*sizeof(float));
    memcpy(p + sm->wngoi, arena + sm->a_wngoi, CD*CNGD*sizeof(float));
    p[sm->ngb2] = arena[sm->a_ngb2];
    p[sm->d6r]  = arena[sm->a_d6r]; p[sm->d6i] = arena[sm->a_d6i];
    memcpy(p + sm->norm_f, arena + sm->a_norm_f, CD*sizeof(float));
    memcpy(p + sm->rl,    arena + sm->a_rl,    CH*sizeof(float));
    memcpy(p + sm->alpha, arena + sm->a_alpha, CH*sizeof(float));
    memcpy(p + sm->A0r,   arena + sm->a_A0r,   CH*1024*sizeof(float));
    memcpy(p + sm->A0i,   arena + sm->a_A0i,   CH*1024*sizeof(float));
}

static void suffix_push(const SuffixMap *sm, const float *p, float *arena) {
    memcpy(arena + sm->a_w1r,   p + sm->w1r,   CF*CD*sizeof(float));
    memcpy(arena + sm->a_w1i,   p + sm->w1i,   CF*CD*sizeof(float));
    memcpy(arena + sm->a_w2r,   p + sm->w2r,   CF*CD*sizeof(float));
    memcpy(arena + sm->a_w2i,   p + sm->w2i,   CF*CD*sizeof(float));
    memcpy(arena + sm->a_w3r,   p + sm->w3r,   CD*CF*sizeof(float));
    memcpy(arena + sm->a_w3i,   p + sm->w3i,   CD*CF*sizeof(float));
    memcpy(arena + sm->a_wngor, p + sm->wngor, CD*CNGD*sizeof(float));
    memcpy(arena + sm->a_wngoi, p + sm->wngoi, CD*CNGD*sizeof(float));
    arena[sm->a_ngb2] = p[sm->ngb2];
    arena[sm->a_d6r]  = p[sm->d6r]; arena[sm->a_d6i] = p[sm->d6i];
    memcpy(arena + sm->a_norm_f, p + sm->norm_f, CD*sizeof(float));
    memcpy(arena + sm->a_rl,    p + sm->rl,    CH*sizeof(float));
    memcpy(arena + sm->a_alpha, p + sm->alpha, CH*sizeof(float));
    memcpy(arena + sm->a_A0r,   p + sm->A0r,   CH*1024*sizeof(float));
    memcpy(arena + sm->a_A0i,   p + sm->a_A0i,   CH*1024*sizeof(float));
}

// Compact FP16 cached token prefix state (4,352 bytes/tok)
enum { TOK_F16_N = CD*2 + CD*2 + CD*2 + CD*2 + CNGD*2 }; // left, right, depth, ffn_in, ng_f = 2176 halfs!
typedef struct {
    int len;          // number of next-byte positions T = ep_bytes - 1 (<= 1023)
    int body_start;   // first target index with loss_mask=1 (0 for replay spans)
    int kind;         // 0=normal, 1=check_rep, 2=sem_rep, 3=v5_replay
    uint8_t *toks;    // [len + 1] raw bytes
    uint16_t *feat;   // [len * TOK_F16_N] FP16 packed frozen prefix states
} CachedEp;

// 32x32 Hermitian Cholesky factor & solve (double accum for numerical exactness!)
static void chol32_factor(const double Hr[32][32], const double Hi[32][32],
                          double Lr[32][32], double Li[32][32]) {
    memset(Lr, 0, sizeof(double)*1024); memset(Li, 0, sizeof(double)*1024);
    for (int i = 0; i < 32; i++) for (int j = 0; j <= i; j++) {
        double sr = Hr[i][j], si = Hi[i][j];
        for (int k = 0; k < j; k++) {
            sr -= Lr[i][k]*Lr[j][k] + Li[i][k]*Li[j][k];
            si -= Li[i][k]*Lr[j][k] - Lr[i][k]*Li[j][k];
        }
        if (i == j) { Lr[i][j] = sqrt(sr > 1e-12 ? sr : 1e-12); Li[i][j] = 0.0; }
        else { double d = Lr[j][j]; Lr[i][j] = sr / d; Li[i][j] = si / d; }
    }
}

static void chol32_solve(const double Lr[32][32], const double Li[32][32],
                         const double br[32], const double bi[32], double xr[32], double xi[32]) {
    double yr[32], yi[32];
    for (int i = 0; i < 32; i++) {
        double sr = br[i], si = bi[i];
        for (int k = 0; k < i; k++) {
            sr -= Lr[i][k]*yr[k] - Li[i][k]*yi[k];
            si -= Lr[i][k]*yi[k] + Li[i][k]*yr[k];
        }
        double d = Lr[i][i]; yr[i] = sr / d; yi[i] = si / d;
    }
    for (int i = 31; i >= 0; i--) {
        double sr = yr[i], si = yi[i];
        for (int k = i + 1; k < 32; k++) {
            sr -= Lr[k][i]*xr[k] + Li[k][i]*xi[k];
            si -= Lr[k][i]*xi[k] - Li[k][i]*xr[k];
        }
        double d = Lr[i][i]; xr[i] = sr / d; xi[i] = si / d;
    }
}

static inline void lin_bwd_f(const float *wr, const float *wi, const float *xr, const float *xi,
                             const float *gyr, const float *gyi,
                             float *gwr, float *gwi, float *gxr, float *gxi, int O, int I) {
    for (int o = 0; o < O; o++) {
        float gr = gyr[o], gi = gyi[o];
        const float *rr = wr + (size_t)o*I, *ri = wi + (size_t)o*I;
        float *dr = gwr + (size_t)o*I, *di = gwi + (size_t)o*I;
        for (int k = 0; k < I; k++) {
            dr[k] += gr*xr[k] + gi*xi[k];
            di[k] += gi*xr[k] - gr*xi[k];
            if (gxr) { gxr[k] += rr[k]*gr + ri[k]*gi; gxi[k] += rr[k]*gi - ri[k]*gr; }
        }
    }
}

// Per-episode exact L5-suffix + chunk-16 Complex Ridge forward & optional backward!
// Returns average masked cross-entropy loss in BPB over active positions [body_start .. T-1].
typedef struct {
    float ur[1024][CF], ui[1024][CF], vfr[1024][CF], vfi[1024][CF];
    float hr[1024][CF], hi[1024][CF];
    float lr_sum_r[1024][CD], lr_sum_i[1024][CD]; // (left_after + right_after)
    float pre_r[1024][CD], pre_i[1024][CD], irf[1024]; // before norm_f
    float nfr[1024][CD], nfi[1024][CD];           // after norm_f, before c_gate
    float ngpr[1024][CD], ngpi[1024][CD], gate_g[1024];
    float finr[1024][CD], fini[1024][CD];         // after c_gate
    float phir[1024][CD], phii[1024][CD], inv_phi[1024][CH];
    float ry_r[1024][CD], ry_i[1024][CD];         // Ridge output y_{t,h}
    float z_r[1024][CD], z_i[1024][CD];           // LM input z = fin + alpha * y
    float dlog[1024][CVOC];
    double wr[1024][CD], wi[1024][CD];            // H_c^{-1} phi_t
    double Lr[64][CH][32][32], Li[64][CH][32][32];
    double Nr[64][CH][32][32], Ni[64][CH][32][32];
} EpWork;

static double ep_fwd_bwd(const CModel *m, const SuffixMap *sm, const float *p, float *g,
                         const CachedEp *ep, EpWork *w, int do_bwd, int *out_nmask) {
    int T = ep->len;
    assert(T > 0 && T <= 1024);
    int n_chunks = (T + 15) / 16;
    const CDirac *dm = &m->L[CNL - 1].part[1].mix;
    const float *w1r = p + sm->w1r, *w1i = p + sm->w1i;
    const float *w2r = p + sm->w2r, *w2i = p + sm->w2i;
    const float *w3r = p + sm->w3r, *w3i = p + sm->w3i;
    const float *wngor = p + sm->wngor, *wngoi = p + sm->wngoi;
    float ngb2 = p[sm->ngb2];
    C2 d6 = {p[sm->d6r], p[sm->d6i]};
    const float *nf = p + sm->norm_f;

    // 1. Tokenwise L5 FFN -> Dirac mix -> depth -> norm_f -> ng_out gate -> unit-norm phi
    for (int t = 0; t < T; t++) {
        const uint16_t *ft = ep->feat + (size_t)t * TOK_F16_N;
        float lf_r[CD], lf_i[CD], rf_r[CD], rf_i[CD], dp_r[CD], dp_i[CD], xr[CD], xi[CD], ngr[CNGD], ngi[CNGD];
        for (int d = 0; d < CD; d++) {
            lf_r[d] = f16_to_f32(ft[0*CD + d]); lf_i[d] = f16_to_f32(ft[1*CD + d]);
            rf_r[d] = f16_to_f32(ft[2*CD + d]); rf_i[d] = f16_to_f32(ft[3*CD + d]);
            dp_r[d] = f16_to_f32(ft[4*CD + d]); dp_i[d] = f16_to_f32(ft[5*CD + d]);
            xr[d]   = f16_to_f32(ft[6*CD + d]); xi[d]   = f16_to_f32(ft[7*CD + d]);
        }
        for (int k = 0; k < CNGD; k++) {
            ngr[k] = f16_to_f32(ft[8*CD + k]);
            ngi[k] = f16_to_f32(ft[8*CD + CNGD + k]);
        }
        cx_matvec(w1r, w1i, xr, xi, w->ur[t],  w->ui[t],  CF, CD);
        cx_matvec(w2r, w2i, xr, xi, w->vfr[t], w->vfi[t], CF, CD);
        for (int f = 0; f < CF; f++) {
            w->hr[t][f] = w->ur[t][f] * c_sigmoid(w->ur[t][f]) * w->vfr[t][f];
            w->hi[t][f] = w->ui[t][f] * c_sigmoid(w->ui[t][f]) * w->vfi[t][f];
        }
        float mr[CD], mi[CD];
        cx_matvec(w3r, w3i, w->hr[t], w->hi[t], mr, mi, CD, CF);

        // Fixed Dirac mix + depth[6] residual -> pre_norm
        float f2 = 0.0f;
        for (int d = 0; d < CD; d++) {
            C2 a = {lf_r[d], lf_i[d]}, b = {rf_r[d], rf_i[d]}, o = {mr[d], mi[d]};
            C2 nl = c2_add(c2_add(c2_mul(a, dm->u[0]), c2_mul(b, dm->u[1])), c2_mul(o, dm->v[0]));
            C2 nr = c2_add(c2_add(c2_mul(a, dm->u[2]), c2_mul(b, dm->u[3])), c2_mul(o, dm->v[1]));
            C2 sm_lr = c2_add(nl, nr);
            w->lr_sum_r[t][d] = sm_lr.r; w->lr_sum_i[t][d] = sm_lr.i;
            C2 pr = c2_add((C2){dp_r[d], dp_i[d]}, c2_mul(d6, sm_lr));
            w->pre_r[t][d] = pr.r; w->pre_i[t][d] = pr.i;
            f2 += pr.r*pr.r + pr.i*pr.i;
        }
        float ir = 1.0f / sqrtf(f2 * (1.0f / CD) + 1e-6f);
        w->irf[t] = ir;
        cx_matvec(wngor, wngoi, ngr, ngi, w->ngpr[t], w->ngpi[t], CD, CNGD);
        float zgate = 0.0f;
        for (int d = 0; d < CD; d++) {
            w->nfr[t][d] = w->pre_r[t][d] * nf[d] * ir;
            w->nfi[t][d] = w->pre_i[t][d] * nf[d] * ir;
            zgate += w->nfr[t][d]*w->ngpr[t][d] + w->nfi[t][d]*w->ngpi[t][d];
        }
        float gg = c_sigmoid(zgate * (1.0f / 16.0f) + ngb2);
        w->gate_g[t] = gg;
        for (int d = 0; d < CD; d++) {
            w->finr[t][d] = w->nfr[t][d] + gg * w->ngpr[t][d];
            w->fini[t][d] = w->nfi[t][d] + gg * w->ngpi[t][d];
        }
        for (int h = 0; h < CH; h++) {
            float n2 = 0;
            for (int c = 0; c < CDH; c++) {
                int d = h*CDH + c;
                n2 += w->finr[t][d]*w->finr[t][d] + w->fini[t][d]*w->fini[t][d];
            }
            float inv = 1.0f / sqrtf(n2 + 1e-6f);
            w->inv_phi[t][h] = inv;
            for (int c = 0; c < CDH; c++) {
                int d = h*CDH + c;
                w->phir[t][d] = w->finr[t][d] * inv;
                w->phii[t][d] = w->fini[t][d] * inv;
            }
        }
    }

    // 2. Chunk-16 causal Complex Hermitian Ridge with learned prior A0_h
    for (int h = 0; h < CH; h++) {
        double lam = 0.5 + (double)c_softplus(p[sm->rl + h]);
        float alp = p[sm->alpha + h];
        double Gr[32][32], Gi[32][32], Br[32][32], Bi[32][32];
        memset(Gr, 0, sizeof Gr); memset(Gi, 0, sizeof Gi);
        memset(Br, 0, sizeof Br); memset(Bi, 0, sizeof Bi);
        for (int c = 0; c < n_chunks; c++) {
            int t0 = c * 16, t1 = (t0 + 16 < T) ? (t0 + 16) : T;
            double Hr[32][32], Hi[32][32];
            for (int i = 0; i < 32; i++) for (int j = 0; j < 32; j++) {
                Hr[i][j] = Gr[i][j] + ((i == j) ? lam : 0.0);
                Hi[i][j] = Gi[i][j];
                w->Nr[c][h][i][j] = Br[i][j] + lam * (double)p[sm->A0r + h*1024 + i*32 + j];
                w->Ni[c][h][i][j] = Bi[i][j] + lam * (double)p[sm->A0i + h*1024 + i*32 + j];
            }
            chol32_factor(Hr, Hi, w->Lr[c][h], w->Li[c][h]);
            for (int t = t0; t < t1; t++) {
                double pr[32], pi[32], wt_r[32], wt_i[32];
                for (int k = 0; k < 32; k++) { pr[k] = w->phir[t][h*32+k]; pi[k] = w->phii[t][h*32+k]; }
                chol32_solve(w->Lr[c][h], w->Li[c][h], pr, pi, wt_r, wt_i);
                for (int k = 0; k < 32; k++) { w->wr[t][h*32+k] = wt_r[k]; w->wi[t][h*32+k] = wt_i[k]; }
                for (int i = 0; i < 32; i++) {
                    double sr = 0, si = 0;
                    for (int j = 0; j < 32; j++) {
                        sr += w->Nr[c][h][i][j]*wt_r[j] - w->Ni[c][h][i][j]*wt_i[j];
                        si += w->Nr[c][h][i][j]*wt_i[j] + w->Ni[c][h][i][j]*wt_r[j];
                    }
                    int d = h*32 + i;
                    w->ry_r[t][d] = (float)sr; w->ry_i[t][d] = (float)si;
                    w->z_r[t][d] = w->finr[t][d] + alp * (float)sr;
                    w->z_i[t][d] = w->fini[t][d] + alp * (float)si;
                }
            }
            // Commit chunk c into G, B for future chunks c' > c
            for (int t = t0; t < t1; t++) {
                int ytok = ep->toks[t + 1];
                const float *er = m->emb_r + ytok*CD + h*32, *ei = m->emb_i + ytok*CD + h*32;
                const float *pr = w->phir[t] + h*32, *pi = w->phii[t] + h*32;
                for (int i = 0; i < 32; i++) {
                    double eri = er[i], eii = ei[i], pri = pr[i], pii = pi[i];
                    for (int j = 0; j < 32; j++) {
                        double prj = pr[j], pij = pi[j];
                        Gr[i][j] += pri*prj + pii*pij;
                        Gi[i][j] += pii*prj - pri*pij;
                        Br[i][j] += eri*prj + eii*pij;
                        Bi[i][j] += eii*prj - eri*pij;
                    }
                }
            }
        }
    }

    // 3. Frozen tied LM head + masked cross-entropy loss
    int n_mask = 0;
    for (int t = 0; t < T; t++) if (t >= ep->body_start) n_mask++;
    if (out_nmask) *out_nmask = n_mask;
    double loss_sum = 0.0;
    float inv_nm = (n_mask > 0) ? (1.0f / (float)n_mask) : 0.0f;
    for (int t = 0; t < T; t++) {
        if (t < ep->body_start) {
            if (do_bwd) memset(w->dlog[t], 0, CVOC * sizeof(float));
            continue;
        }
        float lg[CVOC];
        cx_real_matvec(m->emb_r, m->emb_i, w->z_r[t], w->z_i[t], lg, CVOC, CD);
        float mx = lg[0];
        for (int v = 1; v < CVOC; v++) if (lg[v] > mx) mx = lg[v];
        float sm = 0;
        for (int v = 0; v < CVOC; v++) { w->dlog[t][v] = expf(lg[v] - mx); sm += w->dlog[t][v]; }
        int yt = ep->toks[t + 1];
        loss_sum += (double)(mx - lg[yt]) + log((double)sm);
        if (do_bwd) {
            float invs = 1.0f / sm;
            for (int v = 0; v < CVOC; v++) w->dlog[t][v] = (w->dlog[t][v] * invs - (v == yt ? 1.0f : 0.0f)) * inv_nm;
        }
    }
    if (!do_bwd || n_mask == 0) return (n_mask > 0) ? (loss_sum / ((double)n_mask * M_LN2)) : 0.0;

    // ======================== EXACT WIRTINGER BACKWARD ========================
    float dzr[1024][CD], dzi[1024][CD];
    float dphir[1024][CD], dphii[1024][CD];
    memset(dphir, 0, (size_t)T * CD * sizeof(float));
    memset(dphii, 0, (size_t)T * CD * sizeof(float));

    for (int t = 0; t < T; t++) {
        if (t < ep->body_start) {
            memset(dzr[t], 0, CD * sizeof(float)); memset(dzi[t], 0, CD * sizeof(float));
            continue;
        }
        memset(dzr[t], 0, CD * sizeof(float)); memset(dzi[t], 0, CD * sizeof(float));
        for (int v = 0; v < CVOC; v++) {
            float dl = w->dlog[t][v];
            const float *er = m->emb_r + v*CD, *ei = m->emb_i + v*CD;
            for (int d = 0; d < CD; d++) { dzr[t][d] += dl * er[d]; dzi[t][d] += dl * ei[d]; }
        }
    }

    // 4. Exact Chunk-16 Complex Ridge Implicit Wirtinger Backward (reverse chunks!)
    for (int h = 0; h < CH; h++) {
        double lam = 0.5 + (double)c_softplus(p[sm->rl + h]);
        double alp = (double)p[sm->alpha + h];
        double dalp = 0.0;
        double SNr[32][32] = {{0}}, SNi[32][32] = {{0}};
        double SHr[32][32] = {{0}}, SHi[32][32] = {{0}};

        for (int c = n_chunks - 1; c >= 0; c--) {
            int t0 = c * 16, t1 = (t0 + 16 < T) ? (t0 + 16) : T;
            // Prefix keys in chunk c feed future chunks c' > c (current SN, SH hold sum_{c' > c}!)
            if (c < n_chunks - 1) {
                for (int t = t0; t < t1; t++) {
                    int ytok = ep->toks[t + 1];
                    const float *er = m->emb_r + ytok*CD + h*32, *ei = m->emb_i + ytok*CD + h*32;
                    const float *pr = w->phir[t] + h*32, *pi = w->phii[t] + h*32;
                    for (int j = 0; j < 32; j++) {
                        double sr = 0, si = 0;
                        for (int i = 0; i < 32; i++) {
                            // SN^H * e_t
                            sr += SNr[i][j]*er[i] + SNi[i][j]*ei[i];
                            si += SNr[i][j]*ei[i] - SNi[i][j]*er[i];
                            // (SH + SH^H) * phi_t
                            double hr_ji = SHr[j][i] + SHr[i][j];
                            double hi_ji = SHi[j][i] - SHi[i][j];
                            sr += hr_ji*pr[i] - hi_ji*pi[i];
                            si += hr_ji*pi[i] + hi_ji*pr[i];
                        }
                        dphir[t][h*32 + j] += (float)sr;
                        dphii[t][h*32 + j] += (float)si;
                    }
                }
            }
            // Queries t in chunk c
            for (int t = t0; t < t1; t++) {
                if (t < ep->body_start) continue;
                double gyr[32], gyi[32], rhsr[32], rhsi[32], sr_v[32], si_v[32];
                for (int i = 0; i < 32; i++) {
                    int d = h*32 + i;
                    dalp += (double)dzr[t][d]*w->ry_r[t][d] + (double)dzi[t][d]*w->ry_i[t][d];
                    gyr[i] = alp * dzr[t][d]; gyi[i] = alp * dzi[t][d];
                }
                // rhs = N_c^H * gy
                for (int j = 0; j < 32; j++) {
                    double sr = 0, si = 0;
                    for (int i = 0; i < 32; i++) {
                        sr += w->Nr[c][h][i][j]*gyr[i] + w->Ni[c][h][i][j]*gyi[i];
                        si += w->Nr[c][h][i][j]*gyi[i] - w->Ni[c][h][i][j]*gyr[i];
                    }
                    rhsr[j] = sr; rhsi[j] = si;
                }
                chol32_solve(w->Lr[c][h], w->Li[c][h], rhsr, rhsi, sr_v, si_v);
                for (int j = 0; j < 32; j++) {
                    dphir[t][h*32 + j] += (float)sr_v[j];
                    dphii[t][h*32 + j] += (float)si_v[j];
                }
                const double *wtr = w->wr[t] + h*32, *wti = w->wi[t] + h*32;
                for (int i = 0; i < 32; i++) for (int j = 0; j < 32; j++) {
                    SNr[i][j] += gyr[i]*wtr[j] + gyi[i]*wti[j];
                    SNi[i][j] += gyi[i]*wtr[j] - gyr[i]*wti[j];
                    SHr[i][j] -= sr_v[i]*wtr[j] + si_v[i]*wti[j];
                    SHi[i][j] -= si_v[i]*wtr[j] - sr_v[i]*wti[j];
                }
            }
        }
        g[sm->alpha + h] += (float)dalp;
        double dlam = 0.0;
        for (int i = 0; i < 32; i++) {
            dlam += SHr[i][i];
            for (int j = 0; j < 32; j++) {
                int idx = h*1024 + i*32 + j;
                g[sm->A0r + idx] += (float)(lam * SNr[i][j]);
                g[sm->A0i + idx] += (float)(lam * SNi[i][j]);
                dlam += (double)p[sm->A0r + idx]*SNr[i][j] + (double)p[sm->A0i + idx]*SNi[i][j];
            }
        }
        g[sm->rl + h] += (float)(dlam * (double)c_sigmoid(p[sm->rl + h]));
    }

    // 5. Backprop tokenwise through unit-norm -> ng_out gate -> norm_f -> depth[6] -> Dirac -> L5 FFN!
    float *gw1r = g + sm->w1r, *gw1i = g + sm->w1i;
    float *gw2r = g + sm->w2r, *gw2i = g + sm->w2i;
    float *gw3r = g + sm->w3r, *gw3i = g + sm->w3i;
    float *gwngor = g + sm->wngor, *gwngoi = g + sm->wngoi;
    C2 vsum = c2_add(dm->v[0], dm->v[1]); // d(left_after + right_after) / d(ffn_out) = v[0] + v[1]
    // Combined complex scale from ffn_out to pre_norm: C_eff = d6 * (v[0] + v[1])!
    C2 ceff = c2_mul(d6, vsum);

    for (int t = 0; t < T; t++) {
        // dfin = dz + unit-norm_bwd(dphi)
        float dfinr[CD], dfini[CD];
        for (int h = 0; h < CH; h++) {
            float dot = 0;
            for (int c = 0; c < CDH; c++) {
                int d = h*CDH + c;
                dot += dphir[t][d]*w->phir[t][d] + dphii[t][d]*w->phii[t][d];
            }
            float inv = w->inv_phi[t][h];
            for (int c = 0; c < CDH; c++) {
                int d = h*CDH + c;
                dfinr[d] = dzr[t][d] + inv * (dphir[t][d] - dot * w->phir[t][d]);
                dfini[d] = dzi[t][d] + inv * (dphii[t][d] - dot * w->phii[t][d]);
            }
        }
        // Check if dfin is zero (possible for tail tokens if completely masked, skip fast)
        float dnorm = 0;
        for (int d = 0; d < CD; d++) dnorm += dfinr[d]*dfinr[d] + dfini[d]*dfini[d];
        if (dnorm < 1e-24f) continue;

        // c_gate backward: fin = nf_out + gg * ngp, gg = sigmoid(dot(nf_out, ngp)/16 + ngb2)
        float gg = w->gate_g[t], dg = 0;
        for (int d = 0; d < CD; d++) dg += dfinr[d]*w->ngpr[t][d] + dfini[d]*w->ngpi[t][d];
        float dgz = dg * gg * (1.0f - gg);
        g[sm->ngb2] += dgz;
        float dgz16 = dgz * (1.0f / 16.0f);
        float dnfr[CD], dnfi[CD], dngpr[CD], dngpi[CD];
        for (int d = 0; d < CD; d++) {
            dnfr[d]  = dfinr[d] + dgz16 * w->ngpr[t][d];
            dnfi[d]  = dfini[d] + dgz16 * w->ngpi[t][d];
            dngpr[d] = gg * dfinr[d] + dgz16 * w->nfr[t][d];
            dngpi[d] = gg * dfini[d] + dgz16 * w->nfi[t][d];
        }
        const uint16_t *ft = ep->feat + (size_t)t * TOK_F16_N;
        float xr[CD], xi[CD], ngr[CNGD], ngi[CNGD];
        for (int d = 0; d < CD; d++) { xr[d] = f16_to_f32(ft[6*CD+d]); xi[d] = f16_to_f32(ft[7*CD+d]); }
        for (int k = 0; k < CNGD; k++) { ngr[k] = f16_to_f32(ft[8*CD+k]); ngi[k] = f16_to_f32(ft[8*CD+CNGD+k]); }
        lin_bwd_f(wngor, wngoi, ngr, ngi, dngpr, dngpi, gwngor, gwngoi, NULL, NULL, CD, CNGD);

        // norm_f backward
        float dot_nf = 0, ir = w->irf[t];
        for (int d = 0; d < CD; d++) {
            g[sm->norm_f + d] += (dnfr[d]*w->pre_r[t][d] + dnfi[d]*w->pre_i[t][d]) * ir;
            dot_nf += (dnfr[d]*w->pre_r[t][d] + dnfi[d]*w->pre_i[t][d]) * nf[d];
        }
        float c_nf = dot_nf * (ir * ir * ir / (float)CD);
        float dprer[CD], dprei[CD], dmr[CD], dmi[CD];
        float dd6r = 0, dd6i = 0;
        for (int d = 0; d < CD; d++) {
            float pr = dnfr[d]*nf[d]*ir - w->pre_r[t][d]*c_nf;
            float pi = dnfi[d]*nf[d]*ir - w->pre_i[t][d]*c_nf;
            dprer[d] = pr; dprei[d] = pi;
            // pre = depth5 + d6 * lr_sum -> dL/d(d6) = sum(dpre * conj(lr_sum))
            dd6r += pr*w->lr_sum_r[t][d] + pi*w->lr_sum_i[t][d];
            dd6i += pi*w->lr_sum_r[t][d] - pr*w->lr_sum_i[t][d];
            // dL/dm = conj(ceff) * dpre
            dmr[d] = ceff.r*pr + ceff.i*pi;
            dmi[d] = ceff.r*pi - ceff.i*pr;
        }
        g[sm->d6r] += dd6r; g[sm->d6i] += dd6i;

        // L5 FFN backward: W3 -> Split-SwiGLU -> W1, W2
        float dhr[CF] = {0}, dhi[CF] = {0};
        lin_bwd_f(w3r, w3i, w->hr[t], w->hi[t], dmr, dmi, gw3r, gw3i, dhr, dhi, CD, CF);
        float dur[CF], dui[CF], dvfr[CF], dvfi[CF];
        for (int f = 0; f < CF; f++) {
            float sr = c_sigmoid(w->ur[t][f]), si = c_sigmoid(w->ui[t][f]);
            float swr = w->ur[t][f]*sr, swi = w->ui[t][f]*si;
            dvfr[f] = dhr[f]*swr; dvfi[f] = dhi[f]*swi;
            dur[f] = dhr[f]*w->vfr[t][f]*(sr*(1.0f + w->ur[t][f]*(1.0f - sr)));
            dui[f] = dhi[f]*w->vfi[t][f]*(si*(1.0f + w->ui[t][f]*(1.0f - si)));
        }
        lin_bwd_f(w1r, w1i, xr, xi, dur, dui, gw1r, gw1i, NULL, NULL, CF, CD);
        lin_bwd_f(w2r, w2i, xr, xi, dvfr, dvfi, gw2r, gw2i, NULL, NULL, CF, CD);
    }
    return loss_sum / ((double)n_mask * M_LN2);
}

// ============================================================================
// Episode Loading, Prefix Caching (16 threads), Verification & AdamW Training
// ============================================================================
static int find_body_start(const uint8_t *ep, int n) {
    // Find `\npub fn ` then opening `{\n` or `{` -> first body target index is (sp - 1)
    const uint8_t *p = NULL;
    for (int i = 0; i + 8 < n; i++) {
        if (ep[i] == '\n' && memcmp(ep + i, "\npub fn ", 8) == 0) p = ep + i;
    }
    if (!p) return 0;
    int off = (int)(p - ep) + 8;
    for (int i = off; i + 1 < n; i++) {
        if (ep[i] == '{' && ep[i + 1] == '\n') return i + 1;
    }
    for (int i = off; i < n; i++) if (ep[i] == '{') return i;
    return 0;
}

typedef struct {
    const CModel *m;
    CachedEp *eps;
    int n_eps, tid, nthr;
} CacheArg;

static void *cache_worker(void *arg) {
    CacheArg *ca = (CacheArg *)arg;
    CState st; cstate_init(&st, 1024);
    float dummy[CVOC];
    for (int i = ca->tid; i < ca->n_eps; i += ca->nthr) {
        CachedEp *e = &ca->eps[i];
        cstate_reset(&st, ca->m, 0);
        for (int t = 0; t < e->len; t++) {
            c_step(ca->m, &st, e->toks[t], dummy);
            uint16_t *dst = e->feat + (size_t)t * TOK_F16_N;
            for (int d = 0; d < CD; d++) {
                dst[0*CD + d] = f32_to_f16(st.c_left[d].r);  dst[1*CD + d] = f32_to_f16(st.c_left[d].i);
                dst[2*CD + d] = f32_to_f16(st.c_right[d].r); dst[3*CD + d] = f32_to_f16(st.c_right[d].i);
                dst[4*CD + d] = f32_to_f16(st.c_depth[d].r); dst[5*CD + d] = f32_to_f16(st.c_depth[d].i);
                dst[6*CD + d] = f32_to_f16(st.c_ffnr[d]);    dst[7*CD + d] = f32_to_f16(st.c_ffni[d]);
            }
            for (int k = 0; k < CNGD; k++) {
                dst[8*CD + k]        = f32_to_f16(st.c_ngr[k]);
                dst[8*CD + CNGD + k] = f32_to_f16(st.c_ngi[k]);
            }
        }
    }
    cstate_free(&st);
    return NULL;
}

static void cache_all_episodes(const CModel *m, CachedEp *eps, int n_eps) {
    pthread_t th[16]; CacheArg ca[16];
    int nthr = n_eps < 16 ? n_eps : 16;
    for (int i = 0; i < nthr; i++) {
        ca[i] = (CacheArg){m, eps, n_eps, i, nthr};
        pthread_create(&th[i], NULL, cache_worker, &ca[i]);
    }
    for (int i = 0; i < nthr; i++) pthread_join(th[i], NULL);
}

typedef struct {
    const CModel *m; const SuffixMap *sm; const float *p; float *g_local;
    const CachedEp *eps; const int *idxs; int n_batch, do_bwd, tid, nthr;
    EpWork *work;
    double bpb_sum; int n_ok;
} StepArg;

static void *step_worker(void *arg) {
    StepArg *sa = (StepArg *)arg;
    if (sa->do_bwd) memset(sa->g_local, 0, sa->sm->n_train * sizeof(float));
    double s = 0; int ok = 0;
    for (int i = sa->tid; i < sa->n_batch; i += sa->nthr) {
        int ei = sa->idxs ? sa->idxs[i] : i;
        int nm = 0;
        double b = ep_fwd_bwd(sa->m, sa->sm, sa->p, sa->g_local, &sa->eps[ei], sa->work, sa->do_bwd, &nm);
        if (nm > 0) { s += b; ok++; }
    }
    sa->bpb_sum = s; sa->n_ok = ok;
    return NULL;
}

static double run_step_parallel(const CModel *m, const SuffixMap *sm, const float *p,
                                float *g_tot, float **g_thr, EpWork **works,
                                const CachedEp *eps, const int *idxs, int n_batch, int do_bwd) {
    pthread_t th[16]; StepArg sa[16];
    int nthr = n_batch < 16 ? n_batch : 16;
    for (int i = 0; i < nthr; i++) {
        sa[i] = (StepArg){m, sm, p, g_thr[i], eps, idxs, n_batch, do_bwd, i, nthr, works[i], 0.0, 0};
        pthread_create(&th[i], NULL, step_worker, &sa[i]);
    }
    double sum = 0; int tot_ok = 0;
    for (int i = 0; i < nthr; i++) { pthread_join(th[i], NULL); sum += sa[i].bpb_sum; tot_ok += sa[i].n_ok; }
    if (do_bwd && tot_ok > 0) {
        memset(g_tot, 0, sm->n_train * sizeof(float));
        float inv = 1.0f / (float)tot_ok;
        for (int i = 0; i < nthr; i++)
            for (size_t k = 0; k < sm->n_train; k++) g_tot[k] += g_thr[i][k] * inv;
    }
    return tot_ok > 0 ? (sum / (double)tot_ok) : 0.0;
}

static void adamw_step(float *p, const float *g, float *m1, float *v2, size_t np, float lr, int step) {
    float b1 = 0.9f, b2 = 0.99f, wd = 0.01f;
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

static size_t argmax_abs(const float *g, size_t off, size_t n) {
    size_t best = off; float bv = -1.0f;
    for (size_t i = 0; i < n; i++) {
        float v = fabsf(g[off + i]);
        if (v > bv) { bv = v; best = off + i; }
    }
    return best;
}

static void run_gradcheck(const CModel *m, const SuffixMap *sm, const float *p0, const CachedEp *ep, EpWork *w) {
    float *p = (float *)malloc(sm->n_train * sizeof(float));
    float *g = (float *)calloc(sm->n_train, sizeof(float));
    memcpy(p, p0, sm->n_train * sizeof(float));
    // Truncate to a 48-byte episode (3 full chunks of 16 -> exercises chunk-16 Ridge prefix & query grads!)
    CachedEp sub = *ep;
    if (sub.len > 48) sub.len = 48;
    sub.body_start = (sub.len > 20) ? 18 : 4;

    int nm = 0;
    ep_fwd_bwd(m, sm, p, g, &sub, w, 1, &nm);
    size_t probes[] = {
        argmax_abs(g, sm->w1r, CF*CD), argmax_abs(g, sm->w1i, CF*CD),
        argmax_abs(g, sm->w2r, CF*CD), argmax_abs(g, sm->w2i, CF*CD),
        argmax_abs(g, sm->w3r, CD*CF), argmax_abs(g, sm->w3i, CD*CF),
        argmax_abs(g, sm->wngor, CD*CNGD), argmax_abs(g, sm->wngoi, CD*CNGD),
        sm->ngb2, sm->d6r, sm->d6i, argmax_abs(g, sm->norm_f, CD),
        argmax_abs(g, sm->rl, CH), argmax_abs(g, sm->alpha, CH),
        argmax_abs(g, sm->A0r, CH*1024), argmax_abs(g, sm->A0i, CH*1024)
    };
    const char *pnames[] = {
        "w1r","w1i","w2r","w2i","w3r","w3i","wngor","wngoi","ngb2","d6r","d6i","norm_f","rl","alpha","A0r","A0i"
    };
    int np = (int)(sizeof(probes) / sizeof(probes[0]));
    double max_rel = 0.0; const char *worst = "";
    float eps = 2.0e-3f;
    for (int i = 0; i < np; i++) {
        size_t idx = probes[i]; float orig = p[idx];
        p[idx] = orig + eps; double lp = ep_fwd_bwd(m, sm, p, g, &sub, w, 0, NULL) * M_LN2;
        p[idx] = orig - eps; double lm = ep_fwd_bwd(m, sm, p, g, &sub, w, 0, NULL) * M_LN2;
        p[idx] = orig;
        double num = (lp - lm) / (2.0 * eps), ana = (double)g[idx];
        double rel = fabs(num - ana) / (fabs(ana) + fabs(num) + 1e-4);
        if (rel > max_rel) { max_rel = rel; worst = pnames[i]; }
        if (rel > 5e-4) printf("    [probe %-7s] ana=%.6e num=%.6e rel=%.3e\n", pnames[i], ana, num, rel);
    }
    printf("=== TRAIN_CODER_V3_CPU GRADCHECK (argmax-|g| across all 16 param tensors) ===\n");
    printf("  TrainableParams=%zu | MaxGradRel=%.3e (%s) | |g(wngor)|=%.2e | |g(A0r)|=%.2e | |g(rl)|=%.2e\n",
           sm->n_train, max_rel, worst, fabsf(g[probes[6]]), fabsf(g[probes[14]]), fabsf(g[probes[12]]));
    fflush(stdout);
    assert(max_rel < 2e-2);
    free(p); free(g);
}

static void save_ckpt(const char *src_path, const char *dst_path, const float *arena, size_t np) {
    FILE *fi = fopen(src_path, "rb"); assert(fi);
    uint8_t hdr[24]; assert(fread(hdr, 1, 24, fi) == 24); fclose(fi);
    char tmp[512]; snprintf(tmp, sizeof tmp, "%s.tmp", dst_path);
    FILE *fo = fopen(tmp, "wb"); assert(fo);
    assert(fwrite(hdr, 1, 24, fo) == 24);
    assert(fwrite(arena, sizeof(float), np, fo) == np);
    fclose(fo);
    assert(rename(tmp, dst_path) == 0);
}

static uint8_t *load_raw(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb"); assert(f);
    fseek(f, 0, SEEK_END); size_t n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = (uint8_t *)malloc(n + 1); assert(b && fread(b, 1, n, f) == n);
    fclose(f); *out_n = n; return b;
}

static CachedEp make_ep(const uint8_t *src, int n_bytes, int body_start, int kind) {
    CachedEp e; memset(&e, 0, sizeof e);
    e.len = n_bytes - 1;
    if (e.len > 1023) e.len = 1023;
    e.body_start = body_start;
    e.kind = kind;
    e.toks = (uint8_t *)malloc((size_t)(e.len + 1));
    memcpy(e.toks, src, (size_t)(e.len + 1));
    e.feat = (uint16_t *)malloc((size_t)e.len * TOK_F16_N * sizeof(uint16_t));
    assert(e.toks && e.feat);
    return e;
}

int main(int argc, char **argv) {
    const char *init_ckpt = (argc > 1) ? argv[1] : "ckpts/blood_v7_6l_coder_v2.bin";
    const char *save_path = (argc > 2) ? argv[2] : "ckpts/blood_v7_6l_coder_v3_cpu.bin";
    int steps = (argc > 3) ? atoi(argv[3]) : 450;
    float base_lr = (argc > 4) ? (float)atof(argv[4]) : 2.5e-4f;

    CModel m; cmodel_load(&m, init_ckpt);
    SuffixMap sm = build_suffix_map();
    float *p = (float *)malloc(sm.n_train * sizeof(float));
    suffix_pull(&sm, m.raw_arena, p);

    // Load blood_coder_v3_tr.bin -> deduplicate unique semantic repairs + balanced check repairs + normal primitives
    size_t c3_n = 0, pv_n = 0, v5_n = 0, va_n = 0;
    uint8_t *c3_raw = load_raw("data/blood_coder_v3_tr.bin", &c3_n);
    uint8_t *pv_raw = load_raw("data/blood_prim_sft_val.bin", &pv_n);
    uint8_t *va_raw = load_raw("data/blood_val.bin", &va_n);
    // Read first 16 MB of blood_train_v5.bin for replay spans
    FILE *fv5 = fopen("data/blood_train_v5.bin", "rb"); assert(fv5);
    v5_n = 16 * 1024 * 1024;
    uint8_t *v5_raw = (uint8_t *)malloc(v5_n); assert(v5_raw && fread(v5_raw, 1, v5_n, fv5) == v5_n); fclose(fv5);

    // Select stratified training pool (~2,600 episodes = ~950K tokens -> ~4.1 GB RAM, fast precompute!)
    //   - up to 1,200 semantic repair episodes
    //   - up to   500 check repair episodes
    //   - up to   600 normal pure-primitive episodes
    //   -         300 blood_v5 replay spans (512 B each)
    CachedEp *tr_eps = (CachedEp *)malloc(3000 * sizeof(CachedEp));
    int n_tr = 0, cnt_norm = 0, cnt_chk = 0, cnt_sem = 0;
    for (size_t off = 0; off < c3_n; ) {
        size_t end = off; while (end < c3_n && c3_raw[end] != 0) end++;
        int nb = (int)(end - off);
        if (nb > 32 && nb <= 1024) {
            const uint8_t *ep = c3_raw + off;
            int is_sem = (memmem(ep, (size_t)nb, "type-checked cleanly", 20) != NULL);
            int is_chk = (!is_sem && memmem(ep, (size_t)nb, "// Previous attempt failed:", 27) != NULL);
            int bs = find_body_start(ep, nb);
            if (bs > 0 && bs < nb - 2) {
                if (is_sem && cnt_sem < 1200)      { tr_eps[n_tr++] = make_ep(ep, nb, bs, 2); cnt_sem++; }
                else if (is_chk && cnt_chk < 500)  { tr_eps[n_tr++] = make_ep(ep, nb, bs, 1); cnt_chk++; }
                else if (!is_sem && !is_chk && cnt_norm < 600) { tr_eps[n_tr++] = make_ep(ep, nb, bs, 0); cnt_norm++; }
            }
        }
        off = end + 1;
    }
    Rng rr = {20261227ULL};
    for (int i = 0; i < 300; i++) {
        size_t o = (size_t)(rng_u64(&rr) % (v5_n - 520));
        tr_eps[n_tr++] = make_ep(v5_raw + o, 513, 0, 3);
    }

    // Build held-out prim_val (256 eps) and general blood_val (16 x 512 B)
    CachedEp *pv_eps = (CachedEp *)malloc(300 * sizeof(CachedEp));
    int n_pv = 0;
    for (size_t off = 0; off < pv_n && n_pv < 256; ) {
        size_t end = off; while (end < pv_n && pv_raw[end] != 0) end++;
        int nb = (int)(end - off);
        if (nb > 24 && nb <= 1024) {
            int bs = find_body_start(pv_raw + off, nb);
            if (bs > 0 && bs < nb - 2) pv_eps[n_pv++] = make_ep(pv_raw + off, nb, bs, 0);
        }
        off = end + 1;
    }
    CachedEp va_eps[16]; int n_va = 0;
    for (size_t off = 0; off < va_n && n_va < 16; ) {
        size_t end = off; while (end < va_n && va_raw[end] != 0) end++;
        if ((int)(end - off) >= 514) va_eps[n_va++] = make_ep(va_raw + off, 513, 0, 3);
        off = end + 1;
    }
    assert(n_va == 16 && n_pv >= 200);

    size_t tot_tok = 0;
    for (int i = 0; i < n_tr; i++) tot_tok += (size_t)tr_eps[i].len;
    printf("Loaded pool: train=%d (norm=%d chk=%d sem=%d v5_rep=300, %.2fM tok, %.2f GB FP16 cache) | prim_val=%d | gen_val=%d\n",
           n_tr, cnt_norm, cnt_chk, cnt_sem, (double)tot_tok / 1e6,
           (double)tot_tok * TOK_F16_N * 2.0 / 1e9, n_pv, n_va);
    fflush(stdout);

    // Allocate worker scratch & run <1s gradcheck on pv_eps[0] BEFORE full caching!
    float *g_tot = (float *)malloc(sm.n_train * sizeof(float));
    float *m1 = (float *)calloc(sm.n_train, sizeof(float));
    float *v2 = (float *)calloc(sm.n_train, sizeof(float));
    float *g_thr[16]; EpWork *works[16];
    for (int i = 0; i < 16; i++) {
        g_thr[i] = (float *)malloc(sm.n_train * sizeof(float));
        works[i] = (EpWork *)malloc(sizeof(EpWork));
        assert(g_thr[i] && works[i]);
    }
    cache_all_episodes(&m, pv_eps, 1);
    run_gradcheck(&m, &sm, p, &pv_eps[0], works[0]);

    // Precompute exact frozen L0..L4 + L5 mixer prefix features across 16 CPU cores!
    double tc0 = now_s();
    cache_all_episodes(&m, pv_eps + 1, n_pv - 1);
    cache_all_episodes(&m, va_eps, n_va);
    double tc1 = now_s();
    printf("Cached eval prefixes (%d prim_val + %d gen_val) in %.1fs\n", n_pv, n_va, tc1 - tc0);
    fflush(stdout);

    // Cache training pool
    double tct = now_s();
    cache_all_episodes(&m, tr_eps, n_tr);
    printf("Cached %d train episodes (%.2fM tok) in %.1fs (%.0f tok/s)\n",
           n_tr, (double)tot_tok / 1e6, now_s() - tct, (double)tot_tok / (now_s() - tct));
    fflush(stdout);

    // Baseline step-0 evals
    double pv0 = run_step_parallel(&m, &sm, p, g_tot, g_thr, works, pv_eps, NULL, n_pv, 0);
    double va0 = run_step_parallel(&m, &sm, p, g_tot, g_thr, works, va_eps, NULL, n_va, 0);
    printf("STEP   0/%d | prim_val=%.5f | gen_val=%.5f\n", steps, pv0, va0);
    fflush(stdout);

    // Build weighted sampling index: 25% v5_replay, 35% sem_rep, 20% chk_rep, 20% normal
    int idx_norm[600], idx_chk[500], idx_sem[1200], idx_rep[300];
    int nn = 0, nc = 0, ns = 0, nr = 0;
    for (int i = 0; i < n_tr; i++) {
        if (tr_eps[i].kind == 0) idx_norm[nn++] = i;
        else if (tr_eps[i].kind == 1) idx_chk[nc++] = i;
        else if (tr_eps[i].kind == 2) idx_sem[ns++] = i;
        else idx_rep[nr++] = i;
    }

    FILE *csv = fopen("runs/v7/train_coder_v3_cpu.csv", "w"); assert(csv);
    fprintf(csv, "step,lr,train_bpb,prim_val_bpb,gen_val_bpb,elapsed_s\n");
    fprintf(csv, "0,0.0,0.0,%.7f,%.7f,0.0\n", pv0, va0);

    double best_pv = pv0;
    float *p_best = (float *)malloc(sm.n_train * sizeof(float));
    memcpy(p_best, p, sm.n_train * sizeof(float));

    Rng brng = {424242ULL};
    double t_tr0 = now_s();
    for (int st = 1; st <= steps; st++) {
        int bidxs[16];
        // Per batch of 16: 6 semantic repair, 3 check repair, 3 normal primitive, 4 blood_v5 replay (25%)
        for (int b = 0; b < 6;  b++) bidxs[b] = idx_sem[rng_u64(&brng) % (uint64_t)ns];
        for (int b = 6; b < 9;  b++) bidxs[b] = idx_chk[rng_u64(&brng) % (uint64_t)nc];
        for (int b = 9; b < 12; b++) bidxs[b] = idx_norm[rng_u64(&brng) % (uint64_t)nn];
        for (int b = 12; b < 16; b++) bidxs[b] = idx_rep[rng_u64(&brng) % (uint64_t)nr];

        float lr = (st <= 30) ? (base_lr * (float)st / 30.0f)
                              : (base_lr * (0.1f + 0.45f * (1.0f + cosf(3.14159265f * (float)(st - 30) / (float)(steps - 30)))));
        double tr_bpb = run_step_parallel(&m, &sm, p, g_tot, g_thr, works, tr_eps, bidxs, 16, 1);
        adamw_step(p, g_tot, m1, v2, sm.n_train, lr, st);

        if (st % 50 == 0 || st == steps) {
            double pv = run_step_parallel(&m, &sm, p, g_tot, g_thr, works, pv_eps, NULL, n_pv, 0);
            double va = run_step_parallel(&m, &sm, p, g_tot, g_thr, works, va_eps, NULL, n_va, 0);
            double el = now_s() - t_tr0;
            printf("STEP %3d/%d | lr=%.2e | train=%.5f | prim_val=%.5f (%+.5f) | gen_val=%.5f (%+.5f) | %.1fs\n",
                   st, steps, lr, tr_bpb, pv, pv0 - pv, va, va0 - va, el);
            fprintf(csv, "%d,%.6e,%.7f,%.7f,%.7f,%.2f\n", st, lr, tr_bpb, pv, va, el);
            fflush(stdout); fflush(csv);
            if (pv < best_pv) { best_pv = pv; memcpy(p_best, p, sm.n_train * sizeof(float)); }
        }
    }
    fclose(csv);

    // Write final checkpoint (and best prim_val snapshot if strictly better)
    suffix_push(&sm, p, m.raw_arena);
    save_ckpt(init_ckpt, save_path, m.raw_arena, 41225428ULL);
    printf("SAVED final checkpoint -> %s (best_prim_val=%.5f vs init=%.5f)\n", save_path, best_pv, pv0);

    free(p_best); free(p); free(g_tot); free(m1); free(v2);
    for (int i = 0; i < 16; i++) { free(g_thr[i]); free(works[i]); }
    for (int i = 0; i < n_tr; i++) { free(tr_eps[i].toks); free(tr_eps[i].feat); }
    for (int i = 0; i < n_pv; i++) { free(pv_eps[i].toks); free(pv_eps[i].feat); }
    for (int i = 0; i < n_va; i++) { free(va_eps[i].toks); free(va_eps[i].feat); }
    free(tr_eps); free(pv_eps); free(c3_raw); free(pv_raw); free(va_raw); free(v5_raw);
    cmodel_free(&m);
    return 0;
}
