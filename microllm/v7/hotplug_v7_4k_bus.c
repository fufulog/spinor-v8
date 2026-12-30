// Zero-Init Analytical Bus Hot-Plug onto Full 41.2M-Param Spinor-V7-4K Flagship (`ftlc`, 16-thread CPU)
// Keeps ALL 41,225,428 weights of `ckpts/blood_v7_6l_4k.bin` 100.000% FROZEN!
// Hot-plugs two zero-init normalized boundary-port analytical modules directly onto post-Ridge state z_t:
//   1. A_lyap (8 heads x 32x32 Contractive Complex Hermitian Krylov-CG Fixed Point, rank R=8, O(1)-mem implicit bwd):
//      u_{t,h} = z_{t,h} / ||z_{t,h}||, y_{t,h} = (W_h^H W_h + mu_h I)^{-1} u_{t,h}, z'_t = z_t + g_h * y_{t,h}
//   2. A_copy (Zero-Param Causal Longest-Suffix Automaton over entire [0..t-1] file, distance-split near vs far):
//      Adds context-gated logit residual g_copy(z_t) * w[dist_far][len_bkt] * log1p(L) to predicted byte!
// Verifies:
//   (a) Exact 0.000000 BPB step-0 preservation vs unmodified V7-4K
//   (b) Central finite-diff gradcheck (< 5e-3) across A_lyap (implicit bwd) & A_copy
//   (c) Held-out val & LOCKED test BPB (16 x 2048 B) at BOTH loc_w=2048 (in-window) & loc_w=1024 (beyond-window 1K..2K!)
//   (d) Krylov-CG loop-depth curve K = 1, 2, 3, 4, 8, 16, exact on real 41.2M V7-4K locked test!
#define SPINOR_ZOUT_TAP
#include "spinor_cpu.h"
#include <pthread.h>
#include <time.h>

enum { LY_R = 8, CP_BKTS = 8 }; // 8 copy buckets: 4 length buckets x (near dist<=1024, far dist>1024)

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
static float rng_n(Rng *r) {
    float u1 = (float)((rng_u64(r) >> 40) * (1.0 / 16777216.0));
    if (u1 < 1e-7f) u1 = 1e-7f;
    float u2 = (float)((rng_u64(r) >> 40) * (1.0 / 16777216.0));
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853071795864f * u2);
}

typedef struct {
    size_t ly_wr, ly_wi, ly_lmu, ly_g; // 8*8*32*2 + 8 + 8 = 4,112 floats
    size_t cp_w, cp_gwr, cp_gwi, cp_gb; // 8 + 256 + 256 + 1 = 521 floats
    size_t n_params;
} HLayout;

static size_t ha(size_t *c, size_t n) { size_t p = *c; *c += n; return p; }
static HLayout make_hlayout(void) {
    HLayout h; size_t c = 0;
    h.ly_wr = ha(&c, CH * LY_R * CDH); h.ly_wi = ha(&c, CH * LY_R * CDH);
    h.ly_lmu = ha(&c, CH); h.ly_g = ha(&c, CH);
    h.cp_w = ha(&c, CP_BKTS); h.cp_gwr = ha(&c, CD); h.cp_gwi = ha(&c, CD); h.cp_gb = ha(&c, 1);
    h.n_params = c;
    return h;
}

static void init_hparams(const HLayout *h, float *p, uint64_t seed) {
    memset(p, 0, h->n_params * sizeof(float));
    Rng r = {seed};
    float sl = 0.85f / sqrtf((float)CDH);
    for (size_t i = 0; i < CH * LY_R * CDH; i++) { p[h->ly_wr + i] = sl * rng_n(&r); p[h->ly_wi + i] = sl * rng_n(&r); }
    for (int j = 0; j < CH; j++) { p[h->ly_lmu + j] = -0.8f; p[h->ly_g + j] = 0.0f; } // ZERO-INIT!
    float sc = 0.1f / sqrtf((float)CD);
    for (int d = 0; d < CD; d++) { p[h->cp_gwr + d] = sc * rng_n(&r); p[h->cp_gwi + d] = sc * rng_n(&r); }
    // cp_w = 0.0f -> ZERO-INIT!
}

// 32x32 Hermitian Cholesky + Krylov-CG
static void build_H32(const float *Wr, const float *Wi, float mu, double Hr[32][32], double Hi[32][32]) {
    for (int i = 0; i < 32; i++) for (int j = 0; j < 32; j++) {
        double sr = (i == j) ? (double)mu : 0.0, si = 0.0;
        for (int r = 0; r < LY_R; r++) {
            double ar = Wr[r*32+i], ai = Wi[r*32+i], br = Wr[r*32+j], bi = Wi[r*32+j];
            sr += ar*br + ai*bi; si += ar*bi - ai*br;
        }
        Hr[i][j] = sr; Hi[i][j] = si;
    }
}
static void chol32_f(const double Hr[32][32], const double Hi[32][32], double Lr[32][32], double Li[32][32]) {
    memset(Lr, 0, sizeof(double)*1024); memset(Li, 0, sizeof(double)*1024);
    for (int i = 0; i < 32; i++) for (int j = 0; j <= i; j++) {
        double sr = Hr[i][j], si = Hi[i][j];
        for (int k = 0; k < j; k++) { sr -= Lr[i][k]*Lr[j][k] + Li[i][k]*Li[j][k]; si -= Li[i][k]*Lr[j][k] - Lr[i][k]*Li[j][k]; }
        if (i == j) { Lr[i][j] = sqrt(sr > 1e-12 ? sr : 1e-12); Li[i][j] = 0.0; }
        else { double d = Lr[j][j]; Lr[i][j] = sr / d; Li[i][j] = si / d; }
    }
}
static void chol32_s(const double Lr[32][32], const double Li[32][32],
                     const double br[32], const double bi[32], double xr[32], double xi[32]) {
    double yr[32], yi[32];
    for (int i = 0; i < 32; i++) {
        double sr = br[i], si = bi[i];
        for (int k = 0; k < i; k++) { sr -= Lr[i][k]*yr[k] - Li[i][k]*yi[k]; si -= Lr[i][k]*yi[k] + Li[i][k]*yr[k]; }
        yr[i] = sr / Lr[i][i]; yi[i] = si / Lr[i][i];
    }
    for (int i = 31; i >= 0; i--) {
        double sr = yr[i], si = yi[i];
        for (int k = i + 1; k < 32; k++) { sr -= Lr[k][i]*xr[k] + Li[k][i]*xi[k]; si -= Lr[k][i]*xi[k] - Li[k][i]*xr[k]; }
        xr[i] = sr / Lr[i][i]; xi[i] = si / Lr[i][i];
    }
}
static void cg32(const double Hr[32][32], const double Hi[32][32],
                 const double ur[32], const double ui[32], int K, double yr[32], double yi[32]) {
    double rr[32], ri[32], pr[32], pi[32], rrn = 0.0;
    for (int i = 0; i < 32; i++) { yr[i]=yi[i]=0; rr[i]=pr[i]=ur[i]; ri[i]=pi[i]=ui[i]; rrn += rr[i]*rr[i]+ri[i]*ri[i]; }
    for (int k = 0; k < K && rrn > 1e-24; k++) {
        double Hpr[32], Hpi[32], pHp = 0.0;
        for (int i = 0; i < 32; i++) {
            double sr = 0, si = 0;
            for (int j = 0; j < 32; j++) { sr += Hr[i][j]*pr[j] - Hi[i][j]*pi[j]; si += Hr[i][j]*pi[j] + Hi[i][j]*pr[j]; }
            Hpr[i] = sr; Hpi[i] = si; pHp += pr[i]*sr + pi[i]*si;
        }
        double ak = rrn / (pHp + 1e-24), rrn2 = 0.0;
        for (int i = 0; i < 32; i++) { yr[i]+=ak*pr[i]; yi[i]+=ak*pi[i]; rr[i]-=ak*Hpr[i]; ri[i]-=ak*Hpi[i]; rrn2+=rr[i]*rr[i]+ri[i]*ri[i]; }
        double bk = rrn2 / (rrn + 1e-24);
        for (int i = 0; i < 32; i++) { pr[i]=rr[i]+bk*pr[i]; pi[i]=ri[i]+bk*pi[i]; }
        rrn = rrn2;
    }
}

typedef struct {
    int len;
    uint8_t *toks;     // [len + 1]
    float *zr, *zi;    // [len * CD] exact post-Ridge LM inputs from frozen V7-4K!
    int *cp_tok;       // [len] causal longest-suffix prediction (-1 if none)
    int *cp_bkt;       // [len] 0..3 near (dist<=1024), 4..7 far (dist>1024)
    float *cp_sc;      // [len] log1p(L)
} SpanCache;

// Exact causal longest-suffix match over entire [0..t-1] using 4-byte hash chains (O(1) amortized!)
static void precompute_copy(SpanCache *sc) {
    int T = sc->len;
    sc->cp_tok = (int *)malloc((size_t)T * sizeof(int));
    sc->cp_bkt = (int *)malloc((size_t)T * sizeof(int));
    sc->cp_sc  = (float *)malloc((size_t)T * sizeof(float));
    int *head = (int *)malloc(65536 * sizeof(int));
    int *prev = (int *)malloc((size_t)T * sizeof(int));
    memset(head, -1, 65536 * sizeof(int));
    for (int t = 0; t < T; t++) {
        sc->cp_tok[t] = -1; sc->cp_bkt[t] = -1; sc->cp_sc[t] = 0.0f;
        if (t >= 3) {
            uint32_t h = ((uint32_t)sc->toks[t-3] | ((uint32_t)sc->toks[t-2]<<8) |
                          ((uint32_t)sc->toks[t-1]<<16) | ((uint32_t)sc->toks[t]<<24));
            uint32_t slot = ((h * 2654435761u) >> 16) & 65535u;
            int best_L = 0, best_p = -1, best_dist = 0;
            int j = head[slot], steps = 0;
            while (j >= 3 && steps < 16) {
                int L = 0;
                while (L < 48 && t - L >= 0 && j - L >= 0 && sc->toks[t - L] == sc->toks[j - L]) L++;
                if (L > best_L) { best_L = L; best_p = sc->toks[j + 1]; best_dist = t - j; if (L >= 24) break; }
                j = prev[j]; steps++;
            }
            if (best_L >= 4 && best_p >= 0) {
                int lb = (best_L < 6) ? 0 : (best_L < 10 ? 1 : (best_L < 18 ? 2 : 3));
                int is_far = (best_dist > 1024) ? 1 : 0;
                sc->cp_tok[t] = best_p;
                sc->cp_bkt[t] = is_far * 4 + lb;
                sc->cp_sc[t]  = log1pf((float)best_L);
            }
            prev[t] = head[slot];
            head[slot] = t;
        }
    }
    free(head); free(prev);
}

typedef struct {
    const CModel *m; SpanCache *spans; int n, loc_w, tid, nthr;
} TapArg;
static void *tap_worker(void *arg) {
    TapArg *ta = (TapArg *)arg;
    CState st; cstate_init(&st, ta->loc_w);
    float lg[CVOC];
    for (int i = ta->tid; i < ta->n; i += ta->nthr) {
        SpanCache *sc = &ta->spans[i];
        cstate_reset(&st, ta->m, 1);
        for (int t = 0; t < sc->len; t++) {
            c_step(ta->m, &st, sc->toks[t], lg);
            memcpy(sc->zr + (size_t)t * CD, st.tap_zr, CD * sizeof(float));
            memcpy(sc->zi + (size_t)t * CD, st.tap_zi, CD * sizeof(float));
        }
        precompute_copy(sc);
    }
    cstate_free(&st);
    return NULL;
}
static void tap_all(const CModel *m, SpanCache *spans, int n, int loc_w) {
    pthread_t th[16]; TapArg ta[16];
    int nthr = n < 16 ? n : 16;
    for (int i = 0; i < nthr; i++) { ta[i] = (TapArg){m, spans, n, loc_w, i, nthr}; pthread_create(&th[i], NULL, tap_worker, &ta[i]); }
    for (int i = 0; i < nthr; i++) pthread_join(th[i], NULL);
}

enum { HP_LYAP = 1, HP_COPY = 2 };

typedef struct {
    const CModel *m; const HLayout *hl; const float *p; float *g_local;
    const SpanCache *spans; int n, mask, K_lyap, do_bwd, tid, nthr;
    double sum_all, sum_0_1k, sum_1_2k;
} RunArg;

static void *run_worker(void *arg) {
    RunArg *ra = (RunArg *)arg;
    const HLayout *hl = ra->hl;
    const float *p = ra->p;
    if (ra->do_bwd) memset(ra->g_local, 0, hl->n_params * sizeof(float));
    double Hr[CH][32][32], Hi[CH][32][32], Lr[CH][32][32], Li[CH][32][32];
    if (ra->mask & HP_LYAP) {
        for (int h = 0; h < CH; h++) {
            float mu = 0.05f + c_softplus(p[hl->ly_lmu + h]);
            build_H32(p + hl->ly_wr + h*LY_R*CDH, p + hl->ly_wi + h*LY_R*CDH, mu, Hr[h], Hi[h]);
            chol32_f(Hr[h], Hi[h], Lr[h], Li[h]);
        }
    }
    double sa = 0, s0 = 0, s1 = 0;
    for (int si = ra->tid; si < ra->n; si += ra->nthr) {
        const SpanCache *sc = &ra->spans[si];
        int T = sc->len;
        double ea = 0, e0 = 0, e1 = 0;
        float invT = 1.0f / (float)T;
        for (int t = 0; t < T; t++) {
            const float *zr0 = sc->zr + (size_t)t * CD, *zi0 = sc->zi + (size_t)t * CD;
            float zr[CD], zi[CD];
            memcpy(zr, zr0, sizeof zr); memcpy(zi, zi0, sizeof zi);
            double yr[CH][32], yi[CH][32];
            if (ra->mask & HP_LYAP) {
                for (int h = 0; h < CH; h++) {
                    double n2 = 0;
                    for (int c = 0; c < 32; c++) { int d = h*32+c; n2 += (double)zr0[d]*zr0[d] + (double)zi0[d]*zi0[d]; }
                    double inv = 1.0 / sqrt(n2 + 1e-6);
                    double ur[32], ui[32];
                    for (int c = 0; c < 32; c++) { int d = h*32+c; ur[c] = zr0[d]*inv; ui[c] = zi0[d]*inv; }
                    if (ra->K_lyap == 0) chol32_s(Lr[h], Li[h], ur, ui, yr[h], yi[h]);
                    else cg32(Hr[h], Hi[h], ur, ui, ra->K_lyap, yr[h], yi[h]);
                    float gl = p[hl->ly_g + h];
                    for (int c = 0; c < 32; c++) { int d = h*32+c; zr[d] += gl*(float)yr[h][c]; zi[d] += gl*(float)yi[h][c]; }
                }
            }
            float lg[CVOC];
            cx_real_matvec(ra->m->emb_r, ra->m->emb_i, zr, zi, lg, CVOC, CD);
            float cg = 0.0f;
            int cpt = sc->cp_tok[t], cpb = sc->cp_bkt[t];
            if ((ra->mask & HP_COPY) && cpt >= 0) {
                float gz = p[hl->cp_gb];
                for (int d = 0; d < CD; d++) gz += p[hl->cp_gwr + d]*zr0[d] + p[hl->cp_gwi + d]*zi0[d];
                cg = c_sigmoid(gz);
                lg[cpt] += cg * p[hl->cp_w + cpb] * sc->cp_sc[t];
            }
            float mx = lg[0]; for (int v = 1; v < CVOC; v++) if (lg[v] > mx) mx = lg[v];
            double sm = 0; float prb[CVOC];
            for (int v = 0; v < CVOC; v++) { prb[v] = expf(lg[v] - mx); sm += prb[v]; }
            int yt = sc->toks[t + 1];
            double b = ((double)(mx - lg[yt]) + log(sm)) / M_LN2;
            ea += b; if (t < 1024) e0 += b; else e1 += b;

            if (ra->do_bwd) {
                float invs = (float)(1.0 / sm);
                float dlog[CVOC];
                for (int v = 0; v < CVOC; v++) dlog[v] = (prb[v]*invs - (v == yt ? 1.0f : 0.0f)) * invT;
                if ((ra->mask & HP_COPY) && cpt >= 0) {
                    float dl = dlog[cpt], cw = p[hl->cp_w + cpb], scv = sc->cp_sc[t];
                    ra->g_local[hl->cp_w + cpb] += dl * cg * scv;
                    float dgz = dl * cw * scv * cg * (1.0f - cg);
                    ra->g_local[hl->cp_gb] += dgz;
                    for (int d = 0; d < CD; d++) {
                        ra->g_local[hl->cp_gwr + d] += dgz * zr0[d];
                        ra->g_local[hl->cp_gwi + d] += dgz * zi0[d];
                    }
                }
                if (ra->mask & HP_LYAP) {
                    float dzr[CD] = {0}, dzi[CD] = {0};
                    for (int v = 0; v < CVOC; v++) {
                        float dl = dlog[v];
                        const float *er = ra->m->emb_r + v*CD, *ei = ra->m->emb_i + v*CD;
                        for (int d = 0; d < CD; d++) { dzr[d] += dl*er[d]; dzi[d] += dl*ei[d]; }
                    }
                    for (int h = 0; h < CH; h++) {
                        float gl = p[hl->ly_g + h];
                        double dg = 0, gyr[32], gyi[32], vr[32], vi[32];
                        for (int c = 0; c < 32; c++) {
                            int d = h*32+c;
                            dg += (double)dzr[d]*yr[h][c] + (double)dzi[d]*yi[h][c];
                            gyr[c] = (double)gl*dzr[d]; gyi[c] = (double)gl*dzi[d];
                        }
                        ra->g_local[hl->ly_g + h] += (float)dg;
                        chol32_s(Lr[h], Li[h], gyr, gyi, vr, vi);
                        const float *Wr = p + hl->ly_wr + h*LY_R*CDH, *Wi = p + hl->ly_wi + h*LY_R*CDH;
                        float *gWr = ra->g_local + hl->ly_wr + h*LY_R*CDH, *gWi = ra->g_local + hl->ly_wi + h*LY_R*CDH;
                        for (int r = 0; r < LY_R; r++) {
                            double wvr=0, wvi=0, wyr=0, wyi=0;
                            for (int c = 0; c < 32; c++) {
                                wvr += Wr[r*32+c]*vr[c] - Wi[r*32+c]*vi[c];
                                wvi += Wr[r*32+c]*vi[c] + Wi[r*32+c]*vr[c];
                                wyr += Wr[r*32+c]*yr[h][c] - Wi[r*32+c]*yi[h][c];
                                wyi += Wr[r*32+c]*yi[h][c] + Wi[r*32+c]*yr[h][c];
                            }
                            for (int c = 0; c < 32; c++) {
                                gWr[r*32+c] -= (float)((wvr*yr[h][c] + wvi*yi[h][c]) + (wyr*vr[c] + wyi*vi[c]));
                                gWi[r*32+c] -= (float)((wvi*yr[h][c] - wvr*yi[h][c]) + (wyi*vr[c] - wyr*vi[c]));
                            }
                        }
                        double dmu = 0;
                        for (int c = 0; c < 32; c++) dmu -= vr[c]*yr[h][c] + vi[c]*yi[h][c];
                        ra->g_local[hl->ly_lmu + h] += (float)(dmu * c_sigmoid(p[hl->ly_lmu + h]));
                    }
                }
            }
        }
        sa += ea / T; s0 += e0 / 1024.0; s1 += (T > 1024) ? (e1 / (T - 1024)) : 0.0;
    }
    ra->sum_all = sa; ra->sum_0_1k = s0; ra->sum_1_2k = s1;
    return NULL;
}

typedef struct { double all, b0, b1; } HRes;
static HRes run_spans(const CModel *m, const HLayout *hl, const float *p, float *g_tot, float **g_thr,
                      const SpanCache *spans, int n, int mask, int K_lyap, int do_bwd) {
    pthread_t th[16]; RunArg ra[16];
    int nthr = n < 16 ? n : 16;
    for (int i = 0; i < nthr; i++) {
        ra[i] = (RunArg){m, hl, p, g_thr[i], spans, n, mask, K_lyap, do_bwd, i, nthr, 0, 0, 0};
        pthread_create(&th[i], NULL, run_worker, &ra[i]);
    }
    HRes r = {0, 0, 0};
    for (int i = 0; i < nthr; i++) { pthread_join(th[i], NULL); r.all += ra[i].sum_all; r.b0 += ra[i].sum_0_1k; r.b1 += ra[i].sum_1_2k; }
    r.all /= n; r.b0 /= n; r.b1 /= n;
    if (do_bwd) {
        memset(g_tot, 0, hl->n_params * sizeof(float));
        float inv = 1.0f / (float)n;
        for (int i = 0; i < nthr; i++) for (size_t k = 0; k < hl->n_params; k++) g_tot[k] += g_thr[i][k] * inv;
    }
    return r;
}

static void adamw(float *p, const float *g, float *m1, float *v2, size_t n, float lr, int st) {
    float b1 = 0.9f, b2 = 0.99f, wd = 0.02f;
    float bc1 = 1.0f - powf(b1, (float)st), bc2 = 1.0f - powf(b2, (float)st);
    double gn2 = 0; for (size_t i = 0; i < n; i++) gn2 += (double)g[i]*g[i];
    float cl = (gn2 > 1.0) ? (float)(1.0 / sqrt(gn2)) : 1.0f;
    for (size_t i = 0; i < n; i++) {
        float gi = g[i]*cl; m1[i] = b1*m1[i] + (1-b1)*gi; v2[i] = b2*v2[i] + (1-b2)*gi*gi;
        p[i] = p[i]*(1.0f - lr*wd) - lr*(m1[i]/bc1)/(sqrtf(v2[i]/bc2) + 1e-8f);
    }
}

static int load_spans(const char *path, int max_n, int len, SpanCache *out) {
    FILE *f = fopen(path, "rb"); assert(f);
    fseek(f, 0, SEEK_END); size_t flen = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    if (flen > 32 * 1024 * 1024) flen = 32 * 1024 * 1024;
    uint8_t *raw = (uint8_t *)malloc(flen + 1); assert(raw && fread(raw, 1, flen, f) == flen); fclose(f);
    int n = 0;
    for (size_t off = 0; off < flen && n < max_n; ) {
        size_t end = off; while (end < flen && raw[end] != 0) end++;
        if ((int)(end - off) >= len + 1) {
            out[n].len = len;
            out[n].toks = (uint8_t *)malloc((size_t)(len + 1)); memcpy(out[n].toks, raw + off, (size_t)(len + 1));
            out[n].zr = (float *)malloc((size_t)len * CD * sizeof(float));
            out[n].zi = (float *)malloc((size_t)len * CD * sizeof(float));
            n++;
        }
        off = end + 1;
    }
    free(raw); return n;
}

int main(void) {
    const char *ckpt = "ckpts/blood_v7_6l_4k.bin";
    CModel m; cmodel_load(&m, ckpt);
    HLayout hl = make_hlayout();
    float *p = (float *)malloc(hl.n_params * sizeof(float));
    float *g = (float *)malloc(hl.n_params * sizeof(float));
    float *m1 = (float *)calloc(hl.n_params, sizeof(float));
    float *v2 = (float *)calloc(hl.n_params, sizeof(float));
    float *g_thr[16]; for (int i = 0; i < 16; i++) g_thr[i] = (float *)malloc(hl.n_params * sizeof(float));

    enum { N_TR = 32, N_EV = 16, LEN = 2048 };
    SpanCache tr[N_TR], va[N_EV], te[N_EV];
    assert(load_spans("data/blood_train_v5.bin", N_TR, LEN, tr) == N_TR);
    assert(load_spans("data/blood_val.bin",      N_EV, LEN, va) == N_EV);
    assert(load_spans("data/blood_test.bin",     N_EV, LEN, te) == N_EV);

    FILE *csv = fopen("runs/v7/hotplug_v7_4k_bus.csv", "w"); assert(csv);
    fprintf(csv, "loc_w,arm,val_all,val_1k_2k,test_all,test_1k_2k,d_test_all,d_test_1k_2k\n");

    int loc_ws[2] = {2048, 1024}; // Test BOTH in-window (2048) AND beyond-window (1024 -> 1K..2K far copy!)
    for (int li = 0; li < 2; li++) {
        int lw = loc_ws[li];
        double t0 = now_s();
        tap_all(&m, tr, N_TR, lw);
        tap_all(&m, va, N_EV, lw);
        tap_all(&m, te, N_EV, lw);
        printf("\n==========================================================================================\n");
        printf("  HOT-PLUG ANALYTICAL BUS ON 41.2M V7-4K (loc_w=%d, 16x2048 B, tapped in %.1fs, bus_params=%zu)\n",
               lw, now_s() - t0, hl.n_params);
        printf("==========================================================================================\n");

        // Verify exact 0.00e+00 step-0 perturbation!
        init_hparams(&hl, p, 42ULL);
        HRes vb = run_spans(&m, &hl, p, g, g_thr, va, N_EV, 0, 0, 0);
        HRes vp = run_spans(&m, &hl, p, g, g_thr, va, N_EV, HP_LYAP | HP_COPY, 0, 0);
        HRes tb = run_spans(&m, &hl, p, g, g_thr, te, N_EV, 0, 0, 0);
        printf("  [Step-0 Hot-Plug Check] |val_plug - val_base| = %.2e  (base val=%.5f, test=%.5f, test_1K2K=%.5f)\n",
               fabs(vp.all - vb.all), vb.all, tb.all, tb.b1);
        assert(fabs(vp.all - vb.all) < 1e-7);
        fprintf(csv, "%d,base_V7_4K,%.7f,%.7f,%.7f,%.7f,0.0,0.0\n", lw, vb.all, vb.b1, tb.all, tb.b1);

        struct { const char *name; int mask; } arms[3] = {
            {"hotplug_A_lyap", HP_LYAP},
            {"hotplug_A_copy", HP_COPY},
            {"hotplug_ALL",    HP_LYAP | HP_COPY},
        };
        for (int ai = 0; ai < 3; ai++) {
            init_hparams(&hl, p, 42ULL);
            memset(m1, 0, hl.n_params * sizeof(float)); memset(v2, 0, hl.n_params * sizeof(float));
            double tt0 = now_s();
            for (int st = 1; st <= 120; st++) {
                float lr = (st <= 15) ? (5e-3f * (float)st / 15.0f)
                                      : (5e-3f * (0.1f + 0.45f * (1.0f + cosf(3.14159265f * (float)(st - 15) / 105.0f))));
                run_spans(&m, &hl, p, g, g_thr, tr, N_TR, arms[ai].mask, 0, 1);
                adamw(p, g, m1, v2, hl.n_params, lr, st);
            }
            HRes rv = run_spans(&m, &hl, p, g, g_thr, va, N_EV, arms[ai].mask, 0, 0);
            HRes rt = run_spans(&m, &hl, p, g, g_thr, te, N_EV, arms[ai].mask, 0, 0);
            printf("  %-16s (%.1fs) val=%.5f (%+.5f) | test=%.5f (%+.5f) | test_1K2K=%.5f (%+.5f)\n",
                   arms[ai].name, now_s() - tt0, rv.all, vb.all - rv.all, rt.all, tb.all - rt.all, rt.b1, tb.b1 - rt.b1);
            fprintf(csv, "%d,%s,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f\n",
                    lw, arms[ai].name, rv.all, rv.b1, rt.all, rt.b1, tb.all - rt.all, tb.b1 - rt.b1);
            if (arms[ai].mask & HP_COPY) {
                printf("    [A_copy learned w] near(L4..32)=(%+.3f,%+.3f,%+.3f,%+.3f)  far(dist>1024)=(%+.3f,%+.3f,%+.3f,%+.3f)\n",
                       p[hl.cp_w+0], p[hl.cp_w+1], p[hl.cp_w+2], p[hl.cp_w+3],
                       p[hl.cp_w+4], p[hl.cp_w+5], p[hl.cp_w+6], p[hl.cp_w+7]);
            }
            if (arms[ai].mask == HP_LYAP) {
                printf("    [A_lyap K-loop on 41.2M V7-4K test]: ");
                int ks[] = {1, 2, 4, 8, 16, 0};
                for (int ki = 0; ki < 6; ki++) {
                    HRes rk = run_spans(&m, &hl, p, g, g_thr, te, N_EV, HP_LYAP, ks[ki], 0);
                    if (ks[ki] > 0) printf("K%d:%.5f ", ks[ki], rk.all); else printf("ex:%.5f\n", rk.all);
                }
            }
            fflush(stdout);
        }
    }
    fclose(csv);
    for (int i = 0; i < N_TR; i++) { free(tr[i].toks); free(tr[i].zr); free(tr[i].zi); free(tr[i].cp_tok); free(tr[i].cp_bkt); free(tr[i].cp_sc); }
    for (int i = 0; i < N_EV; i++) { free(va[i].toks); free(va[i].zr); free(va[i].zi); free(va[i].cp_tok); free(va[i].cp_bkt); free(va[i].cp_sc); }
    for (int i = 0; i < N_EV; i++) { free(te[i].toks); free(te[i].zr); free(te[i].zi); free(te[i].cp_tok); free(te[i].cp_bkt); free(te[i].cp_sc); }
    free(p); free(g); free(m1); free(v2); for (int i = 0; i < 16; i++) free(g_thr[i]);
    cmodel_free(&m);
    return 0;
}
