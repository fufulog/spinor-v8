// Strictly causal evaluation of Zero-Parameter Online Shard Trust Gating
// (Sandwich Empirical-Bayes Stein in embedding space + Dual Woodbury collapse
//  + exact Bayesian Model Averaging over next-byte NLL) vs unscreened live/shard.
// Zero free hyperparameters. Compile with Makefile; run on val first, lock before test.
#include "shared.h"
#include "../fast/v6_engine.h"
#include "../fast/v6_shard.h"
#include "woodbury_merge.h"

enum { PREFIX = 2048, NEXT = 2048, NCH = NEXT / 16, MAX_DOCS = 512 };

typedef struct { int id; const uint8_t *p; size_t len; char pkg[64]; } DocInfo;

static void extract_pkg(const uint8_t *p, size_t len, char out[64]) {
    size_t n = len < 256 ? len : 256;
    const char *s = (const char *)p;
    for (size_t i = 0; i + 10 < n; i++) {
        if (!memcmp(s + i, "namespace ", 10) && (i == 0 || s[i - 1] == '\n')) {
            size_t j = i + 10, k = 0;
            while (j < n && k < 62 && s[j] != '\n' && s[j] != '\r' && s[j] != ' ' && s[j] != ';')
                out[k++] = s[j++];
            out[k] = 0;
            if (k > 0) return;
        }
    }
    strcpy(out, "_none_");
}

static uint64_t rng_st = 0x517cc1b727220a95ULL;
static uint64_t rng64(void) {
    uint64_t x = rng_st; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rng_st = x;
    return x * 0x2545F4914F6CDD1DULL;
}
static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static void boot_delta(const double *d, int n, double *mean, double *lo, double *hi, int *wins) {
    double s = 0; int w = 0;
    for (int i = 0; i < n; i++) { s += d[i]; if (d[i] > 0) w++; }
    *mean = s / n; *wins = w;
    enum { B = 20000 };
    static double vals[B];
    rng_st = 0x517cc1b727220a95ULL;
    for (int b = 0; b < B; b++) {
        double bs = 0;
        for (int i = 0; i < n; i++) bs += d[rng64() % (uint64_t)n];
        vals[b] = bs / n;
    }
    qsort(vals, B, sizeof *vals, cmp_d);
    *lo = vals[(int)(0.025 * B)];
    *hi = vals[(int)(0.975 * B)];
}

// Exact FP16-rounded chunk-16 CPU Sherman-Morrison RLS matching v6_memory.
static void rls_init_mem(VMemory *m, const double lam[VH], const WbMat *A0_opt) {
    for (int h = 0; h < VH; h++) {
        double il = 1.0 / lam[h];
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++) {
                WbC64 pv = (i == j) ? (WbC64){il, 0.0} : (WbC64){0.0, 0.0};
                WbC64 av = A0_opt ? A0_opt[h].a[i][j] : (WbC64){0.0, 0.0};
                m->P[h][i * 32 + j] = wb_pack(pv);
                m->A[h][i * 32 + j] = wb_pack(av);
            }
    }
}

static void rls_predict_head(const VMemory *m, int h, const float pr[32], const float pi[32],
                             float yr[32], float yi[32]) {
    for (int r = 0; r < 32; r++) {
        float sr = 0.0f, si = 0.0f;
        const VP *row = &m->A[h][r * 32];
        for (int c = 0; c < 32; c++) {
            _Float16 f[2]; memcpy(f, &row[c], 4);
            float ar = (float)f[0], ai = (float)f[1];
            sr += ar * pr[c] - ai * pi[c];
            si += ar * pi[c] + ai * pr[c];
        }
        yr[r] = sr; yi[r] = si;
    }
}

static void rls_update_chunk16(VMemory *m, const VC keys[16][VD], const uint8_t next_tok[16],
                               const float *emb_r, const float *emb_i) {
    for (int h = 0; h < VH; h++) {
        float Pr[32][32], Pi[32][32], Ar[32][32], Ai[32][32];
        for (int r = 0; r < 32; r++)
            for (int c = 0; c < 32; c++) {
                _Float16 fp[2], fa[2];
                memcpy(fp, &m->P[h][r * 32 + c], 4);
                memcpy(fa, &m->A[h][r * 32 + c], 4);
                Pr[r][c] = (float)fp[0]; Pi[r][c] = (float)fp[1];
                Ar[r][c] = (float)fa[0]; Ai[r][c] = (float)fa[1];
            }
        for (int t = 0; t < 16; t++) {
            float pr[32], pi[32], ur[32], ui[32], vr[32], vi[32];
            for (int c = 0; c < 32; c++) {
                pr[c] = keys[t][h * 32 + c].x;
                pi[c] = keys[t][h * 32 + c].y;
            }
            float d = 1.0f;
            for (int r = 0; r < 32; r++) {
                float zur = 0.0f, zui = 0.0f, zvr = 0.0f, zvi = 0.0f;
                for (int c = 0; c < 32; c++) {
                    zur += Pr[r][c] * pr[c] - Pi[r][c] * pi[c];
                    zui += Pr[r][c] * pi[c] + Pi[r][c] * pr[c];
                    zvr += Ar[r][c] * pr[c] - Ai[r][c] * pi[c];
                    zvi += Ar[r][c] * pi[c] + Ai[r][c] * pr[c];
                }
                ur[r] = zur; ui[r] = zui; vr[r] = zvr; vi[r] = zvi;
                d += pr[r] * zur + pi[r] * zui;
            }
            float inv = 1.0f / d;
            int tok = next_tok[t];
            for (int r = 0; r < 32; r++) {
                float er = emb_r[tok * VD + h * 32 + r] - vr[r];
                float ei = emb_i[tok * VD + h * 32 + r] - vi[r];
                float ar = -ur[r] * inv, ai = -ui[r] * inv;
                float br = er * inv, bi = ei * inv;
                for (int c = 0; c < 32; c++) {
                    // outer(a, u^H): a * conj(u)
                    float uc_r = ur[c], uc_i = -ui[c];
                    Pr[r][c] += ar * uc_r - ai * uc_i;
                    Pi[r][c] += ar * uc_i + ai * uc_r;
                    Ar[r][c] += br * uc_r - bi * uc_i;
                    Ai[r][c] += br * uc_i + bi * uc_r;
                }
            }
        }
        for (int r = 0; r < 32; r++)
            for (int c = 0; c < 32; c++) {
                m->P[h][r * 32 + c] = wb_pack((WbC64){Pr[r][c], Pi[r][c]});
                m->A[h][r * 32 + c] = wb_pack((WbC64){Ar[r][c], Ai[r][c]});
            }
    }
}

typedef struct { double S, Q, SS, SQ, QQ; int n; } SteinGate;

static double stein_weight(const SteinGate *g) {
    if (g->n < 4 || g->Q <= 1e-18 || g->S <= 0.0) return 0.0;
    double w_hat = g->S / g->Q;
    double rss = g->SS - 2.0 * w_hat * g->SQ + w_hat * w_hat * g->QQ;
    if (rss < 0.0) rss = 0.0;
    double var_w = (rss * ((double)g->n / (double)(g->n - 1))) / (g->Q * g->Q);
    double shrink = 1.0 - var_w / (w_hat * w_hat);
    if (shrink <= 0.0) return 0.0;
    double w = w_hat * shrink;
    return w > 1.0 ? 1.0 : w;
}

static void extract_backbone(VEngine *e, const uint8_t *p, VC psi[NEXT][VD], VC keys[NEXT][VD]) {
    vreset(e, 0);
    int tok[VT];
    for (int c = 0; c < NCH; c++) {
        for (int i = 0; i < VT; i++) tok[i] = p[c * VT + i];
        vrun(e, tok, VT, NULL, NULL);
        vout(e, psi[c * VT], VB(e, psi), VT * VD * sizeof(VC));
        // s->pos has just advanced by VT; chunk keys occupy slots ((c*VT)&63) .. +15
        int slot = (c * VT) & 63;
        vout(e, keys[c * VT], VS_PTR(e, key) + (size_t)slot * VD * sizeof(VC), VT * VD * sizeof(VC));
    }
}

// Compute exact 256-way logits on GPU via Model LM head (FP16-rounded x, matching v6_stream).
static void score_from_xy(Model *m, Workspace *w, const float *xr, const float *xi,
                          const uint8_t *targets, float *logits_out, double *bits_out, double *f256_out) {
    static float hr[NEXT * VD], hi[NEXT * VD];
    for (int i = 0; i < NEXT * VD; i++) {
        hr[i] = (float)(_Float16)xr[i];
        hi[i] = (float)(_Float16)xi[i];
    }
    CU_CHK(G.cuMemcpyHtoD(w->fn_r, hr, NEXT * VD * sizeof(float)));
    CU_CHK(G.cuMemcpyHtoD(w->fn_i, hi, NEXT * VD * sizeof(float)));
    head_out(m, w, NEXT, w->fn_r, w->fn_i);
    CU_CHK(G.cuMemcpyDtoH(logits_out, w->logits, (size_t)NEXT * 256 * sizeof(float)));
    double bits = 0.0, f256 = 0.0;
    for (int t = 0; t < NEXT; t++) {
        const float *lg = logits_out + t * 256;
        float mx = lg[0];
        for (int v = 1; v < 256; v++) if (lg[v] > mx) mx = lg[v];
        double s = 0.0;
        for (int v = 0; v < 256; v++) s += exp((double)(lg[v] - mx));
        double b = ((double)(mx - lg[targets[t]]) + log(s)) / LN2;
        bits += b;
        if (t < 256) f256 += b;
    }
    *bits_out = bits;
    *f256_out = f256;
}

// Exact causal Bayesian Model Averaging over logits of live (H0) and shd_live (H1)
// updated strictly at chunk-16 boundaries (or per-token causally!).
// Per-token causal BMA: p_mix(y_t) = (1 - w_t) p0(y_t) + w_t p1(y_t),
// then posterior updates via Bayes rule using y_t. Guaranteed <= 1 bit total regret!
static void eval_causal_bma(const float *lg0, const float *lg1, const uint8_t *targets,
                            int chunk_sync, double *bits_out, double *f256_out, double *w_avg_out) {
    double log_bf = 0.0; // log(P(y<t | H1) / P(y<t | H0)) in nats; equal prior => 0
    double bits = 0.0, f256 = 0.0, w_sum = 0.0;
    double chunk_delta = 0.0;
    for (int t = 0; t < NEXT; t++) {
        if (chunk_sync && (t & 15) == 0 && t > 0) { log_bf += chunk_delta; chunk_delta = 0.0; }
        double w = 1.0 / (1.0 + exp(-fmax(-40.0, fmin(40.0, log_bf))));
        w_sum += w;
        const float *a = lg0 + t * 256, *b = lg1 + t * 256;
        float ma = a[0], mb = b[0];
        for (int v = 1; v < 256; v++) { if (a[v] > ma) ma = a[v]; if (b[v] > mb) mb = b[v]; }
        double sa = 0.0, sb = 0.0;
        for (int v = 0; v < 256; v++) { sa += exp((double)(a[v] - ma)); sb += exp((double)(b[v] - mb)); }
        double lp0 = (double)(a[targets[t]] - ma) - log(sa);
        double lp1 = (double)(b[targets[t]] - mb) - log(sb);
        // log((1-w)*exp(lp0) + w*exp(lp1)) stably
        double t0 = log(fmax(1e-30, 1.0 - w)) + lp0;
        double t1 = log(fmax(1e-30, w)) + lp1;
        double mx = fmax(t0, t1);
        double lpm = mx + log(exp(t0 - mx) + exp(t1 - mx));
        double bt = -lpm / LN2;
        bits += bt;
        if (t < 256) f256 += bt;
        if (chunk_sync) chunk_delta += (lp1 - lp0);
        else log_bf += (lp1 - lp0);
    }
    *bits_out = bits;
    *f256_out = f256;
    *w_avg_out = w_sum / NEXT;
}

typedef struct {
    double bits[7], f256[7]; // 0:prior_only, 1:live, 2:shd_live, 3:stein_pool, 4:stein_head, 5:stein_wb, 6:nll_bma
    double w_pool, w_head, w_bma;
} TrustRes;

static TrustRes eval_one_shard(Model *m, Workspace *w, const VC psi[NEXT][VD], const VC keys[NEXT][VD],
                               const uint8_t *targets, const VMemory *shard_init,
                               const double lam[VH], const float alpha[VH], const WbMat *A0_opt,
                               const float *emb_r, const float *emb_i) {
    static float xr[6][NEXT * VD], xi[6][NEXT * VD];
    static float lg_live[NEXT * 256], lg_shd[NEXT * 256], lg_tmp[NEXT * 256];
    VMemory mem_prior, mem_cur, mem_shd, mem_wb;
    rls_init_mem(&mem_prior, lam, A0_opt);
    mem_cur = mem_prior;
    mem_shd = *shard_init;

    SteinGate g_pool = {0}, g_head[VH] = {{0}};
    double w_pool_sum = 0.0, w_head_sum = 0.0;

    for (int c = 0; c < NCH; c++) {
        double wp = stein_weight(&g_pool);
        w_pool_sum += wp;
        double wh[VH];
        for (int h = 0; h < VH; h++) { wh[h] = stein_weight(&g_head[h]); w_head_sum += wh[h]; }
        // Single-64KiB-state Dual Woodbury merge using strictly causal Stein weight wp
        if (wp <= 1e-12) mem_wb = mem_cur;
        else if (wp >= 1.0 - 1e-12) mem_wb = mem_shd;
        else assert(wb_merge_memory_prior(&mem_cur, shard_init, 1.0, wp, lam, A0_opt, &mem_wb));

        for (int k = 0; k < 16; k++) {
            int t = c * 16 + k;
            double s_tok = 0.0, q_tok = 0.0;
            for (int h = 0; h < VH; h++) {
                float pr[32], pi[32];
                for (int j = 0; j < 32; j++) {
                    pr[j] = keys[t][h * 32 + j].x;
                    pi[j] = keys[t][h * 32 + j].y;
                }
                float y0r[32], y0i[32], ycr[32], yci[32], ysr[32], ysi[32], ywr[32], ywi[32];
                rls_predict_head(&mem_prior, h, pr, pi, y0r, y0i);
                rls_predict_head(&mem_cur,   h, pr, pi, ycr, yci);
                rls_predict_head(&mem_shd,   h, pr, pi, ysr, ysi);
                rls_predict_head(&mem_wb,    h, pr, pi, ywr, ywi);
                float a = alpha[h];
                int tok = targets[t];
                double sh = 0.0, qh = 0.0;
                for (int j = 0; j < 32; j++) {
                    int idx = t * VD + h * 32 + j;
                    float br = psi[t][h * 32 + j].x, bi = psi[t][h * 32 + j].y;
                    xr[0][idx] = br + a * y0r[j]; xi[0][idx] = bi + a * y0i[j];
                    xr[1][idx] = br + a * ycr[j]; xi[1][idx] = bi + a * yci[j];
                    xr[2][idx] = br + a * ysr[j]; xi[2][idx] = bi + a * ysi[j];
                    float ypr = (float)((1.0 - wp) * ycr[j] + wp * ysr[j]);
                    float ypi = (float)((1.0 - wp) * yci[j] + wp * ysi[j]);
                    xr[3][idx] = br + a * ypr; xi[3][idx] = bi + a * ypi;
                    float yhr = (float)((1.0 - wh[h]) * ycr[j] + wh[h] * ysr[j]);
                    float yhi = (float)((1.0 - wh[h]) * yci[j] + wh[h] * ysi[j]);
                    xr[4][idx] = br + a * yhr; xi[4][idx] = bi + a * yhi;
                    xr[5][idx] = br + a * ywr[j]; xi[5][idx] = bi + a * ywi[j];

                    // Strictly causal post-prediction Stein observation using true target embedding
                    double er = (double)emb_r[tok * VD + h * 32 + j] - (double)ycr[j];
                    double ei = (double)emb_i[tok * VD + h * 32 + j] - (double)yci[j];
                    double dr = (double)ysr[j] - (double)ycr[j];
                    double di = (double)ysi[j] - (double)yci[j];
                    sh += er * dr + ei * di;
                    qh += dr * dr + di * di;
                }
                g_head[h].S += sh; g_head[h].Q += qh;
                g_head[h].SS += sh * sh; g_head[h].SQ += sh * qh; g_head[h].QQ += qh * qh;
                g_head[h].n++;
                double a2 = (double)a * (double)a;
                s_tok += a2 * sh; q_tok += a2 * qh;
            }
            g_pool.S += s_tok; g_pool.Q += q_tok;
            g_pool.SS += s_tok * s_tok; g_pool.SQ += s_tok * q_tok; g_pool.QQ += q_tok * q_tok;
            g_pool.n++;
        }
        // Commit chunk c to both cur and shd
        rls_update_chunk16(&mem_cur, &keys[c * 16], &targets[c * 16], emb_r, emb_i);
        rls_update_chunk16(&mem_shd, &keys[c * 16], &targets[c * 16], emb_r, emb_i);
    }

    TrustRes res = {0};
    score_from_xy(m, w, xr[0], xi[0], targets, lg_tmp,  &res.bits[0], &res.f256[0]);
    score_from_xy(m, w, xr[1], xi[1], targets, lg_live, &res.bits[1], &res.f256[1]);
    score_from_xy(m, w, xr[2], xi[2], targets, lg_shd,  &res.bits[2], &res.f256[2]);
    score_from_xy(m, w, xr[3], xi[3], targets, lg_tmp,  &res.bits[3], &res.f256[3]);
    score_from_xy(m, w, xr[4], xi[4], targets, lg_tmp,  &res.bits[4], &res.f256[4]);
    score_from_xy(m, w, xr[5], xi[5], targets, lg_tmp,  &res.bits[5], &res.f256[5]);
    eval_causal_bma(lg_live, lg_shd, targets, 0, &res.bits[6], &res.f256[6], &res.w_bma);
    res.w_pool = w_pool_sum / NCH;
    res.w_head = w_head_sum / (NCH * VH);
    return res;
}

static void summarize_regime(const char *title, int n, double bpb[7][MAX_DOCS],
                             double f256[7][MAX_DOCS], double wp, double wh, double wb) {
    const char *names[7] = {"prior_only", "live", "shd_live", "stein_pool", "stein_head", "stein_wb", "nll_bma"};
    printf("\n=== %s (%d files; avg w: pool=%.3f head=%.3f bma=%.3f) ===\n", title, n, wp / n, wh / n, wb / n);
    for (int k = 0; k < 7; k++) {
        double sb = 0, sf = 0;
        for (int i = 0; i < n; i++) { sb += bpb[k][i]; sf += f256[k][i]; }
        if (k == 1) {
            printf("  %-12s  bpb=%.7f  first256=%.7f  (ref live)\n", names[k], sb / n, sf / n);
        } else {
            double d[MAX_DOCS];
            for (int i = 0; i < n; i++) d[i] = bpb[1][i] - bpb[k][i]; // positive => beats live
            double mn, lo, hi; int w;
            boot_delta(d, n, &mn, &lo, &hi, &w);
            printf("  %-12s  bpb=%.7f  first256=%.7f  vs_live=%+.7f [%+.7f, %+.7f] wins=%d/%d\n",
                   names[k], sb / n, sf / n, mn, lo, hi, w, n);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: trust_shards cold|pkg CHECKPOINT val|test OUT.csv [limit=64]\n");
        return 1;
    }
    int is_cold = !strcmp(argv[1], "cold"), is_pkg = !strcmp(argv[1], "pkg");
    if (!is_cold && !is_pkg) { fprintf(stderr, "Mode must be cold or pkg\n"); return 1; }
    int limit = argc > 5 ? atoi(argv[5]) : (is_cold ? 64 : 256);

    Hash6 model_hash; filehash6(argv[2], model_hash);
    init_driver();
    Model m; from_ckpt(&m, argv[2]); assert(m.cfg.use_ridge);
    Workspace ws; ws_init(&ws, m.cfg, 1, NEXT, m.cfg.default_K);
    VEngine e; vinit(&e, &m);

    float rl_host[VH], alpha_host[VH];
    CU_CHK(G.cuMemcpyDtoH(rl_host, ptr_off(m.p, m.ridge_log_lam), sizeof rl_host));
    CU_CHK(G.cuMemcpyDtoH(alpha_host, ptr_off(m.p, m.ridge_alpha), sizeof alpha_host));
    double lam[VH];
    for (int h = 0; h < VH; h++) lam[h] = 0.5 + (rl_host[h] > 20.0 ? rl_host[h] : log1p(exp((double)rl_host[h])));
    WbMat A0[VH]; const WbMat *A0_opt = NULL;
    if (m.cfg.use_ridge == 2) {
        float a0r[VH * 1024], a0i[VH * 1024];
        CU_CHK(G.cuMemcpyDtoH(a0r, ptr_off(m.p, m.ridge_A0r), sizeof a0r));
        CU_CHK(G.cuMemcpyDtoH(a0i, ptr_off(m.p, m.ridge_A0i), sizeof a0i));
        for (int h = 0; h < VH; h++)
            for (int i = 0; i < 32; i++)
                for (int j = 0; j < 32; j++)
                    A0[h].a[i][j] = (WbC64){a0r[h * 1024 + i * 32 + j], a0i[h * 1024 + i * 32 + j]};
        A0_opt = A0;
    }
    static float emb_r[256 * VD], emb_i[256 * VD];
    CU_CHK(G.cuMemcpyDtoH(emb_r, ptr_off(m.p, m.emb_r), sizeof emb_r));
    CU_CHK(G.cuMemcpyDtoH(emb_i, ptr_off(m.p, m.emb_i), sizeof emb_i));

    ByteData d = open_split(argv[3]);
    FILE *f = fopen(argv[4], "wx"); if (!f) { perror(argv[4]); return 2; }
    fprintf(f, "file,regime,policy,bpb,first256,w_avg\n");
    double t0 = now_sec();

    static VC psi[NEXT][VD], keys[NEXT][VD];
    static double bpb_same[7][MAX_DOCS], f256_same[7][MAX_DOCS];
    static double bpb_fgn[7][MAX_DOCS],  f256_fgn[7][MAX_DOCS];
    double wp_s = 0, wh_s = 0, wb_s = 0, wp_f = 0, wh_f = 0, wb_f = 0;
    const char *pnames[7] = {"prior_only", "live", "shd_live", "stein_pool", "stein_head", "stein_wb", "nll_bma"};

    if (is_cold) {
        Window wins[MAX_DOCS];
        int q = choose_windows(d, PREFIX + NEXT, 1, wins, MAX_DOCS);
        int n = limit < q ? limit : q;
        VDaughter *shards = calloc((size_t)n, sizeof *shards); assert(shards);
        for (int i = 0; i < n; i++) compile6(&e, wins[i * q / n].p, PREFIX, &shards[i], model_hash);
        for (int i = 0; i < n; i++) {
            Window a = wins[i * q / n];
            int wrong = (i + n / 2) % n;
            const uint8_t *span = a.p + PREFIX;
            extract_backbone(&e, span, psi, keys);
            TrustRes rs = eval_one_shard(&m, &ws, psi, keys, span + 1, &shards[i].payload,
                                         lam, alpha_host, A0_opt, emb_r, emb_i);
            TrustRes rf = eval_one_shard(&m, &ws, psi, keys, span + 1, &shards[wrong].payload,
                                         lam, alpha_host, A0_opt, emb_r, emb_i);
            wp_s += rs.w_pool; wh_s += rs.w_head; wb_s += rs.w_bma;
            wp_f += rf.w_pool; wh_f += rf.w_head; wb_f += rf.w_bma;
            for (int k = 0; k < 7; k++) {
                bpb_same[k][i] = rs.bits[k] / NEXT; f256_same[k][i] = rs.f256[k] / 256.0;
                bpb_fgn[k][i]  = rf.bits[k] / NEXT; f256_fgn[k][i]  = rf.f256[k] / 256.0;
                double ws_k = k == 3 || k == 5 ? rs.w_pool : k == 4 ? rs.w_head : k == 6 ? rs.w_bma : (k == 2 ? 1.0 : 0.0);
                double wf_k = k == 3 || k == 5 ? rf.w_pool : k == 4 ? rf.w_head : k == 6 ? rf.w_bma : (k == 2 ? 1.0 : 0.0);
                fprintf(f, "%d,same,%s,%.10f,%.10f,%.6f\n", a.id, pnames[k], bpb_same[k][i], f256_same[k][i], ws_k);
                fprintf(f, "%d,foreign,%s,%.10f,%.10f,%.6f\n", a.id, pnames[k], bpb_fgn[k][i], f256_fgn[k][i], wf_k);
            }
        }
        // Self-check parity on file 0 against real VEngine live scoring
        vreset(&e, 1);
        float lg_v[VT * 256]; int tok[VT]; double ve_bits = 0.0;
        const uint8_t *sp0 = wins[0].p + PREFIX;
        for (int c = 0; c < NCH; c++) {
            for (int j = 0; j < VT; j++) tok[j] = sp0[c * VT + j];
            vrun(&e, tok, VT, lg_v, NULL);
            for (int j = 0; j < VT; j++) {
                float *lg = lg_v + j * 256;
                float mx = lg[0]; for (int v = 1; v < 256; v++) if (lg[v] > mx) mx = lg[v];
                double s = 0; for (int v = 0; v < 256; v++) s += exp((double)(lg[v] - mx));
                ve_bits += ((double)(mx - lg[sp0[c * VT + j + 1]]) + log(s)) / LN2;
            }
        }
        printf("Parity check file 0 (live): CPU-RLS+GPU-head=%.7f vs VEngine=%.7f (diff=%+.3e BPB) [%.2fs]\n",
               bpb_same[1][0], ve_bits / NEXT, bpb_same[1][0] - ve_bits / NEXT, now_sec() - t0);
        summarize_regime("COLD SAME-FILE SHARD", n, bpb_same, f256_same, wp_s, wh_s, wb_s);
        summarize_regime("COLD FOREIGN SHARD",   n, bpb_fgn,  f256_fgn,  wp_f, wh_f, wb_f);
        free(shards);
    } else {
        DocInfo docs[MAX_DOCS]; int ndocs = 0, id = 0;
        for (size_t off = 0; off < d.len; ) {
            size_t end = off; while (end < d.len && d.data[end] != 0) end++;
            if (end - off >= NEXT + 1 && ndocs < MAX_DOCS) {
                docs[ndocs].id = id; docs[ndocs].p = d.data + off; docs[ndocs].len = end - off;
                extract_pkg(docs[ndocs].p, docs[ndocs].len, docs[ndocs].pkg);
                ndocs++;
            }
            id++; off = end + 1;
        }
        VDaughter *shards = calloc((size_t)ndocs, sizeof *shards); assert(shards);
        for (int i = 0; i < ndocs; i++) compile6(&e, docs[i].p, PREFIX, &shards[i], model_hash);
        int targets[MAX_DOCS], nt = 0;
        for (int i = 0; i < ndocs; i++) {
            int sibs = 0;
            for (int j = 0; j < ndocs; j++) if (j != i && !strcmp(docs[i].pkg, docs[j].pkg)) sibs++;
            if (sibs >= 1) targets[nt++] = i;
        }
        if (nt > limit) nt = limit;
        for (int ti = 0; ti < nt; ti++) {
            int i = targets[ti];
            int sib[4], nsib = 0, fgn[4], nfgn = 0;
            for (int j = 0; j < ndocs && nsib < 4; j++)
                if (j != i && !strcmp(docs[i].pkg, docs[j].pkg)) sib[nsib++] = j;
            for (int k = 0; k < ndocs && nfgn < nsib; k++) {
                int j = (i + ndocs / 2 + k) % ndocs;
                if (strcmp(docs[i].pkg, docs[j].pkg) != 0) fgn[nfgn++] = j;
            }
            VMemory m_same = shards[sib[0]].payload, m_fgn = shards[fgn[0]].payload;
            for (int s = 1; s < nsib; s++) {
                VMemory tmp;
                assert(wb_merge_memory_prior(&m_same, &shards[sib[s]].payload, 1.0, 1.0, lam, A0_opt, &tmp));
                m_same = tmp;
                assert(wb_merge_memory_prior(&m_fgn, &shards[fgn[s]].payload, 1.0, 1.0, lam, A0_opt, &tmp));
                m_fgn = tmp;
            }
            extract_backbone(&e, docs[i].p, psi, keys);
            TrustRes rs = eval_one_shard(&m, &ws, psi, keys, docs[i].p + 1, &m_same,
                                         lam, alpha_host, A0_opt, emb_r, emb_i);
            TrustRes rf = eval_one_shard(&m, &ws, psi, keys, docs[i].p + 1, &m_fgn,
                                         lam, alpha_host, A0_opt, emb_r, emb_i);
            wp_s += rs.w_pool; wh_s += rs.w_head; wb_s += rs.w_bma;
            wp_f += rf.w_pool; wh_f += rf.w_head; wb_f += rf.w_bma;
            for (int k = 0; k < 7; k++) {
                bpb_same[k][ti] = rs.bits[k] / NEXT; f256_same[k][ti] = rs.f256[k] / 256.0;
                bpb_fgn[k][ti]  = rf.bits[k] / NEXT; f256_fgn[k][ti]  = rf.f256[k] / 256.0;
                double ws_k = k == 3 || k == 5 ? rs.w_pool : k == 4 ? rs.w_head : k == 6 ? rs.w_bma : (k == 2 ? 1.0 : 0.0);
                double wf_k = k == 3 || k == 5 ? rf.w_pool : k == 4 ? rf.w_head : k == 6 ? rf.w_bma : (k == 2 ? 1.0 : 0.0);
                fprintf(f, "%d,same_pkg,%s,%.10f,%.10f,%.6f\n", docs[i].id, pnames[k], bpb_same[k][ti], f256_same[k][ti], ws_k);
                fprintf(f, "%d,foreign_pkg,%s,%.10f,%.10f,%.6f\n", docs[i].id, pnames[k], bpb_fgn[k][ti], f256_fgn[k][ti], wf_k);
            }
        }
        printf("Cross-file package trust gating complete [%.2fs]\n", now_sec() - t0);
        summarize_regime("PKG SAME-PACKAGE SHARD",    nt, bpb_same, f256_same, wp_s, wh_s, wb_s);
        summarize_regime("PKG FOREIGN-PACKAGE SHARD", nt, bpb_fgn,  f256_fgn,  wp_f, wh_f, wb_f);
        free(shards);
    }
    fclose(f); ws_free(&ws); model_free(&m); data_close(&d);
    return 0;
}
