// Offline, bytes in and bytes out. No external model services or execution of
// input. The model-compatible memory format is specified in evidence/v6.
// Direction 3 upgrade:
//   - Prior-anchored forgetting (--horizon L, L*=2048 locked on val) for 32 KB - 1 MB+ streams
//   - Offline A0-aware Dual Woodbury fusion (`daughter merge`)
//   - Live zero-parameter online shard trust gating (`trust` = exact causal nll_bma,
//     `stein` = zero-extra-LM-pass 5-float Sandwich Empirical-Bayes stein_pool)
#include "shared.h"
#include "../fast/v6_engine.h"
#include "../fast/v6_shard.h"
#include "woodbury_merge.h"

enum { SHRINK_STRIDE = 256, LOGIT_CHUNK = 2048 };

static void help6(void) {
    fputs("daughter compile  CHECKPOINT SOURCE NEW_MEMORY.srls [--horizon L]\n"
          "daughter merge    CHECKPOINT OUT.srls A.srls B.srls [wA wB]\n"
          "daughter inspect  CHECKPOINT MEMORY.srls\n"
          "daughter generate CHECKPOINT PROMPT COUNT [MEMORY.srls [live|frozen|trust]]\n"
          "daughter score    CHECKPOINT TEXT [MEMORY.srls [live|frozen|trust|stein]] [--horizon L]\n", stderr);
    exit(1);
}

static void print_hash(const Hash6 h) {
    for (int i = 0; i < 32; i++) printf("%02x", h[i]);
}

typedef struct {
    double lam[VH];
    float alpha[VH];
    WbMat A0[VH];
    int has_a0;
    float emb_r[256 * VD];
    float emb_i[256 * VD];
} RidgeMeta;

static void load_ridge_meta(const Model *m, RidgeMeta *rm) {
    float rl[VH], al[VH];
    CU_CHK(G.cuMemcpyDtoH(rl, ptr_off(m->p, m->ridge_log_lam), sizeof rl));
    CU_CHK(G.cuMemcpyDtoH(al, ptr_off(m->p, m->ridge_alpha), sizeof al));
    CU_CHK(G.cuMemcpyDtoH(rm->emb_r, ptr_off(m->p, m->emb_r), sizeof rm->emb_r));
    CU_CHK(G.cuMemcpyDtoH(rm->emb_i, ptr_off(m->p, m->emb_i), sizeof rm->emb_i));
    rm->has_a0 = (m->cfg.use_ridge == 2);
    static float a0r[VH * 1024], a0i[VH * 1024];
    if (rm->has_a0) {
        CU_CHK(G.cuMemcpyDtoH(a0r, ptr_off(m->p, m->ridge_A0r), sizeof a0r));
        CU_CHK(G.cuMemcpyDtoH(a0i, ptr_off(m->p, m->ridge_A0i), sizeof a0i));
    }
    for (int h = 0; h < VH; h++) {
        rm->lam[h] = (double)(rl[h] > 20.0f ? rl[h] : log1pf(expf(rl[h]))) + 0.5;
        rm->alpha[h] = al[h];
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++) {
                int idx = h * 1024 + i * 32 + j;
                rm->A0[h].a[i][j] = rm->has_a0 ? (WbC64){(double)a0r[idx], (double)a0i[idx]}
                                               : (WbC64){0.0, 0.0};
            }
    }
}

static void info6(const VDaughter *d, const RidgeMeta *rm) {
    printf("C16 recursive least squares, %u source bytes, %u observed transitions, %zu payload bytes, %zu total bytes\n",
           d->header.bytes, d->header.count, sizeof(VMemory), sizeof *d);
    fputs("model   ", stdout); print_hash(d->header.model);
    fputs("\nsource  ", stdout); print_hash(d->header.source);
    fputs("\nrecord  ", stdout); print_hash(d->digest); putchar('\n');
    if (rm) {
        double minP = 1e30, maxP = -1e30, diffA2 = 0.0;
        long long subN = 0;
        for (int h = 0; h < VH; h++) {
            for (int i = 0; i < 32; i++) {
                for (int j = 0; j < 32; j++) {
                    WbC64 p = wb_unpack(d->payload.P[h][i * 32 + j]);
                    WbC64 a = wb_unpack(d->payload.A[h][i * 32 + j]);
                    if (i == j) {
                        if (p.r < minP) minP = p.r;
                        if (p.r > maxP) maxP = p.r;
                    }
                    if (p.r != 0.0 && fabs(p.r) < 6.103515625e-5) subN++;
                    if (p.i != 0.0 && fabs(p.i) < 6.103515625e-5) subN++;
                    WbC64 da = wbc_sub(a, rm->A0[h].a[i][j]);
                    diffA2 += wbc_abs2(da);
                }
            }
        }
        printf("health  min_diag_P=%.3e max_diag_P=%.3e subnorm_P=%lld ||A-A0||_F=%.4f\n",
               minP, maxP, subN, sqrt(diffA2));
    }
}

static double loss6(const float *a, int target) {
    double m = a[0], z = 0;
    for (int i = 1; i < 256; i++) if (a[i] > m) m = a[i];
    for (int i = 0; i < 256; i++) z += exp(a[i] - m);
    return (m - a[target] + log(z)) / LN2;
}

static int is_spd_mat(const WbMat *H) {
    WbMat L; memset(&L, 0, sizeof L);
    for (int i = 0; i < 32; i++) {
        for (int j = 0; j <= i; j++) {
            WbC64 s = H->a[i][j];
            for (int k = 0; k < j; k++) s = wbc_sub(s, wbc_mul(L.a[i][k], wbc_conj(L.a[j][k])));
            if (i == j) {
                if (!isfinite(s.r) || s.r <= 1e-18) return 0;
                L.a[i][i] = (WbC64){sqrt(s.r), 0.0};
            } else {
                L.a[i][j] = wbc_scale(s, 1.0 / L.a[j][j].r);
            }
        }
    }
    return 1;
}

static void ensure_spd_mat(WbMat *P, double min_floor, double max_cap) {
    wb_hermitize(P);
    if (is_spd_mat(P)) return;
    double jit = min_floor;
    for (int it = 0; it < 16; it++) {
        WbMat T = *P;
        for (int i = 0; i < 32; i++) {
            if (T.a[i][i].r < min_floor) T.a[i][i].r = min_floor;
            T.a[i][i].r += jit;
            if (T.a[i][i].r > max_cap) T.a[i][i].r = max_cap;
        }
        if (is_spd_mat(&T)) { *P = T; return; }
        jit *= 2.0;
    }
    memset(P, 0, sizeof *P);
    for (int i = 0; i < 32; i++) P->a[i][i] = (WbC64){max_cap, 0.0};
}

static void shrink_vmem_anchored(VMemory *m, double w, const RidgeMeta *rm) {
    if (w >= 1.0 - 1e-15) return;
    for (int h = 0; h < VH; h++) {
        WbMat P, A, Q, Qinv_P, diff, tmp, rhs;
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++) {
                P.a[i][j] = wb_unpack(m->P[h][i * 32 + j]);
                A.a[i][j] = wb_unpack(m->A[h][i * 32 + j]);
            }
        double lam = rm->lam[h];
        ensure_spd_mat(&P, 1e-5, 1.0 / lam);
        double c = (1.0 - w) * lam;
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++) {
                WbC64 q = wbc_scale(P.a[i][j], c);
                if (i == j) q.r += w;
                Q.a[i][j] = q;
            }
        wb_hermitize(&Q);
        if (!wb_chol_solve(&Q, &P, &Qinv_P)) {
            if (!wb_solve(&Q, &P, &Qinv_P)) continue;
        }
        ensure_spd_mat(&Qinv_P, 1e-5, 1.0 / lam);
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++) {
                WbC64 d = wbc_sub(A.a[i][j], rm->A0[h].a[i][j]);
                diff.a[j][i] = wbc_conj(d);
            }
        if (!wb_chol_solve(&Q, &diff, &tmp)) {
            if (!wb_solve(&Q, &diff, &tmp)) continue;
        }
        wb_conjT(&tmp, &rhs);
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++) {
                m->P[h][i * 32 + j] = wb_pack(Qinv_P.a[i][j]);
                m->A[h][i * 32 + j] = wb_pack(wbc_add(rm->A0[h].a[i][j], wbc_scale(rhs.a[i][j], w)));
            }
    }
}

static void rls_init_prior(VMemory *m, const RidgeMeta *rm) {
    for (int h = 0; h < VH; h++) {
        double il = 1.0 / rm->lam[h];
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++) {
                m->P[h][i * 32 + j] = wb_pack((i == j) ? (WbC64){il, 0.0} : (WbC64){0.0, 0.0});
                m->A[h][i * 32 + j] = wb_pack(rm->A0[h].a[i][j]);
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

static void rls_update_chunk(VMemory *m, const VC keys[16][VD], const uint8_t next_tok[16],
                             int count, const RidgeMeta *rm) {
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
        for (int t = 0; t < count; t++) {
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
            float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            int tok = next_tok[t];
            for (int r = 0; r < 32; r++) {
                float er = rm->emb_r[tok * VD + h * 32 + r] - vr[r];
                float ei = rm->emb_i[tok * VD + h * 32 + r] - vi[r];
                float ar = -ur[r] * inv, ai = -ui[r] * inv;
                float br = er * inv, bi = ei * inv;
                for (int c = 0; c < 32; c++) {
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

// Prior-anchored repo-scale shard compiler (produces standard 65,656 B .srls).
static void compile_anchored6(VEngine *e, const uint8_t *p, int len, double horizon,
                              const RidgeMeta *rm, VDaughter *d, const Hash6 model) {
    assert(len >= 17 && len < INT32_MAX - 16);
    vreset(e, 0);
    VMemory mem;
    rls_init_prior(&mem, rm);
    int n_trans = ((len - 1) / 16) * 16;
    int tok[VT];
    VC keys[VT][VD];
    double w_shrink = (horizon > 0.0) ? exp(-(double)SHRINK_STRIDE / horizon) : 1.0;
    for (int pos = 0; pos < n_trans; pos += VT) {
        for (int i = 0; i < VT; i++) tok[i] = p[pos + i];
        vrun(e, tok, VT, NULL, NULL);
        int slot = pos & 63;
        vout(e, keys, VS_PTR(e, key) + (size_t)slot * VD * sizeof(VC), VT * VD * sizeof(VC));
        rls_update_chunk(&mem, keys, p + pos + 1, VT, rm);
        if (horizon > 0.0 && ((pos + VT) % SHRINK_STRIDE) == 0) {
            shrink_vmem_anchored(&mem, w_shrink, rm);
        }
    }
    d->header = (DaughterHeader){.magic = "SRLS16", .bytes = (uint32_t)len, .count = (uint32_t)n_trans,
                                 .version = 1, .encoding = 0x01020304};
    memcpy(d->header.model, model, 32);
    SHA256(p, (size_t)len, d->header.source);
    d->payload = mem;
    SHA256((const unsigned char *)d, offsetof(VDaughter, digest), d->digest);
    assert(validate6(d, model));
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

static void head_eval_block(Model *m, Workspace *w, const float *xr, const float *xi,
                            int n, float *logits_out) {
    CU_CHK(G.cuMemcpyHtoD(w->fn_r, xr, (size_t)n * VD * sizeof(float)));
    CU_CHK(G.cuMemcpyHtoD(w->fn_i, xi, (size_t)n * VD * sizeof(float)));
    head_out(m, w, n, w->fn_r, w->fn_i);
    CU_CHK(G.cuMemcpyDtoH(logits_out, w->logits, (size_t)n * 256 * sizeof(float)));
}

// Streaming causal trust scoring (trust=nll_bma, stein=stein_pool, or live+horizon).
// Optionally outputs final mem_live & final posterior w_bma for `generate ... trust`.
static void run_streaming_trust(Model *m, VEngine *e, const RidgeMeta *rm,
                                const uint8_t *data, int n_pred,
                                const VDaughter *shard_opt, int mode_stein,
                                double horizon, int verbose_score,
                                VMemory *final_live_out, double *final_w_out) {
    Workspace w; ws_init(&w, m->cfg, 1, LOGIT_CHUNK, m->cfg.default_K);
    vreset(e, 0);
    VMemory mem_live, mem_shd;
    rls_init_prior(&mem_live, rm);
    if (shard_opt) mem_shd = shard_opt->payload; else mem_shd = mem_live;

    static float xr0[LOGIT_CHUNK * VD], xi0[LOGIT_CHUNK * VD];
    static float xr1[LOGIT_CHUNK * VD], xi1[LOGIT_CHUNK * VD];
    static float lg0[LOGIT_CHUNK * 256], lg1[LOGIT_CHUNK * 256];

    SteinGate g_pool = {0};
    double log_bf = 0.0;
    double bits_live = 0.0, bits_shd = 0.0, bits_trust = 0.0, w_sum = 0.0;
    double w_shrink = (horizon > 0.0) ? exp(-(double)SHRINK_STRIDE / horizon) : 1.0;

    for (int blk = 0; blk < n_pred; blk += LOGIT_CHUNK) {
        int bn = n_pred - blk;
        if (bn > LOGIT_CHUNK) bn = LOGIT_CHUNK;
        for (int off = 0; off < bn; off += VT) {
            int n = bn - off;
            if (n > VT) n = VT;
            int tok[VT];
            for (int i = 0; i < n; i++) tok[i] = data[blk + off + i];
            vrun(e, tok, n, NULL, NULL);
            VC psi[VT][VD], keys[VT][VD];
            vout(e, psi, VB(e, psi), (size_t)n * VD * sizeof(VC));
            int slot = (blk + off) & 63;
            for (int i = 0; i < n; i++) {
                int sidx = (slot + i) & 63;
                vout(e, keys[i], VS_PTR(e, key) + (size_t)sidx * VD * sizeof(VC), VD * sizeof(VC));
            }
            double wp = shard_opt ? stein_weight(&g_pool) : 0.0;
            for (int i = 0; i < n; i++) {
                int row = off + i;
                int tgt = data[blk + off + i + 1];
                double s_tok = 0.0, q_tok = 0.0;
                for (int h = 0; h < VH; h++) {
                    float pr[32], pi[32], y0r[32], y0i[32], y1r[32], y1i[32];
                    for (int j = 0; j < 32; j++) {
                        pr[j] = keys[i][h * 32 + j].x;
                        pi[j] = keys[i][h * 32 + j].y;
                    }
                    rls_predict_head(&mem_live, h, pr, pi, y0r, y0i);
                    if (shard_opt) rls_predict_head(&mem_shd, h, pr, pi, y1r, y1i);
                    float a = rm->alpha[h];
                    double sh = 0.0, qh = 0.0;
                    for (int j = 0; j < 32; j++) {
                        int idx = row * VD + h * 32 + j;
                        float br = psi[i][h * 32 + j].x, bi = psi[i][h * 32 + j].y;
                        if (mode_stein && shard_opt) {
                            float yr = (float)((1.0 - wp) * y0r[j] + wp * y1r[j]);
                            float yi = (float)((1.0 - wp) * y0i[j] + wp * y1i[j]);
                            xr0[idx] = (float)(_Float16)(br + a * yr);
                            xi0[idx] = (float)(_Float16)(bi + a * yi);
                            double er = (double)rm->emb_r[tgt * VD + h * 32 + j] - (double)y0r[j];
                            double ei = (double)rm->emb_i[tgt * VD + h * 32 + j] - (double)y0i[j];
                            double dr = (double)y1r[j] - (double)y0r[j];
                            double di = (double)y1i[j] - (double)y0i[j];
                            sh += er * dr + ei * di;
                            qh += dr * dr + di * di;
                        } else {
                            xr0[idx] = (float)(_Float16)(br + a * y0r[j]);
                            xi0[idx] = (float)(_Float16)(bi + a * y0i[j]);
                            if (shard_opt) {
                                xr1[idx] = (float)(_Float16)(br + a * y1r[j]);
                                xi1[idx] = (float)(_Float16)(bi + a * y1i[j]);
                            }
                        }
                    }
                    if (mode_stein && shard_opt) {
                        double a2 = (double)a * (double)a;
                        s_tok += a2 * sh; q_tok += a2 * qh;
                    }
                }
                if (mode_stein && shard_opt) {
                    g_pool.S += s_tok; g_pool.Q += q_tok;
                    g_pool.SS += s_tok * s_tok; g_pool.SQ += s_tok * q_tok; g_pool.QQ += q_tok * q_tok;
                    g_pool.n++;
                    w_sum += wp;
                }
            }
            if (n == VT && (blk + off + VT) < n_pred) {
                rls_update_chunk(&mem_live, keys, data + blk + off + 1, VT, rm);
                if (shard_opt) rls_update_chunk(&mem_shd, keys, data + blk + off + 1, VT, rm);
                if (horizon > 0.0 && ((blk + off + VT) % SHRINK_STRIDE) == 0) {
                    shrink_vmem_anchored(&mem_live, w_shrink, rm);
                    if (shard_opt) shrink_vmem_anchored(&mem_shd, w_shrink, rm);
                }
            }
        }
        head_eval_block(m, &w, xr0, xi0, bn, lg0);
        if (!mode_stein && shard_opt) head_eval_block(m, &w, xr1, xi1, bn, lg1);
        for (int i = 0; i < bn; i++) {
            int tgt = data[blk + i + 1];
            if (mode_stein || !shard_opt) {
                bits_trust += loss6(lg0 + i * 256, tgt);
            } else {
                const float *a = lg0 + i * 256, *b = lg1 + i * 256;
                float ma = a[0], mb = b[0];
                for (int v = 1; v < 256; v++) { if (a[v] > ma) ma = a[v]; if (b[v] > mb) mb = b[v]; }
                double sa = 0.0, sb = 0.0;
                for (int v = 0; v < 256; v++) { sa += exp((double)(a[v] - ma)); sb += exp((double)(b[v] - mb)); }
                double lp0 = (double)(a[tgt] - ma) - log(sa);
                double lp1 = (double)(b[tgt] - mb) - log(sb);
                double wt = 1.0 / (1.0 + exp(-fmax(-40.0, fmin(40.0, log_bf))));
                w_sum += wt;
                double t0 = log(fmax(1e-30, 1.0 - wt)) + lp0;
                double t1 = log(fmax(1e-30, wt)) + lp1;
                double mx = fmax(t0, t1);
                double lpm = mx + log(exp(t0 - mx) + exp(t1 - mx));
                bits_live += -lp0 / LN2;
                bits_shd += -lp1 / LN2;
                bits_trust += -lpm / LN2;
                log_bf += (lp1 - lp0);
            }
        }
    }
    double final_w = mode_stein ? stein_weight(&g_pool)
                                : (1.0 / (1.0 + exp(-fmax(-40.0, fmin(40.0, log_bf)))));
    if (final_live_out) *final_live_out = mem_live;
    if (final_w_out) *final_w_out = final_w;
    if (verbose_score) {
        if (!shard_opt) {
            printf("%d next bytes, %.9f BPB (horizon=%.0f)\n", n_pred, bits_trust / n_pred, horizon);
        } else if (mode_stein) {
            printf("%d next bytes, %.9f BPB (stein_pool avg_w=%.4f final_w=%.4f horizon=%.0f)\n",
                   n_pred, bits_trust / n_pred, w_sum / n_pred, final_w, horizon);
        } else {
            printf("%d next bytes, %.9f BPB (nll_bma live=%.9f shard=%.9f avg_w=%.4f final_w=%.4f horizon=%.0f)\n",
                   n_pred, bits_trust / n_pred, bits_live / n_pred, bits_shd / n_pred,
                   w_sum / n_pred, final_w, horizon);
        }
    }
    ws_free(&w);
}

int main(int argc, char **argv) {
    if (argc < 4) help6();
    // Extract optional trailing `--horizon L`
    double horizon = 0.0;
    if (argc >= 3 && !strcmp(argv[argc - 2], "--horizon")) {
        horizon = atof(argv[argc - 1]);
        if (!isfinite(horizon) || horizon < 0.0) help6();
        argc -= 2;
    }

    int inspect = !strcmp(argv[1], "inspect");
    int compile = !strcmp(argv[1], "compile");
    int merge   = !strcmp(argv[1], "merge");
    int gen     = !strcmp(argv[1], "generate");
    int score   = !strcmp(argv[1], "score");
    if (!compile && !merge && !gen && !score && !inspect) help6();

    // Handle `daughter merge CHECKPOINT OUT.srls A.srls B.srls [wA wB]` (pure CPU!)
    if (merge) {
        if (argc != 6 && argc != 8) help6();
        double wA = (argc == 8) ? atof(argv[6]) : 1.0;
        double wB = (argc == 8) ? atof(argv[7]) : 1.0;
        Hash6 model; filehash6(argv[2], model);
        VDaughter da, db, out;
        if (!load6(argv[4], &da, model) || !load6(argv[5], &db, model)) {
            fputs("Unreadable input shard, digest mismatch or different checkpoint.\n", stderr);
            return 2;
        }
        init_driver(); Model m; from_ckpt(&m, argv[2]);
        if (!m.cfg.use_ridge) { fputs("A V6/V7 Ridge checkpoint is required.\n", stderr); return 2; }
        RidgeMeta rm; load_ridge_meta(&m, &rm);
        model_free(&m);
        if (!wb_merge_memory_prior(&da.payload, &db.payload, wA, wB, rm.lam, rm.has_a0 ? rm.A0 : NULL, &out.payload)) {
            fputs("Woodbury merge failed (singular precision).\n", stderr);
            return 3;
        }
        uint64_t tot_b = (uint64_t)da.header.bytes + (uint64_t)db.header.bytes;
        uint32_t bytes32 = (tot_b > (uint64_t)INT32_MAX - 16) ? (uint32_t)(INT32_MAX - 16) : (uint32_t)tot_b;
        out.header = (DaughterHeader){.magic = "SRLS16", .bytes = bytes32,
                                      .count = ((bytes32 - 1) / 16) * 16,
                                      .version = 1, .encoding = 0x01020304};
        memcpy(out.header.model, model, 32);
        Hash6 pair[2]; memcpy(pair[0], da.header.source, 32); memcpy(pair[1], db.header.source, 32);
        SHA256((const unsigned char *)pair, sizeof pair, out.header.source);
        SHA256((const unsigned char *)&out, offsetof(VDaughter, digest), out.digest);
        assert(validate6(&out, model));
        if (!store6(argv[3], &out)) { perror(argv[3]); return 2; }
        printf("Merged (wA=%.3f, wB=%.3f) -> %s\n", wA, wB, argv[3]);
        info6(&out, &rm);
        return 0;
    }

    int opt = gen ? 5 : 4, attached = argc > opt;
    if ((compile && argc != 5) || (inspect && argc != 4) || ((gen || score) && (argc < opt || argc > opt + 2))) help6();
    Hash6 model; filehash6(argv[2], model);
    VDaughter a;
    if (inspect || ((gen || score) && attached)) {
        if (!load6(argv[inspect ? 3 : opt], &a, model)) {
            fputs("Unreadable memory, digest mismatch or different checkpoint.\n", stderr);
            return 2;
        }
    }
    if (inspect) {
        init_driver(); Model m; from_ckpt(&m, argv[2]);
        RidgeMeta rm; load_ridge_meta(&m, &rm);
        model_free(&m);
        info6(&a, &rm);
        return 0;
    }

    // Mode: 0=frozen, 1=live, 2=trust (nll_bma), 3=stein (stein_pool)
    int mode = attached ? 0 : 1;
    if (argc == opt + 2) {
        if (!strcmp(argv[opt + 1], "live")) mode = 1;
        else if (!strcmp(argv[opt + 1], "frozen")) mode = 0;
        else if (!strcmp(argv[opt + 1], "trust")) mode = 2;
        else if (score && !strcmp(argv[opt + 1], "stein")) mode = 3;
        else help6();
    }

    long count = 0;
    if (gen) {
        char *end; count = strtol(argv[4], &end, 10);
        if (*end || count <= 0 || count > INT32_MAX) help6();
    }
    ByteData input = data_open(argv[3]);
    if (input.len > (size_t)(INT32_MAX - 16 - count) || input.len < (compile ? 17u : gen ? 1u : 2u)) {
        fputs("Input length outside the supported range.\n", stderr);
        return 2;
    }

    init_driver();
    Model m; from_ckpt(&m, argv[2]);
    if (!m.cfg.use_ridge) { fputs("A V6/V7 Ridge checkpoint is required.\n", stderr); return 2; }
    RidgeMeta rm; load_ridge_meta(&m, &rm);
    VEngine e; vinit(&e, &m);

    if (compile) {
        if (horizon > 0.0) compile_anchored6(&e, input.data, (int)input.len, horizon, &rm, &a, model);
        else compile6(&e, input.data, (int)input.len, &a, model);
        if (!store6(argv[4], &a)) { perror(argv[4]); return 2; }
        if (!load6(argv[4], &a, model)) return 3;
        info6(&a, &rm);
    } else if (score && (mode == 2 || mode == 3 || horizon > 0.0)) {
        run_streaming_trust(&m, &e, &rm, input.data, (int)input.len - 1,
                            attached ? &a : NULL, mode == 3, horizon, 1, NULL, NULL);
    } else if (gen && mode == 2 && attached) {
        // Compute exact causal nll_bma posterior trust weight w_bma over prompt, shrink ONLY
        // the external shard by w_bma toward prior (zero double-counting of prompt!), then
        // install and prefill once so generation runs at native CUDA-Graph T=1 speed!
        double w_bma = 0.5;
        if (input.len >= 2) {
            run_streaming_trust(&m, &e, &rm, input.data, (int)input.len - 1,
                                &a, 0, horizon, 0, NULL, &w_bma);
        }
        VDaughter collapsed = a;
        if (w_bma <= 1e-6) {
            rls_init_prior(&collapsed.payload, &rm);
        } else {
            shrink_vmem_anchored(&collapsed.payload, w_bma, &rm);
        }
        fprintf(stderr, "daughter trust: prompt=%zu B -> posterior w_bma=%.4f (shrunk 64 KiB FP16 shard)\n",
                input.len, w_bma);
        install6(&e, &collapsed, 1);
        vprefill(&e, input.data, (int)input.len - 1, VT);
        int tok = input.data[input.len - 1];
        vinput(&e, &tok, 1);
        for (long i = 0; i < count; i++) {
            int byte;
            venqueue(&e, 1, 0);
            vout(&e, &byte, VB(&e, answers), 4);
            if (putchar(byte) == EOF) return 3;
        }
    } else {
        if (attached) install6(&e, &a, mode == 1);
        else vreset(&e, 1);
        if (gen) {
            vprefill(&e, input.data, (int)input.len - 1, VT);
            int tok = input.data[input.len - 1];
            vinput(&e, &tok, 1);
            for (long i = 0; i < count; i++) {
                int byte;
                venqueue(&e, 1, 0);
                vout(&e, &byte, VB(&e, answers), 4);
                if (putchar(byte) == EOF) return 3;
            }
        } else {
            double bits = 0;
            for (int j = 0; j < (int)input.len - 1; j += VT) {
                int n = (int)input.len - 1 - j; n = n > VT ? VT : n;
                float logits[VT * 256]; int tok[VT];
                for (int k = 0; k < n; k++) tok[k] = input.data[j + k];
                vrun(&e, tok, n, logits, NULL);
                for (int k = 0; k < n; k++) bits += loss6(logits + 256 * k, input.data[j + k + 1]);
            }
            if (!isfinite(bits)) return 3;
            printf("%zu next bytes, %.9f BPB\n", input.len - 1, bits / (input.len - 1));
        }
    }
    model_free(&m);
    data_close(&input);
    return fflush(stdout) ? 3 : 0;
}
