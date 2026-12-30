// Discrete Exact Copy + TransCopy Counterfactual-Tangent translation unit.
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include "omp_shim.h"
#define HISTORY_LIB7
#include "history.c"
#include "history_stream.h"
#include "transcopy.h"
#include "dual_bridge.h"

enum { D_TAN = 40, D_SHARDS = 12 };
_Static_assert(D_TAN <= NF, "D_TAN <= NF");

typedef struct { double p, x[D_TAN]; } DTerm;
typedef struct { int n; uint8_t labels[256]; DTerm v[256]; double rest; } DDict;
typedef struct { double other, logp, logr; int at, n, hit; } DPoint;
typedef struct { DPoint *point; DTerm *v; int n, cap; } DDoc;
typedef struct { DDoc *doc; int rows, width, dim; double penalty; } DFit;

typedef struct { int peak, nearest, all, far, slot; double contribution; } DCue;
typedef struct { DCue c[256]; DDict *dict; const Read7 *read; double left; int k; } DMom;

static void d_collect(void *arg, int bank, const HistorySet7 *h) {
    DMom *m = arg;
    const Read7 *r = m->read;
    const Slot7 *u = r->set + m->k++;
    int j = fresh7(h);
    const Rates *g = r->control->g + bank;
    double w = m->left * g->h[j] + u->carry;
    m->left *= 1.0 - g->h[j];
    double l = log1p(h->depth) / 4.0, n = log(h->n) / 5.0;
    double div = log(h->diversity) / 3.0, rho = g->r[j >> 1];
    for (int y = 0; y < 256; y++) if (h->count[y]) {
        DCue *a = m->c + y;
        double *b = m->dict->v[a->slot].x;
        double vote = (double)h->count[y] / h->n;
        double c = w * vote;
        a->contribution += c;
        b[6]  += u->carry * vote;
        b[7]  += c * l;
        b[8]  += c * n;
        b[9]  += c * vote;
        b[10] += c * div;
        b[11] += c * (y == h->winner);
        b[12] += c * rho;
        b[13] += c * ((double)h->added / h->n);
    }
}

static inline double d_inner(const double *x, const double *y, int n) {
    double z = 0.0;
    for (int i = 0; i < n; i++) z += x[i] * y[i];
    return z;
}

static inline double d_norm(const DTerm *v, int n, double rest, const double *b,
                            int dim, double mass[256], double inc[256]) {
    double peak = 0.0;
    for (int j = 0; j < n; j++) {
        double d = d_inner(v[j].x, b, dim);
        if (d > peak) peak = d;
        inc[j] = d;
    }
    double sum = rest * exp(-peak);
    for (int j = 0; j < n; j++) {
        mass[j] = v[j].p * exp(inc[j] - peak);
        sum += mass[j];
    }
    assert(sum > 0 && isfinite(sum));
    for (int j = 0; j < n; j++) mass[j] /= sum;
    return log(sum) + peak;
}

static inline void d_publish(double out[256], const double raw[256], const DDict *a,
                             const double *b, int dim) {
    if (!a->n) { memcpy(out, raw, 256 * sizeof(double)); return; }
    double q[256], offset[256];
    double lse = d_norm(a->v, a->n, a->rest, b, dim, q, offset), scale = exp(-lse);
    for (int y = 0; y < 256; y++) out[y] = raw[y] * scale;
    for (int j = 0; j < a->n; j++) out[a->labels[j]] = q[j];
}

static void d_build_dict(DDict *d, const Read7 *r, const Present7 *orig,
                         Design7 spec, const double *p, const TcPred *tc) {
    d->n = 0; d->rest = 0.0;
    DMom m = {.dict = d, .read = r, .left = 1.0};
    int first = -1, second = -1, in_dict[256] = {0};

    for (int i = 0; i < orig->n; i++) {
        const Origin7 *v = orig->rows + i;
        int y = v->label;
        DCue *s = m.c + y;
        if (!s->all) {
            s->peak = v->depth; s->nearest = v->lag; s->slot = d->n;
            in_dict[y] = 1;
            d->labels[d->n] = (uint8_t)y;
            d->v[d->n++] = (DTerm){.p = r->raw[y]};
            if (first < 0) first = y;
            else if (second < 0) second = y;
        }
        s->all++;
        s->far += v->lag > 512; // M3 local window is W=512!
        if (s->nearest > (int)v->lag) s->nearest = v->lag;
    }
    if (tc) {
        for (int y = 0; y < 256; y++) if (tc->active_mask[y] && !in_dict[y]) {
            in_dict[y] = 1;
            d->labels[d->n] = (uint8_t)y;
            d->v[d->n++] = (DTerm){.p = r->raw[y]};
        }
    }
    if (!d->n) { d->rest = 1.0; return; }
    for (int i = 0; i < r->n; i++) m.left -= r->set[i].carry;
    if (orig->n > 0) feed7(orig, spec, d_collect, &m);

    double entropy = 0.0;
    int top = 0;
    for (int y = 0; y < 256; y++) {
        if (!in_dict[y]) d->rest += r->raw[y];
        if (p[y] > p[top]) top = y;
        entropy -= p[y] * log(p[y]);
    }
    double confidence = -log(fmax(1.0 - p[top], 1e-10)) / 4.0;

    for (int i = 0; i < d->n; i++) {
        int y = d->labels[i];
        DCue *s = m.c + y;
        double *f = d->v[i].x;
        double ry = r->raw[y];
        if (s->all > 0) {
            double c = s->contribution, alpha = c / ry;
            f[0] = log1p(c / (m.left * p[y]));
            f[1] = alpha;
            f[2] = alpha * log(p[y]) / 4.0;
            f[3] = alpha * confidence;
            f[4] = alpha * entropy / 2.0;
            f[5] = alpha * (top == y);
            for (int j = 6; j < 14; j++) f[j] /= ry;
            int rival = (y == first) ? second : first;
            double a = log1p(s->peak) / 4.0;
            double b = rival < 0 ? 0.0 : log1p(m.c[rival].peak) / 4.0;
            double lag = log1p(s->nearest) / 8.0, far = (double)s->far / s->all;
            f[14] = alpha * a;
            f[15] = alpha * (a - b);
            f[16] = alpha * lag;
            f[17] = alpha * far;
            f[18] = alpha * (s->nearest > 512);
            f[19] = f[18] * a;
            f[20] = alpha * (family9(y) == 0);
            f[21] = alpha * (family9(y) == 1);
            f[22] = f[6] * (top == y);
            f[23] = f[6] * log(p[y]) / 4.0;
        }
        if (tc && tc->active_mask[y]) {
            double c_br = tc->c_bridge[y], c_gp = tc->c_gap[y], c_tk = tc->c_tok[y];
            double c_tr = tc->c_trans[y], c_dl = tc->c_delta[y], c_sk = tc->c_sticky[y];
            double c_st = tc->c_stale[y], c_tot = tc->total_mass[y];
            double alpha_tc = c_tot > 0.0 ? c_tot / (ry + c_tot) : 0.0;
            f[24] = log1p(c_br / ry);
            f[25] = log1p(c_gp / ry);
            f[26] = log1p(c_tk / ry);
            f[27] = log1p(c_tr / ry);
            f[28] = log1p(c_dl / ry);
            f[29] = log1p(c_sk / ry);
            f[30] = alpha_tc;
            f[31] = alpha_tc * log(p[y]) / 4.0;
            f[32] = log1p(tc->c_trans_hi[y] / ry);
            f[33] = alpha_tc * (s->all == 0);
            f[34] = alpha_tc * log1p(tc->max_bridge_depth[y]) / 4.0;
            f[35] = alpha_tc * fmin(fmax(tc->max_logw[y], 0.0), 14.0) / 8.0;
            f[36] = alpha_tc * fmin(tc->min_edits[y], 4.0) / 4.0;
            f[37] = log1p(c_br / ry) * (s->all == 0);
            f[38] = alpha_tc * entropy / 2.0;
            f[39] = c_st > 0.0 ? c_st / (ry + c_st) : 0.0;
        }
    }
}

static void d_cost(const void *arg, const double *params, Objective *out, int deriv) {
    const DFit *d = arg;
    for (int row = 0; row < d->rows; row++) {
        const DDoc *u = d->doc + row;
        for (int t = 0; t < d->width; t++) {
            const DPoint *a = u->point + t;
            if (!a->n) { out->nll -= a->logr; continue; }
            double q[256], dd[256];
            const DTerm *v = u->v + a->at;
            double logz = d_norm(v, a->n, a->other, params, d->dim, q, dd);
            out->nll += logz - a->logr - (a->hit >= 0 ? dd[a->hit] : 0.0);
            if (!deriv) continue;
            double mean[D_TAN] = {0};
            for (int j = 0; j < a->n; j++) {
                const double *x = v[j].x;
                for (int k = 0; k < d->dim; k++) {
                    double r = q[j] * x[k]; mean[k] += r;
                    for (int i = 0; i <= k; i++) out->H[k][i] += r * x[i];
                }
            }
            for (int k = 0; k < d->dim; k++) {
                out->g[k] += mean[k] - (a->hit >= 0 ? v[a->hit].x[k] : 0.0);
                for (int i = 0; i <= k; i++) out->H[k][i] -= mean[k] * mean[i];
            }
        }
    }
    finalize(out, params, d->rows * d->width, d->dim, deriv, d->penalty);
}

struct DualTcCtx {
    int use_tc, dim;
    Design7 spec;
    Param9 rates;
    double coef[NF];
    Bank64 bank;
    Working live;
    Present7 orig;
    State7 h;
    Read7 w;
    DDict dict;
    TcState tcs;
    TcPred tcp;
    double bma_odds;
    double last_p[256], last_q[256];
};

DualTcCtx *dual_tc_create(int use_transcopy) {
    DualTcCtx *ctx = calloc(1, sizeof *ctx);
    assert(ctx);
    ctx->use_tc = use_transcopy ? 1 : 0;
    ctx->dim = ctx->use_tc ? 40 : 24;
    ctx->spec = design7("united");
    Param9 pair[2];
    FILE *f = fopen("runs/v9/scores/history_united_raw.rates", "rb");
    assert(f && fread(pair, sizeof pair, 1, f) == 1 && !fclose(f));
    ctx->rates = pair[1]; // carry rates
    b64_init(&ctx->bank);
    return ctx;
}

void dual_tc_free(DualTcCtx *ctx) {
    if (!ctx) return;
    b64_free(&ctx->bank);
    free(ctx);
}

void dual_tc_reset_doc(DualTcCtx *ctx) {
    b64_reset(&ctx->bank);
    working_reset(&ctx->live);
    memset(&ctx->h, 0, sizeof ctx->h);
    tc_reset(&ctx->tcs, ctx->use_tc ? TC_F_ALL : 0);
    ctx->bma_odds = 0.0;
}

void dual_tc_step(DualTcCtx *ctx, uint8_t x_t, const float logits[256],
                  double p_in[256], double q_guard[256], double q_raw[256]) {
    double out_g[256];
    distribution(logits, 0, p_in);
    memcpy(ctx->last_p, p_in, sizeof ctx->last_p);

    // Feed x_t into working live history (strictly causal: x_0..x_t visible!)
    working_observe(&ctx->live, x_t);
    find7(&ctx->bank, &ctx->live, &ctx->orig);
    history_read7(&ctx->w, &ctx->h, &ctx->rates, &ctx->orig, ctx->spec, p_in, out_g);

    if (ctx->use_tc) {
        tc_predict(&ctx->tcs, &ctx->bank, &ctx->live, &ctx->orig, p_in, &ctx->tcp);
        d_build_dict(&ctx->dict, &ctx->w, &ctx->orig, ctx->spec, p_in, &ctx->tcp);
    } else {
        d_build_dict(&ctx->dict, &ctx->w, &ctx->orig, ctx->spec, p_in, NULL);
    }
    d_publish(q_raw, ctx->w.raw, &ctx->dict, ctx->coef, ctx->dim);
    memcpy(ctx->last_q, q_raw, sizeof ctx->last_q);

    double mix = logistic9(ctx->bma_odds);
    for (int y = 0; y < 256; y++) q_guard[y] = agreed(p_in[y], q_raw[y], mix);
}

void dual_tc_observe(DualTcCtx *ctx, int y) {
    double py = ctx->last_p[y], qy = ctx->last_q[y];
    ctx->bma_odds += log(fmax(qy, 1e-12) / fmax(py, 1e-12));
    history_write7(&ctx->h, &ctx->w, y, py);
    if (ctx->use_tc) tc_observe(&ctx->tcs, &ctx->bank, &ctx->live, y, py);
}

void dual_tc_fit(DualTcCtx *ctx, const uint8_t *const *docs, int n_docs, int n_steps,
                 const float *val_logits) {
    DFit fit = {.rows = n_docs, .width = n_steps, .dim = ctx->dim,
                .doc = calloc((size_t)n_docs, sizeof(DDoc)), .penalty = 1e-4};
    assert(fit.doc);
    for (int i = 0; i < n_docs; i++) {
        dual_tc_reset_doc(ctx);
        DDoc *doc = fit.doc + i;
        doc->point = malloc((size_t)n_steps * sizeof(DPoint));
        assert(doc->point);
        for (int t = 0; t < n_steps; t++) {
            double p[256], qg[256], qr[256];
            const float *lg = val_logits + ((size_t)i * n_steps + t) * 256;
            dual_tc_step(ctx, docs[i][t], lg, p, qg, qr);
            int y = docs[i][t + 1];
            DDict *a = &ctx->dict;
            if (!doc->v || doc->n + a->n > doc->cap) {
                doc->cap = (doc->n + a->n) * 5 / 4 + 256;
                doc->v = realloc(doc->v, (size_t)doc->cap * sizeof(DTerm));
                assert(doc->v);
            }
            DPoint *e = doc->point + t;
            *e = (DPoint){a->rest, log(p[y]), log(ctx->w.raw[y]), doc->n, a->n, -1};
            memcpy(doc->v + doc->n, a->v, (size_t)a->n * sizeof(DTerm));
            for (int j = 0; j < a->n; j++) if (a->labels[j] == y) e->hit = j;
            doc->n += a->n;
            dual_tc_observe(ctx, y);
        }
    }
    memset(ctx->coef, 0, sizeof ctx->coef);
    convex_fit(d_cost, &fit, ctx->dim, ctx->coef, ctx->use_tc ? "m3_val_tc40" : "m3_val_g24");
    for (int i = 0; i < n_docs; i++) { free(fit.doc[i].v); free(fit.doc[i].point); }
    free(fit.doc);
}
