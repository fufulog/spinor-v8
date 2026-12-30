// Strictly causal evaluation of Exact Edit-Bridging, Token-Realignment,
// Online Transduction & Sticky-Lag Copy Memory (TransCopy) on 41.2M Spinor-V7-4K.
// Fits strictly on warm 125-file fit split; ablates strictly on 61-file val split;
// touches locked 179-file test ONLY when explicitly invoked with 'test'.
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include "omp_shim.h"
#define HISTORY_LIB7
#include "history.c"
#include "history_stream.h"
#include "transcopy.h"

enum { TAN10 = 40, SHARDS10 = 16 };
_Static_assert(TAN10 <= NF, "TAN10 <= NF");

typedef struct { double p, x[TAN10]; } Term10;
typedef struct { int n; uint8_t labels[256]; Term10 v[256]; double rest; } Dict10;
typedef struct { double other, logp, logr; int at, n, hit; } Point10;
typedef struct { Point10 *point; Term10 *v; int n, cap; } Doc10;
typedef struct { Doc10 *doc; int rows, width, dim; double penalty; } Fit10;

typedef struct {
    int peak, nearest, all, far, slot;
    double contribution;
} Cue10;

typedef struct {
    Cue10 c[256];
    Dict10 *dict;
    const Read7 *read;
    double left;
    int k;
} Moment10;

static void collect10(void *arg, int bank, const HistorySet7 *h) {
    Moment10 *m = arg;
    const Read7 *r = m->read;
    const Slot7 *u = r->set + m->k++;
    assert(u->bank == bank && h->n == u->count && h->depth == u->depth);
    int j = fresh7(h);
    const Rates *g = r->control->g + bank;
    double w = m->left * g->h[j] + u->carry;
    m->left *= 1.0 - g->h[j];
    double l = log1p(h->depth) / 4.0, n = log(h->n) / 5.0;
    double div = log(h->diversity) / 3.0, rho = g->r[j >> 1];
    for (int y = 0; y < 256; y++) if (h->count[y]) {
        Cue10 *a = m->c + y;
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

static inline double inner10(const double *x, const double *y, int n) {
    double z = 0.0;
    for (int i = 0; i < n; i++) z += x[i] * y[i];
    return z;
}

static inline double normalize10(const Term10 *v, int n, double rest, const double *b,
                                 int dim, double mass[256], double inc[256]) {
    double peak = 0.0;
    for (int j = 0; j < n; j++) {
        double d = inner10(v[j].x, b, dim);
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

static inline double publish10(double out[256], const double raw[256], const Dict10 *a,
                               const double *b, int dim) {
    double q[256], offset[256];
    double lse = normalize10(a->v, a->n, a->rest, b, dim, q, offset), scale = exp(-lse);
    for (int y = 0; y < 256; y++) out[y] = raw[y] * scale;
    for (int j = 0; j < a->n; j++) out[a->labels[j]] = q[j];
    return lse;
}

static inline void dictionary10(Dict10 *d, const Read7 *r, const Present7 *orig,
                                Design7 spec, const double *p, const TcPred *tc) {
    d->n = 0;
    d->rest = 0.0;
    Moment10 m = {.dict = d, .read = r, .left = 1.0};
    int first = -1, second = -1;
    int in_dict[256] = {0};

    // 1. Add all v9 exact d>=4 candidates first (preserves exact v9 ordering & slots!)
    for (int i = 0; i < orig->n; i++) {
        const Origin7 *v = orig->rows + i;
        if (!spec.active[spec.united ? NEAR7 : v->lag > T7]) continue;
        int y = v->label;
        Cue10 *s = m.c + y;
        if (!s->all) {
            s->peak = v->depth;
            s->nearest = v->lag;
            s->slot = d->n;
            in_dict[y] = 1;
            d->labels[d->n] = (uint8_t)y;
            d->v[d->n++] = (Term10){.p = r->raw[y]};
            if (first < 0) first = y;
            else if (second < 0) second = y;
        }
        s->all++;
        s->far += v->lag > T7;
        if (s->nearest > (int)v->lag) s->nearest = v->lag;
    }

    // 2. Add any NEW candidate bytes proposed by TransCopy (blindspot rescues!)
    if (tc) {
        for (int y = 0; y < 256; y++) {
            if (tc->active_mask[y] && !in_dict[y]) {
                in_dict[y] = 1;
                d->labels[d->n] = (uint8_t)y;
                d->v[d->n++] = (Term10){.p = r->raw[y]};
            }
        }
    }

    if (!d->n) { d->rest = 1.0; return; }
    for (int i = 0; i < r->n; i++) m.left -= r->set[i].carry;
    if (orig->n > 0) feed7(orig, spec, collect10, &m);
    assert(m.k == r->n);
    assert(fabs(m.left - r->left) < 1e-12);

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
        Cue10 *s = m.c + y;
        double *f = d->v[i].x;
        double ry = r->raw[y];

        // Coordinates 0..23: IDENTICAL to v9 tangent7.h!
        if (s->all > 0) {
            double c = s->contribution, alpha = c / ry;
            assert(fabs(ry - m.left * p[y] - c) < 2e-12);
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
            f[18] = alpha * (s->nearest > T7);
            f[19] = f[18] * a;
            f[20] = alpha * (family9(y) == 0);
            f[21] = alpha * (family9(y) == 1);
            f[22] = f[6] * (top == y);
            f[23] = f[6] * log(p[y]) / 4.0;
        }

        // Coordinates 24..39: Multi-Channel TransCopy Counterfactual-Tangent Lift!
        if (tc && tc->active_mask[y]) {
            double c_br = tc->c_bridge[y];
            double c_gp = tc->c_gap[y];
            double c_tk = tc->c_tok[y];
            double c_tr = tc->c_trans[y];
            double c_dl = tc->c_delta[y];
            double c_sk = tc->c_sticky[y];
            double c_st = tc->c_stale[y];
            double c_tot = tc->total_mass[y];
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

static inline double check_ident10(const Dict10 *dict, const Read7 *r, const double *p) {
    double q[256], beta[TAN10] = {-1.0}, err = 0.0;
    publish10(q, r->raw, dict, beta, 1);
    for (int y = 0; y < 256; y++) err = fmax(err, fabs(q[y] - p[y]));
    beta[0] = 0.0;
    publish10(q, r->raw, dict, beta, TAN10);
    for (int y = 0; y < 256; y++) err = fmax(err, fabs(q[y] - r->raw[y]));
    return err;
}

static inline void save_terms10(Doc10 *doc, int t, const Dict10 *a, int target, double p, double r) {
    assert(p > 0 && r > 0);
    if (!doc->v || doc->n + a->n > doc->cap) {
        doc->cap = (doc->n + a->n) * 5 / 4 + 256;
        doc->v = realloc(doc->v, (size_t)doc->cap * sizeof(Term10));
        assert(doc->v);
    }
    Point10 *e = doc->point + t;
    *e = (Point10){a->rest, log(p), log(r), doc->n, a->n, -1};
    memcpy(doc->v + doc->n, a->v, (size_t)a->n * sizeof(Term10));
    for (int j = 0; j < a->n; j++) if (a->labels[j] == target) e->hit = j;
    doc->n += a->n;
}

static inline void release10(Fit10 *d) {
    for (int j = 0; j < d->rows; j++) { free(d->doc[j].v); free(d->doc[j].point); }
    free(d->doc);
    *d = (Fit10){0};
}

static inline void one10(Objective *o, const Term10 *v, const Point10 *a,
                         const double *coef, int dim, int deriv) {
    if (!a->n) { o->nll -= a->logr; return; }
    double q[256], d[256];
    double logz = normalize10(v, a->n, a->other, coef, dim, q, d);
    o->nll += logz - a->logr - (a->hit >= 0 ? d[a->hit] : 0.0);
    if (!deriv) return;
    double mean[TAN10] = {0};
    for (int j = 0; j < a->n; j++) {
        const double *x = v[j].x;
        for (int k = 0; k < dim; k++) {
            double r = q[j] * x[k];
            mean[k] += r;
            #pragma omp simd
            for (int i = 0; i <= k; i++) o->H[k][i] += r * x[i];
        }
    }
    for (int k = 0; k < dim; k++) {
        o->g[k] += mean[k] - (a->hit >= 0 ? v[a->hit].x[k] : 0.0);
        #pragma omp simd
        for (int i = 0; i <= k; i++) o->H[k][i] -= mean[k] * mean[i];
    }
}

typedef struct {
    const Fit10 *d;
    const double *params;
    int deriv, shard;
    Objective *out;
} CostJob10;

static void *cost10_worker(void *arg) {
    CostJob10 *j = (CostJob10 *)arg;
    const Fit10 *d = j->d;
    for (int row = j->shard; row < d->rows; row += SHARDS10) {
        const Doc10 *u = d->doc + row;
        for (int t = 0; t < d->width; t++) {
            const Point10 *a = u->point + t;
            one10(j->out, u->v + a->at, a, j->params, d->dim, j->deriv);
        }
    }
    return NULL;
}

static void cost10(const void *arg, const double *params, Objective *out, int deriv) {
    const Fit10 *d = arg;
    Objective z[SHARDS10] = {0};
    pthread_t th[SHARDS10];
    CostJob10 jobs[SHARDS10];
    int nt = d->rows < SHARDS10 ? d->rows : SHARDS10;
    for (int k = 0; k < nt; k++) {
        jobs[k] = (CostJob10){d, params, deriv, k, z + k};
        assert(pthread_create(&th[k], NULL, cost10_worker, &jobs[k]) == 0);
    }
    for (int k = 0; k < nt; k++) assert(pthread_join(th[k], NULL) == 0);
    for (int j = 0; j < nt; j++) append_objective(out, z + j);
    finalize(out, params, d->rows * d->width, d->dim, deriv, d->penalty);
}

static void check_grad10(Fit10 *data, int dim) {
    Fit10 d = *data;
    if (d.rows > 3) d.rows = 3;
    if (d.width > 128) d.width = 128;
    d.dim = dim;
    double u[NF] = {0};
    for (int j = 0; j < dim; j++) u[j] = 0.06 * sin((j + 1) * 1.13);
    const double eps = 2e-5;
    Objective o = {0};
    cost10(&d, u, &o, 1);
    double dg = 0.0, dh = 0.0;
    for (int j = 0; j < dim; j++) {
        double a = u[j];
        Objective m = {0}, p = {0};
        u[j] = a - eps; cost10(&d, u, &m, 1);
        u[j] = a + eps; cost10(&d, u, &p, 1);
        u[j] = a;
        dg = fmax(dg, fabs((p.nll - m.nll) / (2.0 * eps) - o.g[j]));
        for (int i = j; i < dim; i++)
            dh = fmax(dh, fabs((p.g[i] - m.g[i]) / (2.0 * eps) - o.H[i][j]));
    }
    printf("  grad/Hess finite-diff check dim=%d: max|dg|=%.3e max|dH|=%.3e\n", dim, dg, dh);
    assert(dg < 5e-7 && dh < 5e-7);
}

static inline double protect10(double *z, double p, double q) {
    double m = logistic9(*z);
    *z += log(q / p);
    return agreed(p, q, m);
}

typedef struct {
    const PanelRM *s;
    const Reader7 *r;
    const Param9 *rates;
    Design7 spec;
    Fit10 *d;
    int tc_flags, tid, nthreads;
    long long total, rescues, trans_hits;
    int peak;
    double err, tc_sec;
} BuildJob10;

static void *build10_worker(void *arg) {
    BuildJob10 *jb = (BuildJob10 *)arg;
    const PanelRM *s = jb->s;
    float *lg = malloc(T7 * 256 * sizeof(float));
    Bank64 b;
    b64_init(&b);
    ReaderState state = {0};
    ReaderTmp tmp;
    Present7 *c = malloc(sizeof *c);
    State7 *h = malloc(sizeof *h);
    Read7 *w = malloc(sizeof *w);
    Dict10 *a = malloc(sizeof *a);
    TcState *tcs = malloc(sizeof *tcs);
    TcPred *tcp = malloc(sizeof *tcp);
    assert(lg && c && h && w && a && tcs && tcp);

    for (int i = jb->tid; i < s->n; i += jb->nthreads) {
        TargetRM tgt = s->a[i];
        read_rm(s, i, lg);
        int pre = tgt.pre_len < RM_H ? tgt.pre_len : RM_H;
        b64_reset(&b);
        b64_feed(&b, tgt.x - pre, pre);
        reset_reader7(&state);
        memset(h, 0, sizeof *h);
        tc_reset(tcs, jb->tc_flags);

        Doc10 *doc = jb->d->doc + i;
        doc->point = malloc(T7 * sizeof *doc->point);
        assert(doc->point);

        for (int t = 0; t < T7; t++) {
            double z[256], q[256], out[256];
            predict_reader7(jb->r, &state, &b, tgt.x[t], lg + t * 256, &tmp, q);
            distribution(lg + 256 * t, 0, z);
            find7(&b, &state.live, c);
            history_read7(w, h, jb->rates + 1, c, jb->spec, z, out);

            if (jb->tc_flags) {
                double tt0 = omp_get_wtime();
                tc_predict(tcs, &b, &state.live, c, z, tcp);
                jb->tc_sec += omp_get_wtime() - tt0;
                dictionary10(a, w, c, jb->spec, z, tcp);
            } else {
                dictionary10(a, w, c, jb->spec, z, NULL);
            }
            jb->err = fmax(jb->err, check_ident10(a, w, z));
            if (a->n > jb->peak) jb->peak = a->n;

            int y = tgt.x[t + 1];
            if (jb->tc_flags && tcp->active_mask[y]) {
                int in_v9 = 0;
                for (int k = 0; k < c->n; k++) if (c->rows[k].label == y) { in_v9 = 1; break; }
                if (!in_v9 && tcp->total_mass[y] > 0.0) jb->rescues++;
                if (tcp->c_trans[y] > 0.0 || tcp->c_delta[y] > 0.0) jb->trans_hits++;
            }

            save_terms10(doc, t, a, y, z[y], w->raw[y]);
            history_write7(h, w, y, z[y]);
            if (jb->tc_flags) {
                double tt0 = omp_get_wtime();
                tc_observe(tcs, &b, &state.live, y, z[y]);
                jb->tc_sec += omp_get_wtime() - tt0;
            }
            write_reader7(&state, &tmp, y);
        }
        jb->total += doc->n;
    }
    b64_free(&b);
    free(c); free(h); free(w); free(lg); free(a); free(tcs); free(tcp);
    return NULL;
}

static Fit10 build_data10(const char *split, int tc_flags, long long *out_rescues,
                          long long *out_trans_hits, double *out_tc_us) {
    double t0 = omp_get_wtime();
    Design7 spec = design7("united");
    Reader7 r;
    assert(load_reader7(&r, "runs/v9/model/warm4096.reader"));
    Param9 rates[2];
    FILE *f = fopen("runs/v9/scores/history_united_raw.rates", "rb");
    assert(f && fread(rates, sizeof rates, 1, f) == 1 && !fclose(f));
    PanelRM *s = open_rm(split, T7);
    int n = s->n;
    Fit10 d = {.rows = n, .width = T7, .doc = calloc((size_t)n, sizeof *d.doc), .penalty = 1e-5};
    assert(d.doc);

    enum { NW = 12 };
    pthread_t th[NW];
    BuildJob10 jb[NW];
    int nw = n < NW ? n : NW;
    for (int k = 0; k < nw; k++) {
        jb[k] = (BuildJob10){s, &r, rates, spec, &d, tc_flags, k, nw, 0, 0, 0, 0, 0.0, 0.0};
        assert(pthread_create(&th[k], NULL, build10_worker, &jb[k]) == 0);
    }
    long long total = 0, rescues = 0, trans_hits = 0;
    int peak = 0;
    double err = 0.0, tc_sec = 0.0;
    for (int k = 0; k < nw; k++) {
        assert(pthread_join(th[k], NULL) == 0);
        total += jb[k].total;
        rescues += jb[k].rescues;
        trans_hits += jb[k].trans_hits;
        if (jb[k].peak > peak) peak = jb[k].peak;
        if (jb[k].err > err) err = jb[k].err;
        tc_sec += jb[k].tc_sec;
    }

    if (out_rescues) *out_rescues = rescues;
    if (out_trans_hits) *out_trans_hits = trans_hits;
    if (out_tc_us) *out_tc_us = tc_sec * 1e6 / ((double)n * T7);
    printf("data %-4s flags=0x%02x rows=%d mean_dict=%.3f peak=%d rescues=%lld trans_hits=%lld max_id=%.3e tc_us/B=%.2f wall=%.2fs\n",
           split, tc_flags, n, (double)total / ((double)n * T7), peak, rescues, trans_hits,
           err, tc_sec * 1e6 / ((double)n * T7), omp_get_wtime() - t0);
    assert(err < 1e-12);
    free_rm(s);
    return d;
}

typedef struct {
    double parent, internal, t_bpb, g_bpb;
    double *per_doc_g;
} Eval10;

static Eval10 eval_head10(const Fit10 *d, const double *coef, int dim, const char *csv_path) {
    FILE *f = csv_path ? fopen(csv_path, "w") : NULL;
    if (f) fputs("window,parent,internal,t_bpb,g_bpb\n", f);
    Eval10 ev = {0};
    ev.per_doc_g = calloc((size_t)d->rows, sizeof(double));
    for (int i = 0; i < d->rows; i++) {
        const Doc10 *u = d->doc + i;
        double z = 0.0, bp = 0.0, br = 0.0, bt = 0.0, bg = 0.0;
        for (int j = 0; j < d->width; j++) {
            const Point10 *a = u->point + j;
            double p = exp(a->logp), r = exp(a->logr);
            double mass[256], inc[256];
            double lse = a->n ? normalize10(u->v + a->at, a->n, a->other, coef, dim, mass, inc) : 0.0;
            double q = a->n ? exp(a->logr + (a->hit >= 0 ? inc[a->hit] : 0.0) - lse) : r;
            assert(q > 0.0 && q < 1.0000001);
            bp -= a->logp;
            br -= a->logr;
            bt -= log(q);
            bg -= log(protect10(&z, p, q));
            assert(bg <= fmin(bt, bp) + M_LN2 + 1e-7);
        }
        double s = 1.0 / (d->width * M_LN2);
        ev.parent += bp * s / d->rows;
        ev.internal += br * s / d->rows;
        ev.t_bpb += bt * s / d->rows;
        ev.g_bpb += bg * s / d->rows;
        ev.per_doc_g[i] = bg * s;
        if (f) fprintf(f, "%d,%.12f,%.12f,%.12f,%.12f\n", i, bp * s, br * s, bt * s, bg * s);
    }
    if (f) assert(!fclose(f));
    return ev;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    const char *mode = argc >= 2 ? argv[1] : "ablate_val";

    if (strcmp(mode, "ablate_val") == 0) {
        struct { const char *name; int flags; int dim; } arms[] = {
            {"v9_g24_baseline", 0, 24},
            {"edit_only",       TC_F_EDIT, 40},
            {"edit+tok",        TC_F_EDIT | TC_F_TOK, 40},
            {"edit+tok+sync",   TC_F_EDIT | TC_F_TOK | TC_F_SYNC, 40},
            {"+trans",          TC_F_EDIT | TC_F_TOK | TC_F_SYNC | TC_F_TRANS, 40},
            {"+trans+delta",    TC_F_EDIT | TC_F_TOK | TC_F_SYNC | TC_F_TRANS | TC_F_DELTA, 40},
            {"all_transcopy_v2",TC_F_ALL, 40},
        };
        int n_arms = (int)(sizeof arms / sizeof arms[0]);
        Eval10 base_ev = {0};

        for (int a = 0; a < n_arms; a++) {
            printf("\n=== ARM %d: %s (flags=0x%02x, dim=%d) ===\n", a, arms[a].name, arms[a].flags, arms[a].dim);
            Fit10 tr = build_data10("fit", arms[a].flags, NULL, NULL, NULL);
            if (a == 0 || a == n_arms - 1) check_grad10(&tr, arms[a].dim);
            double coef[NF] = {0};
            tr.dim = arms[a].dim;
            convex_fit(cost10, &tr, arms[a].dim, coef, arms[a].name);
            release10(&tr);

            Fit10 va = build_data10("val", arms[a].flags, NULL, NULL, NULL);
            char csv[256];
            snprintf(csv, sizeof csv, "runs/v10/transcopy_%s.val.csv", arms[a].name);
            Eval10 ev = eval_head10(&va, coef, arms[a].dim, csv);
            release10(&va);

            if (a == 0) {
                base_ev = ev;
                printf("RESULT %-16s val: parent=%.6f t=%2d=%.6f g=%2d=%.6f (BASELINE)\n",
                       arms[a].name, ev.parent, arms[a].dim, ev.t_bpb, arms[a].dim, ev.g_bpb);
            } else {
                int wins = 0;
                for (int i = 0; i < 61; i++) if (ev.per_doc_g[i] < base_ev.per_doc_g[i]) wins++;
                printf("RESULT %-16s val: parent=%.6f t=%2d=%.6f g=%2d=%.6f  delta_vs_g24=%+.6f  wins=%d/61\n",
                       arms[a].name, ev.parent, arms[a].dim, ev.t_bpb, arms[a].dim, ev.g_bpb,
                       base_ev.g_bpb - ev.g_bpb, wins);
                if (a == n_arms - 1) {
                    printf("  Fitted new weights b[24..39]:\n");
                    static const char *fnm[16] = {
                        "G_bridge","G_gap","G_tok","G_trans","G_delta","G_sticky",
                        "alpha_tc","alpha*logp","G_trans_hi","alpha*rescue","alpha*depth",
                        "alpha*logw","alpha*ed_ema","G_br_rescue","alpha*ent","stale_ovr"
                    };
                    for (int k = 0; k < 16; k++) printf("    b[%2d] %-12s = %+.5f\n", 24 + k, fnm[k], coef[24 + k]);
                }
                free(ev.per_doc_g);
            }
        }
        free(base_ev.per_doc_g);
    } else if (strcmp(mode, "lock_test") == 0) {
        int flags = argc >= 3 ? (int)strtol(argv[2], NULL, 0) : TC_F_ALL;
        printf("=== LOCKED TEST EVALUATION (flags=0x%02x, fit strictly on 125-file fit) ===\n", flags);
        Fit10 tr0 = build_data10("fit", 0, NULL, NULL, NULL);
        double c0[NF] = {0}; tr0.dim = 24;
        convex_fit(cost10, &tr0, 24, c0, "v9_g24");
        release10(&tr0);

        Fit10 tr1 = build_data10("fit", flags, NULL, NULL, NULL);
        check_grad10(&tr1, 40);
        double c1[NF] = {0}; tr1.dim = 40;
        convex_fit(cost10, &tr1, 40, c1, "transcopy40");
        release10(&tr1);

        // Save weights cleanly
        FILE *wf = fopen("runs/v10/transcopy40.weights", "wb");
        assert(wf && fwrite(c1, sizeof(double), 40, wf) == 40 && !fclose(wf));

        Fit10 te0 = build_data10("test", 0, NULL, NULL, NULL);
        Eval10 e0 = eval_head10(&te0, c0, 24, "runs/v10/transcopy_v9_g24.test.csv");
        release10(&te0);

        Fit10 te1 = build_data10("test", flags, NULL, NULL, NULL);
        Eval10 e1 = eval_head10(&te1, c1, 40, "runs/v10/transcopy_all.test.csv");
        release10(&te1);

        int wins = 0;
        for (int i = 0; i < 179; i++) if (e1.per_doc_g[i] < e0.per_doc_g[i]) wins++;
        printf("LOCKED TEST (n=179): parent=%.6f  v9_g24=%.6f  transcopy_g40=%.6f  delta=%+.6f  wins=%d/179\n",
               e0.parent, e0.g_bpb, e1.g_bpb, e0.g_bpb - e1.g_bpb, wins);
        free(e0.per_doc_g); free(e1.per_doc_g);
    } else if (strcmp(mode, "ablate_test") == 0) {
        struct { const char *name; int flags; int dim; } arms[] = {
            {"v9_g24_baseline", 0, 24},
            {"edit_only",       TC_F_EDIT, 40},
            {"edit+tok",        TC_F_EDIT | TC_F_TOK, 40},
            {"edit+tok+sync",   TC_F_EDIT | TC_F_TOK | TC_F_SYNC, 40},
            {"+trans",          TC_F_EDIT | TC_F_TOK | TC_F_SYNC | TC_F_TRANS, 40},
            {"+trans+delta",    TC_F_EDIT | TC_F_TOK | TC_F_SYNC | TC_F_TRANS | TC_F_DELTA, 40},
            {"all_transcopy_v2",TC_F_ALL, 40},
        };
        int n_arms = (int)(sizeof arms / sizeof arms[0]);
        for (int a = 0; a < n_arms; a++) {
            Fit10 tr = build_data10("fit", arms[a].flags, NULL, NULL, NULL);
            double coef[NF] = {0};
            tr.dim = arms[a].dim;
            convex_fit(cost10, &tr, arms[a].dim, coef, arms[a].name);
            release10(&tr);
            long long rescues = 0, thits = 0; double tc_us = 0.0;
            Fit10 te = build_data10("test", arms[a].flags, &rescues, &thits, &tc_us);
            char csv[256];
            snprintf(csv, sizeof csv, "runs/v10/transcopy_%s.test.csv", arms[a].name);
            Eval10 ev = eval_head10(&te, coef, arms[a].dim, csv);
            release10(&te);
            printf("TEST_ARM %-16s t=%.6f g=%.6f rescues=%lld trans_hits=%lld tc_us/B=%.2f\n",
                   arms[a].name, ev.t_bpb, ev.g_bpb, rescues, thits, tc_us);
            free(ev.per_doc_g);
        }
    }
    return 0;
}
