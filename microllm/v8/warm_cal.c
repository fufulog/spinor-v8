// Warm-prefill calibration & KV-eviction boundary router (warm_calibration.md).
// Fits strictly on warmfit (val id%3 != 0, 125 ext files); evaluates warmval (61) and warmtest (179).
#include "v7io.h"
#include "associative.h"
#include "transport.h"
#include <omp.h>
#define NF 26
#include "newton.h"

enum { W_LIVE12, W_EXT12, W_EXT14, W_JOINT24, W_JOINT26, W_ROUTES, W_PART = 32 };
static const char *wroute_name[W_ROUTES] = {"live12", "ext12", "ext14", "joint24", "joint26"};
static const int wroute_d0[W_ROUTES] = {12, 12, 14, 12, 12};
static const int wroute_d1[W_ROUTES] = {0, 0, 0, 12, 14};

typedef struct {
    double u[2], logbase;
    float f[2][14];
    uint8_t hit[2], exists[2], same;
} SiteW;

typedef struct {
    int d0, d1, dim, n, sample;
    double penalty;
    const SiteW *sites;
} RouteWData;

typedef struct {
    char key[8];
    int w, version;
    double coef[W_ROUTES][NF];
} WarmGates;

static inline double logrest_w(const float *z, int a, int b) {
    double mx = -INFINITY;
    for (int j = 0; j < 256; j++)
        if (j != a && j != b && z[j] > mx) mx = z[j];
    double sum = 0;
    for (int j = 0; j < 256; j++)
        if (j != a && j != b) sum += exp(z[j] - mx);
    return mx + log(sum);
}

static inline double prior_odds_w(const float *z, const double *p, int y) {
    if (y < 0) return 0;
    if (p[y] > 0 && p[y] < 0.99999) return log(p[y]) - log1p(-p[y]);
    return z[y] - logrest_w(z, y, -1);
}

static inline void features_ext14(const Match *m, double logodds, int w, float f[14]) {
    memset(f, 0, 14 * sizeof *f);
    if (m->y < 0) return;
    features12(m, logodds, f);
    if (m->distance > w) {
        f[12] = 1.0f;
        f[13] = log1pf((float)m->span);
    }
}

static inline double vote_w(const Match *m, double odds, int w, int dim, const double *coef) {
    if (m->y < 0) return 0;
    float f[14];
    if (dim == 14) features_ext14(m, odds, w, f);
    else { memset(f, 0, sizeof f); features12(m, odds, f); }
    double r = 0;
    for (int j = 0; j < dim; j++) r += f[j] * coef[j];
    return r;
}

static inline void make_site_w(SiteW *s, const Match *a, const Match *b, const float *z,
                               const double *p, int y, int w, int d0, int d1) {
    *s = (SiteW){0};
    int c = a ? a->y : -1, d = b ? b->y : -1;
    if (c < 0 && d < 0) return;
    s->exists[0] = c >= 0;
    s->exists[1] = d >= 0;
    s->same = c >= 0 && c == d;
    s->hit[0] = c == y;
    s->hit[1] = d == y;
    double pc = c >= 0 ? p[c] : 0, pd = d >= 0 && !s->same ? p[d] : 0;
    double rem = 1.0 - (pc + pd);
    if (rem > 1e-5 && (c < 0 || pc > 0) && (d < 0 || s->same || pd > 0)) {
        s->logbase = -log(rem);
        if (c >= 0) s->u[0] = log(pc) + s->logbase;
        if (d >= 0 && !s->same) s->u[1] = log(pd) + s->logbase;
    } else {
        double rest = logrest_w(z, c, d);
        if (c >= 0) { s->u[0] = z[c] - rest; s->logbase = softp8(s->u[0]); }
        if (d >= 0 && !s->same) { s->u[1] = z[d] - rest; s->logbase = lplus(s->logbase, s->u[1]); }
    }
    if (c >= 0) {
        if (d0 == 14) features_ext14(a, prior_odds_w(z, p, c), w, s->f[0]);
        else features12(a, prior_odds_w(z, p, c), s->f[0]);
    }
    if (d >= 0) {
        if (d1 == 14) features_ext14(b, prior_odds_w(z, p, d), w, s->f[1]);
        else features12(b, prior_odds_w(z, p, d), s->f[1]);
    }
}

static inline double route_loss_w(const SiteW *a, const double *w, int d0n, int d1n, Objective *o) {
    int e0 = a->exists[0], e1 = a->exists[1], same = a->same;
    if (!(e0 || e1)) return 0;
    double d0 = 0, d1 = 0;
    for (int i = 0; i < d0n; i++) d0 += a->f[0][i] * w[i];
    if (e1) for (int i = 0; i < d1n; i++) d1 += a->f[1][i] * w[d0n + i];
    double l0 = e0 ? a->u[0] + d0 + (same ? d1 : 0) : -INFINITY;
    double l1 = (e1 && !same) ? a->u[1] + d1 : -INFINITY;
    double m = fmax(0.0, fmax(l0, l1));
    double p0 = e0 ? exp(l0 - m) : 0, p1 = (e1 && !same) ? exp(l1 - m) : 0;
    double z = exp(-m) + p0 + p1;
    double delta = m + log(z) - a->logbase - a->hit[0] * d0 - a->hit[1] * d1;
    if (!o) return delta;
    p0 /= z;
    p1 = same ? p0 : p1 / z;
    double cross = same ? p0 * (1.0 - p0) : -p0 * p1;
    if (e0) {
        double v = p0 * (1.0 - p0), g = p0 - a->hit[0];
        for (int j = 0; j < d0n; j++) {
            double fj = a->f[0][j];
            if (fj == 0) continue;
            o->g[j] += fj * g;
            for (int k = 0; k <= j; k++) o->H[j][k] += fj * v * a->f[0][k];
        }
    }
    if (e1) {
        double v = p1 * (1.0 - p1), g = p1 - a->hit[1];
        for (int j = 0; j < d1n; j++) {
            double fj = a->f[1][j];
            if (fj == 0) continue;
            int idx = d0n + j;
            o->g[idx] += fj * g;
            if (e0) for (int k = 0; k < d0n; k++) o->H[idx][k] += fj * cross * a->f[0][k];
            for (int k = 0; k <= j; k++) o->H[idx][d0n + k] += fj * v * a->f[1][k];
        }
    }
    return delta;
}

static void route_obj_w(const void *ptr, const double *w, Objective *o, int deriv) {
    const RouteWData *r = ptr;
    Objective partial[W_PART] = {0};
    #pragma omp parallel for schedule(dynamic, 1)
    for (int block = 0; block < W_PART; block++) {
        Objective *p = partial + block;
        for (int j = r->n * block / W_PART; j < r->n * (block + 1) / W_PART; j++) {
            const SiteW *s = r->sites + (r->sample ? (size_t)j * r->sample : (size_t)j);
            p->nll += route_loss_w(s, w, r->d0, r->d1, deriv ? p : NULL);
        }
    }
    for (int i = 0; i < W_PART; i++) append_objective(o, partial + i);
    finalize(o, w, r->n, r->dim, deriv, r->penalty);
}

static void verify_route_w(const RouteWData *input) {
    RouteWData r = *input;
    r.sample = r.n / 2048;
    r.n = 2048;
    double w[NF];
    for (int k = 0; k < NF; k++) w[k] = 0.013 * (k - 11);
    Objective base = {0};
    route_obj_w(&r, w, &base, 1);
    double me = 0, mh = 0;
    for (int i = 0; i < r.dim; i++) {
        Objective hi = {0}, lo = {0};
        double t = w[i], eps = 1e-5;
        w[i] = t + eps; route_obj_w(&r, w, &hi, 1);
        w[i] = t - eps; route_obj_w(&r, w, &lo, 1);
        w[i] = t;
        me = fmax(me, fabs((hi.nll - lo.nll) / (2 * eps) - base.g[i]));
        for (int j = 0; j < r.dim; j++) {
            double H = i >= j ? base.H[i][j] : base.H[j][i];
            mh = fmax(mh, fabs((hi.g[j] - lo.g[j]) / (2 * eps) - H));
        }
    }
    assert(me < 1e-7 && mh < 1e-7);
    printf("  gradient abs %.3g hessian abs %.3g\n", me, mh);
}

static Study7 *open_warm(const char *part, int w) {
    Study7 *s = open7(part, w);
    int n = 0;
    for (int i = 0; i < s->n; i++)
        if (s->a[i].external) s->a[n++] = s->a[i];
    assert(n > 1);
    s->n = n;
    for (int j = 0; j < n; j++) s->a[j].other = (j + 1) % n;
    snprintf(s->split, sizeof s->split, "warm%s", part);
    char path[512], header[128];
    snprintf(path, sizeof path, "runs/v8/v7/%s.%d.csv", s->split, w);
    FILE *f = fopen(path, "r");
    assert(f && fgets(header, sizeof header, f));
    for (int i = 0; i < n; i++) {
        int id, T;
        size_t off;
        assert(fscanf(f, "%d,%zu,%d\n", &id, &off, &T) == 3);
        assert(id == s->a[i].id && s->a[i].x == s->pack + off && T == T7);
    }
    assert(fgetc(f) == EOF && !fclose(f));
    return s;
}

static void wgates_path(char path[512], int w, const char *ext) {
    snprintf(path, 512, "runs/v8/working/warm_gates.%d.%s", w, ext);
}

static void fit_warm(const Study7 *s) {
    int n = s->n * T7;
    SiteW *points[W_ROUTES];
    for (int k = 0; k < W_ROUTES; k++) {
        points[k] = calloc(n, sizeof(SiteW));
        assert(points[k]);
    }
    #pragma omp parallel
    {
        float *lg = malloc(T7 * 256 * 4);
        assert(lg);
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < s->n; i++) {
            const uint8_t *x = s->a[i].x;
            read7(s, i, lg);
            Working local = {0}, bank = {0};
            compile_lexical(&bank, x - T7, T7);
            for (int t = 0; t < T7; t++) {
                int y = x[t + 1], j = i * T7 + t;
                const float *z = lg + t * 256;
                working_observe(&local, x[t]);
                double pr[256];
                distribution(z, y, pr);
                Match cur = working_query(&local, x + t, (uint32_t)(t + 1), 0);
                Match ext = working_query(&bank, x + t, (uint32_t)(t + 1), (uint32_t)(t + 1));
                make_site_w(points[W_LIVE12] + j, &cur, NULL, z, pr, y, s->w, 12, 0);
                make_site_w(points[W_EXT12] + j, &ext, NULL, z, pr, y, s->w, 12, 0);
                make_site_w(points[W_EXT14] + j, &ext, NULL, z, pr, y, s->w, 14, 0);
                make_site_w(points[W_JOINT24] + j, &cur, &ext, z, pr, y, s->w, 12, 12);
                make_site_w(points[W_JOINT26] + j, &cur, &ext, z, pr, y, s->w, 12, 14);
            }
        }
        free(lg);
    }
    WarmGates wg = {.key = "WGAT7v1", .w = s->w, .version = 1};
    char path[512];
    wgates_path(path, s->w, "csv");
    FILE *csv = fopen(path, "wx");
    assert(csv);
    fprintf(csv, "route,labels,dim,penalty,avg_change_regularized_nats");
    for (int j = 0; j < NF; j++) fprintf(csv, ",w%d", j);
    fputs("\n", csv);
    for (int k = 0; k < W_ROUTES; k++) {
        int dim = wroute_d0[k] + wroute_d1[k];
        RouteWData r = {wroute_d0[k], wroute_d1[k], dim, n, 0, 1e-5, points[k]};
        verify_route_w(&r);
        double v = convex_fit(route_obj_w, &r, dim, wg.coef[k], wroute_name[k]);
        fprintf(csv, "%s,%d,%d,%.9g,%.12g", wroute_name[k], n, dim, r.penalty, v);
        for (int i = 0; i < NF; i++) fprintf(csv, ",%.16g", wg.coef[k][i]);
        fputs("\n", csv);
        free(points[k]);
    }
    assert(!fclose(csv));
    wgates_path(path, s->w, "bin");
    FILE *o = fopen(path, "wbx");
    assert(o && fwrite(&wg, sizeof wg, 1, o) == 1 && !fclose(o));
}

enum {
    WA_ORIG, WA_LIVE, WA_LIVE_MIX,
    WA_EXT12, WA_EXT12_MIX, WA_WR12, WA_WR12_MIX, WA_PAIR24, WA_PAIR24_MIX, WA_BAD24, WA_BAD24_MIX, WA_OVER24, WA_BADOVER24,
    WA_EXT14, WA_EXT14_MIX, WA_WR14, WA_WR14_MIX, WA_PAIR26, WA_PAIR26_MIX, WA_BAD26, WA_BAD26_MIX, WA_OVER26, WA_BADOVER26,
    WA_N
};
static const char *warm_arm[WA_N] = {
    "original", "live", "live_mix",
    "ext12", "ext12_mix", "wrong12", "wrong12_mix", "pair24", "pair24_mix", "bad24", "bad24_mix", "over24", "bad_over24",
    "ext14", "ext14_mix", "wrong14", "wrong14_mix", "pair26", "pair26_mix", "bad26", "bad26_mix", "over26", "bad_over26"
};

typedef struct {
    double loss[3][WA_N];
    double max_diff;
} WRes;

static double predict_w(const Match *a, const Match *b, int mode, int y, const float *z,
                        const double *pr, const WarmGates *g, int check, double nll, double *diff) {
    int d0 = wroute_d0[mode], d1 = wroute_d1[mode];
    SiteW s;
    make_site_w(&s, a, b, z, pr, y, g->w, d0, d1);
    double delta = route_loss_w(&s, g->coef[mode], d0, d1, NULL);
    if (check) {
        double t[256], mx = -INFINITY;
        for (int k = 0; k < 256; k++) t[k] = z[k];
        if (a && a->y >= 0) t[a->y] += vote_w(a, prior_odds_w(z, pr, a->y), g->w, d0, g->coef[mode]);
        if (b && b->y >= 0) t[b->y] += vote_w(b, prior_odds_w(z, pr, b->y), g->w, d1, g->coef[mode] + d0);
        for (int k = 0; k < 256; k++) mx = fmax(mx, t[k]);
        double d = 0;
        for (int k = 0; k < 256; k++) d += exp(t[k] - mx);
        double r = mx - t[y] + log(d) - nll;
        *diff = fmax(*diff, fabs(r - delta));
        assert(fabs(r - delta) < 1e-7);
    }
    return nll + delta;
}

static double guarded_w(double base, double score, double *odds) {
    return base - update_mix(odds, base - score);
}

static void eval_warm(const Study7 *s, const char *part) {
    char path[512];
    WarmGates g;
    wgates_path(path, s->w, "bin");
    FILE *f = fopen(path, "rb");
    assert(f && fread(&g, sizeof g, 1, f) == 1 && fgetc(f) == EOF && !fclose(f));
    assert(!memcmp(g.key, "WGAT7v1", 8) && g.w == s->w && g.version == 1);
    WRes *res = calloc(s->n, sizeof *res);
    assert(res);
    #pragma omp parallel
    {
        float *lg = malloc(T7 * 256 * 4);
        assert(lg);
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < s->n; i++) {
            const Sample7 *tr = s->a + i;
            const uint8_t *x = tr->x;
            read7(s, i, lg);
            WRes *r = res + i;
            Working local = {0}, bank = {0}, bad = {0};
            compile_lexical(&bank, x - T7, T7);
            compile_lexical(&bad, s->a[tr->other].x - T7, T7);
            double odds[13] = {0};
            for (int t = 0; t < T7; t++) {
                const float *z = lg + t * 256;
                int y = x[t + 1], seg = t < 1024 ? 0 : t < 2048 ? 1 : 2;
                double pr[256], loss[WA_N] = {0};
                double base = distribution(z, y, pr);
                working_observe(&local, x[t]);
                Match cur = working_query(&local, x + t, (uint32_t)(t + 1), 0);
                Match ext = working_query(&bank, x + t, (uint32_t)(t + 1), (uint32_t)(t + 1));
                Match badm = working_query(&bad, x + t, (uint32_t)(t + 1), (uint32_t)(t + 1));
                int chk = i < 3 || !(t % 71);
                #define PW(a, b, m) predict_w(a, b, m, y, z, pr, &g, chk, base, &r->max_diff)
                loss[WA_ORIG] = base;
                loss[WA_LIVE] = PW(&cur, NULL, W_LIVE12);
                loss[WA_LIVE_MIX] = guarded_w(base, loss[WA_LIVE], odds + 0);

                loss[WA_EXT12] = PW(&ext, NULL, W_EXT12);
                loss[WA_EXT12_MIX] = guarded_w(base, loss[WA_EXT12], odds + 1);
                loss[WA_WR12] = PW(&badm, NULL, W_EXT12);
                loss[WA_WR12_MIX] = guarded_w(base, loss[WA_WR12], odds + 2);
                loss[WA_PAIR24] = PW(&cur, &ext, W_JOINT24);
                loss[WA_PAIR24_MIX] = guarded_w(base, loss[WA_PAIR24], odds + 3);
                loss[WA_BAD24] = PW(&cur, &badm, W_JOINT24);
                loss[WA_BAD24_MIX] = guarded_w(base, loss[WA_BAD24], odds + 4);
                loss[WA_OVER24] = guarded_w(loss[WA_LIVE], loss[WA_PAIR24], odds + 5);
                loss[WA_BADOVER24] = guarded_w(loss[WA_LIVE], loss[WA_BAD24], odds + 6);

                loss[WA_EXT14] = PW(&ext, NULL, W_EXT14);
                loss[WA_EXT14_MIX] = guarded_w(base, loss[WA_EXT14], odds + 7);
                loss[WA_WR14] = PW(&badm, NULL, W_EXT14);
                loss[WA_WR14_MIX] = guarded_w(base, loss[WA_WR14], odds + 8);
                loss[WA_PAIR26] = PW(&cur, &ext, W_JOINT26);
                loss[WA_PAIR26_MIX] = guarded_w(base, loss[WA_PAIR26], odds + 9);
                loss[WA_BAD26] = PW(&cur, &badm, W_JOINT26);
                loss[WA_BAD26_MIX] = guarded_w(base, loss[WA_BAD26], odds + 10);
                loss[WA_OVER26] = guarded_w(loss[WA_LIVE], loss[WA_PAIR26], odds + 11);
                loss[WA_BADOVER26] = guarded_w(loss[WA_LIVE], loss[WA_BAD26], odds + 12);
                #undef PW
                for (int k = 0; k < WA_N; k++) {
                    assert(isfinite(loss[k]) && loss[k] >= -1e-9);
                    r->loss[seg][k] += loss[k] / M_LN2;
                }
            }
            static const int bbase[13] = {
                WA_ORIG, WA_ORIG, WA_ORIG, WA_ORIG, WA_ORIG, WA_LIVE, WA_LIVE,
                WA_ORIG, WA_ORIG, WA_ORIG, WA_ORIG, WA_LIVE, WA_LIVE
            };
            static const int balt[13] = {
                WA_LIVE, WA_EXT12, WA_WR12, WA_PAIR24, WA_BAD24, WA_PAIR24, WA_BAD24,
                WA_EXT14, WA_WR14, WA_PAIR26, WA_BAD26, WA_PAIR26, WA_BAD26
            };
            static const int bmix[13] = {
                WA_LIVE_MIX, WA_EXT12_MIX, WA_WR12_MIX, WA_PAIR24_MIX, WA_BAD24_MIX, WA_OVER24, WA_BADOVER24,
                WA_EXT14_MIX, WA_WR14_MIX, WA_PAIR26_MIX, WA_BAD26_MIX, WA_OVER26, WA_BADOVER26
            };
            for (int j = 0; j < 13; j++) {
                double l = 0, m = 0, a = 0;
                for (int h = 0; h < 3; h++) {
                    l += r->loss[h][bbase[j]];
                    m += r->loss[h][bmix[j]];
                    a += r->loss[h][balt[j]];
                }
                assert(m <= fmin(l, a) + 1.0000001 && fabs(l - m - (softp8(odds[j]) - M_LN2) / M_LN2) < 1e-7);
            }
        }
        free(lg);
    }
    snprintf(path, sizeof path, "runs/v8/working/warmcal_%s.%d.csv", part, s->w);
    f = fopen(path, "wx");
    assert(f);
    fputs("file,other,segment,n", f);
    for (int j = 0; j < WA_N; j++) fprintf(f, ",%s", warm_arm[j]);
    fputs("\n", f);
    double totals[WA_N] = {0}, worst = 0;
    for (int i = 0; i < s->n; i++) {
        WRes *r = res + i;
        const Sample7 *d = s->a + i;
        worst = fmax(worst, r->max_diff);
        for (int h = 0; h < 3; h++) {
            int length = h == 2 ? 2048 : 1024;
            fprintf(f, "%d,%d,%d,%d", d->id, s->a[d->other].id, h, length);
            for (int j = 0; j < WA_N; j++) {
                fprintf(f, ",%.12f", r->loss[h][j] / length);
                totals[j] += r->loss[h][j];
            }
            fputs("\n", f);
        }
    }
    assert(!fclose(f));
    free(res);
    printf("result warmcal_%s W%d n=%d", part, s->w, s->n);
    for (int j = 0; j < WA_N; j++) printf(" %s=%.7f", warm_arm[j], totals[j] / (s->n * T7));
    printf(" dense_err=%.3g\n", worst);
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    setvbuf(stdout, NULL, _IOLBF, 0);
    int w = atoi(argv[2]);
    Study7 *s = open_warm(argv[1], w);
    double start = omp_get_wtime();
    if (!strcmp(argv[1], "fit")) fit_warm(s);
    else eval_warm(s, argv[1]);
    printf("elapsed %.2f s\n", omp_get_wtime() - start);
    free7(s);
    return 0;
}
