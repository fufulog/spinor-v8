// Bounded long-prefix lexical memory (4K / 16K / 64K / far-only) on warm-prefilled V7-4K.
#include "v7io.h"
#include "associative.h"
#include "transport.h"
#include <omp.h>
#include <time.h>
#define NF 26
#include "newton.h"

enum { MAX_H = 65536, MAX_IDX = 16384, LP_PART = 32 };

// Parameterized bounded exact-byte lexical ring buffer.
// H=4096 (1024 buckets) -> 16 KiB; H=16384 (4096) -> 64 KiB; H=65536 (16384) -> 256 KiB.
typedef struct {
    uint32_t H, idx_size, shift, used;
    uint8_t *text;
    uint16_t *prev;
    uint32_t *head;
} Bank;

static size_t bank_footprint(uint32_t H, uint32_t idx_size) {
    return (size_t)H * sizeof(uint8_t) + (size_t)H * sizeof(uint16_t) + (size_t)idx_size * sizeof(uint32_t);
}

static void bank_init(Bank *b, uint32_t H) {
    assert(H == 4096 || H == 16384 || H == 65536);
    b->H = H;
    b->idx_size = H / 4;
    b->shift = H == 4096 ? 22u : (H == 16384 ? 20u : 18u);
    b->used = 0;
    b->text = calloc(H, 1);
    b->prev = calloc(H, sizeof(uint16_t));
    b->head = calloc(b->idx_size, sizeof(uint32_t));
    assert(b->text && b->prev && b->head);
}

static void bank_free(Bank *b) {
    free(b->text); free(b->prev); free(b->head);
    memset(b, 0, sizeof *b);
}

static inline uint32_t bank_slot4(uint32_t shift, uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    uint32_t h = (uint32_t)a | ((uint32_t)b << 8) | ((uint32_t)c << 16) | ((uint32_t)d << 24);
    return (h * 2654435761u) >> shift;
}

static inline void bank_observe(Bank *b, uint8_t v) {
    const uint32_t t = b->used, mask = b->H - 1;
    if (t >= 4) {
        uint32_t s = bank_slot4(b->shift, b->text[(t - 4) & mask], b->text[(t - 3) & mask],
                                b->text[(t - 2) & mask], b->text[(t - 1) & mask]);
        uint32_t old = b->head[s];
        b->prev[(t - 1) & mask] = (old && t - old < b->H) ? (uint16_t)(t - old) : 0;
        b->head[s] = t;
    }
    b->text[t & mask] = v;
    b->used = t + 1;
}

static void bank_compile(Bank *b, const uint8_t *x, size_t n) {
    b->used = 0;
    memset(b->head, 0, b->idx_size * sizeof(uint32_t));
    if (n > b->H) { x += (n - b->H); n = b->H; }
    for (size_t t = 0; t < n; t++) bank_observe(b, x[t]);
}

static inline Match bank_query(const Bank *b, const uint8_t *end, uint32_t n, uint32_t gap) {
    Match m = {.y = -1};
    if (n < 4 || b->used < 5) return m;
    const uint32_t mask = b->H - 1;
    const uint32_t floor = b->used > b->H ? b->used - b->H : 0;
    uint32_t ptr = b->head[bank_slot4(b->shift, end[-3], end[-2], end[-1], end[0])];
    uint8_t observed[MAX_CAND], len[MAX_CAND];
    const uint32_t cap = n < MATCH_LIMIT ? n : MATCH_LIMIT;
    for (int scans = 0; scans < MAX_CAND && ptr >= floor + 4; scans++) {
        uint32_t j = ptr - 1;
        uint32_t stop = ptr - floor < cap ? ptr - floor : cap;
        uint32_t l = 0;
        while (l < stop && end[-(int)l] == b->text[(j - l) & mask]) l++;
        if (l >= 4) {
            int y = b->text[ptr & mask];
            observed[m.total] = (uint8_t)y;
            len[m.total++] = (uint8_t)l;
            if ((int)l > m.span) {
                m.y = y; m.span = (int)l; m.distance = (int)(b->used - ptr + gap);
            }
        }
        uint32_t p = b->prev[j & mask];
        if (!p) break;
        assert(p < ptr);
        ptr -= p;
    }
    for (int i = 0; i < m.total; i++) {
        if (observed[i] == m.y) m.votes++;
        else if (len[i] > m.rival) m.rival = len[i];
    }
    return m;
}

static void verify_bank(const uint8_t *buf, size_t n) {
    // 1. Exact match vs associative.h at H=4096
    Bank b4; bank_init(&b4, 4096);
    Working w0 = {0};
    compile_lexical(&w0, buf, 4096);
    bank_compile(&b4, buf, 4096);
    for (int t = 0; t < 4096; t++) {
        Match a = working_query(&w0, buf + 4096 + t, (uint32_t)(t + 1), (uint32_t)(t + 1));
        Match c = bank_query(&b4, buf + 4096 + t, (uint32_t)(t + 1), (uint32_t)(t + 1));
        assert(a.y == c.y && a.span == c.span && a.distance == c.distance &&
               a.total == c.total && a.votes == c.votes && a.rival == c.rival);
    }
    bank_free(&b4);

    // 2. Exact match vs brute force at H=65536 (including wraparound on >70KB input)
    assert(n >= 74000);
    Bank b64; bank_init(&b64, 65536);
    const size_t src_len = 70000;
    bank_compile(&b64, buf, src_len);
    const uint8_t *win = buf + (src_len - 65536);
    for (int t = 0; t < 512; t++) {
        const uint8_t *q = buf + src_len + t;
        uint32_t qn = (uint32_t)(t + 1), gap = qn;
        Match got = bank_query(&b64, q, qn, gap);
        Match ref = {.y = -1};
        if (qn >= 4) {
            uint8_t obs[MAX_CAND], lens[MAX_CAND];
            int scans = 0;
            uint32_t cap = qn < MATCH_LIMIT ? qn : MATCH_LIMIT;
            uint32_t hq = bank_slot4(18u, q[-3], q[-2], q[-1], q[0]);
            for (int ptr = 65535; ptr >= 4 && scans < MAX_CAND; ptr--) {
                if (bank_slot4(18u, win[ptr - 4], win[ptr - 3], win[ptr - 2], win[ptr - 1]) != hq) continue;
                scans++;
                uint32_t stop = (uint32_t)ptr < cap ? (uint32_t)ptr : cap;
                uint32_t l = 0;
                while (l < stop && q[-(int)l] == win[ptr - 1 - (int)l]) l++;
                if (l >= 4) {
                    int y = win[ptr];
                    obs[ref.total] = (uint8_t)y;
                    lens[ref.total++] = (uint8_t)l;
                    if ((int)l > ref.span) {
                        ref.y = y; ref.span = (int)l; ref.distance = (int)(65536 - ptr + gap);
                    }
                }
            }
            for (int i = 0; i < ref.total; i++) {
                if (obs[i] == ref.y) ref.votes++;
                else if (lens[i] > ref.rival) ref.rival = lens[i];
            }
        }
        assert(got.y == ref.y && got.span == ref.span && got.distance == ref.distance &&
               got.total == ref.total && got.votes == ref.votes && got.rival == ref.rival);
    }
    bank_free(&b64);
    printf("OK bank_verify: H=4096 exact match associative.h (4096q), H=65536 wrap brute-force exact (512q), sizes 16/64/256 KiB\n");
}

// Same SiteW / WarmGates math as warm_cal.c
enum { W_LIVE12, W_EXT12, W_EXT14, W_JOINT24, W_JOINT26, W_ROUTES };
typedef struct {
    char key[8];
    int w, version;
    double coef[W_ROUTES][NF];
} WarmGates;

typedef struct {
    double u[2], logbase;
    float f[2][14];
    uint8_t hit[2], exists[2], same;
} SiteLP;

typedef struct {
    int n, sample;
    double penalty;
    const SiteLP *sites;
} RouteLP;

static inline double logrest_lp(const float *z, int a, int b) {
    double mx = -INFINITY;
    for (int j = 0; j < 256; j++)
        if (j != a && j != b && z[j] > mx) mx = z[j];
    double sum = 0;
    for (int j = 0; j < 256; j++)
        if (j != a && j != b) sum += exp(z[j] - mx);
    return mx + log(sum);
}

static inline double prior_odds_lp(const float *z, const double *p, int y) {
    if (y < 0) return 0;
    if (p[y] > 0 && p[y] < 0.99999) return log(p[y]) - log1p(-p[y]);
    return z[y] - logrest_lp(z, y, -1);
}

static inline void feat_ext14(const Match *m, double odds, int w, float f[14]) {
    memset(f, 0, 14 * sizeof *f);
    if (m->y < 0) return;
    features12(m, odds, f);
    if (m->distance > w) {
        f[12] = 1.0f;
        f[13] = log1pf((float)m->span);
    }
}

static inline void make_site26(SiteLP *s, const Match *a, const Match *b, const float *z,
                               const double *p, int y, int w) {
    *s = (SiteLP){0};
    int c = a ? a->y : -1, d = b ? b->y : -1;
    if (c < 0 && d < 0) return;
    s->exists[0] = c >= 0; s->exists[1] = d >= 0; s->same = c >= 0 && c == d;
    s->hit[0] = c == y; s->hit[1] = d == y;
    double pc = c >= 0 ? p[c] : 0, pd = d >= 0 && !s->same ? p[d] : 0;
    double rem = 1.0 - (pc + pd);
    if (rem > 1e-5 && (c < 0 || pc > 0) && (d < 0 || s->same || pd > 0)) {
        s->logbase = -log(rem);
        if (c >= 0) s->u[0] = log(pc) + s->logbase;
        if (d >= 0 && !s->same) s->u[1] = log(pd) + s->logbase;
    } else {
        double rest = logrest_lp(z, c, d);
        if (c >= 0) { s->u[0] = z[c] - rest; s->logbase = softp8(s->u[0]); }
        if (d >= 0 && !s->same) { s->u[1] = z[d] - rest; s->logbase = lplus(s->logbase, s->u[1]); }
    }
    if (c >= 0) features12(a, prior_odds_lp(z, p, c), s->f[0]);
    if (d >= 0) feat_ext14(b, prior_odds_lp(z, p, d), w, s->f[1]);
}

static inline double loss26(const SiteLP *a, const double *w, Objective *o) {
    int e0 = a->exists[0], e1 = a->exists[1], same = a->same;
    if (!(e0 || e1)) return 0;
    double d0 = 0, d1 = 0;
    for (int i = 0; i < 12; i++) d0 += a->f[0][i] * w[i];
    if (e1) for (int i = 0; i < 14; i++) d1 += a->f[1][i] * w[12 + i];
    double l0 = e0 ? a->u[0] + d0 + (same ? d1 : 0) : -INFINITY;
    double l1 = (e1 && !same) ? a->u[1] + d1 : -INFINITY;
    double m = fmax(0.0, fmax(l0, l1));
    double p0 = e0 ? exp(l0 - m) : 0, p1 = (e1 && !same) ? exp(l1 - m) : 0;
    double z = exp(-m) + p0 + p1;
    double delta = m + log(z) - a->logbase - a->hit[0] * d0 - a->hit[1] * d1;
    if (!o) return delta;
    p0 /= z; p1 = same ? p0 : p1 / z;
    double cross = same ? p0 * (1.0 - p0) : -p0 * p1;
    if (e0) {
        double v = p0 * (1.0 - p0), g = p0 - a->hit[0];
        for (int j = 0; j < 12; j++) {
            double fj = a->f[0][j]; if (fj == 0) continue;
            o->g[j] += fj * g;
            for (int k = 0; k <= j; k++) o->H[j][k] += fj * v * a->f[0][k];
        }
    }
    if (e1) {
        double v = p1 * (1.0 - p1), g = p1 - a->hit[1];
        for (int j = 0; j < 14; j++) {
            double fj = a->f[1][j]; if (fj == 0) continue;
            int idx = 12 + j;
            o->g[idx] += fj * g;
            if (e0) for (int k = 0; k < 12; k++) o->H[idx][k] += fj * cross * a->f[0][k];
            for (int k = 0; k <= j; k++) o->H[idx][12 + k] += fj * v * a->f[1][k];
        }
    }
    return delta;
}

static void obj26(const void *ptr, const double *w, Objective *o, int deriv) {
    const RouteLP *r = ptr;
    Objective partial[LP_PART] = {0};
    #pragma omp parallel for schedule(dynamic, 1)
    for (int blk = 0; blk < LP_PART; blk++) {
        Objective *p = partial + blk;
        for (int j = r->n * blk / LP_PART; j < r->n * (blk + 1) / LP_PART; j++) {
            const SiteLP *s = r->sites + (r->sample ? (size_t)j * r->sample : (size_t)j);
            p->nll += loss26(s, w, deriv ? p : NULL);
        }
    }
    for (int i = 0; i < LP_PART; i++) append_objective(o, partial + i);
    finalize(o, w, r->n, NF, deriv, r->penalty);
}

static void verify26(const RouteLP *input) {
    RouteLP r = *input;
    r.sample = r.n / 2048; r.n = 2048;
    double w[NF]; for (int k = 0; k < NF; k++) w[k] = 0.013 * (k - 11);
    Objective base = {0}; obj26(&r, w, &base, 1);
    double me = 0, mh = 0;
    for (int i = 0; i < NF; i++) {
        Objective hi = {0}, lo = {0}; double t = w[i], eps = 1e-5;
        w[i] = t + eps; obj26(&r, w, &hi, 1);
        w[i] = t - eps; obj26(&r, w, &lo, 1); w[i] = t;
        me = fmax(me, fabs((hi.nll - lo.nll) / (2 * eps) - base.g[i]));
        for (int j = 0; j < NF; j++) {
            double H = i >= j ? base.H[i][j] : base.H[j][i];
            mh = fmax(mh, fabs((hi.g[j] - lo.g[j]) / (2 * eps) - H));
        }
    }
    assert(me < 1e-7 && mh < 1e-7);
    printf("  verify26 grad=%.3g hess=%.3g\n", me, mh);
}

typedef struct {
    int id, other;
    const uint8_t *x, *body;
    size_t pre_len;
} DocLP;

typedef struct {
    int n, w;
    char split[16];
    uint8_t *pack;
    DocLP a[MAX_FILES7];
} PanelLP;

static PanelLP *open_panel(const char *part, int w) {
    int fit = !strcmp(part, "fit"), val = !strcmp(part, "val");
    assert(fit || val || !strcmp(part, "test"));
    PanelLP *s = calloc(1, sizeof *s); assert(s); s->w = w;
    snprintf(s->split, sizeof s->split, "warm%s", part);
    char path[512];
    snprintf(path, sizeof path, "data/blood_%s.bin", (fit || val) ? "val" : "test");
    FILE *f = fopen(path, "rb"); assert(f && !fseek(f, 0, SEEK_END));
    long len = ftell(f); assert(len > 0); rewind(f);
    s->pack = malloc(len); assert(s->pack && fread(s->pack, 1, len, f) == (size_t)len && !fclose(f));
    Document *doc = NULL;
    int ndoc = documents(s->pack, len, &doc, 0);
    snprintf(path, sizeof path, "runs/v8/v7/%s.%d.csv", s->split, w);
    f = fopen(path, "r"); assert(f);
    char hdr[128]; assert(fgets(hdr, sizeof hdr, f));
    for (int i = 0; i < ndoc; i++) {
        size_t begin = doc[i].body + 128;
        if (doc[i].end < begin + T7 + 1) continue;
        size_t off = begin + (doc[i].end - begin - T7 - 1) / 2;
        if (off < begin + T7) continue;
        if ((fit && i % 3 == 0) || (val && i % 3 != 0)) continue;
        int id, T; size_t foff;
        assert(fscanf(f, "%d,%zu,%d\n", &id, &foff, &T) == 3);
        assert(id == i && foff == off && T == T7);
        s->a[s->n++] = (DocLP){i, -1, s->pack + off, s->pack + doc[i].body, off - doc[i].body};
    }
    assert(fgetc(f) == EOF && !fclose(f));
    for (int j = 0; j < s->n; j++) s->a[j].other = (j + 1) % s->n;
    free(doc);
    return s;
}

static void read_lp(const PanelLP *s, int i, float *lg) {
    char path[512];
    snprintf(path, sizeof path, "runs/v8/v7/%s.%d.%04d.f32", s->split, s->w, s->a[i].id);
    FILE *f = fopen(path, "rb"); assert(f);
    assert(fread(lg, sizeof(float), T7 * V7, f) == T7 * V7 && fgetc(f) == EOF && !fclose(f));
}

static void compile_doc_bank(Bank *b, const DocLP *d, int mode) {
    // mode: 0=B4 [-4K,0), 1=B16 [-16K,0), 2=B64 [-64K,0), 3=FAR64 [-68K,-4K)
    if (mode == 0) {
        bank_compile(b, d->x - T7, T7);
    } else if (mode == 1 || mode == 2) {
        size_t take = d->pre_len < b->H ? d->pre_len : b->H;
        bank_compile(b, d->x - take, take);
    } else {
        size_t far = d->pre_len > T7 ? d->pre_len - T7 : 0;
        size_t take = far < b->H ? far : b->H;
        bank_compile(b, d->x - T7 - take, take);
    }
}

static double pred_joint26(const Match *a, const Match *b, int y, const float *z, const double *pr,
                           int w, const double *coef, int chk, double nll, double *diff) {
    SiteLP s; make_site26(&s, a, b, z, pr, y, w);
    double delta = loss26(&s, coef, NULL);
    if (chk) {
        double t[256], mx = -INFINITY;
        for (int k = 0; k < 256; k++) t[k] = z[k];
        if (a && a->y >= 0) t[a->y] += vote12(a, prior_odds_lp(z, pr, a->y), coef);
        if (b && b->y >= 0) {
            float f[14]; feat_ext14(b, prior_odds_lp(z, pr, b->y), w, f);
            double v = 0; for (int j = 0; j < 14; j++) v += f[j] * coef[12 + j];
            t[b->y] += v;
        }
        for (int k = 0; k < 256; k++) mx = fmax(mx, t[k]);
        double d = 0; for (int k = 0; k < 256; k++) d += exp(t[k] - mx);
        double r = mx - t[y] + log(d) - nll;
        *diff = fmax(*diff, fabs(r - delta));
        assert(fabs(r - delta) < 1e-7);
    }
    return nll + delta;
}

static double pred_live12(const Match *a, int y, const float *z, const double *pr,
                          int w, const double *coef) {
    double c26[NF] = {0};
    memcpy(c26, coef, 12 * sizeof(double));
    SiteLP s; make_site26(&s, a, NULL, z, pr, y, w);
    return -log(1.0) + loss26(&s, c26, NULL);
}

static const char *mode_name[4] = {"b4", "b16", "b64", "far64"};
static const uint32_t mode_H[4] = {4096, 16384, 65536, 65536};

static void fit_bank_coef(const PanelLP *s, int mode, double out_coef[NF]) {
    int n = s->n * T7;
    SiteLP *sites = calloc(n, sizeof(SiteLP)); assert(sites);
    uint32_t H = mode_H[mode];
    uint32_t extra_gap = (mode == 3) ? T7 : 0;
    #pragma omp parallel
    {
        float *lg = malloc(T7 * 256 * 4); assert(lg);
        Bank bk; bank_init(&bk, H);
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < s->n; i++) {
            const DocLP *d = s->a + i;
            read_lp(s, i, lg);
            Working local = {0};
            compile_doc_bank(&bk, d, mode);
            for (int t = 0; t < T7; t++) {
                int y = d->x[t + 1], j = i * T7 + t;
                const float *z = lg + t * 256;
                double pr[256]; distribution(z, y, pr);
                working_observe(&local, d->x[t]);
                Match cur = working_query(&local, d->x + t, (uint32_t)(t + 1), 0);
                Match ext = bank_query(&bk, d->x + t, (uint32_t)(t + 1), (uint32_t)(t + 1) + extra_gap);
                make_site26(sites + j, &cur, &ext, z, pr, y, s->w);
            }
        }
        bank_free(&bk); free(lg);
    }
    RouteLP r = {n, 0, 1e-5, sites};
    verify26(&r);
    double v = convex_fit(obj26, &r, NF, out_coef, mode_name[mode]);
    printf("  fitted %s W=%d nats=%.8f evict=[%+.4f,%+.4f]\n", mode_name[mode], s->w, v, out_coef[24], out_coef[25]);
    free(sites);
}

enum {
    LP_ORIG, LP_LIVE,
    LP_B4_PAIR, LP_B4_OVER,
    LP_B16_XFER_PAIR, LP_B16_XFER_OVER, LP_B16_FIT_PAIR, LP_B16_FIT_OVER, LP_B16_BAD_OVER,
    LP_B64_XFER_PAIR, LP_B64_XFER_OVER, LP_B64_FIT_PAIR, LP_B64_FIT_OVER, LP_B64_BAD_OVER,
    LP_FAR_XFER_PAIR, LP_FAR_XFER_OVER, LP_FAR_FIT_PAIR, LP_FAR_FIT_OVER, LP_FAR_BAD_OVER,
    LP_N
};
static const char *lp_arm[LP_N] = {
    "original", "live",
    "b4_pair", "b4_over",
    "b16_xfer_pair", "b16_xfer_over", "b16_fit_pair", "b16_fit_over", "b16_bad_over",
    "b64_xfer_pair", "b64_xfer_over", "b64_fit_pair", "b64_fit_over", "b64_bad_over",
    "far_xfer_pair", "far_xfer_over", "far_fit_pair", "far_fit_over", "far_bad_over"
};

typedef struct {
    double loss[3][LP_N];
    int hits[4][2]; // sites, hits per bank mode
    double max_diff;
} LPRes;

static double guarded_lp(double base, double score, double *odds) {
    return base - update_mix(odds, base - score);
}

static void eval_panel(const PanelLP *s, const char *part, const double live12[12],
                       const double coef[4][NF]) {
    LPRes *res = calloc(s->n, sizeof *res); assert(res);
    #pragma omp parallel
    {
        float *lg = malloc(T7 * 256 * 4); assert(lg);
        Bank bk[4], bad[4];
        for (int m = 0; m < 4; m++) { bank_init(&bk[m], mode_H[m]); bank_init(&bad[m], mode_H[m]); }
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < s->n; i++) {
            const DocLP *d = s->a + i, *od = s->a + d->other;
            read_lp(s, i, lg);
            LPRes *r = res + i;
            Working local = {0};
            for (int m = 0; m < 4; m++) {
                compile_doc_bank(&bk[m], d, m);
                compile_doc_bank(&bad[m], od, m);
            }
            double odds[10] = {0};
            for (int t = 0; t < T7; t++) {
                const float *z = lg + t * 256;
                int y = d->x[t + 1], seg = t < 1024 ? 0 : t < 2048 ? 1 : 2;
                double pr[256], loss[LP_N] = {0};
                double base = distribution(z, y, pr);
                working_observe(&local, d->x[t]);
                Match cur = working_query(&local, d->x + t, (uint32_t)(t + 1), 0);
                Match em[4], bm[4];
                for (int m = 0; m < 4; m++) {
                    uint32_t gap = (uint32_t)(t + 1) + (m == 3 ? T7 : 0);
                    em[m] = bank_query(&bk[m], d->x + t, (uint32_t)(t + 1), gap);
                    bm[m] = bank_query(&bad[m], d->x + t, (uint32_t)(t + 1), gap);
                    r->hits[m][0] += em[m].y >= 0;
                    r->hits[m][1] += em[m].y == y;
                }
                int chk = i < 3 || !(t % 127);
                loss[LP_ORIG] = base;
                loss[LP_LIVE] = base + pred_live12(&cur, y, z, pr, s->w, live12);
                #define P26(e, c) pred_joint26(&cur, e, y, z, pr, s->w, c, chk, base, &r->max_diff)
                loss[LP_B4_PAIR] = P26(&em[0], coef[0]);
                loss[LP_B4_OVER] = guarded_lp(loss[LP_LIVE], loss[LP_B4_PAIR], odds + 0);

                loss[LP_B16_XFER_PAIR] = P26(&em[1], coef[0]);
                loss[LP_B16_XFER_OVER] = guarded_lp(loss[LP_LIVE], loss[LP_B16_XFER_PAIR], odds + 1);
                loss[LP_B16_FIT_PAIR]  = P26(&em[1], coef[1]);
                loss[LP_B16_FIT_OVER]  = guarded_lp(loss[LP_LIVE], loss[LP_B16_FIT_PAIR], odds + 2);
                double bad16 = P26(&bm[1], coef[1]);
                loss[LP_B16_BAD_OVER]  = guarded_lp(loss[LP_LIVE], bad16, odds + 3);

                loss[LP_B64_XFER_PAIR] = P26(&em[2], coef[0]);
                loss[LP_B64_XFER_OVER] = guarded_lp(loss[LP_LIVE], loss[LP_B64_XFER_PAIR], odds + 4);
                loss[LP_B64_FIT_PAIR]  = P26(&em[2], coef[2]);
                loss[LP_B64_FIT_OVER]  = guarded_lp(loss[LP_LIVE], loss[LP_B64_FIT_PAIR], odds + 5);
                double bad64 = P26(&bm[2], coef[2]);
                loss[LP_B64_BAD_OVER]  = guarded_lp(loss[LP_LIVE], bad64, odds + 6);

                loss[LP_FAR_XFER_PAIR] = P26(&em[3], coef[0]);
                loss[LP_FAR_XFER_OVER] = guarded_lp(loss[LP_LIVE], loss[LP_FAR_XFER_PAIR], odds + 7);
                loss[LP_FAR_FIT_PAIR]  = P26(&em[3], coef[3]);
                loss[LP_FAR_FIT_OVER]  = guarded_lp(loss[LP_LIVE], loss[LP_FAR_FIT_PAIR], odds + 8);
                double badfar = P26(&bm[3], coef[3]);
                loss[LP_FAR_BAD_OVER]  = guarded_lp(loss[LP_LIVE], badfar, odds + 9);
                #undef P26
                for (int k = 0; k < LP_N; k++) {
                    assert(isfinite(loss[k]) && loss[k] >= -1e-9);
                    r->loss[seg][k] += loss[k] / M_LN2;
                }
            }
            // Verify exact 1-bit Bayes regret bound on all guarded over_live arms
            static const int pair_idx[7] = {LP_B4_PAIR, LP_B16_XFER_PAIR, LP_B16_FIT_PAIR,
                                            LP_B64_XFER_PAIR, LP_B64_FIT_PAIR, LP_FAR_XFER_PAIR, LP_FAR_FIT_PAIR};
            static const int over_idx[7] = {LP_B4_OVER, LP_B16_XFER_OVER, LP_B16_FIT_OVER,
                                            LP_B64_XFER_OVER, LP_B64_FIT_OVER, LP_FAR_XFER_OVER, LP_FAR_FIT_OVER};
            for (int j = 0; j < 7; j++) {
                double lv = 0, prl = 0, ov = 0;
                for (int h = 0; h < 3; h++) { lv += r->loss[h][LP_LIVE]; prl += r->loss[h][pair_idx[j]]; ov += r->loss[h][over_idx[j]]; }
                assert(ov <= fmin(lv, prl) + 1.0000001);
            }
            static const int bad_idx[3] = {LP_B16_BAD_OVER, LP_B64_BAD_OVER, LP_FAR_BAD_OVER};
            for (int j = 0; j < 3; j++) {
                double lv = 0, bv = 0;
                for (int h = 0; h < 3; h++) { lv += r->loss[h][LP_LIVE]; bv += r->loss[h][bad_idx[j]]; }
                assert(bv <= lv + 1.0000001);
            }
        }
        for (int m = 0; m < 4; m++) { bank_free(&bk[m]); bank_free(&bad[m]); }
        free(lg);
    }
    char path[512];
    snprintf(path, sizeof path, "runs/v8/working/long_prefix_%s.%d.csv", part, s->w);
    FILE *f = fopen(path, "wx"); assert(f);
    fputs("file,other,pre_len,segment,n", f);
    for (int j = 0; j < LP_N; j++) fprintf(f, ",%s", lp_arm[j]);
    fputs("\n", f);
    double tot[LP_N] = {0}, worst = 0;
    long htot[4][2] = {{0}};
    for (int i = 0; i < s->n; i++) {
        LPRes *r = res + i; const DocLP *d = s->a + i;
        worst = fmax(worst, r->max_diff);
        for (int m = 0; m < 4; m++) { htot[m][0] += r->hits[m][0]; htot[m][1] += r->hits[m][1]; }
        for (int h = 0; h < 3; h++) {
            int length = h == 2 ? 2048 : 1024;
            fprintf(f, "%d,%d,%zu,%d,%d", d->id, s->a[d->other].id, d->pre_len, h, length);
            for (int j = 0; j < LP_N; j++) {
                fprintf(f, ",%.12f", r->loss[h][j] / length);
                tot[j] += r->loss[h][j];
            }
            fputs("\n", f);
        }
    }
    assert(!fclose(f)); free(res);
    printf("result lp_%s W%d n=%d", part, s->w, s->n);
    for (int j = 0; j < LP_N; j++) printf(" %s=%.6f", lp_arm[j], tot[j] / (s->n * T7));
    printf(" dense_err=%.3g\n", worst);
    for (int m = 0; m < 4; m++) {
        double cov = 100.0 * htot[m][0] / (s->n * T7);
        double acc = htot[m][0] ? 100.0 * htot[m][1] / htot[m][0] : 0;
        printf("  coverage %-5s (%zu KiB): sites=%.1f%% exact_acc=%.1f%%\n",
               mode_name[m], bank_footprint(mode_H[m], mode_H[m] / 4) / 1024, cov, acc);
    }
}

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void bench_banks(const PanelLP *s) {
    puts("bank,footprint_bytes,round,files,indexed_bytes,compile_sec,compile_us_per_file,total_sec,total_us_per_file,hits");
    volatile uint64_t sink = 0;
    for (int m = 0; m < 3; m++) {
        Bank bk; bank_init(&bk, mode_H[m]);
        size_t fp = bank_footprint(mode_H[m], mode_H[m] / 4);
        for (int i = 0; i < 8; i++) compile_doc_bank(&bk, s->a + i, m);
        for (int r = 0; r < 5; r++) {
            size_t ib = 0; uint64_t acc = 0;
            double t0 = now_s();
            for (int i = 0; i < s->n; i++) {
                compile_doc_bank(&bk, s->a + i, m);
                ib += bk.used;
                acc += bk.head[i & (bk.idx_size - 1)];
            }
            double csec = now_s() - t0;
            uint64_t hits = 0;
            t0 = now_s();
            for (int i = 0; i < s->n; i++) {
                const DocLP *d = s->a + i;
                Working local = {0};
                compile_doc_bank(&bk, d, m);
                for (int t = 0; t < T7; t++) {
                    working_observe(&local, d->x[t]);
                    Match m1 = working_query(&local, d->x + t, (uint32_t)(t + 1), 0);
                    Match m2 = bank_query(&bk, d->x + t, (uint32_t)(t + 1), (uint32_t)(t + 1));
                    hits += (m1.y >= 0) + (m2.y >= 0);
                }
            }
            double tsec = now_s() - t0;
            sink += acc + hits;
            printf("%s,%zu,%d,%d,%zu,%.8f,%.3f,%.8f,%.3f,%llu\n",
                   mode_name[m], fp, r, s->n, ib, csec, csec * 1e6 / s->n, tsec, tsec * 1e6 / s->n,
                   (unsigned long long)hits);
        }
        bank_free(&bk);
    }
    if (sink == 0xdeadbeefULL) puts("unreachable");
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc == 2 && !strcmp(argv[1], "bench")) {
        PanelLP *st = open_panel("test", 4096);
        bench_banks(st);
        free(st->pack); free(st);
        return 0;
    }
    if (argc != 2) return 1;
    int w = atoi(argv[1]);
    assert(w == 1024 || w == 4096);

    PanelLP *sfit = open_panel("fit", w);
    PanelLP *sval = open_panel("val", w);
    PanelLP *stst = open_panel("test", w);
    verify_bank(sfit->pack, 100000);

    // Load frozen B4 warm_gates.{W}.bin
    WarmGates wg;
    char path[512]; snprintf(path, sizeof path, "runs/v8/working/warm_gates.%d.bin", w);
    FILE *f = fopen(path, "rb"); assert(f && fread(&wg, sizeof wg, 1, f) == 1 && fgetc(f) == EOF && !fclose(f));
    assert(!memcmp(wg.key, "WGAT7v1", 8) && wg.w == w);

    double coef[4][NF];
    memcpy(coef[0], wg.coef[W_JOINT26], NF * sizeof(double));
    for (int m = 1; m < 4; m++) fit_bank_coef(sfit, m, coef[m]);

    // Save refitted coefficients
    snprintf(path, sizeof path, "runs/v8/working/long_prefix_gates.%d.csv", w);
    FILE *gf = fopen(path, "wx"); assert(gf);
    fprintf(gf, "bank,H,footprint_bytes");
    for (int j = 0; j < NF; j++) fprintf(gf, ",w%d", j);
    fputs("\n", gf);
    for (int m = 0; m < 4; m++) {
        fprintf(gf, "%s,%u,%zu", mode_name[m], mode_H[m], bank_footprint(mode_H[m], mode_H[m] / 4));
        for (int j = 0; j < NF; j++) fprintf(gf, ",%.16g", coef[m][j]);
        fputs("\n", gf);
    }
    assert(!fclose(gf));

    eval_panel(sval, "val", wg.coef[W_LIVE12], coef);
    eval_panel(stst, "test", wg.coef[W_LIVE12], coef);

    free(sfit->pack); free(sfit);
    free(sval->pack); free(sval);
    free(stst->pack); free(stst);
    return 0;
}
