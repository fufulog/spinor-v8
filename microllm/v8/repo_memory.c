// Cross-file same-repo bounded lexical memory (SIB64, UNIFIED_256K, DUAL_TRI) on warm V7-4K.
#include "v7io.h"
#include "associative.h"
#include "transport.h"
#include <omp.h>
#define NF 40
#include "newton.h"

enum { RM_H = 65536, RM_IDX = 16384, RM_SHIFT = 18, RM_PART = 32 };

typedef struct {
    uint32_t used;
    uint8_t *text;
    uint16_t *prev;
    uint32_t *head;
} Bank64;

static void b64_init(Bank64 *b) {
    b->used = 0;
    b->text = calloc(RM_H, 1);
    b->prev = calloc(RM_H, sizeof(uint16_t));
    b->head = calloc(RM_IDX, sizeof(uint32_t));
    assert(b->text && b->prev && b->head);
}
static void b64_free(Bank64 *b) { free(b->text); free(b->prev); free(b->head); memset(b, 0, sizeof *b); }
static void b64_reset(Bank64 *b) { b->used = 0; memset(b->head, 0, RM_IDX * sizeof(uint32_t)); }

static inline uint32_t b64_slot(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    uint32_t h = (uint32_t)a | ((uint32_t)b << 8) | ((uint32_t)c << 16) | ((uint32_t)d << 24);
    return (h * 2654435761u) >> RM_SHIFT;
}
static inline void b64_obs(Bank64 *b, uint8_t v) {
    const uint32_t t = b->used, mask = RM_H - 1;
    if (t >= 4) {
        uint32_t s = b64_slot(b->text[(t - 4) & mask], b->text[(t - 3) & mask],
                              b->text[(t - 2) & mask], b->text[(t - 1) & mask]);
        uint32_t old = b->head[s];
        b->prev[(t - 1) & mask] = (old && t - old < RM_H) ? (uint16_t)(t - old) : 0;
        b->head[s] = t;
    }
    b->text[t & mask] = v;
    b->used = t + 1;
}
static void b64_feed(Bank64 *b, const uint8_t *x, size_t n) {
    for (size_t t = 0; t < n; t++) b64_obs(b, x[t]);
}
static inline Match b64_query(const Bank64 *b, const uint8_t *end, uint32_t n, uint32_t gap) {
    Match m = {.y = -1};
    if (n < 4 || b->used < 5) return m;
    const uint32_t mask = RM_H - 1;
    const uint32_t floor = b->used > RM_H ? b->used - RM_H : 0;
    uint32_t ptr = b->head[b64_slot(end[-3], end[-2], end[-1], end[0])];
    uint8_t obs[MAX_CAND], lens[MAX_CAND];
    const uint32_t cap = n < MATCH_LIMIT ? n : MATCH_LIMIT;
    for (int scans = 0; scans < MAX_CAND && ptr >= floor + 4; scans++) {
        uint32_t j = ptr - 1;
        uint32_t stop = ptr - floor < cap ? ptr - floor : cap;
        uint32_t l = 0;
        while (l < stop && end[-(int)l] == b->text[(j - l) & mask]) l++;
        if (l >= 4) {
            int y = b->text[ptr & mask];
            obs[m.total] = (uint8_t)y; lens[m.total++] = (uint8_t)l;
            if ((int)l > m.span) { m.y = y; m.span = (int)l; m.distance = (int)(b->used - ptr + gap); }
        }
        uint32_t p = b->prev[j & mask];
        if (!p) break;
        assert(p < ptr); ptr -= p;
    }
    for (int i = 0; i < m.total; i++) {
        if (obs[i] == m.y) m.votes++;
        else if (lens[i] > m.rival) m.rival = lens[i];
    }
    return m;
}

typedef struct {
    int id;
    const uint8_t *body;
    size_t body_len;
    char dir[192], pkg[128], top[64];
} DocMeta;

static void parse_meta(const uint8_t *pack, const Document *d, DocMeta *m) {
    memset(m, 0, sizeof *m);
    m->id = d->id;
    m->body = pack + d->body;
    m->body_len = d->end - d->body;
    size_t p = d->start, lim = d->body < d->start + 512 ? d->body : d->start + 512;
    char fname[256] = "";
    while (p < lim) {
        while (p < lim && (pack[p] == ' ' || pack[p] == '\t' || pack[p] == '\r' || pack[p] == '\n')) p++;
        const uint8_t *nl = memchr(pack + p, '\n', lim - p);
        size_t e = nl ? (size_t)(nl - pack) : lim;
        if (e - p > 9 && !memcmp(pack + p, "// file: ", 9)) {
            size_t len = e - (p + 9);
            if (len >= sizeof fname) len = sizeof fname - 1;
            memcpy(fname, pack + p + 9, len);
            while (len > 0 && (fname[len - 1] == '\r' || fname[len - 1] == ' ')) len--;
            fname[len] = 0;
            break;
        }
        p = e + 1;
    }
    if (fname[0]) {
        const char *last = strrchr(fname, '/');
        if (last) {
            size_t dl = (size_t)(last - fname);
            if (dl >= sizeof m->dir) dl = sizeof m->dir - 1;
            memcpy(m->dir, fname, dl);
        }
        const char *s1 = strchr(fname, '/');
        if (s1) {
            size_t tl = (size_t)(s1 - fname);
            if (tl >= sizeof m->top) tl = sizeof m->top - 1;
            memcpy(m->top, fname, tl);
            const char *s2 = strchr(s1 + 1, '/');
            size_t pl = s2 ? (size_t)(s2 - fname) : strlen(fname);
            if (pl >= sizeof m->pkg) pl = sizeof m->pkg - 1;
            memcpy(m->pkg, fname, pl);
        } else {
            snprintf(m->top, sizeof m->top, "%s", fname);
            snprintf(m->pkg, sizeof m->pkg, "%s", fname);
        }
    }
}

typedef struct {
    int id, has_dir, has_pkg;
    const uint8_t *x;
    size_t pre_len;
} TargetRM;

typedef struct {
    int n, w, ndoc;
    char split[16];
    uint8_t *pack;
    DocMeta *docs;
    TargetRM a[MAX_FILES7];
} PanelRM;

static PanelRM *open_rm(const char *part, int w) {
    int fit = !strcmp(part, "fit"), val = !strcmp(part, "val");
    assert(fit || val || !strcmp(part, "test"));
    PanelRM *s = calloc(1, sizeof *s); assert(s); s->w = w;
    snprintf(s->split, sizeof s->split, "warm%s", part);
    char path[512];
    snprintf(path, sizeof path, "data/blood_%s.bin", (fit || val) ? "val" : "test");
    FILE *f = fopen(path, "rb"); assert(f && !fseek(f, 0, SEEK_END));
    long len = ftell(f); assert(len > 0); rewind(f);
    s->pack = malloc(len); assert(s->pack && fread(s->pack, 1, len, f) == (size_t)len && !fclose(f));
    Document *doc = NULL;
    s->ndoc = documents(s->pack, len, &doc, 0);
    s->docs = calloc(s->ndoc, sizeof(DocMeta)); assert(s->docs);
    for (int i = 0; i < s->ndoc; i++) parse_meta(s->pack, doc + i, s->docs + i);
    snprintf(path, sizeof path, "runs/v8/v7/%s.%d.csv", s->split, w);
    f = fopen(path, "r"); assert(f);
    char hdr[128]; assert(fgets(hdr, sizeof hdr, f));
    for (int i = 0; i < s->ndoc; i++) {
        size_t begin = doc[i].body + 128;
        if (doc[i].end < begin + T7 + 1) continue;
        size_t off = begin + (doc[i].end - begin - T7 - 1) / 2;
        if (off < begin + T7) continue;
        if ((fit && i % 3 == 0) || (val && i % 3 != 0)) continue;
        int id, T; size_t foff;
        assert(fscanf(f, "%d,%zu,%d\n", &id, &foff, &T) == 3);
        assert(id == i && foff == off && T == T7);
        int hd = 0, hp = 0;
        for (int j = 0; j < s->ndoc; j++) {
            if (j == i) continue;
            if (s->docs[i].dir[0] && !strcmp(s->docs[i].dir, s->docs[j].dir)) hd = 1;
            if (s->docs[i].pkg[0] && !strcmp(s->docs[i].pkg, s->docs[j].pkg)) hp = 1;
        }
        s->a[s->n++] = (TargetRM){i, hd, hp, s->pack + off, off - doc[i].body};
    }
    assert(fgetc(f) == EOF && !fclose(f));
    free(doc);
    return s;
}

static void free_rm(PanelRM *s) { free(s->docs); free(s->pack); free(s); }

static void read_rm(const PanelRM *s, int i, float *lg) {
    char path[512];
    snprintf(path, sizeof path, "runs/v8/v7/%s.%d.%04d.f32", s->split, s->w, s->a[i].id);
    FILE *f = fopen(path, "rb"); assert(f);
    assert(fread(lg, sizeof(float), T7 * V7, f) == T7 * V7 && fgetc(f) == EOF && !fclose(f));
}

// Build sibling buffer (up to RM_H bytes) strictly excluding target doc tid.
// Closest siblings (same dir > same pkg > same top) are placed LAST so they sit freshest in the ring.
static size_t build_sibling_bytes(const PanelRM *s, int tid, int wrong, uint8_t *buf) {
    const DocMeta *me = s->docs + tid;
    int list[1024], n = 0;
    if (!wrong) {
        // Tier 2 (same top, diff pkg), then Tier 1 (same pkg, diff dir), then Tier 0 (same dir)
        for (int tier = 2; tier >= 0; tier--) {
            for (int j = 0; j < s->ndoc; j++) {
                if (j == tid) continue;
                const DocMeta *o = s->docs + j;
                int same_dir = me->dir[0] && !strcmp(me->dir, o->dir);
                int same_pkg = me->pkg[0] && !strcmp(me->pkg, o->pkg);
                int same_top = me->top[0] && !strcmp(me->top, o->top);
                int match = (tier == 0 && same_dir) ||
                            (tier == 1 && !same_dir && same_pkg) ||
                            (tier == 2 && !same_pkg && same_top);
                if (match && n < 1024) list[n++] = j;
            }
        }
    } else {
        // Cyclic start from tid+1, strictly different pkg and dir
        for (int k = 1; k < s->ndoc; k++) {
            int j = (tid + k) % s->ndoc;
            const DocMeta *o = s->docs + j;
            int same_dir = me->dir[0] && !strcmp(me->dir, o->dir);
            int same_pkg = me->pkg[0] && !strcmp(me->pkg, o->pkg);
            if (!same_dir && !same_pkg && n < 1024) list[n++] = j;
        }
    }
    // Collect from the END of `list` backward so highest-priority siblings (end of list) are guaranteed kept!
    size_t used = 0;
    int chosen[256], nc = 0;
    for (int k = n - 1; k >= 0 && used < RM_H && nc < 256; k--) {
        int j = list[k];
        if (s->docs[j].body_len < 16) continue;
        chosen[nc++] = j;
        used += s->docs[j].body_len + 1;
    }
    // Emit in reverse of chosen (lowest priority first, highest priority last -> freshest!)
    size_t pos = 0;
    for (int k = nc - 1; k >= 0; k--) {
        const DocMeta *o = s->docs + chosen[k];
        size_t take = o->body_len;
        if (pos + take + 1 > RM_H) {
            if (pos >= RM_H) break;
            size_t avail = RM_H - pos;
            if (avail > 1) {
                memcpy(buf + pos, o->body, avail - 1);
                pos += avail - 1;
                buf[pos++] = '\n';
            }
            break;
        }
        memcpy(buf + pos, o->body, take);
        pos += take;
        buf[pos++] = '\n';
    }
    return pos;
}

// Generic 3-expert convex logit correction (dim0=12, dim1=14, dim2=14 -> up to 40 params)
static const int d_slot[3] = {12, 14, 14};
static const int off_slot[3] = {0, 12, 26};

typedef struct {
    double u[3], logbase;
    float f[3][14];
    uint8_t hit[3], exists[3], grp[3], ngrp;
} Site3;

typedef struct {
    int n, nexp, dim, sample;
    double penalty;
    const Site3 *sites;
} Route3;

static inline double logrest3(const float *z, int a, int b, int c) {
    double mx = -INFINITY;
    for (int j = 0; j < 256; j++)
        if (j != a && j != b && j != c && z[j] > mx) mx = z[j];
    double sum = 0;
    for (int j = 0; j < 256; j++)
        if (j != a && j != b && j != c) sum += exp(z[j] - mx);
    return mx + log(sum);
}

static inline double prior_odds3(const float *z, const double *p, int y) {
    if (y < 0) return 0;
    if (p[y] > 0 && p[y] < 0.99999) return log(p[y]) - log1p(-p[y]);
    return z[y] - logrest3(z, y, -1, -1);
}

static inline void feat14(const Match *m, double odds, int w, float f[14]) {
    memset(f, 0, 14 * sizeof *f);
    if (m->y < 0) return;
    features12(m, odds, f);
    if (m->distance > w) { f[12] = 1.0f; f[13] = log1pf((float)m->span); }
}

static inline void make_site3(Site3 *s, const Match *m0, const Match *m1, const Match *m2,
                              const float *z, const double *p, int y, int w) {
    *s = (Site3){0};
    const Match *ms[3] = {m0, m1, m2};
    int cand[3] = {-1, -1, -1}, uniq[3] = {-1, -1, -1};
    int ng = 0;
    for (int r = 0; r < 3; r++) {
        int c = ms[r] ? ms[r]->y : -1;
        cand[r] = c;
        if (c < 0) continue;
        s->exists[r] = 1;
        s->hit[r] = (c == y);
        int g = -1;
        for (int k = 0; k < ng; k++) if (uniq[k] == c) { g = k; break; }
        if (g < 0) { g = ng; uniq[ng++] = c; }
        s->grp[r] = (uint8_t)g;
    }
    s->ngrp = (uint8_t)ng;
    if (!ng) return;
    double psum = 0; int ok = 1;
    for (int g = 0; g < ng; g++) {
        double pg = p[uniq[g]];
        if (pg <= 0) ok = 0;
        psum += pg;
    }
    double rem = 1.0 - psum;
    if (ok && rem > 1e-5) {
        s->logbase = -log(rem);
        for (int g = 0; g < ng; g++) s->u[g] = log(p[uniq[g]]) + s->logbase;
    } else {
        double rest = logrest3(z, uniq[0], ng > 1 ? uniq[1] : -1, ng > 2 ? uniq[2] : -1);
        double lb = 0;
        for (int g = 0; g < ng; g++) {
            s->u[g] = z[uniq[g]] - rest;
            lb = g == 0 ? softp8(s->u[g]) : lplus(lb, s->u[g]);
        }
        s->logbase = lb;
    }
    if (cand[0] >= 0) features12(m0, prior_odds3(z, p, cand[0]), s->f[0]);
    if (cand[1] >= 0) feat14(m1, prior_odds3(z, p, cand[1]), w, s->f[1]);
    if (cand[2] >= 0) feat14(m2, prior_odds3(z, p, cand[2]), w, s->f[2]);
}

static inline double loss3(const Site3 *a, const double *w, int nexp, Objective *o) {
    if (!a->ngrp) return 0;
    double dr[3] = {0}, dg[3] = {0};
    for (int r = 0; r < nexp; r++) {
        if (!a->exists[r]) continue;
        double d = 0;
        int dn = d_slot[r], off = off_slot[r];
        for (int i = 0; i < dn; i++) d += a->f[r][i] * w[off + i];
        dr[r] = d;
        dg[a->grp[r]] += d;
    }
    double l[3], mx = 0.0;
    for (int g = 0; g < a->ngrp; g++) { l[g] = a->u[g] + dg[g]; mx = fmax(mx, l[g]); }
    double z = exp(-mx), pg[3];
    for (int g = 0; g < a->ngrp; g++) { pg[g] = exp(l[g] - mx); z += pg[g]; }
    double delta = mx + log(z) - a->logbase;
    for (int r = 0; r < nexp; r++) if (a->exists[r]) delta -= a->hit[r] * dr[r];
    if (!o) return delta;
    for (int g = 0; g < a->ngrp; g++) pg[g] /= z;
    for (int r = 0; r < nexp; r++) {
        if (!a->exists[r]) continue;
        int gr = a->grp[r], dnr = d_slot[r], offr = off_slot[r];
        double pr = pg[gr], gcoef = pr - a->hit[r];
        for (int j = 0; j < dnr; j++) {
            double fj = a->f[r][j]; if (fj == 0) continue;
            int ir = offr + j;
            o->g[ir] += fj * gcoef;
            for (int s = 0; s <= r; s++) {
                if (!a->exists[s]) continue;
                int gs = a->grp[s], dns = d_slot[s], offs = off_slot[s];
                double cov = (gr == gs) ? pr * (1.0 - pr) : -pr * pg[gs];
                int klim = (s == r) ? j : (dns - 1);
                for (int k = 0; k <= klim; k++) o->H[ir][offs + k] += fj * cov * a->f[s][k];
            }
        }
    }
    return delta;
}

static void obj3(const void *ptr, const double *w, Objective *o, int deriv) {
    const Route3 *r = ptr;
    Objective partial[RM_PART] = {0};
    #pragma omp parallel for schedule(dynamic, 1)
    for (int blk = 0; blk < RM_PART; blk++) {
        Objective *p = partial + blk;
        for (int j = r->n * blk / RM_PART; j < r->n * (blk + 1) / RM_PART; j++) {
            const Site3 *s = r->sites + (r->sample ? (size_t)j * r->sample : (size_t)j);
            p->nll += loss3(s, w, r->nexp, deriv ? p : NULL);
        }
    }
    for (int i = 0; i < RM_PART; i++) append_objective(o, partial + i);
    finalize(o, w, r->n, r->dim, deriv, r->penalty);
}

static void verify3(const Route3 *input) {
    Route3 r = *input;
    r.sample = r.n / 2048; r.n = 2048;
    double w[NF]; for (int k = 0; k < NF; k++) w[k] = 0.011 * (k - 18);
    Objective base = {0}; obj3(&r, w, &base, 1);
    double me = 0, mh = 0;
    for (int i = 0; i < r.dim; i++) {
        Objective hi = {0}, lo = {0}; double t = w[i], eps = 1e-5;
        w[i] = t + eps; obj3(&r, w, &hi, 1);
        w[i] = t - eps; obj3(&r, w, &lo, 1); w[i] = t;
        me = fmax(me, fabs((hi.nll - lo.nll) / (2 * eps) - base.g[i]));
        for (int j = 0; j < r.dim; j++) {
            double H = i >= j ? base.H[i][j] : base.H[j][i];
            mh = fmax(mh, fabs((hi.g[j] - lo.g[j]) / (2 * eps) - H));
        }
    }
    assert(me < 1e-7 && mh < 1e-7);
    printf("  verify3(dim=%d) grad=%.3g hess=%.3g\n", r.dim, me, mh);
}

static double pred3(const Match *m0, const Match *m1, const Match *m2, int nexp, int y,
                    const float *z, const double *pr, int w, const double *coef, int chk,
                    double nll, double *diff) {
    Site3 s; make_site3(&s, m0, m1, m2, z, pr, y, w);
    double delta = loss3(&s, coef, nexp, NULL);
    if (chk) {
        double t[256], mx = -INFINITY;
        for (int k = 0; k < 256; k++) t[k] = z[k];
        if (m0 && m0->y >= 0) t[m0->y] += vote12(m0, prior_odds3(z, pr, m0->y), coef);
        if (nexp >= 2 && m1 && m1->y >= 0) {
            float f[14]; feat14(m1, prior_odds3(z, pr, m1->y), w, f);
            double v = 0; for (int j = 0; j < 14; j++) v += f[j] * coef[12 + j];
            t[m1->y] += v;
        }
        if (nexp >= 3 && m2 && m2->y >= 0) {
            float f[14]; feat14(m2, prior_odds3(z, pr, m2->y), w, f);
            double v = 0; for (int j = 0; j < 14; j++) v += f[j] * coef[26 + j];
            t[m2->y] += v;
        }
        for (int k = 0; k < 256; k++) mx = fmax(mx, t[k]);
        double d = 0; for (int k = 0; k < 256; k++) d += exp(t[k] - mx);
        double r = mx - t[y] + log(d) - nll;
        *diff = fmax(*diff, fabs(r - delta));
        assert(fabs(r - delta) < 1e-7);
    }
    return nll + delta;
}

enum { W_LIVE12, W_EXT12, W_EXT14, W_JOINT24, W_JOINT26, W_ROUTES };
typedef struct { char key[8]; int w, version; double coef[W_ROUTES][26]; } WarmGates;

enum {
    RM_ORIG, RM_LIVE,
    RM_FILE_PAIR, RM_FILE_OVER,
    RM_SIB_PAIR, RM_SIB_OVER, RM_SIB_BAD_OVER,
    RM_UNI_PAIR, RM_UNI_OVER, RM_UNI_BAD_OVER,
    RM_DUAL_TRI, RM_DUAL_OVER_FILE, RM_DUAL_OVER_LIVE, RM_DUAL_BAD_OVER_FILE,
    RM_N
};
static const char *rm_arm[RM_N] = {
    "original", "live",
    "file_pair", "file_over",
    "sib_pair", "sib_over", "sib_bad_over",
    "uni_pair", "uni_over", "uni_bad_over",
    "dual_tri", "dual_over_file", "dual_over_live", "dual_bad_over_file"
};

typedef struct {
    double loss[3][RM_N];
    long hits[3][2]; // 0=file, 1=sib, 2=uni
    double max_diff;
} RMRes;

static double guarded_rm(double base, double score, double *odds) {
    return base - update_mix(odds, base - score);
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    setvbuf(stdout, NULL, _IOLBF, 0);
    int w = atoi(argv[1]);
    assert(w == 1024 || w == 4096);

    PanelRM *sfit = open_rm("fit", w);
    PanelRM *sval = open_rm("val", w);
    PanelRM *stst = open_rm("test", w);

    // Load frozen live12
    WarmGates wg;
    char path[512]; snprintf(path, sizeof path, "runs/v8/working/warm_gates.%d.bin", w);
    FILE *f = fopen(path, "rb"); assert(f && fread(&wg, sizeof wg, 1, f) == 1 && fgetc(f) == EOF && !fclose(f));
    assert(!memcmp(wg.key, "WGAT7v1", 8) && wg.w == w);

    // Fit 4 models on disjoint warmfit (n=125): file26, sib26, uni26, dual40
    int n = sfit->n * T7;
    Site3 *pts[4];
    for (int k = 0; k < 4; k++) { pts[k] = calloc(n, sizeof(Site3)); assert(pts[k]); }

    #pragma omp parallel
    {
        float *lg = malloc(T7 * 256 * 4); assert(lg);
        uint8_t *sbuf = malloc(RM_H); assert(sbuf);
        Bank64 bfile, bsib, buni;
        b64_init(&bfile); b64_init(&bsib); b64_init(&buni);
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < sfit->n; i++) {
            const TargetRM *t0 = sfit->a + i;
            read_rm(sfit, i, lg);
            size_t slen = build_sibling_bytes(sfit, t0->id, 0, sbuf);
            size_t ftake = t0->pre_len < RM_H ? t0->pre_len : RM_H;
            b64_reset(&bfile); b64_feed(&bfile, t0->x - ftake, ftake);
            b64_reset(&bsib);  b64_feed(&bsib, sbuf, slen);
            b64_reset(&buni);  b64_feed(&buni, sbuf, slen); b64_feed(&buni, t0->x - ftake, ftake);
            Working local = {0};
            for (int t = 0; t < T7; t++) {
                int y = t0->x[t + 1], j = i * T7 + t;
                const float *z = lg + t * 256;
                double pr[256]; distribution(z, y, pr);
                working_observe(&local, t0->x[t]);
                Match cur = working_query(&local, t0->x + t, (uint32_t)(t + 1), 0);
                Match mf  = b64_query(&bfile, t0->x + t, (uint32_t)(t + 1), (uint32_t)(t + 1));
                Match ms  = b64_query(&bsib,  t0->x + t, (uint32_t)(t + 1), (uint32_t)(T7 + 1 + t));
                Match mu  = b64_query(&buni,  t0->x + t, (uint32_t)(t + 1), (uint32_t)(t + 1));
                make_site3(pts[0] + j, &cur, &mf, NULL, z, pr, y, w);
                make_site3(pts[1] + j, &cur, &ms, NULL, z, pr, y, w);
                make_site3(pts[2] + j, &cur, &mu, NULL, z, pr, y, w);
                make_site3(pts[3] + j, &cur, &mf, &ms,  z, pr, y, w);
            }
        }
        b64_free(&bfile); b64_free(&bsib); b64_free(&buni);
        free(sbuf); free(lg);
    }

    double coef[4][NF] = {{0}};
    static const char *nm[4] = {"file26", "sib26", "uni26", "dual40"};
    static const int ne[4] = {2, 2, 2, 3};
    static const int dm[4] = {26, 26, 26, 40};
    for (int k = 0; k < 4; k++) {
        Route3 r = {n, ne[k], dm[k], 0, 1e-5, pts[k]};
        verify3(&r);
        double v = convex_fit(obj3, &r, dm[k], coef[k], nm[k]);
        printf("  fitted %-6s W=%d nats=%.8f\n", nm[k], w, v);
        free(pts[k]);
    }

    PanelRM *evals[2] = {sval, stst};
    const char *enm[2] = {"val", "test"};
    for (int ei = 0; ei < 2; ei++) {
        const PanelRM *s = evals[ei];
        RMRes *res = calloc(s->n, sizeof *res); assert(res);
        #pragma omp parallel
        {
            float *lg = malloc(T7 * 256 * 4); assert(lg);
            uint8_t *sbuf = malloc(RM_H), *wbuf = malloc(RM_H); assert(sbuf && wbuf);
            Bank64 bfile, bsib, bwsib, buni, bwuni;
            b64_init(&bfile); b64_init(&bsib); b64_init(&bwsib); b64_init(&buni); b64_init(&bwuni);
            #pragma omp for schedule(dynamic, 1)
            for (int i = 0; i < s->n; i++) {
                const TargetRM *t0 = s->a + i;
                read_rm(s, i, lg);
                RMRes *r = res + i;
                size_t slen = build_sibling_bytes(s, t0->id, 0, sbuf);
                size_t wlen = build_sibling_bytes(s, t0->id, 1, wbuf);
                size_t ftake = t0->pre_len < RM_H ? t0->pre_len : RM_H;
                b64_reset(&bfile); b64_feed(&bfile, t0->x - ftake, ftake);
                b64_reset(&bsib);  b64_feed(&bsib,  sbuf, slen);
                b64_reset(&bwsib); b64_feed(&bwsib, wbuf, wlen);
                b64_reset(&buni);  b64_feed(&buni,  sbuf, slen); b64_feed(&buni, t0->x - ftake, ftake);
                b64_reset(&bwuni); b64_feed(&bwuni, wbuf, wlen); b64_feed(&bwuni, t0->x - ftake, ftake);
                Working local = {0};
                double odds[8] = {0};
                for (int t = 0; t < T7; t++) {
                    const float *z = lg + t * 256;
                    int y = t0->x[t + 1], seg = t < 1024 ? 0 : t < 2048 ? 1 : 2;
                    double pr[256], loss[RM_N] = {0};
                    double base = distribution(z, y, pr);
                    working_observe(&local, t0->x[t]);
                    Match cur = working_query(&local, t0->x + t, (uint32_t)(t + 1), 0);
                    Match mf  = b64_query(&bfile, t0->x + t, (uint32_t)(t + 1), (uint32_t)(t + 1));
                    Match ms  = b64_query(&bsib,  t0->x + t, (uint32_t)(t + 1), (uint32_t)(T7 + 1 + t));
                    Match mws = b64_query(&bwsib, t0->x + t, (uint32_t)(t + 1), (uint32_t)(T7 + 1 + t));
                    Match mu  = b64_query(&buni,  t0->x + t, (uint32_t)(t + 1), (uint32_t)(t + 1));
                    Match mwu = b64_query(&bwuni, t0->x + t, (uint32_t)(t + 1), (uint32_t)(t + 1));
                    r->hits[0][0] += mf.y >= 0; r->hits[0][1] += mf.y == y;
                    r->hits[1][0] += ms.y >= 0; r->hits[1][1] += ms.y == y;
                    r->hits[2][0] += mu.y >= 0; r->hits[2][1] += mu.y == y;
                    int chk = i < 3 || !(t % 127);
                    loss[RM_ORIG] = base;
                    double live_c[NF] = {0}; memcpy(live_c, wg.coef[W_LIVE12], 12 * sizeof(double));
                    loss[RM_LIVE] = pred3(&cur, NULL, NULL, 1, y, z, pr, w, live_c, chk, base, &r->max_diff);

                    loss[RM_FILE_PAIR] = pred3(&cur, &mf, NULL, 2, y, z, pr, w, coef[0], chk, base, &r->max_diff);
                    loss[RM_FILE_OVER] = guarded_rm(loss[RM_LIVE], loss[RM_FILE_PAIR], odds + 0);

                    loss[RM_SIB_PAIR] = pred3(&cur, &ms, NULL, 2, y, z, pr, w, coef[1], chk, base, &r->max_diff);
                    loss[RM_SIB_OVER] = guarded_rm(loss[RM_LIVE], loss[RM_SIB_PAIR], odds + 1);
                    double sib_bad = pred3(&cur, &mws, NULL, 2, y, z, pr, w, coef[1], chk, base, &r->max_diff);
                    loss[RM_SIB_BAD_OVER] = guarded_rm(loss[RM_LIVE], sib_bad, odds + 2);

                    loss[RM_UNI_PAIR] = pred3(&cur, &mu, NULL, 2, y, z, pr, w, coef[2], chk, base, &r->max_diff);
                    loss[RM_UNI_OVER] = guarded_rm(loss[RM_LIVE], loss[RM_UNI_PAIR], odds + 3);
                    double uni_bad = pred3(&cur, &mwu, NULL, 2, y, z, pr, w, coef[2], chk, base, &r->max_diff);
                    loss[RM_UNI_BAD_OVER] = guarded_rm(loss[RM_LIVE], uni_bad, odds + 4);

                    loss[RM_DUAL_TRI] = pred3(&cur, &mf, &ms, 3, y, z, pr, w, coef[3], chk, base, &r->max_diff);
                    loss[RM_DUAL_OVER_FILE] = guarded_rm(loss[RM_FILE_OVER], loss[RM_DUAL_TRI], odds + 5);
                    loss[RM_DUAL_OVER_LIVE] = guarded_rm(loss[RM_LIVE], loss[RM_DUAL_TRI], odds + 6);
                    double dual_bad = pred3(&cur, &mf, &mws, 3, y, z, pr, w, coef[3], chk, base, &r->max_diff);
                    loss[RM_DUAL_BAD_OVER_FILE] = guarded_rm(loss[RM_FILE_OVER], dual_bad, odds + 7);

                    for (int k = 0; k < RM_N; k++) {
                        assert(isfinite(loss[k]) && loss[k] >= -1e-9);
                        r->loss[seg][k] += loss[k] / M_LN2;
                    }
                }
                // Assert <= 1 bit per-file regret on guarded mixtures
                double lf = 0, lv = 0, dt = 0, dof = 0, dol = 0, dbf = 0;
                for (int h = 0; h < 3; h++) {
                    lf += r->loss[h][RM_FILE_OVER]; lv += r->loss[h][RM_LIVE];
                    dt += r->loss[h][RM_DUAL_TRI]; dof += r->loss[h][RM_DUAL_OVER_FILE];
                    dol += r->loss[h][RM_DUAL_OVER_LIVE]; dbf += r->loss[h][RM_DUAL_BAD_OVER_FILE];
                }
                assert(dof <= fmin(lf, dt) + 1.0000001);
                assert(dol <= fmin(lv, dt) + 1.0000001);
                assert(dbf <= lf + 1.0000001);
            }
            b64_free(&bfile); b64_free(&bsib); b64_free(&bwsib); b64_free(&buni); b64_free(&bwuni);
            free(sbuf); free(wbuf); free(lg);
        }
        snprintf(path, sizeof path, "runs/v8/working/repo_mem_%s.%d.csv", enm[ei], w);
        FILE *o = fopen(path, "wx"); assert(o);
        fputs("file,has_dir,has_pkg,pre_len,segment,n", o);
        for (int j = 0; j < RM_N; j++) fprintf(o, ",%s", rm_arm[j]);
        fputs("\n", o);
        double tot[RM_N] = {0}, worst = 0;
        long htot[3][2] = {{0}};
        for (int i = 0; i < s->n; i++) {
            RMRes *r = res + i; const TargetRM *d = s->a + i;
            worst = fmax(worst, r->max_diff);
            for (int m = 0; m < 3; m++) { htot[m][0] += r->hits[m][0]; htot[m][1] += r->hits[m][1]; }
            for (int h = 0; h < 3; h++) {
                int len = h == 2 ? 2048 : 1024;
                fprintf(o, "%d,%d,%d,%zu,%d,%d", d->id, d->has_dir, d->has_pkg, d->pre_len, h, len);
                for (int j = 0; j < RM_N; j++) {
                    fprintf(o, ",%.12f", r->loss[h][j] / len);
                    tot[j] += r->loss[h][j];
                }
                fputs("\n", o);
            }
        }
        assert(!fclose(o)); free(res);
        printf("result repo_%s W%d n=%d", enm[ei], w, s->n);
        for (int j = 0; j < RM_N; j++) printf(" %s=%.6f", rm_arm[j], tot[j] / (s->n * T7));
        printf(" dense_err=%.3g\n", worst);
        const char *cn[3] = {"file64", "sib64", "uni256k"};
        for (int m = 0; m < 3; m++)
            printf("  cov %-7s sites=%.1f%% acc=%.1f%%\n", cn[m],
                   100.0 * htot[m][0] / (s->n * T7),
                   htot[m][0] ? 100.0 * htot[m][1] / htot[m][0] : 0.0);
    }
    free_rm(sfit); free_rm(sval); free_rm(stst);
    return 0;
}
