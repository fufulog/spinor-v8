// Research-Daughter (rd): Reversible Multi-Document Reversed-Text FM-Index,
// Exact All-Depth Suffix-Class Posterior Filter (v9 Thm 2), Sticky-Document
// Belief Carry, Min-KL Periodic-Exit Projection (v9 Thm 5), and Provenance Map.
#pragma once
#include <assert.h>
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sais.h"

#define RD_MAGIC "RDIX0001"
#define RD_RANK_STRIDE 1024u
#define RD_MAX_DEPTH 128
#define RD_MAX_PATH 256
#define RD_MAX_TITLE 128
#define RD_SESSION_MAGIC "RDSN0001"

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t n_docs;
    uint32_t n_secs;
    uint32_t n_bytes;       // length of concatenated T[0..n_bytes-1]
    uint32_t n_rank_blocks; // (n_bytes + 1) / RD_RANK_STRIDE + 1
    uint32_t reserved;
    uint64_t corpus_hash;
    uint32_t c_table[256];  // exact LF start offsets in SA[0..n_bytes]
    double   unigram[256];  // smoothed background probability p0(y)
} RdHeader;

typedef struct {
    uint32_t start;         // byte offset in T
    uint32_t len;           // byte length (excluding trailing 0x00 sep)
    uint32_t sec_start;     // first section index
    uint32_t sec_count;     // number of sections
    uint32_t n_lines;
    uint8_t  kind;          // 0=md/memory, 1=evidence, 2=paper, 3=code, 4=script, 5=other
    uint8_t  pad[3];
    char     path[RD_MAX_PATH];
} RdDoc;

typedef struct {
    uint32_t doc_id;
    uint32_t start;         // byte offset in T
    uint32_t end;           // byte offset in T (exclusive)
    uint32_t line_no;       // 1-based line number in doc
    char     title[RD_MAX_TITLE];
} RdSection;

typedef struct {
    RdHeader   hdr;
    RdDoc     *docs;
    RdSection *secs;
    uint8_t   *text;        // T[0..n_bytes-1], 0x00 separates docs
    uint8_t   *bwt;         // BWT of reversed T, length n_bytes + 1
    uint32_t  *sa;          // SA of reversed T, length n_bytes + 1
    uint32_t (*rank)[256];  // checkpoints every RD_RANK_STRIDE in bwt
} RdIndex;

typedef struct { uint32_t l, r; } RdSpan;
typedef struct { RdSpan iv; int len; } RdMatch;

static uint64_t rd_fnv1a(const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * UINT64_C(1099511628211);
    return h;
}

static void rd_free(RdIndex *idx) {
    free(idx->docs);
    free(idx->secs);
    free(idx->text);
    free(idx->bwt);
    free(idx->sa);
    free(idx->rank);
    memset(idx, 0, sizeof *idx);
}

static inline uint32_t rd_rank(const RdIndex *idx, uint32_t pos, uint8_t b) {
    uint32_t blk = pos / RD_RANK_STRIDE;
    uint32_t cnt = idx->rank[blk][b];
    const uint8_t *p = idx->bwt + blk * RD_RANK_STRIDE;
    uint32_t rem = pos - blk * RD_RANK_STRIDE;
    for (uint32_t i = 0; i < rem; i++) cnt += (p[i] == b);
    return cnt;
}

static inline RdSpan rd_full(const RdIndex *idx) {
    return (RdSpan){0, idx->hdr.n_bytes + 1};
}

// Forward-in-original-text extension by byte b (1..255). Never crosses 0x00 doc sep.
static inline RdSpan rd_extend(const RdIndex *idx, RdSpan a, uint8_t b) {
    if (b == 0 || a.l >= a.r) return (RdSpan){0, 0};
    uint32_t c = idx->hdr.c_table[b];
    if (a.r - a.l == 1) {
        if (idx->bwt[a.l] != b) return (RdSpan){0, 0};
        uint32_t l = c + rd_rank(idx, a.l, b);
        return (RdSpan){l, l + 1};
    }
    uint32_t l = c + rd_rank(idx, a.l, b);
    uint32_t r;
    if (a.r - a.l < RD_RANK_STRIDE / 2) {
        uint32_t add = 0;
        const uint8_t *p = idx->bwt + a.l;
        uint32_t len = a.r - a.l;
        for (uint32_t i = 0; i < len; i++) add += (p[i] == b);
        r = l + add;
    } else {
        r = c + rd_rank(idx, a.r, b);
    }
    return (RdSpan){l, r};
}

static inline RdSpan rd_search(const RdIndex *idx, const uint8_t *q, int len) {
    RdSpan a = rd_full(idx);
    for (int i = 0; i < len && a.r > a.l; i++) {
        uint8_t b = q[i];
        if (b == 0) return (RdSpan){0, 0};
        a = rd_extend(idx, a, b);
    }
    return a;
}

// Map SA slot k (where sa[k] < n_bytes) -> original byte offset in T (end of matched suffix).
static inline uint32_t rd_sa_to_orig(const RdIndex *idx, uint32_t k) {
    uint32_t j = idx->sa[k];
    return idx->hdr.n_bytes - 1u - j;
}

// Binary search document owning byte offset pos in T.
static inline int rd_find_doc(const RdIndex *idx, uint32_t pos) {
    uint32_t lo = 0, hi = idx->hdr.n_docs;
    while (lo + 1 < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (idx->docs[mid].start <= pos) lo = mid;
        else hi = mid;
    }
    if (lo < idx->hdr.n_docs && pos >= idx->docs[lo].start && pos < idx->docs[lo].start + idx->docs[lo].len)
        return (int)lo;
    return -1;
}

// Find section owning byte offset pos inside doc_id.
static inline int rd_find_sec(const RdIndex *idx, int doc_id, uint32_t pos) {
    if (doc_id < 0) return -1;
    const RdDoc *d = &idx->docs[doc_id];
    if (d->sec_count == 0) return -1;
    uint32_t lo = d->sec_start, hi = d->sec_start + d->sec_count;
    while (lo + 1 < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (idx->secs[mid].start <= pos) lo = mid;
        else hi = mid;
    }
    return (int)lo;
}

// Compute 1-based line number of byte offset pos inside doc_id.
static inline uint32_t rd_line_no(const RdIndex *idx, int doc_id, uint32_t pos) {
    const RdDoc *d = &idx->docs[doc_id];
    uint32_t line = 1;
    const uint8_t *t = idx->text;
    uint32_t end = pos < d->start + d->len ? pos : d->start + d->len;
    for (uint32_t i = d->start; i < end; i++) {
        if (t[i] == '\n') line++;
    }
    return line;
}

// Exact all-depth nested suffix-interval stack (same invariant as v9 Intervals9).
typedef struct {
    RdMatch m[RD_MAX_DEPTH + 1]; // ascending order of len, strictly decreasing cardinality
    int n;
} RdIntervals;

static inline void rd_iv_reset(RdIntervals *s) { s->n = 0; }

// Push next chronological byte b, preserving all distinct suffix-class intervals up to RD_MAX_DEPTH.
static inline void rd_iv_push(const RdIndex *idx, RdIntervals *s, uint8_t b) {
    if (b == 0) { s->n = 0; return; }
    RdIntervals nxt;
    nxt.n = 0;
    RdSpan base = rd_extend(idx, rd_full(idx), b);
    if (base.r > base.l) {
        nxt.m[nxt.n++] = (RdMatch){base, 1};
    }
    for (int i = 0; i < s->n; i++) {
        int nl = s->m[i].len + 1;
        if (nl > RD_MAX_DEPTH) continue;
        RdSpan q = rd_extend(idx, s->m[i].iv, b);
        if (q.r <= q.l) break;
        // Collapse nested suffix classes with identical interval (exact Theorem 2 collapse!)
        if (nxt.n > 0 && nxt.m[nxt.n - 1].iv.l == q.l && nxt.m[nxt.n - 1].iv.r == q.r) {
            nxt.m[nxt.n - 1].len = nl;
        } else {
            nxt.m[nxt.n++] = (RdMatch){q, nl};
        }
    }
    *s = nxt;
}

// Count byte histogram in bwt[l..r), excluding 0x00 document separators.
static inline uint32_t rd_iv_hist(const RdIndex *idx, RdSpan iv, uint32_t hist[256],
                                  int exclude_doc) {
    memset(hist, 0, 256 * sizeof(uint32_t));
    uint32_t l = iv.l, r = iv.r, valid = 0;
    if (l >= r) return 0;
    if (exclude_doc >= 0 && r - l <= 2048) {
        uint32_t dlo = idx->docs[exclude_doc].start;
        uint32_t dhi = dlo + idx->docs[exclude_doc].len;
        for (uint32_t i = l; i < r; i++) {
            uint8_t y = idx->bwt[i];
            if (y == 0) continue;
            uint32_t j = idx->sa[i];
            if (j < idx->hdr.n_bytes) {
                uint32_t orig = idx->hdr.n_bytes - 1u - j;
                if (orig >= dlo && orig < dhi) continue;
            }
            hist[y]++;
            valid++;
        }
        return valid;
    }
    uint32_t first = (l + RD_RANK_STRIDE - 1u) / RD_RANK_STRIDE;
    uint32_t last  = r / RD_RANK_STRIDE;
    if (r - l <= 128 || last <= first) {
        for (uint32_t i = l; i < r; i++) {
            uint8_t y = idx->bwt[i];
            if (y) { hist[y]++; valid++; }
        }
    } else {
        for (int b = 1; b < 256; b++) {
            uint32_t c = idx->rank[last][b] - idx->rank[first][b];
            hist[b] = c;
            valid += c;
        }
        for (uint32_t i = l; i < first * RD_RANK_STRIDE; i++) {
            uint8_t y = idx->bwt[i];
            if (y) { hist[y]++; valid++; }
        }
        for (uint32_t i = last * RD_RANK_STRIDE; i < r; i++) {
            uint8_t y = idx->bwt[i];
            if (y) { hist[y]++; valid++; }
        }
    }
    return valid;
}

// Analytical depth-dependent fresh hazard h(d) and carry retention r(d)
// calibrated for technical markdown + code repositories (monotonic in suffix length d).
static inline double rd_hazard(int d) {
    if (d <= 0) return 0.0;
    // Smooth logistic ramp: low trust at d=1..2, high trust at d>=5
    double x = (double)d;
    return 0.04 + 0.72 * (x * x) / (x * x + 16.0);
}
static inline double rd_retain(int d) {
    if (d <= 0) return 0.0;
    double x = (double)d;
    return 0.55 + 0.42 * x / (x + 4.0);
}

// Exact All-Depth Mass-Per-Location Copy Filter (Theorem 2 of exact-copy-memory)
typedef struct {
    RdIntervals iv;
    double coeff[RD_MAX_DEPTH + 1]; // per-location carry mass at each depth
    double observed;
} RdFilter;

typedef struct {
    double q[256];                  // exact normalized next-byte distribution
    double next_coeff[RD_MAX_DEPTH + 1];
    double rest;                    // residual probability assigned to background p0
    double copy_mass;               // 1 - rest
    int    peak_depth;
} RdStep;

static inline void rd_filter_reset(RdFilter *f) {
    memset(f, 0, sizeof *f);
    f->observed = 1.0;
}

// Predict next byte after pushing byte x. Exact mass-per-location collapse!
static void rd_filter_step(const RdIndex *idx, RdFilter *f, uint8_t x,
                           int exclude_doc, RdStep *out) {
    rd_iv_push(idx, &f->iv, x);
    memset(out->q, 0, sizeof out->q);
    memset(out->next_coeff, 0, sizeof out->next_coeff);

    double carrier[RD_MAX_DEPTH + 1];
    memset(carrier, 0, sizeof carrier);
    uint32_t valid_cnt[RD_MAX_DEPTH + 1];
    uint32_t hists[RD_MAX_DEPTH + 1][256];
    memset(valid_cnt, 0, sizeof valid_cnt);
    double used = 0.0;
    double obs = f->observed > 1e-300 ? f->observed : 1.0;

    // First compute exact non-excluded histograms so self-only intervals never steal mass!
    int peak_valid = 0;
    for (int i = f->iv.n - 1; i >= 0; i--) {
        RdMatch m = f->iv.m[i];
        uint32_t v = rd_iv_hist(idx, m.iv, hists[i], exclude_doc);
        valid_cnt[i] = v;
        if (v > 0 && m.len > peak_valid) peak_valid = m.len;
    }

    int prev_valid_len = 0;
    for (int i = 0; i < f->iv.n; i++) {
        if (valid_cnt[i] == 0) continue;
        RdMatch m = f->iv.m[i];
        double sum_c = 0.0;
        for (int k = prev_valid_len; k < m.len; k++) sum_c += f->coeff[k];
        double a = sum_c * (double)valid_cnt[i] / obs;
        if (a > 0.999999 - used) a = 0.999999 - used;
        if (a < 0.0) a = 0.0;
        carrier[m.len] = a;
        used += a;
        prev_valid_len = m.len;
    }

    double rest = 1.0 - used;
    if (rest < 1e-12) rest = 1e-12;
    out->peak_depth = peak_valid;

    for (int i = f->iv.n - 1; i >= 0; i--) {
        if (valid_cnt[i] == 0) continue;
        RdMatch m = f->iv.m[i];
        uint32_t valid = valid_cnt[i];
        double h = rd_hazard(m.len);
        double ret = rd_retain(m.len);
        double w_tot = carrier[m.len] + rest * h;
        rest *= (1.0 - h);
        double w_loc = w_tot / (double)valid;
        out->next_coeff[m.len] = w_loc * ret;
        const uint32_t *hist = hists[i];
        for (int b = 1; b < 256; b++) {
            if (hist[b]) out->q[b] += w_loc * (double)hist[b];
        }
    }

    out->rest = rest;
    out->copy_mass = 1.0 - rest;
    double mass = 0.0;
    for (int b = 1; b < 256; b++) {
        out->q[b] += rest * idx->hdr.unigram[b];
        mass += out->q[b];
    }
    if (mass > 0.0) {
        double inv = 1.0 / mass;
        for (int b = 1; b < 256; b++) out->q[b] *= inv;
    }
}

static inline void rd_filter_observe(RdFilter *f, const RdStep *st, uint8_t y) {
    double py = st->q[y];
    f->observed = py > 1e-300 ? py : 1e-300;
    memcpy(f->coeff, st->next_coeff, sizeof f->coeff);
}

// Minimum-KL Periodic-Exit Projection (v9 Theorem 5) on ring buffer of length <= 128.
// If window[0..W-1] is periodic with period d <= W/2, returns forbidden byte and projects q
// so q[forbid] <= 0.5 (exact KL-minimal half-space projection!).
static int rd_minkl_period_exit(const uint8_t *buf, int len, double q[256]) {
    int W = len < 128 ? len : 128;
    if (W < 8) return -1;
    const uint8_t *w = buf + (len - W);
    int forbid = -1;
    for (int d = 1; d <= W / 2; d++) {
        int ok = 1;
        for (int i = d; i < W; i++) {
            if (w[i] != w[i - d]) { ok = 0; break; }
        }
        if (ok) {
            forbid = w[W - d];
            break;
        }
    }
    if (forbid >= 1 && q[forbid] > 0.5) {
        double other = 1.0 - q[forbid];
        if (other > 1e-15) {
            double scale = 0.5 / other;
            for (int b = 1; b < 256; b++) {
                if (b == forbid) q[b] = 0.5;
                else q[b] *= scale;
            }
        }
    }
    return forbid;
}

// Build index from memory buffer T[0..n_bytes-1] (0x00 doc separators, non-empty).
static int rd_build_fm(RdIndex *idx) {
    uint32_t N = idx->hdr.n_bytes;
    uint8_t *rev = malloc((size_t)N + 1u);
    int32_t *sa32 = malloc(((size_t)N + 1u) * sizeof(int32_t));
    if (!rev || !sa32) { free(rev); free(sa32); return 0; }

    uint64_t uni_cnt[256] = {0};
    uint64_t uni_tot = 0;
    for (uint32_t i = 0; i < N; i++) {
        uint8_t b = idx->text[i];
        rev[N - 1u - i] = b;
        if (b) { uni_cnt[b]++; uni_tot++; }
    }
    rev[N] = 0;

    // Smoothed background unigram p0(y) over 1..255
    double denom = (double)uni_tot + 255.0 * 0.5;
    idx->hdr.unigram[0] = 0.0;
    for (int b = 1; b < 256; b++) {
        idx->hdr.unigram[b] = ((double)uni_cnt[b] + 0.5) / denom;
    }

    sais_bytes(rev, sa32, (int32_t)(N + 1u));

    idx->sa  = malloc(((size_t)N + 1u) * sizeof(uint32_t));
    idx->bwt = malloc((size_t)N + 1u);
    uint32_t nblk = (N + 1u) / RD_RANK_STRIDE + 1u;
    idx->hdr.n_rank_blocks = nblk;
    idx->rank = calloc(nblk, sizeof *idx->rank);
    if (!idx->sa || !idx->bwt || !idx->rank) { free(rev); free(sa32); return 0; }

    uint32_t cnt_r[256] = {0};
    for (uint32_t i = 0; i < N; i++) cnt_r[rev[i]]++;
    // Slot 0 in SA is the unique sentinel rev[N]; then all bytes 0..255 in ascending order.
    uint32_t acc = 1;
    for (int b = 0; b < 256; b++) {
        idx->hdr.c_table[b] = acc;
        acc += cnt_r[b];
    }

    uint32_t running[256] = {0};
    for (uint32_t k = 0; k <= N; k++) {
        uint32_t j = (uint32_t)sa32[k];
        idx->sa[k] = j;
        uint8_t bw = (j == 0) ? 0 : rev[j - 1u];
        idx->bwt[k] = bw;
        if (k % RD_RANK_STRIDE == 0) {
            memcpy(idx->rank[k / RD_RANK_STRIDE], running, sizeof running);
        }
        running[bw]++;
    }
    if ((N + 1u) % RD_RANK_STRIDE == 0) {
        memcpy(idx->rank[(N + 1u) / RD_RANK_STRIDE], running, sizeof running);
    }

    idx->hdr.corpus_hash = rd_fnv1a(idx->text, N);
    memcpy(idx->hdr.magic, RD_MAGIC, 8);
    idx->hdr.version = 1;
    free(rev);
    free(sa32);
    return 1;
}

static int rd_save(const RdIndex *idx, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    size_t N1 = (size_t)idx->hdr.n_bytes + 1u;
    int ok = 1;
    ok &= fwrite(&idx->hdr, sizeof idx->hdr, 1, f) == 1;
    ok &= fwrite(idx->docs, sizeof(RdDoc), idx->hdr.n_docs, f) == idx->hdr.n_docs;
    ok &= fwrite(idx->secs, sizeof(RdSection), idx->hdr.n_secs, f) == idx->hdr.n_secs;
    ok &= fwrite(idx->text, 1, idx->hdr.n_bytes, f) == idx->hdr.n_bytes;
    ok &= fwrite(idx->bwt,  1, N1, f) == N1;
    ok &= fwrite(idx->sa,   sizeof(uint32_t), N1, f) == N1;
    ok &= fwrite(idx->rank, sizeof *idx->rank, idx->hdr.n_rank_blocks, f) == idx->hdr.n_rank_blocks;
    ok &= fclose(f) == 0;
    return ok;
}

static int rd_load(RdIndex *idx, const char *path) {
    memset(idx, 0, sizeof *idx);
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    if (fread(&idx->hdr, sizeof idx->hdr, 1, f) != 1 ||
        memcmp(idx->hdr.magic, RD_MAGIC, 8) != 0 ||
        idx->hdr.version != 1 || idx->hdr.n_bytes == 0) {
        (void)fclose(f);
        return 0;
    }
    size_t N1 = (size_t)idx->hdr.n_bytes + 1u;
    idx->docs = malloc(idx->hdr.n_docs * sizeof(RdDoc));
    idx->secs = malloc((idx->hdr.n_secs ? idx->hdr.n_secs : 1) * sizeof(RdSection));
    idx->text = malloc(idx->hdr.n_bytes);
    idx->bwt  = malloc(N1);
    idx->sa   = malloc(N1 * sizeof(uint32_t));
    idx->rank = malloc(idx->hdr.n_rank_blocks * sizeof *idx->rank);
    if (!idx->docs || !idx->secs || !idx->text || !idx->bwt || !idx->sa || !idx->rank) {
        (void)fclose(f); rd_free(idx); return 0;
    }
    int ok = 1;
    ok &= fread(idx->docs, sizeof(RdDoc), idx->hdr.n_docs, f) == idx->hdr.n_docs;
    ok &= fread(idx->secs, sizeof(RdSection), idx->hdr.n_secs, f) == idx->hdr.n_secs;
    ok &= fread(idx->text, 1, idx->hdr.n_bytes, f) == idx->hdr.n_bytes;
    ok &= fread(idx->bwt,  1, N1, f) == N1;
    ok &= fread(idx->sa,   sizeof(uint32_t), N1, f) == N1;
    ok &= fread(idx->rank, sizeof *idx->rank, idx->hdr.n_rank_blocks, f) == idx->hdr.n_rank_blocks;
    (void)fclose(f);
    if (!ok) { rd_free(idx); return 0; }
    return 1;
}

// =========================================================================
// TransCopy Edit-Bridging & Token-Realignment Cursor Engine for Repo Context
// (Directly transfers our V7-4K / M3 TransCopy breakthrough into rd!)
// =========================================================================
enum { RD_TC_BEAM = 12, RD_TC_RULES = 8, RD_TC_TOK = 24 };
typedef struct {
    uint8_t src[RD_TC_TOK], tgt[RD_TC_TOK], slen, tlen;
} RdTcRule;
typedef struct {
    uint32_t pos;       // aligned byte position in idx->text (predicts idx->text[pos+1])
    int      doc_id;
    uint8_t  mode;      // 0=LOCK, 1=SUB, 2=INS, 3=TOK_WAIT, 4=TRANS
    uint8_t  gap, edits, from_edit;
    int      total_match;
    double   log_w;
    uint32_t tok_end;
    uint8_t  tok_delim;
    uint8_t  tok_src[RD_TC_TOK], tok_tgt[RD_TC_TOK], tok_slen, tok_tlen;
    uint8_t  tr_tgt[RD_TC_TOK], tr_len, tr_pos;
    uint32_t tr_src_end;
    RdTcRule rules[RD_TC_RULES];
    int      n_rules;
} RdTcCursor;

typedef struct {
    RdTcCursor c[RD_TC_BEAM];
    int n;
} RdTcBeam;

static inline int rd_is_ident(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

static void rd_tc_add(RdTcBeam *b, const RdTcCursor *c) {
    for (int i = 0; i < b->n; i++) {
        if (b->c[i].pos == c->pos && b->c[i].mode == c->mode && b->c[i].tok_end == c->tok_end) {
            if (c->log_w > b->c[i].log_w) b->c[i] = *c;
            return;
        }
    }
    if (b->n < RD_TC_BEAM) { b->c[b->n++] = *c; return; }
    int worst = 0;
    for (int i = 1; i < b->n; i++) if (b->c[i].log_w < b->c[worst].log_w) worst = i;
    if (c->log_w > b->c[worst].log_w) b->c[worst] = *c;
}

// Seed from exact FM-index intervals (excluding exclude_doc) and emit TransCopy distribution!
static double rd_tc_predict(const RdIndex *idx, RdTcBeam *beam, const RdIntervals *iv,
                            int exclude_doc, double q_tc[256], int *best_doc, uint32_t *best_pos) {
    // Seed up to 6 deep origins from FM-index intervals
    int seeded = 0;
    for (int i = iv->n - 1; i >= 0 && seeded < 6; i--) {
        RdMatch m = iv->m[i];
        if (m.len < 5) break;
        uint32_t cnt = m.iv.r - m.iv.l;
        if (cnt > 64) continue;
        for (uint32_t k = m.iv.l; k < m.iv.r && seeded < 6; k++) {
            uint32_t j = idx->sa[k];
            if (j >= idx->hdr.n_bytes) continue;
            uint32_t orig = idx->hdr.n_bytes - 1u - j;
            int doc = rd_find_doc(idx, orig);
            if (doc < 0 || doc == exclude_doc) continue;
            if (orig + 1u >= idx->docs[doc].start + idx->docs[doc].len) continue;
            RdTcCursor nc = {0};
            nc.pos = orig; nc.doc_id = doc; nc.mode = 0;
            nc.total_match = m.len;
            nc.log_w = 0.35 * (double)(m.len < 24 ? m.len : 24);
            rd_tc_add(beam, &nc);
            seeded++;
        }
    }
    memset(q_tc, 0, 256 * sizeof(double));
    *best_doc = -1; *best_pos = 0;
    if (beam->n == 0) return 0.0;

    double max_lw = -1e30;
    for (int i = 0; i < beam->n; i++) if (beam->c[i].log_w > max_lw) max_lw = beam->c[i].log_w;
    double cw[RD_TC_BEAM], sum = 0.0;
    for (int i = 0; i < beam->n; i++) {
        double z = beam->c[i].log_w - max_lw;
        cw[i] = z > -25.0 ? exp(z) : 0.0;
        sum += cw[i];
    }
    if (sum <= 0.0) return 0.0;
    double conf = 1.0 / (1.0 + exp(-(max_lw - 1.8)));
    double inv = conf / sum, mass_tot = 0.0, top_w = 0.0;

    for (int i = 0; i < beam->n; i++) {
        const RdTcCursor *c = &beam->c[i];
        double w = cw[i] * inv;
        if (w < 1e-6) continue;
        uint32_t dend = idx->docs[c->doc_id].start + idx->docs[c->doc_id].len;
        if (c->mode == 0) {
            if (c->pos + 1u >= dend) continue;
            uint8_t y = idx->text[c->pos + 1u];
            if (c->from_edit && y) {
                q_tc[y] += w; mass_tot += w;
                if (w > top_w) { top_w = w; *best_doc = c->doc_id; *best_pos = c->pos + 1u; }
            }
            // Check learned token transduction rule
            for (int r = 0; r < c->n_rules; r++) {
                const RdTcRule *rl = &c->rules[r];
                if (c->pos + 1u + rl->slen <= dend &&
                    memcmp(idx->text + c->pos + 1u, rl->src, rl->slen) == 0 &&
                    rl->tgt[0] != y) {
                    q_tc[rl->tgt[0]] += w * 0.75; mass_tot += w * 0.75;
                    if (w * 0.75 > top_w) { top_w = w * 0.75; *best_doc = c->doc_id; *best_pos = c->pos + 1u; }
                    break;
                }
            }
        } else if (c->mode == 1 || c->mode == 2) {
            if (c->pos + 1u < dend) {
                uint8_t y = idx->text[c->pos + 1u];
                if (y) { q_tc[y] += w * 0.65; mass_tot += w * 0.65; }
            }
        } else if (c->mode == 3) {
            if (c->tok_delim) { q_tc[c->tok_delim] += w * 0.40; mass_tot += w * 0.40; }
        } else if (c->mode == 4 && c->tr_pos < c->tr_len) {
            uint8_t y = c->tr_tgt[c->tr_pos];
            if (y) {
                q_tc[y] += w * 0.85; mass_tot += w * 0.85;
                if (w > top_w) { top_w = w; *best_doc = c->doc_id; *best_pos = c->pos; }
            }
        }
    }
    if (mass_tot > 0.85) {
        double s = 0.85 / mass_tot;
        for (int b = 1; b < 256; b++) q_tc[b] *= s;
        mass_tot = 0.85;
    }
    return mass_tot;
}

static void rd_tc_observe(const RdIndex *idx, RdTcBeam *beam, uint8_t y, double base_py) {
    double lpy = log(base_py > 1e-9 ? base_py : 1e-9);
    RdTcBeam nxt = {0};
    for (int i = 0; i < beam->n; i++) {
        RdTcCursor c = beam->c[i];
        uint32_t dend = idx->docs[c.doc_id].start + idx->docs[c.doc_id].len;
        if (c.mode == 0) {
            if (c.pos + 1u >= dend) continue;
            uint8_t ex = idx->text[c.pos + 1u];
            // Transduction firing
            for (int r = 0; r < c.n_rules; r++) {
                const RdTcRule *rl = &c.rules[r];
                if (c.pos + 1u + rl->slen <= dend &&
                    memcmp(idx->text + c.pos + 1u, rl->src, rl->slen) == 0 &&
                    rl->tgt[0] == y && rl->tgt[0] != ex) {
                    RdTcCursor tr = c;
                    tr.from_edit = 1; tr.total_match++;
                    tr.log_w = fmin(tr.log_w + fmin(log(0.8) - lpy, 3.0), 12.0);
                    if (rl->tlen == 1) { tr.pos = c.pos + rl->slen; tr.mode = 0; }
                    else {
                        tr.mode = 4; memcpy(tr.tr_tgt, rl->tgt, rl->tlen);
                        tr.tr_len = rl->tlen; tr.tr_pos = 1; tr.tr_src_end = c.pos + rl->slen;
                    }
                    rd_tc_add(&nxt, &tr);
                    break;
                }
            }
            if (ex == y) {
                c.pos++; c.total_match++;
                c.log_w = fmin(c.log_w + fmin(log(0.88) - lpy, 3.2), 12.0);
                rd_tc_add(&nxt, &c);
            } else if (c.total_match >= 6 && c.edits < 16 && c.log_w > 0.6) {
                // DEL
                if (c.pos + 2u < dend && idx->text[c.pos + 2u] == y) {
                    RdTcCursor d = c; d.pos += 2u; d.edits++; d.from_edit = 1; d.total_match++;
                    d.log_w = c.log_w - 2.0 + fmin(log(0.8) - lpy, 2.5);
                    if (d.log_w > -1.0) rd_tc_add(&nxt, &d);
                }
                // SUB
                { RdTcCursor s = c; s.pos++; s.mode = 1; s.gap = 1; s.edits++; s.from_edit = 1;
                  s.log_w = c.log_w - 1.8; if (s.log_w > -1.5) rd_tc_add(&nxt, &s); }
                // INS
                { RdTcCursor in = c; in.mode = 2; in.gap = 1; in.edits++; in.from_edit = 1;
                  in.log_w = c.log_w - 2.2; if (in.log_w > -1.5) rd_tc_add(&nxt, &in); }
                // TOK_WAIT (identifier-length-invariant!)
                if (rd_is_ident(ex) && rd_is_ident(y)) {
                    uint32_t ss = c.pos + 1u;
                    while (ss > idx->docs[c.doc_id].start && (c.pos + 1u - ss) < 12 &&
                           rd_is_ident(idx->text[ss - 1u])) ss--;
                    uint32_t se = c.pos + 1u;
                    while (se < dend && (se - ss) < RD_TC_TOK && rd_is_ident(idx->text[se])) se++;
                    if (se < dend && se > ss && (se - ss) < RD_TC_TOK && !rd_is_ident(idx->text[se])) {
                        RdTcCursor tk = c; tk.mode = 3; tk.edits++; tk.from_edit = 1;
                        tk.tok_end = se; tk.tok_delim = idx->text[se];
                        tk.tok_slen = (uint8_t)(se - ss);
                        memcpy(tk.tok_src, idx->text + ss, tk.tok_slen);
                        uint32_t pref = (c.pos + 1u) - ss;
                        tk.tok_tlen = 0;
                        for (uint32_t p = 0; p < pref && tk.tok_tlen < RD_TC_TOK - 1; p++)
                            tk.tok_tgt[tk.tok_tlen++] = tk.tok_src[p];
                        tk.tok_tgt[tk.tok_tlen++] = y;
                        tk.log_w = c.log_w - 1.5;
                        if (tk.log_w > -1.5) rd_tc_add(&nxt, &tk);
                    }
                }
            }
        } else if (c.mode == 1 || c.mode == 2) {
            if (c.pos + 1u < dend && idx->text[c.pos + 1u] == y) {
                c.pos++; c.mode = 0; c.gap = 0; c.total_match++;
                c.log_w = fmin(c.log_w + fmin(log(0.85) - lpy, 3.0), 12.0);
                rd_tc_add(&nxt, &c);
            } else if (c.gap < 2) {
                if (c.mode == 1) c.pos++;
                c.gap++; c.log_w -= 1.5;
                if (c.log_w > -2.0) rd_tc_add(&nxt, &c);
            }
        } else if (c.mode == 3) {
            if (y == c.tok_delim) {
                // Re-locked! Learn exact identifier transduction rule
                if (c.tok_slen >= 2 && c.tok_tlen >= 2 &&
                    !(c.tok_slen == c.tok_tlen && memcmp(c.tok_src, c.tok_tgt, c.tok_slen) == 0)) {
                    int slot = c.n_rules < RD_TC_RULES ? c.n_rules++ : RD_TC_RULES - 1;
                    memcpy(c.rules[slot].src, c.tok_src, c.tok_slen);
                    memcpy(c.rules[slot].tgt, c.tok_tgt, c.tok_tlen);
                    c.rules[slot].slen = c.tok_slen;
                    c.rules[slot].tlen = c.tok_tlen;
                }
                c.pos = c.tok_end; c.mode = 0; c.gap = 0; c.total_match++;
                c.log_w = fmin(c.log_w + fmin(log(0.82) - lpy, 3.0), 12.0);
                rd_tc_add(&nxt, &c);
            } else if (rd_is_ident(y) && c.tok_tlen < RD_TC_TOK) {
                c.tok_tgt[c.tok_tlen++] = y; c.log_w -= 0.1;
                if (c.log_w > -2.5) rd_tc_add(&nxt, &c);
            }
        } else if (c.mode == 4) {
            if (c.tr_pos < c.tr_len && c.tr_tgt[c.tr_pos] == y) {
                c.tr_pos++; c.total_match++;
                c.log_w = fmin(c.log_w + fmin(log(0.88) - lpy, 3.2), 12.0);
                if (c.tr_pos == c.tr_len) { c.pos = c.tr_src_end; c.mode = 0; }
                rd_tc_add(&nxt, &c);
            }
        }
    }
    *beam = nxt;
}
