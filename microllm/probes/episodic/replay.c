/* Causal external-memory experiment. Reads only validation and score.c output.
 * No training, tokenizer, model changes or learned retrieval vectors. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include "probe.h"
#include "copy_cache.h"

enum {
    PAGE = 64,
    DIM = 64,
    TABLES = 8,
    BITS = 8,
    TOP = 4,
    MIN_MATCH = 8,
    BUCKETS = 1 << BITS,
    PREFIX_BUCKETS = 1 << 16
};
enum { BASE, LOCAL, PAGES, NEIGHBORS, FAR, BOTH, BOUNDED, GATED, FULL_GATE, WINDOW_GATE, ARMS };
static const char *names[] = {"base", "local",   "pages", "neighbors", "far",
                              "both", "bounded", "gated", "full_gate", "window_gate"};

typedef struct {
    float v[DIM];
    int next[TABLES], seen;
} Page;
typedef struct {
    int head[TABLES][BUCKETS];
    Page *pages;
    int count;
} Bank;
typedef struct {
    int pos, len;
} Match;
typedef struct {
    double bits[ARMS];
    long n, used[ARMS], hits[ARMS], candidates;
} Stats;

static void *alloc(size_t n, size_t size) {
    void *p = calloc(n, size);
    if (!p) {
        perror("calloc");
        exit(1);
    }
    return p;
}

static uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    return x ^ (x >> 16);
}

/* Signed bag of 4-byte substrings, then 8 tables of 8 random hyperplanes.
 * These are lexical summaries. They do not use the learned V5 salience gate. */
static float planes[DIM][TABLES * BITS];
static void init_planes(void) {
    for (unsigned i = 0; i < DIM; i++) {
        for (unsigned j = 0; j < TABLES * BITS; j++) {
            unsigned id = 2 * (i * TABLES * BITS + j) + 42;
            double u = (mix(id) + 0.5) / 4294967296.0;
            double v = (mix(id + 1) + 0.5) / 4294967296.0;
            planes[i][j] = (float)(sqrt(-2 * log(u)) * cos(6.283185307179586 * v));
        }
    }
}
static void sketch(const uint8_t *s, float *v, uint8_t *hash) {
    memset(v, 0, DIM * sizeof(*v));
    for (int i = 0; i <= PAGE - 4; i++) {
        uint32_t x;
        memcpy(&x, s + i, 4);
        x = mix(x);
        v[x % DIM] += (x >> 31) ? 1.0f : -1.0f;
    }
    float a[TABLES * BITS] = {0}, n = 0;
    for (int i = 0; i < DIM; i++) {
        n += v[i] * v[i];
        if (v[i] != 0)
            for (int j = 0; j < TABLES * BITS; j++)
                a[j] += v[i] * planes[i][j];
    }
    float inv = 1.0f / sqrtf(n);
    for (int i = 0; i < DIM; i++)
        v[i] *= inv;
    memset(hash, 0, TABLES);
    for (int j = 0; j < TABLES * BITS; j++)
        hash[j / BITS] |= (a[j] > 0) << (j % BITS);
}
static void insert_page(Bank *b, const uint8_t *s) {
    int i = b->count++;
    Page *p = b->pages + i;
    uint8_t hash[TABLES];
    sketch(s + i * PAGE, p->v, hash);
    for (int t = 0; t < TABLES; t++) {
        p->next[t] = b->head[t][hash[t]];
        b->head[t][hash[t]] = i + 1;
    }
}
static int select_pages(Bank *b, const uint8_t *s, int pos, int *best) {
    float q[DIM], sim[TOP];
    uint8_t hash[TABLES];
    sketch(s + pos - PAGE, q, hash);
    for (int j = 0; j < TOP; j++) {
        best[j] = -100;
        sim[j] = -2;
    }
    int count = 0;
    /* Mirror the full scan for <=64 entries, then switch to SimHash. */
    int small = b->count <= 64;
    for (int t = 0; t < (small ? 1 : TABLES); t++) {
        int k = small ? b->count : b->head[t][hash[t]];
        while (k) {
            int idx = k - 1;
            Page *p = b->pages + idx;
            k = small ? idx : p->next[t];
            if (p->seen == pos)
                continue;
            p->seen = pos;
            count++;
            float dot = 0;
            for (int i = 0; i < DIM; i++)
                dot += p->v[i] * q[i];
            int j = TOP - 1;
            if (dot <= sim[j])
                continue;
            while (j && dot > sim[j - 1]) {
                sim[j] = sim[j - 1];
                best[j] = best[j - 1];
                j--;
            }
            sim[j] = dot;
            best[j] = idx;
        }
    }
    return count;
}

static unsigned bucket(const uint8_t *after) {
    uint32_t x, y;
    memcpy(&x, after - 8, 4);
    memcpy(&y, after - 4, 4);
    return mix(x + 33 * y) % PREFIX_BUCKETS;
}
static Match longer(Match a, Match b) {
    return (a.len > b.len || (a.len == b.len && a.pos >= b.pos)) ? a : b;
}
/* Every p is a proposed *continuation byte*, never the position after it.
 * p < pos. The query ends at pos-1. The target at pos is unavailable here. */
static void lookup(const uint8_t *s, int pos, int cut, int *head, int *prev, const int *best,
                   Match *pred) {
    for (int p = head[bucket(s + pos)]; p; p = prev[p]) {
        assert(p < pos);
        if (memcmp(s + p - MIN_MATCH, s + pos - MIN_MATCH, MIN_MATCH))
            continue;
        int lower = p >= cut ? cut : 0;
        if (p - lower < MIN_MATCH)
            continue;
        int n = MIN_MATCH;
        while (n < PAGE && p - n > lower && s[p - n - 1] == s[pos - n - 1])
            n++;
        Match m = {p, n};
        if (p >= cut) {
            pred[LOCAL] = longer(pred[LOCAL], m);
            continue;
        }
        pred[FAR] = longer(pred[FAR], m);
        /* Enforce page membership of the anchor (the last matching byte).
         * Copy/rerank may read neighboring raw bytes, strictly before cut. */
        int page = (p - 1) / PAGE;
        if (page >= cut / PAGE)
            continue;
        for (int i = 0; i < TOP; i++) {
            if (page == best[i])
                pred[PAGES] = longer(pred[PAGES], m);
            if (abs(page - best[i]) <= 1)
                pred[NEIGHBORS] = longer(pred[NEIGHBORS], m);
        }
    }
    pred[BOTH] = longer(pred[LOCAL], pred[FAR]);
}

static void replay_file(const uint8_t *s, int len, Row *rows, int n, Stats *st) {
    Bank bank = {0};
    bank.pages = alloc(len / PAGE, sizeof(Page));
    CopyCache *cache = alloc(1, sizeof(CopyCache));
    CopyCache *window = alloc(1, sizeof(CopyCache));
    CopyGate gate = {0}, full_gate = {0}, window_gate = {0};
    int *head = alloc(PREFIX_BUCKETS, sizeof(int)), *prev = alloc(len, sizeof(int));
    int inserted = MIN_MATCH;
    for (int i = 0; i < n; i++) {
        const Row *row = &rows[i];
        int cut = (int)(row->window_start - row->file_start);
        assert(cut >= SEQ && cut + SEQ < len);
        // Same memory budget and file-level adaptation, no sources before this window.
        memset(window, 0, sizeof(*window));
        while ((bank.count + 1) * PAGE <= cut)
            insert_page(&bank, s);
        for (int k = 0; k < SCORED; k++) {
            int pos = cut + SEQ - SCORED + 1 + k;
            while (inserted < pos) {
                int p = inserted++;
                unsigned h = bucket(s + p);
                prev[p] = head[h];
                head[h] = p;
            }
            int best[TOP];
            st->candidates += select_pages(&bank, s, pos, best);
            Match pred[ARMS] = {{0}};
            lookup(s, pos, cut, head, prev, best, pred);
            while (cache->pos < (uint64_t)pos)
                copy_observe(cache, s[cache->pos]);
            CopyPrediction p = copy_predict(cache);
            if (p.len) {
                assert(p.source < (uint64_t)pos && s[p.source] == p.byte);
                pred[BOUNDED] = (Match){(int)p.source, (int)p.len};
            }
            pred[GATED] = pred[BOUNDED];
            pred[FULL_GATE] = pred[BOTH];
            while (window->pos < (uint64_t)(pos - cut))
                copy_observe(window, s[cut + window->pos]);
            CopyPrediction w = copy_predict(window);
            if (w.len) {
                assert(w.source < (uint64_t)(pos - cut) && s[cut + w.source] == w.byte);
                pred[WINDOW_GATE] = (Match){cut + (int)w.source, (int)w.len};
            }
            CopyGate *gates[ARMS] = {
                [GATED] = &gate, [FULL_GATE] = &full_gate, [WINDOW_GATE] = &window_gate};
            st->n++;
            double base = row->bits[k], prob = exp2(-base);
            assert(isfinite(base) && base >= 0);
            for (int a = 0; a < ARMS; a++) {
                if (pred[a].len == 0) {
                    st->bits[a] += base;
                    continue;
                }
                assert(pred[a].pos < pos);
                if (a == PAGES || a == NEIGHBORS || a == FAR)
                    assert(pred[a].pos < cut);
                int hit = s[pred[a].pos] == s[pos];
                st->used[a]++;
                st->hits[a] += hit;
                double alpha = gates[a] ? copy_weight(gates[a], pred[a].len) : .25;
                st->bits[a] -= log2((1 - alpha) * prob + alpha * hit);
                if (gates[a])
                    copy_update(gates[a], pred[a].len, prob, hit);
            }
        }
    }
    free(cache);
    free(window);
    free(bank.pages);
    free(prev);
    free(head);
}
static void *read_all(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        exit(1);
    }
    if (fseek(f, 0, SEEK_END))
        exit(1);
    long size = ftell(f);
    if (size <= 0 || size >= INT32_MAX)
        exit(1);
    rewind(f);
    *n = (size_t)size;
    void *p = alloc(*n, 1);
    if (fread(p, 1, *n, f) != *n)
        exit(1);
    fclose(f);
    return p;
}
typedef struct {
    int start, len, first, n;
    Stats stats;
} File;

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s scores-file\n", argv[0]);
        return 2;
    }
    init_planes();
    size_t bytes, scores;
    const uint8_t *data = read_all("data/blood_val.bin", &bytes);
    Row *rows = read_all(argv[1], &scores);
    size_t count = scores / sizeof(Row), idx = 0;
    File *files = alloc(count, sizeof(File));
    int docs = 0;
    /* Regenerate the schedule before scoring to reject truncated or shuffled rows. */
    for (size_t f = 0; f < bytes;) {
        const uint8_t *nul = memchr(data + f, 0, bytes - f);
        size_t end = nul ? (size_t)(nul - data) : bytes;
        if (end - f >= 2 * SEQ + 1) {
            if (docs >= (int)count)
                return 1;
            File *doc = &files[docs++];
            doc->start = f;
            doc->len = end - f;
            doc->first = idx;
            for (size_t off = f + SEQ + (end - f - 1) % SEQ; off + SEQ < end; off += SEQ) {
                if (idx >= count || rows[idx].file_start != f || rows[idx].window_start != off) {
                    fprintf(stderr, "Wrong score file or window at %zu\n", idx);
                    return 1;
                }
                idx++;
                doc->n++;
            }
        }
        f = end + 1;
    }
    if (idx * sizeof(Row) != scores || docs == 0)
        return 1;
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < docs; i++) {
        File *d = files + i;
        replay_file(data + d->start, d->len, rows + d->first, d->n, &d->stats);
    }
    puts("file_start,targets,avg_candidates,arm,bits,copies,hits");
    for (int i = 0; i < docs; i++) {
        Stats *s = &files[i].stats;
        for (int a = 0; a < ARMS; a++)
            printf("%d,%ld,%.5f,%s,%.9f,%ld,%ld\n", files[i].start, s->n,
                   (double)s->candidates / s->n, names[a], s->bits[a], s->used[a], s->hits[a]);
    }
    free(files);
    free(rows);
    free((void *)data);
    return 0;
}
