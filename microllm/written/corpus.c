#include "corpus.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PREFIX_BITS = 21, PREFIXES = 1 << PREFIX_BITS };
static inline unsigned bucket(const uint8_t *p) {
    return ((unsigned)p[-1] << 13) | ((unsigned)p[-2] << 5) | (p[-3] >> 3);
}

static inline uint64_t key(const uint8_t *end) {
    uint64_t v;
    memcpy(&v, end - 8, 8);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap64(v);
#endif
    return v;
}
// The most recent byte is the most significant digit. Ignore the value to
// be predicted, including in comparisons that reach the context length cap.
static inline int before(const uint8_t *a, const uint8_t *b) {
    for (int j = 0; j < SRC_MAX; j += 8) {
        uint64_t u = key(a - j), v = key(b - j);
        if (u != v)
            return u < v;
    }
    return 0;
}
static void swap_u32(uint32_t *a, uint32_t *b) {
    uint32_t t = *a;
    *a = *b;
    *b = t;
}
static void source_sort(uint32_t *a, size_t n, const uint8_t *s) {
    // Median of three, recurse on the shorter side. Equal contexts split
    // evenly. This order is deterministic even for repeated boilerplate.
    while (n > 18) {
        size_t mid = n / 2, last = n - 1;
        if (before(s + a[mid], s + a[0]))
            swap_u32(a + mid, a);
        if (before(s + a[last], s + a[mid]))
            swap_u32(a + last, a + mid);
        if (before(s + a[mid], s + a[0]))
            swap_u32(a + mid, a);
        const uint8_t *pivot = s + a[mid];
        size_t lo = 0, hi = n - 1;
        for (;;) {
            while (before(s + a[lo], pivot))
                lo++;
            while (before(pivot, s + a[hi]))
                hi--;
            if (lo >= hi)
                break;
            swap_u32(a + lo++, a + hi--);
        }
        if (lo < n - lo) {
            source_sort(a, lo, s);
            a += lo;
            n -= lo;
        } else {
            source_sort(a + lo, n - lo, s);
            n = lo;
        }
    }
    for (size_t i = 1; i < n; i++) {
        uint32_t z = a[i];
        size_t j = i;
        while (j && before(s + z, s + a[j - 1])) {
            a[j] = a[j - 1];
            j--;
        }
        a[j] = z;
    }
}
int corpus_build(const char *dest, const uint8_t *train, size_t n, size_t first) {
    if (n >= INT32_MAX || first >= n || (first && train[first - 1]))
        return -1;
    uint8_t *store = calloc(1, n - first + SRC_MAX + 1), *next = NULL, *temp = NULL;
    uint32_t *dir = NULL, *cur = NULL, *pos = NULL;
    CBlock *row = NULL;
    FILE *f = NULL;
    int ok = 0;
    if (!store)
        return -1;
    uint8_t *s = store + SRC_MAX;
    unsigned total = 0;
    for (size_t i = first; i < n;) {
        const uint8_t *z = memchr(train + i, 0, n - i);
        size_t end = z ? (size_t)(z - train) : n;
        if (end - i >= 9 && !memcmp(train + i, "// file: ", 9)) {
            const uint8_t *nl = memchr(train + i, '\n', end - i);
            if (nl)
                i = (size_t)(nl - train) + 1;
        }
        memcpy(s + total, train + i, end - i);
        total += (unsigned)(end - i);
        s[total++] = 0;
        i = end + 1;
    }
    // Sort by the 128 preceding bytes, newest first. At position zero a
    // virtual NUL closes the preceding document. Queries cannot include NUL.
    dir = calloc(PREFIXES + 1, 4);
    cur = malloc(PREFIXES * 4);
    pos = malloc((size_t)total * 4);
    next = malloc(total);
    temp = malloc(total);
    if (!dir || !cur || !pos || !next || !temp)
        goto done;
    unsigned freq[256] = {0};
    for (unsigned i = 0; i < total; i++) {
        dir[1 + bucket(s + i)]++;
        freq[s[i]]++;
    }
    for (unsigned j = 0; j < PREFIXES; j++) {
        cur[j] = dir[j];
        dir[j + 1] += dir[j];
    }
    for (unsigned i = 0; i < total; i++)
        pos[cur[bucket(s + i)]++] = i;
// Place the biggest bucket (indentation) near the front of the queue.
#pragma omp parallel for schedule(dynamic, 16)
    for (unsigned z = 0; z < PREFIXES; z++) {
        unsigned j = z ^ bucket(((const uint8_t *)"   ") + 3);
        source_sort(pos + dir[j], dir[j + 1] - dir[j], s);
    }
    for (unsigned i = 0; i < total; i++)
        next[i] = s[pos[i]];
    free(store);
    store = NULL;
    free(pos);
    pos = NULL;
    free(cur);
    cur = NULL;
    free(dir);
    dir = NULL;
    CHeader h = {.magic = 0x314d4642u,
                 .version = 1,
                 .n = total,
                 .limit = SRC_MAX,
                 .first = first,
                 .blocks = total / C_BLOCK + 1};
    row = calloc(h.blocks, sizeof(*row));
    if (!row)
        goto done;
    f = fopen(dest, "wbx");
    if (!f || fwrite(&h, sizeof(h), 1, f) != 1)
        goto done;
    // Wavelet matrix. Each stage partitions the preceding order stably.
    for (unsigned k = 0; k < 8; k++) {
        unsigned mask = 128u >> k;
        memset(row, 0, h.blocks * sizeof(*row));
        unsigned ones = 0;
        for (unsigned i = 0; i < total; i++) {
            CBlock *b = row + i / C_BLOCK;
            if (!(i % C_BLOCK))
                b->ones = ones;
            unsigned bit = !!(next[i] & mask);
            b->word[(i % C_BLOCK) / 32] |= bit << (i % 32);
            ones += bit;
        }
        if (total % C_BLOCK == 0)
            row[total / C_BLOCK].ones = ones;
        h.zero[k] = total - ones;
        unsigned dst[2] = {0, h.zero[k]};
        for (unsigned i = 0; i < total; i++)
            temp[dst[!!(next[i] & mask)]++] = next[i];
        uint8_t *swap = next;
        next = temp;
        temp = swap;
        if (fwrite(row, sizeof(*row), h.blocks, f) != h.blocks)
            goto done;
    }
    // Final runs are in bit-reversed order. Translate them back to the
    // sorted context ranges for the next observed symbol.
    unsigned base = 0;
    for (unsigned c = 0; c < 256; c++) {
        h.delta[c] = (int32_t)base;
        base += freq[c];
    }
    for (unsigned i = 0; i < total;) {
        unsigned c = next[i];
        h.delta[c] -= (int32_t)i;
        i += freq[c];
    }
    if (fseek(f, 0, SEEK_SET) || fwrite(&h, sizeof h, 1, f) != 1)
        goto done;
    ok = 1;
done:
    if (f && fclose(f))
        ok = 0;
    if (f && !ok)
        remove(dest);
    free(row);
    free(next);
    free(temp);
    free(pos);
    free(cur);
    free(dir);
    free(store);
    return ok ? 0 : -1;
}

static inline uint64_t word(const CBlock *row, unsigned j) {
    uint64_t value;
    memcpy(&value, row->word + 2 * j, sizeof value);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    value = (value >> 32) | (value << 32);
#endif
    return value;
}
static inline uint32_t rank_one(const CBlock *row, uint32_t end) {
    const CBlock *b = row + end / C_BLOCK;
    unsigned j = (end % C_BLOCK) / 64;
    uint64_t mask = (UINT64_C(1) << (end % 64)) - 1;
    unsigned n = b->ones;
    for (unsigned t = 0; t < j; t++)
        n += __builtin_popcountll(word(b, t));
    return n + __builtin_popcountll(word(b, j) & mask);
}
int corpus_view(Corpus *c, const void *data, size_t size) {
    if (size < sizeof(CHeader))
        return -1;
    const CHeader *h = data;
    if (h->magic != 0x314d4642u || h->version != 1 || h->limit != SRC_MAX || !h->n || h->n > INT32_MAX ||
        h->blocks != h->n / C_BLOCK + 1 || size != sizeof(*h) + 8 * sizeof(CBlock) * h->blocks)
        return -1;
    c->h = h;
    for (unsigned k = 0; k < 8; k++) {
        const CBlock *row = (const CBlock *)(h + 1) + k * h->blocks;
        c->level[k] = row;
        unsigned ones = 0;
        for (unsigned j = 0; j < h->blocks; j++) {
            if (row[j].ones != ones)
                return -1;
            for (unsigned a = 0; a < C_WORDS; a++)
                ones += __builtin_popcountll(word(row + j, a));
        }
        if (ones > h->n || h->zero[k] != h->n - ones || rank_one(row, h->n) != ones)
            return -1;
    }
    unsigned start = 0;
    for (unsigned b = 0; b < 256; b++) {
        unsigned l = 0, r = h->n;
        for (unsigned k = 0; k < 8; k++) {
            unsigned a = rank_one(c->level[k], l), d = rank_one(c->level[k], r);
            if (b & (128 >> k)) {
                l = h->zero[k] + a;
                r = h->zero[k] + d;
            } else {
                l -= a;
                r -= d;
            }
        }
        if (l != r && (int64_t)l + h->delta[b] != start)
            return -1;
        start += r - l;
    }
    return start == h->n ? 0 : -1;
}
void corpus_reset(const Corpus *c, CState *s) {
    s->size = 1;
    s->range[0] = (CRange){0, c->h->n, 0};
}

static inline void step(const Corpus *c, unsigned k, uint32_t lo, uint32_t hi, uint32_t *l0,
                        uint32_t *h0, uint32_t *l1, uint32_t *h1) {
    unsigned a = rank_one(c->level[k], lo), b = rank_one(c->level[k], hi);
    *l0 = lo - a;
    *h0 = hi - b;
    *l1 = c->h->zero[k] + a;
    *h1 = c->h->zero[k] + b;
}

// Compress identical intervals for consecutive suffix lengths. Under the
// LF mapping they have identical children. Truncate to SRC_MAX *before*
// extending a singleton interval of maximum length.
static void extend(const Corpus *c, CState *s, uint8_t y, const CRange *updated, unsigned n) {
    corpus_reset(c, s);
    if (!y)
        return;
    for (unsigned i = 0; i < n; i++) {
        if (updated[i].lo == updated[i].hi)
            break;
        if (i && updated[i - 1].len == SRC_MAX - 1)
            break;
        unsigned len = updated[i].len < SRC_MAX ? updated[i].len + 1 : SRC_MAX;
        uint32_t lo = updated[i].lo + (uint32_t)c->h->delta[y];
        uint32_t hi = updated[i].hi + (uint32_t)c->h->delta[y];
        CRange *prev = s->range + s->size - 1;
        if (lo == prev->lo && hi == prev->hi)
            prev->len = len;
        else
            s->range[s->size++] = (CRange){lo, hi, len};
    }
}
static void prime_byte(const Corpus *c, CState *s, uint8_t y) {
    CRange cur[C_ORDERS];
    unsigned n = s->size;
    for (unsigned i = 0; i < n; i++)
        cur[i] = s->range[i];
    for (unsigned k = 0; k < 8; k++) {
        int right = y & (128 >> k);
        for (unsigned i = 0; i < n; i++) {
            uint32_t a, b, d, e;
            step(c, k, cur[i].lo, cur[i].hi, &a, &b, &d, &e);
            cur[i].lo = right ? d : a;
            cur[i].hi = right ? e : b;
            if (cur[i].lo == cur[i].hi) {
                n = i;
                break;
            }
        }
    }
    extend(c, s, y, cur, n);
}
void corpus_prime(const Corpus *c, CState *s, const uint8_t *text, size_t n) {
    // A caller may supply arbitrarily long context. Only the final 128
    // bytes can affect an interval here.
    if (n >= SRC_MAX) {
        corpus_reset(c, s);
        text += n - SRC_MAX;
        n = SRC_MAX;
    }
    for (size_t i = 0; i < n; i++)
        prime_byte(c, s, text[i]);
}
static inline int8_t pack(double v) { return v > 1.98 ? 127 : v < -1.98 ? -127 : (int8_t)lrint(64 * v); }

// Compute BOTH continuations before choosing a branch. In particular, a
// disappointing observation cannot retroactively shorten the match.
// The lower-order estimate supplies escape mass to unseen bytes.
static void branches(const Corpus *c, const CState *root, const CRange *in, unsigned n, unsigned k,
                     CRange *left, CRange *right, unsigned *nl, unsigned *nr, CStat *out) {
    double u = .5 / (1u << k), v = u, conditional = .5;
    unsigned longest = root->range[root->size - 1].len;
    unsigned a = 0, b = 0, len = 0, previous = 0, last = 0;
    double lo = 0, mid = 0, hi = 0, prev = 0, final = 0, weight = 0;
    *nl = *nr = 0;
    for (unsigned i = 0; i < n; i++) {
        uint32_t l, h, r, t;
        step(c, k, in[i].lo, in[i].hi, &l, &h, &r, &t);
        if (l < h)
            left[(*nl)++] = (CRange){l, h, in[i].len};
        if (r < t)
            right[(*nr)++] = (CRange){r, t, in[i].len};
        a = h - l;
        b = t - r;
        previous = len;
        len = in[i].len;
        double total = root->range[i].hi - root->range[i].lo;
        double escape = sqrt(total);
        u = (a + escape * u) / (total + escape);
        v = (b + escape * v) / (total + escape);
        conditional = (b + 2. * conditional) / (a + b + 2.);
        prev = final;
        final = ((double)b - a) / (a + b + .5);
        if (previous < 2 || !i)
            lo = final;
        if (previous < 5 || !i)
            mid = final;
        if (previous < 10 || !i)
            hi = final;
        last = a + b;
        weight = last / total;
    }
    *out = (CStat){.longest = (uint8_t)longest};
    if (!n)
        return;
    int8_t *x = out->x;
    double l = log(v / u) * .25;
    double strong = final * (len == longest);
    x[0] = pack(l);
    x[1] = pack(.25 * log((conditional + 1e-8) / (1. - conditional + 1e-8)));
    x[2] = pack(.25 * log((b + .25) / (a + .25)));
    x[3] = pack(lo);
    x[4] = pack(mid);
    x[5] = pack(hi);
    x[6] = pack(prev);
    x[7] = pack(final);
    x[8] = pack(strong);
    x[9] = pack(strong * (len >= 8));
    x[10] = pack(strong * (len >= 12));
    x[11] = pack(strong * (len >= 20));
    x[12] = pack(strong * (len >= 32));
    x[13] = pack(strong * (len >= 64));
    x[14] = pack(strong * (len >= 128));
    x[15] = pack(strong * (len >= previous + 4));
    x[16] = pack(strong * (len >= previous + 12));
    x[17] = pack(final * (last > 1));
    x[18] = pack(final * (last >= 8));
    x[19] = pack(final * (last >= 64));
    x[20] = pack(final * weight);
    x[21] = pack(weight);
    x[22] = pack((double)(len == longest));
}
void corpus_observe(const Corpus *c, CState *s, uint8_t y, CStat path[8]) {
    CRange branch[2][2][C_ORDERS];
    const CRange *p = s->range;
    unsigned n = s->size;
    for (unsigned k = 0; k < 8; k++) {
        unsigned sizes[2];
        CRange(*q)[C_ORDERS] = branch[k % 2];
        branches(c, s, p, n, k, q[0], q[1], sizes, sizes + 1, path + k);
        unsigned pick = !!(y & (128 >> k));
        p = q[pick];
        n = sizes[pick];
    }
    extend(c, s, y, p, n);
}
static void fill_tree(const Corpus *c, const CState *s, const CRange *in, unsigned n, unsigned node,
                      unsigned k, CStat *out) {
    CRange a[C_ORDERS], b[C_ORDERS];
    unsigned na, nb;
    branches(c, s, in, n, k, a, b, &na, &nb, out + node);
    if (k < 7) {
        fill_tree(c, s, a, na, 2 * node, k + 1, out);
        fill_tree(c, s, b, nb, 2 * node + 1, k + 1, out);
    }
}
void corpus_tree(const Corpus *c, const CState *s, CStat tree[256]) {
    fill_tree(c, s, s->range, s->size, 1, 0, tree);
}
