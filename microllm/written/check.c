// Independent direct counts and end-to-end decoder checks, no GPU required.
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <unistd.h>
#include "corpus.c"
#include "machine.c"
#include "../daughter/daughter.h"

static uint32_t rnd = 1234567;
static uint32_t sample(void) {
    rnd ^= rnd << 13;
    rnd ^= rnd >> 17;
    rnd ^= rnd << 5;
    return rnd;
}
static void *buf(size_t n) {
    void *p = calloc(1, n);
    assert(p);
    return p;
}
static void feed(WModel *w, WMemory *m, const char *s) {
    written_prime(w, m, (const uint8_t *)s, strlen(s));
}
static int active(const WState *s, const char *text) {
    for (unsigned j = 0; j < W_NAMES && s->name[j].len; j++) {
        const WName *n = s->name + j;
        if (n->bound && n->len == strlen(text) && !memcmp(n->text, text, n->len) && is_visible(s, n))
            return 1;
    }
    return 0;
}
static void lexer_test(void) {
    WMemory *m = buf(sizeof *m), *clone = buf(sizeof *clone);
    WModel *w = buf(sizeof *w);
    written_init(w, W_LOCAL);
    written_reset(m);
    const char *start = "fn f(arg: u64) -> u64 {\n    let tmp = (arg + xs[";
    feed(w, m, start);
    assert(written_code(&m->s) && written_closer(&m->s) == ']' && m->s.depth == 3 && m->s.indent == 4);
    assert(active(&m->s, "arg") && active(&m->s, "tmp"));
    written_reset(clone);
    for (size_t j = 0; j < strlen(start); j++)
        written_prime(w, clone, (const uint8_t *)start + j, 1);
    assert(!memcmp(m, clone, sizeof *m));
    feed(w, m, "0]) // }}} [\n    if true {\n        let item = \"\\\" } ]");
    assert(!written_code(&m->s) && !written_closer(&m->s) && m->s.depth == 2);
    assert(active(&m->s, "item") && active(&m->s, "tmp"));
    feed(w, m, "\"\n    }\n    ");
    assert(!active(&m->s, "item") && active(&m->s, "tmp") && active(&m->s, "arg"));
    assert(m->s.leading && m->s.indent == 4 && written_closer(&m->s) == '}');
    feed(w, m, "tmp\n}\n");
    assert(!active(&m->s, "arg") && !active(&m->s, "tmp") && !m->s.depth && !m->s.mismatches);
    feed(w, m, "([)");
    assert(m->s.mismatches == 1 && written_closer(&m->s) == ']');
    feed(w, m, "])");
    assert(!m->s.depth);
    *clone = *m;
    const char *gen = "fn created(x: u64) { let y = x\n";
    for (const char *p = gen; *p; p++)
        written_advance(m, (uint8_t)*p);
    assert(m->s.depth == 1 && !memcmp(m->table, clone->table, sizeof m->table));
    assert(!memcmp(m->s.name, clone->s.name, sizeof m->s.name));
    written_reset(m);
    for (int j = 0; j < W_DEPTH + 7; j++)
        written_advance(m, '(');
    assert(m->s.overflow == 7 && !written_closer(&m->s));
    for (int j = 0; j < 7; j++)
        written_advance(m, ')');
    assert(!m->s.overflow && written_closer(&m->s) == ')');
    for (int j = 0; j < W_DEPTH; j++)
        written_advance(m, ')');
    assert(!m->s.depth && !m->s.mismatches);
    for (unsigned j = 0; j < 25000; j++) {
        unsigned char y = (unsigned char)(sample() % 255 + 1);
        written_prime(w, m, &y, 1);
    }
    written_reset(m);
    written_reset(clone);
    assert(!memcmp(m, clone, sizeof *m));
    free(w);
    free(m);
    free(clone);
}

// Enumerate all suffix lengths on a tiny independent corpus. A document's
// NUL token may be predicted but matching must never look through it.
static void direct(const Corpus *c, const CState *s, const uint8_t *text, size_t n, const uint8_t *query,
                   size_t q) {
    unsigned freq[C_ORDERS] = {0};
    unsigned top = 0;
    for (size_t p = 0; p < n; p++) {
        unsigned k = 0;
        while (k < p && k < q && k < SRC_MAX && text[p - k - 1] && text[p - k - 1] == query[q - k - 1])
            k++;
        freq[k]++;
        if (k > top)
            top = k;
    }
    for (int j = SRC_MAX; j > 0; j--)
        freq[j - 1] += freq[j];
    assert(s->size > 0 && s->size <= C_ORDERS && s->range[s->size - 1].len == top);
    unsigned j = 0;
    for (unsigned k = 0; k <= top; k++) {
        while (s->range[j].len < k)
            j++;
        assert(s->range[j].hi - s->range[j].lo == freq[k]);
        assert(s->range[j].hi <= c->h->n);
    }
    if (q % 19)
        return;
    unsigned count[256] = {0};
    for (size_t p = top; p < n; p++)
        if (!top || !memcmp(query + q - top, text + p - top, top))
            count[text[p]]++;
    CRange r = s->range[s->size - 1];
    for (unsigned byte = 0; byte < 256; byte++) {
        unsigned a = r.lo, b = r.hi;
        for (unsigned k = 0; k < 8; k++) {
            uint32_t l, h, u, v;
            step(c, k, a, b, &l, &h, &u, &v);
            if (byte & (128 >> k)) {
                a = u;
                b = v;
            } else {
                a = l;
                b = h;
            }
        }
        assert(b - a == count[byte]);
    }
}
static void same_intervals(const CState *a, const CState *b) {
    assert(a->size == b->size);
    for (unsigned i = 0; i < a->size; i++) {
        assert(a->range[i].lo == b->range[i].lo && a->range[i].hi == b->range[i].hi &&
               a->range[i].len == b->range[i].len);
    }
}
static void corpus_test(const Corpus *c, const uint8_t *text, size_t n) {
    CState s;
    corpus_reset(c, &s);
    for (size_t p = 0; p < n; p++) {
        direct(c, &s, text, n, text, p);
        CState old = s, prime = s;
        CStat z[8];
        corpus_observe(c, &s, text[p], z);
        corpus_prime(c, &prime, text + p, 1);
        same_intervals(&s, &prime);
        if (p % 37 == 0) {
            CState fresh;
            corpus_reset(c, &fresh);
            corpus_prime(c, &fresh, text, p + 1);
            same_intervals(&s, &fresh);
            CStat tree[256];
            corpus_tree(c, &old, tree);
            for (unsigned y = 0; y < 256; y++) {
                CState branch = old;
                CStat path[8];
                corpus_observe(c, &branch, (uint8_t)y, path);
                unsigned node = 1;
                for (int k = 0; k < 8; k++) {
                    assert(!memcmp(path + k, tree + node, sizeof(CStat)));
                    node = node * 2 + ((y >> (7 - k)) & 1);
                }
            }
        }
    }
    // Change all future bytes. Prefix predictions must be independent.
    uint8_t *copy = buf(n);
    memcpy(copy, text, n);
    for (size_t i = n / 2; i < n; i++)
        copy[i] = (uint8_t)sample();
    corpus_reset(c, &s);
    corpus_prime(c, &s, copy, n / 2);
    CState t;
    corpus_reset(c, &t);
    corpus_prime(c, &t, text, n / 2);
    same_intervals(&s, &t);
    free(copy);
}
static void decoder_test(const Corpus *c, const char *checkpoint) {
    WModel *w = buf(sizeof *w), *initial = buf(sizeof *initial);
    WMemory *m = buf(sizeof *m), *copy = buf(sizeof *copy);
    Daughter *d = buf(sizeof *d);
    DaughterMemory *dm = buf(sizeof *dm), *restore = buf(sizeof *restore);
    daughter_init(d, D_SPINOR, 1, 42);
    const uint8_t prefix[] = "fn value(arg: u64) -> u64 {\n    let result = arg + arg\n    res";
    written_init(w, W_ALL);
    written_reset(m);
    for (unsigned i = 0; i < W_ROWS; i++)
        for (unsigned j = 0; j < W_WIDTH; j++)
            w->w[i][j] = ((int)(sample() % 1001) - 500) * .0002f;
    for (unsigned t = 0; t < 5; t++) {
        daughter_prime(dm, prefix, sizeof prefix - 1);
        written_prime(w, m, prefix, sizeof prefix - 1);
    }
    CState s;
    corpus_reset(c, &s);
    corpus_prime(c, &s, prefix, sizeof prefix - 1);
    CStat tree[256];
    corpus_tree(c, &s, tree);
    float logits[256];
    double prior[256], mass[256], sum = 0;
    for (unsigned j = 0; j < 256; j++)
        logits[j] = ((int)(sample() % 1001) - 500) * .012f;
    daughter_predict(d, dm, logits, prior, NULL);
    *initial = *w;
    *copy = *m;
    *restore = *dm;
    written_predict(w, m, tree, logits, prior, mass);
    assert(!memcmp(m, copy, sizeof *m) && !memcmp(w, initial, sizeof *w));
    for (int y = 0; y < 256; y++) {
        assert(mass[y] > 0 && isfinite(mass[y]));
        sum += mass[y];
    }
    assert(fabs(1 - sum) < 1e-12);
    double worst = 0;
    for (unsigned y = 0; y < 256; y++) {
        CState st = s;
        CStat bits[8];
        float path[8], prior_path[8];
        corpus_observe(c, &st, y, bits);
        daughter_path(logits, y, path);
        *dm = *restore;
        DScore score = daughter_learn_bits(d, dm, path, y, 0, prior_path);
        *m = *copy;
        WScore r = written_learn(w, m, bits, path, prior_path, y, 0);
        worst = fmax(worst, fabs(log(mass[y]) + r.predicted));
        assert(fabs(r.base - score.predicted) < 5e-6);
        assert(!memcmp(w, initial, sizeof *w));
        if (y % 37 == 0) {
            *m = *copy;
            WScore a = written_learn(w, m, bits, path, prior_path, y, .002f);
            assert(a.predicted == r.predicted && memcmp(w, initial, sizeof *w));
            *w = *initial;
        }
    }
    assert(worst < 5e-6);
    printf("all 256 labels, sum %.15f, worst path error %.3g nats\n", sum, worst);
    assert(!written_save(checkpoint, w));
    assert(written_save(checkpoint, w));
    written_init(initial, 0);
    assert(!written_load(checkpoint, initial) && !memcmp(w, initial, sizeof *w));
    FILE *f = fopen(checkpoint, "r+b");
    assert(f && !fseek(f, 27, SEEK_SET));
    int ch = fgetc(f);
    assert(ch != EOF && !fseek(f, 27, SEEK_SET) && fputc(ch ^ 1, f) != EOF && !fclose(f));
    assert(written_load(checkpoint, initial) && !memcmp(w, initial, sizeof *w));
    assert(!unlink(checkpoint));
    free(initial);
    free(w);
    free(m);
    free(copy);
    free(d);
    free(dm);
    free(restore);
}
int main(void) {
    lexer_test();
    uint8_t text[2560];
    for (size_t j = 0; j < sizeof text; j++)
        text[j] = (j < 500) ? 'a' : (j < 1800 ? (uint8_t)(sample() % 3 + 'b') : (uint8_t)sample());
    memcpy(text + 1801, text + 1120, 277);
    text[510] = text[1161] = text[sizeof text - 1] = 0;
    char dir[] = "/tmp/blood-written.XXXXXX";
    assert(mkdtemp(dir));
    char name[160];
    snprintf(name, sizeof name, "%s/data", dir);
    assert(!corpus_build(name, text, sizeof text, 0));
    FILE *f = fopen(name, "rb");
    assert(f && !fseek(f, 0, SEEK_END));
    long n = ftell(f);
    assert(n > 0);
    rewind(f);
    void *data = buf(n);
    assert(fread(data, n, 1, f) == 1 && !fclose(f) && !unlink(name));
    Corpus c = {0};
    assert(corpus_view(&c, data, n - 1) != 0 && !corpus_view(&c, data, n));
    assert(c.h->n == sizeof text);
    corpus_test(&c, text, sizeof text);
    decoder_test(&c, name);
    assert(!rmdir(dir));
    free(data);
    printf("lexer, source ranks, reset, causal replay and checkpoint checks passed. Model %zu, memory "
           "%zu bytes\n",
           sizeof(WModel), sizeof(WMemory));
    return 0;
}
