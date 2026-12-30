// Streaming program over the already observed prefix. Host indexing provides
// exact stack and name addresses. Discrete state is restored after each byte.
// Only the small logistic readout is optimized by backpropagation.
#include "machine.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t hash(uint32_t v) {
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    return v ^ (v >> 16);
}
static inline uint32_t join(uint32_t h, uint32_t x) { return (h ^ x) * 16777619u; }
static int digit(uint8_t c) { return c >= '0' && c <= '9'; }
static int ident(uint8_t c) {
    return digit(c) || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}
static unsigned category(uint8_t c) {
    if (c >= 'a' && c <= 'z')
        return 1;
    if (c >= 'A' && c <= 'Z')
        return 2;
    if (digit(c))
        return 3;
    if (c >= 128)
        return 4;
    return c;
}
static uint8_t closing(uint8_t opener) {
    switch (opener) {
    case '(':
        return ')';
    case '[':
        return ']';
    case '{':
        return '}';
    default:
        return 0;
    }
}
int written_code(const WState *s) { return !s->comment && !s->quote; }
unsigned written_closer(const WState *s) {
    return written_code(s) && s->depth && !s->overflow ? closing(s->frame[s->depth - 1].open) : 0;
}
// ReLU(z)-ReLU(z-1) for z=2(a+b)-2.5. The integer form uses twice z.
// Every valid pair is on a plateau, with no drifting analog depth state.
static int pair_unit(int a, int b) {
    int z = 4 * (a + b) - 5;
    return ((z > 0 ? z : 0) - (z > 2 ? z - 2 : 0)) / 2;
}
static int matching(unsigned open, unsigned close) {
    return pair_unit(open == '(', close == ')') + pair_unit(open == '[', close == ']') +
           pair_unit(open == '{', close == '}');
}
void written_reset(WMemory *m) {
    memset(m, 0, sizeof(*m));
    m->s.leading = 1;
}
void written_init(WModel *w, unsigned flags) {
    memset(w, 0, sizeof(*w));
    w->flags = flags;
}

static void push_token(WState *s, uint32_t id, uint32_t shape) {
    for (int i = 3; i > 0; i--) {
        s->token[i] = s->token[i - 1];
        s->shape[i] = s->shape[i - 1];
    }
    s->token[0] = id;
    s->shape[0] = shape;
}
enum { NORMAL = 0, FN, DECL, QUAL, FLOW, PRIMITIVE };
static int kind(const WState *s) {
    if (s->len > 8)
        return NORMAL;
#define IS(str) (s->len == sizeof(str) - 1 && !memcmp(s->word, str, sizeof(str) - 1))
    if (IS("fn"))
        return FN;
    if (IS("let") || IS("for") || IS("const") || IS("type") || IS("struct") || IS("enum"))
        return DECL;
    if (IS("mut") || IS("move") || IS("view") || IS("pub") || IS("priv"))
        return QUAL;
    if (IS("if") || IS("else") || IS("try") || IS("while") || IS("match") || IS("is") || IS("in") ||
        IS("return") || IS("assert") || IS("test") || IS("catch") || IS("namespace") || IS("needs") ||
        IS("fails"))
        return FLOW;
    if (IS("true") || IS("false") || IS("u8") || IS("u32") || IS("u64") || IS("i32") || IS("i64") ||
        IS("f32") || IS("f64") || IS("str") || IS("bool"))
        return PRIMITIVE;
#undef IS
    return NORMAL;
}
static int is_visible(const WState *s, const WName *n) {
    if (!n->bound || !n->scope)
        return 1;
    if (n->scope == s->scope || n->scope == s->pending_args)
        return 1;
    for (unsigned d = s->depth; d; d--)
        if (s->frame[d - 1].open == '{' && s->frame[d - 1].scope == n->scope)
            return 1;
    return 0;
}
static void remember_name(WState *s, uint8_t term, int bound, int trusted) {
    if (s->len > W_WORD || digit(s->word[0]) || !trusted)
        return;
    unsigned n = 0;
    while (n < W_NAMES && s->name[n].len) {
        WName *p = s->name + n;
        if (s->prefix == p->key && s->len == p->len && !memcmp(p->text, s->word, p->len) &&
            is_visible(s, p) && (!bound || p->scope == s->scope))
            break;
        n++;
    }
    WName current = n < W_NAMES ? s->name[n] : (WName){0};
    if (!current.len) {
        current.key = s->prefix;
        current.len = s->len;
        memcpy(current.text, s->word, current.len);
    }
    if (bound) {
        current.scope = (s->pending_args && s->fn_depth == s->depth) ? s->pending_args : s->scope;
        current.bound = 1;
    }
    if (current.uses < 255)
        current.uses++;
    current.last = term;
    if (n >= W_NAMES)
        n = W_NAMES - 1;
    memmove(s->name + 1, s->name, n * sizeof(WName));
    s->name[0] = current;
}
static void end_word(WState *s, uint8_t term, int trusted) {
    int type = kind(s);
    int in_params = s->pending_args && s->fn_depth == s->depth && term == ':';
    if (type == NORMAL && written_code(s))
        remember_name(s, term, s->binding || in_params, trusted);
    if (type == FN)
        s->pending_fn = 1;
    if (type != QUAL)
        s->binding = type == DECL || type == FN;
    uint32_t id = hash(s->prefix) | 256u;
    uint32_t shape = type ? id : (digit(s->word[0]) ? 258u : (category(s->word[0]) == 2 ? 257u : 256u));
    push_token(s, id, shape);
    s->word_id[2] = s->word_id[1];
    s->word_id[1] = s->word_id[0];
    s->word_id[0] = id;
    s->prefix = s->len = s->word_shape = 0;
}
static void observe_state(WState *s, uint8_t c, int trusted) {
    s->position++;
    // Running byte addresses for both the raw control and written arms.
    unsigned end = s->position > 64 ? 63 : (unsigned)s->position - 1;
    for (unsigned i = end; i; i--)
        s->order[i] = join(s->order[i - 1], c);
    s->order[0] = c + 1u;
    s->raw = (s->raw << 8) | c;
    s->classes = (s->classes << 8) | category(c);
    if (s->comment) {
        if (c == '\n')
            s->comment = 0;
    } else if (s->quote) {
        if (s->escape)
            s->escape = 0;
        else if (c == '\\')
            s->escape = 1;
        else if (c == s->quote) {
            push_token(s, s->quote, s->quote);
            s->quote = 0;
        }
    } else if (c == '/' && s->slash) {
        s->comment = 1;
        s->slash = 0;
    } else {
        s->slash = c == '/';
        if (ident(c)) {
            if (s->len < W_WORD)
                s->word[s->len] = c;
            s->len++;
            s->prefix = join(s->prefix, c);
            s->word_shape = join(s->word_shape, category(c));
        } else {
            if (s->len)
                end_word(s, c, trusted);
            if (c == '"' || c == '\'')
                s->quote = c;
            if (closing(c)) {
                if (s->depth == W_DEPTH || s->overflow)
                    s->overflow++;
                else {
                    WFrame *f = &s->frame[s->depth++];
                    *f = (WFrame){s->indent, s->token[0], s->scope, c};
                    if (c == '(' && s->pending_fn) {
                        s->pending_fn = 0;
                        s->pending_args = ++s->serial;
                        s->fn_depth = s->depth;
                    }
                    if (c == '{') {
                        s->braces++;
                        s->scope = s->pending_args ? s->pending_args : ++s->serial;
                        s->pending_args = 0;
                    }
                }
            } else if (c == ')' || c == ']' || c == '}') {
                if (s->overflow)
                    s->overflow--;
                else if (s->depth && matching(s->frame[s->depth - 1].open, c)) {
                    WFrame *f = &s->frame[--s->depth];
                    if (c == '}') {
                        s->braces--;
                        s->scope = f->scope;
                    }
                } else
                    s->mismatches++;
            }
            if (c > ' ') {
                push_token(s, c, c);
                if (c != '(' && c != ',' && c != '_')
                    s->binding = 0;
            }
        }
        if (c > ' ')
            s->last_sig = c;
    }
    if (c == '\n') {
        if (!s->leading)
            s->last_indent = s->indent;
        s->leading = 1;
        s->indent = s->column = s->line_shape = 0;
    } else {
        if (s->leading && (c == ' ' || c == '\t'))
            s->indent += c == ' ' ? 1 : 4;
        else if (c != '\r')
            s->leading = 0;
        if (!s->leading)
            s->line_shape = join(s->line_shape, category(c));
        s->column++;
    }
}

static void addresses(const WState *s, unsigned flags, uint32_t tags[W_BANKS]) {
    static const uint8_t lengths[W_BANKS] = {1, 2, 4, 8, 3, 5, 6, 7, 9, 12, 16, 24, 10, 14, 32, 64};
    for (unsigned j = 0; j < W_BANKS; j++)
        tags[j] = s->order[lengths[j] - 1];
    uint32_t low = (uint32_t)s->raw;
    if (flags & W_LAYOUT) {
        uint32_t ix = s->leading ? s->indent + 1 : 0;
        uint32_t mode = s->comment ? 1 : (s->quote ? s->quote : written_closer(s));
        tags[4] = join(low & 0xffff, mode + 256 * ix);
        tags[5] = join(ix ? join(ix, s->last_indent) : s->line_shape, mode);
        tags[6] = join(low & 0xffffff, s->leading ? ix : mode);
        tags[7] =
            join(s->len ? s->prefix : low & 255, join(s->depth ? s->frame[s->depth - 1].head : 0, mode));
    }
    if (flags & W_SYMBOL) {
        uint32_t p = s->prefix;
        tags[8] = join(p, s->len ? 1u : low & 255);
        tags[9] = join(s->len ? p : low & 0xffff, s->word_id[0]);
        tags[10] = join(join(s->len ? p : low & 255, s->token[0]), s->token[1]);
        tags[11] = join(s->len ? p : low & 255, join(s->word_id[0], s->word_id[1]));
    }
    if (flags & W_SHAPE) {
        uint32_t a = (uint32_t)s->classes, b = (uint32_t)(s->classes >> 32);
        tags[12] = join(low & 255, a >> 8);
        tags[13] = join(a, b);
        tags[14] =
            join(s->len ? s->prefix : low & 255, join(s->shape[0], join(s->shape[1], s->shape[2])));
        tags[15] = join(s->word_shape, join(low & 255, join(s->shape[0], s->shape[1])));
    }
    for (unsigned j = 0; j < W_BANKS; j++)
        tags[j] = hash(tags[j]) | 0x80000000u;
}

static inline void record(WBucket *b, uint32_t tag, uint8_t c) {
    if (b->tag != tag) {
        *b = (WBucket){.tag = tag};
    }
    int i = 0;
    while (i < W_KEEP && b->count[i] && b->next[i] != c)
        i++;
    if (i == W_KEEP) {
        i--;
        b->count[i] = 0;
    }
    if (b->count[i] >= 120)
        for (int j = 0; j < W_KEEP; j++)
            b->count[j] = (b->count[j] + 1) / 2;
    uint8_t count = b->count[i] + 1;
    while (i) {
        b->count[i] = b->count[i - 1];
        b->next[i] = b->next[i - 1];
        i--;
    }
    b->count[0] = count;
    b->next[0] = c;
}

static void commit(WMemory *m, const uint32_t tags[W_BANKS], uint8_t y) {
    for (unsigned i = 0; i < W_BANKS; i++)
        record(&m->table[i][tags[i] % W_SLOTS], tags[i], y);
    observe_state(&m->s, y, 1);
}
void written_prime(const WModel *w, WMemory *m, const uint8_t *text, size_t n) {
    uint32_t keys[W_BANKS];
    for (size_t i = 0; i < n; i++) {
        addresses(&m->s, w->flags, keys);
        commit(m, keys, text[i]);
    }
}
void written_advance(WMemory *m, uint8_t byte) { observe_state(&m->s, byte, 0); }
typedef struct {
    const CStat *found;
    unsigned full;
    uint32_t tag[W_BANKS];
    const WBucket *slot[W_BANKS];
    uint8_t byte[W_NAMES], weight[W_NAMES], bound[W_NAMES];
    unsigned n, close, indent, active, context;
} Read;
static void lookup(const WModel *w, const WMemory *m, const CStat *source, Read *q) {
    q->found = (w->flags & (W_SOURCE | W_FIXED)) ? source : NULL;
    q->full = 0;
    const WState *s = &m->s;
    addresses(s, w->flags, q->tag);
    q->n = q->active = q->close = q->indent = q->context = 0;
    for (unsigned i = 0; i < W_BANKS; i++) {
        const WBucket *b = &m->table[i][q->tag[i] % W_SLOTS];
        q->slot[i] = b->tag == q->tag[i] ? b : NULL;
        q->active += q->slot[i] != NULL;
    }
    if (w->flags & W_STACK) {
        q->close = written_closer(s);
        q->indent = s->depth ? s->frame[s->depth - 1].indent + 4 : 0;
        q->context = s->quote          ? 1
                     : s->comment      ? 2
                     : s->leading      ? 3
                     : q->close == ')' ? 4
                     : q->close == ']' ? 5
                     : q->close == '}' ? 6
                                       : 0;
    }
    if ((w->flags & W_NAMES_LOOKUP) && written_code(s) && s->len <= W_WORD) {
        for (unsigned i = 0; i < W_NAMES; i++) {
            const WName *n = s->name + i;
            if (!n->len)
                break;
            if (s->len > n->len || (s->len && memcmp(n->text, s->word, s->len)) ||
                ((w->flags & W_SCOPE) && !is_visible(s, n)))
                continue;
            q->byte[q->n] = s->len == n->len ? n->last : n->text[s->len];
            q->weight[q->n] = 1 + (i < 4) * 3 + (i < 12) * 2 + (n->uses > 1) + (n->uses > 4) * 2;
            q->bound[q->n++] = (w->flags & W_SCOPE) ? n->bound : (i < 12);
        }
    }
}

enum { CHANNELS = 5 };
typedef struct {
    unsigned id[CHANNELS];
    float x[W_WIDTH];
    double error;
} Input;
static inline int side(unsigned b, unsigned start, unsigned half) {
    unsigned n = b - start;
    return (int)(n < 2 * half) * (n < half ? -1 : 1);
}
static inline float scale(double z) { return (float)(z < -8 ? -2 : z > 8 ? 2 : z * .25); }
static inline double sigmoid(double z) { return 1. / (1. + exp(-z)); }
static inline double loss(double z, int bit) {
    double a = bit ? -z : z;
    return fmax(0., a) + log1p(exp(-fabs(a)));
}

static double correction(const WModel *w, const WState *s, const Read *q, unsigned node, unsigned k,
                         double parent, double base, Input *p) {
    if (w->flags == W_FIXED) {
        const CStat *f = q->found + (q->full ? node : k);
        // Fixed log opinion pool. Three parts Daughter to one part
        // training-source backoff. No fit or online weight updates.
        return f->x[21] || f->x[0] ? .25 * (f->x[0] / 16. - base) : 0.;
    }
    unsigned half = 128u >> k, start = (node << (8 - k)) - 256;
    float *x = p->x;
    memset(x, 0, sizeof(p->x));
    unsigned votes = 0;
    for (int i = 0; i < W_BANKS; i++) {
        const WBucket *b = q->slot[i];
        if (!b)
            continue;
        int left = 0, right = 0;
        for (int j = 0; j < W_KEEP && b->count[j]; j++) {
            unsigned v = b->next[j] - start;
            if (v < half)
                left += b->count[j];
            else if (v < 2 * half)
                right += b->count[j];
        }
        int n = left + right;
        if (n) {
            float vote = (right - left) / (n + 1.f);
            x[i] = vote;
            x[i + 16] = n >= 4 ? vote : 0;
            x[i + 32] = .5f * side(b->next[0], start, half);
            votes++;
        }
    }
    x[48] = 1;
    x[49] = scale(base);
    x[50] = (float)votes / W_BANKS;
    x[51] = x[49] * x[50];
    x[52] = (float)q->active / W_BANKS;
    x[53] = k * .125f;
    x[54] = fabsf(x[49]);
    x[55] = x[49] * x[52];
    if (w->flags & W_STACK) {
        // Keep support for every byte. A closing delimiter is a hypothesis,
        // not a compulsory next symbol, especially in incomplete source.
        int close = q->close ? side(q->close, start, half) : 0;
        x[56] = close;
        x[57] = close * (s->last_sig != 0 && closing(s->last_sig) == q->close);
        x[58] = close * (s->leading != 0);
        if (written_code(s) && !s->overflow) {
            int wrong = side(')', start, half) + side(']', start, half) + side('}', start, half) - close;
            x[59] = (k >= 4) * (.5f * wrong);
            x[60] = (k >= 6) * (.5f * wrong);
            x[61] = s->leading * (q->indent > s->indent ? 1.f : -1.f) * side(' ', start, half);
            x[62] = s->leading * (q->indent == s->indent + 4) * close;
            x[63] = s->leading * (s->last_indent > s->indent ? 1.f : -1.f) * side(' ', start, half);
        }
        x[64] = s->comment * side('\n', start, half);
        x[65] = s->quote && !s->escape ? side(s->quote, start, half) : 0;
        x[66] = close * (s->last_sig == ',');
        x[67] = close * (k >= 5);
    } else {
        // Equal-width control with ordinary byte history in the same rows.
        for (unsigned j = 0; j < 8; j++)
            x[56 + j] = .5f * side((s->raw >> (8 * j)) & 255, start, half);
        for (unsigned j = 0; j < 4; j++)
            x[64 + j] = x[j] * x[49] * .5f;
    }
    if (w->flags & W_NAMES_LOOKUP) {
        int a = 0, b = 0, c = 0, d = 0, r = 0;
        for (unsigned i = 0; i < q->n; i++) {
            int h = side(q->byte[i], start, half);
            a += h * q->weight[i];
            b += abs(h) * q->weight[i];
            if (q->bound[i]) {
                c += h * q->weight[i];
                d += abs(h) * q->weight[i];
            }
            if (!r)
                r = h;
        }
        x[68] = a / (1.f + b);
        x[69] = c / (1.f + d);
        x[70] = s->len ? x[68] : 0;
        x[71] = s->len ? x[69] : 0;
        x[72] = s->len > 2 ? x[68] : 0;
        x[73] = r * .5f;
        x[74] = s->len && q->n == 1 ? x[68] : 0;
        x[75] = b > 0 ? 1.f : 0;
        x[76] = s->len ? x[75] : 0;
        x[77] = s->binding ? x[68] : 0;
        x[78] = s->token[0] == '.' ? x[68] : 0;
        x[79] = q->n == 0 && s->len ? scale(base) : 0;
    } else {
        for (unsigned j = 0; j < 12; j++)
            x[68 + j] = .5f * x[j + 4] * x[49];
    }
    if (q->found) {
        const CStat *f = q->found + (q->full ? node : k);
        for (unsigned j = 0; j < C_WIDTH - 1; j++)
            x[80 + j] = f->x[j] * (1.f / 64);
        float b = (f->longest >= 8) + (f->longest >= 12) + (f->longest >= 20) + (f->longest >= 32) +
                  (f->longest >= 64);
        x[103] = b * .2f;
        x[104] = x[49] * x[103];
        x[105] = x[49] * x[102];
        x[106] = x[49] * x[101];
        x[107] = .5f * x[88] * (x[88] * base < 0);
        x[108] = x[50] * x[88];
        x[109] = x[52] * x[88];
        x[110] = x[80] * (votes == 0);
        x[111] = x[80] * x[103];
    }
    if (w->flags & W_PARENT) {
        // A high Daughter prediction can come from the parent, from an
        // observation in this file, or from both. Keep those cases separate.
        float p = scale(parent), d = scale(base - parent);
        x[112] = p;
        x[113] = d;
        x[114] = fabsf(p);
        x[115] = fabsf(d);
        x[116] = p * x[50];
        x[117] = d * x[50];
        x[118] = p * x[52];
        x[119] = d * x[52];
        x[120] = p * x[103];
        x[121] = d * x[103];
        x[122] = p * x[102];
        x[123] = d * x[102];
        x[124] = p * x[101];
        x[125] = d * x[101];
        x[126] = p * (p * x[49] < 0);
        x[127] = .5f * scale(parent - 4 * x[80]);
    }
    unsigned mode =
        (w->flags & W_SYMBOL) ? (s->len ? 1u + (s->len > 1) + (s->len > 3) : 0) : ((s->raw >> 16) & 3);
    p->id[0] = 0;
    p->id[1] = 1 + node;
    p->id[2] = 257 + (uint8_t)s->raw;
    unsigned ctx = w->flags & W_STACK ? q->context : (s->raw >> 8) & 7;
    p->id[3] = 513 + ((ctx + (mode << 3)) * 8 + k);
    unsigned bin = (unsigned)(x[49] * 3.5f + 7.5f);
    p->id[4] = 1025 + bin + 16 * ((votes > 0) + (votes >= 4) + (votes >= 10) + 4 * k);
    float v = 0;
    const float *a = w->w[p->id[0]], *b = w->w[p->id[1]], *c = w->w[p->id[2]], *d = w->w[p->id[3]],
                *e = w->w[p->id[4]];
    for (int j = 0; j < W_WIDTH; j++)
        v += x[j] * (a[j] + b[j] + c[j] + d[j] + e[j]);
    return v;
}

WScore written_learn(WModel *w, WMemory *m, const CStat *source, const float parent[8],
                     const float path[8], uint8_t y, float rate) {
    WScore r = {.in_word = m->s.len != 0,
                .leading = m->s.leading,
                .code = written_code(&m->s),
                .depth = m->s.depth};
    Read q;
    lookup(w, m, source, &q);
    r.hit = q.n > 0;
    Input step[8];
    unsigned node = 1;
    for (unsigned k = 0; k < 8; k++) {
        double z = path[k] + correction(w, &m->s, &q, node, k, parent[k], path[k], &step[k]);
        int bit = (y >> (7 - k)) & 1;
        step[k].error = bit - sigmoid(z);
        r.base += loss(path[k], bit);
        r.predicted += loss(z, bit);
        node = 2 * node + bit;
    }
    // A label may update the next byte only. All branch features and
    // probabilities above are computed from one immutable prefix.
    if (rate > 0 && w->flags != W_FIXED)
        for (unsigned k = 0; k < 8; k++) {
            for (unsigned i = 0; i < CHANNELS; i++) {
                float *dst = w->w[step[k].id[i]];
                float lr = (float)(step[k].error * rate) * (i ? 1.f : .5f);
                for (unsigned j = 0; j < W_WIDTH; j++)
                    dst[j] += lr * step[k].x[j];
            }
        }
    commit(m, q.tag, y);
    return r;
}

void written_predict(const WModel *w, const WMemory *m, const CStat *source, const float logits[256],
                     const double prior[256], double out[256]) {
    double mass[512], pred[512];
    Read q;
    lookup(w, m, source, &q);
    q.full = 1;
    for (unsigned c = 0; c < 256; c++)
        mass[256 + c] = fmax(prior[c], 1e-280);
    for (int i = 255; i > 0; i--)
        mass[i] = mass[2 * i] + mass[2 * i + 1];
    double parent[512];
    float peak = logits[0];
    for (unsigned j = 1; j < 256; j++)
        peak = fmaxf(peak, logits[j]);
    for (unsigned c = 0; c < 256; c++)
        parent[256 + c] = exp(fmax((double)logits[c] - peak, -600.));
    for (int i = 255; i > 0; i--)
        parent[i] = parent[2 * i] + parent[2 * i + 1];
    pred[1] = 1.;
    Input t;
    for (unsigned k = 0; k < 8; k++)
        for (unsigned node = 1u << k; node < (2u << k); node++) {
            double z = (float)log(mass[2 * node + 1] / mass[2 * node]);
            z += correction(w, &m->s, &q, node, k, (float)log(parent[2 * node + 1] / parent[2 * node]),
                            z, &t);
            pred[2 * node] = pred[node] * sigmoid(-z);
            pred[2 * node + 1] = pred[node] * sigmoid(z);
        }
    memcpy(out, pred + 256, 256 * sizeof(double));
}

typedef struct {
    uint32_t magic, size, version, digest;
} Header;
static uint32_t digest(const WModel *w) {
    uint32_t h = 2166136261u;
    const unsigned char *p = (const unsigned char *)w;
    for (size_t j = 0; j < sizeof(*w); j++)
        h = join(h, p[j]);
    return h;
}
static int valid(const WModel *w) {
    if (w->flags > W_FIXED)
        return 0;
    for (unsigned i = 0; i < W_ROWS; i++)
        for (int j = 0; j < W_WIDTH; j++)
            if (!isfinite(w->w[i][j]) || fabsf(w->w[i][j]) > 100)
                return 0;
    return 1;
}
int written_save(const char *path, const WModel *w) {
    if (!valid(w)) {
        errno = EINVAL;
        return -1;
    }
    FILE *f = fopen(path, "wbx");
    if (!f)
        return -1;
    Header h = {0x31545742u, sizeof(*w), 5, digest(w)};
    int ok = fwrite(&h, sizeof h, 1, f) == 1 && fwrite(w, sizeof(*w), 1, f) == 1;
    if (!ok || fclose(f)) {
        if (!ok)
            fclose(f);
        remove(path);
        errno = EIO;
        return -1;
    }
    return 0;
}
int written_load(const char *path, WModel *w) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;
    Header h;
    WModel *tmp = malloc(sizeof(*tmp));
    if (!tmp) {
        fclose(f);
        return -1;
    }
    int ok = fread(&h, sizeof h, 1, f) == 1 && h.magic == 0x31545742u && h.version == 5 &&
             h.size == sizeof(*tmp) && fread(tmp, sizeof(*tmp), 1, f) == 1 && fgetc(f) == EOF &&
             !ferror(f) && digest(tmp) == h.digest && valid(tmp);
    fclose(f);
    if (ok)
        *w = *tmp;
    free(tmp);
    if (!ok)
        errno = EINVAL;
    return ok ? 0 : -1;
}
