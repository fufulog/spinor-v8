#include "daughter.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const unsigned char orders[D_ORDERS] = {1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64};

static inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    return x ^ (x >> 16);
}
static float random_weight(uint32_t *seed) {
    *seed += 0x9e3779b9u;
    return (float)(mix32(*seed) >> 8) / 8388608.0f - 1.0f;
}

void daughter_init(Daughter *d, unsigned architecture, int copy, uint32_t seed) {
    memset(d, 0, sizeof(*d));
    d->architecture = architecture;
    d->copy = !!copy;
    for (int i = 0; i < D_INPUTS; i++)
        for (int j = 0; j < D_WIDTH; j++)
            d->w.projection[i][j] = random_weight(&seed) * (i ? 0.14f : 0.9f);
    // A new model starts exactly at its parent or parent+copy prior.
    // The readout learns first, followed by the projection and embeddings.
}
void daughter_reset(DaughterMemory *m) { memset(m, 0, sizeof(*m)); }

typedef struct {
    const DEntry *hit[D_ORDERS];
    uint32_t tag[D_ORDERS], set[D_ORDERS];
    int n, longest;
    CopyPrediction cp;
    double weight;
    uint8_t last, prev;
} View;

static inline uint8_t recent(const DaughterMemory *m, unsigned back) {
    return m->text[(m->length - back) & 63];
}

// Read bounded suffix records. Tags reduce accidental set collisions.
// This stage does not mutate the cache, even on a hit.
static void view_init(const DaughterMemory *m, View *v, int use_copy) {
    *v = (View){0};
    v->last = recent(m, 1);
    v->prev = recent(m, 2);
    uint32_t h = 0x811c9dc5u;
    unsigned j = 0;
    for (int i = 0; i < D_ORDERS && m->length >= orders[i]; i++) {
        while (j < orders[i])
            h = (h ^ recent(m, ++j)) * 0x01000193u;
        uint32_t key = mix32(h + orders[i] * 0x9e3779b9u);
        unsigned s = key % D_SETS;
        v->tag[i] = key;
        v->set[i] = s;
        v->n++;
        for (int k = 0; k < D_WAYS; k++) {
            const DEntry *e = &m->entry[s][k];
            if (e->total && e->tag == key) {
                v->hit[i] = e;
                v->longest = orders[i];
                break;
            }
        }
    }
    if (use_copy) {
        v->cp = copy_predict(&m->cache);
        v->weight = copy_weight(&m->gate, v->cp.len);
    }
}

// Four most recent distinct continuations. Evicted frequency becomes escape
// mass. Frequent contexts gradually forget stale conventions.
static inline void record(DEntry *ways, uint32_t tag, uint8_t y) {
    int k = 0;
    while (k < D_WAYS && (!ways[k].total || ways[k].tag != tag))
        k++;
    DEntry e = k == D_WAYS ? (DEntry){.tag = tag} : ways[k];
    for (int i = k < D_WAYS ? k : D_WAYS - 1; i > 0; i--)
        ways[i] = ways[i - 1];
    if (e.total >= 254) {
        e.total /= 2;
        for (int j = 0; j < D_CHOICES; j++)
            e.seen[j] /= 2;
    }
    int p = 0;
    while (p < D_CHOICES && (!e.seen[p] || e.next[p] != y))
        p++;
    uint8_t count = p < D_CHOICES ? e.seen[p] : 0;
    for (int j = p < D_CHOICES ? p : D_CHOICES - 1; j > 0; j--) {
        e.next[j] = e.next[j - 1];
        e.seen[j] = e.seen[j - 1];
    }
    e.next[0] = y;
    e.seen[0] = count + 1;
    e.total++;
    ways[0] = e;
}

static void observe(DaughterMemory *m, const View *v, uint8_t y) {
    // Lookup again while writing. Multiple orders can share one set.
    for (int i = 0; i < v->n; i++)
        record(m->entry[v->set[i]], v->tag[i], y);
    for (int i = 256 + y; i; i >>= 1)
        m->counts[i]++;
    m->text[m->length++ & 63] = y;
    copy_observe(&m->cache, y);
}

void daughter_prime(DaughterMemory *m, const uint8_t *bytes, size_t n) {
    for (size_t i = 0; i < n; i++) {
        View v;
        view_init(m, &v, 0);
        observe(m, &v, bytes[i]);
    }
}
void daughter_advance(DaughterMemory *m, uint8_t y) {
    m->text[m->length++ & 63] = y;
    m->cache.text[m->cache.pos++ % COPY_RING] = y;
}

static inline float scaled(double l) { return (float)(l > 10.0 ? 2.5 : l < -10.0 ? -2.5 : 0.25 * l); }
static inline double logistic(double l) { return 1.0 / (1.0 + exp(-l)); }
static inline double log_loss(double l, int y) {
    double z = y ? -l : l;
    return z > 0 ? z + log1p(exp(-z)) : log1p(exp(z));
}

typedef struct {
    float x[D_INPUTS];
    unsigned id[D_ACTIVE];
    float dz[D_WIDTH], bloch[D_SPINS][3];
    float error;
} Tape;

typedef struct {
    double prior, local;
} Odds;

// One decision at a prefix of length k, encoded as a heap index (root=1).
// No feature sees the current or subsequent bits. Both next branches are
// evaluated from the same prefix before any update.
static Odds features(const DaughterMemory *m, const View *v, int node, int k, double base,
                     double parent_mass, Tape *t) {
    float *x = t->x;
    const int half = 128 >> k;
    const int start = (node << (8 - k)) - 256;
    double left = (m->counts[2 * node] + .5 * half) / (m->counts[1] + 128.0);
    double right = (m->counts[2 * node + 1] + .5 * half) / (m->counts[1] + 128.0);
    double uni = log(right / left);
    int support = 0, last_sign = 0, last_count = 0, best = 0;
    for (int i = 0; i < D_ORDERS; i++) {
        const DEntry *e = v->hit[i];
        x[12 + i] = 0;
        if (!e)
            continue;
        int a = 0, b = 0, tracked = 0, distinct = 0;
        for (int j = 0; j < D_CHOICES; j++) {
            unsigned u = (unsigned)(e->next[j] - start);
            int n = e->seen[j];
            tracked += n;
            distinct += n != 0;
            if (u < (unsigned)half)
                a += n;
            else if (u < (unsigned)(2 * half))
                b += n;
        }
        // A discounted mixture over complete bytes, restricted to the two
        // child intervals. Entries outside both intervals still affect escape.
        double escape = e->total - tracked + 0.5 * distinct;
        double den = 1.0 / (tracked + escape);
        left = (a + escape * left) * den;
        right = (b + escape * right) * den;
        if (a + b) {
            x[12 + i] = scaled(log((b + .25) / (a + .25)));
            last_sign = (b > a) - (b < a);
            last_count = a + b;
            support++;
            best = orders[i];
        }
    }
    double local = log(right / left);
    double prior = base;
    int copy_sign = 0;
    if (v->weight > 0 && (unsigned)(v->cp.byte - start) < (unsigned)(2 * half)) {
        copy_sign = (v->cp.byte & half) ? 1 : -1;
        double other = (1.0 - v->weight) * parent_mass * logistic(-copy_sign * base);
        double same = (1.0 - v->weight) * parent_mass * logistic(copy_sign * base);
        prior = copy_sign * log((same + v->weight) / other);
    }
    x[0] = 1;
    x[1] = scaled(base);
    x[2] = scaled(prior);
    x[3] = scaled(prior - base);
    x[4] = scaled(local);
    x[5] = scaled(uni);
    x[6] = (float)copy_sign;
    x[7] = (float)v->weight;
    x[8] = v->cp.len * (1.0f / 64);
    x[9] = v->longest * (1.0f / 64);
    x[10] = k * (1.0f / 7);
    x[11] = support * (1.0f / D_ORDERS);
    x[25] = (float)last_sign;
    x[26] = (float)(last_count > 1);
    x[27] = (float)(last_count > 4);
    x[28] = best * (1.0f / 64);
    x[29] = fabsf(x[1]);
    x[30] = fabsf(x[4]);
    x[31] = scaled(local - prior);
    // Sparse embeddings for the byte prefix, recent code, and agreement
    // between the prior and observed continuations. Five disjoint banks.
    t->id[0] = node;
    t->id[1] = 256 + v->last;
    t->id[2] = 512 + (mix32(v->last + 256u * v->prev + 65536u * k) & 2047);
    t->id[3] = 2560 + (mix32(node + 256u * best + 32768u * (last_count > 1)) & 2047);
    int lbin = (int)(x[4] * 2 + 5.5f), pbin = (int)(x[2] * 2 + 5.5f);
    t->id[4] =
        4608 + mix32(lbin + 11 * pbin + 121 * (copy_sign + 1) + 363 * k + 2904 * (last_count > 1)) %
                   (D_EMBED - 4608);
    return (Odds){prior, local};
}

// For z=(a+ib,c+id), read out the three real Pauli expectations on the
// normalized spinor. The complex branch is invariant to a shared phase.
// The real control sees the first three coordinates of a normalized R^4.
static inline float spin_read(const float z[4], const float w[3], float u[3], float dz[4], int real) {
    float a = z[0], b = z[1], c = z[2], d = z[3];
    float n = a * a + b * b + c * c + d * d + 1e-5f;
    float inv = 1.0f / n;
    if (real) {
        float r = sqrtf(inv);
        u[0] = a * r;
        u[1] = b * r;
        u[2] = c * r;
        float y = w[0] * u[0] + w[1] * u[1] + w[2] * u[2];
        dz[0] = w[0] * r - y * a * inv;
        dz[1] = w[1] * r - y * b * inv;
        dz[2] = w[2] * r - y * c * inv;
        dz[3] = -y * d * inv;
        return y;
    }
    u[0] = 2 * (a * c + b * d) * inv;
    u[1] = 2 * (a * d - b * c) * inv;
    u[2] = (a * a + b * b - c * c - d * d) * inv;
    float y = w[0] * u[0] + w[1] * u[1] + w[2] * u[2];
    float q = 2 * inv;
    dz[0] = q * (w[0] * c + w[1] * d + (w[2] - y) * a);
    dz[1] = q * (w[0] * d - w[1] * c + (w[2] - y) * b);
    dz[2] = q * (w[0] * a - w[1] * b - (w[2] + y) * c);
    dz[3] = q * (w[0] * b + w[1] * a - (w[2] + y) * d);
    return y;
}

static float correction(const Daughter *net, Tape *t) {
    const DaughterWeights *w = &net->w;
    float z[D_WIDTH] = {0}, r = 0;
    for (int i = 0; i < D_INPUTS; i++)
        r += t->x[i] * w->skip[i];
    if (net->architecture == D_LINEAR)
        return r;
    for (int i = 0; i < D_ACTIVE; i++)
        for (int j = 0; j < D_WIDTH; j++)
            z[j] += w->context[t->id[i]][j];
    for (int i = 0; i < D_INPUTS; i++)
        for (int j = 0; j < D_WIDTH; j++)
            z[j] += t->x[i] * w->projection[i][j];
    for (int i = 0; i < D_SPINS; i++)
        r += spin_read(z + 4 * i, w->readout[i], t->bloch[i], t->dz + 4 * i,
                       net->architecture == D_REAL);
    return r;
}

static void update(Daughter *net, const Tape *t, float rate) {
    DaughterWeights *w = &net->w;
    float scale = rate * t->error;
    for (int i = 0; i < D_INPUTS; i++)
        w->skip[i] += scale * t->x[i];
    if (net->architecture == D_LINEAR)
        return;
    float g[D_WIDTH], norm = 0;
    for (int i = 0; i < D_SPINS; i++)
        for (int j = 0; j < 3; j++)
            w->readout[i][j] += scale * t->bloch[i][j];
    for (int j = 0; j < D_WIDTH; j++)
        norm += t->dz[j] * t->dz[j];
    if (norm > 4.0f)
        scale *= 2.0f / sqrtf(norm);
    for (int j = 0; j < D_WIDTH; j++)
        g[j] = scale * t->dz[j];
    for (int i = 0; i < D_INPUTS; i++)
        for (int j = 0; j < D_WIDTH; j++)
            w->projection[i][j] += t->x[i] * g[j];
    for (int i = 0; i < D_ACTIVE; i++)
        for (int j = 0; j < D_WIDTH; j++)
            w->context[t->id[i]][j] += 4 * g[j];
}

DScore daughter_learn_bits(Daughter *net, DaughterMemory *m, const float path[8], uint8_t y,
                           float rate, float predicted_path[8]) {
    View v;
    view_init(m, &v, 1);
    DScore result = {.longest = v.longest, .match = v.cp.len};
    CopyPrediction cp = v.cp;
    double weight = v.weight;
    if (!net->copy) {
        v.weight = 0;
        v.cp = (CopyPrediction){0};
    }
    Tape t[8];
    int node = 1;
    double mass = 1;
    for (int k = 0; k < 8; k++) {
        double base = path[k];
        Odds f = features(m, &v, node, k, base, mass, &t[k]);
        double pred = f.prior + correction(net, &t[k]);
        if (predicted_path)
            predicted_path[k] = (float)pred;
        int bit = (y >> (7 - k)) & 1;
        t[k].error = (float)(bit - logistic(pred));
        result.parent += log_loss(base, bit);
        result.local += log_loss(f.local, bit);
        result.predicted += log_loss(pred, bit);
        mass *= logistic(bit ? base : -base);
        node = 2 * node + bit;
    }
    // One gradient step per observed byte. All paths above used the old
    // weights. Updates to one bit cannot affect later bits in this byte.
    if (rate > 0) {
        for (int k = 0; k < 8; k++)
            update(net, &t[k], rate);
        net->updates++;
    }
    result.copy = -log((1.0 - weight) * mass + weight * (cp.byte == y));
    if (cp.len)
        copy_update(&m->gate, cp.len, mass, cp.byte == y);
    observe(m, &v, y);
    return result;
}

DScore daughter_learn(Daughter *net, DaughterMemory *m, const float path[8], uint8_t y, float rate) {
    return daughter_learn_bits(net, m, path, y, rate, NULL);
}

static void masses(const float logits[256], double tree[512]) {
    double peak = logits[0];
    for (int i = 1; i < 256; i++)
        if (logits[i] > peak)
            peak = logits[i];
    for (int i = 0; i < 256; i++)
        tree[256 + i] = exp(fmax((double)logits[i] - peak, -600.0));
    for (int i = 255; i; i--)
        tree[i] = tree[2 * i] + tree[2 * i + 1];
}
void daughter_path(const float logits[256], uint8_t y, float path[8]) {
    double tree[512];
    masses(logits, tree);
    int node = 1;
    for (int k = 0; k < 8; k++) {
        path[k] = (float)log(tree[2 * node + 1] / tree[2 * node]);
        node = 2 * node + ((y >> (7 - k)) & 1);
    }
}

void daughter_predict(const Daughter *net, const DaughterMemory *m, const float logits[256],
                      double out[256], double copy_out[256]) {
    double base[512], pred[512];
    masses(logits, base);
    View v;
    view_init(m, &v, 1);
    if (copy_out)
        for (int i = 0; i < 256; i++)
            copy_out[i] = (1.0 - v.weight) * base[256 + i] / base[1] + v.weight * (i == v.cp.byte);
    if (!net->copy) {
        v.weight = 0;
        v.cp = (CopyPrediction){0};
    }
    pred[1] = 1;
    for (int k = 0; k < 8; k++) {
        for (int i = 1 << k; i < (2 << k); i++) {
            Tape t;
            float l = (float)log(base[2 * i + 1] / base[2 * i]);
            Odds f = features(m, &v, i, k, l, base[i] / base[1], &t);
            double z = f.prior + correction(net, &t);
            pred[2 * i + 1] = pred[i] * logistic(z);
            pred[2 * i] = pred[i] * logistic(-z);
        }
    }
    for (int i = 0; i < 256; i++) {
        out[i] = pred[256 + i];
    }
}

// Checkpoints contain only trainable weights and metadata. The file suffix
// history and the copy cache are session state and never enter a checkpoint.
typedef struct {
    uint32_t magic, version, bytes, checksum;
} FileHeader;
static uint32_t checksum(const Daughter *net) {
    const unsigned char *p = (const unsigned char *)net;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < sizeof(*net); i++)
        h = (h ^ p[i]) * 16777619u;
    return h;
}
static int valid_model(const Daughter *d) {
    if (d->copy > 1 || d->architecture > D_REAL)
        return 0;
    const unsigned char *p = (const unsigned char *)&d->w;
    for (size_t i = 0; i < sizeof(d->w); i += sizeof(float)) {
        float x;
        memcpy(&x, p + i, sizeof(x));
        if (!isfinite(x))
            return 0;
    }
    return 1;
}
int daughter_save(const char *path, const Daughter *d) {
    if (!valid_model(d)) {
        errno = EINVAL;
        return -1;
    }
    FILE *f = fopen(path, "wbx");
    if (!f)
        return -1;
    FileHeader h = {0x31544744u, 1, sizeof(*d), checksum(d)};
    int ok = fwrite(&h, sizeof(h), 1, f) == 1 && fwrite(d, sizeof(*d), 1, f) == 1;
    if (fclose(f) || !ok) {
        remove(path);
        errno = EIO;
        return -1;
    }
    return 0;
}
int daughter_load(const char *path, Daughter *d) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;
    FileHeader h;
    Daughter *temp = malloc(sizeof(*temp));
    if (!temp) {
        fclose(f);
        return -1;
    }
    int ok = fread(&h, sizeof(h), 1, f) == 1 && h.magic == 0x31544744u && h.version == 1 &&
             h.bytes == sizeof(*temp) && fread(temp, sizeof(*temp), 1, f) == 1 && fgetc(f) == EOF &&
             !ferror(f) && checksum(temp) == h.checksum && valid_model(temp);
    fclose(f);
    if (ok)
        memcpy(d, temp, sizeof(*d));
    free(temp);
    if (!ok)
        errno = EINVAL;
    return ok ? 0 : -1;
}
