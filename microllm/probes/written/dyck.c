// Independent C inference for the specific published LoopedWSP Dyck network.
// No training and no Python. The Makefile verifies the pinned archive first.
// The bit width, dimensions, masks and token IDs follow dyck_languages.json.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zip.h>

enum { D = 24, N = 2048, V = 99, MAX_FF = 68, MAX_HEAD = 4, MAX_R = 16 };
typedef struct {
    unsigned in, out;
    double w;
} Weight;
typedef struct {
    unsigned n;
    Weight *a;
} Matrix;
typedef struct {
    unsigned dk, dv, ff;
    Matrix q, k, v, o, up, b1, down, b2;
} Layer;
static struct {
    double symbol[V][D], position[N][D];
    Layer layers[2];
    Matrix readout, bias, emb, pos;
} net;
static void check(int ok, const char *reason) {
    if (!ok) {
        fprintf(stderr, "dyck: %s\n", reason);
        exit(1);
    }
}

// Only the little-endian, one-dimensional NPY v1 arrays in this release.
static size_t array(zip_t *zip, const char *key, const char *suffix, void *buf, size_t capacity,
                    size_t size, const char *dtype) {
    char name[64], header[129] = {0};
    snprintf(name, sizeof name, "%s.%s.npy", key, suffix);
    zip_file_t *f = zip_fopen(zip, name, 0);
    check(f && zip_fread(f, header, 128) == 128 && !memcmp(header, "\x93NUMPY\x01\x00\x76\x00", 10),
          name);
    char *p = strstr(header + 10, "'shape': (");
    size_t n = 0;
    check(p && strstr(header + 10, dtype) && sscanf(p, "'shape': (%zu,", &n) == 1 && n <= capacity,
          name);
    check(zip_fread(f, buf, n * size) == (zip_int64_t)(n * size) && zip_fread(f, header, 1) == 0 &&
              !zip_fclose(f),
          name);
    return n;
}
static Matrix load(zip_t *zip, const char *key, unsigned rows, unsigned cols) {
    uint64_t shape[2];
    uint32_t idx[N * D];
    double value[N * D];
    size_t rank = array(zip, key, "shape", shape, 2, 8, "<i8");
    check(rows ? (rank == 2 && shape[0] == rows && shape[1] == cols) : (rank == 1 && shape[0] == cols),
          key);
    unsigned size = (rows ? rows : 1) * cols;
    size_t n = array(zip, key, "idx", idx, size, 4, "<u4");
    check(n == array(zip, key, "val", value, size, 8, "<f8"), key);
    Matrix m = {n, calloc(n + 1, sizeof(Weight))};
    check(m.a != NULL, "allocation");
    for (size_t i = 0; i < n; i++) {
        check(idx[i] < size && isfinite(value[i]), key);
        m.a[i] = (Weight){idx[i] / cols, idx[i] % cols, value[i]};
    }
    return m;
}
static void init(const char *path) {
    zip_t *z = zip_open(path, ZIP_RDONLY, NULL);
    check(z != NULL, path);
    net.emb = load(z, "emb.char", V, D);
    net.pos = load(z, "emb.pos", N, D);
    for (unsigned k = 0; k < net.emb.n; k++) {
        Weight e = net.emb.a[k];
        net.symbol[e.in][e.out] = e.w;
    }
    for (unsigned k = 0; k < net.pos.n; k++) {
        Weight e = net.pos.a[k];
        net.position[e.in][e.out] = e.w;
    }
    for (int j = 0; j < 2; j++) {
        Layer *l = &net.layers[j];
        l->dk = j ? 4 : 2;
        l->dv = j ? 4 : 1;
        l->ff = j ? 16 : 68;
        char key[32];
#define READ(field, label, r, c)                                                                       \
    snprintf(key, sizeof key, "L%d." label, j);                                                        \
    l->field = load(z, key, r, c)
        READ(q, "Wq", D, l->dk);
        READ(k, "Wk", D, l->dk);
        READ(v, "Wv", D, l->dv);
        READ(o, "Wo", l->dv, D);
        READ(up, "W1", D, l->ff);
        READ(b1, "b1", 0, l->ff);
        READ(down, "W2", l->ff, D);
        READ(b2, "b2", 0, D);
#undef READ
    }
    net.readout = load(z, "out.W", D, V);
    net.bias = load(z, "out.b", 0, V);
    check(!zip_close(z), "closing archive");
}
static inline void add(const Matrix *m, const double *x, double *y) {
    for (unsigned i = 0; i < m->n; i++) {
        Weight e = m->a[i];
        y[e.out] += e.w * x[e.in];
    }
}
typedef struct {
    double h[N][D], key[N][MAX_HEAD], value[N][MAX_HEAD], score[N];
} Work;
// One bidirectional attention head, then a residual ReLU MLP. All keys
// and values are captured before any row's hidden state changes.
static void step(Work *w, int n, const Layer *l) {
    const double one = 1;
    memset(w->key, 0, n * sizeof(w->key[0]));
    memset(w->value, 0, n * sizeof(w->value[0]));
    for (int i = 0; i < n; i++) {
        add(&l->k, w->h[i], w->key[i]);
        add(&l->v, w->h[i], w->value[i]);
    }
    for (int i = 0; i < n; i++) {
        double *h = w->h[i], q[MAX_HEAD] = {0}, msg[MAX_HEAD] = {0}, hidden[MAX_FF] = {0};
        add(&l->q, h, q);
        double peak = -INFINITY, scale = sqrt(l->dk), total = 0;
        for (int j = 0; j < n; j++) {
            double dot = 0;
            for (unsigned d = 0; d < l->dk; d++)
                dot += q[d] * w->key[j][d];
            w->score[j] = dot / scale;
            if (w->score[j] > peak)
                peak = w->score[j];
        }
        for (int j = 0; j < n; j++) {
            double a = exp(w->score[j] - peak);
            total += a;
            for (unsigned d = 0; d < l->dv; d++)
                msg[d] += a * w->value[j][d];
        }
        for (unsigned d = 0; d < l->dv; d++)
            msg[d] /= total;
        add(&l->o, msg, h);
        add(&l->up, h, hidden);
        add(&l->b1, &one, hidden);
        for (unsigned d = 0; d < l->ff; d++)
            if (hidden[d] < 0)
                hidden[d] = 0;
        add(&l->down, hidden, h);
        add(&l->b2, &one, h);
    }
}
static int emit_token(Work *w, int n, int tok) {
    check(n < N && tok < V && tok >= 0, "token out of range");
    for (int d = 0; d < D; d++)
        w->h[n][d] = net.symbol[tok][d] + net.position[n][d];
    return n + 1;
}
static void predict(Work *w, const char *seq, int format, char decoded[MAX_R]) {
    const char *prompt = "Complete the rest of the sequence, making sure that the parentheses are "
                         "closed properly. Input: ";
    int n = emit_token(w, 0, 0);
    if (format)
        for (const char *p = prompt; *p; p++)
            n = emit_token(w, n, *p - 28);
    for (int i = 0; seq[i]; i++) {
        check(strchr("()[]{}<>", seq[i]) != NULL, "bad delimiter");
        if (i && format)
            n = emit_token(w, n, 4);
        n = emit_token(w, n, seq[i] - 28);
    }
    n = emit_token(w, n, 1);
    for (int r = 0; r < MAX_R; r++) {
        step(w, n, &net.layers[0]);
        step(w, n, &net.layers[1]);
        double z[V] = {0}, one = 1;
        add(&net.readout, w->h[n - 1], z);
        add(&net.bias, &one, z);
        int best = 0;
        for (int t = 0; t < V; t++) {
            check(isfinite(z[t]), "nonfinite readout");
            if (z[t] > z[best])
                best = t;
        }
        decoded[r] = best == 2 ? '.' : best < 4 ? '?' : best + 28;
    }
}
// Keep just one outer delimiter unmatched. Three examples at each depth
// share the entire interior, so the answer has to depend on the first token.
static int stress(void) {
    const int depths[] = {1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 480};
    puts("peak_depth,positions,stable_from,correct_at_12,correct_at_16,total");
#pragma omp parallel for ordered schedule(dynamic, 1)
    for (unsigned i = 0; i < sizeof depths / sizeof depths[0]; i++) {
        int depth = depths[i], scores[MAX_R] = {0};
        char seq[1024], decoded[MAX_R];
        Work *w = malloc(sizeof(*w));
        check(w != NULL, "allocation");
        for (int outer = 0; outer < 3; outer++) {
            seq[0] = "([{"[outer];
            for (int d = 1; d < depth; d++) {
                seq[d] = "([{"[d % 3];
                seq[2 * depth - 1 - d] = ")]}"[d % 3];
            }
            seq[2 * depth - 1] = 0;
            predict(w, seq, 1, decoded);
            for (int j = 0; j < MAX_R; j++)
                scores[j] += decoded[j] == ")]}"[outer];
        }
        free(w);
        int start = MAX_R;
        while (start && scores[start - 1] == 3)
            start--;
#pragma omp ordered
        printf("%d,%d,%d,%d,%d,3\n", depth, 2 * depth - 1, start == MAX_R ? 0 : start + 1, scores[11],
               scores[15]);
    }
    return 0;
}
int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: dyck dyck.npz prefixes.tsv\n");
        return 2;
    }
    init(argv[1]);
    Work *w = malloc(sizeof(*w));
    check(w != NULL, "allocation");
    char decoded[MAX_R];
    predict(w, "[{[()]}", 1, decoded);
    check(decoded[11] == ']', "published example");
    free(w);
    if (!strcmp(argv[2], "--stress"))
        return stress();
    FILE *f = fopen(argv[2], "r");
    check(f != NULL, argv[2]);
    typedef struct {
        char seq[192], expected;
        unsigned depth;
    } Case;
    Case *rows = NULL;
    int cases = 0, cap = 0;
    char line[240];
    while (fgets(line, sizeof line, f)) {
        if (cases == cap) {
            cap = cap ? 2 * cap : 256;
            rows = realloc(rows, cap * sizeof(*rows));
            check(rows != NULL, "allocation");
        }
        Case *c = rows + cases++;
        check(sscanf(line, "%191s %c %u", c->seq, &c->expected, &c->depth) == 3, "bad prefix");
    }
    check(cases && !ferror(f) && !fclose(f), "no cases");
    puts("format,loops,correct,total,eos_correct,eos_total");
    for (int format = 0; format <= 1; format++) {
        int correct[MAX_R] = {0}, ends[MAX_R] = {0}, eos = 0;
#pragma omp parallel reduction(+ : correct[ : MAX_R], ends[ : MAX_R], eos)
        {
            Work *local = malloc(sizeof(*local));
            check(local != NULL, "allocation");
#pragma omp for schedule(dynamic, 4)
            for (int i = 0; i < cases; i++) {
                const Case *c = rows + i;
                char d[MAX_R];
                predict(local, c->seq, format, d);
                eos += c->expected == '.';
                for (int t = 0; t < MAX_R; t++) {
                    correct[t] += d[t] == c->expected;
                    ends[t] += c->expected == '.' && d[t] == '.';
                }
            }
            free(local);
        }
        for (int r = 0; r < MAX_R; r++)
            printf("%s,%d,%d,%d,%d,%d\n", format ? "bbh" : "bare", r + 1, correct[r], cases, ends[r],
                   eos);
    }
    free(rows);
    return 0;
}
