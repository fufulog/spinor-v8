// Fast exact-path scoring. The only input from Daughter is eight conditional
// logits along the observed byte, each from the pre-update tree.
#include "../daughter/replay.h"
#include "machine.h"
typedef struct {
    double base, pred, first, rest, word, indent, other, bound, closer, short_base, short_pred,
        long_base, long_pred;
    size_t n, n_word, n_indent, n_other, n_bound, n_closer, short_n, long_n;
} WRow;
static unsigned number(const char *s, unsigned max) {
    char *e = NULL;
    unsigned long x = strtoul(s, &e, 10);
    if (!*s || *e || x > max)
        die("invalid integer");
    return (unsigned)x;
}
static float learning_rate(const char *s) {
    char *e = NULL;
    float x = strtof(s, &e);
    if (!*s || *e || !isfinite(x) || x < 0 || x > .1f)
        die("invalid rate");
    return x;
}
static WRow score_file(WModel *w, WMemory *m, const unsigned char *data, const PathRow *rows,
                       const PathRow *parent, const Doc *d, float lr, const CStat *src) {
    written_reset(m);
    WRow r = {0};
    size_t p = d->start;
    for (size_t j = 0; j < d->count; j++) {
        const PathRow *row = rows + d->first + j;
        size_t target = row->window_start + SEQ - SCORED + 1;
        if (target < p)
            die("non-monotone read");
        written_prime(w, m, data + p, target - p);
        p = target;
        for (unsigned i = 0; i < SCORED; i++) {
            uint8_t y = data[p++];
            unsigned expected = written_closer(&m->s);
            const CStat *found = src ? src + 8 * ((d->first + j) * SCORED + i) : NULL;
            WScore a = written_learn(w, m, found, parent[d->first + j].logit[i], row->logit[i], y, lr);
            if (found && found->longest >= 64) {
                r.long_base += a.base;
                r.long_pred += a.predicted;
                r.long_n++;
            }
            if (found && found->longest < 16) {
                r.short_base += a.base;
                r.short_pred += a.predicted;
                r.short_n++;
            }
            r.base += a.base;
            r.pred += a.predicted;
            r.n++;
            double diff = a.predicted - a.base;
            if (j == 0)
                r.first += diff;
            else
                r.rest += diff;
            if (a.in_word) {
                r.word += diff;
                r.n_word++;
            } else if (a.leading) {
                r.indent += diff;
                r.n_indent++;
            } else {
                r.other += diff;
                r.n_other++;
            }
            if (a.hit) {
                r.bound += diff;
                r.n_bound++;
            }
            if (expected && y == expected) {
                r.closer += diff;
                r.n_closer++;
            }
        }
    }
    if (!isfinite(r.pred + r.base) || r.n != d->count * SCORED)
        die("invalid file loss");
    return r;
}
int main(int argc, char **argv) {
    if ((argc != 8 && argc != 9) || (strcmp(argv[1], "m3") && strcmp(argv[1], "v5")) ||
        (strcmp(argv[2], "train") && strcmp(argv[2], "val") && strcmp(argv[2], "test")) ||
        (strcmp(argv[3], "42") && strcmp(argv[3], "43") && strcmp(argv[3], "44")))
        die("usage: score PARENT SPLIT SEED FLAGS RATE MODEL NEW_CSV [SOURCE_HINTS]");
    int fit = !strcmp(argv[2], "train");
    unsigned flags = number(argv[4], W_FIXED);
    float rate = learning_rate(argv[5]);
    char name[192];
    snprintf(name, sizeof name, "data/blood_%s.bin", argv[2]);
    Bytes data = read_bytes(name);
    snprintf(name, sizeof name, "runs/written/trace/%s.%s.%s.bin", argv[1], argv[2], argv[3]);
    Bytes paths = read_bytes(name);
    Doc *docs;
    size_t count = schedule_files(data, paths, fit, &docs);
    WRow *rows = alloc(count, sizeof(*rows));
    const PathRow *in = (const PathRow *)paths.data;
    snprintf(name, sizeof name, "runs/daughter/paths/%s.%s.bin", argv[1], argv[2]);
    Bytes base = read_bytes(name);
    const PathRow *parent = (const PathRow *)base.data;
    if (base.size != paths.size)
        die("base size mismatch");
    for (size_t j = 0; j < paths.size / sizeof(*in); j++)
        if (in[j].file_start != parent[j].file_start || in[j].window_start != parent[j].window_start)
            die("base path alignment");
    Bytes hints = {0};
    if (argc == 9) {
        hints = read_bytes(argv[8]);
        if (hints.size != paths.size / sizeof(*in) * SCORED * 8 * sizeof(CStat))
            die("hint schedule mismatch");
    } else if (flags & (W_SOURCE | W_FIXED))
        die("missing source hints");
    const CStat *src = (const CStat *)hints.data;
    WModel *init = alloc(1, sizeof(*init));
    double t = omp_get_wtime();
    if (fit) {
        if (flags == W_FIXED)
            die("fixed predictor has no fit");
        written_init(init, flags);
        WMemory *m = alloc(1, sizeof(*m));
        const unsigned epochs = 3;
        size_t warm = count * (epochs - 1);
        double *sum = alloc(W_ROWS * W_WIDTH, sizeof(*sum));
        for (unsigned pass = 0; pass < epochs; pass++) {
            for (size_t i = 0; i < count; i++) {
                rows[i] = score_file(init, m, data.data, in, parent, docs + i, rate, src);
                if (pass * count + i >= warm) {
                    for (unsigned a = 0; a < W_ROWS; a++)
                        for (unsigned j = 0; j < W_WIDTH; j++)
                            sum[a * W_WIDTH + j] += init->w[a][j];
                }
            }
        }
        for (unsigned a = 0; a < W_ROWS; a++)
            for (unsigned j = 0; j < W_WIDTH; j++)
                init->w[a][j] = (float)(sum[a * W_WIDTH + j] / (count * epochs - warm));
        free(sum);

        free(m);
        if (written_save(argv[6], init)) {
            perror(argv[6]);
            return 1;
        }
    } else {
        if (flags == W_FIXED)
            written_init(init, W_FIXED);
        else if (written_load(argv[6], init) || init->flags != flags)
            die("invalid readout");
#pragma omp parallel
        {
            WMemory *m = alloc(1, sizeof(*m));
            WModel *w = alloc(1, sizeof(*w));
#pragma omp for schedule(dynamic, 1)
            for (size_t i = 0; i < count; i++) {
                *w = *init;
                rows[i] = score_file(w, m, data.data, in, parent, docs + i, rate, src);
            }
            free(m);
            free(w);
        }
    }
    FILE *out = fopen(argv[7], "wx");
    if (!out) {
        perror(argv[7]);
        return 1;
    }
    fprintf(out, "file_start,n,daughter_bits,written_bits,first_delta,rest_delta,word_n,word_delta,"
                 "indent_n,indent_delta,other_n,other_delta,hit_n,hit_delta,close_n,close_delta,short_n,"
                 "short_base,short_pred,long_n,long_base,long_pred\n");
    size_t n = 0, wins = 0;
    double a = 0, b = 0;
    for (size_t i = 0; i < count; i++) {
        WRow r = rows[i];
        fprintf(out,
                "%zu,%zu,%.9f,%.9f,%.9f,%.9f,%zu,%.9f,%zu,%.9f,%zu,%.9f,%zu,%.9f,%zu,%.9f,%zu,%.9f,%.9f,"
                "%zu,%.9f,%.9f\n",
                docs[i].start, r.n, r.base * invln2, r.pred * invln2, r.first * invln2, r.rest * invln2,
                r.n_word, r.word * invln2, r.n_indent, r.indent * invln2, r.n_other, r.other * invln2,
                r.n_bound, r.bound * invln2, r.n_closer, r.closer * invln2, r.short_n,
                r.short_base * invln2, r.short_pred * invln2, r.long_n, r.long_base * invln2,
                r.long_pred * invln2);
        a += r.base;
        b += r.pred;
        n += r.n;
        wins += r.pred < r.base;
    }
    if (fclose(out) != 0)
        die("write failed");
    fprintf(stderr,
            "%s %s %s flags=%u lr=%.5g %zu bytes %.8f -> %.8f (%+.8f) wins=%zu/%zu %.2fs, %.0f kB/s\n",
            argv[1], argv[2], argv[3], flags, rate, n, a * invln2 / n, b * invln2 / n,
            (b - a) * invln2 / n, wins, count, omp_get_wtime() - t, n / (omp_get_wtime() - t) / 1000.);
    if (hints.data)
        munmap((void *)hints.data, hints.size);
    munmap((void *)base.data, base.size);
    free(init);
    free(docs);
    free(rows);
    munmap((void *)data.data, data.size);
    munmap((void *)paths.data, paths.size);
    return 0;
}
