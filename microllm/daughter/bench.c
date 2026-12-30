#include "replay.h"
static double number(const char *s, double lo, double hi) {
    char *end;
    double x = strtod(s, &end);
    if (*end || end == s || !isfinite(x) || x < lo || x > hi)
        die("invalid argument");
    return x;
}
int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr,
                "usage: %s train m3|v5 spinor|real|linear|nocopy model.bin rate [seed]\n"
                "       %s eval m3|v5 val|test model.bin|@cold rate [max_files]\n",
                argv[0], argv[0]);
        return 2;
    }
    int train = !strcmp(argv[1], "train");
    if (!train && strcmp(argv[1], "eval"))
        die("invalid command");
    if (strcmp(argv[2], "m3") && strcmp(argv[2], "v5"))
        die("invalid parent");
    const char *split = train ? "train" : argv[3];
    if (!train && strcmp(split, "test") && strcmp(split, "val"))
        die("invalid split");
    int limit = !train && argc == 7 ? (int)number(argv[6], 1, 1000000) : 0;
    unsigned seed = train && argc == 7 ? (unsigned)number(argv[6], 0, UINT32_MAX) : 42;
    if (argc > 7)
        die("too many arguments");
    float rate = (float)number(argv[5], 0, 0.1);
    Daughter *d = alloc(1, sizeof(*d));
    if (train) {
        int a = !strcmp(argv[3], "linear") ? D_LINEAR : !strcmp(argv[3], "real") ? D_REAL : D_SPINOR;
        if (a == D_SPINOR && strcmp(argv[3], "spinor") && strcmp(argv[3], "nocopy"))
            die("invalid model");
        if (!rate)
            die("zero training rate");
        if (!access(argv[4], F_OK))
            die("checkpoint exists, choose a new path");
        daughter_init(d, a, strcmp(argv[3], "nocopy") != 0, seed);
    } else if (!strcmp(argv[4], "@cold")) {
        daughter_init(d, D_SPINOR, 1, seed);
    } else if (daughter_load(argv[4], d)) {
        perror(argv[4]);
        return 1;
    }
    char file[160];
    snprintf(file, sizeof(file), "data/blood_%s.bin", split);
    Bytes data = read_bytes(file);
    snprintf(file, sizeof(file), "runs/daughter/paths/%s.%s.bin", argv[2], split);
    Bytes paths = read_bytes(file);
    Doc *doc = NULL;
    size_t docs = schedule_files(data, paths, train, &doc);
    const PathRow *rows = (const PathRow *)paths.data;
    if (limit && (size_t)limit < docs)
        docs = limit;
    double start = omp_get_wtime();
    if (train) {
        DaughterMemory *m = alloc(1, sizeof(*m));
        for (size_t f = 0; f < docs; f++) {
            file_run(data.data, &doc[f], rows, d, m, rate);
            if (!(f % 16)) {
                Result s = doc[f].result;
                fprintf(stderr, "doc %zu/%zu, %llu updates, copy %.4f, pred %.4f, %.2fs\n", f + 1, docs,
                        (unsigned long long)d->updates, s.copy * invln2 / s.n,
                        s.predicted * invln2 / s.n, omp_get_wtime() - start);
            }
        }
        free(m);
        if (daughter_save(argv[4], d)) {
            perror(argv[4]);
            return 1;
        }
    } else {
// Each file starts from a pristine copy of the training checkpoint.
// Neither validation nor test observations can reach another file.
#pragma omp parallel
        {
            DaughterMemory *m = alloc(1, sizeof(*m));
            Daughter *adapt = alloc(1, sizeof(*adapt));
#pragma omp for schedule(dynamic, 1)
            for (size_t f = 0; f < docs; f++) {
                memcpy(adapt, d, sizeof(*d));
                file_run(data.data, &doc[f], rows, adapt, m, rate);
            }
            free(adapt);
            free(m);
        }
    }
    puts("file_start,n,parent_bits,copy_bits,local_bits,mix_bits,daughter_bits,match_n,match_delta,"
         "miss_delta,first_n,first_delta,later_delta");
    size_t targets = 0;
    double totals[5] = {0};
    for (size_t f = 0; f < docs; f++) {
        Result s = doc[f].result;
        targets += s.n;
        double losses[] = {s.parent, s.copy, s.local, s.mixture, s.predicted};
        printf("%zu,%zu", doc[f].start, s.n);
        for (int j = 0; j < 5; j++) {
            totals[j] += losses[j] * invln2;
            printf(",%.9f", losses[j] * invln2);
        }
        printf(",%zu,%.9f,%.9f,%zu,%.9f,%.9f\n", s.hits, s.after_hit * invln2, s.after_miss * invln2,
               s.early_n, s.early * invln2, s.late * invln2);
    }
    fprintf(stderr,
            "%s %s rate %.6g, %zu files %zu bytes: base %.7f copy %.7f local %.7f mix %.7f neural "
            "%.7f, %.2fs\n",
            argv[2], split, rate, docs, targets, totals[0] / targets, totals[1] / targets,
            totals[2] / targets, totals[3] / targets, totals[4] / targets, omp_get_wtime() - start);
    free(d);
    free(doc);
    munmap((void *)paths.data, paths.size);
    munmap((void *)data.data, data.size);
    return 0;
}
