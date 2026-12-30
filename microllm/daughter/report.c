// Paired, byte-weighted comparisons. A whole file is one draw, not a byte,
// a window or an initialization. Only run after checking the input digests.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { BASE, COPY, MIX, REAL, SPIN, FROZEN, COLD, LINEAR, NOCOPY, SPIN42, K };
static const char *names[K] = {"base",   "copy", "mix",    "real",   "spinor",
                               "frozen", "cold", "linear", "nocopy", "spinor42"};
typedef struct {
    unsigned start, n;
    double bits[K];
} Row;
enum { REPS = 20000 };
static uint64_t state;
static unsigned next_index(unsigned n) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return (uint64_t)(state >> 32) * n >> 32;
}
static int order(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static void require(int ok, const char *why) {
    if (!ok) {
        fprintf(stderr, "report: %s\n", why);
        exit(1);
    }
}
static FILE *read_csv(const char *file, const char *header) {
    char line[512];
    FILE *f = fopen(file, "r");
    if (!f) {
        perror(file);
        exit(1);
    }
    require(fgets(line, sizeof line, f) && !strcmp(line, header), file);
    return f;
}
static Row *load(const char *split, const char *model, unsigned *count) {
    Row *rows = NULL;
    unsigned files = 0, cap = 0;
    for (int m = REAL; m < SPIN42; m++) {
        int seeds = (m == SPIN || m == REAL) ? 3 : 1;
        for (int s = 0; s < seeds; s++) {
            char file[128], line[512];
            snprintf(file, sizeof file, "runs/daughter/%s/%s.%s.%d.csv", split, model, names[m],
                     42 + s);
            FILE *f =
                read_csv(file, "file_start,n,parent_bits,copy_bits,local_bits,mix_bits,daughter_bits,"
                               "match_n,match_delta,miss_delta,first_n,first_delta,later_delta\n");
            unsigned i = 0;
            while (fgets(line, sizeof line, f)) {
                unsigned start, n, hits, early;
                double b, c, l, x, y, hit, miss, first, last;
                int end = 0;
                require(sscanf(line, "%u,%u,%lf,%lf,%lf,%lf,%lf,%u,%lf,%lf,%u,%lf,%lf%n", &start, &n,
                               &b, &c, &l, &x, &y, &hits, &hit, &miss, &early, &first, &last,
                               &end) == 13 &&
                            !strcmp(line + end, "\n") && n > 0 && hits <= n && early <= n &&
                            isfinite(b + c + l + x + y) && fabs(y - c - hit - miss) < 1e-5 &&
                            fabs(y - c - first - last) < 1e-5,
                        file);
                if (m == REAL && !s) {
                    if (i >= cap) {
                        cap = cap ? 2 * cap : 256;
                        rows = realloc(rows, cap * sizeof(*rows));
                        require(rows != NULL, "allocation");
                    }
                    require(i == 0 || rows[i - 1].start < start, file);
                    rows[i] = (Row){start, n, {b, c, x}};
                    files++;
                }
                require(i < files && rows[i].start == start && rows[i].n == n &&
                            rows[i].bits[BASE] == b && rows[i].bits[COPY] == c &&
                            rows[i].bits[MIX] == x,
                        file);
                rows[i].bits[m] += y / seeds;
                if (m == SPIN && !s)
                    rows[i].bits[SPIN42] = y;
                i++;
            }
            require(!ferror(f) && i == files && files, file);
            fclose(f);
        }
    }
    *count = files;
    return rows;
}
static void report(const char *split, const char *parent, const Row *rows, unsigned files,
                   int continuation) {
    // Positive gain always means the candidate improved. Match the one-seed
    // ablations with seed 42, not the average of three independent fits.
    int arms = continuation ? 2 : SPIN42;
    static double gain[K][REPS];
    double total[K] = {0};
    unsigned wins[K] = {0}, losses[K] = {0};
    unsigned long n = 0;
    state = UINT64_C(0x854277964895ab3d);
    for (int b = -1; b < REPS; b++) {
        double sums[K] = {0};
        unsigned long bytes = 0;
        for (unsigned i = 0; i < files; i++) {
            const Row *r = rows + (b < 0 ? i : next_index(files));
            bytes += r->n;
            for (int j = 0; j < K; j++)
                sums[j] += r->bits[j];
            if (b < 0) {
                for (int j = 0; j < arms; j++) {
                    double delta = r->bits[j] - r->bits[j >= FROZEN ? SPIN42 : SPIN];
                    if (continuation)
                        delta = -delta;
                    wins[j] += delta > 0;
                    losses[j] += delta < 0;
                }
            }
        }
        if (b < 0) {
            memcpy(total, sums, sizeof total);
            n = bytes;
            continue;
        }
        for (int j = 0; j < arms; j++) {
            double delta = sums[j] - sums[j >= FROZEN ? SPIN42 : SPIN];
            gain[j][b] = (continuation ? -delta : delta) / bytes;
        }
    }
    for (int j = 0; j < arms; j++) {
        if (j == SPIN)
            continue;
        int k = j >= FROZEN ? SPIN42 : SPIN;
        double delta = (total[j] - total[k]) * (continuation ? -1 : 1);
        qsort(gain[j], REPS, sizeof(double), order);
        printf("%s,%s,%s,%s,%s,%u,%lu,%.8f,%.8f,%.8f,%.8f,%.8f,%.5f,%u,%u,%u\n", split, parent,
               continuation ? "prefix_bytes" : "bpb", names[j], continuation ? "spinor42" : names[k],
               files, n, total[j] / n, total[k] / n, delta / n, gain[j][REPS / 40],
               gain[j][REPS - REPS / 40 - 1], 100.0 * delta / total[j], wins[j], losses[j],
               files - wins[j] - losses[j]);
    }
}
static void completion(Row *r, unsigned files) {
    FILE *f = read_csv(
        "runs/daughter/test/completions.csv",
        "file_start,target,arm,matched_prefix,output_length,repeated_16,reference_repeated_16\n");
    const char *modes[] = {"base", "copy", "daughter"};
    char line[256], arm[16];
    for (unsigned i = 0; i < files; i++) {
        unsigned target = 0, ref = 0;
        r[i].n = 1;
        for (int j = 0; j < 3; j++) {
            unsigned start, t, match, len, rep, reference;
            int end = 0;
            require(fgets(line, sizeof line, f) &&
                        sscanf(line, "%u,%u,%15[^,],%u,%u,%u,%u%n", &start, &t, arm, &match, &len, &rep,
                               &reference, &end) == 7 &&
                        !strcmp(line + end, "\n") && start == r[i].start && !strcmp(arm, modes[j]) &&
                        match <= len && len <= 64 && rep <= 1 && reference <= 1 &&
                        (!j || (target == t && ref == reference)),
                    "invalid completion pair");
            target = t;
            ref = reference;
            r[i].bits[j == 2 ? SPIN : j] = match;
        }
    }
    require(fgetc(f) == EOF && !ferror(f), "extra completion");
    fclose(f);
    report("test", "m3", r, files, 1);
}
int main(void) {
    puts("split,parent,metric,control,candidate,files,units,control_mean,candidate_mean,gain,ci_low,ci_"
         "high,gain_percent,wins,losses,ties");
    for (int i = 0; i < 4; i++) {
        const char *split = i >= 2 ? "test" : "val", *parent = i % 2 ? "v5" : "m3";
        unsigned files;
        Row *r = load(split, parent, &files);
        report(split, parent, r, files, 0);
        if (i == 2)
            completion(r, files);
        free(r);
    }
    return ferror(stdout) ? 1 : 0;
}
