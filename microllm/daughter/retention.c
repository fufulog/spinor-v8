// Measure what remains in the adapter after deleting all file-local state.
// All groups have disjoint files. Within a group, score each final window
// from the original weights, its own earlier weights and equal-budget donors.
#include "replay.h"
#include "history.h"

enum { EXPOSE = 4, GROUP = 3, SEEDS = 3 };
typedef struct {
    double original, same, other, same_table, other_table, both;
    size_t gap;
} Score;

static void trial(const uint8_t *data, const PathRow *rows, const Doc *doc, size_t n,
                  Daughter *original, Score *score) {
    size_t groups = n / GROUP;
#pragma omp parallel
    {
        DaughterMemory *memory = alloc(1, sizeof(*memory));
        DaughterMemory *history = alloc(GROUP * 2, sizeof(*history));
        Daughter *adapted = alloc(GROUP * 2, sizeof(*adapted));
#pragma omp for schedule(dynamic, 1)
        for (size_t g = 0; g < groups; g++) {
            size_t start = g * GROUP, count = g + 1 == groups ? n - start : GROUP;
            for (size_t j = 0; j < count; j++) {
                Doc prefix = doc[start + j];
                prefix.count = EXPOSE;
                adapted[j] = *original;
                file_run(data, &prefix, rows, adapted + j, history + j, .004f);
                if (adapted[j].updates != original->updates + EXPOSE * SCORED)
                    die("bad update budget");
            }
            for (size_t j = 0; j < count; j++) {
                const Doc *target = doc + start + j;
                size_t last = target->first + target->count - 1;
                size_t end = rows[target->first + EXPOSE - 1].window_start + SEQ + 1;
                size_t begin = rows[last].window_start;
                if (begin <= end)
                    die("overlapping exposure and query");
                Score *s = score + start + j;
                s->gap = begin - end;
                for (size_t k = 0; k <= count; k++) {
                    Daughter *d = k == count ? original : adapted + k;
                    Doc query = {.start = begin, .first = last, .count = 1};
                    // file_run zeroes all memory and primes just 1,025 bytes
                    // of query context. Zero rate forbids neural adaptation.
                    file_run(data, &query, rows, d, memory, 0);
                    double bpb = query.result.predicted * invln2 / (SCORED * SEEDS);
                    if (k == count)
                        s->original += bpb;
                    else if (k == j)
                        s->same += bpb;
                    else
                        s->other += bpb / (count - 1);
                    if (k == count)
                        continue;
                    // Transfer counts separately from SGD. Discard ALL raw
                    // text, suffix cursor, exact copy sources and gate.
                    daughter_recall(memory, history + k);
                    file_continue(data, &query, rows, original, memory, 0);
                    double table = query.result.predicted * invln2 / (SCORED * SEEDS);
                    if (k == j) {
                        s->same_table += table;
                        daughter_recall(memory, history + k);
                        file_continue(data, &query, rows, d, memory, 0);
                        s->both += query.result.predicted * invln2 / (SCORED * SEEDS);
                    } else
                        s->other_table += table / (count - 1);
                }
            }
        }
        free(adapted);
        free(history);
        free(memory);
    }
}

int main(int argc, char **argv) {
    if (argc != 3 || (strcmp(argv[1], "m3") && strcmp(argv[1], "v5")) ||
        (strcmp(argv[2], "spinor") && strcmp(argv[2], "real")))
        die("usage: retention m3|v5 spinor|real");
    char path[160];
    snprintf(path, sizeof path, "runs/daughter/paths/%s.test.bin", argv[1]);
    Bytes data = read_bytes("data/blood_test.bin"), paths = read_bytes(path);
    Doc *doc = NULL;
    size_t docs = schedule_files(data, paths, 0, &doc), n = 0;
    for (size_t i = 0; i < docs; i++)
        if (doc[i].count >= EXPOSE + 2)
            doc[n++] = doc[i];
    if (n < GROUP)
        die("too few long documents");
    // Fixed permutation independent of targets, parents and architecture.
    uint32_t rng = 9317;
    for (size_t i = n; i > 1; i--) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        size_t j = ((uint64_t)rng * i) >> 32;
        Doc temp = doc[i - 1];
        doc[i - 1] = doc[j];
        doc[j] = temp;
    }
    Score *s = alloc(n, sizeof(*s));
    Daughter *initial = alloc(1, sizeof(*initial));
    for (int seed = 42; seed < 42 + SEEDS; seed++) {
        snprintf(path, sizeof path, "runs/daughter/models/%s.%s.%d.bin", argv[1], argv[2], seed);
        if (daughter_load(path, initial))
            die("invalid training checkpoint");
        trial(data.data, (const PathRow *)paths.data, doc, n, initial, s);
    }
    puts("parent,arch,group,file_start,gap,original_bpb,same_bpb,other_bpb,same_table_bpb,other_table_"
         "bpb,both_bpb");
    for (size_t i = 0; i < n; i++)
        printf("%s,%s,%zu,%zu,%zu,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f\n", argv[1], argv[2],
               i / GROUP < n / GROUP ? i / GROUP : n / GROUP - 1, doc[i].start, s[i].gap, s[i].original,
               s[i].same, s[i].other, s[i].same_table, s[i].other_table, s[i].both);
    free(initial);
    free(s);
    free(doc);
    munmap((void *)paths.data, paths.size);
    munmap((void *)data.data, data.size);
    return 0;
}
