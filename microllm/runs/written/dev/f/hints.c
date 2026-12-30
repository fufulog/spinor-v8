#include "../daughter/replay.h"
#include "corpus.h"
int main(int argc, char **argv) {
    if (argc != 4 || (strcmp(argv[1], "train") && strcmp(argv[1], "val") && strcmp(argv[1], "test")))
        die("usage: hints SPLIT INDEX NEW_FILE");
    int training = !strcmp(argv[1], "train");
    Bytes index = read_bytes(argv[2]);
    Corpus c;
    if (corpus_view(&c, index.data, index.size))
        die("invalid corpus index");
    char path[256];
    snprintf(path, sizeof path, "data/blood_%s.bin", argv[1]);
    Bytes data = read_bytes(path);
    snprintf(path, sizeof path, "runs/daughter/paths/m3.%s.bin", argv[1]);
    Bytes paths = read_bytes(path);
    Doc *docs;
    size_t count = schedule_files(data, paths, training, &docs);
    const PathRow *row = (const PathRow *)paths.data;
    size_t n = paths.size / sizeof(*row) * SCORED;
    CStat *out = alloc(n * 8, sizeof(*out));
    double t = omp_get_wtime();
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t f = 0; f < count; f++) {
        CState s;
        corpus_reset(&c, &s);
        size_t old = docs[f].start;
        for (size_t j = docs[f].first; j < docs[f].first + docs[f].count; j++) {
            size_t p = row[j].window_start + SEQ - SCORED + 1;
            if (training && p + SCORED > c.h->first)
                die("source includes fit data");
            corpus_prime(&c, &s, data.data + old, p - old);
            for (unsigned k = 0; k < SCORED; k++)
                corpus_observe(&c, &s, data.data[p + k], out + 8 * (j * SCORED + k));
            old = p + SCORED;
        }
    }
    FILE *file = fopen(argv[3], "wbx");
    if (!file || fwrite(out, sizeof(*out) * 8, n, file) != n || fclose(file))
        die("hint write failed");
    fprintf(stderr, "%s %zu predictions, %zu files, %.2fs\n", argv[1], n, count, omp_get_wtime() - t);
    free(out);
    free(docs);
    munmap((void *)paths.data, paths.size);
    munmap((void *)index.data, index.size);
    munmap((void *)data.data, data.size);
    return 0;
}
