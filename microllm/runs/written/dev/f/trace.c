// Reuse the frozen parent paths and Daughter checkpoints without re-running
// either GPU engine. Release only pre-update binary logits to the next stage.
#include "../daughter/replay.h"

int main(int argc, char **argv) {
    if (argc != 5 || (strcmp(argv[1], "m3") && strcmp(argv[1], "v5")) ||
        (strcmp(argv[2], "train") && strcmp(argv[2], "val") && strcmp(argv[2], "test")) ||
        (strcmp(argv[3], "42") && strcmp(argv[3], "43") && strcmp(argv[3], "44")))
        die("usage: trace {m3|v5} {train|val|test} {42|43|44} NEW_FILE");
    char path[256];
    snprintf(path, sizeof path, "runs/daughter/models/%s.spinor.%s.bin", argv[1], argv[3]);
    Daughter *init = alloc(1, sizeof *init);
    if (daughter_load(path, init))
        die("bad checkpoint");
    snprintf(path, sizeof path, "data/blood_%s.bin", argv[2]);
    Bytes data = read_bytes(path);
    snprintf(path, sizeof path, "runs/daughter/paths/%s.%s.bin", argv[1], argv[2]);
    Bytes base = read_bytes(path);
    Doc *docs;
    int training = !strcmp(argv[2], "train");
    size_t count = schedule_files(data, base, training, &docs);
    const PathRow *rows = (const PathRow *)base.data;
    PathRow *out = alloc(1, base.size);
    double total = 0, max_error = 0;
#pragma omp parallel reduction(+ : total) reduction(max : max_error)
    {
        DaughterMemory *m = alloc(1, sizeof(*m));
        Daughter *d = alloc(1, sizeof *d);
#pragma omp for schedule(dynamic, 1)
        for (size_t i = 0; i < count; i++) {
            *d = *init;
            daughter_reset(m);
            size_t p = docs[i].start;
            double bits = 0;
            for (size_t j = docs[i].first; j < docs[i].first + docs[i].count; j++) {
                out[j].file_start = rows[j].file_start;
                out[j].window_start = rows[j].window_start;
                size_t target = rows[j].window_start + SEQ - SCORED + 1;
                daughter_prime(m, data.data + p, target - p);
                p = target;
                for (int k = 0; k < SCORED; k++) {
                    uint8_t y = data.data[p++];
                    float *z = out[j].logit[k];
                    DScore score = daughter_learn_bits(d, m, rows[j].logit[k], y, .004f, z);
                    double loss = 0;
                    for (int t = 0; t < 8; t++) {
                        double v = z[t] * ((y & (128 >> t)) ? -1. : 1.);
                        loss += fmax(0, v) + log1p(exp(-fabs(v)));
                    }
                    if (!isfinite(loss + score.predicted))
                        die("invalid Daughter logit");
                    max_error = fmax(max_error, fabs(loss - score.predicted));
                    bits += score.predicted * invln2;
                }
            }
            docs[i].result.predicted = bits;
            total += bits;
        }
        free(d);
        free(m);
    }
    if (max_error > 1e-5)
        die("loss mismatch");
    if (!training) {
        snprintf(path, sizeof path, "runs/daughter/%s/%s.spinor.%s.csv", argv[2], argv[1], argv[3]);
        FILE *f = fopen(path, "r");
        char buf[1024];
        if (!f || !fgets(buf, sizeof buf, f))
            die("missing reference");
        for (size_t i = 0; i < count; i++) {
            size_t off, n;
            double bits;
            if (!fgets(buf, sizeof buf, f) ||
                sscanf(buf, "%zu,%zu,%*f,%*f,%*f,%*f,%lf", &off, &n, &bits) != 3 ||
                docs[i].start != off || docs[i].count * SCORED != n ||
                fabs(docs[i].result.predicted - bits) > 1e-6)
                die("Daughter reference changed");
        }
        if (fgetc(f) != EOF || ferror(f))
            die("extra reference files");
        fclose(f);
    }
    FILE *f = fopen(argv[4], "wbx");
    if (!f || fwrite(out, base.size, 1, f) != 1 || fclose(f))
        die("cannot save trace");
    fprintf(stderr, "%s %s seed %s %zu files, %.8f BPB, max rounding %.3g nats\n", argv[1], argv[2],
            argv[3], count, total / (base.size / sizeof(*rows) * SCORED), max_error);
    free(docs);
    free(out);
    free(init);
    munmap((void *)data.data, data.size);
    munmap((void *)base.data, base.size);
    return 0;
}
