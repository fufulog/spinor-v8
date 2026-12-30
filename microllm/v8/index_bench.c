// Standalone CPU timing for bounded lexical working-memory index construction and query.
#include "associative.h"
#include "windows.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { BLOCK_BYTES = 4096 };

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static uint8_t *read_all(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    assert(f && !fseek(f, 0, SEEK_END));
    long n = ftell(f);
    assert(n > 0);
    *len = (size_t)n;
    rewind(f);
    uint8_t *d = malloc(*len);
    assert(d && fread(d, 1, *len, f) == *len && !fclose(f));
    return d;
}

int main(int argc, char **argv) {
    const char *split = argc > 1 ? argv[1] : "test";
    int repeats = argc > 2 ? atoi(argv[2]) : 5;
    char path[256];
    snprintf(path, sizeof path, "data/blood_%s.bin", split);
    size_t len = 0;
    uint8_t *pack = read_all(path, &len);
    Document *doc = NULL;
    int ndoc = documents(pack, len, &doc, 0);
    const uint8_t **blocks = calloc(ndoc, sizeof *blocks);
    assert(blocks);
    int n = 0;
    for (int i = 0; i < ndoc; i++) {
        size_t begin = doc[i].body + 128;
        if (doc[i].end < begin + BLOCK_BYTES + 1) continue;
        size_t off = begin + (doc[i].end - begin - BLOCK_BYTES - 1) / 2;
        if (off >= begin + BLOCK_BYTES) blocks[n++] = pack + off;
    }
    assert(n > 0);
    Working w;
    volatile uint64_t sink = 0;
    // Warmup
    for (int i = 0; i < (n < 16 ? n : 16); i++) {
        compile_lexical(&w, blocks[i] - BLOCK_BYTES, BLOCK_BYTES);
        sink += w.used;
    }
    printf("split=%s eligible_files=%d block_bytes=%d lexical_bytes=%zu repeats=%d\n",
           split, n, BLOCK_BYTES, sizeof(Lexical), repeats);
    puts("phase,round,files,bytes,seconds,us_per_file,ns_per_byte,MB_per_sec,hits");
    for (int r = 0; r < repeats; r++) {
        uint64_t acc = 0;
        double t0 = now_sec();
        for (int i = 0; i < n; i++) {
            compile_lexical(&w, blocks[i] - BLOCK_BYTES, BLOCK_BYTES);
            acc += w.mem.head[i & (INDEX_SIZE - 1)];
        }
        double sec = now_sec() - t0;
        sink += acc;
        size_t bytes = (size_t)n * BLOCK_BYTES;
        printf("compile_ext,%d,%d,%zu,%.8f,%.3f,%.3f,%.2f,%llu\n",
               r, n, bytes, sec, sec * 1e6 / n, sec * 1e9 / bytes, bytes / (sec * 1e6),
               (unsigned long long)acc);

        uint64_t hits = 0;
        t0 = now_sec();
        for (int i = 0; i < n; i++) {
            Working local = {0}, bank = {0};
            compile_lexical(&bank, blocks[i] - BLOCK_BYTES, BLOCK_BYTES);
            const uint8_t *x = blocks[i];
            for (int t = 0; t < BLOCK_BYTES; t++) {
                working_observe(&local, x[t]);
                Match m1 = working_query(&local, x + t, (uint32_t)(t + 1), 0);
                Match m2 = working_query(&bank, x + t, (uint32_t)(t + 1), (uint32_t)(t + 1));
                hits += (m1.y >= 0) + (m2.y >= 0);
            }
        }
        sec = now_sec() - t0;
        sink += hits;
        printf("compile_plus_live_and_ext_queries,%d,%d,%zu,%.8f,%.3f,%.3f,%.2f,%llu\n",
               r, n, bytes, sec, sec * 1e6 / n, sec * 1e9 / bytes, bytes / (sec * 1e6),
               (unsigned long long)hits);
    }
    free(blocks);
    free(doc);
    free(pack);
    return sink == 0xdeadbeefULL ? 1 : 0;
}
