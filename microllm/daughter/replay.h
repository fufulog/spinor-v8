#define _POSIX_C_SOURCE 200809L
#include "daughter.h"
#include "../probes/episodic/probe.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void die(const char *msg) {
    fprintf(stderr, "daughter: %s\n", msg);
    exit(1);
}
static void *alloc(size_t n, size_t elem) {
    void *p = calloc(n, elem);
    if (!p)
        die("out of memory");
    return p;
}
typedef struct {
    const unsigned char *data;
    size_t size;
} Bytes;
static Bytes read_bytes(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        perror(path);
        exit(1);
    }
    struct stat info;
    if (fstat(fd, &info) || info.st_size <= 0 || info.st_size > UINT32_MAX)
        die("invalid corpus/cache length");
    const void *buf = mmap(NULL, info.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (buf == MAP_FAILED)
        die("mmap failed");
    return (Bytes){buf, info.st_size};
}

typedef struct {
    double parent, copy, local, mixture, predicted;
    double after_hit, after_miss, early, late;
    size_t n, hits, early_n;
} Result;
typedef struct {
    size_t start, first, count;
    Result result;
} Doc;
typedef struct {
    double weights[8][COPY_LEVELS];
    unsigned char used[8];
} Mix;
// A non-neural control that learns how much to mix the local suffix
// distribution into the adaptive copy prior. Score before updating.
static double blend(Mix *mix, DScore s) {
    int g = (s.match ? 4 : 0) + (s.longest >= 2) + (s.longest >= 4) + (s.longest >= 8);
    double *w = mix->weights[g];
    double p = exp(-s.copy), q = exp(-s.local), sum = 0, prior = 0;
    if (!mix->used[g]) {
        for (int i = 0; i < COPY_LEVELS; i++)
            w[i] = 1;
        mix->used[g] = 1;
    }
    for (int i = 0; i < COPY_LEVELS; i++) {
        prior += w[i];
        w[i] *= (1 - copy_levels[i]) * p + copy_levels[i] * q;
        sum += w[i];
    }
    for (int i = 0; i < COPY_LEVELS; i++)
        w[i] /= sum;
    return log(prior / sum);
}
static const double invln2 = 1.4426950408889634;

static void file_continue(const uint8_t *s, Doc *doc, const PathRow *rows, Daughter *d,
                          DaughterMemory *m, float rate) {
    size_t pos = doc->start;
    Mix mix = {0};
    Result r = {0};
    for (size_t i = 0; i < doc->count; i++) {
        const PathRow *row = &rows[doc->first + i];
        size_t target = row->window_start + SEQ - SCORED + 1;
        daughter_prime(m, s + pos, target - pos);
        pos = target;
        for (int j = 0; j < SCORED; j++) {
            DScore p = daughter_learn(d, m, row->logit[j], s[pos++], rate);
            r.n++;
            r.parent += p.parent;
            r.copy += p.copy;
            r.local += p.local;
            r.mixture += blend(&mix, p);
            r.predicted += p.predicted;
            if (p.match) {
                r.hits++;
                r.after_hit += p.predicted - p.copy;
            } else
                r.after_miss += p.predicted - p.copy;
            if (i == 0) {
                r.early_n++;
                r.early += p.predicted - p.copy;
            } else
                r.late += p.predicted - p.copy;
        }
    }
    if (!isfinite(r.predicted + r.parent + r.copy + r.local + r.mixture))
        die("nonfinite output");
    doc->result = r;
}
static void file_run(const uint8_t *s, Doc *doc, const PathRow *rows, Daughter *d, DaughterMemory *m,
                     float rate) {
    daughter_reset(m);
    file_continue(s, doc, rows, d, m, rate);
}
static size_t schedule_files(Bytes data, Bytes paths, int train, Doc **output) {
    if (paths.size % sizeof(PathRow))
        die("incomplete parent paths");
    size_t nrows = paths.size / sizeof(PathRow), index = 0, docs = 0;
    const PathRow *rows = (const PathRow *)paths.data;
    Doc *doc = alloc(nrows, sizeof(*doc));
    // Reconstruct and verify the exact same non-overlapping evaluation
    // schedule used for both parents, including the training prefix cutoff.
    for (size_t f = 0; f < data.size;) {
        const uint8_t *nul = memchr(data.data + f, 0, data.size - f);
        size_t end = nul ? (size_t)(nul - data.data) : data.size;
        if (end - f >= 2 * SEQ + 1) {
            if (index >= nrows)
                die("truncated parent paths");
            Doc *a = &doc[docs++];
            a->start = f;
            a->first = index;
            for (size_t off = f + SEQ + (end - f - 1) % SEQ; off + SEQ < end; off += SEQ) {
                if (index >= nrows || rows[index].file_start != f || rows[index].window_start != off)
                    die("wrong split or schedule in parent paths");
                index++;
                a->count++;
            }
        }
        if (train && index >= TRAIN_WINDOWS)
            break;
        f = end + 1;
    }
    if (!docs || index != nrows)
        die("parent paths do not match corpus");
    *output = doc;
    return docs;
}
