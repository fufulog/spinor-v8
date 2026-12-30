// Zero-GPU offline algebraic merger for V6 / V6.5 compiled FP16 .srls Daughter shards.
// Implements Exact Dual Woodbury / Kalman fusion:
//   M_w = w1*P2 + w2*P1 + (1 - w1 - w2)*lam*P1*P2
//   P_w = P2 * M_w^{-1} * P1   (hermitized)
//   A_w = w1*A1*(M_w^H)^{-1}*P2 + w2*A2*M_w^{-1}*P1 + (1 - w1 - w2)*lam*A0*P_w
// And exact prior-shrinkage toward (lam^{-1} I, A0):
//   Q_w = w*I + (1 - w)*lam*P1,   P_w = Q_w^{-1} P1,   A_w = A0 + w*(A1 - A0)*Q_w^{-1}.
// Supports both V6 (use_ridge=1, A0=0, 154,936,272 B) and V6.5 (use_ridge=2, learned A0, 155,001,808 B).
#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <openssl/sha.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include "../fast/v6_layout.h"
#include "woodbury_merge.h"

typedef unsigned char Hash6[32];
typedef struct {
    char magic[8];
    uint32_t bytes, count, version, encoding;
    Hash6 model, source;
} DaughterHeader;
typedef struct {
    DaughterHeader header;
    VMemory payload;
    Hash6 digest;
} VDaughter;
_Static_assert(sizeof(VMemory) == 65536 && sizeof(DaughterHeader) == 88 && sizeof(VDaughter) == 65656,
               "binary daughter layout");

static void read_ckpt_info(const char *path, Hash6 hash_out, double lam_out[VH],
                           WbMat a0_out[VH], int *has_a0) {
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || st.st_size < 128) { perror(path); exit(1); }
    const unsigned char *data = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (data == MAP_FAILED) { perror("mmap"); exit(1); }
    if (!SHA256(data, (size_t)st.st_size, hash_out)) abort();
    uint32_t hdr[4];
    memcpy(hdr, data, 16);
    int is_v6    = (hdr[3] == 4 && st.st_size == 154936272);
    int is_v65   = (hdr[3] == 4 && st.st_size == 155001808);
    int is_v7_6l = (hdr[3] == 6 && st.st_size == 164901736);
    if (memcmp(data, "1NPS", 4) != 0 || hdr[2] != VD || (!is_v6 && !is_v65 && !is_v7_6l)) {
        fprintf(stderr, "Unsupported checkpoint header or size (%lld) for %s\n", (long long)st.st_size, path);
        exit(2);
    }
    int use_a0 = is_v65 || is_v7_6l;
    size_t tail_off = use_a0 ? (size_t)st.st_size - 65600 : (size_t)st.st_size - 64;
    float tail[16];
    memcpy(tail, data + tail_off, 64);
    for (int h = 0; h < VH; h++) {
        double a = (double)tail[h];
        lam_out[h] = 0.5 + (a > 20.0 ? a : log1p(exp(a)));
    }
    *has_a0 = use_a0;
    if (use_a0) {
        const float *a0r = (const float *)(data + tail_off + 64);
        const float *a0i = a0r + VH * 1024;
        for (int h = 0; h < VH; h++)
            for (int i = 0; i < 32; i++)
                for (int j = 0; j < 32; j++) {
                    int idx = h * 1024 + i * 32 + j;
                    a0_out[h].a[i][j] = (WbC64){(double)a0r[idx], (double)a0i[idx]};
                }
    }
    munmap((void *)data, (size_t)st.st_size);
    close(fd);
}

static int validate6(const VDaughter *d, const Hash6 model) {
    Hash6 sum;
    if (!SHA256((const unsigned char *)d, offsetof(VDaughter, digest), sum)) return 0;
    return !memcmp(d->header.magic, "SRLS16\0", 8) && d->header.version == 1 &&
           d->header.encoding == 0x01020304 && d->header.bytes >= 17 &&
           d->header.count == ((d->header.bytes - 1) / 16) * 16 &&
           !memcmp(model, d->header.model, 32) && !memcmp(sum, d->digest, 32);
}

static int load6(const char *file, VDaughter *d, const Hash6 model) {
    FILE *f = fopen(file, "rb");
    if (!f) return 0;
    int ok = fread(d, sizeof *d, 1, f) == 1 && fgetc(f) == EOF && !ferror(f);
    fclose(f);
    return ok && validate6(d, model);
}

static int store6(const char *file, const VDaughter *d) {
    FILE *f = fopen(file, "wbx");
    if (!f) return 0;
    int n = (int)fwrite(d, sizeof *d, 1, f);
    return fclose(f) == 0 && n == 1;
}

static void merge_two(const VDaughter *a, const VDaughter *b, double w1, double w2,
                      const double lam[VH], const WbMat *A0_opt, const Hash6 model, VDaughter *out) {
    memset(out, 0, sizeof *out);
    uint64_t cnt = (fabs(w1 - 1.0) < 1e-12 && fabs(w2 - 1.0) < 1e-12)
        ? ((uint64_t)a->header.count + (uint64_t)b->header.count)
        : (uint64_t)((double)a->header.count * w1 + (double)b->header.count * w2 + 0.5);
    cnt = (cnt / 16) * 16;
    if (cnt < 16) cnt = 16;
    if (cnt > UINT32_MAX - 16) cnt = (UINT32_MAX - 16) & ~15u;
    out->header = (DaughterHeader){
        .magic = "SRLS16",
        .bytes = (uint32_t)(cnt + 1),
        .count = (uint32_t)cnt,
        .version = 1,
        .encoding = 0x01020304,
    };
    memcpy(out->header.model, model, 32);
    unsigned char tag[80];
    int swap = (fabs(w1 - w2) < 1e-12 && memcmp(a->header.source, b->header.source, 32) > 0);
    memcpy(tag, swap ? b->header.source : a->header.source, 32);
    memcpy(tag + 32, swap ? a->header.source : b->header.source, 32);
    memcpy(tag + 64, &w1, 8);
    memcpy(tag + 72, &w2, 8);
    SHA256(tag, sizeof tag, out->header.source);
    if (!wb_merge_memory_prior(&a->payload, &b->payload, w1, w2, lam, A0_opt, &out->payload)) {
        fprintf(stderr, "Algebraic Woodbury merge failed\n");
        exit(3);
    }
    SHA256((const unsigned char *)out, offsetof(VDaughter, digest), out->digest);
    assert(validate6(out, model));
}

static void shrink_one(const VDaughter *a, double w, const double lam[VH],
                       const WbMat *A0_opt, const Hash6 model, VDaughter *out) {
    memset(out, 0, sizeof *out);
    uint64_t cnt = (uint64_t)((double)a->header.count * w + 0.5);
    cnt = (cnt / 16) * 16;
    if (cnt < 16) cnt = 16;
    out->header = (DaughterHeader){
        .magic = "SRLS16",
        .bytes = (uint32_t)(cnt + 1),
        .count = (uint32_t)cnt,
        .version = 1,
        .encoding = 0x01020304,
    };
    memcpy(out->header.model, model, 32);
    unsigned char tag[48] = "SHRINK01";
    memcpy(tag + 8, a->header.source, 32);
    memcpy(tag + 40, &w, 8);
    SHA256(tag, sizeof tag, out->header.source);
    if (!wb_shrink_memory(&a->payload, w, lam, A0_opt, &out->payload)) {
        fprintf(stderr, "Algebraic prior shrinkage failed\n");
        exit(3);
    }
    SHA256((const unsigned char *)out, offsetof(VDaughter, digest), out->digest);
    assert(validate6(out, model));
}

static void usage(void) {
    fputs("Usage:\n"
          "  srls_merge union  CKPT OUT.srls A.srls B.srls [C.srls ...]\n"
          "  srls_merge convex CKPT OUT.srls wA A.srls wB B.srls\n"
          "  srls_merge weight CKPT OUT.srls wA A.srls wB B.srls\n"
          "  srls_merge shrink CKPT OUT.srls w  A.srls\n", stderr);
    exit(1);
}

int main(int argc, char **argv) {
    if (argc < 6) usage();
    const char *mode = argv[1], *ckpt = argv[2], *out_path = argv[3];
    Hash6 model;
    double lam[VH];
    WbMat A0[VH];
    int has_a0 = 0;
    read_ckpt_info(ckpt, model, lam, A0, &has_a0);
    const WbMat *A0_opt = has_a0 ? A0 : NULL;
    VDaughter acc, nxt, tmp;

    if (!strcmp(mode, "union")) {
        if (!load6(argv[4], &acc, model)) { fprintf(stderr, "Invalid shard: %s\n", argv[4]); return 2; }
        for (int i = 5; i < argc; i++) {
            if (!load6(argv[i], &nxt, model)) { fprintf(stderr, "Invalid shard: %s\n", argv[i]); return 2; }
            merge_two(&acc, &nxt, 1.0, 1.0, lam, A0_opt, model, &tmp);
            acc = tmp;
        }
    } else if (!strcmp(mode, "convex") || !strcmp(mode, "weight")) {
        if (argc != 8) usage();
        double w1 = atof(argv[4]), w2 = atof(argv[6]);
        if (!(w1 > 0.0 && w2 > 0.0)) { fprintf(stderr, "Weights must be positive\n"); return 2; }
        if (!strcmp(mode, "convex") && fabs(w1 + w2 - 1.0) > 1e-9) {
            fprintf(stderr, "Convex weights must sum to 1 (got %.9f)\n", w1 + w2);
            return 2;
        }
        if (!load6(argv[5], &acc, model)) { fprintf(stderr, "Invalid shard: %s\n", argv[5]); return 2; }
        if (!load6(argv[7], &nxt, model)) { fprintf(stderr, "Invalid shard: %s\n", argv[7]); return 2; }
        merge_two(&acc, &nxt, w1, w2, lam, A0_opt, model, &tmp);
        acc = tmp;
    } else if (!strcmp(mode, "shrink")) {
        if (argc != 6) usage();
        double w = atof(argv[4]);
        if (!(w >= 0.0 && w <= 1.0)) { fprintf(stderr, "Shrink weight w must be in [0, 1]\n"); return 2; }
        if (!load6(argv[5], &acc, model)) { fprintf(stderr, "Invalid shard: %s\n", argv[5]); return 2; }
        shrink_one(&acc, w, lam, A0_opt, model, &tmp);
        acc = tmp;
    } else {
        usage();
    }

    if (!store6(out_path, &acc)) { perror(out_path); return 2; }
    VDaughter chk;
    if (!load6(out_path, &chk, model)) { fprintf(stderr, "Post-write verify failed\n"); return 3; }
    printf("Merged -> %s (mode=%s, a0=%d, count=%u, payload=%zu B)\n",
           out_path, mode, has_a0, chk.header.count, sizeof(VMemory));
    return 0;
}
