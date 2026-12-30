#ifndef WRITTEN_CORPUS_H
#define WRITTEN_CORPUS_H
#include <stdint.h>
#include <stddef.h>
enum { SRC_MAX = 128 };

// A truncated FM index of reversed document bodies. Present-time ranks
// contain statistics of training text only. No offsets or raw text needed
// at inference. Internal use only, the index is not a privacy boundary.
enum { C_LEVELS = 8, C_WORDS = 4, C_BLOCK = 64 * C_WORDS, C_ORDERS = SRC_MAX + 1, C_WIDTH = 24 };
typedef struct {
    uint32_t word[2 * C_WORDS], ones;
} CBlock;
typedef struct {
    uint32_t magic, version, n, limit, first, blocks, zero[8];
    int32_t delta[256];
} CHeader;
typedef struct {
    const CHeader *h;
    const CBlock *level[8];
} Corpus;
typedef struct {
    uint32_t lo, hi;
    unsigned len;
} CRange;
typedef struct {
    CRange range[C_ORDERS];
    unsigned size;
} CState;
typedef struct {
    uint8_t longest;
    int8_t x[C_WIDTH - 1];
} CStat;
int corpus_build(const char *dest, const uint8_t *train, size_t n, size_t first);
int corpus_view(Corpus *c, const void *data, size_t size);
void corpus_reset(const Corpus *c, CState *s);
void corpus_observe(const Corpus *c, CState *s, uint8_t y, CStat path[8]);
void corpus_prime(const Corpus *c, CState *s, const uint8_t *text, size_t n);
void corpus_tree(const Corpus *c, const CState *s, CStat tree[256]);
#endif
