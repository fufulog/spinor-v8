#ifndef WRITTEN_MACHINE_H
#define WRITTEN_MACHINE_H
#include <stddef.h>
#include <stdint.h>
#include "corpus.h"

enum {
    W_LAYOUT = 1,
    W_SYMBOL = 2,
    W_SHAPE = 4,
    W_STACK = 8,
    W_NAMES_LOOKUP = 16,
    W_SCOPE = 32,
    W_LOCAL = 63,
    W_SOURCE = 64,
    W_PARENT = 128,
    W_ALL = 255,
    W_FIXED = 256,
    W_BANKS = 16,
    W_SLOTS = 8192,
    W_KEEP = 6,
    W_DEPTH = 512,
    W_WORD = 48,
    W_NAMES = 64,
    W_WIDTH = 128,
    W_ROWS = 1 + 256 + 256 + 512 + 512
};

// A fixed-size byte payload for a computed address. The tag distinguishes
// different keys that land in the same slot. Evicted mass is omitted.
typedef struct {
    uint32_t tag;
    uint8_t next[W_KEEP], count[W_KEEP];
} WBucket;
typedef struct {
    uint32_t indent, head, scope;
    uint8_t open;
} WFrame;
typedef struct {
    uint32_t scope, key;
    uint8_t len, uses, bound, last;
    uint8_t text[W_WORD];
} WName;
typedef struct {
    uint64_t position;
    uint32_t indent, column, last_indent, line_shape;
    uint32_t depth, overflow, braces, serial, scope, fn_depth;
    uint32_t pending_fn, pending_args, binding, mismatches;
    uint32_t token[4], word_id[3], shape[4], prefix, len, word_shape;
    uint64_t raw, classes;
    uint32_t order[64];
    uint8_t word[W_WORD], quote, escape, comment, leading, slash, last_sig;
    WFrame frame[W_DEPTH];
    WName name[W_NAMES];
} WState;
typedef struct {
    WState s;
    WBucket table[W_BANKS][W_SLOTS];
} WMemory;
typedef struct {
    uint32_t flags;
    float w[W_ROWS][W_WIDTH];
} WModel;
typedef struct {
    double base, predicted;
    unsigned in_word, leading, code, depth, hit;
} WScore;

void written_reset(WMemory *m);
void written_init(WModel *w, unsigned flags);
void written_prime(const WModel *w, WMemory *m, const uint8_t *text, size_t n);
void written_advance(WMemory *m, uint8_t byte);
unsigned written_closer(const WState *s);
int written_code(const WState *s);
WScore written_learn(WModel *w, WMemory *m, const CStat *source, const float parent[8],
                     const float path[8], uint8_t y, float rate);
void written_predict(const WModel *w, const WMemory *m, const CStat *source, const float logits[256],
                     const double prior[256], double out[256]);
int written_save(const char *path, const WModel *w);
int written_load(const char *path, WModel *w);
#endif
