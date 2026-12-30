#ifndef BLOOD_DAUGHTER_HISTORY_H
#define BLOOD_DAUGHTER_HISTORY_H
#include "daughter.h"
#include <string.h>

// Restore only suffix records and unigram counts. Start a separate document
// with no cached bytes, links across the boundary, or inherited gate weights.
static inline void daughter_recall(DaughterMemory *dst, const DaughterMemory *src) {
    if (dst != src) {
        memcpy(dst->entry, src->entry, sizeof(dst->entry));
        memcpy(dst->counts, src->counts, sizeof(dst->counts));
    }
    memset((unsigned char *)dst + offsetof(DaughterMemory, length), 0,
           sizeof(*dst) - offsetof(DaughterMemory, length));
}

// History files contain recoverable continuation statistics. Treat them as
// private project artifacts. Never load them implicitly or across projects.
int daughter_history_save(const char *path, const DaughterMemory *memory);
int daughter_history_load(const char *path, DaughterMemory *memory);
#endif
