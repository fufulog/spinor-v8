#define _POSIX_C_SOURCE 200809L
#include "history.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

enum { HISTORY_MAGIC = 0x31534844u, HISTORY_BYTES = offsetof(DaughterMemory, length) };
_Static_assert(HISTORY_BYTES == D_SETS * D_WAYS * 16 + 512 * 4, "unexpected snapshot layout");
typedef struct {
    uint32_t magic, version, bytes, checksum;
} Header;
static uint32_t digest(const DaughterMemory *m) {
    const unsigned char *p = (const unsigned char *)m;
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < HISTORY_BYTES; i++)
        hash = (hash ^ p[i]) * 16777619u;
    return hash;
}
static int valid_history(const DaughterMemory *m) {
    if (m->counts[0])
        return 0;
    for (unsigned i = 1; i < 256; i++)
        if ((uint64_t)m->counts[2 * i] + m->counts[2 * i + 1] != m->counts[i])
            return 0;
    for (unsigned s = 0; s < D_SETS; s++) {
        for (unsigned j = 0; j < D_WAYS; j++) {
            const DEntry *e = &m->entry[s][j];
            if (e->total > 254 || (e->total && e->tag % D_SETS != s))
                return 0;
            unsigned count = 0;
            for (unsigned k = 0; k < D_CHOICES; k++)
                count += e->seen[k];
            if (count > e->total)
                return 0;
        }
    }
    return 1;
}
int daughter_history_save(const char *path, const DaughterMemory *m) {
    if (!valid_history(m)) {
        errno = EINVAL;
        return -1;
    }
    Header h = {HISTORY_MAGIC, 1, HISTORY_BYTES, digest(m)};
    int fd = open(path, O_CREAT | O_EXCL | O_WRONLY, 0600);
    if (fd < 0)
        return -1;
    FILE *f = fdopen(fd, "wb");
    if (!f) {
        int e = errno;
        close(fd);
        unlink(path);
        errno = e;
        return -1;
    }
    int ok = fwrite(&h, sizeof h, 1, f) == 1 && fwrite(m, HISTORY_BYTES, 1, f) == 1;
    if (fclose(f) || !ok) {
        unlink(path);
        errno = EIO;
        return -1;
    }
    return 0;
}
int daughter_history_load(const char *path, DaughterMemory *m) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;
    Header h;
    DaughterMemory *tmp = calloc(1, sizeof *tmp);
    if (!tmp) {
        fclose(f);
        return -1;
    }
    int ok = fread(&h, sizeof h, 1, f) == 1 && h.magic == HISTORY_MAGIC && h.version == 1 &&
             h.bytes == HISTORY_BYTES && fread(tmp, HISTORY_BYTES, 1, f) == 1 && fgetc(f) == EOF &&
             !ferror(f) && h.checksum == digest(tmp) && valid_history(tmp);
    fclose(f);
    if (ok)
        daughter_recall(m, tmp);
    free(tmp);
    if (!ok)
        errno = EINVAL;
    return ok ? 0 : -1;
}
