#ifndef WRITTEN_SOURCE_H
#define WRITTEN_SOURCE_H
#include <stddef.h>
#include <stdint.h>

// Sorted backward contexts in training text. Offsets point at a candidate
// NEXT byte. We compare only the prefix to the left of that byte.
enum { SRC_MAX=128, SRC_K=16, SRC_BITS=19, SRC_BUCKETS=1<<SRC_BITS };
typedef struct {
    uint8_t len[SRC_K], next[SRC_K];
} WFound;
typedef struct {
    const uint8_t *text;
    const uint32_t *bucket,*offset;
    size_t n,first,count;
} WSource;
void source_sort(uint32_t *a,size_t n,const uint8_t *s);
int source_build(const char *path,const uint8_t *text,size_t n,size_t first,unsigned stride);
int source_view(WSource *db,const uint8_t *text,size_t n,const void *index,size_t size);
void source_query(const WSource *db,const uint8_t *text,size_t n,WFound *result);
#endif
