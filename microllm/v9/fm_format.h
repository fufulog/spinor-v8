#pragma once
#include <stdint.h>
// Local little-endian file. The disk format explicitly carries record
// boundaries. No record identifiers or original filenames in the index.
typedef struct {
    char magic[8]; uint32_t rows,width;
    uint64_t fingerprint; uint64_t reserved;
} FM9Header;
#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error little-endian only
#endif
static inline uint64_t fm9_fingerprint(const uint8_t *p,size_t n){
    // FNV check for accidental local file damage. Artifact hashes are separate.
    uint64_t h=UINT64_C(14695981039346656037);
    for(size_t i=0;i<n;i++)h=(h^p[i])*UINT64_C(1099511628211);
    return h;
}
