#ifndef SPECIALIST_DOMAIN_H
#define SPECIALIST_DOMAIN_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
enum { EXPERTS=4 };
static const char *const domain_names[EXPERTS]={"compiler","pkg","std","other"};
// Fixed before seeing any response. Use the supplied file header only.
// Matched and mismatched routes are (compiler,pkg) and (std,other).
static inline int domain(const uint8_t *s,size_t n) {
    if(n<10 || memcmp(s,"// file: ",9)) return -1;
    for(int j=0;j<EXPERTS-1;j++) {
        size_t k=strlen(domain_names[j]);
        if(9+k<n && s[9+k]=='/' && !memcmp(s+9,domain_names[j],k)) return j;
    }
    return 3;
}
#endif
