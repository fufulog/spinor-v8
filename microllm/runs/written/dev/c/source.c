// Exact backward match with a bucketed, reversed suffix array. Only the hash
// directory is approximate. Every returned common suffix is byte-verified.
#include "source.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {uint32_t magic,n,first,count,stride,limit,bits,version;} SourceHeader;

static inline uint32_t directory(const uint8_t *p) {
    uint32_t x;memcpy(&x,p-4,4);
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;
    return (x^(x>>16))&(SRC_BUCKETS-1);
}
static inline uint64_t key(const uint8_t *end) {
    uint64_t v;memcpy(&v,end-8,8);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v=__builtin_bswap64(v);
#endif
    return v;
}
// The most recent byte is the most significant digit. Ignore the value to
// be predicted, including in comparisons that reach the context length cap.
static inline int before(const uint8_t *a,const uint8_t *b) {
    for (int j=0;j<SRC_MAX;j+=8) {
        uint64_t u=key(a-j),v=key(b-j);
        if(u!=v) return u<v;
    }
    return 0;
}
static inline unsigned common(const uint8_t *a,const uint8_t *b) {
    for(unsigned j=0;j<SRC_MAX;j+=8) {
        uint64_t d=key(a-j)^key(b-j);
        if (d) return j+__builtin_clzll(d)/8;
    }
    return SRC_MAX;
}
static void swap_u32(uint32_t *a,uint32_t *b) {uint32_t t=*a;*a=*b;*b=t;}
static void sort_contexts(uint32_t *a,size_t n,const uint8_t *s) {
    // Median of three, recurse on the shorter side. Equal contexts split
    // evenly. This order is deterministic even for repeated boilerplate.
    while (n>18) {
        size_t mid=n/2,last=n-1;
        if (before(s+a[mid],s+a[0])) swap_u32(a+mid,a);
        if (before(s+a[last],s+a[mid])) swap_u32(a+last,a+mid);
        if (before(s+a[mid],s+a[0])) swap_u32(a+mid,a);
        const uint8_t *pivot=s+a[mid];
        size_t lo=0,hi=n-1;
        for (;;) {
            while(before(s+a[lo],pivot)) lo++;
            while(before(pivot,s+a[hi])) hi--;
            if(lo>=hi) break;
            swap_u32(a+lo++,a+hi--);
        }
        if (lo<n-lo) {sort_contexts(a,lo,s);a+=lo;n-=lo;}
        else {sort_contexts(a+lo,n-lo,s);n=lo;}
    }
    for (size_t i=1;i<n;i++) {
        uint32_t z=a[i];
        size_t j=i;
        while (j && before(s+z,s+a[j-1])) {a[j]=a[j-1];j--;}
        a[j]=z;
    }
}
static size_t collect(const uint8_t *s,size_t n,size_t first,unsigned stride,uint32_t *cursor,uint32_t *pos) {
    size_t count=0;
    for (size_t start=first;start<n;) {
        const uint8_t *nul=memchr(s+start,0,n-start);
        size_t end=nul?(size_t)(nul-s):n;
        if (end-start>=9 && !memcmp(s+start,"// file: ",9)) {
            const uint8_t *nl=memchr(s+start,'\n',end-start);
            if (nl) start=(size_t)(nl-s)+1;
        }
        for (size_t p=start+4;p<end;p+=stride) {
            uint32_t h=directory(s+p);
            if (pos) pos[cursor[h]++]=(uint32_t)p;
            else cursor[h]++;
            count++;
        }
        start=end+1;
    }
    return count;
}
int source_build(const char *path,const uint8_t *s,size_t n,size_t first,unsigned stride) {
    if (n>UINT32_MAX || first<SRC_MAX || first>=n || s[first-1] || !stride || stride>16) return -1;
    uint32_t *bucket=calloc(SRC_BUCKETS+1,sizeof(*bucket));
    uint32_t *cursor=malloc(SRC_BUCKETS*sizeof(*cursor));
    if (!bucket || !cursor) {free(bucket);free(cursor);return -1;}
    size_t npos=collect(s,n,first,stride,bucket+1,NULL);
    for(int i=0;i<SRC_BUCKETS;i++) {bucket[i+1]+=bucket[i]; cursor[i]=bucket[i];}
    uint32_t *pos=malloc(npos*sizeof(*pos));
    if (!npos || !pos) {free(bucket);free(cursor);free(pos);return -1;}
    collect(s,n,first,stride,cursor,pos);
    free(cursor);
    #pragma omp parallel for schedule(dynamic,32)
    for (int i=0;i<SRC_BUCKETS;i++)
        sort_contexts(pos+bucket[i],bucket[i+1]-bucket[i],s);
    SourceHeader head={0x31524353,n,first,npos,stride,SRC_MAX,SRC_BITS,1};
    FILE *f=fopen(path,"wbx");
    int ok=f && fwrite(&head,sizeof head,1,f)==1 &&
        fwrite(bucket,sizeof(*bucket),SRC_BUCKETS+1,f)==SRC_BUCKETS+1 &&
        fwrite(pos,sizeof(*pos),npos,f)==npos;
    if (f && fclose(f)) ok=0;
    if (!ok && f) remove(path);
    free(pos);free(bucket);
    return ok?0:-1;
}

int source_view(WSource *db,const uint8_t *text,size_t n,const void *index,size_t size) {
    if (size<sizeof(SourceHeader)+(SRC_BUCKETS+1)*4) return -1;
    const SourceHeader *h=index;
    if (h->magic!=0x31524353 || h->version!=1 || h->bits!=SRC_BITS || h->limit!=SRC_MAX ||
        h->n!=n || !h->stride || h->stride>16 || h->first<SRC_MAX || h->first>=n || text[h->first-1] ||
        !h->count || size!=sizeof(*h)+((size_t)h->count+SRC_BUCKETS+1)*4) return -1;
    const uint32_t *bucket=(const uint32_t *)(h+1), *pos=bucket+SRC_BUCKETS+1;
    if (bucket[0] || bucket[SRC_BUCKETS]!=h->count) return -1;
    for(unsigned j=0;j<SRC_BUCKETS;j++) if(bucket[j]>bucket[j+1]) return -1;
    for(size_t j=0;j<h->count;j++) if(pos[j]<h->first+4 || pos[j]>=n) return -1;
    *db=(WSource){text,bucket,pos,n,h->first,h->count};
    return 0;
}

void source_query(const WSource *db,const uint8_t *text,size_t n,WFound *out) {
    *out=(WFound){0};
    if (n<4) return;
    uint8_t buf[SRC_MAX];
    const uint8_t *p=text+n;
    if (n<SRC_MAX) {
        memset(buf,0,SRC_MAX-n);memcpy(buf+SRC_MAX-n,text,n);
        p=buf+SRC_MAX;
    }
    uint32_t id=directory(p),begin=db->bucket[id],end=db->bucket[id+1];
    uint32_t lo=begin,hi=end;
    while(lo<hi) {
        uint32_t mid=lo+(hi-lo)/2;
        if (before(db->text+db->offset[mid],p)) lo=mid+1;
        else hi=mid;
    }
    uint32_t left=lo,right=lo;
    unsigned a=left>begin?common(db->text+db->offset[left-1],p):0;
    unsigned b=right<end?common(db->text+db->offset[right],p):0;
    // Common-prefix length can only fall going away from the insertion
    // point on each side. Merge the two streams to get the best K hits.
    for(unsigned j=0;j<SRC_K && (a>=4 || b>=4);j++) {
        uint32_t addr;
        unsigned m;
        if (a>b || (a==b && j%2)) {
            addr=db->offset[--left];m=a;
            a=left>begin?common(db->text+db->offset[left-1],p):0;
        } else {
            addr=db->offset[right++];m=b;
            b=right<end?common(db->text+db->offset[right],p):0;
        }
        if (m>n) m=n;
        // Both the queried prefix and the source are NUL-delimited.
        // Reject any ambiguous record supplied by a malformed source.
        if (!db->text[addr] || memchr(p-m,0,m)) continue;
        out->len[j]=(uint8_t)m;
        out->next[j]=db->text[addr];
    }
}
