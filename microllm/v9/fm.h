// Compile-time-independent reader for collections of 129-byte strings.
// Sorted slot k represents the reversed prefix ending just before it.
// B[k] is the byte offered, or 0 for a terminal offer held in tail.
#pragma once
#include <stdio.h>
#include <immintrin.h>
#include "cursor.h"
#include "fm_format.h"
enum { FM_D=128, FM_B=1024 };
typedef struct {
    size_t bytes,ram;
    uint32_t n,rows;
    uint8_t *b,*tail;
    uint32_t (*rank)[256];
    uint32_t c[256];
} Index9;
typedef struct {uint32_t l,r;} Span9;
typedef struct {Span9 interval;int length;} Match9;
static void fm_free(Index9 *p){free(p->b);free(p->rank);*p=(Index9){0};}
static int fm_load(Index9 *p,const char *path){
    *p=(Index9){0};
    FILE *f=fopen(path,"rb");if(!f)return 0;
    FM9Header h;
    if(fread(&h,sizeof h,1,f)!=1||memcmp(h.magic,"SPFM9v1",8)||h.width!=129||h.rows<1||
       h.rows>1000000 || h.reserved){fclose(f);return 0;}
    uint32_t n=h.width*h.rows;
    size_t bytes=(size_t)n+h.rows;
    p->b=malloc(bytes);
    if(!p->b||fread(p->b,1,bytes,f)!=bytes||fgetc(f)!=EOF||ferror(f)||
        h.fingerprint!=fm9_fingerprint(p->b,bytes)||memchr(p->b+n,0,h.rows)){
        fclose(f);fm_free(p);return 0;
    }
    fclose(f);
    p->n=n;p->rows=h.rows;p->tail=p->b+n;
    p->rank=calloc(n/FM_B+1,sizeof *p->rank);
    if(!p->rank){fm_free(p);return 0;}
    p->bytes=bytes+sizeof h;
    p->ram=sizeof *p+bytes+(n/FM_B+1)*sizeof *p->rank;
    uint32_t count[256]={0};
    for(uint32_t i=0;i<n;i++){
        count[p->b[i]]++;
        if((i+1)%FM_B==0)memcpy(p->rank[(i+1)/FM_B],count,sizeof count);
    }
    if(count[0]!=h.rows){fm_free(p);return 0;}
    for(int i=1;i<256;i++)p->c[i]=p->c[i-1]+count[i-1];
    return 1;
}
static inline uint32_t fm_partial(const uint8_t *x,uint32_t n,uint8_t b){
    uint32_t count=0;
    #ifdef __AVX2__
    __m256i k=_mm256_set1_epi8((char)b);
    while(n>=32){
        __m256i y=_mm256_loadu_si256((const __m256i*)x);
        count+=__builtin_popcount((unsigned)_mm256_movemask_epi8(_mm256_cmpeq_epi8(k,y)));
        x+=32;n-=32;
    }
    #endif
    for(uint32_t i=0;i<n;i++)count+=x[i]==b;
    return count;
}
static inline uint32_t rank9(const Index9 *p,uint32_t i,uint8_t b){
    assert(i<=p->n);
    uint32_t block=i/FM_B;
    return p->rank[block][b]+fm_partial(p->b+block*FM_B,i%FM_B,b);
}
static inline Span9 full9(const Index9 *p){return (Span9){0,p->n};}
static inline Span9 extend9(const Index9 *p,Span9 a,uint8_t b){
    if(!b)return (Span9){0,0};
    uint32_t c=p->c[b];
    if(a.r-a.l==1 && p->b[a.l]!=b)return (Span9){0,0};
    uint32_t l=c+rank9(p,a.l,b);
    uint32_t r=a.r-a.l<FM_B/2?l+fm_partial(p->b+a.l,a.r-a.l,b):c+rank9(p,a.r,b);
    assert(l<=r && r<=p->n);
    return (Span9){l,r};
}
static inline Span9 interval9(const Index9 *p,const uint8_t *start,int n){
    Span9 a=full9(p);
    for(int i=0;i<n&&a.r>a.l;i++)a=extend9(p,a,start[i]);
    return a;
}
// Caller supplies the last min(128,t+1) bytes in ordinary chronological
// order. On a successful advance no fallback search is needed.
static inline void advance9(const Index9 *p,Match9 *s,const uint8_t *end,int n){
    assert(n>=1 && n<=FM_D && s->length<=n);
    Span9 q=extend9(p,s->length?s->interval:full9(p),*end);
    if(q.r>q.l){
        s->interval=q;s->length++;
        assert(s->length<=FM_D);
        return;
    }
    int hi=s->length<n?s->length:n,lo=0;
    Span9 cur=full9(p);
    while(hi>lo){
        int k=(hi+lo+1)/2;
        q=interval9(p,end-(k-1),k);
        if(q.r>q.l){lo=k;cur=q;}
        else hi=k-1;
    }
    s->length=lo;s->interval=cur;
}
static inline void count_edge9(const uint8_t *v,uint32_t n,uint32_t *hist){
    for(uint32_t i=0;i<n;i++)hist[v[i]]++;
}
static inline void fm_offers(const Index9 *p,Match9 s,Offers *out){
    clear_offers(out);
    if(!s.length)return;
    const uint32_t l=s.interval.l,r=s.interval.r;
    assert(l<r && r<=p->n);
    const uint32_t first=(l+FM_B-1)/FM_B,last=r/FM_B;
    if(r-l<=64){
        uint32_t tail=0;int have=0;
        for(uint32_t i=l;i<r;i++){
            uint8_t b=p->b[i];
            if(!b){
                if(!have){tail=rank9(p,i,0);have=1;}
                b=p->tail[tail++];
            }else out->extend[b]++;
            if(out->w[b]++==0)out->distinct++;
            if(out->w[b]>out->w[out->winner]||
               (out->w[b]==out->w[out->winner] && b<out->winner))out->winner=b;
        }
    }else{
        uint32_t hist[256]={0};
        if(last<=first)count_edge9(p->b+l,r-l,hist);
        else{
            for(int j=0;j<256;j++)hist[j]=p->rank[last][j]-p->rank[first][j];
            count_edge9(p->b+l,first*FM_B-l,hist);
            count_edge9(p->b+last*FM_B,r-last*FM_B,hist);
        }
        for(int j=1;j<256;j++)out->extend[j]=hist[j];
        if(hist[0])count_edge9(p->tail+rank9(p,l,0),hist[0],hist);
        for(int j=1;j<256;j++)if(hist[j]){
            out->w[j]=hist[j];out->distinct++;
            if(hist[j]>out->w[out->winner])out->winner=j;
        }
    }
    out->length=s.length;out->count=r-l;out->total=r-l;
}
