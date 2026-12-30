// Compile a small exact memo table of the widest next-byte intervals.
// The table is immutable, bounded and shared. Misses fall back to rank.
// Every lookup verifies both endpoints; collisions cannot alter the answer.
#pragma once
#include "levels.h"
enum { HOT_N=512, HOT_D=1024 };
typedef struct {
    Span9 key;
    int winner,n;
    uint32_t count[256];
    uint8_t label[32];
} HotRow9;
typedef struct {
    int n,dir[HOT_D];
    HotRow9 row[];
} Hot9;
static inline size_t hot_bytes9(const Hot9 *h){
    return h?sizeof *h+h->n*sizeof(HotRow9):0;
}
static inline uint32_t slot9(Span9 x){
    return ((x.l*2654435761u)^(x.r*0x9e3779b9u>>8))&(HOT_D-1);
}
static inline const HotRow9 *hot_find9(const Hot9 *h,Span9 x){
    if(!h||x.r-x.l<=32)return NULL;
    uint32_t k=slot9(x);
    while(h->dir[k]){
        const HotRow9 *a=h->row+h->dir[k]-1;
        if(a->key.l==x.l&&a->key.r==x.r)return a;
        k=(k+1)&(HOT_D-1);
    }
    return NULL;
}
static inline uint32_t width9(Span9 a){return a.r-a.l;}
static inline void priority9(Span9 *heap,int *size,Span9 a){
    if(width9(a)<=32)return;
    int k=++*size;
    while(k>1&&width9(a)>width9(heap[k/2])){heap[k]=heap[k/2];k/=2;}
    heap[k]=a;
}
static Span9 next_hot9(Span9 *heap,int *size){
    Span9 top=heap[1],last=heap[(*size)--];
    int k=1;
    while(2*k<=*size){
        int j=2*k;
        if(j<*size && width9(heap[j])<width9(heap[j+1]))j++;
        if(width9(last)>=width9(heap[j]))break;
        heap[k]=heap[j];k=j;
    }
    heap[k]=last;return top;
}
static Hot9 *hot_compile9(const Index9 *p){
    // On a small bank cap the cache at approx. 1/8 of the source bytes.
    int nmax=p->rows/66;if(nmax>HOT_N)nmax=HOT_N;
    if(!nmax)return NULL;
    Hot9 *h=calloc(1,sizeof *h+(size_t)nmax*sizeof(HotRow9));
    Span9 *heap=calloc((nmax+1)*256+1,sizeof(Span9));
    assert(heap&&h);int n=0;
    for(int k=1;k<256;k++)priority9(heap,&n,extend9(p,full9(p),k));
    while(n&&h->n<nmax){
        Span9 a=next_hot9(heap,&n);
        if(hot_find9(h,a))continue;
        uint32_t k=slot9(a);
        while(h->dir[k])k=(k+1)&(HOT_D-1);
        HotRow9 *r=h->row+h->n;
        h->dir[k]=++h->n;
        Offers out;fm_offers(p,(Match9){a,1},&out);
        r->key=a;r->winner=out.winner;r->n=out.distinct;
        int count=0;
        for(int y=1;y<256;y++){
            r->count[y]=out.w[y];
            if(r->count[y] && count<32)r->label[count++]=y;
            if(out.extend[y]>32)priority9(heap,&n,extend9(p,a,y));
        }
    }
    free(heap);Hot9 *u=realloc(h,hot_bytes9(h));assert(u);return u;
}
typedef struct {uint8_t d[FM_D];} Lags9;
static inline void lag_update9(Lags9 *lags,const uint8_t *ring,uint64_t pos){
    int n=pos<FM_D?(int)pos:FM_D;
    int t=(pos-1)&(FM_D-1);
    // Each lag increases by one on equality, else resets. Clip at left edge.
    for(int j=1;j<n;j++){
        int len=lags->d[j]+1;
        lags->d[j]=ring[t]==ring[(t-j)&(FM_D-1)]?(len<n-j?len:n-j):0;
    }
}
