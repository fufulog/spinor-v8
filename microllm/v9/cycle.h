// Forward-KL projection for a set of repeated continuations.
// No suppression of new text just because it exists in an external bank.
#pragma once
#include "period.h"
enum { CYCLE9=2048 };
typedef struct {uint16_t age[CYCLE9+1];uint8_t back[2*CYCLE9+1];int n;} Cycle9;
typedef struct {
    int n,first,fallback;
    uint8_t sorted[256],flag[256];
} Forbidden9;
static inline void cycle_push9(Cycle9 *s,uint8_t x){
    int pos=s->n++;
    int m=pos<CYCLE9?pos:CYCLE9;
    int at=(-pos)&(CYCLE9-1);
    uint8_t *prev=s->back+at;
    #pragma omp simd
    for(int d=1;d<=m;d++){
        int l=s->age[d]+1;
        s->age[d]=x==prev[d]?(l<4096?l:4096):0;
    }
    prev[0]=x;prev[CYCLE9]=x;
}
// age[d] counts equalities ending now. The candidate is the byte
// at lag d from the next position. A forbidden symbol occurs only once.
static inline void cycle_add9(Forbidden9 *f,int y){
    if(!f->flag[y]){
        f->flag[y]=1;
        if(!f->n)f->first=y;
        f->sorted[f->n++]=y;
    }
}
static inline void cycle_set9(Forbidden9 *f,const Cycle9 *s,int short_period,int min_match){
    f->n=0;f->fallback=0;
    if(s->n<(min_match?min_match+1:128))return;
    memset(f->flag,0,sizeof f->flag);
    const uint8_t *previous=s->back+((-s->n)&(CYCLE9-1));
    if(short_period)cycle_add9(f,previous[short_period]);
    int top=s->n/2<CYCLE9?s->n/2:CYCLE9;
    if(min_match){
        int m=s->n-min_match;if(m>CYCLE9)m=CYCLE9;
        for(int d=1;d<=m;d++)if(s->age[d]>=min_match)cycle_add9(f,previous[d]);
    }else{
        for(int d=65;d<=top;d++)if(s->age[d]>=d)cycle_add9(f,previous[d]);
    }
    if(f->n==256){
        f->n=1;memset(f->flag,0,sizeof f->flag);f->flag[f->first]=1;f->fallback=1;
    }
}
// Return the deterministic challenger if there is a tie at the maximum.
static inline int pool9(Forbidden9 *f,double p[256]){
    if(!f->n)return -1;
    int best=-1;
    for(int i=0;i<256;i++)if(!f->flag[i]&&(best<0||p[i]>p[best]))best=i;
    assert(best>=0);
    for(int i=1;i<f->n;i++){
        int y=f->sorted[i],k=i;
        while(k&&p[f->sorted[k-1]]<p[y]){f->sorted[k]=f->sorted[k-1];k--;}
        f->sorted[k]=y;
    }
    if(p[f->sorted[0]]<p[best])return -1;
    double total=p[best];int used=0;
    while(used<f->n && p[f->sorted[used]]>total/(1+used)){
        total+=p[f->sorted[used]];used++;
    }
    double m=total/(1+used);
    for(int j=0;j<used;j++)p[f->sorted[j]]=m;
    p[best]=m;return best;
}
static inline int avoid9(const Cycle9 *s,const Lags9 *lag,double *q,int min_match){
    int short_period=full_period9(lag,s->n,128);
    Forbidden9 f;cycle_set9(&f,s,short_period,min_match);
    return pool9(&f,q);
}
