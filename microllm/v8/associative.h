// Bounded, exact-byte lexical memory. Insert a key only after its value was seen.
// Frozen readers can query a different stream. They cannot append to that store.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
#include <assert.h>
enum { HISTORY=4096, INDEX_SIZE=1024, MAX_CAND=64, MATCH_LIMIT=48, CHANNELS=12 };
typedef struct {
    uint8_t text[HISTORY];
    uint16_t previous[HISTORY]; // distance, 0 for end
    uint32_t head[INDEX_SIZE]; // one-based absolute key end
} Lexical;
_Static_assert(sizeof(Lexical)==16384,"record exact footprint");
typedef struct {Lexical mem;uint32_t used;} Working;
typedef struct {int y,span,distance,total,votes,rival;} Match;
static inline uint32_t slot4(uint8_t a,uint8_t b,uint8_t c,uint8_t d){
    uint32_t h=(uint32_t)a|((uint32_t)b<<8)|((uint32_t)c<<16)|((uint32_t)d<<24);
    return (h*2654435761u)>>22;
}
static inline uint8_t ring_byte(const Lexical *m,uint32_t j){return m->text[j&(HISTORY-1)];}
static inline void working_reset(Working *w){
    w->used=0;memset(w->mem.head,0,sizeof w->mem.head);
}
static inline void working_observe(Working *w,uint8_t v){
    Lexical *s=&w->mem;const uint32_t t=w->used;
    assert(t<UINT32_MAX);
    if(t>=4){
        uint32_t b=slot4(ring_byte(s,t-4),ring_byte(s,t-3),ring_byte(s,t-2),ring_byte(s,t-1));
        uint32_t old=s->head[b];
        s->previous[(t-1)&(HISTORY-1)]=(old&&t-old<HISTORY)?(uint16_t)(t-old):0;
        s->head[b]=t; // end t-1, now has observed successor v
    }
    s->text[t&(HISTORY-1)]=v;w->used=t+1;
}
static inline void compile_lexical(Working *w,const uint8_t *x,size_t n){
    memset(w,0,sizeof *w);
    for(size_t t=0;t<n;t++)working_observe(w,x[t]);
}
// 'end' is inclusive. 'n' counts exactly the already observed query bytes.
// 'gap' is the number of bytes by which query time extends past the store.
static inline Match working_query(const Working *w,const uint8_t *end,uint32_t n,uint32_t gap){
    Match m={.y=-1};
    if(n<4||w->used<5)return m;
    uint32_t floor=w->used>HISTORY?w->used-HISTORY:0;
    const Lexical *s=&w->mem;
    uint32_t ptr=s->head[slot4(end[-3],end[-2],end[-1],end[0])];
    uint8_t observed[MAX_CAND],len[MAX_CAND];
    const uint32_t cap=n<MATCH_LIMIT?n:MATCH_LIMIT;
    for(int scans=0;scans<MAX_CAND&&ptr>=floor+4;scans++){
        uint32_t j=ptr-1;
        assert(j+1<w->used);
        uint32_t stop=ptr-floor<cap?ptr-floor:cap;
        uint32_t l=0;
        while(l<stop&&end[-(int)l]==ring_byte(s,j-l))l++;
        if(l>=4){
            int y=ring_byte(s,ptr);
            observed[m.total]=y;len[m.total++]=l;
            if((int)l>m.span){
                m.y=y;m.span=(int)l;m.distance=(int)(w->used-ptr+gap);
            }
        }
        uint32_t prev=s->previous[j&(HISTORY-1)];
        if(!prev)break;
        assert(prev<ptr);ptr-=prev;
    }
    for(int i=0;i<m.total;i++){
        if(observed[i]==m.y)m.votes++;
        else if(len[i]>m.rival)m.rival=len[i];
    }
    return m;
}
static inline int len_bucket(int l){return l<6?0:l<10?1:l<18?2:3;}
static inline int match_bucket(const Match *m){
    return len_bucket(m->span)+4*(m->distance<=1024?0:m->distance<=2048?1:2);
}
static inline void features12(const Match *m,double logodds,float f[12]){
    memset(f,0,12*sizeof *f);if(m->y<0)return;
    int i=len_bucket(m->span);
    f[i]=log1pf(m->span);
    f[i+4]=(float)fmax(-2,fmin(2,-.25*logodds));
    f[8]=log1pf(m->distance)/8;
    f[9]=logf((m->votes+1.f)/(m->total+1.f));
    f[10]=f[i]-log1pf(m->rival);
    f[11]=log1pf(m->votes);
}
static inline double vote12(const Match *m,double odds,const double *w){
    if(m->y<0)return 0;
    float f[12];features12(m,odds,f);
    double r=0;for(int j=0;j<12;j++)r+=f[j]*w[j];return r;
}
// Exact control for the previous 12-parameter method. x contains t+1 observed
// bytes. One predecessor per key end. The caller resets head to -1 per file.
typedef struct {int head[65536],previous[4096];} OldCopy;
static inline Match previous_copy(OldCopy *c,const uint8_t *x,int t){
    Match m={.y=-1};
    if(t<3)return m;
    assert(t<4096);
    uint32_t k=(uint32_t)x[t-3]|((uint32_t)x[t-2]<<8)|((uint32_t)x[t-1]<<16)|((uint32_t)x[t]<<24);
    uint32_t bucket=(k*2654435761u)>>16;
    int pos=c->head[bucket];
    c->previous[t]=pos;c->head[bucket]=t;
    for(int j=pos,scan=0;j>=3&&scan<24;j=c->previous[j],scan++){
        int l=0;
        while(l<48&&l<=j&&x[t-l]==x[j-l])l++;
        if(l>=4&&l>m.span){
            m.span=l;m.distance=t-j;m.y=x[j+1];if(l>=24)break;
        }
    }
    return m;
}
