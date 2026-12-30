// Emit each distinct nonempty set of legal offsets, deepest first.
// The callback sees all candidates before the next byte is read.
// Do not expose a ground-truth label to this interface.
#pragma once
#include "fm.h"
#include "ring.h"

enum {LIVE=0, FROZEN=1, SOURCES9=2, MAXARGS9=2*FM_D};
typedef struct {Match9 m[FM_D];int n;} Intervals9;
static inline void push_interval9(Intervals9 *out,Span9 a,int d){
    assert(a.l<a.r && d>0 && d<=FM_D);
    if(out->n){
        Span9 prev=out->m[out->n-1].interval;
        assert(prev.l<=a.l && a.r<=prev.r);
        if(prev.r-prev.l==a.r-a.l){
            out->m[out->n-1].length=d;
            return;
        }
    }
    assert(out->n<FM_D);
    out->m[out->n++]=(Match9){a,d};
}
// In-place distinct-interval shift. Save each previous element before
// overwriting it. At most one more output than already visited inputs.
static inline void intervals_push9(const Index9 *p,Intervals9 *s,uint8_t x){
    int n=s->n;
    s->n=0;
    Match9 curr={full9(p),0};
    for(int k=0;k<=n;k++){
        Match9 next={0};
        if(k<n)next=s->m[k];
        Span9 e=extend9(p,curr.interval,x);
        if(e.l==e.r)break;
        push_interval9(s,e,curr.length+1);
        curr=next;
    }
}
// Emit live suffix classes by disjoint groups of equal longest-common
// suffix. The defining depth is the largest depth in each equal-set run.
// Losing the left edge of the active ring is a forced termination.
// Ties in winner use the smaller byte in the all-depth mode.
typedef void (*Visit9)(void *user,int bank,const Offers *o);
static inline void live_levels9(const uint8_t *ring,uint64_t pos,Visit9 visit,void *context){
    const int t=(pos-1)&(FM_D-1),n=pos<FM_D?(int)pos:FM_D;
    int head[FM_D]={0},next[FM_D],best=0;
    for(int lag=1;lag<n;lag++){
        int j=(t-lag)&(FM_D-1);
        if(ring[t]!=ring[j])continue;
        int d=1;
        while(d<n-lag&&ring[(j-d)&(FM_D-1)]==ring[(t-d)&(FM_D-1)])d++;
        next[lag]=head[d];head[d]=lag;
        if(d>best)best=d;
    }
    Offers a={0};
    for(int d=best;d;d--)if(head[d]){
        a.length=d;
        for(int lag=head[d];lag;lag=next[lag]){
            int y=ring[(t-lag+1)&(FM_D-1)];
            a.count++;a.total++;a.extend[y]++;
            if(a.w[y]++==0)a.distinct++;
            if(a.w[y]>a.w[a.winner]||(a.w[y]==a.w[a.winner]&&y<a.winner))a.winner=y;
        }
        // At most one lag (n-d) can touch the left edge at this depth.
        int stop=pos>=FM_D && head[d]==n-d;
        int old=ring[(t-(n-d)+1)&(FM_D-1)];
        if(stop)a.extend[old]--;
        visit(context,LIVE,&a);
        if(stop)a.extend[old]++;
    }
}
enum Support9 {ABSENT=0, MAXIMUM=1, EVERY=2};
typedef struct {int support[SOURCES9],first;} Scheme9;
static inline void visit9(const Index9 *fm,const Intervals9 *s,
                    const uint8_t *ring,uint64_t pos,Scheme9 scheme,Visit9 fn,void *ctx){
    Offers a;
    for(int stage=0;stage<2;stage++){
        int bank=scheme.first^stage;
        if(scheme.support[bank]==ABSENT)continue;
        if(bank==FROZEN){
            assert(fm && s);
            for(int j=s->n-1;j>=0;j--){
                fm_offers(fm,s->m[j],&a);
                fn(ctx,bank,&a);
                if(scheme.support[bank]==MAXIMUM)break;
            }
        }else if(scheme.support[bank]==MAXIMUM){
            ring_offers(&a,ring,FM_D,pos);
            if(a.count)fn(ctx,bank,&a);
        }else live_levels9(ring,pos,fn,ctx);
    }
}
// A compact sufficient record for one observed transition during fitting.
typedef struct {
    uint32_t total,hit,eligible,wrong;
    uint8_t length,bank,winner,nbyte;
    // Number of distinct labels is stored saturated at 255.
} Level9;
typedef struct {Level9 *items;int n,target;} Recorder9;
static void record9(void *arg,int bank,const Offers *o){
    Recorder9 *r=arg;
    assert(r->n<MAXARGS9 && o->count>0 && o->count==o->total);
    r->items[r->n++]=(Level9){o->count,o->w[r->target],o->extend[r->target],o->w[r->target^0x5a],
        o->length,bank,o->winner,o->distinct>=255?255:o->distinct};
}
// Successor is the deepest class still containing this extension.
// With fixed support it is exactly the class at depth d+1, even when
// represented by a greater depth. Its size equals the number of survivors.
static inline int dest9(const Level9 *a,const Level9 *next,int n){
    if(!a->eligible)return -1;
    for(int j=0;j<n;j++){
        if(next[j].bank==a->bank && next[j].total==a->eligible){
            assert(next[j].length>a->length);return j;
        }
    }
    assert(!"missing successor class");return -1;
}
static inline int fresh9(int length,int winner,int nbyte){
    return 2*(3*bucket9(length)+family9(winner))+(nbyte>1);
}
