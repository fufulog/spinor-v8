// Reuse the original branch functions without changing archived sources.
#include "decode.h"
#define correction d_correction
#define record d_record
#include "../daughter/daughter.c"
#undef correction
#undef record
#include "../written/machine.c"
#include "../written/corpus.c"
#include <float.h>
#include <assert.h>

typedef struct {
    const Decoder *d;
    double parent[512],*out;
    float peak,penalty;
    uint8_t penalize[256];
    Best best;
    View view;
    Read read;
    PRead field;
    CStat source[8];
} Search;

// Rounding the same way at both the leaf and the bound preserves byte
// order for float ties. The repetition penalty only reduces the score.
static inline float upper(const Search *s,double p) {
    return (float)(log(fmax(p,1e-300))+s->best.shift);
}
static void visit(Search *s,unsigned node,unsigned k,double mass,
                  const CRange *ranges,unsigned n) {
    if(!s->out && upper(s,mass)<s->peak) return;
    if(k==8) {
        unsigned y=node-256;
        float z=upper(s,mass);
        if(s->out) s->out[y]=mass;
        for(unsigned j=0;j<s->penalize[y];j++)
            z=z>0?z/s->penalty:z*s->penalty;
        if(z>s->peak || (z==s->peak && y<s->best.byte)) {
            s->peak=z;s->best.byte=y;s->best.mass=mass;
        }
        return;
    }
    const Decoder *d=s->d;
    s->best.nodes++;
    float parent=(float)log(s->parent[2*node+1]/s->parent[2*node]);
    Tape t;
    Odds f=features(d->dm,&s->view,node,k,parent,s->parent[node]/s->parent[1],&t);
    double z=f.prior+d_correction(d->d,&t);
    CRange child[2][C_ORDERS];
    unsigned size[2]={0};
    if(d->w) {
        if(d->corpus) branches(d->corpus,d->cs,ranges,n,k,child[0],child[1],size,size+1,s->source+k);
        Input u;
        z=(float)z;
        z+=correction(d->w,&d->wm->s,&s->read,node,k,parent,z,&u);
    }
    if(d->loop) {
        LInput x;
        z=(float)z;
        z+=loop_node(d->loop,d->q,&s->field,node,k,z,&x);
    }
    // Each conditional multiplier is in [0,1]. Descendant bytes cannot
    // beat the current prefix mass. Explore the larger child first.
    unsigned i=z>0;
    visit(s,2*node+i,k+1,mass*sigmoid(i?z:-z),child[i],size[i]);
    i^=1;
    visit(s,2*node+i,k+1,mass*sigmoid(i?z:-z),child[i],size[i]);
}
Best decode(const Decoder *d,const float logits[256],const uint8_t *gen,
            int count,float penalty,double out[256]) {
    Search s;
    s.d=d;s.out=out;s.penalty=penalty;s.peak=-FLT_MAX;
    s.best=(Best){0};
    memset(s.penalize,0,sizeof s.penalize);
    if(penalty>1.001f && count>=8) {
        int n=count<96?count:96;
        for(int k=1;k<=n-4;k++) {
            int j=count-k;
            if(j>=4 && !memcmp(gen+j-4,gen+count-4,4)) s.penalize[gen[j]]++;
        }
    }
    masses(logits,s.parent);
    float peak=logits[0];double norm=0;
    for(unsigned j=1;j<256;j++) peak=fmaxf(peak,logits[j]);
    for(unsigned j=0;j<256;j++) norm+=s.parent[256+j];
    s.best.shift=peak+log(norm);
    view_init(d->dm,&s.view,1);
    if(!d->d->copy){s.view.weight=0;s.view.cp=(CopyPrediction){0};}
    if(d->w) {
        assert(d->corpus || !(d->w->flags&(W_SOURCE|W_FIXED)));
        lookup(d->w,d->wm,d->corpus?s.source:NULL,&s.read);
    }
    if(d->loop && d->loop->mask>L_COMPLETE) {
        assert(d->phase);
        field_prepare(d->phase,d->loop->rounds,d->loop->mask>>L_H,&s.field);
    }
    visit(&s,1,0,1.,d->cs?d->cs->range:NULL,d->cs?d->cs->size:0);
    return s.best;
}
