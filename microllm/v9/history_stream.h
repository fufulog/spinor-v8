// Streaming copy layer, independent of the model supplying its probabilities.
// Only nonempty classes are recorded. No per-candidate probability state.
// The current implementation rejects inputs above the stated research cap.
#pragma once
#include "history.h"
#include "longgraph.h"
typedef struct {int depth,bank;double per;} Hold7;
typedef struct {Hold7 active[MAXSET7];int n;double likelihood,odds;} State7;
typedef struct {int depth,count,bank;double carry;} Slot7;
typedef struct {
    Slot7 set[MAXSET7];int n,step;
    const Param9 *control;
    double raw[256],left;
    State7 *state;
} Read7;
static void size7(void *arg,int bank,const HistorySet7 *h){
    Read7 *r=arg;assert(r->n<MAXSET7);
    r->set[r->n++]=(Slot7){h->depth,h->n,bank,0.};
}
static void emit7(void *arg,int bank,const HistorySet7 *h){
    Read7 *r=arg;
    assert(r->step<r->n);
    Slot7 *c=r->set+r->step;assert(c->bank==bank&&c->depth==h->depth);
    const Rates *g=r->control->g+bank;
    int k=fresh7(h);
    double hazard=g->h[k];
    double m=(c->carry+r->left*hazard)/h->n;
    r->left*=1.-hazard;
    r->state->active[r->step++]=(Hold7){h->depth,bank,m*g->r[k>>1]};
    for(int y=0;y<256;y++)r->raw[y]+=m*h->count[y];
}
static inline void history_read7(Read7 *r,State7 *s,const Param9 *control,const Present7 *p,
                                  Design7 spec,const double *parent,double *guarded){
    r->n=r->step=0;r->control=control;r->state=s;r->left=1.;
    memset(r->raw,0,sizeof r->raw);
    feed7(p,spec,size7,r);
    // The two lists are ordered first by bank and then by decreasing depth.
    // The preceding depth d shifts to d+1. The latter can be strictly below
    // its new representative when extension merges distinct supports.
    for(int b=0;b<2;b++){
        int j=0;while(j<s->n&&s->active[j].bank!=b)j++;
        for(int k=0;k<r->n;k++)if(r->set[k].bank==b){
            Slot7 *z=r->set+k;
            int lower=k+1<r->n&&r->set[k+1].bank==b?r->set[k+1].depth:0;
            double u=0;
            while(j<s->n&&s->active[j].bank==b&&s->active[j].depth+1>lower){
                if(s->active[j].depth+1<=z->depth)u+=s->active[j].per;
                j++;
            }
            z->carry=u>0?z->count*u/s->likelihood:0.;
            r->left-=z->carry;
        }
    }
    assert(r->left>0.&&r->left<=1.);
    feed7(p,spec,emit7,r);assert(r->step==r->n);
    s->n=r->n;
    double m=logistic9(s->odds);
    for(int j=0;j<256;j++){
        r->raw[j]+=r->left*parent[j];
        guarded[j]=agreed(parent[j],r->raw[j],m);
    }
}
static inline void history_write7(State7 *s,const Read7 *r,int y,double parent){
    double p=r->raw[y];assert(p>0&&parent>0);
    s->likelihood=p;s->odds+=log(p/parent);
}
