// Online version of the changing-state filter. Prediction and observation
// are deliberately separate. No future label, row graph or teacher force
// enters the read step. One carried number per occupied class; the class
// address is its cardinality within that bank by strict containment.
#pragma once
#include "cascade.h"
typedef struct {double s;uint32_t count,bank;} Carried9;
typedef struct {Carried9 a[MAXARGS9];int n;double odds;} Memory9;
typedef struct {uint32_t next[256];double rate;int bank;} Success9;
typedef struct {
    Success9 edge[MAXARGS9];
    double q[256],remaining;
    int n,taken;
    const Param9 *param;const Memory9 *memory;
} Read9;
static inline void begin_read9(Read9 *buf,const Memory9 *m,const Param9 *r){
    buf->param=r;buf->memory=m;buf->n=buf->taken=0;
    memset(buf->q,0,sizeof buf->q);
    double s=0;
    for(int j=0;j<m->n;j++)s+=m->a[j].s;
    buf->remaining=1.-s;
    assert(buf->remaining>0&&buf->remaining<=1.);
}
static void accumulate9(void *ptr,int bank,const Offers *a){
    Read9 *out=ptr;
    const Memory9 *m=out->memory;
    const Rates *r=out->param->g+bank;
    Bucket b=bucket_for(a);
    double inc=out->remaining*r->h[b.fresh];
    out->remaining*=1.-r->h[b.fresh];
    if(out->taken<m->n){
        Carried9 u=m->a[out->taken];
        if((int)u.bank==bank && (int)u.count==a->count){inc+=u.s;out->taken++;}
    }
    assert(out->n<MAXARGS9);
    Success9 *e=out->edge+out->n++;
    e->bank=bank;
    double w=inc/a->total;
    e->rate=w*r->r[b.hold];
    for(int k=0;k<256;k++){
        out->q[k]+=w*a->w[k];e->next[k]=(uint32_t)a->extend[k];
    }
}
static inline void finish_read9(Read9 *out,const double p[256]){
    assert(out->taken==out->memory->n);
    for(int k=0;k<256;k++)out->q[k]+=out->remaining*p[k];
}
static inline double protected9(const Read9 *out,int y,double p){
    return agreed(p,out->q[y],logistic9(out->memory->odds));
}
static inline void remember9(const Read9 *out,int y,double p,Memory9 *m){
    m->n=0;double q=out->q[y];
    assert(p>0 && q>0);
    for(int i=0;i<out->n;i++){
        const Success9 *e=out->edge+i;
        uint32_t count=e->next[y];if(!count || !e->rate)continue;
        double s=count*e->rate/q;
        Carried9 *u=m->n?m->a+m->n-1:NULL;
        if(u && (int)u->bank==e->bank && u->count==count)u->s+=s;
        else m->a[m->n++]=(Carried9){s,count,e->bank};
    }
    m->odds=out->memory->odds+log(q/p);
}
static inline void forget_bank9(Memory9 *m,int bank){
    int n=0;
    for(int i=0;i<m->n;i++)if((int)m->a[i].bank!=bank)m->a[n++]=m->a[i];
    m->n=n;m->odds=0;
}
