// Decompose the original program into additive, order-specific innovations.
#pragma once
#include "compiled.h"
typedef struct {
    const Program *p;
    double logq0[256];
    double (*inc)[4]; // nonnegative log increments indexed like the source table
    double cap[8];
} Lift;
typedef struct {
    int n;
    uint8_t y[PM_MAX];double v[PM_MAX][PM_ORDER];
} Sparse;
static Lift lift(const Program *p){
    Lift a={.p=p};
    a.inc=calloc((size_t)p->buckets*PM_WAYS,sizeof *a.inc);assert(a.inc);
    for(int y=0;y<256;y++)a.logq0[y]=log(p->prior[y]);
    for(size_t slot=0;slot<(size_t)p->buckets*PM_WAYS;slot++){
        const Row8 *r=p->row+slot;
        if(!r->key)continue;
        int d=(63-__builtin_clzll(r->key))/8;
        for(int i=0;i<4;i++)if(r->mass[i]){
            int y=r->label[i];double q=p->prior[y];uint64_t mask=0;
            for(int j=0;j<d;j++){
                mask=(mask<<8)|255;const Row8 *s=plookup(p,r->key&mask);if(!s)continue;
                int z=256,m=0;
                for(int k=0;k<4;k++){z-=s->mass[k];if(s->label[k]==y)m+=s->mass[k];}
                q=(z*q+m)/256;
            }
            int z=256;for(int k=0;k<4;k++)z-=r->mass[k];
            a.inc[slot][i]=log1p(r->mass[i]/(z*q));
            a.cap[d]=fmax(a.cap[d],a.inc[slot][i]);
        }
    }
    return a;
}
static void sparse_features(const Lift *a,uint64_t h,Sparse *s){
    const Program *p=a->p;s->n=0;
    uint64_t mask=0;
    for(int d=0;d<8;d++){
        mask=(mask<<8)|255;
        uint64_t k=h&mask;
        if(!(k>>(8*d)))break;
        const Row8 *r=plookup(p,k);
        if(!r)continue;
        for(int j=0;j<4;j++)if(r->mass[j]){
            int i=0;while(i<s->n&&s->y[i]!=r->label[j])i++;
            if(i==s->n){s->y[i]=r->label[j];memset(s->v[i],0,sizeof s->v[i]);s->n++;}
            s->v[i][d]=a->inc[r-p->row][j];
        }
    }
}
static Compiled *quantize_lift(const Lift *a,const double theta[10]){
    const Program *p=a->p;
    size_t bytes=psize(p->buckets);
    Compiled *c=calloc(1,bytes);assert(c);
    memcpy(c->magic,"READ8v1",8);c->buckets=p->buckets;c->rows=p->rows;
    c->bound_version=1;c->tau=1+theta[0];
    for(int j=0;j<256;j++)c->bias[j]=theta[1]*a->logq0[j];
    for(int d=0;d<8;d++)c->scale[d]=(float)(a->cap[d]*theta[2+d]/255);
    for(size_t i=0;i<(size_t)c->buckets*PM_WAYS;i++){
        const Row8 *r=p->row+i;
        if(!r->key)continue;
        int d=(63-__builtin_clzll(r->key))/8;
        c->row[i]=*r;
        for(int j=0;j<4;j++){
            int q=(int)lrint(255*a->inc[i][j]/a->cap[d]);
            assert(q>=0&&q<=255);
            c->row[i].mass[j]=q;
        }
    }
    assert(valid_compiled(c,bytes));return c;
}
