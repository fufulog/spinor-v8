#include "phase.h"
#include <assert.h>
#include <math.h>
#include <string.h>

static inline void project(PKey *o,int dim,const float *r,const float *i) {
    // First half of the fixed unitary map (a,b) -> (a+i*b,a-i*b)/sqrt(2).
    // The common positive factor cannot change a quadrant.
    for(unsigned j=0;j<P_COMPLEX;j++) {
        float u=r[j],v=i[j];
        if(dim==2*P_COMPLEX) {u-=i[j+P_COMPLEX];v+=r[j+P_COMPLEX];}
        assert(isfinite(u) && isfinite(v));
        o->r[j/64]|=(uint64_t)(u>=0)<<(j%64);
        o->i[j/64]|=(uint64_t)(v>=0)<<(j%64);
    }
}
void phase_encode(PState *o,int dim,const float *ar,const float *ai,
                  const float *br,const float *bi,const float *logits) {
    assert(dim==P_COMPLEX || dim==P_COMPLEX*2);
    memset(o,0,sizeof *o);
    project(&o->mid,dim,ar,ai);project(&o->top,dim,br,bi);
    for(int j=0;j<P_CHOICES;j++) o->lp[j]=-INFINITY;
    for(int j=0;j<256;j++) {
        float z=logits[j];assert(isfinite(z));
        int k=P_CHOICES-1;
        if(z<=o->lp[k]) continue;
        while(k && z>o->lp[k-1]) {
            o->lp[k]=o->lp[k-1];o->choice[k]=o->choice[k-1];k--;
        }
        o->lp[k]=z;o->choice[k]=(uint8_t)j;
    }
    double sum=0,sq=0,ent=0,peak=o->lp[0];
    for(unsigned j=0;j<256;j++) {
        double x=logits[j]-peak,e=exp(x);
        sum+=e;sq+=e*e;ent-=e*x;
    }
    double logz=log(sum);
    o->entropy=(float)(ent/sum+logz);o->collision=(float)(sq/(sum*sum));
    for(int j=0;j<P_CHOICES;j++) o->lp[j]=(float)(o->lp[j]-peak-logz);
}
