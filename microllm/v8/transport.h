// Standalone normalized readout. Bits are reported positive for log loss.
// Here 'log ratio' always means log(new probability / original probability).
#pragma once
#include "memory.h"
#ifndef M_LN2
#define M_LN2 0.69314718055994530942
#endif
typedef struct {
    int n;
    float target;
    float b[PM_MAX];
    double p[PM_MAX];
} Example;
static inline double lplus(double a,double b){
    return a>=b?a+log1p(exp(b-a)):b+log1p(exp(a-b));
}
static inline double softp8(double v){
    return v>0?v+log1p(exp(-v)):log1p(exp(v));
}
// Baseline log loss from original logits. Keep probabilities in double.
static inline double distribution(const float *z,int y,double *p){
    float mx=z[0];
    for(int i=1;i<256;i++)if(z[i]>mx)mx=z[i];
    double sum=0;
    for(int i=0;i<256;i++){p[i]=exp((double)z[i]-mx);sum+=p[i];}
    double scale=1/sum;
    for(int i=0;i<256;i++)p[i]*=scale;
    return (double)mx-z[y]+log(sum);
}
static inline void make_example(Example *e,const Correction *c,const double *p,int y,int mask){
    e->target=0;e->n=c->n;
    for(int i=0;i<c->n;i++){
        int v=c->index[i]^mask;e->b[i]=c->boost[i];e->p[i]=p[v];
        if(v==y)e->target=c->boost[i];
    }
}
static inline double advantage(const Example *e,double g){
    double r=0;
    for(int j=0;j<e->n;j++)r+=e->p[j]*expm1(g*e->b[j]);
    return g*e->target-log1p(r);
}
static inline double prior_nll(const Program *p,const Correction *c,const Example *e,int y){
    return -log(p->prior[y])-c->logA-e->target;
}
// A complete sequential model of the unmodified and modified distributions.
// Its caller must provide L only from labels strictly before this prediction.
static inline double mix_ratio(double L,double adv){
    return L>=0?lplus(-L,adv)-softp8(-L):softp8(L+adv)-softp8(L);
}
static inline double update_mix(double *log_odds,double adv){
    double r=mix_ratio(*log_odds,adv);*log_odds+=adv;return r;
}
typedef struct { double gain,grad,hess;int iterations; } Fit;
static inline Fit calibrate(const Example *data,size_t n){
    // Convex one-dimensional fit on [0,2]. Newton inside a maintained bracket.
    double lo=0,hi=2,g=0;
    for(int it=0;it<36;it++){
        double grad=0,hess=0;
        for(size_t t=0;t<n;t++){
            const Example *e=data+t;
            double z=1,u=0,v=0;
            for(int j=0;j<e->n;j++){
                double a=e->b[j],w=e->p[j]*exp(g*a);
                z+=w-e->p[j];u+=w*a;v+=w*a*a;
            }
            grad+=u/z-e->target;hess+=v/z-(u/z)*(u/z);
        }
        grad/=n;hess/=n;
        assert(isfinite(grad+hess)&&hess>=-1e-10);
        if(fabs(grad)<1e-9||(g==0&&grad>=0)||(g==2&&grad<=0)||hi-lo<1e-8)
            return (Fit){g,grad,hess,it+1};
        if(grad<0)lo=g;else hi=g;
        double next=g-grad/fmax(hess,1e-15);
        if(it==0&&next>=hi)g=hi;
        else g=next>lo&&next<hi?next:(lo+hi)/2;
    }
    fprintf(stderr,"calibration did not converge\n");abort();
}
