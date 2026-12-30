// Frozen-backbone corrections for one or two proposed continuation bytes.
// Conditional log loss has an exact covariance Hessian, even for shared labels.
#pragma once
#include "associative.h"
#include "transport.h"
#include <omp.h>
#define NF 24
#include "newton.h"
enum { LEGACY12, INDEX12, LIVE12, EXTERNAL12, JOINT24, ROUTES, PART7=32 };
static const char *route_name[]={"legacy","index","live","external","joint"};
typedef struct {
    double u[2],logbase;
    float f[2][CHANNELS];
    uint8_t hit[2],exists[2],same;
} Site7;
typedef struct {
    int dim,n;
    int sample; // if nonzero, deterministic stride for quick numerical probes
    double penalty;
    const Site7 *sites;
} RouteData;
typedef struct {
    char key[8];
    int w,version;
    double g;
    double coef[ROUTES][NF];
} Gates7;
static inline double logrest(const float *z,int a,int b){
    double mx=-INFINITY;
    for(int j=0;j<256;j++)if(j!=a&&j!=b&&z[j]>mx)mx=z[j];
    double sum=0;
    for(int j=0;j<256;j++)if(j!=a&&j!=b)sum+=exp(z[j]-mx);
    return mx+log(sum);
}
static inline double prior_odds(const float *z,const double *p,int y){
    if(y<0)return 0;
    if(p[y]>0&&p[y]<.99999)return log(p[y])-log1p(-p[y]);
    return z[y]-logrest(z,y,-1);
}
static inline void make_site(Site7 *s,const Match *a,const Match *b,const float *z,
                             const double *p,int y,int buckets){
    *s=(Site7){0};int c=a?a->y:-1,d=b?b->y:-1;
    if(c<0&&d<0)return;
    s->exists[0]=c>=0;s->exists[1]=d>=0;s->same=c>=0&&c==d;
    s->hit[0]=c==y;s->hit[1]=d==y;
    double pc=c>=0?p[c]:0,pd=d>=0&&!s->same?p[d]:0;
    double rem=1-(pc+pd);
    if(rem>1e-5&&(c<0||pc>0)&&(d<0||s->same||pd>0)){
        s->logbase=-log(rem);
        if(c>=0)s->u[0]=log(pc)+s->logbase;
        if(d>=0&&!s->same)s->u[1]=log(pd)+s->logbase;
    }else{
        double rest=logrest(z,c,d);
        if(c>=0){s->u[0]=z[c]-rest;s->logbase=softp8(s->u[0]);}
        if(d>=0&&!s->same){s->u[1]=z[d]-rest;s->logbase=lplus(s->logbase,s->u[1]);}
    }
    if(c>=0){
        if(buckets)s->f[0][match_bucket(a)]=log1pf(a->span);
        else features12(a,prior_odds(z,p,c),s->f[0]);
    }
    if(d>=0)features12(b,prior_odds(z,p,d),s->f[1]);
}
// When both experts propose the same label, model one joint increment.
// Zi are the unnormalized logits relative to the complement's log-sum-exp.
static inline double route_loss(const Site7 *a,const double *w,Objective *o){
    int e0=a->exists[0],e1=a->exists[1],same=a->same;
    if(!(e0||e1))return 0;
    double d0=0,d1=0;
    for(int i=0;i<12;i++)d0+=a->f[0][i]*w[i];
    if(e1)for(int i=0;i<12;i++)d1+=a->f[1][i]*w[i+12];
    double l0=e0?a->u[0]+d0+(same?d1:0):-INFINITY;
    double l1=e1&&!same?a->u[1]+d1:-INFINITY;
    double m=fmax(0,fmax(l0,l1));
    double p0=e0?exp(l0-m):0,p1=e1&&!same?exp(l1-m):0;
    double z=exp(-m)+p0+p1,delta=m+log(z)-a->logbase-a->hit[0]*d0-a->hit[1]*d1;
    if(!o)return delta;
    p0/=z;p1=same?p0:p1/z;
    double cross=same?p0*(1-p0):-p0*p1;
    for(int r=0;r<=e1;r++){
        if(!a->exists[r])continue;
        double p=r?p1:p0,v=p*(1-p),g=p-a->hit[r];
        for(int j=0;j<12;j++){
            double f=a->f[r][j];if(f==0)continue;
            int idx=12*r+j;
            o->g[idx]+=f*g;
            if(r)for(int k=0;k<12;k++)o->H[idx][k]+=f*cross*a->f[0][k];
            for(int k=0;k<=j;k++)o->H[idx][12*r+k]+=f*v*a->f[r][k];
        }
    }
    return delta;
}
static void route_objective(const void *ptr,const double *w,Objective *o,int deriv){
    const RouteData *r=ptr;Objective partial[PART7]={0};
    #pragma omp parallel for schedule(dynamic,1)
    for(int block=0;block<PART7;block++){
        Objective *p=partial+block;
        for(int j=r->n*block/PART7;j<r->n*(block+1)/PART7;j++){
            const Site7 *s=r->sites+(r->sample?(size_t)j*r->sample:(size_t)j);
            p->nll+=route_loss(s,w,deriv?p:NULL);
        }
    }
    for(int i=0;i<PART7;i++)append_objective(o,partial+i);
    finalize(o,w,r->n,r->dim,deriv,r->penalty);
}
static void verify_route(const RouteData *input){
    RouteData r=*input;
    r.sample=r.n/2048;r.n=2048;
    double w[NF];for(int k=0;k<NF;k++)w[k]=.013*(k-10);
    Objective base={0};route_objective(&r,w,&base,1);
    double me=0,mh=0;
    for(int i=0;i<r.dim;i++){
        Objective hi={0},lo={0};double t=w[i],eps=1e-5;
        w[i]=t+eps;route_objective(&r,w,&hi,1);
        w[i]=t-eps;route_objective(&r,w,&lo,1);w[i]=t;
        me=fmax(me,fabs((hi.nll-lo.nll)/(2*eps)-base.g[i]));
        for(int j=0;j<r.dim;j++){
            double H=i>=j?base.H[i][j]:base.H[j][i];
            mh=fmax(mh,fabs((hi.g[j]-lo.g[j])/(2*eps)-H));
        }
    }
    assert(me<1e-7&&mh<1e-7);
    printf("  gradient abs %.3g hessian abs %.3g\n",me,mh);
}
