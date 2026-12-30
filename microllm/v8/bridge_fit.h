#pragma once
#include "lift.h"
#include "transport.h"
#include <omp.h>
#define NF 10
#include "newton.h"
enum { BOTH10=0, ONLY_TEMP_PRIOR=1, ONLY_ROWS=2, PARTS=32 };
typedef struct {int length,rows;const uint8_t *x;const float *z;} Panel;
typedef struct {Panel panel;const Lift *a;int mode;} Exposure;
typedef struct {double both[10],cal[10],rows[10];} Bridges;
static double transform(const Sparse *s,int i,const double theta[10]){
    double b=0;for(int j=0;j<8;j++)b+=theta[j+2]*s->v[i][j];
    return b;
}
// Exact Hessian is the model covariance of sufficient statistics per position.
// Temperature and log unigram use two dense features. The other eight are sparse.
static inline void observe_bridge(const float *z,int y,const Sparse *s,const double *lq,
                                 const double *v,Objective *o,int deriv,int mode){
    double scores[256],mu[NF]={0},raw[NF][NF]={{0}};
    for(int j=0;j<256;j++)scores[j]=(1+v[0])*z[j]+v[1]*lq[j];
    for(int k=0;k<s->n;k++)scores[s->y[k]]+=transform(s,k,v);
    double mx=scores[0];for(int j=1;j<256;j++)if(scores[j]>mx)mx=scores[j];
    double nll=mx-scores[y],Z=0;
    double a0=0,a1=0,a00=0,a10=0,a11=0;
    if(deriv&&mode!=ONLY_ROWS){
        for(int j=0;j<256;j++){
            double p=exp(scores[j]-mx),u=z[j],b=lq[j];scores[j]=p;Z+=p;
            a0+=p*u;a1+=p*b;a00+=p*u*u;a10+=p*u*b;a11+=p*b*b;
        }
        mu[0]=a0;mu[1]=a1;raw[0][0]=a00;raw[1][0]=a10;raw[1][1]=a11;
        o->g[0]-=z[y];o->g[1]-=lq[y];
    }else{
        for(int j=0;j<256;j++){scores[j]=exp(scores[j]-mx);Z+=scores[j];}
    }
    o->nll+=nll+log(Z);
    if(!deriv)return;
    for(int k=0;k<s->n;k++){
        int label=s->y[k];double prob=scores[label];
        for(int i=2;i<NF;i++){
            double f=s->v[k][i-2];if(f==0)continue;
            double w=prob*f;mu[i]+=w;
            if(label==y)o->g[i]-=f;
            if(mode!=ONLY_ROWS){raw[i][0]+=w*z[label];raw[i][1]+=w*lq[label];}
            for(int j=2;j<=i;j++)raw[i][j]+=w*s->v[k][j-2];
        }
    }
    const double inv=1/Z;
    int dim=mode==ONLY_TEMP_PRIOR?2:10;
    for(int i=0;i<dim;i++){
        mu[i]*=inv;o->g[i]+=mu[i];
        for(int j=0;j<=i;j++)o->H[i][j]+=raw[i][j]*inv-mu[i]*mu[j];
    }
}
static void bridge_objective(const void *ctx,const double *v,Objective *out,int derivatives){
    const Exposure *c=ctx;
    const Panel *a=&c->panel;int mode=c->mode;
    Objective partial[PARTS]={0};
    #pragma omp parallel for schedule(dynamic,1)
    for(int part=0;part<PARTS;part++){
        Objective *o=partial+part;
        Sparse s={0};
        for(int j=a->rows*part/PARTS;j<a->rows*(part+1)/PARTS;j++){
            uint64_t h=0;const uint8_t *x=a->x+j*(a->length+1);
            for(int t=0;t<a->length;t++){
                h=push8(h,x[t]);
                if(mode!=ONLY_TEMP_PRIOR)sparse_features(c->a,h,&s);
                observe_bridge(a->z+((size_t)j*a->length+t)*256,x[t+1],&s,c->a->logq0,v,o,derivatives,mode);
            }
        }
    }
    for(int i=0;i<PARTS;i++)append_objective(out,partial+i);
    finalize(out,v,a->rows*a->length,mode==ONLY_TEMP_PRIOR?2:10,derivatives,.0001);
}
static void check_bridge(Panel panel,const Lift *a){
    panel.rows=panel.rows>4?4:panel.rows;
    Exposure c={panel,a,BOTH10};Objective o={0};
    double v[NF]={.1,.05,.1,.2,.3,.4,.5,.6,.7,.8};
    bridge_objective(&c,v,&o,1);
    double maxg=0,maxh=0;
    for(int k=0;k<NF;k++){
        Objective hi={0},lo={0};
        const double orig=v[k],eps=1e-5;
        v[k]=orig+eps;bridge_objective(&c,v,&hi,1);
        v[k]=orig-eps;bridge_objective(&c,v,&lo,1);v[k]=orig;
        maxg=fmax(maxg,fabs((hi.nll-lo.nll)/(2*eps)-o.g[k]));
        for(int j=0;j<NF;j++){
            double h=(j>=k?o.H[j][k]:o.H[k][j]);
            maxh=fmax(maxh,fabs((hi.g[j]-lo.g[j])/(2*eps)-h));
        }
    }
    assert(maxg<1e-6&&maxh<1e-6);
    printf("  gradient abs %.3g hessian abs %.3g\n",maxg,maxh);
}
static Bridges fit_bridges(Panel panel,const Lift *a){
    check_bridge(panel,a);
    Exposure c={panel,a,ONLY_TEMP_PRIOR};
    Bridges b={0};
    convex_fit(bridge_objective,&c,2,b.cal,"calibration");
    c.mode=ONLY_ROWS;convex_fit(bridge_objective,&c,10,b.rows,"order");
    // Warm-start from the eight fitted gains. Always refit all coefficients.
    memcpy(b.both,b.rows,sizeof b.both);c.mode=BOTH10;
    convex_fit(bridge_objective,&c,10,b.both,"complete");
    return b;
}
static void write_bridges(const char *prefix,const Bridges *b,const Lift *a){
    const double *pars[]={b->cal,b->rows,b->both};
    const char *tags[]={"cal","rows","both"};
    char path[512];snprintf(path,sizeof path,"%s.gates.csv",prefix);
    FILE *f=fopen(path,"wx");assert(f);
    fputs("mode,delta_temperature,log_prior,b1,b2,b3,b4,b5,b6,b7,b8\n",f);
    for(int i=0;i<3;i++){
        fprintf(f,"%s",tags[i]);
        for(int j=0;j<10;j++)fprintf(f,",%.17g",pars[i][j]);
        fputs("\n",f);
    }
    assert(!fclose(f));
    Compiled *c=quantize_lift(a,b->both);
    snprintf(path,sizeof path,"%s.read8",prefix);
    f=fopen(path,"wbx");assert(f&&fwrite(c,1,psize(c->buckets),f)==psize(c->buckets)&&!fclose(f));
    Compiled *r=load_compiled(path);assert(!memcmp(c,r,psize(c->buckets)));
    free(r);free(c);
}
