// Small double-precision convex fits with deterministic, fixed-order reductions.
// To reuse, define NF and a callback computing mean loss and its moments.
#pragma once
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <assert.h>
#ifndef NF
#define NF 10
#endif
typedef struct {double nll,g[NF],H[NF][NF];} Objective;
typedef void (*CostFn)(const void *,const double *,Objective *,int);
static void append_objective(Objective *dst,const Objective *src){
    dst->nll+=src->nll;
    for(int i=0;i<NF;i++){
        dst->g[i]+=src->g[i];
        for(int j=0;j<=i;j++)dst->H[i][j]+=src->H[i][j];
    }
}
static void finalize(Objective *o,const double *v,int n,int dim,int derivatives,double penalty){
    double scale=1.0/n;
    o->nll*=scale;
    for(int i=0;i<dim;i++){
        o->nll+=.5*penalty*v[i]*v[i];
        if(derivatives){
            o->g[i]=o->g[i]*scale+penalty*v[i];
            for(int j=0;j<=i;j++)o->H[i][j]*=scale;
            o->H[i][i]+=penalty;
        }
    }
}
static void newton_step(const Objective *o,int dim,double delta[NF]){
    double l[NF][NF]={{0}};
    for(int i=0;i<dim;i++){
        for(int j=0;j<=i;j++){
            double d=o->H[i][j];
            for(int k=0;k<j;k++)d-=l[i][k]*l[j][k];
            if(j==i){assert(d>0);l[i][j]=sqrt(d);}
            else l[i][j]=d/l[j][j];
        }
        double r=-o->g[i];for(int k=0;k<i;k++)r-=l[i][k]*delta[k];
        delta[i]=r/l[i][i];
    }
    for(int i=dim-1;i>=0;i--){
        double r=delta[i];for(int k=i+1;k<dim;k++)r-=l[k][i]*delta[k];
        delta[i]=r/l[i][i];
    }
}
static double convex_fit(CostFn cost,const void *data,int dim,double params[NF],const char *tag){
    assert(dim<=NF&&dim>0);
    double last=INFINITY;
    for(int it=0;it<32;it++){
        Objective o={0};cost(data,params,&o,1);
        double worst=0,dec=0,delta[NF]={0};
        assert(isfinite(o.nll));
        for(int j=0;j<dim;j++){
            assert(isfinite(o.g[j]));
            worst=fmax(worst,fabs(o.g[j]));
        }
        if(worst<1e-8){
            printf("  fit %s steps=%d regularized_nats=%.9f maxgrad=%.3g\n",tag,it,o.nll,worst);
            return o.nll;
        }
        newton_step(&o,dim,delta);
        for(int j=0;j<dim;j++)dec-=o.g[j]*delta[j];
        assert(isfinite(dec)&&dec>0&&o.nll<=last+1e-11);
        last=o.nll;
        if(dec<1e-14&&worst<1e-6){
            printf("  fit %s steps=%d regularized_nats=%.9f maxgrad=%.3g decrement=%.3g\n",tag,it,o.nll,worst,dec);
            return o.nll;
        }
        int moved=0;
        for(double s=1;s>=1./65536;s*=.5){
            Objective trial={0};double test[NF]={0};
            for(int j=0;j<dim;j++)test[j]=params[j]+s*delta[j];
            cost(data,test,&trial,0);
            if(isfinite(trial.nll)&&trial.nll<=o.nll-1e-4*s*dec+1e-13){
                memcpy(params,test,dim*sizeof(double));moved=1;break;
            }
        }
        assert(moved);
    }
    fprintf(stderr,"convergence failure %s\n",tag);abort();
}
