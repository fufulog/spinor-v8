// Exact sparse multinomial calibration of a frozen filter's tangent features.
// The complete normalizer is included. Labels only enter training after the
// active dictionary has been constructed for the entire current alphabet.
#pragma once
#include <assert.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#ifndef NF
#define NF 40
#endif
#include "newton.h"
#include "cursor.h"
enum {TAN9=24, SHARDS_T9=16};
_Static_assert(TAN9<=NF,"tangent dimension");
typedef struct {double p,x[TAN9];} TermT9;
typedef struct {int n;uint8_t labels[256];TermT9 v[256];double rest;} Dictionary9;
typedef struct {double other,logp,logr;int at,n,hit;} PointT9;
typedef struct {PointT9 *point;TermT9 *v;int n,cap;} DocT9;
typedef struct {DocT9 *doc;int rows,width,dim;double penalty;} FitT9;
// The label-indexed scores outside the dictionary remain proportional to r.
static inline double inner_t9(const double *x,const double *y,int n){
    double z=0.;for(int i=0;i<n;i++)z+=x[i]*y[i];return z;
}
static inline double normalize_t9(const TermT9 *v,int n,double rest,const double *b,
                                 int dim,double mass[256],double inc[256]){
    double peak=0.;
    for(int j=0;j<n;j++){
        double d=inner_t9(v[j].x,b,dim);
        if(d>peak)peak=d;
        inc[j]=d;
    }
    double sum=rest*exp(-peak);
    for(int j=0;j<n;j++){
        mass[j]=v[j].p*exp(inc[j]-peak);
        sum+=mass[j];
    }
    assert(sum>0&&isfinite(sum));
    for(int j=0;j<n;j++)mass[j]/=sum;
    return log(sum)+peak;
}
static inline double publish_t9(double out[256],const double raw[256],const Dictionary9 *a,
                                 const double *b,int dim){
    double q[256],offset[256];
    double lse=normalize_t9(a->v,a->n,a->rest,b,dim,q,offset),scale=exp(-lse);
    for(int y=0;y<256;y++)out[y]=raw[y]*scale;
    for(int j=0;j<a->n;j++)out[a->labels[j]]=q[j];
    return lse;
}
static inline void save_terms9(DocT9 *doc,int t,const Dictionary9 *a,int target,double p,double r){
    assert(p>0&&r>0);
    if(!doc->v||doc->n+a->n>doc->cap){
        doc->cap=(doc->n+a->n)*5/4+256;
        doc->v=realloc(doc->v,doc->cap*sizeof(TermT9));assert(doc->v);
    }
    PointT9 *e=doc->point+t;
    *e=(PointT9){a->rest,log(p),log(r),doc->n,a->n,-1};
    memcpy(doc->v+doc->n,a->v,a->n*sizeof(TermT9));
    for(int j=0;j<a->n;j++)if(a->labels[j]==target)e->hit=j;
    doc->n+=a->n;
}
static inline void release_t9(FitT9 *d){
    for(int j=0;j<d->rows;j++){free(d->doc[j].v);free(d->doc[j].point);}
    free(d->doc);*d=(FitT9){0};
}

// Add exact first and second derivatives of one grouped softmax log loss.
static inline void one_t9(Objective *o,const TermT9 *v,const PointT9 *a,
                          const double *coef,int dim,int deriv){
    if(!a->n){o->nll-=a->logr;return;}
    double q[256],d[256];
    double logz=normalize_t9(v,a->n,a->other,coef,dim,q,d);
    o->nll+=logz-a->logr-(a->hit>=0?d[a->hit]:0.);
    if(!deriv)return;
    double mean[TAN9]={0};
    for(int j=0;j<a->n;j++){
        const double *x=v[j].x;
        for(int k=0;k<dim;k++){
            double r=q[j]*x[k];mean[k]+=r;
            #pragma omp simd
            for(int i=0;i<=k;i++)o->H[k][i]+=r*x[i];
        }
    }
    for(int k=0;k<dim;k++){
        o->g[k]+=mean[k]-(a->hit>=0?v[a->hit].x[k]:0.);
        #pragma omp simd
        for(int i=0;i<=k;i++)o->H[k][i]-=mean[k]*mean[i];
    }
}
static void cost_t9(const void *arg,const double *params,Objective *out,int deriv){
    const FitT9 *d=arg;
    Objective z[SHARDS_T9]={0};
    #pragma omp parallel for schedule(static)
    for(int k=0;k<SHARDS_T9;k++)for(int row=k;row<d->rows;row+=SHARDS_T9){
        const DocT9 *u=d->doc+row;
        for(int t=0;t<d->width;t++){
            const PointT9 *a=u->point+t;
            one_t9(z+k,u->v+a->at,a,params,d->dim,deriv);
        }
    }
    for(int j=0;j<SHARDS_T9;j++)append_objective(out,z+j);
    finalize(out,params,d->rows*d->width,d->dim,deriv,d->penalty);
}
static inline void gradient_t9(FitT9 *data){
    // Cost only for a few independent examples. Full mixed coordinates.
    FitT9 d=*data;if(d.rows>3)d.rows=3;
    if(d.width>128)d.width=128;
    d.dim=TAN9;
    double u[NF]={0};
    for(int j=0;j<d.dim;j++)u[j]=.08*sin((j+1)*1.2);
    const double eps=2.e-5;
    Objective o={0};cost_t9(&d,u,&o,1);
    double dg=0,dh=0;
    for(int j=0;j<d.dim;j++){
        double a=u[j];
        Objective m={0},p={0};u[j]=a-eps;cost_t9(&d,u,&m,1);
        u[j]=a+eps;cost_t9(&d,u,&p,1);u[j]=a;
        dg=fmax(dg,fabs((p.nll-m.nll)/2/eps-o.g[j]));
        for(int i=j;i<d.dim;i++)dh=fmax(dh,fabs((p.g[i]-m.g[i])/2/eps-o.H[i][j]));
    }
    printf("tangent derivatives dim=%d grad=%.4g Hess=%.4g\n",d.dim,dg,dh);
    assert(dg<3e-7&&dh<3e-7);
}
typedef struct {int dim,version;double b[TAN9];} Tangent9;
static void fit_t9(FitT9 *d,const int *widths,int n,const char *path){
    gradient_t9(d);
    FILE *f=fopen(path,"wb");assert(f);
    double coef[NF]={0};
    for(int j=0;j<n;j++){
        double t=omp_get_wtime();
        Tangent9 r={.dim=widths[j],.version=1};d->dim=r.dim;
        convex_fit(cost_t9,d,r.dim,coef,"tangent");
        memcpy(r.b,coef,r.dim*sizeof(double));
        assert(fwrite(&r,sizeof r,1,f)==1);
        printf("dim=%d sec=%.3f tilt=%.5g\n",r.dim,omp_get_wtime()-t,1.+r.b[0]);
    }
    assert(!fclose(f));
}
static void read_t9(const char *path,Tangent9 *r,int n){
    FILE *f=fopen(path,"rb");assert(f&&fread(r,sizeof *r,n,f)==(size_t)n&&fgetc(f)==EOF&&!fclose(f));
    for(int k=0;k<n;k++){
        assert(r[k].dim>=1&&r[k].dim<=TAN9&&r[k].version==1);
        for(int j=0;j<TAN9;j++)assert(isfinite(r[k].b[j]));
    }
}
// Cumulative sequence guard. The two independent experts have never seen
// the label at the time the mixing probability is formed.
static inline double protect_t9(double *z,double p,double q){
    double m=logistic9(*z);
    *z+=log(q/p);
    return agreed(p,q,m);
}
static void score_t9(const FitT9 *d,const Tangent9 *rates,int count,const char *path){
    FILE *f=fopen(path,"w");assert(f);
    fputs("window,parent,internal,guard",f);
    assert(count>0&&count<=10);
    for(int j=0;j<count;j++){
        int k=rates[j].dim;
        fprintf(f,",t%d,g%d,h%d",k,k,k);
    }
    fputc('\n',f);
    double avg[36]={0};int n=3+3*count;
    for(int i=0;i<d->rows;i++){
        const DocT9 *u=d->doc+i;
        double z[36]={0},b[36]={0};
        for(int j=0;j<d->width;j++){
            const PointT9 *a=u->point+j;
            double p=exp(a->logp),r=exp(a->logr);
            b[0]-=a->logp;b[1]-=a->logr;b[2]-=log(protect_t9(z,p,r));
            for(int k=0;k<count;k++){
                const Tangent9 *g=rates+k;
                double mass[256],inc[256];
                double lse=normalize_t9(u->v+a->at,a->n,a->other,g->b,g->dim,mass,inc);
                double q=exp(a->logr+(a->hit>=0?inc[a->hit]:0.)-lse);
                assert(q>0&&q<1.0000001);
                int m=3+3*k;
                b[m]-=log(q);
                b[m+1]-=log(protect_t9(z+m+1,p,q));
                b[m+2]-=log(protect_t9(z+m+2,r,q));
                assert(b[m+1]<=fmin(b[m],b[0])+M_LN2+1e-7);
                assert(b[m+2]<=fmin(b[m],b[1])+M_LN2+1e-7);
            }
        }
        fprintf(f,"%d",i);
        for(int j=0;j<n;j++){
            double cost=b[j]/(d->width*M_LN2);avg[j]+=cost/d->rows;
            fprintf(f,",%.12f",cost);
        }
        fputc('\n',f);
    }
    assert(!fclose(f));
    printf("%s parent=%.8f internal=%.8f guard=%.8f",path,avg[0],avg[1],avg[2]);
    for(int k=0;k<count;k++)printf(" t%d=%.8f g=%.8f h=%.8f",rates[k].dim,avg[3+3*k],avg[4+3*k],avg[5+3*k]);
    puts("");
}
