// Batch calibration of a two-state hidden Markov model. The backbone stays
// frozen. Neither the forward pass nor its calibration needs dense logits.
#pragma once
#include "cursor.h"
#include <stdio.h>
typedef struct {
    Bucket b;
    double p, match, extend, corrupt;
} Case9;
typedef struct {
    int rows, width;
    Case9 *a;
} Cases9;
static inline Case9 case9(const Offers *a,int target,double p) {
    Case9 v={.b=bucket_for(a),.p=p};
    if(a->count){
        v.match=a->w[target]/a->total;
        v.extend=a->extend[target]/a->total;
        v.corrupt=a->w[target^0x5a]/a->total;
    }
    return v;
}

static inline Rates prior9(int kind) {
    Rates a={0};
    static const double init[10]={.015,.03,.05,.10,.15,.22,.3,.43,.6,.7};
    for(int j=0;j<FRESH9;j++)
        a.h[j]=kind==2?(j/6>=1?.04:0.):init[j/6]*(j%2?.5:1.);
    for(int j=0;j<HOLD9;j++)a.r[j]=kind==0?0.:kind==2?.92:.5;
    return a;
}
typedef struct {Rates yes,no;double ll;} Counts9;
static inline double prior_ll(double v,double y,double n) {
    return y*log(v)+n*log1p(-v);
}
static void estep9(const Case9 *a,int width,const Rates *f,double *before,Counts9 *out) {
    double c=0;
    for(int i=0;i<width;i++){
        const Case9 *x=a+i;
        before[i]=c;
        if(x->b.fresh<0)assert(c==0);
        double q=filter9(&c,rates_for(f,x->b),x->p,x->match,x->extend);
        out->ll+=log(q);
    }
    // Backward messages, conditional on fresh or still copying on entry.
    double F=1.,C=1.;
    for(int i=width-1;i>=0;i--){
        const Case9 *x=a+i;
        const int j=x->b.fresh,k=x->b.hold;
        if(j<0) {F=1.;C=0.;continue;}
        const double h=f->h[j],r=f->r[k],s=before[i];
        double stay=r*x->extend*C;
        double drop=(1-r)*x->extend*F;
        double terminal=(x->match-x->extend)*F;
        double copy=stay+drop+terminal;
        double ordinary=(1.-h)*x->p*F;
        double fresh=ordinary+h*copy;
        double den=agreed(fresh,copy,s);
        assert(den>0 && isfinite(den));
        double draw=(1.-s)/den,occ=copy_weight(s,h)/den;
        out->yes.h[j]+=draw*h*copy;
        out->no.h[j]+=draw*ordinary;
        out->yes.r[k]+=occ*stay;
        out->no.r[k]+=occ*drop;
        F=fresh/den;C=copy/den;
    }
}
// kind 0 = independent restarts, 1 = persistent. The same restart prior in both.
static Rates fit9(Cases9 data,int kind,int quiet) {
    assert(kind==0||kind==1);
    const int parts=16;
    Rates prior=prior9(kind),cur=prior;
    double *buf=malloc((size_t)parts*data.width*sizeof(double));assert(buf);
    double prev=-INFINITY;
    for(int iter=0;iter<=120;iter++){
        Counts9 partial[16]={0},total={0};
        #pragma omp parallel for schedule(static)
        for(int j=0;j<parts;j++){
            for(int row=data.rows*j/parts;row<data.rows*(j+1)/parts;row++)
                estep9(data.a+(size_t)row*data.width,data.width,&cur,buf+j*data.width,partial+j);
        }
        for(int j=0;j<parts;j++){
            total.ll+=partial[j].ll;
            for(int i=0;i<FRESH9;i++){
                total.yes.h[i]+=partial[j].yes.h[i];total.no.h[i]+=partial[j].no.h[i];
            }
            for(int i=0;i<HOLD9;i++){
                total.yes.r[i]+=partial[j].yes.r[i];total.no.r[i]+=partial[j].no.r[i];
            }
        }
        Rates next=cur;
        double score=total.ll;
        for(int i=0;i<FRESH9;i++){
            double y=10.*prior.h[i],n=10.-y;
            score+=prior_ll(cur.h[i],y,n);
            next.h[i]=(y+total.yes.h[i])/(y+n+total.yes.h[i]+total.no.h[i]);
        }
        if(kind)for(int i=0;i<HOLD9;i++){
            double y=2.*prior.r[i],n=2.-y;
            score+=prior_ll(cur.r[i],y,n);
            next.r[i]=(y+total.yes.r[i])/(y+n+total.yes.r[i]+total.no.r[i]);
        }
        assert(isfinite(score) && score>=prev-1e-6);
        if(score-prev<1e-6 || iter==120){
            if(!quiet)printf("em carry=%d steps=%d train=%.8f last_loglik_gain=%.4g\n",
                    kind,iter,-total.ll/(log(2.)*data.width*data.rows),score-prev);
            break;
        }
        cur=next;prev=score;
    }
    free(buf);
    return cur;
}
enum Scores9 {PARENT,RAW,RESTART,PERSIST,GUARD,WRONG9,PROTECT,NO_CARRY,NSCORES9};
static const char *const col9[NSCORES9]={"parent","fixed","restart","persist","guard","wrong","wrong_guard","cut"};
static inline void score9(const Case9 *a, int width, const Rates *single,const Rates *keep,
                          double out[NSCORES9]) {
    Rates fixed=prior9(2);
    double v=0,w=0,logit=0,bad=0;
    double L[NSCORES9]={0};
    for(int i=0;i<width;i++){
        const Case9 *x=a+i;
        Prob9 u=rates_for(keep,x->b);
        const double p=x->p,g=copy_weight(w,u.h);
        if(x->b.fresh<0)assert(w==0 && v==0);
        double q=filter9(&w,u,p,x->match,x->extend);
        // Corrupt only the offered output. The history and causal internal
        // posterior see the original byte so the unguarded activation is matched.
        double z=agreed(p,x->corrupt,g);
        double set[NSCORES9]={p,filter9(&v,rates_for(&fixed,x->b),p,x->match,x->extend),
            agreed(p,x->match,rates_for(single,x->b).h),q,
            agreed(p,q,logistic9(logit)),z,agreed(p,z,logistic9(bad)),agreed(p,x->match,u.h)};
        for(int k=0;k<NSCORES9;k++){
            assert(set[k]>0 && set[k]<1.0000001);
            L[k]-=log2(set[k]);
        }
        logit+=log(q/p);bad+=log(z/p);
        assert(L[GUARD]<=fmin(L[PARENT],L[PERSIST])+1.0000001);
        assert(L[PROTECT]<=fmin(L[PARENT],L[WRONG9])+1.0000001);
    }
    for(int k=0;k<NSCORES9;k++)out[k]=L[k]/width;
}
