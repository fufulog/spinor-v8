// Exact sparse forward-backward algorithm on a sequence of changing
// collections of distinct occurrence sets. No per-origin posteriors.
#pragma once
#include "levels.h"
#include "cursor_fit.h"
#include <omp.h>

typedef struct {
    double hit,eligible,wrong;
    int16_t src,fresh,dest;
} Edge9;
typedef struct {int start,n;} Slice9;
typedef struct {Edge9 *edge;Slice9 times[FM_D];int n;} Example9;
typedef struct {Example9 *example;int rows;} Graph9;
typedef struct {Rates g[SOURCES9];} Param9;
typedef struct {Param9 yes,no;double ll;} Grad9;
typedef struct {double input,weight,reach;} Flow9;
static inline void release9(Graph9 *d){
    for(int i=0;i<d->rows;i++)free(d->example[i].edge);
    free(d->example);*d=(Graph9){0};
}
// Construct the DAG for one observed sequence. Candidate enumeration
// depends on x[0..t] alone. Edges are connected only after the observation.
static Example9 example9(const uint8_t *x,const Index9 *p,Scheme9 plan){
    Example9 e={0};
    Intervals9 s={0};
    Level9 cache[2][MAXARGS9];
    Edge9 *buf=NULL;int capacity=0;
    for(int i=0;i<FM_D;i++){
        if(plan.support[FROZEN])intervals_push9(p,&s,x[i]);
        Recorder9 row={.items=cache[i&1],.target=x[i+1]};
        visit9(p,&s,x,i+1,plan,record9,&row);
        if(e.n+row.n>capacity){
            capacity=2*(e.n+row.n)+128;
            buf=realloc(buf,capacity*sizeof *buf);assert(buf);
        }
        e.times[i]=(Slice9){e.n,row.n};
        for(int j=0;j<row.n;j++){
            const Level9 *v=row.items+j;
            double z=1./v->total;
            buf[e.n++]=(Edge9){v->hit*z,v->eligible*z,v->wrong*z,v->bank,
                                fresh9(v->length,v->winner,v->nbyte),-1};
        }
        if(i){
            Slice9 prev=e.times[i-1];
            for(int j=0;j<prev.n;j++){
                const Level9 *v=&cache[1-(i&1)][j];
                buf[prev.start+j].dest=dest9(v,row.items,row.n);
            }
        }
    }
    if(e.n){e.edge=realloc(buf,e.n*sizeof *buf);assert(e.edge);}
    else free(buf);
    return e;
}
static Graph9 graph9(const uint8_t *x,int n,const Index9 *p,Scheme9 plan){
    Graph9 d={calloc(n,sizeof(Example9)),n};assert(d.example);
    double start=omp_get_wtime();
    long long total=0;int peak=0;
    #pragma omp parallel for schedule(dynamic,4) reduction(+:total) reduction(max:peak)
    for(int i=0;i<n;i++){
        Example9 e=example9(x+(size_t)i*(FM_D+1),p,plan);
        d.example[i]=e;total+=e.n;
        for(int j=0;j<FM_D;j++)if(e.times[j].n>peak)peak=e.times[j].n;
    }
    printf("classes rows=%d avg=%.4f peak=%d sec=%.3f\n",n,(double)total/n/FM_D,peak,omp_get_wtime()-start);
    return d;
}
static double flow9(const Example9 *e,const double *p,const Param9 *param,Flow9 *path,
                    double *pred,double *bad){
    double s[2][MAXARGS9]={{0}},loss=0.;
    double f=1.;
    for(int t=0;t<FM_D;t++){
        Slice9 a=e->times[t];
        double reach=f,q=0.,wrong=0.,keep=0.;
        double *cur=s[t&1],*next=s[1-(t&1)];
        if(t+1<FM_D)memset(next,0,e->times[t+1].n*sizeof(double));
        for(int j=0;j<a.n;j++){
            int i=a.start+j;
            const Edge9 *u=e->edge+i;
            const Rates *r=param->g+u->src;
            double h=r->h[u->fresh],inc=reach*h,w=cur[j]+inc;
            if(path)path[i]=(Flow9){cur[j],w,reach};
            reach*=1.-h;
            q+=w*u->hit;
            if(bad)wrong+=w*u->wrong;
            if(u->dest>=0){
                double z=w*r->r[u->fresh>>1]*u->eligible;
                next[u->dest]+=z;keep+=z;
            }
        }
        q+=reach*p[t];
        if(pred)pred[t]=q;
        if(bad)bad[t]=wrong+reach*p[t];
        assert(q>0 && q<1.0000001 && keep<=q+1e-12);
        f=1.-keep/q;
        if(t+1<FM_D)for(int j=0;j<e->times[t+1].n;j++)next[j]/=q;
        loss-=log(q);
    }
    return loss;
}
// A suffix likelihood conditional on a successful continuation pulls
// back along its exact edge. Several classes may have one destination.
static void backward9(const Example9 *e,const double *p,const Param9 *param,
                      const Flow9 *path,Grad9 *g,double *credit){
    double F=1.,C[2][MAXARGS9];
    for(int t=FM_D-1;t>=0;t--){
        Slice9 a=e->times[t];
        double *out=C[t&1],*next=C[1-(t&1)];
        double base=p[t]*F,rest=base,Z=0;
        double launch[MAXARGS9],skip[MAXARGS9],stay[MAXARGS9],stop[MAXARGS9];
        for(int j=a.n-1;j>=0;j--){
            int i=a.start+j;
            const Edge9 *u=e->edge+i;
            const Rates *r=param->g+u->src;
            double h=r->h[u->fresh],rho=r->r[u->fresh>>1];
            double carry=u->dest>=0?next[u->dest]:1.;
            stay[j]=rho*u->eligible*carry;
            stop[j]=(1.-rho)*u->eligible*F;
            out[j]=stay[j]+stop[j]+(u->hit-u->eligible)*F;
            launch[j]=h*out[j];skip[j]=(1.-h)*rest;
            rest=launch[j]+skip[j];
            Z+=path[i].input*out[j];
        }
        double f=a.n?path[a.start].reach:1.;
        Z+=f*rest;assert(isfinite(Z)&&Z>0.);
        if(credit){
            double w=f;
            if(a.n){
                int last=a.start+a.n-1;
                const Edge9 *v=e->edge+last;
                w=path[last].reach*(1.-param->g[v->src].h[v->fresh]);
            }
            credit[t]=w*base/Z;
            assert(credit[t]>=0 && credit[t]<1.0000001);
        }
        for(int j=0;j<a.n;j++){
            int i=a.start+j;
            const Edge9 *u=e->edge+i;
            Rates *yes=g->yes.g+u->src,*no=g->no.g+u->src;
            const int k=u->fresh;
            double w=path[i].weight/Z,b=path[i].reach/Z;
            yes->h[k]+=b*launch[j];no->h[k]+=b*skip[j];
            if(t+1<FM_D){
                yes->r[k>>1]+=w*stay[j];no->r[k>>1]+=w*stop[j];
            }
            out[j]/=Z;
        }
        F=rest/Z;
    }
}
static void add_counts9(Param9 *a,const Param9 *b){
    for(int k=0;k<SOURCES9;k++){
        for(int j=0;j<FRESH9;j++)a->g[k].h[j]+=b->g[k].h[j];
        for(int j=0;j<HOLD9;j++)a->g[k].r[j]+=b->g[k].r[j];
    }
}
static Param9 fit_graph9(const Graph9 *d,const double *p,int persist){
    enum {SHARDS=16};
    int peak=1;for(int i=0;i<d->rows;i++)if(d->example[i].n>peak)peak=d->example[i].n;
    Flow9 *buf=malloc(sizeof(Flow9)*peak*SHARDS);assert(buf);
    Param9 prior={{prior9(persist),prior9(persist)}},param=prior;
    double prev=-INFINITY,start=omp_get_wtime();
    for(int iter=0;iter<=120;iter++){
        Grad9 shards[SHARDS]={0},g={0};
        #pragma omp parallel for schedule(static)
        for(int j=0;j<SHARDS;j++){
            for(int u=d->rows*j/SHARDS;u<d->rows*(j+1)/SHARDS;u++){
                Flow9 *path=buf+j*peak;
                const double *y=p+(size_t)u*FM_D;
                shards[j].ll-=flow9(d->example+u,y,&param,path,NULL,NULL);
                backward9(d->example+u,y,&param,path,shards+j,NULL);
            }
        }
        for(int j=0;j<SHARDS;j++){
            g.ll+=shards[j].ll;
            add_counts9(&g.yes,&shards[j].yes);add_counts9(&g.no,&shards[j].no);
        }
        double score=g.ll;
        Param9 next=param;
        for(int k=0;k<SOURCES9;k++)for(int m=0;m<=persist;m++){
            double scale=m?2.:10.;
            const double *a=m?param.g[k].r:param.g[k].h,*b=m?prior.g[k].r:prior.g[k].h;
            const double *yes=m?g.yes.g[k].r:g.yes.g[k].h,*no=m?g.no.g[k].r:g.no.g[k].h;
            double *c=m?next.g[k].r:next.g[k].h;
            for(int j=0;j<(m?HOLD9:FRESH9);j++){
                score+=prior_ll(a[j],scale*b[j],scale*(1-b[j]));
                c[j]=(scale*b[j]+yes[j])/(scale+yes[j]+no[j]);
            }
        }
        assert(isfinite(score)&&score>=prev-1e-6);
        if(iter==120 || score-prev<1e-6){
            printf("fit persistent=%d steps=%d bpb=%.9f delta=%.5g sec=%.3f\n",
                 persist,iter,-g.ll/(M_LN2*d->rows*FM_D),score-prev,omp_get_wtime()-start);
            break;
        }
        prev=score;param=next;
    }
    free(buf);return param;
}
