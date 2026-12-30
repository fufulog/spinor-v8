// Discriminative calibration with all 256 counterfactual targets. No reference
// to the future byte or any quantity computed from it in this translation.
#pragma once
#include "history_stream.h"
#include "tangent.h"
typedef struct {
    int peak,nearest,all,far,slot;
    double contribution;
} CueT7;
typedef struct {
    CueT7 c[256];Dictionary9 *dict;
    const Read7 *read;
    double left;
    int k;
} MomentT7;
static void collect_t7(void *arg,int bank,const HistorySet7 *h){
    MomentT7 *m=arg;const Read7 *r=m->read;
    const Slot7 *u=r->set+m->k++;
    assert(u->bank==bank&&h->n==u->count&&h->depth==u->depth);
    int j=fresh7(h);
    const Rates *g=r->control->g+bank;
    double w=m->left*g->h[j]+u->carry;
    m->left*=1-g->h[j];
    double l=log1p(h->depth)/4.,n=log(h->n)/5.;
    double div=log(h->diversity)/3.,rho=g->r[j>>1];
    for(int y=0;y<256;y++)if(h->count[y]){
        CueT7 *a=m->c+y;
        double *b=m->dict->v[a->slot].x;
        double vote=(double)h->count[y]/h->n;
        double c=w*vote;
        a->contribution+=c;
        b[6]+=u->carry*vote;
        b[7]+=c*l;
        b[8]+=c*n;
        b[9]+=c*vote;
        b[10]+=c*div;
        b[11]+=c*(y==h->winner);
        b[12]+=c*rho;
        b[13]+=c*((double)h->added/h->n);
    }
}
// For a stream with small active support, all other symbols constitute one
// atom. The logits of those symbols are untouched.
static inline void dictionary7(Dictionary9 *d,const Read7 *r,const Present7 *orig,Design7 spec,
                               const double *p){
    d->n=0;d->rest=0.;
    MomentT7 m={.dict=d,.read=r,.left=1.};
    int first=-1,second=-1;
    for(int i=0;i<orig->n;i++){
        const Origin7 *v=orig->rows+i;
        if(!spec.active[spec.united?NEAR7:v->lag>T7])continue;
        int y=v->label;CueT7 *s=m.c+y;
        if(!s->all){
            s->peak=v->depth;s->nearest=v->lag;s->slot=d->n;
            d->labels[d->n]=y;d->v[d->n++]=(TermT9){.p=r->raw[y]};
            if(first<0)first=y;
            else if(second<0)second=y;
        }
        s->all++;s->far+=v->lag>T7;
        if(s->nearest>(int)v->lag)s->nearest=v->lag;
    }
    if(!d->n){d->rest=1.;return;}
    for(int i=0;i<r->n;i++)m.left-=r->set[i].carry;
    feed7(orig,spec,collect_t7,&m);assert(m.k==r->n);
    assert(fabs(m.left-r->left)<1e-12);
    double entropy=0;
    int top=0;
    for(int y=0;y<256;y++){
        if(!m.c[y].all)d->rest+=r->raw[y];
        if(p[y]>p[top])top=y;
        entropy-=p[y]*log(p[y]);
    }
    double confidence=-log(fmax(1.-p[top],1.e-10))/4.;
    for(int i=0;i<d->n;i++){
        int y=d->labels[i];
        CueT7 *s=m.c+y;
        double c=s->contribution,alpha=c/r->raw[y],*f=d->v[i].x;
        assert(fabs(r->raw[y]-m.left*p[y]-c)<2e-12);
        f[0]=log1p(c/(m.left*p[y]));
        f[1]=alpha;
        f[2]=alpha*log(p[y])/4.;
        f[3]=alpha*confidence;
        f[4]=alpha*entropy/2.;
        f[5]=alpha*(top==y);
        for(int j=6;j<14;j++)f[j]/=r->raw[y];
        // Physical span and lag relative to the KV radius. Which occurrences
        // are outside KV is a property of a candidate, not of the target.
        int rival=y==first?second:first;
        double a=log1p(s->peak)/4.;
        double b=rival<0?0.:log1p(m.c[rival].peak)/4.;
        double lag=log1p(s->nearest)/8.,far=(double)s->far/s->all;
        f[14]=alpha*a;
        f[15]=alpha*(a-b);
        f[16]=alpha*lag;
        f[17]=alpha*far;
        f[18]=alpha*(s->nearest>T7);
        f[19]=f[18]*a;
        f[20]=alpha*(family9(y)==0);
        f[21]=alpha*(family9(y)==1);
        f[22]=f[6]*(top==y);
        f[23]=f[6]*log(p[y])/4.;
    }
}
static inline double check_terms7(const Dictionary9 *dict,const Read7 *r,const double *p){
    double q[256],beta[TAN9]={-1},err=0.;
    publish_t9(q,r->raw,dict,beta,1);
    for(int y=0;y<256;y++)err=fmax(err,fabs(q[y]-p[y]));
    beta[0]=0.;publish_t9(q,r->raw,dict,beta,1);
    for(int y=0;y<256;y++)err=fmax(err,fabs(q[y]-r->raw[y]));
    return err;
}
