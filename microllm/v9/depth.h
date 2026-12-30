// Exact per-location change of basis. After observing y, the next
// cardinalities give all eligible counts for free. A depth can shift to
// at most one new class. Overlapping images sum in this coordinate.
#pragma once
#include "cascade.h"
#include "hot.h"
typedef struct {
    double coeff[SOURCES9][FM_D+1];
    double observed,odds;
} Depth9;
typedef struct {
    Depth9 next;
    double q[256];
    double carrier[SOURCES9][FM_D+1];
    double rest,guard;
    const Param9 *rates;
} DepthRead9;
typedef struct {
    int head[FM_D],link[FM_D],count[FM_D];
    int peak;
} Ranked9;
static inline void live_ranks9(Ranked9 *r,const uint8_t *ring,uint64_t pos,Lags9 *lags){
    const int t=(pos-1)&(FM_D-1),n=pos<FM_D?(int)pos:FM_D;
    memset(r->head,0,sizeof r->head);r->peak=0;
    if(lags)lag_update9(lags,ring,pos);
    int sizes[FM_D]={0};
    for(int lag=1;lag<n;lag++){
        int j=(t-lag)&(FM_D-1);
        if(ring[t]!=ring[j])continue;
        int d=lags?lags->d[lag]:1;
        if(!lags)while(d<n-lag&&ring[(j-d)&(FM_D-1)]==ring[(t-d)&(FM_D-1)])d++;
        r->link[lag]=r->head[d];r->head[d]=lag;
        sizes[d]++;if(d>r->peak)r->peak=d;
    }
    int nseen=0;
    for(int d=r->peak;d>=1;d--)if(r->head[d])r->count[d]=(nseen+=sizes[d]);
}
static inline double retrieve9(const Depth9 *s,int bank,int d,int lower,int count){
    double mass=0;
    // Map previous d-1 to current d, allowing a collapsed run of depths.
    for(int k=lower;k<d;k++)mass+=s->coeff[bank][k];
    return mass*count/(s->observed?s->observed:1.);
}
static inline int below9(const Ranked9 *r,int d){
    do d--;while(d>0 && !r->head[d]);return d;
}
static inline void carry_depth9(DepthRead9 *buf,const Depth9 *s,const Ranked9 *l,
                                  const Intervals9 *b,Scheme9 mode){
    double used=0.;
    if(mode.support[LIVE]){
        int d=l->peak;
        while(d){
            int low=mode.support[LIVE]==EVERY?below9(l,d):0;
            double a=retrieve9(s,LIVE,d,low,l->count[d]);
            buf->carrier[LIVE][d]=a;used+=a;d=low;
        }
    }
    if(mode.support[FROZEN]){
        for(int i=b->n-1;i>=0;i--){
            Match9 a=b->m[i];
            int low=i&&mode.support[FROZEN]==EVERY?b->m[i-1].length:0;
            double w=retrieve9(s,FROZEN,a.length,low,a.interval.r-a.interval.l);
            buf->carrier[FROZEN][a.length]=w;used+=w;
            if(mode.support[FROZEN]==MAXIMUM)break;
        }
    }
    assert(used>=0&&used<1.);
    buf->rest=1.-used;
}
static inline double write_depth9(DepthRead9 *o,int bank,int d,int size,int leading,int distinct){
    int k=fresh9(d,leading,distinct);
    const Rates *r=o->rates->g+bank;
    double hid=o->carrier[bank][d];
    double w=(hid+o->rest*r->h[k])/size;
    o->rest*=1.-r->h[k];
    o->next.coeff[bank][d]=w*r->r[k>>1];
    return w;
}
static inline void live_read9(DepthRead9 *o,const uint8_t *ring,uint64_t pos,const Ranked9 *r,int mode){
    int n=0,best=0;
    uint8_t hit[256]={0},labels[FM_D];
    int t=(pos-1)&(FM_D-1);
    for(int d=r->peak;d;d--)if(r->head[d]){
        if(mode==MAXIMUM){
            // Reference keeps the first winner in the original ascending
            // lag order. Reverse the linked list to preserve it.
            uint8_t lag[FM_D];int m=0;
            for(int j=r->head[d];j;j=r->link[j])lag[m++]=j;
            while(m){
                int y=ring[(t-lag[--m]+1)&(FM_D-1)];
                if(!hit[y]++)labels[n++]=y;
                if(hit[y]>hit[best])best=y;
            }
        }else{
            for(int j=r->head[d];j;j=r->link[j]){
                int y=ring[(t-j+1)&(FM_D-1)];
                if(!hit[y]++)labels[n++]=y;
                if(hit[y]>hit[best] || (hit[y]==hit[best]&&y<best))best=y;
            }
        }
        double w=write_depth9(o,LIVE,d,r->count[d],best,n);
        for(int j=0;j<n;j++){
            int y=labels[j];o->q[y]+=w*hit[y];
        }
        if(mode==MAXIMUM)break;
    }
}
static inline void bank_read9(DepthRead9 *o,const Index9 *p,const Intervals9 *s,int mode,const Hot9 *memo){
    for(int j=s->n-1;j>=0;j--){
        Match9 m=s->m[j];uint32_t l=m.interval.l,r=m.interval.r;
        const HotRow9 *hot=hot_find9(memo,m.interval);
        if(hot){
            double w=write_depth9(o,FROZEN,m.length,r-l,hot->winner,hot->n);
            if(hot->n<=32){
                for(int i=0;i<hot->n;i++){int y=hot->label[i];o->q[y]+=w*hot->count[y];}
            }else{
                for(int i=0;i<256;i++)o->q[i]+=w*hot->count[i];
            }
        }else if(r-l<=32){
            uint8_t hist[256]={0},labels[32];
            int n=0,win=0,have=0;uint32_t next=0;
            for(uint32_t i=l;i<r;i++){
                int y=p->b[i];
                if(!y){
                    if(!have){next=rank9(p,i,0);have=1;}
                    y=p->tail[next++];
                }
                if(!hist[y]++)labels[n++]=y;
                if(hist[y]>hist[win]||(hist[y]==hist[win]&&y<win))win=y;
            }
            double w=write_depth9(o,FROZEN,m.length,r-l,win,n);
            for(int i=0;i<n;i++){int y=labels[i];o->q[y]+=w*hist[y];}
        }else{
            Offers a;fm_offers(p,m,&a);
            double w=write_depth9(o,FROZEN,m.length,a.count,a.winner,a.distinct);
            for(int i=0;i<256;i++)o->q[i]+=w*a.w[i];
        }
        if(mode==MAXIMUM)break;
    }
}
static inline void depth_read9(DepthRead9 *out,const Depth9 *s,const Param9 *r,Scheme9 plan,
                         const Index9 *p,const Intervals9 *bank,const uint8_t *ring,uint64_t pos,
                         const double parent[256],Lags9 *lags,const Hot9 *memo){
    assert(pos);
    Ranked9 live={.peak=0};
    if(plan.support[LIVE])live_ranks9(&live,ring,pos,lags);
    out->rates=r;
    out->guard=logistic9(s->odds);
    memset(out->q,0,sizeof out->q);
    memset(out->next.coeff,0,sizeof out->next.coeff);
    carry_depth9(out,s,&live,bank,plan);
    for(int k=0;k<SOURCES9;k++){
        const int b=plan.first^k;
        if(!plan.support[b])continue;
        if(b==LIVE)live_read9(out,ring,pos,&live,plan.support[b]);
        else bank_read9(out,p,bank,plan.support[b],memo);
    }
    for(int i=0;i<256;i++)out->q[i]+=out->rest*parent[i];
}
static inline void depth_observe9(Depth9 *s,DepthRead9 *out,int y,double parent){
    double q=out->q[y];assert(q>0 && parent>0);
    out->next.observed=q;
    out->next.odds=s->odds+log(q/parent);
    *s=out->next;
}
static inline void depth_forget9(Depth9 *s,int bank){
    memset(s->coeff[bank],0,sizeof s->coeff[bank]);
    s->odds=0.;
}
