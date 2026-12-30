// Exact filtering over all longest-matching previous occurrences.
// The index is separate. Only carry is part of the copy posterior.
#pragma once
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

typedef struct {
    // Sum of nonnegative, shift-invariant weights at maximal length.
    double w[256], extend[256], total;
    int count, length, distinct, winner; // tie break by most recent
} Offers;
static inline void clear_offers(Offers *a) { memset(a,0,sizeof *a); }
static inline void offer(Offers *a, int length, int y, double weight, int extend) {
    assert(length>0 && (unsigned)y<256 && weight>0);
    if(length<a->length) return;
    if(length>a->length){clear_offers(a);a->length=length;}
    a->count++;
    a->distinct+=a->w[y]==0;
    a->total+=weight;
    a->w[y]+=weight;
    if(extend) a->extend[y]+=weight;
    if(a->w[y]>a->w[a->winner]) a->winner=y;
}

// Append-only within a document. Lag one is legal (overlapping copy).
// The prefix belongs to the index. Never query future bytes.
typedef struct {
    uint8_t *text;
    int *link;
    int last[256], n, capacity;
} Prefix;
static inline void prefix_reset(Prefix *p) {
    p->n=0;
    for(int i=0;i<256;i++) p->last[i]=-1;
}
static inline Prefix prefix_new(int capacity) {
    Prefix p={.capacity=capacity,.text=malloc(capacity),.link=malloc((size_t)capacity*sizeof(int))};
    assert(capacity>0 && p.text && p.link);
    prefix_reset(&p);return p;
}
static inline void prefix_free(Prefix *p) {free(p->link);free(p->text);*p=(Prefix){0};}
enum OffsetLaw { FLAT_OFFSET, INV_OFFSET, RECENT_OFFSET };
static inline void prefix_push(Prefix *p,uint8_t b){
    int t=p->n++;
    assert(t<p->capacity);
    p->text[t]=b;p->link[t]=p->last[b];p->last[b]=t;
}
static inline void prefix_offers(const Prefix *p, Offers *a,enum OffsetLaw law) {
    int t=p->n-1;assert(t>=0);
    clear_offers(a);
    for(int j=p->link[t];j>=0 && j+1>=a->length;j=p->link[j]){
        // Earlier endpoints can tie or win only when they agree at this depth.
        if(a->length>1 && p->text[j+1-a->length]!=p->text[t+1-a->length]) continue;
        int l=1;
        while(l<=j && p->text[j-l]==p->text[t-l]) l++;
        if(l<a->length || (law==RECENT_OFFSET && l==a->length)) continue;
        offer(a,l,p->text[j+1],law==INV_OFFSET?1.0/(t-j):1.0,1);
    }
}

static inline int family9(int y) {
    if(y==' '||y=='\n'||y=='\t'||y=='\r')return 0;
    if((y>='a'&&y<='z')||(y>='A'&&y<='Z')||(y>='0'&&y<='9')||y=='_')return 1;
    return 2;
}
static inline int bucket9(int len) {
    return len<=5 ? len-1 : len<=7?5 : len<=11?6 : len<=19?7 : len<=31?8:9;
}
enum { FRESH9=10*2*3, HOLD9=10*3 };
typedef struct { double h[FRESH9],r[HOLD9]; } Rates;
typedef struct { int fresh,hold; } Bucket;
static inline Bucket bucket_for(const Offers *a) {
    if(!a->count)return (Bucket){-1,-1};
    int k=3*bucket9(a->length)+family9(a->winner);
    return (Bucket){2*k+(a->distinct>1),k};
}
typedef struct {double h,r;} Prob9;
static inline Prob9 rates_for(const Rates *rates,Bucket b) {
    if(b.fresh<0)return (Prob9){0,0};
    return (Prob9){rates->h[b.fresh],rates->r[b.hold]};
}
static inline double copy_weight(double carry, double h) {return carry+(1.-carry)*h;}
static inline double agreed(double base, double alt, double weight){return (1.-weight)*base+weight*alt;}

// A pointer at a finite document's last byte cannot survive. Rplus <= R.
static inline double filter9(double *carry, Prob9 rates, double p,double R,double Rplus) {
    assert(p>0 && R>=Rplus && Rplus>=0 && R<=1.+1e-12);
    double w=copy_weight(*carry,rates.h);
    double q=agreed(p,R,w);
    *carry=rates.r*w*Rplus/q;
    assert(isfinite(*carry) && *carry>=0. && *carry<=1.00000001);
    return q;
}
static inline double logistic9(double x) {
    return x>=0?1./(1.+exp(-x)):exp(x)/(1.+exp(x));
}
typedef struct { double carry, log_ratio; } Cursor9;
typedef struct {double w,r,guard;} Prediction9;
static inline Prediction9 read9(const Cursor9 *s,const Rates *rates,const Offers *a) {
    if(!a->count)assert(s->carry==0.);
    Prob9 b=rates_for(rates,bucket_for(a));
    return (Prediction9){copy_weight(s->carry,b.h),b.r,logistic9(s->log_ratio)};
}
static inline double byteprob9(Prediction9 b,const Offers *a,int y,double p,int guarded){
    double R=a->count?a->w[y]/a->total:0.;
    return agreed(p,R,b.w*(guarded?b.guard:1.));
}
static inline double observe9(Cursor9 *s,Prediction9 b,const Offers *a,int y,double p){
    double q=byteprob9(b,a,y,p,0);
    s->carry=a->count?b.r*b.w*(a->extend[y]/a->total)/q:0.;
    s->log_ratio+=log(q/p);
    return q;
}
