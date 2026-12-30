// Four-byte-indexed exact occurrence sets spanning the live/file boundary.
// For a fixed lag k, label y and depth d at t, surviving origins have lag
// k and depth d+1 at t+1. Split by lag, never by physical index location.
#pragma once
#include "reader7.h"
#include "levels.h"
typedef struct {int first,united,maximum;int active[2];} Design7;
enum {NEAR7=0,FAR7=1,ORIGINS7=RM_H+T7,MAXSET7=4096};
static inline Design7 design7(const char *key){
    if(!strcmp(key,"far"))return (Design7){FAR7,0,0,{1,1}};
    if(!strcmp(key,"near"))return (Design7){NEAR7,0,0,{1,1}};
    if(!strcmp(key,"united"))return (Design7){NEAR7,1,0,{1,0}};
    if(!strcmp(key,"max"))return (Design7){FAR7,0,1,{1,1}};
    if(!strcmp(key,"recent"))return (Design7){NEAR7,0,0,{1,0}};
    if(!strcmp(key,"older"))return (Design7){FAR7,0,0,{0,1}};
    fprintf(stderr,"unknown history scheme %s\n",key);exit(2);
}
typedef struct {uint32_t depth,lag;uint8_t label;} Origin7;
typedef struct {int n;Origin7 rows[ORIGINS7];} Present7;
static inline int cmp7(const void *i,const void *j){
    const Origin7 *a=i,*b=j;
    return a->depth!=b->depth?(int)b->depth-(int)a->depth:(int)a->lag-(int)b->lag;
}
static inline void locate7(const Bank64 *a,const Working *b,int t,int j,Present7 *out){
    assert(j<t&&t<(int)(a->used+b->used));
    if(j<3)return;
    int d=0;
    while(d<=j&&both_byte(a,b,j-d)==both_byte(a,b,t-d))d++;
    if(d>=4){
        assert(out->n<ORIGINS7);
        out->rows[out->n++]=(Origin7){d,t-j,both_byte(a,b,j+1)};
    }
}
static inline void find7(const Bank64 *a,const Working *b,Present7 *out){
    assert(a->used<=RM_H&&b->used>=1&&b->used<=T7);
    int start=a->used,t=start+(int)b->used-1;
    out->n=0;
    if(t<4)return;
    uint8_t q=both_byte(a,b,t-3),r=both_byte(a,b,t-2),s=both_byte(a,b,t-1),v=both_byte(a,b,t);
    uint32_t ptr=b->mem.head[slot4(q,r,s,v)];
    while(ptr>=4){
        assert(ptr<b->used&&ptr<HISTORY);
        locate7(a,b,t,start+(int)ptr-1,out);
        uint32_t dif=b->mem.previous[ptr-1];if(!dif)break;
        assert(dif<ptr);ptr-=dif;
    }
    int hi=t-1<start+2?t-1:start+2;
    for(int j=hi;j>=start-1&&j>=3;j--)locate7(a,b,t,j,out);
    ptr=a->head[b64_slot(q,r,s,v)];
    while(ptr>=4){
        assert(ptr<a->used&&ptr<RM_H);
        locate7(a,b,t,(int)ptr-1,out);
        uint32_t dif=a->prev[ptr-1];if(!dif)break;
        assert(dif<ptr);ptr-=dif;
    }
    if(out->n>=2)qsort(out->rows,out->n,sizeof(Origin7),cmp7);
}
typedef struct {
    int count[256],n,diversity,winner,depth,nearest;
    int min_lag,max_lag,added;
} HistorySet7;
typedef void (*SetFn7)(void *,int,const HistorySet7 *);
static inline void feed7(const Present7 *a,Design7 spec,SetFn7 fn,void *dst){
    for(int stage=0;stage<2;stage++){
        int g=spec.first^stage;if(!spec.active[g])continue;
        HistorySet7 u={.min_lag=ORIGINS7};
        for(int i=0;i<a->n;i++){
            const Origin7 *v=a->rows+i;
            if(!spec.united&&((v->lag>T7)!=g))continue;
            if(u.n&&u.depth!=(int)v->depth){
                fn(dst,g,&u);u.added=0;
                if(spec.maximum){u.n=0;break;}
            }
            int y=v->label,k=v->lag;
            if(!u.n)u.nearest=k;
            u.n++;u.depth=v->depth;u.added++;
            if(!u.count[y]++)u.diversity++;
            if(u.count[y]>u.count[u.winner]||
                  (u.count[y]==u.count[u.winner]&&y<u.winner))u.winner=y;
            if(u.min_lag>k)u.min_lag=k;
            if(u.max_lag<k)u.max_lag=k;
        }
        if(u.n)fn(dst,g,&u);
    }
}
static inline int fresh7(const HistorySet7 *a){return fresh9(a->depth,a->winner,a->diversity);}
