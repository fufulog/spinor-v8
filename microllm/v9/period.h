// One-step KL projection onto a periodic-window exit condition.
// The shadow belief always consumes the actual emitted label.
#pragma once
#include "hot.h"
typedef struct {int period,repeat,exit,changed;} Exit9;
static inline int full_period9(const Lags9 *lags,uint64_t pos,int width){
    if(!width || pos<(uint64_t)width)return 0;
    for(int i=1;i<=width/2;i++)if(lags->d[i]>=width-i)return i;
    return 0;
}
static inline int best_other9(const double *q,int skip){
    int b=skip==0;
    for(int j=0;j<256;j++)if(j!=skip&&q[j]>q[b])b=j;
    return b;
}
static inline Exit9 project9(const Lags9 *lags,const uint8_t *ring,uint64_t pos,int width,double *q){
    int d=full_period9(lags,pos,width);
    if(!d)return (Exit9){0,-1,-1,0};
    int a=ring[(pos-d)&(FM_D-1)],b=best_other9(q,a);
    if(q[b]>q[a])return (Exit9){d,a,b,0};
    double half=.5*(q[a]+q[b]);
    q[a]=q[b]=half;
    return (Exit9){d,a,b,1};
}
typedef struct {int d;double survival;} Duration9;
static inline int median_decode9(const Lags9 *lag,const uint8_t *ring,uint64_t pos,const double *q,
                                    Duration9 *s){
    int best=best_other9(q,-1);
    int d=s->d;
    if(!d || lag->d[d]<d){
        d=0;
        for(int i=1;i<=FM_D/2;i++)if(lag->d[i]>=i){d=i;break;}
        s->survival=1.;
    }
    if(!d){s->d=0;return best;}
    int a=ring[(pos-d)&(FM_D-1)];
    if(best!=a){s->d=0;return best;}
    s->survival*=q[a];
    if(s->survival>=.5){s->d=d;return best;}
    s->d=0;
    return best_other9(q,a);
}
