// File-conditioned V7 addon. One immutable bank, one live block. All scoring
// routines receive exactly the visible prefix and the current raw logits.
// W=4096 and the same <=64 KiB prefix as the calibration protocol.
#pragma once
#define main archived_repo_main
#include "repo_memory.c"
#undef main
#include "shared7.h"
typedef struct {
    double live[12],file[26];
    Rates rates;
} Reader7;
_Static_assert(sizeof(Reader7)==1024,"exact one-KiB little-endian reader");

typedef struct {
    Working live;
    double file_odds;
    Cursor9 extra;
} ReaderState;
typedef struct {
    Offers offers;
    Prediction9 pred;
    double a[256],b[256],base[256];
} ReaderTmp;
static int valid_reader7(const Reader7 *r){
    for(int j=0;j<12;j++)if(!isfinite(r->live[j]) || fabs(r->live[j])>32.)return 0;
    for(int j=0;j<26;j++)if(!isfinite(r->file[j]) || fabs(r->file[j])>32.)return 0;
    for(int j=0;j<FRESH9;j++)if(!(r->rates.h[j]>0 && r->rates.h[j]<1))return 0;
    for(int j=0;j<HOLD9;j++)if(!(r->rates.r[j]>0 && r->rates.r[j]<1))return 0;
    return 1;
}
static int load_reader7(Reader7 *r,const char *path){
    FILE *f=fopen(path,"rb");if(!f)return 0;
    Reader7 tmp;
    int ok=fread(&tmp,1,sizeof tmp,f)==sizeof tmp && fgetc(f)==EOF &&
           !ferror(f) && valid_reader7(&tmp);
    if(fclose(f)||!ok)return 0;
    *r=tmp;return 1;
}
static inline void reset_reader7(ReaderState *s){
    working_reset(&s->live);
    s->file_odds=0.;s->extra=(Cursor9){0};
}
static inline void tilt7(double *q,const double *p,int y,double u,int z,double v){
    memcpy(q,p,256*sizeof(double));
    if(y>=0)q[y]*=exp(u);
    if(z>=0)q[z]*=exp(v);
    double total=0;
    for(int j=0;j<256;j++)total+=q[j];
    assert(total>0 && isfinite(total));
    for(int j=0;j<256;j++)q[j]/=total;
}
// Call once with b_t. Score, draw or otherwise consume the result, then
// reveal the actual successor to write_reader7. Even the old guarded reader
// learns its mixture weight only after that reveal.
static inline void predict_reader7(const Reader7 *r,ReaderState *s,const Bank64 *bank,
                                   uint8_t current,const float z[256],ReaderTmp *tmp,double q[256]) {
    assert(s->live.used<T7);
    working_observe(&s->live,current);
    const int n=s->live.used;
    const uint8_t *end=s->live.mem.text+n-1;
    Match a=working_query(&s->live,end,n,0), b=b64_query(bank,end,n,n);
    double p[256];distribution(z,0,p);
    double o=prior_odds3(z,p,a.y);
    float feat[14];feat14(&b,prior_odds3(z,p,b.y),4096,feat);
    double d=0.;for(int j=0;j<14;j++)d+=feat[j]*r->file[12+j];
    tilt7(tmp->a,p,a.y,vote12(&a,o,r->live),-1,0.);
    tilt7(tmp->b,p,a.y,vote12(&a,o,r->file),b.y,d);
    shared7_offers(bank,&s->live,&tmp->offers);
    tmp->pred=read9(&s->extra,&r->rates,&tmp->offers);
    const double mix=logistic9(s->file_odds);
    for(int j=0;j<256;j++){
        tmp->base[j]=agreed(tmp->a[j],tmp->b[j],mix);
        q[j]=byteprob9(tmp->pred,&tmp->offers,j,tmp->base[j],1);
    }
}
static inline void write_reader7(ReaderState *s,const ReaderTmp *tmp,int y){
    assert((unsigned)y<256);
    s->file_odds+=log(tmp->b[y]/tmp->a[y]);
    observe9(&s->extra,tmp->pred,&tmp->offers,y,tmp->base[y]);
}
