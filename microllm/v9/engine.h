// Cold or warm, single-stream, batch one. Separate one immutable binding per
// model + static bank from document state. No generated code is run.
#pragma once
#include "parent.h"
#include "depth.h"
#define COMPARE9_LIB
#include "compare.c"
#include <errno.h>
typedef struct {
    Parent9 parent;int pack;
    Engine85 base;
    Scheme9 plan;Param9 control;
    Index9 bank;Hot9 *hot;
} Binding9;
typedef struct {Engine85 e;Intervals9 history;Depth9 belief;Lags9 lags;} Stream9;
typedef struct {DepthRead9 cursor;double p[256],q[256];} Frame9;
static inline void load_control9(Param9 *r,const char *path,int persistent){
    FILE *f=fopen(path,"rb");if(!f){perror(path);exit(2);}
    assert(!fseek(f,0,SEEK_END));long n=ftell(f);rewind(f);
    if(n==(long)(2*sizeof *r)){
        assert(!fseek(f,persistent?(long)sizeof *r:0,SEEK_SET));
    }else if(n!=(long)sizeof *r){fprintf(stderr,"unexpected controller size\n");exit(2);}
    assert(fread(r,sizeof *r,1,f)==1);fclose(f);
    for(int b=0;b<SOURCES9;b++){
        for(int j=0;j<FRESH9;j++)assert(r->g[b].h[j]>=0 && r->g[b].h[j]<1);
        for(int j=0;j<HOLD9;j++)assert(r->g[b].r[j]>=0 && r->g[b].r[j]<1);
    }
}
static void paths9(char *root,size_t cap,const char *id,int packed,const char *design,int n){
    snprintf(root,cap,"runs/v9/scores/graph_%s_%d_%s_%s",design,n,packed?"pack":"bare",id);
}
static void bind9(Binding9 *b,const char *id,int packed,const char *design,const char *archive,
                  const char *control,int persist){
    *b=(Binding9){0};
    b->parent=identify9(id);b->pack=packed;open9(&b->base,&b->parent,packed);
    // The old audit engine kept a duplicate untransposed reference array.
    free(b->base.p_base);b->base.p_base=NULL;
    free_vstream(b->base.s);b->base.s=NULL;
    b->plan=design9(design);
    if(b->plan.support[FROZEN] && !fm_load(&b->bank,archive)){
        fprintf(stderr,"invalid archive %s\n",archive);exit(2);
    }
    if(b->plan.support[FROZEN])b->hot=hot_compile9(&b->bank);
    load_control9(&b->control,control,persist);
}
static void release_binding9(Binding9 *b){
    fm_free(&b->bank);free(b->hot);
    free(b->base.core.p);free(b->base.s4);free(b->base.c);
    *b=(Binding9){0};
}
static void stream_init9(Stream9 *s,const Binding9 *b){
    *s=(Stream9){.e=b->base};s->e.s=new_vstream(&s->e.core);
}
static void stream_reset9(Stream9 *s){
    reset_e85(&s->e);s->history.n=0;s->belief=(Depth9){0};s->lags=(Lags9){0};
}
static void stream_close9(Stream9 *s){free_vstream(s->e.s);*s=(Stream9){0};}
// Replace the archive between bytes, after the previous observation. An
// already bound index can be kept warm. Old archive carries are discarded.
// There is no reassignment of the previous context to unseen bank content.
static void stream_swap9(Stream9 *s){
    s->history.n=0;depth_forget9(&s->belief,FROZEN);
}
static inline void forecast9(const Binding9 *b,Stream9 *s,Frame9 *o,uint8_t x){
    float z[256];step9(&s->e,b->parent.mean,x,z);
    distribution(z,0,o->p);
    if(b->plan.support[FROZEN])intervals_push9(&b->bank,&s->history,x);
    depth_read9(&o->cursor,&s->belief,&b->control,b->plan,&b->bank,&s->history,
                s->e.s->seen,s->e.s->pos,o->p,&s->lags,b->hot);
    for(int k=0;k<256;k++)o->q[k]=agreed(o->p[k],o->cursor.q[k],o->cursor.guard);
}
static inline void accept9(Stream9 *s,Frame9 *o,int y){
    depth_observe9(&s->belief,&o->cursor,y,o->p[y]);
}
static inline int pick9(const double *p,int cat,Rng *rng){
    if(!cat){int best=0;for(int i=1;i<256;i++)if(p[i]>p[best])best=i;return best;}
    double u=(rng_u64(rng)>>11)*0x1p-53;
    int y=0;for(;y<255;y++){u-=p[y];if(u<0)break;}return y;
}
static int parse_n9(const char *s,int maxval){
    errno=0;
    char *last=NULL;long n=strtol(s,&last,10);
    if(errno||*last||n<1||n>maxval){
        fprintf(stderr,"expected integer in range 1..%d\n",maxval);exit(2);
    }
    return (int)n;
}
