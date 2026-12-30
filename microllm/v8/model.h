// Common matched-data harness. The legacy programs supply the math.
#pragma once
#include "memory.h"
#include <omp.h>
#include <unistd.h>
enum { LENGTH=128, BATCH=16, FIT=16000, SPARE=2000, STRIDE=129 };
typedef struct {
    const Program *program;
    size_t gate;
    float *trace;
    uint64_t history;
    Correction correction;
} Port;
static _Thread_local Port port;
static inline void read_port(int t,uint8_t v,float *lg,const float *p){
    if(port.program){
        port.history=push8(t?port.history:0,v);
        pread8(port.program,port.history,&port.correction);
        if(p[port.gate]!=0)papply(&port.correction,lg,p[port.gate],0);
    }
    if(port.trace)memcpy(port.trace+t*256,lg,256*sizeof *lg);
}
static inline void grad_port(float *g,const float *dz){
    if(port.program)g[port.gate]+=pgain_grad(&port.correction,dz);
}
#define main archived_main
#ifdef CORE_V
#include "core_v.h"
typedef VLayout Layout;
typedef VScratch Workspace;
enum { HYB=FL_EMA_LTI|FL_LOC_HYB, BUS=FL_BUS_RD|FL_BUS_CP };
#else
#include "core_a.h"
typedef ALayout Layout;
typedef uint8_t Workspace;
#endif
#undef main
typedef struct {
    Layout m;int flags;
    size_t np,gate,active;
    const char *family;
} Model;
typedef struct {int row;const Program *program;} Item;
static Model config(const char *name){
    Model a={.family=name};
#ifdef CORE_V
    a.m=make_vlayout();
    if(!strcmp(name,"full"))a.flags=0;
    else if(!strcmp(name,"r8"))a.flags=HYB|FL_ORTHO_LR8;
    else if(!strcmp(name,"r8bus"))a.flags=HYB|FL_ORTHO_LR8|BUS;
    else if(!strcmp(name,"r4bus"))a.flags=HYB|FL_ORTHO_LR4|BUS;
    else if(!strcmp(name,"r4"))a.flags=HYB|FL_ORTHO_LR4;
    else if(!strcmp(name,"r16bus"))a.flags=HYB|FL_ORTHO_1S16|BUS;
    else if(!strcmp(name,"fullbus"))a.flags=BUS;
    else if(!strcmp(name,"r8ridge"))a.flags=HYB|FL_ORTHO_LR8|FL_BUS_RD;
    else if(!strcmp(name,"r8copy"))a.flags=HYB|FL_ORTHO_LR8|FL_BUS_CP;
    else {fprintf(stderr,"bad model %s\n",name);exit(1);}
    a.active=active_vparams(&a.m,a.flags);
    a.np=a.m.n_params+1;a.gate=a.np-1;
#else
    int d=!strcmp(name,"small")?8:!strcmp(name,"wide")?48:!strcmp(name,"mid")?24:0;assert(d>0);
    int heads=d==8?1:d==48?3:2;
    assert(heads<=MAX_AH && d<=MAX_AD && d%heads==0 && d/heads<=MAX_ADH && 2*d<=MAX_AF);
    a.m=make_alayout(d,heads,2*d);a.np=a.m.n_params;
    a.active=a.np-2;a.gate=a.m.g_hlm;
#endif
    return a;
}
static void initialize(const Model *a,float *p,uint64_t seed){
#ifdef CORE_V
    init_vparams(&a->m,p,seed);p[a->gate]=0;
#else
    init_aparams(&a->m,p,seed);
#endif
}
static inline double run_one(const Model *a,const float *p,float *g,Workspace *ws,
                             const uint8_t *x,const Program *mem,float *trace){
    port.program=mem;port.gate=a->gate;port.trace=trace;
    if(g)memset(g,0,a->np*sizeof *g);
#ifdef CORE_V
    double loss=seq_fwd_bwd(&a->m,p,g,ws,x,x+1,LENGTH,a->flags,!!g);
#else
    double loss=a_seq_fwd_bwd(&a->m,p,g,x,LENGTH,0,!!g);
#endif
    port.program=NULL;port.trace=NULL;
    return loss;
}
static Program *load_mem(int fold,int budget){
    char file[160];snprintf(file,sizeof file,"runs/v8/memory/f%d.%d.pm",fold,budget);
    Program *p=pload(file);assert(psize(p->buckets)==budget*1024u);
    return p;
}
static uint8_t *spans(const char *split,int *rows){
    char file[160];snprintf(file,sizeof file,"runs/v8/data/%s.bin",split);size_t n;
    uint8_t *b=load_file(file,&n);assert(n%STRIDE==0);*rows=(int)(n/STRIDE);
    return b;
}
