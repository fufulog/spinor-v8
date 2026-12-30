// Single-source loader and per-byte path for all V8.5 and V9 studies.
#pragma once
#include "vstream.h"
#define main archived_v85
#include "v85_decode.c"
#undef main
#include <omp.h>
typedef struct {
    char id[128],ckpt[256],readout[256];
    int mean;
} Parent9;
static Parent9 identify9(const char *id){
    Parent9 spec={0};
    assert(strlen(id)<sizeof spec.id && !strpbrk(id,"/."));
    strcpy(spec.id,id);
    unsigned seed;char end;
    if(sscanf(id,"v85_%u%c",&seed,&end)==1){
        assert(seed==42||seed==137);
        snprintf(spec.ckpt,sizeof spec.ckpt,"r8bus_spin4_kr_%u",seed);
        snprintf(spec.readout,sizeof spec.readout,"runs/v8/bridge/r8bus_spin4_kr_%u_0_0.read8",seed);
        return spec;
    }
    const char *dir=!strncmp(id,"short_",6)?"joint":!strncmp(id,"base_",5)?"model":
                    !strncmp(id,"run_",4)?"train":"scale";
    const char *name=!strcmp(dir,"scale")?id:strchr(id,'_')+1;
    spec.mean=strstr(name,"mean_")!=NULL;
    snprintf(spec.ckpt,sizeof spec.ckpt,"../../v9/%s/%s",dir,name);
    snprintf(spec.readout,sizeof spec.readout,"runs/v9/model/%s.read8",id);
    return spec;
}
static void open9(Engine85 *e,const Parent9 *p,int packed){
    Variant85 v={p->id,p->ckpt,packed?p->readout:NULL,1};
    if(!open_e85(e,&v)){fprintf(stderr,"cannot open parent %s\n",p->id);exit(2);}
}
static inline void mean_step9(const Spin4Core *sc,Spin4State *st,uint8_t tok,float *z){
    for(int h=0;h<H_SP;h++){
        float tmp[4],rot[4];
        qmul4(sc->ql[tok][h],st->s[h],tmp);
        qmul4(tmp,sc->qrc[tok][h],rot);
        float r=sc->rg[tok][h];
        for(int k=0;k<4;k++)st->s[h][k]=(1.f-r)*rot[k]+r*sc->u[tok][h][k];
    }
    float flat[ROT_DIM];memcpy(flat,st->s,sizeof flat);
    for(int i=0;i<256;i++){
        float sum=0;for(int j=0;j<ROT_DIM;j++)sum+=sc->ro[i][j]*flat[j];
        z[i]+=sum;
    }
}
static inline void raw9(Engine85 *e,int mean,uint8_t x,float z[256]){
    v_step(&e->core,e->s,x,z);
    if(mean)mean_step9(e->s4,&e->s4st,x,z);
    else spin4_step(e->s4,&e->s4st,x,z);
}
static inline void step9(Engine85 *e,int mean,uint8_t x,float z[256]){
    raw9(e,mean,x,z);
    if(e->c)readout(e->c,e->s->history,z,0);
}
