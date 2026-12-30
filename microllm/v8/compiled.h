// Runtime-only compiled program. Each hit needs at most four indexed adds.
// Core logits may optionally have temperature and unconditional prior correction.
#pragma once
#include "memory.h"
typedef struct {
    char magic[8];
    uint32_t buckets,rows;
    float tau,scale[PM_ORDER];
    uint8_t reserved[8];
    uint32_t bound_version;
    float bias[256];
    Row8 row[];
} Compiled;
_Static_assert(sizeof(Compiled)==sizeof(Program),"reader layout mismatch");
static inline size_t cbucket(const Compiled *c,uint64_t key){
    return ((uint64_t)(uint32_t)pmix(key)*c->buckets>>32)*PM_WAYS;
}
static inline const Row8 *findrow(const Compiled *c,uint64_t key){
    const Row8 *r=c->row+cbucket(c,key);
    for(int j=0;j<PM_WAYS;j++)if(r[j].key==key)return r+j;
    return NULL;
}
static int valid_compiled(const Compiled *c,size_t bytes){
    if(!c||bytes<sizeof *c||memcmp(c->magic,"READ8v1",8)||!c->buckets||c->bound_version!=1||
       bytes!=psize(c->buckets)||!isfinite(c->tau)||fabsf(c->tau)>32)return 0;
    for(int j=0;j<8;j++)if(!isfinite(c->scale[j])||fabsf(c->scale[j])>16)return 0;
    for(int j=0;j<256;j++)if(!isfinite(c->bias[j])||fabsf(c->bias[j])>256)return 0;
    uint32_t rows=0;
    for(size_t i=0;i<(size_t)c->buckets*PM_WAYS;i++){
        const Row8 *r=c->row+i;
        if(r->key){
            if(findrow(c,r->key)!=r)return 0;
            for(uint64_t k=r->key;k;k>>=8)if(!(k&255))return 0;
            rows++;
        }
    }
    return rows==c->rows;
}
static Compiled *load_compiled(const char *path){
    FILE *f=fopen(path,"rb");if(!f){perror(path);exit(1);}
    if(fseek(f,0,SEEK_END))exit(1);
    long bytes=ftell(f);rewind(f);
    if(bytes<1 || bytes>(1L<<28))exit(1);
    Compiled *c=malloc(bytes);
    if(!c||fread(c,1,bytes,f)!=(size_t)bytes||fclose(f)||!valid_compiled(c,bytes)){
        fprintf(stderr,"invalid readout %s\n",path);exit(1);
    }
    return c;
}
static inline void apply_rows(const Compiled *c,uint64_t h,float z[256],int xor_mask){
    uint64_t mask=0;
    for(int d=0;d<8;d++){
        mask=(mask<<8)|255;
        uint64_t k=h&mask;
        if(!(k>>(8*d)))break;
        const Row8 *r=findrow(c,k);
        if(!r)continue;
        float a=c->scale[d];
        for(int j=0;j<4;j++)if(r->mass[j])z[r->label[j]^xor_mask]+=a*r->mass[j];
    }
}
static inline void readout(const Compiled *c,uint64_t h,float z[256],int xor_mask){
    if(!c)return;
    for(int v=0;v<256;v++)z[v]=c->tau*z[v]+c->bias[v];
    apply_rows(c,h,z,xor_mask);
}
