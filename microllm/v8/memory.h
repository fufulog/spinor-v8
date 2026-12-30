// Bounded continuation program. Its only trained data are the serialized bytes.
// Each row stores an exact nonzero suffix of up to eight non-NUL input bytes.
// NUL is a document boundary. The compact format is little-endian only.
#pragma once
#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "this file format is little endian"
#endif
enum { PM_ORDER=8, PM_WAYS=4, PM_LABELS=4, PM_MAX=PM_ORDER*PM_LABELS };
typedef struct { uint64_t key; uint8_t label[PM_LABELS],mass[PM_LABELS]; } Row8;
typedef struct {
    char magic[8]; uint32_t buckets,order,labels,rows;
    uint64_t records,symbols;
    uint8_t reserved[24];
    float prior[256];
    Row8 row[];
} Program;
_Static_assert(sizeof(Program)==1088 && sizeof(Row8)==16 && sizeof(float)==4,"format mismatch");
typedef struct {
    int n,depth,matched;
    uint8_t index[PM_MAX];
    float boost[PM_MAX]; // log(q_i / (A p0_i)), sparse, nonnegative
    double logA;
} Correction;
static inline size_t psize(uint32_t buckets){
    return sizeof(Program)+(size_t)buckets*PM_WAYS*sizeof(Row8);
}
static inline uint64_t pmix(uint64_t z){
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return z^(z>>31);
}
static inline size_t pbucket(const Program *p,uint64_t key){
    return ((uint64_t)(uint32_t)pmix(key)*p->buckets>>32)*PM_WAYS;
}
static inline const Row8 *plookup(const Program *p,uint64_t key){
    if(!key)return NULL;
    const Row8 *r=p->row+pbucket(p,key);
    for(int i=0;i<PM_WAYS;i++)if(r[i].key==key)return r+i;
    return NULL;
}
static int valid_program(const Program *p,size_t bytes){
    if(!p||bytes<sizeof *p||memcmp(p->magic,"CONT8v1",8)||p->order<1||p->order>PM_ORDER||
       p->labels!=PM_LABELS||!p->buckets||psize(p->buckets)!=bytes||!p->records||!p->symbols)return 0;
    double sum=0;
    for(int i=0;i<256;i++){
        if(!(p->prior[i]>0 && p->prior[i]<=1))return 0;
        sum+=p->prior[i];
    }
    if(fabs(sum-1)>1e-6)return 0;
    unsigned n=0;
    for(size_t j=0;j<(size_t)p->buckets*PM_WAYS;j++){
        const Row8 *r=p->row+j;
        if(!r->key)continue;
        if(plookup(p,r->key)!=r)return 0;
        uint64_t k=r->key;
        for(unsigned d=0;k;d++,k>>=8)if(d>=p->order||!(k&255))return 0;
        int s=0;
        for(int a=0;a<PM_LABELS;a++){
            if(!r->mass[a])continue;
            for(int b=0;b<a;b++)if(r->mass[b]&&r->label[a]==r->label[b])return 0;
            s+=r->mass[a];
        }
        if(s==0||s>255)return 0;
        n++;
    }
    return n==p->rows;
}
static Program *pload(const char *path){
    FILE *f=fopen(path,"rb");if(!f){perror(path);exit(1);}
    assert(!fseek(f,0,SEEK_END));long n=ftell(f);assert(n>0&&n<=(1L<<28));
    rewind(f);
    Program *p=malloc((size_t)n);assert(p&&fread(p,1,n,f)==(size_t)n);
    assert(!fclose(f)&&valid_program(p,n));return p;
}
// Histories are stored with the newest character in the low byte.
static inline uint64_t push8(uint64_t h,uint8_t v){return v?((h<<8)|v):0;}
static inline void pread8(const Program *p,uint64_t h,Correction *out){
    uint64_t mask=0;double A=1,delta[PM_MAX];int n=0,depth=0,hits=0;
    for(unsigned j=1;j<=p->order;j++){
        mask=(mask<<8)|255;
        uint64_t k=h&mask;
        if(!(k>>((j-1)*8)))break;
        const Row8 *r=plookup(p,k);
        if(!r)continue;
        depth=j;hits++;
        int z=256;
        for(int a=0;a<PM_LABELS;a++)z-=r->mass[a];
        A*=z*(1.0/256);
        for(int a=0;a<PM_LABELS;a++)if(r->mass[a]){
            uint8_t v=r->label[a];int i=0;
            while(i<n&&out->index[i]!=v)i++;
            if(i==n){out->index[n]=v;delta[n++]=0;}
            delta[i]+=r->mass[a]/(256*A);
        }
    }
    out->n=n;out->matched=hits;out->depth=depth;out->logA=log(A);
    for(int i=0;i<n;i++)out->boost[i]=(float)log1p(delta[i]/p->prior[out->index[i]]);
}
static inline void papply(const Correction *c,float z[256],float gain,int permute){
    for(int i=0;i<c->n;i++)z[c->index[i]^permute]+=gain*c->boost[i];
}
static inline float pgain_grad(const Correction *c,const float dz[256]){
    float g=0;
    for(int i=0;i<c->n;i++)g+=dz[c->index[i]]*c->boost[i];
    return g;
}

