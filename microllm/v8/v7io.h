// Read and independently re-derive offsets for cached causal trajectories.
#pragma once
#include "windows.h"
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
enum { T7=4096, V7=256, MAX_FILES7=1024 };
typedef struct {int id,external,other;const uint8_t *x;} Sample7;
typedef struct {int n,w;char split[16];uint8_t *pack;Sample7 a[MAX_FILES7];} Study7;
static Study7 *open7(const char *partition,int w){
    assert(w==1024||w==4096);
    int fit=!strcmp(partition,"fit"),val=!strcmp(partition,"val");
    assert(fit||val||!strcmp(partition,"test"));
    Study7 *s=calloc(1,sizeof *s);assert(s);s->w=w;
    strcpy(s->split,fit||val?"val":"test");
    char path[512];snprintf(path,sizeof path,"data/blood_%s.bin",s->split);
    FILE *f=fopen(path,"rb");assert(f&&!fseek(f,0,SEEK_END));long len=ftell(f);assert(len>0);
    rewind(f);s->pack=malloc(len);assert(s->pack&&fread(s->pack,1,len,f)==(size_t)len&&!fclose(f));
    Document *doc;int count=documents(s->pack,len,&doc,0);
    snprintf(path,sizeof path,"runs/v8/v7/%s.%d.csv",s->split,w);
    f=fopen(path,"r");if(!f){perror(path);exit(1);}
    char header[100];assert(fgets(header,sizeof header,f)&&!strcmp(header,"file,offset,n\n"));
    int ext=0;
    for(int i=0;i<count;i++){
        size_t begin=doc[i].body+128;
        if(doc[i].end<begin+T7+1)continue;
        int id,length;size_t offset;
        assert(fscanf(f,"%d,%zu,%d\n",&id,&offset,&length)==3);
        assert(id==i&&offset==begin+(doc[i].end-begin-T7-1)/2&&length==T7);
        if((fit&&i%3==0)||(val&&i%3!=0))continue;
        int eligible=offset>=begin+T7;
        assert(s->n<MAX_FILES7);s->a[s->n++]=(Sample7){id,eligible,-1,s->pack+offset};
        ext+=eligible;
    }
    assert(fgetc(f)==EOF&&!fclose(f)&&ext>=2);free(doc);
    for(int i=0;i<s->n;i++)if(s->a[i].external){
        int k=(i+1)%s->n;while(!s->a[k].external)k=(k+1)%s->n;
        assert(k!=i);s->a[i].other=k;
    }
    printf("panel W=%d %s files=%d external=%d targets=%d\n",w,partition,s->n,ext,s->n*T7);
    return s;
}
static void read7(const Study7 *s,int i,float *logits){
    char path[512];snprintf(path,sizeof path,"runs/v8/v7/%s.%d.%04d.f32",s->split,s->w,s->a[i].id);
    FILE *f=fopen(path,"rb");assert(f);
    assert(fread(logits,sizeof(float),T7*V7,f)==T7*V7&&fgetc(f)==EOF&&!fclose(f));
}
static void free7(Study7 *s){free(s->pack);free(s);}
