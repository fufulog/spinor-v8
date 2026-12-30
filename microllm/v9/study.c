// Short, independent body-window experiment. No training text in reports.
#include "cursor_fit.h"
#include <omp.h>

enum {WIDTH9=128};
typedef struct {double plain,full;} P9;
#ifndef STUDY9_LIB
static const char *offset_name[]={"all","inv","last"};
#endif
static void *read_all9(const char *path,size_t *size){
    FILE *f=fopen(path,"rb");
    if(!f){perror(path);exit(1);}
    assert(!fseek(f,0,SEEK_END));long n=ftell(f); assert(n>0);rewind(f);
    *size=n;void *data=malloc(n);
    assert(data && fread(data,1,n,f)==(size_t)n&&!fclose(f));return data;
}
static Cases9 load9(int seed,const char *split,int plain,enum OffsetLaw mode){
    char path[450];size_t n,bytes;
    if(!strcmp(split,"cal")||!strcmp(split,"val")||!strcmp(split,"test"))
        snprintf(path,sizeof path,"runs/v8/data/%s.bin",!strcmp(split,"cal")?"train":split);
    else snprintf(path,sizeof path,"runs/v9/%s.bin",split);
    uint8_t *raw=read_all9(path,&n),*a=raw;
    assert(n%(WIDTH9+1)==0);
    int rows=n/(WIDTH9+1);
    if(!strcmp(split,"cal")){assert(rows==18000);rows=2000;a+=16000*(WIDTH9+1);}
    snprintf(path,sizeof path,"runs/v9/panel/v85_%d.%s.prob",seed,split);
    P9 *pr=read_all9(path,&bytes);assert(bytes==(size_t)rows*WIDTH9*sizeof(P9));
    Cases9 d={rows,WIDTH9,calloc((size_t)rows*WIDTH9,sizeof(Case9))};assert(d.a);
    #pragma omp parallel
    {
        Prefix p=prefix_new(WIDTH9);
        #pragma omp for schedule(static)
        for(int i=0;i<rows;i++){
            const uint8_t *x=a+(size_t)i*(WIDTH9+1);prefix_reset(&p);
            for(int t=0;t<WIDTH9;t++){
                size_t j=(size_t)i*WIDTH9+t;
                Offers o;prefix_push(&p,x[t]);prefix_offers(&p,&o,mode);
                d.a[j]=case9(&o,x[t+1],plain?pr[j].plain:pr[j].full);
            }
        }
        prefix_free(&p);
    }
    free(pr);free(raw);return d;
}
static void evaluate9(Cases9 d,const Rates *a,const Rates *b,const char *prefix,const char *split){
    char path[600];snprintf(path,sizeof path,"%s.%s.csv",prefix,split);
    FILE *f=fopen(path,"w");assert(f);
    fprintf(f,"window");for(int i=0;i<NSCORES9;i++) fprintf(f,",%s",col9[i]);fprintf(f,"\n");
    double avg[NSCORES9]={0};
    for(int j=0;j<d.rows;j++){
        double out[NSCORES9];
        score9(d.a+(size_t)j*d.width,d.width,a,b,out);
        fprintf(f,"%d",j);
        for(int i=0;i<NSCORES9;i++){fprintf(f,",%.11f",out[i]);avg[i]+=out[i]/d.rows;}
        fprintf(f,"\n");
    }
    assert(!fclose(f));
    printf("%s %s",prefix,split);
    for(int i=0;i<NSCORES9;i++)printf(" %s=%.7f",col9[i],avg[i]);
    printf("\n");
}
static void write_rates(const char *path,const Rates *r,int n){
    FILE *f=fopen(path,"wb");assert(f&&fwrite(r,sizeof *r,n,f)==(size_t)n&&!fclose(f));
}
static void read_rates(const char *path,Rates *r,int n){
    FILE *f=fopen(path,"rb");assert(f&&fread(r,sizeof *r,n,f)==(size_t)n&&fgetc(f)==EOF&&!fclose(f));
}
#ifndef STUDY9_LIB
int main(int argc,char **argv){
    setvbuf(stdout,NULL,_IOLBF,0);
    if(argc!=2)return 2;
    for(int plain=0;plain<2;plain++) for(int m=0;m<3;m++) for(int i=0;i<2;i++){
        int seed=i?137:42;char root[250],path[350];
        snprintf(root,sizeof root,"runs/v9/scores/local_%s_%s_%d",plain?"bare":"pack",offset_name[m],seed);
        snprintf(path,sizeof path,"%s.rates",root);
        Rates r[2];
        if(!strcmp(argv[1],"fit")){
            Cases9 data=load9(seed,"cal",plain,m);
            for(int j=0;j<2;j++) r[j]=fit9(data,j,0);
            write_rates(path,r,2);free(data.a);
        }
        read_rates(path,r,2);
        const char *split=!strcmp(argv[1],"fit")?"val":argv[1];
        Cases9 val=load9(seed,split,plain,m);
        evaluate9(val,r,r+1,root,split);free(val.a);
    }
    return 0;
}
#endif
