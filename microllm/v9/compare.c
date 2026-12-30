// Controlled study of multiple suffix classes and banks.
#include "online.h"
#define STUDY9_LIB
#include "study.c"
static Scheme9 design9(const char *name){
    if(!strcmp(name,"joint"))return (Scheme9){{MAXIMUM,MAXIMUM},LIVE};
    if(!strcmp(name,"reverse"))return (Scheme9){{MAXIMUM,MAXIMUM},FROZEN};
    if(!strcmp(name,"all"))return (Scheme9){{EVERY,EVERY},LIVE};
    if(!strcmp(name,"swap"))return (Scheme9){{EVERY,EVERY},FROZEN};
    if(!strcmp(name,"external"))return (Scheme9){{ABSENT,EVERY},LIVE};
    if(!strcmp(name,"live"))return (Scheme9){{EVERY,ABSENT},LIVE};
    if(!strcmp(name,"one"))return (Scheme9){{ABSENT,MAXIMUM},LIVE};
    if(!strcmp(name,"both"))return (Scheme9){{MAXIMUM,EVERY},LIVE};
    if(!strcmp(name,"bothrev"))return (Scheme9){{MAXIMUM,EVERY},FROZEN};
    if(!strcmp(name,"local"))return (Scheme9){{MAXIMUM,ABSENT},LIVE};
    fprintf(stderr,"unknown design %s\n",name);exit(2);
}
typedef struct {uint8_t *raw,*x;int n;} Spans9;
static Spans9 data9(const char *split){
    char path[300];size_t len;
    if(!strcmp(split,"val")||!strcmp(split,"test")||!strcmp(split,"cal"))
        snprintf(path,sizeof path,"runs/v8/data/%s.bin",!strcmp(split,"cal")?"train":split);
    else snprintf(path,sizeof path,"runs/v9/%s.bin",split);
    uint8_t *x=read_all9(path,&len);assert(len%129==0);
    if(!strcmp(split,"cal")){
        assert(len==18000*129);return (Spans9){x,x+16000*129,2000};
    }
    return (Spans9){x,x,len/129};
}
static double *parent9(const char *id,const char *split,int n,int use_pack){
    char path[512];size_t bytes;
    snprintf(path,sizeof path,"runs/v9/panel/%s.%s.prob",id,split);
    P9 *d=read_all9(path,&bytes);assert(bytes==(size_t)n*FM_D*sizeof(P9));
    double *p=malloc((size_t)n*FM_D*sizeof(double));assert(p);
    for(int i=0;i<n*FM_D;i++){
        p[i]=use_pack?d[i].full:d[i].plain;
        assert(p[i]>0 && p[i]<=1.);
    }
    free(d);return p;
}
enum {M_PARENT=0,M_FRESH,M_PERSIST,M_GUARD,M_CORRUPT,M_SAFE,M_CUT,M_COLS};
static const char *axes9[]={"parent","restart","persist","guard","wrong","wrong_guard","cut"};
static void path_score9(const Graph9 *d,const double *p,const Param9 *u,const char *prefix,const char *split){
    double sum[M_COLS]={0};
    char path[600];snprintf(path,sizeof path,"%s.%s.csv",prefix,split);
    FILE *f=fopen(path,"w");assert(f);
    fprintf(f,"window");for(int k=0;k<M_COLS;k++)fprintf(f,",%s",axes9[k]);fputc('\n',f);
    Param9 cut=u[1];
    for(int k=0;k<SOURCES9;k++)memset(cut.g[k].r,0,sizeof cut.g[k].r);
    for(int j=0;j<d->rows;j++){
        const double *base=p+(size_t)j*FM_D;
        double restart[FM_D],persist[FM_D],wrong[FM_D],drop[FM_D],bits[M_COLS]={0};
        flow9(d->example+j,base,u,NULL,restart,NULL);
        flow9(d->example+j,base,u+1,NULL,persist,wrong);
        flow9(d->example+j,base,&cut,NULL,drop,NULL);
        double odds=0,bad=0;
        for(int i=0;i<FM_D;i++){
            double a[M_COLS]={base[i],restart[i],persist[i],agreed(base[i],persist[i],logistic9(odds)),
                    wrong[i],agreed(base[i],wrong[i],logistic9(bad)),drop[i]};
            for(int k=0;k<M_COLS;k++){assert(a[k]>0&&a[k]<1.00000001);bits[k]-=log2(a[k]);}
            odds+=log(persist[i]/base[i]);bad+=log(wrong[i]/base[i]);
            assert(bits[M_GUARD]<=fmin(bits[M_PARENT],bits[M_PERSIST])+1.0000001);
            assert(bits[M_SAFE]<=fmin(bits[M_PARENT],bits[M_CORRUPT])+1.0000001);
        }
        fprintf(f,"%d",j);
        for(int k=0;k<M_COLS;k++){
            fprintf(f,",%.11f",bits[k]/FM_D);
            sum[k]+=bits[k]/FM_D/d->rows;
        }
        fputc('\n',f);
    }
    assert(!fclose(f));
    printf("%s %s",prefix,split);for(int k=0;k<M_COLS;k++)printf(" %s=%.8f",axes9[k],sum[k]);puts("");
}
static void graph_study9(const char *design,int size,const char *split,int fit,int pack,char **models,int nmodels){
    Scheme9 plan=design9(design);
    char path[512];Index9 p={0};
    if(plan.support[FROZEN]){
        snprintf(path,sizeof path,"runs/v9/model/%d.fm",size);assert(fm_load(&p,path)&&size==(int)p.rows);
    }else size=0;
    Graph9 cal={0};
    if(fit){
        Spans9 tr=data9("cal");
        cal=graph9(tr.x,tr.n,&p,plan);free(tr.raw);
    }
    Spans9 v=data9(split);
    Graph9 eval=graph9(v.x,v.n,&p,plan);free(v.raw);fm_free(&p);
    for(int j=0;j<nmodels;j++){
        const char *name=models[j];
        char key[300];snprintf(key,sizeof key,"runs/v9/scores/graph_%s_%d_%s_%s",design,size,pack?"pack":"bare",name);
        snprintf(path,sizeof path,"%s.rates",key);
        Param9 r[2];
        if(fit){
            double *u=parent9(name,"cal",cal.rows,pack);
            for(int mode=0;mode<2;mode++)r[mode]=fit_graph9(&cal,u,mode);
            free(u);
            FILE *f=fopen(path,"wb");assert(f&&fwrite(r,sizeof r,1,f)==1&&!fclose(f));
        }
        FILE *f=fopen(path,"rb");assert(f&&fread(r,sizeof r,1,f)==1&&fgetc(f)==EOF&&!fclose(f));
        double *q=parent9(name,split,eval.rows,pack);
        path_score9(&eval,q,r,key,split);free(q);
    }
    release9(&cal);release9(&eval);
}
#ifndef COMPARE9_LIB
int main(int argc,char **argv){
    setvbuf(stdout,NULL,_IOLBF,0);
    if(argc<6){
        fputs("compare DESIGN SIZE fit|SPLIT pack|bare ID ...\n",stderr);return 2;
    }
    int fit=!strcmp(argv[3],"fit");
    assert(!strcmp(argv[4],"bare")||!strcmp(argv[4],"pack"));
    graph_study9(argv[1],atoi(argv[2]),fit?"val":argv[3],fit,!strcmp(argv[4],"pack"),argv+5,argc-5);
    return 0;
}
#endif
