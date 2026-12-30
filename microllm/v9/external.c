// Frozen external module. Calibrate on identical spare labels for every
// condition. An independent guard can revert to the already guarded live model.
#define STUDY9_LIB
#include "study.c"
#include "fm.h"

static Cases9 offers9(const Index9 *fm,const char *split){
    char path[360];
    if(!strcmp(split,"cal")||!strcmp(split,"val")||!strcmp(split,"test"))
        snprintf(path,sizeof path,"runs/v8/data/%s.bin",!strcmp(split,"cal")?"train":split);
    else snprintf(path,sizeof path,"runs/v9/%s.bin",split);
    size_t bytes;
    uint8_t *raw=read_all9(path,&bytes),*x=raw;assert(bytes%129==0);
    int rows=bytes/129;
    if(!strcmp(split,"cal")){assert(rows==18000);rows=2000;x+=16000*129;}
    Cases9 d={rows,128,calloc((size_t)rows*128,sizeof(Case9))};assert(d.a);
    #pragma omp parallel for schedule(dynamic,8)
    for(int j=0;j<rows;j++){
        Match9 s={0};
        const uint8_t *a=x+(size_t)j*129;
        for(int t=0;t<128;t++){
            Offers o;advance9(fm,&s,a+t,t+1);fm_offers(fm,s,&o);
            d.a[j*128+t]=case9(&o,a[t+1],0.);
        }
    }
    free(raw);return d;
}
static void plug9(Cases9 dst,Cases9 local,const Rates *guard){
    assert(dst.width==local.width && dst.rows==local.rows);
    #pragma omp parallel for schedule(static)
    for(int j=0;j<local.rows;j++){
        double c=0.,odds=0.;
        for(int t=0;t<local.width;t++){
            int i=j*local.width+t;
            const Case9 *x=local.a+i;
            double p=x->p;
            if(guard){
                double q=filter9(&c,rates_for(guard,x->b),x->p,x->match,x->extend);
                p=agreed(p,q,logistic9(odds));odds+=log(q/x->p);
            }
            dst.a[i].p=p;
        }
    }
}
#ifndef EXTERNAL9_LIB
int main(int argc,char **argv){
    setvbuf(stdout,NULL,_IOLBF,0);
    if(argc!=3)return 2;
    int size=atoi(argv[1]);int fit=!strcmp(argv[2],"fit");
    const char *split=fit?"val":argv[2];
    char path[400];snprintf(path,sizeof path,"runs/v9/model/%d.fm",size);
    Index9 fm;assert(fm_load(&fm,path)&&fm.rows==(uint32_t)size);
    printf("size=%d resident=%zu\n",size,fm.ram);
    Cases9 cal={0};
    if(fit)cal=offers9(&fm,"cal");
    Cases9 val=offers9(&fm,split);
    fm_free(&fm);
    const char *names[]={"live","pack","bare"};
    for(int stage=0;stage<3;stage++)for(int si=0;si<2;si++){
        int seed=si?137:42;int plain=stage==2;
        char root[320];
        Rates a[2],r[2];
        snprintf(root,sizeof root,"runs/v9/scores/ext_%d_%s_%d",size,names[stage],seed);
        snprintf(path,sizeof path,"runs/v9/scores/local_pack_all_%d.rates",seed);
        read_rates(path,a,2);
        snprintf(path,sizeof path,"%s.rates",root);
        if(fit){
            Cases9 p=load9(seed,"cal",plain,FLAT_OFFSET);
            plug9(cal,p,!stage?a+1:NULL);
            free(p.a);
            for(int k=0;k<2;k++)r[k]=fit9(cal,k,0);
            write_rates(path,r,2);
            char side[320];
            snprintf(side,sizeof side,"runs/v9/model/ext_%d_%s_%d.cursor",size,names[stage],seed);
            write_rates(side,r+1,1);
        }
        read_rates(path,r,2);
        Cases9 p=load9(seed,split,plain,FLAT_OFFSET);
        plug9(val,p,!stage?a+1:NULL);
        free(p.a);evaluate9(val,r,r+1,root,split);
    }
    free(cal.a);free(val.a);
    return 0;
}
#endif
