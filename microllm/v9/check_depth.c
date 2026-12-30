// Every label of a rolling stream. Exercise expiration, archive swaps,
// disjoint histories, zero bytes and controlled repetition.
#include "depth.h"
#include "online.h"
enum {N9=4096};
static uint32_t r=927293;
static unsigned next9(void){r=1664525U*r+1013904223U;return r>>8;}
static double worst=0,mass=0,odds=0;
static long sites,controlled;
static void check_depth(const Index9 *small,const Index9 *large,Scheme9 scheme,int k){
    double p[256];Memory9 old={0};Depth9 s={0};Read9 buf;DepthRead9 v;
    Param9 param={{prior9(1),prior9(1)}};
    for(int j=0;j<2;j++){
        for(int i=0;i<FRESH9;i++)param.g[j].h[i]=(next9()%428+1)*.001;
        for(int i=0;i<HOLD9;i++)param.g[j].r[i]=(next9()%999+1)*.001;
    }
    Intervals9 fm={0};const Index9 *index=small;Lags9 lag={0};Hot9 *memo=hot_compile9(index);
    uint8_t ring[FM_D]={0};
    uint8_t source[N9+1];
    for(int i=0;i<=N9;i++){
        int j=(i%257);
        source[i]= k==1?' ': k==2?(i%3?' ':'\n'):k==3?(i%151==0?0:1+next9()%3):
                      k==4?(j<240?'a':'z'):(uint8_t)next9();
    }
    if(k==5){
        FILE *f=fopen("runs/v8/data/val.bin","rb");assert(f&&fread(source,1,sizeof source,f)==sizeof source&&!fclose(f));
    }
    for(int i=0;i<N9;i++){
        if(i==137||i==2759){
            forget_bank9(&old,FROZEN);depth_forget9(&s,FROZEN);
            fm=(Intervals9){0};index=i==137?large:small;free(memo);memo=hot_compile9(index);
        }
        ring[i%FM_D]=source[i];
        if(scheme.support[FROZEN])intervals_push9(index,&fm,source[i]);
        double sum=0;
        for(int j=0;j<256;j++){p[j]=1+(next9()%113);sum+=p[j];}
        for(int j=0;j<256;j++)p[j]/=sum;
        begin_read9(&buf,&old,&param);visit9(index,&fm,ring,i+1,scheme,accumulate9,&buf);
        finish_read9(&buf,p);
        depth_read9(&v,&s,&param,scheme,index,&fm,ring,i+1,p,&lag,memo);
        double sumv=0;
        for(int j=0;j<256;j++){
            sumv+=v.q[j];worst=fmax(worst,fabs(v.q[j]-buf.q[j]));
            worst=fmax(worst,fabs(protected9(&buf,j,p[j])-agreed(p[j],v.q[j],v.guard)));
        }
        mass=fmax(mass,fabs(sumv-1));
        int y=source[i+1];
        if(buf.n>2)controlled++;
        depth_observe9(&s,&v,y,p[y]);remember9(&buf,y,p[y],&old);
        odds=fmax(odds,fabs(s.odds-old.odds));sites++;
    }
    free(memo);
}
int main(void){
    Index9 a,b;
    assert(fm_load(&a,"runs/v9/model/498.fm")&&fm_load(&b,"runs/v9/model/128000.fm"));
    for(int i=0;i<6;i++){
        check_depth(&a,&b,(Scheme9){{EVERY,EVERY},i%2},i);
        check_depth(&a,&b,(Scheme9){{MAXIMUM,MAXIMUM},1-i%2},i);
        check_depth(&a,&b,(Scheme9){{EVERY,ABSENT},0},i);
        check_depth(&a,&b,(Scheme9){{ABSENT,EVERY},0},i);
    }
    printf("sites=%ld labels=%ld multi=%ld worst=%.5g mass=%.5g odds=%.5g prev=%zu new=%zu prev_scratch=%zu new_scratch=%zu\n",
        sites,sites*256,controlled,worst,mass,odds,sizeof(Memory9),sizeof(Depth9),sizeof(Read9),sizeof(DepthRead9));
    assert(controlled>0&&worst<2e-10&&mass<2e-10&&odds<2e-7);
    fm_free(&a);fm_free(&b);
}
