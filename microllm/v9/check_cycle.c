#include "cycle.h"
static uint32_t seed=2233;
static unsigned draw_bit9(void){seed=1664525*seed+1013904223;return seed>>8;}
static long tests,multis,exact,pooled;
static double err,regret;
static void verify(int type){
    enum {L=6160};
    uint8_t x[L],ring[128]={0};Cycle9 s={0};Lags9 lag={0};
    int period=type<2?1:type==2?64:type==3?65:type==4?139:type==5?1320:type==6?2048:13;
    for(int i=0;i<L;i++){
        x[i]=type==0?0:type>6?draw_bit9()%5:i<period?(uint8_t)draw_bit9():x[i-period];
        ring[i&127]=x[i];cycle_push9(&s,x[i]);lag_update9(&lag,ring,i+1);
        if(i<25||i%13)continue;
        for(int min=0;min<=32;min+=32){
            Forbidden9 f;
            cycle_set9(&f,&s,full_period9(&lag,i+1,128),min);
            uint8_t hit[256]={0};
            for(int d=1;d<=CYCLE9 && d<=i;d++){
                int len=min?min:(d<64?128-d:d);
                if(d+len>i+1)continue;
                if(!memcmp(x+i+1-len,x+i+1-len-d,len))hit[x[i+1-d]]=1;
            }
            if(!f.n)assert(!memchr(hit,1,256));
            else assert(!f.fallback&&!memcmp(f.flag,hit,256));
            exact++;
        }
    }
}
int main(void){
    for(int t=0;t<9;t++)verify(t);
    for(int j=0;j<20000;j++){
        Forbidden9 f={0};double p[256],q[256],sum=0;
        int n=1+j%128;for(int i=0;i<n;i++)cycle_add9(&f,draw_bit9()%256);
        for(int y=0;y<256;y++){p[y]=1+draw_bit9();sum+=p[y];}
        for(int i=0;i<256;i++)p[i]/=sum;
        memcpy(q,p,sizeof p);int b=pool9(&f,q);
        int top=best_other9(q,-1);
        if(b>=0){assert(!f.flag[b]&&q[b]==q[top]);pooled++;}
        else assert(!f.flag[top]);
        double m=0;
        for(int i=0;i<256;i++){
            if(f.flag[i])assert(q[i]<=.50000000000001);
            assert(q[i]>0&&q[i]*(1+f.n)>=p[i]-1e-14);m+=q[i];
            regret=fmax(regret,log2(p[i]/q[i]));
        }
        err=fmax(err,fabs(m-1.));tests++;multis+=f.n>1;
    }
    printf("sets=%ld distributions=%ld multi=%ld projected=%ld drift=%.4g max_cost_bits=%.6f\n",exact,tests,multis,pooled,err,regret);
    assert(err<2e-12);
}
