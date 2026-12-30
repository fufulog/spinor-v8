#include "period.h"
// Exact small-alphabet enumeration compares every possible continuation
// to a direct test of every short period without using lag state.
static int naive_period9(const uint8_t *x,int n){
    for(int i=1;i<=n/2;i++){
        int k=i;while(k<n&&x[k]==x[k-i])k++;
        if(k==n)return i;
    }
    return 0;
}
int main(void){
    int total=0,seen=0,changed=0;
    double drift=0,worst=0.,survival=0;
    for(int w=2,count=9;w<=12;w++,count*=3){
        for(int u=0;u<count;u++){
            Lags9 s={0};uint8_t x[FM_D]={0};
            for(int i=0,v=u;i<w;i++,v/=3){
                x[i]=v%3;lag_update9(&s,x,i+1);
            }
            total++;
            int d=naive_period9(x,w);
            assert(full_period9(&s,w,w)==d);
            if(!d)continue;
            seen++;
            int a=x[w-d],stays=0;
            for(int y=0;y<4;y++){
                x[w]=y;int other=naive_period9(x+1,w);
                if(other){stays++;assert(a==y);}
            }
            assert(stays==1);
            for(int k=0;k<3;k++){
                double p[256]={0},q[256];
                p[a]=k==0?.999999999999:k==1?.05:1./3;
                p[(a+1)%3]=p[(a+2)%3]=.5*(1.-p[a]);
                memcpy(q,p,sizeof q);Exit9 effect=project9(&s,x,w,w,q);
                assert(effect.repeat==a && effect.period==d);
                int y=effect.changed?effect.exit:best_other9(q,-1);
                assert(y!=a&&q[y]>=q[a]);
                changed+=effect.changed;
                drift=fmax(drift,fabs(q[0]+q[1]+q[2]-1));
                survival=fmax(survival,q[a]);
                for(int t=0;t<3;t++){assert(q[t]>0);worst=fmax(worst,log2(p[t]/q[t]));}
            }
        }
    }
    printf("windows=%d periodic=%d projected=%d max_mass_drift=%.4g max_keep=%.12g max_extra_bits=%.12g\n",
      total,seen,changed,drift,survival,worst);
    assert(drift<1e-12 && survival<=.5 && worst<=1.);
}
