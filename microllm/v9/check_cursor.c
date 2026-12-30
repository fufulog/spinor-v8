// Dense reference independent of the scalar filter. At a correct location
// transfer mass only to that location's successor. No pooling by suffix.
#include "cursor.h"
#include <stdio.h>

static uint64_t seed=462201;
static uint32_t roll(void){seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;return (uint32_t)(seed>>32);}
enum {LEN=96, M=61};
static double worst=0,max_mass=0,max_regret=-1e8;
static long tokens=0,branches=0,endings=0;
static void check(int run,int ext,enum OffsetLaw mode){
    unsigned char x[LEN+1],bank[M]; int n=run%5+2;
    for(int i=0;i<=LEN;i++) x[i]=run%9==1?64:run%9==2?i%3:(int)(roll()%n);
    for(int i=0;i<M;i++) bank[i]=run%9==1?64:run%9==2?(i+1)%3:(int)(roll()%n);
    const uint8_t *b=ext?bank:x;
    Prefix hist=prefix_new(LEN);
    Rates f;
    for(int k=0;k<FRESH9;k++) f.h[k]=0.001*(1+(roll()%995));
    for(int k=0;k<HOLD9;k++) f.r[k]=0.001*(1+(roll()%995));
    double past[LEN+1]={0},loss=0,raw=0,guard=0;
    Cursor9 cur={0};
    for(int t=0;t<LEN;t++){
        int size=ext?M:t+1;
        Offers a;clear_offers(&a);
        prefix_push(&hist,x[t]);
        if(!ext)prefix_offers(&hist,&a,mode);
        else{
            for(int j=size-2;j>=0;j--){
                int L=0;while(L<=j && L<=t && x[t-L]==b[j-L])L++;
                if(L)offer(&a,L,b[j+1],1.,j+2<size);
            }
        }
        // Enumerate all starts anew by increasing length. No index.
        int max=0,latest=0,len[LEN+1]={0};
        for(int j=1;j<size;j++){
            for(int k=1;k<=j && k<=t+1;k++)
                if(!memcmp(x+t+1-k,b+j-k,k))len[j]=k;
            if(len[j]>=max){max=len[j];latest=j;}
        }
        assert(max==a.length);
        double scale=0,live=0,offset[LEN+1]={0},q[256]={0},p[256],tot=0;
        for(int j=1;j<size;j++){
            if(len[j]==max && max){
                offset[j]=mode==INV_OFFSET?1./(t+1-j):mode==RECENT_OFFSET?(j==latest):1.;
                scale+=offset[j];
            }
            live+=past[j];
            if(past[j]>0){assert(max>0 && len[j]==max && offset[j]>0);}
        }
        assert(fabs(live-cur.carry)<2e-12);
        if(a.count>=2 && cur.carry>0)branches++;
        for(int i=0;i<256;i++){p[i]=1+(roll()%100)+(i<n?10000:0);tot+=p[i];}
        for(int i=0;i<256;i++)p[i]/=tot;
        Prediction9 pred=read9(&cur,&f,&a);
        Prob9 rate=rates_for(&f,bucket_for(&a));
        for(int i=0;i<256;i++) q[i]=(1.-live)*(1.-rate.h)*p[i];
        double active[LEN+1]={0};
        for(int j=1;j<size;j++){
            active[j]=past[j]+(scale?(1.-live)*rate.h*offset[j]/scale:0.);
            q[b[j]]+=active[j];
        }
        double sum=0,sumg=0;
        for(int i=0;i<256;i++){
            double got=byteprob9(pred,&a,i,p[i],0);
            sum+=got;
            sumg+=byteprob9(pred,&a,i,p[i],1);
            worst=fmax(worst,fabs(q[i]-got));
        }
        max_mass=fmax(max_mass,fmax(fabs(sum-1.),fabs(sumg-1.)));
        int y=x[t+1];
        memset(past,0,sizeof past);
        for(int j=1;j<size;j++)if(b[j]==y){
            if(!ext||j+1<size)past[j+1]=active[j]*rate.r/q[y];
            else if(active[j])endings++;
        }
        raw-=log2(p[y]); loss-=log2(q[y]);
        guard-=log2(byteprob9(pred,&a,y,p[y],1));
        double u=observe9(&cur,pred,&a,y,p[y]);
        assert(fabs(u-q[y])<2e-12);
        max_regret=fmax(max_regret,guard-fmin(raw,loss));
        assert(guard<=1+fmin(raw,loss)+2e-10);
        tokens++;
    }
    prefix_free(&hist);
}
int main(void){
    for(int i=0;i<200;i++){
        for(int k=0;k<3;k++)check(i,0,k);
        check(i,1,FLAT_OFFSET);
    }
    assert(worst<2e-12 && max_mass<2e-12 && branches>0 && endings>0);
    printf("positions=%ld labels=%ld continued_ties=%ld terminal=%ld max_prob_error=%.4g max_mass_error=%.4g max_guard_bits=%.13g\n",
            tokens,tokens*256,branches,endings,worst,max_mass,max_regret);
}
