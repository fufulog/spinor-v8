// Diagnostic timing for one representative layer. Delta of adjacent marks
// estimates instrumentation overhead. Keep all marks out of decode trials.
#include "shared.h"
#include "../fast/v6_engine.h"
enum {TRIAL=160};
int main(int argc,char**argv){
    assert(argc==2);
    init_driver();Model m;from_ckpt(&m,argv[1]);VEngine e;vinit(&e,&m);
    ByteData d=open_split("val");
    uint64_t arr[1+TRIAL][32];
    CUdeviceptr prof=gpu_alloc(sizeof arr);
    e.profile=prof;e.rep=TRIAL;
    int x[VT];for(int j=0;j<VT;j++)x[j]=d.data[j];
    puts("T,mark,ng,ngproj,norm0,qkv,prep,rec_local,reduce,wo,norm1,up,glu,down,final_norm,memory,head,greedy,advance,graph");
    for(int t=1;t<=16;t*=2){
        vreset(&e,e.live);vinput(&e,x,t);gpu_zero(prof,sizeof arr/4);CU_CHK(G.cuCtxSynchronize());
        for(int i=0;i<TRIAL+((1024+t-1)/t);i++)venqueue(&e,t,0);
        vout(&e,arr,prof,sizeof arr);int start=(int)arr[0][0]%TRIAL+1;
        double q[32]={};
        for(int i=1;i<=TRIAL;i++) {
            for(int j=1;j<=18;j++)q[j]+=(arr[i][j]-arr[i][j-1])*1e-3/TRIAL;
            if(i!=start)q[19]+=(arr[i][0]-arr[i==1?TRIAL:i-1][0])*1e-3/(TRIAL-1);
        }
        printf("%d",t);for(int j=1;j<=19;j++)printf(",%.3f",q[j]);puts("");fflush(stdout);
    }
}
