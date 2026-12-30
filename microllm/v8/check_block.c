#include "block7.h"
#include "transport.h"
#include "v7io.h"
#include <omp.h>
static CModel m;
static void verify(const uint8_t *x,int w,int N){
    CState *a=malloc(sizeof *a),*b=malloc(sizeof *b);assert(a&&b);
    cstate_init(a,w);cstate_init(b,w);
    float z[BN][CVOC],r[BN][CVOC];
    for(int cut=0;cut<BN;cut++){
        uint8_t altered[BN];memcpy(altered,x,BN);
        for(int j=cut+1;j<BN;j++)altered[j]^=0x55;
        cstate_reset(a,&m,1);cstate_reset(b,&m,1);
        block16(&m,a,x,z[0]);block16(&m,b,altered,r[0]);
        assert(!memcmp(z,r,(cut+1)*CVOC*4));
    }
    cstate_reset(a,&m,1);cstate_reset(b,&m,1);
    double max=0,bits=0,elapsed=0,tc=0;int match=0;long exact=0;
    for(int t=0;t<N;t+=BN){
        double t0=omp_get_wtime();block16(&m,b,x+t,z[0]);elapsed+=omp_get_wtime()-t0;
        t0=omp_get_wtime();
        for(int i=0;i<BN;i++)c_step(&m,a,x[t+i],r[i]);
        tc+=omp_get_wtime()-t0;
        for(int j=0;j<BN;j++){
            int top=0,bt=0;
            for(int k=0;k<CVOC;k++){
                assert(isfinite(z[j][k]+r[j][k]));
                exact+=z[j][k]==r[j][k];
                if(z[j][k]>z[j][top])top=k;
                if(r[j][k]>r[j][bt])bt=k;
                max=fmax(max,fabs(z[j][k]-r[j][k]));
            }
            match+=top==bt;
            double pr[256];bits+=distribution(z[j],x[t+j+1],pr)-distribution(r[j],x[t+j+1],pr);
        }
        if(t==0||!((t+BN)%1024)||t+BN==N)
            printf("W%d t=%d max %.6g bpb_delta %.6g top %d/%d exact %ld/%d scalar %.4f batch %.4f speed %.2f\n",
                w,t+BN,max,bits/((t+BN)*M_LN2),match,t+BN,exact,(t+BN)*CVOC,tc,elapsed,tc/elapsed);
        assert(a->pos==b->pos&&max<.01);
    }
    assert(fabs(bits)/(N*M_LN2)<1e-5&&match>=N-2);
    cstate_free(a);cstate_free(b);free(a);free(b);
}
int main(int argc,char **argv){
    setvbuf(stdout,NULL,_IOLBF,0);assert(argc==3);
    int w=atoi(argv[1]),n=atoi(argv[2]);assert(n>=16&&n<=8192&&!(n&15));
    Study7 *s=open7("val",w);
    cmodel_load(&m,"ckpts/blood_v7_6l_4k.bin");
    int k=0;while(!s->a[k].external)k++;
    verify(s->a[k].x-4096,w,n);
    cmodel_free(&m);free7(s);return 0;
}
