// Instrument one fully initialized streaming pass. Remove the counters for
// timings. The input for T>1 is known: these are verification ceilings.
#include "live_base.h"
#include "parallel.h"
static GpuRt orig;
static int n_launch,n_copy,n_gemm;
static CUresult count_kernel(CUfunction f,unsigned a,unsigned b,unsigned c,unsigned d,
                   unsigned e,unsigned h,unsigned m,CUstream s,void **params,void **extra) {
    n_launch++;
    return orig.cuLaunchKernel(f,a,b,c,d,e,h,m,s,params,extra);
}
static CUresult count_copy(CUdeviceptr a,CUdeviceptr b,size_t n) {
    n_copy++;
    return orig.cuMemcpyDtoD(a,b,n);
}
static int count_gemm(cublasHandle_t h,int ta,int tb,int m,int n,int k,const float *alpha,
                      const float *a,int lda,const float *b,int ldb,const float *beta,float *c,int ldc) {
    n_gemm++;
    return orig.cublasSgemm(h,ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc);
}
static void block(Live *l,int *x,int n) {
    static float logits[512*256];
    parallel_chunk(&l->model,&l->workspace,&l->work,x,n);
    CU_CHK(G.cuMemcpyDtoH(logits,l->workspace.logits,n*256*sizeof(float)));
    if(!isfinite(logits[256*n-1])) fail_live("nonfinite verifier output");
}
int main(void) {
    Live *l=calloc(1,sizeof *l);if(!l) return 1;
    start_live(l,"runs/daughter/models/m3.spinor.42.bin");
    init_local();
    ByteData data=data_open("data/blood_val.bin");
    int x[512];for(int j=0;j<512;j++) x[j]=data.data[j];
    stream_state_reset(&l->work);
    block(l,x,512);block(l,x,1);orig=G;
    G.cuLaunchKernel=count_kernel; G.cuMemcpyDtoD=count_copy;G.cublasSgemm=count_gemm;
    block(l,x,1);
    G=orig;
    fprintf(stderr,"one hot M3 step: %d direct launches, %d cuBLAS SGEMMs, %d D2D copies\n",n_launch,n_gemm,n_copy);
    puts("rep,chunk,passes,seconds,microseconds_per_block,known_bytes_s,required_bytes_at_10k");
    for(int rep=0;rep<5;rep++) for(int j=0;j<9;j++) {
        int t=1<<((j+2*rep)%9),iters=32;
        stream_state_reset(&l->work);
        block(l,x,512);block(l,x,t);
        double before=now_sec();
        for(int i=0;i<iters;i++) block(l,x,t);
        double elapsed=now_sec()-before;
        printf("%d,%d,%d,%.7f,%.3f,%.1f,%.3f\n",rep,t,iters,elapsed,1e6*elapsed/iters,
               iters*t/elapsed,1e4*elapsed/iters);
    }
    data_close(&data);stop_live(l);
}
