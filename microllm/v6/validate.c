// Independent invariants under actual FP16 TC execution.
// Does not use the verifier's strict reference switches unless explicitly comparing.
#include "shared.h"

static void get(CUdeviceptr p,float *x,size_t n) { CU_CHK(G.cuMemcpyDtoH(x,p,n*sizeof *x)); }
static double diff(const char* label,const float *a,const float *b,size_t n) {
    double m=0,d2=0,x2=0; size_t mi=0;
    for(size_t i=0;i<n;i++) {
        double d=fabs(a[i]-b[i]);assert(isfinite(d));
        if(d>m) {m=d;mi=i;}
        d2+=d*d;x2+=(double)a[i]*a[i];
    }
    double rel=sqrt(d2/fmax(1e-24,x2));
    printf("%s n=%zu max_abs=%.9g index=%zu rel_l2=%.9g\n",label,n,m,mi,rel);
    fflush(stdout);return rel;
}
static void grad(Model *m,Workspace *w,int *x,int b,int t,int parts,float *out) {
    assert(b%parts==0);
    int n=b/parts;
    for(int a=0;a<parts;a++) {
        CU_CHK(G.cuMemcpyHtoD(w->d_idx,x+a*n*t,n*t*sizeof(int)));
        CU_CHK(G.cuMemcpyHtoD(w->d_tgt,x+a*n*t+1,n*t*sizeof(int)));
        model_forward(m,w,n,t,m->cfg.default_K,1,NULL);
        float loss=model_loss_and_backward_acc(m,w,n,t,m->cfg.default_K,n*t,0,NULL,a==0,parts);
        assert(isfinite(loss));
    }
    get(m->g,out,m->n_params);
}
int main(int argc,char **argv) {
    assert(argc==2);init_driver();
    Model m; from_ckpt(&m,argv[1]);assert(m.cfg.use_ridge);
    Workspace w; ws_init(&w,m.cfg,2,1024,m.cfg.default_K);
    ByteData d=open_split("val");
    enum {N=1024};
    int x[2*N+1];for(int j=0;j<=2*N;j++)x[j]=d.data[3000+j];
    size_t np=m.n_params;
    float *a=malloc(np*sizeof(float)),*b=malloc(np*sizeof(float));
    assert(a&&b);
    // These values are exactly representable in binary16 and not all in BF16.
    float sent[4]={1.0f,1.0009765625f,1.00390625f,-0.0625f}; int n=4;
    CU_CHK(G.cuMemcpyHtoD(w.tmpr,sent,sizeof sent));
    void *pack[]={&w.tmpr,&w.tmpi,&n};
    launch1d(K.f32_to_half_vec,4,32,pack);
    uint16_t raw[4]={0}; CU_CHK(G.cuMemcpyDtoH(raw,w.tmpi,sizeof raw));
    assert(raw[0]==0x3c00 && raw[1]==0x3c01 && raw[2]==0x3c04 && raw[3]==0xac00);
    launch1d(K.f32_to_bf16_vec,4,32,pack);
    CU_CHK(G.cuMemcpyDtoH(raw,w.tmpi,sizeof raw));assert(raw[0]==0x3f80 && raw[1]==0x3f80);
    puts("FP16 and BF16 sentinel bits pass");
    CU_CHK(G.cuMemcpyHtoD(w.d_idx,x,N*sizeof(int)));
    model_forward(&m,&w,1,N,m.cfg.default_K,0,NULL);
    get(w.logits,a,N*256);
    int cuts[]={1,15,16,17,30,31,32,33,257,511,512,513,1008,1023};
    for(size_t i=0;i<sizeof cuts/sizeof *cuts;i++) {
        int xx[N],c=cuts[i];
        for(int j=0;j<N;j++)xx[j]=j<c?x[j]:(x[j]+19)%256;
        CU_CHK(G.cuMemcpyHtoD(w.d_idx,xx,sizeof xx));
        model_forward(&m,&w,1,N,m.cfg.default_K,0,NULL);
        get(w.logits,b,N*256);
        assert(!memcmp(a,b,(size_t)c*256*4));
        assert(memcmp(a+c*256,b+c*256,(size_t)(N-c)*256*4));
    }
    puts("14 future perturbations bit-exact before cut and sensitive after");
    CU_CHK(G.cuMemcpyHtoD(w.d_idx,x,N*sizeof(int)));
    g_no_4s=1;model_forward(&m,&w,1,N,m.cfg.default_K,0,NULL);get(w.logits,b,N*256);
    assert(diff("serial-v-parallel",a,b,N*256)<0.002);
    g_no_4s=0;
    CUmodule mod=gpu_compile_ptx_file("runs/v6/build/memory.cu","runs/v6/build/memory.ptx");
    CUfunction rls=gpu_fn(mod,"v6_rls_replay");
    int H=m.cfg.n_heads,c=16;
    CUdeviceptr er=ptr_off(m.p,m.emb_r),ei=ptr_off(m.p,m.emb_i);
    CUdeviceptr rl=ptr_off(m.p,m.ridge_log_lam),ga=ptr_off(m.p,m.ridge_alpha);
    CUdeviceptr a0r=m.cfg.use_ridge==2?ptr_off(m.p,m.ridge_A0r):0;
    CUdeviceptr a0i=m.cfg.use_ridge==2?ptr_off(m.p,m.ridge_A0i):0;
    for(int T=15;T<=1024;T=T==15?16:T==16?17:T==17?39:T==39?1024:1025) {
        model_forward(&m,&w,1,T,m.cfg.default_K,0,NULL);
        int z=T*H*32;
        get(w.fn_r,a,z);get(w.fn_i,a+z,z);
        for(int half=0;half<=1;half++) {
            void *args[]={&w.ridge.xr,&w.ridge.xi,&w.ridge.pr,&w.ridge.pi,&w.d_idx,&er,&ei,&rl,&ga,
                          &a0r,&a0i,&w.fn_r,&w.fn_i,&T,&H,&c,&half};
            launch_grid(rls,1,H,256,args);get(w.fn_r,b,z);get(w.fn_i,b+z,z);
            double e=diff(half?"Cholesky-v-RLS16":"Cholesky-v-RLS32",a,b,2*z);
            assert(e<(half?0.01:1e-5));
        }
    }
    // Strict FP32 isolates accumulation errors from matrix multiply rounding.
    g_fp16=MIXED_NONE;g_use_ref_boltz=1;BLAS_CHK(G.cublasSetMathMode(G.blas,0));
    grad(&m,&w,x,2,128,1,a);grad(&m,&w,x,2,128,2,b);
    double accum=diff("strict-grad-two-microbatches",a,b,np);
    diff("strict-ridge-grads",a+m.ridge_log_lam,b+m.ridge_log_lam,2*H);
    g_fp16=MIXED_HALF;g_use_ref_boltz=0;
    grad(&m,&w,x,2,1024,1,a);grad(&m,&w,x,2,1024,2,b);
    double rel=diff("fp16-grad-two-microbatches",a,b,np);
    diff("fp16-ridge-grads",a+m.ridge_log_lam,b+m.ridge_log_lam,2*H);
    assert(accum<1e-4 && rel<0.01);
    free(a);free(b);ws_free(&w);model_free(&m);data_close(&d);
    return 0;
}
