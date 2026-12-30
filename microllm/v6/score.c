// File-stratified checkpoint and read-path comparisons on identical windows.
#include "shared.h"
enum { BS=4, LEN=1024, COUNT=4096 };
static Window samples[COUNT];
static int ids[BS*LEN],targets[BS*LEN];
static float stats[BS*LEN][2];
static const char *route[]={"native","muted","rls32","rls16","online16","pcg2","pcg3","pcg4","pcg8","pcg16"};
enum { NROUTES=sizeof route/sizeof *route };
int main(int argc,char **argv) {
    if(argc<4 || argc>6) {
        fprintf(stderr,"Usage: score CHECKPOINT val|test FRESH_CSV [max_windows] [native|ablate|full|bf16]\n");
        return 1;
    }
    int max=argc>4?atoi(argv[4]):COUNT;
    const char* mode=argc>5?argv[5]:"full";
    assert(max>0 && max<=COUNT);
    ByteData d=open_split(argv[2]);
    int N=choose_windows(d,LEN,4,samples,max);
    init_driver();
    Model m;from_ckpt(&m,argv[1]);
    if(!strcmp(mode,"bf16"))g_fp16=MIXED_BFLOAT;
    int T=LEN,H=m.cfg.n_heads;
    Workspace w;ws_init(&w,m.cfg,BS,LEN,m.cfg.default_K);
    CUmodule mod=gpu_compile_ptx_file("runs/v6/build/memory.cu","runs/v6/build/memory.ptx");
    CUfunction snap=gpu_fn(mod,"v6_snapshot"),readpcg=gpu_fn(mod,"v6_read_pcg");
    CUfunction rls=gpu_fn(mod,"v6_rls_replay"),metrics=gpu_fn(mod,"v6_metrics");
    CUdeviceptr er=ptr_off(m.p,m.emb_r),ei=ptr_off(m.p,m.emb_i);
    CUdeviceptr rl=ptr_off(m.p,m.ridge_log_lam),ga=ptr_off(m.p,m.ridge_alpha);
    CUdeviceptr a0r=m.cfg.use_ridge==2?ptr_off(m.p,m.ridge_A0r):0;
    CUdeviceptr a0i=m.cfg.use_ridge==2?ptr_off(m.p,m.ridge_A0i):0;
    CUdeviceptr out=gpu_alloc(sizeof stats);
    FILE *f=fopen(argv[3],"wx"); if(!f){perror(argv[3]);return 1;}
    fprintf(f,"file,window,route,bytes,bits,first16,last256,top_hit\n");
    int nr=!m.cfg.use_ridge || !strcmp(mode,"native") ? 1 : !strcmp(mode,"ablate") ? 2 : NROUTES;
    double bits[NROUTES]={0},t0=now_sec();
    int kk[]={2,3,4,8,16};
    for(int k=0;k<N;k+=BS) {
        int b=N-k<BS?N-k:BS,n=b*T;
        for(int j=0;j<n;j++) {
            const uint8_t *p=samples[k+j/T].p+j%T;
            ids[j]=p[0];targets[j]=p[1];
        }
        CU_CHK(G.cuMemcpyHtoD(w.d_idx,ids,n*sizeof(int)));
        CU_CHK(G.cuMemcpyHtoD(w.d_tgt,targets,n*sizeof(int)));
        model_forward(&m,&w,b,T,m.cfg.default_K,0,NULL);
        if(nr>2) {
            void *a[]={&w.ridge.pr,&w.ridge.pi,&w.d_idx,&er,&ei,&rl,&a0r,&a0i,&w.ridge.Lr,&w.ridge.Br,&T,&H};
            launch_grid(snap,b,H,256,a);
        }
        for(int q=0;q<nr;q++) {
            if(q==1)head_out(&m,&w,n,w.ridge.xr,w.ridge.xi);
            if(q>=2) {
                if(q<5) {
                    int chunk=q==4?1:16, half=q!=2;
                    void *a[]={&w.ridge.xr,&w.ridge.xi,&w.ridge.pr,&w.ridge.pi,&w.d_idx,&er,&ei,&rl,&ga,
                               &a0r,&a0i,&w.fn_r,&w.fn_i,&T,&H,&chunk,&half};
                    launch_grid(rls,b,H,256,a);
                } else {
                    void *a[]={&w.ridge.xr,&w.ridge.xi,&w.ridge.pr,&w.ridge.pi,&rl,&ga,&w.ridge.Lr,&w.ridge.Br,
                               &w.fn_r,&w.fn_i,&T,&H,&kk[q-5]};
                    launch_grid(readpcg,n,H,256,a);
                }
                head_out(&m,&w,n,w.fn_r,w.fn_i);
            }
            void *a[]={&w.logits,&w.d_tgt,&out};
            launch_grid(metrics,n,1,256,a);
            CU_CHK(G.cuMemcpyDtoH(stats,out,n*sizeof *stats));
            for(int j=0;j<b;j++) {
                double sum=0,first=0,tail=0;
                int correct=0;
                for(int t=0;t<T;t++) {
                    double v=stats[j*T+t][0];
                    assert(isfinite(v) && v>=-1e-4);
                    sum+=v;
                    if(t<16)first+=v;
                    if(t>=T-256)tail+=v;
                    correct+=(int)stats[j*T+t][1];
                }
                bits[q]+=sum;
                fprintf(f,"%d,%d,%s,%d,%.10f,%.10f,%.10f,%d\n",samples[k+j].id,samples[k+j].n,
                        route[q],T,sum,first,tail,correct);
            }
        }
    }
    if(fclose(f))return 1;
    printf("%s %s, %d windows, %.2fs\n",ARM_NAMES[m.cfg.kind],argv[2],N,now_sec()-t0);
    for(int q=0;q<nr;q++)printf("  %-10s %.7f BPB\n",route[q],bits[q]/(N*T));
    ws_free(&w);model_free(&m);data_close(&d);
    return 0;
}
