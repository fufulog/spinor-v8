// Reuse the original batch size, PTX, checkpoints, precision and window order.
// No optimization step or per-label input. Compare every original conditional
// against its archived path, then perturb future input bytes on a whole batch.
#define main frozen_training_main
#ifdef SCORE_V5
#include "../src/engine_v2.c"
#define KIND "v5"
#else
#include "../src/engine.c"
#define KIND "m3"
#endif
#undef main
#include "../probes/episodic/probe.h"
#include "phase.h"
#include <assert.h>
enum { NB=4 };
static float err;
static int host[NB*SEQ];
static float logits[NB*SEQ*256],a[NB*SEQ*256],b[NB*SEQ*256],u[NB*SEQ*256],v[NB*SEQ*256];
static PState block[NB*SEQ],ref[NB*SEQ];

static void capture(Model *m,Workspace *w,const ByteData *data,const PathRow *row,int count,int perturb) {
    int dim=m->cfg.dim;
    int mid=m->cfg.n_layers/2;
    for(int j=0;j<count;j++) {
        if((size_t)row[j].window_start+SEQ>=data->len) exit(2);
        for(int k=0;k<SEQ;k++)
            host[j*SEQ+k]=data->data[row[j].window_start+k]^((perturb && k>=1536)?0x5a:0);
    }
    CU_CHK(G.cuMemcpyHtoD(w->d_idx,host,(size_t)count*SEQ*sizeof(int)));
    model_forward(m,w,count,SEQ,m->cfg.default_K,0,NULL);
    size_t bytes=(size_t)count*SEQ*dim*sizeof(float);
    CU_CHK(G.cuMemcpyDtoH(logits,w->logits,(size_t)count*SEQ*256*sizeof(float)));
    CU_CHK(G.cuMemcpyDtoH(a,w->S[mid].n1_r,bytes));
    CU_CHK(G.cuMemcpyDtoH(b,w->S[mid].n1_i,bytes));
    CU_CHK(G.cuMemcpyDtoH(u,w->fn_r,bytes));
    CU_CHK(G.cuMemcpyDtoH(v,w->fn_i,bytes));
    for(int j=0;j<count;j++) for(int k=0;k<(perturb?1536:SEQ);k++) {
        int t=j*SEQ+k;const float *z=logits+t*256;
        phase_encode(block+t,dim,a+t*dim,b+t*dim,u+t*dim,v+t*dim,z);
        if(perturb && memcmp(ref+t,block+t,sizeof(PState))) {
            fprintf(stderr,"future input affected key %d\n",t); exit(1);
        }
        if(k>=SEQ-SCORED) {
            int y=data->data[row[j].window_start+k+1];
            double peak=z[block[t].choice[0]],mass[256];
            for(int i=0;i<256;i++) mass[i]=exp((double)z[i]-peak);
            unsigned start=0;
            for(int bit=0;bit<8;bit++) {
                unsigned half=128>>bit;
                double left=0,right=0;
                for(unsigned i=start;i<start+half;i++) {left+=mass[i];right+=mass[i+half];}
                float d=(float)(log(right)-log(left))-row[j].logit[k-SEQ+SCORED][bit];
                if(!isfinite(d)||fabsf(d)>1e-4f) {
                    fprintf(stderr,"parent mismatch at %d bit %d: %.7g\n",t,bit,d);exit(1);
                }
                err=fmaxf(err,fabsf(d));
                if(y&half) start+=half;
            }
        }
    }
}
int main(int argc,char **argv) {
    if(argc!=3 || (strcmp(argv[1],"train") && strcmp(argv[1],"val") && strcmp(argv[1],"test"))) return 2;
    char file[256];
    snprintf(file,sizeof file,"runs/daughter/paths/%s.%s.bin",KIND,argv[1]);
    ByteData paths=data_open(file);
    snprintf(file,sizeof file,"data/blood_%s.bin",argv[1]);
    ByteData data=data_open(file);
    if(paths.len%sizeof(PathRow)) return 1;
    size_t n=paths.len/sizeof(PathRow);const PathRow *p=(const PathRow*)paths.data;
    gpu_init();
#ifdef SCORE_V5
    g_gemmEx=(cublasGemmEx_fn)sym_req(G.h_cublas,"cublasGemmEx");
    g_fp16=1;
    kernels_load("src/kernels_v2.cu","src/kernels_v2.ptx");
    ModelCfg cfg=make_cfg(ARM_V5_W1024_CHAMP,4,1);
    const char *ck="ckpts/blood_v5_w1024_memory.bin";
#else
    kernels_load("src/kernels.cu","src/kernels.ptx");
    ModelCfg cfg=make_cfg(ARM_TRI_R32_BOLTZ_10M,8,0);
    const char *ck="ckpts/blood_10m_m3.bin";
#endif
    if(cfg.dim!=128 && cfg.dim!=256) return 1;
    Model m;Workspace work;
    model_init(&m,cfg,42);model_load(&m,ck);
    ws_init(&work,cfg,NB,SEQ,cfg.default_K);
    FILE *out=fopen(argv[2],"wbx");if(!out) {perror(argv[2]);return 1;}
    double t=now_sec();
    for(size_t r=0;r<n;r+=NB) {
        int count=n-r<NB?(int)(n-r):NB;
        capture(&m,&work,&data,p+r,count,0);
        if(fwrite(block,sizeof(PState),count*SEQ,out)!=(size_t)count*SEQ) return 1;
        if(!r) {
            memcpy(ref,block,sizeof ref);
            capture(&m,&work,&data,p+r,count,1);
            fprintf(stderr,"%s future perturbation passed, %d identical query states\n",KIND,count*1536);
        }
        if((r+NB)%512==0) fprintf(stderr,"%s %zu/%zu windows, %.1f kB/s\n",KIND,r+NB,n,
             ((r+NB)*SEQ/1000.)/(now_sec()-t));
    }
    if(fclose(out)) return 1;
    fprintf(stderr,"%s %s %zu windows, max archived logit change %.7g, %.2fs\n",KIND,argv[1],n,err,now_sec()-t);
    ws_free(&work);model_free(&m);data_close(&paths);data_close(&data);return 0;
}
