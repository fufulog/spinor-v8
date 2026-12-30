// One private CUDA context per CLI process and one active sequence. All
// captured pointers, streams, weights and graph scratch live for its lifetime.
#pragma once
#include "commit10.h"
#include <assert.h>
#include <inttypes.h>
enum { PREFILL10=1024, MAXB10=32, EMIT10=256, CHUNK10=64 };
typedef struct {
    Model model;
    StreamState state;
    FastEngine eng;
    TcVerifier tv;
    RidgeGpuEngine rg;
    CUfunction choices;
    CUgraphExec single[2], chunk[7], post[2][2][MAXB10+1], compile[2];
    int *in,*out,*prefix,*labels;
    int limit;
    LocalSuffixIdx draft;
} GPU10;
static void *pin_gpu10(size_t bytes){
    CUresult (*host_alloc)(void **,size_t,unsigned)=sym_req(G.h_cuda,"cuMemHostAlloc");
    void *p=NULL;CU_CHK(host_alloc(&p,bytes,0));return p;
}
static CUgraphExec finish_graph10(CUstream s){
    CUgraph g=NULL;
    CUgraphExec exec=NULL;
    CU_CHK(FC.cuStreamEndCapture(s,&g));
    CU_CHK(FC.cuGraphInstantiateWithFlags(&exec,g,0));
    CU_CHK(FC.cuGraphDestroy(g));
    return exec;
}
static void record_ridge10(RidgeGpuEngine *r,int A,CUstream stream){
    FastEngine *e=r->E;
    void *p[]={&r->c_targets,&e->c_logits,&r->emb_T,&r->c_phi_r,&r->c_phi_i,
              &r->G,&r->B,&r->d_params,&r->H,&A};
    launch_s(RK.commit_chunk,(unsigned)r->H,1,256,p,stream);
}
static void capture10(GPU10 *a){
    FastEngine *e=&a->eng;
    CUstream s=e->stream;
    RidgeGpuEngine *r=&a->rg;
    StreamState *st=&a->state;
    CU_CHK(G.cuCtxSynchronize());
    ridge_gpu_bind_t1_graphs(r,st);
    for(int online=0;online<2;online++){
        CU_CHK(FC.cuStreamBeginCapture(s,0));
        CU_CHK(FC.cuMemcpyHtoDAsync(e->d_tok,a->in,sizeof(int),s));
        ridge_record_t1_ops(r,st,1,online);
        CU_CHK(FC.cuMemcpyDtoHAsync(a->out,e->d_tok,sizeof(int),s));
        a->single[online]=finish_graph10(s);
    }
    for(int B=8;B<=a->limit;B*=2){
        CU_CHK(FC.cuStreamBeginCapture(s,0));
        CU_CHK(FC.cuMemcpyHtoDAsync(e->c_tok,a->in,B*sizeof(int),s));
        ridge_record_tc_chunk_ops(r,st,B,1,0);
        void *av[]={&e->c_logits,&r->c_targets,&B};
        launch_s(a->choices,(unsigned)((B+7)/8),1,256,av,s);
        CU_CHK(FC.cuMemcpyDtoHAsync(a->out,r->c_targets,B*sizeof(int),s));
        a->chunk[pow2_idx(B)]=finish_graph10(s);
    }
    for(int online=0;online<2;online++)for(int A=1;A<=a->limit;A++){
        for(int partial=0;partial<2;partial++){
            if(!partial && A!=8 && A!=16 && A!=32)continue;
            if(partial && A==a->limit)continue;
            CU_CHK(FC.cuStreamBeginCapture(s,0));
            // Branch before the first use of the old position. The K/V ring,
            // recurrent rollback and rank-A update write disjoint memory.
            CU_CHK(FC.cuEventRecord(e->ev_prep,s));
            CU_CHK(FC.cuStreamWaitEvent(e->stream_loc,e->ev_prep,0));
            if(online){
                CU_CHK(FC.cuStreamWaitEvent(e->stream_holo,e->ev_prep,0));
                record_ridge10(r,A,e->stream_holo);
                CU_CHK(FC.cuEventRecord(e->ev_holo,e->stream_holo));
            }
            record_commit10(e,st,A,A+partial);
            if(online)CU_CHK(FC.cuStreamWaitEvent(s,e->ev_holo,0));
            a->post[online][partial][A]=finish_graph10(s);
        }
    }
    // Source and target arrays hold the complete prefix in pinned memory.
    // Replays never read a buffer the CPU is still filling.
    for(int tail=0;tail<=1;tail++){
        int n=CHUNK10-tail;
        CU_CHK(FC.cuStreamBeginCapture(s,0));
        ridge_record_tc_chunk_ops(r,st,n,0,0);
        record_ridge10(r,n,s);
        a->compile[tail]=finish_graph10(s);
    }
}

static void init10(GPU10 *a,int small){
    gpu_init();
    kernels_load("src/kernels.cu","runs/v10/build/kernels.ptx");
    fast_kernels_load("fast/fast_kernels.cu","runs/v10/build/fast.ptx");
    tc_kernels_load("fast/tc_kernels.cu","runs/v10/build/tc.ptx");
    ridge_gpu_kernels_load("fast/ridge_kernels.cu","runs/v10/build/ridge.ptx");
    a->choices=gpu_fn(gpu_compile_ptx_file("v10/choice.cu","runs/v10/build/choice_named.ptx"),"cutlass_choice10");
    ModelCfg c=small?make_cfg(ARM_TRI_R32_BOLTZ,4,1):make_cfg(ARM_TRI_R32_BOLTZ_10M,8,0);
    model_init(&a->model,c,42);
    model_load(&a->model,small?"ckpts/blood_1p5m_boltz256.bin":"ckpts/blood_10m_m3.bin");
    stream_state_init(&a->state,c);
    fast_engine_init(&a->eng,&a->model,&a->state,FAST_PREC_F16);
    tc_verifier_init(&a->tv,&a->eng);
    ridge_gpu_init(&a->rg,&a->eng,&a->tv);
    a->limit=small?32:16;
    a->in=pin_gpu10(MAXB10*sizeof(int));a->out=pin_gpu10(MAXB10*sizeof(int));
    a->prefix=pin_gpu10(PREFILL10*sizeof(int));a->labels=a->prefix+1;
    capture10(a);
    ridge_gpu_set_params(&a->rg,30.f,4.f,1.f,1.f,4,1,1);
    CU_CHK(FC.cuStreamSynchronize(a->eng.stream));
}
