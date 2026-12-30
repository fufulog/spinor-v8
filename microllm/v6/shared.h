#pragma once
#define main v6_training_main
#include "../src/engine_v2.c"
#undef main
#include <assert.h>
static void init_driver(void) {
    gpu_init();
    g_gemmEx = (cublasGemmEx_fn)sym_req(G.h_cublas,"cublasGemmEx");
    kernels_load("src/kernels_v2.cu","src/kernels_v2.ptx");
    g_fp16=MIXED_HALF;
}
static void from_ckpt(Model *m,const char *file) {
    uint32_t hdr[4];
    FILE *f=fopen(file,"rb");
    if(!f || fread(hdr,4,4,f)!=4 || hdr[0]!=0x53504e31u || (hdr[3]!=4 && hdr[3]!=6)) {
        fprintf(stderr,"Missing or invalid checkpoint %s\n",file);exit(1);
    }
    fclose(f);
    ArmKind kind=(ArmKind)hdr[1];
    assert(kind==ARM_V5_W1024_CHAMP || kind==ARM_V6_RIDGE_5M || kind==ARM_V6_NOHOLO_5M ||
           kind==ARM_V6_PRIOR_5M || kind==ARM_V6_PRIOR_ROT1_5M || kind==ARM_V6_NOHOLO_ROT1_5M ||
           kind==ARM_V7_MID_EMB_5M || kind==ARM_V7_MID_STATE_5M ||
           kind==ARM_V7_6L_BASE_8M || kind==ARM_V7_6L_EMB_8M || kind==ARM_V7_6L_STATE_8M);
    ModelCfg cfg=make_cfg(kind,(int)hdr[3],1);assert(hdr[2]==(unsigned)cfg.dim);
    model_init(m,cfg,42);model_load(m,file);
}
static ByteData open_split(const char* split) {
    assert(!strcmp(split,"val")||!strcmp(split,"test"));
    return data_open(!strcmp(split,"val")?"data/blood_val.bin":"data/blood_test.bin");
}
typedef struct { const uint8_t *p; int id,n; } Window;
static int choose_windows(ByteData d,int len,int cap, Window *w,int max) {
    int id=0,count=0;
    for(size_t off=0;off<d.len;){
        const uint8_t *p=d.data+off,*q=memchr(p,0,d.len-off);
        size_t n=q?(size_t)(q-p):d.len-off;
        off+=n+1;
        if(!n) continue;
        int slots=(int)((n-1)/(size_t)len);
        int k=slots<cap?slots:cap;
        for(int i=0;i<k;i++) {
            if(count==max)return count;
            int j=k<2?0:i*(slots-1)/(k-1);
            w[count++]=(Window){p+(size_t)j*len,id,j};
        }
        ++id;
    }
    return count;
}
static void head_out(Model *m,Workspace *w,int n,CUdeviceptr xr,CUdeviceptr xi) {
    int d=m->cfg.dim;
    gpu_gemm(0,1,n,VOCAB,d,1.0f,xr,ptr_off(m->p,m->emb_r),0.0f,w->logits);
    gpu_gemm(0,1,n,VOCAB,d,1.0f,xi,ptr_off(m->p,m->emb_i),1.0f,w->logits);
}

