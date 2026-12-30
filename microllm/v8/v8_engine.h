// Actual V6 checkpoint loader and transactional CUDA graph engine.
// Include v6/shared.h first. Build via make -f v6/Makefile.
#pragma once
#include <stddef.h>
#include "api.h"
#include "v8_layout.h"
static VP vpack(float a,float b) {
    _Float16 x[2]={a,b};unsigned z;
    memcpy(&z,x,sizeof z);return z;
}
static float vsoft(float x) {return x>20?x:log1pf(expf(x));}
static VC coord(const float *a,size_t r,size_t i,int d){return (VC){a[r+d],a[i+d]};}
// Row-major matrices become lane-major 16x8 A fragments for complex mma.
// The activation stride is logical K. Conjugate the desired weight so that
// a real dot gives the real component with no doubling of weight storage.
static void vm_pack(VP *dst,int row0,int rows,int K,const float *r,const float *i,int conj) {
    assert(K%8==0);
    for(int n=0;n<rows;n++)for(int k=0;k<K;k++){
        int row=n+row0;
        int lane=(row&7)*4+(k&3);
        int off=((row/16*(K/8)+k/8)*32+lane)*4+((k&4)?2:0)+((row&8)?1:0);
        dst[off]=vpack(r[n*K+k],conj?i[n*K+k]:-i[n*K+k]);
    }
}
static VDirac vdirac(const float* p) {
    float c=cosf(p[4]),s=sinf(p[4]),cp=cosf(p[5]),sp=sinf(p[5]),cs=cosf(p[6]),ss=sinf(p[6]);
    VDirac d={{{p[0],p[1]},{p[2],p[3]}},
            {{c*cp,c*sp},{s*cs,s*ss},{-s*cs,s*ss},{c*cp,-c*sp}},
            {{p[7],p[8]},{p[9],p[10]}}};
    return d;
}
static void vfill(VWeights *w, Model *m) {
    assert(m->cfg.n_layers>=1 && m->cfg.n_layers<=VMAXL && m->cfg.dim==VD && m->cfg.ffn_dim==VF);
    assert(m->cfg.use_ngram==VNG && m->cfg.ng_dim==VN && (m->cfg.loc_w==VW || VW==8192) && !m->cfg.use_holo);
    float *p=malloc(4*m->n_params);assert(p);CU_CHK(G.cuMemcpyDtoH(p,m->p,m->n_params*4));
    for(size_t k=0;k<m->n_params;k++)assert(isfinite(p[k]));
    for(int i=0;i<256;i++)for(int d=0;d<VD;d++) {
        int j=i*VD+d;w->emb[i][d]=vpack(p[m->emb_r+j],p[m->emb_i+j]);
    }
    for(int i=0;i<VNG;i++)for(int d=0;d<VN;d++){
        int j=i*VN+d;w->table[i][d]=vpack(p[m->ng_tab_r+j],p[m->ng_tab_i+j]);
    }
    vm_pack(w->whead,0,256,VD,p+m->emb_r,p+m->emb_i,1);
    vm_pack(w->wng,0,VD,VN,p+m->wngr,p+m->wngi,0);
    vm_pack(w->wng,VD,VD,VN,p+m->wng1r,p+m->wng1i,0);
    vm_pack(w->wng,2*VD,VD,VN,p+m->wngor,p+m->wngoi,0);
    w->ngbias[0]=p[m->ng_bias];w->ngbias[1]=p[m->ng1_bias];w->ngbias[2]=p[m->ngo_bias];
    w->nl=m->cfg.n_layers; assert(w->nl>=1 && w->nl<=VMAXL);
    for(int j=0;j<=w->nl;j++)w->depth[j]=coord(p,m->depth_ar,m->depth_ai,j);
    for(int j=0;j<7;j++)w->amp[j]=coord(p,m->ng_wr,m->ng_wi,j);
    memcpy(w->norm,p+m->norm_f,sizeof w->norm);
    if(m->cfg.use_ridge){
        memcpy(w->rl,p+m->ridge_log_lam,sizeof w->rl);
        memcpy(w->alpha,p+m->ridge_alpha,sizeof w->alpha);
        if(m->cfg.use_ridge==2){
            for(int h=0;h<VH;h++)for(int i=0;i<1024;i++){
                int j=h*1024+i;
                w->A0[h][i]=vpack(p[m->ridge_A0r+j],p[m->ridge_A0i+j]);
            }
        }
    }
    for(int l=0;l<w->nl;l++) {
        VLayer *a=w->layer+l; LayerOff *o=m->L+l;
        vm_pack(a->wqkv,0,VD,VD,p+o->wqr,p+o->wqi,0);
        vm_pack(a->wqkv,VD,VD,VD,p+o->wkr,p+o->wki,0);
        vm_pack(a->wqkv,2*VD,VD,VD,p+o->wvr,p+o->wvi,0);
        vm_pack(a->wqkv,3*VD,VH,VD,p+o->ctrl_w,p+o->ctrl_wi,1);
        vm_pack(a->wqkv,3*VD+VH,VH,VD,p+o->loc_dg_wr,p+o->loc_dg_wi,1);
        vm_pack(a->wo,0,VD,VD,p+o->wor,p+o->woi,0);
        vm_pack(a->wu,0,VF,VD,p+o->w1r,p+o->w1i,0);
        vm_pack(a->wu,VF,VF,VD,p+o->w2r,p+o->w2i,0);
        vm_pack(a->wd,0,VD,VF,p+o->w3r,p+o->w3i,0);
        a->vlam=l?0.5f/(1+expf(-p[o->vlam])):0;
        memcpy(a->omega,p+o->loc_omega,sizeof a->omega);
        memcpy(a->ctrl,p+o->ctrl_b,sizeof a->ctrl);
        memcpy(a->dgb,p+o->loc_dg_b,sizeof a->dgb);
        memcpy(a->gain,p+o->loc_gain,sizeof a->gain);
        memcpy(a->sink,p+o->loc_sink,sizeof a->sink);
        memcpy(a->hn,p+o->head_norm,sizeof a->hn);
        memcpy(a->eg,p+o->ema_gain,sizeof a->eg);
        for(int h=0;h<VH;h++) {
            a->geo[h]=vsoft(p[o->geo_gamma+h]);
            a->qsh[h]=0.5f*vsoft(p[o->q_sharp+h]);
            a->ksh[h]=0.5f*vsoft(p[o->k_sharp+h]);
            a->beta[h]=vsoft(p[o->loc_beta+h]);
            a->eb[h]=vsoft(p[o->ema_beta+h]);
            for(int j=-1;j<8;j++) {
                int e=8*h+j;
                if(j>=0)a->ea[e]=1/(1+expf(-p[o->ema_alpha+e]));
                int off=j<0?h*64:e*32;
                size_t r=j<0?o->geo_pole:o->ema_zr,i=j<0?o->geo_pole+32:o->ema_zi;
                double sum=1e-6;
                for(int k=0;k<32;k++){
                    double x=p[r+off+k],y=p[i+off+k];sum+=x*x+y*y;
                }
                float norm=1/sqrt(sum);
                for(int k=0;k<32;k++) {
                    VC z={p[r+off+k]*norm,p[i+off+k]*norm};
                    if(j<0)a->pole[h*32+k]=z;
                    else {a->eR[off+k]=z.x;a->eI[off+k]=z.y;}
                }
            }
        }
        for(int d=0;d<VD;d++)for(int j=0;j<3;j++)a->shift[j][d]=coord(p,o->kshift_r,o->kshift_i,j*VD+d);
        for(int j=0;j<2;j++) {
            VSub *b=a->part+j;
            memcpy(b->norm,p+(j?o->norm2:o->norm1),sizeof b->norm);
            b->mix=vdirac(p+(j?o->dirac_f:o->dirac_m));
            int taps=j?4:8;
            for(int d=0;d<VD;d++) {
                for(int k=0;k<taps;k++)b->conv[k][d]=coord(p,j?o->fconv_r:o->conv_r,j?o->fconv_i:o->conv_i,d*taps+k);
                b->a[d]=coord(p,j?o->fkerr_ar:o->bilin_ar,j?o->fkerr_ai:o->bilin_ai,d);
                b->b[d]=coord(p,j?o->fkerr_br:o->bilin_br,j?o->fkerr_bi:o->bilin_bi,d);
            }
        }
    }
    free(p);
}
typedef void *V_CUarray;
typedef unsigned long long V_CUtexObject;
typedef struct {
    size_t Width, Height, Depth;
    int Format;
    unsigned int NumChannels, Flags;
} V_CUDA_ARRAY3D_DESC;
typedef struct {
    size_t srcXInBytes, srcY; int srcMemoryType;
    const void *srcHost; CUdeviceptr srcDevice; V_CUarray srcArray; size_t srcPitch;
    size_t dstXInBytes, dstY; int dstMemoryType;
    void *dstHost; CUdeviceptr dstDevice; V_CUarray dstArray; size_t dstPitch;
    size_t WidthInBytes, Height;
} V_CUDA_MEMCPY2D;
typedef struct {
    int resType;
    union { struct { V_CUarray hArray; } array; struct { int reserved[32]; } pad; } res;
    unsigned int flags;
} V_CUDA_RES_DESC;
typedef struct {
    int addressMode[3]; int filterMode; unsigned int flags, maxAnisotropy;
    int mipmapFilterMode; float mipmapLevelBias, minMipmapLevelClamp, maxMipmapLevelClamp;
    float borderColor[4]; int reserved[12];
} V_CUDA_TEX_DESC;
static struct {
    int loaded;
    CUresult (*cuArray3DCreate)(V_CUarray *, const V_CUDA_ARRAY3D_DESC *);
    CUresult (*cuArrayDestroy)(V_CUarray);
    CUresult (*cuMemcpy2DAsync)(const V_CUDA_MEMCPY2D *, CUstream);
    CUresult (*cuTexObjectCreate)(V_CUtexObject *, const V_CUDA_RES_DESC *, const V_CUDA_TEX_DESC *, const void *);
    CUresult (*cuTexObjectDestroy)(V_CUtexObject);
} VTMU_API = {0};
static void vtmu_api_init(void) {
    if (VTMU_API.loaded) return;
    void *h = dlopen("libcuda.so.1", RTLD_LAZY);
    assert(h);
    VTMU_API.cuArray3DCreate = dlsym(h, "cuArray3DCreate_v2");
    VTMU_API.cuArrayDestroy = dlsym(h, "cuArrayDestroy");
    VTMU_API.cuMemcpy2DAsync = dlsym(h, "cuMemcpy2DAsync_v2");
    VTMU_API.cuTexObjectCreate = dlsym(h, "cuTexObjectCreate");
    VTMU_API.cuTexObjectDestroy = dlsym(h, "cuTexObjectDestroy");
    assert(VTMU_API.cuArray3DCreate && VTMU_API.cuArrayDestroy && VTMU_API.cuMemcpy2DAsync
           && VTMU_API.cuTexObjectCreate && VTMU_API.cuTexObjectDestroy);
    VTMU_API.loaded = 1;
}
typedef struct {
    CUdeviceptr w,s,b,far,Rr[VMAXL],Ri[VMAXL];
    CUmodule mod;
    CUstream stream,loc;
    CUevent start,finish;
    CUgraphExec graph[2][2][VT+1],repair[VT];
    int live,pcg,rot,nl,horizon;
    int far_mode,far_k,far_h;
    int far_lay_heads[VMAXL];
    uint64_t far_mask;
    CUdeviceptr profile; int rep;
    /* A hot FP16 ring plus horizontally tiled cold KV. */
    int tmu_on, tmu_max_tok, tmu_horizon, tmu_pos, tmu_committed;
    CUdeviceptr tmu_dev, tmu_G, tmu_stage_k, tmu_stage_v;
    V_CUarray tmu_arrK[VMAXL], tmu_arrV[VMAXL];
    V_CUtexObject tmu_texK[VMAXL], tmu_texV[VMAXL];
} VEngine;
#define VB(e,field) ((e)->b + offsetof(VBuf,field))
#define VS_PTR(e,field) ((e)->s + offsetof(VState,field))
static const char *g_v8_cu_override = NULL;
static const char *g_v8_ptx_override = NULL;
static void vinit(VEngine *e,Model *m) {
    memset(e,0,sizeof *e);
    fast_cuda_api_init();CU_CHK(FC.cuStreamCreate(&e->stream,1));CU_CHK(FC.cuStreamCreate(&e->loc,1));
    CU_CHK(FC.cuEventCreate(&e->start,2));CU_CHK(FC.cuEventCreate(&e->finish,2));
    if (g_v8_cu_override && g_v8_cu_override[0] && g_v8_ptx_override && g_v8_ptx_override[0]) {
        e->mod=gpu_compile_ptx_file(g_v8_cu_override, g_v8_ptx_override);
    } else {
#ifdef V8_CTX8K
        e->mod=gpu_compile_ptx_file("runs/v8/build/v8_stream_8k.cu","runs/v8/build/v8_stream_8k.ptx");
#else
        e->mod=gpu_compile_ptx_file("runs/v8/build/v8_stream.cu","runs/v8/build/v8_stream.ptx");
#endif
    }
    e->w=gpu_alloc(sizeof(VWeights));e->s=gpu_alloc(sizeof(VState));e->b=gpu_alloc(sizeof(VBuf));
    gpu_zero(e->b,sizeof(VBuf)/4);
    size_t sizes[]={sizeof(VWeights),sizeof(VLayer),sizeof(VState),sizeof(VBuf),sizeof(VRec),sizeof(VMemory),sizeof(VFarState)},returned[7];
    void *params[]={&e->b};
    launch_grid(gpu_fn(e->mod,"v6_sizes"),1,1,1,params);
    CU_CHK(G.cuMemcpyDtoH(returned,e->b,sizeof returned));
    for(int i=0;i<7;++i)if(sizes[i]!=returned[i]) {
        fprintf(stderr,"CUDA struct %d size %zu vs host %zu\n",i,returned[i],sizes[i]);exit(1);
    }
    VWeights *host=calloc(1,sizeof *host);assert(host);vfill(host,m);
    CU_CHK(G.cuMemcpyHtoD(e->w,host,sizeof *host));free(host);
    e->live=m->cfg.use_ridge>0;
    e->rot=m->cfg.ortho_rot;
    e->nl=m->cfg.n_layers; assert(e->nl>=1 && e->nl<=VMAXL);
    int hp=VH*16;
    for(int j=0;j<e->nl;j++) {
        CUdeviceptr eta=ptr_off(m->p,m->L[j].eta),om=ptr_off(m->p,m->L[j].omega),rg=ptr_off(m->p,m->L[j].raw_gamma);
        e->Rr[j]=gpu_alloc(hp*4*sizeof(float));e->Ri[j]=gpu_alloc(hp*4*sizeof(float));
        void* args[]={&eta,&om,&rg,&e->Rr[j],&e->Ri[j],&hp};
        launch1d(K.sl2c_build_rotors,hp,64,args);
    }
    CU_CHK(G.cuCtxSynchronize());
}
static void vclear_graphs(VEngine *e) {
    for(int p=0;p<2;p++)for(int sp=0;sp<2;sp++)for(int t=0;t<=VT;t++)
        if(e->graph[p][sp][t]){FC.cuGraphExecDestroy(e->graph[p][sp][t]);e->graph[p][sp][t]=0;}
    for(int t=0;t<VT;t++)
        if(e->repair[t]){FC.cuGraphExecDestroy(e->repair[t]);e->repair[t]=0;}
}
static void vset_horizon(VEngine *e,int horizon) {
    e->horizon=horizon;
    CU_CHK(FC.cuMemcpyHtoDAsync(VS_PTR(e,horizon),&horizon,sizeof horizon,e->stream));
    CU_CHK(FC.cuStreamSynchronize(e->stream));
}
// Enable Clue Sheet 2 streaming far-history attention on selected (layer,head) bits of mask64:
// bit (l*VH + h) == 1 activates far-history routing on layer l, head h (<= VFAR_MAX active).
// mode: 0=off, 1=sparse top-k (_nt), 2=full Clue2 (+tail binary merge).
static void vfar_enable(VEngine *e,int mode,int k_top,int h_far,uint64_t mask64) {
    assert(mode>=0 && mode<=2);
    assert(k_top>=0 && k_top<=16);
    assert(h_far>=VW && h_far<=8192);
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    vclear_graphs(e);
    e->far_mode=mode; e->far_k=k_top; e->far_h=h_far; e->far_mask=mask64;
    memset(e->far_lay_heads,0,sizeof e->far_lay_heads);
    if(mode==0 || mask64==0ULL) {
        unsigned long long z=0ULL;
        CU_CHK(FC.cuMemcpyHtoDAsync(VS_PTR(e,far_dev),&z,sizeof z,e->stream));
        CU_CHK(FC.cuStreamSynchronize(e->stream));
        return;
    }
    if(!e->far) e->far=gpu_alloc(sizeof(VFarState));
    VFarState *hf=calloc(1,sizeof *hf); assert(hf);
    hf->mode=mode; hf->k_top=k_top; hf->h_far=h_far;
    for(int l=0;l<VMAXL;l++)for(int h=0;h<VH;h++)hf->slot_of[l][h]=-1;
    for(int l=0;l<e->nl;l++)for(int h=0;h<VH;h++) {
        if((mask64 >> (l*VH+h)) & 1ULL) {
            assert(hf->n_active < VFAR_MAX);
            int sl=hf->n_active++;
            hf->slot_of[l][h]=sl;
            hf->lay_hlist[l][hf->lay_heads[l]++]=h;
            e->far_lay_heads[l]=hf->lay_heads[l];
        }
    }
    CU_CHK(G.cuMemcpyHtoD(e->far,hf,sizeof *hf));
    free(hf);
    unsigned long long fdev=(unsigned long long)e->far;
    CU_CHK(FC.cuMemcpyHtoDAsync(VS_PTR(e,far_dev),&fdev,sizeof fdev,e->stream));
    CU_CHK(FC.cuStreamSynchronize(e->stream));
}
static void vtmu_free(VEngine *e) {
    if (!e->tmu_on) return;
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    vclear_graphs(e);
    for (int l = 0; l < e->nl; l++) {
        if (e->tmu_texK[l]) VTMU_API.cuTexObjectDestroy(e->tmu_texK[l]);
        if (e->tmu_texV[l]) VTMU_API.cuTexObjectDestroy(e->tmu_texV[l]);
        if (e->tmu_arrK[l]) VTMU_API.cuArrayDestroy(e->tmu_arrK[l]);
        if (e->tmu_arrV[l]) VTMU_API.cuArrayDestroy(e->tmu_arrV[l]);
        e->tmu_texK[l] = e->tmu_texV[l] = 0;
        e->tmu_arrK[l] = e->tmu_arrV[l] = NULL;
    }
    if (e->tmu_dev) { G.cuMemFree(e->tmu_dev); e->tmu_dev = 0; }
    if (e->tmu_G)   { G.cuMemFree(e->tmu_G);   e->tmu_G = 0; }
    if (e->tmu_stage_k) { G.cuMemFree(e->tmu_stage_k); e->tmu_stage_k = 0; }
    if (e->tmu_stage_v) { G.cuMemFree(e->tmu_stage_v); e->tmu_stage_v = 0; }
    e->tmu_on = 0; e->tmu_max_tok = 0; e->tmu_horizon = 0; e->tmu_pos = 0; e->tmu_committed = 0;
}
static void vtmu_enable(VEngine *e, int max_tok, int horizon) {
    assert(max_tok >= 1024 && (max_tok & (max_tok - 1)) == 0);
    assert(horizon >= VW && horizon <= max_tok);
    vtmu_api_init();
    if (e->tmu_on) vtmu_free(e);
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    vclear_graphs(e);
    VTMUDev hd;
    memset(&hd, 0, sizeof hd);
    V_CUDA_ARRAY3D_DESC ad;
    memset(&ad, 0, sizeof ad);
    ad.Width = (size_t)VD * ((max_tok - 1) / VTMU_ROWS + 1);
    ad.Height = max_tok < VTMU_ROWS ? max_tok : VTMU_ROWS;
    int max_w, max_h;
    CU_CHK(G.cuDeviceGetAttribute(&max_w, 22, G.dev));
    CU_CHK(G.cuDeviceGetAttribute(&max_h, 23, G.dev));
    if (ad.Width > (size_t)max_w || ad.Height > (size_t)max_h) {
        fprintf(stderr, "KV texture %zux%zu exceeds device limit %dx%d\n",
                ad.Width, ad.Height, max_w, max_h);
        exit(2);
    }
#ifdef V8_KV_FP16
    ad.Format = 0x10; /* CU_AD_FORMAT_HALF */
#else
    ad.Format = 0x9a; /* CU_AD_FORMAT_BC5_SNORM (verified SM 12.0) */
#endif
    ad.NumChannels = 2; ad.Flags = 0;
    V_CUDA_TEX_DESC td;
    memset(&td, 0, sizeof td);
    td.addressMode[0] = td.addressMode[1] = td.addressMode[2] = 1; /* CLAMP */
    td.filterMode = 0; /* POINT */
    for (int l = 0; l < e->nl; l++) {
        CU_CHK(VTMU_API.cuArray3DCreate(&e->tmu_arrK[l], &ad));
        CU_CHK(VTMU_API.cuArray3DCreate(&e->tmu_arrV[l], &ad));
        V_CUDA_RES_DESC rk, rv;
        memset(&rk, 0, sizeof rk); rk.resType = 0; rk.res.array.hArray = e->tmu_arrK[l];
        memset(&rv, 0, sizeof rv); rv.resType = 0; rv.res.array.hArray = e->tmu_arrV[l];
        CU_CHK(VTMU_API.cuTexObjectCreate(&e->tmu_texK[l], &rk, &td, NULL));
        CU_CHK(VTMU_API.cuTexObjectCreate(&e->tmu_texV[l], &rv, &td, NULL));
        hd.texK[l] = e->tmu_texK[l];
        hd.texV[l] = e->tmu_texV[l];
    }
    e->tmu_G = gpu_alloc((size_t)e->nl * VH * (size_t)max_tok * sizeof(float));
    size_t stage = (size_t)e->nl * 64 * VD * (ad.Format == 0x10 ? sizeof(VP) : 1);
    e->tmu_stage_k = gpu_alloc(stage);
    e->tmu_stage_v = gpu_alloc(stage);
    hd.G_dev = (unsigned long long)e->tmu_G;
    hd.max_tok = max_tok; hd.horizon = horizon; hd.committed = 0; hd.exact_cold = 0;
    e->tmu_dev = gpu_alloc(sizeof(VTMUDev));
    CU_CHK(G.cuMemcpyHtoD(e->tmu_dev, &hd, sizeof hd));
    e->tmu_on = 1; e->tmu_max_tok = max_tok; e->tmu_horizon = horizon;
    e->tmu_pos = 0; e->tmu_committed = 0;
}
static void vtmu_set_exact(VEngine *e, int exact) {
    if (!e->tmu_on || !e->tmu_dev) return;
    int val = exact ? 1 : 0;
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    CU_CHK(G.cuMemcpyHtoD(e->tmu_dev + offsetof(VTMUDev, exact_cold), &val, sizeof val));
}
static void vtmu_commit(VEngine *e, int target_pos) {
    if (!e->tmu_on) return;
    int aligned = target_pos & ~3;
    while (e->tmu_committed + 4 <= aligned) {
        int pos0 = e->tmu_committed;
        int at = pos0 % e->tmu_max_tok;
        int rem_to_wrap = e->tmu_max_tok - at;
        int rem_to_page = VTMU_ROWS - at % VTMU_ROWS;
        int avail = aligned - pos0;
        int chunk = avail;
        if (chunk > 64) chunk = 64;
        if (chunk > rem_to_wrap) chunk = rem_to_wrap;
        if (chunk > rem_to_page) chunk = rem_to_page;
        int n_quads = chunk >> 2;
        void *pa[] = {&e->s, &e->tmu_stage_k, &e->tmu_stage_v, &e->tmu_G, &e->tmu_max_tok, &pos0, &n_quads};
        launch_grid_s(gpu_fn(e->mod, "v6_tmu_pack_4"), (unsigned)n_quads, (unsigned)e->nl, 64, pa, e->stream);
        /* CUDA copies BC5 arrays in 4x4 blocks. One 256-wide page is
           64 blocks (1024 B), or 256 packed complex halves in FP16. */
#ifdef V8_KV_FP16
        const size_t rows_per_copy = 1;
#else
        const size_t rows_per_copy = 4;
#endif
        size_t row_bytes = VD * sizeof(VP);
        size_t rows = (size_t)chunk / rows_per_copy;
        size_t layer_stride = rows * row_bytes;
        size_t dst_y = (at % VTMU_ROWS) / rows_per_copy;
        for (int l = 0; l < e->nl; l++) {
            V_CUDA_MEMCPY2D cp;
            memset(&cp, 0, sizeof cp);
            cp.srcMemoryType = 2; /* DEVICE */
            cp.srcPitch = row_bytes;
            cp.dstMemoryType = 3; /* ARRAY */
            cp.dstXInBytes = (at / VTMU_ROWS) * row_bytes;
            cp.dstY = dst_y;
            cp.WidthInBytes = row_bytes;
            cp.Height = rows;
            cp.srcDevice = e->tmu_stage_k + (size_t)l * layer_stride;
            cp.dstArray = e->tmu_arrK[l];
            CU_CHK(VTMU_API.cuMemcpy2DAsync(&cp, e->stream));
            cp.srcDevice = e->tmu_stage_v + (size_t)l * layer_stride;
            cp.dstArray = e->tmu_arrV[l];
            CU_CHK(VTMU_API.cuMemcpy2DAsync(&cp, e->stream));
        }
        e->tmu_committed += chunk;
    }
}
static void vtmu_sync_pos(VEngine *e, int saved_pos) {
    if (!e->tmu_on) return;
    e->tmu_pos = saved_pos;
    if (e->tmu_committed > (saved_pos & ~3)) e->tmu_committed = saved_pos & ~3;
}
static void vreset(VEngine *e,int policy) {
    assert(!policy || e->live);
    assert((policy>=0 && policy<=2) || (policy>=12 && policy<=26));
    e->pcg=(policy>=10);
    e->tmu_pos=0; e->tmu_committed=0;
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    gpu_zero(e->s,sizeof(VState)/4);
    int hor=e->horizon;
    unsigned long long fdev=(e->far_mode && e->far)?(unsigned long long)e->far:0ULL;
    void *a[]={&e->w,&e->s,&e->b,&policy,&hor,&fdev};
    launch_grid(gpu_fn(e->mod,"v6_init_mem"),VH,1,1024,a);
    if(e->far_mode && e->far) {
        int zblk[VFAR_MAX]={0};
        CU_CHK(G.cuMemcpyHtoD(e->far+offsetof(VFarState,built_blk),zblk,sizeof zblk));
    }
    CU_CHK(G.cuCtxSynchronize());
}

static void vrecur(VEngine *e,int l,int T,int save,int repair) {
    int h=VH,rot=e->rot,slot=repair?T/4:-1,begin=repair?(T/4)*4:0,emit=!repair;
    CUdeviceptr f=e->w+offsetof(VWeights,layer)+(size_t)l*sizeof(VLayer);
    CUdeviceptr a=VS_PTR(e,layer)+(size_t)l*sizeof(VLayerState);
    CUdeviceptr r=VB(e,rec)+(size_t)l*sizeof(VRec);
#define TAKE(prefix,name,ptr,ty) CUdeviceptr prefix##name=ptr+offsetof(ty,name)
#define VRF(x) TAKE(r_,x,r,VRec)
#define VLF(x) TAKE(f_,x,f,VLayer)
#define VSF(x) TAKE(s_,x,a,VLayerState)
#define VBF(x) CUdeviceptr b_##x=VB(e,x)
    VRF(pr);VRF(pi);VRF(qr);VRF(qi);VRF(kr);VRF(ki);VRF(vr);VRF(vi);VRF(ctrl);
    VRF(mr);VRF(mi);VRF(er);VRF(ei);
    VLF(eR);VLF(eI);VLF(ea);VLF(eb);VLF(eg);
    VSF(mr);VSF(mi);VSF(er);VSF(ei);
    VBF(oR);VBF(oI);VBF(eR);VBF(eI);
    void *args[]={&r_pr,&r_pi,&r_qr,&r_qi,&r_kr,&r_ki,&r_vr,&r_vi,&r_ctrl,
                  &e->Rr[l],&e->Ri[l],&rot,&s_mr,&s_mi,&f_eR,&f_eI,&f_ea,&f_eb,&f_eg,
                  &s_er,&s_ei,&b_oR,&b_oI,&b_eR,&b_eI,&r_mr,&r_mi,&r_er,&r_ei,
                  &save,&slot,&begin,&T,&h,&emit};
    launch_grid_s(gpu_fn(e->mod,"v6_ortho_ema"),2,VH,256,args,e->stream);
#undef VBF
#undef VSF
#undef VLF
#undef VRF
#undef TAKE
}
static void vmark(VEngine *e,int id){
    if(!e->profile)return;
    void *a[]={&e->profile,&e->rep,&id};
    launch_grid_s(gpu_fn(e->mod,"v6_stamp"),1,1,1,a,e->stream);
}
static void vrecord(VEngine *e,int T,int spec) {
    int l=0;
    CUstream st=e->stream;
    void *a[]={&e->w,&e->s,&e->b,&l,&T},*ra[]={&e->w,&e->b,&l},*b[]={&e->b},*mem[]={&e->w,&e->s,&e->b,&T};
    void *end[]={&e->s,&e->b,&T,&spec};
#define VLK(name,x,y,n,params) launch_grid_s(gpu_fn(e->mod,"v6_" name),x,y,n,params,st)
#define VMM(name,rows,warps) do { if(T<=4){VLK(name,(rows)/16,1,32*(warps),a);} \
    else {VLK(name "_batch",(rows)/16,1,32*(warps),a);} }while(0)
#define VMMF(name,rows,warps) do { if(T==1){VLK(name "_t1",(rows)/16,1,32*(warps),a);} \
    else if(T<=4){VLK(name,(rows)/16,1,32*(warps),a);} \
    else {VLK(name "_batch",(rows)/16,1,32*(warps),a);} }while(0)
#define VNORM(name) do { if(T==1){ VLK("normconv" name,T,1,VD,a); } \
    else { VLK("norm" name,T,1,VD,a);VLK("conv" name,T,1,VD,a); } }while(0)
    vmark(e,0);vmark(e,1);
    VLK("ng",T,1,VN,a);
    vmark(e,2);
    VMM("ngmat",3*VD,4);
    vmark(e,3);
    for(l=0;l<e->nl;l++) {
        if(T>1 || !l)VNORM("0");
        if(l==2)vmark(e,4);
        VMM("qkv",VQ,4);
        if(l==2)vmark(e,5);
        VLK("prep",T,VH,32,a);
        if(l==2)vmark(e,6);
        CU_CHK(FC.cuEventRecord(e->start,st));
        CU_CHK(FC.cuStreamWaitEvent(e->loc,e->start,0));
        vrecur(e,l,T,spec,0);
        launch_grid_s(gpu_fn(e->mod,T==1?"v6_local_t1":T<=8?"v6_local":"v6_local_batch"),VS,VH,32*(VR/16/VS),a,e->loc);
        if(e->tmu_on && e->tmu_dev) {
            void *ta[]={&e->w,&e->s,&e->b,&e->tmu_dev,&l,&T};
            if(T==1) launch_grid_s(gpu_fn(e->mod,"v6_tmu_attn_t1"),VH*VTMU_SPLITS,1,256,ta,e->loc);
            else     launch_grid_s(gpu_fn(e->mod,"v6_tmu_attn_q4"),VH*VTMU_SPLITS,(T+3)/4,256,ta,e->loc);
#ifdef V8_SESSION
            launch_grid_s(gpu_fn(e->mod,"session_focus"),VH,T,256,ta,e->loc);
#endif
        } else if(e->far_mode && e->far && e->far_lay_heads[l]>0) {
            void *fa[]={&e->w,&e->s,&e->b,&e->far,&l,&T};
            launch_grid_s(gpu_fn(e->mod,"v6_far_clue2"),e->far_lay_heads[l],1,256,fa,e->loc);
        }
        CU_CHK(FC.cuEventRecord(e->finish,e->loc));
        CU_CHK(FC.cuStreamWaitEvent(st,e->finish,0));
        if(l==2)vmark(e,7);
        if(T>1)VLK("reduce",T,VH,32,ra);
        if(l==2)vmark(e,8);
        VMMF("wo",VD,8);
        if(l==2)vmark(e,9);
        if(T>1)VNORM("1");
        if(l==2)vmark(e,10);
        VMM("up",VF,4);
        if(l==2)vmark(e,11);
        if(l==2)vmark(e,12);
        VMMF("down",VD,8);
        if(l==2)vmark(e,13);
    }
    if(T>1)VLK("norm0",T,1,VD,a);
    vmark(e,14);
    if(e->pcg){
        VLK("stage_gb",VH,1,256,mem);
        VLK("pcg",VH,T,256,mem);
    }else if(e->live)VLK("memory",VH,1,256,mem);
    vmark(e,15);
    l=0;
    VMMF("head",256,8);
    vmark(e,16);
    if(T>1)VLK("argmax",T,1,256,b);
    vmark(e,17);
    if(T>1)VLK("advance",1,1,1,end);
    vmark(e,18);
    vmark(e,31);
#undef VNORM
#undef VMMF
#undef VMM
#undef VLK
}
static CUgraphExec vgraph(VEngine *e,int t,int spec) {
    assert(t>=1 && t<=VT && spec>=0 && spec<=2 && (spec!=2 || t<VT));
    CUgraphExec *g=(spec==2)?&e->repair[t]:&e->graph[e->pcg][spec][t];
    if(!*g){
        CUgraph graph;
        CU_CHK(FC.cuStreamBeginCapture(e->stream,0));
        if(spec==2) {for(int l=0;l<e->nl;l++)vrecur(e,l,t,0,1);}
        else vrecord(e,t,spec);
        CU_CHK(FC.cuStreamEndCapture(e->stream,&graph));
        CU_CHK(FC.cuGraphInstantiateWithFlags(g,graph,0));
        CU_CHK(FC.cuGraphDestroy(graph));
    }
    return *g;
}
static void venqueue(VEngine *e,int t,int spec) {
    CU_CHK(FC.cuGraphLaunch(vgraph(e,t,spec),e->stream));
}
static void vinput(VEngine *e,const int *tok,int t) {
    CU_CHK(FC.cuMemcpyHtoDAsync(VB(e,tokens),tok,(size_t)t*4,e->stream));
}
static void vout(VEngine *e,void *out,CUdeviceptr from,size_t n) {
    CU_CHK(FC.cuMemcpyDtoHAsync(out,from,n,e->stream));
    CU_CHK(FC.cuStreamSynchronize(e->stream));
}
static void vrun(VEngine *e,const int *tok,int T,float *logits,int *answers) {
    assert(T>0 && T<=VT);
    vinput(e,tok,T);
    venqueue(e,T,0);
    e->tmu_pos += T;
    if (e->tmu_on && e->tmu_pos >= e->tmu_committed + 16) vtmu_commit(e, e->tmu_pos);
    if(logits)vout(e,logits,VB(e,logits),T*256*4);
    if(answers)vout(e,answers,VB(e,answers),T*4);
}
static void vprefill(VEngine *e,const uint8_t *p,int n,int block) {
    int x[VT];assert(block>0 && block<=VT);
    for(int j=0;j<n;j+=block) {
        int t=n-j<block?n-j:block;
        for(int i=0;i<t;i++)x[i]=p[j+i];
        vrun(e,x,t,NULL,NULL);
    }
    CU_CHK(FC.cuStreamSynchronize(e->stream));
}
static int vspec(VEngine *e,const int *tok,int t,int *out) {
    // On a rejected byte restore checkpoint (before 4 floor(A/4)) and
    // replay just the remaining A mod 4 recurrent transitions.
    vinput(e,tok,t);venqueue(e,t,1);
    int record[2*VT+1];
    vout(e,record,VB(e,answers),sizeof record);
    int a=record[2*VT];assert(a>0&&a<=t);
    memcpy(out,record,sizeof(int)*a);
    if(a<t)venqueue(e,a,2);
    return a;
}

