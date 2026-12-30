// Shared host/NVRTC layout for Spinor-V8-12L-27M (12L x Dc=256 x H=8 x F=896, ng=65536x32).
#pragma once
// Each CUDA 2-D texture page covers 64 KiB of byte positions. Stack pages
// horizontally so the height never exceeds the device's 65,536-row limit.
enum { VTMU_ROWS = 65536 };
#ifdef V8_CTX8K
enum { VD=256, VH=8, VF=896, VN=32, VNG=65536, VMAXL=12, VW=8192, VR=8320, VT=16, VS=65, VS_TOT=66, VQ=3*VD+2*VH,
       VFAR_MAX=12, VFAR_BLK=144, VFAR_TOK=VFAR_BLK*64, VTMU_SPLITS=1 };
#else
enum { VD=256, VH=8, VF=896, VN=32, VNG=65536, VMAXL=12, VW=1024, VR=1056, VT=16, VS=11, VS_TOT=19, VQ=3*VD+2*VH,
       VFAR_MAX=12, VFAR_BLK=144, VFAR_TOK=VFAR_BLK*64, VTMU_SPLITS=8 };
#endif
#ifdef __CUDACC__
#define ALIGNV __align__(16)
typedef float2 VC;
typedef uint2 VKV;
#else
#define ALIGNV _Alignas(16)
typedef struct __attribute__((aligned(8))) {float x,y;} VC;
typedef struct __attribute__((aligned(8))) {unsigned x,y;} VKV;
#endif
typedef unsigned VP; // FP16 complex pair
typedef struct {
    VC read[2],u[4],v[2];
} VDirac;
typedef struct {
    float norm[VD]; VDirac mix;
    VC conv[8][VD],a[VD],b[VD];
} VSub;
typedef struct {
    VSub part[2];
    VC shift[3][VD],pole[VD];
    float qsh[VH],ksh[VH],geo[VH],ctrl[VH],vlam;
    float omega[VD],beta[VH],sink[VH],gain[VH],dgb[VH],hn[VD];
    float eR[VH*8*32],eI[VH*8*32],ea[VH*8],eb[VH],eg[VH];
    ALIGNV VP wqkv[VQ*VD],wo[VD*VD],wu[2*VF*VD],wd[VD*VF];
} VLayer;
typedef struct {
    VLayer layer[VMAXL];
    VC depth[VMAXL+1],amp[7]; float norm[VD],ngbias[3],rl[VH],alpha[VH]; int nl;
    ALIGNV VP emb[256][VD],whead[256*VD],wng[3*VD*VN];
    VP table[VNG][VN];
    ALIGNV VP A0[VH][1024];
} VWeights;
typedef struct {
    ALIGNV unsigned k[4][2][32][2];
    ALIGNV unsigned short v[8][32][4];
} VTile;
typedef struct {
    VC conv[2][32][VD],lag[32][VD];
    float G[VH][VR];
    VTile tile[VH][VR/16];
    float mr[VH*1024],mi[VH*1024],er[VH*256],ei[VH*256];
} VLayerState;
typedef struct {
    VP P[VH][1024],A[VH][1024];
} VMemory;
typedef struct {
    int pos,bank,policy,count,horizon,pad0;
    unsigned long long far_dev;
    int history[64];
    VC key[64][VD];
    ALIGNV VMemory memory[2];  // active + transaction staging, each 64 KiB
    VLayerState layer[VMAXL];
} VState;
typedef struct {
    int mode,k_top,h_far,n_active; // mode: 0=off, 1=sparse top-k (_nt), 2=Clue2 (+tail)
    int slot_of[VMAXL][VH];        // -1 if local-only, else 0..n_active-1
    int lay_heads[VMAXL];          // active far heads in layer l
    int lay_hlist[VMAXL][VH];      // head indices h for layer l
    int built_blk[VFAR_MAX];       // next 64B block index not yet summarized
    ALIGNV VP raw_k[VFAR_MAX][VFAR_TOK][32];
    ALIGNV VP raw_v[VFAR_MAX][VFAR_TOK][32];
    float     raw_G[VFAR_MAX][VFAR_TOK];
    ALIGNV VP sub_k[VFAR_MAX][VFAR_BLK][4][32];
    float     sub_G[VFAR_MAX][VFAR_BLK][4];
    ALIGNV VP blk_k[VFAR_MAX][VFAR_BLK][32];
    ALIGNV VP blk_v[VFAR_MAX][VFAR_BLK][32];
    float     blk_G[VFAR_MAX][VFAR_BLK];
} VFarState;
#ifdef V8_SESSION
typedef struct {
    int begin, end, anchor;
    float bias;
} VFocus;
#endif
typedef struct {
    unsigned long long texK[VMAXL];
    unsigned long long texV[VMAXL];
    unsigned long long G_dev;
    int max_tok, horizon, committed, exact_cold;
#ifdef V8_SESSION
    VFocus focus;
#endif
} VTMUDev;
typedef struct {
    float mr[(VT/4)*VH*1024],mi[(VT/4)*VH*1024],er[(VT/4)*VH*256],ei[(VT/4)*VH*256];
    float pr[VT*VD],pi[VT*VD],qr[VT*VD],qi[VT*VD],kr[VT*VD],ki[VT*VD];
    float vr[VT*VD],vi[VT*VD],ctrl[VT*VH];
} VRec;
typedef struct {
    int tokens[VT],answers[VT],made[VT],accepted;
    unsigned long long mailbox; unsigned char generated[1024];
    ALIGNV VP ng[VT][VN],x[VT][VD],hidden[VT][VF];
    VC ngproj[VT][3*VD],left[VT][VD],right[VT][VD],depth[VT][VD],v0[VT][VD];
    VC qkv[VT][VQ],mid[VT][VD]; VP rotq[VT][VD];
    VC psi[VT][VD];
    float logits[VT][256];
    float oR[VT*VD],oI[VT*VD],eR[VT*VD],eI[VT*VD];
    float maxs[VT][VH][VS_TOT],den[VT][VH][VS_TOT];
    VC agg[VT][VH][VS_TOT][32];
    VRec rec[VMAXL];
    unsigned done[32];
} VBuf;
