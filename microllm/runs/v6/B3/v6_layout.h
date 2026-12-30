// Shared host/NVRTC layout. A 16-token transaction has enough unused ring
// space to write all drafts without overwriting any live causal history.
#pragma once
enum { VD=256, VH=8, VF=448, VN=64, VL=4, VW=1024, VR=1056, VT=16, VS=11, VQ=3*VD+2*VH };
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
    VLayer layer[VL];
    VC depth[VL+1],amp[7]; float norm[VD],ngbias[3],rl[VH],alpha[VH];
    ALIGNV VP emb[256][VD],whead[256*VD],wng[3*VD*VN];
    VP table[262144][VN];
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
    int pos,bank,policy,count;
    int history[64];
    VC key[64][VD];
    ALIGNV VMemory memory[2];  // active + transaction staging, each 64 KiB
    VLayerState layer[VL];
} VState;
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
    float maxs[VT][VH][VS],den[VT][VH][VS];
    VC agg[VT][VH][VS][32];
    VRec rec[VL];
    unsigned done[16];
} VBuf;

