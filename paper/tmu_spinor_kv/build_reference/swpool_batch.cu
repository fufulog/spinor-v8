#define V8_TMU_MIPMAP 1
// Shared host/NVRTC layout for Spinor-V8-12L-27M (12L x Dc=256 x H=8 x F=896, ng=65536x32).
#pragma once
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
typedef struct {
    unsigned long long texK[VMAXL];
    unsigned long long texV[VMAXL];
    unsigned long long G_dev;
    int max_tok, horizon, committed, pad0;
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
/* =========================================================================
   fast_kernels.cu (v2): High-Occupancy, Zero-Spill, CUDA-Graphable Spinor
   Streaming Kernels (SM 12.0 Blackwell)
   Key optimizations:
     1. Packed interleaved weights (FP32 float2, FP16 half2, per-row INT8)
        read ONCE per linear op (2x less bandwidth than 4x cuBLAS SGEMM).
     2. Packed interleaved Local KV ring (float4 for FP32, uint2 half4 for
        FP16/INT8 -> cuts ring 8.4 MB -> 4.2 MB, keeping entire 10M model +
        all 8 layers of state inside RTX 5050's 32 MiB L2 cache!).
     3. 4-way Split-K Local attention (32 warps/head, 8 ages/warp, zero race)
        running CONCURRENTLY with 3 recurrent compartments via fork/join
        events inside a single captured CUDA Graph.
     4. Zero-spill 8-token register-tiled chunk GEMMs (FP32, FP16, INT8)
        plus device-resident d_pos so T=4/8/16 verifiers are ALSO CUDA-graphed!
   ========================================================================= */

#define EPS 1e-6f
#define SHARP_EPS 1e-5f
#define DH32 32
#define EMA_M 8
#define BESSEL_ETA_DYN 0.08f
#define LOC_W 256
#define VOCAB 256
#define LOC_SPLITS 4

__device__ __forceinline__ float sigmoidf_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float softplusf(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}
__device__ __forceinline__ float warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}
__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ void unpack_u32_f16(unsigned int packed, float *lo, float *hi) {
    *lo = f16_to_f32((unsigned short)(packed & 0xffffu));
    *hi = f16_to_f32((unsigned short)(packed >> 16));
}
__device__ __forceinline__ unsigned int pack_u32_f16(float a, float b) {
    return (unsigned int)f32_to_f16(a) | ((unsigned int)f32_to_f16(b) << 16);
}
extern "C" __global__ void ortho_ema_chunk(
    const float *psir, const float *psii,
    const float *qnr,  const float *qni,
    const float *knr,  const float *kni,
    const float *vnr,  const float *vni,
    const float *ctrl_sig,
    const float *Rr, const float *Ri, int use_rotor,
    float *ortho_mr, float *ortho_mi,
    const float *zhr, const float *zhi,
    const float *ema_alpha, const float *ema_beta, const float *ema_gain,
    float *ema_rr, float *ema_ri,
    float *yc0_r, float *yc0_i, float *yc1_r, float *yc1_i,
    float *ckpt_ortho_mr, float *ckpt_ortho_mi,
    float *ckpt_ema_rr, float *ckpt_ema_ri,
    int save_ckpt, int restore_slot, int t_start,
    int T, int H, int write_out
) {
    int comp = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, c = tx & 31;
    int D = H * DH32;
    if (comp == 0) {
        int p = c >> 1, par = c & 1, hp = h * (DH32 / 2) + p;
        int has_rot = (use_rotor == 1) || (use_rotor == 2 && h >= (H / 2));
        float r0r = (par == 0) ? 1.0f : 0.0f, r0i = 0.0f, r1r = (par == 1) ? 1.0f : 0.0f, r1i = 0.0f;
        if (has_rot) { r0r = Rr[hp*4+par]; r0i = Ri[hp*4+par]; r1r = Rr[hp*4+2+par]; r1i = Ri[hp*4+2+par]; }
        __shared__ float sqr[DH32], sqi[DH32], skr[DH32], ski[DH32], svr[DH32], svi[DH32];
        __shared__ float scr[DH32], sci[DH32], srr[DH32], sri[DH32], red_r[8][DH32], red_i[8][DH32];
        size_t mstride = (size_t)H * DH32 * DH32;
        int mbase = h * (DH32 * DH32);
        const float *src_mr = (restore_slot >= 0) ? (ckpt_ortho_mr + (size_t)restore_slot * mstride) : ortho_mr;
        const float *src_mi = (restore_slot >= 0) ? (ckpt_ortho_mi + (size_t)restore_slot * mstride) : ortho_mi;
        float mr[4], mi[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) { int r = w + k * 8; mr[k] = src_mr[mbase+r*DH32+c]; mi[k] = src_mi[mbase+r*DH32+c]; }
        for (int t = t_start; t < T; t++) {
            if (save_ckpt && (t & 3) == 0) {
                size_t co = (size_t)(t >> 2) * mstride + (size_t)mbase;
                #pragma unroll
                for (int k = 0; k < 4; k++) { int r = w + k * 8; ckpt_ortho_mr[co+r*DH32+c] = mr[k]; ckpt_ortho_mi[co+r*DH32+c] = mi[k]; }
            }
            if (tx < DH32) {
                int off = t * D + h * DH32 + tx;
                if (write_out) { sqr[tx] = psir[off]; sqi[tx] = psii[off]; }
                skr[tx] = knr[off]; ski[tx] = kni[off]; svr[tx] = vnr[off]; svi[tx] = vni[off];
            }
            float sv = ctrl_sig[t * H + h];
            __syncthreads();
            float ar[4], ai[4], rr_acc = 0.0f, ri_acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                if (has_rot) {
                    float omr = __shfl_xor_sync(0xffffffff, mr[k], 1), omi = __shfl_xor_sync(0xffffffff, mi[k], 1);
                    float m0r = (par==0)?mr[k]:omr, m0i = (par==0)?mi[k]:omi;
                    float m1r = (par==0)?omr:mr[k], m1i = (par==0)?omi:mi[k];
                    ar[k] = (m0r*r0r-m0i*r0i)+(m1r*r1r-m1i*r1i); ai[k] = (m0r*r0i+m0i*r0r)+(m1r*r1i+m1i*r1r);
                } else { ar[k] = mr[k]; ai[k] = mi[k]; }
                float c_r = warp_sum32(ar[k]*skr[c]-ai[k]*ski[c]), c_i = warp_sum32(ar[k]*ski[c]+ai[k]*skr[c]);
                if (c == 0) { scr[r] = c_r; sci[r] = c_i; }
                rr_acc += svr[r]*ar[k]+svi[r]*ai[k]; ri_acc += svr[r]*ai[k]-svi[r]*ar[k];
            }
            red_r[w][c] = rr_acc; red_i[w][c] = ri_acc;
            __syncthreads();
            if (w == 0) {
                float sr = 0.0f, si = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
                srr[c] = sr; sri[c] = si;
            }
            __syncthreads();
            float alr = warp_sum32(svr[c]*scr[c]+svi[c]*sci[c]), ali = warp_sum32(svr[c]*sci[c]-svi[c]*scr[c]);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                float vkr = svr[r]*skr[c]+svi[r]*ski[c], vki = svi[r]*skr[c]-svr[r]*ski[c];
                float t1r = (1.0f+alr)*vkr-ali*vki, t1i = (1.0f+alr)*vki+ali*vkr;
                float t2r = svr[r]*srr[c]-svi[r]*sri[c], t2i = svr[r]*sri[c]+svi[r]*srr[c];
                float t3r = scr[r]*skr[c]+sci[r]*ski[c], t3i = sci[r]*skr[c]-scr[r]*ski[c];
                mr[k] = ar[k] + sv*(t1r-t2r-t3r); mi[k] = ai[k] + sv*(t1i-t2i-t3i);
                if (write_out) {
                    float sum_r = warp_sum32(mr[k]*sqr[c]-mi[k]*sqi[c]), sum_i = warp_sum32(mr[k]*sqi[c]+mi[k]*sqr[c]);
                    if (c == 0) { int yoff = t*D+h*DH32+r; yc0_r[yoff] = sum_r; yc0_i[yoff] = sum_i; }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) { int r = w + k * 8; ortho_mr[mbase+r*DH32+c] = mr[k]; ortho_mi[mbase+r*DH32+c] = mi[k]; }
    } else {
        size_t estride = (size_t)H * EMA_M * DH32;
        int zoff = (h * EMA_M + w) * DH32 + c;
        float zh_r = zhr[zoff], zh_i = zhi[zoff], alpha = ema_alpha[h*EMA_M+w], beta = ema_beta[h], gn = ema_gain[h];
        __shared__ float sqr[DH32], sqi[DH32], svr[DH32], svi[DH32], s_sc[EMA_M], s_w[EMA_M], s_rr[EMA_M][DH32], s_ri[EMA_M][DH32];
        const float *src_er = (restore_slot >= 0) ? (ckpt_ema_rr + (size_t)restore_slot * estride) : ema_rr;
        const float *src_ei = (restore_slot >= 0) ? (ckpt_ema_ri + (size_t)restore_slot * estride) : ema_ri;
        float rr = src_er[zoff], ri = src_ei[zoff];
        for (int t = t_start; t < T; t++) {
            if (save_ckpt && (t & 3) == 0) {
                size_t co = (size_t)(t >> 2) * estride + (size_t)zoff;
                ckpt_ema_rr[co] = rr; ckpt_ema_ri[co] = ri;
            }
            if (tx < DH32) {
                int off = t * D + h * DH32 + tx;
                if (write_out) { sqr[tx] = qnr[off]; sqi[tx] = qni[off]; }
                svr[tx] = vnr[off]; svi[tx] = vni[off];
            }
            __syncthreads();
            rr = (1.0f-alpha)*rr + alpha*svr[c]; ri = (1.0f-alpha)*ri + alpha*svi[c];
            if (write_out) {
                s_rr[w][c] = rr; s_ri[w][c] = ri;
                float dr = warp_sum32(zh_r*sqr[c]+zh_i*sqi[c]), di = warp_sum32(zh_r*sqi[c]-zh_i*sqr[c]);
                if (c == 0) s_sc[w] = beta*(dr*dr+di*di);
                __syncthreads();
                if (tx == 0) {
                    float mx = s_sc[0]; for (int k=1;k<EMA_M;k++) if (s_sc[k]>mx) mx=s_sc[k];
                    float sm = 0.0f; for (int k=0;k<EMA_M;k++) { s_w[k]=expf(s_sc[k]-mx); sm+=s_w[k]; }
                    float invs = 1.0f/sm; for (int k=0;k<EMA_M;k++) s_w[k]*=invs;
                }
                __syncthreads();
                if (w == 0) {
                    float yr_v=0.0f, yi_v=0.0f;
                    #pragma unroll
                    for (int k=0;k<EMA_M;k++) { yr_v+=s_w[k]*s_rr[k][c]; yi_v+=s_w[k]*s_ri[k][c]; }
                    int yoff = t*D+h*DH32+c; yc1_r[yoff] = gn*yr_v; yc1_i[yoff] = gn*yi_v;
                }
            }
            __syncthreads();
        }
        ema_rr[zoff] = rr; ema_ri[zoff] = ri;
    }
}
__device__ __forceinline__ float reduce8(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}
__device__ __forceinline__ void ridge_pcg_head_256(
    const unsigned int * __restrict__ G,
    const unsigned int * __restrict__ B,
    int h, float lambda, int K, int want_cert,
    const float * __restrict__ s_phir, const float * __restrict__ s_phii,
    float * __restrict__ s_yr, float * __restrict__ s_yi,
    float *res_norm_out
) {
    __shared__ float s_invd[32];
    __shared__ float s_xr[32], s_xi[32];
    __shared__ float s_qr[32], s_qi[32];
    __shared__ int s_stop;
    __shared__ float s_rnorm;

    const int tid = threadIdx.x;
    const int row = tid >> 3;
    const int cg  = tid & 7;
    const int b0  = cg << 2;

    /* ONE single 128-bit load (uint4 = 4 FP16 complex entries) per thread! */
    const uint4 *Gh4 = reinterpret_cast<const uint4 *>(G + h * 1024);
    const int g_idx = (row << 3) + cg;
    const uint4 gp = Gh4[g_idx];
    float g0r, g0i, g1r, g1i, g2r, g2i, g3r, g3i;
    unpack_u32_f16(gp.x, &g0r, &g0i);
    unpack_u32_f16(gp.y, &g1r, &g1i);
    unpack_u32_f16(gp.z, &g2r, &g2i);
    unpack_u32_f16(gp.w, &g3r, &g3i);

    if (cg == (row >> 2)) {
        const int sub = row & 3;
        float dg = (sub == 0) ? g0r : ((sub == 1) ? g1r : ((sub == 2) ? g2r : g3r));
        float da = dg + lambda;
        s_invd[row] = (da > 1e-12f) ? __fdiv_rn(1.0f, da) : 0.0f;
    }
    __syncthreads();

    float invd = 0.0f, ur = 0.0f, ui = 0.0f;
    float rr = 0.0f, ri = 0.0f, pr = 0.0f, pi = 0.0f;
    float gamma = 0.0f;

    if (tid < 32) {
        invd = s_invd[tid];
        ur = invd * s_phir[tid];
        ui = invd * s_phii[tid];
        s_xr[tid] = ur;
        s_xi[tid] = ui;
        if (tid == 0) { s_stop = 0; s_rnorm = 0.0f; }
    }
    __syncthreads();

    if (K > 0 || want_cert) {
        {
            float xr0 = s_xr[b0],     xi0 = s_xi[b0];
            float xr1 = s_xr[b0 + 1], xi1 = s_xi[b0 + 1];
            float xr2 = s_xr[b0 + 2], xi2 = s_xi[b0 + 2];
            float xr3 = s_xr[b0 + 3], xi3 = s_xi[b0 + 3];
            float qr = fmaf(g0r, xr0, -g0i * xi0);
            float qi = fmaf(g0r, xi0,  g0i * xr0);
            qr = fmaf(g1r, xr1, fmaf(-g1i, xi1, qr));
            qi = fmaf(g1r, xi1, fmaf( g1i, xr1, qi));
            qr = fmaf(g2r, xr2, fmaf(-g2i, xi2, qr));
            qi = fmaf(g2r, xi2, fmaf( g2i, xr2, qi));
            qr = fmaf(g3r, xr3, fmaf(-g3i, xi3, qr));
            qi = fmaf(g3r, xi3, fmaf( g3i, xr3, qi));
            qr = reduce8(qr);
            qi = reduce8(qi);
            if (cg == 0) {
                s_qr[row] = fmaf(lambda, s_xr[row], qr);
                s_qi[row] = fmaf(lambda, s_xi[row], qi);
            }
        }
        __syncthreads();

        if (tid < 32) {
            rr = s_phir[tid] - s_qr[tid];
            ri = s_phii[tid] - s_qi[tid];
            float res2 = want_cert ? warp_sum32(fmaf(rr, rr, ri * ri)) : 0.0f;
            float zr = invd * rr, zi = invd * ri;
            pr = zr; pi = zi;
            gamma = warp_sum32(fmaf(rr, zr, ri * zi));
            s_xr[tid] = pr;
            s_xi[tid] = pi;
            if (tid == 0) {
                if (want_cert) s_rnorm = sqrtf(fmaxf(res2, 0.0f));
                s_stop = (gamma < 1e-18f) ? 1 : 0;
            }
        }
        __syncthreads();

        for (int k = 0; k < K; k++) {
            if (s_stop) break;
            {
                float xr0 = s_xr[b0],     xi0 = s_xi[b0];
                float xr1 = s_xr[b0 + 1], xi1 = s_xi[b0 + 1];
                float xr2 = s_xr[b0 + 2], xi2 = s_xi[b0 + 2];
                float xr3 = s_xr[b0 + 3], xi3 = s_xi[b0 + 3];
                float qr = fmaf(g0r, xr0, -g0i * xi0);
                float qi = fmaf(g0r, xi0,  g0i * xr0);
                qr = fmaf(g1r, xr1, fmaf(-g1i, xi1, qr));
                qi = fmaf(g1r, xi1, fmaf( g1i, xr1, qi));
                qr = fmaf(g2r, xr2, fmaf(-g2i, xi2, qr));
                qi = fmaf(g2r, xi2, fmaf( g2i, xr2, qi));
                qr = fmaf(g3r, xr3, fmaf(-g3i, xi3, qr));
                qi = fmaf(g3r, xi3, fmaf( g3i, xr3, qi));
                qr = reduce8(qr);
                qi = reduce8(qi);
                if (cg == 0) {
                    s_qr[row] = fmaf(lambda, s_xr[row], qr);
                    s_qi[row] = fmaf(lambda, s_xi[row], qi);
                }
            }
            __syncthreads();

            if (tid < 32) {
                float qrk = s_qr[tid], qik = s_qi[tid];
                float denom = warp_sum32(fmaf(pr, qrk, pi * qik));
                if (denom <= 1e-20f) {
                    if (tid == 0) s_stop = 1;
                } else {
                    float a_cg = __fdiv_rn(gamma, denom);
                    ur = fmaf(a_cg, pr, ur);
                    ui = fmaf(a_cg, pi, ui);
                    rr = fmaf(-a_cg, qrk, rr);
                    ri = fmaf(-a_cg, qik, ri);
                    float res2 = want_cert ? warp_sum32(fmaf(rr, rr, ri * ri)) : 0.0f;
                    float zr = invd * rr, zi = invd * ri;
                    float gamma_new = warp_sum32(fmaf(rr, zr, ri * zi));
                    float b_cg = __fdiv_rn(gamma_new, gamma);
                    pr = fmaf(b_cg, pr, zr);
                    pi = fmaf(b_cg, pi, zi);
                    gamma = gamma_new;
                    s_xr[tid] = pr;
                    s_xi[tid] = pi;
                    if (tid == 0) {
                        if (want_cert) s_rnorm = sqrtf(fmaxf(res2, 0.0f));
                        if (gamma < 1e-18f) s_stop = 1;
                    }
                }
            }
            __syncthreads();
        }

        if (tid < 32) {
            s_xr[tid] = ur;
            s_xi[tid] = ui;
        }
        __syncthreads();
    }

    if (want_cert && res_norm_out && tid == 0) {
        *res_norm_out = s_rnorm;
    }

    /* ONE single 128-bit load (uint4 = 4 FP16 complex entries of B_h)! */
    const uint4 *Bh4 = reinterpret_cast<const uint4 *>(B + h * 1024);
    const uint4 bp = Bh4[g_idx];
    {
        float b0r, b0i, b1r, b1i, b2r, b2i, b3r, b3i;
        unpack_u32_f16(bp.x, &b0r, &b0i);
        unpack_u32_f16(bp.y, &b1r, &b1i);
        unpack_u32_f16(bp.z, &b2r, &b2i);
        unpack_u32_f16(bp.w, &b3r, &b3i);
        float ur0 = s_xr[b0],     ui0 = s_xi[b0];
        float ur1 = s_xr[b0 + 1], ui1 = s_xi[b0 + 1];
        float ur2 = s_xr[b0 + 2], ui2 = s_xi[b0 + 2];
        float ur3 = s_xr[b0 + 3], ui3 = s_xi[b0 + 3];
        float yr = fmaf(b0r, ur0, -b0i * ui0);
        float yi = fmaf(b0r, ui0,  b0i * ur0);
        yr = fmaf(b1r, ur1, fmaf(-b1i, ui1, yr));
        yi = fmaf(b1r, ui1, fmaf( b1i, ur1, yi));
        yr = fmaf(b2r, ur2, fmaf(-b2i, ui2, yr));
        yi = fmaf(b2r, ui2, fmaf( b2i, ur2, yi));
        yr = fmaf(b3r, ur3, fmaf(-b3i, ui3, yr));
        yi = fmaf(b3r, ui3, fmaf( b3i, ur3, yi));
        yr = reduce8(yr);
        yi = reduce8(yi);
        if (cg == 0) {
            s_yr[row] = yr;
            s_yi[row] = yi;
        }
    }
    __syncthreads();
}

// Appended to ridge_kernels.cu. This version uses trained per-head gains and
// *observed next-byte embeddings*. No surprise residual or current target.
typedef unsigned int V6Half;
__device__ __forceinline__ float2 mload(V6Half x) {
    float2 a; unpack_u32_f16(x,&a.x,&a.y);return a;
}
__device__ __forceinline__ V6Half mstore(float2 z) {return pack_u32_f16(z.x,z.y);}
__device__ __forceinline__ float2 mplus(float2 a,float2 b){return make_float2(a.x+b.x,a.y+b.y);}
__device__ __forceinline__ float2 mscale(float2 z,float a){return make_float2(z.x*a,z.y*a);}
__device__ __forceinline__ float2 mmac(float2 a,float2 b,float2 s){
    return make_float2(fmaf(a.x,b.x,fmaf(-a.y,b.y,s.x)),fmaf(a.x,b.y,fmaf(a.y,b.x,s.y)));
}
__device__ __forceinline__ float2 mouter(float2 a,float2 b,float2 s){
    b.y=-b.y; return mmac(a,b,s);
}
__device__ __forceinline__ float2 mreduce(float2 z){return make_float2(reduce8(z.x),reduce8(z.y));}
__device__ __forceinline__ float lambda_h(float a) {return 0.5f+(a>20.0f?a:logf(1.0f+expf(a)));}

// One block per sequence/head. Each of 256 threads owns four adjacent
// coordinates in a row of each matrix. The only division per observed row
// is by 1 + phi^H P phi, which is >= 1 in exact arithmetic.
struct RlsScratch {
    float2 p[32],u[32],v[32]; float inv;
};
__device__ __forceinline__ float2 mdot4(const float2* row,const float2 *x) {
    int k=(threadIdx.x&7)*4;
    float2 z=make_float2(0,0);
    #pragma unroll
    for(int i=0;i<4;i++)z=mmac(row[i],x[k+i],z);
    return mreduce(z);
}
__device__ __forceinline__ void rls_write(float2 *P,float2 *A,RlsScratch& s,float2 target) {
    int lane=threadIdx.x,r=lane/8,k=4*(lane&7);
    float2 u=mdot4(P,s.p),v=mdot4(A,s.p);
    if(k==0){s.u[r]=u;s.v[r]=v;}
    __syncthreads();
    if(lane<32) {
        float2 z=s.p[lane],w=s.u[lane];
        float d=warp_sum32(z.x*w.x+z.y*w.y);
        if(lane==0)s.inv=__fdiv_rn(1.0f,1.0f+d);
    }
    __syncthreads();
    float2 a=mscale(s.u[r],-s.inv);
    float2 b=mscale(make_float2(target.x-s.v[r].x,target.y-s.v[r].y),s.inv);
    #pragma unroll
    for(int i=0;i<4;i++) {
        float2 f=s.u[k+i];
        P[i]=mouter(a,f,P[i]);
        A[i]=mouter(b,f,A[i]);
    }
    __syncthreads();
}



// V6, prefix-causal single-stream inference. The same packed weights,
// tensor-core dot products and reduction order serve T=1 and T<=16.
#define VDI __device__ __forceinline__
#define VG extern "C" __global__ void
VDI VC zero6(){return make_float2(0,0);}
VDI VC mult6(VC a, VC b){return mmac(a,b,zero6());}
VDI float norm6(VC a){return a.x*a.x+a.y*a.y;}
VDI float dot6(VC a,VC b){return a.x*b.x+a.y*b.y;}
VDI VC unit6(VC a){return mscale(a,rsqrtf(warp_sum32(norm6(a))+EPS));}
VDI VC z46(VC a,unsigned h) {
    int n=(h>>28)&3;
    VC z=n&1?make_float2(-a.y,a.x):a;
    return (n&2)?make_float2(-z.x,-z.y):z;
}
VG v6_sizes(unsigned long long *out) {
    out[0]=sizeof(VWeights);out[1]=sizeof(VLayer);out[2]=sizeof(VState);out[3]=sizeof(VBuf);
    out[4]=sizeof(VRec);out[5]=sizeof(VMemory);out[6]=sizeof(VFarState);
}
VG v6_ng(const VWeights *w,VState *s,VBuf *b) {
    int t=blockIdx.x,i=threadIdx.x,pos=s->pos;
    __shared__ unsigned hashes[14];
    if(i==0)s->history[(pos+t)&63]=b->tokens[t];
    if(i<14) {
        int n=2+i/2;
        unsigned h=((i&1)?0x811c9dc5u^0x5bd1e995u:2166136261u)^(n*0x9e3779b9u);
        unsigned p=(i&1)?0x27d4eb2du:16777619u;
        #pragma unroll
        for(int k=0;k<8;k++)if(k<n) {
            int j=t-k;
            unsigned v=(pos+j<0)?256u:(j<0?s->history[(pos+j)&63]:b->tokens[j]);
            h=(h^v)*p;
        }
        h=(h^(h>>16))*0x85ebca6bu;
        hashes[i]=h^(h>>13);
    }
    __syncthreads();
    VC z=zero6();
    #pragma unroll
    for(int j=0;j<7;j++){
        unsigned a=hashes[2*j],c=hashes[2*j+1];
        VC x=z46(mload(w->table[a&(VNG-1)][i]),a);
        VC y=z46(mload(w->table[c&(VNG-1)][i]),c);
        z=mmac(w->amp[j],mplus(x,y),z);
    }
    b->ng[t][i]=mstore(z);
}

// An m16n8k16 A fragment holds [Wr,-Wi] for 16 complex outputs and
// eight inputs. Adjacent B columns are [xr,xi] and [xi,-xr]. This reuses
// the same A across both complex components without real-block expansion.
VDI VC ldcg_vc(const VC *p) {
    float x,y;
    asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(x),"=f"(y) : "l"(p));
    return make_float2(x,y);
}
VDI float ldcg_f(const float *p) {
    float x;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(x) : "l"(p));
    return x;
}
VDI bool v6_claim_last(unsigned *counter,int expected) {
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if(threadIdx.x==0) {
        unsigned old=atomicAdd(counter,1u);
        is_last=((int)old==expected-1);
    }
    __syncthreads();
    if(is_last && threadIdx.x==0) {
        asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(counter),"r"(0u));
    }
    return is_last!=0;
}
VDI void v6_mma(uint4 a,unsigned x,unsigned y,float4& d) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y));
}
VDI unsigned vi6(unsigned z){return ((z>>16)|(z<<16))^0x80000000u;}
VDI float vsum(volatile float *scratch,float val) {
    int d=threadIdx.x;float z=warp_sum32(val);
    if(!(d&31))scratch[d>>5]=z;
    __syncthreads();
    // All warps consume the same eight partials in the same tree.
    int lane=d&31;
    float v=lane<8?scratch[lane]:0;
    __syncthreads();
    return warp_sum32(v);
}
VDI VC gate6(VC x,VC y,float bias,float *scratch) {
    float z=vsum(scratch,dot6(x,y));
    return mplus(x,mscale(y,sigmoidf_dev(z*(1.0f/16)+bias)));
}
VDI VC read6(VC a,VC b,const VDirac& p){
    return mplus(mult6(a,p.read[0]),mult6(b,p.read[1]));
}
VDI void mix6(VC& a,VC& b,VC output,const VDirac& p) {
    VC x=mmac(output,p.v[0],mplus(mult6(a,p.u[0]),mult6(b,p.u[1])));
    b=mmac(output,p.v[1],mplus(mult6(a,p.u[2]),mult6(b,p.u[3])));
    a=x;
}
template<int P> VDI VC conv6(const VSub& f,const VLayerState& st,VC a,int pos,int d){
    VC c=mult6(a,f.conv[0][d]);
    #pragma unroll
    for(int j=1;j<(P?4:8);j++) {
        if(pos>=j)c=mmac(f.conv[j][d],st.conv[P][(pos-j)&31][d],c);
    }
    VC p=mult6(a,c),q=mouter(a,c,zero6());
    return mmac(f.b[d],q,mmac(f.a[d],p,c));
}
template<int P> VDI void vnorm_t1(const VWeights *w,VState *s,VBuf *b,int l) {
    int d=threadIdx.x,pos=s->pos;
    __shared__ float scratch[8];
    VC left=b->left[0][d],right=b->right[0][d];
    mix6(left,right,ldcg_vc(&b->mid[0][d]),w->layer[P?l:l-1].part[1-P].mix);
    if(!P && l==1)left=gate6(left,b->ngproj[0][VD+d],w->ngbias[1],scratch);
    if(!P && l==w->nl) {
        VC a=mmac(w->depth[w->nl],mplus(left,right),b->depth[0][d]);
        float ir=rsqrtf(vsum(scratch,norm6(a))*(1.0f/VD)+EPS);
        VC z=gate6(mscale(a,w->norm[d]*ir),b->ngproj[0][VD*2+d],w->ngbias[2],scratch);
        b->psi[0][d]=z;
        s->key[pos&63][d]=unit6(z);
        if(!s->policy)b->x[0][d]=mstore(z);
        return;
    }
    b->left[0][d]=left;b->right[0][d]=right;
    const VSub& f=w->layer[l].part[P];
    VC x=read6(left,right,f.mix);
    if(!P)b->depth[0][d]=mmac(w->depth[l],x,b->depth[0][d]);
    float ir=rsqrtf(vsum(scratch,norm6(x))*(1.0f/VD)+EPS);
    VC z=mscale(x,ir*f.norm[d]);
    s->layer[l].conv[P][pos&31][d]=z;
    b->x[0][d]=mstore(conv6<P>(f,s->layer[l],z,pos,d));
}
VDI int first_boundary(int pos){return pos?(-pos)&15:16;}
VDI void advance6(VState *s,VBuf *b,int T,int spec){
    int n=T;
    if(spec)for(int j=1;j<T;j++)if(b->answers[j-1]!=b->tokens[j]){n=j;break;}
    if((s->policy==1 || s->policy>=10) && first_boundary(s->pos)<n){s->bank=1-s->bank;s->count+=16;}
    if(b->mailbox) {
        int *m=(int*)b->mailbox;
        for(int j=0;j<n;j++)m[j]=b->answers[j];
        m[VT]=n;
    }
    for(int j=0;j<n;j++)b->generated[(s->pos+j)&1023]=(unsigned char)b->answers[j];
    s->pos+=n;
    b->accepted=n;
    b->tokens[0]=b->answers[n-1];
}
VDI void vemit_t1(VState *s,VBuf *b) {
    int i=threadIdx.x,lane=i&31,r=i>>5,idx=i;
    float v=ldcg_f(&b->logits[0][i]);
    __shared__ int ids[8];__shared__ float sc[8];
    #pragma unroll
    for(int d=16;d;d>>=1) {
        float x=__shfl_xor_sync(0xffffffff,v,d);
        int j=__shfl_xor_sync(0xffffffff,idx,d);
        if(x>v || (x==v && j<idx)){idx=j;v=x;}
    }
    if(!lane){sc[r]=v;ids[r]=idx;}
    __syncthreads();
    if(!i) {
        #pragma unroll
        for(int j=1;j<8;j++)if(sc[j]>v || (sc[j]==v && ids[j]<idx)){idx=ids[j];v=sc[j];}
        b->answers[0]=idx;
        advance6(s,b,1,0);
    }
}
enum {NG6,QKV6,O6,DOWN6,LM6};
template<int OP,int K6,int S6,int NT,int FUSE> VDI void vmatrix(const VWeights *w,VState *s,VBuf *b,int l,int T) {
    constexpr int reps=K6/(8*S6);
    const VLayer& f=w->layer[OP==LM6?0:l];
    const VP *m=OP==NG6?w->wng:OP==QKV6?f.wqkv:OP==O6?f.wo:OP==DOWN6?f.wd:w->whead;
    int tx=threadIdx.x, part=tx>>5, lane=tx&31,row=lane>>2, sub=lane&3;
    __shared__ VP sx[VD];
    if(OP==O6 && FUSE) {
        int h=tx>>5,c=tx&31,d=tx;
        float peak=-1e30f,den=0;
        VC y=zero6();
        #pragma unroll
        for(int i=0;i<VS_TOT;i++)peak=fmaxf(peak,b->maxs[0][h][i]);
        #pragma unroll
        for(int i=0;i<VS_TOT;i++){
            float v=__expf(b->maxs[0][h][i]-peak);
            y=mplus(y,mscale(b->agg[0][h][i][c],v));
            den=fmaf(v,b->den[0][h][i],den);
        }
        y=mplus(mscale(y,f.gain[h]/den),make_float2(b->oR[d]+b->eR[d],b->oI[d]+b->eI[d]));
        sx[d]=mstore(mscale(y,f.hn[d]*rsqrtf(warp_sum32(norm6(y))*(1.0f/32)+EPS)));
        __syncthreads();
    }
    const uint4 *mp=(const uint4*)m+((blockIdx.x*S6+part)*reps*32+lane);
    int t0=blockIdx.y*4*NT;
    float4 z[NT];
    #pragma unroll
    for(int a=0;a<NT;a++)z[a]=make_float4(0,0,0,0);
    #pragma unroll
    for(int i=0;i<reps;i++) {
        uint4 mat=mp[i*32];
        int k=8*(part*reps+i)+sub;
        #pragma unroll
        for(int a=0;a<NT;a++) {
            int t=min(T-1,t0+a*4+row/2);
            const VP *x=(OP==O6 && FUSE)?sx:(OP==NG6?b->ng[t]:OP==DOWN6?b->hidden[t]:b->x[t]);
            unsigned v=x[k],u=x[k+4];
            if(row&1){v=vi6(v);u=vi6(u);}
            v6_mma(mat,v,u,z[a]);
        }
    }
    __shared__ float4 temp[NT][S6][32];
    #pragma unroll
    for(int a=0;a<NT;a++)temp[a][part][lane]=z[a];
    __syncthreads();
    if(part<NT) {
        int t=t0+4*part+sub;
        if(t<T) {
            float4 tot=temp[part][0][lane];
            #pragma unroll
            for(int i=1;i<S6;i++){
                float4 v=temp[part][i][lane];
                tot.x+=v.x;tot.y+=v.y;tot.z+=v.z;tot.w+=v.w;
            }
            #pragma unroll
            for(int j=0;j<2;j++) {
                int d=16*blockIdx.x+row+j*8;
                VC y=j?make_float2(tot.z,tot.w):make_float2(tot.x,tot.y);
                if(OP==NG6)b->ngproj[t][d]=y;
                if(OP==QKV6){
                    b->qkv[t][d]=y;
                    if(d>=VD && d<2*VD)s->layer[l].lag[(s->pos+t)&31][d-VD]=y;
                }
                if(OP==O6 || OP==DOWN6)b->mid[t][d]=y;
                if(OP==LM6)b->logits[t][d]=y.x;
            }
        }
    }
    if(FUSE) {
        int slot=OP==O6?l:OP==DOWN6?VMAXL+l:2*VMAXL;
        if(!v6_claim_last(&b->done[slot],gridDim.x))return;
        if(OP==O6)vnorm_t1<1>(w,s,b,l);
        if(OP==DOWN6)vnorm_t1<0>(w,s,b,l+1);
        if(OP==LM6)vemit_t1(s,b);
    }
}
#define V6_MAT(MET,NAME,K,S) \
 VG v6_##NAME(const VWeights *w,VState *s,VBuf *b,int l,int T) {vmatrix<MET,K,S,1,0>(w,s,b,l,T);} \
 VG v6_##NAME##_batch(const VWeights *w,VState *s,VBuf *b,int l,int T) {vmatrix<MET,K,S,4,0>(w,s,b,l,T);}
#define V6_MAT_F1(MET,NAME,K,S) \
 VG v6_##NAME##_t1(const VWeights *w,VState *s,VBuf *b,int l,int T) {vmatrix<MET,K,S,1,1>(w,s,b,l,T);} \
 VG v6_##NAME(const VWeights *w,VState *s,VBuf *b,int l,int T) {vmatrix<MET,K,S,1,0>(w,s,b,l,T);} \
 VG v6_##NAME##_batch(const VWeights *w,VState *s,VBuf *b,int l,int T) {vmatrix<MET,K,S,4,0>(w,s,b,l,T);}
V6_MAT(NG6,ngmat,VN,4)
V6_MAT(QKV6,qkv,256,4)
V6_MAT_F1(O6,wo,256,8)
// Use one activation fragment for both split-GLU matrices. Write into a
// distinct buffer so another output tile can still read incoming activations.
template<int NT> VDI void vup6(const VWeights *w,VBuf *b,int l,int T) {
    constexpr int S=4,N=VD/(S*8);
    const VP *m=w->layer[l].wu;
    int tx=threadIdx.x,lane=tx&31,r=lane>>2,k=lane&3,part=tx>>5;
    const uint4 *a=(const uint4*)m+(blockIdx.x*S+part)*N*32+lane;
    float4 v[NT],u[NT];
    #pragma unroll
    for(int j=0;j<NT;j++)v[j]=u[j]=make_float4(0,0,0,0);
    #pragma unroll
    for(int i=0;i<N;i++){
        uint4 f=a[i*32],g=a[VF*VD/4+i*32];
        int d=(part*N+i)*8+k;
        #pragma unroll
        for(int j=0;j<NT;j++){
            const VP *ptr=b->x[min(T-1,j*4+r/2)]+d;
            unsigned x=ptr[0],y=ptr[4];if(r&1){x=vi6(x);y=vi6(y);}
            v6_mma(f,x,y,u[j]);v6_mma(g,x,y,v[j]);
        }
    }
    __shared__ float4 U[NT][S][32],V[NT][S][32];
    #pragma unroll
    for(int j=0;j<NT;j++){U[j][part][lane]=u[j];V[j][part][lane]=v[j];}
    __syncthreads();
    if(part>=NT || 4*part+k>=T)return;
    float4 x=U[part][0][lane],y=V[part][0][lane];
    #pragma unroll
    for(int j=1;j<S;j++){
        float4 a=U[part][j][lane],b=V[part][j][lane];
        x.x+=a.x;x.y+=a.y;x.z+=a.z;x.w+=a.w;
        y.x+=b.x;y.y+=b.y;y.z+=b.z;y.w+=b.w;
    }
    VP *dest=b->hidden[part*4+k]+blockIdx.x*16+r;
    dest[0]=pack_u32_f16(x.x*sigmoidf_dev(x.x)*y.x,x.y*sigmoidf_dev(x.y)*y.y);
    dest[8]=pack_u32_f16(x.z*sigmoidf_dev(x.z)*y.z,x.w*sigmoidf_dev(x.w)*y.w);
}
VG v6_up(const VWeights* w,VState *s,VBuf *b,int l,int T){vup6<1>(w,b,l,T);}
VG v6_up_batch(const VWeights* w,VState *s,VBuf *b,int l,int T){vup6<4>(w,b,l,T);}
V6_MAT_F1(DOWN6,down,VF,8)
V6_MAT_F1(LM6,head,256,8)

template<int P,int SINGLE> VDI void vnorm(const VWeights *w,VState *s,VBuf *b,int l) {
    int t=blockIdx.x,d=threadIdx.x,pos=s->pos+t;
    __shared__ float scratch[8];
    VC left,right;
    if(!P && !l) {
        int tok=b->tokens[t];
        left=gate6(mload(w->emb[tok][d]),b->ngproj[t][d],w->ngbias[0],scratch);
        right=mscale(left,0.5f);
    } else {
        left=b->left[t][d];right=b->right[t][d];
        mix6(left,right,b->mid[t][d],w->layer[P?l:l-1].part[1-P].mix);
        if(!P && l==1)left=gate6(left,b->ngproj[t][VD+d],w->ngbias[1],scratch);
    }
    if(!P && l==w->nl) {
        VC a=mmac(w->depth[w->nl],mplus(left,right),b->depth[t][d]);
        float ir=rsqrtf(vsum(scratch,norm6(a))*(1.0f/VD)+EPS);
        VC z=gate6(mscale(a,w->norm[d]*ir),b->ngproj[t][VD*2+d],w->ngbias[2],scratch);
        b->psi[t][d]=z;
        s->key[pos&63][d]=unit6(z);
        if(!s->policy)b->x[t][d]=mstore(z);
        return;
    }
    b->left[t][d]=left;b->right[t][d]=right;
    const VSub& f=w->layer[l].part[P];
    VC x=read6(left,right,f.mix);
    if(!P)b->depth[t][d]=mmac(w->depth[l],x,l?b->depth[t][d]:zero6());
    float ir=rsqrtf(vsum(scratch,norm6(x))*(1.0f/VD)+EPS);
    VC z=mscale(x,ir*f.norm[d]);
    s->layer[l].conv[P][pos&31][d]=z;
    if(SINGLE)b->x[t][d]=mstore(conv6<P>(f,s->layer[l],z,pos,d));
}
template<int P> VDI void vconv(const VWeights *w,VState *s,VBuf *b,int l) {
    int t=blockIdx.x,d=threadIdx.x,pos=s->pos+t;
    const VLayerState& st=s->layer[l];
    b->x[t][d]=mstore(conv6<P>(w->layer[l].part[P],st,st.conv[P][pos&31][d],pos,d));
}
#define V6_NORM(N,P) \
VG v6_norm##N(const VWeights *w,VState *s,VBuf *b,int l) {vnorm<P,0>(w,s,b,l);} \
VG v6_normconv##N(const VWeights *w,VState *s,VBuf *b,int l) {vnorm<P,1>(w,s,b,l);} \
VG v6_conv##N(const VWeights *w,VState *s,VBuf *b,int l) {vconv<P>(w,s,b,l);}
V6_NORM(0,0)
V6_NORM(1,1)

VDI void vkv6(VLayerState& st,int h,int slot,int c,VC k,VC v) {
    int row=slot&15;
    VTile& m=st.tile[h][slot>>4];
    m.k[c/8][row>>3][4*(row&7)+(c&3)][(c>>2)&1]=mstore(k);
    unsigned z=mstore(v);
    int lane=(c&3)*8+((row&7)>>1);
    int el=(row&1)+((row>>3)*2);
    m.v[c/4][lane][el]=(unsigned short)z;
    m.v[c/4][lane+4][el]=(unsigned short)(z>>16);
}
VDI void vkv6_read(const VLayerState& st,int h,int slot,int c,VC &k,VC &v) {
    int row=slot&15;
    const VTile& m=st.tile[h][slot>>4];
    k=mload(m.k[c/8][row>>3][4*(row&7)+(c&3)][(c>>2)&1]);
    int lane=(c&3)*8+((row&7)>>1);
    int el=(row&1)+((row>>3)*2);
    unsigned z=(unsigned)m.v[c/4][lane][el]|((unsigned)m.v[c/4][lane+4][el]<<16);
    v=mload(z);
}
VDI unsigned long long v6_encode_bc4s_16(const float vals[16]) {
    float mn=vals[0], mx=vals[0];
    #pragma unroll
    for(int i=1;i<16;i++){ mn=fminf(mn,vals[i]); mx=fmaxf(mx,vals[i]); }
    int e0=max(-127,min(127,__float2int_rn(fminf(1.0f,fmaxf(-1.0f,mx))*127.0f)));
    int e1=max(-127,min(127,__float2int_rn(fminf(1.0f,fmaxf(-1.0f,mn))*127.0f)));
    if(e0==e1){ if(e0<127) e0++; else e1--; }
    float a0=(float)e0*(1.0f/127.0f), a1=(float)e1*(1.0f/127.0f);
    float span=a0-a1;
    float inv_span=(span>1e-7f)?(7.0f/span):0.0f;
    unsigned long long idx_bits=0ULL;
    #pragma unroll
    for(int i=0;i<16;i++){
        float v=fminf(a0,fmaxf(a1,vals[i]));
        int step=max(0,min(7,__float2int_rn((a0-v)*inv_span)));
        unsigned code=(step==0)?0u:((step==7)?1u:(unsigned)(step+1));
        idx_bits|=((unsigned long long)code<<(3*i));
    }
    return (unsigned long long)(unsigned char)(signed char)e0
         | ((unsigned long long)(unsigned char)(signed char)e1<<8)
         | (idx_bits<<16);
}
// Pack n_quads x 4 tokens starting at pos0 from VState hot ring into 16B BC5_SNORM blocks
// across all VMAXL layers in parallel (grid=(n_quads, nl), block=64).
VG v6_tmu_pack_4(const VState *s,uint4 *out_k,uint4 *out_v,float *G_cold,int max_tok,int pos0,int n_quads) {
    int by=blockIdx.x, l=blockIdx.y, bx=threadIdx.x;
    int h=bx>>3, c0=(bx&7)<<2, t0=pos0+(by<<2);
    const VLayerState& st=s->layer[l];
    float kr[16],ki[16],vr[16],vi[16];
    #pragma unroll
    for(int dy=0;dy<4;dy++){
        int slot=(t0+dy)%VR;
        #pragma unroll
        for(int dx=0;dx<4;dx++){
            VC k,v; vkv6_read(st,h,slot,c0+dx,k,v);
            int idx=(dy<<2)|dx;
            kr[idx]=k.x; ki[idx]=k.y; vr[idx]=v.x; vi[idx]=v.y;
        }
    }
    unsigned long long kbr=v6_encode_bc4s_16(kr), kbi=v6_encode_bc4s_16(ki);
    unsigned long long vbr=v6_encode_bc4s_16(vr), vbi=v6_encode_bc4s_16(vi);
    size_t boff=((size_t)l*(size_t)n_quads+(size_t)by)*64ULL+(size_t)bx;
    out_k[boff]=make_uint4((unsigned)kbr,(unsigned)(kbr>>32),(unsigned)kbi,(unsigned)(kbi>>32));
    out_v[boff]=make_uint4((unsigned)vbr,(unsigned)(vbr>>32),(unsigned)vbi,(unsigned)(vbi>>32));
    if(bx<VH){
        float *gd=G_cold+((size_t)l*VH+(size_t)bx)*(size_t)max_tok;
        #pragma unroll
        for(int dy=0;dy<4;dy++) gd[(t0+dy)%max_tok]=st.G[bx][(t0+dy)%VR];
    }
}
// Hardware TMU BC5_SNORM cold-KV attention (Hot 1K FP16 ring + Cold 1K..64K TMU texture).
// ZERO-SPILL T=1 specialized kernel:
//   - grid=(VH*VTMU_SPLITS, 1), block=256 (64 CTAs saturating all 20 SMs!)
//   - Pure scalar registers (pk, dn, acc) -> ZERO local-memory spill
//   - Newest-to-oldest scan + Uniform Warp-Lockstep Lazy-V (sc > pk - 18.0f)
//   - Exact Unit-Norm Cauchy-Schwarz Monotonic Early-Break:
//       since |Re<q,k>| <= 1.1 and G_j is non-decreasing, if 1.1*|beta| - (g_now - G_j) < pk - 18,
//       ALL older tokens j' <= j contribute < 1.5e-8 -> exact warp break!

VDI float4 review_pair(cudaTextureObject_t handle, float x, float y) {
  float4 a=tex2D<float4>(handle,x,y-.5f);
  float4 b=tex2D<float4>(handle,x,y+.5f);
  return make_float4(.5f*(a.x+b.x),.5f*(a.y+b.y),0.f,0.f);
}
VG v6_tmu_attn_t1(const VWeights *w,const VState *s,VBuf *b,const VTMUDev *tmu,int l,int T) {
    int bid=blockIdx.x, h=bid/VTMU_SPLITS, sp=bid%VTMU_SPLITS;
    int tid=threadIdx.x, warp=tid>>5, c=tid&31;
    int pos_t=s->pos;
    int j_hi=pos_t-VW;
    int hor=tmu->horizon;
    int j_lo=(pos_t-hor+1>0)?(pos_t-hor+1):0;
    if(j_hi<j_lo) {
        if(warp==0){
            if(c==0){b->maxs[0][h][VS+sp]=-1e30f;b->den[0][h][VS+sp]=0.0f;}
            b->agg[0][h][VS+sp][c]=zero6();
        }
        return;
    }
    cudaTextureObject_t texK=(cudaTextureObject_t)tmu->texK[l];
    cudaTextureObject_t texV=(cudaTextureObject_t)tmu->texV[l];
    int max_tok=tmu->max_tok, mask=max_tok-1;
    const float *G_lh=(const float *)tmu->G_dev+((size_t)l*VH+(size_t)h)*(size_t)max_tok;
    VC q=mload(b->rotq[0][h*32+c]);
    float beta=w->layer[l].beta[h];
    float max_dot_sc=1.10f*fabsf(beta);
    float g_now=s->layer[l].G[h][pos_t%VR];
    float fx=(float)(h*32+c)+0.5f;

    float pk=-1e30f, dn=0.0f;
    VC acc=zero6();
    int q_lo=j_lo>>2, q_hi=j_hi>>2;
    int stride=VTMU_SPLITS*8;
    for(int qidx=q_hi-(sp*8+warp); qidx>=q_lo; qidx-=stride) {
        int j0=qidx<<2;
        int j_top=min(j0+3, j_hi);
        if(j_top>=j_lo){
            float g_top=G_lh[j_top&mask];
            if(pk>-1e29f && (max_dot_sc-(g_now-g_top))<(pk-18.0f)) break;
        }
#ifdef V8_TMU_MIPMAP
        // tmu->committed = mode: 0=Mip0(1B), 1=HW-Linear Mip1(2B), 2=Mip2(4B), 3=Foveated-BLT(Mip0/Mip1), 4=Foveated-BLT(Mip0/Mip2)
        int mip_mode = tmu->committed;
        const unsigned char *sal = (const unsigned char *)s->far_dev;
        int is_full = (j0 >= j_lo && j0 + 3 <= j_hi);
        int coarse = 0;
        if (is_full && mip_mode == 1) coarse = 1;
        else if (is_full && mip_mode == 2) coarse = 2;
        else if (is_full && mip_mode == 3 && sal && !sal[(j0 & mask) >> 2]) coarse = 1;
        else if (is_full && mip_mode == 4 && sal && !sal[(j0 & mask) >> 2]) coarse = 2;
        if (coarse == 1) {
            // 2-byte HW bilinear patch via single tex2D at vertical midpoint (jm + 1.0f)!
            #pragma unroll
            for(int p2=1;p2>=0;p2--){
                int jm=(j0+p2*2)&mask;
                float fy=(float)jm+1.0f;
                float4 kv=review_pair(texK,fx,fy);
                float gj=0.5f*(G_lh[jm]+G_lh[(jm+1)&mask]);
                float sc=beta*warp_sum32(q.x*kv.x+q.y*kv.y)-(g_now-gj)+0.69314718f;
                if(sc>pk-18.0f){
                    float4 vv=review_pair(texV,fx,fy);
                    float np=fmaxf(pk,sc), eo=(pk>-1e29f)?__expf(pk-np):0.0f, en=__expf(sc-np);
                    dn=fmaf(dn,eo,en); acc.x=fmaf(acc.x,eo,en*vv.x); acc.y=fmaf(acc.y,eo,en*vv.y); pk=np;
                }
            }
            continue;
        } else if (coarse == 2) {
            // 4-byte subword patch: 2 HW linear fetches averaged -> 1 dot/exp with log(4) weight!
            int jm=j0&mask;
            float4 k0=review_pair(texK,fx,(float)jm+1.0f);
            float4 k1=review_pair(texK,fx,(float)((jm+2)&mask)+1.0f);
            float kx=0.5f*(k0.x+k1.x), ky=0.5f*(k0.y+k1.y);
            float gj=0.25f*(G_lh[jm]+G_lh[(jm+1)&mask]+G_lh[(jm+2)&mask]+G_lh[(jm+3)&mask]);
            float sc=beta*warp_sum32(q.x*kx+q.y*ky)-(g_now-gj)+1.38629436f;
            if(sc>pk-18.0f){
                float4 v0=review_pair(texV,fx,(float)jm+1.0f);
                float4 v1=review_pair(texV,fx,(float)((jm+2)&mask)+1.0f);
                float vx=0.5f*(v0.x+v1.x), vy=0.5f*(v0.y+v1.y);
                float np=fmaxf(pk,sc), eo=(pk>-1e29f)?__expf(pk-np):0.0f, en=__expf(sc-np);
                dn=fmaf(dn,eo,en); acc.x=fmaf(acc.x,eo,en*vx); acc.y=fmaf(acc.y,eo,en*vy); pk=np;
            }
            continue;
        }
#endif
        #pragma unroll
        for(int dy=3;dy>=0;dy--){
            int j=j0+dy;
            if(j<j_lo || j>j_hi) continue;
            int jm=j&mask;
            float fy=(float)jm+0.5f;
            float4 kv=tex2D<float4>(texK,fx,fy);
            float sc=beta*warp_sum32(q.x*kv.x+q.y*kv.y)-(g_now-G_lh[jm]);
            if(sc>pk-18.0f){
                float4 vv=tex2D<float4>(texV,fx,fy);
                float np=fmaxf(pk,sc);
                float eo=(pk>-1e29f)?__expf(pk-np):0.0f;
                float en=__expf(sc-np);
                dn=fmaf(dn,eo,en);
                acc.x=fmaf(acc.x,eo,en*vv.x);
                acc.y=fmaf(acc.y,eo,en*vv.y);
                pk=np;
            }
        }
    }
    __shared__ float w_pk[8], w_dn[8];
    __shared__ VC w_ag[8][32];
    if(c==0){w_pk[warp]=pk;w_dn[warp]=dn;}
    w_ag[warp][c]=acc;
    __syncthreads();
    if(warp==0){
        float fp=w_pk[0], fd=0.0f;
        #pragma unroll
        for(int w2=1;w2<8;w2++) fp=fmaxf(fp,w_pk[w2]);
        VC fy=zero6();
        if(fp>-1e29f){
            #pragma unroll
            for(int w2=0;w2<8;w2++){
                if(w_pk[w2]>-1e29f){
                    float e=__expf(w_pk[w2]-fp);
                    fy=mplus(fy,mscale(w_ag[w2][c],e));
                    fd=fmaf(e,w_dn[w2],fd);
                }
            }
        }
        if(c==0){b->maxs[0][h][VS+sp]=fp;b->den[0][h][VS+sp]=fd;}
        b->agg[0][h][VS+sp][c]=fy;
    }
}

// ZERO-SPILL Q4-batched prefill kernel (T > 1):
//   - grid=(VH*VTMU_SPLITS, (T+3)/4), block=256 (4 queries share 1 texK/texV load!)
//   - Explicit scalar registers q0..q3, pk0..pk3, dn0..dn3, acc0..acc3 -> ZERO local-mem spill!
//   - Exact Cauchy-Schwarz Monotonic Early-Break + Warp-Lockstep Lazy-V!
VG v6_tmu_attn_q4(const VWeights *w,const VState *s,VBuf *b,const VTMUDev *tmu,int l,int T) {
    int bid=blockIdx.x, h=bid/VTMU_SPLITS, sp=bid%VTMU_SPLITS;
    int t0=blockIdx.y*4;
    int nt=min(4, T-t0);
    int tid=threadIdx.x, warp=tid>>5, c=tid&31;
    int hor=tmu->horizon;
    int p0=s->pos+t0, pmax=p0+nt-1;
    int max_j_hi=pmax-VW;
    int min_j_lo=(p0-hor+1>0)?(p0-hor+1):0;

    if(max_j_hi<min_j_lo) {
        if(warp==0){
            for(int k=0;k<nt;k++){
                int t=t0+k;
                if(c==0){b->maxs[t][h][VS+sp]=-1e30f;b->den[t][h][VS+sp]=0.0f;}
                b->agg[t][h][VS+sp][c]=zero6();
            }
        }
        return;
    }

    int t1=min(t0+1,T-1), t2=min(t0+2,T-1), t3=min(t0+3,T-1);
    VC q0=mload(b->rotq[t0][h*32+c]), q1=mload(b->rotq[t1][h*32+c]);
    VC q2=mload(b->rotq[t2][h*32+c]), q3=mload(b->rotq[t3][h*32+c]);
    float gn0=s->layer[l].G[h][(s->pos+t0)%VR], gn1=s->layer[l].G[h][(s->pos+t1)%VR];
    float gn2=s->layer[l].G[h][(s->pos+t2)%VR], gn3=s->layer[l].G[h][(s->pos+t3)%VR];
    int hi0=s->pos+t0-VW, hi1=s->pos+t1-VW, hi2=s->pos+t2-VW, hi3=s->pos+t3-VW;
    int lo0=max(0,s->pos+t0-hor+1), lo1=max(0,s->pos+t1-hor+1);
    int lo2=max(0,s->pos+t2-hor+1), lo3=max(0,s->pos+t3-hor+1);
    if(nt<2) hi1=-1; if(nt<3) hi2=-1; if(nt<4) hi3=-1;

    cudaTextureObject_t texK=(cudaTextureObject_t)tmu->texK[l];
    cudaTextureObject_t texV=(cudaTextureObject_t)tmu->texV[l];
    int max_tok=tmu->max_tok, mask=max_tok-1;
    const float *G_lh=(const float *)tmu->G_dev+((size_t)l*VH+(size_t)h)*(size_t)max_tok;
    float beta=w->layer[l].beta[h];
    float max_dot_sc=1.10f*fabsf(beta);
    float fx=(float)(h*32+c)+0.5f;

    float pk0=-1e30f,pk1=-1e30f,pk2=-1e30f,pk3=-1e30f;
    float dn0=0.0f,dn1=0.0f,dn2=0.0f,dn3=0.0f;
    VC a0=zero6(),a1=zero6(),a2=zero6(),a3=zero6();

    int q_lo=min_j_lo>>2, q_hi=max_j_hi>>2;
    int stride=VTMU_SPLITS*8;
    for(int qidx=q_hi-(sp*8+warp); qidx>=q_lo; qidx-=stride) {
        int j0=qidx<<2;
        int j_top=min(j0+3, max_j_hi);
        if(j_top>=min_j_lo){
            float g_top=G_lh[j_top&mask];
            int stop0=(hi0<lo0)||(pk0>-1e29f && (max_dot_sc-(gn0-g_top))<(pk0-18.0f));
            int stop1=(hi1<lo1)||(pk1>-1e29f && (max_dot_sc-(gn1-g_top))<(pk1-18.0f));
            int stop2=(hi2<lo2)||(pk2>-1e29f && (max_dot_sc-(gn2-g_top))<(pk2-18.0f));
            int stop3=(hi3<lo3)||(pk3>-1e29f && (max_dot_sc-(gn3-g_top))<(pk3-18.0f));
            if(stop0 && stop1 && stop2 && stop3) break;
        }
        #pragma unroll
        for(int dy=3;dy>=0;dy--){
            int j=j0+dy;
            if(j<min_j_lo || j>max_j_hi) continue;
            int jm=j&mask;
            float fy=(float)jm+0.5f;
            float4 kv=tex2D<float4>(texK,fx,fy);
            float gj=G_lh[jm];
            float s0=(j>=lo0 && j<=hi0)?(beta*warp_sum32(q0.x*kv.x+q0.y*kv.y)-(gn0-gj)):-1e30f;
            float s1=(j>=lo1 && j<=hi1)?(beta*warp_sum32(q1.x*kv.x+q1.y*kv.y)-(gn1-gj)):-1e30f;
            float s2=(j>=lo2 && j<=hi2)?(beta*warp_sum32(q2.x*kv.x+q2.y*kv.y)-(gn2-gj)):-1e30f;
            float s3=(j>=lo3 && j<=hi3)?(beta*warp_sum32(q3.x*kv.x+q3.y*kv.y)-(gn3-gj)):-1e30f;
            int need_v=(s0>pk0-18.0f)||(s1>pk1-18.0f)||(s2>pk2-18.0f)||(s3>pk3-18.0f);
            if(need_v){
                float4 vv=tex2D<float4>(texV,fx,fy);
                if(s0>pk0-18.0f){float np=fmaxf(pk0,s0),eo=(pk0>-1e29f)?__expf(pk0-np):0.0f,en=__expf(s0-np);dn0=fmaf(dn0,eo,en);a0.x=fmaf(a0.x,eo,en*vv.x);a0.y=fmaf(a0.y,eo,en*vv.y);pk0=np;}
                if(s1>pk1-18.0f){float np=fmaxf(pk1,s1),eo=(pk1>-1e29f)?__expf(pk1-np):0.0f,en=__expf(s1-np);dn1=fmaf(dn1,eo,en);a1.x=fmaf(a1.x,eo,en*vv.x);a1.y=fmaf(a1.y,eo,en*vv.y);pk1=np;}
                if(s2>pk2-18.0f){float np=fmaxf(pk2,s2),eo=(pk2>-1e29f)?__expf(pk2-np):0.0f,en=__expf(s2-np);dn2=fmaf(dn2,eo,en);a2.x=fmaf(a2.x,eo,en*vv.x);a2.y=fmaf(a2.y,eo,en*vv.y);pk2=np;}
                if(s3>pk3-18.0f){float np=fmaxf(pk3,s3),eo=(pk3>-1e29f)?__expf(pk3-np):0.0f,en=__expf(s3-np);dn3=fmaf(dn3,eo,en);a3.x=fmaf(a3.x,eo,en*vv.x);a3.y=fmaf(a3.y,eo,en*vv.y);pk3=np;}
            }
        }
    }
    __shared__ float w_pk[8], w_dn[8];
    __shared__ VC w_ag[8][32];
    #define REDUCE_Q(KIDX, TIDX, PKV, DNV, AV) do { if((KIDX)<nt){ \
        if(c==0){w_pk[warp]=(PKV);w_dn[warp]=(DNV);} w_ag[warp][c]=(AV); __syncthreads(); \
        if(warp==0){ float fp=w_pk[0],fd=0.0f; \
            for(int w2=1;w2<8;w2++) fp=fmaxf(fp,w_pk[w2]); \
            VC fy=zero6(); if(fp>-1e29f){ for(int w2=0;w2<8;w2++){ if(w_pk[w2]>-1e29f){ float e=__expf(w_pk[w2]-fp); fy=mplus(fy,mscale(w_ag[w2][c],e)); fd=fmaf(e,w_dn[w2],fd); }}} \
            if(c==0){b->maxs[(TIDX)][h][VS+sp]=fp;b->den[(TIDX)][h][VS+sp]=fd;} b->agg[(TIDX)][h][VS+sp][c]=fy; \
        } __syncthreads(); } } while(0)
    REDUCE_Q(0, t0, pk0, dn0, a0);
    REDUCE_Q(1, t1, pk1, dn1, a1);
    REDUCE_Q(2, t2, pk2, dn2, a2);
    REDUCE_Q(3, t3, pk3, dn3, a3);
    #undef REDUCE_Q
}
#ifdef V8_BC5_KV_SIM
VDI float bc4s_snap_val(float x,float mn,float mx) {
    int e0=max(-127,min(127,__float2int_rn(fminf(1.0f,fmaxf(-1.0f,mx))*127.0f)));
    int e1=max(-127,min(127,__float2int_rn(fminf(1.0f,fmaxf(-1.0f,mn))*127.0f)));
    if(e0==e1){ if(e0<127) e0++; else e1--; }
    float a0=(float)e0*(1.0f/127.0f), a1=(float)e1*(1.0f/127.0f);
    float span=a0-a1;
    if(span<1e-7f) return a0;
    float v=fminf(a0,fmaxf(a1,x));
    int step=max(0,min(7,__float2int_rn((a0-v)*(7.0f/span))));
    return ((float)(7-step)*a0+(float)step*a1)*(1.0f/7.0f);
}
VDI float bc4s_snap_16ch(float x) {
    float mn=x, mx=x;
    #pragma unroll
    for(int o=1;o<=8;o<<=1){
        mn=fminf(mn,__shfl_xor_sync(0xFFFFFFFFu,mn,o));
        mx=fmaxf(mx,__shfl_xor_sync(0xFFFFFFFFu,mx,o));
    }
    return bc4s_snap_val(x,mn,mx);
}
VDI void bc4s_snap_4x4(float v[4]) {
    float mn=fminf(fminf(v[0],v[1]),fminf(v[2],v[3]));
    float mx=fmaxf(fmaxf(v[0],v[1]),fmaxf(v[2],v[3]));
    mn=fminf(mn,__shfl_xor_sync(0xFFFFFFFFu,mn,1));
    mn=fminf(mn,__shfl_xor_sync(0xFFFFFFFFu,mn,2));
    mx=fmaxf(mx,__shfl_xor_sync(0xFFFFFFFFu,mx,1));
    mx=fmaxf(mx,__shfl_xor_sync(0xFFFFFFFFu,mx,2));
    #pragma unroll
    for(int i=0;i<4;i++) v[i]=bc4s_snap_val(v[i],mn,mx);
}
VDI void vkv6_bc5_compress_quad(VLayerState& st,int h,int pos0,int c) {
    float kr[4],ki[4],vr[4],vi[4];
    #pragma unroll
    for(int dy=0;dy<4;dy++){
        VC k,v; vkv6_read(st,h,(pos0+dy)%VR,c,k,v);
        kr[dy]=k.x; ki[dy]=k.y; vr[dy]=v.x; vi[dy]=v.y;
    }
    bc4s_snap_4x4(kr); bc4s_snap_4x4(ki); bc4s_snap_4x4(vr); bc4s_snap_4x4(vi);
    #pragma unroll
    for(int dy=0;dy<4;dy++){
        vkv6(st,h,(pos0+dy)%VR,c,make_float2(kr[dy],ki[dy]),make_float2(vr[dy],vi[dy]));
    }
}
#endif
VG v6_prep(const VWeights* w,VState *s,VBuf *b,int l) {
    int t=blockIdx.x,h=blockIdx.y,c=threadIdx.x,d=32*h+c;
    int pos=s->pos+t,off=t*VD+d;
    VRec& a=b->rec[l];
    VLayerState& st=s->layer[l];
    const VLayer& f=w->layer[l];
    VC q=b->qkv[t][d],k=b->qkv[t][d+VD],v=b->qkv[t][d+2*VD];
    #pragma unroll
    for(int i=1;i<=3;i++)if(pos>=i)k=mplus(k,mult6(f.shift[i-1][d],st.lag[(pos-i)&31][d]));
    if(l)v=mplus(mscale(v,1-f.vlam),mscale(b->v0[t][d],f.vlam));
    else b->v0[t][d]=v;
    q=unit6(q);k=unit6(k);v=unit6(v);
    q=unit6(mscale(q,__powf(norm6(q)+SHARP_EPS,f.qsh[h])));
    k=unit6(mscale(k,__powf(norm6(k)+SHARP_EPS,f.ksh[h])));
    VC pole=f.pole[d];
    VC z=mplus(q,mscale(pole,-warp_sum32(dot6(pole,q))));
    float th=f.geo[h]*sqrtf(warp_sum32(norm6(z))+1e-7f),sn,cs;
    __sincosf(th,&sn,&cs);
    VC psi=mplus(mscale(pole,cs),mscale(z,f.geo[h]*(th<1e-3f?1-th*th*(1.0f/6):sn/th)));
    a.pr[off]=psi.x;a.pi[off]=psi.y;
    a.qr[off]=q.x;a.qi[off]=q.y;
    a.kr[off]=k.x;a.ki[off]=k.y;
    a.vr[off]=v.x;a.vi[off]=v.y;
    __sincosf(f.omega[d]*pos,&sn,&cs);
    VC rot=make_float2(cs,-sn);
    VC rk=mult6(rot,k);
    b->rotq[t][d]=mstore(mult6(rot,q));
#if defined(V8_BC5_KV_SIM) && V8_BC5_KV_SIM == 1
    rk=make_float2(bc4s_snap_16ch(rk.x),bc4s_snap_16ch(rk.y));
    v =make_float2(bc4s_snap_16ch(v.x), bc4s_snap_16ch(v.y));
#endif
    vkv6(st,h,pos%VR,c,rk,v);
#if defined(V8_BC5_KV_SIM) && V8_BC5_KV_SIM == 2
    if((pos&3)==3) vkv6_bc5_compress_quad(st,h,pos-3,c);
#elif defined(V8_BC5_KV_SIM) && V8_BC5_KV_SIM == 3
    if(pos>=1024 && (((pos-1024)&3)==3)) vkv6_bc5_compress_quad(st,h,pos-1027,c);
#endif
    float gval=0.0f;
    if(c==0){
        a.ctrl[t*VH+h]=sigmoidf_dev(b->qkv[t][3*VD+h].x+f.ctrl[h]);
        float g=s->pos?st.G[h][(s->pos-1)%VR]:0;
        for(int j=0;j<=t;j++)g+=0.05f*softplusf(b->qkv[j][3*VD+VH+h].x+f.dgb[h]);
        st.G[h][pos%VR]=g;
        gval=g;
    }
#ifndef V8_TMU_MIPMAP
    if(s->far_dev) {
        VFarState *far=(VFarState*)s->far_dev;
        int sl=far->slot_of[l][h];
        if(sl>=0) {
            int fpos=pos%VFAR_TOK;
            far->raw_k[sl][fpos][c]=mstore(rk);
            far->raw_v[sl][fpos][c]=mstore(v);
            if(c==0) far->raw_G[sl][fpos]=gval;
        }
    }
#endif
}

// 1-barrier-per-step Ortho + EMA recurrence, bit-exact to ortho_ema_chunk.
VG v6_ortho_ema(
    const float *psir, const float *psii,
    const float *qnr,  const float *qni,
    const float *knr,  const float *kni,
    const float *vnr,  const float *vni,
    const float *ctrl_sig,
    const float *Rr, const float *Ri, int use_rotor,
    float *ortho_mr, float *ortho_mi,
    const float *zhr, const float *zhi,
    const float *ema_alpha, const float *ema_beta, const float *ema_gain,
    float *ema_rr, float *ema_ri,
    float *yc0_r, float *yc0_i, float *yc1_r, float *yc1_i,
    float *ckpt_ortho_mr, float *ckpt_ortho_mi,
    float *ckpt_ema_rr, float *ckpt_ema_ri,
    int save_ckpt, int restore_slot, int t_start,
    int T, int H, int write_out
) {
    int comp=blockIdx.x,h=blockIdx.y,tx=threadIdx.x,w=tx>>5,c=tx&31,D=H*DH32;
    int nt=T-t_start;
    __shared__ union {
        struct {
            float sqr[VT][DH32],sqi[VT][DH32],skr[VT][DH32],ski[VT][DH32],svr[VT][DH32],svi[VT][DH32];
            float sctrl[VT],scr[2][DH32],sci[2][DH32],red_r[2][8][DH32],red_i[2][8][DH32];
        } o;
        struct {
            float sqr[VT][DH32],sqi[VT][DH32],svr[VT][DH32],svi[VT][DH32];
            float s_rr[2][EMA_M][DH32],s_ri[2][EMA_M][DH32],s_sc[2][EMA_M];
        } e;
    } sh;
    if(comp==0) {
        int p=c>>1,par=c&1,hp=h*(DH32/2)+p;
        int has_rot=(use_rotor==1)||(use_rotor==2 && h>=(H/2));
        float r0r=(par==0)?1.0f:0.0f,r0i=0.0f,r1r=(par==1)?1.0f:0.0f,r1i=0.0f;
        if(has_rot){r0r=Rr[hp*4+par];r0i=Ri[hp*4+par];r1r=Rr[hp*4+2+par];r1i=Ri[hp*4+2+par];}
        for(int idx=tx;idx<nt*DH32;idx+=256) {
            int dt=idx>>5,cc=idx&31,t=t_start+dt,off=t*D+h*DH32+cc;
            if(write_out){sh.o.sqr[dt][cc]=psir[off];sh.o.sqi[dt][cc]=psii[off];}
            sh.o.skr[dt][cc]=knr[off];sh.o.ski[dt][cc]=kni[off];
            sh.o.svr[dt][cc]=vnr[off];sh.o.svi[dt][cc]=vni[off];
        }
        if(tx<nt)sh.o.sctrl[tx]=ctrl_sig[(t_start+tx)*H+h];
        size_t mstride=(size_t)H*DH32*DH32;
        int mbase=h*(DH32*DH32);
        const float *src_mr=(restore_slot>=0)?(ckpt_ortho_mr+(size_t)restore_slot*mstride):ortho_mr;
        const float *src_mi=(restore_slot>=0)?(ckpt_ortho_mi+(size_t)restore_slot*mstride):ortho_mi;
        float mr[4],mi[4];
        #pragma unroll
        for(int k=0;k<4;k++){int r=w+k*8;mr[k]=src_mr[mbase+r*DH32+c];mi[k]=src_mi[mbase+r*DH32+c];}
        __syncthreads();
        for(int dt=0;dt<nt;dt++) {
            int t=t_start+dt,buf=dt&1;
            if(save_ckpt && (t&3)==0) {
                size_t co=(size_t)(t>>2)*mstride+(size_t)mbase;
                #pragma unroll
                for(int k=0;k<4;k++){int r=w+k*8;ckpt_ortho_mr[co+r*DH32+c]=mr[k];ckpt_ortho_mi[co+r*DH32+c]=mi[k];}
            }
            float sv=sh.o.sctrl[dt],sk_c_r=sh.o.skr[dt][c],sk_c_i=sh.o.ski[dt][c];
            float ar[4],ai[4],rr_acc=0.0f,ri_acc=0.0f;
            #pragma unroll
            for(int k=0;k<4;k++) {
                int r=w+k*8;
                if(has_rot) {
                    float omr=__shfl_xor_sync(0xffffffff,mr[k],1),omi=__shfl_xor_sync(0xffffffff,mi[k],1);
                    float m0r=(par==0)?mr[k]:omr,m0i=(par==0)?mi[k]:omi;
                    float m1r=(par==0)?omr:mr[k],m1i=(par==0)?omi:mi[k];
                    ar[k]=(m0r*r0r-m0i*r0i)+(m1r*r1r-m1i*r1i);ai[k]=(m0r*r0i+m0i*r0r)+(m1r*r1i+m1i*r1r);
                } else {ar[k]=mr[k];ai[k]=mi[k];}
                float c_r=warp_sum32(ar[k]*sk_c_r-ai[k]*sk_c_i),c_i=warp_sum32(ar[k]*sk_c_i+ai[k]*sk_c_r);
                if(c==0){sh.o.scr[buf][r]=c_r;sh.o.sci[buf][r]=c_i;}
                float vr=sh.o.svr[dt][r],vi=sh.o.svi[dt][r];
                rr_acc+=vr*ar[k]+vi*ai[k];ri_acc+=vr*ai[k]-vi*ar[k];
            }
            sh.o.red_r[buf][w][c]=rr_acc;sh.o.red_i[buf][w][c]=ri_acc;
            __syncthreads();
            float sr=0.0f,si=0.0f;
            #pragma unroll
            for(int j=0;j<8;j++){sr+=sh.o.red_r[buf][j][c];si+=sh.o.red_i[buf][j][c];}
            float sv_c_r=sh.o.svr[dt][c],sv_c_i=sh.o.svi[dt][c];
            float sc_c_r=sh.o.scr[buf][c],sc_c_i=sh.o.sci[buf][c];
            float alr=warp_sum32(sv_c_r*sc_c_r+sv_c_i*sc_c_i),ali=warp_sum32(sv_c_r*sc_c_i-sv_c_i*sc_c_r);
            float sq_c_r=write_out?sh.o.sqr[dt][c]:0.0f,sq_c_i=write_out?sh.o.sqi[dt][c]:0.0f;
            #pragma unroll
            for(int k=0;k<4;k++) {
                int r=w+k*8;
                float vr=sh.o.svr[dt][r],vi=sh.o.svi[dt][r];
                float cr=sh.o.scr[buf][r],ci=sh.o.sci[buf][r];
                float vkr=vr*sk_c_r+vi*sk_c_i,vki=vi*sk_c_r-vr*sk_c_i;
                float t1r=(1.0f+alr)*vkr-ali*vki,t1i=(1.0f+alr)*vki+ali*vkr;
                float t2r=vr*sr-vi*si,t2i=vr*si+vi*sr;
                float t3r=cr*sk_c_r+ci*sk_c_i,t3i=ci*sk_c_r-cr*sk_c_i;
                mr[k]=ar[k]+sv*(t1r-t2r-t3r);mi[k]=ai[k]+sv*(t1i-t2i-t3i);
                if(write_out) {
                    float sum_r=warp_sum32(mr[k]*sq_c_r-mi[k]*sq_c_i),sum_i=warp_sum32(mr[k]*sq_c_i+mi[k]*sq_c_r);
                    if(c==0){int yoff=t*D+h*DH32+r;yc0_r[yoff]=sum_r;yc0_i[yoff]=sum_i;}
                }
            }
        }
        #pragma unroll
        for(int k=0;k<4;k++){int r=w+k*8;ortho_mr[mbase+r*DH32+c]=mr[k];ortho_mi[mbase+r*DH32+c]=mi[k];}
    } else {
        size_t estride=(size_t)H*EMA_M*DH32;
        int zoff=(h*EMA_M+w)*DH32+c;
        float zh_r=zhr[zoff],zh_i=zhi[zoff],alpha=ema_alpha[h*EMA_M+w],beta=ema_beta[h],gn=ema_gain[h];
        for(int idx=tx;idx<nt*DH32;idx+=256) {
            int dt=idx>>5,cc=idx&31,t=t_start+dt,off=t*D+h*DH32+cc;
            if(write_out){sh.e.sqr[dt][cc]=qnr[off];sh.e.sqi[dt][cc]=qni[off];}
            sh.e.svr[dt][cc]=vnr[off];sh.e.svi[dt][cc]=vni[off];
        }
        const float *src_er=(restore_slot>=0)?(ckpt_ema_rr+(size_t)restore_slot*estride):ema_rr;
        const float *src_ei=(restore_slot>=0)?(ckpt_ema_ri+(size_t)restore_slot*estride):ema_ri;
        float rr=src_er[zoff],ri=src_ei[zoff];
        __syncthreads();
        for(int dt=0;dt<nt;dt++) {
            int t=t_start+dt,buf=dt&1;
            if(save_ckpt && (t&3)==0) {
                size_t co=(size_t)(t>>2)*estride+(size_t)zoff;
                ckpt_ema_rr[co]=rr;ckpt_ema_ri[co]=ri;
            }
            rr=(1.0f-alpha)*rr+alpha*sh.e.svr[dt][c];ri=(1.0f-alpha)*ri+alpha*sh.e.svi[dt][c];
            if(write_out) {
                sh.e.s_rr[buf][w][c]=rr;sh.e.s_ri[buf][w][c]=ri;
                float dr=warp_sum32(zh_r*sh.e.sqr[dt][c]+zh_i*sh.e.sqi[dt][c]);
                float di=warp_sum32(zh_r*sh.e.sqi[dt][c]-zh_i*sh.e.sqr[dt][c]);
                if(c==0)sh.e.s_sc[buf][w]=beta*(dr*dr+di*di);
                __syncthreads();
                if(w==0) {
                    float sc[EMA_M];
                    #pragma unroll
                    for(int k=0;k<EMA_M;k++)sc[k]=sh.e.s_sc[buf][k];
                    float mx=sc[0];
                    #pragma unroll
                    for(int k=1;k<EMA_M;k++)if(sc[k]>mx)mx=sc[k];
                    float ew[EMA_M],sm=0.0f;
                    #pragma unroll
                    for(int k=0;k<EMA_M;k++){ew[k]=expf(sc[k]-mx);sm+=ew[k];}
                    float invs=1.0f/sm,yr_v=0.0f,yi_v=0.0f;
                    #pragma unroll
                    for(int k=0;k<EMA_M;k++){float wt=ew[k]*invs;yr_v+=wt*sh.e.s_rr[buf][k][c];yi_v+=wt*sh.e.s_ri[buf][k][c];}
                    int yoff=t*D+h*DH32+c;yc1_r[yoff]=gn*yr_v;yc1_i[yoff]=gn*yi_v;
                }
            }
        }
        ema_rr[zoff]=rr;ema_ri[zoff]=ri;
    }
}

// Tensor core QK and PV over a fixed partition of the ring. Always cover
// 66 tiles including two slack tiles. The age mask excludes expired, absent
// and future positions even when a speculative transaction wraps the ring.
// Fixed physical tiles make reductions invariant to where each draft starts.
VDI float vmax4(float x){
    x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,1));
    return fmaxf(x,__shfl_xor_sync(0xffffffff,x,2));
}
VDI float vsum4(float x) {
    x+=__shfl_xor_sync(0xffffffff,x,1);return x+__shfl_xor_sync(0xffffffff,x,2);
}
VDI float logit6(float q,float k,int j,int pos,int slot,float beta,float now) {
    int a=slot-j;
    if(a<0)a+=VR;if(a>=VR)a-=VR;
    return a<VW && a<=pos?beta*q-(now-k):-1e30f;
}
template<int Q> VDI void vtiled6(const VWeights* w,const VState *s,VBuf *b,int l,int T) {
    constexpr int R=VR/16/VS;
    int p=blockIdx.x,h=blockIdx.y,lane=threadIdx.x&31,r=threadIdx.x>>5;
    int rb=lane>>2,sub=lane&3;
    const VLayerState& st=s->layer[l];
    int chunk=R*p+r;
    const VTile& tile=st.tile[h][chunk];
    float4 z[2]={make_float4(0,0,0,0),make_float4(0,0,0,0)};
    int row0=min(rb,T-1),row1=min(rb+8,T-1);
    #pragma unroll
    for(int i=0;i<4;i++){
        const VP *a=b->rotq[row0]+h*32+8*i+sub;
        const VP *bq=b->rotq[row1]+h*32+8*i+sub;
        uint4 u=make_uint4(a[0],Q>8?bq[0]:0u,a[4],Q>8?bq[4]:0u);
        #pragma unroll
        for(int j=0;j<2;j++) {
            const unsigned *ptr=tile.k[i][j][lane];
            v6_mma(u,ptr[0],ptr[1],z[j]);
        }
    }
    int j=chunk*16+2*sub,base=s->pos,at=base%VR;
    float beta=w->layer[l].beta[h],sink=w->layer[l].sink[h];
    __shared__ float m[R][Q],d[R][Q];
    __shared__ VC accum[R][Q][32];
    uint4 scores=make_uint4(0,0,0,0);
    #pragma unroll
    for(int f=0;f<Q/8;f++) {
        int t=rb+8*f;
        int curr=at+t;
        float now=st.G[h][curr>=VR?curr-VR:curr];
        float a=logit6(f?z[0].z:z[0].x,st.G[h][j],j,base+t,curr,beta,now);
        float u=logit6(f?z[0].w:z[0].y,st.G[h][j+1],j+1,base+t,curr,beta,now);
        float v=logit6(f?z[1].z:z[1].x,st.G[h][j+8],j+8,base+t,curr,beta,now);
        float q=logit6(f?z[1].w:z[1].y,st.G[h][j+9],j+9,base+t,curr,beta,now);
        float peak=vmax4(fmaxf(fmaxf(a,u),fmaxf(v,q)));
        if(!chunk)peak=fmaxf(sink,peak);
        float scale=peak>-1e29f?1:0;
        a=__expf(a-peak)*scale;u=__expf(u-peak)*scale;v=__expf(v-peak)*scale;q=__expf(q-peak)*scale;
        float sum=vsum4(a+u+v+q);
        if(!sub){m[r][t]=peak;d[r][t]=sum+(chunk?0:__expf(sink-peak));}
        if(f==0){scores.x=pack_u32_f16(a,u);scores.z=pack_u32_f16(v,q);}
        else{scores.y=pack_u32_f16(a,u);scores.w=pack_u32_f16(v,q);}
    }
    #pragma unroll
    for(int i=0;i<8;i++){
        uint2 vals=((const uint2*)tile.v[i])[lane];
        float4 c=make_float4(0,0,0,0);
        v6_mma(scores,vals.x,vals.y,c);
        accum[r][rb][i*4+sub]=make_float2(c.x,c.y);
        if(Q>8)accum[r][rb+8][i*4+sub]=make_float2(c.z,c.w);
    }
    __syncthreads();
    for(int t=r;t<T;t+=R) {
        float peak=m[0][t],den=0;
        #pragma unroll
        for(int a=1;a<R;a++)peak=fmaxf(peak,m[a][t]);
        VC y=zero6();
        #pragma unroll
        for(int a=0;a<R;a++){
            float c=__expf(m[a][t]-peak);
            y=mplus(y,mscale(accum[a][t][lane],c));
            den=fmaf(c,d[a][t],den);
        }
        if(!lane){b->maxs[t][h][p]=peak;b->den[t][h][p]=den;}
        b->agg[t][h][p][lane]=y;
#ifndef V8_TMU_MIPMAP
        if(p==0 && s->far_dev && ((const VFarState*)s->far_dev)->slot_of[l][h]<0) {
            if(!lane){b->maxs[t][h][VS]=-1e30f;b->den[t][h][VS]=0.0f;}
            b->agg[t][h][VS][lane]=zero6();
        }
#endif
    }
}
VG v6_local_t1(const VWeights* w,const VState *s,VBuf *b,int l,int T) {
    constexpr int R=VR/16/VS;
    int p=blockIdx.x,h=blockIdx.y,lane=threadIdx.x&31,r=threadIdx.x>>5;
    int rb=lane>>2,sub=lane&3;
    const VLayerState& st=s->layer[l];
    int chunk=R*p+r;
    __shared__ float m[R],d[R];
    __shared__ VC accum[R][32];
    int base=s->pos,at=base%VR;
    if(base<VR && chunk*16>base) {
        if(!lane){m[r]=-1e30f;d[r]=0.0f;}
        accum[r][lane]=zero6();
    } else {
        const VTile& tile=st.tile[h][chunk];
        float4 z[2]={make_float4(0,0,0,0),make_float4(0,0,0,0)};
        #pragma unroll
        for(int i=0;i<4;i++){
            const VP *a=b->rotq[0]+h*32+8*i+sub;
            uint4 u=make_uint4(a[0],0u,a[4],0u);
            #pragma unroll
            for(int j=0;j<2;j++) {
                const unsigned *ptr=tile.k[i][j][lane];
                v6_mma(u,ptr[0],ptr[1],z[j]);
            }
        }
        int j=chunk*16+2*sub;
        float beta=w->layer[l].beta[h],sink=w->layer[l].sink[h];
        float now=st.G[h][at];
        float a=logit6(z[0].x,st.G[h][j],j,base,at,beta,now);
        float u=logit6(z[0].y,st.G[h][j+1],j+1,base,at,beta,now);
        float v=logit6(z[1].x,st.G[h][j+8],j+8,base,at,beta,now);
        float q=logit6(z[1].y,st.G[h][j+9],j+9,base,at,beta,now);
        float peak=vmax4(fmaxf(fmaxf(a,u),fmaxf(v,q)));
        if(!chunk)peak=fmaxf(sink,peak);
        float scale=peak>-1e29f?1:0;
        a=__expf(a-peak)*scale;u=__expf(u-peak)*scale;v=__expf(v-peak)*scale;q=__expf(q-peak)*scale;
        float sum=vsum4(a+u+v+q);
        if(!lane){m[r]=peak;d[r]=sum+(chunk?0:__expf(sink-peak));}
        uint4 scores=make_uint4(pack_u32_f16(a,u),0u,pack_u32_f16(v,q),0u);
        #pragma unroll
        for(int i=0;i<8;i++){
            uint2 vals=((const uint2*)tile.v[i])[lane];
            float4 c=make_float4(0,0,0,0);
            v6_mma(scores,vals.x,vals.y,c);
            if(!rb)accum[r][i*4+sub]=make_float2(c.x,c.y);
        }
    }
    __syncthreads();
    if(!r) {
        float pk=m[0],den=0;
        #pragma unroll
        for(int x=1;x<R;x++)pk=fmaxf(pk,m[x]);
        VC y=zero6();
        #pragma unroll
        for(int x=0;x<R;x++){
            float c=__expf(m[x]-pk);
            y=mplus(y,mscale(accum[x][lane],c));
            den=fmaf(c,d[x],den);
        }
        if(!lane){b->maxs[0][h][p]=pk;b->den[0][h][p]=den;}
        b->agg[0][h][p][lane]=y;
#ifndef V8_TMU_MIPMAP
        if(p==0 && s->far_dev && ((const VFarState*)s->far_dev)->slot_of[l][h]<0) {
            if(!lane){b->maxs[0][h][VS]=-1e30f;b->den[0][h][VS]=0.0f;}
            b->agg[0][h][VS][lane]=zero6();
        }
#endif
    }
}
VG v6_local(const VWeights* w,const VState *s,VBuf *b,int l,int T) {vtiled6<8>(w,s,b,l,T);}
VG v6_local_batch(const VWeights* w,const VState *s,VBuf *b,int l,int T) {vtiled6<16>(w,s,b,l,T);}

// Clue Sheet 2 streaming far-history attention on active heads of layer l.
// Launched on e->loc with grid=(lay_heads[l], 1), block=256 (8 warps).
// Summarizes any newly-safe committed 64B blocks lazily (all >= 1008 B behind
// s->pos, hence immune to speculative rejection!), evaluates top-K exact far
// blocks + optional binary-merge tail + any 0..63B partial remainder between
// b_end*64 and pos-VW, and writes online-softmax stats into slot VS (index 11).
VG v6_far_clue2(const VWeights *w,const VState *s,VBuf *b,VFarState *far,int l,int T) {
    int hi=blockIdx.x,tid=threadIdx.x,warp=tid>>5,c=tid&31;
    int h=far->lay_hlist[l][hi];
    int sl=far->slot_of[l][h];
    const VLayer& f=w->layer[l];
    const VLayerState& st=s->layer[l];
    float beta=f.beta[h];
    int pos0=s->pos;

    // 1. Lazily build 4x16 sub-block & 64B block summaries for newly-ready blocks
    int max_ready=(pos0+T>VW)?((pos0+T-VW)/64):0;
    int cur_built=far->built_blk[sl];
    __shared__ VC s_subk[4][32],s_subv[4][32];
    __shared__ float s_subg[4];
    for(int blk=cur_built;blk<max_ready;blk++) {
        int bslot=blk%VFAR_BLK;
        if(warp<4) {
            int j0=(blk*64+warp*16)%VFAR_TOK;
            VC sk=zero6(),sv=zero6(); float sg=0.0f;
            #pragma unroll
            for(int k=0;k<16;k++) {
                int idx=(j0+k)%VFAR_TOK;
                sk=mplus(sk,mload(far->raw_k[sl][idx][c]));
                sv=mplus(sv,mload(far->raw_v[sl][idx][c]));
                if(c==0) sg+=far->raw_G[sl][idx];
            }
            s_subk[warp][c]=sk; s_subv[warp][c]=sv;
            if(c==0) s_subg[warp]=sg;
            far->sub_k[sl][bslot][warp][c]=mstore(mscale(sk,1.0f/16.0f));
            if(c==0) far->sub_G[sl][bslot][warp]=sg*(1.0f/16.0f);
        }
        __syncthreads();
        if(warp==0) {
            VC bk=mscale(mplus(mplus(s_subk[0][c],s_subk[1][c]),mplus(s_subk[2][c],s_subk[3][c])),1.0f/64.0f);
            VC bv=mscale(mplus(mplus(s_subv[0][c],s_subv[1][c]),mplus(s_subv[2][c],s_subv[3][c])),1.0f/64.0f);
            far->blk_k[sl][bslot][c]=mstore(bk);
            far->blk_v[sl][bslot][c]=mstore(bv);
            if(c==0) far->blk_G[sl][bslot]=(s_subg[0]+s_subg[1]+s_subg[2]+s_subg[3])*(1.0f/64.0f);
        }
        __syncthreads();
    }
    if(tid==0 && max_ready>cur_built) far->built_blk[sl]=max_ready;
    __syncthreads();

    // 2. Per-query Clue Sheet 2 routing & online softmax into slot VS (index 11)
    __shared__ float blk_sc[VFAR_BLK];
    __shared__ int sel[16];
    __shared__ unsigned long long mlo,mhi,mtop;
    __shared__ float w_pk[8],w_dn[8];
    __shared__ VC w_ag[8][32];
    int k_top=far->k_top,h_far=far->h_far,use_tail=(far->mode==2);

    for(int t=0;t<T;t++) {
        int pos_t=pos0+t;
        int far_hi=pos_t-VW;
        if(far_hi<0) {
            if(warp==0) {
                if(c==0){b->maxs[t][h][VS]=-1e30f;b->den[t][h][VS]=0.0f;}
                b->agg[t][h][VS][c]=zero6();
            }
            continue;
        }
        VC q=mload(b->rotq[t][h*32+c]);
        float g_now=st.G[h][pos_t%VR];
        int far_lo=(pos_t-h_far+1>0)?(pos_t-h_far+1):0;
        int b_start=(far_lo+63)/64;
        int b_end=(far_hi+1)/64;
        int M=(b_end>b_start)?(b_end-b_start):0;
        if(M>VFAR_BLK-16) { b_start=b_end-(VFAR_BLK-16); M=VFAR_BLK-16; }

        // Score all M complete far blocks in parallel across 8 warps
        for(int bi=warp;bi<M;bi+=8) {
            int bslot=(b_start+bi)%VFAR_BLK;
            float best=-1e30f;
            #pragma unroll
            for(int sb=0;sb<4;sb++) {
                VC sk=mload(far->sub_k[sl][bslot][sb][c]);
                float dot=warp_sum32(dot6(q,sk));
                float sc=beta*dot-(g_now-far->sub_G[sl][bslot][sb]);
                best=fmaxf(best,sc);
            }
            if(c==0) blk_sc[bi]=best;
        }
        __syncthreads();

        // Thread 0 picks top-K block indices (K <= 16, M <= 128)
        int K=(k_top<M)?k_top:M;
        if(tid==0) {
            unsigned long long lo=0ULL,hi_m=0ULL,tp=0ULL;
            for(int k=0;k<K;k++) {
                int best_bi=-1; float best_v=-1e30f;
                for(int bi=0;bi<M;bi++) {
                    int used=(bi<64)?(int)((lo>>bi)&1ULL):((bi<128)?(int)((hi_m>>(bi-64))&1ULL):(int)((tp>>(bi-128))&1ULL));
                    if(!used && blk_sc[bi]>best_v){best_v=blk_sc[bi];best_bi=bi;}
                }
                sel[k]=best_bi;
                if(best_bi>=0) {
                    if(best_bi<64) lo|=(1ULL<<best_bi);
                    else if(best_bi<128) hi_m|=(1ULL<<(best_bi-64));
                    else tp|=(1ULL<<(best_bi-128));
                }
            }
            mlo=lo; mhi=hi_m; mtop=tp;
        }
        __syncthreads();

        float pk=-1e30f,dn=0.0f;
        VC acc=zero6();

        // 2a. Exact evaluation of top-K far blocks split across 8 warps
        for(int k=warp;k<K;k+=8) {
            int bi=sel[k];
            if(bi<0) continue;
            int j_base=((b_start+bi)*64)%VFAR_TOK;
            for(int j=0;j<64;j++) {
                int idx=(j_base+j)%VFAR_TOK;
                VC kv=mload(far->raw_k[sl][idx][c]);
                float dot=warp_sum32(dot6(q,kv));
                float sc=beta*dot-(g_now-far->raw_G[sl][idx]);
                float mn=fmaxf(pk,sc);
                float eo=__expf(pk-mn),ec=__expf(sc-mn);
                dn=dn*eo+ec;
                acc=mplus(mscale(acc,eo),mscale(mload(far->raw_v[sl][idx][c]),ec));
                pk=mn;
            }
        }
        // 2b. Exact evaluation of 0..63B partial remainder [b_end*64 .. far_hi] on warp 0
        if(warp==0) {
            int rem_lo=b_end*64;
            if(rem_lo<far_lo) rem_lo=far_lo;
            for(int j=rem_lo;j<=far_hi;j++) {
                int idx=j%VFAR_TOK;
                VC kv=mload(far->raw_k[sl][idx][c]);
                float dot=warp_sum32(dot6(q,kv));
                float sc=beta*dot-(g_now-far->raw_G[sl][idx]);
                float mn=fmaxf(pk,sc);
                float eo=__expf(pk-mn),ec=__expf(sc-mn);
                dn=dn*eo+ec;
                acc=mplus(mscale(acc,eo),mscale(mload(far->raw_v[sl][idx][c]),ec));
                pk=mn;
            }
            // 2c. Optional Clue Sheet 2 binary-merge tail (`merge_then_subtract`)
            if(use_tail && M>K) {
                unsigned long long lo=mlo,hi_m=mhi,tp=mtop;
                int cur=0,rem=M;
                for(int bit=7;bit>=0;bit--) {
                    int sz=1<<bit;
                    if(rem>=sz) {
                        VC gk=zero6(),gv=zero6(); float gG=0.0f; int nblk=0;
                        for(int bi=cur;bi<cur+sz;bi++) {
                            int used=(bi<64)?(int)((lo>>bi)&1ULL):((bi<128)?(int)((hi_m>>(bi-64))&1ULL):(int)((tp>>(bi-128))&1ULL));
                            if(!used) {
                                int bslot=(b_start+bi)%VFAR_BLK;
                                gk=mplus(gk,mload(far->blk_k[sl][bslot][c]));
                                gv=mplus(gv,mload(far->blk_v[sl][bslot][c]));
                                gG+=far->blk_G[sl][bslot];
                                nblk++;
                            }
                        }
                        if(nblk>0) {
                            float invb=1.0f/(float)nblk;
                            VC mk=mscale(gk,invb),mv=mscale(gv,invb);
                            float dot=warp_sum32(dot6(q,mk));
                            float sc=beta*dot-(g_now-gG*invb);
                            float cnt=(float)(nblk*64);
                            float mn=fmaxf(pk,sc);
                            float eo=__expf(pk-mn),ec=cnt*__expf(sc-mn);
                            dn=dn*eo+ec;
                            acc=mplus(mscale(acc,eo),mscale(mv,ec));
                            pk=mn;
                        }
                        cur+=sz; rem-=sz;
                    }
                }
            }
        }
        if(c==0){w_pk[warp]=pk;w_dn[warp]=dn;}
        w_ag[warp][c]=acc;
        __syncthreads();
        if(warp==0) {
            float fp=w_pk[0],fd=0.0f;
            #pragma unroll
            for(int w2=1;w2<8;w2++) fp=fmaxf(fp,w_pk[w2]);
            VC fy=zero6();
            #pragma unroll
            for(int w2=0;w2<8;w2++) {
                float e=__expf(w_pk[w2]-fp);
                fy=mplus(fy,mscale(w_ag[w2][c],e));
                fd=fmaf(e,w_dn[w2],fd);
            }
            if(c==0){b->maxs[t][h][VS]=fp;b->den[t][h][VS]=fd;}
            b->agg[t][h][VS][c]=fy;
        }
        __syncthreads();
    }
}

VG v6_reduce(const VWeights *w,VBuf *b,int l) {
    int t=blockIdx.x,h=blockIdx.y,c=threadIdx.x,d=h*32+c,j=t*VD+d;
    float peak=-1e30f,den=0;
    VC y=zero6();
    #pragma unroll
    for(int i=0;i<VS_TOT;i++)peak=fmaxf(peak,b->maxs[t][h][i]);
    #pragma unroll
    for(int i=0;i<VS_TOT;i++){
        float v=__expf(b->maxs[t][h][i]-peak);
        y=mplus(y,mscale(b->agg[t][h][i][c],v));
        den=fmaf(v,b->den[t][h][i],den);
    }
    y=mplus(mscale(y,w->layer[l].gain[h]/den),make_float2(b->oR[j]+b->eR[j],b->oI[j]+b->eI[j]));
    b->x[t][d]=mstore(mscale(y,w->layer[l].hn[d]*rsqrtf(warp_sum32(norm6(y))*(1.0f/32)+EPS)));
}

// Main memory, including staging for a draft that crosses a write boundary.
// policy 1 is live. policy 2 freezes a loaded map. policy 0 mutes the path.
VG v6_init_mem(const VWeights *w,VState *s,VBuf *b,int policy,int horizon,unsigned long long far_dev){
    int h=blockIdx.x,i=threadIdx.x;
    VMemory& m=s->memory[0];
    if(!h && !i){s->pos=0;s->bank=0;s->policy=policy;s->count=0;s->horizon=horizon;s->far_dev=far_dev;}
    float inv=__fdiv_rn(1.0f,lambda_h(w->rl[h]));
    m.P[h][i]=pack_u32_f16(policy<10 && i%33==0?inv:0,0);
    m.A[h][i]=(policy<10)?w->A0[h][i]:0;
    // Permanently zero-initialize all far/TMU slots VS..VS_TOT-1 so off-mode is bit-exact!
    if(i<VT*32) {
        int t=i>>5,c=i&31;
        for(int s2=VS;s2<VS_TOT;s2++){
            if(c==0){b->maxs[t][h][s2]=-1e30f;b->den[t][h][s2]=0.0f;}
            b->agg[t][h][s2][c]=zero6();
        }
    }
}
VG v6_memory(const VWeights *w,VState *s,VBuf *b,int T) {
    if(!s->policy)return;
    int h=blockIdx.x,tid=threadIdx.x,r=tid/8,k=(tid&7)*4,lane=tid&31;
    int boundary=s->policy==1?first_boundary(s->pos):16;
    int bank=s->bank;
    float2 P[4],A[4];
    uint4 av=((const uint4*)s->memory[bank].A[h])[tid];
    A[0]=mload(av.x);A[1]=mload(av.y);A[2]=mload(av.z);A[3]=mload(av.w);
    __shared__ VC qp[VT][32];
    __shared__ union {
        struct { VC bp[16][32],bv[16][32],su[2][32],sv[2][32]; } u;
        struct { float Pr[32][33],Pi[32][33],Lr[32][33],Li[32][33]; int ok; } f;
    } sh;
    for(int idx=tid;idx<T*32;idx+=256) {
        int qt=idx>>5,qc=idx&31;
        qp[qt][qc]=s->key[(s->pos+qt)&63][h*32+qc];
    }
    __syncthreads();
    int split=boundary<T?boundary:T;
    float alpha=w->alpha[h];
    for(int t=0;t<split;t++) {
        VC y=mdot4(A,qp[t]);
        if(!k)b->x[t][h*32+r]=mstore(mplus(b->psi[t][h*32+r],mscale(y,alpha)));
    }
    if(boundary<T) {
        uint4 pv=((const uint4*)s->memory[bank].P[h])[tid];
        P[0]=mload(pv.x);P[1]=mload(pv.y);P[2]=mload(pv.z);P[3]=mload(pv.w);
        int p0=s->pos+boundary-16;
        #pragma unroll
        for(int pass=0;pass<2;pass++) {
            int idx=pass*256+tid;
            int m=idx>>5,c=idx&31;
            int j=p0+m;
            sh.u.bp[m][c]=s->key[j&63][h*32+c];
            int tok=s->history[(j+1)&63];
            sh.u.bv[m][c]=mload(w->emb[tok][h*32+c]);
        }
        __syncthreads();
        for(int m=0;m<16;m++) {
            int buf=m&1;
            float2 u=mdot4(P,sh.u.bp[m]),v=mdot4(A,sh.u.bp[m]);
            if(!k){sh.u.su[buf][r]=u;sh.u.sv[buf][r]=v;}
            __syncthreads();
            float2 pz=sh.u.bp[m][lane],uz=sh.u.su[buf][lane];
            float d=warp_sum32(pz.x*uz.x+pz.y*uz.y);
            float inv=__fdiv_rn(1.0f,1.0f+d);
            float2 a=mscale(sh.u.su[buf][r],-inv);
            float2 dv=mscale(make_float2(sh.u.bv[m][r].x-sh.u.sv[buf][r].x,sh.u.bv[m][r].y-sh.u.sv[buf][r].y),inv);
            #pragma unroll
            for(int i=0;i<4;i++) {
                float2 f=sh.u.su[buf][k+i];
                P[i]=mouter(a,f,P[i]);
                A[i]=mouter(dv,f,A[i]);
            }
        }
        // Optional SPD-guarded Prior-Anchored Forgetting every 256 tokens (L*=2048 B):
        // Q_w = w*I + (1-w)*lam*P, P' = Q_w^{-1} P, A' = A0 + w*(A - A0)*Q_w^{-1}.
        if(s->horizon>0 && ((p0+16)&255)==0) {
            float wf=expf(-256.0f/(float)s->horizon);
            float lam=lambda_h(w->rl[h]);
            float coef=(1.0f-wf)*lam;
            #pragma unroll
            for(int i=0;i<4;i++){sh.f.Pr[r][k+i]=P[i].x;sh.f.Pi[r][k+i]=P[i].y;}
            __syncthreads();
            // Build Hermitian Q_w = w*I + coef * 0.5*(P + P^H) in Lr/Li
            for(int attempt=0;attempt<2;attempt++) {
                float floor_diag=(attempt==0)?0.0f:1e-3f;
                #pragma unroll
                for(int i=0;i<4;i++) {
                    int c2=k+i;
                    float pr=0.5f*(sh.f.Pr[r][c2]+sh.f.Pr[c2][r]);
                    float pi=0.5f*(sh.f.Pi[r][c2]-sh.f.Pi[c2][r]);
                    if(r==c2) { pr=fmaxf(pr,floor_diag); pi=0.0f; }
                    sh.f.Lr[r][c2]=(r==c2?wf:0.0f)+coef*pr;
                    sh.f.Li[r][c2]=coef*pi;
                }
                if(tid==0) sh.f.ok=1;
                __syncthreads();
                // Warp-0 exact 32x32 Hermitian Cholesky of Q_w in-place in Lr/Li
                if(tid<32) {
                    int row=tid;
                    for(int j=0;j<32;j++) {
                        float sr=sh.f.Lr[row][j],si=sh.f.Li[row][j];
                        for(int p2=0;p2<j;p2++) {
                            float ar=sh.f.Lr[row][p2],ai=sh.f.Li[row][p2];
                            float br=sh.f.Lr[j][p2],  bi=sh.f.Li[j][p2];
                            sr-=ar*br+ai*bi;
                            si-=ai*br-ar*bi;
                        }
                        float diag=sh.f.Lr[j][j];
                        if(row==j) {
                            if(sr<=1e-6f) { sh.f.ok=0; diag=1e-3f; }
                            else diag=sqrtf(sr);
                            sh.f.Lr[j][j]=diag; sh.f.Li[j][j]=0.0f;
                        }
                        diag=__shfl_sync(0xffffffff,diag,j);
                        if(row>j) {
                            float invd=1.0f/diag;
                            sh.f.Lr[row][j]=sr*invd; sh.f.Li[row][j]=si*invd;
                        }
                        __syncwarp();
                    }
                }
                __syncthreads();
                if(sh.f.ok) break;
                // SPD guard triggered: lift P diagonal cleanly & re-try
                if(tid<32) { sh.f.Pr[tid][tid]=fmaxf(sh.f.Pr[tid][tid],1e-3f); sh.f.Pi[tid][tid]=0.0f; }
                __syncthreads();
            }
            // Solve Q_w * X = P for all 32 columns (4 cols per warp, 8 warps parallel!)
            int warp=tid>>5;
            for(int col=warp;col<32;col+=8) {
                float xr=sh.f.Pr[lane][col],xi=sh.f.Pi[lane][col];
                // Forward L y = b
                for(int j=0;j<32;j++) {
                    float yjr=__shfl_sync(0xffffffff,xr,j);
                    float yji=__shfl_sync(0xffffffff,xi,j);
                    float invd=1.0f/sh.f.Lr[j][j];
                    if(lane==j){xr=yjr*invd;xi=yji*invd;}
                    yjr*=invd; yji*=invd;
                    if(lane>j) {
                        float lr=sh.f.Lr[lane][j],li=sh.f.Li[lane][j];
                        xr-=lr*yjr-li*yji; xi-=lr*yji+li*yjr;
                    }
                }
                // Backward L^H x = y
                for(int j=31;j>=0;j--) {
                    float xjr=__shfl_sync(0xffffffff,xr,j);
                    float xji=__shfl_sync(0xffffffff,xi,j);
                    float invd=1.0f/sh.f.Lr[j][j];
                    if(lane==j){xr=xjr*invd;xi=xji*invd;}
                    xjr*=invd; xji*=invd;
                    if(lane<j) {
                        float lr=sh.f.Lr[j][lane],li=-sh.f.Li[j][lane];
                        xr-=lr*xjr-li*xji; xi-=lr*xji+li*xjr;
                    }
                }
                sh.f.Pr[lane][col]=xr; sh.f.Pi[lane][col]=xi;
            }
            __syncthreads();
            // Symmetrize P_new into registers P[0..3]
            #pragma unroll
            for(int i=0;i<4;i++) {
                int c2=k+i;
                P[i].x=0.5f*(sh.f.Pr[r][c2]+sh.f.Pr[c2][r]);
                P[i].y=(r==c2)?0.0f:0.5f*(sh.f.Pi[r][c2]-sh.f.Pi[c2][r]);
            }
            __syncthreads();
            // Put w*(A - A0)^H into Pr/Pi, solve Q_w * V = w*(A - A0)^H, set A' = A0 + V^H
            uint4 a0v=((const uint4*)w->A0[h])[tid];
            float2 A0[4]={mload(a0v.x),mload(a0v.y),mload(a0v.z),mload(a0v.w)};
            #pragma unroll
            for(int i=0;i<4;i++) {
                int c2=k+i;
                sh.f.Pr[c2][r]=wf*(A[i].x-A0[i].x);
                sh.f.Pi[c2][r]=-wf*(A[i].y-A0[i].y);
            }
            __syncthreads();
            for(int col=warp;col<32;col+=8) {
                float xr=sh.f.Pr[lane][col],xi=sh.f.Pi[lane][col];
                for(int j=0;j<32;j++) {
                    float yjr=__shfl_sync(0xffffffff,xr,j);
                    float yji=__shfl_sync(0xffffffff,xi,j);
                    float invd=1.0f/sh.f.Lr[j][j];
                    if(lane==j){xr=yjr*invd;xi=yji*invd;}
                    yjr*=invd; yji*=invd;
                    if(lane>j) {
                        float lr=sh.f.Lr[lane][j],li=sh.f.Li[lane][j];
                        xr-=lr*yjr-li*yji; xi-=lr*yji+li*yjr;
                    }
                }
                for(int j=31;j>=0;j--) {
                    float xjr=__shfl_sync(0xffffffff,xr,j);
                    float xji=__shfl_sync(0xffffffff,xi,j);
                    float invd=1.0f/sh.f.Lr[j][j];
                    if(lane==j){xr=xjr*invd;xi=xji*invd;}
                    xjr*=invd; xji*=invd;
                    if(lane<j) {
                        float lr=sh.f.Lr[j][lane],li=-sh.f.Li[j][lane];
                        xr-=lr*xjr-li*xji; xi-=lr*xji+li*xjr;
                    }
                }
                sh.f.Pr[lane][col]=xr; sh.f.Pi[lane][col]=xi;
            }
            __syncthreads();
            #pragma unroll
            for(int i=0;i<4;i++) {
                int c2=k+i;
                A[i].x=A0[i].x+sh.f.Pr[c2][r];
                A[i].y=A0[i].y-sh.f.Pi[c2][r];
            }
        }
        uint4 ao=make_uint4(mstore(A[0]),mstore(A[1]),mstore(A[2]),mstore(A[3]));
        uint4 po=make_uint4(mstore(P[0]),mstore(P[1]),mstore(P[2]),mstore(P[3]));
        ((uint4*)s->memory[1-bank].A[h])[tid]=ao;
        ((uint4*)s->memory[1-bank].P[h])[tid]=po;
        A[0]=mload(ao.x);A[1]=mload(ao.y);A[2]=mload(ao.z);A[3]=mload(ao.w);
        for(int t=boundary;t<T;t++) {
            VC y=mdot4(A,qp[t]);
            if(!k)b->x[t][h*32+r]=mstore(mplus(b->psi[t][h*32+r],mscale(y,alpha)));
        }
    }
}

// Control solver. For 10+K the two arrays instead store additive G and B.
// Each correction sees the same strictly causal block and the same learned
// gain as RLS. Finish the next bank before any thread enters the read graph.
VG v6_stage_gb(const VWeights *w,VState *s,VBuf *b,int T) {
    int n=first_boundary(s->pos);
    if(n>=T)return;
    int h=blockIdx.x,tid=threadIdx.x,k=(tid&7)*4,r=tid/8;
    const VMemory& src=s->memory[s->bank];VMemory& dst=s->memory[1-s->bank];
    VC G[4],B[4];
    #pragma unroll
    for(int i=0;i<4;i++){G[i]=mload(src.P[h][4*tid+i]);B[i]=mload(src.A[h][4*tid+i]);}
    for(int j=s->pos+n-16;j<s->pos+n;j++){
        int v=s->history[(j+1)&63];
        VC a=s->key[j&63][h*32+r],u=mload(w->emb[v][h*32+r]);
        #pragma unroll
        for(int i=0;i<4;i++){
            VC f=s->key[j&63][h*32+k+i];
            G[i]=mouter(a,f,G[i]);B[i]=mouter(u,f,B[i]);
        }
    }
    #pragma unroll
    for(int i=0;i<4;i++){dst.P[h][4*tid+i]=mstore(G[i]);dst.A[h][4*tid+i]=mstore(B[i]);}
}
VG v6_pcg(const VWeights *w,VState *s,VBuf *b,int T){
    int h=blockIdx.x,t=blockIdx.y,i=threadIdx.x,d=h*32+i;
    const VMemory& m=s->memory[t>=first_boundary(s->pos)?1-s->bank:s->bank];
    __shared__ float sr[32],si[32],xr[32],xi[32];
    if(i<32){VC p=s->key[(s->pos+t)&63][d];sr[i]=p.x;si[i]=p.y;}
    __syncthreads();
    float err;
    ridge_pcg_head_256(&m.P[0][0],&m.A[0][0],h,lambda_h(w->rl[h]),s->policy-10,0,sr,si,xr,xi,&err);
    if(i<32)b->x[t][d]=mstore(mplus(b->psi[t][d],mscale(make_float2(xr[i],xi[i]),w->alpha[h])));
}

VG v6_argmax(VBuf *b) {
    int t=blockIdx.x,i=threadIdx.x,lane=i&31,r=i>>5,idx=i;
    float v=b->logits[t][i];
    __shared__ int ids[8];__shared__ float sc[8];
    #pragma unroll
    for(int d=16;d;d>>=1) {
        float x=__shfl_xor_sync(0xffffffff,v,d);
        int j=__shfl_xor_sync(0xffffffff,idx,d);
        if(x>v || (x==v && j<idx)){idx=j;v=x;}
    }
    if(!lane){sc[r]=v;ids[r]=idx;}
    __syncthreads();
    if(!i) {
        #pragma unroll
        for(int j=1;j<8;j++)if(sc[j]>v || (sc[j]==v && ids[j]<idx)){idx=ids[j];v=sc[j];}
        b->answers[t]=idx;
    }
}
VG v6_advance(VState *s,VBuf *b,int T,int spec){advance6(s,b,T,spec);}

// Optional diagnostic. No nodes or storage in production graphs.
VG v6_stamp(unsigned long long *arr,int rep,int idx){
    unsigned long long clk;
    asm volatile("mov.u64 %0, %%globaltimer;": "=l"(clk));
    arr[(arr[0]%rep)*32+32+idx]=clk;
    if(idx==31)arr[0]++;
}

VG review_batch(const VWeights *w,const VState *s,VBuf *b,const VTMUDev *tmu,int l,int T) {
    int bid=blockIdx.x, h=bid/VTMU_SPLITS, sp=bid%VTMU_SPLITS;
    int tid=threadIdx.x, warp=tid>>5, c=tid&31;
    int u=blockIdx.y; int pos_t=s->pos+u;
    int j_hi=pos_t-VW;
    int hor=tmu->horizon;
    int j_lo=(pos_t-hor+1>0)?(pos_t-hor+1):0;
    if(j_hi<j_lo) {
        if(warp==0){
            if(c==0){b->maxs[u][h][VS+sp]=-1e30f;b->den[u][h][VS+sp]=0.0f;}
            b->agg[u][h][VS+sp][c]=zero6();
        }
        return;
    }
    cudaTextureObject_t texK=(cudaTextureObject_t)tmu->texK[l];
    cudaTextureObject_t texV=(cudaTextureObject_t)tmu->texV[l];
    int max_tok=tmu->max_tok, mask=max_tok-1;
    const float *G_lh=(const float *)tmu->G_dev+((size_t)l*VH+(size_t)h)*(size_t)max_tok;
    VC q=mload(b->rotq[u][h*32+c]);
    float beta=w->layer[l].beta[h];
    float max_dot_sc=1.10f*fabsf(beta);
    float g_now=s->layer[l].G[h][pos_t%VR];
    float fx=(float)(h*32+c)+0.5f;

    float pk=-1e30f, dn=0.0f;
    VC acc=zero6();
    int q_lo=j_lo>>2, q_hi=j_hi>>2;
    int stride=VTMU_SPLITS*8;
    for(int qidx=q_hi-(sp*8+warp); qidx>=q_lo; qidx-=stride) {
        int j0=qidx<<2;
        int j_top=min(j0+3, j_hi);
        if(j_top>=j_lo){
            float g_top=G_lh[j_top&mask];
            if(pk>-1e29f && (max_dot_sc-(g_now-g_top))<(pk-18.0f)) break;
        }
#ifdef V8_TMU_MIPMAP
        // tmu->committed = mode: 0=Mip0(1B), 1=HW-Linear Mip1(2B), 2=Mip2(4B), 3=Foveated-BLT(Mip0/Mip1), 4=Foveated-BLT(Mip0/Mip2)
        int mip_mode = tmu->committed;
        const unsigned char *sal = (const unsigned char *)s->far_dev;
        int is_full = (j0 >= j_lo && j0 + 3 <= j_hi);
        int coarse = 0;
        if (is_full && mip_mode == 1) coarse = 1;
        else if (is_full && mip_mode == 2) coarse = 2;
        else if (is_full && mip_mode == 3 && sal && !sal[(j0 & mask) >> 2]) coarse = 1;
        else if (is_full && mip_mode == 4 && sal && !sal[(j0 & mask) >> 2]) coarse = 2;
        if (coarse == 1) {
            // 2-byte HW bilinear patch via single tex2D at vertical midpoint (jm + 1.0f)!
            #pragma unroll
            for(int p2=1;p2>=0;p2--){
                int jm=(j0+p2*2)&mask;
                float fy=(float)jm+1.0f;
                float4 kv=review_pair(texK,fx,fy);
                float gj=0.5f*(G_lh[jm]+G_lh[(jm+1)&mask]);
                float sc=beta*warp_sum32(q.x*kv.x+q.y*kv.y)-(g_now-gj)+0.69314718f;
                if(sc>pk-18.0f){
                    float4 vv=review_pair(texV,fx,fy);
                    float np=fmaxf(pk,sc), eo=(pk>-1e29f)?__expf(pk-np):0.0f, en=__expf(sc-np);
                    dn=fmaf(dn,eo,en); acc.x=fmaf(acc.x,eo,en*vv.x); acc.y=fmaf(acc.y,eo,en*vv.y); pk=np;
                }
            }
            continue;
        } else if (coarse == 2) {
            // 4-byte subword patch: 2 HW linear fetches averaged -> 1 dot/exp with log(4) weight!
            int jm=j0&mask;
            float4 k0=review_pair(texK,fx,(float)jm+1.0f);
            float4 k1=review_pair(texK,fx,(float)((jm+2)&mask)+1.0f);
            float kx=0.5f*(k0.x+k1.x), ky=0.5f*(k0.y+k1.y);
            float gj=0.25f*(G_lh[jm]+G_lh[(jm+1)&mask]+G_lh[(jm+2)&mask]+G_lh[(jm+3)&mask]);
            float sc=beta*warp_sum32(q.x*kx+q.y*ky)-(g_now-gj)+1.38629436f;
            if(sc>pk-18.0f){
                float4 v0=review_pair(texV,fx,(float)jm+1.0f);
                float4 v1=review_pair(texV,fx,(float)((jm+2)&mask)+1.0f);
                float vx=0.5f*(v0.x+v1.x), vy=0.5f*(v0.y+v1.y);
                float np=fmaxf(pk,sc), eo=(pk>-1e29f)?__expf(pk-np):0.0f, en=__expf(sc-np);
                dn=fmaf(dn,eo,en); acc.x=fmaf(acc.x,eo,en*vx); acc.y=fmaf(acc.y,eo,en*vy); pk=np;
            }
            continue;
        }
#endif
        #pragma unroll
        for(int dy=3;dy>=0;dy--){
            int j=j0+dy;
            if(j<j_lo || j>j_hi) continue;
            int jm=j&mask;
            float fy=(float)jm+0.5f;
            float4 kv=tex2D<float4>(texK,fx,fy);
            float sc=beta*warp_sum32(q.x*kv.x+q.y*kv.y)-(g_now-G_lh[jm]);
            if(sc>pk-18.0f){
                float4 vv=tex2D<float4>(texV,fx,fy);
                float np=fmaxf(pk,sc);
                float eo=(pk>-1e29f)?__expf(pk-np):0.0f;
                float en=__expf(sc-np);
                dn=fmaf(dn,eo,en);
                acc.x=fmaf(acc.x,eo,en*vv.x);
                acc.y=fmaf(acc.y,eo,en*vv.y);
                pk=np;
            }
        }
    }
    __shared__ float w_pk[8], w_dn[8];
    __shared__ VC w_ag[8][32];
    if(c==0){w_pk[warp]=pk;w_dn[warp]=dn;}
    w_ag[warp][c]=acc;
    __syncthreads();
    if(warp==0){
        float fp=w_pk[0], fd=0.0f;
        #pragma unroll
        for(int w2=1;w2<8;w2++) fp=fmaxf(fp,w_pk[w2]);
        VC fy=zero6();
        if(fp>-1e29f){
            #pragma unroll
            for(int w2=0;w2<8;w2++){
                if(w_pk[w2]>-1e29f){
                    float e=__expf(w_pk[w2]-fp);
                    fy=mplus(fy,mscale(w_ag[w2][c],e));
                    fd=fmaf(e,w_dn[w2],fd);
                }
            }
        }
        if(c==0){b->maxs[u][h][VS+sp]=fp;b->den[u][h][VS+sp]=fd;}
        b->agg[u][h][VS+sp][c]=fy;
    }
}

