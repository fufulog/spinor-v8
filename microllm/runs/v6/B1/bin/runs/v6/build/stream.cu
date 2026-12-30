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
    VMemory memory[2];  // active + transaction staging, each 64 KiB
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
    ALIGNV VP ng[VT][VN],x[VT][VF];
    VC ngproj[VT][3*VD],left[VT][VD],right[VT][VD],depth[VT][VD],v0[VT][VD];
    VC qkv[VT][VQ],mid[VT][VD],glu[VT][2*VF]; VP rotq[VT][VD];
    VC psi[VT][VD];
    float logits[VT][256];
    float oR[VT*VD],oI[VT*VD],eR[VT*VD],eI[VT*VD];
    float maxs[VT][VH][VS],den[VT][VH][VS];
    VC agg[VT][VH][VS][32];
    VRec rec[VL];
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
    out[4]=sizeof(VRec);out[5]=sizeof(VMemory);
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
        VC x=z46(mload(w->table[a&262143][i]),a);
        VC y=z46(mload(w->table[c&262143][i]),c);
        z=mmac(w->amp[j],mplus(x,y),z);
    }
    b->ng[t][i]=mstore(z);
}

// An m16n8k16 A fragment holds [Wr,-Wi] for 16 complex outputs and
// eight inputs. Adjacent B columns are [xr,xi] and [xi,-xr]. This reuses
// the same A across both complex components without real-block expansion.
VDI void v6_mma(uint4 a,unsigned x,unsigned y,float4& d) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y));
}
VDI unsigned vi6(unsigned z){return ((z>>16)|(z<<16))^0x80000000u;}
enum {NG6,QKV6,O6,UP6,DOWN6,LM6};
template<int OP,int K6,int S6,int NT> VDI void vmatrix(const VWeights *w,VState *s,VBuf *b,int l,int T) {
    constexpr int reps=K6/(8*S6);
    const VLayer& f=w->layer[l];
    const VP *m=OP==NG6?w->wng:OP==QKV6?f.wqkv:OP==O6?f.wo:OP==UP6?f.wu:OP==DOWN6?f.wd:w->whead;
    int tx=threadIdx.x, part=tx>>5, lane=tx&31,row=lane>>2, sub=lane&3;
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
            const VP *x=OP==NG6?b->ng[t]:b->x[t];
            unsigned v=x[k],u=x[k+4];
            if(row&1){v=vi6(v);u=vi6(u);}
            v6_mma(mat,v,u,z[a]);
        }
    }
    __shared__ float4 temp[NT][S6][32];
    #pragma unroll
    for(int a=0;a<NT;a++)temp[a][part][lane]=z[a];
    __syncthreads();
    if(part>=NT)return;
    int t=t0+4*part+sub;
    if(t>=T)return;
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
        if(OP==UP6)b->glu[t][d]=y;
        if(OP==LM6)b->logits[t][d]=y.x;
    }
}
#define V6_MAT(MET,NAME,K,S) \
 VG v6_##NAME(const VWeights *w,VState *s,VBuf *b,int l,int T) {vmatrix<MET,K,S,1>(w,s,b,l,T);} \
 VG v6_##NAME##_batch(const VWeights *w,VState *s,VBuf *b,int l,int T) {vmatrix<MET,K,S,4>(w,s,b,l,T);}
V6_MAT(NG6,ngmat,64,4)
V6_MAT(QKV6,qkv,256,4)
V6_MAT(O6,wo,256,8)
V6_MAT(UP6,up,256,4)
V6_MAT(DOWN6,down,448,8)
V6_MAT(LM6,head,256,8)

VDI float vsum(volatile float *scratch,float val) {
    int d=threadIdx.x;float z=warp_sum32(val);
    if(!(d&31))scratch[d>>5]=z;
    __syncthreads();
    float v=d<8?scratch[d]:0;
    if(d<32)v=warp_sum32(v);
    __syncthreads();
    if(!d)scratch[0]=v;
    __syncthreads();
    float ret=scratch[0];__syncthreads();return ret;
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
    if(!P && l==VL) {
        VC a=mmac(w->depth[VL],mplus(left,right),b->depth[t][d]);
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
VG v6_glu(VBuf *b) {
    int t=blockIdx.x,d=threadIdx.x;
    VC u=b->glu[t][d],v=b->glu[t][d+VF];
    b->x[t][d]=pack_u32_f16(u.x*sigmoidf_dev(u.x)*v.x,u.y*sigmoidf_dev(u.y)*v.y);
}

// One resident ring tile stores sixteen complex keys, their values and no
// padding. The write transpose is paid once per new key instead of on every
// later use. Both FP16 components have disjoint addresses on adjacent writes.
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
    b->rotq[t][d]=mstore(mult6(rot,q));
    vkv6(st,h,pos%VR,c,mult6(rot,k),v);
    if(c==0){
        a.ctrl[t*VH+h]=sigmoidf_dev(b->qkv[t][3*VD+h].x+f.ctrl[h]);
        float g=s->pos?st.G[h][(s->pos-1)%VR]:0;
        for(int j=0;j<=t;j++)g+=0.05f*softplusf(b->qkv[j][3*VD+VH+h].x+f.dgb[h]);
        st.G[h][pos%VR]=g;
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
    }
}
VG v6_local(const VWeights* w,const VState *s,VBuf *b,int l,int T) {vtiled6<8>(w,s,b,l,T);}
VG v6_local_batch(const VWeights* w,const VState *s,VBuf *b,int l,int T) {vtiled6<16>(w,s,b,l,T);}
VG v6_reduce(const VWeights *w,VBuf *b,int l) {
    int t=blockIdx.x,h=blockIdx.y,c=threadIdx.x,d=h*32+c,j=t*VD+d;
    float peak=-1e30f,den=0;
    VC y=zero6();
    #pragma unroll
    for(int i=0;i<VS;i++)peak=fmaxf(peak,b->maxs[t][h][i]);
    #pragma unroll
    for(int i=0;i<VS;i++){
        float v=__expf(b->maxs[t][h][i]-peak);
        y=mplus(y,mscale(b->agg[t][h][i][c],v));
        den=fmaf(v,b->den[t][h][i],den);
    }
    y=mplus(mscale(y,w->layer[l].gain[h]/den),make_float2(b->oR[j]+b->eR[j],b->oI[j]+b->eI[j]));
    b->x[t][d]=mstore(mscale(y,w->layer[l].hn[d]*rsqrtf(warp_sum32(norm6(y))*(1.0f/32)+EPS)));
}

// Main memory, including staging for a draft that crosses a write boundary.
// policy 1 is live. policy 2 freezes a loaded map. policy 0 mutes the path.
VG v6_init_mem(const VWeights *w,VState *s,int policy){
    int h=blockIdx.x,i=threadIdx.x;
    VMemory& m=s->memory[0];
    if(!h && !i){s->pos=0;s->bank=0;s->policy=policy;s->count=0;}
    float inv=__fdiv_rn(1.0f,lambda_h(w->rl[h]));
    m.P[h][i]=pack_u32_f16(policy<10 && i%33==0?inv:0,0);
    m.A[h][i]=0;
}
VDI int first_boundary(int pos){return pos?(-pos)&15:16;}
VG v6_memory(const VWeights *w,VState *s,VBuf *b,int T) {
    if(!s->policy)return;
    int h=blockIdx.x,tid=threadIdx.x,r=tid/8,k=(tid&7)*4;
    int boundary=s->policy==1?first_boundary(s->pos):16;
    int bank=s->bank;
    __shared__ RlsScratch sm;
    float2 P[4],A[4];
    #pragma unroll
    for(int i=0;i<4;i++){
        A[i]=mload(s->memory[bank].A[h][tid*4+i]);
        if(boundary<T)P[i]=mload(s->memory[bank].P[h][tid*4+i]);
    }
    for(int t=0;t<T;t++) {
        int p=s->pos+t;
        if(t==boundary) {
            for(int j=p-16;j<p;j++) {
                if(tid<32)sm.p[tid]=s->key[j&63][h*32+tid];
                int v=s->history[(j+1)&63];
                __syncthreads();
                rls_write(P,A,sm,mload(w->emb[v][h*32+r]));
            }
            #pragma unroll
            for(int i=0;i<4;i++) {
                VP v=mstore(A[i]);
                s->memory[1-bank].A[h][tid*4+i]=v;
                s->memory[1-bank].P[h][tid*4+i]=mstore(P[i]);
                A[i]=mload(v);
            }
        }
        if(tid<32)sm.p[tid]=s->key[p&63][h*32+tid];
        __syncthreads();
        VC y=mdot4(A,sm.p);
        if(!k)b->x[t][h*32+r]=mstore(mplus(b->psi[t][h*32+r],mscale(y,w->alpha[h])));
        __syncthreads();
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

// Greedy ties go to the lowest byte. 'spec' reserves tokens[0] as the last
// observed input, hence every transaction consumes at least one position.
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
VG v6_advance(VState *s,VBuf *b,int T,int spec){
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

// Optional diagnostic. No nodes or storage in production graphs.
VG v6_stamp(unsigned long long *arr,int rep,int idx){
    unsigned long long clk;
    asm volatile("mov.u64 %0, %%globaltimer;": "=l"(clk));
    arr[(arr[0]%rep)*32+32+idx]=clk;
    if(idx==31)arr[0]++;
}
