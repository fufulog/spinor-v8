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
__device__ __forceinline__ float dot64(float ar, float ai, float br, float bi) {
    return warp_sum32(ar * br + ai * bi);
}
__device__ __forceinline__ void proj64(float ur, float ui, float xr, float xi, float *or_, float *oi_) {
    float dp = dot64(ur, ui, xr, xi);
    *or_ = xr - dp * ur; *oi_ = xi - dp * ui;
}
__device__ __forceinline__ void cayley64_fwd(
    float ar, float ai, float br, float bi, float tau, float xr, float xi, float *yr, float *yi
) {
    float aa = dot64(ar, ai, ar, ai);
    float bb = dot64(br, bi, br, bi);
    float ab = dot64(ar, ai, br, bi);
    float ax = dot64(ar, ai, xr, xi);
    float bx = dot64(br, bi, xr, xi);
    float invd = 1.0f / (1.0f + tau * tau * fmaxf(aa * bb - ab * ab, 0.0f));
    float ua = (-(1.0f - tau * ab) * bx - tau * bb * ax) * invd;
    float ub = (-tau * aa * bx + (1.0f + tau * ab) * ax) * invd;
    *yr = xr + 2.0f * tau * (ua * ar + ub * br);
    *yi = xi + 2.0f * tau * (ua * ai + ub * bi);
}
/* Algebraic identity for paired calls (tau=1): y1 = Cay(a,b,1)(x1), y2 = Cay(a,b,1)(a) -> 5 dot64 instead of 10 */
__device__ __forceinline__ void cayley64_fwd_pair_a(
    float ar, float ai, float br, float bi, float x1r, float x1i,
    float *y1r, float *y1i, float *y2r, float *y2i
) {
    float aa = dot64(ar, ai, ar, ai);
    float bb = dot64(br, bi, br, bi);
    float ab = dot64(ar, ai, br, bi);
    float ax1 = dot64(ar, ai, x1r, x1i);
    float bx1 = dot64(br, bi, x1r, x1i);
    float invd = 1.0f / (1.0f + fmaxf(aa * bb - ab * ab, 0.0f));
    float ua1 = (-(1.0f - ab) * bx1 - bb * ax1) * invd;
    float ub1 = (-aa * bx1 + (1.0f + ab) * ax1) * invd;
    *y1r = x1r + 2.0f * (ua1 * ar + ub1 * br);
    *y1i = x1i + 2.0f * (ua1 * ai + ub1 * bi);
    /* For x2 = a: ax2 = aa, bx2 = ab -> ub2 = (-aa*ab + (1+ab)*aa)*invd = aa*invd */
    float ua2 = (-(1.0f - ab) * ab - bb * aa) * invd;
    float ub2 = aa * invd;
    *y2r = ar + 2.0f * (ua2 * ar + ub2 * br);
    *y2i = ai + 2.0f * (ua2 * ai + ub2 * bi);
}
/* Algebraic identity for readout call (tau=1): a = Fq/Fn, x = Fq -> 2 dot64 instead of 5 */
__device__ __forceinline__ void cayley64_fwd_readout(
    float Fqr, float Fqi, float fq2, float invFn, float dispr, float dispi,
    float *yr, float *yi
) {
    float Fhr = Fqr * invFn, Fhi = Fqi * invFn;
    float aa = fq2 * invFn * invFn;
    float ax = fq2 * invFn;
    float bx = dot64(Fqr, Fqi, dispr, dispi);
    float ab = bx * invFn;
    float bb = dot64(dispr, dispi, dispr, dispi);
    float invd = 1.0f / (1.0f + fmaxf(aa * bb - ab * ab, 0.0f));
    float ua = (-(1.0f - ab) * bx - bb * ax) * invd;
    float ub = (-aa * bx + (1.0f + ab) * ax) * invd;
    *yr = Fqr + 2.0f * (ua * Fhr + ub * dispr);
    *yi = Fqi + 2.0f * (ua * Fhi + ub * dispi);
}
__device__ __forceinline__ void bessel_RG_eval(float x, float *rg) {
    float ax = fabsf(x);
    float r;
    if (ax <= 3.75f) {
        float t = ax / 3.75f;
        float t2 = t * t;
        float i0 = 1.0f + t2 * (3.5156229f + t2 * (3.0899424f + t2 * (1.2067492f
                   + t2 * (0.2659732f + t2 * (0.0360768f + t2 * 0.0045813f)))));
        float i1 = ax * (0.5f + t2 * (0.87890594f + t2 * (0.51498869f + t2 * (0.15084934f
                   + t2 * (0.02658733f + t2 * (0.00301532f + t2 * 0.00032411f))))));
        r = i1 / i0;
    } else {
        float y = 3.75f / ax;
        float p0 = 0.39894228f + y * (0.01328592f + y * (0.00225319f + y * (-0.00157565f
                   + y * (0.00916281f + y * (-0.02057706f + y * (0.02635537f
                   + y * (-0.01647633f + y * 0.00392377f)))))));
        float p1 = 0.39894228f + y * (-0.03988024f + y * (-0.00362018f + y * (0.00163801f
                   + y * (-0.01031555f + y * (0.02282967f + y * (-0.02895312f
                   + y * (0.01787654f + y * (-0.00420059f))))))));
        r = p1 / p0;
    }
    *rg = (x >= 0.0f) ? r : -r;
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

/* =========================================================================
   0. Packing & Precomputation Kernels (once at model load / state sync)
   ========================================================================= */

extern "C" __global__ void pack_cx_f32(
    const float *wr, const float *wi, float2 *dst,
    int out_rows, int in_cols, int in_pad, int neg_imag
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= out_rows * in_pad) return;
    int r = idx / in_pad, c = idx - r * in_pad;
    if (c < in_cols) {
        float a = wr[r * in_cols + c], b = wi[r * in_cols + c];
        dst[idx] = make_float2(a, neg_imag ? -b : b);
    } else {
        dst[idx] = make_float2(0.0f, 0.0f);
    }
}

extern "C" __global__ void pack_cx_f16(
    const float *wr, const float *wi, unsigned int *dst,
    int out_rows, int in_cols, int in_pad, int neg_imag
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= out_rows * in_pad) return;
    int r = idx / in_pad, c = idx - r * in_pad;
    float a = 0.0f, b = 0.0f;
    if (c < in_cols) {
        a = wr[r * in_cols + c]; b = wi[r * in_cols + c];
        if (neg_imag) b = -b;
    }
    dst[idx] = pack_u32_f16(a, b);
}

extern "C" __global__ void pack_cx_i8(
    const float *wr, const float *wi, signed char *dst, float *scales,
    int out_rows, int in_cols, int in_pad, int neg_imag
) {
    int r = blockIdx.x, tid = threadIdx.x;
    if (r >= out_rows) return;
    float lm = 0.0f;
    for (int c = tid; c < in_cols; c += blockDim.x) {
        lm = fmaxf(lm, fmaxf(fabsf(wr[r * in_cols + c]), fabsf(wi[r * in_cols + c])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffff, lm, off));
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = lm;
    __syncthreads();
    if (tid == 0) {
        float g = 0.0f;
        int nw = blockDim.x >> 5;
        for (int i = 0; i < nw; i++) g = fmaxf(g, sm[i]);
        sm[0] = (g > 1e-12f) ? (g / 127.0f) : 1.0f;
        scales[r] = sm[0];
    }
    __syncthreads();
    float inv_s = 1.0f / sm[0];
    for (int c = tid; c < in_pad; c += blockDim.x) {
        float a = 0.0f, b = 0.0f;
        if (c < in_cols) {
            a = wr[r * in_cols + c]; b = wi[r * in_cols + c];
            if (neg_imag) b = -b;
        }
        int qa = max(-127, min(127, __float2int_rn(a * inv_s)));
        int qb = max(-127, min(127, __float2int_rn(b * inv_s)));
        int off = (r * in_pad + c) * 2;
        dst[off] = (signed char)qa;
        dst[off + 1] = (signed char)qb;
    }
}

extern "C" __global__ void pack_loc_kv_f32(
    const float *kr, const float *ki, const float *vr, const float *vi, float4 *dst, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = make_float4(kr[i], ki[i], vr[i], vi[i]);
}
extern "C" __global__ void pack_loc_kv_f16(
    const float *kr, const float *ki, const float *vr, const float *vi, uint2 *dst, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = make_uint2(pack_u32_f16(kr[i], ki[i]), pack_u32_f16(vr[i], vi[i]));
}
extern "C" __global__ void unpack_loc_kv_f32(
    const float4 *src, float *kr, float *ki, float *vr, float *vi, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float4 v = src[i]; kr[i] = v.x; ki[i] = v.y; vr[i] = v.z; vi[i] = v.w; }
}
extern "C" __global__ void unpack_loc_kv_f16(
    const uint2 *src, float *kr, float *ki, float *vr, float *vi, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint2 p = src[i];
        float a, b, c, d;
        unpack_u32_f16(p.x, &a, &b); unpack_u32_f16(p.y, &c, &d);
        kr[i] = a; ki[i] = b; vr[i] = c; vi[i] = d;
    }
}

extern "C" __global__ void precompute_static_params(
    const float *ema_zr, const float *ema_zi,
    const float *ema_alpha, const float *ema_beta,
    const float *bessel_r, const float *s_pole,
    const float *geo_pole, const float *geo_gamma,
    const float *q_sharp, const float *k_sharp,
    const float *loc_beta, const float *loc_gamma,
    const float *vlam_in, int has_vlam,
    float *zhr_out, float *zhi_out,
    float *alpha_out, float *ema_beta_out,
    float *rv_out, float *shr_out, float *shi_out,
    float *phr_out, float *phi_out, float *geo_g_out,
    float *qsh_out, float *ksh_out,
    float *loc_b_out, float *loc_g_out,
    float *vlam_out, int H
) {
    int h = blockIdx.x, d = threadIdx.x;
    if (h >= H || d >= DH32) return;
    for (int a = 0; a < EMA_M; a++) {
        int off = (h * EMA_M + a) * DH32 + d;
        float r0 = ema_zr[off], i0 = ema_zi[off];
        float invz = rsqrtf(dot64(r0, i0, r0, i0) + EPS);
        zhr_out[off] = r0 * invz; zhi_out[off] = i0 * invz;
        if (d == 0) alpha_out[h * EMA_M + a] = sigmoidf_dev(ema_alpha[h * EMA_M + a]);
    }
    int h64 = h * 64;
    rv_out[h64 + d]      = 4.0f * softplusf(bessel_r[h64 + d]) + 0.6f;
    rv_out[h64 + 32 + d] = 4.0f * softplusf(bessel_r[h64 + 32 + d]) + 0.6f;
    float spr = s_pole[h64 + d], spi = s_pole[h64 + 32 + d];
    float invs = rsqrtf(dot64(spr, spi, spr, spi) + EPS);
    shr_out[h * DH32 + d] = spr * invs; shi_out[h * DH32 + d] = spi * invs;
    float gpr = geo_pole[h64 + d], gpi = geo_pole[h64 + 32 + d];
    float invp = rsqrtf(dot64(gpr, gpi, gpr, gpi) + EPS);
    phr_out[h * DH32 + d] = gpr * invp; phi_out[h * DH32 + d] = gpi * invp;
    if (d == 0) {
        ema_beta_out[h] = softplusf(ema_beta[h]);
        geo_g_out[h]    = softplusf(geo_gamma[h]);
        qsh_out[h]      = 0.5f * softplusf(q_sharp[h]);
        ksh_out[h]      = 0.5f * softplusf(k_sharp[h]);
        loc_b_out[h]    = softplusf(loc_beta[h]);
        loc_g_out[h]    = 0.05f * softplusf(loc_gamma[h]);
        if (h == 0) vlam_out[0] = has_vlam ? (0.5f * sigmoidf_dev(vlam_in[0])) : 0.0f;
    }
}

/* =========================================================================
   1. T=1 Fused Kernels (CUDA-Graphed with 2-Stream Parallel 4-Compartments)
   ========================================================================= */

extern "C" __global__ void embed_norm1_conv8_t1(
    const int *d_tok, const int *d_pos,
    const float *er, const float *ei,
    const float *norm1, const float *cr, const float *ci,
    float *ring_r, float *ring_i,
    float *cur_r, float *cur_i,
    float *m1_r, float *m1_i, int D
) {
    int d = threadIdx.x;
    if (d >= D) return;
    int tok = d_tok[0], pos = d_pos[0];
    float xr = er[tok * D + d], xi = ei[tok * D + d];
    cur_r[d] = xr; cur_i[d] = xi;
    __shared__ float sm[8];
    float s = warp_sum32(xr * xr + xi * xi);
    if ((d & 31) == 0) sm[d >> 5] = s;
    __syncthreads();
    if (d < 32) {
        float v = (d < (D >> 5)) ? sm[d] : 0.0f;
        v = warp_sum32(v);
        if (d == 0) sm[0] = rsqrtf(v / (float)D + EPS);
    }
    __syncthreads();
    float sc = sm[0] * norm1[d];
    float nr = xr * sc, ni = xi * sc;
    int slot = pos & 7;
    ring_r[slot * D + d] = nr; ring_i[slot * D + d] = ni;
    float ar = 0.0f, ai = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        if (pos >= k) {
            int sl = (pos - k) & 7;
            float rr = (k == 0) ? nr : ring_r[sl * D + d];
            float ri = (k == 0) ? ni : ring_i[sl * D + d];
            float wr = cr[d * 8 + k], wi = ci[d * 8 + k];
            ar = fmaf(wr, rr, fmaf(-wi, ri, ar));
            ai = fmaf(wr, ri, fmaf( wi, rr, ai));
        }
    }
    m1_r[d] = ar; m1_i[d] = ai;
}

extern "C" __global__ void norm1_conv8_t1(
    const int *d_pos,
    const float *cur_r, const float *cur_i,
    const float *norm1, const float *cr, const float *ci,
    float *ring_r, float *ring_i,
    float *m1_r, float *m1_i, int D
) {
    int d = threadIdx.x;
    if (d >= D) return;
    int pos = d_pos[0];
    float xr = cur_r[d], xi = cur_i[d];
    __shared__ float sm[8];
    float s = warp_sum32(xr * xr + xi * xi);
    if ((d & 31) == 0) sm[d >> 5] = s;
    __syncthreads();
    if (d < 32) {
        float v = (d < (D >> 5)) ? sm[d] : 0.0f;
        v = warp_sum32(v);
        if (d == 0) sm[0] = rsqrtf(v / (float)D + EPS);
    }
    __syncthreads();
    float sc = sm[0] * norm1[d];
    float nr = xr * sc, ni = xi * sc;
    int slot = pos & 7;
    ring_r[slot * D + d] = nr; ring_i[slot * D + d] = ni;
    float ar = 0.0f, ai = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        if (pos >= k) {
            int sl = (pos - k) & 7;
            float rr = (k == 0) ? nr : ring_r[sl * D + d];
            float ri = (k == 0) ? ni : ring_i[sl * D + d];
            float wr = cr[d * 8 + k], wi = ci[d * 8 + k];
            ar = fmaf(wr, rr, fmaf(-wi, ri, ar));
            ai = fmaf(wr, ri, fmaf( wi, rr, ai));
        }
    }
    m1_r[d] = ar; m1_i[d] = ai;
}

__device__ __forceinline__ void cx_dot_f32(
    const float *sxr, const float *sxi, const float2 *W, int row, int K, int lane, float *yr, float *yi
) {
    const float4 *W4 = (const float4 *)(W + row * K);
    int k2 = K >> 1;
    float ar = 0.0f, ai = 0.0f;
    for (int i = lane; i < k2; i += 32) {
        float4 w = W4[i];
        int k = i << 1;
        ar = fmaf(sxr[k],   w.x, fmaf(-sxi[k],   w.y, ar));
        ai = fmaf(sxr[k],   w.y, fmaf( sxi[k],   w.x, ai));
        ar = fmaf(sxr[k+1], w.z, fmaf(-sxi[k+1], w.w, ar));
        ai = fmaf(sxr[k+1], w.w, fmaf( sxi[k+1], w.z, ai));
    }
    *yr = warp_sum32(ar); *yi = warp_sum32(ai);
}

__device__ __forceinline__ void cx_dot_f16(
    const float *sxr, const float *sxi, const unsigned int *W, int row, int K, int lane, float *yr, float *yi
) {
    const uint4 *W4 = (const uint4 *)(W + row * K);
    int k4 = K >> 2;
    float ar = 0.0f, ai = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        uint4 p = W4[i];
        int k = i << 2;
        float wr, wi;
        unpack_u32_f16(p.x, &wr, &wi);
        ar = fmaf(sxr[k], wr, fmaf(-sxi[k], wi, ar)); ai = fmaf(sxr[k], wi, fmaf(sxi[k], wr, ai));
        unpack_u32_f16(p.y, &wr, &wi);
        ar = fmaf(sxr[k+1], wr, fmaf(-sxi[k+1], wi, ar)); ai = fmaf(sxr[k+1], wi, fmaf(sxi[k+1], wr, ai));
        unpack_u32_f16(p.z, &wr, &wi);
        ar = fmaf(sxr[k+2], wr, fmaf(-sxi[k+2], wi, ar)); ai = fmaf(sxr[k+2], wi, fmaf(sxi[k+2], wr, ai));
        unpack_u32_f16(p.w, &wr, &wi);
        ar = fmaf(sxr[k+3], wr, fmaf(-sxi[k+3], wi, ar)); ai = fmaf(sxr[k+3], wi, fmaf(sxi[k+3], wr, ai));
    }
    *yr = warp_sum32(ar); *yi = warp_sum32(ai);
}

__device__ __forceinline__ void cx_dot_i8(
    const float *sxr, const float *sxi, const signed char *W, const float *scales,
    int row, int K, int lane, float *yr, float *yi
) {
    const uint4 *W8 = (const uint4 *)(W + row * K * 2);
    int k8 = K >> 3;
    float ar = 0.0f, ai = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        uint4 p = W8[i];
        int k = i << 3;
        unsigned int words[4] = {p.x, p.y, p.z, p.w};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned int u = words[j];
            float w0r = (float)(signed char)(u & 0xffu);
            float w0i = (float)(signed char)((u >> 8) & 0xffu);
            float w1r = (float)(signed char)((u >> 16) & 0xffu);
            float w1i = (float)(signed char)((u >> 24) & 0xffu);
            int kk = k + j * 2;
            ar = fmaf(sxr[kk],   w0r, fmaf(-sxi[kk],   w0i, ar));
            ai = fmaf(sxr[kk],   w0i, fmaf( sxi[kk],   w0r, ai));
            ar = fmaf(sxr[kk+1], w1r, fmaf(-sxi[kk+1], w1i, ar));
            ai = fmaf(sxr[kk+1], w1i, fmaf( sxi[kk+1], w1r, ai));
        }
    }
    float sc = scales[row];
    *yr = warp_sum32(ar) * sc; *yi = warp_sum32(ai) * sc;
}

template<int PREC>
__device__ __forceinline__ void cx_dot_t(
    const float *sxr, const float *sxi, const void *W, const float *scales,
    int row, int K, int lane, float *yr, float *yi
) {
    if (PREC == 0)      cx_dot_f32(sxr, sxi, (const float2 *)W, row, K, lane, yr, yi);
    else if (PREC == 1) cx_dot_f16(sxr, sxi, (const unsigned int *)W, row, K, lane, yr, yi);
    else                cx_dot_i8(sxr, sxi, (const signed char *)W, scales, row, K, lane, yr, yi);
}

template<int PREC>
__device__ void qkv_ctrl_t1_impl(
    const float *m1_r, const float *m1_i,
    const void *Wqkv, const float *scales,
    const float *ctrl_b, const float *v0_r, const float *v0_i, const float *vlam,
    float *qr, float *qi, float *kr, float *ki, float *vr, float *vi,
    float *v0_out_r, float *v0_out_i, float *ctrl_out,
    int D, int H, int layer_idx
) {
    __shared__ float sxr[256], sxi[256];
    int tid = threadIdx.x;
    for (int i = tid; i < D; i += blockDim.x) { sxr[i] = m1_r[i]; sxi[i] = m1_i[i]; }
    __syncthreads();
    int row = blockIdx.x * (blockDim.x >> 5) + (tid >> 5);
    int lane = tid & 31;
    if (row >= 3 * D + H) return;
    float yr, yi;
    cx_dot_t<PREC>(sxr, sxi, Wqkv, scales, row, D, lane, &yr, &yi);
    if (lane == 0) {
        if (row < D) { qr[row] = yr; qi[row] = yi; }
        else if (row < 2 * D) { int c = row - D; kr[c] = yr; ki[c] = yi; }
        else if (row < 3 * D) {
            int c = row - 2 * D;
            if (layer_idx == 0) { v0_out_r[c] = yr; v0_out_i[c] = yi; vr[c] = yr; vi[c] = yi; }
            else {
                float lam = vlam[0], oml = 1.0f - lam;
                vr[c] = oml * yr + lam * v0_r[c];
                vi[c] = oml * yi + lam * v0_i[c];
            }
        } else {
            int h = row - 3 * D;
            ctrl_out[h] = sigmoidf_dev(yr + ctrl_b[h]);
        }
    }
}
extern "C" __global__ void qkv_ctrl_t1_f32(const float *a, const float *b, const void *W, const float *s, const float *cb, const float *v0r, const float *v0i, const float *vl, float *qr, float *qi, float *kr, float *ki, float *vr, float *vi, float *v0or, float *v0oi, float *co, int D, int H, int l) { qkv_ctrl_t1_impl<0>(a,b,W,s,cb,v0r,v0i,vl,qr,qi,kr,ki,vr,vi,v0or,v0oi,co,D,H,l); }
extern "C" __global__ void qkv_ctrl_t1_f16(const float *a, const float *b, const void *W, const float *s, const float *cb, const float *v0r, const float *v0i, const float *vl, float *qr, float *qi, float *kr, float *ki, float *vr, float *vi, float *v0or, float *v0oi, float *co, int D, int H, int l) { qkv_ctrl_t1_impl<1>(a,b,W,s,cb,v0r,v0i,vl,qr,qi,kr,ki,vr,vi,v0or,v0oi,co,D,H,l); }
extern "C" __global__ void qkv_ctrl_t1_i8 (const float *a, const float *b, const void *W, const float *s, const float *cb, const float *v0r, const float *v0i, const float *vl, float *qr, float *qi, float *kr, float *ki, float *vr, float *vi, float *v0or, float *v0oi, float *co, int D, int H, int l) { qkv_ctrl_t1_impl<2>(a,b,W,s,cb,v0r,v0i,vl,qr,qi,kr,ki,vr,vi,v0or,v0oi,co,D,H,l); }

extern "C" __global__ void prep_qkv_heads_t1(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *qsh_half, const float *ksh_half,
    const float *phr, const float *phi, const float *geo_g,
    float *qnr, float *qni, float *knr, float *kni,
    float *vnr, float *vni, float *psir, float *psii, int H
) {
    int h = blockIdx.x, d = threadIdx.x;
    if (h >= H || d >= DH32) return;
    int off = h * DH32 + d;
    float xr = qr[off], xi = qi[off];
    float inv1 = rsqrtf(warp_sum32(xr * xr + xi * xi) + EPS);
    float zr = xr * inv1, zi = xi * inv1;
    float wq = __powf(zr * zr + zi * zi + SHARP_EPS, qsh_half[h]);
    float ur = wq * zr, ui = wq * zi;
    float inv2 = rsqrtf(warp_sum32(ur * ur + ui * ui) + EPS);
    float q_r = ur * inv2, q_i = ui * inv2;
    qnr[off] = q_r; qni[off] = q_i;

    float p_r = phr[off], p_i = phi[off], g = geo_g[h];
    float dp = dot64(p_r, p_i, q_r, q_i);
    float dr = q_r - dp * p_r, di = q_i - dp * p_i;
    float r = sqrtf(dot64(dr, di, dr, di) + 1e-7f);
    float th = g * r, sn, cs;
    __sincosf(th, &sn, &cs);
    float sc = (th < 1e-3f) ? (1.0f - th * th * (1.0f / 6.0f)) : (sn / th);
    psir[off] = cs * p_r + g * sc * dr;
    psii[off] = cs * p_i + g * sc * di;

    xr = kr[off]; xi = ki[off];
    inv1 = rsqrtf(warp_sum32(xr * xr + xi * xi) + EPS);
    zr = xr * inv1; zi = xi * inv1;
    float wk = __powf(zr * zr + zi * zi + SHARP_EPS, ksh_half[h]);
    ur = wk * zr; ui = wk * zi;
    inv2 = rsqrtf(warp_sum32(ur * ur + ui * ui) + EPS);
    knr[off] = ur * inv2; kni[off] = ui * inv2;

    xr = vr[off]; xi = vi[off];
    inv1 = rsqrtf(warp_sum32(xr * xr + xi * xi) + EPS);
    vnr[off] = xr * inv1; vni[off] = xi * inv1;
}

/* 3 Recurrent compartments (Ortho + EMA + Holo) for T=1: Grid (3, H), Block 256 */
extern "C" __global__ void recur_3comp_t1(
    const int *d_pos,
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
    const float *K_init, const float *raw_c, const float *rv_pre, const float *c_gain,
    const float *shr_pre, const float *shi_pre, const float *holo_gain,
    float *holo_state,
    float *yc0_r, float *yc0_i,
    float *yc1_r, float *yc1_i,
    float *yc2_r, float *yc2_i, int H
) {
    int comp = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, c = tx & 31;
    int pos = d_pos[0];

    if (comp == 0) {
        int p = c >> 1, par = c & 1;
        int hp = h * (DH32 / 2) + p;
        int has_rot = (use_rotor == 1) || (use_rotor == 2 && h >= (H / 2));
        float r0r = (par == 0) ? 1.0f : 0.0f, r0i = 0.0f;
        float r1r = (par == 1) ? 1.0f : 0.0f, r1i = 0.0f;
        if (has_rot) {
            r0r = Rr[hp * 4 + par];     r0i = Ri[hp * 4 + par];
            r1r = Rr[hp * 4 + 2 + par]; r1i = Ri[hp * 4 + 2 + par];
        }
        __shared__ float sqr[DH32], sqi[DH32], skr[DH32], ski[DH32], svr[DH32], svi[DH32];
        __shared__ float scr[DH32], sci[DH32], srr[DH32], sri[DH32];
        __shared__ float red_r[8][DH32], red_i[8][DH32];
        if (tx < DH32) {
            int off = h * DH32 + tx;
            sqr[tx] = psir[off]; sqi[tx] = psii[off];
            skr[tx] = knr[off];  ski[tx] = kni[off];
            svr[tx] = vnr[off];  svi[tx] = vni[off];
        }
        float sv = ctrl_sig[h];
        int mbase = h * (DH32 * DH32);
        float mr[4], mi[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            mr[k] = ortho_mr[mbase + r * DH32 + c];
            mi[k] = ortho_mi[mbase + r * DH32 + c];
        }
        __syncthreads();
        float ar[4], ai[4], rr_acc = 0.0f, ri_acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            if (has_rot) {
                float omr = __shfl_xor_sync(0xffffffff, mr[k], 1);
                float omi = __shfl_xor_sync(0xffffffff, mi[k], 1);
                float m0r = (par == 0) ? mr[k] : omr, m0i = (par == 0) ? mi[k] : omi;
                float m1r = (par == 0) ? omr : mr[k], m1i = (par == 0) ? omi : mi[k];
                ar[k] = (m0r * r0r - m0i * r0i) + (m1r * r1r - m1i * r1i);
                ai[k] = (m0r * r0i + m0i * r0r) + (m1r * r1i + m1i * r1r);
            } else { ar[k] = mr[k]; ai[k] = mi[k]; }
            float c_r = warp_sum32(ar[k] * skr[c] - ai[k] * ski[c]);
            float c_i = warp_sum32(ar[k] * ski[c] + ai[k] * skr[c]);
            if (c == 0) { scr[r] = c_r; sci[r] = c_i; }
            rr_acc += svr[r] * ar[k] + svi[r] * ai[k];
            ri_acc += svr[r] * ai[k] - svi[r] * ar[k];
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
        float alr = warp_sum32(svr[c] * scr[c] + svi[c] * sci[c]);
        float ali = warp_sum32(svr[c] * sci[c] - svi[c] * scr[c]);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            float vkr = svr[r] * skr[c] + svi[r] * ski[c];
            float vki = svi[r] * skr[c] - svr[r] * ski[c];
            float t1r = (1.0f + alr) * vkr - ali * vki;
            float t1i = (1.0f + alr) * vki + ali * vkr;
            float t2r = svr[r] * srr[c] - svi[r] * sri[c];
            float t2i = svr[r] * sri[c] + svi[r] * srr[c];
            float t3r = scr[r] * skr[c] + sci[r] * ski[c];
            float t3i = sci[r] * skr[c] - scr[r] * ski[c];
            float nmr = ar[k] + sv * (t1r - t2r - t3r);
            float nmi = ai[k] + sv * (t1i - t2i - t3i);
            ortho_mr[mbase + r * DH32 + c] = nmr;
            ortho_mi[mbase + r * DH32 + c] = nmi;
            float sum_r = warp_sum32(nmr * sqr[c] - nmi * sqi[c]);
            float sum_i = warp_sum32(nmr * sqi[c] + nmi * sqr[c]);
            if (c == 0) { yc0_r[h * DH32 + r] = sum_r; yc0_i[h * DH32 + r] = sum_i; }
        }
    } else if (comp == 1) {
        int zoff = (h * EMA_M + w) * DH32 + c;
        float zh_r = zhr[zoff], zh_i = zhi[zoff];
        float alpha = ema_alpha[h * EMA_M + w], beta = ema_beta[h], gn = ema_gain[h];
        __shared__ float sqr[DH32], sqi[DH32], svr[DH32], svi[DH32];
        __shared__ float s_sc[EMA_M], s_w[EMA_M], s_rr[EMA_M][DH32], s_ri[EMA_M][DH32];
        if (tx < DH32) {
            int off = h * DH32 + tx;
            sqr[tx] = qnr[off]; sqi[tx] = qni[off]; svr[tx] = vnr[off]; svi[tx] = vni[off];
        }
        float rr = ema_rr[zoff], ri = ema_ri[zoff];
        __syncthreads();
        rr = (1.0f - alpha) * rr + alpha * svr[c];
        ri = (1.0f - alpha) * ri + alpha * svi[c];
        ema_rr[zoff] = rr; ema_ri[zoff] = ri;
        s_rr[w][c] = rr; s_ri[w][c] = ri;
        float dr = warp_sum32(zh_r * sqr[c] + zh_i * sqi[c]);
        float di = warp_sum32(zh_r * sqi[c] - zh_i * sqr[c]);
        if (c == 0) s_sc[w] = beta * (dr * dr + di * di);
        __syncthreads();
        if (tx == 0) {
            float mx = s_sc[0];
            for (int k = 1; k < EMA_M; k++) if (s_sc[k] > mx) mx = s_sc[k];
            float sm = 0.0f;
            for (int k = 0; k < EMA_M; k++) { s_w[k] = expf(s_sc[k] - mx); sm += s_w[k]; }
            float invs = 1.0f / sm;
            for (int k = 0; k < EMA_M; k++) s_w[k] *= invs;
        }
        __syncthreads();
        if (w == 0) {
            float yr_v = 0.0f, yi_v = 0.0f;
            #pragma unroll
            for (int k = 0; k < EMA_M; k++) { yr_v += s_w[k] * s_rr[k][c]; yi_v += s_w[k] * s_ri[k][c]; }
            yc1_r[h * DH32 + c] = gn * yr_v; yc1_i[h * DH32 + c] = gn * yi_v;
        }
    } else {
        if (w != 0) return;
        int d = c, off = h * DH32 + d;
        float q_r = qnr[off], q_i = qni[off], k_r = knr[off], k_i = kni[off], v_r = vnr[off], v_i = vni[off];
        float z_r[EMA_M], z_i[EMA_M];
        __shared__ float sK[64], s_zk[EMA_M], s_zv[EMA_M], s_zq[EMA_M];
        #pragma unroll
        for (int a = 0; a < EMA_M; a++) {
            int zoff = (h * EMA_M + a) * DH32 + d;
            z_r[a] = zhr[zoff]; z_i[a] = zhi[zoff];
            float zka = dot64(z_r[a], z_i[a], k_r, k_i);
            float zva = dot64(z_r[a], z_i[a], v_r, v_i);
            float zqa = dot64(z_r[a], z_i[a], q_r, q_i);
            if (d == 0) { s_zk[a] = zka; s_zv[a] = zva; s_zq[a] = zqa; }
        }
        __syncwarp();
        int h64 = h * 64, sbase = h * 128;
        float shr = shr_pre[off], shi = shi_pre[off];
        float mr, mi, k0, k1;
        if (pos == 0) { mr = shr; mi = shi; k0 = K_init[h64 + d]; k1 = K_init[h64 + 32 + d]; }
        else { mr = holo_state[sbase + d]; mi = holo_state[sbase + 32 + d]; k0 = holo_state[sbase + 64 + d]; k1 = holo_state[sbase + 96 + d]; }
        float kg = c_gain[h];
        int a0 = d >> 3, b0 = d & 7, a1 = (d + 32) >> 3, b1 = (d + 32) & 7;
        float ct0 = sigmoidf_dev(raw_c[h64 + d]      + kg * s_zk[a0] * s_zv[b0]);
        float ct1 = sigmoidf_dev(raw_c[h64 + 32 + d] + kg * s_zk[a1] * s_zv[b1]);
        float rg0, rg1;
        bessel_RG_eval(k0, &rg0); bessel_RG_eval(k1, &rg1);
        k0 += BESSEL_ETA_DYN * (ct0 * rg0 - 2.0f * k0 / rv_pre[h64 + d]);
        k1 += BESSEL_ETA_DYN * (ct1 * rg1 - 2.0f * k1 / rv_pre[h64 + 32 + d]);
        sK[d] = k0; sK[d + 32] = k1;
        __syncwarp();
        float Hrr = 0.0f, Hri = 0.0f, Frr = 0.0f, Fri = 0.0f;
        #pragma unroll
        for (int bb = 0; bb < EMA_M; bb++) {
            float cb = 0.0f, fb = 0.0f;
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) { float kab = sK[a * EMA_M + bb]; cb += kab * s_zk[a]; fb += kab * s_zq[a]; }
            Hrr += cb * z_r[bb]; Hri += cb * z_i[bb];
            Frr += fb * z_r[bb]; Fri += fb * z_i[bb];
        }
        float Htr, Hti; proj64(k_r, k_i, Hrr, Hri, &Htr, &Hti);
        float Hn = sqrtf(dot64(Htr, Hti, Htr, Hti) + 1e-7f);
        float Hhr = Htr / Hn, Hhi = Hti / Hn, tau = Hn / (1.0f + Hn);
        float kpr, kpi, vpr, vpi, spr_p, spi_p, atr, ati, btr, bti, nmr, nmi;
        proj64(Hhr, Hhi, k_r, k_i, &kpr, &kpi);
        proj64(Hhr, Hhi, v_r, v_i, &vpr, &vpi);
        proj64(Hhr, Hhi, shr, shi, &spr_p, &spi_p);
        cayley64_fwd_pair_a(kpr, kpi, vpr, vpi, spr_p, spi_p, &atr, &ati, &btr, &bti);
        cayley64_fwd(atr, ati, btr, bti, tau, mr, mi, &nmr, &nmi);
        holo_state[sbase + d] = nmr; holo_state[sbase + 32 + d] = nmi;
        holo_state[sbase + 64 + d] = k0; holo_state[sbase + 96 + d] = k1;
        float Fqr, Fqi, dispr, dispi, yhr, yhi;
        proj64(q_r, q_i, Frr, Fri, &Fqr, &Fqi);
        float fq2 = dot64(Fqr, Fqi, Fqr, Fqi);
        float invFn = rsqrtf(fq2 + 1e-7f);
        proj64(q_r, q_i, nmr - shr, nmi - shi, &dispr, &dispi);
        cayley64_fwd_readout(Fqr, Fqi, fq2, invFn, dispr, dispi, &yhr, &yhi);
        float gn = holo_gain[h];
        yc2_r[off] = gn * yhr; yc2_i[off] = gn * yhi;
    }
}

/* 4-way Split-K Local W=256 (Grid (LOC_SPLITS, H), Block 256 -> 32 warps/head, 8 ages/warp!)
   Zero cross-block race: split=0,w=0 handles age=0 from registers + updates ring;
   splits 1..3 only read ages >= 8 from previous steps! */
template<int KV_FP16>
__device__ void local_t1_split4_impl(
    const int *d_pos,
    const float *qnr, const float *qni,
    const float *knr, const float *kni,
    const float *vnr, const float *vni,
    const float *loc_omega, const float *loc_beta, const float *loc_gamma,
    void *loc_kv,
    float *part_peak, float *part_z, float *part_ar, float *part_ai
) {
    int sp = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, d = tx & 31;
    int pos = d_pos[0];
    int off = h * DH32 + d;
    int hbase = h * LOC_W * DH32 + d;
    float om = loc_omega[off], beta = loc_beta[h], gamma = loc_gamma[h];
    float th = om * (float)pos, sn, cs;
    __sincosf(th, &sn, &cs);
    float q0r = qnr[off], q0i = qni[off];
    float qrr = cs * q0r + sn * q0i, qri = cs * q0i - sn * q0r;

    float k0r_n = 0.0f, k0i_n = 0.0f, v0r_n = 0.0f, v0i_n = 0.0f;
    if (sp == 0 && w == 0) {
        float k0r = knr[off], k0i = kni[off];
        k0r_n = cs * k0r + sn * k0i;
        k0i_n = cs * k0i - sn * k0r;
        v0r_n = vnr[off]; v0i_n = vni[off];
        int soff = hbase + (pos & (LOC_W - 1)) * DH32;
        if (KV_FP16) ((uint2 *)loc_kv)[soff] = make_uint2(pack_u32_f16(k0r_n, k0i_n), pack_u32_f16(v0r_n, v0i_n));
        else         ((float4 *)loc_kv)[soff] = make_float4(k0r_n, k0i_n, v0r_n, v0i_n);
    }
    int n = (pos + 1 < LOC_W) ? (pos + 1) : LOC_W;
    float peak = -1e30f, z = 0.0f, ar = 0.0f, ai = 0.0f;
    int start_age = sp * 8 + w;
    #pragma unroll
    for (int age = start_age; age < n; age += 32) {
        float kr_v, ki_v, vr_v, vi_v;
        if (age == 0) { kr_v = k0r_n; ki_v = k0i_n; vr_v = v0r_n; vi_v = v0i_n; }
        else {
            int joff = hbase + ((pos - age) & (LOC_W - 1)) * DH32;
            if (KV_FP16) {
                uint2 p = ((const uint2 *)loc_kv)[joff];
                unpack_u32_f16(p.x, &kr_v, &ki_v); unpack_u32_f16(p.y, &vr_v, &vi_v);
            } else {
                float4 v = ((const float4 *)loc_kv)[joff];
                kr_v = v.x; ki_v = v.y; vr_v = v.z; vi_v = v.w;
            }
        }
        float dot = warp_sum32(qrr * kr_v + qri * ki_v);
        float sc = beta * dot - gamma * (float)age;
        float next = fmaxf(peak, sc);
        float prev = __expf(peak - next), cur = __expf(sc - next);
        z = z * prev + cur;
        ar = fmaf(cur, vr_v, ar * prev); ai = fmaf(cur, vi_v, ai * prev);
        peak = next;
    }
    __shared__ float sp_m[8], sp_z[8], sar[8][DH32], sai[8][DH32];
    if (d == 0) { sp_m[w] = peak; sp_z[w] = z; }
    sar[w][d] = ar; sai[w][d] = ai;
    __syncthreads();
    if (w == 0) {
        float gp = -1e30f, gz = 0.0f, gar = 0.0f, gai = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            if (sp_z[k] > 0.0f) {
                float next = fmaxf(gp, sp_m[k]);
                float p0 = __expf(gp - next), p1 = __expf(sp_m[k] - next);
                gz = gz * p0 + sp_z[k] * p1;
                gar = gar * p0 + sar[k][d] * p1;
                gai = gai * p0 + sai[k][d] * p1;
                gp = next;
            }
        }
        int slot_p = h * LOC_SPLITS + sp;
        if (d == 0) { part_peak[slot_p] = gp; part_z[slot_p] = gz; }
        part_ar[slot_p * DH32 + d] = gar;
        part_ai[slot_p * DH32 + d] = gai;
    }
}
extern "C" __global__ void local_t1_split4_f32(const int *dp, const float *qr, const float *qi, const float *kr, const float *ki, const float *vr, const float *vi, const float *om, const float *b, const float *g, void *kv, float *pp, float *pz, float *par, float *pai) { local_t1_split4_impl<0>(dp,qr,qi,kr,ki,vr,vi,om,b,g,kv,pp,pz,par,pai); }
extern "C" __global__ void local_t1_split4_f16(const int *dp, const float *qr, const float *qi, const float *kr, const float *ki, const float *vr, const float *vi, const float *om, const float *b, const float *g, void *kv, float *pp, float *pz, float *par, float *pai) { local_t1_split4_impl<1>(dp,qr,qi,kr,ki,vr,vi,om,b,g,kv,pp,pz,par,pai); }

/* Fused 4-split Local merge + sum 4 comps + head32_rmsnorm + Wo + Residual 1 (T=1) */
template<int PREC>
__device__ void headnorm_wo_res_t1_impl(
    const float *yc0_r, const float *yc0_i,
    const float *yc1_r, const float *yc1_i,
    const float *yc2_r, const float *yc2_i,
    const float *part_peak, const float *part_z, const float *part_ar, const float *part_ai,
    const float *loc_gain, const float *head_norm,
    const void *Wo, const float *scales,
    const float *cur_r, const float *cur_i,
    float *mid_r, float *mid_i, int D, int H
) {
    __shared__ float syn_r[256], syn_i[256];
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    for (int h = w; h < H; h += nw) {
        int off = h * DH32 + lane;
        float gp = -1e30f, gz = 0.0f, gar = 0.0f, gai = 0.0f;
        #pragma unroll
        for (int sp = 0; sp < LOC_SPLITS; sp++) {
            int slot = h * LOC_SPLITS + sp;
            float sz = part_z[slot];
            if (sz > 0.0f) {
                float pm = part_peak[slot];
                float next = fmaxf(gp, pm);
                float p0 = __expf(gp - next), p1 = __expf(pm - next);
                gz = gz * p0 + sz * p1;
                gar = gar * p0 + part_ar[slot * DH32 + lane] * p1;
                gai = gai * p0 + part_ai[slot * DH32 + lane] * p1;
                gp = next;
            }
        }
        float inv = loc_gain[h] / gz;
        float yr = yc0_r[off] + yc1_r[off] + yc2_r[off] + gar * inv;
        float yi = yc0_i[off] + yc1_i[off] + yc2_i[off] + gai * inv;
        float s = warp_sum32(yr * yr + yi * yi);
        float sc = rsqrtf(s * (1.0f / DH32) + EPS) * head_norm[off];
        syn_r[off] = yr * sc; syn_i[off] = yi * sc;
    }
    __syncthreads();
    int row = blockIdx.x * nw + w;
    if (row >= D) return;
    float or_, oi_;
    cx_dot_t<PREC>(syn_r, syn_i, Wo, scales, row, D, lane, &or_, &oi_);
    if (lane == 0) { mid_r[row] = cur_r[row] + or_; mid_i[row] = cur_i[row] + oi_; }
}
extern "C" __global__ void headnorm_wo_res_t1_f32(const float *a0,const float *b0,const float *a1,const float *b1,const float *a2,const float *b2,const float *pp,const float *pz,const float *par,const float *pai,const float *lg,const float *hn,const void *W,const float *sc,const float *cr,const float *ci,float *mr,float *mi,int D,int H){headnorm_wo_res_t1_impl<0>(a0,b0,a1,b1,a2,b2,pp,pz,par,pai,lg,hn,W,sc,cr,ci,mr,mi,D,H);}
extern "C" __global__ void headnorm_wo_res_t1_f16(const float *a0,const float *b0,const float *a1,const float *b1,const float *a2,const float *b2,const float *pp,const float *pz,const float *par,const float *pai,const float *lg,const float *hn,const void *W,const float *sc,const float *cr,const float *ci,float *mr,float *mi,int D,int H){headnorm_wo_res_t1_impl<1>(a0,b0,a1,b1,a2,b2,pp,pz,par,pai,lg,hn,W,sc,cr,ci,mr,mi,D,H);}
extern "C" __global__ void headnorm_wo_res_t1_i8 (const float *a0,const float *b0,const float *a1,const float *b1,const float *a2,const float *b2,const float *pp,const float *pz,const float *par,const float *pai,const float *lg,const float *hn,const void *W,const float *sc,const float *cr,const float *ci,float *mr,float *mi,int D,int H){headnorm_wo_res_t1_impl<2>(a0,b0,a1,b1,a2,b2,pp,pz,par,pai,lg,hn,W,sc,cr,ci,mr,mi,D,H);}

template<int PREC>
__device__ void norm2_w12_swiglu_t1_impl(
    const float *mid_r, const float *mid_i, const float *norm2,
    const void *W12, const float *scales,
    float *s_r, float *s_i, int D, int F, int F_pad
) {
    __shared__ float sn_r[256], sn_i[256], sm[8];
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    float acc = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float r = mid_r[d], im = mid_i[d];
        sn_r[d] = r; sn_i[d] = im; acc += r * r + im * im;
    }
    acc = warp_sum32(acc);
    if (lane == 0) sm[w] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < nw) ? sm[tid] : 0.0f;
        v = warp_sum32(v);
        if (tid == 0) sm[0] = rsqrtf(v / (float)D + EPS);
    }
    __syncthreads();
    float ir = sm[0];
    for (int d = tid; d < D; d += blockDim.x) { float sc = ir * norm2[d]; sn_r[d] *= sc; sn_i[d] *= sc; }
    __syncthreads();
    int f = blockIdx.x * nw + w;
    if (f >= F_pad) return;
    if (f >= F) { if (lane == 0) { s_r[f] = 0.0f; s_i[f] = 0.0f; } return; }
    float ur, ui, vr, vi;
    cx_dot_t<PREC>(sn_r, sn_i, W12, scales, 2 * f,     D, lane, &ur, &ui);
    cx_dot_t<PREC>(sn_r, sn_i, W12, scales, 2 * f + 1, D, lane, &vr, &vi);
    if (lane == 0) {
        s_r[f] = (ur * sigmoidf_dev(ur)) * vr;
        s_i[f] = (ui * sigmoidf_dev(ui)) * vi;
    }
}
extern "C" __global__ void norm2_w12_swiglu_t1_f32(const float *mr,const float *mi,const float *n2,const void *W,const float *sc,float *sr,float *si,int D,int F,int Fp){norm2_w12_swiglu_t1_impl<0>(mr,mi,n2,W,sc,sr,si,D,F,Fp);}
extern "C" __global__ void norm2_w12_swiglu_t1_f16(const float *mr,const float *mi,const float *n2,const void *W,const float *sc,float *sr,float *si,int D,int F,int Fp){norm2_w12_swiglu_t1_impl<1>(mr,mi,n2,W,sc,sr,si,D,F,Fp);}
extern "C" __global__ void norm2_w12_swiglu_t1_i8 (const float *mr,const float *mi,const float *n2,const void *W,const float *sc,float *sr,float *si,int D,int F,int Fp){norm2_w12_swiglu_t1_impl<2>(mr,mi,n2,W,sc,sr,si,D,F,Fp);}

template<int PREC>
__device__ void w3_res_t1_impl(
    const float *s_r, const float *s_i, const void *W3, const float *scales,
    const float *mid_r, const float *mid_i, float *cur_r, float *cur_i, int D, int F_pad
) {
    __shared__ float ss_r[512], ss_i[512];
    int tid = threadIdx.x;
    for (int i = tid; i < F_pad; i += blockDim.x) { ss_r[i] = s_r[i]; ss_i[i] = s_i[i]; }
    __syncthreads();
    int nw = blockDim.x >> 5, row = blockIdx.x * nw + (tid >> 5), lane = tid & 31;
    if (row >= D) return;
    float or_, oi_;
    cx_dot_t<PREC>(ss_r, ss_i, W3, scales, row, F_pad, lane, &or_, &oi_);
    if (lane == 0) { cur_r[row] = mid_r[row] + or_; cur_i[row] = mid_i[row] + oi_; }
}
extern "C" __global__ void w3_res_t1_f32(const float *sr,const float *si,const void *W,const float *sc,const float *mr,const float *mi,float *cr,float *ci,int D,int Fp){w3_res_t1_impl<0>(sr,si,W,sc,mr,mi,cr,ci,D,Fp);}
extern "C" __global__ void w3_res_t1_f16(const float *sr,const float *si,const void *W,const float *sc,const float *mr,const float *mi,float *cr,float *ci,int D,int Fp){w3_res_t1_impl<1>(sr,si,W,sc,mr,mi,cr,ci,D,Fp);}
extern "C" __global__ void w3_res_t1_i8 (const float *sr,const float *si,const void *W,const float *sc,const float *mr,const float *mi,float *cr,float *ci,int D,int Fp){w3_res_t1_impl<2>(sr,si,W,sc,mr,mi,cr,ci,D,Fp);}

template<int PREC>
__device__ void final_lm_t1_impl(
    const float *cur_r, const float *cur_i, const float *norm_f,
    const void *Wlm, const float *scales, float *logits, int *d_pos, int D
) {
    __shared__ float sf_r[256], sf_i[256], sm[8];
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    float acc = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float r = cur_r[d], im = cur_i[d];
        sf_r[d] = r; sf_i[d] = im; acc += r * r + im * im;
    }
    acc = warp_sum32(acc);
    if (lane == 0) sm[w] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < nw) ? sm[tid] : 0.0f;
        v = warp_sum32(v);
        if (tid == 0) sm[0] = rsqrtf(v / (float)D + EPS);
    }
    __syncthreads();
    float ir = sm[0];
    for (int d = tid; d < D; d += blockDim.x) { float sc = ir * norm_f[d]; sf_r[d] *= sc; sf_i[d] *= sc; }
    __syncthreads();
    int row = blockIdx.x * nw + w;
    if (row < VOCAB) {
        float yr, yi;
        cx_dot_t<PREC>(sf_r, sf_i, Wlm, scales, row, D, lane, &yr, &yi);
        if (lane == 0) logits[row] = yr;
    }
    if (blockIdx.x == 0 && tid == 0) d_pos[0] += 1;
}
extern "C" __global__ void final_lm_t1_f32(const float *cr,const float *ci,const float *nf,const void *W,const float *sc,float *lg,int *dp,int D){final_lm_t1_impl<0>(cr,ci,nf,W,sc,lg,dp,D);}
extern "C" __global__ void final_lm_t1_f16(const float *cr,const float *ci,const float *nf,const void *W,const float *sc,float *lg,int *dp,int D){final_lm_t1_impl<1>(cr,ci,nf,W,sc,lg,dp,D);}
extern "C" __global__ void final_lm_t1_i8 (const float *cr,const float *ci,const float *nf,const void *W,const float *sc,float *lg,int *dp,int D){final_lm_t1_impl<2>(cr,ci,nf,W,sc,lg,dp,D);}

extern "C" __global__ void argmax256_to_tok(const float *logits, int *d_tok) {
    int tid = threadIdx.x;
    float v = logits[tid];
    int idx = tid;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, v, off);
        int oi = __shfl_xor_sync(0xffffffff, idx, off);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    __shared__ float sv[8]; __shared__ int si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = v; si[tid >> 5] = idx; }
    __syncthreads();
    if (tid == 0) {
        float bv = sv[0]; int bi = si[0];
        for (int k = 1; k < 8; k++) if (sv[k] > bv || (sv[k] == bv && si[k] < bi)) { bv = sv[k]; bi = si[k]; }
        d_tok[0] = bi;
    }
}

/* =========================================================================
   2. Zero-Spill Register-Tiled Chunk Kernels (T = 1..64, FP32 / FP16 / INT8)
      Uses T_TILE = 8 scalar register accumulators: reads each weight ONCE
      per 8 tokens with ZERO local memory spill!
   ========================================================================= */
#define T_TILE 8

template<int PREC, int K_STRIDE>
__device__ __forceinline__ void cx_dot8_tile(
    const float sxr[T_TILE][K_STRIDE], const float sxi[T_TILE][K_STRIDE],
    const void *W, const float *scales, int row, int K, int lane, int tn,
    float out_r[T_TILE], float out_i[T_TILE]
) {
    float ar0=0,ar1=0,ar2=0,ar3=0,ar4=0,ar5=0,ar6=0,ar7=0;
    float ai0=0,ai1=0,ai2=0,ai3=0,ai4=0,ai5=0,ai6=0,ai7=0;
    #define ACC_STEP(KK, WR, WI) do { \
        float _wr = (WR), _wi = (WI); \
        float _xr, _xi; \
        _xr=sxr[0][KK]; _xi=sxi[0][KK]; ar0=fmaf(_xr,_wr,fmaf(-_xi,_wi,ar0)); ai0=fmaf(_xr,_wi,fmaf(_xi,_wr,ai0)); \
        if (tn>1) { _xr=sxr[1][KK]; _xi=sxi[1][KK]; ar1=fmaf(_xr,_wr,fmaf(-_xi,_wi,ar1)); ai1=fmaf(_xr,_wi,fmaf(_xi,_wr,ai1)); } \
        if (tn>2) { _xr=sxr[2][KK]; _xi=sxi[2][KK]; ar2=fmaf(_xr,_wr,fmaf(-_xi,_wi,ar2)); ai2=fmaf(_xr,_wi,fmaf(_xi,_wr,ai2)); } \
        if (tn>3) { _xr=sxr[3][KK]; _xi=sxi[3][KK]; ar3=fmaf(_xr,_wr,fmaf(-_xi,_wi,ar3)); ai3=fmaf(_xr,_wi,fmaf(_xi,_wr,ai3)); } \
        if (tn>4) { _xr=sxr[4][KK]; _xi=sxi[4][KK]; ar4=fmaf(_xr,_wr,fmaf(-_xi,_wi,ar4)); ai4=fmaf(_xr,_wi,fmaf(_xi,_wr,ai4)); } \
        if (tn>5) { _xr=sxr[5][KK]; _xi=sxi[5][KK]; ar5=fmaf(_xr,_wr,fmaf(-_xi,_wi,ar5)); ai5=fmaf(_xr,_wi,fmaf(_xi,_wr,ai5)); } \
        if (tn>6) { _xr=sxr[6][KK]; _xi=sxi[6][KK]; ar6=fmaf(_xr,_wr,fmaf(-_xi,_wi,ar6)); ai6=fmaf(_xr,_wi,fmaf(_xi,_wr,ai6)); } \
        if (tn>7) { _xr=sxr[7][KK]; _xi=sxi[7][KK]; ar7=fmaf(_xr,_wr,fmaf(-_xi,_wi,ar7)); ai7=fmaf(_xr,_wi,fmaf(_xi,_wr,ai7)); } \
    } while (0)

    if (PREC == 0) {
        const float4 *W4 = (const float4 *)((const float2 *)W + row * K);
        int k2 = K >> 1;
        for (int i = lane; i < k2; i += 32) {
            float4 w = W4[i];
            int k = i << 1;
            ACC_STEP(k,     w.x, w.y);
            ACC_STEP(k + 1, w.z, w.w);
        }
    } else if (PREC == 1) {
        const uint4 *W4 = (const uint4 *)((const unsigned int *)W + row * K);
        int k4 = K >> 2;
        for (int i = lane; i < k4; i += 32) {
            uint4 p = W4[i];
            int k = i << 2;
            float wr, wi;
            unpack_u32_f16(p.x, &wr, &wi); ACC_STEP(k,     wr, wi);
            unpack_u32_f16(p.y, &wr, &wi); ACC_STEP(k + 1, wr, wi);
            unpack_u32_f16(p.z, &wr, &wi); ACC_STEP(k + 2, wr, wi);
            unpack_u32_f16(p.w, &wr, &wi); ACC_STEP(k + 3, wr, wi);
        }
    } else {
        const uint4 *W8 = (const uint4 *)((const signed char *)W + row * K * 2);
        int k8 = K >> 3;
        for (int i = lane; i < k8; i += 32) {
            uint4 p = W8[i];
            int k = i << 3;
            unsigned int u;
            u = p.x; ACC_STEP(k,   (float)(signed char)(u&255), (float)(signed char)((u>>8)&255));
                     ACC_STEP(k+1, (float)(signed char)((u>>16)&255), (float)(signed char)((u>>24)&255));
            u = p.y; ACC_STEP(k+2, (float)(signed char)(u&255), (float)(signed char)((u>>8)&255));
                     ACC_STEP(k+3, (float)(signed char)((u>>16)&255), (float)(signed char)((u>>24)&255));
            u = p.z; ACC_STEP(k+4, (float)(signed char)(u&255), (float)(signed char)((u>>8)&255));
                     ACC_STEP(k+5, (float)(signed char)((u>>16)&255), (float)(signed char)((u>>24)&255));
            u = p.w; ACC_STEP(k+6, (float)(signed char)(u&255), (float)(signed char)((u>>8)&255));
                     ACC_STEP(k+7, (float)(signed char)((u>>16)&255), (float)(signed char)((u>>24)&255));
        }
    }
    #undef ACC_STEP
    float sc = (PREC == 2) ? scales[row] : 1.0f;
    out_r[0]=warp_sum32(ar0)*sc; out_i[0]=warp_sum32(ai0)*sc;
    if (tn>1){out_r[1]=warp_sum32(ar1)*sc; out_i[1]=warp_sum32(ai1)*sc;}
    if (tn>2){out_r[2]=warp_sum32(ar2)*sc; out_i[2]=warp_sum32(ai2)*sc;}
    if (tn>3){out_r[3]=warp_sum32(ar3)*sc; out_i[3]=warp_sum32(ai3)*sc;}
    if (tn>4){out_r[4]=warp_sum32(ar4)*sc; out_i[4]=warp_sum32(ai4)*sc;}
    if (tn>5){out_r[5]=warp_sum32(ar5)*sc; out_i[5]=warp_sum32(ai5)*sc;}
    if (tn>6){out_r[6]=warp_sum32(ar6)*sc; out_i[6]=warp_sum32(ai6)*sc;}
    if (tn>7){out_r[7]=warp_sum32(ar7)*sc; out_i[7]=warp_sum32(ai7)*sc;}
}

extern "C" __global__ void embed_norm1_chunk(
    const int *tokens, const float *er, const float *ei, const float *norm1,
    float *cur_r, float *cur_i, float *n1_r, float *n1_i, int T, int D
) {
    int t = blockIdx.x, d = threadIdx.x;
    if (t >= T || d >= D) return;
    int tok = tokens[t];
    float xr = er[tok * D + d], xi = ei[tok * D + d];
    cur_r[t * D + d] = xr; cur_i[t * D + d] = xi;
    __shared__ float sm[8];
    float s = warp_sum32(xr * xr + xi * xi);
    if ((d & 31) == 0) sm[d >> 5] = s;
    __syncthreads();
    if (d < 32) {
        float v = (d < (D >> 5)) ? sm[d] : 0.0f;
        v = warp_sum32(v);
        if (d == 0) sm[0] = rsqrtf(v / (float)D + EPS);
    }
    __syncthreads();
    float sc = sm[0] * norm1[d];
    n1_r[t * D + d] = xr * sc; n1_i[t * D + d] = xi * sc;
}

extern "C" __global__ void norm1_chunk(
    const float *cur_r, const float *cur_i, const float *norm1,
    float *n1_r, float *n1_i, int T, int D
) {
    int t = blockIdx.x, d = threadIdx.x;
    if (t >= T || d >= D) return;
    float xr = cur_r[t * D + d], xi = cur_i[t * D + d];
    __shared__ float sm[8];
    float s = warp_sum32(xr * xr + xi * xi);
    if ((d & 31) == 0) sm[d >> 5] = s;
    __syncthreads();
    if (d < 32) {
        float v = (d < (D >> 5)) ? sm[d] : 0.0f;
        v = warp_sum32(v);
        if (d == 0) sm[0] = rsqrtf(v / (float)D + EPS);
    }
    __syncthreads();
    float sc = sm[0] * norm1[d];
    n1_r[t * D + d] = xr * sc; n1_i[t * D + d] = xi * sc;
}

extern "C" __global__ void conv8_chunk(
    const float *n1_r, const float *n1_i,
    const float *cr, const float *ci,
    float *ring_r, float *ring_i,
    float *m1_r, float *m1_i,
    float *ckpt_r, float *ckpt_i, int save_ckpt, int restore_slot, int t_start,
    int T, int D, const int *d_pos, int write_out
) {
    int d = threadIdx.x;
    if (d >= D) return;
    int pos0 = d_pos[0];
    float wr[8], wi[8], rr[8], ri[8];
    const float *src_r = (restore_slot >= 0) ? (ckpt_r + (size_t)restore_slot * 8 * D) : ring_r;
    const float *src_i = (restore_slot >= 0) ? (ckpt_i + (size_t)restore_slot * 8 * D) : ring_i;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        rr[k] = src_r[k * D + d]; ri[k] = src_i[k * D + d];
        if (write_out) { wr[k] = cr[d * 8 + k]; wi[k] = ci[d * 8 + k]; }
    }
    for (int t = t_start; t < T; t++) {
        if (save_ckpt && (t & 3) == 0) {
            size_t co = (size_t)(t >> 2) * 8 * D;
            #pragma unroll
            for (int k = 0; k < 8; k++) { ckpt_r[co + k * D + d] = rr[k]; ckpt_i[co + k * D + d] = ri[k]; }
        }
        int gpos = pos0 + t, slot = gpos & 7;
        rr[slot] = n1_r[t * D + d]; ri[slot] = n1_i[t * D + d];
        if (write_out) {
            float ar = 0.0f, ai = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                if (gpos >= k) {
                    int sl = (gpos - k) & 7;
                    ar = fmaf(wr[k], rr[sl], fmaf(-wi[k], ri[sl], ar));
                    ai = fmaf(wr[k], ri[sl], fmaf( wi[k], rr[sl], ai));
                }
            }
            m1_r[t * D + d] = ar; m1_i[t * D + d] = ai;
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) { ring_r[k * D + d] = rr[k]; ring_i[k * D + d] = ri[k]; }
}

/* Grid: ((3*D+H+3)/4, (T+7)/8) — parallelizes across BOTH rows AND 8-token tiles! */
template<int PREC>
__device__ void qkv_ctrl_chunk_impl(
    const float *m1_r, const float *m1_i,
    const void *Wqkv, const float *scales, const float *ctrl_b,
    const float *v0_r, const float *v0_i, const float *vlam,
    float *qr, float *qi, float *kr, float *ki, float *vr, float *vi,
    float *v0_out_r, float *v0_out_i, float *ctrl_out,
    int T, int D, int H, int layer_idx
) {
    __shared__ float sxr[T_TILE][256], sxi[T_TILE][256];
    int tid = threadIdx.x, nw = blockDim.x >> 5, w = tid >> 5, lane = tid & 31;
    int t0 = blockIdx.y * T_TILE;
    int tn = min(T_TILE, T - t0);
    if (tn <= 0) return;
    for (int idx = tid; idx < tn * D; idx += blockDim.x) {
        int lt = idx / D, ld = idx - lt * D;
        sxr[lt][ld] = m1_r[(t0 + lt) * D + ld];
        sxi[lt][ld] = m1_i[(t0 + lt) * D + ld];
    }
    __syncthreads();
    int row = blockIdx.x * nw + w;
    if (row >= 3 * D + H) return;
    float yr[T_TILE], yi[T_TILE];
    cx_dot8_tile<PREC, 256>(sxr, sxi, Wqkv, scales, row, D, lane, tn, yr, yi);
    if (lane == 0) {
        float lam = (layer_idx > 0) ? vlam[0] : 0.0f, oml = 1.0f - lam;
        for (int lt = 0; lt < tn; lt++) {
            int t = t0 + lt;
            if (row < D) { qr[t * D + row] = yr[lt]; qi[t * D + row] = yi[lt]; }
            else if (row < 2 * D) { int c = row - D; kr[t * D + c] = yr[lt]; ki[t * D + c] = yi[lt]; }
            else if (row < 3 * D) {
                int c = row - 2 * D, off = t * D + c;
                if (layer_idx == 0) { v0_out_r[off] = yr[lt]; v0_out_i[off] = yi[lt]; vr[off] = yr[lt]; vi[off] = yi[lt]; }
                else { vr[off] = oml * yr[lt] + lam * v0_r[off]; vi[off] = oml * yi[lt] + lam * v0_i[off]; }
            } else {
                int h = row - 3 * D;
                ctrl_out[t * H + h] = sigmoidf_dev(yr[lt] + ctrl_b[h]);
            }
        }
    }
}
extern "C" __global__ void qkv_ctrl_chunk_f32(const float *a,const float *b,const void *W,const float *sc,const float *cb,const float *v0r,const float *v0i,const float *vl,float *qr,float *qi,float *kr,float *ki,float *vr,float *vi,float *v0or,float *v0oi,float *co,int T,int D,int H,int l){qkv_ctrl_chunk_impl<0>(a,b,W,sc,cb,v0r,v0i,vl,qr,qi,kr,ki,vr,vi,v0or,v0oi,co,T,D,H,l);}
extern "C" __global__ void qkv_ctrl_chunk_f16(const float *a,const float *b,const void *W,const float *sc,const float *cb,const float *v0r,const float *v0i,const float *vl,float *qr,float *qi,float *kr,float *ki,float *vr,float *vi,float *v0or,float *v0oi,float *co,int T,int D,int H,int l){qkv_ctrl_chunk_impl<1>(a,b,W,sc,cb,v0r,v0i,vl,qr,qi,kr,ki,vr,vi,v0or,v0oi,co,T,D,H,l);}
extern "C" __global__ void qkv_ctrl_chunk_i8 (const float *a,const float *b,const void *W,const float *sc,const float *cb,const float *v0r,const float *v0i,const float *vl,float *qr,float *qi,float *kr,float *ki,float *vr,float *vi,float *v0or,float *v0oi,float *co,int T,int D,int H,int l){qkv_ctrl_chunk_impl<2>(a,b,W,sc,cb,v0r,v0i,vl,qr,qi,kr,ki,vr,vi,v0or,v0oi,co,T,D,H,l);}

extern "C" __global__ void prep_qkv_heads_chunk(
    const float *qr, const float *qi, const float *kr, const float *ki, const float *vr, const float *vi,
    const float *qsh_half, const float *ksh_half,
    const float *phr, const float *phi, const float *geo_g, const float *loc_omega,
    float *qnr, float *qni, float *knr, float *kni, float *vnr, float *vni,
    float *psir, float *psii, float *qrot_r, float *qrot_i, float *krot_r, float *krot_i,
    int T, int H, const int *d_pos
) {
    int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (t >= T || h >= H || d >= DH32) return;
    int pos0 = d_pos[0], D = H * DH32, hoff = h * DH32 + d, off = t * D + hoff;
    float xr = qr[off], xi = qi[off];
    float inv1 = rsqrtf(warp_sum32(xr * xr + xi * xi) + EPS);
    float zr = xr * inv1, zi = xi * inv1;
    float wq = __powf(zr * zr + zi * zi + SHARP_EPS, qsh_half[h]);
    float ur = wq * zr, ui = wq * zi;
    float inv2 = rsqrtf(warp_sum32(ur * ur + ui * ui) + EPS);
    float q_r = ur * inv2, q_i = ui * inv2;
    qnr[off] = q_r; qni[off] = q_i;

    float p_r = phr[hoff], p_i = phi[hoff], g = geo_g[h];
    float dp = dot64(p_r, p_i, q_r, q_i);
    float dr = q_r - dp * p_r, di = q_i - dp * p_i;
    float r = sqrtf(dot64(dr, di, dr, di) + 1e-7f);
    float th_g = g * r, sng, csg;
    __sincosf(th_g, &sng, &csg);
    float sc = (th_g < 1e-3f) ? (1.0f - th_g * th_g * (1.0f / 6.0f)) : (sng / th_g);
    psir[off] = csg * p_r + g * sc * dr;
    psii[off] = csg * p_i + g * sc * di;

    xr = kr[off]; xi = ki[off];
    inv1 = rsqrtf(warp_sum32(xr * xr + xi * xi) + EPS);
    zr = xr * inv1; zi = xi * inv1;
    float wk = __powf(zr * zr + zi * zi + SHARP_EPS, ksh_half[h]);
    ur = wk * zr; ui = wk * zi;
    inv2 = rsqrtf(warp_sum32(ur * ur + ui * ui) + EPS);
    float k_r = ur * inv2, k_i = ui * inv2;
    knr[off] = k_r; kni[off] = k_i;

    float th = loc_omega[hoff] * (float)(pos0 + t), sn, cs;
    __sincosf(th, &sn, &cs);
    qrot_r[off] = cs * q_r + sn * q_i; qrot_i[off] = cs * q_i - sn * q_r;
    krot_r[off] = cs * k_r + sn * k_i; krot_i[off] = cs * k_i - sn * k_r;

    xr = vr[off]; xi = vi[off];
    inv1 = rsqrtf(warp_sum32(xr * xr + xi * xi) + EPS);
    vnr[off] = xr * inv1; vni[off] = xi * inv1;
}

/* =========================================================================
   Single-Grid 3-Compartment Chunk Kernel (Comp 0 Ortho, Comp 1 EMA, Comp 2 Holo)
   2-stream CUDA Graph partner to Local: split live ranges in Holo (zk dies
   before zq is born) + algebraic Cayley64 -> 0 local spills, peak 1-grid overlap!
   ========================================================================= */
template<int WRITE_OUT>
__device__ void recur_3comp_chunk_impl(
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
    const float *K_init, const float *raw_c, const float *rv_pre, const float *c_gain,
    const float *shr_pre, const float *shi_pre, const float *holo_gain,
    float *holo_state,
    float *yc0_r, float *yc0_i, float *yc1_r, float *yc1_i, float *yc2_r, float *yc2_i,
    float *ckpt_ortho_mr, float *ckpt_ortho_mi,
    float *ckpt_ema_rr, float *ckpt_ema_ri, float *ckpt_holo,
    int save_ckpt, int restore_slot, int t_start,
    int T, int H, const int *d_pos
) {
    int comp = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, c = tx & 31;
    int pos0 = d_pos[0], D = H * DH32;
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
                if (WRITE_OUT) { sqr[tx] = psir[off]; sqi[tx] = psii[off]; }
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
                if (WRITE_OUT) {
                    float sum_r = warp_sum32(mr[k]*sqr[c]-mi[k]*sqi[c]), sum_i = warp_sum32(mr[k]*sqi[c]+mi[k]*sqr[c]);
                    if (c == 0) { int yoff = t*D+h*DH32+r; yc0_r[yoff] = sum_r; yc0_i[yoff] = sum_i; }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) { int r = w + k * 8; ortho_mr[mbase+r*DH32+c] = mr[k]; ortho_mi[mbase+r*DH32+c] = mi[k]; }
    } else if (comp == 1) {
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
                if (WRITE_OUT) { sqr[tx] = qnr[off]; sqi[tx] = qni[off]; }
                svr[tx] = vnr[off]; svi[tx] = vni[off];
            }
            __syncthreads();
            rr = (1.0f-alpha)*rr + alpha*svr[c]; ri = (1.0f-alpha)*ri + alpha*svi[c];
            if (WRITE_OUT) {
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
    } else {
        if (w != 0) return;
        int d = c;
        size_t hstride = (size_t)H * 128;
        int h64 = h * 64, hoff = h * DH32 + d, sbase = h * 128;
        float zr[EMA_M], zi[EMA_M];
        #pragma unroll
        for (int a = 0; a < EMA_M; a++) {
            int zoff = (h * EMA_M + a) * DH32 + d;
            zr[a] = zhr[zoff]; zi[a] = zhi[zoff];
        }
        float rc0 = raw_c[h64+d], rc1 = raw_c[h64+32+d];
        float rv0 = rv_pre[h64+d], rv1 = rv_pre[h64+32+d];
        float kg = c_gain[h], shr = shr_pre[hoff], shi = shi_pre[hoff], gn = holo_gain[h];
        float mr, mi, k0, k1;
        if (restore_slot >= 0) {
            const float *sh = ckpt_holo + (size_t)restore_slot * hstride + (size_t)sbase;
            mr = sh[d]; mi = sh[32+d]; k0 = sh[64+d]; k1 = sh[96+d];
        } else if (pos0 == 0) {
            mr = shr; mi = shi; k0 = K_init[h64+d]; k1 = K_init[h64+32+d];
        } else {
            mr = holo_state[sbase+d]; mi = holo_state[sbase+32+d];
            k0 = holo_state[sbase+64+d]; k1 = holo_state[sbase+96+d];
        }
        __shared__ float sK[64], s_zk[EMA_M], s_zv[EMA_M];
        int a0 = d >> 3, b0 = d & 7, a1 = (d + 32) >> 3, b1 = (d + 32) & 7;
        for (int t = t_start; t < T; t++) {
            if (save_ckpt && (t & 3) == 0) {
                float *dh = ckpt_holo + (size_t)(t >> 2) * hstride + (size_t)sbase;
                dh[d]=mr; dh[32+d]=mi; dh[64+d]=k0; dh[96+d]=k1;
            }
            int off = t * D + hoff;
            float k_r = knr[off], k_i = kni[off], v_r = vnr[off], v_i = vni[off];
            float zk[EMA_M], zv[EMA_M];
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) {
                zk[a] = dot64(zr[a], zi[a], k_r, k_i);
                zv[a] = dot64(zr[a], zi[a], v_r, v_i);
            }
            if (d == 0) {
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) { s_zk[a] = zk[a]; s_zv[a] = zv[a]; }
            }
            __syncwarp();
            float ct0 = sigmoidf_dev(rc0 + kg*s_zk[a0]*s_zv[b0]);
            float ct1 = sigmoidf_dev(rc1 + kg*s_zk[a1]*s_zv[b1]);
            float rg0, rg1; bessel_RG_eval(k0,&rg0); bessel_RG_eval(k1,&rg1);
            k0 += BESSEL_ETA_DYN*(ct0*rg0 - 2.0f*k0/rv0);
            k1 += BESSEL_ETA_DYN*(ct1*rg1 - 2.0f*k1/rv1);
            sK[d]=k0; sK[d+32]=k1;
            __syncwarp();
            float Hrr=0, Hri=0;
            #pragma unroll
            for (int bb=0; bb<EMA_M; bb++) {
                float cb=0;
                #pragma unroll
                for (int a=0; a<EMA_M; a++) cb += sK[a*EMA_M+bb]*zk[a];
                Hrr+=cb*zr[bb]; Hri+=cb*zi[bb];
            }
            float Htr, Hti; proj64(k_r,k_i,Hrr,Hri,&Htr,&Hti);
            float ht2 = dot64(Htr,Hti,Htr,Hti);
            float Hn = sqrtf(ht2 + 1e-7f), invHn = 1.0f / Hn;
            float Hhr=Htr*invHn, Hhi=Hti*invHn, tau=Hn/(1.0f+Hn);
            float kpr,kpi,vpr,vpi,spr_p,spi_p,atr,ati,btr,bti,nmr,nmi;
            proj64(Hhr,Hhi,k_r,k_i,&kpr,&kpi); proj64(Hhr,Hhi,v_r,v_i,&vpr,&vpi); proj64(Hhr,Hhi,shr,shi,&spr_p,&spi_p);
            cayley64_fwd_pair_a(kpr,kpi,vpr,vpi,spr_p,spi_p,&atr,&ati,&btr,&bti);
            cayley64_fwd(atr,ati,btr,bti,tau,mr,mi,&nmr,&nmi);
            mr=nmr; mi=nmi;
            if (WRITE_OUT) {
                float q_r = qnr[off], q_i = qni[off];
                float zq[EMA_M];
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) zq[a] = dot64(zr[a], zi[a], q_r, q_i);
                float Frr=0, Fri=0;
                #pragma unroll
                for (int bb=0; bb<EMA_M; bb++) {
                    float fb=0;
                    #pragma unroll
                    for (int a=0; a<EMA_M; a++) fb += sK[a*EMA_M+bb]*zq[a];
                    Frr+=fb*zr[bb]; Fri+=fb*zi[bb];
                }
                float Fqr,Fqi,dispr,dispi,yhr,yhi;
                proj64(q_r,q_i,Frr,Fri,&Fqr,&Fqi);
                float fq2 = dot64(Fqr,Fqi,Fqr,Fqi);
                float invFn = rsqrtf(fq2 + 1e-7f);
                proj64(q_r,q_i,mr-shr,mi-shi,&dispr,&dispi);
                cayley64_fwd_readout(Fqr,Fqi,fq2,invFn,dispr,dispi,&yhr,&yhi);
                yc2_r[off]=gn*yhr; yc2_i[off]=gn*yhi;
            }
        }
        holo_state[sbase+d]=mr; holo_state[sbase+32+d]=mi;
        holo_state[sbase+64+d]=k0; holo_state[sbase+96+d]=k1;
    }
}

extern "C" __global__ void recur_3comp_chunk_w1(
    const float *psir,const float *psii,const float *qnr,const float *qni,const float *knr,const float *kni,
    const float *vnr,const float *vni,const float *ctrl_sig,const float *Rr,const float *Ri,int use_rotor,
    float *ortho_mr,float *ortho_mi,const float *zhr,const float *zhi,const float *ema_alpha,const float *ema_beta,
    const float *ema_gain,float *ema_rr,float *ema_ri,const float *K_init,const float *raw_c,const float *rv_pre,
    const float *c_gain,const float *shr_pre,const float *shi_pre,const float *holo_gain,float *holo_state,
    float *yc0_r,float *yc0_i,float *yc1_r,float *yc1_i,float *yc2_r,float *yc2_i,
    float *ckpt_ortho_mr,float *ckpt_ortho_mi,float *ckpt_ema_rr,float *ckpt_ema_ri,float *ckpt_holo,
    int save_ckpt,int restore_slot,int t_start,int T,int H,const int *d_pos
) {
    recur_3comp_chunk_impl<1>(psir,psii,qnr,qni,knr,kni,vnr,vni,ctrl_sig,Rr,Ri,use_rotor,ortho_mr,ortho_mi,
        zhr,zhi,ema_alpha,ema_beta,ema_gain,ema_rr,ema_ri,K_init,raw_c,rv_pre,c_gain,shr_pre,shi_pre,holo_gain,
        holo_state,yc0_r,yc0_i,yc1_r,yc1_i,yc2_r,yc2_i,ckpt_ortho_mr,ckpt_ortho_mi,ckpt_ema_rr,ckpt_ema_ri,
        ckpt_holo,save_ckpt,restore_slot,t_start,T,H,d_pos);
}

extern "C" __global__ void recur_3comp_chunk_w0(
    const float *psir,const float *psii,const float *qnr,const float *qni,const float *knr,const float *kni,
    const float *vnr,const float *vni,const float *ctrl_sig,const float *Rr,const float *Ri,int use_rotor,
    float *ortho_mr,float *ortho_mi,const float *zhr,const float *zhi,const float *ema_alpha,const float *ema_beta,
    const float *ema_gain,float *ema_rr,float *ema_ri,const float *K_init,const float *raw_c,const float *rv_pre,
    const float *c_gain,const float *shr_pre,const float *shi_pre,const float *holo_gain,float *holo_state,
    float *yc0_r,float *yc0_i,float *yc1_r,float *yc1_i,float *yc2_r,float *yc2_i,
    float *ckpt_ortho_mr,float *ckpt_ortho_mi,float *ckpt_ema_rr,float *ckpt_ema_ri,float *ckpt_holo,
    int save_ckpt,int restore_slot,int t_start,int T,int H,const int *d_pos
) {
    recur_3comp_chunk_impl<0>(psir,psii,qnr,qni,knr,kni,vnr,vni,ctrl_sig,Rr,Ri,use_rotor,ortho_mr,ortho_mi,
        zhr,zhi,ema_alpha,ema_beta,ema_gain,ema_rr,ema_ri,K_init,raw_c,rv_pre,c_gain,shr_pre,shi_pre,holo_gain,
        holo_state,yc0_r,yc0_i,yc1_r,yc1_i,yc2_r,yc2_i,ckpt_ortho_mr,ckpt_ortho_mi,ckpt_ema_rr,ckpt_ema_ri,
        ckpt_holo,save_ckpt,restore_slot,t_start,T,H,d_pos);
}

/* Specialized 2-comp chunk kernel (Ortho + EMA ONLY -> <=48 regs, 16 blocks <= 20 SMs!) */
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

/* Dedicated 1-warp-per-head Holo-64 chunk kernel (grid=(H), block=32):
   Split live ranges (zk dies before zq is born), zero local spills, algebraic Cayley64! */
template<int WRITE_OUT>
__device__ void holo_fast_chunk_impl(
    const float *qnr, const float *qni,
    const float *knr, const float *kni,
    const float *vnr, const float *vni,
    const float *zhr, const float *zhi,
    const float *K_init, const float *raw_c, const float *rv_pre, const float *c_gain,
    const float *shr_pre, const float *shi_pre, const float *holo_gain,
    float *holo_state,
    float *yc2_r, float *yc2_i,
    float *ckpt_holo,
    int save_ckpt, int restore_slot, int t_start,
    int T, int H, const int *d_pos
) {
    int h = blockIdx.x, d = threadIdx.x;
    int pos0 = d_pos[0], D = H * DH32;
    size_t hstride = (size_t)H * 128;
    int h64 = h * 64, hoff = h * DH32 + d, sbase = h * 128;
    float zr[EMA_M], zi[EMA_M];
    #pragma unroll
    for (int a = 0; a < EMA_M; a++) {
        int zoff = (h * EMA_M + a) * DH32 + d;
        zr[a] = zhr[zoff]; zi[a] = zhi[zoff];
    }
    float rc0 = raw_c[h64+d], rc1 = raw_c[h64+32+d];
    float rv0 = rv_pre[h64+d], rv1 = rv_pre[h64+32+d];
    float kg = c_gain[h], shr = shr_pre[hoff], shi = shi_pre[hoff], gn = holo_gain[h];
    float mr, mi, k0, k1;
    if (restore_slot >= 0) {
        const float *sh = ckpt_holo + (size_t)restore_slot * hstride + (size_t)sbase;
        mr = sh[d]; mi = sh[32+d]; k0 = sh[64+d]; k1 = sh[96+d];
    } else if (pos0 == 0) {
        mr = shr; mi = shi; k0 = K_init[h64+d]; k1 = K_init[h64+32+d];
    } else {
        mr = holo_state[sbase+d]; mi = holo_state[sbase+32+d];
        k0 = holo_state[sbase+64+d]; k1 = holo_state[sbase+96+d];
    }
    __shared__ float sK[64], s_zk[EMA_M], s_zv[EMA_M];
    int a0 = d >> 3, b0 = d & 7, a1 = (d + 32) >> 3, b1 = (d + 32) & 7;
    for (int t = t_start; t < T; t++) {
        if (save_ckpt && (t & 3) == 0) {
            float *dh = ckpt_holo + (size_t)(t >> 2) * hstride + (size_t)sbase;
            dh[d]=mr; dh[32+d]=mi; dh[64+d]=k0; dh[96+d]=k1;
        }
        int off = t * D + hoff;
        float k_r = knr[off], k_i = kni[off], v_r = vnr[off], v_i = vni[off];
        float zk[EMA_M], zv[EMA_M];
        #pragma unroll
        for (int a = 0; a < EMA_M; a++) {
            zk[a] = dot64(zr[a], zi[a], k_r, k_i);
            zv[a] = dot64(zr[a], zi[a], v_r, v_i);
        }
        if (d == 0) {
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) { s_zk[a] = zk[a]; s_zv[a] = zv[a]; }
        }
        __syncwarp();
        float ct0 = sigmoidf_dev(rc0 + kg*s_zk[a0]*s_zv[b0]);
        float ct1 = sigmoidf_dev(rc1 + kg*s_zk[a1]*s_zv[b1]);
        float rg0, rg1; bessel_RG_eval(k0,&rg0); bessel_RG_eval(k1,&rg1);
        k0 += BESSEL_ETA_DYN*(ct0*rg0 - 2.0f*k0/rv0);
        k1 += BESSEL_ETA_DYN*(ct1*rg1 - 2.0f*k1/rv1);
        sK[d]=k0; sK[d+32]=k1;
        __syncwarp();
        float Hrr=0, Hri=0;
        #pragma unroll
        for (int bb=0; bb<EMA_M; bb++) {
            float cb=0;
            #pragma unroll
            for (int a=0; a<EMA_M; a++) cb += sK[a*EMA_M+bb]*zk[a];
            Hrr+=cb*zr[bb]; Hri+=cb*zi[bb];
        }
        float Htr, Hti; proj64(k_r,k_i,Hrr,Hri,&Htr,&Hti);
        float ht2 = dot64(Htr,Hti,Htr,Hti);
        float Hn = sqrtf(ht2 + 1e-7f), invHn = 1.0f / Hn;
        float Hhr=Htr*invHn, Hhi=Hti*invHn, tau=Hn/(1.0f+Hn);
        float kpr,kpi,vpr,vpi,spr_p,spi_p,atr,ati,btr,bti,nmr,nmi;
        proj64(Hhr,Hhi,k_r,k_i,&kpr,&kpi); proj64(Hhr,Hhi,v_r,v_i,&vpr,&vpi); proj64(Hhr,Hhi,shr,shi,&spr_p,&spi_p);
        cayley64_fwd_pair_a(kpr,kpi,vpr,vpi,spr_p,spi_p,&atr,&ati,&btr,&bti);
        cayley64_fwd(atr,ati,btr,bti,tau,mr,mi,&nmr,&nmi);
        mr=nmr; mi=nmi;
        if (WRITE_OUT) {
            float q_r = qnr[off], q_i = qni[off];
            float zq[EMA_M];
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) zq[a] = dot64(zr[a], zi[a], q_r, q_i);
            float Frr=0, Fri=0;
            #pragma unroll
            for (int bb=0; bb<EMA_M; bb++) {
                float fb=0;
                #pragma unroll
                for (int a=0; a<EMA_M; a++) fb += sK[a*EMA_M+bb]*zq[a];
                Frr+=fb*zr[bb]; Fri+=fb*zi[bb];
            }
            float Fqr,Fqi,dispr,dispi,yhr,yhi;
            proj64(q_r,q_i,Frr,Fri,&Fqr,&Fqi);
            float fq2 = dot64(Fqr,Fqi,Fqr,Fqi);
            float invFn = rsqrtf(fq2 + 1e-7f);
            proj64(q_r,q_i,mr-shr,mi-shi,&dispr,&dispi);
            cayley64_fwd_readout(Fqr,Fqi,fq2,invFn,dispr,dispi,&yhr,&yhi);
            yc2_r[off]=gn*yhr; yc2_i[off]=gn*yhi;
        }
    }
    holo_state[sbase+d]=mr; holo_state[sbase+32+d]=mi;
    holo_state[sbase+64+d]=k0; holo_state[sbase+96+d]=k1;
}

extern "C" __global__ void holo_fast_chunk(
    const float *qnr, const float *qni, const float *knr, const float *kni, const float *vnr, const float *vni,
    const float *zhr, const float *zhi, const float *K_init, const float *raw_c, const float *rv_pre,
    const float *c_gain, const float *shr_pre, const float *shi_pre, const float *holo_gain,
    float *holo_state, float *yc2_r, float *yc2_i, float *ckpt_holo,
    int save_ckpt, int restore_slot, int t_start, int T, int H, const int *d_pos, int write_out
) {
    if (write_out) holo_fast_chunk_impl<1>(qnr,qni,knr,kni,vnr,vni,zhr,zhi,K_init,raw_c,rv_pre,c_gain,shr_pre,shi_pre,holo_gain,holo_state,yc2_r,yc2_i,ckpt_holo,save_ckpt,restore_slot,t_start,T,H,d_pos);
    else           holo_fast_chunk_impl<0>(qnr,qni,knr,kni,vnr,vni,zhr,zhi,K_init,raw_c,rv_pre,c_gain,shr_pre,shi_pre,holo_gain,holo_state,yc2_r,yc2_i,ckpt_holo,save_ckpt,restore_slot,t_start,T,H,d_pos);
}

/* Split-age Local W=256 (grid=(T, H), block=256): optimal for T <= 16 (32 ages/warp!) */
template<int KV_FP16>
__device__ void local_chunk_ro_split_impl(
    const float *qrot_r, const float *qrot_i,
    const float *krot_r, const float *krot_i,
    const float *vnr,    const float *vni,
    const float *loc_beta, const float *loc_gamma, const float *loc_gain,
    const void *loc_kv,
    float *yc3_r, float *yc3_i,
    int T, int H, const int *d_pos
) {
    int t = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, d = tx & 31;
    if (t >= T || h >= H) return;
    int pos0 = d_pos[0], D = H * DH32, gpos = pos0 + t;
    int off = t * D + h * DH32 + d, hbase = h * LOC_W * DH32 + d;
    float beta = loc_beta[h], gamma = loc_gamma[h], gn = loc_gain[h];
    float qrr = qrot_r[off], qri = qrot_i[off];
    int n = (gpos + 1 < LOC_W) ? (gpos + 1) : LOC_W;
    float peak = -1e30f, z = 0.0f, ar = 0.0f, ai = 0.0f;
    for (int age = w; age < n; age += 8) {
        float kr_v, ki_v, vr_v, vi_v;
        if (age <= t) {
            int k = off - age * D;
            kr_v = krot_r[k]; ki_v = krot_i[k]; vr_v = vnr[k]; vi_v = vni[k];
        } else {
            int joff = hbase + ((gpos - age) & (LOC_W - 1)) * DH32;
            if (KV_FP16) {
                uint2 p = ((const uint2 *)loc_kv)[joff];
                unpack_u32_f16(p.x, &kr_v, &ki_v); unpack_u32_f16(p.y, &vr_v, &vi_v);
            } else {
                float4 v = ((const float4 *)loc_kv)[joff];
                kr_v = v.x; ki_v = v.y; vr_v = v.z; vi_v = v.w;
            }
        }
        float dot = warp_sum32(qrr * kr_v + qri * ki_v);
        float sc = beta * dot - gamma * (float)age;
        float next = fmaxf(peak, sc);
        float prev = __expf(peak - next), cur = __expf(sc - next);
        z = z * prev + cur;
        ar = fmaf(cur, vr_v, ar * prev); ai = fmaf(cur, vi_v, ai * prev);
        peak = next;
    }
    __shared__ float sp[8], sz[8], sar[8][DH32], sai[8][DH32];
    if (d == 0) { sp[w] = peak; sz[w] = z; }
    sar[w][d] = ar; sai[w][d] = ai;
    __syncthreads();
    if (w == 0) {
        float gp = -1e30f, gz = 0.0f, gar = 0.0f, gai = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            if (sz[k] > 0.0f) {
                float next = fmaxf(gp, sp[k]);
                float p0 = __expf(gp - next), p1 = __expf(sp[k] - next);
                gz = gz * p0 + sz[k] * p1;
                gar = gar * p0 + sar[k][d] * p1;
                gai = gai * p0 + sai[k][d] * p1;
                gp = next;
            }
        }
        float inv = gn / gz;
        yc3_r[off] = gar * inv; yc3_i[off] = gai * inv;
    }
}
extern "C" __global__ void local_chunk_ro_split_f32(const float *qr,const float *qi,const float *kr,const float *ki,const float *vr,const float *vi,const float *b,const float *g,const float *gn,const void *kv,float *yr,float *yi,int T,int H,const int *dp){local_chunk_ro_split_impl<0>(qr,qi,kr,ki,vr,vi,b,g,gn,kv,yr,yi,T,H,dp);}
extern "C" __global__ void local_chunk_ro_split_f16(const float *qr,const float *qi,const float *kr,const float *ki,const float *vr,const float *vi,const float *b,const float *g,const float *gn,const void *kv,float *yr,float *yi,int T,int H,const int *dp){local_chunk_ro_split_impl<1>(qr,qi,kr,ki,vr,vi,b,g,gn,kv,yr,yi,T,H,dp);}

/* Tiled 8-query-per-block Flash-Local W=256 (grid=((T+7)/8, H), block=256): optimal for T >= 32! */
template<int KV_FP16>
__device__ void local_chunk_ro_impl(
    const float *qrot_r, const float *qrot_i,
    const float *krot_r, const float *krot_i,
    const float *vnr,    const float *vni,
    const float *loc_beta, const float *loc_gamma, const float *loc_gain,
    const void *loc_kv,
    float *yc3_r, float *yc3_i,
    int T, int H, const int *d_pos
) {
    int t0 = blockIdx.x * 8, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, d = tx & 31;
    int tn = min(8, T - t0);
    if (tn <= 0 || h >= H) return;
    int pos0 = d_pos[0], D = H * DH32;
    int hbase = h * LOC_W * DH32 + d;
    float beta = loc_beta[h], gamma = loc_gamma[h], gn = loc_gain[h];

    int t = t0 + w;
    int gpos = pos0 + t;
    int off = t * D + h * DH32 + d;
    float qrr = 0.0f, qri = 0.0f;
    if (w < tn) { qrr = qrot_r[off]; qri = qrot_i[off]; }
    float peak = -1e30f, z = 0.0f, ar = 0.0f, ai = 0.0f;

    __shared__ float skr[8][DH32], ski[8][DH32], svr[8][DH32], svi[8][DH32];
    int j_min = pos0 + t0 - (LOC_W - 1);
    if (j_min < 0) j_min = 0;
    int j_max = pos0 + t0 + tn - 1;

    for (int j0 = j_min; j0 <= j_max; j0 += 8) {
        int j = j0 + w;
        if (j <= j_max) {
            float kr_v, ki_v, vr_v, vi_v;
            if (j >= pos0) {
                int k = (j - pos0) * D + h * DH32 + d;
                kr_v = krot_r[k]; ki_v = krot_i[k]; vr_v = vnr[k]; vi_v = vni[k];
            } else {
                int joff = hbase + (j & (LOC_W - 1)) * DH32;
                if (KV_FP16) {
                    uint2 p = ((const uint2 *)loc_kv)[joff];
                    unpack_u32_f16(p.x, &kr_v, &ki_v); unpack_u32_f16(p.y, &vr_v, &vi_v);
                } else {
                    float4 v = ((const float4 *)loc_kv)[joff];
                    kr_v = v.x; ki_v = v.y; vr_v = v.z; vi_v = v.w;
                }
            }
            skr[w][d] = kr_v; ski[w][d] = ki_v; svr[w][d] = vr_v; svi[w][d] = vi_v;
        }
        __syncthreads();
        if (w < tn) {
            #pragma unroll
            for (int u = 0; u < 8; u++) {
                int jj = j0 + u;
                int age = gpos - jj;
                if (jj <= j_max && age >= 0 && age < LOC_W) {
                    float dot = warp_sum32(qrr * skr[u][d] + qri * ski[u][d]);
                    float sc = beta * dot - gamma * (float)age;
                    float next = fmaxf(peak, sc);
                    float prev = __expf(peak - next), cur = __expf(sc - next);
                    z = z * prev + cur;
                    ar = fmaf(cur, svr[u][d], ar * prev);
                    ai = fmaf(cur, svi[u][d], ai * prev);
                    peak = next;
                }
            }
        }
        __syncthreads();
    }
    if (w < tn) {
        float inv = gn / z;
        yc3_r[off] = ar * inv; yc3_i[off] = ai * inv;
    }
}
extern "C" __global__ void local_chunk_ro_f32(const float *qr,const float *qi,const float *kr,const float *ki,const float *vr,const float *vi,const float *b,const float *g,const float *gn,const void *kv,float *yr,float *yi,int T,int H,const int *dp){local_chunk_ro_impl<0>(qr,qi,kr,ki,vr,vi,b,g,gn,kv,yr,yi,T,H,dp);}
extern "C" __global__ void local_chunk_ro_f16(const float *qr,const float *qi,const float *kr,const float *ki,const float *vr,const float *vi,const float *b,const float *g,const float *gn,const void *kv,float *yr,float *yi,int T,int H,const int *dp){local_chunk_ro_impl<1>(qr,qi,kr,ki,vr,vi,b,g,gn,kv,yr,yi,T,H,dp);}

template<int KV_FP16>
__device__ void commit_loc_ring_impl(
    const float *krot_r, const float *krot_i, const float *vnr, const float *vni,
    void *loc_kv, int A, int H, const int *d_pos
) {
    int pos0 = d_pos[0], D = H * DH32;
    int start = (A > LOC_W) ? (A - LOC_W) : 0;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (A - start) * D) return;
    int t = start + idx / D, c = idx % D;
    int h = c >> 5, d = c & 31;
    int slot = (pos0 + t) & (LOC_W - 1);
    int dst = (h * LOC_W + slot) * DH32 + d, src = t * D + c;
    if (KV_FP16) ((uint2 *)loc_kv)[dst] = make_uint2(pack_u32_f16(krot_r[src], krot_i[src]), pack_u32_f16(vnr[src], vni[src]));
    else         ((float4 *)loc_kv)[dst] = make_float4(krot_r[src], krot_i[src], vnr[src], vni[src]);
}
extern "C" __global__ void commit_loc_ring_f32(const float *kr,const float *ki,const float *vr,const float *vi,void *kv,int A,int H,const int *dp){commit_loc_ring_impl<0>(kr,ki,vr,vi,kv,A,H,dp);}
extern "C" __global__ void commit_loc_ring_f16(const float *kr,const float *ki,const float *vr,const float *vi,void *kv,int A,int H,const int *dp){commit_loc_ring_impl<1>(kr,ki,vr,vi,kv,A,H,dp);}

extern "C" __global__ void sum4_headnorm_chunk(
    const float *yc0_r, const float *yc0_i, const float *yc1_r, const float *yc1_i,
    const float *yc2_r, const float *yc2_i, const float *yc3_r, const float *yc3_i,
    const float *head_norm, float *yn_r, float *yn_i, int T, int H
) {
    int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (t >= T || h >= H || d >= DH32) return;
    int D = H * DH32, hoff = h * DH32 + d, off = t * D + hoff;
    float yr = yc0_r[off] + yc1_r[off] + yc2_r[off] + yc3_r[off];
    float yi = yc0_i[off] + yc1_i[off] + yc2_i[off] + yc3_i[off];
    float s = warp_sum32(yr * yr + yi * yi);
    float sc = rsqrtf(s * (1.0f / DH32) + EPS) * head_norm[hoff];
    yn_r[off] = yr * sc; yn_i[off] = yi * sc;
}

template<int PREC>
__device__ void wo_res_chunk_impl(
    const float *yn_r, const float *yn_i, const void *Wo, const float *scales,
    const float *cur_r, const float *cur_i, float *mid_r, float *mid_i, int T, int D
) {
    __shared__ float sxr[T_TILE][256], sxi[T_TILE][256];
    int tid = threadIdx.x, nw = blockDim.x >> 5, w = tid >> 5, lane = tid & 31;
    int t0 = blockIdx.y * T_TILE, tn = min(T_TILE, T - t0);
    if (tn <= 0) return;
    for (int idx = tid; idx < tn * D; idx += blockDim.x) {
        int lt = idx / D, ld = idx - lt * D;
        sxr[lt][ld] = yn_r[(t0 + lt) * D + ld]; sxi[lt][ld] = yn_i[(t0 + lt) * D + ld];
    }
    __syncthreads();
    int row = blockIdx.x * nw + w;
    if (row >= D) return;
    float yr[T_TILE], yi[T_TILE];
    cx_dot8_tile<PREC, 256>(sxr, sxi, Wo, scales, row, D, lane, tn, yr, yi);
    if (lane == 0) {
        for (int lt = 0; lt < tn; lt++) {
            int off = (t0 + lt) * D + row;
            mid_r[off] = cur_r[off] + yr[lt]; mid_i[off] = cur_i[off] + yi[lt];
        }
    }
}
extern "C" __global__ void wo_res_chunk_f32(const float *a,const float *b,const void *W,const float *sc,const float *cr,const float *ci,float *mr,float *mi,int T,int D){wo_res_chunk_impl<0>(a,b,W,sc,cr,ci,mr,mi,T,D);}
extern "C" __global__ void wo_res_chunk_f16(const float *a,const float *b,const void *W,const float *sc,const float *cr,const float *ci,float *mr,float *mi,int T,int D){wo_res_chunk_impl<1>(a,b,W,sc,cr,ci,mr,mi,T,D);}
extern "C" __global__ void wo_res_chunk_i8 (const float *a,const float *b,const void *W,const float *sc,const float *cr,const float *ci,float *mr,float *mi,int T,int D){wo_res_chunk_impl<2>(a,b,W,sc,cr,ci,mr,mi,T,D);}

template<int PREC>
__device__ void w12_swiglu_chunk_impl(
    const float *n2_r, const float *n2_i, const void *W12, const float *scales,
    float *s_r, float *s_i, int T, int D, int F, int F_pad
) {
    __shared__ float sxr[T_TILE][256], sxi[T_TILE][256];
    int tid = threadIdx.x, nw = blockDim.x >> 5, w = tid >> 5, lane = tid & 31;
    int t0 = blockIdx.y * T_TILE, tn = min(T_TILE, T - t0);
    if (tn <= 0) return;
    for (int idx = tid; idx < tn * D; idx += blockDim.x) {
        int lt = idx / D, ld = idx - lt * D;
        sxr[lt][ld] = n2_r[(t0 + lt) * D + ld]; sxi[lt][ld] = n2_i[(t0 + lt) * D + ld];
    }
    __syncthreads();
    int f = blockIdx.x * nw + w;
    if (f >= F_pad) return;
    if (f >= F) {
        if (lane == 0) for (int lt = 0; lt < tn; lt++) { int off = (t0+lt)*F_pad+f; s_r[off]=0; s_i[off]=0; }
        return;
    }
    float ur[T_TILE], ui[T_TILE], vr[T_TILE], vi[T_TILE];
    cx_dot8_tile<PREC, 256>(sxr, sxi, W12, scales, 2 * f,     D, lane, tn, ur, ui);
    cx_dot8_tile<PREC, 256>(sxr, sxi, W12, scales, 2 * f + 1, D, lane, tn, vr, vi);
    if (lane == 0) {
        for (int lt = 0; lt < tn; lt++) {
            int off = (t0 + lt) * F_pad + f;
            s_r[off] = (ur[lt] * sigmoidf_dev(ur[lt])) * vr[lt];
            s_i[off] = (ui[lt] * sigmoidf_dev(ui[lt])) * vi[lt];
        }
    }
}
extern "C" __global__ void w12_swiglu_chunk_f32(const float *a,const float *b,const void *W,const float *sc,float *sr,float *si,int T,int D,int F,int Fp){w12_swiglu_chunk_impl<0>(a,b,W,sc,sr,si,T,D,F,Fp);}
extern "C" __global__ void w12_swiglu_chunk_f16(const float *a,const float *b,const void *W,const float *sc,float *sr,float *si,int T,int D,int F,int Fp){w12_swiglu_chunk_impl<1>(a,b,W,sc,sr,si,T,D,F,Fp);}
extern "C" __global__ void w12_swiglu_chunk_i8 (const float *a,const float *b,const void *W,const float *sc,float *sr,float *si,int T,int D,int F,int Fp){w12_swiglu_chunk_impl<2>(a,b,W,sc,sr,si,T,D,F,Fp);}

template<int PREC>
__device__ void w3_res_chunk_impl(
    const float *s_r, const float *s_i, const void *W3, const float *scales,
    const float *mid_r, const float *mid_i, float *cur_r, float *cur_i, int T, int D, int F_pad
) {
    __shared__ float sxr[T_TILE][512], sxi[T_TILE][512];
    int tid = threadIdx.x, nw = blockDim.x >> 5, w = tid >> 5, lane = tid & 31;
    int t0 = blockIdx.y * T_TILE, tn = min(T_TILE, T - t0);
    if (tn <= 0) return;
    for (int idx = tid; idx < tn * F_pad; idx += blockDim.x) {
        int lt = idx / F_pad, lf = idx - lt * F_pad;
        sxr[lt][lf] = s_r[(t0 + lt) * F_pad + lf]; sxi[lt][lf] = s_i[(t0 + lt) * F_pad + lf];
    }
    __syncthreads();
    int row = blockIdx.x * nw + w;
    if (row >= D) return;
    float yr[T_TILE], yi[T_TILE];
    cx_dot8_tile<PREC, 512>(sxr, sxi, W3, scales, row, F_pad, lane, tn, yr, yi);
    if (lane == 0) {
        for (int lt = 0; lt < tn; lt++) {
            int off = (t0 + lt) * D + row;
            cur_r[off] = mid_r[off] + yr[lt]; cur_i[off] = mid_i[off] + yi[lt];
        }
    }
}
extern "C" __global__ void w3_res_chunk_f32(const float *a,const float *b,const void *W,const float *sc,const float *mr,const float *mi,float *cr,float *ci,int T,int D,int Fp){w3_res_chunk_impl<0>(a,b,W,sc,mr,mi,cr,ci,T,D,Fp);}
extern "C" __global__ void w3_res_chunk_f16(const float *a,const float *b,const void *W,const float *sc,const float *mr,const float *mi,float *cr,float *ci,int T,int D,int Fp){w3_res_chunk_impl<1>(a,b,W,sc,mr,mi,cr,ci,T,D,Fp);}
extern "C" __global__ void w3_res_chunk_i8 (const float *a,const float *b,const void *W,const float *sc,const float *mr,const float *mi,float *cr,float *ci,int T,int D,int Fp){w3_res_chunk_impl<2>(a,b,W,sc,mr,mi,cr,ci,T,D,Fp);}

template<int PREC>
__device__ void lm_chunk_impl(
    const float *fn_r, const float *fn_i, const void *Wlm, const float *scales,
    float *logits, int *d_pos, int T, int D, int advance_pos
) {
    __shared__ float sxr[T_TILE][256], sxi[T_TILE][256];
    int tid = threadIdx.x, nw = blockDim.x >> 5, w = tid >> 5, lane = tid & 31;
    int t0 = blockIdx.y * T_TILE, tn = min(T_TILE, T - t0);
    if (tn <= 0) return;
    for (int idx = tid; idx < tn * D; idx += blockDim.x) {
        int lt = idx / D, ld = idx - lt * D;
        sxr[lt][ld] = fn_r[(t0 + lt) * D + ld]; sxi[lt][ld] = fn_i[(t0 + lt) * D + ld];
    }
    __syncthreads();
    int row = blockIdx.x * nw + w;
    if (row < VOCAB) {
        float yr[T_TILE], yi[T_TILE];
        cx_dot8_tile<PREC, 256>(sxr, sxi, Wlm, scales, row, D, lane, tn, yr, yi);
        if (lane == 0) for (int lt = 0; lt < tn; lt++) logits[(t0 + lt) * VOCAB + row] = yr[lt];
    }
    if (advance_pos && blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) d_pos[0] += T;
}
extern "C" __global__ void lm_chunk_f32(const float *a,const float *b,const void *W,const float *sc,float *lg,int *dp,int T,int D,int adv){lm_chunk_impl<0>(a,b,W,sc,lg,dp,T,D,adv);}
extern "C" __global__ void lm_chunk_f16(const float *a,const float *b,const void *W,const float *sc,float *lg,int *dp,int T,int D,int adv){lm_chunk_impl<1>(a,b,W,sc,lg,dp,T,D,adv);}
extern "C" __global__ void lm_chunk_i8 (const float *a,const float *b,const void *W,const float *sc,float *lg,int *dp,int T,int D,int adv){lm_chunk_impl<2>(a,b,W,sc,lg,dp,T,D,adv);}
