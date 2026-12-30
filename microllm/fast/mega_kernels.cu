/* =========================================================================
   mega_kernels.cu: Single-Launch Persistent Cooperative Megakernel (SM 12.0)
   100% L2-coherent across all 20 SMs via ld.global.cg / st.global.cg +
   per-thread __threadfence() inside monotonic grid_sync!
   ========================================================================= */

#define EPS 1e-6f
#define SHARP_EPS 1e-5f
#define DH32 32
#define EMA_M 8
#define BESSEL_ETA_DYN 0.08f
#define LOC_W 256
#define VOCAB 256

struct MegaLayerDev {
    const void *Wqkv, *Wo, *W12, *W3;
    const float *s_qkv, *s_o, *s_12, *s_3;
    const float *norm1, *norm2, *conv_r, *conv_i;
    const float *ctrl_b, *head_norm;
    const float *sl2c_Rr, *sl2c_Ri;
    const float *zhr, *zhi, *ema_alpha, *ema_beta, *ema_gain;
    const float *bessel_K, *bessel_c, *rv_pre, *bessel_cgain;
    const float *shr_pre, *shi_pre, *holo_gain;
    const float *phr_pre, *phi_pre, *geo_g;
    const float *qsh_half, *ksh_half;
    const float *loc_omega, *loc_beta, *loc_gamma, *loc_gain, *vlam;
    float *conv_st_r, *conv_st_i;
    float *ortho_mr, *ortho_mi;
    float *ema_rr, *ema_ri;
    float *holo_state;
    void  *loc_kv;
};

struct MegaModelDev {
    int n_layers, D, H, F, F_pad, use_rotor, prec, kv_fp16;
    const float *emb_r, *emb_i, *norm_f;
    const void  *Wlm;
    const float *s_lm;
    MegaLayerDev L[16];
    int   *d_tok, *d_pos;
    int   *bar_arrived, *bar_gen;
    float *cur_r, *cur_i, *mid_r, *mid_i, *m1_r, *m1_i;
    float *qr, *qi, *kr, *ki, *vr, *vi, *v0_r, *v0_i;
    float *qnr, *qni, *knr, *kni, *vnr, *vni, *psir, *psii, *ctrl_sig;
    float *yc0_r, *yc0_i, *yc1_r, *yc1_i, *yc2_r, *yc2_i;
    float *loc_peak, *loc_z, *loc_ar, *loc_ai;
    float *s_r, *s_i, *logits;
};

/* Coherent L2 bypass-L1 loads/stores for inter-SM scratch & cross-SM ring */
__device__ __forceinline__ float ldg_l2(const float *p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ void stg_l2(float *p, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v));
}
__device__ __forceinline__ int ldg_l2_i32(const int *p) {
    int v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ void stg_l2_i32(int *p, int v) {
    asm volatile("st.global.cg.s32 [%0], %1;" :: "l"(p), "r"(v));
}
__device__ __forceinline__ uint2 ldg_l2_u2(const uint2 *p) {
    unsigned int x, y;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(x), "=r"(y) : "l"(p));
    return make_uint2(x, y);
}
__device__ __forceinline__ void stg_l2_u2(uint2 *p, uint2 v) {
    asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(v.x), "r"(v.y));
}
__device__ __forceinline__ float4 ldg_l2_f4(const float4 *p) {
    float x, y, z, w;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(x), "=f"(y), "=f"(z), "=f"(w) : "l"(p));
    return make_float4(x, y, z, w);
}
__device__ __forceinline__ void stg_l2_f4(float4 *p, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__device__ __forceinline__ float sigmoidf_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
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

extern "C" __global__ void pack_loc_kv_f32(
    const float *kr, const float *ki, const float *vr, const float *vi,
    float4 *dst, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = make_float4(kr[i], ki[i], vr[i], vi[i]);
}
extern "C" __global__ void pack_loc_kv_f16(
    const float *kr, const float *ki, const float *vr, const float *vi,
    uint2 *dst, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = make_uint2(pack_u32_f16(kr[i], ki[i]), pack_u32_f16(vr[i], vi[i]));
}
extern "C" __global__ void unpack_loc_kv_f32(
    const float4 *src, float *kr, float *ki, float *vr, float *vi, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float4 v = src[i];
        kr[i] = v.x; ki[i] = v.y; vr[i] = v.z; vi[i] = v.w;
    }
}
extern "C" __global__ void unpack_loc_kv_f16(
    const uint2 *src, float *kr, float *ki, float *vr, float *vi, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint2 p = src[i];
        float a, b, c, d;
        unpack_u32_f16(p.x, &a, &b);
        unpack_u32_f16(p.y, &c, &d);
        kr[i] = a; ki[i] = b; vr[i] = c; vi[i] = d;
    }
}

/* 100% PTX ISA acquire-release monotonic grid barrier across all SMs (SM 70-120) */
__device__ __forceinline__ void grid_sync(int *arrived, int *gen, int nblocks, int *my_gen) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        int next = (*my_gen) + 1;
        *my_gen = next;
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(arrived) : "memory");
        if (old == nblocks - 1) {
            asm volatile("st.release.gpu.global.s32 [%0], 0;" :: "l"(arrived) : "memory");
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(gen), "r"(next) : "memory");
        } else {
            int v;
            do {
                asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(gen) : "memory");
            } while (v < next);
        }
    }
    __syncthreads();
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ void cx_dot_f32(
    const float *sxr, const float *sxi, const float2 *W, int row, int K, int lane,
    float *out_r, float *out_i
) {
    const float4 *W4 = (const float4 *)(W + row * K);
    int k2 = K >> 1;
    float ar = 0.0f, ai = 0.0f;
    for (int i = lane; i < k2; i += 32) {
        float4 w = W4[i];
        int k = i << 1;
        float x0r = sxr[k],     x0i = sxi[k];
        float x1r = sxr[k + 1], x1i = sxi[k + 1];
        ar = fmaf(x0r, w.x, fmaf(-x0i, w.y, ar));
        ai = fmaf(x0r, w.y, fmaf( x0i, w.x, ai));
        ar = fmaf(x1r, w.z, fmaf(-x1i, w.w, ar));
        ai = fmaf(x1r, w.w, fmaf( x1i, w.z, ai));
    }
    *out_r = warp_sum32(ar);
    *out_i = warp_sum32(ai);
}

__device__ __forceinline__ void cx_dot_f16(
    const float *sxr, const float *sxi, const unsigned int *W, int row, int K, int lane,
    float *out_r, float *out_i
) {
    const uint4 *W4 = (const uint4 *)(W + row * K);
    int k4 = K >> 2;
    float ar = 0.0f, ai = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        uint4 p = W4[i];
        int k = i << 2;
        float wr, wi;
        unpack_u32_f16(p.x, &wr, &wi);
        ar = fmaf(sxr[k], wr, fmaf(-sxi[k], wi, ar));
        ai = fmaf(sxr[k], wi, fmaf( sxi[k], wr, ai));
        unpack_u32_f16(p.y, &wr, &wi);
        ar = fmaf(sxr[k+1], wr, fmaf(-sxi[k+1], wi, ar));
        ai = fmaf(sxr[k+1], wi, fmaf( sxi[k+1], wr, ai));
        unpack_u32_f16(p.z, &wr, &wi);
        ar = fmaf(sxr[k+2], wr, fmaf(-sxi[k+2], wi, ar));
        ai = fmaf(sxr[k+2], wi, fmaf( sxi[k+2], wr, ai));
        unpack_u32_f16(p.w, &wr, &wi);
        ar = fmaf(sxr[k+3], wr, fmaf(-sxi[k+3], wi, ar));
        ai = fmaf(sxr[k+3], wi, fmaf( sxi[k+3], wr, ai));
    }
    *out_r = warp_sum32(ar);
    *out_i = warp_sum32(ai);
}

__device__ __forceinline__ void cx_dot_i8(
    const float *sxr, const float *sxi, const signed char *W, const float *scales,
    int row, int K, int lane, float *out_r, float *out_i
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
    *out_r = warp_sum32(ar) * sc;
    *out_i = warp_sum32(ai) * sc;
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

template<int PREC, int KV_FP16>
__device__ void mega_step_impl(const MegaModelDev *M, int do_argmax, int n_steps) {
    int bid = blockIdx.x;
    int nblocks = gridDim.x;
    int tid = threadIdx.x;
    int w = tid >> 5, lane = tid & 31;
    int global_warp = bid * 8 + w;
    int total_warps = nblocks * 8;
    int D = M->D, H = M->H, F = M->F, F_pad = M->F_pad;
    int n_layers = M->n_layers, use_rot = M->use_rotor;

    __shared__ float sxr[512], sxi[512];
    __shared__ float sm[64];
    __shared__ float sh_a[8][32], sh_b[8][32];

    int my_gen = 0;
    if (tid == 0) my_gen = ldg_l2_i32(M->bar_gen);

    for (int step = 0; step < n_steps; step++) {
        int pos = ldg_l2_i32(M->d_pos);
        int tok = ldg_l2_i32(M->d_tok);

        /* --- Step 0: Block 0 computes Embed + Norm1 + Conv8 for layer 0 --- */
        if (bid == 0) {
            const MegaLayerDev *L0 = &M->L[0];
            float xr = 0.0f, xi = 0.0f;
            if (tid < D) {
                xr = M->emb_r[tok * D + tid]; xi = M->emb_i[tok * D + tid];
                stg_l2(&M->cur_r[tid], xr); stg_l2(&M->cur_i[tid], xi);
            }
            float s = warp_sum32(xr * xr + xi * xi);
            if (lane == 0) sm[w] = s;
            __syncthreads();
            if (tid < 32) {
                float v = (tid < (D >> 5)) ? sm[tid] : 0.0f;
                v = warp_sum32(v);
                if (tid == 0) sm[0] = rsqrtf(v / (float)D + EPS);
            }
            __syncthreads();
            if (tid < D) {
                float sc = sm[0] * L0->norm1[tid];
                float nr = xr * sc, ni = xi * sc;
                int slot = pos & 7;
                L0->conv_st_r[slot * D + tid] = nr;
                L0->conv_st_i[slot * D + tid] = ni;
                float ar = 0.0f, ai = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    if (pos >= k) {
                        int sl = (pos - k) & 7;
                        float rr = (k == 0) ? nr : L0->conv_st_r[sl * D + tid];
                        float ri = (k == 0) ? ni : L0->conv_st_i[sl * D + tid];
                        float wr = L0->conv_r[tid * 8 + k], wi = L0->conv_i[tid * 8 + k];
                        ar = fmaf(wr, rr, fmaf(-wi, ri, ar));
                        ai = fmaf(wr, ri, fmaf( wi, rr, ai));
                    }
                }
                stg_l2(&M->m1_r[tid], ar); stg_l2(&M->m1_i[tid], ai);
            }
        }
        grid_sync(M->bar_arrived, M->bar_gen, nblocks, &my_gen);

        for (int l = 0; l < n_layers; l++) {
            const MegaLayerDev *L = &M->L[l];
            if (l > 0) {
                if (bid == 0) {
                    float xr = 0.0f, xi = 0.0f;
                    if (tid < D) { xr = ldg_l2(&M->cur_r[tid]); xi = ldg_l2(&M->cur_i[tid]); }
                    float s = warp_sum32(xr * xr + xi * xi);
                    if (lane == 0) sm[w] = s;
                    __syncthreads();
                    if (tid < 32) {
                        float v = (tid < (D >> 5)) ? sm[tid] : 0.0f;
                        v = warp_sum32(v);
                        if (tid == 0) sm[0] = rsqrtf(v / (float)D + EPS);
                    }
                    __syncthreads();
                    if (tid < D) {
                        float sc = sm[0] * L->norm1[tid];
                        float nr = xr * sc, ni = xi * sc;
                        int slot = pos & 7;
                        L->conv_st_r[slot * D + tid] = nr;
                        L->conv_st_i[slot * D + tid] = ni;
                        float ar = 0.0f, ai = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 8; k++) {
                            if (pos >= k) {
                                int sl = (pos - k) & 7;
                                float rr = (k == 0) ? nr : L->conv_st_r[sl * D + tid];
                                float ri = (k == 0) ? ni : L->conv_st_i[sl * D + tid];
                                float wr = L->conv_r[tid * 8 + k], wi = L->conv_i[tid * 8 + k];
                                ar = fmaf(wr, rr, fmaf(-wi, ri, ar));
                                ai = fmaf(wr, ri, fmaf( wi, rr, ai));
                            }
                        }
                        stg_l2(&M->m1_r[tid], ar); stg_l2(&M->m1_i[tid], ai);
                    }
                }
                grid_sync(M->bar_arrived, M->bar_gen, nblocks, &my_gen);
            }

            /* --- 1. QKV + Ctrl + V0_blend + Ctrl_sig across ALL warps --- */
            if (tid < D) { sxr[tid] = ldg_l2(&M->m1_r[tid]); sxi[tid] = ldg_l2(&M->m1_i[tid]); }
            __syncthreads();
            int qkv_total = 3 * D + H;
            float lam = (l > 0) ? L->vlam[0] : 0.0f;
            float oml = 1.0f - lam;
            for (int row = global_warp; row < qkv_total; row += total_warps) {
                float yr, yi;
                cx_dot_t<PREC>(sxr, sxi, L->Wqkv, L->s_qkv, row, D, lane, &yr, &yi);
                if (lane == 0) {
                    if (row < D) { stg_l2(&M->qr[row], yr); stg_l2(&M->qi[row], yi); }
                    else if (row < 2 * D) { int c = row - D; stg_l2(&M->kr[c], yr); stg_l2(&M->ki[c], yi); }
                    else if (row < 3 * D) {
                        int c = row - 2 * D;
                        if (l == 0) {
                            stg_l2(&M->v0_r[c], yr); stg_l2(&M->v0_i[c], yi);
                            stg_l2(&M->vr[c], yr);   stg_l2(&M->vi[c], yi);
                        } else {
                            stg_l2(&M->vr[c], oml * yr + lam * ldg_l2(&M->v0_r[c]));
                            stg_l2(&M->vi[c], oml * yi + lam * ldg_l2(&M->v0_i[c]));
                        }
                    } else {
                        int h = row - 3 * D;
                        stg_l2(&M->ctrl_sig[h], sigmoidf_dev(yr + L->ctrl_b[h]));
                    }
                }
            }
            grid_sync(M->bar_arrived, M->bar_gen, nblocks, &my_gen);

            /* --- 2. Prep QKV heads (blocks 0..H-1, warp 0) --- */
            if (bid < H && w == 0) {
                int h = bid, d = lane;
                int off = h * DH32 + d;
                float xr = ldg_l2(&M->qr[off]), xi = ldg_l2(&M->qi[off]);
                float inv1 = rsqrtf(warp_sum32(xr * xr + xi * xi) + EPS);
                float zr = xr * inv1, zi = xi * inv1;
                float wq = powf(zr * zr + zi * zi + SHARP_EPS, L->qsh_half[h]);
                float ur = wq * zr, ui = wq * zi;
                float inv2 = rsqrtf(warp_sum32(ur * ur + ui * ui) + EPS);
                float q_r = ur * inv2, q_i = ui * inv2;
                stg_l2(&M->qnr[off], q_r); stg_l2(&M->qni[off], q_i);

                float p_r = L->phr_pre[off], p_i = L->phi_pre[off];
                float g = L->geo_g[h];
                float dp = dot64(p_r, p_i, q_r, q_i);
                float dr = q_r - dp * p_r, di = q_i - dp * p_i;
                float r = sqrtf(dot64(dr, di, dr, di) + 1e-7f);
                float th = g * r;
                float sc = (th < 1e-3f) ? (1.0f - th * th * (1.0f / 6.0f)) : (sinf(th) / th);
                stg_l2(&M->psir[off], cosf(th) * p_r + g * sc * dr);
                stg_l2(&M->psii[off], cosf(th) * p_i + g * sc * di);

                xr = ldg_l2(&M->kr[off]); xi = ldg_l2(&M->ki[off]);
                inv1 = rsqrtf(warp_sum32(xr * xr + xi * xi) + EPS);
                zr = xr * inv1; zi = xi * inv1;
                float wk = powf(zr * zr + zi * zi + SHARP_EPS, L->ksh_half[h]);
                ur = wk * zr; ui = wk * zi;
                inv2 = rsqrtf(warp_sum32(ur * ur + ui * ui) + EPS);
                stg_l2(&M->knr[off], ur * inv2); stg_l2(&M->kni[off], ui * inv2);

                xr = ldg_l2(&M->vr[off]); xi = ldg_l2(&M->vi[off]);
                inv1 = rsqrtf(warp_sum32(xr * xr + xi * xi) + EPS);
                stg_l2(&M->vnr[off], xr * inv1); stg_l2(&M->vni[off], xi * inv1);
            }
            grid_sync(M->bar_arrived, M->bar_gen, nblocks, &my_gen);

            /* --- 3. ALL 4 COMPARTMENTS IN PARALLEL --- */
            if (bid < H) {
                int h = bid, c = lane;
                int p = c >> 1, par = c & 1;
                int hp = h * (DH32 / 2) + p;
                int has_rot = (use_rot == 1) || (use_rot == 2 && h >= (H / 2));
                float r0r = (par == 0) ? 1.0f : 0.0f, r0i = 0.0f;
                float r1r = (par == 1) ? 1.0f : 0.0f, r1i = 0.0f;
                if (has_rot) {
                    r0r = L->sl2c_Rr[hp * 4 + par];     r0i = L->sl2c_Ri[hp * 4 + par];
                    r1r = L->sl2c_Rr[hp * 4 + 2 + par]; r1i = L->sl2c_Ri[hp * 4 + 2 + par];
                }
                float *sqr = sxr,      *sqi = sxi;
                float *skr = sxr + 32, *ski = sxi + 32;
                float *svr = sxr + 64, *svi = sxi + 64;
                float *scr = sxr + 96, *sci = sxi + 96;
                float *srr = sxr + 128,*sri = sxi + 128;
                if (tid < DH32) {
                    int off = h * DH32 + tid;
                    sqr[tid] = ldg_l2(&M->psir[off]); sqi[tid] = ldg_l2(&M->psii[off]);
                    skr[tid] = ldg_l2(&M->knr[off]);  ski[tid] = ldg_l2(&M->kni[off]);
                    svr[tid] = ldg_l2(&M->vnr[off]);  svi[tid] = ldg_l2(&M->vni[off]);
                }
                float sv = ldg_l2(&M->ctrl_sig[h]);
                int mbase = h * (DH32 * DH32);
                float mr[4], mi[4];
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    int r = w + k * 8;
                    mr[k] = L->ortho_mr[mbase + r * DH32 + c];
                    mi[k] = L->ortho_mi[mbase + r * DH32 + c];
                }
                __syncthreads();
                float ar[4], ai[4];
                float rr_acc = 0.0f, ri_acc = 0.0f;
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
                sh_a[w][c] = rr_acc; sh_b[w][c] = ri_acc;
                __syncthreads();
                if (w == 0) {
                    float sr = 0.0f, si = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; j++) { sr += sh_a[j][c]; si += sh_b[j][c]; }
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
                    L->ortho_mr[mbase + r * DH32 + c] = nmr;
                    L->ortho_mi[mbase + r * DH32 + c] = nmi;
                    float sum_r = warp_sum32(nmr * sqr[c] - nmi * sqi[c]);
                    float sum_i = warp_sum32(nmr * sqi[c] + nmi * sqr[c]);
                    if (c == 0) {
                        stg_l2(&M->yc0_r[h * DH32 + r], sum_r);
                        stg_l2(&M->yc0_i[h * DH32 + r], sum_i);
                    }
                }
            } else if (bid < 2 * H) {
                int h = bid - H, c = lane;
                int zoff = (h * EMA_M + w) * DH32 + c;
                float zh_r = L->zhr[zoff], zh_i = L->zhi[zoff];
                float alpha = L->ema_alpha[h * EMA_M + w];
                float beta = L->ema_beta[h], gn = L->ema_gain[h];
                if (tid < DH32) {
                    int off = h * DH32 + tid;
                    sxr[tid] = ldg_l2(&M->qnr[off]); sxi[tid] = ldg_l2(&M->qni[off]);
                    sxr[32 + tid] = ldg_l2(&M->vnr[off]); sxi[32 + tid] = ldg_l2(&M->vni[off]);
                }
                float rr = L->ema_rr[zoff], ri = L->ema_ri[zoff];
                __syncthreads();
                rr = (1.0f - alpha) * rr + alpha * sxr[32 + c];
                ri = (1.0f - alpha) * ri + alpha * sxi[32 + c];
                L->ema_rr[zoff] = rr; L->ema_ri[zoff] = ri;
                sh_a[w][c] = rr; sh_b[w][c] = ri;
                float dr = warp_sum32(zh_r * sxr[c] + zh_i * sxi[c]);
                float di = warp_sum32(zh_r * sxi[c] - zh_i * sxr[c]);
                if (c == 0) sm[w] = beta * (dr * dr + di * di);
                __syncthreads();
                if (tid == 0) {
                    float mx = sm[0];
                    for (int k = 1; k < EMA_M; k++) if (sm[k] > mx) mx = sm[k];
                    float sumw = 0.0f;
                    for (int k = 0; k < EMA_M; k++) { sm[16 + k] = expf(sm[k] - mx); sumw += sm[16 + k]; }
                    float invs = 1.0f / sumw;
                    for (int k = 0; k < EMA_M; k++) sm[16 + k] *= invs;
                }
                __syncthreads();
                if (w == 0) {
                    float yr_v = 0.0f, yi_v = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < EMA_M; k++) {
                        yr_v += sm[16 + k] * sh_a[k][c];
                        yi_v += sm[16 + k] * sh_b[k][c];
                    }
                    stg_l2(&M->yc1_r[h * DH32 + c], gn * yr_v);
                    stg_l2(&M->yc1_i[h * DH32 + c], gn * yi_v);
                }
            } else if (bid < 3 * H) {
                if (w == 0) {
                    int h = bid - 2 * H, d = lane;
                    int off = h * DH32 + d;
                    float q_r = ldg_l2(&M->qnr[off]), q_i = ldg_l2(&M->qni[off]);
                    float k_r = ldg_l2(&M->knr[off]), k_i = ldg_l2(&M->kni[off]);
                    float v_r = ldg_l2(&M->vnr[off]), v_i = ldg_l2(&M->vni[off]);
                    float z_r[EMA_M], z_i[EMA_M], zk[EMA_M], zv[EMA_M], zq[EMA_M];
                    #pragma unroll
                    for (int a = 0; a < EMA_M; a++) {
                        int zoff = (h * EMA_M + a) * DH32 + d;
                        z_r[a] = L->zhr[zoff]; z_i[a] = L->zhi[zoff];
                        zk[a] = dot64(z_r[a], z_i[a], k_r, k_i);
                        zv[a] = dot64(z_r[a], z_i[a], v_r, v_i);
                        zq[a] = dot64(z_r[a], z_i[a], q_r, q_i);
                    }
                    if (d < EMA_M) { sxr[d] = zk[d]; sxi[d] = zv[d]; }
                    __syncwarp();
                    int h64 = h * 64, sbase = h * 128;
                    float shr = L->shr_pre[off], shi = L->shi_pre[off];
                    float mr, mi, k0, k1;
                    if (pos == 0) {
                        mr = shr; mi = shi;
                        k0 = L->bessel_K[h64 + d]; k1 = L->bessel_K[h64 + 32 + d];
                    } else {
                        mr = L->holo_state[sbase + d];      mi = L->holo_state[sbase + 32 + d];
                        k0 = L->holo_state[sbase + 64 + d]; k1 = L->holo_state[sbase + 96 + d];
                    }
                    float kg = L->bessel_cgain[h];
                    int a0 = d >> 3, b0 = d & 7, a1 = (d + 32) >> 3, b1 = (d + 32) & 7;
                    float ct0 = sigmoidf_dev(L->bessel_c[h64 + d]      + kg * sxr[a0] * sxi[b0]);
                    float ct1 = sigmoidf_dev(L->bessel_c[h64 + 32 + d] + kg * sxr[a1] * sxi[b1]);
                    float rg0, rg1;
                    bessel_RG_eval(k0, &rg0); bessel_RG_eval(k1, &rg1);
                    k0 = k0 + BESSEL_ETA_DYN * (ct0 * rg0 - 2.0f * k0 / L->rv_pre[h64 + d]);
                    k1 = k1 + BESSEL_ETA_DYN * (ct1 * rg1 - 2.0f * k1 / L->rv_pre[h64 + 32 + d]);
                    sm[d] = k0; sm[d + 32] = k1;
                    __syncwarp();
                    float Hrr = 0.0f, Hri = 0.0f, Frr = 0.0f, Fri = 0.0f;
                    #pragma unroll
                    for (int bb = 0; bb < EMA_M; bb++) {
                        float cb = 0.0f, fb = 0.0f;
                        #pragma unroll
                        for (int a = 0; a < EMA_M; a++) {
                            float kab = sm[a * EMA_M + bb];
                            cb += kab * zk[a]; fb += kab * zq[a];
                        }
                        Hrr += cb * z_r[bb]; Hri += cb * z_i[bb];
                        Frr += fb * z_r[bb]; Fri += fb * z_i[bb];
                    }
                    float Htr, Hti;
                    proj64(k_r, k_i, Hrr, Hri, &Htr, &Hti);
                    float Hn = sqrtf(dot64(Htr, Hti, Htr, Hti) + 1e-7f);
                    float Hhr = Htr / Hn, Hhi = Hti / Hn;
                    float tau = Hn / (1.0f + Hn);
                    float kpr, kpi, vpr, vpi, spr_p, spi_p, atr, ati, btr, bti;
                    proj64(Hhr, Hhi, k_r, k_i, &kpr, &kpi);
                    proj64(Hhr, Hhi, v_r, v_i, &vpr, &vpi);
                    proj64(Hhr, Hhi, shr, shi, &spr_p, &spi_p);
                    cayley64_fwd(kpr, kpi, vpr, vpi, 1.0f, spr_p, spi_p, &atr, &ati);
                    cayley64_fwd(kpr, kpi, vpr, vpi, 1.0f, kpr, kpi, &btr, &bti);
                    float nmr, nmi;
                    cayley64_fwd(atr, ati, btr, bti, tau, mr, mi, &nmr, &nmi);
                    L->holo_state[sbase + d]      = nmr;
                    L->holo_state[sbase + 32 + d] = nmi;
                    L->holo_state[sbase + 64 + d] = k0;
                    L->holo_state[sbase + 96 + d] = k1;
                    float Fqr, Fqi, dispr, dispi, yhr, yhi;
                    proj64(q_r, q_i, Frr, Fri, &Fqr, &Fqi);
                    float Fn = sqrtf(dot64(Fqr, Fqi, Fqr, Fqi) + 1e-7f);
                    float Fhr = Fqr / Fn, Fhi = Fqi / Fn;
                    proj64(q_r, q_i, nmr - shr, nmi - shi, &dispr, &dispi);
                    cayley64_fwd(Fhr, Fhi, dispr, dispi, 1.0f, Fqr, Fqi, &yhr, &yhi);
                    float gn = L->holo_gain[h];
                    stg_l2(&M->yc2_r[off], gn * yhr);
                    stg_l2(&M->yc2_i[off], gn * yhi);
                }
            } else if (bid < 5 * H) {
                int idx = bid - 3 * H;
                int h = idx >> 1, half = idx & 1;
                int d = lane;
                int off = h * DH32 + d;
                int hbase = h * LOC_W * DH32 + d;
                float om = L->loc_omega[off];
                float beta = L->loc_beta[h], gamma = L->loc_gamma[h];
                float th = om * (float)pos;
                float cs = cosf(th), sn = sinf(th);
                float q0r = ldg_l2(&M->qnr[off]), q0i = ldg_l2(&M->qni[off]);
                float qrr = cs * q0r + sn * q0i;
                float qri = cs * q0i - sn * q0r;

                float k_now_r = 0.0f, k_now_i = 0.0f, v_now_r = 0.0f, v_now_i = 0.0f;
                if (half == 0 && w == 0) {
                    float k0r = ldg_l2(&M->knr[off]), k0i = ldg_l2(&M->kni[off]);
                    k_now_r = cs * k0r + sn * k0i;
                    k_now_i = cs * k0i - sn * k0r;
                    v_now_r = ldg_l2(&M->vnr[off]);
                    v_now_i = ldg_l2(&M->vni[off]);
                    int slot = pos & (LOC_W - 1);
                    int soff = hbase + slot * DH32;
                    if (KV_FP16) {
                        stg_l2_u2(&((uint2 *)L->loc_kv)[soff],
                            make_uint2(pack_u32_f16(k_now_r, k_now_i), pack_u32_f16(v_now_r, v_now_i)));
                    } else {
                        stg_l2_f4(&((float4 *)L->loc_kv)[soff], make_float4(k_now_r, k_now_i, v_now_r, v_now_i));
                    }
                }
                int n = (pos + 1 < LOC_W) ? (pos + 1) : LOC_W;
                float peak = -1e30f, z = 0.0f, ar = 0.0f, ai = 0.0f;
                int start_age = half * 8 + w;
                for (int age = start_age; age < n; age += 16) {
                    float kr_v, ki_v, vr_v, vi_v;
                    if (age == 0) {
                        kr_v = k_now_r; ki_v = k_now_i; vr_v = v_now_r; vi_v = v_now_i;
                    } else {
                        int joff = hbase + ((pos - age) & (LOC_W - 1)) * DH32;
                        if (KV_FP16) {
                            uint2 p = ldg_l2_u2(&((const uint2 *)L->loc_kv)[joff]);
                            unpack_u32_f16(p.x, &kr_v, &ki_v);
                            unpack_u32_f16(p.y, &vr_v, &vi_v);
                        } else {
                            float4 v = ldg_l2_f4(&((const float4 *)L->loc_kv)[joff]);
                            kr_v = v.x; ki_v = v.y; vr_v = v.z; vi_v = v.w;
                        }
                    }
                    float dot = warp_sum32(qrr * kr_v + qri * ki_v);
                    float sc = beta * dot - gamma * (float)age;
                    float next = fmaxf(peak, sc);
                    float prev = __expf(peak - next);
                    float cur = __expf(sc - next);
                    z = z * prev + cur;
                    ar = fmaf(cur, vr_v, ar * prev);
                    ai = fmaf(cur, vi_v, ai * prev);
                    peak = next;
                }
                if (d == 0) { sm[w] = peak; sm[8 + w] = z; }
                sh_a[w][d] = ar; sh_b[w][d] = ai;
                __syncthreads();
                if (w == 0) {
                    float gp = -1e30f, gz = 0.0f, gar = 0.0f, gai = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; k++) {
                        if (sm[8 + k] > 0.0f) {
                            float next = fmaxf(gp, sm[k]);
                            float p0 = __expf(gp - next);
                            float p1 = __expf(sm[k] - next);
                            gz = gz * p0 + sm[8 + k] * p1;
                            gar = gar * p0 + sh_a[k][d] * p1;
                            gai = gai * p0 + sh_b[k][d] * p1;
                            gp = next;
                        }
                    }
                    int slot_p = h * 2 + half;
                    if (d == 0) { stg_l2(&M->loc_peak[slot_p], gp); stg_l2(&M->loc_z[slot_p], gz); }
                    stg_l2(&M->loc_ar[slot_p * DH32 + d], gar);
                    stg_l2(&M->loc_ai[slot_p * DH32 + d], gai);
                }
            }
            grid_sync(M->bar_arrived, M->bar_gen, nblocks, &my_gen);

            /* --- 4. Merge 2 Local halves + sum 4 comps + head32_rmsnorm + Wo + Residual 1 -> mid --- */
            if (w < H) {
                int h = w, d = lane;
                int off = h * DH32 + d;
                float p0 = ldg_l2(&M->loc_peak[h * 2]),     z0 = ldg_l2(&M->loc_z[h * 2]);
                float p1 = ldg_l2(&M->loc_peak[h * 2 + 1]), z1 = ldg_l2(&M->loc_z[h * 2 + 1]);
                float ar0 = ldg_l2(&M->loc_ar[(h * 2) * DH32 + d]),     ai0 = ldg_l2(&M->loc_ai[(h * 2) * DH32 + d]);
                float ar1 = ldg_l2(&M->loc_ar[(h * 2 + 1) * DH32 + d]), ai1 = ldg_l2(&M->loc_ai[(h * 2 + 1) * DH32 + d]);
                float yc3r, yc3i;
                if (z1 > 0.0f) {
                    float mx = fmaxf(p0, p1);
                    float e0 = __expf(p0 - mx), e1 = __expf(p1 - mx);
                    float inv = L->loc_gain[h] / (z0 * e0 + z1 * e1);
                    yc3r = (ar0 * e0 + ar1 * e1) * inv;
                    yc3i = (ai0 * e0 + ai1 * e1) * inv;
                } else {
                    float inv = L->loc_gain[h] / z0;
                    yc3r = ar0 * inv; yc3i = ai0 * inv;
                }
                float yr = ldg_l2(&M->yc0_r[off]) + ldg_l2(&M->yc1_r[off]) + ldg_l2(&M->yc2_r[off]) + yc3r;
                float yi = ldg_l2(&M->yc0_i[off]) + ldg_l2(&M->yc1_i[off]) + ldg_l2(&M->yc2_i[off]) + yc3i;
                float s = warp_sum32(yr * yr + yi * yi);
                float sc = rsqrtf(s * (1.0f / DH32) + EPS) * L->head_norm[off];
                sxr[off] = yr * sc;
                sxi[off] = yi * sc;
            }
            __syncthreads();
            for (int row = global_warp; row < D; row += total_warps) {
                float or_, oi_;
                cx_dot_t<PREC>(sxr, sxi, L->Wo, L->s_o, row, D, lane, &or_, &oi_);
                if (lane == 0) {
                    stg_l2(&M->mid_r[row], ldg_l2(&M->cur_r[row]) + or_);
                    stg_l2(&M->mid_i[row], ldg_l2(&M->cur_i[row]) + oi_);
                }
            }
            grid_sync(M->bar_arrived, M->bar_gen, nblocks, &my_gen);

            /* --- 5. Norm2(mid) + W1 + W2 + Split-SwiGLU -> s --- */
            {
                float acc = 0.0f;
                if (tid < D) {
                    float r = ldg_l2(&M->mid_r[tid]), im = ldg_l2(&M->mid_i[tid]);
                    sxr[tid] = r; sxi[tid] = im;
                    acc = r * r + im * im;
                }
                acc = warp_sum32(acc);
                if (lane == 0) sm[w] = acc;
                __syncthreads();
                if (tid < 32) {
                    float v = (tid < (D >> 5)) ? sm[tid] : 0.0f;
                    v = warp_sum32(v);
                    if (tid == 0) sm[0] = rsqrtf(v / (float)D + EPS);
                }
                __syncthreads();
                if (tid < D) {
                    float sc = sm[0] * L->norm2[tid];
                    sxr[tid] *= sc; sxi[tid] *= sc;
                }
                __syncthreads();
            }
            for (int f = global_warp; f < F_pad; f += total_warps) {
                if (f >= F) {
                    if (lane == 0) { stg_l2(&M->s_r[f], 0.0f); stg_l2(&M->s_i[f], 0.0f); }
                } else {
                    float ur, ui, vr, vi;
                    cx_dot_t<PREC>(sxr, sxi, L->W12, L->s_12, 2 * f,     D, lane, &ur, &ui);
                    cx_dot_t<PREC>(sxr, sxi, L->W12, L->s_12, 2 * f + 1, D, lane, &vr, &vi);
                    if (lane == 0) {
                        stg_l2(&M->s_r[f], (ur * sigmoidf_dev(ur)) * vr);
                        stg_l2(&M->s_i[f], (ui * sigmoidf_dev(ui)) * vi);
                    }
                }
            }
            grid_sync(M->bar_arrived, M->bar_gen, nblocks, &my_gen);

            /* --- 6. W3 + Residual 2 -> cur --- */
            for (int i = tid; i < F_pad; i += 256) { sxr[i] = ldg_l2(&M->s_r[i]); sxi[i] = ldg_l2(&M->s_i[i]); }
            __syncthreads();
            for (int row = global_warp; row < D; row += total_warps) {
                float or_, oi_;
                cx_dot_t<PREC>(sxr, sxi, L->W3, L->s_3, row, F_pad, lane, &or_, &oi_);
                if (lane == 0) {
                    stg_l2(&M->cur_r[row], ldg_l2(&M->mid_r[row]) + or_);
                    stg_l2(&M->cur_i[row], ldg_l2(&M->mid_i[row]) + oi_);
                }
            }
            grid_sync(M->bar_arrived, M->bar_gen, nblocks, &my_gen);
        }

        /* --- Final Norm + LM Head --- */
        {
            float acc = 0.0f;
            if (tid < D) {
                float r = ldg_l2(&M->cur_r[tid]), im = ldg_l2(&M->cur_i[tid]);
                sxr[tid] = r; sxi[tid] = im;
                acc = r * r + im * im;
            }
            acc = warp_sum32(acc);
            if (lane == 0) sm[w] = acc;
            __syncthreads();
            if (tid < 32) {
                float v = (tid < (D >> 5)) ? sm[tid] : 0.0f;
                v = warp_sum32(v);
                if (tid == 0) sm[0] = rsqrtf(v / (float)D + EPS);
            }
            __syncthreads();
            if (tid < D) {
                float sc = sm[0] * M->norm_f[tid];
                sxr[tid] *= sc; sxi[tid] *= sc;
            }
            __syncthreads();
        }
        for (int row = global_warp; row < VOCAB; row += total_warps) {
            float yr, yi;
            cx_dot_t<PREC>(sxr, sxi, M->Wlm, M->s_lm, row, D, lane, &yr, &yi);
            if (lane == 0) stg_l2(&M->logits[row], yr);
        }
        if (do_argmax) {
            grid_sync(M->bar_arrived, M->bar_gen, nblocks, &my_gen);
            if (bid == 0) {
                float v = ldg_l2(&M->logits[tid]);
                int idx = tid;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffff, v, off);
                    int oi = __shfl_xor_sync(0xffffffff, idx, off);
                    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
                }
                if (lane == 0) { sm[w] = v; ((int *)sm)[8 + w] = idx; }
                __syncthreads();
                if (tid == 0) {
                    float bv = sm[0]; int bi = ((int *)sm)[8];
                    for (int k = 1; k < 8; k++) {
                        if (sm[k] > bv || (sm[k] == bv && ((int *)sm)[8 + k] < bi)) {
                            bv = sm[k]; bi = ((int *)sm)[8 + k];
                        }
                    }
                    stg_l2_i32(M->d_tok, bi);
                    stg_l2_i32(M->d_pos, pos + 1);
                }
            }
            if (step + 1 < n_steps) grid_sync(M->bar_arrived, M->bar_gen, nblocks, &my_gen);
        } else {
            if (bid == 0 && tid == 0) stg_l2_i32(M->d_pos, pos + 1);
        }
    }
}

extern "C" __launch_bounds__(256, 2) __global__ void mega_step_f32(const MegaModelDev *M, int do_argmax, int n_steps) {
    mega_step_impl<0, 0>(M, do_argmax, n_steps);
}
extern "C" __launch_bounds__(256, 2) __global__ void mega_step_f16(const MegaModelDev *M, int do_argmax, int n_steps) {
    mega_step_impl<1, 1>(M, do_argmax, n_steps);
}
extern "C" __launch_bounds__(256, 2) __global__ void mega_step_i8(const MegaModelDev *M, int do_argmax, int n_steps) {
    mega_step_impl<2, 1>(M, do_argmax, n_steps);
}
