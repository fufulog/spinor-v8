/* =========================================================================
   tc_kernels.cu: Glue & Pack Kernels for FP16 Tensor-Core Real-Block Chunk
   Verification (cublasGemmEx CUDA_R_16F + CUBLAS_COMPUTE_32F).
   ========================================================================= */

#define EPS 1e-6f
#define SHARP_EPS 1e-5f
#define DH32 32
#define LOC_W 256
#define VOCAB 256

__device__ __forceinline__ float sigmoidf_dev(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}
__device__ __forceinline__ float dot64(float ar, float ai, float br, float bi) {
    return warp_sum32(ar * br + ai * bi);
}
__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

/* Pack planar (Wr[N,K], Wi[N,K]) into FP16 real-block matrix B[2N, 2K]:
     row r     (0..N-1)   : [ Wr[r, 0..K-1], -Wi[r, 0..K-1] ]
     row N + r (N..2N-1)  : [ Wi[r, 0..K-1],  Wr[r, 0..K-1] ]
   When neg_imag != 0 (for ctrl): flips sign of Wi before forming block. */
extern "C" __global__ void pack_realblock_f16(
    const float *wr, const float *wi, unsigned short *dst,
    int dst_row_off, int dst_total_N, int N, int K, int neg_imag
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * K;
    if (idx >= total) return;
    int r = idx / K, c = idx - r * K;
    float a = wr[idx], b = wi[idx];
    if (neg_imag) b = -b;
    unsigned short ha = f32_to_f16(a), hb = f32_to_f16(b), hnb = f32_to_f16(-b);
    int r_re = dst_row_off + r;
    int r_im = dst_total_N + dst_row_off + r;
    int stride = 2 * K;
    dst[r_re * stride + c]     = ha;
    dst[r_re * stride + K + c] = hnb;
    dst[r_im * stride + c]     = hb;
    dst[r_im * stride + K + c] = ha;
}

/* Pack LM head [emb_r, emb_i] -> FP16 (VOCAB, 2*D) for single real-output TC GEMM */
extern "C" __global__ void pack_lm_f16(
    const float *er, const float *ei, unsigned short *dst, int V, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= V * D) return;
    int r = idx / D, c = idx - r * D;
    dst[r * (2 * D) + c]     = f32_to_f16(er[idx]);
    dst[r * (2 * D) + D + c] = f32_to_f16(ei[idx]);
}

/* Conv8 chunk -> writes directly to FP16 [m1_r, m1_i] (T, 2D) for TC-QKV!
   When save_ckpt != 0, saves stride-4 ring checkpoints BEFORE steps 0, 4, 8, ... (zero D2D copies!) */
extern "C" __global__ void conv8_to_f16_chunk(
    const float *n1_r, const float *n1_i,
    const float *cr, const float *ci,
    float *ring_r, float *ring_i,
    unsigned short *m1_f16,
    float *ckpt_r, float *ckpt_i, int save_ckpt,
    int T, int D, const int *d_pos
) {
    int d = threadIdx.x;
    if (d >= D) return;
    int pos0 = d_pos[0];
    float wr[8], wi[8], rr[8], ri[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        rr[k] = ring_r[k * D + d]; ri[k] = ring_i[k * D + d];
        wr[k] = cr[d * 8 + k];     wi[k] = ci[d * 8 + k];
    }
    for (int t = 0; t < T; t++) {
        if (save_ckpt && (t & 3) == 0) {
            size_t co = (size_t)(t >> 2) * 8 * D;
            #pragma unroll
            for (int k = 0; k < 8; k++) { ckpt_r[co + k * D + d] = rr[k]; ckpt_i[co + k * D + d] = ri[k]; }
        }
        int gpos = pos0 + t, slot = gpos & 7;
        rr[slot] = n1_r[t * D + d]; ri[slot] = n1_i[t * D + d];
        float ar = 0.0f, ai = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            if (gpos >= k) {
                int sl = (gpos - k) & 7;
                ar = fmaf(wr[k], rr[sl], fmaf(-wi[k], ri[sl], ar));
                ai = fmaf(wr[k], ri[sl], fmaf( wi[k], rr[sl], ai));
            }
        }
        m1_f16[t * (2 * D) + d]     = f32_to_f16(ar);
        m1_f16[t * (2 * D) + D + d] = f32_to_f16(ai);
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) { ring_r[k * D + d] = rr[k]; ring_i[k * D + d] = ri[k]; }
}

/* Unpack TC-QKV output (T, 2*N_qkv) where N_qkv = 3*D + H, apply v0_blend, ctrl_b+sigmoid,
   sharp_unitnorm(Q,K), unitnorm(V), geodesic_exp64, and loc_omega rotation in ONE kernel!
   Grid: (T, H), Block: 32. */
extern "C" __global__ void unpack_qkv_prep_chunk(
    const float *qkv_out, /* (T, 2*(3*D+H)) */
    const float *ctrl_b,
    float *v0_r, float *v0_i, const float *vlam, int layer_idx,
    const float *qsh_half, const float *ksh_half,
    const float *phr, const float *phi, const float *geo_g, const float *loc_omega,
    float *qnr, float *qni, float *knr, float *kni, float *vnr, float *vni,
    float *psir, float *psii, float *qrot_r, float *qrot_i, float *krot_r, float *krot_i,
    float *ctrl_sig, int T, int H, const int *d_pos
) {
    int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (t >= T || h >= H || d >= DH32) return;
    int pos0 = d_pos[0], D = H * DH32, N = 3 * D + H;
    int hoff = h * DH32 + d, off = t * D + hoff;
    const float *row_re = qkv_out + (size_t)t * (size_t)(2 * N);
    const float *row_im = row_re + N;

    /* Ctrl (lane 0) */
    if (d == 0) ctrl_sig[t * H + h] = sigmoidf_dev(row_re[3 * D + h] + ctrl_b[h]);

    /* Sharp Q + Geodesic */
    float xr = row_re[hoff], xi = row_im[hoff];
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

    /* Sharp K */
    xr = row_re[D + hoff]; xi = row_im[D + hoff];
    inv1 = rsqrtf(warp_sum32(xr * xr + xi * xi) + EPS);
    zr = xr * inv1; zi = xi * inv1;
    float wk = __powf(zr * zr + zi * zi + SHARP_EPS, ksh_half[h]);
    ur = wk * zr; ui = wk * zi;
    inv2 = rsqrtf(warp_sum32(ur * ur + ui * ui) + EPS);
    float k_r = ur * inv2, k_i = ui * inv2;
    knr[off] = k_r; kni[off] = k_i;

    /* Pre-rotate Q/K for Local */
    float th = loc_omega[hoff] * (float)(pos0 + t), sn, cs;
    __sincosf(th, &sn, &cs);
    qrot_r[off] = cs * q_r + sn * q_i; qrot_i[off] = cs * q_i - sn * q_r;
    krot_r[off] = cs * k_r + sn * k_i; krot_i[off] = cs * k_i - sn * k_r;

    /* V + V0 skip + Unit V */
    xr = row_re[2 * D + hoff]; xi = row_im[2 * D + hoff];
    if (layer_idx == 0) {
        v0_r[off] = xr; v0_i[off] = xi;
    } else {
        float lam = vlam[0], oml = 1.0f - lam;
        xr = oml * xr + lam * v0_r[off];
        xi = oml * xi + lam * v0_i[off];
    }
    inv1 = rsqrtf(warp_sum32(xr * xr + xi * xi) + EPS);
    vnr[off] = xr * inv1; vni[off] = xi * inv1;
}

/* Sum 4 comps + head32_rmsnorm -> write FP16 [yn_r, yn_i] (T, 2D) for TC-Wo! */
extern "C" __global__ void sum4_headnorm_to_f16_chunk(
    const float *yc0_r, const float *yc0_i, const float *yc1_r, const float *yc1_i,
    const float *yc2_r, const float *yc2_i, const float *yc3_r, const float *yc3_i,
    const float *head_norm, unsigned short *yn_f16, int T, int H
) {
    int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (t >= T || h >= H || d >= DH32) return;
    int D = H * DH32, hoff = h * DH32 + d, off = t * D + hoff;
    float yr = yc0_r[off] + yc1_r[off] + yc2_r[off] + yc3_r[off];
    float yi = yc0_i[off] + yc1_i[off] + yc2_i[off] + yc3_i[off];
    float s = warp_sum32(yr * yr + yi * yi);
    float sc = rsqrtf(s * (1.0f / DH32) + EPS) * head_norm[hoff];
    yn_f16[t * (2 * D) + hoff]     = f32_to_f16(yr * sc);
    yn_f16[t * (2 * D) + D + hoff] = f32_to_f16(yi * sc);
}

/* Residual add (from TC output (T, 2D)) + Norm -> FP16 (T, 2D) or planar FP32!
   Grid: T blocks x D threads. */
extern "C" __global__ void res_norm_to_f16_chunk(
    const float *tc_out, /* (T, 2D) */
    const float *res_r, const float *res_i,
    const float *norm_w,
    float *out_r, float *out_i, /* stores residual sum */
    unsigned short *norm_f16,   /* (T, 2D) FP16 if non-null */
    float *n_r, float *n_i,     /* (T, D) FP32 if non-null */
    int T, int D
) {
    int t = blockIdx.x, d = threadIdx.x;
    if (t >= T || d >= D) return;
    int off = t * D + d;
    float xr = res_r[off] + tc_out[t * (2 * D) + d];
    float xi = res_i[off] + tc_out[t * (2 * D) + D + d];
    out_r[off] = xr; out_i[off] = xi;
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
    float sc = sm[0] * norm_w[d];
    float nr = xr * sc, ni = xi * sc;
    if (norm_f16) {
        norm_f16[t * (2 * D) + d]     = f32_to_f16(nr);
        norm_f16[t * (2 * D) + D + d] = f32_to_f16(ni);
    }
    if (n_r) { n_r[off] = nr; n_i[off] = ni; }
}

/* Split-SwiGLU on TC-W12 output (T, 2*(2F)) -> FP16 [s_r, s_i] (T, 2F) for TC-W3!
   Layout of W12: real rows [0..F-1]=W1, [F..2F-1]=W2; imag rows [2F..3F-1]=W1, [3F..4F-1]=W2. */
extern "C" __global__ void swiglu_to_f16_chunk(
    const float *w12_out, unsigned short *s_f16, int T, int F
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * F) return;
    int t = idx / F, f = idx - t * F;
    const float *row = w12_out + (size_t)t * (size_t)(4 * F);
    float ur = row[f],          vr = row[F + f];
    float ui = row[2 * F + f],  vi = row[3 * F + f];
    float sr = (ur * sigmoidf_dev(ur)) * vr;
    float si = (ui * sigmoidf_dev(ui)) * vi;
    s_f16[t * (2 * F) + f]     = f32_to_f16(sr);
    s_f16[t * (2 * F) + F + f] = f32_to_f16(si);
}

extern "C" __global__ void advance_pos_kernel(int *d_pos, int T) {
    if (threadIdx.x == 0 && blockIdx.x == 0) d_pos[0] += T;
}
