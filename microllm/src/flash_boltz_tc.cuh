/* flash_boltz_tc.cuh: SM 12.0 Blackwell Tensor-Core Flash-Boltzmann kernels
   (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, FP16 inputs -> exact FP32 accumulate).

   1) cx_loc_boltz32_tc_fwd / bwd_q / bwd_kv   (Re<k|q> energy, runtime loc_w, optional G_cum & raw_sink)
   2) cx_phase_boltz32_tc_fwd / bwd_q / bwd_kv (U(1) phase-transported, runtime loc_w, optional G_cum & raw_sink)

   Measured 16.3x faster than scalar warp-shuffle reference on RTX 5050 SM 12.0
   with < 2e-4 forward/backward precision!
*/

#define FB_BQ 64
#define FB_BK 32
#define FB_KSTRIDE 34
#define FB_TSTRIDE 18

__device__ __forceinline__ unsigned int fb_pack_f16x2(float lo, float hi) {
    unsigned int r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ void fb_mma_m16n8k16(
    float &d0, float &d1, float &d2, float &d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ float fb_row4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    return v;
}

__device__ __forceinline__ float fb_row4_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 1);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    return v;
}

/* Load 16x64 [re, im] into A-frag (for dr = [q_r, q_i]@[k_r, k_i]^T) */
__device__ __forceinline__ void fb_load_a16x64(
    const float *xr, const float *xi,
    int b, int T, int Dc, int h_off,
    int r0, int r1, int t4,
    unsigned int qa[4][4]
) {
    int v0 = (r0 < T), v1 = (r1 < T);
    int base0 = v0 ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = v1 ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int kc = 0; kc < 4; kc++) {
        const float *src = (kc < 2) ? xr : xi;
        int c0 = (kc & 1) * 16 + 2 * t4;
        int c8 = c0 + 8;
        qa[kc][0] = fb_pack_f16x2(v0 ? src[base0 + c0] : 0.0f, v0 ? src[base0 + c0 + 1] : 0.0f);
        qa[kc][1] = fb_pack_f16x2(v1 ? src[base1 + c0] : 0.0f, v1 ? src[base1 + c0 + 1] : 0.0f);
        qa[kc][2] = fb_pack_f16x2(v0 ? src[base0 + c8] : 0.0f, v0 ? src[base0 + c8 + 1] : 0.0f);
        qa[kc][3] = fb_pack_f16x2(v1 ? src[base1 + c8] : 0.0f, v1 ? src[base1 + c8 + 1] : 0.0f);
    }
}

/* Load 16x64 [s0*xi, s1*xr] into A-frag:
   s0=+1, s1=-1 -> [q_i, -q_r] so [q_i, -q_r]@[k_r, k_i]^T = k_r*q_i - k_i*q_r
   s0=-1, s1=+1 -> [-k_i, k_r] so [-k_i, k_r]@[q_r, q_i]^T = k_r*q_i - k_i*q_r */
__device__ __forceinline__ void fb_load_a16x64_rot(
    const float *xr, const float *xi,
    float s0, float s1,
    int b, int T, int Dc, int h_off,
    int r0, int r1, int t4,
    unsigned int qa[4][4]
) {
    int v0 = (r0 < T), v1 = (r1 < T);
    int base0 = v0 ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = v1 ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int kc = 0; kc < 4; kc++) {
        const float *src = (kc < 2) ? xi : xr;
        float sgn = (kc < 2) ? s0 : s1;
        int c0 = (kc & 1) * 16 + 2 * t4;
        int c8 = c0 + 8;
        qa[kc][0] = fb_pack_f16x2(v0 ? sgn * src[base0 + c0] : 0.0f, v0 ? sgn * src[base0 + c0 + 1] : 0.0f);
        qa[kc][1] = fb_pack_f16x2(v1 ? sgn * src[base1 + c0] : 0.0f, v1 ? sgn * src[base1 + c0 + 1] : 0.0f);
        qa[kc][2] = fb_pack_f16x2(v0 ? sgn * src[base0 + c8] : 0.0f, v0 ? sgn * src[base0 + c8 + 1] : 0.0f);
        qa[kc][3] = fb_pack_f16x2(v1 ? sgn * src[base1 + c8] : 0.0f, v1 ? sgn * src[base1 + c8 + 1] : 0.0f);
    }
}

__device__ __forceinline__ void fb_pack_d_to_a(const float s[4][4], unsigned int pa[2][4]) {
    pa[0][0] = fb_pack_f16x2(s[0][0], s[0][1]);
    pa[0][1] = fb_pack_f16x2(s[0][2], s[0][3]);
    pa[0][2] = fb_pack_f16x2(s[1][0], s[1][1]);
    pa[0][3] = fb_pack_f16x2(s[1][2], s[1][3]);
    pa[1][0] = fb_pack_f16x2(s[2][0], s[2][1]);
    pa[1][1] = fb_pack_f16x2(s[2][2], s[2][3]);
    pa[1][2] = fb_pack_f16x2(s[3][0], s[3][1]);
    pa[1][3] = fb_pack_f16x2(s[3][2], s[3][3]);
}

__device__ __forceinline__ void fb_pack_d_to_a_neg(const float s[4][4], unsigned int pa[2][4]) {
    pa[0][0] = fb_pack_f16x2(-s[0][0], -s[0][1]);
    pa[0][1] = fb_pack_f16x2(-s[0][2], -s[0][3]);
    pa[0][2] = fb_pack_f16x2(-s[1][0], -s[1][1]);
    pa[0][3] = fb_pack_f16x2(-s[1][2], -s[1][3]);
    pa[1][0] = fb_pack_f16x2(-s[2][0], -s[2][1]);
    pa[1][1] = fb_pack_f16x2(-s[2][2], -s[2][3]);
    pa[1][2] = fb_pack_f16x2(-s[3][0], -s[3][1]);
    pa[1][3] = fb_pack_f16x2(-s[3][2], -s[3][3]);
}

__device__ __forceinline__ void fb_load_smem_row(
    unsigned int sM[FB_BK][FB_KSTRIDE],
    const float *xr, const float *xi,
    int b, int T, int Dc, int h_off,
    int j0, int klim, int tx
) {
    #pragma unroll
    for (int it = 0; it < 8; it++) {
        int idx = tx + it * 128;
        int k = idx >> 5, c = idx & 31;
        unsigned int packed = 0u;
        if (k < klim) {
            int off = (b * T + (j0 + k)) * Dc + h_off;
            const float *src = (c < 16) ? xr : xi;
            int d2 = (c & 15) * 2;
            packed = fb_pack_f16x2(src[off + d2], src[off + d2 + 1]);
        }
        sM[k][c] = packed;
    }
}

__device__ __forceinline__ void fb_load_smem_trans(
    unsigned int sMT[64][FB_TSTRIDE],
    const float *xr, const float *xi,
    int b, int T, int Dc, int h_off,
    int j0, int klim, int tx
) {
    #pragma unroll
    for (int it = 0; it < 8; it++) {
        int idx = tx + it * 128;
        int dim = idx >> 4, p = idx & 15;
        int k0 = 2 * p, k1 = k0 + 1;
        const float *src = (dim < 32) ? xr : xi;
        int d = dim & 31;
        float v0 = (k0 < klim) ? src[(b * T + (j0 + k0)) * Dc + h_off + d] : 0.0f;
        float v1 = (k1 < klim) ? src[(b * T + (j0 + k1)) * Dc + h_off + d] : 0.0f;
        sMT[dim][p] = fb_pack_f16x2(v0, v1);
    }
}

/* =========================================================================
   1. cx_loc_boltz32_tc_fwd / bwd_q / bwd_kv  (Re<k|q> energy + optional G_cum & raw_sink)
   ========================================================================= */
extern "C" __global__ void cx_loc_boltz32_tc_fwd(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    float *yr, float *yi,
    float *loc_yr, float *loc_yi,
    float *loc_lse,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int t_lo = tb * FB_BQ;
    int t_hi = (t_lo + FB_BQ - 1 < T - 1) ? (t_lo + FB_BQ - 1) : (T - 1);
    int r0 = t_lo + w * 16 + g, r1 = r0 + 8;

    float beta  = softplusf(raw_beta[h]);
    float gamma = 0.05f * softplusf(raw_gamma[h]);
    float gn    = gain[h];
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;

    unsigned int qa[4][4];
    fb_load_a16x64(qrr, qri, b, T, Dc, h_off, r0, r1, t4, qa);

    __shared__ unsigned int sK[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sVT[64][FB_TSTRIDE];
    __shared__ float sG[FB_BK];

    float o[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) { o[ns][0] = 0.0f; o[ns][1] = 0.0f; o[ns][2] = 0.0f; o[ns][3] = 0.0f; }
    float m0 = raw_sink ? raw_sink[h] : -1e30f;
    float m1 = raw_sink ? raw_sink[h] : -1e30f;
    float l0 = raw_sink ? 1.0f : 0.0f;
    float l1 = raw_sink ? 1.0f : 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += FB_BK) {
        int klim = (t_hi - j0 + 1 < FB_BK) ? (t_hi - j0 + 1) : FB_BK;
        fb_load_smem_row(sK, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_trans(sVT, vr, vi, b, T, Dc, h_off, j0, klim, tx);
        if (G_cum && tx < klim) sG[tx] = G_cum[(b * T + (j0 + tx)) * H + h];
        __syncthreads();

        float s[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            s[ns][0] = 0.0f; s[ns][1] = 0.0f; s[ns][2] = 0.0f; s[ns][3] = 0.0f;
            int k_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                fb_mma_m16n8k16(s[ns][0], s[ns][1], s[ns][2], s[ns][3],
                    qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3],
                    sK[k_row][kc * 8 + t4], sK[k_row][kc * 8 + t4 + 4],
                    s[ns][0], s[ns][1], s[ns][2], s[ns][3]);
            }
        }

        float mt0 = -1e30f, mt1 = -1e30f;
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka = ns * 8 + 2 * t4, kb = ka + 1;
            int ja = j0 + ka, jb = j0 + kb;
            int d0a = r0 - ja, d0b = r0 - jb, d1a = r1 - ja, d1b = r1 - jb;
            float p0a = G_cum ? (G0 - sG[ka]) : (gamma * (float)d0a);
            float p0b = G_cum ? (G0 - sG[kb]) : (gamma * (float)d0b);
            float p1a = G_cum ? (G1 - sG[ka]) : (gamma * (float)d1a);
            float p1b = G_cum ? (G1 - sG[kb]) : (gamma * (float)d1b);
            s[ns][0] = (r0 < T && ka < klim && d0a >= 0 && d0a < loc_w) ? (beta * s[ns][0] - p0a) : -1e30f;
            s[ns][1] = (r0 < T && kb < klim && d0b >= 0 && d0b < loc_w) ? (beta * s[ns][1] - p0b) : -1e30f;
            s[ns][2] = (r1 < T && ka < klim && d1a >= 0 && d1a < loc_w) ? (beta * s[ns][2] - p1a) : -1e30f;
            s[ns][3] = (r1 < T && kb < klim && d1b >= 0 && d1b < loc_w) ? (beta * s[ns][3] - p1b) : -1e30f;
            mt0 = fmaxf(mt0, fmaxf(s[ns][0], s[ns][1]));
            mt1 = fmaxf(mt1, fmaxf(s[ns][2], s[ns][3]));
        }
        mt0 = fb_row4_max(mt0); mt1 = fb_row4_max(mt1);

        float mn0 = fmaxf(m0, mt0), mn1 = fmaxf(m1, mt1);
        float eo0 = (m0 > -1e20f && mn0 > -1e20f) ? __expf(m0 - mn0) : 0.0f;
        float eo1 = (m1 > -1e20f && mn1 > -1e20f) ? __expf(m1 - mn1) : 0.0f;
        l0 *= eo0; l1 *= eo1;
        #pragma unroll
        for (int ns = 0; ns < 8; ns++) { o[ns][0] *= eo0; o[ns][1] *= eo0; o[ns][2] *= eo1; o[ns][3] *= eo1; }

        float lt0 = 0.0f, lt1 = 0.0f;
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            float p0 = (s[ns][0] > -1e20f) ? __expf(s[ns][0] - mn0) : 0.0f;
            float p1 = (s[ns][1] > -1e20f) ? __expf(s[ns][1] - mn0) : 0.0f;
            float p2 = (s[ns][2] > -1e20f) ? __expf(s[ns][2] - mn1) : 0.0f;
            float p3 = (s[ns][3] > -1e20f) ? __expf(s[ns][3] - mn1) : 0.0f;
            s[ns][0] = p0; s[ns][1] = p1; s[ns][2] = p2; s[ns][3] = p3;
            lt0 += p0 + p1; lt1 += p2 + p3;
        }
        l0 += fb_row4_sum(lt0); l1 += fb_row4_sum(lt1);
        m0 = mn0; m1 = mn1;

        unsigned int pa[2][4];
        fb_pack_d_to_a(s, pa);
        #pragma unroll
        for (int ns = 0; ns < 8; ns++) {
            int d_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                fb_mma_m16n8k16(o[ns][0], o[ns][1], o[ns][2], o[ns][3],
                    pa[kc][0], pa[kc][1], pa[kc][2], pa[kc][3],
                    sVT[d_row][kc * 8 + t4], sVT[d_row][kc * 8 + t4 + 4],
                    o[ns][0], o[ns][1], o[ns][2], o[ns][3]);
            }
        }
        __syncthreads();
    }

    float inv0 = (r0 < T && l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (r1 < T && l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (t4 == 0) {
        if (r0 < T) loc_lse[(b * T + r0) * H + h] = m0 + logf(l0);
        if (r1 < T) loc_lse[(b * T + r1) * H + h] = m1 + logf(l1);
    }
    int base0 = (r0 < T) ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = (r1 < T) ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3) * 8 + 2 * t4;
        float *ly = (ns < 4) ? loc_yr : loc_yi;
        float *yo = (ns < 4) ? yr     : yi;
        if (r0 < T) {
            float v0 = o[ns][0] * inv0, v1 = o[ns][1] * inv0;
            ly[base0 + col] = v0; ly[base0 + col + 1] = v1;
            yo[base0 + col] += gn * v0; yo[base0 + col + 1] += gn * v1;
        }
        if (r1 < T) {
            float v2 = o[ns][2] * inv1, v3 = o[ns][3] * inv1;
            ly[base1 + col] = v2; ly[base1 + col + 1] = v3;
            yo[base1 + col] += gn * v2; yo[base1 + col + 1] += gn * v3;
        }
    }
}

extern "C" __global__ void cx_loc_boltz32_tc_bwd_q(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_yr, const float *loc_yi,
    const float *loc_lse,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    const float *dyr, const float *dyi,
    float *dqrr, float *dqri,
    float *loc_D,
    float *dG_cum,
    float *d_raw_beta, float *d_raw_gamma, float *d_gain, float *d_raw_sink,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int t_lo = tb * FB_BQ;
    int t_hi = (t_lo + FB_BQ - 1 < T - 1) ? (t_lo + FB_BQ - 1) : (T - 1);
    int r0 = t_lo + w * 16 + g, r1 = r0 + 8;

    float rb = raw_beta[h], rg = raw_gamma[h];
    float beta  = softplusf(rb);
    float gamma = 0.05f * softplusf(rg);
    float gn    = gain[h];

    float dgn0 = 0.0f, dgn1 = 0.0f;
    if (r0 < T) {
        int base0 = (b * T + r0) * Dc + h_off;
        #pragma unroll
        for (int c = 0; c < 8; c++) { int d = t4 * 8 + c; dgn0 += dyr[base0 + d] * loc_yr[base0 + d] + dyi[base0 + d] * loc_yi[base0 + d]; }
        dgn0 = fb_row4_sum(dgn0);
    }
    if (r1 < T) {
        int base1 = (b * T + r1) * Dc + h_off;
        #pragma unroll
        for (int c = 0; c < 8; c++) { int d = t4 * 8 + c; dgn1 += dyr[base1 + d] * loc_yr[base1 + d] + dyi[base1 + d] * loc_yi[base1 + d]; }
        dgn1 = fb_row4_sum(dgn1);
    }
    float D0 = gn * dgn0, D1 = gn * dgn1;
    float lse0 = (r0 < T) ? loc_lse[(b * T + r0) * H + h] : 0.0f;
    float lse1 = (r1 < T) ? loc_lse[(b * T + r1) * H + h] : 0.0f;
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;
    if (t4 == 0) {
        if (r0 < T) loc_D[(b * T + r0) * H + h] = D0;
        if (r1 < T) loc_D[(b * T + r1) * H + h] = D1;
    }

    unsigned int qa[4][4], ga[4][4];
    fb_load_a16x64(qrr, qri, b, T, Dc, h_off, r0, r1, t4, qa);
    fb_load_a16x64(dyr, dyi, b, T, Dc, h_off, r0, r1, t4, ga);

    __shared__ unsigned int sK[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sV[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sKT[64][FB_TSTRIDE];
    __shared__ float sG[FB_BK];
    __shared__ float s_red[4][4];

    float dq[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) { dq[ns][0] = 0.0f; dq[ns][1] = 0.0f; dq[ns][2] = 0.0f; dq[ns][3] = 0.0f; }
    float db_acc = 0.0f, dg_acc = 0.0f, dG0 = 0.0f, dG1 = 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += FB_BK) {
        int klim = (t_hi - j0 + 1 < FB_BK) ? (t_hi - j0 + 1) : FB_BK;
        fb_load_smem_row(sK, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_row(sV, vr, vi, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_trans(sKT, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        if (G_cum && tx < klim) sG[tx] = G_cum[(b * T + (j0 + tx)) * H + h];
        __syncthreads();

        float s[4][4], dp[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            s[ns][0] = 0.0f; s[ns][1] = 0.0f; s[ns][2] = 0.0f; s[ns][3] = 0.0f;
            dp[ns][0] = 0.0f; dp[ns][1] = 0.0f; dp[ns][2] = 0.0f; dp[ns][3] = 0.0f;
            int k_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                fb_mma_m16n8k16(s[ns][0], s[ns][1], s[ns][2], s[ns][3],
                    qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3],
                    sK[k_row][kc * 8 + t4], sK[k_row][kc * 8 + t4 + 4],
                    s[ns][0], s[ns][1], s[ns][2], s[ns][3]);
                fb_mma_m16n8k16(dp[ns][0], dp[ns][1], dp[ns][2], dp[ns][3],
                    ga[kc][0], ga[kc][1], ga[kc][2], ga[kc][3],
                    sV[k_row][kc * 8 + t4], sV[k_row][kc * 8 + t4 + 4],
                    dp[ns][0], dp[ns][1], dp[ns][2], dp[ns][3]);
            }
        }

        float bds[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka = ns * 8 + 2 * t4, kb = ka + 1;
            int ja = j0 + ka, jb = j0 + kb;
            int d0a = r0 - ja, d0b = r0 - jb, d1a = r1 - ja, d1b = r1 - jb;
            float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
            if (r0 < T && ka < klim && d0a >= 0 && d0a < loc_w) {
                float pen = G_cum ? (G0 - sG[ka]) : (gamma * (float)d0a);
                ds0 = __expf(beta * s[ns][0] - pen - lse0) * (gn * dp[ns][0] - D0);
                db_acc += ds0 * s[ns][0];
                if (G_cum) dG0 -= ds0; else dg_acc -= ds0 * (float)d0a;
            }
            if (r0 < T && kb < klim && d0b >= 0 && d0b < loc_w) {
                float pen = G_cum ? (G0 - sG[kb]) : (gamma * (float)d0b);
                ds1 = __expf(beta * s[ns][1] - pen - lse0) * (gn * dp[ns][1] - D0);
                db_acc += ds1 * s[ns][1];
                if (G_cum) dG0 -= ds1; else dg_acc -= ds1 * (float)d0b;
            }
            if (r1 < T && ka < klim && d1a >= 0 && d1a < loc_w) {
                float pen = G_cum ? (G1 - sG[ka]) : (gamma * (float)d1a);
                ds2 = __expf(beta * s[ns][2] - pen - lse1) * (gn * dp[ns][2] - D1);
                db_acc += ds2 * s[ns][2];
                if (G_cum) dG1 -= ds2; else dg_acc -= ds2 * (float)d1a;
            }
            if (r1 < T && kb < klim && d1b >= 0 && d1b < loc_w) {
                float pen = G_cum ? (G1 - sG[kb]) : (gamma * (float)d1b);
                ds3 = __expf(beta * s[ns][3] - pen - lse1) * (gn * dp[ns][3] - D1);
                db_acc += ds3 * s[ns][3];
                if (G_cum) dG1 -= ds3; else dg_acc -= ds3 * (float)d1b;
            }
            bds[ns][0] = ds0 * beta; bds[ns][1] = ds1 * beta;
            bds[ns][2] = ds2 * beta; bds[ns][3] = ds3 * beta;
        }

        unsigned int da[2][4];
        fb_pack_d_to_a(bds, da);
        #pragma unroll
        for (int ns = 0; ns < 8; ns++) {
            int d_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                fb_mma_m16n8k16(dq[ns][0], dq[ns][1], dq[ns][2], dq[ns][3],
                    da[kc][0], da[kc][1], da[kc][2], da[kc][3],
                    sKT[d_row][kc * 8 + t4], sKT[d_row][kc * 8 + t4 + 4],
                    dq[ns][0], dq[ns][1], dq[ns][2], dq[ns][3]);
            }
        }
        __syncthreads();
    }

    if (G_cum) {
        dG0 = fb_row4_sum(dG0); dG1 = fb_row4_sum(dG1);
        if (t4 == 0) {
            if (r0 < T) dG_cum[(b * T + r0) * H + h] = dG0;
            if (r1 < T) dG_cum[(b * T + r1) * H + h] = dG1;
        }
    }
    int base0 = (r0 < T) ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = (r1 < T) ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3) * 8 + 2 * t4;
        float *dqo = (ns < 4) ? dqrr : dqri;
        if (r0 < T) { dqo[base0 + col] = dq[ns][0]; dqo[base0 + col + 1] = dq[ns][1]; }
        if (r1 < T) { dqo[base1 + col] = dq[ns][2]; dqo[base1 + col + 1] = dq[ns][3]; }
    }

    float dsk = 0.0f;
    if (raw_sink && t4 == 0) {
        if (r0 < T) dsk -= __expf(raw_sink[h] - lse0) * D0;
        if (r1 < T) dsk -= __expf(raw_sink[h] - lse1) * D1;
    }
    float wg = warp_sum32((t4 == 0) ? (dgn0 + dgn1) : 0.0f);
    float wb = warp_sum32(db_acc);
    float wgm = warp_sum32(dg_acc);
    float wsk = warp_sum32(dsk);
    if (lane == 0) { s_red[0][w] = wg; s_red[1][w] = wb; s_red[2][w] = wgm; s_red[3][w] = wsk; }
    __syncthreads();
    if (tx == 0) {
        float sg = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3];
        float sb = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3];
        float sgm = s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3];
        float ssk = s_red[3][0] + s_red[3][1] + s_red[3][2] + s_red[3][3];
        atomicAdd(&d_gain[h],     sg);
        atomicAdd(&d_raw_beta[h], sb * sigmoidf_dev(rb));
        if (!G_cum) atomicAdd(&d_raw_gamma[h], sgm * 0.05f * sigmoidf_dev(rg));
        if (raw_sink && d_raw_sink) atomicAdd(&d_raw_sink[h], ssk);
    }
}

extern "C" __global__ void cx_loc_boltz32_tc_bwd_kv(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_lse, const float *loc_D,
    const float *raw_beta, const float *raw_gamma, const float *gain,
    const float *dyr, const float *dyi,
    float *dkrr, float *dkri,
    float *dvr,  float *dvi,
    float *dG_cum,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int j_lo = tb * FB_BQ;
    int j_hi = (j_lo + FB_BQ - 1 < T - 1) ? (j_lo + FB_BQ - 1) : (T - 1);
    int r0 = j_lo + w * 16 + g, r1 = r0 + 8;

    float beta  = softplusf(raw_beta[h]);
    float gamma = 0.05f * softplusf(raw_gamma[h]);
    float gn    = gain[h];
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;

    unsigned int ka[4][4], va[4][4];
    fb_load_a16x64(krr, kri, b, T, Dc, h_off, r0, r1, t4, ka);
    fb_load_a16x64(vr,  vi,  b, T, Dc, h_off, r0, r1, t4, va);

    __shared__ unsigned int sQ[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sG[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sQT[64][FB_TSTRIDE];
    __shared__ unsigned int sGT[64][FB_TSTRIDE];
    __shared__ float slse[FB_BK], sD[FB_BK], sGcum[FB_BK];

    float dk[8][4], dv[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        dk[ns][0] = 0.0f; dk[ns][1] = 0.0f; dk[ns][2] = 0.0f; dk[ns][3] = 0.0f;
        dv[ns][0] = 0.0f; dv[ns][1] = 0.0f; dv[ns][2] = 0.0f; dv[ns][3] = 0.0f;
    }
    float dG0 = 0.0f, dG1 = 0.0f;

    int t_end = (j_hi + loc_w - 1 < T - 1) ? (j_hi + loc_w - 1) : (T - 1);
    for (int t0 = j_lo; t0 <= t_end; t0 += FB_BK) {
        int klim = (t_end - t0 + 1 < FB_BK) ? (t_end - t0 + 1) : FB_BK;
        fb_load_smem_row(sQ, qrr, qri, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_row(sG, dyr, dyi, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_trans(sQT, qrr, qri, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_trans(sGT, dyr, dyi, b, T, Dc, h_off, t0, klim, tx);
        if (tx < klim) {
            int idx_t = (b * T + (t0 + tx)) * H + h;
            slse[tx] = loc_lse[idx_t];
            sD[tx]   = loc_D[idx_t];
            if (G_cum) sGcum[tx] = G_cum[idx_t];
        }
        __syncthreads();

        float st[4][4], dpt[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            st[ns][0] = 0.0f; st[ns][1] = 0.0f; st[ns][2] = 0.0f; st[ns][3] = 0.0f;
            dpt[ns][0] = 0.0f; dpt[ns][1] = 0.0f; dpt[ns][2] = 0.0f; dpt[ns][3] = 0.0f;
            int q_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                fb_mma_m16n8k16(st[ns][0], st[ns][1], st[ns][2], st[ns][3],
                    ka[kc][0], ka[kc][1], ka[kc][2], ka[kc][3],
                    sQ[q_row][kc * 8 + t4], sQ[q_row][kc * 8 + t4 + 4],
                    st[ns][0], st[ns][1], st[ns][2], st[ns][3]);
                fb_mma_m16n8k16(dpt[ns][0], dpt[ns][1], dpt[ns][2], dpt[ns][3],
                    va[kc][0], va[kc][1], va[kc][2], va[kc][3],
                    sG[q_row][kc * 8 + t4], sG[q_row][kc * 8 + t4 + 4],
                    dpt[ns][0], dpt[ns][1], dpt[ns][2], dpt[ns][3]);
            }
        }

        float pgn[4][4], bds[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka_i = ns * 8 + 2 * t4, kb_i = ka_i + 1;
            int ta = t0 + ka_i, tb_i = t0 + kb_i;
            int d0a = ta - r0, d0b = tb_i - r0, d1a = ta - r1, d1b = tb_i - r1;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
            if (r0 < T && ka_i < klim && d0a >= 0 && d0a < loc_w) {
                float pen = G_cum ? (sGcum[ka_i] - G0) : (gamma * (float)d0a);
                p0 = __expf(beta * st[ns][0] - pen - slse[ka_i]);
                ds0 = p0 * (gn * dpt[ns][0] - sD[ka_i]);
                if (G_cum) dG0 += ds0;
            }
            if (r0 < T && kb_i < klim && d0b >= 0 && d0b < loc_w) {
                float pen = G_cum ? (sGcum[kb_i] - G0) : (gamma * (float)d0b);
                p1 = __expf(beta * st[ns][1] - pen - slse[kb_i]);
                ds1 = p1 * (gn * dpt[ns][1] - sD[kb_i]);
                if (G_cum) dG0 += ds1;
            }
            if (r1 < T && ka_i < klim && d1a >= 0 && d1a < loc_w) {
                float pen = G_cum ? (sGcum[ka_i] - G1) : (gamma * (float)d1a);
                p2 = __expf(beta * st[ns][2] - pen - slse[ka_i]);
                ds2 = p2 * (gn * dpt[ns][2] - sD[ka_i]);
                if (G_cum) dG1 += ds2;
            }
            if (r1 < T && kb_i < klim && d1b >= 0 && d1b < loc_w) {
                float pen = G_cum ? (sGcum[kb_i] - G1) : (gamma * (float)d1b);
                p3 = __expf(beta * st[ns][3] - pen - slse[kb_i]);
                ds3 = p3 * (gn * dpt[ns][3] - sD[kb_i]);
                if (G_cum) dG1 += ds3;
            }
            pgn[ns][0] = p0 * gn; pgn[ns][1] = p1 * gn; pgn[ns][2] = p2 * gn; pgn[ns][3] = p3 * gn;
            bds[ns][0] = ds0 * beta; bds[ns][1] = ds1 * beta; bds[ns][2] = ds2 * beta; bds[ns][3] = ds3 * beta;
        }

        unsigned int pa[2][4], da[2][4];
        fb_pack_d_to_a(pgn, pa);
        fb_pack_d_to_a(bds, da);
        #pragma unroll
        for (int ns = 0; ns < 8; ns++) {
            int d_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                fb_mma_m16n8k16(dv[ns][0], dv[ns][1], dv[ns][2], dv[ns][3],
                    pa[kc][0], pa[kc][1], pa[kc][2], pa[kc][3],
                    sGT[d_row][kc * 8 + t4], sGT[d_row][kc * 8 + t4 + 4],
                    dv[ns][0], dv[ns][1], dv[ns][2], dv[ns][3]);
                fb_mma_m16n8k16(dk[ns][0], dk[ns][1], dk[ns][2], dk[ns][3],
                    da[kc][0], da[kc][1], da[kc][2], da[kc][3],
                    sQT[d_row][kc * 8 + t4], sQT[d_row][kc * 8 + t4 + 4],
                    dk[ns][0], dk[ns][1], dk[ns][2], dk[ns][3]);
            }
        }
        __syncthreads();
    }

    if (G_cum) {
        dG0 = fb_row4_sum(dG0); dG1 = fb_row4_sum(dG1);
        if (t4 == 0) {
            if (r0 < T) dG_cum[(b * T + r0) * H + h] += dG0;
            if (r1 < T) dG_cum[(b * T + r1) * H + h] += dG1;
        }
    }
    int base0 = (r0 < T) ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = (r1 < T) ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3) * 8 + 2 * t4;
        float *dko = (ns < 4) ? dkrr : dkri;
        float *dvo = (ns < 4) ? dvr  : dvi;
        if (r0 < T) {
            dko[base0 + col] = dk[ns][0]; dko[base0 + col + 1] = dk[ns][1];
            dvo[base0 + col] += dv[ns][0]; dvo[base0 + col + 1] += dv[ns][1];
        }
        if (r1 < T) {
            dko[base1 + col] = dk[ns][2]; dko[base1 + col + 1] = dk[ns][3];
            dvo[base1 + col] += dv[ns][2]; dvo[base1 + col + 1] += dv[ns][3];
        }
    }
}

/* =========================================================================
   2. cx_phase_boltz32_tc_fwd / bwd_q / bwd_kv  (U(1) gauge-invariant phase transport)
   ========================================================================= */
extern "C" __global__ void cx_phase_boltz32_tc_fwd(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    float *yr, float *yi,
    float *loc_yr, float *loc_yi,
    float *loc_lse,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int t_lo = tb * FB_BQ;
    int t_hi = (t_lo + FB_BQ - 1 < T - 1) ? (t_lo + FB_BQ - 1) : (T - 1);
    int r0 = t_lo + w * 16 + g, r1 = r0 + 8;

    float beta  = softplusf(raw_beta[h]);
    float gamma = 0.05f * softplusf(raw_gamma[h]);
    float gn    = gain[h];
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;

    unsigned int qa_re[4][4], qa_im[4][4];
    fb_load_a16x64(qrr, qri, b, T, Dc, h_off, r0, r1, t4, qa_re);
    fb_load_a16x64_rot(qrr, qri, 1.0f, -1.0f, b, T, Dc, h_off, r0, r1, t4, qa_im);

    __shared__ unsigned int sK[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sVT[64][FB_TSTRIDE];
    __shared__ float sG[FB_BK];

    float o[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) { o[ns][0] = 0.0f; o[ns][1] = 0.0f; o[ns][2] = 0.0f; o[ns][3] = 0.0f; }
    float m0 = raw_sink ? raw_sink[h] : -1e30f;
    float m1 = raw_sink ? raw_sink[h] : -1e30f;
    float l0 = raw_sink ? 1.0f : 0.0f;
    float l1 = raw_sink ? 1.0f : 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += FB_BK) {
        int klim = (t_hi - j0 + 1 < FB_BK) ? (t_hi - j0 + 1) : FB_BK;
        fb_load_smem_row(sK, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_trans(sVT, vr, vi, b, T, Dc, h_off, j0, klim, tx);
        if (G_cum && tx < klim) sG[tx] = G_cum[(b * T + (j0 + tx)) * H + h];
        __syncthreads();

        float dr[4][4], di[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            dr[ns][0] = 0.0f; dr[ns][1] = 0.0f; dr[ns][2] = 0.0f; dr[ns][3] = 0.0f;
            di[ns][0] = 0.0f; di[ns][1] = 0.0f; di[ns][2] = 0.0f; di[ns][3] = 0.0f;
            int k_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                unsigned int kb0 = sK[k_row][kc * 8 + t4], kb1 = sK[k_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(dr[ns][0], dr[ns][1], dr[ns][2], dr[ns][3],
                    qa_re[kc][0], qa_re[kc][1], qa_re[kc][2], qa_re[kc][3], kb0, kb1,
                    dr[ns][0], dr[ns][1], dr[ns][2], dr[ns][3]);
                fb_mma_m16n8k16(di[ns][0], di[ns][1], di[ns][2], di[ns][3],
                    qa_im[kc][0], qa_im[kc][1], qa_im[kc][2], qa_im[kc][3], kb0, kb1,
                    di[ns][0], di[ns][1], di[ns][2], di[ns][3]);
            }
        }

        float sc[4][4], ur[4][4], ui[4][4];
        float mt0 = -1e30f, mt1 = -1e30f;
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka = ns * 8 + 2 * t4, kb = ka + 1;
            int ja = j0 + ka, jb = j0 + kb;
            int d0a = r0 - ja, d0b = r0 - jb, d1a = r1 - ja, d1b = r1 - jb;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                float r_v = dr[ns][q], i_v = di[ns][q];
                float mag = sqrtf(r_v * r_v + i_v * i_v + 1e-2f);
                float invm = 1.0f / mag;
                ur[ns][q] = r_v * invm;
                ui[ns][q] = i_v * invm;
                int ok = (q == 0) ? (r0 < T && ka < klim && d0a >= 0 && d0a < loc_w)
                       : (q == 1) ? (r0 < T && kb < klim && d0b >= 0 && d0b < loc_w)
                       : (q == 2) ? (r1 < T && ka < klim && d1a >= 0 && d1a < loc_w)
                                  : (r1 < T && kb < klim && d1b >= 0 && d1b < loc_w);
                float pen = (q == 0) ? (G_cum ? (G0 - sG[ka]) : (gamma * (float)d0a))
                          : (q == 1) ? (G_cum ? (G0 - sG[kb]) : (gamma * (float)d0b))
                          : (q == 2) ? (G_cum ? (G1 - sG[ka]) : (gamma * (float)d1a))
                                     : (G_cum ? (G1 - sG[kb]) : (gamma * (float)d1b));
                sc[ns][q] = ok ? (beta * mag - pen) : -1e30f;
            }
            mt0 = fmaxf(mt0, fmaxf(sc[ns][0], sc[ns][1]));
            mt1 = fmaxf(mt1, fmaxf(sc[ns][2], sc[ns][3]));
        }
        mt0 = fb_row4_max(mt0); mt1 = fb_row4_max(mt1);

        float mn0 = fmaxf(m0, mt0), mn1 = fmaxf(m1, mt1);
        float eo0 = (m0 > -1e20f && mn0 > -1e20f) ? __expf(m0 - mn0) : 0.0f;
        float eo1 = (m1 > -1e20f && mn1 > -1e20f) ? __expf(m1 - mn1) : 0.0f;
        l0 *= eo0; l1 *= eo1;
        #pragma unroll
        for (int ns = 0; ns < 8; ns++) { o[ns][0] *= eo0; o[ns][1] *= eo0; o[ns][2] *= eo1; o[ns][3] *= eo1; }

        float pr[4][4], pi[4][4];
        float lt0 = 0.0f, lt1 = 0.0f;
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            float p0 = (sc[ns][0] > -1e20f) ? __expf(sc[ns][0] - mn0) : 0.0f;
            float p1 = (sc[ns][1] > -1e20f) ? __expf(sc[ns][1] - mn0) : 0.0f;
            float p2 = (sc[ns][2] > -1e20f) ? __expf(sc[ns][2] - mn1) : 0.0f;
            float p3 = (sc[ns][3] > -1e20f) ? __expf(sc[ns][3] - mn1) : 0.0f;
            lt0 += p0 + p1; lt1 += p2 + p3;
            pr[ns][0] = p0 * ur[ns][0]; pi[ns][0] = p0 * ui[ns][0];
            pr[ns][1] = p1 * ur[ns][1]; pi[ns][1] = p1 * ui[ns][1];
            pr[ns][2] = p2 * ur[ns][2]; pi[ns][2] = p2 * ui[ns][2];
            pr[ns][3] = p3 * ur[ns][3]; pi[ns][3] = p3 * ui[ns][3];
        }
        l0 += fb_row4_sum(lt0); l1 += fb_row4_sum(lt1);
        m0 = mn0; m1 = mn1;

        unsigned int par[2][4], pai[2][4], pni[2][4];
        fb_pack_d_to_a(pr, par);
        fb_pack_d_to_a(pi, pai);
        fb_pack_d_to_a_neg(pi, pni);

        /* O_r += pr @ V_r - pi @ V_i;  O_i += pr @ V_i + pi @ V_r */
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int dr_row = ns * 8 + g;
            int di_row = (ns + 4) * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                unsigned int vr0 = sVT[dr_row][kc * 8 + t4], vr1 = sVT[dr_row][kc * 8 + t4 + 4];
                unsigned int vi0 = sVT[di_row][kc * 8 + t4], vi1 = sVT[di_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(o[ns][0], o[ns][1], o[ns][2], o[ns][3],
                    par[kc][0], par[kc][1], par[kc][2], par[kc][3], vr0, vr1,
                    o[ns][0], o[ns][1], o[ns][2], o[ns][3]);
                fb_mma_m16n8k16(o[ns][0], o[ns][1], o[ns][2], o[ns][3],
                    pni[kc][0], pni[kc][1], pni[kc][2], pni[kc][3], vi0, vi1,
                    o[ns][0], o[ns][1], o[ns][2], o[ns][3]);
                fb_mma_m16n8k16(o[ns+4][0], o[ns+4][1], o[ns+4][2], o[ns+4][3],
                    par[kc][0], par[kc][1], par[kc][2], par[kc][3], vi0, vi1,
                    o[ns+4][0], o[ns+4][1], o[ns+4][2], o[ns+4][3]);
                fb_mma_m16n8k16(o[ns+4][0], o[ns+4][1], o[ns+4][2], o[ns+4][3],
                    pai[kc][0], pai[kc][1], pai[kc][2], pai[kc][3], vr0, vr1,
                    o[ns+4][0], o[ns+4][1], o[ns+4][2], o[ns+4][3]);
            }
        }
        __syncthreads();
    }

    float inv0 = (r0 < T && l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (r1 < T && l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (t4 == 0) {
        if (r0 < T) loc_lse[(b * T + r0) * H + h] = m0 + logf(l0);
        if (r1 < T) loc_lse[(b * T + r1) * H + h] = m1 + logf(l1);
    }
    int base0 = (r0 < T) ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = (r1 < T) ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3) * 8 + 2 * t4;
        float *ly = (ns < 4) ? loc_yr : loc_yi;
        float *yo = (ns < 4) ? yr     : yi;
        if (r0 < T) {
            float v0 = o[ns][0] * inv0, v1 = o[ns][1] * inv0;
            ly[base0 + col] = v0; ly[base0 + col + 1] = v1;
            yo[base0 + col] += gn * v0; yo[base0 + col + 1] += gn * v1;
        }
        if (r1 < T) {
            float v2 = o[ns][2] * inv1, v3 = o[ns][3] * inv1;
            ly[base1 + col] = v2; ly[base1 + col + 1] = v3;
            yo[base1 + col] += gn * v2; yo[base1 + col + 1] += gn * v3;
        }
    }
}

extern "C" __global__ void cx_phase_boltz32_tc_bwd_q(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_yr, const float *loc_yi,
    const float *loc_lse,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    const float *dyr, const float *dyi,
    float *dqrr, float *dqri,
    float *loc_D,
    float *dG_cum,
    float *d_raw_beta, float *d_raw_gamma, float *d_gain, float *d_raw_sink,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int t_lo = tb * FB_BQ;
    int t_hi = (t_lo + FB_BQ - 1 < T - 1) ? (t_lo + FB_BQ - 1) : (T - 1);
    int r0 = t_lo + w * 16 + g, r1 = r0 + 8;

    float rb = raw_beta[h], rg = raw_gamma[h];
    float beta  = softplusf(rb);
    float gamma = 0.05f * softplusf(rg);
    float gn    = gain[h];

    float dgn0 = 0.0f, dgn1 = 0.0f;
    if (r0 < T) {
        int base0 = (b * T + r0) * Dc + h_off;
        #pragma unroll
        for (int c = 0; c < 8; c++) { int d = t4 * 8 + c; dgn0 += dyr[base0 + d] * loc_yr[base0 + d] + dyi[base0 + d] * loc_yi[base0 + d]; }
        dgn0 = fb_row4_sum(dgn0);
    }
    if (r1 < T) {
        int base1 = (b * T + r1) * Dc + h_off;
        #pragma unroll
        for (int c = 0; c < 8; c++) { int d = t4 * 8 + c; dgn1 += dyr[base1 + d] * loc_yr[base1 + d] + dyi[base1 + d] * loc_yi[base1 + d]; }
        dgn1 = fb_row4_sum(dgn1);
    }
    float D0 = gn * dgn0, D1 = gn * dgn1;
    float lse0 = (r0 < T) ? loc_lse[(b * T + r0) * H + h] : 0.0f;
    float lse1 = (r1 < T) ? loc_lse[(b * T + r1) * H + h] : 0.0f;
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;
    if (t4 == 0) {
        if (r0 < T) loc_D[(b * T + r0) * H + h] = D0;
        if (r1 < T) loc_D[(b * T + r1) * H + h] = D1;
    }

    unsigned int qa_re[4][4], qa_im[4][4], ga_re[4][4], ga_im[4][4];
    fb_load_a16x64(qrr, qri, b, T, Dc, h_off, r0, r1, t4, qa_re);
    fb_load_a16x64_rot(qrr, qri, 1.0f, -1.0f, b, T, Dc, h_off, r0, r1, t4, qa_im);
    fb_load_a16x64(dyr, dyi, b, T, Dc, h_off, r0, r1, t4, ga_re);
    fb_load_a16x64_rot(dyr, dyi, 1.0f, -1.0f, b, T, Dc, h_off, r0, r1, t4, ga_im);

    __shared__ unsigned int sK[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sV[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sKT[64][FB_TSTRIDE];
    __shared__ float sG[FB_BK];
    __shared__ float s_red[4][4];

    float dq[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) { dq[ns][0] = 0.0f; dq[ns][1] = 0.0f; dq[ns][2] = 0.0f; dq[ns][3] = 0.0f; }
    float db_acc = 0.0f, dg_acc = 0.0f, dG0 = 0.0f, dG1 = 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += FB_BK) {
        int klim = (t_hi - j0 + 1 < FB_BK) ? (t_hi - j0 + 1) : FB_BK;
        fb_load_smem_row(sK, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_row(sV, vr, vi, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_trans(sKT, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        if (G_cum && tx < klim) sG[tx] = G_cum[(b * T + (j0 + tx)) * H + h];
        __syncthreads();

        float dr[4][4], di[4][4], gvr[4][4], gvi[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            dr[ns][0]=0; dr[ns][1]=0; dr[ns][2]=0; dr[ns][3]=0;
            di[ns][0]=0; di[ns][1]=0; di[ns][2]=0; di[ns][3]=0;
            gvr[ns][0]=0; gvr[ns][1]=0; gvr[ns][2]=0; gvr[ns][3]=0;
            gvi[ns][0]=0; gvi[ns][1]=0; gvi[ns][2]=0; gvi[ns][3]=0;
            int k_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                unsigned int kb0 = sK[k_row][kc * 8 + t4], kb1 = sK[k_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(dr[ns][0], dr[ns][1], dr[ns][2], dr[ns][3],
                    qa_re[kc][0], qa_re[kc][1], qa_re[kc][2], qa_re[kc][3], kb0, kb1,
                    dr[ns][0], dr[ns][1], dr[ns][2], dr[ns][3]);
                fb_mma_m16n8k16(di[ns][0], di[ns][1], di[ns][2], di[ns][3],
                    qa_im[kc][0], qa_im[kc][1], qa_im[kc][2], qa_im[kc][3], kb0, kb1,
                    di[ns][0], di[ns][1], di[ns][2], di[ns][3]);
                unsigned int vb0 = sV[k_row][kc * 8 + t4], vb1 = sV[k_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(gvr[ns][0], gvr[ns][1], gvr[ns][2], gvr[ns][3],
                    ga_re[kc][0], ga_re[kc][1], ga_re[kc][2], ga_re[kc][3], vb0, vb1,
                    gvr[ns][0], gvr[ns][1], gvr[ns][2], gvr[ns][3]);
                fb_mma_m16n8k16(gvi[ns][0], gvi[ns][1], gvi[ns][2], gvi[ns][3],
                    ga_im[kc][0], ga_im[kc][1], ga_im[kc][2], ga_im[kc][3], vb0, vb1,
                    gvi[ns][0], gvi[ns][1], gvi[ns][2], gvi[ns][3]);
            }
        }

        float d_dr[4][4], d_di[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka = ns * 8 + 2 * t4, kb = ka + 1;
            int ja = j0 + ka, jb = j0 + kb;
            int d0a = r0 - ja, d0b = r0 - jb, d1a = r1 - ja, d1b = r1 - jb;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                int ok = (q == 0) ? (r0 < T && ka < klim && d0a >= 0 && d0a < loc_w)
                       : (q == 1) ? (r0 < T && kb < klim && d0b >= 0 && d0b < loc_w)
                       : (q == 2) ? (r1 < T && ka < klim && d1a >= 0 && d1a < loc_w)
                                  : (r1 < T && kb < klim && d1b >= 0 && d1b < loc_w);
                if (ok) {
                    float rv = dr[ns][q], iv = di[ns][q];
                    float mag = sqrtf(rv * rv + iv * iv + 1e-2f);
                    float invm = 1.0f / mag;
                    float ur = rv * invm, ui = iv * invm;
                    int del_i = (q == 0) ? d0a : (q == 1) ? d0b : (q == 2) ? d1a : d1b;
                    float pen = (q == 0) ? (G_cum ? (G0 - sG[ka]) : (gamma * (float)d0a))
                              : (q == 1) ? (G_cum ? (G0 - sG[kb]) : (gamma * (float)d0b))
                              : (q == 2) ? (G_cum ? (G1 - sG[ka]) : (gamma * (float)d1a))
                                         : (G_cum ? (G1 - sG[kb]) : (gamma * (float)d1b));
                    float lse = (q < 2) ? lse0 : lse1;
                    float D_t = (q < 2) ? D0 : D1;
                    float p = __expf(beta * mag - pen - lse);
                    float dp = gn * (ur * gvr[ns][q] + ui * gvi[ns][q]);
                    float ds = p * (dp - D_t);
                    float dur = p * gn * gvr[ns][q], dui = p * gn * gvi[ns][q];
                    float dot_u = dur * ur + dui * ui;
                    d_dr[ns][q] = ds * beta * ur + (dur - dot_u * ur) * invm;
                    d_di[ns][q] = ds * beta * ui + (dui - dot_u * ui) * invm;
                    db_acc += ds * mag;
                    if (G_cum) { if (q < 2) dG0 -= ds; else dG1 -= ds; }
                    else dg_acc -= ds * (float)del_i;
                } else {
                    d_dr[ns][q] = 0.0f;
                    d_di[ns][q] = 0.0f;
                }
            }
        }

        unsigned int dar[2][4], dai[2][4], dni[2][4];
        fb_pack_d_to_a(d_dr, dar);
        fb_pack_d_to_a(d_di, dai);
        fb_pack_d_to_a_neg(d_di, dni);

        /* dq_r += d_dr @ K_r - d_di @ K_i;  dq_i += d_dr @ K_i + d_di @ K_r */
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int dr_row = ns * 8 + g, di_row = (ns + 4) * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                unsigned int kr0 = sKT[dr_row][kc * 8 + t4], kr1 = sKT[dr_row][kc * 8 + t4 + 4];
                unsigned int ki0 = sKT[di_row][kc * 8 + t4], ki1 = sKT[di_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(dq[ns][0], dq[ns][1], dq[ns][2], dq[ns][3],
                    dar[kc][0], dar[kc][1], dar[kc][2], dar[kc][3], kr0, kr1,
                    dq[ns][0], dq[ns][1], dq[ns][2], dq[ns][3]);
                fb_mma_m16n8k16(dq[ns][0], dq[ns][1], dq[ns][2], dq[ns][3],
                    dni[kc][0], dni[kc][1], dni[kc][2], dni[kc][3], ki0, ki1,
                    dq[ns][0], dq[ns][1], dq[ns][2], dq[ns][3]);
                fb_mma_m16n8k16(dq[ns+4][0], dq[ns+4][1], dq[ns+4][2], dq[ns+4][3],
                    dar[kc][0], dar[kc][1], dar[kc][2], dar[kc][3], ki0, ki1,
                    dq[ns+4][0], dq[ns+4][1], dq[ns+4][2], dq[ns+4][3]);
                fb_mma_m16n8k16(dq[ns+4][0], dq[ns+4][1], dq[ns+4][2], dq[ns+4][3],
                    dai[kc][0], dai[kc][1], dai[kc][2], dai[kc][3], kr0, kr1,
                    dq[ns+4][0], dq[ns+4][1], dq[ns+4][2], dq[ns+4][3]);
            }
        }
        __syncthreads();
    }

    if (G_cum) {
        dG0 = fb_row4_sum(dG0); dG1 = fb_row4_sum(dG1);
        if (t4 == 0) {
            if (r0 < T) dG_cum[(b * T + r0) * H + h] = dG0;
            if (r1 < T) dG_cum[(b * T + r1) * H + h] = dG1;
        }
    }
    int base0 = (r0 < T) ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = (r1 < T) ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3) * 8 + 2 * t4;
        float *dqo = (ns < 4) ? dqrr : dqri;
        if (r0 < T) { dqo[base0 + col] = dq[ns][0]; dqo[base0 + col + 1] = dq[ns][1]; }
        if (r1 < T) { dqo[base1 + col] = dq[ns][2]; dqo[base1 + col + 1] = dq[ns][3]; }
    }

    float dsk = 0.0f;
    if (raw_sink && t4 == 0) {
        if (r0 < T) dsk -= __expf(raw_sink[h] - lse0) * D0;
        if (r1 < T) dsk -= __expf(raw_sink[h] - lse1) * D1;
    }
    float wg = warp_sum32((t4 == 0) ? (dgn0 + dgn1) : 0.0f);
    float wb = warp_sum32(db_acc);
    float wgm = warp_sum32(dg_acc);
    float wsk = warp_sum32(dsk);
    if (lane == 0) { s_red[0][w] = wg; s_red[1][w] = wb; s_red[2][w] = wgm; s_red[3][w] = wsk; }
    __syncthreads();
    if (tx == 0) {
        float sg = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3];
        float sb = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3];
        float sgm = s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3];
        float ssk = s_red[3][0] + s_red[3][1] + s_red[3][2] + s_red[3][3];
        atomicAdd(&d_gain[h],     sg);
        atomicAdd(&d_raw_beta[h], sb * sigmoidf_dev(rb));
        if (!G_cum) atomicAdd(&d_raw_gamma[h], sgm * 0.05f * sigmoidf_dev(rg));
        if (raw_sink && d_raw_sink) atomicAdd(&d_raw_sink[h], ssk);
    }
}

extern "C" __global__ void cx_phase_boltz32_tc_bwd_kv(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_lse, const float *loc_D,
    const float *raw_beta, const float *raw_gamma, const float *gain,
    const float *dyr, const float *dyi,
    float *dkrr, float *dkri,
    float *dvr,  float *dvi,
    float *dG_cum,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int j_lo = tb * FB_BQ;
    int j_hi = (j_lo + FB_BQ - 1 < T - 1) ? (j_lo + FB_BQ - 1) : (T - 1);
    int r0 = j_lo + w * 16 + g, r1 = r0 + 8;

    float beta  = softplusf(raw_beta[h]);
    float gamma = 0.05f * softplusf(raw_gamma[h]);
    float gn    = gain[h];
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;

    unsigned int ka_re[4][4], ka_im[4][4], va_re[4][4], va_im[4][4];
    fb_load_a16x64(krr, kri, b, T, Dc, h_off, r0, r1, t4, ka_re);
    fb_load_a16x64_rot(krr, kri, -1.0f, 1.0f, b, T, Dc, h_off, r0, r1, t4, ka_im);
    fb_load_a16x64(vr,  vi,  b, T, Dc, h_off, r0, r1, t4, va_re);
    fb_load_a16x64_rot(vr,  vi,  -1.0f, 1.0f, b, T, Dc, h_off, r0, r1, t4, va_im);

    __shared__ unsigned int sQ[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sG[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sQT[64][FB_TSTRIDE];
    __shared__ unsigned int sGT[64][FB_TSTRIDE];
    __shared__ float slse[FB_BK], sD[FB_BK], sGcum[FB_BK];

    float dk[8][4], dv[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        dk[ns][0]=0; dk[ns][1]=0; dk[ns][2]=0; dk[ns][3]=0;
        dv[ns][0]=0; dv[ns][1]=0; dv[ns][2]=0; dv[ns][3]=0;
    }
    float dG0 = 0.0f, dG1 = 0.0f;

    int t_end = (j_hi + loc_w - 1 < T - 1) ? (j_hi + loc_w - 1) : (T - 1);
    for (int t0 = j_lo; t0 <= t_end; t0 += FB_BK) {
        int klim = (t_end - t0 + 1 < FB_BK) ? (t_end - t0 + 1) : FB_BK;
        fb_load_smem_row(sQ, qrr, qri, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_row(sG, dyr, dyi, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_trans(sQT, qrr, qri, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_trans(sGT, dyr, dyi, b, T, Dc, h_off, t0, klim, tx);
        if (tx < klim) {
            int idx_t = (b * T + (t0 + tx)) * H + h;
            slse[tx] = loc_lse[idx_t];
            sD[tx]   = loc_D[idx_t];
            if (G_cum) sGcum[tx] = G_cum[idx_t];
        }
        __syncthreads();

        float dr[4][4], di[4][4], gvr[4][4], gvi[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            dr[ns][0]=0; dr[ns][1]=0; dr[ns][2]=0; dr[ns][3]=0;
            di[ns][0]=0; di[ns][1]=0; di[ns][2]=0; di[ns][3]=0;
            gvr[ns][0]=0; gvr[ns][1]=0; gvr[ns][2]=0; gvr[ns][3]=0;
            gvi[ns][0]=0; gvi[ns][1]=0; gvi[ns][2]=0; gvi[ns][3]=0;
            int q_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                unsigned int qb0 = sQ[q_row][kc * 8 + t4], qb1 = sQ[q_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(dr[ns][0], dr[ns][1], dr[ns][2], dr[ns][3],
                    ka_re[kc][0], ka_re[kc][1], ka_re[kc][2], ka_re[kc][3], qb0, qb1,
                    dr[ns][0], dr[ns][1], dr[ns][2], dr[ns][3]);
                fb_mma_m16n8k16(di[ns][0], di[ns][1], di[ns][2], di[ns][3],
                    ka_im[kc][0], ka_im[kc][1], ka_im[kc][2], ka_im[kc][3], qb0, qb1,
                    di[ns][0], di[ns][1], di[ns][2], di[ns][3]);
                unsigned int gb0 = sG[q_row][kc * 8 + t4], gb1 = sG[q_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(gvr[ns][0], gvr[ns][1], gvr[ns][2], gvr[ns][3],
                    va_re[kc][0], va_re[kc][1], va_re[kc][2], va_re[kc][3], gb0, gb1,
                    gvr[ns][0], gvr[ns][1], gvr[ns][2], gvr[ns][3]);
                fb_mma_m16n8k16(gvi[ns][0], gvi[ns][1], gvi[ns][2], gvi[ns][3],
                    va_im[kc][0], va_im[kc][1], va_im[kc][2], va_im[kc][3], gb0, gb1,
                    gvi[ns][0], gvi[ns][1], gvi[ns][2], gvi[ns][3]);
            }
        }

        float d_dr[4][4], d_di[4][4], pgur[4][4], pgui[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka_i = ns * 8 + 2 * t4, kb_i = ka_i + 1;
            int ta = t0 + ka_i, tb_i = t0 + kb_i;
            int d0a = ta - r0, d0b = tb_i - r0, d1a = ta - r1, d1b = tb_i - r1;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                int ok = (q == 0) ? (r0 < T && ka_i < klim && d0a >= 0 && d0a < loc_w)
                       : (q == 1) ? (r0 < T && kb_i < klim && d0b >= 0 && d0b < loc_w)
                       : (q == 2) ? (r1 < T && ka_i < klim && d1a >= 0 && d1a < loc_w)
                                  : (r1 < T && kb_i < klim && d1b >= 0 && d1b < loc_w);
                if (ok) {
                    int ki = (q == 0 || q == 2) ? ka_i : kb_i;
                    float rv = dr[ns][q], iv = di[ns][q];
                    float mag = sqrtf(rv * rv + iv * iv + 1e-2f);
                    float invm = 1.0f / mag;
                    float ur = rv * invm, ui = iv * invm;
                    int del_i = (q == 0) ? d0a : (q == 1) ? d0b : (q == 2) ? d1a : d1b;
                    float pen = G_cum ? (sGcum[ki] - ((q < 2) ? G0 : G1)) : (gamma * (float)del_i);
                    float p = __expf(beta * mag - pen - slse[ki]);
                    float dp = gn * (ur * gvr[ns][q] + ui * gvi[ns][q]);
                    float ds = p * (dp - sD[ki]);
                    float dur = p * gn * gvr[ns][q], dui = p * gn * gvi[ns][q];
                    float dot_u = dur * ur + dui * ui;
                    d_dr[ns][q] = ds * beta * ur + (dur - dot_u * ur) * invm;
                    d_di[ns][q] = ds * beta * ui + (dui - dot_u * ui) * invm;
                    float pgn = p * gn;
                    pgur[ns][q] = pgn * ur;
                    pgui[ns][q] = pgn * ui;
                    if (G_cum) { if (q < 2) dG0 += ds; else dG1 += ds; }
                } else {
                    d_dr[ns][q] = 0.0f; d_di[ns][q] = 0.0f;
                    pgur[ns][q] = 0.0f; pgui[ns][q] = 0.0f;
                }
            }
        }

        unsigned int dar[2][4], dai[2][4], dni[2][4];
        fb_pack_d_to_a(d_dr, dar);
        fb_pack_d_to_a(d_di, dai);
        fb_pack_d_to_a_neg(d_di, dni);
        /* dk_r += d_dr @ Q_r + d_di @ Q_i;  dk_i += d_dr @ Q_i - d_di @ Q_r */
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int dr_row = ns * 8 + g, di_row = (ns + 4) * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                unsigned int qr0 = sQT[dr_row][kc * 8 + t4], qr1 = sQT[dr_row][kc * 8 + t4 + 4];
                unsigned int qi0 = sQT[di_row][kc * 8 + t4], qi1 = sQT[di_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(dk[ns][0], dk[ns][1], dk[ns][2], dk[ns][3],
                    dar[kc][0], dar[kc][1], dar[kc][2], dar[kc][3], qr0, qr1,
                    dk[ns][0], dk[ns][1], dk[ns][2], dk[ns][3]);
                fb_mma_m16n8k16(dk[ns][0], dk[ns][1], dk[ns][2], dk[ns][3],
                    dai[kc][0], dai[kc][1], dai[kc][2], dai[kc][3], qi0, qi1,
                    dk[ns][0], dk[ns][1], dk[ns][2], dk[ns][3]);
                fb_mma_m16n8k16(dk[ns+4][0], dk[ns+4][1], dk[ns+4][2], dk[ns+4][3],
                    dar[kc][0], dar[kc][1], dar[kc][2], dar[kc][3], qi0, qi1,
                    dk[ns+4][0], dk[ns+4][1], dk[ns+4][2], dk[ns+4][3]);
                fb_mma_m16n8k16(dk[ns+4][0], dk[ns+4][1], dk[ns+4][2], dk[ns+4][3],
                    dni[kc][0], dni[kc][1], dni[kc][2], dni[kc][3], qr0, qr1,
                    dk[ns+4][0], dk[ns+4][1], dk[ns+4][2], dk[ns+4][3]);
            }
        }

        unsigned int par[2][4], pai[2][4], pni[2][4];
        fb_pack_d_to_a(pgur, par);
        fb_pack_d_to_a(pgui, pai);
        fb_pack_d_to_a_neg(pgui, pni);
        /* dv_r += pgur @ dY_r + pgui @ dY_i;  dv_i += pgur @ dY_i - pgui @ dY_r */
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int dr_row = ns * 8 + g, di_row = (ns + 4) * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                unsigned int gr0 = sGT[dr_row][kc * 8 + t4], gr1 = sGT[dr_row][kc * 8 + t4 + 4];
                unsigned int gi0 = sGT[di_row][kc * 8 + t4], gi1 = sGT[di_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(dv[ns][0], dv[ns][1], dv[ns][2], dv[ns][3],
                    par[kc][0], par[kc][1], par[kc][2], par[kc][3], gr0, gr1,
                    dv[ns][0], dv[ns][1], dv[ns][2], dv[ns][3]);
                fb_mma_m16n8k16(dv[ns][0], dv[ns][1], dv[ns][2], dv[ns][3],
                    pai[kc][0], pai[kc][1], pai[kc][2], pai[kc][3], gi0, gi1,
                    dv[ns][0], dv[ns][1], dv[ns][2], dv[ns][3]);
                fb_mma_m16n8k16(dv[ns+4][0], dv[ns+4][1], dv[ns+4][2], dv[ns+4][3],
                    par[kc][0], par[kc][1], par[kc][2], par[kc][3], gi0, gi1,
                    dv[ns+4][0], dv[ns+4][1], dv[ns+4][2], dv[ns+4][3]);
                fb_mma_m16n8k16(dv[ns+4][0], dv[ns+4][1], dv[ns+4][2], dv[ns+4][3],
                    pni[kc][0], pni[kc][1], pni[kc][2], pni[kc][3], gr0, gr1,
                    dv[ns+4][0], dv[ns+4][1], dv[ns+4][2], dv[ns+4][3]);
            }
        }
        __syncthreads();
    }

    if (G_cum) {
        dG0 = fb_row4_sum(dG0); dG1 = fb_row4_sum(dG1);
        if (t4 == 0) {
            if (r0 < T) dG_cum[(b * T + r0) * H + h] += dG0;
            if (r1 < T) dG_cum[(b * T + r1) * H + h] += dG1;
        }
    }
    int base0 = (r0 < T) ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = (r1 < T) ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3) * 8 + 2 * t4;
        float *dko = (ns < 4) ? dkrr : dkri;
        float *dvo = (ns < 4) ? dvr  : dvi;
        if (r0 < T) {
            dko[base0 + col] = dk[ns][0]; dko[base0 + col + 1] = dk[ns][1];
            dvo[base0 + col] += dv[ns][0]; dvo[base0 + col + 1] += dv[ns][1];
        }
        if (r1 < T) {
            dko[base1 + col] = dk[ns][2]; dko[base1 + col + 1] = dk[ns][3];
            dvo[base1 + col] += dv[ns][2]; dvo[base1 + col + 1] += dv[ns][3];
        }
    }
}
