/* =========================================================================
   ridge_kernels.cu (v3 - FP16 Oracle): Native FP16-Storage (64 KiB for H=8,
   32 KiB for H=4) Multi-Contributor Complex Spinor Ridge Kernels (SM 12.0)

   FP16-as-Oracle Design:
     1. State (G, B) stored natively in packed FP16 half2 (uint32 per complex):
          G: uint32[H * 1024] = 4 KiB/head (32 KiB for H=8, 16 KiB for H=4)
          B: uint32[H * 1024] = 4 KiB/head (32 KiB for H=8, 16 KiB for H=4)
          Total active working memory = 64 KiB (H=8) / 32 KiB (H=4)!
     2. Each thread in 256-thread head block (32 rows x 8 lanes/row) loads its
        4 complex entries of G_h or B_h in ONE single uint4 (LDG.E.128)!
     3. FP16 storage + FP32 register accumulation (matching Blackwell FP16
        Tensor Cores) with ZERO FP64 instructions and IEEE __fdiv_rn.
     4. Active-vocab compacted FP16 emb_T (256 KiB, p[v] >= 1e-6f) cuts online
        GPS residual memory traffic by ~10-20x on real code distributions.
   ========================================================================= */

#define EPS 1e-6f
#define VOCAB 256
#define DH32 32

struct GpuRidgeParams {
    float lambda;
    float alpha;
    float gamma;
    float weight;
    int K;
    int enabled;
    int use_adj_res; /* 0 = base logits residual, 1 = self-consistent adj logits */
    int pad;
};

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

__device__ __forceinline__ unsigned int pack_u32_f16(float a, float b) {
    /* Clamp safely inside FP16 normal range [-65504, 65504] to prevent Inf on huge streams */
    a = fminf(fmaxf(a, -65000.0f), 65000.0f);
    b = fminf(fmaxf(b, -65000.0f), 65000.0f);
    return (unsigned int)f32_to_f16(a) | ((unsigned int)f32_to_f16(b) << 16);
}

__device__ __forceinline__ void unpack_u32_f16(unsigned int packed, float *lo, float *hi) {
    *lo = f16_to_f32((unsigned short)(packed & 0xffffu));
    *hi = f16_to_f32((unsigned short)(packed >> 16));
}

__device__ __forceinline__ float warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float reduce8(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

/* =========================================================================
   Core device solver: 256 threads (32 rows x 8 lanes/row) solve one head:
     (G_h + lambda I) u_K = phi_h,  dpsi_h = B_h u_K
   Loads G_h in ONE uint4 (LDG.E.128) per thread, unpacks to 8 regs, runs
   K-step PCG with zero global/SMEM reloads of G_h, then loads B_h in ONE uint4!
   ========================================================================= */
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

/* =========================================================================
   1. Utility & FP16 Shard Operations (64 KiB total for H=8, 32 KiB for H=4)
   ========================================================================= */

extern "C" __global__ void ridge_pack_emb_T(
    const float * __restrict__ emb_r, const float * __restrict__ emb_i,
    unsigned int * __restrict__ emb_T, int H
) {
    int h = blockIdx.x, a = blockIdx.y, v = threadIdx.x;
    if (h >= H || a >= DH32 || v >= VOCAB) return;
    int D = H * DH32;
    int c = h * DH32 + a;
    emb_T[(h * DH32 + a) * VOCAB + v] = pack_u32_f16(emb_r[v * D + c], emb_i[v * D + c]);
}

extern "C" __global__ void ridge_zero_state(unsigned int *G, unsigned int *B, int H) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = H * 1024;
    if (i < total) {
        G[i] = 0u;
        B[i] = 0u;
    }
}

/* Commutative weighted FP16 shard merge on GPU: dst = wa * A + wb * B */
extern "C" __global__ void ridge_merge_shards(
    const unsigned int * __restrict__ Ga, const unsigned int * __restrict__ Ba,
    const unsigned int * __restrict__ Gb, const unsigned int * __restrict__ Bb,
    unsigned int * __restrict__ Gdst, unsigned int * __restrict__ Bdst,
    float wa, float wb, int H
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = H * 1024;
    if (i < total) {
        float gar, gai, gbr, gbi, bar, bai, bbr, bbi;
        unpack_u32_f16(Ga[i], &gar, &gai);
        unpack_u32_f16(Gb[i], &gbr, &gbi);
        unpack_u32_f16(Ba[i], &bar, &bai);
        unpack_u32_f16(Bb[i], &bbr, &bbi);
        Gdst[i] = pack_u32_f16(fmaf(wa, gar, wb * gbr), fmaf(wa, gai, wb * gbi));
        Bdst[i] = pack_u32_f16(fmaf(wa, bar, wb * bbr), fmaf(wa, bai, wb * bbi));
    }
}

/* =========================================================================
   2. Pure Standalone Solver (grid = (H, T), block = 256)
   ========================================================================= */
extern "C" __global__ void ridge_solve_only(
    const unsigned int * __restrict__ G, const unsigned int * __restrict__ B,
    const float * __restrict__ phi_r, const float * __restrict__ phi_i,
    float * __restrict__ dpsi_r, float * __restrict__ dpsi_i,
    float * __restrict__ res_norm_out,
    float lambda, int K, int want_cert, int H, int T
) {
    int h = blockIdx.x, t = blockIdx.y;
    if (h >= H || t >= T) return;
    int D = H * DH32;
    int tid = threadIdx.x;
    __shared__ float s_phir[32], s_phii[32], s_yr[32], s_yi[32];
    if (tid < 32) {
        int off = t * D + h * DH32 + tid;
        s_phir[tid] = phi_r[off];
        s_phii[tid] = phi_i[off];
    }
    __syncthreads();
    float rn = 0.0f;
    ridge_pcg_head_256(G, B, h, lambda, K, want_cert, s_phir, s_phii, s_yr, s_yi, &rn);
    if (tid < 32) {
        int off = t * D + h * DH32 + tid;
        dpsi_r[off] = s_yr[tid];
        dpsi_i[off] = s_yi[tid];
    }
    if (want_cert && res_norm_out && tid == 0) {
        res_norm_out[t * H + h] = rn;
    }
}

/* =========================================================================
   3. Fused T=1 CUDA-Graph Kernels
   ========================================================================= */
extern "C" __global__ void ridge_norm_solve_t1(
    const float * __restrict__ cur_r, const float * __restrict__ cur_i,
    const float * __restrict__ norm_f,
    const unsigned int * __restrict__ G, const unsigned int * __restrict__ B,
    const GpuRidgeParams * __restrict__ prm,
    float * __restrict__ psi_r, float * __restrict__ psi_i,
    float * __restrict__ phi_r, float * __restrict__ phi_i,
    float * __restrict__ dpsi_r, float * __restrict__ dpsi_i,
    float * __restrict__ res_norm_out,
    int H
) {
    int h = blockIdx.x;
    if (h >= H) return;
    int D = H * DH32;
    int tid = threadIdx.x;
    int w = tid >> 5, lane = tid & 31;

    __shared__ float sm[8];
    float acc = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float r = cur_r[d], im = cur_i[d];
        acc += r * r + im * im;
    }
    acc = warp_sum32(acc);
    if (lane == 0) sm[w] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : 0.0f;
        v = warp_sum32(v);
        if (tid == 0) sm[0] = rsqrtf(v / (float)D + EPS);
    }
    __syncthreads();
    float ir = sm[0];

    __shared__ float s_phir[32], s_phii[32], s_yr[32], s_yi[32];
    if (tid < 32) {
        int c = h * DH32 + tid;
        float sc = ir * norm_f[c];
        float pr = cur_r[c] * sc;
        float pi = cur_i[c] * sc;
        psi_r[c] = pr;
        psi_i[c] = pi;
        float n2 = warp_sum32(pr * pr + pi * pi);
        float invn = (n2 > 1e-24f) ? rsqrtf(n2) : 0.0f;
        float fr = pr * invn, fi = pi * invn;
        s_phir[tid] = fr;
        s_phii[tid] = fi;
        phi_r[c] = fr;
        phi_i[c] = fi;
    }
    __syncthreads();

    if (!prm->enabled) {
        if (tid < 32) {
            int c = h * DH32 + tid;
            dpsi_r[c] = 0.0f;
            dpsi_i[c] = 0.0f;
        }
        return;
    }

    float rn = 0.0f;
    ridge_pcg_head_256(G, B, h, prm->lambda, prm->K, res_norm_out != nullptr,
                       s_phir, s_phii, s_yr, s_yi, &rn);
    if (tid < 32) {
        int c = h * DH32 + tid;
        dpsi_r[c] = s_yr[tid];
        dpsi_i[c] = s_yi[tid];
    }
    if (res_norm_out && tid == 0) res_norm_out[h] = rn;
}

extern "C" __global__ void ridge_dual_lm_t1_f16(
    const float * __restrict__ psi_r, const float * __restrict__ psi_i,
    const float * __restrict__ dpsi_r, const float * __restrict__ dpsi_i,
    const unsigned int * __restrict__ Wlm,
    const GpuRidgeParams * __restrict__ prm,
    float * __restrict__ logits_base,
    float * __restrict__ logits_adj,
    int * __restrict__ d_pos,
    int D
) {
    __shared__ float sp_r[256], sp_i[256], sd_r[256], sd_i[256];
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    for (int d = tid; d < D; d += blockDim.x) {
        sp_r[d] = psi_r[d];  sp_i[d] = psi_i[d];
        sd_r[d] = dpsi_r[d]; sd_i[d] = dpsi_i[d];
    }
    __syncthreads();

    int row = blockIdx.x * nw + w;
    if (row < VOCAB) {
        const uint4 *W4 = reinterpret_cast<const uint4 *>(Wlm + row * D);
        int k4 = D >> 2;
        float ab = 0.0f, ad = 0.0f;
        for (int i = lane; i < k4; i += 32) {
            uint4 p = W4[i];
            int k = i << 2;
            float wr, wi;
            unpack_u32_f16(p.x, &wr, &wi);
            ab = fmaf(sp_r[k],     wr, fmaf(-sp_i[k],     wi, ab));
            ad = fmaf(sd_r[k],     wr, fmaf(-sd_i[k],     wi, ad));
            unpack_u32_f16(p.y, &wr, &wi);
            ab = fmaf(sp_r[k + 1], wr, fmaf(-sp_i[k + 1], wi, ab));
            ad = fmaf(sd_r[k + 1], wr, fmaf(-sd_i[k + 1], wi, ad));
            unpack_u32_f16(p.z, &wr, &wi);
            ab = fmaf(sp_r[k + 2], wr, fmaf(-sp_i[k + 2], wi, ab));
            ad = fmaf(sd_r[k + 2], wr, fmaf(-sd_i[k + 2], wi, ad));
            unpack_u32_f16(p.w, &wr, &wi);
            ab = fmaf(sp_r[k + 3], wr, fmaf(-sp_i[k + 3], wi, ab));
            ad = fmaf(sd_r[k + 3], wr, fmaf(-sd_i[k + 3], wi, ad));
        }
        ab = warp_sum32(ab);
        ad = warp_sum32(ad);
        if (lane == 0) {
            float alpha = prm->enabled ? prm->alpha : 0.0f;
            logits_base[row] = ab;
            logits_adj[row]  = fmaf(alpha, ad, ab);
        }
    }
    if (blockIdx.x == 0 && tid == 0) d_pos[0] += 1;
}

/* Fused T=1 Active-Vocab FP16 GPS Residual + FP16 Rank-1 Hermitian Update (1x uint4 R/W!) */
extern "C" __global__ void ridge_update_t1(
    const int * __restrict__ d_target,
    const float * __restrict__ logits_base,
    const float * __restrict__ logits_adj,
    const unsigned int * __restrict__ emb_T,
    const float * __restrict__ phi_r, const float * __restrict__ phi_i,
    unsigned int * __restrict__ G, unsigned int * __restrict__ B,
    const GpuRidgeParams * __restrict__ prm,
    int H
) {
    int h = blockIdx.x;
    if (h >= H) return;
    int tid = threadIdx.x;
    int row = tid >> 3, cg = tid & 7, b0 = cg << 2;
    int w_id = tid >> 5, lane = tid & 31;

    __shared__ float sm[8];
    __shared__ int s_n_act;
    __shared__ unsigned short s_act_v[256];
    __shared__ float s_act_p[256];
    __shared__ float s_phir[32], s_phii[32], s_rr[32], s_ri[32];

    const float *lg = prm->use_adj_res ? logits_adj : logits_base;
    float lv = lg[tid];
    float mx = lv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    if (lane == 0) sm[w_id] = mx;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : -1e30f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
        if (tid == 0) sm[0] = v;
    }
    __syncthreads();
    float ev = expf(lv - sm[0]);
    float s = warp_sum32(ev);
    if (lane == 0) sm[w_id] = s;
    if (tid == 0) s_n_act = 0;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : 0.0f;
        v = warp_sum32(v);
        if (tid == 0) sm[0] = __fdiv_rn(1.0f, v);
    }
    __syncthreads();

    float pv = ev * sm[0];
    if (pv >= 1e-6f) {
        int idx = atomicAdd(&s_n_act, 1);
        s_act_v[idx] = (unsigned short)tid;
        s_act_p[idx] = pv;
    }
    if (tid < 32) {
        int c = h * DH32 + tid;
        s_phir[tid] = phi_r[c];
        s_phii[tid] = phi_i[c];
    }
    __syncthreads();

    int n_act = s_n_act;
    const unsigned int *e_row = emb_T + (h * DH32 + row) * VOCAB;
    float er_acc = 0.0f, ei_acc = 0.0f;
    for (int k = cg; k < n_act; k += 8) {
        float pk = s_act_p[k];
        float er, ei;
        unpack_u32_f16(e_row[s_act_v[k]], &er, &ei);
        er_acc = fmaf(pk, er, er_acc);
        ei_acc = fmaf(pk, ei, ei_acc);
    }
    er_acc = reduce8(er_acc);
    ei_acc = reduce8(ei_acc);
    int target = d_target[0];
    if (cg == 0) {
        float eyr, eyi;
        unpack_u32_f16(e_row[target], &eyr, &eyi);
        s_rr[row] = eyr - er_acc;
        s_ri[row] = eyi - ei_acc;
    }
    __syncthreads();

    float gamma = prm->gamma;
    float w = prm->weight;
    float wpr = w * s_phir[row], wpi = w * s_phii[row];
    float wrr = w * s_rr[row],   wri = w * s_ri[row];

    float pb0r = s_phir[b0],     pb0i = s_phii[b0];
    float pb1r = s_phir[b0 + 1], pb1i = s_phii[b0 + 1];
    float pb2r = s_phir[b0 + 2], pb2i = s_phii[b0 + 2];
    float pb3r = s_phir[b0 + 3], pb3i = s_phii[b0 + 3];

    uint4 *Gh4 = reinterpret_cast<uint4 *>(G + h * 1024);
    uint4 *Bh4 = reinterpret_cast<uint4 *>(B + h * 1024);
    int g_idx = (row << 3) + cg;

    uint4 gp = Gh4[g_idx];
    float g0r, g0i, g1r, g1i, g2r, g2i, g3r, g3i;
    unpack_u32_f16(gp.x, &g0r, &g0i); unpack_u32_f16(gp.y, &g1r, &g1i);
    unpack_u32_f16(gp.z, &g2r, &g2i); unpack_u32_f16(gp.w, &g3r, &g3i);
    g0r = fmaf(gamma, g0r, fmaf(wpr, pb0r,  wpi * pb0i));
    g0i = fmaf(gamma, g0i, fmaf(wpi, pb0r, -wpr * pb0i));
    g1r = fmaf(gamma, g1r, fmaf(wpr, pb1r,  wpi * pb1i));
    g1i = fmaf(gamma, g1i, fmaf(wpi, pb1r, -wpr * pb1i));
    g2r = fmaf(gamma, g2r, fmaf(wpr, pb2r,  wpi * pb2i));
    g2i = fmaf(gamma, g2i, fmaf(wpi, pb2r, -wpr * pb2i));
    g3r = fmaf(gamma, g3r, fmaf(wpr, pb3r,  wpi * pb3i));
    g3i = fmaf(gamma, g3i, fmaf(wpi, pb3r, -wpr * pb3i));
    Gh4[g_idx] = make_uint4(pack_u32_f16(g0r, g0i), pack_u32_f16(g1r, g1i),
                            pack_u32_f16(g2r, g2i), pack_u32_f16(g3r, g3i));

    uint4 bp = Bh4[g_idx];
    float b0r, b0i, b1r, b1i, b2r, b2i, b3r, b3i;
    unpack_u32_f16(bp.x, &b0r, &b0i); unpack_u32_f16(bp.y, &b1r, &b1i);
    unpack_u32_f16(bp.z, &b2r, &b2i); unpack_u32_f16(bp.w, &b3r, &b3i);
    b0r = fmaf(gamma, b0r, fmaf(wrr, pb0r,  wri * pb0i));
    b0i = fmaf(gamma, b0i, fmaf(wri, pb0r, -wrr * pb0i));
    b1r = fmaf(gamma, b1r, fmaf(wrr, pb1r,  wri * pb1i));
    b1i = fmaf(gamma, b1i, fmaf(wri, pb1r, -wrr * pb1i));
    b2r = fmaf(gamma, b2r, fmaf(wrr, pb2r,  wri * pb2i));
    b2i = fmaf(gamma, b2i, fmaf(wri, pb2r, -wrr * pb2i));
    b3r = fmaf(gamma, b3r, fmaf(wrr, pb3r,  wri * pb3i));
    b3i = fmaf(gamma, b3i, fmaf(wri, pb3r, -wrr * pb3i));
    Bh4[g_idx] = make_uint4(pack_u32_f16(b0r, b0i), pack_u32_f16(b1r, b1i),
                            pack_u32_f16(b2r, b2i), pack_u32_f16(b3r, b3i));
}

/* =========================================================================
   4. Fused FP16-TC Chunk / Speculative Verification Kernels
   ========================================================================= */
extern "C" __global__ void ridge_solve_add_chunk(
    const unsigned short * __restrict__ x_f16,
    const unsigned int * __restrict__ G, const unsigned int * __restrict__ B,
    const GpuRidgeParams * __restrict__ prm,
    float * __restrict__ c_phi_r, float * __restrict__ c_phi_i,
    unsigned short * __restrict__ x_adj_f16,
    int H, int T
) {
    int h = blockIdx.x, t = blockIdx.y;
    if (h >= H || t >= T) return;
    int D = H * DH32;
    int tid = threadIdx.x;

    __shared__ float s_psir[32], s_psii[32], s_phir[32], s_phii[32], s_yr[32], s_yi[32];
    const unsigned short *row_in = x_f16 + t * (2 * D);
    if (tid < 32) {
        int c = h * DH32 + tid;
        float pr = f16_to_f32(row_in[c]);
        float pi = f16_to_f32(row_in[D + c]);
        s_psir[tid] = pr;
        s_psii[tid] = pi;
        float n2 = warp_sum32(pr * pr + pi * pi);
        float invn = (n2 > 1e-24f) ? rsqrtf(n2) : 0.0f;
        float fr = pr * invn, fi = pi * invn;
        s_phir[tid] = fr;
        s_phii[tid] = fi;
        c_phi_r[t * D + c] = fr;
        c_phi_i[t * D + c] = fi;
    }
    __syncthreads();

    unsigned short *row_out = x_adj_f16 + t * (2 * D);
    if (!prm->enabled) {
        if (tid < 32) {
            int c = h * DH32 + tid;
            row_out[c]     = row_in[c];
            row_out[D + c] = row_in[D + c];
        }
        return;
    }

    ridge_pcg_head_256(G, B, h, prm->lambda, prm->K, 0, s_phir, s_phii, s_yr, s_yi, nullptr);
    if (tid < 32) {
        int c = h * DH32 + tid;
        float alpha = prm->alpha;
        row_out[c]     = f32_to_f16(fmaf(alpha, s_yr[tid], s_psir[tid]));
        row_out[D + c] = f32_to_f16(fmaf(alpha, s_yi[tid], s_psii[tid]));
    }
}

/* Register-batched rank-A commit: reads FP16 (G, B) ONCE (1x uint4!), accumulates all A
   updates in registers (avoiding per-byte FP16 ULP loss!), and packs back to FP16 ONCE! */
extern "C" __global__ void ridge_commit_chunk(
    const int * __restrict__ c_targets,
    const float * __restrict__ c_logits_src,
    const unsigned int * __restrict__ emb_T,
    const float * __restrict__ c_phi_r, const float * __restrict__ c_phi_i,
    unsigned int * __restrict__ G, unsigned int * __restrict__ B,
    const GpuRidgeParams * __restrict__ prm,
    int H, int A
) {
    int h = blockIdx.x;
    if (h >= H || A <= 0) return;
    int D = H * DH32;
    int tid = threadIdx.x;
    int row = tid >> 3, cg = tid & 7, b0 = cg << 2;
    int w_id = tid >> 5, lane = tid & 31;

    __shared__ float sm[8];
    __shared__ int s_n_act;
    __shared__ unsigned short s_act_v[256];
    __shared__ float s_act_p[256];
    __shared__ float s_phir[32], s_phii[32], s_rr[32], s_ri[32];

    uint4 *Gh4 = reinterpret_cast<uint4 *>(G + h * 1024);
    uint4 *Bh4 = reinterpret_cast<uint4 *>(B + h * 1024);
    int g_idx = (row << 3) + cg;
    uint4 gp = Gh4[g_idx], bp = Bh4[g_idx];
    float g0r, g0i, g1r, g1i, g2r, g2i, g3r, g3i;
    float b0r, b0i, b1r, b1i, b2r, b2i, b3r, b3i;
    unpack_u32_f16(gp.x, &g0r, &g0i); unpack_u32_f16(gp.y, &g1r, &g1i);
    unpack_u32_f16(gp.z, &g2r, &g2i); unpack_u32_f16(gp.w, &g3r, &g3i);
    unpack_u32_f16(bp.x, &b0r, &b0i); unpack_u32_f16(bp.y, &b1r, &b1i);
    unpack_u32_f16(bp.z, &b2r, &b2i); unpack_u32_f16(bp.w, &b3r, &b3i);

    const unsigned int *e_row = emb_T + (h * DH32 + row) * VOCAB;
    float gamma = prm->gamma;
    float w = prm->weight;

    for (int j = 0; j < A; j++) {
        const float *lg = c_logits_src + j * VOCAB;
        float lv = lg[tid];
        float mx = lv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
        if (lane == 0) sm[w_id] = mx;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sm[tid] : -1e30f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
            if (tid == 0) sm[0] = v;
        }
        __syncthreads();
        float ev = expf(lv - sm[0]);
        float s = warp_sum32(ev);
        if (lane == 0) sm[w_id] = s;
        if (tid == 0) s_n_act = 0;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sm[tid] : 0.0f;
            v = warp_sum32(v);
            if (tid == 0) sm[0] = __fdiv_rn(1.0f, v);
        }
        __syncthreads();

        float pv = ev * sm[0];
        if (pv >= 1e-6f) {
            int idx = atomicAdd(&s_n_act, 1);
            s_act_v[idx] = (unsigned short)tid;
            s_act_p[idx] = pv;
        }
        if (tid < 32) {
            int off = j * D + h * DH32 + tid;
            s_phir[tid] = c_phi_r[off];
            s_phii[tid] = c_phi_i[off];
        }
        __syncthreads();

        int n_act = s_n_act;
        float er_acc = 0.0f, ei_acc = 0.0f;
        for (int k = cg; k < n_act; k += 8) {
            float pk = s_act_p[k];
            float er, ei;
            unpack_u32_f16(e_row[s_act_v[k]], &er, &ei);
            er_acc = fmaf(pk, er, er_acc);
            ei_acc = fmaf(pk, ei, ei_acc);
        }
        er_acc = reduce8(er_acc);
        ei_acc = reduce8(ei_acc);
        int target = c_targets[j];
        if (cg == 0) {
            float eyr, eyi;
            unpack_u32_f16(e_row[target], &eyr, &eyi);
            s_rr[row] = eyr - er_acc;
            s_ri[row] = eyi - ei_acc;
        }
        __syncthreads();

        float wpr = w * s_phir[row], wpi = w * s_phii[row];
        float wrr = w * s_rr[row],   wri = w * s_ri[row];
        float pb0r = s_phir[b0],     pb0i = s_phii[b0];
        float pb1r = s_phir[b0 + 1], pb1i = s_phii[b0 + 1];
        float pb2r = s_phir[b0 + 2], pb2i = s_phii[b0 + 2];
        float pb3r = s_phir[b0 + 3], pb3i = s_phii[b0 + 3];

        g0r = fmaf(gamma, g0r, fmaf(wpr, pb0r,  wpi * pb0i));
        g0i = fmaf(gamma, g0i, fmaf(wpi, pb0r, -wpr * pb0i));
        g1r = fmaf(gamma, g1r, fmaf(wpr, pb1r,  wpi * pb1i));
        g1i = fmaf(gamma, g1i, fmaf(wpi, pb1r, -wpr * pb1i));
        g2r = fmaf(gamma, g2r, fmaf(wpr, pb2r,  wpi * pb2i));
        g2i = fmaf(gamma, g2i, fmaf(wpi, pb2r, -wpr * pb2i));
        g3r = fmaf(gamma, g3r, fmaf(wpr, pb3r,  wpi * pb3i));
        g3i = fmaf(gamma, g3i, fmaf(wpi, pb3r, -wpr * pb3i));

        b0r = fmaf(gamma, b0r, fmaf(wrr, pb0r,  wri * pb0i));
        b0i = fmaf(gamma, b0i, fmaf(wri, pb0r, -wrr * pb0i));
        b1r = fmaf(gamma, b1r, fmaf(wrr, pb1r,  wri * pb1i));
        b1i = fmaf(gamma, b1i, fmaf(wri, pb1r, -wrr * pb1i));
        b2r = fmaf(gamma, b2r, fmaf(wrr, pb2r,  wri * pb2i));
        b2i = fmaf(gamma, b2i, fmaf(wri, pb2r, -wrr * pb2i));
        b3r = fmaf(gamma, b3r, fmaf(wrr, pb3r,  wri * pb3i));
        b3i = fmaf(gamma, b3i, fmaf(wri, pb3r, -wrr * pb3i));
        __syncthreads();
    }

    Gh4[g_idx] = make_uint4(pack_u32_f16(g0r, g0i), pack_u32_f16(g1r, g1i),
                            pack_u32_f16(g2r, g2i), pack_u32_f16(g3r, g3i));
    Bh4[g_idx] = make_uint4(pack_u32_f16(b0r, b0i), pack_u32_f16(b1r, b1i),
                            pack_u32_f16(b2r, b2i), pack_u32_f16(b3r, b3i));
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

// Training-policy replay and numerical control. Stores are rounded *at
// chunk boundaries*, including before the first query. 'C=1' writes each
// observed transition before the next read, 'C=16' matches training.
extern "C" __global__ void v6_rls_replay(
    const float *xr,const float *xi,const float *pr,const float *pi,const int *ids,
    const float *er,const float *ei,const float *rl,const float *gain,
    float *yr,float *yi,int T,int H,int C,int round_state) {
    int h=blockIdx.y,b=blockIdx.x,l=threadIdx.x,r=l/8,j=(l&7)*4,D=H*32;
    __shared__ RlsScratch s;
    float2 P[4],A[4];
    float il=__fdiv_rn(1.0f,lambda_h(rl[h]));
    #pragma unroll
    for(int i=0;i<4;i++){
        P[i]=make_float2(r==j+i?il:0,0);A[i]=make_float2(0,0);
    }
    for(int t0=0;t0<T;t0+=C) {
        if(round_state) {
            #pragma unroll
            for(int i=0;i<4;i++){P[i]=mload(mstore(P[i]));A[i]=mload(mstore(A[i]));}
        }
        for(int t=t0;t<min(t0+C,T);t++) {
            int base=(b*T+t)*D+h*32;
            if(l<32)s.p[l]=make_float2(pr[base+l],pi[base+l]);
            __syncthreads();
            float2 z=mdot4(A,s.p);
            if(j==0){yr[base+r]=xr[base+r]+gain[h]*z.x;yi[base+r]=xi[base+r]+gain[h]*z.y;}
            __syncthreads();
        }
        if(t0+C>=T)break;
        for(int t=t0;t<t0+C;t++){
            int base=(b*T+t)*D+h*32, emb=ids[b*T+t+1]*D+h*32+r;
            if(l<32)s.p[l]=make_float2(pr[base+l],pi[base+l]);
            __syncthreads();
            rls_write(P,A,s,make_float2(er[emb],ei[emb]));
        }
    }
}

// Store additive FP16 (G,B) snapshots for independent PCG reads at each
// chunk. Each snapshot is taken BEFORE that chunk's transitions are known.
extern "C" __global__ void v6_snapshot(
    const float *pr,const float *pi,const int *ids,const float *er,const float *ei,
    V6Half *G,V6Half *B,int T,int H) {
    int b=blockIdx.x,h=blockIdx.y,l=threadIdx.x,r=l/8,k=(l&7)*4,D=32*H;
    int nc=(T+15)/16;
    float2 g[4],a[4];
    #pragma unroll
    for(int i=0;i<4;i++)g[i]=a[i]=make_float2(0,0);
    for(int c=0;c<nc;c++) {
        int off=((b*nc+c)*H+h)*1024+4*l;
        #pragma unroll
        for(int i=0;i<4;i++) {
            V6Half x=mstore(g[i]),y=mstore(a[i]);
            G[off+i]=x;B[off+i]=y; g[i]=mload(x);a[i]=mload(y);
        }
        if(c+1==nc)break;
        for(int t=c*16;t<(c+1)*16;t++) {
            int p=(b*T+t)*D+h*32, e=ids[b*T+t+1]*D+h*32+r;
            float2 u=make_float2(pr[p+r],pi[p+r]),v=make_float2(er[e],ei[e]);
            #pragma unroll
            for(int i=0;i<4;i++) {
                float2 z=make_float2(pr[p+k+i],pi[p+k+i]);
                g[i]=mouter(u,z,g[i]);a[i]=mouter(v,z,a[i]);
            }
        }
    }
}
extern "C" __global__ void v6_read_pcg(
    const float *xr,const float *xi,const float *pr,const float *pi,const float *rl,
    const float *gain,const V6Half *G,const V6Half *B,float *yr,float *yi,int T,int H,int K) {
    int t=blockIdx.x,h=blockIdx.y,d=threadIdx.x;
    int off=(t*H+h)*32+d, c=(t/T)*((T+15)/16)+(t%T)/16;
    __shared__ float sr[32],si[32],zr[32],zi[32];
    if(d<32){sr[d]=pr[off];si[d]=pi[off];}
    __syncthreads();
    float rn=0;
    ridge_pcg_head_256(G,B,c*H+h,lambda_h(rl[h]),K,0,sr,si,zr,zi,&rn);
    __syncthreads();
    if(d<32){yr[off]=xr[off]+gain[h]*zr[d];yi[off]=xi[off]+gain[h]*zi[d];}
}

// One log loss and greedy hit per position. The target is passed only here.
extern "C" __global__ void v6_metrics(const float *logits,const int *labels,float2 *out) {
    int t=blockIdx.x, i=threadIdx.x, y=labels[t];
    float x=logits[t*256+i];
    __shared__ float s[256];
    s[i]=x;
    __syncthreads();
    for(int d=128;d;d>>=1) {if(i<d)s[i]=fmaxf(s[i],s[i+d]);__syncthreads();}
    float m=s[0];
    __syncthreads();
    s[i]=expf(x-m);
    __syncthreads();
    for(int d=128;d;d>>=1) {if(i<d)s[i]+=s[i+d];__syncthreads();}
    if(i==0)out[t]=make_float2((logf(s[0])+m-logits[t*256+y])*1.44269504089f,m==logits[t*256+y]);
}
