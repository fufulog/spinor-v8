// Direction 4: Real GPU CUDA implementation of Clue Sheet 2 Far-History Attention
// (Exact W=1024 local window + RoPE-safe sub-block routing top-K + merge_then_subtract
//  O(log M) binary-merge tail) for Spinor-V7 (6L x H=8, DH32=32).
//
// Two kernels:
//   1. cx_far_boltz32_clue2_fwd: drop-in replacement for K.cx_loc_boltz32_fwd inside
//      model_forward (evaluates TRUE end-to-end 6-layer BPB on 8 KB Blood files).
//      Config encoded into loc_w when loc_w > 65536:
//        H_far = (loc_w >> 16) * 256, K_top = (loc_w >> 4) & 31, use_tail = loc_w & 1.
//   2. clue2_build_archive + clue2_decode_t1_fast vs exact_decode_t1:
//      Measures real RTX 5050 single-token (T=1) decode latency (us/layer) at
//      N = 1024, 2048, 4096, 8192, 16384, 32768 using the O(1)-maintained block archive.

#define DH32 32
#define LOC_TQ 8
#define LOC_BK 32
#define BLK_B 64
#define SUB_R 4
#define SUB_LEN 16

__device__ __forceinline__ float softplusf_c2(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}
__device__ __forceinline__ float warp_sum32_c2(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ unsigned int pack_h2_c2(float a, float b) {
    unsigned int out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}
__device__ __forceinline__ void unpack_h2_c2(unsigned int u, float &a, float &b) {
    unsigned short lo = (unsigned short)(u & 0xffffu);
    unsigned short hi = (unsigned short)(u >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(lo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"(hi));
}

// -------------------------------------------------------------------------
// 1. Drop-in 6-layer live end-to-end Clue Sheet 2 attention kernel
// -------------------------------------------------------------------------
extern "C" __global__ void cx_far_boltz32_clue2_fwd(
    const float * __restrict__ qrr, const float * __restrict__ qri,
    const float * __restrict__ krr, const float * __restrict__ kri,
    const float * __restrict__ vr,  const float * __restrict__ vi,
    const float * __restrict__ G_cum,
    const float * __restrict__ raw_beta,
    const float * __restrict__ raw_gamma,
    const float * __restrict__ gain,
    const float * __restrict__ raw_sink,
    float * __restrict__ yr, float * __restrict__ yi,
    float * __restrict__ loc_yr, float * __restrict__ loc_yi,
    float * __restrict__ loc_lse,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + LOC_TQ - 1) / LOC_TQ;
    int b = blockIdx.x / n_tb;
    int tb = blockIdx.x % n_tb;
    int h = blockIdx.y;
    int tx = threadIdx.x;
    int w = tx >> 5, d = tx & 31;
    int Dc = H * DH32;

    int is_clue2 = (loc_w > 65536);
    int H_far    = is_clue2 ? ((loc_w >> 16) * 256) : loc_w;
    int K_top    = is_clue2 ? ((loc_w >> 4) & 31) : 0;
    int use_tail = is_clue2 ? (loc_w & 1) : 0;
    int W_loc    = is_clue2 ? 1024 : loc_w;

    int t_lo = tb * LOC_TQ;
    int t_hi = (t_lo + LOC_TQ - 1 < T - 1) ? (t_lo + LOC_TQ - 1) : (T - 1);
    int t = t_lo + w;
    int valid_t = (t < T);
    int off_t = valid_t ? ((b * T + t) * Dc + h * DH32 + d) : 0;
    int idx_t = valid_t ? ((b * T + t) * H + h) : 0;

    float q_r = valid_t ? qrr[off_t] : 0.0f;
    float q_i = valid_t ? qri[off_t] : 0.0f;
    float beta  = softplusf_c2(raw_beta[h]);
    float gamma = 0.05f * softplusf_c2(raw_gamma[h]);
    float gn    = gain[h];
    float G_t   = (G_cum && valid_t) ? G_cum[idx_t] : 0.0f;

    __shared__ float skr[LOC_BK][DH32], ski[LOC_BK][DH32];
    __shared__ float svr[LOC_BK][DH32], svi[LOC_BK][DH32];
    __shared__ float sG[LOC_BK];

    // Clue 2 shared structures for up to M <= 128 far blocks (8 KB), packed as FP16 means (32 KB smem!)
    __shared__ unsigned int blk_k[128][DH32], blk_v[128][DH32];
    __shared__ float blk_G[128];
    __shared__ float sub_kr[4][DH32], sub_ki[4][DH32], sub_G[4];
    __shared__ float blk_sc[LOC_TQ][128];

    float m_val = raw_sink ? raw_sink[h] : -1e30f;
    float l_val = raw_sink ? 1.0f : 0.0f;
    float acc_r = 0.0f, acc_i = 0.0f;

    // Far-history region for this 8-token query tile [t_lo .. t_hi]:
    // Align far blocks on 64-byte boundaries strictly before (t_lo - W_loc + 1).
    int far_hi_tok = is_clue2 ? (t_lo - W_loc + 1) : 0;
    int far_lo_tok = is_clue2 ? (t_lo - H_far + 1) : 0;
    if (far_lo_tok < 0) far_lo_tok = 0;
    int b_start = (far_lo_tok + BLK_B - 1) / BLK_B; // first complete 64B block inside horizon
    int b_end   = (far_hi_tok > 0) ? (far_hi_tok / BLK_B) : 0; // exclusive
    int M = (b_end > b_start) ? (b_end - b_start) : 0;
    if (M > 128) { b_start = b_end - 128; M = 128; }

    // Early skip for fast-decay heads (~79% of Spinor-V7 heads have dG(1024) > 18!)
    int do_far = 0;
    if (is_clue2 && M > 0) {
        int check_j = b_end * BLK_B - 1;
        float G_lo_t = G_cum ? G_cum[(b * T + t_lo) * H + h] : 0.0f;
        float G_far_edge = G_cum ? G_cum[(b * T + check_j) * H + h] : 0.0f;
        float pen_edge = G_cum ? (G_lo_t - G_far_edge) : (gamma * (float)(t_lo - check_j));
        if (pen_edge < 18.0f) do_far = 1;
    }

    // Exact window covers [local_lo .. t], including any <64B remainder between b_end*64 and t-W_loc+1
    int exact_floor = (do_far) ? (b_end * BLK_B) : ((t_lo - W_loc + 1 > 0) ? (t_lo - W_loc + 1) : 0);
    for (int j0 = exact_floor; j0 <= t_hi; j0 += LOC_BK) {
        int klim = (t_hi - j0 + 1 < LOC_BK) ? (t_hi - j0 + 1) : LOC_BK;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int k = w + m * 8;
            if (k < klim) {
                int off_j = (b * T + (j0 + k)) * Dc + h * DH32 + d;
                skr[k][d] = krr[off_j]; ski[k][d] = kri[off_j];
                svr[k][d] = vr[off_j];  svi[k][d] = vi[off_j];
                if (d == 0) sG[k] = G_cum ? G_cum[(b * T + (j0 + k)) * H + h] : 0.0f;
            }
        }
        __syncthreads();
        if (valid_t) {
            int j_base = do_far ? (b_end * BLK_B) : (t - W_loc + 1);
            int j_min = (j_base > j0) ? j_base : j0;
            int j_max = (t < j0 + klim - 1) ? t : (j0 + klim - 1);
            for (int j = j_min; j <= j_max; j++) {
                int k = j - j0;
                float dot = warp_sum32_c2(q_r * skr[k][d] + q_i * ski[k][d]);
                float pen = G_cum ? (G_t - sG[k]) : (gamma * (float)(t - j));
                float sc  = beta * dot - pen;
                float m_new = fmaxf(m_val, sc);
                float e_old = __expf(m_val - m_new);
                float e_cur = __expf(sc - m_new);
                l_val = l_val * e_old + e_cur;
                acc_r = fmaf(e_cur, svr[k][d], acc_r * e_old);
                acc_i = fmaf(e_cur, svi[k][d], acc_i * e_old);
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    // Clue Sheet 2 Far History over M blocks [b_start .. b_end - 1]
    if (do_far) {
        // 1. Build block aggregates + 4x16 sub-block routing scores cooperatively across 8 warps
        for (int bi = 0; bi < M; bi++) {
            int j_blk = (b_start + bi) * BLK_B;
            // Warps 0..3 each compute one 16-byte sub-block summary (mean k, mean v, mean G)
            if (w < 4) {
                float sk_r = 0.0f, sk_i = 0.0f, sv_r = 0.0f, sv_i = 0.0f, sg = 0.0f;
                int j0 = j_blk + w * SUB_LEN;
                for (int k = 0; k < SUB_LEN; k++) {
                    int off_j = (b * T + (j0 + k)) * Dc + h * DH32 + d;
                    sk_r += krr[off_j]; sk_i += kri[off_j];
                    sv_r += vr[off_j];  sv_i += vi[off_j];
                    if (d == 0) sg += G_cum ? G_cum[(b * T + (j0 + k)) * H + h] : 0.0f;
                }
                // Store sub-block mean key & mean G for routing, and raw sums in skr/svr temp
                sub_kr[w][d] = sk_r * (1.0f / SUB_LEN);
                sub_ki[w][d] = sk_i * (1.0f / SUB_LEN);
                skr[w][d] = sk_r; ski[w][d] = sk_i;
                svr[w][d] = sv_r; svi[w][d] = sv_i;
                if (d == 0) { sub_G[w] = sg * (1.0f / SUB_LEN); sG[w] = sg; }
            }
            __syncthreads();
            if (w == 0) {
                float invB = 1.0f / (float)BLK_B;
                blk_k[bi][d] = pack_h2_c2((skr[0][d] + skr[1][d] + skr[2][d] + skr[3][d]) * invB,
                                          (ski[0][d] + ski[1][d] + ski[2][d] + ski[3][d]) * invB);
                blk_v[bi][d] = pack_h2_c2((svr[0][d] + svr[1][d] + svr[2][d] + svr[3][d]) * invB,
                                          (svi[0][d] + svi[1][d] + svi[2][d] + svi[3][d]) * invB);
                if (d == 0) blk_G[bi] = (sG[0] + sG[1] + sG[2] + sG[3]) * invB;
            }
            // Each of the 8 query warps scores block bi by max over 4 sub-block summaries
            if (valid_t) {
                float best_s = -1e30f;
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    float dot = warp_sum32_c2(q_r * sub_kr[s][d] + q_i * sub_ki[s][d]);
                    float pen = G_cum ? (G_t - sub_G[s]) : (gamma * (float)(t - (j_blk + s * SUB_LEN + 8)));
                    float val = beta * dot - pen;
                    if (val > best_s) best_s = val;
                }
                if (d == 0) blk_sc[w][bi] = best_s;
            }
            __syncthreads();
        }

        // 2. Each query warp picks its top-K blocks (K <= 16), evaluates them exactly,
        //    and merges remaining blocks via Clue Sheet 2 `merge_then_subtract` binary counter!
        if (valid_t) {
            int K = (K_top < M) ? K_top : M;
            int sel[16];
            unsigned long long mask_lo = 0ULL, mask_hi = 0ULL;
            for (int k = 0; k < K; k++) {
                int best_bi = -1;
                float best_v = -1e30f;
                for (int bi = 0; bi < M; bi++) {
                    int used = (bi < 64) ? (int)((mask_lo >> bi) & 1ULL) : (int)((mask_hi >> (bi - 64)) & 1ULL);
                    if (!used && blk_sc[w][bi] > best_v) { best_v = blk_sc[w][bi]; best_bi = bi; }
                }
                sel[k] = best_bi;
                if (best_bi >= 0) {
                    if (best_bi < 64) mask_lo |= (1ULL << best_bi);
                    else mask_hi |= (1ULL << (best_bi - 64));
                }
            }
            // Exact evaluation of top-K selected far blocks
            for (int k = 0; k < K; k++) {
                int bi = sel[k];
                if (bi < 0) continue;
                int j_blk = (b_start + bi) * BLK_B;
                for (int j = j_blk; j < j_blk + BLK_B; j++) {
                    int off_j = (b * T + j) * Dc + h * DH32 + d;
                    float krj = krr[off_j], kij = kri[off_j];
                    float vrj = vr[off_j],  vij = vi[off_j];
                    float dot = warp_sum32_c2(q_r * krj + q_i * kij);
                    float pen = G_cum ? (G_t - G_cum[(b * T + j) * H + h]) : (gamma * (float)(t - j));
                    float sc  = beta * dot - pen;
                    float m_new = fmaxf(m_val, sc);
                    float e_old = __expf(m_val - m_new);
                    float e_cur = __expf(sc - m_new);
                    l_val = l_val * e_old + e_cur;
                    acc_r = fmaf(e_cur, vrj, acc_r * e_old);
                    acc_i = fmaf(e_cur, vij, acc_i * e_old);
                    m_val = m_new;
                }
            }
            // Clue Sheet 2 `merge_then_subtract` O(log M) binary-counter tail
            if (use_tail) {
                int cur_bi = 0;
                for (int bit = 7; bit >= 0; bit--) {
                    if ((M >> bit) & 1) {
                        int sz = 1 << bit;
                        float gkr = 0.0f, gki = 0.0f, gvr = 0.0f, gvi = 0.0f, gG = 0.0f;
                        int nblk = 0;
                        for (int bi = cur_bi; bi < cur_bi + sz; bi++) {
                            int used = (bi < 64) ? (int)((mask_lo >> bi) & 1ULL) : (int)((mask_hi >> (bi - 64)) & 1ULL);
                            if (!used) {
                                float bkr, bki, bvr, bvi;
                                unpack_h2_c2(blk_k[bi][d], bkr, bki);
                                unpack_h2_c2(blk_v[bi][d], bvr, bvi);
                                gkr += bkr; gki += bki;
                                gvr += bvr; gvi += bvi;
                                gG  += blk_G[bi];
                                nblk++;
                            }
                        }
                        if (nblk > 0) {
                            float invb = 1.0f / (float)nblk;
                            float cnt_f = (float)(nblk * BLK_B);
                            float dot = warp_sum32_c2(q_r * (gkr * invb) + q_i * (gki * invb));
                            float pen = G_cum ? (G_t - gG * invb) : (gamma * (float)(t - (b_start + cur_bi) * BLK_B));
                            float sc  = beta * dot - pen + logf(cnt_f);
                            float m_new = fmaxf(m_val, sc);
                            float e_old = __expf(m_val - m_new);
                            float e_cur = __expf(sc - m_new);
                            l_val = l_val * e_old + e_cur;
                            acc_r = fmaf(e_cur, gvr * invb, acc_r * e_old);
                            acc_i = fmaf(e_cur, gvi * invb, acc_i * e_old);
                            m_val = m_new;
                        }
                        cur_bi += sz;
                    }
                }
            }
        }
    }

    if (valid_t) {
        float inv_l = 1.0f / l_val;
        float or_v = acc_r * inv_l, oi_v = acc_i * inv_l;
        loc_yr[off_t] = or_v;
        loc_yi[off_t] = oi_v;
        if (d == 0) loc_lse[idx_t] = m_val + logf(l_val);
        yr[off_t] += gn * or_v;
        yi[off_t] += gn * oi_v;
    }
}

// -------------------------------------------------------------------------
// 2. Real RTX 5050 Single-Token (T=1) Decode Latency Benchmark Kernels
//    (exact full-context O(N) vs Clue Sheet 2 O(W + M*4 + K*64 + log M)
//     using an O(1)-maintained block archive + sub-block summary table!)
// -------------------------------------------------------------------------
extern "C" __global__ void clue2_build_archive(
    const float * __restrict__ krr, const float * __restrict__ kri,
    const float * __restrict__ vr,  const float * __restrict__ vi,
    const float * __restrict__ G_cum,
    float * __restrict__ blk_kr, float * __restrict__ blk_ki,
    float * __restrict__ blk_vr, float * __restrict__ blk_vi,
    float * __restrict__ blk_G,
    float * __restrict__ sub_kr, float * __restrict__ sub_ki, float * __restrict__ sub_G,
    int M, int H
) {
    // Grid: (M, H), Block: 128 (4 warps = 4 sub-blocks of 16, 32 lanes = DH32)
    int bi = blockIdx.x, h = blockIdx.y;
    int w = threadIdx.x >> 5, d = threadIdx.x & 31;
    int Dc = H * DH32;
    int j0 = bi * BLK_B + w * SUB_LEN;
    float kr = 0.0f, ki = 0.0f, vrs = 0.0f, vis = 0.0f, sg = 0.0f;
    for (int k = 0; k < SUB_LEN; k++) {
        int off = (j0 + k) * Dc + h * DH32 + d;
        kr += krr[off]; ki += kri[off];
        vrs += vr[off]; vis += vi[off];
        if (d == 0) sg += G_cum[(j0 + k) * H + h];
    }
    int soff = ((h * M + bi) * SUB_R + w) * DH32 + d;
    sub_kr[soff] = kr * (1.0f / SUB_LEN);
    sub_ki[soff] = ki * (1.0f / SUB_LEN);
    if (d == 0) sub_G[(h * M + bi) * SUB_R + w] = sg * (1.0f / SUB_LEN);

    __shared__ float tkr[4][32], tki[4][32], tvr[4][32], tvi[4][32], tg[4];
    tkr[w][d] = kr; tki[w][d] = ki; tvr[w][d] = vrs; tvi[w][d] = vis;
    if (d == 0) tg[w] = sg;
    __syncthreads();
    if (w == 0) {
        int boff = (h * M + bi) * DH32 + d;
        blk_kr[boff] = tkr[0][d] + tkr[1][d] + tkr[2][d] + tkr[3][d];
        blk_ki[boff] = tki[0][d] + tki[1][d] + tki[2][d] + tki[3][d];
        blk_vr[boff] = tvr[0][d] + tvr[1][d] + tvr[2][d] + tvr[3][d];
        blk_vi[boff] = tvi[0][d] + tvi[1][d] + tvi[2][d] + tvi[3][d];
        if (d == 0) blk_G[h * M + bi] = tg[0] + tg[1] + tg[2] + tg[3];
    }
}

// Single-token (T=1) exact split-N attention across 8 heads (4 warps/head = 128 threads/block)
extern "C" __global__ void exact_decode_t1(
    const float * __restrict__ qr, const float * __restrict__ qi,
    const float * __restrict__ kr, const float * __restrict__ ki,
    const float * __restrict__ vr, const float * __restrict__ vi,
    const float * __restrict__ G_cum,
    const float * __restrict__ raw_beta, const float * __restrict__ raw_sink,
    float * __restrict__ out_r, float * __restrict__ out_i,
    int N, int H
) {
    int h = blockIdx.x, w = threadIdx.x >> 5, d = threadIdx.x & 31;
    int Dc = H * DH32;
    float q_r = qr[h * DH32 + d], q_i = qi[h * DH32 + d];
    float beta = softplusf_c2(raw_beta[h]);
    float G_t = G_cum[(N - 1) * H + h];
    float m_val = (w == 0) ? raw_sink[h] : -1e30f;
    float l_val = (w == 0) ? 1.0f : 0.0f;
    float ar = 0.0f, ai = 0.0f;
    for (int j = w; j < N; j += 4) {
        int off = j * Dc + h * DH32 + d;
        float dot = warp_sum32_c2(q_r * kr[off] + q_i * ki[off]);
        float sc = beta * dot - (G_t - G_cum[j * H + h]);
        float mn = fmaxf(m_val, sc);
        float eo = __expf(m_val - mn), ec = __expf(sc - mn);
        l_val = l_val * eo + ec;
        ar = fmaf(ec, vr[off], ar * eo);
        ai = fmaf(ec, vi[off], ai * eo);
        m_val = mn;
    }
    __shared__ float sm[4], sl[4], sar[4][32], sai[4][32];
    if (d == 0) { sm[w] = m_val; sl[w] = l_val; }
    sar[w][d] = ar; sai[w][d] = ai;
    __syncthreads();
    if (w == 0) {
        float mg = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float lg = 0.0f, xr = 0.0f, xi = 0.0f;
        for (int k = 0; k < 4; k++) {
            float e = __expf(sm[k] - mg);
            lg += sl[k] * e;
            xr += sar[k][d] * e;
            xi += sai[k][d] * e;
        }
        out_r[h * DH32 + d] = xr / lg;
        out_i[h * DH32 + d] = xi / lg;
    }
}

// Single-token (T=1) Clue Sheet 2 decode using prebuilt archive (W=1024 exact + top-K + binary merge)
extern "C" __global__ void clue2_decode_t1_fast(
    const float * __restrict__ qr, const float * __restrict__ qi,
    const float * __restrict__ kr, const float * __restrict__ ki,
    const float * __restrict__ vr, const float * __restrict__ vi,
    const float * __restrict__ G_cum,
    const float * __restrict__ blk_kr, const float * __restrict__ blk_ki,
    const float * __restrict__ blk_vr, const float * __restrict__ blk_vi,
    const float * __restrict__ blk_G,
    const float * __restrict__ sub_kr, const float * __restrict__ sub_ki, const float * __restrict__ sub_G,
    const float * __restrict__ raw_beta, const float * __restrict__ raw_sink,
    float * __restrict__ out_r, float * __restrict__ out_i,
    int N, int M, int K_top, int H
) {
    int h = blockIdx.x, w = threadIdx.x >> 5, d = threadIdx.x & 31;
    int Dc = H * DH32;
    float q_r = qr[h * DH32 + d], q_i = qi[h * DH32 + d];
    float beta = softplusf_c2(raw_beta[h]);
    float G_t = G_cum[(N - 1) * H + h];
    float m_val = (w == 0) ? raw_sink[h] : -1e30f;
    float l_val = (w == 0) ? 1.0f : 0.0f;
    float ar = 0.0f, ai = 0.0f;

    // 1. Exact local window [M*64 .. N-1] (1,024 tokens) split across 4 warps
    int loc_start = M * BLK_B;
    for (int j = loc_start + w; j < N; j += 4) {
        int off = j * Dc + h * DH32 + d;
        float dot = warp_sum32_c2(q_r * kr[off] + q_i * ki[off]);
        float sc = beta * dot - (G_t - G_cum[j * H + h]);
        float mn = fmaxf(m_val, sc);
        float eo = __expf(m_val - mn), ec = __expf(sc - mn);
        l_val = l_val * eo + ec;
        ar = fmaf(ec, vr[off], ar * eo);
        ai = fmaf(ec, vi[off], ai * eo);
        m_val = mn;
    }

    // 2. Early skip if decay past local window > 18 (79% of Spinor-V7 heads!)
    __shared__ float bsc[512];
    __shared__ int sel[8];
    if (M > 0 && (G_t - G_cum[(loc_start - 1) * H + h]) < 18.0f) {
        // Score all M blocks across 4 warps using sub-block summaries
        for (int bi = w; bi < M; bi += 4) {
            float best_s = -1e30f;
            #pragma unroll
            for (int s = 0; s < SUB_R; s++) {
                int soff = ((h * M + bi) * SUB_R + s) * DH32 + d;
                float dot = warp_sum32_c2(q_r * sub_kr[soff] + q_i * sub_ki[soff]);
                float val = beta * dot - (G_t - sub_G[(h * M + bi) * SUB_R + s]);
                if (val > best_s) best_s = val;
            }
            if (d == 0) bsc[bi] = best_s;
        }
        __syncthreads();
        int K = (K_top < M) ? K_top : M;
        if (w == 0 && d == 0) {
            for (int k = 0; k < K; k++) {
                int best_bi = -1; float best_v = -1e30f;
                for (int bi = 0; bi < M; bi++) {
                    int dup = 0;
                    for (int p = 0; p < k; p++) if (sel[p] == bi) dup = 1;
                    if (!dup && bsc[bi] > best_v) { best_v = bsc[bi]; best_bi = bi; }
                }
                sel[k] = best_bi;
            }
        }
        __syncthreads();
        // Exact top-K blocks distributed across 4 warps
        for (int k = w; k < K; k += 4) {
            int bi = sel[k];
            if (bi < 0) continue;
            for (int j = bi * BLK_B; j < (bi + 1) * BLK_B; j++) {
                int off = j * Dc + h * DH32 + d;
                float dot = warp_sum32_c2(q_r * kr[off] + q_i * ki[off]);
                float sc = beta * dot - (G_t - G_cum[j * H + h]);
                float mn = fmaxf(m_val, sc);
                float eo = __expf(m_val - mn), ec = __expf(sc - mn);
                l_val = l_val * eo + ec;
                ar = fmaf(ec, vr[off], ar * eo);
                ai = fmaf(ec, vi[off], ai * eo);
                m_val = mn;
            }
        }
        // Binary-merge tail (warp 0 handles O(log M) groups from archive!)
        if (w == 0) {
            int cur_bi = 0;
            for (int bit = 9; bit >= 0; bit--) {
                if ((M >> bit) & 1) {
                    int sz = 1 << bit;
                    float gkr = 0.0f, gki = 0.0f, gvr = 0.0f, gvi = 0.0f, gG = 0.0f;
                    int cnt = 0;
                    for (int bi = cur_bi; bi < cur_bi + sz; bi++) {
                        int used = 0;
                        for (int k = 0; k < K; k++) if (sel[k] == bi) used = 1;
                        if (!used) {
                            int boff = (h * M + bi) * DH32 + d;
                            gkr += blk_kr[boff]; gki += blk_ki[boff];
                            gvr += blk_vr[boff]; gvi += blk_vi[boff];
                            gG  += blk_G[h * M + bi];
                            cnt += BLK_B;
                        }
                    }
                    if (cnt > 0) {
                        float invc = 1.0f / (float)cnt;
                        float dot = warp_sum32_c2(q_r * (gkr * invc) + q_i * (gki * invc));
                        float sc = beta * dot - (G_t - gG * invc) + logf((float)cnt);
                        float mn = fmaxf(m_val, sc);
                        float eo = __expf(m_val - mn), ec = __expf(sc - mn);
                        l_val = l_val * eo + ec;
                        ar = fmaf(ec, gvr * invc, ar * eo);
                        ai = fmaf(ec, gvi * invc, ai * eo);
                        m_val = mn;
                    }
                    cur_bi += sz;
                }
            }
        }
    }

    __shared__ float sm[4], sl[4], sar[4][32], sai[4][32];
    if (d == 0) { sm[w] = m_val; sl[w] = l_val; }
    sar[w][d] = ar; sai[w][d] = ai;
    __syncthreads();
    if (w == 0) {
        float mg = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float lg = 0.0f, xr = 0.0f, xi = 0.0f;
        for (int k = 0; k < 4; k++) {
            float e = __expf(sm[k] - mg);
            lg += sl[k] * e;
            xr += sar[k][d] * e;
            xi += sai[k][d] * e;
        }
        out_r[h * DH32 + d] = xr / lg;
        out_i[h * DH32 + d] = xi / lg;
    }
}
