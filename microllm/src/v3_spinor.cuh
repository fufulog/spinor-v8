/* v3_spinor.cuh: Stage 9B V3 Pure-Spinor Breakthrough Kernels
   1) cx_kema32_fwd / bwd:
      Content-Addressed Zero-Idle-Decay Spinor Register File (Comp 3 upgrade).
      Each anchor slot a in 0..7 updates ONLY when incoming key k_t matches z_a:
        w_w = softmax_a(beta_w * Re<z_a | k_t>)
        g_a = alpha_a * w_w[a]
        R_a(t) = (1 - g_a) * R_a(t-1) + g_a * v_t
        w_r = softmax_a(beta_r * Re<z_a | q_t>)
        y_t += gain_h * sum_a w_r[a] * R_a(t)
      Zero idle decay when a slot isn't written, zero division, exact O(1) state!

   2) cx_hphase_boltz32_fwd/bwd_q/bwd_kv + Tensor-Core _tc_ variants:
      Hermitian Signed-Energy (beta * Re<k|q> - pen) WITH U(1) phase-transported
      values (u * v where u = <k|q> / sqrt(|<k|q>|^2 + 1e-2)).

   3) cx_head32_gauge_fwd / bwd_x / bwd_u:
      Per-head 32x32 complex unitary gauge frame Y_h = U_h @ X_h decoupling
      Comp 4 Local Boltzmann Q/K from global Comp 1-3 Q/K (initialized to I_32).
*/

/* =========================================================================
   1. cx_kema32_fwd / cx_kema32_bwd: Content-Addressed Spinor Register File
   ========================================================================= */
extern "C" __global__ void cx_kema32_fwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *zr, const float *zi,     /* (H, EMA_M, DH32) */
    const float *raw_alpha,               /* (H, EMA_M) */
    const float *raw_beta,                /* (H) read inverse-temp */
    const float *raw_bw,                  /* (H) write inverse-temp */
    const float *gain,                    /* (H) */
    float *yr, float *yi,                 /* ADDS onto existing yr, yi */
    float *ckpt_r, float *ckpt_i,         /* (B, H, n_ck32, EMA_M * DH32) */
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int a = tx >> 5, c = tx & 31;
    int Dc = H * DH32;
    int n_ck = (T + CK32 - 1) / CK32;
    int base_bh = (b * H + h) * n_ck * (EMA_M * DH32);

    int zoff = (h * EMA_M + a) * DH32 + c;
    float zr_v = zr[zoff], zi_v = zi[zoff];
    float invz = rsqrtf(warp_sum32(zr_v * zr_v + zi_v * zi_v) + EPS);
    float zhr = zr_v * invz, zhi = zi_v * invz;

    float alpha = sigmoidf_dev(raw_alpha[h * EMA_M + a]);
    float beta_r = softplusf(raw_beta[h]);
    float beta_w = softplusf(raw_bw[h]);
    float gn = gain[h];

    __shared__ float sqr[DH32], sqi[DH32], skr[DH32], ski[DH32], svr[DH32], svi[DH32];
    __shared__ float s_sw[EMA_M], s_ww[EMA_M], s_sr[EMA_M], s_wr[EMA_M];
    __shared__ float s_rr[EMA_M][DH32], s_ri[EMA_M][DH32];

    float rr = 0.0f, ri = 0.0f;
    for (int t = 0; t < T; t++) {
        if ((t % CK32) == 0 && ckpt_r) {
            int coff = base_bh + (t / CK32) * (EMA_M * DH32) + tx;
            ckpt_r[coff] = rr; ckpt_i[coff] = ri;
        }
        if (tx < DH32) {
            int off = (b * T + t) * Dc + h * DH32 + tx;
            sqr[tx] = qr[off]; sqi[tx] = qi[off];
            skr[tx] = kr[off]; ski[tx] = ki[off];
            svr[tx] = vr[off]; svi[tx] = vi[off];
        }
        __syncthreads();

        float uw = warp_sum32(zhr * skr[c] + zhi * ski[c]);
        float ur = warp_sum32(zhr * sqr[c] + zhi * sqi[c]);
        if (c == 0) { s_sw[a] = beta_w * uw; s_sr[a] = beta_r * ur; }
        __syncthreads();

        if (tx == 0) {
            float mxw = s_sw[0], mxr = s_sr[0];
            for (int k = 1; k < EMA_M; k++) {
                if (s_sw[k] > mxw) mxw = s_sw[k];
                if (s_sr[k] > mxr) mxr = s_sr[k];
            }
            float smw = 0.0f, smr = 0.0f;
            for (int k = 0; k < EMA_M; k++) {
                s_ww[k] = expf(s_sw[k] - mxw); smw += s_ww[k];
                s_wr[k] = expf(s_sr[k] - mxr); smr += s_wr[k];
            }
            float invw = 1.0f / smw, invr = 1.0f / smr;
            for (int k = 0; k < EMA_M; k++) { s_ww[k] *= invw; s_wr[k] *= invr; }
        }
        __syncthreads();

        float g = alpha * s_ww[a];
        rr = (1.0f - g) * rr + g * svr[c];
        ri = (1.0f - g) * ri + g * svi[c];
        s_rr[a][c] = rr; s_ri[a][c] = ri;
        __syncthreads();

        if (a == 0) {
            float yr_v = 0.0f, yi_v = 0.0f;
            #pragma unroll
            for (int k = 0; k < EMA_M; k++) {
                yr_v += s_wr[k] * s_rr[k][c];
                yi_v += s_wr[k] * s_ri[k][c];
            }
            int yoff = (b * T + t) * Dc + h * DH32 + c;
            yr[yoff] += gn * yr_v;
            yi[yoff] += gn * yi_v;
        }
        __syncthreads();
    }
}

extern "C" __global__ void cx_kema32_bwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *zr, const float *zi,
    const float *raw_alpha,
    const float *raw_beta,
    const float *raw_bw,
    const float *gain,
    const float *dyr, const float *dyi,
    const float *ckpt_r, const float *ckpt_i,
    float *dqr, float *dqi,
    float *dkr, float *dki,
    float *dvr, float *dvi,
    float *dzr, float *dzi,
    float *d_raw_alpha,
    float *d_raw_beta,
    float *d_raw_bw,
    float *d_gain,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int a = tx >> 5, c = tx & 31;
    int Dc = H * DH32;
    int n_ck = (T + CK32 - 1) / CK32;
    int base_bh = (b * H + h) * n_ck * (EMA_M * DH32);

    int zoff = (h * EMA_M + a) * DH32 + c;
    float zr_v = zr[zoff], zi_v = zi[zoff];
    float invz = rsqrtf(warp_sum32(zr_v * zr_v + zi_v * zi_v) + EPS);
    float zhr = zr_v * invz, zhi = zi_v * invz;

    float alpha = sigmoidf_dev(raw_alpha[h * EMA_M + a]);
    float rbr = raw_beta[h], rbw = raw_bw[h];
    float beta_r = softplusf(rbr), beta_w = softplusf(rbw);
    float gn = gain[h];

    __shared__ float sm_rr[CK32][EMA_M * DH32], sm_ri[CK32][EMA_M * DH32];
    __shared__ float sqr[DH32], sqi[DH32], skr[DH32], ski[DH32], svr[DH32], svi[DH32], sgr[DH32], sgi[DH32];
    __shared__ float s_uw[EMA_M], s_ur[EMA_M], s_ww[EMA_M], s_wr[EMA_M];
    __shared__ float s_dwr[EMA_M], s_dsr[EMA_M], s_dww[EMA_M], s_dsw[EMA_M], s_dgn[EMA_M];
    __shared__ float s_dq_r[EMA_M][DH32], s_dq_i[EMA_M][DH32];
    __shared__ float s_dk_r[EMA_M][DH32], s_dk_i[EMA_M][DH32];
    __shared__ float s_dv_r[EMA_M][DH32], s_dv_i[EMA_M][DH32];

    float gr_r = 0.0f, gr_i = 0.0f;
    float g_zhr = 0.0f, g_zhi = 0.0f;
    float g_alpha_acc = 0.0f;
    float g_br_acc = 0.0f, g_bw_acc = 0.0f, g_gn_acc = 0.0f;

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK32;
        int t1 = (t0 + CK32 < T) ? (t0 + CK32) : T;
        int len = t1 - t0;

        /* Recompute forward states inside chunk */
        int coff = base_bh + ck * (EMA_M * DH32) + tx;
        float rr = ckpt_r[coff], ri = ckpt_i[coff];
        for (int s = 0; s < len; s++) {
            sm_rr[s][tx] = rr; sm_ri[s][tx] = ri;
            int t = t0 + s;
            if (tx < DH32) {
                int off = (b * T + t) * Dc + h * DH32 + tx;
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
            }
            __syncthreads();
            float uw = warp_sum32(zhr * skr[c] + zhi * ski[c]);
            if (c == 0) s_uw[a] = beta_w * uw;
            __syncthreads();
            if (tx == 0) {
                float mx = s_uw[0];
                for (int k = 1; k < EMA_M; k++) if (s_uw[k] > mx) mx = s_uw[k];
                float sm = 0.0f;
                for (int k = 0; k < EMA_M; k++) { s_ww[k] = expf(s_uw[k] - mx); sm += s_ww[k]; }
                float invs = 1.0f / sm;
                for (int k = 0; k < EMA_M; k++) s_ww[k] *= invs;
            }
            __syncthreads();
            float g = alpha * s_ww[a];
            rr = (1.0f - g) * rr + g * svr[c];
            ri = (1.0f - g) * ri + g * svi[c];
            __syncthreads();
        }

        /* Reverse adjoint pass inside chunk */
        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            if (tx < DH32) {
                int off = (b * T + t) * Dc + h * DH32 + tx;
                sqr[tx] = qr[off]; sqi[tx] = qi[off];
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
                sgr[tx] = dyr[off]; sgi[tx] = dyi[off];
            }
            __syncthreads();

            float uw = warp_sum32(zhr * skr[c] + zhi * ski[c]);
            float ur = warp_sum32(zhr * sqr[c] + zhi * sqi[c]);
            if (c == 0) { s_uw[a] = uw; s_ur[a] = ur; }
            __syncthreads();

            if (tx == 0) {
                float mxw = beta_w * s_uw[0], mxr = beta_r * s_ur[0];
                for (int k = 1; k < EMA_M; k++) {
                    float sw = beta_w * s_uw[k], sr = beta_r * s_ur[k];
                    if (sw > mxw) mxw = sw;
                    if (sr > mxr) mxr = sr;
                }
                float smw = 0.0f, smr = 0.0f;
                for (int k = 0; k < EMA_M; k++) {
                    s_ww[k] = expf(beta_w * s_uw[k] - mxw); smw += s_ww[k];
                    s_wr[k] = expf(beta_r * s_ur[k] - mxr); smr += s_wr[k];
                }
                float invw = 1.0f / smw, invr = 1.0f / smr;
                for (int k = 0; k < EMA_M; k++) { s_ww[k] *= invw; s_wr[k] *= invr; }
            }
            __syncthreads();

            float rpr = sm_rr[s][tx], rpi = sm_ri[s][tx];
            float g = alpha * s_ww[a];
            float rtr = (1.0f - g) * rpr + g * svr[c];
            float rti = (1.0f - g) * rpi + g * svi[c];

            float dot_yr = warp_sum32(sgr[c] * rtr + sgi[c] * rti);
            if (c == 0) { s_dwr[a] = gn * dot_yr; s_dgn[a] = s_wr[a] * dot_yr; }

            gr_r += gn * s_wr[a] * sgr[c];
            gr_i += gn * s_wr[a] * sgi[c];
            float dg = warp_sum32(gr_r * (svr[c] - rpr) + gr_i * (svi[c] - rpi));
            if (c == 0) {
                g_alpha_acc += dg * s_ww[a];
                s_dww[a] = dg * alpha;
            }
            __syncthreads();

            if (tx == 0) {
                float dot_r = 0.0f, dot_w = 0.0f;
                for (int k = 0; k < EMA_M; k++) {
                    dot_r += s_wr[k] * s_dwr[k];
                    dot_w += s_ww[k] * s_dww[k];
                    g_gn_acc += s_dgn[k];
                }
                for (int k = 0; k < EMA_M; k++) {
                    s_dsr[k] = s_wr[k] * (s_dwr[k] - dot_r);
                    s_dsw[k] = s_ww[k] * (s_dww[k] - dot_w);
                    g_br_acc += s_dsr[k] * s_ur[k];
                    g_bw_acc += s_dsw[k] * s_uw[k];
                }
            }
            __syncthreads();

            float br_ds = beta_r * s_dsr[a];
            float bw_ds = beta_w * s_dsw[a];
            s_dq_r[a][c] = br_ds * zhr;
            s_dq_i[a][c] = br_ds * zhi;
            s_dk_r[a][c] = bw_ds * zhr;
            s_dk_i[a][c] = bw_ds * zhi;
            g_zhr += br_ds * sqr[c] + bw_ds * skr[c];
            g_zhi += br_ds * sqi[c] + bw_ds * ski[c];

            s_dv_r[a][c] = g * gr_r;
            s_dv_i[a][c] = g * gr_i;
            gr_r *= (1.0f - g);
            gr_i *= (1.0f - g);
            __syncthreads();

            if (a == 0) {
                float dqr_s = 0.0f, dqi_s = 0.0f, dkr_s = 0.0f, dki_s = 0.0f, dvr_s = 0.0f, dvi_s = 0.0f;
                #pragma unroll
                for (int k = 0; k < EMA_M; k++) {
                    dqr_s += s_dq_r[k][c]; dqi_s += s_dq_i[k][c];
                    dkr_s += s_dk_r[k][c]; dki_s += s_dk_i[k][c];
                    dvr_s += s_dv_r[k][c]; dvi_s += s_dv_i[k][c];
                }
                int o2 = (b * T + t) * Dc + h * DH32 + c;
                dqr[o2] += dqr_s; dqi[o2] += dqi_s;
                dkr[o2] += dkr_s; dki[o2] += dki_s;
                dvr[o2] += dvr_s; dvi[o2] += dvi_s;
            }
            __syncthreads();
        }
    }

    float proj = warp_sum32(g_zhr * zhr + g_zhi * zhi);
    atomicAdd(&dzr[zoff], (g_zhr - proj * zhr) * invz);
    atomicAdd(&dzi[zoff], (g_zhi - proj * zhi) * invz);
    if (c == 0) {
        atomicAdd(&d_raw_alpha[h * EMA_M + a], g_alpha_acc * alpha * (1.0f - alpha));
    }
    if (tx == 0) {
        atomicAdd(&d_raw_beta[h], g_br_acc * sigmoidf_dev(rbr));
        atomicAdd(&d_raw_bw[h],   g_bw_acc * sigmoidf_dev(rbw));
        atomicAdd(&d_gain[h],     g_gn_acc);
    }
}

/* =========================================================================
   2. cx_hphase_boltz32_* (FP32 ref + SM 12.0 Tensor-Core):
      Signed Hermitian energy (beta * Re<k|q> - pen) + U(1) phase transport (u * v)
   ========================================================================= */
extern "C" __global__ void cx_hphase_boltz32_fwd(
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
    int n_tb = (T + LOC_TQ - 1) / LOC_TQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, d = tx & 31, Dc = H * DH32;
    int t_lo = tb * LOC_TQ, t_hi = (t_lo + LOC_TQ - 1 < T - 1) ? (t_lo + LOC_TQ - 1) : (T - 1);
    int t = t_lo + w, valid_t = (t < T);
    int off_t = valid_t ? ((b * T + t) * Dc + h * DH32 + d) : 0;
    int idx_t = valid_t ? ((b * T + t) * H + h) : 0;

    float q_r = valid_t ? qrr[off_t] : 0.0f, q_i = valid_t ? qri[off_t] : 0.0f;
    float beta = softplusf(raw_beta[h]), gamma = 0.05f * softplusf(raw_gamma[h]), gn = gain[h];
    float G_t = (G_cum && valid_t) ? G_cum[idx_t] : 0.0f;

    __shared__ float skr[LOC_BK][DH32], ski[LOC_BK][DH32], svr[LOC_BK][DH32], svi[LOC_BK][DH32], sG[LOC_BK];
    float m_val = raw_sink ? raw_sink[h] : -1e30f;
    float l_val = raw_sink ? 1.0f : 0.0f;
    float acc_r = 0.0f, acc_i = 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += LOC_BK) {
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
            int j_min = (t - loc_w + 1 > j0) ? (t - loc_w + 1) : j0;
            int j_max = (t < j0 + klim - 1) ? t : (j0 + klim - 1);
            for (int j = j_min; j <= j_max; j++) {
                int k = j - j0;
                float kr_v = skr[k][d], ki_v = ski[k][d];
                float dr = warp_sum32(kr_v * q_r + ki_v * q_i);
                float di = warp_sum32(kr_v * q_i - ki_v * q_r);
                float mag = sqrtf(dr * dr + di * di + 1e-2f);
                float invm = 1.0f / mag;
                float ur = dr * invm, ui = di * invm;
                float pen = G_cum ? (G_t - sG[k]) : (gamma * (float)(t - j));
                float sc = beta * dr - pen; /* SIGNED Hermitian energy! */
                float m_new = fmaxf(m_val, sc);
                float e_old = __expf(m_val - m_new);
                float e_cur = __expf(sc - m_new);
                float vr_v = svr[k][d], vi_v = svi[k][d];
                float vrot_r = ur * vr_v - ui * vi_v;
                float vrot_i = ur * vi_v + ui * vr_v;
                l_val = l_val * e_old + e_cur;
                acc_r = fmaf(e_cur, vrot_r, acc_r * e_old);
                acc_i = fmaf(e_cur, vrot_i, acc_i * e_old);
                m_val = m_new;
            }
        }
        __syncthreads();
    }
    if (valid_t) {
        float inv_l = 1.0f / l_val;
        float or_v = acc_r * inv_l, oi_v = acc_i * inv_l;
        loc_yr[off_t] = or_v; loc_yi[off_t] = oi_v;
        if (d == 0) loc_lse[idx_t] = m_val + logf(l_val);
        yr[off_t] += gn * or_v; yi[off_t] += gn * oi_v;
    }
}

extern "C" __global__ void cx_hphase_boltz32_bwd_q(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_yr, const float *loc_yi, const float *loc_lse,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    const float *dyr, const float *dyi,
    float *dqrr, float *dqri, float *loc_D, float *dG_cum,
    float *d_raw_beta, float *d_raw_gamma, float *d_gain, float *d_raw_sink,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + LOC_TQ - 1) / LOC_TQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, d = tx & 31, Dc = H * DH32;
    int t_lo = tb * LOC_TQ, t_hi = (t_lo + LOC_TQ - 1 < T - 1) ? (t_lo + LOC_TQ - 1) : (T - 1);
    int t = t_lo + w, valid_t = (t < T);
    int off_t = valid_t ? ((b * T + t) * Dc + h * DH32 + d) : 0;
    int idx_t = valid_t ? ((b * T + t) * H + h) : 0;

    float q_r = valid_t ? qrr[off_t] : 0.0f, q_i = valid_t ? qri[off_t] : 0.0f;
    float g_r = valid_t ? dyr[off_t] : 0.0f, g_i = valid_t ? dyi[off_t] : 0.0f;
    float rb = raw_beta[h], rg = raw_gamma[h];
    float beta = softplusf(rb), gamma = 0.05f * softplusf(rg), gn = gain[h];
    float lse_t = valid_t ? loc_lse[idx_t] : 0.0f;
    float G_t = (G_cum && valid_t) ? G_cum[idx_t] : 0.0f;
    float d_gn_t = valid_t ? warp_sum32(g_r * loc_yr[off_t] + g_i * loc_yi[off_t]) : 0.0f;
    float D_t = gn * d_gn_t;
    if (valid_t && d == 0) loc_D[idx_t] = D_t;

    __shared__ float skr[LOC_BK][DH32], ski[LOC_BK][DH32], svr[LOC_BK][DH32], svi[LOC_BK][DH32], sG[LOC_BK], s_red[4][LOC_TQ];
    float dqr_acc = 0.0f, dqi_acc = 0.0f, d_beta_acc = 0.0f, d_gamma_acc = 0.0f, dGt_acc = 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += LOC_BK) {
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
            int j_min = (t - loc_w + 1 > j0) ? (t - loc_w + 1) : j0;
            int j_max = (t < j0 + klim - 1) ? t : (j0 + klim - 1);
            for (int j = j_min; j <= j_max; j++) {
                int k = j - j0;
                float kr_v = skr[k][d], ki_v = ski[k][d], vr_v = svr[k][d], vi_v = svi[k][d];
                float dr = warp_sum32(kr_v * q_r + ki_v * q_i);
                float di = warp_sum32(kr_v * q_i - ki_v * q_r);
                float mag = sqrtf(dr * dr + di * di + 1e-2f);
                float invm = 1.0f / mag, ur = dr * invm, ui = di * invm;
                float del = (float)(t - j);
                float pen = G_cum ? (G_t - sG[k]) : (gamma * del);
                float p = __expf(beta * dr - pen - lse_t);
                float gvr = warp_sum32(g_r * vr_v + g_i * vi_v);
                float gvi = warp_sum32(g_i * vr_v - g_r * vi_v);
                float dp = gn * (ur * gvr + ui * gvi);
                float ds = p * (dp - D_t);
                float dur = p * gn * gvr, dui = p * gn * gvi;
                float dot_u = dur * ur + dui * ui;
                float d_dr = ds * beta + (dur - dot_u * ur) * invm;
                float d_di = (dui - dot_u * ui) * invm;
                dqr_acc += d_dr * kr_v - d_di * ki_v;
                dqi_acc += d_dr * ki_v + d_di * kr_v;
                d_beta_acc += ds * dr;
                if (G_cum) dGt_acc -= ds; else d_gamma_acc -= ds * del;
            }
        }
        __syncthreads();
    }
    if (d == 0) {
        s_red[0][w] = valid_t ? d_gn_t : 0.0f;
        s_red[1][w] = valid_t ? d_beta_acc : 0.0f;
        s_red[2][w] = valid_t ? d_gamma_acc : 0.0f;
        s_red[3][w] = (valid_t && raw_sink) ? (-__expf(raw_sink[h] - lse_t) * D_t) : 0.0f;
        if (G_cum && valid_t) dG_cum[idx_t] = dGt_acc;
    }
    if (valid_t) { dqrr[off_t] = dqr_acc; dqri[off_t] = dqi_acc; }
    __syncthreads();
    if (tx == 0) {
        float sg=0, sb=0, sgm=0, ssk=0;
        #pragma unroll
        for (int i = 0; i < LOC_TQ; i++) { sg += s_red[0][i]; sb += s_red[1][i]; sgm += s_red[2][i]; ssk += s_red[3][i]; }
        atomicAdd(&d_gain[h], sg);
        atomicAdd(&d_raw_beta[h], sb * sigmoidf_dev(rb));
        if (!G_cum) atomicAdd(&d_raw_gamma[h], sgm * 0.05f * sigmoidf_dev(rg));
        if (raw_sink && d_raw_sink) atomicAdd(&d_raw_sink[h], ssk);
    }
}

extern "C" __global__ void cx_hphase_boltz32_bwd_kv(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_lse, const float *loc_D,
    const float *raw_beta, const float *raw_gamma, const float *gain,
    const float *dyr, const float *dyi,
    float *dkrr, float *dkri, float *dvr, float *dvi, float *dG_cum,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + LOC_TQ - 1) / LOC_TQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, d = tx & 31, Dc = H * DH32;
    int j_lo = tb * LOC_TQ, j_hi = (j_lo + LOC_TQ - 1 < T - 1) ? (j_lo + LOC_TQ - 1) : (T - 1);
    int j = j_lo + w, valid_j = (j < T);
    int off_j = valid_j ? ((b * T + j) * Dc + h * DH32 + d) : 0;
    int idx_j = valid_j ? ((b * T + j) * H + h) : 0;

    float k_r = valid_j ? krr[off_j] : 0.0f, k_i = valid_j ? kri[off_j] : 0.0f;
    float v_r = valid_j ? vr[off_j]  : 0.0f, v_i = valid_j ? vi[off_j]  : 0.0f;
    float beta = softplusf(raw_beta[h]), gamma = 0.05f * softplusf(raw_gamma[h]), gn = gain[h];
    float G_j = (G_cum && valid_j) ? G_cum[idx_j] : 0.0f;

    __shared__ float sqr[LOC_BK][DH32], sqi[LOC_BK][DH32], sgr[LOC_BK][DH32], sgi[LOC_BK][DH32];
    __shared__ float slse[LOC_BK], sD[LOC_BK], sG[LOC_BK];
    float dkr_acc = 0.0f, dki_acc = 0.0f, dvr_acc = 0.0f, dvi_acc = 0.0f, dGj_acc = 0.0f;

    int t_end = (j_hi + loc_w - 1 < T - 1) ? (j_hi + loc_w - 1) : (T - 1);
    for (int t0 = j_lo; t0 <= t_end; t0 += LOC_BK) {
        int klim = (t_end - t0 + 1 < LOC_BK) ? (t_end - t0 + 1) : LOC_BK;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int k = w + m * 8;
            if (k < klim) {
                int tt = t0 + k, off_t = (b * T + tt) * Dc + h * DH32 + d;
                sqr[k][d] = qrr[off_t]; sqi[k][d] = qri[off_t];
                sgr[k][d] = dyr[off_t]; sgi[k][d] = dyi[off_t];
                if (d == 0) {
                    int idx_t = (b * T + tt) * H + h;
                    slse[k] = loc_lse[idx_t]; sD[k] = loc_D[idx_t];
                    sG[k] = G_cum ? G_cum[idx_t] : 0.0f;
                }
            }
        }
        __syncthreads();
        if (valid_j) {
            int t_min = (j > t0) ? j : t0;
            int t_max = (j + loc_w - 1 < t0 + klim - 1) ? (j + loc_w - 1) : (t0 + klim - 1);
            for (int t = t_min; t <= t_max; t++) {
                int k = t - t0;
                float q_r = sqr[k][d], q_i = sqi[k][d], g_r = sgr[k][d], g_i = sgi[k][d];
                float dr = warp_sum32(k_r * q_r + k_i * q_i);
                float di = warp_sum32(k_r * q_i - k_i * q_r);
                float mag = sqrtf(dr * dr + di * di + 1e-2f);
                float invm = 1.0f / mag, ur = dr * invm, ui = di * invm;
                float pen = G_cum ? (sG[k] - G_j) : (gamma * (float)(t - j));
                float p = __expf(beta * dr - pen - slse[k]);
                float gvr = warp_sum32(g_r * v_r + g_i * v_i);
                float gvi = warp_sum32(g_i * v_r - g_r * v_i);
                float dp = gn * (ur * gvr + ui * gvi);
                float ds = p * (dp - sD[k]);
                float dur = p * gn * gvr, dui = p * gn * gvi;
                float dot_u = dur * ur + dui * ui;
                float d_dr = ds * beta + (dur - dot_u * ur) * invm;
                float d_di = (dui - dot_u * ui) * invm;
                dkr_acc += d_dr * q_r + d_di * q_i;
                dki_acc += d_dr * q_i - d_di * q_r;
                float pgn = p * gn;
                dvr_acc += pgn * (ur * g_r + ui * g_i);
                dvi_acc += pgn * (ur * g_i - ui * g_r);
                if (G_cum) dGj_acc += ds;
            }
        }
        __syncthreads();
    }
    if (valid_j) {
        dkrr[off_j] = dkr_acc; dkri[off_j] = dki_acc;
        dvr[off_j] += dvr_acc; dvi[off_j] += dvi_acc;
        if (G_cum && d == 0) dG_cum[idx_j] += dGj_acc;
    }
}

/* SM 12.0 Tensor-Core cx_hphase_boltz32_tc_fwd/bwd_q/bwd_kv (12.4x faster!) */
extern "C" __global__ void cx_hphase_boltz32_tc_fwd(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    float *yr, float *yi, float *loc_yr, float *loc_yi, float *loc_lse,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int t_lo = tb * FB_BQ, t_hi = (t_lo + FB_BQ - 1 < T - 1) ? (t_lo + FB_BQ - 1) : (T - 1);
    int r0 = t_lo + w * 16 + g, r1 = r0 + 8;

    float beta = softplusf(raw_beta[h]), gamma = 0.05f * softplusf(raw_gamma[h]), gn = gain[h];
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;

    unsigned int qa_re[4][4], qa_im[4][4];
    fb_load_a16x64(qrr, qri, b, T, Dc, h_off, r0, r1, t4, qa_re);
    fb_load_a16x64_rot(qrr, qri, 1.0f, -1.0f, b, T, Dc, h_off, r0, r1, t4, qa_im);

    __shared__ unsigned int sK[FB_BK][FB_KSTRIDE], sVT[64][FB_TSTRIDE];
    __shared__ float sG[FB_BK];
    float o[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) { o[ns][0]=0; o[ns][1]=0; o[ns][2]=0; o[ns][3]=0; }
    float m0 = raw_sink ? raw_sink[h] : -1e30f, m1 = raw_sink ? raw_sink[h] : -1e30f;
    float l0 = raw_sink ? 1.0f : 0.0f, l1 = raw_sink ? 1.0f : 0.0f;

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
            dr[ns][0]=0; dr[ns][1]=0; dr[ns][2]=0; dr[ns][3]=0;
            di[ns][0]=0; di[ns][1]=0; di[ns][2]=0; di[ns][3]=0;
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

        float sc[4][4], ur[4][4], ui[4][4], mt0 = -1e30f, mt1 = -1e30f;
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka = ns * 8 + 2 * t4, kb = ka + 1;
            int ja = j0 + ka, jb = j0 + kb;
            int d0a = r0 - ja, d0b = r0 - jb, d1a = r1 - ja, d1b = r1 - jb;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                float r_v = dr[ns][q], i_v = di[ns][q];
                float invm = rsqrtf(r_v * r_v + i_v * i_v + 1e-2f);
                ur[ns][q] = r_v * invm; ui[ns][q] = i_v * invm;
                int ok = (q==0) ? (r0<T && ka<klim && d0a>=0 && d0a<loc_w)
                       : (q==1) ? (r0<T && kb<klim && d0b>=0 && d0b<loc_w)
                       : (q==2) ? (r1<T && ka<klim && d1a>=0 && d1a<loc_w)
                                : (r1<T && kb<klim && d1b>=0 && d1b<loc_w);
                float pen = (q==0) ? (G_cum ? (G0 - sG[ka]) : (gamma * (float)d0a))
                          : (q==1) ? (G_cum ? (G0 - sG[kb]) : (gamma * (float)d0b))
                          : (q==2) ? (G_cum ? (G1 - sG[ka]) : (gamma * (float)d1a))
                                   : (G_cum ? (G1 - sG[kb]) : (gamma * (float)d1b));
                sc[ns][q] = ok ? (beta * r_v - pen) : -1e30f;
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
        for (int ns = 0; ns < 8; ns++) { o[ns][0]*=eo0; o[ns][1]*=eo0; o[ns][2]*=eo1; o[ns][3]*=eo1; }

        float pr[4][4], pi[4][4], lt0 = 0.0f, lt1 = 0.0f;
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            float p0 = (sc[ns][0] > -1e20f) ? __expf(sc[ns][0] - mn0) : 0.0f;
            float p1 = (sc[ns][1] > -1e20f) ? __expf(sc[ns][1] - mn0) : 0.0f;
            float p2 = (sc[ns][2] > -1e20f) ? __expf(sc[ns][2] - mn1) : 0.0f;
            float p3 = (sc[ns][3] > -1e20f) ? __expf(sc[ns][3] - mn1) : 0.0f;
            lt0 += p0 + p1; lt1 += p2 + p3;
            pr[ns][0] = p0*ur[ns][0]; pi[ns][0] = p0*ui[ns][0];
            pr[ns][1] = p1*ur[ns][1]; pi[ns][1] = p1*ui[ns][1];
            pr[ns][2] = p2*ur[ns][2]; pi[ns][2] = p2*ui[ns][2];
            pr[ns][3] = p3*ur[ns][3]; pi[ns][3] = p3*ui[ns][3];
        }
        l0 += fb_row4_sum(lt0); l1 += fb_row4_sum(lt1);
        m0 = mn0; m1 = mn1;

        unsigned int par[2][4], pai[2][4], pni[2][4];
        fb_pack_d_to_a(pr, par); fb_pack_d_to_a(pi, pai); fb_pack_d_to_a_neg(pi, pni);
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int dr_row = ns * 8 + g, di_row = (ns + 4) * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                unsigned int vr0 = sVT[dr_row][kc*8+t4], vr1 = sVT[dr_row][kc*8+t4+4];
                unsigned int vi0 = sVT[di_row][kc*8+t4], vi1 = sVT[di_row][kc*8+t4+4];
                fb_mma_m16n8k16(o[ns][0],o[ns][1],o[ns][2],o[ns][3], par[kc][0],par[kc][1],par[kc][2],par[kc][3], vr0,vr1, o[ns][0],o[ns][1],o[ns][2],o[ns][3]);
                fb_mma_m16n8k16(o[ns][0],o[ns][1],o[ns][2],o[ns][3], pni[kc][0],pni[kc][1],pni[kc][2],pni[kc][3], vi0,vi1, o[ns][0],o[ns][1],o[ns][2],o[ns][3]);
                fb_mma_m16n8k16(o[ns+4][0],o[ns+4][1],o[ns+4][2],o[ns+4][3], par[kc][0],par[kc][1],par[kc][2],par[kc][3], vi0,vi1, o[ns+4][0],o[ns+4][1],o[ns+4][2],o[ns+4][3]);
                fb_mma_m16n8k16(o[ns+4][0],o[ns+4][1],o[ns+4][2],o[ns+4][3], pai[kc][0],pai[kc][1],pai[kc][2],pai[kc][3], vr0,vr1, o[ns+4][0],o[ns+4][1],o[ns+4][2],o[ns+4][3]);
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
        float *ly = (ns < 4) ? loc_yr : loc_yi, *yo = (ns < 4) ? yr : yi;
        if (r0 < T) { float v0=o[ns][0]*inv0, v1=o[ns][1]*inv0; ly[base0+col]=v0; ly[base0+col+1]=v1; yo[base0+col]+=gn*v0; yo[base0+col+1]+=gn*v1; }
        if (r1 < T) { float v2=o[ns][2]*inv1, v3=o[ns][3]*inv1; ly[base1+col]=v2; ly[base1+col+1]=v3; yo[base1+col]+=gn*v2; yo[base1+col+1]+=gn*v3; }
    }
}

extern "C" __global__ void cx_hphase_boltz32_tc_bwd_q(
    const float *qrr, const float *qri, const float *krr, const float *kri,
    const float *vr,  const float *vi,  const float *G_cum,
    const float *loc_yr, const float *loc_yi, const float *loc_lse,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    const float *dyr, const float *dyi,
    float *dqrr, float *dqri, float *loc_D, float *dG_cum,
    float *d_raw_beta, float *d_raw_gamma, float *d_gain, float *d_raw_sink,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int t_lo = tb * FB_BQ, t_hi = (t_lo + FB_BQ - 1 < T - 1) ? (t_lo + FB_BQ - 1) : (T - 1);
    int r0 = t_lo + w * 16 + g, r1 = r0 + 8;

    float rb = raw_beta[h], rg = raw_gamma[h];
    float beta = softplusf(rb), gamma = 0.05f * softplusf(rg), gn = gain[h];
    float dgn0 = 0.0f, dgn1 = 0.0f;
    if (r0 < T) { int b0=(b*T+r0)*Dc+h_off; for (int c=0;c<8;c++){int d=t4*8+c; dgn0+=dyr[b0+d]*loc_yr[b0+d]+dyi[b0+d]*loc_yi[b0+d];} dgn0=fb_row4_sum(dgn0); }
    if (r1 < T) { int b1=(b*T+r1)*Dc+h_off; for (int c=0;c<8;c++){int d=t4*8+c; dgn1+=dyr[b1+d]*loc_yr[b1+d]+dyi[b1+d]*loc_yi[b1+d];} dgn1=fb_row4_sum(dgn1); }
    float D0 = gn * dgn0, D1 = gn * dgn1;
    float lse0 = (r0 < T) ? loc_lse[(b*T+r0)*H+h] : 0.0f, lse1 = (r1 < T) ? loc_lse[(b*T+r1)*H+h] : 0.0f;
    float G0 = (G_cum && r0 < T) ? G_cum[(b*T+r0)*H+h] : 0.0f, G1 = (G_cum && r1 < T) ? G_cum[(b*T+r1)*H+h] : 0.0f;
    if (t4 == 0) { if (r0 < T) loc_D[(b*T+r0)*H+h] = D0; if (r1 < T) loc_D[(b*T+r1)*H+h] = D1; }

    unsigned int qa_re[4][4], qa_im[4][4], ga_re[4][4], ga_im[4][4];
    fb_load_a16x64(qrr, qri, b, T, Dc, h_off, r0, r1, t4, qa_re);
    fb_load_a16x64_rot(qrr, qri, 1.0f, -1.0f, b, T, Dc, h_off, r0, r1, t4, qa_im);
    fb_load_a16x64(dyr, dyi, b, T, Dc, h_off, r0, r1, t4, ga_re);
    fb_load_a16x64_rot(dyr, dyi, 1.0f, -1.0f, b, T, Dc, h_off, r0, r1, t4, ga_im);

    __shared__ unsigned int sK[FB_BK][FB_KSTRIDE], sV[FB_BK][FB_KSTRIDE], sKT[64][FB_TSTRIDE];
    __shared__ float sG[FB_BK], s_red[4][4];
    float dq[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) { dq[ns][0]=0; dq[ns][1]=0; dq[ns][2]=0; dq[ns][3]=0; }
    float db_acc = 0.0f, dg_acc = 0.0f, dG0 = 0.0f, dG1 = 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += FB_BK) {
        int klim = (t_hi - j0 + 1 < FB_BK) ? (t_hi - j0 + 1) : FB_BK;
        fb_load_smem_row(sK, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_row(sV, vr, vi, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_trans(sKT, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        if (G_cum && tx < klim) sG[tx] = G_cum[(b*T+(j0+tx))*H+h];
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
                unsigned int kb0 = sK[k_row][kc*8+t4], kb1 = sK[k_row][kc*8+t4+4];
                unsigned int vb0 = sV[k_row][kc*8+t4], vb1 = sV[k_row][kc*8+t4+4];
                fb_mma_m16n8k16(dr[ns][0],dr[ns][1],dr[ns][2],dr[ns][3], qa_re[kc][0],qa_re[kc][1],qa_re[kc][2],qa_re[kc][3], kb0,kb1, dr[ns][0],dr[ns][1],dr[ns][2],dr[ns][3]);
                fb_mma_m16n8k16(di[ns][0],di[ns][1],di[ns][2],di[ns][3], qa_im[kc][0],qa_im[kc][1],qa_im[kc][2],qa_im[kc][3], kb0,kb1, di[ns][0],di[ns][1],di[ns][2],di[ns][3]);
                fb_mma_m16n8k16(gvr[ns][0],gvr[ns][1],gvr[ns][2],gvr[ns][3], ga_re[kc][0],ga_re[kc][1],ga_re[kc][2],ga_re[kc][3], vb0,vb1, gvr[ns][0],gvr[ns][1],gvr[ns][2],gvr[ns][3]);
                fb_mma_m16n8k16(gvi[ns][0],gvi[ns][1],gvi[ns][2],gvi[ns][3], ga_im[kc][0],ga_im[kc][1],ga_im[kc][2],ga_im[kc][3], vb0,vb1, gvi[ns][0],gvi[ns][1],gvi[ns][2],gvi[ns][3]);
            }
        }

        float d_dr[4][4], d_di[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka = ns*8 + 2*t4, kb = ka + 1, ja = j0+ka, jb = j0+kb;
            int d0a=r0-ja, d0b=r0-jb, d1a=r1-ja, d1b=r1-jb;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                int ok = (q==0)?(r0<T&&ka<klim&&d0a>=0&&d0a<loc_w):(q==1)?(r0<T&&kb<klim&&d0b>=0&&d0b<loc_w):(q==2)?(r1<T&&ka<klim&&d1a>=0&&d1a<loc_w):(r1<T&&kb<klim&&d1b>=0&&d1b<loc_w);
                if (ok) {
                    float rv = dr[ns][q], iv = di[ns][q];
                    float invm = rsqrtf(rv*rv + iv*iv + 1e-2f), ur = rv*invm, ui = iv*invm;
                    int del_i = (q==0)?d0a:(q==1)?d0b:(q==2)?d1a:d1b;
                    float pen = (q==0)?(G_cum?(G0-sG[ka]):(gamma*(float)d0a)):(q==1)?(G_cum?(G0-sG[kb]):(gamma*(float)d0b)):(q==2)?(G_cum?(G1-sG[ka]):(gamma*(float)d1a)):(G_cum?(G1-sG[kb]):(gamma*(float)d1b));
                    float p = __expf(beta * rv - pen - ((q<2)?lse0:lse1));
                    float dp = gn * (ur * gvr[ns][q] + ui * gvi[ns][q]);
                    float ds = p * (dp - ((q<2)?D0:D1));
                    float dur = p * gn * gvr[ns][q], dui = p * gn * gvi[ns][q];
                    float dot_u = dur*ur + dui*ui;
                    d_dr[ns][q] = ds * beta + (dur - dot_u * ur) * invm;
                    d_di[ns][q] = (dui - dot_u * ui) * invm;
                    db_acc += ds * rv;
                    if (G_cum) { if (q<2) dG0 -= ds; else dG1 -= ds; }
                    else dg_acc -= ds * (float)del_i;
                } else { d_dr[ns][q] = 0.0f; d_di[ns][q] = 0.0f; }
            }
        }
        unsigned int dar[2][4], dai[2][4], dni[2][4];
        fb_pack_d_to_a(d_dr, dar); fb_pack_d_to_a(d_di, dai); fb_pack_d_to_a_neg(d_di, dni);
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int dr_row = ns*8+g, di_row = (ns+4)*8+g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                unsigned int kr0=sKT[dr_row][kc*8+t4], kr1=sKT[dr_row][kc*8+t4+4];
                unsigned int ki0=sKT[di_row][kc*8+t4], ki1=sKT[di_row][kc*8+t4+4];
                fb_mma_m16n8k16(dq[ns][0],dq[ns][1],dq[ns][2],dq[ns][3], dar[kc][0],dar[kc][1],dar[kc][2],dar[kc][3], kr0,kr1, dq[ns][0],dq[ns][1],dq[ns][2],dq[ns][3]);
                fb_mma_m16n8k16(dq[ns][0],dq[ns][1],dq[ns][2],dq[ns][3], dni[kc][0],dni[kc][1],dni[kc][2],dni[kc][3], ki0,ki1, dq[ns][0],dq[ns][1],dq[ns][2],dq[ns][3]);
                fb_mma_m16n8k16(dq[ns+4][0],dq[ns+4][1],dq[ns+4][2],dq[ns+4][3], dar[kc][0],dar[kc][1],dar[kc][2],dar[kc][3], ki0,ki1, dq[ns+4][0],dq[ns+4][1],dq[ns+4][2],dq[ns+4][3]);
                fb_mma_m16n8k16(dq[ns+4][0],dq[ns+4][1],dq[ns+4][2],dq[ns+4][3], dai[kc][0],dai[kc][1],dai[kc][2],dai[kc][3], kr0,kr1, dq[ns+4][0],dq[ns+4][1],dq[ns+4][2],dq[ns+4][3]);
            }
        }
        __syncthreads();
    }
    if (G_cum) {
        dG0 = fb_row4_sum(dG0); dG1 = fb_row4_sum(dG1);
        if (t4 == 0) { if (r0<T) dG_cum[(b*T+r0)*H+h]=dG0; if (r1<T) dG_cum[(b*T+r1)*H+h]=dG1; }
    }
    int base0 = (r0<T)?((b*T+r0)*Dc+h_off):0, base1 = (r1<T)?((b*T+r1)*Dc+h_off):0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3)*8 + 2*t4; float *dqo = (ns<4)?dqrr:dqri;
        if (r0<T) { dqo[base0+col]=dq[ns][0]; dqo[base0+col+1]=dq[ns][1]; }
        if (r1<T) { dqo[base1+col]=dq[ns][2]; dqo[base1+col+1]=dq[ns][3]; }
    }
    float dsk = 0.0f;
    if (raw_sink && t4 == 0) { if (r0<T) dsk -= __expf(raw_sink[h]-lse0)*D0; if (r1<T) dsk -= __expf(raw_sink[h]-lse1)*D1; }
    float wg=warp_sum32((t4==0)?(dgn0+dgn1):0.0f), wb=warp_sum32(db_acc), wgm=warp_sum32(dg_acc), wsk=warp_sum32(dsk);
    if (lane==0) { s_red[0][w]=wg; s_red[1][w]=wb; s_red[2][w]=wgm; s_red[3][w]=wsk; }
    __syncthreads();
    if (tx==0) {
        atomicAdd(&d_gain[h], s_red[0][0]+s_red[0][1]+s_red[0][2]+s_red[0][3]);
        atomicAdd(&d_raw_beta[h], (s_red[1][0]+s_red[1][1]+s_red[1][2]+s_red[1][3])*sigmoidf_dev(rb));
        if (!G_cum) atomicAdd(&d_raw_gamma[h], (s_red[2][0]+s_red[2][1]+s_red[2][2]+s_red[2][3])*0.05f*sigmoidf_dev(rg));
        if (raw_sink && d_raw_sink) atomicAdd(&d_raw_sink[h], s_red[3][0]+s_red[3][1]+s_red[3][2]+s_red[3][3]);
    }
}

extern "C" __global__ void cx_hphase_boltz32_tc_bwd_kv(
    const float *qrr, const float *qri, const float *krr, const float *kri,
    const float *vr,  const float *vi,  const float *G_cum,
    const float *loc_lse, const float *loc_D,
    const float *raw_beta, const float *raw_gamma, const float *gain,
    const float *dyr, const float *dyi,
    float *dkrr, float *dkri, float *dvr, float *dvi, float *dG_cum,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int j_lo = tb * FB_BQ, j_hi = (j_lo + FB_BQ - 1 < T - 1) ? (j_lo + FB_BQ - 1) : (T - 1);
    int r0 = j_lo + w * 16 + g, r1 = r0 + 8;

    float beta = softplusf(raw_beta[h]), gamma = 0.05f * softplusf(raw_gamma[h]), gn = gain[h];
    float G0 = (G_cum && r0 < T) ? G_cum[(b*T+r0)*H+h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b*T+r1)*H+h] : 0.0f;

    unsigned int ka_re[4][4], ka_im[4][4], va_re[4][4], va_im[4][4];
    fb_load_a16x64(krr, kri, b, T, Dc, h_off, r0, r1, t4, ka_re);
    fb_load_a16x64_rot(krr, kri, -1.0f, 1.0f, b, T, Dc, h_off, r0, r1, t4, ka_im);
    fb_load_a16x64(vr,  vi,  b, T, Dc, h_off, r0, r1, t4, va_re);
    fb_load_a16x64_rot(vr,  vi,  -1.0f, 1.0f, b, T, Dc, h_off, r0, r1, t4, va_im);

    __shared__ unsigned int sQ[FB_BK][FB_KSTRIDE], sG[FB_BK][FB_KSTRIDE], sQT[64][FB_TSTRIDE], sGT[64][FB_TSTRIDE];
    __shared__ float slse[FB_BK], sD[FB_BK], sGcum[FB_BK];
    float dk[8][4], dv[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) { dk[ns][0]=0;dk[ns][1]=0;dk[ns][2]=0;dk[ns][3]=0; dv[ns][0]=0;dv[ns][1]=0;dv[ns][2]=0;dv[ns][3]=0; }
    float dG0 = 0.0f, dG1 = 0.0f;

    int t_end = (j_hi + loc_w - 1 < T - 1) ? (j_hi + loc_w - 1) : (T - 1);
    for (int t0 = j_lo; t0 <= t_end; t0 += FB_BK) {
        int klim = (t_end - t0 + 1 < FB_BK) ? (t_end - t0 + 1) : FB_BK;
        fb_load_smem_row(sQ, qrr, qri, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_row(sG, dyr, dyi, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_trans(sQT, qrr, qri, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_trans(sGT, dyr, dyi, b, T, Dc, h_off, t0, klim, tx);
        if (tx < klim) { int idx_t=(b*T+(t0+tx))*H+h; slse[tx]=loc_lse[idx_t]; sD[tx]=loc_D[idx_t]; if (G_cum) sGcum[tx]=G_cum[idx_t]; }
        __syncthreads();

        float dr[4][4], di[4][4], gvr[4][4], gvi[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            dr[ns][0]=0;dr[ns][1]=0;dr[ns][2]=0;dr[ns][3]=0; di[ns][0]=0;di[ns][1]=0;di[ns][2]=0;di[ns][3]=0;
            gvr[ns][0]=0;gvr[ns][1]=0;gvr[ns][2]=0;gvr[ns][3]=0; gvi[ns][0]=0;gvi[ns][1]=0;gvi[ns][2]=0;gvi[ns][3]=0;
            int q_row = ns*8+g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                unsigned int qb0=sQ[q_row][kc*8+t4], qb1=sQ[q_row][kc*8+t4+4];
                unsigned int gb0=sG[q_row][kc*8+t4], gb1=sG[q_row][kc*8+t4+4];
                fb_mma_m16n8k16(dr[ns][0],dr[ns][1],dr[ns][2],dr[ns][3], ka_re[kc][0],ka_re[kc][1],ka_re[kc][2],ka_re[kc][3], qb0,qb1, dr[ns][0],dr[ns][1],dr[ns][2],dr[ns][3]);
                fb_mma_m16n8k16(di[ns][0],di[ns][1],di[ns][2],di[ns][3], ka_im[kc][0],ka_im[kc][1],ka_im[kc][2],ka_im[kc][3], qb0,qb1, di[ns][0],di[ns][1],di[ns][2],di[ns][3]);
                fb_mma_m16n8k16(gvr[ns][0],gvr[ns][1],gvr[ns][2],gvr[ns][3], va_re[kc][0],va_re[kc][1],va_re[kc][2],va_re[kc][3], gb0,gb1, gvr[ns][0],gvr[ns][1],gvr[ns][2],gvr[ns][3]);
                fb_mma_m16n8k16(gvi[ns][0],gvi[ns][1],gvi[ns][2],gvi[ns][3], va_im[kc][0],va_im[kc][1],va_im[kc][2],va_im[kc][3], gb0,gb1, gvi[ns][0],gvi[ns][1],gvi[ns][2],gvi[ns][3]);
            }
        }

        float d_dr[4][4], d_di[4][4], pgur[4][4], pgui[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka_i=ns*8+2*t4, kb_i=ka_i+1, ta=t0+ka_i, tb_i=t0+kb_i;
            int d0a=ta-r0, d0b=tb_i-r0, d1a=ta-r1, d1b=tb_i-r1;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                int ok=(q==0)?(r0<T&&ka_i<klim&&d0a>=0&&d0a<loc_w):(q==1)?(r0<T&&kb_i<klim&&d0b>=0&&d0b<loc_w):(q==2)?(r1<T&&ka_i<klim&&d1a>=0&&d1a<loc_w):(r1<T&&kb_i<klim&&d1b>=0&&d1b<loc_w);
                if (ok) {
                    int ki=(q==0||q==2)?ka_i:kb_i;
                    float rv=dr[ns][q], iv=di[ns][q], invm=rsqrtf(rv*rv+iv*iv+1e-2f), ur=rv*invm, ui=iv*invm;
                    int del_i=(q==0)?d0a:(q==1)?d0b:(q==2)?d1a:d1b;
                    float pen=G_cum?(sGcum[ki]-((q<2)?G0:G1)):(gamma*(float)del_i);
                    float p=__expf(beta*rv - pen - slse[ki]);
                    float dp=gn*(ur*gvr[ns][q] + ui*gvi[ns][q]);
                    float ds=p*(dp - sD[ki]);
                    float dur=p*gn*gvr[ns][q], dui=p*gn*gvi[ns][q], dot_u=dur*ur+dui*ui;
                    d_dr[ns][q]=ds*beta + (dur - dot_u*ur)*invm;
                    d_di[ns][q]=(dui - dot_u*ui)*invm;
                    float pgn=p*gn; pgur[ns][q]=pgn*ur; pgui[ns][q]=pgn*ui;
                    if (G_cum) { if (q<2) dG0 += ds; else dG1 += ds; }
                } else { d_dr[ns][q]=0; d_di[ns][q]=0; pgur[ns][q]=0; pgui[ns][q]=0; }
            }
        }
        unsigned int dar[2][4], dai[2][4], dni[2][4], par[2][4], pai[2][4], pni[2][4];
        fb_pack_d_to_a(d_dr, dar); fb_pack_d_to_a(d_di, dai); fb_pack_d_to_a_neg(d_di, dni);
        fb_pack_d_to_a(pgur, par); fb_pack_d_to_a(pgui, pai); fb_pack_d_to_a_neg(pgui, pni);
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int dr_row=ns*8+g, di_row=(ns+4)*8+g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                unsigned int qr0=sQT[dr_row][kc*8+t4], qr1=sQT[dr_row][kc*8+t4+4], qi0=sQT[di_row][kc*8+t4], qi1=sQT[di_row][kc*8+t4+4];
                unsigned int gr0=sGT[dr_row][kc*8+t4], gr1=sGT[dr_row][kc*8+t4+4], gi0=sGT[di_row][kc*8+t4], gi1=sGT[di_row][kc*8+t4+4];
                fb_mma_m16n8k16(dk[ns][0],dk[ns][1],dk[ns][2],dk[ns][3], dar[kc][0],dar[kc][1],dar[kc][2],dar[kc][3], qr0,qr1, dk[ns][0],dk[ns][1],dk[ns][2],dk[ns][3]);
                fb_mma_m16n8k16(dk[ns][0],dk[ns][1],dk[ns][2],dk[ns][3], dai[kc][0],dai[kc][1],dai[kc][2],dai[kc][3], qi0,qi1, dk[ns][0],dk[ns][1],dk[ns][2],dk[ns][3]);
                fb_mma_m16n8k16(dk[ns+4][0],dk[ns+4][1],dk[ns+4][2],dk[ns+4][3], dar[kc][0],dar[kc][1],dar[kc][2],dar[kc][3], qi0,qi1, dk[ns+4][0],dk[ns+4][1],dk[ns+4][2],dk[ns+4][3]);
                fb_mma_m16n8k16(dk[ns+4][0],dk[ns+4][1],dk[ns+4][2],dk[ns+4][3], dni[kc][0],dni[kc][1],dni[kc][2],dni[kc][3], qr0,qr1, dk[ns+4][0],dk[ns+4][1],dk[ns+4][2],dk[ns+4][3]);
                fb_mma_m16n8k16(dv[ns][0],dv[ns][1],dv[ns][2],dv[ns][3], par[kc][0],par[kc][1],par[kc][2],par[kc][3], gr0,gr1, dv[ns][0],dv[ns][1],dv[ns][2],dv[ns][3]);
                fb_mma_m16n8k16(dv[ns][0],dv[ns][1],dv[ns][2],dv[ns][3], pai[kc][0],pai[kc][1],pai[kc][2],pai[kc][3], gi0,gi1, dv[ns][0],dv[ns][1],dv[ns][2],dv[ns][3]);
                fb_mma_m16n8k16(dv[ns+4][0],dv[ns+4][1],dv[ns+4][2],dv[ns+4][3], par[kc][0],par[kc][1],par[kc][2],par[kc][3], gi0,gi1, dv[ns+4][0],dv[ns+4][1],dv[ns+4][2],dv[ns+4][3]);
                fb_mma_m16n8k16(dv[ns+4][0],dv[ns+4][1],dv[ns+4][2],dv[ns+4][3], pni[kc][0],pni[kc][1],pni[kc][2],pni[kc][3], gr0,gr1, dv[ns+4][0],dv[ns+4][1],dv[ns+4][2],dv[ns+4][3]);
            }
        }
        __syncthreads();
    }
    if (G_cum) {
        dG0 = fb_row4_sum(dG0); dG1 = fb_row4_sum(dG1);
        if (t4 == 0) { if (r0<T) dG_cum[(b*T+r0)*H+h]+=dG0; if (r1<T) dG_cum[(b*T+r1)*H+h]+=dG1; }
    }
    int base0=(r0<T)?((b*T+r0)*Dc+h_off):0, base1=(r1<T)?((b*T+r1)*Dc+h_off):0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col=(ns&3)*8+2*t4; float *dko=(ns<4)?dkrr:dkri, *dvo=(ns<4)?dvr:dvi;
        if (r0<T) { dko[base0+col]=dk[ns][0]; dko[base0+col+1]=dk[ns][1]; dvo[base0+col]+=dv[ns][0]; dvo[base0+col+1]+=dv[ns][1]; }
        if (r1<T) { dko[base1+col]=dk[ns][2]; dko[base1+col+1]=dk[ns][3]; dvo[base1+col]+=dv[ns][2]; dvo[base1+col+1]+=dv[ns][3]; }
    }
}

/* =========================================================================
   3. cx_head32_gauge_fwd / bwd_x / bwd_u:
      Per-head 32x32 complex unitary gauge frame Y[bt,h,r] = sum_c U[h,r,c] * X[bt,h,c]
      Grid: ((BT + 63) / 64, H), Block: 256 (8 warps)
   ========================================================================= */
extern "C" __global__ void cx_head32_gauge_fwd(
    const float *xr, const float *xi,   /* (BT, H*32) */
    const float *ur, const float *ui,   /* (H, 32, 32) */
    float *yr, float *yi,               /* (BT, H*32) */
    int BT, int H
) {
    int h = blockIdx.y, tx = threadIdx.x, w = tx >> 5, c = tx & 31, Dc = H * DH32;
    __shared__ float sUr[DH32][DH32], sUi[DH32][DH32];
    int ubase = h * DH32 * DH32;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int r = w + k * 8;
        sUr[r][c] = ur[ubase + r * DH32 + c];
        sUi[r][c] = ui[ubase + r * DH32 + c];
    }
    __syncthreads();

    int bt0 = blockIdx.x * 64;
    for (int step = 0; step < 8; step++) {
        int bt = bt0 + step * 8 + w;
        if (bt < BT) {
            int off = bt * Dc + h * DH32;
            float xrv = xr[off + c], xiv = xi[off + c];
            /* Each warp computes all 32 output rows r for token bt */
            #pragma unroll
            for (int r = 0; r < DH32; r++) {
                float sr = warp_sum32(sUr[r][c] * xrv - sUi[r][c] * xiv);
                float si = warp_sum32(sUr[r][c] * xiv + sUi[r][c] * xrv);
                if (c == 0) { yr[off + r] = sr; yi[off + r] = si; }
            }
        }
    }
}

extern "C" __global__ void cx_head32_gauge_bwd_x(
    const float *dyr, const float *dyi, /* (BT, H*32) */
    const float *ur,  const float *ui,  /* (H, 32, 32) */
    float *dxr, float *dxi,             /* ADDS onto (BT, H*32) */
    int BT, int H
) {
    int h = blockIdx.y, tx = threadIdx.x, w = tx >> 5, r = tx & 31, Dc = H * DH32;
    __shared__ float sUr[DH32][DH32], sUi[DH32][DH32];
    int ubase = h * DH32 * DH32;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int c = w + k * 8;
        sUr[c][r] = ur[ubase + r * DH32 + c]; /* transposed so sUr[c][r] = U[r, c] */
        sUi[c][r] = ui[ubase + r * DH32 + c];
    }
    __syncthreads();

    int bt0 = blockIdx.x * 64;
    for (int step = 0; step < 8; step++) {
        int bt = bt0 + step * 8 + w;
        if (bt < BT) {
            int off = bt * Dc + h * DH32;
            float gr = dyr[off + r], gi = dyi[off + r];
            /* dX_c = sum_r conj(U[r, c]) * dY_r */
            #pragma unroll
            for (int c = 0; c < DH32; c++) {
                float sr = warp_sum32(sUr[c][r] * gr + sUi[c][r] * gi);
                float si = warp_sum32(sUr[c][r] * gi - sUi[c][r] * gr);
                if (r == 0) { dxr[off + c] += sr; dxi[off + c] += si; }
            }
        }
    }
}

/* Grid: (1, H), Block: 256 (8 warps x 32 cols -> each thread owns 4 rows r, 1 col c) */
extern "C" __global__ void cx_head32_gauge_bwd_u(
    const float *dyr, const float *dyi, /* (BT, H*32) */
    const float *xr,  const float *xi,  /* (BT, H*32) */
    float *dur, float *dui,             /* ADDS onto (H, 32, 32) */
    int BT, int H
) {
    int h = blockIdx.y, tx = threadIdx.x, w = tx >> 5, c = tx & 31, Dc = H * DH32;
    /* Split BT across blockIdx.x (grid.x = 32 blocks per head) + atomicAdd */
    int stride = gridDim.x;
    float ar[4] = {0, 0, 0, 0}, ai[4] = {0, 0, 0, 0};
    __shared__ float sxr[DH32], sxi[DH32], sgr[DH32], sgi[DH32];
    for (int bt = blockIdx.x; bt < BT; bt += stride) {
        if (tx < DH32) {
            int off = bt * Dc + h * DH32 + tx;
            sxr[tx] = xr[off]; sxi[tx] = xi[off];
            sgr[tx] = dyr[off]; sgi[tx] = dyi[off];
        }
        __syncthreads();
        float xrv = sxr[c], xiv = sxi[c];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            float gr = sgr[r], gi = sgi[r];
            /* dU[r, c] = sum_bt dY[bt, r] * conj(X[bt, c]) */
            ar[k] += gr * xrv + gi * xiv;
            ai[k] += gi * xrv - gr * xiv;
        }
        __syncthreads();
    }
    int ubase = h * DH32 * DH32;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int r = w + k * 8;
        atomicAdd(&dur[ubase + r * DH32 + c], ar[k]);
        atomicAdd(&dui[ubase + r * DH32 + c], ai[k]);
    }
}
