/* =========================================================================
   Exact O(1) Streaming Spinor Field Kernels (T >= 1 chunk prefill & T = 1 decode)
   Supports Tier-A persistent binary state snapshots (`M_repo, K_repo, ema, ring`)
   and bit-exact match (< 1e-4) with batch training `kernels.cu`.
   ========================================================================= */

#define EPS 1e-6f
#define DH32 32
#define EMA_M 8
#define BESSEL_ETA_DYN 0.08f
#define LOC_W 256

__device__ __forceinline__ float sigmoidf_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float softplusf(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}
__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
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

/* 1. Streaming 8-tap causal complex wave dispersion (`B = 1`, `T >= 1`).
   Grid: (Dc + 255) / 256, Block: 256. Updates circular `ring_r/i[8 * Dc]` in place. */
extern "C" __global__ void cx_conv8_stream(
    const float *xr, const float *xi,   /* (T, Dc) */
    const float *wr, const float *wi,   /* (Dc, 8) */
    float *ring_r, float *ring_i,       /* (8, Dc) persistent state */
    float *yr, float *yi,               /* (T, Dc) */
    int T, int Dc, int pos0
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= Dc) return;
    float w_r[8], w_i[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        w_r[k] = wr[d * 8 + k];
        w_i[k] = wi[d * 8 + k];
    }
    float rr[8], ri[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        rr[k] = ring_r[k * Dc + d];
        ri[k] = ring_i[k * Dc + d];
    }
    for (int t = 0; t < T; t++) {
        int gpos = pos0 + t;
        int slot = gpos & 7;
        rr[slot] = xr[t * Dc + d];
        ri[slot] = xi[t * Dc + d];
        float ar = 0.0f, ai = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            if (gpos >= k) {
                int sl = (gpos - k) & 7;
                ar += w_r[k] * rr[sl] - w_i[k] * ri[sl];
                ai += w_r[k] * ri[sl] + w_i[k] * rr[sl];
            }
        }
        yr[t * Dc + d] = ar;
        yi[t * Dc + d] = ai;
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        ring_r[k * Dc + d] = rr[k];
        ring_i[k * Dc + d] = ri[k];
    }
}

/* 2. Streaming Compartment 1: Rank-32 Eq. 2 Two-Sided Orthogonal Overwrite (`B = 1`, `T >= 1`).
   Grid: (1, H), Block: 256 (8 warps x 32 lanes). Loads & updates persistent `M_r, M_i` `(H, 32, 32)`. */
extern "C" __global__ void loxo_ortho_r32_stream(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *Rr, const float *Ri,
    const float *s_raw,               /* (T, H) */
    float *state_mr, float *state_mi, /* (H, 32, 32) persistent state */
    float *yr, float *yi,             /* (T, H*32) overwrites */
    int T, int H, int use_rotor
) {
    int h = blockIdx.y;
    int tx = threadIdx.x;
    int w = tx >> 5, c = tx & 31;
    int p = c >> 1, par = c & 1;
    int hp = h * (DH32 / 2) + p;
    int has_rot = (use_rotor == 1) || (use_rotor == 2 && h >= (H / 2));

    float r0r = (par == 0) ? 1.0f : 0.0f, r0i = 0.0f;
    float r1r = (par == 1) ? 1.0f : 0.0f, r1i = 0.0f;
    if (has_rot && Rr && Ri) {
        r0r = Rr[hp * 4 + par];     r0i = Ri[hp * 4 + par];
        r1r = Rr[hp * 4 + 2 + par]; r1i = Ri[hp * 4 + 2 + par];
    }

    __shared__ float sqr[DH32], sqi[DH32], skr[DH32], ski[DH32], svr[DH32], svi[DH32];
    __shared__ float scr[DH32], sci[DH32], srr[DH32], sri[DH32];
    __shared__ float red_r[8][DH32], red_i[8][DH32];

    int mbase = h * (DH32 * DH32);
    float mr[4], mi[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int r = w + k * 8;
        mr[k] = state_mr[mbase + r * DH32 + c];
        mi[k] = state_mi[mbase + r * DH32 + c];
    }

    int Dc = H * DH32;
    for (int t = 0; t < T; t++) {
        if (tx < DH32) {
            int off = t * Dc + h * DH32 + tx;
            sqr[tx] = qr[off]; sqi[tx] = qi[off];
            skr[tx] = kr[off]; ski[tx] = ki[off];
            svr[tx] = vr[off]; svi[tx] = vi[off];
        }
        float sv = sigmoidf_dev(s_raw[t * H + h]);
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
            } else {
                ar[k] = mr[k]; ai[k] = mi[k];
            }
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
            mr[k] = ar[k] + sv * (t1r - t2r - t3r);
            mi[k] = ai[k] + sv * (t1i - t2i - t3i);
            float sum_r = warp_sum32(mr[k] * sqr[c] - mi[k] * sqi[c]);
            float sum_i = warp_sum32(mr[k] * sqi[c] + mi[k] * sqr[c]);
            if (c == 0) {
                int yoff = t * Dc + h * DH32 + r;
                yr[yoff] = sum_r; yi[yoff] = sum_i;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int r = w + k * 8;
        state_mr[mbase + r * DH32 + c] = mr[k];
        state_mi[mbase + r * DH32 + c] = mi[k];
    }
}

/* 3. Streaming Compartment 3: Boltzmann EMA-32 (`B = 1`, `T >= 1`).
   Grid: (1, H), Block: 256 (8 warps x 32 dims). Loads & updates `ema_r, ema_i` `(H, 8, 32)`. */
extern "C" __global__ void cx_boltz_ema32_stream(
    const float *qr, const float *qi,
    const float *vr, const float *vi,
    const float *zr, const float *zi,
    const float *raw_alpha, const float *raw_beta, const float *gain,
    float *state_rr, float *state_ri, /* (H, 8, 32) persistent state */
    float *yr, float *yi,             /* ADDS onto yr, yi */
    int T, int H
) {
    int h = blockIdx.y;
    int tx = threadIdx.x;
    int a = tx >> 5, c = tx & 31;
    int Dc = H * DH32;

    int zoff = (h * EMA_M + a) * DH32 + c;
    float zr_v = zr[zoff], zi_v = zi[zoff];
    float invz = rsqrtf(warp_sum32(zr_v * zr_v + zi_v * zi_v) + EPS);
    float zhr = zr_v * invz, zhi = zi_v * invz;

    float alpha = sigmoidf_dev(raw_alpha[h * EMA_M + a]);
    float beta = softplusf(raw_beta[h]);
    float gn = gain[h];

    __shared__ float sqr[DH32], sqi[DH32], svr[DH32], svi[DH32];
    __shared__ float s_sc[EMA_M], s_w[EMA_M];
    __shared__ float s_rr[EMA_M][DH32], s_ri[EMA_M][DH32];

    float rr = state_rr[zoff];
    float ri = state_ri[zoff];
    for (int t = 0; t < T; t++) {
        if (tx < DH32) {
            int off = t * Dc + h * DH32 + tx;
            sqr[tx] = qr[off]; sqi[tx] = qi[off];
            svr[tx] = vr[off]; svi[tx] = vi[off];
        }
        __syncthreads();

        rr = (1.0f - alpha) * rr + alpha * svr[c];
        ri = (1.0f - alpha) * ri + alpha * svi[c];
        s_rr[a][c] = rr; s_ri[a][c] = ri;

        float dr = warp_sum32(zhr * sqr[c] + zhi * sqi[c]);
        float di = warp_sum32(zhr * sqi[c] - zhi * sqr[c]);
        if (c == 0) s_sc[a] = beta * (dr * dr + di * di);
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

        if (a == 0) {
            float yr_v = 0.0f, yi_v = 0.0f;
            #pragma unroll
            for (int k = 0; k < EMA_M; k++) {
                yr_v += s_w[k] * s_rr[k][c];
                yi_v += s_w[k] * s_ri[k][c];
            }
            int yoff = t * Dc + h * DH32 + c;
            yr[yoff] += gn * yr_v;
            yi[yoff] += gn * yi_v;
        }
        __syncthreads();
    }
    state_rr[zoff] = rr;
    state_ri[zoff] = ri;
}

/* 4. Streaming Compartment 2: 64D Cayley SO(64) Holonomy + Online Eq. 3 Bessel ODE (`B = 1`, `T >= 1`).
   Grid: (1, H), Block: 32. Loads & updates persistent `holo_state` `(H, 128) = [mr(32), mi(32), K(64)]`. */
extern "C" __global__ void holo_cayley_dyn64_stream(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *zr, const float *zi,
    const float *K_init,
    const float *raw_c, const float *raw_r, const float *c_gain,
    const float *s_pole, const float *holo_gain,
    float *holo_state,                /* (H, 128) persistent state */
    float *yr, float *yi,             /* ADDS onto yr, yi */
    int T, int H, int is_init
) {
    int h = blockIdx.y;
    int d = threadIdx.x;
    int Dc = H * DH32;

    float zhr[EMA_M], zhi[EMA_M];
    #pragma unroll
    for (int a = 0; a < EMA_M; a++) {
        int zoff = (h * EMA_M + a) * DH32 + d;
        float r0 = zr[zoff], i0 = zi[zoff];
        float invz = rsqrtf(dot64(r0, i0, r0, i0) + EPS);
        zhr[a] = r0 * invz; zhi[a] = i0 * invz;
    }

    int h64 = h * 64;
    float rc0 = raw_c[h64 + d], rc1 = raw_c[h64 + d + 32];
    float rv0 = 4.0f * softplusf(raw_r[h64 + d]) + 0.6f;
    float rv1 = 4.0f * softplusf(raw_r[h64 + d + 32]) + 0.6f;
    float kg = c_gain[h];
    int a0 = d >> 3, b0 = d & 7;
    int a1 = (d + 32) >> 3, b1 = (d + 32) & 7;

    __shared__ float sK[64], s_zk[EMA_M], s_zv[EMA_M];

    float spr = s_pole[h64 + d], spi = s_pole[h64 + 32 + d];
    float invs = rsqrtf(dot64(spr, spi, spr, spi) + EPS);
    float shr = spr * invs, shi = spi * invs;
    float gn = holo_gain[h];

    int sbase = h * 128;
    float mr, mi, k0, k1;
    if (is_init) {
        mr = shr; mi = shi;
        k0 = K_init[h64 + d]; k1 = K_init[h64 + d + 32];
    } else {
        mr = holo_state[sbase + d];
        mi = holo_state[sbase + 32 + d];
        k0 = holo_state[sbase + 64 + d];
        k1 = holo_state[sbase + 96 + d];
    }

    for (int t = 0; t < T; t++) {
        int off = t * Dc + h * DH32 + d;
        float q_r = qr[off], q_i = qi[off];
        float k_r = kr[off], k_i = ki[off];
        float v_r = vr[off], v_i = vi[off];

        float zk[EMA_M], zv[EMA_M];
        #pragma unroll
        for (int a = 0; a < EMA_M; a++) {
            zk[a] = dot64(zhr[a], zhi[a], k_r, k_i);
            zv[a] = dot64(zhr[a], zhi[a], v_r, v_i);
        }
        if (d < EMA_M) { s_zk[d] = zk[d]; s_zv[d] = zv[d]; }
        __syncwarp();

        float ct0 = sigmoidf_dev(rc0 + kg * s_zk[a0] * s_zv[b0]);
        float ct1 = sigmoidf_dev(rc1 + kg * s_zk[a1] * s_zv[b1]);
        float rg0, rg1;
        bessel_RG_eval(k0, &rg0);
        bessel_RG_eval(k1, &rg1);
        k0 = k0 + BESSEL_ETA_DYN * (ct0 * rg0 - 2.0f * k0 / rv0);
        k1 = k1 + BESSEL_ETA_DYN * (ct1 * rg1 - 2.0f * k1 / rv1);
        sK[d] = k0; sK[d + 32] = k1;
        __syncwarp();

        float Hrr = 0.0f, Hri = 0.0f;
        #pragma unroll
        for (int bb = 0; bb < EMA_M; bb++) {
            float cb = 0.0f;
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zk[a];
            Hrr += cb * zhr[bb]; Hri += cb * zhi[bb];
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
        mr = nmr; mi = nmi;

        float zq[EMA_M];
        #pragma unroll
        for (int a = 0; a < EMA_M; a++) zq[a] = dot64(zhr[a], zhi[a], q_r, q_i);
        float Frr = 0.0f, Fri = 0.0f;
        #pragma unroll
        for (int bb = 0; bb < EMA_M; bb++) {
            float cb = 0.0f;
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zq[a];
            Frr += cb * zhr[bb]; Fri += cb * zhi[bb];
        }
        float Fqr, Fqi, dispr, dispi, yhr, yhi;
        proj64(q_r, q_i, Frr, Fri, &Fqr, &Fqi);
        float Fn = sqrtf(dot64(Fqr, Fqi, Fqr, Fqi) + 1e-7f);
        float Fhr = Fqr / Fn, Fhi = Fqi / Fn;
        proj64(q_r, q_i, mr - shr, mi - shi, &dispr, &dispi);
        cayley64_fwd(Fhr, Fhi, dispr, dispi, 1.0f, Fqr, Fqi, &yhr, &yhi);

        yr[off] += gn * yhr;
        yi[off] += gn * yhi;
    }

    holo_state[sbase + d]      = mr;
    holo_state[sbase + 32 + d] = mi;
    holo_state[sbase + 64 + d] = k0;
    holo_state[sbase + 96 + d] = k1;
}

/* 5. Streaming Compartment 4: Local W=256 Loxo-Rel Complex Boltzmann Spinor Field (`B = 1`, `T >= 1`).
   Grid: (1, H), Block: 32. Rotates Q/K by exp(-i*omega*gpos), pushes (K_rot, V) into circular
   ring `(H, LOC_W, 32)`, attends over causal `min(gpos+1, LOC_W)` window, adds `gn * out` to `yr, yi`. */
extern "C" __global__ void cx_loc_boltz32_stream(
    const float *qr, const float *qi,   /* (T, H*32) unrotated unit Q */
    const float *kr, const float *ki,   /* (T, H*32) unrotated unit K */
    const float *vr, const float *vi,   /* (T, H*32) unit V */
    const float *omega,                 /* (H, 32) */
    const float *raw_beta, const float *raw_gamma, const float *gain,
    float *ring_kr, float *ring_ki,     /* (H, LOC_W, 32) persistent ring */
    float *ring_vr, float *ring_vi,     /* (H, LOC_W, 32) persistent ring */
    float *yr, float *yi,               /* ADDS onto yr, yi */
    int T, int H, int pos0
) {
    int h = blockIdx.y;
    int d = threadIdx.x;
    int Dc = H * DH32;

    float om = omega[h * DH32 + d];
    float beta = softplusf(raw_beta[h]);
    float gamma = 0.05f * softplusf(raw_gamma[h]);
    float gn = gain[h];
    int hbase = h * LOC_W * DH32;

    for (int t = 0; t < T; t++) {
        int gpos = pos0 + t;
        int off = t * Dc + h * DH32 + d;
        float th = om * (float)gpos;
        float cs = cosf(th), sn = sinf(th);
        float q0r = qr[off], q0i = qi[off];
        float k0r = kr[off], k0i = ki[off];
        float qrr = cs * q0r + sn * q0i;
        float qri = cs * q0i - sn * q0r;
        float krr = cs * k0r + sn * k0i;
        float kri = cs * k0i - sn * k0r;
        float v_r = vr[off], v_i = vi[off];

        int slot = gpos & (LOC_W - 1);
        int soff = hbase + slot * DH32 + d;
        ring_kr[soff] = krr; ring_ki[soff] = kri;
        ring_vr[soff] = v_r; ring_vi[soff] = v_i;

        int lookback = (gpos + 1 < LOC_W) ? (gpos + 1) : LOC_W;
        float m_val = -1e30f;
        float l_val = 0.0f;
        float acc_r = 0.0f, acc_i = 0.0f;

        for (int age = 0; age < lookback; age++) {
            int jslot = (gpos - age) & (LOC_W - 1);
            int joff = hbase + jslot * DH32 + d;
            float dot = warp_sum32(qrr * ring_kr[joff] + qri * ring_ki[joff]);
            float sc = beta * dot - gamma * (float)age;
            float m_new = fmaxf(m_val, sc);
            float e_old = __expf(m_val - m_new);
            float e_cur = __expf(sc - m_new);
            l_val = l_val * e_old + e_cur;
            acc_r = fmaf(e_cur, ring_vr[joff], acc_r * e_old);
            acc_i = fmaf(e_cur, ring_vi[joff], acc_i * e_old);
            m_val = m_new;
        }

        float inv_l = 1.0f / l_val;
        yr[off] += gn * acc_r * inv_l;
        yi[off] += gn * acc_i * inv_l;
    }
}
