/* =========================================================================
 * spinor_block_kernels.cu: Parallel Spinor Base Kernels (No-Holo 3-Comp)
 *
 * Armed with the empirical arch_audit finding that Comp 2 (Holo) is dead
 * weight on M3 10M (-0.00022 BPB when removed!), ALL THREE remaining
 * compartments are 100% parallelizable across time T:
 *
 *   1. ortho_block16_chunk : Exact GPU Triangular Block Algebra (BLOCK_MATH.md)
 *      for Comp 0 (Ortho) in tiles of <= 16 (28 KB static smem, 0 local spills).
 *      - During speculative verify (update_state=0): reads M_{-1} ONCE,
 *        computes all y_0..y_{T-1} in parallel, NEVER mutates M!
 *      - During prefill/commit (update_state=1): forms exact M_{T-1} in parallel
 *        across all 32 basis columns e_0..e_{31}!
 *   2. ema_scan_chunk : O(log T) Hillis-Steele warp-shuffle parallel prefix
 *      scan for Comp 1 (EMA) (T <= 32 per tile, 5 shuffles for 32 steps!).
 *   3. recur_2comp_t1 : Lean No-Holo T=1 recurrence (<=48 regs, 16 blocks <= 20 SMs!)
 *   4. sum3_hn_f16    : 3-compartment sum + head32_rmsnorm -> FP16 Tensor-Core input.
 * ========================================================================= */
#define DH32  32
#define EMA_M 8
#define EPS   1e-5f
#define BMAX  16

__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

/* Complex inner product <a, b> = sum_c conj(a_c) * b_c across 32 lanes */
__device__ __forceinline__ void cx_inner32(
    float ar, float ai, float br, float bi, float *or_, float *oi_
) {
    *or_ = warp_sum32(ar * br + ai * bi);
    *oi_ = warp_sum32(ar * bi - ai * br);
}

/* Complex unconjugated dot sum_c a_c * b_c across 32 lanes */
__device__ __forceinline__ void cx_mul32(
    float ar, float ai, float br, float bi, float *or_, float *oi_
) {
    *or_ = warp_sum32(ar * br - ai * bi);
    *oi_ = warp_sum32(ar * bi + ai * br);
}

/* Apply left-acting 2x2 block-diagonal rotor R to vector x in lane c:
   y[2p]   = R00*x[2p] + R01*x[2p+1]
   y[2p+1] = R10*x[2p] + R11*x[2p+1] */
__device__ __forceinline__ void apply_rotor_vec(
    float *xr, float *xi,
    float r0r, float r0i, float r1r, float r1i, int par
) {
    float oxr = __shfl_xor_sync(0xffffffff, *xr, 1);
    float oxi = __shfl_xor_sync(0xffffffff, *xi, 1);
    float x0r = (par == 0) ? *xr : oxr, x0i = (par == 0) ? *xi : oxi;
    float x1r = (par == 0) ? oxr : *xr, x1i = (par == 0) ? oxi : *xi;
    *xr = (r0r * x0r - r0i * x0i) + (r1r * x1r - r1i * x1i);
    *xi = (r0r * x0i + r0i * x0r) + (r1r * x1i + r1i * x1r);
}

/* =========================================================================
   1. Exact GPU Triangular Block Algebra for Comp 0 (Ortho), tile length <= 16
   Handles arbitrary T by looping in tiles of 16 (for T=16 -> 1 single tile!).
   Grid: (H), Block: 256 (8 warps x 32 lanes). Static smem: ~32 KB.
   ========================================================================= */
extern "C" __global__ void ortho_block16_chunk(
    const float *psir, const float *psii,
    const float *knr,  const float *kni,
    const float *vnr,  const float *vni,
    const float *ctrl_sig,
    const float *Rr, const float *Ri, int use_rotor,
    float *ortho_mr, float *ortho_mi,
    float *yc0_r, float *yc0_i,
    int T, int H, int write_out, int update_state
) {
    int h = blockIdx.x;
    int tx = threadIdx.x, w = tx >> 5, c = tx & 31;
    int D = H * DH32;
    int p = c >> 1, par = c & 1, hp = h * (DH32 / 2) + p;
    int has_rot = (use_rotor == 1) || (use_rotor == 2 && h >= (H / 2));

    /* Row `par` of 2x2 rotor block p: [R_{par,0}, R_{par,1}] */
    float r0r = (par == 0) ? 1.0f : 0.0f, r0i = 0.0f;
    float r1r = (par == 1) ? 1.0f : 0.0f, r1i = 0.0f;
    if (has_rot) {
        r0r = Rr[hp * 4 + par * 2 + 0]; r0i = Ri[hp * 4 + par * 2 + 0];
        r1r = Rr[hp * 4 + par * 2 + 1]; r1i = Ri[hp * 4 + par * 2 + 1];
    }

    __shared__ float sk_r[BMAX][DH32], sk_i[BMAX][DH32];
    __shared__ float sv_r[BMAX][DH32], sv_i[BMAX][DH32];
    __shared__ float bra_r[BMAX][DH32], bra_i[BMAX][DH32];
    __shared__ float sw_r[BMAX][DH32], sw_i[BMAX][DH32];
    __shared__ float su_r[BMAX][DH32], su_i[BMAX][DH32];
    __shared__ float gL_r[BMAX][BMAX], gL_i[BMAX][BMAX];
    __shared__ float gR_r[BMAX][BMAX], gR_i[BMAX][BMAX];
    __shared__ float hL_r[BMAX][BMAX], hL_i[BMAX][BMAX];
    __shared__ float hR_r[BMAX][BMAX], hR_i[BMAX][BMAX];
    __shared__ float sF_r[BMAX][BMAX], sF_i[BMAX][BMAX];
    __shared__ float sg[BMAX], cr[BMAX], ci[BMAX];
    __shared__ float red_r[8][BMAX], red_i[8][BMAX];
    __shared__ float s_hr[8][BMAX], s_hi[8][BMAX];
    __shared__ float sy0_r[BMAX][DH32], sy0_i[BMAX][DH32];

    /* Load M_{-1} ONCE into registers (each warp owns 4 rows r = w + k*8)! */
    int mbase = h * (DH32 * DH32);
    float mr[4], mi[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int r = w + k * 8;
        mr[k] = ortho_mr[mbase + r * DH32 + c];
        mi[k] = ortho_mi[mbase + r * DH32 + c];
    }

    for (int t0 = 0; t0 < T; t0 += BMAX) {
        int N = (T - t0 < BMAX) ? (T - t0) : BMAX;
        int need_M_next = update_state || (t0 + N < T);

        /* Step 0: Load k, v, q, g for this tile into shared memory */
        for (int t = w; t < N; t += 8) {
            int off = (t0 + t) * D + h * DH32 + c;
            sk_r[t][c] = knr[off]; sk_i[t][c] = kni[off];
            float vr = vnr[off], vi = vni[off];
            sv_r[t][c] = vr;  sv_i[t][c] = vi;
            bra_r[t][c] = vr; bra_i[t][c] = -vi; /* bra_t = conj(v_t) */
            if (write_out) { su_r[t][c] = psir[off]; su_i[t][c] = psii[off]; }
            if (c == 0) sg[t] = ctrl_sig[(t0 + t) * H + h];
        }
        __syncthreads();

        /* Step 1: Build strictly lower Gram matrices gL, gR, F and rotated w, u in parallel! */
        for (int t = w; t < N; t += 8) {
            float wr = sk_r[t][c], wi = sk_i[t][c];
            float ur = write_out ? su_r[t][c] : 0.0f;
            float ui = write_out ? su_i[t][c] : 0.0f;
            float vr = sv_r[t][c], vi = sv_i[t][c];
            if (write_out) {
                float ftr, fti;
                cx_inner32(wr, wi, ur, ui, &ftr, &fti);
                if (c == 0) { sF_r[t][t] = ftr; sF_i[t][t] = fti; }
            }
            for (int j = t - 1; j >= -1; j--) {
                if (has_rot) {
                    apply_rotor_vec(&wr, &wi, r0r, r0i, r1r, r1i, par);
                    if (write_out) apply_rotor_vec(&ur, &ui, r0r, r0i, r1r, r1i, par);
                }
                if (j < 0) break;
                float glr, gli, grr, gri, fr, fi;
                cx_inner32(vr, vi, sv_r[j][c], sv_i[j][c], &glr, &gli);
                cx_inner32(sk_r[j][c], sk_i[j][c], wr, wi, &grr, &gri);
                if (write_out) cx_inner32(sk_r[j][c], sk_i[j][c], ur, ui, &fr, &fi);
                if (c == 0) {
                    gL_r[t][j] = glr; gL_i[t][j] = gli;
                    gR_r[t][j] = grr; gR_i[t][j] = gri;
                    if (write_out) { sF_r[t][j] = fr; sF_i[t][j] = fi; }
                }
            }
            sw_r[t][c] = wr; sw_i[t][c] = wi;
            if (write_out) { su_r[t][c] = ur; su_i[t][c] = ui; }
        }
        __syncthreads();

        /* Step 2: Concurrent WY solves across warps 0, 1, 2!
           - Warp 0: lanes 0..15 solve columns j of hL; lanes 16..31 solve columns j of hR
           - Warp 1: lanes 0..31 solve coordinate c of bra[0..N-1]
           - Warp 2: lanes 0..31 solve coordinate c of sw[0..N-1] */
        if (w == 0) {
            int is_R = (c >= 16);
            int j = c & 15;
            if (j < N) {
                for (int t = j + 1; t < N; t++) {
                    if (!is_R) {
                        float lr = gL_r[t][j], li = gL_i[t][j];
                        for (int s = j + 1; s < t; s++) {
                            float gs = sg[s];
                            float ar = gL_r[t][s] * gs, ai = gL_i[t][s] * gs;
                            float br = hL_r[s][j],      bi = hL_i[s][j];
                            lr -= ar * br - ai * bi;
                            li -= ar * bi + ai * br;
                        }
                        hL_r[t][j] = lr; hL_i[t][j] = li;
                    } else {
                        float rr = gR_r[t][j], ri = gR_i[t][j];
                        for (int s = j + 1; s < t; s++) {
                            float gs = sg[s];
                            float ar = gR_r[t][s] * gs, ai = gR_i[t][s] * gs;
                            float br = hR_r[s][j],      bi = hR_i[s][j];
                            rr -= ar * br - ai * bi;
                            ri -= ar * bi + ai * br;
                        }
                        hR_r[t][j] = rr; hR_i[t][j] = ri;
                    }
                }
            }
        } else if (w == 1) {
            for (int t = 1; t < N; t++) {
                float br = bra_r[t][c], bi = bra_i[t][c];
                for (int j = 0; j < t; j++) {
                    float gj = sg[j];
                    float ar = gL_r[t][j] * gj, ai = gL_i[t][j] * gj;
                    float xr = bra_r[j][c],     xi = bra_i[j][c];
                    br -= ar * xr - ai * xi;
                    bi -= ar * xi + ai * xr;
                }
                bra_r[t][c] = br; bra_i[t][c] = bi;
            }
        } else if (w == 2) {
            for (int t = 1; t < N; t++) {
                float wr = sw_r[t][c], wi = sw_i[t][c];
                for (int j = 0; j < t; j++) {
                    float gj = sg[j];
                    float ar = gR_r[t][j] * gj, ai = gR_i[t][j] * gj;
                    float xr = sw_r[j][c],      xi = sw_i[j][c];
                    wr -= ar * xr - ai * xi;
                    wi -= ar * xi + ai * xr;
                }
                sw_r[t][c] = wr; sw_i[t][c] = wi;
            }
        }
        __syncthreads();

        /* Step 3: Project out keys from u_t in parallel across 8 warps, AND compute
           M_{-1} w_t -> a0[t] = bra_t * (M_{-1} w_t) and y0[t] = M_{-1} u_t using mr/mi! */
        if (write_out) {
            for (int t = w; t < N; t += 8) {
                float ur = su_r[t][c], ui = su_i[t][c];
                for (int j = 0; j <= t; j++) {
                    float gj = sg[j];
                    float ar = sF_r[t][j] * gj, ai = sF_i[t][j] * gj;
                    float xr = sw_r[j][c],      xi = sw_i[j][c];
                    ur -= ar * xr - ai * xi;
                    ui -= ar * xi + ai * xr;
                }
                su_r[t][c] = ur; su_i[t][c] = ui;
            }
            __syncthreads();
        }

        for (int t = 0; t < N; t++) {
            float wt_r = sw_r[t][c], wt_i = sw_i[t][c];
            float acc_r = 0.0f, acc_i = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                float zr, zi;
                cx_mul32(mr[k], mi[k], wt_r, wt_i, &zr, &zi);
                if (c == 0) {
                    float br = bra_r[t][r], bi = bra_i[t][r];
                    acc_r += br * zr - bi * zi;
                    acc_i += br * zi + bi * zr;
                }
            }
            if (c == 0) { red_r[w][t] = acc_r; red_i[w][t] = acc_i; }
            if (write_out) {
                float ut_r = su_r[t][c], ut_i = su_i[t][c];
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    int r = w + k * 8;
                    float yr, yi;
                    cx_mul32(mr[k], mi[k], ut_r, ut_i, &yr, &yi);
                    if (c == 0) { sy0_r[t][r] = yr; sy0_i[t][r] = yi; }
                }
            }
        }
        __syncthreads();

        /* Step 4: Solve scalar coupling coefficients c_0..c_{N-1} in thread 0 (<0.3 us) */
        if (tx == 0) {
            for (int t = 0; t < N; t++) {
                float ar = 0.0f, ai = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; k++) { ar += red_r[k][t]; ai += red_i[k][t]; }
                for (int j = 0; j < t; j++) {
                    float hlr = hL_r[t][j], hli = hL_i[t][j];
                    float hrr = hR_r[t][j], hri = hR_i[t][j];
                    float pr = hlr * hrr - hli * hri;
                    float pi = hlr * hri + hli * hrr;
                    float cjr = cr[j], cji = ci[j];
                    ar += pr * cjr - pi * cji;
                    ai += pr * cji + pi * cjr;
                }
                float gt = sg[t], g1 = gt * (1.0f - gt);
                cr[t] = gt + g1 * ar;
                ci[t] = g1 * ai;
            }
        }
        __syncthreads();

        /* Step 5: Parallel readout y_0..y_{N-1} across all 8 warps! */
        if (write_out) {
            for (int t = w; t < N; t += 8) {
                float y0r = sy0_r[t][c], y0i = sy0_i[t][c];
                float yr = y0r, yi = y0i;
                if (c < N) {
                    int j = c;
                    if (j <= t) {
                        float rr = sF_r[t][j], ri = sF_i[t][j];
                        for (int s = j + 1; s <= t; s++) {
                            float gs = sg[s];
                            float ar = sF_r[t][s] * gs, ai = sF_i[t][s] * gs;
                            float br = hR_r[s][j],      bi = hR_i[s][j];
                            rr -= ar * br - ai * bi;
                            ri -= ar * bi + ai * br;
                        }
                        s_hr[w][j] = cr[j] * rr - ci[j] * ri;
                        s_hi[w][j] = cr[j] * ri + ci[j] * rr;
                    }
                }
                __syncwarp();
                for (int j = 0; j <= t; j++) {
                    float ar, ai;
                    cx_mul32(bra_r[j][c], bra_i[j][c], y0r, y0i, &ar, &ai);
                    for (int i = 0; i < j; i++) {
                        ar += hL_r[j][i] * s_hr[w][i] - hL_i[j][i] * s_hi[w][i];
                        ai += hL_r[j][i] * s_hi[w][i] + hL_i[j][i] * s_hr[w][i];
                    }
                    float gj = sg[j];
                    float wr_j = s_hr[w][j] - gj * ar;
                    float wi_j = s_hi[w][j] - gj * ai;
                    float vr = sv_r[j][c], vi = sv_i[j][c];
                    yr += wr_j * vr - wi_j * vi;
                    yi += wr_j * vi + wi_j * vr;
                }
                int yoff = (t0 + t) * D + h * DH32 + c;
                yc0_r[yoff] = yr; yc0_i[yoff] = yi;
            }
        }

        /* Step 6 (ONLY when committing state or advancing to next 16-token tile!):
           Form exact M_{N-1} by substituting basis vectors e_0..e_{31} at t = N-1!
           All 32 columns are independent; we do 2 batches of 16 columns in parallel! */
        if (need_M_next) {
            __syncthreads();
            /* Reuse su_r/su_i as the 16-column basis batch, sF_r/sF_i as F_col[col_idx][j],
               and sy0_r/sy0_i as M_{-1} * u_col -> write final columns directly into new_M! */
            float nmr[4], nmi[4];
            /* For each column batch cb = 0 (cols 0..15) and cb = 1 (cols 16..31): */
            for (int cb = 0; cb < 2; cb++) {
                /* 1. Compute rotated basis vectors e_col and F_col[b][j] = <k_j, R^{N-1-j} e_col> */
                for (int b = w; b < 16; b += 8) {
                    int col = cb * 16 + b;
                    float ur = (c == col) ? 1.0f : 0.0f;
                    float ui = 0.0f;
                    float fr, fi;
                    cx_inner32(sk_r[N - 1][c], sk_i[N - 1][c], ur, ui, &fr, &fi);
                    if (c == 0) { sF_r[b][N - 1] = fr; sF_i[b][N - 1] = fi; }
                    for (int j = N - 2; j >= -1; j--) {
                        if (has_rot) apply_rotor_vec(&ur, &ui, r0r, r0i, r1r, r1i, par);
                        if (j < 0) break;
                        cx_inner32(sk_r[j][c], sk_i[j][c], ur, ui, &fr, &fi);
                        if (c == 0) { sF_r[b][j] = fr; sF_i[b][j] = fi; }
                    }
                    /* Project out keys from u_col */
                    for (int j = 0; j < N; j++) {
                        float gj = sg[j];
                        float ar = sF_r[b][j] * gj, ai = sF_i[b][j] * gj;
                        float xr = sw_r[j][c],      xi = sw_i[j][c];
                        ur -= ar * xr - ai * xi;
                        ui -= ar * xi + ai * xr;
                    }
                    su_r[b][c] = ur; su_i[b][c] = ui;
                }
                __syncthreads();

                /* 2. Multiply M_{-1} * u_col for all 16 cols in batch */
                for (int b = 0; b < 16; b++) {
                    float ur = su_r[b][c], ui = su_i[b][c];
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        int r = w + k * 8;
                        float yr, yi;
                        cx_mul32(mr[k], mi[k], ur, ui, &yr, &yi);
                        if (c == 0) { sy0_r[b][r] = yr; sy0_i[b][r] = yi; }
                    }
                }
                __syncthreads();

                /* 3. Apply L_{N-1, j} to form all 16 finished columns in sy0_r/sy0_i */
                for (int b = w; b < 16; b += 8) {
                    float y0r = sy0_r[b][c], y0i = sy0_i[b][c];
                    float yr = y0r, yi = y0i;
                    if (c < N) {
                        int j = c;
                        float rr = sF_r[b][j], ri = sF_i[b][j];
                        for (int s = j + 1; s < N; s++) {
                            float gs = sg[s];
                            float ar = sF_r[b][s] * gs, ai = sF_i[b][s] * gs;
                            float br = hR_r[s][j],      bi = hR_i[s][j];
                            rr -= ar * br - ai * bi;
                            ri -= ar * bi + ai * br;
                        }
                        s_hr[w][j] = cr[j] * rr - ci[j] * ri;
                        s_hi[w][j] = cr[j] * ri + ci[j] * rr;
                    }
                    __syncwarp();
                    for (int j = 0; j < N; j++) {
                        float ar, ai;
                        cx_mul32(bra_r[j][c], bra_i[j][c], y0r, y0i, &ar, &ai);
                        for (int i = 0; i < j; i++) {
                            ar += hL_r[j][i] * s_hr[w][i] - hL_i[j][i] * s_hi[w][i];
                            ai += hL_r[j][i] * s_hi[w][i] + hL_i[j][i] * s_hr[w][i];
                        }
                        float gj = sg[j];
                        float wr_j = s_hr[w][j] - gj * ar;
                        float wi_j = s_hi[w][j] - gj * ai;
                        float vr = sv_r[j][c], vi = sv_i[j][c];
                        yr += wr_j * vr - wi_j * vi;
                        yi += wr_j * vi + wi_j * vr;
                    }
                    sy0_r[b][c] = yr; sy0_i[b][c] = yi;
                }
                __syncthreads();

                /* 4. Transpose out of sy0[b][r] into register rows nmr[4]/nmi[4] for cols c in [cb*16..cb*16+15]! */
                if ((c >> 4) == cb) {
                    int b = c & 15;
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        int r = w + k * 8;
                        nmr[k] = sy0_r[b][r];
                        nmi[k] = sy0_i[b][r];
                    }
                }
                __syncthreads();
            }
            #pragma unroll
            for (int k = 0; k < 4; k++) { mr[k] = nmr[k]; mi[k] = nmi[k]; }
        }
    }

    if (update_state) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            ortho_mr[mbase + r * DH32 + c] = mr[k];
            ortho_mi[mbase + r * DH32 + c] = mi[k];
        }
    }
}

/* =========================================================================
   2. O(log T) Hillis-Steele Warp-Shuffle Parallel Prefix Scan for Comp 1 (EMA)
   Grid: (H), Block: 256 (8 warps x 32 lanes). Handles arbitrary T in tiles of 32!
   ========================================================================= */
extern "C" __global__ void ema_scan_chunk(
    const float *qnr, const float *qni,
    const float *vnr, const float *vni,
    const float *zhr, const float *zhi,
    const float *ema_alpha, const float *ema_beta, const float *ema_gain,
    float *ema_rr, float *ema_ri,
    float *yc1_r, float *yc1_i,
    int T, int H, int write_out, int update_state
) {
    int h = blockIdx.x;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31;
    int D = H * DH32;
    float gn = ema_gain[h], beta = ema_beta[h];

    __shared__ float s_w[32][EMA_M]; /* Softmax weights for up to 32 timesteps */
    __shared__ float s_alpha[EMA_M];
    __shared__ float s_st_r[EMA_M][DH32], s_st_i[EMA_M][DH32];
    __shared__ float s_out_r[32][DH32], s_out_i[32][DH32];

    if (tx < EMA_M) s_alpha[tx] = ema_alpha[h * EMA_M + tx];
    /* Load initial EMA state (8 modes x 32 channels) into shared memory */
    int zoff_init = (h * EMA_M + w) * DH32 + lane;
    s_st_r[w][lane] = ema_rr[zoff_init];
    s_st_i[w][lane] = ema_ri[zoff_init];
    float zh_r = zhr[zoff_init], zh_i = zhi[zoff_init];
    __syncthreads();

    for (int t0 = 0; t0 < T; t0 += 32) {
        int N = (T - t0 < 32) ? (T - t0) : 32;

        /* Step A: Compute Boltzmann softmax weights s_w[t][m] in parallel across 8 modes (w=0..7) */
        if (write_out) {
            for (int t = 0; t < N; t++) {
                int qoff = (t0 + t) * D + h * DH32 + lane;
                float qr = qnr[qoff], qi = qni[qoff];
                float dr = warp_sum32(zh_r * qr + zh_i * qi);
                float di = warp_sum32(zh_r * qi - zh_i * qr);
                if (lane == 0) s_w[t][w] = beta * (dr * dr + di * di);
            }
            __syncthreads();
            /* Normalize softmax over m=0..7 in parallel across t = tx (0..N-1)! */
            if (tx < N) {
                float mx = s_w[tx][0];
                #pragma unroll
                for (int m = 1; m < EMA_M; m++) if (s_w[tx][m] > mx) mx = s_w[tx][m];
                float sm = 0.0f;
                #pragma unroll
                for (int m = 0; m < EMA_M; m++) { float e = expf(s_w[tx][m] - mx); s_w[tx][m] = e; sm += e; }
                float inv = gn / sm;
                #pragma unroll
                for (int m = 0; m < EMA_M; m++) s_w[tx][m] *= inv;
            }
            __syncthreads();
        }

        /* Step B: O(log N) Hillis-Steele parallel prefix scan across lane = t (0..31)!
           Each warp w handles 4 channels c = w, w+8, w+16, w+24 independently! */
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int c = w + k * 8;
            float vr = (lane < N) ? vnr[(t0 + lane) * D + h * DH32 + c] : 0.0f;
            float vi = (lane < N) ? vni[(t0 + lane) * D + h * DH32 + c] : 0.0f;
            float yr = 0.0f, yi = 0.0f;
            #pragma unroll
            for (int m = 0; m < EMA_M; m++) {
                float alp = s_alpha[m];
                float a = (lane < N) ? (1.0f - alp) : 1.0f;
                float br = (lane < N) ? (alp * vr) : 0.0f;
                float bi = (lane < N) ? (alp * vi) : 0.0f;
                /* 5-step parallel Hillis-Steele inclusive affine scan! */
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    float al  = __shfl_up_sync(0xffffffff, a, off);
                    float blr = __shfl_up_sync(0xffffffff, br, off);
                    float bli = __shfl_up_sync(0xffffffff, bi, off);
                    if (lane >= off) {
                        br = a * blr + br;
                        bi = a * bli + bi;
                        a  = a * al;
                    }
                }
                float r0 = s_st_r[m][c], i0 = s_st_i[m][c];
                float rr_t = a * r0 + br;
                float ri_t = a * i0 + bi;
                if (write_out && lane < N) {
                    float wm = s_w[lane][m];
                    yr += wm * rr_t;
                    yi += wm * ri_t;
                }
                if (lane == N - 1) {
                    s_st_r[m][c] = rr_t;
                    s_st_i[m][c] = ri_t;
                }
            }
            if (write_out && lane < N) {
                s_out_r[lane][c] = yr;
                s_out_i[lane][c] = yi;
            }
        }
        __syncthreads();

        /* Coalesced write of yc1[t0..t0+N-1, h, 0..31] */
        if (write_out) {
            for (int t = w; t < N; t += 8) {
                int yoff = (t0 + t) * D + h * DH32 + lane;
                yc1_r[yoff] = s_out_r[t][lane];
                yc1_i[yoff] = s_out_i[t][lane];
            }
        }
        __syncthreads();
    }

    if (update_state) {
        ema_rr[zoff_init] = s_st_r[w][lane];
        ema_ri[zoff_init] = s_st_i[w][lane];
    }
}

/* =========================================================================
   3. Lean No-Holo T=1 Recurrence (Comp 0 Ortho + Comp 1 EMA ONLY -> <=48 regs!)
   ========================================================================= */
extern "C" __global__ void recur_2comp_t1(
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
    int H
) {
    int comp = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, c = tx & 31;
    if (comp == 0) {
        int p = c >> 1, par = c & 1, hp = h * (DH32 / 2) + p;
        int has_rot = (use_rotor == 1) || (use_rotor == 2 && h >= (H / 2));
        float r0r = (par == 0) ? 1.0f : 0.0f, r0i = 0.0f, r1r = (par == 1) ? 1.0f : 0.0f, r1i = 0.0f;
        if (has_rot) { r0r = Rr[hp*4+par]; r0i = Ri[hp*4+par]; r1r = Rr[hp*4+2+par]; r1i = Ri[hp*4+2+par]; }
        __shared__ float sqr[DH32], sqi[DH32], skr[DH32], ski[DH32], svr[DH32], svi[DH32];
        __shared__ float scr[DH32], sci[DH32], srr[DH32], sri[DH32], red_r[8][DH32], red_i[8][DH32];
        if (tx < DH32) {
            int off = h * DH32 + tx;
            sqr[tx] = psir[off]; sqi[tx] = psii[off];
            skr[tx] = knr[off];  ski[tx] = kni[off];
            svr[tx] = vnr[off];  svi[tx] = vni[off];
        }
        float sv = ctrl_sig[h];
        __syncthreads();
        int mbase = h * (DH32 * DH32);
        float ar[4], ai[4], rr_acc = 0.0f, ri_acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            float mr = ortho_mr[mbase + r * DH32 + c], mi = ortho_mi[mbase + r * DH32 + c];
            if (has_rot) {
                float omr = __shfl_xor_sync(0xffffffff, mr, 1), omi = __shfl_xor_sync(0xffffffff, mi, 1);
                float m0r = (par==0)?mr:omr, m0i = (par==0)?mi:omi;
                float m1r = (par==0)?omr:mr, m1i = (par==0)?omi:mi;
                ar[k] = (m0r*r0r-m0i*r0i)+(m1r*r1r-m1i*r1i); ai[k] = (m0r*r0i+m0i*r0r)+(m1r*r1i+m1i*r1r);
            } else { ar[k] = mr; ai[k] = mi; }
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
            float mr = ar[k] + sv*(t1r-t2r-t3r), mi = ai[k] + sv*(t1i-t2i-t3i);
            ortho_mr[mbase + r * DH32 + c] = mr; ortho_mi[mbase + r * DH32 + c] = mi;
            float sum_r = warp_sum32(mr*sqr[c]-mi*sqi[c]), sum_i = warp_sum32(mr*sqi[c]+mi*sqr[c]);
            if (c == 0) { yc0_r[h*DH32+r] = sum_r; yc0_i[h*DH32+r] = sum_i; }
        }
    } else {
        int zoff = (h * EMA_M + w) * DH32 + c;
        float zh_r = zhr[zoff], zh_i = zhi[zoff], alpha = ema_alpha[h*EMA_M+w], beta = ema_beta[h], gn = ema_gain[h];
        __shared__ float sqr[DH32], sqi[DH32], svr[DH32], svi[DH32], s_sc[EMA_M], s_w[EMA_M], s_rr[EMA_M][DH32], s_ri[EMA_M][DH32];
        if (tx < DH32) { int off = h*DH32+tx; sqr[tx]=qnr[off]; sqi[tx]=qni[off]; svr[tx]=vnr[off]; svi[tx]=vni[off]; }
        __syncthreads();
        float rr = (1.0f-alpha)*ema_rr[zoff] + alpha*svr[c];
        float ri = (1.0f-alpha)*ema_ri[zoff] + alpha*svi[c];
        ema_rr[zoff] = rr; ema_ri[zoff] = ri;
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
            yc1_r[h*DH32+c] = gn*yr_v; yc1_i[h*DH32+c] = gn*yi_v;
        }
    }
}

/* =========================================================================
   4. Sum 3 Compartments (Ortho + EMA + Local, NO Holo!) + HeadNorm -> FP16
   ========================================================================= */
extern "C" __global__ void sum3_hn_f16(
    const float *yc0_r, const float *yc0_i,
    const float *yc1_r, const float *yc1_i,
    const float *yc3_r, const float *yc3_i,
    const float *hn, unsigned short *x_f16,
    int T, int H
) {
    int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (t >= T || h >= H || d >= DH32) return;
    int D = H * DH32, off = t * D + h * DH32 + d;
    float sr = yc0_r[off] + yc1_r[off] + yc3_r[off];
    float si = yc0_i[off] + yc1_i[off] + yc3_i[off];
    float inv = rsqrtf(warp_sum32(sr * sr + si * si) / (float)DH32 + EPS);
    float w = hn[h * DH32 + d] * inv;
    x_f16[t * (2 * D) + h * DH32 + d]     = f32_to_f16(sr * w);
    x_f16[t * (2 * D) + D + h * DH32 + d] = f32_to_f16(si * w);
}
