/* slt_opt.h: Spinor Loop Transformer P0 geometry-aware Muon helpers & CPU reference.
 *
 * Shared by microllm/v8/engine_v8.c (GPU runtime) and microllm/v8/test_slt_p0_muon.c
 * (host FP32/FP64 algebraic verification):
 *   1. Moonlight shape-symmetric RMS-matched scaling: c_rms * sqrt(max(R, C))
 *      with AdamW-aligned decoupled weight decay (1 - lr_adam * wd).
 *   2. Selective Soft-Stiefel conditioning on W_Q only:
 *      W_Q <- (1 - rho_t) * W_Q + rho_t * polarex(W_Q), rho_t = rho_0 * (lr_t / lr_max),
 *      disabling weight decay on W_Q and W_K when wq_stiefel > 0.
 *   3. FFN output projection W3 (row-major D x F, Y = X * W3^T) column-norm floor
 *      tau_col = 0.05 preventing dead hidden FFN channels under multi-epoch decay.
 */
#ifndef SLT_OPT_H
#define SLT_OPT_H

#include <math.h>
#include <stddef.h>

typedef enum {
    SLT_MAT_OTHER = 0,
    SLT_MAT_WQ    = 1,
    SLT_MAT_WK    = 2,
    SLT_MAT_W3    = 3
} SltMatRole;

typedef struct {
    float c_rms;       /* > 0: Moonlight RMS-matched mode (default 0.45); <= 0: legacy 10x mode */
    float w3_floor;    /* > 0: minimum column L2 norm for W3 (default 0.05); <= 0: off */
    float wq_stiefel;  /* > 0: peak Soft-Stiefel blend rho_0 on W_Q (default 0.002); <= 0: off */
    float lr_ratio;    /* current cur_lr / peak_lr in [0, 1] for scheduling rho_t */
} SltMuonCfg;

static inline void slt_muon_resolve_step(
    const SltMuonCfg *sc, SltMatRole role, int R, int C,
    float lr_adam, float lr_muon, float wd,
    float *out_lr, float *out_wd, float *out_scale
) {
    int no_qk_wd = (sc && sc->wq_stiefel > 0.0f && (role == SLT_MAT_WQ || role == SLT_MAT_WK));
    if (sc && sc->c_rms > 0.0f) {
        int mx = (R > C) ? R : C;
        *out_lr    = lr_adam;
        *out_wd    = no_qk_wd ? 0.0f : wd;
        *out_scale = sc->c_rms * sqrtf((float)mx);
    } else {
        *out_lr    = lr_muon;
        *out_wd    = no_qk_wd ? 0.0f : 0.01f;
        *out_scale = sqrtf(fmaxf(1.0f, (float)R / (float)C));
    }
}

static inline float slt_wq_stiefel_rho(const SltMuonCfg *sc) {
    if (!sc || sc->wq_stiefel <= 0.0f) return 0.0f;
    float ratio = fminf(fmaxf(sc->lr_ratio, 0.0f), 1.0f);
    return sc->wq_stiefel * ratio;
}

static inline void slt_polarex_coeffs(int it, float *a, float *b, float *c) {
    if (it < 6) {
        /* Muon minimax quintic steps (lifts small singular values into basin) */
        *a = 3.4445f; *b = -4.7750f; *c = 2.0315f;
    } else {
        /* Exact Taylor quintic around sigma=1: (15/8)x - (10/8)x^3 + (3/8)x^5 */
        *a = 1.8750f; *b = -1.2500f; *c = 0.3750f;
    }
}

/* -------------------------------------------------------------------------
   Pure-CPU FP32 reference implementations (bit-structure matched to GPU)
   ------------------------------------------------------------------------- */

static inline void slt_cpu_quintic_iter_real(
    float *xr, float *xnr, float *ar, float *a2r, float *br,
    int R, int C, float a, float b, float c
) {
    int S = (R <= C) ? R : C;
    if (R <= C) {
        /* A = X * X^T (R x R) */
        for (int i = 0; i < R; i++) {
            for (int j = 0; j < R; j++) {
                float s = 0.0f;
                for (int k = 0; k < C; k++) s += xr[i * C + k] * xr[j * C + k];
                ar[i * R + j] = s;
            }
        }
    } else {
        /* A = X^T * X (C x C) */
        for (int i = 0; i < C; i++) {
            for (int j = 0; j < C; j++) {
                float s = 0.0f;
                for (int k = 0; k < R; k++) s += xr[k * C + i] * xr[k * C + j];
                ar[i * C + j] = s;
            }
        }
    }
    for (int i = 0; i < S; i++) {
        for (int j = 0; j < S; j++) {
            float s = 0.0f;
            for (int k = 0; k < S; k++) s += ar[i * S + k] * ar[k * S + j];
            a2r[i * S + j] = s;
            br[i * S + j] = b * ar[i * S + j] + c * s;
        }
    }
    if (R <= C) {
        for (int i = 0; i < R; i++) {
            for (int j = 0; j < C; j++) {
                float s = a * xr[i * C + j];
                for (int k = 0; k < R; k++) s += br[i * R + k] * xr[k * C + j];
                xnr[i * C + j] = s;
            }
        }
    } else {
        for (int i = 0; i < R; i++) {
            for (int j = 0; j < C; j++) {
                float s = a * xr[i * C + j];
                for (int k = 0; k < C; k++) s += xr[i * C + k] * br[k * C + j];
                xnr[i * C + j] = s;
            }
        }
    }
    for (int i = 0; i < R * C; i++) xr[i] = xnr[i];
}

static inline void slt_cpu_quintic_iter_cx(
    float *xr, float *xi, float *xnr, float *xni,
    float *ar, float *ai, float *a2r, float *a2i, float *br, float *bi,
    int R, int C, float a, float b, float c
) {
    int S = (R <= C) ? R : C;
    if (R <= C) {
        /* A = X * X^H = (Xr Xr^T + Xi Xi^T) + i (Xi Xr^T - Xr Xi^T) */
        for (int i = 0; i < R; i++) {
            for (int j = 0; j < R; j++) {
                float sr = 0.0f, si = 0.0f;
                for (int k = 0; k < C; k++) {
                    float xik_r = xr[i * C + k], xik_i = xi[i * C + k];
                    float xjk_r = xr[j * C + k], xjk_i = xi[j * C + k];
                    sr += xik_r * xjk_r + xik_i * xjk_i;
                    si += xik_i * xjk_r - xik_r * xjk_i;
                }
                ar[i * R + j] = sr;
                ai[i * R + j] = si;
            }
        }
    } else {
        /* A = X^H * X = (Xr^T Xr + Xi^T Xi) + i (Xr^T Xi - Xi^T Xr) */
        for (int i = 0; i < C; i++) {
            for (int j = 0; j < C; j++) {
                float sr = 0.0f, si = 0.0f;
                for (int k = 0; k < R; k++) {
                    float xki_r = xr[k * C + i], xki_i = xi[k * C + i];
                    float xkj_r = xr[k * C + j], xkj_i = xi[k * C + j];
                    sr += xki_r * xkj_r + xki_i * xkj_i;
                    si += xki_r * xkj_i - xki_i * xkj_r;
                }
                ar[i * C + j] = sr;
                ai[i * C + j] = si;
            }
        }
    }
    for (int i = 0; i < S; i++) {
        for (int j = 0; j < S; j++) {
            float sr = 0.0f, si = 0.0f;
            for (int k = 0; k < S; k++) {
                float ar_ik = ar[i * S + k], ai_ik = ai[i * S + k];
                float ar_kj = ar[k * S + j], ai_kj = ai[k * S + j];
                sr += ar_ik * ar_kj - ai_ik * ai_kj;
                si += ar_ik * ai_kj + ai_ik * ar_kj;
            }
            a2r[i * S + j] = sr;
            a2i[i * S + j] = si;
            br[i * S + j] = b * ar[i * S + j] + c * sr;
            bi[i * S + j] = b * ai[i * S + j] + c * si;
        }
    }
    if (R <= C) {
        for (int i = 0; i < R; i++) {
            for (int j = 0; j < C; j++) {
                float sr = a * xr[i * C + j], si = a * xi[i * C + j];
                for (int k = 0; k < R; k++) {
                    float br_ik = br[i * R + k], bi_ik = bi[i * R + k];
                    float xr_kj = xr[k * C + j], xi_kj = xi[k * C + j];
                    sr += br_ik * xr_kj - bi_ik * xi_kj;
                    si += br_ik * xi_kj + bi_ik * xr_kj;
                }
                xnr[i * C + j] = sr;
                xni[i * C + j] = si;
            }
        }
    } else {
        for (int i = 0; i < R; i++) {
            for (int j = 0; j < C; j++) {
                float sr = a * xr[i * C + j], si = a * xi[i * C + j];
                for (int k = 0; k < C; k++) {
                    float xr_ik = xr[i * C + k], xi_ik = xi[i * C + k];
                    float br_kj = br[k * C + j], bi_kj = bi[k * C + j];
                    sr += xr_ik * br_kj - xi_ik * bi_kj;
                    si += xr_ik * bi_kj + xi_ik * br_kj;
                }
                xnr[i * C + j] = sr;
                xni[i * C + j] = si;
            }
        }
    }
    for (int i = 0; i < R * C; i++) {
        xr[i] = xnr[i];
        xi[i] = xni[i];
    }
}

static inline void slt_cpu_polarex_cx(
    const float *wr, const float *wi, float *qr, float *qi,
    float *xnr, float *xni, float *ar, float *ai, float *a2r, float *a2i, float *br, float *bi,
    int R, int C
) {
    int n = R * C;
    float n2 = 0.0f;
    for (int i = 0; i < n; i++) n2 += wr[i] * wr[i] + wi[i] * wi[i];
    float invn = 1.0f / sqrtf(n2 + 1e-12f);
    for (int i = 0; i < n; i++) {
        qr[i] = wr[i] * invn;
        qi[i] = wi[i] * invn;
    }
    for (int it = 0; it < 10; it++) {
        float a, b, c;
        slt_polarex_coeffs(it, &a, &b, &c);
        slt_cpu_quintic_iter_cx(qr, qi, xnr, xni, ar, ai, a2r, a2i, br, bi, R, C, a, b, c);
    }
}

static inline void slt_cpu_w3_col_floor_cx(float *w3r, float *w3i, int D, int F, float tau_col) {
    if (tau_col <= 0.0f) return;
    for (int c = 0; c < F; c++) {
        float s2 = 0.0f;
        for (int d = 0; d < D; d++) {
            float vr = w3r[d * F + c];
            float vi = w3i[d * F + c];
            s2 += vr * vr + vi * vi;
        }
        float norm = sqrtf(s2);
        if (norm < tau_col) {
            if (norm > 1e-12f) {
                float sc = tau_col / norm;
                for (int d = 0; d < D; d++) {
                    w3r[d * F + c] *= sc;
                    w3i[d * F + c] *= sc;
                }
            } else {
                int d0 = c % D;
                w3r[d0 * F + c] = tau_col;
            }
        }
    }
}

static inline void slt_cpu_w3_col_floor_real(float *w3, int D, int F, float tau_col) {
    if (tau_col <= 0.0f) return;
    for (int c = 0; c < F; c++) {
        float s2 = 0.0f;
        for (int d = 0; d < D; d++) {
            float v = w3[d * F + c];
            s2 += v * v;
        }
        float norm = sqrtf(s2);
        if (norm < tau_col) {
            if (norm > 1e-12f) {
                float sc = tau_col / norm;
                for (int d = 0; d < D; d++) w3[d * F + c] *= sc;
            } else {
                int d0 = c % D;
                w3[d0 * F + c] = tau_col;
            }
        }
    }
}

#endif /* SLT_OPT_H */
