/* =========================================================================
 * Multi-Contributor Complex Spinor Ridge Working Memory + Exact Fact Ledger
 * Implements ROADMAP.md §4:
 *   G_s = sum_i w_i phi_i phi_i^H  (d x d complex Hermitian PSD)
 *   B_s = sum_i w_i r_i   phi_i^H  (m x d complex)
 *   Query: y = B (G + lambda I)^{-1} phi_q via diagonally-preconditioned
 *          Complex Conjugate Gradient (PCG) at depth K = 0, 1, 2, 4, 8, ...
 *          with deterministic error certificate:
 *            ||B(u_K - u_*)||_2 <= (||B||_2 / lambda) * ||(G+lambda I)u_K - phi_q||_2
 *   Plus: provenance ledger, event-ID deduplication BEFORE aggregation,
 *         shard authorization/expiry/scope, clean recompute vs subtraction drift,
 *         exact fact lookup with MISSING / CONTRADICTION abstention,
 *         and equal-byte KV cache & real-ridge baselines.
 * ========================================================================= */
#ifndef SPINOR_RIDGE_MEMORY_H
#define SPINOR_RIDGE_MEMORY_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define RIDGE_MAX_D 64
#define RIDGE_MAX_M 64

typedef struct {
    int d, m;
    float Gr[RIDGE_MAX_D * RIDGE_MAX_D];
    float Gi[RIDGE_MAX_D * RIDGE_MAX_D];
    float Br[RIDGE_MAX_M * RIDGE_MAX_D];
    float Bi[RIDGE_MAX_M * RIDGE_MAX_D];
    double total_weight;
    int n_events;
} RidgeStats;

static inline size_t ridge_bytes_compact(int d, int m) {
    /* Two FP32 complex matrices: G (d x d) and B (m x d) */
    return (size_t)(2 * d * d + 2 * m * d) * sizeof(float);
}

static inline void ridge_stats_init(RidgeStats *s, int d, int m) {
    memset(s, 0, sizeof *s);
    s->d = d;
    s->m = m;
}

/* Accumulate G += w * phi * phi^H, B += w * r * phi^H */
static inline void ridge_stats_add(
    RidgeStats *s,
    const float *phi_r, const float *phi_i,
    const float *r_r,   const float *r_i,
    float w
) {
    int d = s->d, m = s->m;
    for (int a = 0; a < d; a++) {
        float wpa_r = w * phi_r[a], wpa_i = w * phi_i[a];
        float *gr_row = s->Gr + a * d;
        float *gi_row = s->Gi + a * d;
        for (int b = 0; b < d; b++) {
            float pb_r = phi_r[b], pb_i = phi_i[b];
            /* (wpa_r + i wpa_i) * (pb_r - i pb_i) */
            gr_row[b] += wpa_r * pb_r + wpa_i * pb_i;
            gi_row[b] += wpa_i * pb_r - wpa_r * pb_i;
        }
    }
    for (int k = 0; k < m; k++) {
        float wr_r = w * r_r[k], wr_i = w * r_i[k];
        float *br_row = s->Br + k * d;
        float *bi_row = s->Bi + k * d;
        for (int b = 0; b < d; b++) {
            float pb_r = phi_r[b], pb_i = phi_i[b];
            br_row[b] += wr_r * pb_r + wr_i * pb_i;
            bi_row[b] += wr_i * pb_r - wr_r * pb_i;
        }
    }
    s->total_weight += (double)w;
    s->n_events += 1;
}

/* Subtract a single event (used only to measure subtraction drift vs clean recompute) */
static inline void ridge_stats_sub(
    RidgeStats *s,
    const float *phi_r, const float *phi_i,
    const float *r_r,   const float *r_i,
    float w
) {
    ridge_stats_add(s, phi_r, phi_i, r_r, r_i, -w);
    s->n_events -= 2; /* ridge_stats_add incremented by 1 */
}

/* Commutative shard merge: dst += src */
static inline void ridge_stats_merge(RidgeStats *dst, const RidgeStats *src) {
    int d = dst->d, m = dst->m;
    int dd = d * d, md = m * d;
    for (int i = 0; i < dd; i++) {
        dst->Gr[i] += src->Gr[i];
        dst->Gi[i] += src->Gi[i];
    }
    for (int i = 0; i < md; i++) {
        dst->Br[i] += src->Br[i];
        dst->Bi[i] += src->Bi[i];
    }
    dst->total_weight += src->total_weight;
    dst->n_events += src->n_events;
}

/* Exponential forgetting decay (optional for streaming window comparisons) */
static inline void ridge_stats_scale(RidgeStats *s, float gamma) {
    int dd = s->d * s->d, md = s->m * s->d;
    for (int i = 0; i < dd; i++) { s->Gr[i] *= gamma; s->Gi[i] *= gamma; }
    for (int i = 0; i < md; i++) { s->Br[i] *= gamma; s->Bi[i] *= gamma; }
    s->total_weight *= (double)gamma;
}

/* Upper bound ||B||_F >= ||B||_2 (guaranteed safe for the deterministic certificate) */
static inline float ridge_B_fro_norm(const RidgeStats *s) {
    int md = s->m * s->d;
    double acc = 0.0;
    for (int i = 0; i < md; i++) {
        acc += (double)s->Br[i] * s->Br[i] + (double)s->Bi[i] * s->Bi[i];
    }
    return (float)sqrt(acc);
}

/* Tight estimate of ||B||_2 via power iteration on B^H B (for reporting alongside exact ||B||_F) */
static inline float ridge_B_op_norm_est(const RidgeStats *s, int iters) {
    int d = s->d, m = s->m;
    float vr[RIDGE_MAX_D], vi[RIDGE_MAX_D];
    float wr[RIDGE_MAX_M], wi[RIDGE_MAX_M];
    float tr[RIDGE_MAX_D], ti[RIDGE_MAX_D];
    double n0 = 0.0;
    for (int a = 0; a < d; a++) {
        vr[a] = 1.0f + 0.07f * (float)(a & 7);
        vi[a] = 0.13f * (float)((a + 3) & 7);
        n0 += (double)vr[a] * vr[a] + (double)vi[a] * vi[a];
    }
    float inv0 = (n0 > 0.0) ? (float)(1.0 / sqrt(n0)) : 0.0f;
    for (int a = 0; a < d; a++) { vr[a] *= inv0; vi[a] *= inv0; }
    float sig = 0.0f;
    for (int it = 0; it < iters; it++) {
        double wn2 = 0.0;
        for (int k = 0; k < m; k++) {
            float sr = 0.0f, si = 0.0f;
            const float *br = s->Br + k * d, *bi = s->Bi + k * d;
            for (int a = 0; a < d; a++) {
                sr += br[a] * vr[a] - bi[a] * vi[a];
                si += br[a] * vi[a] + bi[a] * vr[a];
            }
            wr[k] = sr; wi[k] = si;
            wn2 += (double)sr * sr + (double)si * si;
        }
        sig = (float)sqrt(wn2);
        if (sig < 1e-12f) return 0.0f;
        double tn2 = 0.0;
        for (int a = 0; a < d; a++) {
            float sr = 0.0f, si = 0.0f;
            for (int k = 0; k < m; k++) {
                float br = s->Br[k * d + a], bi = s->Bi[k * d + a];
                /* B^H w: conj(B_{k,a}) * w_k */
                sr += br * wr[k] + bi * wi[k];
                si += br * wi[k] - bi * wr[k];
            }
            tr[a] = sr; ti[a] = si;
            tn2 += (double)sr * sr + (double)si * si;
        }
        if (tn2 < 1e-24) break;
        float invt = (float)(1.0 / sqrt(tn2));
        for (int a = 0; a < d; a++) { vr[a] = tr[a] * invt; vi[a] = ti[a] * invt; }
    }
    return sig;
}

static inline void ridge_apply_A(
    const RidgeStats *s, float lambda,
    const float *xr, const float *xi,
    float *yr, float *yi
) {
    int d = s->d;
    for (int a = 0; a < d; a++) {
        const float *gr = s->Gr + a * d;
        const float *gi = s->Gi + a * d;
        float sr = lambda * xr[a], si = lambda * xi[a];
        for (int b = 0; b < d; b++) {
            sr += gr[b] * xr[b] - gi[b] * xi[b];
            si += gr[b] * xi[b] + gi[b] * xr[b];
        }
        yr[a] = sr;
        yi[a] = si;
    }
}

static inline void ridge_apply_B(
    const RidgeStats *s,
    const float *ur, const float *ui,
    float *yr, float *yi
) {
    int d = s->d, m = s->m;
    for (int k = 0; k < m; k++) {
        const float *br = s->Br + k * d;
        const float *bi = s->Bi + k * d;
        float sr = 0.0f, si = 0.0f;
        for (int a = 0; a < d; a++) {
            sr += br[a] * ur[a] - bi[a] * ui[a];
            si += br[a] * ui[a] + bi[a] * ur[a];
        }
        yr[k] = sr;
        yi[k] = si;
    }
}

typedef struct {
    int iters_used;
    float residual_norm;   /* ||(G + lambda I) u_K - phi_q||_2 */
    float cert_bound_fro;  /* (||B||_F / lambda) * residual_norm (strict upper bound!) */
    float cert_bound_op;   /* (||B||_2 / lambda) * residual_norm (tight spectral bound) */
} RidgeCert;

/* Diagonally-preconditioned Complex Conjugate Gradient (PCG) for (G + lambda I) u = phi_q
   K = 0: diagonal-preconditioned Hebbian guess u_0 = diag(G + lambda I)^{-1} phi_q
   K >= 1: K refinement iterations of complex PCG (can stop early if cert_tol > 0 reached). */
static inline void ridge_query_pcg(
    const RidgeStats *s, float lambda, int K,
    const float *phi_r, const float *phi_i,
    float *out_r, float *out_i,
    float B_fro_cached, float B_op_cached, float cert_tol,
    RidgeCert *cert_out
) {
    int d = s->d;
    float inv_diag[RIDGE_MAX_D];
    float ur[RIDGE_MAX_D], ui[RIDGE_MAX_D];
    float rr[RIDGE_MAX_D], ri[RIDGE_MAX_D];
    float zr[RIDGE_MAX_D], zi[RIDGE_MAX_D];
    float pr[RIDGE_MAX_D], pi[RIDGE_MAX_D];
    float qr[RIDGE_MAX_D], qi[RIDGE_MAX_D];

    for (int a = 0; a < d; a++) {
        float da = s->Gr[a * d + a] + lambda;
        inv_diag[a] = (da > 1e-12f) ? (1.0f / da) : 0.0f;
        ur[a] = inv_diag[a] * phi_r[a];
        ui[a] = inv_diag[a] * phi_i[a];
    }

    int iters = 0;
    if (K > 0 || cert_out != NULL) {
        ridge_apply_A(s, lambda, ur, ui, qr, qi);
        double gamma = 0.0, res2 = 0.0;
        for (int a = 0; a < d; a++) {
            rr[a] = phi_r[a] - qr[a];
            ri[a] = phi_i[a] - qi[a];
            res2 += (double)rr[a] * rr[a] + (double)ri[a] * ri[a];
            zr[a] = inv_diag[a] * rr[a];
            zi[a] = inv_diag[a] * ri[a];
            pr[a] = zr[a];
            pi[a] = zi[a];
            gamma += (double)rr[a] * zr[a] + (double)ri[a] * zi[a];
        }
        for (int k = 0; k < K; k++) {
            if (gamma < 1e-22) break;
            if (cert_tol > 0.0f && B_fro_cached >= 0.0f) {
                float cb = (B_fro_cached / lambda) * (float)sqrt(res2);
                if (cb <= cert_tol) break;
            }
            ridge_apply_A(s, lambda, pr, pi, qr, qi);
            double denom = 0.0;
            for (int a = 0; a < d; a++) {
                denom += (double)pr[a] * qr[a] + (double)pi[a] * qi[a];
            }
            if (denom <= 1e-24) break;
            float alpha = (float)(gamma / denom);
            double gamma_new = 0.0;
            res2 = 0.0;
            for (int a = 0; a < d; a++) {
                ur[a] += alpha * pr[a];
                ui[a] += alpha * pi[a];
                rr[a] -= alpha * qr[a];
                ri[a] -= alpha * qi[a];
                res2 += (double)rr[a] * rr[a] + (double)ri[a] * ri[a];
                zr[a] = inv_diag[a] * rr[a];
                zi[a] = inv_diag[a] * ri[a];
                gamma_new += (double)rr[a] * zr[a] + (double)ri[a] * zi[a];
            }
            float beta = (float)(gamma_new / gamma);
            for (int a = 0; a < d; a++) {
                pr[a] = zr[a] + beta * pr[a];
                pi[a] = zi[a] + beta * pi[a];
            }
            gamma = gamma_new;
            iters++;
        }
        if (cert_out) {
            float rnorm = (float)sqrt(res2);
            float bf = (B_fro_cached >= 0.0f) ? B_fro_cached : ridge_B_fro_norm(s);
            float bo = (B_op_cached >= 0.0f) ? B_op_cached : bf;
            cert_out->iters_used = iters;
            cert_out->residual_norm = rnorm;
            cert_out->cert_bound_fro = (bf / lambda) * rnorm;
            cert_out->cert_bound_op  = (bo / lambda) * rnorm;
        }
    }
    ridge_apply_B(s, ur, ui, out_r, out_i);
}

/* Exact Hermitian Cholesky solver (double precision) as gold-standard oracle for certificate checks */
static inline int ridge_query_exact_f64(
    const RidgeStats *s, double lambda,
    const float *phi_r, const float *phi_i,
    float *out_r, float *out_i
) {
    int d = s->d, m = s->m;
    double Lr[RIDGE_MAX_D * RIDGE_MAX_D], Li[RIDGE_MAX_D * RIDGE_MAX_D];
    memset(Lr, 0, sizeof Lr);
    memset(Li, 0, sizeof Li);

    /* Cholesky factorization A = L L^H where A = G + lambda I */
    for (int i = 0; i < d; i++) {
        for (int j = 0; j <= i; j++) {
            double sr = (double)s->Gr[i * d + j] + ((i == j) ? lambda : 0.0);
            double si = (i == j) ? 0.0 : (double)s->Gi[i * d + j];
            for (int k = 0; k < j; k++) {
                /* L_{ik} * conj(L_{jk}) */
                double lik_r = Lr[i * d + k], lik_i = Li[i * d + k];
                double ljk_r = Lr[j * d + k], ljk_i = Li[j * d + k];
                sr -= lik_r * ljk_r + lik_i * ljk_i;
                si -= lik_i * ljk_r - lik_r * ljk_i;
            }
            if (i == j) {
                if (sr <= 1e-15) return -1;
                Lr[i * d + i] = sqrt(sr);
                Li[i * d + i] = 0.0;
            } else {
                double inv = 1.0 / Lr[j * d + j];
                Lr[i * d + j] = sr * inv;
                Li[i * d + j] = si * inv;
            }
        }
    }
    /* Forward solve L z = phi */
    double zr[RIDGE_MAX_D], zi[RIDGE_MAX_D];
    for (int i = 0; i < d; i++) {
        double sr = (double)phi_r[i], si = (double)phi_i[i];
        for (int j = 0; j < i; j++) {
            sr -= Lr[i * d + j] * zr[j] - Li[i * d + j] * zi[j];
            si -= Lr[i * d + j] * zi[j] + Li[i * d + j] * zr[j];
        }
        double inv = 1.0 / Lr[i * d + i];
        zr[i] = sr * inv; zi[i] = si * inv;
    }
    /* Backward solve L^H u = z */
    double ur[RIDGE_MAX_D], ui[RIDGE_MAX_D];
    for (int i = d - 1; i >= 0; i--) {
        double sr = zr[i], si = zi[i];
        for (int j = i + 1; j < d; j++) {
            /* conj(L_{ji}) * u_j */
            sr -= Lr[j * d + i] * ur[j] + Li[j * d + i] * ui[j];
            si -= Lr[j * d + i] * ui[j] - Li[j * d + i] * ur[j];
        }
        double inv = 1.0 / Lr[i * d + i];
        ur[i] = sr * inv; ui[i] = si * inv;
    }
    for (int k = 0; k < m; k++) {
        double sr = 0.0, si = 0.0;
        for (int a = 0; a < d; a++) {
            sr += (double)s->Br[k * d + a] * ur[a] - (double)s->Bi[k * d + a] * ui[a];
            si += (double)s->Br[k * d + a] * ui[a] + (double)s->Bi[k * d + a] * ur[a];
        }
        out_r[k] = (float)sr;
        out_i[k] = (float)si;
    }
    return 0;
}

/* =========================================================================
 * Real-Valued Ridge Baseline (for equal-byte & equal-dim comparisons)
 * ========================================================================= */
#define REAL_RIDGE_MAX_D 128
#define REAL_RIDGE_MAX_M 64

typedef struct {
    int dr, mr;
    float G[REAL_RIDGE_MAX_D * REAL_RIDGE_MAX_D];
    float B[REAL_RIDGE_MAX_M * REAL_RIDGE_MAX_D];
    int n_events;
} RealRidgeStats;

static inline void real_ridge_init(RealRidgeStats *s, int dr, int mr) {
    memset(s, 0, sizeof *s);
    s->dr = dr; s->mr = mr;
}

static inline void real_ridge_add(RealRidgeStats *s, const float *phi, const float *r, float w) {
    int dr = s->dr, mr = s->mr;
    for (int a = 0; a < dr; a++) {
        float wpa = w * phi[a];
        float *row = s->G + a * dr;
        for (int b = 0; b < dr; b++) row[b] += wpa * phi[b];
    }
    for (int k = 0; k < mr; k++) {
        float wr = w * r[k];
        float *row = s->B + k * dr;
        for (int b = 0; b < dr; b++) row[b] += wr * phi[b];
    }
    s->n_events++;
}

static inline void real_ridge_query_pcg(
    const RealRidgeStats *s, float lambda, int K,
    const float *phi, float *out
) {
    int dr = s->dr, mr = s->mr;
    float invd[REAL_RIDGE_MAX_D], u[REAL_RIDGE_MAX_D], r[REAL_RIDGE_MAX_D];
    float z[REAL_RIDGE_MAX_D], p[REAL_RIDGE_MAX_D], q[REAL_RIDGE_MAX_D];
    for (int a = 0; a < dr; a++) {
        float da = s->G[a * dr + a] + lambda;
        invd[a] = (da > 1e-12f) ? (1.0f / da) : 0.0f;
        u[a] = invd[a] * phi[a];
    }
    if (K > 0) {
        double gamma = 0.0;
        for (int a = 0; a < dr; a++) {
            float qa = lambda * u[a];
            const float *row = s->G + a * dr;
            for (int b = 0; b < dr; b++) qa += row[b] * u[b];
            r[a] = phi[a] - qa;
            z[a] = invd[a] * r[a];
            p[a] = z[a];
            gamma += (double)r[a] * z[a];
        }
        for (int k = 0; k < K; k++) {
            if (gamma < 1e-22) break;
            double denom = 0.0;
            for (int a = 0; a < dr; a++) {
                float qa = lambda * p[a];
                const float *row = s->G + a * dr;
                for (int b = 0; b < dr; b++) qa += row[b] * p[b];
                q[a] = qa;
                denom += (double)p[a] * qa;
            }
            if (denom <= 1e-24) break;
            float alpha = (float)(gamma / denom);
            double gnew = 0.0;
            for (int a = 0; a < dr; a++) {
                u[a] += alpha * p[a];
                r[a] -= alpha * q[a];
                z[a] = invd[a] * r[a];
                gnew += (double)r[a] * z[a];
            }
            float beta = (float)(gnew / gamma);
            for (int a = 0; a < dr; a++) p[a] = z[a] + beta * p[a];
            gamma = gnew;
        }
    }
    for (int k = 0; k < mr; k++) {
        float acc = 0.0f;
        const float *row = s->B + k * dr;
        for (int a = 0; a < dr; a++) acc += row[a] * u[a];
        out[k] = acc;
    }
}

/* =========================================================================
 * Equal-Byte Complex KV Cache Baseline (exact same RAM budget as G, B!)
 * ========================================================================= */
typedef struct {
    int d, m, cap, count, head;
    float *kr, *ki, *vr, *vi; /* cap * d and cap * m */
    float *w;
} KvCacheBaseline;

static inline void kv_cache_init(KvCacheBaseline *kv, int d, int m, size_t byte_budget) {
    memset(kv, 0, sizeof *kv);
    kv->d = d; kv->m = m;
    size_t per_entry = (size_t)(2 * d + 2 * m) * sizeof(float);
    kv->cap = (int)(byte_budget / per_entry);
    if (kv->cap < 1) kv->cap = 1;
    kv->kr = (float *)calloc((size_t)kv->cap * d, sizeof(float));
    kv->ki = (float *)calloc((size_t)kv->cap * d, sizeof(float));
    kv->vr = (float *)calloc((size_t)kv->cap * m, sizeof(float));
    kv->vi = (float *)calloc((size_t)kv->cap * m, sizeof(float));
    kv->w  = (float *)calloc((size_t)kv->cap, sizeof(float));
}

static inline void kv_cache_free(KvCacheBaseline *kv) {
    free(kv->kr); free(kv->ki); free(kv->vr); free(kv->vi); free(kv->w);
    memset(kv, 0, sizeof *kv);
}

static inline void kv_cache_reset(KvCacheBaseline *kv) {
    kv->count = 0; kv->head = 0;
}

static inline void kv_cache_push(
    KvCacheBaseline *kv,
    const float *phi_r, const float *phi_i,
    const float *r_r,   const float *r_i,
    float w
) {
    int slot = kv->head;
    memcpy(kv->kr + (size_t)slot * kv->d, phi_r, (size_t)kv->d * sizeof(float));
    memcpy(kv->ki + (size_t)slot * kv->d, phi_i, (size_t)kv->d * sizeof(float));
    memcpy(kv->vr + (size_t)slot * kv->m, r_r,   (size_t)kv->m * sizeof(float));
    memcpy(kv->vi + (size_t)slot * kv->m, r_i,   (size_t)kv->m * sizeof(float));
    kv->w[slot] = w;
    kv->head = (kv->head + 1) % kv->cap;
    if (kv->count < kv->cap) kv->count++;
}

/* Softmax Boltzmann retrieval in complex spinor space (with phase-aligned Hermitian weight) */
static inline void kv_cache_query(
    const KvCacheBaseline *kv, float beta, int phase_transport,
    const float *phi_r, const float *phi_i,
    float *out_r, float *out_i
) {
    int d = kv->d, m = kv->m, n = kv->count;
    memset(out_r, 0, (size_t)m * sizeof(float));
    memset(out_i, 0, (size_t)m * sizeof(float));
    if (n == 0) return;

    float scores[2048], ar[2048], ai[2048];
    int nlim = (n < 2048) ? n : 2048;
    float mx = -1e30f;
    for (int i = 0; i < nlim; i++) {
        const float *kr = kv->kr + (size_t)i * d;
        const float *ki = kv->ki + (size_t)i * d;
        float dr = 0.0f, di = 0.0f;
        /* <k_i | q> = sum_a conj(k_ia) * q_a */
        for (int a = 0; a < d; a++) {
            dr += kr[a] * phi_r[a] + ki[a] * phi_i[a];
            di += kr[a] * phi_i[a] - ki[a] * phi_r[a];
        }
        ar[i] = dr; ai[i] = di;
        float sc = phase_transport ? (beta * sqrtf(dr * dr + di * di + 1e-12f)) : (beta * dr);
        scores[i] = sc;
        if (sc > mx) mx = sc;
    }
    float z = 0.0f;
    for (int i = 0; i < nlim; i++) {
        float ew = kv->w[i] * expf(scores[i] - mx);
        scores[i] = ew;
        z += ew;
    }
    if (z <= 1e-20f) return;
    float invz = 1.0f / z;
    for (int i = 0; i < nlim; i++) {
        float p = scores[i] * invz;
        float ur = 1.0f, ui = 0.0f;
        if (phase_transport) {
            float mag = sqrtf(ar[i] * ar[i] + ai[i] * ai[i] + 1e-12f);
            ur = ar[i] / mag; ui = ai[i] / mag;
        }
        const float *vr = kv->vr + (size_t)i * m;
        const float *vi = kv->vi + (size_t)i * m;
        for (int k = 0; k < m; k++) {
            out_r[k] += p * (vr[k] * ur - vi[k] * ui);
            out_i[k] += p * (vr[k] * ui + vi[k] * ur);
        }
    }
}

/* =========================================================================
 * Multi-Contributor Provenance Ledger + Exact Fact Store (ROADMAP.md §4)
 * ========================================================================= */
typedef enum {
    EXACT_MISSING = 0,
    EXACT_OK = 1,
    EXACT_CONTRADICTION = 2
} ExactLookupStatus;

typedef struct {
    uint64_t event_id;       /* Content-addressed deduplication ID */
    uint32_t contributor_id;
    uint32_t shard_id;
    uint32_t revision;
    uint32_t scope_id;
    uint64_t expiry_step;    /* 0 = never expires */
    float confidence;
    float weight;
    int active;              /* 1 = live, 0 = revoked/deleted */
    int has_fact;
    char key[64];
    char val[64];
    float phi_r[RIDGE_MAX_D], phi_i[RIDGE_MAX_D];
    float r_r[RIDGE_MAX_M],   r_i[RIDGE_MAX_M];
} LedgerEvent;

typedef struct {
    uint32_t shard_id;
    uint32_t contributor_id;
    uint32_t scope_id;
    int authorized;
    int revoked;
} ShardAuth;

typedef struct {
    int d, m;
    LedgerEvent *events;
    int n_events, cap_events;
    ShardAuth shards[64];
    int n_shards;
    int n_dedup_rejected;
    /* Running aggregate (updated incrementally & via subtraction on revoke for drift check) */
    RidgeStats running_sub;
    /* Cleanly recomputed aggregate from authorized non-revoked deduplicated events */
    RidgeStats clean_agg;
} MemoryLedger;

static inline void ledger_init(MemoryLedger *L, int d, int m, int cap) {
    memset(L, 0, sizeof *L);
    L->d = d; L->m = m;
    L->cap_events = cap;
    L->events = (LedgerEvent *)calloc((size_t)cap, sizeof(LedgerEvent));
    ridge_stats_init(&L->running_sub, d, m);
    ridge_stats_init(&L->clean_agg, d, m);
}

static inline void ledger_free(MemoryLedger *L) {
    free(L->events);
    memset(L, 0, sizeof *L);
}

static inline int ledger_register_shard(
    MemoryLedger *L, uint32_t shard_id, uint32_t contributor_id, uint32_t scope_id, int authorized
) {
    if (L->n_shards >= 64) return -1;
    ShardAuth *sa = &L->shards[L->n_shards++];
    sa->shard_id = shard_id;
    sa->contributor_id = contributor_id;
    sa->scope_id = scope_id;
    sa->authorized = authorized;
    sa->revoked = 0;
    return 0;
}

static inline const ShardAuth *ledger_find_shard(const MemoryLedger *L, uint32_t shard_id) {
    for (int i = 0; i < L->n_shards; i++) {
        if (L->shards[i].shard_id == shard_id) return &L->shards[i];
    }
    return NULL;
}

static inline void ledger_recompute_clean(MemoryLedger *L, uint32_t active_scope, uint64_t cur_step) {
    ridge_stats_init(&L->clean_agg, L->d, L->m);
    for (int i = 0; i < L->n_events; i++) {
        const LedgerEvent *ev = &L->events[i];
        if (!ev->active) continue;
        if (active_scope != 0 && ev->scope_id != active_scope) continue;
        if (ev->expiry_step != 0 && cur_step >= ev->expiry_step) continue;
        const ShardAuth *sa = ledger_find_shard(L, ev->shard_id);
        if (!sa || !sa->authorized || sa->revoked) continue;
        ridge_stats_add(&L->clean_agg, ev->phi_r, ev->phi_i, ev->r_r, ev->r_i, ev->weight);
    }
}

/* Record an event with STRICT deduplication BEFORE aggregation.
   Returns 1 if accepted, 0 if duplicate or unauthorized. */
static inline int ledger_record_event(
    MemoryLedger *L, const LedgerEvent *ev_in, uint32_t active_scope, uint64_t cur_step
) {
    /* 1. Authorization gate */
    const ShardAuth *sa = ledger_find_shard(L, ev_in->shard_id);
    if (!sa || !sa->authorized || sa->revoked) return 0;

    /* 2. Deduplicate event_id BEFORE aggregation */
    for (int i = 0; i < L->n_events; i++) {
        if (L->events[i].active && L->events[i].event_id == ev_in->event_id) {
            L->n_dedup_rejected++;
            return 0;
        }
    }
    if (L->n_events >= L->cap_events) return 0;
    LedgerEvent *dst = &L->events[L->n_events++];
    *dst = *ev_in;
    dst->active = 1;

    if ((active_scope == 0 || dst->scope_id == active_scope) &&
        (dst->expiry_step == 0 || cur_step < dst->expiry_step)) {
        ridge_stats_add(&L->running_sub, dst->phi_r, dst->phi_i, dst->r_r, dst->r_i, dst->weight);
        ridge_stats_add(&L->clean_agg,   dst->phi_r, dst->phi_i, dst->r_r, dst->r_i, dst->weight);
    }
    return 1;
}

/* Revoke a shard: compares running subtraction against clean recomputation for FP32 drift! */
static inline void ledger_revoke_shard(
    MemoryLedger *L, uint32_t shard_id, uint32_t active_scope, uint64_t cur_step,
    float *max_drift_G, float *max_drift_B
) {
    for (int i = 0; i < L->n_shards; i++) {
        if (L->shards[i].shard_id == shard_id) L->shards[i].revoked = 1;
    }
    for (int i = 0; i < L->n_events; i++) {
        LedgerEvent *ev = &L->events[i];
        if (ev->active && ev->shard_id == shard_id) {
            ev->active = 0;
            if ((active_scope == 0 || ev->scope_id == active_scope) &&
                (ev->expiry_step == 0 || cur_step < ev->expiry_step)) {
                ridge_stats_sub(&L->running_sub, ev->phi_r, ev->phi_i, ev->r_r, ev->r_i, ev->weight);
            }
        }
    }
    ledger_recompute_clean(L, active_scope, cur_step);
    float dG = 0.0f, dB = 0.0f;
    int dd = L->d * L->d, md = L->m * L->d;
    for (int i = 0; i < dd; i++) {
        float er = fabsf(L->running_sub.Gr[i] - L->clean_agg.Gr[i]);
        float ei = fabsf(L->running_sub.Gi[i] - L->clean_agg.Gi[i]);
        if (er > dG) dG = er;
        if (ei > dG) dG = ei;
    }
    for (int i = 0; i < md; i++) {
        float er = fabsf(L->running_sub.Br[i] - L->clean_agg.Br[i]);
        float ei = fabsf(L->running_sub.Bi[i] - L->clean_agg.Bi[i]);
        if (er > dB) dB = er;
        if (ei > dB) dB = ei;
    }
    if (max_drift_G) *max_drift_G = dG;
    if (max_drift_B) *max_drift_B = dB;
}

typedef struct {
    ExactLookupStatus status;
    char val[64];
    char conflict_val[64];
    uint32_t contributor_id;
    uint32_t conflict_contributor_id;
    uint32_t revision;
    uint64_t event_id;
} ExactLookupResult;

/* Authoritative exact lookup: highest revision wins; equal-revision disagreement -> CONTRADICTION! */
static inline ExactLookupResult ledger_exact_lookup(
    const MemoryLedger *L, const char *key, uint32_t active_scope, uint64_t cur_step
) {
    ExactLookupResult res;
    memset(&res, 0, sizeof res);
    res.status = EXACT_MISSING;
    int found = 0;
    uint32_t best_rev = 0;

    for (int i = 0; i < L->n_events; i++) {
        const LedgerEvent *ev = &L->events[i];
        if (!ev->active || !ev->has_fact) continue;
        if (active_scope != 0 && ev->scope_id != active_scope) continue;
        if (ev->expiry_step != 0 && cur_step >= ev->expiry_step) continue;
        const ShardAuth *sa = ledger_find_shard(L, ev->shard_id);
        if (!sa || !sa->authorized || sa->revoked) continue;
        if (strcmp(ev->key, key) != 0) continue;

        if (!found || ev->revision > best_rev) {
            found = 1;
            best_rev = ev->revision;
            res.status = EXACT_OK;
            strncpy(res.val, ev->val, sizeof(res.val) - 1);
            res.contributor_id = ev->contributor_id;
            res.revision = ev->revision;
            res.event_id = ev->event_id;
            res.conflict_val[0] = '\0';
        } else if (ev->revision == best_rev && strcmp(res.val, ev->val) != 0) {
            res.status = EXACT_CONTRADICTION;
            strncpy(res.conflict_val, ev->val, sizeof(res.conflict_val) - 1);
            res.conflict_contributor_id = ev->contributor_id;
        }
    }
    return res;
}

#endif
