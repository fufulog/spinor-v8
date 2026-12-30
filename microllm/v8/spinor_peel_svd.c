/* Rung 1 Analytic Distillation Tool (CPU, pure C, pthreads):
 * Exact Complex Hermitian SVD + Unitary/LLG Skew-Hermitian Decomposition +
 * Layer-to-Layer Continuous-ODE Continuity + Cross-Checkpoint Delta-SVD
 * for Spinor-V8-12L-27M checkpoints (v8_12l_d256_f896_ng65k).
 *
 * Build: ftlc -O3 -o runs/v8/build/spinor_peel_svd v8/spinor_peel_svd.c -lm -lpthread
 * Usage:
 *   ./runs/v8/build/spinor_peel_svd <ckpt.bin>
 *   ./runs/v8/build/spinor_peel_svd <ckptA.bin> <ckptB.bin>   (also runs Delta-SVD)
 */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    V8_D = 256,
    V8_H = 8,
    V8_HD = 32,
    V8_F = 896,
    V8_L = 12,
    V8_NG = 65536,
    V8_NGD = 32,
    V8_MAGIC = 0x53504E31u
};

typedef struct {
    size_t norm1, norm2, conv_r, conv_i;
    size_t bilin_ar, bilin_ai, bilin_br, bilin_bi;
    size_t wqr, wkr, wvr, wor, wqi, wki, wvi, woi;
    size_t head_norm, raw_gamma, omega, eta;
    size_t ctrl_w, ctrl_wi, ctrl_b;
    size_t ema_zr, ema_zi, ema_alpha, ema_beta, ema_gain;
    size_t geo_pole, geo_gamma, vlam;
    size_t q_sharp, k_sharp;
    size_t loc_omega, loc_beta, loc_gamma, loc_gain, loc_sink;
    size_t loc_dg_wr, loc_dg_wi, loc_dg_b;
    size_t dirac_m, dirac_f;
    size_t fconv_r, fconv_i, fkerr_ar, fkerr_ai, fkerr_br, fkerr_bi;
    size_t kshift_r, kshift_i;
    size_t w1r, w2r, w3r, w1i, w2i, w3i, gate_b;
} LayerOff;

typedef struct {
    size_t emb_r, emb_i;
    size_t ng_tab_r, ng_tab_i, wngr, wngi, ng_bias, ng_wr, ng_wi;
    size_t wng1r, wng1i, ng1_bias, wngor, wngoi, ngo_bias;
    size_t depth_ar, depth_ai, norm_f;
    LayerOff layer[V8_L];
    size_t ridge_log_lam, ridge_alpha, ridge_A0r, ridge_A0i;
    size_t total;
} V8Off;

static size_t bump(size_t *cur, size_t n) {
    size_t o = *cur;
    *cur += n;
    return o;
}

static V8Off build_v8_off(void) {
    V8Off o;
    memset(&o, 0, sizeof(o));
    size_t c = 0;
    const size_t D = V8_D, H = V8_H, F = V8_F, L = V8_L, ng = V8_NG, ngd = V8_NGD;
    const size_t hd = 32, EMA_M = 8, P = 16, HP = H * P;
    o.emb_r = bump(&c, 256 * D); o.emb_i = bump(&c, 256 * D);
    o.ng_tab_r = bump(&c, ng * ngd); o.ng_tab_i = bump(&c, ng * ngd);
    o.wngr = bump(&c, D * ngd); o.wngi = bump(&c, D * ngd); o.ng_bias = bump(&c, 1);
    o.ng_wr = bump(&c, 7); o.ng_wi = bump(&c, 7);
    o.wng1r = bump(&c, D * ngd); o.wng1i = bump(&c, D * ngd); o.ng1_bias = bump(&c, 1);
    o.wngor = bump(&c, D * ngd); o.wngoi = bump(&c, D * ngd); o.ngo_bias = bump(&c, 1);
    o.depth_ar = bump(&c, L + 1); o.depth_ai = bump(&c, L + 1);
    o.norm_f = bump(&c, D);
    for (size_t l = 0; l < L; l++) {
        LayerOff *lo = &o.layer[l];
        lo->norm1 = bump(&c, D); lo->norm2 = bump(&c, D);
        lo->conv_r = bump(&c, D * 8); lo->conv_i = bump(&c, D * 8);
        lo->bilin_ar = bump(&c, D); lo->bilin_ai = bump(&c, D);
        lo->bilin_br = bump(&c, D); lo->bilin_bi = bump(&c, D);
        lo->wqr = bump(&c, D * D); lo->wkr = bump(&c, D * D);
        lo->wvr = bump(&c, D * D); lo->wor = bump(&c, D * D);
        lo->wqi = bump(&c, D * D); lo->wki = bump(&c, D * D);
        lo->wvi = bump(&c, D * D); lo->woi = bump(&c, D * D);
        lo->head_norm = bump(&c, D);
        lo->raw_gamma = bump(&c, HP); lo->omega = bump(&c, HP * 3); lo->eta = bump(&c, HP * 3);
        lo->ctrl_w = bump(&c, H * D); lo->ctrl_wi = bump(&c, H * D); lo->ctrl_b = bump(&c, H);
        lo->ema_zr = bump(&c, H * EMA_M * hd); lo->ema_zi = bump(&c, H * EMA_M * hd);
        lo->ema_alpha = bump(&c, H * EMA_M); lo->ema_beta = bump(&c, H); lo->ema_gain = bump(&c, H);
        lo->geo_pole = bump(&c, H * 2 * hd); lo->geo_gamma = bump(&c, H);
        if (l >= 1) lo->vlam = bump(&c, 1);
        lo->q_sharp = bump(&c, H); lo->k_sharp = bump(&c, H);
        lo->loc_omega = bump(&c, H * 32); lo->loc_beta = bump(&c, H);
        lo->loc_gamma = bump(&c, H); lo->loc_gain = bump(&c, H); lo->loc_sink = bump(&c, H);
        lo->loc_dg_wr = bump(&c, H * D); lo->loc_dg_wi = bump(&c, H * D); lo->loc_dg_b = bump(&c, H);
        lo->dirac_m = bump(&c, 12); lo->dirac_f = bump(&c, 12);
        lo->fconv_r = bump(&c, D * 4); lo->fconv_i = bump(&c, D * 4);
        lo->fkerr_ar = bump(&c, D); lo->fkerr_ai = bump(&c, D);
        lo->fkerr_br = bump(&c, D); lo->fkerr_bi = bump(&c, D);
        lo->kshift_r = bump(&c, 3 * D); lo->kshift_i = bump(&c, 3 * D);
        lo->w1r = bump(&c, F * D); lo->w2r = bump(&c, F * D); lo->w3r = bump(&c, D * F);
        lo->w1i = bump(&c, F * D); lo->w2i = bump(&c, F * D); lo->w3i = bump(&c, D * F);
        lo->gate_b = bump(&c, F);
    }
    o.ridge_log_lam = bump(&c, H); o.ridge_alpha = bump(&c, H);
    o.ridge_A0r = bump(&c, H * 1024); o.ridge_A0i = bump(&c, H * 1024);
    o.total = c;
    return o;
}

static float *load_ckpt(const char *path, size_t expected_np) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); return NULL; }
    uint32_t hdr[4] = {0, 0, 0, 0};
    uint64_t np = 0;
    if (fread(hdr, sizeof(uint32_t), 4, f) != 4 || fread(&np, sizeof(uint64_t), 1, f) != 1) {
        fprintf(stderr, "ERROR: short header in %s\n", path);
        (void)fclose(f);
        return NULL;
    }
    if (hdr[0] != V8_MAGIC || (size_t)np != expected_np) {
        fprintf(stderr, "ERROR: magic=0x%x np=%llu expected=%zu in %s\n",
                hdr[0], (unsigned long long)np, expected_np, path);
        (void)fclose(f);
        return NULL;
    }
    float *w = (float *)malloc(expected_np * sizeof(float));
    if (!w) { (void)fclose(f); return NULL; }
    if (fread(w, sizeof(float), expected_np, f) != expected_np) {
        fprintf(stderr, "ERROR: short body in %s\n", path);
        free(w);
        (void)fclose(f);
        return NULL;
    }
    if (fclose(f) != 0) { free(w); return NULL; }
    return w;
}

static double softplus_d(double x) {
    if (x > 20.0) return x;
    if (x < -20.0) return exp(x);
    return log1p(exp(x));
}

typedef struct {
    double s1, smin, frob;
    double pr_s1;      /* (sum s)^2 / sum s^2 */
    double erank;      /* exp(H(s^2 / sum s^2)) */
    double e8, e16, e32, e64;
    double skew_frac;  /* ||W - W^H||_F^2 / (4 ||W||_F^2) for square W, else -1 */
} SvdStats;

static int cmp_desc(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? 1 : ((x > y) ? -1 : 0);
}

/* Exact singular values of complex matrix W = Wr + i Wi (m x n, m >= n) via
 * Hermitian Gram G = W^H W (n x n) and cyclic complex Jacobi eigendecomposition. */
static SvdStats complex_svd_stats(const float *wr, const float *wi, int m, int n, int transpose) {
    int rows = transpose ? n : m;
    int cols = transpose ? m : n;
    /* Ensure rows >= cols so Gram matrix is cols x cols (min dim <= 256). */
    int N = cols;
    double *gr = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
    double *gi = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
    SvdStats st;
    memset(&st, 0, sizeof(st));
    if (!gr || !gi) { free(gr); free(gi); return st; }

    double frob2 = 0.0;
    for (int r = 0; r < rows; r++) {
        for (int j = 0; j < N; j++) {
            size_t idx_j = transpose ? ((size_t)j * (size_t)m + (size_t)r)
                                     : ((size_t)r * (size_t)n + (size_t)j);
            double ar = (double)wr[idx_j];
            double ai = (double)wi[idx_j];
            frob2 += ar * ar + ai * ai;
            for (int k = j; k < N; k++) {
                size_t idx_k = transpose ? ((size_t)k * (size_t)m + (size_t)r)
                                         : ((size_t)r * (size_t)n + (size_t)k);
                double br = (double)wr[idx_k];
                double bi = (double)wi[idx_k];
                /* conj(a) * b = (ar - i ai)(br + i bi) = (ar*br + ai*bi) + i(ar*bi - ai*br) */
                gr[(size_t)j * N + k] += ar * br + ai * bi;
                gi[(size_t)j * N + k] += ar * bi - ai * br;
            }
        }
    }
    for (int j = 0; j < N; j++) {
        gi[(size_t)j * N + j] = 0.0;
        for (int k = j + 1; k < N; k++) {
            gr[(size_t)k * N + j] = gr[(size_t)j * N + k];
            gi[(size_t)k * N + j] = -gi[(size_t)j * N + k];
        }
    }

    if (m == n && !transpose && frob2 > 1e-20) {
        double skew2 = 0.0;
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < N; k++) {
                /* (W - W^H)_{jk} = (Wr[j,k] - Wr[k,j]) + i (Wi[j,k] + Wi[k,j]) */
                double dr = (double)wr[(size_t)j * N + k] - (double)wr[(size_t)k * N + j];
                double di = (double)wi[(size_t)j * N + k] + (double)wi[(size_t)k * N + j];
                skew2 += 0.25 * (dr * dr + di * di);
            }
        }
        st.skew_frac = skew2 / frob2;
    } else {
        st.skew_frac = -1.0;
    }

    /* Cyclic complex Hermitian Jacobi (converges quadratically in <= 12 sweeps) */
    const double eps = 1e-12 * (frob2 / (double)N + 1e-30);
    for (int sweep = 0; sweep < 20; sweep++) {
        double off2 = 0.0;
        for (int p = 0; p < N - 1; p++) {
            for (int q = p + 1; q < N; q++) {
                double br = gr[(size_t)p * N + q];
                double bi = gi[(size_t)p * N + q];
                double r2 = br * br + bi * bi;
                off2 += 2.0 * r2;
                if (r2 <= eps) continue;
                double r = sqrt(r2);
                double er = br / r, ei = bi / r;
                double a = gr[(size_t)p * N + p];
                double d = gr[(size_t)q * N + q];
                double tau = (d - a) / (2.0 * r);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                gr[(size_t)p * N + p] = a - t * r;
                gr[(size_t)q * N + q] = d + t * r;
                gr[(size_t)p * N + q] = 0.0;
                gi[(size_t)p * N + q] = 0.0;
                gr[(size_t)q * N + p] = 0.0;
                gi[(size_t)q * N + p] = 0.0;
                for (int k = 0; k < N; k++) {
                    if (k == p || k == q) continue;
                    double kpr = gr[(size_t)k * N + p], kpi = gi[(size_t)k * N + p];
                    double kqr = gr[(size_t)k * N + q], kqi = gi[(size_t)k * N + q];
                    /* e_conj * g_kq = (er - i ei)(kqr + i kqi) */
                    double ecr = er * kqr + ei * kqi;
                    double eci = er * kqi - ei * kqr;
                    /* e * g_kp = (er + i ei)(kpr + i kpi) */
                    double epr = er * kpr - ei * kpi;
                    double epi = er * kpi + ei * kpr;
                    double npr = c * kpr - s * ecr;
                    double npi = c * kpi - s * eci;
                    double nqr = s * epr + c * kqr;
                    double nqi = s * epi + c * kqi;
                    gr[(size_t)k * N + p] = npr; gi[(size_t)k * N + p] = npi;
                    gr[(size_t)p * N + k] = npr; gi[(size_t)p * N + k] = -npi;
                    gr[(size_t)k * N + q] = nqr; gi[(size_t)k * N + q] = nqi;
                    gr[(size_t)q * N + k] = nqr; gi[(size_t)q * N + k] = -nqi;
                }
            }
        }
        if (off2 <= 1e-18 * (frob2 * frob2 + 1e-30)) break;
    }

    double *sv = (double *)malloc((size_t)N * sizeof(double));
    if (!sv) { free(gr); free(gi); return st; }
    double eig_sum = 0.0;
    for (int i = 0; i < N; i++) {
        double v = gr[(size_t)i * N + i];
        if (v < 0.0) v = 0.0;
        eig_sum += v;
        sv[i] = sqrt(v);
    }
    if (frob2 > 1e-12) {
        double rel = fabs(eig_sum - frob2) / frob2;
        if (rel > 1e-3) {
            fprintf(stderr, "WARN: Jacobi trace err %.3e (eig=%.4f frob2=%.4f)\n", rel, eig_sum, frob2);
        }
    }
    qsort(sv, (size_t)N, sizeof(double), cmp_desc);
    st.s1 = sv[0];
    st.smin = sv[N - 1];
    st.frob = sqrt(frob2);
    double s_sum = 0.0, s2_sum = 0.0, ent = 0.0;
    for (int i = 0; i < N; i++) {
        s_sum += sv[i];
        s2_sum += sv[i] * sv[i];
    }
    st.pr_s1 = (s2_sum > 1e-30) ? (s_sum * s_sum / s2_sum) : 0.0;
    double cum = 0.0;
    for (int i = 0; i < N; i++) {
        double p = (s2_sum > 1e-30) ? (sv[i] * sv[i] / s2_sum) : 0.0;
        if (p > 1e-15) ent -= p * log(p);
        cum += p;
        if (i == 7) st.e8 = cum;
        if (i == 15) st.e16 = cum;
        if (i == 31) st.e32 = cum;
        if (i == 63) st.e64 = cum;
    }
    st.erank = exp(ent);
    free(sv);
    free(gr);
    free(gi);
    return st;
}

typedef struct {
    const float *w;
    const V8Off *off;
    int l;
    SvdStats wq, wk, wv, wo, w1, w2, w3;
    double llg_ratio_mean, llg_ratio_max, eta_max, gamma_min;
    double kerr_rms, bilin_rms, dirac_m_angle, dirac_f_angle;
} LayerJob;

static void *run_layer_job(void *arg) {
    LayerJob *j = (LayerJob *)arg;
    const LayerOff *lo = &j->off->layer[j->l];
    const float *w = j->w;
    j->wq = complex_svd_stats(w + lo->wqr, w + lo->wqi, V8_D, V8_D, 0);
    j->wk = complex_svd_stats(w + lo->wkr, w + lo->wki, V8_D, V8_D, 0);
    j->wv = complex_svd_stats(w + lo->wvr, w + lo->wvi, V8_D, V8_D, 0);
    j->wo = complex_svd_stats(w + lo->wor, w + lo->woi, V8_D, V8_D, 0);
    j->w1 = complex_svd_stats(w + lo->w1r, w + lo->w1i, V8_F, V8_D, 0);
    j->w2 = complex_svd_stats(w + lo->w2r, w + lo->w2i, V8_F, V8_D, 0);
    j->w3 = complex_svd_stats(w + lo->w3r, w + lo->w3i, V8_D, V8_F, 1);

    /* Ortho LLG precession/damping audit */
    int HP = V8_H * 16;
    double r_sum = 0.0, r_max = 0.0, e_max = 0.0, g_min = 1e9;
    for (int p = 0; p < HP; p++) {
        double g = softplus_d((double)w[lo->raw_gamma + p]);
        if (g < g_min) g_min = g;
        double om = sqrt((double)w[lo->omega + p * 3] * w[lo->omega + p * 3] +
                         (double)w[lo->omega + p * 3 + 1] * w[lo->omega + p * 3 + 1] +
                         (double)w[lo->omega + p * 3 + 2] * w[lo->omega + p * 3 + 2]);
        double et = sqrt((double)w[lo->eta + p * 3] * w[lo->eta + p * 3] +
                         (double)w[lo->eta + p * 3 + 1] * w[lo->eta + p * 3 + 1] +
                         (double)w[lo->eta + p * 3 + 2] * w[lo->eta + p * 3 + 2]);
        if (et > e_max) e_max = et;
        double rat = om / (g + 1e-6);
        r_sum += rat;
        if (rat > r_max) r_max = rat;
    }
    j->llg_ratio_mean = r_sum / (double)HP;
    j->llg_ratio_max = r_max;
    j->eta_max = e_max;
    j->gamma_min = g_min;

    /* Ginzburg-Landau Kerr & Bilinear coupling RMS */
    double ks = 0.0, bs = 0.0;
    for (int d = 0; d < V8_D; d++) {
        double a = w[lo->fkerr_ar + d], ai = w[lo->fkerr_ai + d];
        double b = w[lo->fkerr_br + d], bi = w[lo->fkerr_bi + d];
        ks += a * a + ai * ai + b * b + bi * bi;
        double ba = w[lo->bilin_ar + d], bai = w[lo->bilin_ai + d];
        double bb = w[lo->bilin_br + d], bbi = w[lo->bilin_bi + d];
        bs += ba * ba + bai * bai + bb * bb + bbi * bbi;
    }
    j->kerr_rms = sqrt(ks / (4.0 * V8_D));
    j->bilin_rms = sqrt(bs / (4.0 * V8_D));
    j->dirac_m_angle = fabs((double)w[lo->dirac_m + 4]);
    j->dirac_f_angle = fabs((double)w[lo->dirac_f + 4]);
    return NULL;
}

static double complex_cos(const float *ar, const float *ai, const float *br, const float *bi, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)ar[i] * br[i] + (double)ai[i] * bi[i];
        na += (double)ar[i] * ar[i] + (double)ai[i] * ai[i];
        nb += (double)br[i] * br[i] + (double)bi[i] * bi[i];
    }
    return (na > 1e-30 && nb > 1e-30) ? (dot / sqrt(na * nb)) : 0.0;
}

static void audit_one(const char *label, const float *w, const V8Off *off) {
    LayerJob jobs[V8_L];
    pthread_t th[V8_L];
    for (int l = 0; l < V8_L; l++) {
        memset(&jobs[l], 0, sizeof(jobs[l]));
        jobs[l].w = w; jobs[l].off = off; jobs[l].l = l;
        if (pthread_create(&th[l], NULL, run_layer_job, &jobs[l]) != 0) {
            run_layer_job(&jobs[l]);
        }
    }
    for (int l = 0; l < V8_L; l++) pthread_join(th[l], NULL);

    printf("\n=== RUNG-1 SPINOR-PEEL SVD & PHYSICS AUDIT: %s ===\n", label);
    printf("L  | Wq(eRk/e32/skw)   | Wk(eRk/e32/skw)   | Wv(eRk/e32/skw)   | Wo(eRk/e32/skw)   | W1/W3 eRk   | LLG(om/g) | Kerr  | Bilin | Dmix\n");
    double mean_wq = 0, mean_wk = 0, mean_wv = 0, mean_wo = 0, mean_w1 = 0, mean_w3 = 0;
    double mean_skw = 0;
    for (int l = 0; l < V8_L; l++) {
        LayerJob *j = &jobs[l];
        printf("%2d | %5.1f/%4.0f%%/%4.2f | %5.1f/%4.0f%%/%4.2f | %5.1f/%4.0f%%/%4.2f | %5.1f/%4.0f%%/%4.2f | %5.1f/%5.1f | %5.2f(%4.1f)| %.3f | %.3f | %.2f/%.2f\n",
               l,
               j->wq.erank, 100.0 * j->wq.e32, j->wq.skew_frac,
               j->wk.erank, 100.0 * j->wk.e32, j->wk.skew_frac,
               j->wv.erank, 100.0 * j->wv.e32, j->wv.skew_frac,
               j->wo.erank, 100.0 * j->wo.e32, j->wo.skew_frac,
               j->w1.erank, j->w3.erank,
               j->llg_ratio_mean, j->llg_ratio_max,
               j->kerr_rms, j->bilin_rms,
               j->dirac_m_angle, j->dirac_f_angle);
        mean_wq += j->wq.erank; mean_wk += j->wk.erank;
        mean_wv += j->wv.erank; mean_wo += j->wo.erank;
        mean_w1 += j->w1.erank; mean_w3 += j->w3.erank;
        mean_skw += 0.25 * (j->wq.skew_frac + j->wk.skew_frac + j->wv.skew_frac + j->wo.skew_frac);
    }
    printf("AVG| eRank/256: Wq=%.1f Wk=%.1f Wv=%.1f Wo=%.1f W1=%.1f W3=%.1f | Mean Skew-Hermitian=%.3f (0.50=random, 1.0=pure LLG)\n",
           mean_wq / V8_L, mean_wk / V8_L, mean_wv / V8_L, mean_wo / V8_L,
           mean_w1 / V8_L, mean_w3 / V8_L, mean_skw / V8_L);

    printf("\n--- Layer-to-Layer Continuity cos(W_l, W_{l+1}) (Continuous-ODE smoothness check) ---\n");
    printf("Edge  | cos(Wq)  cos(Wk)  cos(Wv)  cos(Wo)  cos(conv8) cos(fconv4) cos(W1)\n");
    for (int l = 0; l < V8_L - 1; l++) {
        const LayerOff *a = &off->layer[l], *b = &off->layer[l + 1];
        printf("L%02d-%02d| %+7.4f  %+7.4f  %+7.4f  %+7.4f   %+7.4f    %+7.4f   %+7.4f\n",
               l, l + 1,
               complex_cos(w + a->wqr, w + a->wqi, w + b->wqr, w + b->wqi, V8_D * V8_D),
               complex_cos(w + a->wkr, w + a->wki, w + b->wkr, w + b->wki, V8_D * V8_D),
               complex_cos(w + a->wvr, w + a->wvi, w + b->wvr, w + b->wvi, V8_D * V8_D),
               complex_cos(w + a->wor, w + a->woi, w + b->wor, w + b->woi, V8_D * V8_D),
               complex_cos(w + a->conv_r, w + a->conv_i, w + b->conv_r, w + b->conv_i, V8_D * 8),
               complex_cos(w + a->fconv_r, w + a->fconv_i, w + b->fconv_r, w + b->fconv_i, V8_D * 4),
               complex_cos(w + a->w1r, w + a->w1i, w + b->w1r, w + b->w1i, (size_t)V8_F * V8_D));
    }
}

typedef struct {
    const float *wa, *wb;
    const V8Off *off;
    int l;
    SvdStats dwq, dwk, dwv, dwo, dw1, dw3;
    double rel_q, rel_k, rel_v, rel_o, rel_1, rel_3;
} DeltaJob;

static void diff_buf(float *dr, float *di, const float *ar, const float *ai,
                     const float *br, const float *bi, size_t n, double *rel_out) {
    double d2 = 0.0, a2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        dr[i] = br[i] - ar[i];
        di[i] = bi[i] - ai[i];
        d2 += (double)dr[i] * dr[i] + (double)di[i] * di[i];
        a2 += (double)ar[i] * ar[i] + (double)ai[i] * ai[i];
    }
    *rel_out = (a2 > 1e-30) ? sqrt(d2 / a2) : 0.0;
}

static void *run_delta_job(void *arg) {
    DeltaJob *j = (DeltaJob *)arg;
    const LayerOff *lo = &j->off->layer[j->l];
    size_t maxn = (size_t)V8_F * (size_t)V8_D;
    float *dr = (float *)malloc(maxn * sizeof(float));
    float *di = (float *)malloc(maxn * sizeof(float));
    if (!dr || !di) { free(dr); free(di); return NULL; }

    diff_buf(dr, di, j->wa + lo->wqr, j->wa + lo->wqi, j->wb + lo->wqr, j->wb + lo->wqi, V8_D * V8_D, &j->rel_q);
    j->dwq = complex_svd_stats(dr, di, V8_D, V8_D, 0);
    diff_buf(dr, di, j->wa + lo->wkr, j->wa + lo->wki, j->wb + lo->wkr, j->wb + lo->wki, V8_D * V8_D, &j->rel_k);
    j->dwk = complex_svd_stats(dr, di, V8_D, V8_D, 0);
    diff_buf(dr, di, j->wa + lo->wvr, j->wa + lo->wvi, j->wb + lo->wvr, j->wb + lo->wvi, V8_D * V8_D, &j->rel_v);
    j->dwv = complex_svd_stats(dr, di, V8_D, V8_D, 0);
    diff_buf(dr, di, j->wa + lo->wor, j->wa + lo->woi, j->wb + lo->wor, j->wb + lo->woi, V8_D * V8_D, &j->rel_o);
    j->dwo = complex_svd_stats(dr, di, V8_D, V8_D, 0);
    diff_buf(dr, di, j->wa + lo->w1r, j->wa + lo->w1i, j->wb + lo->w1r, j->wb + lo->w1i, maxn, &j->rel_1);
    j->dw1 = complex_svd_stats(dr, di, V8_F, V8_D, 0);
    diff_buf(dr, di, j->wa + lo->w3r, j->wa + lo->w3i, j->wb + lo->w3r, j->wb + lo->w3i, maxn, &j->rel_3);
    j->dw3 = complex_svd_stats(dr, di, V8_D, V8_F, 1);

    free(dr); free(di);
    return NULL;
}

static void audit_delta(const char *la, const char *lb, const float *wa, const float *wb, const V8Off *off) {
    DeltaJob jobs[V8_L];
    pthread_t th[V8_L];
    for (int l = 0; l < V8_L; l++) {
        memset(&jobs[l], 0, sizeof(jobs[l]));
        jobs[l].wa = wa; jobs[l].wb = wb; jobs[l].off = off; jobs[l].l = l;
        if (pthread_create(&th[l], NULL, run_delta_job, &jobs[l]) != 0) run_delta_job(&jobs[l]);
    }
    for (int l = 0; l < V8_L; l++) pthread_join(th[l], NULL);

    printf("\n=== DELTA-SVD (dW = B - A): %s  -->  %s ===\n", la, lb);
    printf("L  | dWq(rel%%/eRk/e16)  | dWk(rel%%/eRk/e16)  | dWv(rel%%/eRk/e16)  | dWo(rel%%/eRk/e16)  | dW1(rel%%/eRk) | dW3(rel%%/eRk)\n");
    double m_q = 0, m_k = 0, m_v = 0, m_o = 0, m_1 = 0, m_3 = 0;
    for (int l = 0; l < V8_L; l++) {
        DeltaJob *j = &jobs[l];
        printf("%2d | %4.1f%%/%5.1f/%3.0f%% | %4.1f%%/%5.1f/%3.0f%% | %4.1f%%/%5.1f/%3.0f%% | %4.1f%%/%5.1f/%3.0f%% | %4.1f%%/%5.1f   | %4.1f%%/%5.1f\n",
               l,
               100 * j->rel_q, j->dwq.erank, 100 * j->dwq.e16,
               100 * j->rel_k, j->dwk.erank, 100 * j->dwk.e16,
               100 * j->rel_v, j->dwv.erank, 100 * j->dwv.e16,
               100 * j->rel_o, j->dwo.erank, 100 * j->dwo.e16,
               100 * j->rel_1, j->dw1.erank,
               100 * j->rel_3, j->dw3.erank);
        m_q += j->dwq.erank; m_k += j->dwk.erank; m_v += j->dwv.erank;
        m_o += j->dwo.erank; m_1 += j->dw1.erank; m_3 += j->dw3.erank;
    }
    printf("AVG| Delta eRank/256: dWq=%.1f dWk=%.1f dWv=%.1f dWo=%.1f dW1=%.1f dW3=%.1f\n",
           m_q / V8_L, m_k / V8_L, m_v / V8_L, m_o / V8_L, m_1 / V8_L, m_3 / V8_L);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <ckptA.bin> [ckptB.bin]\n", argv[0]);
        return 1;
    }
    V8Off off = build_v8_off();
    float *wa = load_ckpt(argv[1], off.total);
    if (!wa) return 1;
    audit_one(argv[1], wa, &off);
    if (argc >= 3) {
        float *wb = load_ckpt(argv[2], off.total);
        if (!wb) { free(wa); return 1; }
        audit_one(argv[2], wb, &off);
        audit_delta(argv[1], argv[2], wa, wb, &off);
        free(wb);
    }
    free(wa);
    return 0;
}
