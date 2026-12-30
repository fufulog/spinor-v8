// Guided Capacity Expansion (D=16/H=1 -> D=32/H=2 -> D=48/H=3, invariant Dh=16)
// testing Trap 1 (freeze), Trap 5 (global cosine), and One-Way Active + Differential-LR Birth
// + rho=0.35 moment melt at both equal-steps and equal-wall-clock against from-scratch D=48.
#include "memory.h"
#include <omp.h>
#include <unistd.h>

enum { LENGTH = 128, BATCH = 16, FIT = 16000, SPARE = 2000, STRIDE = 129 };
static inline void read_port(int t, uint8_t v, float *lg, const float *p) { (void)t; (void)v; (void)lg; (void)p; }
static inline void grad_port(float *g, const float *dz) { (void)g; (void)dz; }

#define main archived_main
#include "core_a.h"
#undef main

static uint8_t *load_spans(const char *split, int *rows) {
    char file[160]; snprintf(file, sizeof file, "runs/v8/data/%s.bin", split);
    size_t n; uint8_t *b = load_file(file, &n);
    assert(n % STRIDE == 0); *rows = (int)(n / STRIDE);
    return b;
}

static void copy_mat_2d(const float *src, float *dst, uint8_t *is_old, size_t dst_off,
                        int O0, int I0, int O1, int I1) {
    for (int o = 0; o < O0; o++)
        for (int i = 0; i < I0; i++) {
            dst[dst_off + (size_t)o * I1 + i] = src[(size_t)o * I0 + i];
            if (is_old) is_old[dst_off + (size_t)o * I1 + i] = 1;
        }
}

// Expand ALayout (D0, H0, F0) -> (D1, H1, F1) with invariant Dh = D0/H0 = D1/H1.
// `oneway_active`:
//   0 = strict passive zero-shock (|Delta L_0| < 1e-6)
//   1 = One-Way Active Channels: O(1) incoming into new heads/FFN/residual channels,
//       ZERO outgoing into old channels & ZERO new emb rows -> 100% O(1) step-1 gradients!
// `melt_rho`: scales pre-existing Adam first/second moments by melt_rho (0.35 = Bessel rho-melt).
static void expand_alayout(const ALayout *m0, const float *p0, const float *mom0, const float *sq0,
                           const ALayout *m1, float *p1, float *mom1, float *sq1,
                           uint8_t *is_old, int oneway_active, float melt_rho, uint64_t seed) {
    assert(m0->Dh == m1->Dh && m0->D < m1->D && m0->H < m1->H && m0->F < m1->F);
    memset(p1, 0, m1->n_params * sizeof(float));
    memset(mom1, 0, m1->n_params * sizeof(float));
    memset(sq1, 0, m1->n_params * sizeof(float));
    memset(is_old, 0, m1->n_params);

    int D0 = m0->D, H0 = m0->H, F0 = m0->F;
    int D1 = m1->D, H1 = m1->H, F1 = m1->F;
    float rms_comp = sqrtf((float)D0 / (float)D1);
    Rng r = {seed};
    float sd = 1.0f / sqrtf(2.0f * (float)D1), sf = 1.0f / sqrtf(2.0f * (float)F1);

    // 1. Embeddings: copy [256][0..D0], leave [256][D0..D1] = 0 (zero logit shock!)
    copy_mat_2d(p0 + m0->emb_r, p1, is_old, m1->emb_r, AVOC, D0, AVOC, D1);
    copy_mat_2d(p0 + m0->emb_i, p1, is_old, m1->emb_i, AVOC, D0, AVOC, D1);
    copy_mat_2d(mom0 + m0->emb_r, mom1, NULL, m1->emb_r, AVOC, D0, AVOC, D1);
    copy_mat_2d(mom0 + m0->emb_i, mom1, NULL, m1->emb_i, AVOC, D0, AVOC, D1);
    copy_mat_2d(sq0 + m0->emb_r, sq1, NULL, m1->emb_r, AVOC, D0, AVOC, D1);
    copy_mat_2d(sq0 + m0->emb_i, sq1, NULL, m1->emb_i, AVOC, D0, AVOC, D1);

    for (int l = 0; l < ANL; l++) {
        // 2. RMSNorm gains: scale old by sqrt(D0/D1) for exact RMS dilution compensation
        for (int d = 0; d < D0; d++) {
            p1[m1->L[l].n1 + d] = p0[m0->L[l].n1 + d] * rms_comp; is_old[m1->L[l].n1 + d] = 1;
            p1[m1->L[l].n2 + d] = p0[m0->L[l].n2 + d] * rms_comp; is_old[m1->L[l].n2 + d] = 1;
            mom1[m1->L[l].n1 + d] = mom0[m0->L[l].n1 + d]; sq1[m1->L[l].n1 + d] = sq0[m0->L[l].n1 + d];
            mom1[m1->L[l].n2 + d] = mom0[m0->L[l].n2 + d]; sq1[m1->L[l].n2 + d] = sq0[m0->L[l].n2 + d];
        }
        for (int d = D0; d < D1; d++) {
            p1[m1->L[l].n1 + d] = 1.0f;
            p1[m1->L[l].n2 + d] = 1.0f;
        }
        // 3. Attention Q/K/V/O
        #define CP2(f, O0, I0, O1, I1) do { \
            copy_mat_2d(p0 + m0->L[l].f, p1, is_old, m1->L[l].f, O0, I0, O1, I1); \
            copy_mat_2d(mom0 + m0->L[l].f, mom1, NULL, m1->L[l].f, O0, I0, O1, I1); \
            copy_mat_2d(sq0 + m0->L[l].f, sq1, NULL, m1->L[l].f, O0, I0, O1, I1); \
        } while (0)
        CP2(wqr, D0, D0, D1, D1); CP2(wqi, D0, D0, D1, D1);
        CP2(wkr, D0, D0, D1, D1); CP2(wki, D0, D0, D1, D1);
        CP2(wvr, D0, D0, D1, D1); CP2(wvi, D0, D0, D1, D1);
        CP2(wor, D0, D0, D1, D1); CP2(woi, D0, D0, D1, D1);
        CP2(w1r, F0, D0, F1, D1); CP2(w1i, F0, D0, F1, D1);
        CP2(w2r, F0, D0, F1, D1); CP2(w2i, F0, D0, F1, D1);
        CP2(w3r, D0, F0, D1, F1); CP2(w3i, D0, F0, D1, F1);
        #undef CP2

        for (int h = 0; h < H0; h++) {
            p1[m1->L[l].loc_gamma + h] = p0[m0->L[l].loc_gamma + h]; is_old[m1->L[l].loc_gamma + h] = 1;
            p1[m1->L[l].loc_beta  + h] = p0[m0->L[l].loc_beta  + h]; is_old[m1->L[l].loc_beta  + h] = 1;
            p1[m1->L[l].loc_sink  + h] = p0[m0->L[l].loc_sink  + h]; is_old[m1->L[l].loc_sink  + h] = 1;
            p1[m1->L[l].loc_gain  + h] = p0[m0->L[l].loc_gain  + h]; is_old[m1->L[l].loc_gain  + h] = 1;
            mom1[m1->L[l].loc_gamma + h] = mom0[m0->L[l].loc_gamma + h]; sq1[m1->L[l].loc_gamma + h] = sq0[m0->L[l].loc_gamma + h];
            mom1[m1->L[l].loc_beta  + h] = mom0[m0->L[l].loc_beta  + h]; sq1[m1->L[l].loc_beta  + h] = sq0[m0->L[l].loc_beta  + h];
            mom1[m1->L[l].loc_sink  + h] = mom0[m0->L[l].loc_sink  + h]; sq1[m1->L[l].loc_sink  + h] = sq0[m0->L[l].loc_sink  + h];
            mom1[m1->L[l].loc_gain  + h] = mom0[m0->L[l].loc_gain  + h]; sq1[m1->L[l].loc_gain  + h] = sq0[m0->L[l].loc_gain  + h];
        }
        for (int h = H0; h < H1; h++) {
            p1[m1->L[l].loc_gamma + h] = -2.0f + 0.8f * h;
            p1[m1->L[l].loc_beta  + h] = 1.0f;
            p1[m1->L[l].loc_sink  + h] = 0.0f;
            p1[m1->L[l].loc_gain  + h] = 0.5f;
        }

        if (oneway_active) {
            // One-Way Active incoming into newborn heads & newborn FFN units (full O(1) amplitude!)
            // Outgoing from newborn -> old (wo[0..D0, D0..D1], w3[0..D0, F0..F1]) stays strictly 0!
            for (int o = D0; o < D1; o++) {
                for (int i = 0; i < D1; i++) {
                    p1[m1->L[l].wqr + o * D1 + i] = sd * rng_n(&r);
                    p1[m1->L[l].wqi + o * D1 + i] = sd * rng_n(&r);
                    p1[m1->L[l].wkr + o * D1 + i] = sd * rng_n(&r);
                    p1[m1->L[l].wki + o * D1 + i] = sd * rng_n(&r);
                    p1[m1->L[l].wvr + o * D1 + i] = sd * rng_n(&r);
                    p1[m1->L[l].wvi + o * D1 + i] = sd * rng_n(&r);
                    // Small incoming projection into new residual channels breaks the emb/residual saddle immediately!
                    p1[m1->L[l].wor + o * D1 + i] = 0.25f * sd * rng_n(&r);
                    p1[m1->L[l].woi + o * D1 + i] = 0.25f * sd * rng_n(&r);
                }
            }
            for (int f = F0; f < F1; f++) {
                for (int i = 0; i < D1; i++) {
                    p1[m1->L[l].w1r + f * D1 + i] = sd * rng_n(&r);
                    p1[m1->L[l].w1i + f * D1 + i] = sd * rng_n(&r);
                    p1[m1->L[l].w2r + f * D1 + i] = sd * rng_n(&r);
                    p1[m1->L[l].w2i + f * D1 + i] = sd * rng_n(&r);
                }
            }
            for (int o = D0; o < D1; o++) {
                for (int f = 0; f < F1; f++) {
                    p1[m1->L[l].w3r + o * F1 + f] = 0.25f * sf * rng_n(&r);
                    p1[m1->L[l].w3i + o * F1 + f] = 0.25f * sf * rng_n(&r);
                }
            }
        }
    }
    for (int d = 0; d < D0; d++) {
        p1[m1->norm_f + d] = p0[m0->norm_f + d] * rms_comp; is_old[m1->norm_f + d] = 1;
        mom1[m1->norm_f + d] = mom0[m0->norm_f + d]; sq1[m1->norm_f + d] = sq0[m0->norm_f + d];
    }
    for (int d = D0; d < D1; d++) p1[m1->norm_f + d] = 1.0f;

    // Bessel-style rho-melt on carried-over optimizer moments (keeps direction, restores plasticity!)
    for (size_t i = 0; i < m1->n_params; i++) {
        if (is_old[i]) { mom1[i] *= melt_rho; sq1[i] *= melt_rho; }
    }
}

static void adamw_diff(float *p, const float *g, float *m, float *v, const uint8_t *is_old,
                       size_t n, float lr_old, float lr_new, int step_old, int step_new, int freeze_old) {
    float b1 = 0.9f, b2 = 0.99f, eps = 1e-8f, wd = 0.01f;
    float bc1_o = 1.0f - powf(b1, (float)step_old), bc2_o = 1.0f - powf(b2, (float)step_old);
    float bc1_n = 1.0f - powf(b1, (float)step_new), bc2_n = 1.0f - powf(b2, (float)step_new);
    for (size_t i = 0; i < n; i++) {
        int old = is_old ? is_old[i] : 1;
        if (old && freeze_old) continue;
        float gi = g[i];
        m[i] = b1 * m[i] + (1.0f - b1) * gi;
        v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
        float mh = m[i] / (old ? bc1_o : bc1_n);
        float vh = v[i] / (old ? bc2_o : bc2_n);
        float lr = old ? lr_old : lr_new;
        p[i] -= lr * (mh / (sqrtf(vh) + eps) + wd * p[i]);
    }
}

static double score_a(const ALayout *m, const float *p, const uint8_t *data, int n, const char *csv_path) {
    double *ls = calloc(n, sizeof(double)); assert(ls);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < n; i++)
        ls[i] = a_seq_fwd_bwd(m, p, NULL, data + (size_t)i * STRIDE, LENGTH, 0, 0);
    FILE *f = fopen(csv_path, "w"); assert(f);
    fputs("window,bpb\n", f);
    double s = 0;
    for (int i = 0; i < n; i++) { fprintf(f, "%d,%.10f\n", i, ls[i]); s += ls[i]; }
    assert(!fclose(f)); free(ls);
    return s / n;
}

static float sched_lr(int step, int total, float peak) {
    int warm = total / 10; if (warm < 40) warm = 40; if (warm > 100) warm = 100;
    if (step <= warm) return peak * (float)step / (float)warm;
    float prog = (float)(step - warm) / (float)(total - warm);
    if (prog > 1.0f) prog = 1.0f;
    return peak * (0.1f + 0.45f * (1.0f + cosf(3.14159265f * prog)));
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    int n_tr, n_val, n_tst;
    uint8_t *tr = load_spans("train", &n_tr); assert(n_tr == FIT + SPARE);
    uint8_t *va = load_spans("val", &n_val);
    uint8_t *te = load_spans("test", &n_tst);

    // 1. Unit gate: verify EXACT 0-shock passive expansion (<1e-5) AND O(1) step-1 newborn grad on One-Way Active!
    {
        ALayout m0 = make_alayout(16, 1, 32), m1 = make_alayout(32, 2, 64), m2 = make_alayout(48, 3, 96);
        float *p0 = calloc(m0.n_params, 4), *z0 = calloc(m0.n_params, 4);
        float *p1 = calloc(m1.n_params, 4), *z1 = calloc(m1.n_params, 4), *g1 = calloc(m1.n_params, 4);
        uint8_t *old1 = calloc(m1.n_params, 1);
        init_aparams(&m0, p0, 123);
        double l_pre = a_seq_fwd_bwd(&m0, p0, NULL, tr, LENGTH, 0, 0);
        // Passive exact zero-shock test
        expand_alayout(&m0, p0, z0, z0, &m1, p1, z1, z1, old1, 0, 0.35f, 456);
        double l_pas = a_seq_fwd_bwd(&m1, p1, g1, tr, LENGTH, 0, 1);
        double gn_pas = 0; for (size_t i = 0; i < m1.n_params; i++) if (!old1[i]) gn_pas += (double)g1[i] * g1[i];
        // One-Way Active test
        expand_alayout(&m0, p0, z0, z0, &m1, p1, z1, z1, old1, 1, 0.35f, 456);
        memset(g1, 0, m1.n_params * 4);
        double l_act = a_seq_fwd_bwd(&m1, p1, g1, tr, LENGTH, 0, 1);
        double gn_act = 0; for (size_t i = 0; i < m1.n_params; i++) if (!old1[i]) gn_act += (double)g1[i] * g1[i];
        printf("UNIT GATE D16->D32: passive_shock=%.3e (new_gnorm=%.4f) | oneway_shock=%.3e (new_gnorm=%.4f)\n",
               fabs(l_pas - l_pre), sqrt(gn_pas), fabs(l_act - l_pre), sqrt(gn_act));
        assert(fabs(l_pas - l_pre) < 1e-5 && sqrt(gn_act) > 0.1);
        free(p0); free(z0); free(p1); free(z1); free(g1); free(old1); (void)m2;
    }

    // Exact matched span order from v8/fit.c (plus SPARE spans for equal-wall-clock extra steps)
    int order[FIT + SPARE];
    for (int t = 0; t < FIT; t++) { int fold = t & 1; order[t] = t / 2 + fold * (FIT / 2); }
    for (int t = 0; t < SPARE; t++) order[FIT + t] = FIT + t;

    int seeds[2] = {42, 137};
    ALayout stages[3] = { make_alayout(16, 1, 32), make_alayout(32, 2, 64), make_alayout(48, 3, 96) };
    size_t max_np = stages[2].n_params;

    const char *arm_names[5] = {
        "scratch_D48",
        "expand_freeze_trap1",
        "expand_global_cos_trap5",
        "expand_difflr_eqsteps",
        "expand_difflr_eqtime"
    };

    for (int si = 0; si < 2; si++) {
        int seed = seeds[si];
        double T_base = 0.0;
        for (int arm = 0; arm < 5; arm++) {
            float *p = calloc(max_np, 4), *g = calloc(max_np, 4), *mom = calloc(max_np, 4), *sq = calloc(max_np, 4);
            uint8_t *is_old = calloc(max_np, 1);
            float *local[BATCH];
            for (int i = 0; i < BATCH; i++) { local[i] = calloc(max_np, 4); assert(local[i]); }

            int st = (arm == 0) ? 2 : 0;
            ALayout cur = stages[st];
            init_aparams(&cur, p, seed);
            memset(is_old, 1, cur.n_params);

            int max_steps = (arm == 4) ? 2200 : 1000;
            int birth_step = 0;
            double t0 = now_s(), shock1 = 0, shock2 = 0;
            int done_steps = 0;

            for (int step = 1; step <= max_steps; step++) {
                // Trigger exact expansions at steps 251 (16->32) and 501 (32->48)
                if (arm > 0 && (step == 251 || step == 501)) {
                    int next_st = (step == 251) ? 1 : 2;
                    ALayout nxt = stages[next_st];
                    double l_before = a_seq_fwd_bwd(&cur, p, NULL, va, LENGTH, 0, 0);
                    float *p2 = calloc(max_np, 4), *m2 = calloc(max_np, 4), *q2 = calloc(max_np, 4);
                    uint8_t *old2 = calloc(max_np, 1);
                    float rho = (arm == 1) ? 1.0f : 0.35f;
                    expand_alayout(&cur, p, mom, sq, &nxt, p2, m2, q2, old2, 1, rho,
                                   (uint64_t)seed * 1009ULL + (uint64_t)step);
                    double l_after = a_seq_fwd_bwd(&nxt, p2, NULL, va, LENGTH, 0, 0);
                    if (step == 251) shock1 = fabs(l_after - l_before);
                    else shock2 = fabs(l_after - l_before);
                    memcpy(p, p2, max_np * 4); memcpy(mom, m2, max_np * 4);
                    memcpy(sq, q2, max_np * 4); memcpy(is_old, old2, max_np);
                    free(p2); free(m2); free(q2); free(old2);
                    cur = nxt; st = next_st; birth_step = step - 1;
                }

                #pragma omp parallel
                {
                    #pragma omp for schedule(dynamic, 1)
                    for (int i = 0; i < BATCH; i++) {
                        int idx = ((step - 1) * BATCH + i) % (FIT + SPARE);
                        int row = order[idx];
                        memset(local[i], 0, cur.n_params * 4);
                        a_seq_fwd_bwd(&cur, p, local[i], tr + (size_t)row * STRIDE, LENGTH, 0, 1);
                    }
                    #pragma omp for schedule(static)
                    for (size_t j = 0; j < cur.n_params; j++) {
                        float s = 0; for (int i = 0; i < BATCH; i++) s += local[i][j];
                        g[j] = s * (1.0f / BATCH);
                    }
                }

                float lr_old = sched_lr(step, 1000, 0.003f);
                float lr_new = lr_old;
                int freeze = (arm == 1 && st > 0);
                int s_new = step - birth_step;
                if (arm == 3 || arm == 4) {
                    // Differential-LR Birth: newborn params get fresh peak cosine LR over remaining horizon!
                    // Pre-existing params get damped 0.5x recalibration LR to co-adapt without overwriting!
                    int rem_h = (arm == 4) ? (st == 1 ? 250 : 900) : (st == 1 ? 250 : 500);
                    if (st == 0) {
                        lr_old = sched_lr(step, 1000, 0.003f);
                        lr_new = lr_old;
                    } else {
                        lr_new = sched_lr(s_new, rem_h, 0.003f);
                        lr_old = 0.50f * sched_lr(s_new, rem_h, 0.003f);
                    }
                }
                adamw_diff(p, g, mom, sq, is_old, cur.n_params, lr_old, lr_new, step, s_new, freeze);
                done_steps = step;
                if (arm == 4 && step >= 1000 && (now_s() - t0) >= T_base) break;
            }
            double elapsed = now_s() - t0;
            if (arm == 0) T_base = elapsed;

            char vcsv[256], tcsv[256];
            snprintf(vcsv, sizeof vcsv, "runs/v8/metrics/ge_%s_%d.val.csv", arm_names[arm], seed);
            snprintf(tcsv, sizeof tcsv, "runs/v8/metrics/ge_%s_%d.test.csv", arm_names[arm], seed);
            double vb = score_a(&cur, p, va, n_val, vcsv);
            double tb = score_a(&cur, p, te, n_tst, tcsv);
            printf("RESULT %-24s s=%-3d steps=%4d wall=%5.2fs (%.2fx) shocks=%.3e/%.3e val=%.6f test=%.6f\n",
                   arm_names[arm], seed, done_steps, elapsed, elapsed / T_base, shock1, shock2, vb, tb);

            for (int i = 0; i < BATCH; i++) free(local[i]);
            free(p); free(g); free(mom); free(sq); free(is_old);
        }
    }
    free(tr); free(va); free(te);
    return 0;
}
