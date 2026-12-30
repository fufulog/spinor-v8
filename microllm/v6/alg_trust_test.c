// Pure-CPU verification of Zero-Parameter Sandwich Empirical-Bayes Stein
// Shard Trust Gating + exact Dual Woodbury shrinkage/fusion.
// Compile & run with: ftlc run v6/alg_trust_test.c
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { double r, i; } C64;
static inline C64 c_add(C64 a, C64 b) { return (C64){a.r + b.r, a.i + b.i}; }
static inline C64 c_sub(C64 a, C64 b) { return (C64){a.r - b.r, a.i - b.i}; }
static inline C64 c_mul(C64 a, C64 b) { return (C64){a.r*b.r - a.i*b.i, a.r*b.i + a.i*b.r}; }
static inline C64 c_conj(C64 a) { return (C64){a.r, -a.i}; }
static inline C64 c_scale(C64 a, double s) { return (C64){a.r*s, a.i*s}; }
static inline double c_abs2(C64 a) { return a.r*a.r + a.i*a.i; }

static uint64_t rng_s = 0x9e3779b97f4a7c15ULL;
static double randn(void) {
    rng_s ^= rng_s >> 12; rng_s ^= rng_s << 25; rng_s ^= rng_s >> 27;
    double u1 = ((rng_s * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
    rng_s ^= rng_s >> 12; rng_s ^= rng_s << 25; rng_s ^= rng_s >> 27;
    double u2 = ((rng_s * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

enum { D = 32 };
typedef struct { C64 P[D][D], A[D][D]; } HeadState;

static void init_head(HeadState *s, double lam, const C64 A0[D][D]) {
    memset(s, 0, sizeof *s);
    for (int i = 0; i < D; i++) {
        s->P[i][i] = (C64){1.0 / lam, 0.0};
        for (int j = 0; j < D; j++) s->A[i][j] = A0[i][j];
    }
}

static void rls_pred(const HeadState *s, const C64 p[D], C64 out[D]) {
    for (int i = 0; i < D; i++) {
        C64 z = {0, 0};
        for (int j = 0; j < D; j++) z = c_add(z, c_mul(s->A[i][j], p[j]));
        out[i] = z;
    }
}

static void rls_update(HeadState *s, const C64 p[D], const C64 v[D]) {
    C64 u[D], ap[D];
    double d = 1.0;
    for (int i = 0; i < D; i++) {
        C64 zu = {0, 0}, za = {0, 0};
        for (int j = 0; j < D; j++) {
            zu = c_add(zu, c_mul(s->P[i][j], p[j]));
            za = c_add(za, c_mul(s->A[i][j], p[j]));
        }
        u[i] = zu; ap[i] = za;
        d += p[i].r * zu.r + p[i].i * zu.i;
    }
    double inv = 1.0 / d;
    for (int i = 0; i < D; i++) {
        C64 err = c_sub(v[i], ap[i]);
        for (int j = 0; j < D; j++) {
            C64 uj = c_conj(u[j]);
            s->P[i][j] = c_sub(s->P[i][j], c_scale(c_mul(u[i], uj), inv));
            s->A[i][j] = c_add(s->A[i][j], c_scale(c_mul(err, uj), inv));
        }
    }
}

typedef struct {
    double S, Q, SS, SQ, QQ;
    int n;
} SteinGate;

static void gate_obs(SteinGate *g, const C64 v[D], const C64 v_cur[D], const C64 v_shd[D]) {
    double s = 0.0, q = 0.0;
    for (int i = 0; i < D; i++) {
        C64 e = c_sub(v[i], v_cur[i]);
        C64 d = c_sub(v_shd[i], v_cur[i]);
        s += e.r * d.r + e.i * d.i;
        q += c_abs2(d);
    }
    g->S += s; g->Q += q;
    g->SS += s * s; g->SQ += s * q; g->QQ += q * q;
    g->n++;
}

static double gate_weight(const SteinGate *g) {
    if (g->n < 4 || g->Q <= 1e-18 || g->S <= 0.0) return 0.0;
    double w_hat = g->S / g->Q;
    double resid_ss = g->SS - 2.0 * w_hat * g->SQ + w_hat * w_hat * g->QQ;
    if (resid_ss < 0.0) resid_ss = 0.0;
    // Small-sample dof factor n/(n-1)
    double var_w = (resid_ss * ((double)g->n / (double)(g->n - 1))) / (g->Q * g->Q);
    double shrink = 1.0 - var_w / (w_hat * w_hat);
    if (shrink <= 0.0) return 0.0;
    double w = w_hat * shrink;
    return w > 1.0 ? 1.0 : w;
}

static void gen_unit_key(C64 p[D]) {
    double n2 = 0.0;
    for (int i = 0; i < D; i++) {
        p[i] = (C64){randn(), randn()};
        n2 += c_abs2(p[i]);
    }
    double inv = 1.0 / sqrt(n2);
    for (int i = 0; i < D; i++) p[i] = c_scale(p[i], inv);
}

static void run_case(const char *label, double rho_match, double sigma_noise, double lam) {
    // True static prior A0 + file-specific delta_true; shard delta = rho*delta_true + sqrt(1-rho^2)*delta_orth
    C64 A0[D][D], dTrue[D][D], dShd[D][D];
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) {
            A0[i][j] = (C64){0.12 * randn(), 0.12 * randn()};
            C64 a = {0.25 * randn(), 0.25 * randn()};
            C64 b = {0.25 * randn(), 0.25 * randn()};
            dTrue[i][j] = a;
            dShd[i][j] = c_add(c_scale(a, rho_match), c_scale(b, sqrt(1.0 - rho_match * rho_match)));
        }
    // Compile candidate shard from 512 transitions of shard distribution
    HeadState shard;
    init_head(&shard, lam, A0);
    for (int t = 0; t < 512; t++) {
        C64 p[D], v[D]; gen_unit_key(p);
        for (int i = 0; i < D; i++) {
            C64 z = {sigma_noise * randn(), sigma_noise * randn()};
            for (int j = 0; j < D; j++) z = c_add(z, c_mul(c_add(A0[i][j], dShd[i][j]), p[j]));
            v[i] = z;
        }
        rls_update(&shard, p, v);
    }
    // Evaluate causally on 2048 transitions of true file (chunk-16 updates)
    HeadState cur, shd_live;
    init_head(&cur, lam, A0);
    shd_live = shard;
    SteinGate gate = {0};
    double mse_cur = 0, mse_shd = 0, mse_gate = 0;
    double w_sum = 0;
    for (int c = 0; c < 128; c++) {
        double w = gate_weight(&gate);
        w_sum += w;
        C64 pc[16][D], vc[16][D];
        for (int k = 0; k < 16; k++) {
            gen_unit_key(pc[k]);
            for (int i = 0; i < D; i++) {
                C64 z = {sigma_noise * randn(), sigma_noise * randn()};
                for (int j = 0; j < D; j++) z = c_add(z, c_mul(c_add(A0[i][j], dTrue[i][j]), pc[k][j]));
                vc[k][i] = z;
            }
            C64 yh_cur[D], yh_shd[D];
            rls_pred(&cur, pc[k], yh_cur);
            rls_pred(&shd_live, pc[k], yh_shd);
            for (int i = 0; i < D; i++) {
                C64 yh_g = c_add(c_scale(yh_cur[i], 1.0 - w), c_scale(yh_shd[i], w));
                mse_cur  += c_abs2(c_sub(vc[k][i], yh_cur[i]));
                mse_shd  += c_abs2(c_sub(vc[k][i], yh_shd[i]));
                mse_gate += c_abs2(c_sub(vc[k][i], yh_g));
            }
            gate_obs(&gate, vc[k], yh_cur, yh_shd);
        }
        for (int k = 0; k < 16; k++) {
            rls_update(&cur, pc[k], vc[k]);
            rls_update(&shd_live, pc[k], vc[k]);
        }
    }
    double N = 2048.0 * D;
    printf("%-16s rho=%4.2f  w_avg=%5.3f  w_end=%5.3f  MSE(live)=%.4f  MSE(shd)=%.4f  MSE(stein)=%.4f  vs_live=%+.4f  vs_shd=%+.4f\n",
           label, rho_match, w_sum / 128.0, gate_weight(&gate),
           mse_cur / N, mse_shd / N, mse_gate / N,
           (mse_cur - mse_gate) / N, (mse_shd - mse_gate) / N);
    // Must never hurt live by more than tiny noise floor, and must beat worst of {live, shd}
    assert(mse_gate / N <= fmin(mse_cur, mse_shd) / N + 0.005);
}

int main(void) {
    printf("=== Zero-Parameter Sandwich Empirical-Bayes Stein Shard Trust Gate ===\n");
    run_case("same_file",   1.00, 0.25, 1.45);
    run_case("same_pkg_hi", 0.70, 0.25, 1.45);
    run_case("same_pkg_lo", 0.35, 0.25, 1.45);
    run_case("foreign",     0.00, 0.25, 1.45);
    run_case("adversarial", -0.50, 0.25, 1.45);
    printf("ALL 5 TRUST-GATE REGIMES PASSED (zero free parameters, strictly causal).\n");
    return 0;
}
