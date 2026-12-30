// Two-point boundary problem for the free energy: density forward, value backward, nothing fitted.
//
//   F[pi] = sum_t (-1)^t H(pi_t) + (-1)^T log-odds(final count)
//   pi_t(x) ~ L_t(x) exp(q_t(x)),   q_t(x) = mover's marginal future value of playing x
//
// Forward pass: the kinetic equation carries the disc density from now to the end of the game.
// Backward pass: the adjoint carries dF/d(density) from the end of the game back to now and gives q.
// Sweep 0 has q = 0 (uniform play). Each further sweep is one forward + one backward pass.
#include "board.h"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <omp.h>
static int RAY[64][8][8], LEN[64][8];
static struct Init { Init() {
    const int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1}, dy[8] = {0, 1, 1, 1, 0, -1, -1, -1};
    for (int s = 0; s < 64; s++) for (int d = 0; d < 8; d++) {
        int x = s & 7, y = s >> 3, n = 0;
        for (;;) { x += dx[d]; y += dy[d]; if (x < 0 || y < 0 || x > 7 || y > 7) break; RAY[s][d][n++] = y * 8 + x; }
        LEN[s][d] = n;
    } } } init_rays;

typedef double R;
struct Ply {                       // everything the backward pass needs about one ply
    R a[64], b[64], e[64], L[64], none[64], any[64][8], F[64][8][8], q[64], w[64], a1[64], b1[64];
    R S, pass, qbar;
};
static const int MAXT = 130;

static void forward_ply(Ply &p, R *na, R *nb) {
    p.S = 0; p.pass = 1; R top = -1e30;
    for (int x = 0; x < 64; x++) {
        p.e[x] = std::max(0.0, 1 - p.a[x] - p.b[x]); p.L[x] = 0; p.none[x] = 1;
        if (p.e[x] < 1e-9) { p.e[x] = 0; continue; }
        for (int d = 0; d < 8; d++) {
            const int *r = RAY[x][d], n = LEN[x][d]; R run = 1, any = 0;
            for (int k = 0; k + 1 < n; k++) { run *= p.b[r[k]]; p.F[x][d][k] = run * p.a[r[k + 1]]; any += p.F[x][d][k]; }
            p.any[x][d] = std::min(any, 1.0); p.none[x] *= 1 - p.any[x][d];
        }
        p.L[x] = p.e[x] * (1 - p.none[x]); p.pass *= 1 - std::min(p.L[x], 1.0);
        if (p.L[x] > 1e-9) top = std::max(top, p.q[x]);
    }
    p.qbar = 0;
    for (int x = 0; x < 64; x++) { p.q[x] = p.L[x] > 1e-9 ? p.q[x] - top : 0; p.w[x] = std::exp(p.q[x]); p.S += p.w[x] * p.L[x]; p.qbar += p.w[x] * p.L[x] * p.q[x]; }
    const R rate = p.S > 1e-12 ? (1 - p.pass) / p.S : 0; p.qbar = p.S > 1e-12 ? p.qbar / p.S : 0;
    for (int x = 0; x < 64; x++) { p.a1[x] = p.a[x]; p.b1[x] = p.b[x]; }
    for (int x = 0; x < 64; x++) {
        if (p.L[x] <= 0) continue;
        const R rw = rate * p.w[x]; p.a1[x] += rw * p.L[x];
        for (int d = 0; d < 8; d++) { const int *r = RAY[x][d]; R tail = 0;
            for (int k = LEN[x][d] - 2; k >= 0; k--) { tail += p.F[x][d][k]; const R flow = rw * p.e[x] * tail; p.a1[r[k]] += flow; p.b1[r[k]] -= flow; } }
    }
    for (int x = 0; x < 64; x++) { p.b1[x] = std::max(0.0, p.b1[x]); const R s = std::max(1.0, p.a1[x] + p.b1[x]); na[x] = p.b1[x] / s; nb[x] = p.a1[x] / s; }
}
// Expected entropy of the mover's choice: (1-pass) [log(S/(1-pass)) - <q>]; a forced pass has none.
static inline R entropy(const Ply &p) { const R m = 1 - p.pass; return m > 1e-9 ? m * (std::log(p.S / m) - p.qbar) : 0; }

static R end_odds(const R *a, const R *b, R *la, R *lb) {
    R mu = 0, var = 1e-9; for (int x = 0; x < 64; x++) { const R m = a[x] - b[x]; mu += m; var += a[x] + b[x] - m * m; }
    const R c = 1 / std::sqrt(2 * var), z = mu * c, up = .5 * std::erfc(-z) + 1e-12, dn = .5 * std::erfc(z) + 1e-12;
    if (la) { const R g = std::exp(-z * z) / std::sqrt(M_PI) * (1 / up + 1 / dn), gm = g * c, gv = -g * z / (2 * var);
        for (int x = 0; x < 64; x++) { const R m = a[x] - b[x]; la[x] = gm + gv * (1 - 2 * m); lb[x] = -gm + gv * (1 + 2 * m); } }
    return std::log(up / dn);
}
// Takes dF/d(next a, next b), returns dF/d(a, b) in place and the mover's value of each move in g.
static void backward_ply(const Ply &p, R sg, R *la, R *lb, R *g, R ent = 1) {   // ent = 0: carry back a pure end-of-game quantity
    R A[64], B[64], D[64], ga[64] = {0}, gb[64] = {0}, ge[64] = {0};
    for (int x = 0; x < 64; x++) {     // undo the swap and the normalisation
        const R s = p.a1[x] + p.b1[x];
        if (s > 1) { const R c = (la[x] * p.b1[x] + lb[x] * p.a1[x]) / (s * s); A[x] = lb[x] / s - c; B[x] = la[x] / s - c; } else { A[x] = lb[x]; B[x] = la[x]; }
        D[x] = A[x] - B[x]; ga[x] = A[x]; gb[x] = B[x];
    }
    const R m = 1 - p.pass, rate = p.S > 1e-12 ? m / p.S : 0; R flip[64], arate = 0;
    for (int x = 0; x < 64; x++) {
        flip[x] = 0; g[x] = 0; if (p.L[x] <= 0) continue;
        for (int d = 0; d < 8; d++) { const int *r = RAY[x][d]; R tail = 0; for (int k = LEN[x][d] - 2; k >= 0; k--) { tail += p.F[x][d][k]; flip[x] += tail * D[r[k]]; } }
        const R G = A[x] * p.L[x] + p.e[x] * flip[x]; arate += p.w[x] * G; g[x] = sg * G / p.L[x];
    }
    // H = m [log(S/m) - Q/S], Q = sum w L q
    const bool on = m > 1e-9 && p.S > 1e-12;
    const R lg = on ? std::log(p.S / m) : 0, aS = on ? ent * sg * m * (1 + p.qbar) / p.S - arate * m / (p.S * p.S) : 0, aQ = on ? -ent * sg * rate : 0;
    const R am = on ? ent * sg * (lg - 1 - p.qbar) + arate / p.S : 0;           // d/d(1-pass)
    for (int x = 0; x < 64; x++) {
        if (p.e[x] <= 0) continue;
        const R l1 = 1 - std::min(p.L[x], 1.0);
        const R aL = p.w[x] * (rate * A[x] + aS + aQ * p.q[x]) + am * (l1 > 1e-12 ? p.pass / l1 : 0);
        const R rwe = rate * p.w[x] * p.e[x]; const bool live = p.L[x] > 0;
        ge[x] = (live ? rate * p.w[x] * flip[x] : 0) + aL * (1 - p.none[x]);
        for (int d = 0; d < 8; d++) {
            const int *r = RAY[x][d], n = LEN[x][d]; if (n < 2) continue;
            R others = 1; for (int j = 0; j < 8; j++) if (j != d && LEN[x][j] > 1) others *= 1 - p.any[x][j];
            const R aAny = p.any[x][d] < 1 ? aL * p.e[x] * others : 0;
            R pre[8], aF[8], run = 1, cum = 0;
            for (int k = 0; k + 1 < n; k++) { pre[k] = run; run *= p.b[r[k]]; cum += D[r[k]]; aF[k] = aAny + (live ? rwe * cum : 0); ga[r[k + 1]] += aF[k] * run; }
            R ar = 0; for (int k = n - 2; k >= 0; k--) { ar = aF[k] * p.a[r[k + 1]] + (k + 2 < n ? ar * p.b[r[k + 1]] : 0); gb[r[k]] += ar * pre[k]; }
        }
    }
    for (int x = 0; x < 64; x++) { la[x] = ga[x] - ge[x]; lb[x] = gb[x] - ge[x]; }
}
struct Work { std::vector<Ply> p; Work() : p(MAXT) {} };
// ---- end of game with honest fluctuations: every ply's free choice is a source of noise, and the backward pass of the
// final count says how much of it survives to the end. var = sum_t Var_{pi_t}[ effect of the move on the final count ].
static void final_count(Work &W, int T, const R *a, const R *b, R &mu, R &var) {
    R la[64], lb[64], g[64]; mu = 0; var = 1e-9; for (int x = 0; x < 64; x++) { mu += a[x] - b[x]; la[x] = 1; lb[x] = -1; }
    for (int t = T - 1; t >= 0; t--) { const Ply &p = W.p[t]; backward_ply(p, 1, la, lb, g, 0); if (p.S < 1e-12) continue; const R rate = (1 - p.pass) / p.S; R m0 = 0, m1 = 0, m2 = 0;
        for (int x = 0; x < 64; x++) if (p.L[x] > 1e-9) { const R pi = rate * p.w[x] * p.L[x]; m0 += pi; m1 += pi * g[x]; m2 += pi * g[x] * g[x]; } if (m0 > 1e-9) var += m2 - m1 * m1 / m0; }
}
static R noisy_odds(R mu, R var, R *slope) { const R c = 1 / std::sqrt(2 * var), z = mu * c, up = .5 * std::erfc(-z) + 1e-12, dn = .5 * std::erfc(z) + 1e-12; if (slope) *slope = std::exp(-z * z) / std::sqrt(M_PI) * (1 / up + 1 / dn) * c; return std::log(up / dn); }

static R run_forward(Work &W, u64 P, u64 O, int plies, int &T, R *a, R *b) {
    for (int x = 0; x < 64; x++) { a[x] = P >> x & 1; b[x] = O >> x & 1; }
    R act = 0; int idle = 0;
    for (T = 0; T < plies; T++) {
        Ply &p = W.p[T]; memcpy(p.a, a, sizeof p.a); memcpy(p.b, b, sizeof p.b); R na[64], nb[64]; forward_ply(p, na, nb);
        idle = 1 - p.pass < 1e-3 ? idle + 1 : 0; if (idle >= 2) break;
        act += (T & 1 ? -1 : 1) * entropy(p); memcpy(a, na, sizeof na); memcpy(b, nb, sizeof nb);
    }
    return act;
}
// values[k] = free energy after k sweeps. lam (optional, 128): dF/d(a,b) at the root after the last sweep.
static void scf(Work &W, u64 P, u64 O, int sweeps, R damp, int plies, int end, R *values, R *policy, R *lam, R var_seen = 0) {   // end = 3: spread of the final count given
    for (auto &p : W.p) memset(p.q, 0, sizeof p.q);
    for (int k = 0; k <= sweeps; k++) {
        int T; R a[64], b[64], la[64] = {0}, lb[64] = {0}, g[64]; const R act = run_forward(W, P, O, plies, T, a, b);
        const R sT = T & 1 ? -1 : 1;
        if (end >= 2) { R mu = 0, var = var_seen, sl; if (end == 2) final_count(W, T, a, b, mu, var); else for (int x = 0; x < 64; x++) mu += a[x] - b[x]; values[k] = act + sT * noisy_odds(mu, var, &sl); for (int x = 0; x < 64; x++) { la[x] = sl; lb[x] = -sl; } }
        else values[k] = act + (end ? sT * end_odds(a, b, la, lb) : 0);
        if (k == sweeps && !policy && !lam) break;
        for (int x = 0; x < 64; x++) { la[x] *= sT; lb[x] *= sT; }
        for (int t = T - 1; t >= 0; t--) { backward_ply(W.p[t], t & 1 ? -1 : 1, la, lb, g); Ply &p = W.p[t];
            if (k < sweeps) for (int x = 0; x < 64; x++) p.q[x] = (1 - damp) * p.q[x] + damp * g[x];
            else if (t == 0 && policy) memcpy(policy, g, sizeof g); }
        if (lam) { memcpy(lam, la, sizeof la); memcpy(lam + 64, lb, sizeof lb); }
    }
}
extern "C" void scf_values(int n, const u64 *P, const u64 *O, int sweeps, double damp, int plies, int end, double *v, double *policy, double *lam) {
#pragma omp parallel
    { Work W;
#pragma omp for schedule(dynamic, 8)
      for (int i = 0; i < n; i++) scf(W, P[i], O[i], sweeps, damp, plies, end, v + (size_t)i * (sweeps + 1), policy ? policy + 64 * (size_t)i : nullptr, lam ? lam + 128 * (size_t)i : nullptr); }
}
// Same with continuous densities at the root, for the finite-difference check of the adjoint.
extern "C" double scf_density(const double *ab, const double *q, int plies) {
    Work W; R a[64], b[64]; memcpy(a, ab, sizeof a); memcpy(b, ab + 64, sizeof b); R act = 0; int t;
    for (t = 0; t < plies; t++) { Ply &p = W.p[t]; memcpy(p.q, q + 64 * t, sizeof p.q); memcpy(p.a, a, sizeof a); memcpy(p.b, b, sizeof b); R na[64], nb[64]; forward_ply(p, na, nb); act += (t & 1 ? -1 : 1) * entropy(p); memcpy(a, na, sizeof a); memcpy(b, nb, sizeof b); }
    return act + (t & 1 ? -1 : 1) * end_odds(a, b, nullptr, nullptr);
}
extern "C" void scf_density_grad(const double *ab, const double *q, int plies, double *grad, double *gains) {
    Work W; R a[64], b[64], la[64], lb[64]; memcpy(a, ab, sizeof a); memcpy(b, ab + 64, sizeof b); int t;
    for (t = 0; t < plies; t++) { Ply &p = W.p[t]; memcpy(p.q, q + 64 * t, sizeof p.q); memcpy(p.a, a, sizeof a); memcpy(p.b, b, sizeof b); R na[64], nb[64]; forward_ply(p, na, nb); memcpy(a, na, sizeof a); memcpy(b, nb, sizeof b); }
    end_odds(a, b, la, lb); const R s = t & 1 ? -1 : 1; for (int x = 0; x < 64; x++) { la[x] *= s; lb[x] *= s; }
    for (t = plies - 1; t >= 0; t--) backward_ply(W.p[t], t & 1 ? -1 : 1, la, lb, gains + 64 * t);
    memcpy(grad, la, sizeof la); memcpy(grad + 64, lb, sizeof lb);
}

// ---------------------------------------------------------------- guided paths
// The kinetic solution supplies the guiding field q_t(x); exact games are then drawn from
// pi_t(x) ~ legal(x) exp(q_t(x)) and the functional is evaluated on them without any closure.
static inline u64 mix(u64 &s) { u64 z = (s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
struct Guide { float w[MAXT + 8][64], q[MAXT + 8][64]; };
static void make_guide(Work &W, u64 P, u64 O, int sweeps, R damp, Guide &G) {
    R v[64]; std::vector<R> vals(sweeps + 1); scf(W, P, O, sweeps, damp, 130, 1, vals.data(), nullptr, nullptr); (void)v;
    int T; R a[64], b[64]; run_forward(W, P, O, 130, T, a, b);
    for (int t = 0; t < MAXT + 8; t++) for (int x = 0; x < 64; x++) { const R q = t < T && W.p[t].L[x] > 1e-9 ? W.p[t].q[x] : 0; G.q[t][x] = q; G.w[t][x] = std::exp(q); }
}
// One guided game. Returns the action; result = sign of the final count for the root mover.
static double guided_game(u64 p, u64 o, const Guide &G, u64 &rng, int &result) {
    double act = 0; float w[34]; int sq[34];
    for (int t = 0;; t++) {
        const u64 m = mobility(p, o);
        if (!m) { if (!mobility(o, p)) { const int d = pc(p) - pc(o); result = (t & 1 ? -1 : 1) * ((d > 0) - (d < 0)); return act; } std::swap(p, o); continue; }
        int n = 0; float s = 0, sq_ = 0, top = 0; for (u64 k = m; k; k &= k - 1) { const int x = __builtin_ctzll(k); sq[n] = x; w[n] = G.w[t][x]; s += w[n]; sq_ += w[n] * G.q[t][x]; n++; }
        if (s < 1e-20f) {           // every legal move was written off by the guide: renormalise on the best of them
            top = -1e30f; for (int i = 0; i < n; i++) top = std::max(top, G.q[t][sq[i]]);
            s = sq_ = 0; for (int i = 0; i < n; i++) { const float q = G.q[t][sq[i]] - top; w[i] = std::exp(q); s += w[i]; sq_ += w[i] * q; }
        }
        act += (t & 1 ? -1 : 1) * (std::log((double)s) - sq_ / s);
        float r = (float)((mix(rng) >> 40) * (1.0 / (1 << 24))) * s; int i = 0; while (i + 1 < n && (r -= w[i]) >= 0) i++;
        u64 np, no; play(p, o, sq[i], np, no); p = np; o = no;
    }
}
extern "C" void guided_values(int n, const u64 *P, const u64 *O, int sweeps, double damp, int games, u64 seed, double *action, double *win) {
#pragma omp parallel
    { Work W; Guide G;
#pragma omp for schedule(dynamic, 4)
      for (int i = 0; i < n; i++) { make_guide(W, P[i], O[i], sweeps, damp, G); u64 rng = seed ^ (P[i] * 0x9E3779B97F4A7C15ull) ^ O[i]; double a = 0, w = 0;
        for (int g = 0; g < games; g++) { int r; a += guided_game(P[i], O[i], G, rng, r); w += r; } action[i] = a / games; win[i] = w / games; } }
}

// ---------------------------------------------------------------- recursion on top, self-consistent field at the horizon
static double scf_X(Work &W, u64 P, u64 O, int depth, int sweeps, R damp) {
    const u64 m0 = mobility(P, O);
    if (!m0) { if (!mobility(O, P)) { const int d = pc(P) - pc(O); return d > 0 ? INFINITY : d < 0 ? 0.0 : 1.0; } return 1.0 / scf_X(W, O, P, depth, sweeps, damp); }
    if (depth == 0) { R v[16]; scf(W, P, O, sweeps, damp, 130, 1, v, nullptr, nullptr); return std::exp(v[sweeps]); }
    double sum = 0;
    for (u64 m = m0; m; m &= m - 1) { u64 nP, nO; play(P, O, __builtin_ctzll(m), nP, nO); const double c = scf_X(W, nP, nO, depth - 1, sweeps, damp); if (c == 0.0) return INFINITY; sum += 1.0 / c; }
    return sum;
}
extern "C" void scf_recursion(int n, const u64 *P, const u64 *O, int depth, int sweeps, double damp, double *X) {
#pragma omp parallel
    { Work W;
#pragma omp for schedule(dynamic, 1)
      for (int i = 0; i < n; i++) X[i] = scf_X(W, P[i], O[i], depth, sweeps, damp); }
}

// Diagnostics: per-ply expected entropy, true guided games against the closure.
extern "C" void entropy_profile(int n, const u64 *P, const u64 *O, int sweeps, double damp, int games, int plies, double *exact, double *closure) {
#pragma omp parallel
    { Work W; Guide G;
#pragma omp for schedule(dynamic, 4)
      for (int i = 0; i < n; i++) {
        make_guide(W, P[i], O[i], sweeps, damp, G); int T; R a[64], b[64]; run_forward(W, P[i], O[i], 130, T, a, b);
        double *ex = exact + (size_t)i * plies, *cl = closure + (size_t)i * plies;
        for (int t = 0; t < plies; t++) { ex[t] = 0; cl[t] = t < T ? entropy(W.p[t]) : 0; }
        u64 rng = P[i] * 0x9E3779B97F4A7C15ull ^ O[i];
        for (int g = 0; g < games; g++) { u64 p = P[i], o = O[i];
          for (int t = 0; t < plies; t++) { const u64 m = mobility(p, o); if (!m) { if (!mobility(o, p)) break; std::swap(p, o); continue; }
            double s = 0, sq = 0; for (u64 k = m; k; k &= k - 1) { const int x = __builtin_ctzll(k); s += G.w[t][x]; sq += G.w[t][x] * G.q[t][x]; } if (s <= 0) s = 1; ex[t] += (std::log(s) - sq / s) / games;
            double r = (mix(rng) >> 11) * (1.0 / (1ull << 53)) * s; int pick = __builtin_ctzll(m); for (u64 k = m; k; k &= k - 1) { pick = __builtin_ctzll(k); if ((r -= G.w[t][pick]) < 0) break; }
            u64 np, no; play(p, o, pick, np, no); p = np; o = no; } } } }
}

// ---------------------------------------------------------------- what a boundary core gets to read
// One forward pass (uniform), one backward pass, one guided forward pass. No constants.
// per square: 0 own disc  1 other disc  2 legal now  3 value of moving there  4 dF/d(own)  5 dF/d(other)  6 expected final owner  7 legal for the other side next
// scalars: 0 F uniform  1 F guided  2 guided log-odds  3 empties/64  4 parity of empties
static const int FC = 8, FS = 5;
static void features(Work &W, u64 P, u64 O, float *sq, float *sc) {
    for (auto &p : W.p) memset(p.q, 0, sizeof p.q);
    int T; R a[64], b[64], la[64], lb[64], g[64], g0[64]; R act = run_forward(W, P, O, 130, T, a, b); R s = T & 1 ? -1 : 1; const R F0 = act + s * end_odds(a, b, la, lb);
    for (int x = 0; x < 64; x++) { la[x] *= s; lb[x] *= s; }
    for (int t = T - 1; t >= 0; t--) { backward_ply(W.p[t], t & 1 ? -1 : 1, la, lb, g); if (t == 0) memcpy(g0, g, sizeof g); memcpy(W.p[t].q, g, sizeof g); }
    act = run_forward(W, P, O, 130, T, a, b); s = T & 1 ? -1 : 1; const R od = s * end_odds(a, b, nullptr, nullptr);
    R gm = 0, gn = 0; const Ply &p0 = W.p[0]; for (int x = 0; x < 64; x++) if (p0.L[x] > 1e-9) { gm += g0[x]; gn++; } gm = gn ? gm / gn : 0;
    for (int x = 0; x < 64; x++) { float *f = sq + FC * x; const bool l = T > 0 && p0.L[x] > 1e-9; f[0] = P >> x & 1; f[1] = O >> x & 1; f[2] = l; f[3] = l ? g0[x] - gm : 0; f[4] = la[x]; f[5] = lb[x]; f[6] = s * (a[x] - b[x]); f[7] = T > 1 ? W.p[1].L[x] : 0; }
    const int e = 64 - pc(P | O); sc[0] = F0; sc[1] = act + od; sc[2] = od; sc[3] = e / 64.f; sc[4] = e & 1;
}
extern "C" void scf_features(int n, const u64 *P, const u64 *O, float *sq, float *sc) {
#pragma omp parallel
    { Work W;
#pragma omp for schedule(dynamic, 16)
      for (int i = 0; i < n; i++) features(W, P[i], O[i], sq + (size_t)i * 64 * FC, sc + (size_t)i * FS); }
}

// Diagnostic: mean and standard deviation of the final count (root mover minus other), from the equations.
extern "C" void count_stats(int n, const u64 *P, const u64 *O, double *mu, double *sd) {
#pragma omp parallel
    { Work W;
#pragma omp for schedule(dynamic, 8)
      for (int i = 0; i < n; i++) { for (auto &p : W.p) memset(p.q, 0, sizeof p.q); int T; R a[64], b[64], m, v; run_forward(W, P[i], O[i], 130, T, a, b); final_count(W, T, a, b, m, v); mu[i] = T & 1 ? -m : m; sd[i] = std::sqrt(v); } }
}

// Guided paths, second version: the first games (uniform play) measure how widely results really spread, the backward
// pass uses that spread, and the remaining games are guided. Nothing is tuned.
static void make_guide_seen(Work &W, u64 P, u64 O, int sweeps, R damp, int scout, u64 &rng, Guide &G) {
    R m = 0, v = 0; for (int g = 0; g < scout; g++) { u64 p = P, o = O; int sgn = 1; for (;;) { const u64 k = mobility(p, o); if (!k) { if (!mobility(o, p)) break; std::swap(p, o); sgn = -sgn; continue; }
        const int r = (int)(((mix(rng) >> 32) * (u64)pc(k)) >> 32); u64 np, no; play(p, o, __builtin_ctzll(_pdep_u64(1ull << r, k)), np, no); p = np; o = no; sgn = -sgn; } const R d = sgn * (pc(p) - pc(o)); m += d; v += d * d; }
    m /= scout; v = std::max((v / scout - m * m) * scout / std::max(1, scout - 1), 1.0); std::vector<R> vals(sweeps + 1); scf(W, P, O, sweeps, damp, 130, 3, vals.data(), nullptr, nullptr, v); int T; R a[64], b[64]; run_forward(W, P, O, 130, T, a, b);
    for (int t = 0; t < MAXT + 8; t++) for (int x = 0; x < 64; x++) { const R q = t < T && W.p[t].L[x] > 1e-9 ? W.p[t].q[x] : 0; G.q[t][x] = q; G.w[t][x] = std::exp(q); }
}
extern "C" void guided_seen(int n, const u64 *P, const u64 *O, int sweeps, double damp, int games, u64 seed, double *action, double *win) {
#pragma omp parallel
    { Work W; Guide G;
#pragma omp for schedule(dynamic, 4)
      for (int i = 0; i < n; i++) { u64 rng = seed ^ (P[i] * 0x9E3779B97F4A7C15ull) ^ O[i]; const int sc = std::max(8, games / 8); make_guide_seen(W, P[i], O[i], sweeps, damp, sc, rng, G); double a = 0, w = 0; const int m = std::max(1, games - sc);
        for (int g = 0; g < m; g++) { int r; a += guided_game(P[i], O[i], G, rng, r); w += r; } action[i] = a / m; win[i] = w / m; } }
}
