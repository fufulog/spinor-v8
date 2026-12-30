// Closed-form / parameter-free position values for Othello. Nothing here is fitted.
#include "board.h"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <omp.h>

static int RAY[64][8][8], LEN[64][8];
static struct Init {
    Init() {
        const int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1}, dy[8] = {0, 1, 1, 1, 0, -1, -1, -1};
        for (int s = 0; s < 64; s++) for (int d = 0; d < 8; d++) {
            int x = s & 7, y = s >> 3, n = 0;
            for (;;) { x += dx[d]; y += dy[d]; if (x < 0 || y < 0 || x > 7 || y > 7) break; RAY[s][d][n++] = y * 8 + x; }
            LEN[s][d] = n;
        }
    }
} init_rays;

static inline u64 splitmix(u64 &s) {
    u64 z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// ---------------------------------------------------------------- mean-field kinetic equation
// a[x], b[x]: probability that square x holds a disc of the side to move / the other side.
// One ply: every square is played at a rate proportional to its probability of being a legal move,
// and each bracketed run of b flips to a. Then the sides swap. Integrate until nobody can move.
struct Field { double a[64], b[64]; };

static double legal_rates(const Field &f, double *leg, double F[64][8][8]) {
    double total = 0;
    for (int x = 0; x < 64; x++) {
        const double e = 1 - f.a[x] - f.b[x];
        leg[x] = 0;
        if (e < 1e-9) continue;
        double none = 1;
        for (int d = 0; d < 8; d++) {
            double run = 1, any = 0;
            const int *r = RAY[x][d];
            for (int k = 0; k + 1 < LEN[x][d]; k++) {
                run *= f.b[r[k]];
                if (run < 1e-12) { for (int q = k; q < 8; q++) F[x][d][q] = 0; break; }
                F[x][d][k] = run * f.a[r[k + 1]];   // exactly k+1 discs flip
                any += F[x][d][k];
            }
            none *= 1 - std::min(any, 1.0);
        }
        leg[x] = e * (1 - none);
        total += leg[x];
    }
    return total;
}

// opt[t] = expected number of options (moves, or the forced pass) of whoever moves at ply t.
static int kinetic_run(Field &f, int plies, bool &swapped, double *opt = nullptr) {
    double leg[64], F[64][8][8];
    swapped = false;
    double idle = 0;
    int t = 0;
    for (; t < plies; t++) {
        const double N = legal_rates(f, leg, F);
        double pass = 1;
        for (int x = 0; x < 64; x++) pass *= 1 - std::min(leg[x], 1.0);
        const double rate = N > 1e-12 ? (1 - pass) / N : 0;
        idle = rate * N < 1e-3 ? idle + 1 : 0;
        if (idle >= 2) break;
        if (opt) opt[t] = N + pass;
        double da[64] = {0}, db[64] = {0};
        for (int x = 0; x < 64; x++) {
            if (leg[x] <= 0) continue;
            const double e = 1 - f.a[x] - f.b[x];
            da[x] += rate * leg[x];
            for (int d = 0; d < 8; d++) {
                const int *r = RAY[x][d];
                double tail = 0;
                for (int k = LEN[x][d] - 2; k >= 0; k--) {
                    tail += F[x][d][k];
                    if (tail == 0) continue;
                    const double flow = rate * e * tail;
                    da[r[k]] += flow; db[r[k]] -= flow;
                }
            }
        }
        for (int x = 0; x < 64; x++) {
            double a = f.a[x] + da[x], b = std::max(0.0, f.b[x] + db[x]);
            const double s = a + b;
            if (s > 1) { a /= s; b /= s; }
            f.a[x] = b; f.b[x] = a;   // hand over the turn
        }
        swapped = !swapped;
    }
    return t;
}

static double kinetic_value(u64 P, u64 O) {
    Field f;
    for (int x = 0; x < 64; x++) { f.a[x] = P >> x & 1; f.b[x] = O >> x & 1; }
    // On a finished ray the F entries beyond the ray length are never read.
    bool sw;
    kinetic_run(f, 130, sw);
    double v = 0;
    for (int x = 0; x < 64; x++) v += f.a[x] - f.b[x];
    return sw ? -v : v;
}

// The recursion X = sum 1/X' unrolled along the mean flow: log X = sum_t (-1)^t log(options at t),
// closed at the end of the game by the log-odds of the final count. No constants.
//   part 0: action only   1: end-of-game log-odds only   2: both
static double free_energy(u64 P, u64 O, int plies, int part) {
    Field f;
    for (int x = 0; x < 64; x++) { f.a[x] = P >> x & 1; f.b[x] = O >> x & 1; }
    bool sw;
    double opt[140];
    const int T = kinetic_run(f, plies, sw, opt);
    double act = 0;
    for (int t = 0; t < T; t++) act += (t & 1 ? -1 : 1) * std::log(opt[t]);
    if (part == 0) return act;
    double mu = 0, var = 1e-9;
    for (int x = 0; x < 64; x++) { const double m = f.a[x] - f.b[x]; mu += m; var += f.a[x] + f.b[x] - m * m; }
    if (sw) mu = -mu;
    const double z = mu / std::sqrt(2 * var), up = 0.5 * std::erfc(-z), dn = 0.5 * std::erfc(z);
    const double odds = std::log((up + 1e-12) / (dn + 1e-12));
    return part == 1 ? odds : act + odds;
}

// ---------------------------------------------------------------- true random playouts, the exact counterpart
static int playout(u64 P, u64 O, u64 &rng) {
    int sign = 1;
    for (;;) {
        u64 m = mobility(P, O);
        if (!m) {
            if (!mobility(O, P)) return sign * (pc(P) - pc(O));
            std::swap(P, O); sign = -sign; continue;
        }
        const int k = (int)(((splitmix(rng) >> 32) * (u64)pc(m)) >> 32);
        const int sq = __builtin_ctzll(_pdep_u64(1ull << k, m));
        u64 nP, nO; play(P, O, sq, nP, nO); P = nP; O = nO; sign = -sign;
    }
}

extern "C" {
void an_kinetic(int n, const u64 *P, const u64 *O, double *v) {
#pragma omp parallel for schedule(dynamic, 32)
    for (int i = 0; i < n; i++) v[i] = kinetic_value(P[i], O[i]);
}
void an_free_energy(int n, const u64 *P, const u64 *O, int plies, int part, double *v) {
#pragma omp parallel for schedule(dynamic, 32)
    for (int i = 0; i < n; i++) v[i] = free_energy(P[i], O[i], plies, part);
}
// Mean disc difference and mean win-minus-loss over random games.
void an_playouts(int n, const u64 *P, const u64 *O, int games, u64 seed, double *disc, double *win) {
#pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < n; i++) {
        u64 rng = seed ^ (P[i] * 0x9E3779B97F4A7C15ull) ^ O[i];
        double d = 0, w = 0;
        for (int g = 0; g < games; g++) { const int r = playout(P[i], O[i], rng); d += r; w += (r > 0) - (r < 0); }
        disc[i] = d / games; win[i] = w / games;
    }
}
}

// ---------------------------------------------------------------- recursion on top, free energy at the horizon
// X(s) = sum_a 1/X(s.a) down to `depth`, then X = exp(free energy). depth 0 is the bare equation.
static double conductance_free(u64 P, u64 O, int depth) {
    const u64 m0 = mobility(P, O);
    if (!m0) {
        if (!mobility(O, P)) { const int d = pc(P) - pc(O); return d > 0 ? INFINITY : d < 0 ? 0.0 : 1.0; }
        return 1.0 / conductance_free(O, P, depth);
    }
    if (depth == 0) return std::exp(free_energy(P, O, 130, 2));
    double sum = 0;
    for (u64 m = m0; m; m &= m - 1) {
        u64 nP, nO; play(P, O, __builtin_ctzll(m), nP, nO);
        const double c = conductance_free(nP, nO, depth - 1);
        if (c == 0.0) return INFINITY;
        sum += 1.0 / c;
    }
    return sum;
}
extern "C" void an_conductance_free(int n, const u64 *P, const u64 *O, int depth, double *X) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < n; i++) X[i] = conductance_free(P[i], O[i], depth);
}

// The same action measured on true random games instead of the mean flow (reference for the closure).
//   mean_log: average over games of sum (-1)^t log N_t      log_mean: sum (-1)^t log(average N_t)
extern "C" void an_action_playouts(int n, const u64 *P, const u64 *O, int games, u64 seed, double *mean_log, double *log_mean) {
#pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < n; i++) {
        u64 rng = seed ^ (P[i] * 0x9E3779B97F4A7C15ull) ^ O[i];
        double tot[140] = {0}, act = 0;
        for (int g = 0; g < games; g++) {
            u64 p = P[i], o = O[i];
            for (int t = 0;; t++) {
                const u64 m = mobility(p, o);
                if (!m && !mobility(o, p)) { for (; t < 140; t++) tot[t] += 1; break; }
                const int k = m ? pc(m) : 1;
                tot[t] += k; act += (t & 1 ? -1 : 1) * std::log((double)k);
                if (!m) { std::swap(p, o); continue; }
                const int r = (int)(((splitmix(rng) >> 32) * (u64)k) >> 32);
                u64 np, no; play(p, o, __builtin_ctzll(_pdep_u64(1ull << r, m)), np, no); p = np; o = no;
            }
        }
        mean_log[i] = act / games; log_mean[i] = 0;
        for (int t = 0; t < 140; t++) log_mean[i] += (t & 1 ? -1 : 1) * std::log(tot[t] / games);
    }
}
