// Same equations as scf.cpp (forward density, backward value), eight positions at a time in single precision.
#include "board.h"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <vector>
#include <omp.h>
typedef __m256 V;
static int RAY[64][8][8], LEN[64][8];
static struct Init { Init() {
    const int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1}, dy[8] = {0, 1, 1, 1, 0, -1, -1, -1};
    for (int s = 0; s < 64; s++) for (int d = 0; d < 8; d++) { int x = s & 7, y = s >> 3, n = 0;
        for (;;) { x += dx[d]; y += dy[d]; if (x < 0 || y < 0 || x > 7 || y > 7) break; RAY[s][d][n++] = y * 8 + x; } LEN[s][d] = n; } } } init_rays;
static inline V set1(float x) { return _mm256_set1_ps(x); }
static inline V vmax(V a, V b) { return _mm256_max_ps(a, b); }
static inline V vmin(V a, V b) { return _mm256_min_ps(a, b); }
static inline V sel(V m, V a, V b) { return _mm256_blendv_ps(b, a, m); }
static inline V gt(V a, V b) { return _mm256_cmp_ps(a, b, _CMP_GT_OQ); }
static inline V vexp(V x) {
    x = vmin(vmax(x, set1(-86)), set1(86)); const V n = _mm256_round_ps(x * set1(1.44269504f), 8); V r = x - n * set1(0.693359375f) + n * set1(2.12194440e-4f);
    V p = set1(1.9875691500E-4f); for (float c : {1.3981999507E-3f, 8.3334519073E-3f, 4.1665795894E-2f, 1.6666665459E-1f, 5.0000001201E-1f, 1.f, 1.f}) p = p * r + set1(c);
    return p * _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23));
}
static inline V vlog(V x) { alignas(32) float t[8]; _mm256_store_ps(t, x); for (float &v : t) v = std::log(v); return _mm256_load_ps(t); }
struct Ply { V a[64], b[64], e[64], L[64], none[64], any[64][8], F[64][8][6], q[64], w[64], a1[64], b1[64], S, m, qbar, pass; };
static const int MAXT = 126;
struct Work { std::vector<Ply, std::allocator<Ply>> p; Work() : p(MAXT) {} };
static const V ZERO = _mm256_setzero_ps(), ONE = _mm256_set1_ps(1), TINY = _mm256_set1_ps(1e-6f);

static void forward_ply(Ply &p, V *na, V *nb) {
    V pass = ONE, top = set1(-1e30f);
    for (int x = 0; x < 64; x++) {
        const V e = p.e[x] = vmax(ZERO, ONE - p.a[x] - p.b[x]); V none = ONE;
        if (_mm256_testz_ps(gt(e, TINY), gt(e, TINY))) { p.e[x] = p.L[x] = ZERO; p.none[x] = ONE; continue; }
        for (int d = 0; d < 8; d++) { const int *r = RAY[x][d], n = LEN[x][d]; V run = ONE, any = ZERO;
            for (int k = 0; k + 1 < n; k++) { run = run * p.b[r[k]]; any = any + (p.F[x][d][k] = run * p.a[r[k + 1]]); }
            any = p.any[x][d] = vmin(any, ONE); none = none * (ONE - any); }
        p.none[x] = none; V L = e * (ONE - none); L = _mm256_and_ps(L, gt(L, TINY)); p.L[x] = L; pass = pass * (ONE - vmin(L, ONE)); top = vmax(top, sel(gt(L, TINY), p.q[x], set1(-1e30f)));
    }
    V S = ZERO, Q = ZERO; for (int x = 0; x < 64; x++) { const V on = gt(p.L[x], TINY); p.q[x] = _mm256_and_ps(on, p.q[x] - top); p.w[x] = vexp(p.q[x]); const V wl = p.w[x] * p.L[x]; S = S + wl; Q = Q + wl * p.q[x]; }
    const V ok = gt(S, TINY), Si = _mm256_and_ps(ok, ONE / vmax(S, TINY)); p.S = S; p.pass = pass; p.m = ONE - pass; p.qbar = Q * Si; const V rate = p.m * Si;
    memcpy(p.a1, p.a, sizeof p.a); memcpy(p.b1, p.b, sizeof p.b);
    for (int x = 0; x < 64; x++) { if (_mm256_testz_ps(gt(p.L[x], ZERO), gt(p.L[x], ZERO))) continue; const V rw = rate * p.w[x], rwe = rw * p.e[x]; p.a1[x] = p.a1[x] + rw * p.L[x];
        for (int d = 0; d < 8; d++) { const int *r = RAY[x][d]; V tail = ZERO; for (int k = LEN[x][d] - 2; k >= 0; k--) { tail = tail + p.F[x][d][k]; const V f = rwe * tail; p.a1[r[k]] = p.a1[r[k]] + f; p.b1[r[k]] = p.b1[r[k]] - f; } } }
    for (int x = 0; x < 64; x++) { p.b1[x] = vmax(ZERO, p.b1[x]); const V s = ONE / vmax(ONE, p.a1[x] + p.b1[x]); na[x] = p.b1[x] * s; nb[x] = p.a1[x] * s; }
}
static inline V entropy(const Ply &p) { const V on = gt(p.m, set1(1e-5f)); return _mm256_and_ps(on, p.m * (vlog(vmax(p.S, TINY) / vmax(p.m, TINY)) - p.qbar)); }
static V end_odds(const V *a, const V *b, V *la, V *lb) {
    V mu = ZERO, var = set1(1e-6f); for (int x = 0; x < 64; x++) { const V m = a[x] - b[x]; mu = mu + m; var = var + a[x] + b[x] - m * m; } var = vmax(var, set1(1e-6f));
    alignas(32) float M[8], W[8], Z[8], G[8], O[8]; _mm256_store_ps(M, mu); _mm256_store_ps(W, var);
    for (int i = 0; i < 8; i++) { const double c = 1 / std::sqrt(2. * W[i]), z = M[i] * c, up = .5 * std::erfc(-z) + 1e-12, dn = .5 * std::erfc(z) + 1e-12; O[i] = std::log(up / dn); const double g = std::exp(-z * z) / std::sqrt(M_PI) * (1 / up + 1 / dn); G[i] = g * c; Z[i] = -g * z / (2 * W[i]); }
    if (la) { const V gm = _mm256_load_ps(G), gv = _mm256_load_ps(Z), two = set1(2); for (int x = 0; x < 64; x++) { const V m = a[x] - b[x]; la[x] = gm + gv * (ONE - two * m); lb[x] = gv * (ONE + two * m) - gm; } }
    return _mm256_load_ps(O);
}
static void backward_ply(const Ply &p, float sgf, V *la, V *lb, V *g) {
    V A[64], B[64], D[64], ga[64], gb[64], flip[64], arate = ZERO; const V sg = set1(sgf);
    for (int x = 0; x < 64; x++) { const V s = p.a1[x] + p.b1[x], over = gt(s, ONE), si = ONE / vmax(ONE, s), c = _mm256_and_ps(over, (la[x] * p.b1[x] + lb[x] * p.a1[x]) * si * si); A[x] = lb[x] * si - c; B[x] = la[x] * si - c; D[x] = A[x] - B[x]; ga[x] = A[x]; gb[x] = B[x]; }
    const V ok = gt(p.S, TINY), Si = _mm256_and_ps(ok, ONE / vmax(p.S, TINY)), rate = p.m * Si;
    for (int x = 0; x < 64; x++) { flip[x] = g[x] = ZERO; const V live = gt(p.L[x], ZERO); if (_mm256_testz_ps(live, live)) continue; V fl = ZERO;
        for (int d = 0; d < 8; d++) { const int *r = RAY[x][d]; V tail = ZERO; for (int k = LEN[x][d] - 2; k >= 0; k--) { tail = tail + p.F[x][d][k]; fl = fl + tail * D[r[k]]; } }
        flip[x] = _mm256_and_ps(live, fl); const V G = A[x] * p.L[x] + p.e[x] * flip[x]; arate = arate + p.w[x] * G; g[x] = _mm256_and_ps(live, sg * G / vmax(p.L[x], TINY)); }
    const V on = _mm256_and_ps(ok, gt(p.m, set1(1e-5f))), lg = _mm256_and_ps(on, vlog(vmax(p.S, TINY) / vmax(p.m, TINY)));
    const V aS = _mm256_and_ps(on, sg * p.m * (ONE + p.qbar) * Si - arate * p.m * Si * Si), aQ = _mm256_and_ps(on, ZERO - sg * rate), am = _mm256_and_ps(on, sg * (lg - ONE - p.qbar) + arate * Si);
    for (int x = 0; x < 64; x++) {
        const V eon = gt(p.e[x], ZERO); if (_mm256_testz_ps(eon, eon)) continue; const V live = gt(p.L[x], ZERO), l1 = ONE - vmin(p.L[x], ONE);
        const V aL = _mm256_and_ps(eon, p.w[x] * (rate * A[x] + aS + aQ * p.q[x]) + am * _mm256_and_ps(gt(l1, TINY), p.pass / vmax(l1, TINY))), rwe = _mm256_and_ps(live, rate * p.w[x] * p.e[x]);
        const V ge = _mm256_and_ps(live, rate * p.w[x] * flip[x]) + aL * (ONE - p.none[x]); V pre[9], suf = ONE; pre[0] = ONE; for (int d = 0; d < 8; d++) pre[d + 1] = LEN[x][d] > 1 ? pre[d] * (ONE - p.any[x][d]) : pre[d];
        for (int d = 7; d >= 0; d--) { const int *r = RAY[x][d], n = LEN[x][d]; if (n < 2) continue; const V aAny = _mm256_and_ps(gt(ONE, p.any[x][d]), aL * p.e[x] * pre[d] * suf); suf = suf * (ONE - p.any[x][d]);
            V pr[7], aF[7], run = ONE, cum = ZERO; for (int k = 0; k + 1 < n; k++) { pr[k] = run; run = run * p.b[r[k]]; cum = cum + D[r[k]]; aF[k] = aAny + rwe * cum; ga[r[k + 1]] = ga[r[k + 1]] + aF[k] * run; }
            V ar = ZERO; for (int k = n - 2; k >= 0; k--) { ar = aF[k] * p.a[r[k + 1]] + (k + 2 < n ? ar * p.b[r[k + 1]] : ZERO); gb[r[k]] = gb[r[k]] + ar * pr[k]; } }
        ga[x] = ga[x] - ge; gb[x] = gb[x] - ge;
    }
    memcpy(la, ga, sizeof ga); memcpy(lb, gb, sizeof gb);
}
static V run_forward(Work &W, const V *a0, const V *b0, int &T, V *a, V *b) {
    memcpy(a, a0, 64 * sizeof(V)); memcpy(b, b0, 64 * sizeof(V)); V act = ZERO; int idle = 0;
    for (T = 0; T < MAXT; T++) { Ply &p = W.p[T]; memcpy(p.a, a, sizeof p.a); memcpy(p.b, b, sizeof p.b); V na[64], nb[64]; forward_ply(p, na, nb);
        const V busy = gt(p.m, set1(1e-3f)); idle = _mm256_testz_ps(busy, busy) ? idle + 1 : 0; if (idle >= 2) break;
        act = act + set1(T & 1 ? -1 : 1) * entropy(p); memcpy(a, na, sizeof na); memcpy(b, nb, sizeof nb); }
    return act;
}
// Values and gradients span many decades, so they are handed over as asinh(x).
static inline V vasinh(V x) { const V m = _mm256_andnot_ps(set1(-0.f), x), y = vlog(m + _mm256_sqrt_ps(m * m + ONE)); return _mm256_or_ps(y, _mm256_and_ps(set1(-0.f), x)); }
static const int FC = 8, FS = 5;
static void features8(Work &W, const u64 *P, const u64 *O, float **sq, float **sc) {
    alignas(32) float t[8]; V a0[64], b0[64], a[64], b[64], la[64], lb[64], g[64], g0[64], L0[64], L1[64];
    for (int x = 0; x < 64; x++) { for (int i = 0; i < 8; i++) t[i] = P[i] >> x & 1; a0[x] = _mm256_load_ps(t); for (int i = 0; i < 8; i++) t[i] = O[i] >> x & 1; b0[x] = _mm256_load_ps(t); g0[x] = L0[x] = L1[x] = ZERO; }
    for (auto &p : W.p) memset(p.q, 0, sizeof p.q);
    int T; V act = run_forward(W, a0, b0, T, a, b), s = set1(T & 1 ? -1 : 1); const V F0 = act + s * end_odds(a, b, la, lb); for (int x = 0; x < 64; x++) { la[x] = la[x] * s; lb[x] = lb[x] * s; }
    for (int k = T - 1; k >= 0; k--) { backward_ply(W.p[k], k & 1 ? -1 : 1, la, lb, g); memcpy(W.p[k].q, g, sizeof g); if (!k) memcpy(g0, g, sizeof g); }
    act = run_forward(W, a0, b0, T, a, b); s = set1(T & 1 ? -1 : 1); const V od = s * end_odds(a, b, nullptr, nullptr); if (T > 0) memcpy(L0, W.p[0].L, sizeof L0); if (T > 1) memcpy(L1, W.p[1].L, sizeof L1);
    V gm = ZERO, gn = ZERO; for (int x = 0; x < 64; x++) { const V on = gt(L0[x], TINY); gm = gm + _mm256_and_ps(on, g0[x]); gn = gn + _mm256_and_ps(on, ONE); } gm = gm / vmax(gn, ONE);
    for (int x = 0; x < 64; x++) { const V on = gt(L0[x], TINY); const V f[FC] = {a0[x], b0[x], _mm256_and_ps(on, ONE), vasinh(_mm256_and_ps(on, g0[x] - gm)), vasinh(la[x]), vasinh(lb[x]), s * (a[x] - b[x]), L1[x]}; for (int c = 0; c < FC; c++) { _mm256_store_ps(t, f[c]); for (int i = 0; i < 8; i++) sq[i][FC * x + c] = t[i]; } }
    const V o[3] = {F0, act + od, od}; for (int c = 0; c < 3; c++) { _mm256_store_ps(t, o[c]); for (int i = 0; i < 8; i++) sc[i][c] = t[i]; } for (int i = 0; i < 8; i++) { const int e = 64 - pc(P[i] | O[i]); sc[i][3] = e / 64.f; sc[i][4] = e & 1; }
}
extern "C" void scf8_features(int n, const u64 *P, const u64 *O, float *sq, float *sc) {
    std::vector<int> ord(n); std::iota(ord.begin(), ord.end(), 0); std::sort(ord.begin(), ord.end(), [&](int i, int j) { return pc(P[i] | O[i]) < pc(P[j] | O[j]); });   // same length together
#pragma omp parallel
    { Work W; std::vector<float> dq(64 * FC), ds(FS);
#pragma omp for schedule(dynamic, 4)
      for (int i = 0; i < n; i += 8) { u64 p[8], o[8]; float *q[8], *s[8]; for (int j = 0; j < 8; j++) { const int k = ord[std::min(i + j, n - 1)]; const bool real = i + j < n; p[j] = P[k]; o[j] = O[k]; q[j] = real ? sq + (size_t)k * 64 * FC : dq.data(); s[j] = real ? sc + (size_t)k * FS : ds.data(); } features8(W, p, o, q, s); } }
}
// Free energy only: sweeps 0 = uniform flow, 1 = after one backward pass.
static V values8(Work &W, const u64 *P, const u64 *O, int sweeps) {
    alignas(32) float t[8]; V a0[64], b0[64], a[64], b[64], la[64], lb[64], g[64];
    for (int x = 0; x < 64; x++) { for (int i = 0; i < 8; i++) t[i] = P[i] >> x & 1; a0[x] = _mm256_load_ps(t); for (int i = 0; i < 8; i++) t[i] = O[i] >> x & 1; b0[x] = _mm256_load_ps(t); }
    for (auto &p : W.p) memset(p.q, 0, sizeof p.q);
    for (int k = 0;; k++) { int T; const V act = run_forward(W, a0, b0, T, a, b), s = set1(T & 1 ? -1 : 1), v = act + s * end_odds(a, b, la, lb); if (k == sweeps) return v;
        for (int x = 0; x < 64; x++) { la[x] = la[x] * s; lb[x] = lb[x] * s; } for (int j = T - 1; j >= 0; j--) { backward_ply(W.p[j], j & 1 ? -1 : 1, la, lb, g); memcpy(W.p[j].q, g, sizeof g); } }
}
extern "C" void scf8_values(int n, const u64 *P, const u64 *O, int sweeps, float *v) {
    std::vector<int> ord(n); std::iota(ord.begin(), ord.end(), 0); std::sort(ord.begin(), ord.end(), [&](int i, int j) { return pc(P[i] | O[i]) < pc(P[j] | O[j]); });
#pragma omp parallel
    { Work W;
#pragma omp for schedule(dynamic, 4)
      for (int i = 0; i < n; i += 8) { u64 p[8], o[8]; alignas(32) float t[8]; for (int j = 0; j < 8; j++) { const int k = ord[std::min(i + j, n - 1)]; p[j] = P[k]; o[j] = O[k]; } _mm256_store_ps(t, values8(W, p, o, sweeps)); for (int j = 0; j < 8 && i + j < n; j++) v[ord[i + j]] = t[j]; } }
}
