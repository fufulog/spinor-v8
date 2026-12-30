// The equation on 8x8 Othello, solved to adaptive depth. No parameters, no exploration constant, no opening or edge knowledge.
//   1. two-point boundary problem at the root (scf.cpp): density forward, value backward -> guide q_t(x)
//   2. inside the tree: X(s) = sum_a 1/X(s.a); extend a with probability proportional to 1/X(s.a)
//   3. below the tree: exact games guided by q, giving X = exp(path entropy + log-odds)
#include "scf.cpp"
struct Nd { u64 P, O; float h = 0, w = 0; double V = 0; int n = 0, first = -1; float prior = 0; short k = 0; signed char end = 2; uint8_t sq = 64; };   // end: 2 = open, else result for the mover
struct Tree {
    std::vector<Nd> T; Guide G; bool guided;
    static double leaf(const Nd &c) { return c.h / c.n + std::log((c.w + .5) / (c.n - c.w + .5)); }
    static Nd make(u64 P, u64 O, int sq) { Nd c; c.P = P; c.O = O; c.sq = sq; if (!mobility(P, O) && !mobility(O, P)) { const int d = pc(P) - pc(O); c.end = (d > 0) - (d < 0); c.V = 1e3 * c.end; } return c; }
    static double share(const Nd &c, double base) { return c.end != 2 ? -c.V : c.n ? (c.n * -c.V + base + c.prior) / (c.n + 1) : base + c.prior; }
    void expand(int x, int t) { const u64 P = T[x].P, O = T[x].O, m = mobility(P, O); const int f = T.size(); int k = 0;
        if (!m) { T.push_back(make(O, P, 64)); k = 1; } else { double top = -1e30, z = 0; for (u64 q = m; q; q &= q - 1) top = std::max(top, (double)G.q[t][__builtin_ctzll(q)]);
            for (u64 q = m; q; q &= q - 1) z += std::exp(G.q[t][__builtin_ctzll(q)] - top);
            for (u64 q = m; q; q &= q - 1) { const int s = __builtin_ctzll(q); u64 a, b; play(P, O, s, a, b); Nd c = make(a, b, s); c.prior = G.q[t][s] - top - std::log(z); T.push_back(c); k++; } }
        T[x].first = f; T[x].k = k; }
    void refresh(int x) { Nd &p = T[x]; if (p.end != 2) return; if (p.first < 0) { p.V = leaf(p); return; } const double b = leaf(p); double v[40], top = -1e300; bool lost = true;
        for (int i = 0; i < p.k; i++) { v[i] = share(T[p.first + i], b); top = std::max(top, v[i]); lost &= v[i] < -900; }
        if (top > 900) { p.V = 1e3; return; } if (lost) { p.V = -1e3; return; } double z = 0; for (int i = 0; i < p.k; i++) z += std::exp(v[i] - top); p.V = top + std::log(z); }
    // Returns the chosen square; logx (optional) gets log X of the root.
    int run(Work &W, u64 P, u64 O, int sims, int sweeps, u64 &rng, double *logx) {
        if (sweeps >= 0) make_guide(W, P, O, sweeps, 1.0, G); else { memset(G.q, 0, sizeof G.q); for (auto &r : G.w) for (float &v : r) v = 1; }
        T.clear(); T.reserve((size_t)sims * 10 + 100); T.push_back(make(P, O, 64)); int path[140]; double ent[140];
        for (int it = 0; it < sims; it++) { int d = 0, x = 0; path[d++] = 0;
            while (T[x].end == 2 && T[x].n > 0) { if (T[x].first < 0) expand(x, d - 1); const Nd &p = T[x]; const double b = leaf(p); double v[40], top = -1e300, z = 0, q = 0; for (int i = 0; i < p.k; i++) { v[i] = share(T[p.first + i], b); top = std::max(top, v[i]); }
                for (int i = 0; i < p.k; i++) { const double g = v[i] - top; v[i] = std::exp(g); z += v[i]; q += v[i] * g; } ent[d - 1] = std::log(z) - q / z; double u = (mix(rng) >> 11) * (1.0 / (1ull << 53)) * z; int i = 0; while (i + 1 < p.k && (u -= v[i]) >= 0) i++; x = p.first + i; path[d++] = x; }
            double tail = 0, win; if (T[x].end != 2) win = (1 + T[x].end) * .5; else { int r; tail = game_from(T[x].P, T[x].O, d - 1, rng, r); win = (1 + r) * .5; }
            for (int i = d - 1; i >= 0; i--) { Nd &c = T[path[i]]; c.n++; c.h += tail; c.w += win; refresh(path[i]); if (i) { tail = ent[i - 1] - tail; win = 1 - win; } }
            if (std::fabs(T[0].V) > 900) break; }
        const Nd &p = T[0]; const double b = leaf(p); int best = 0; double bv = -1e300; for (int i = 0; i < p.k; i++) { const double q = share(T[p.first + i], b); if (q > bv) { bv = q; best = i; } } if (logx) *logx = p.V; return T[p.first + best].sq; }
    double game_from(u64 p, u64 o, int t0, u64 &rng, int &result) {      // one guided game; action and result for the side to move here
        double act = 0; float w[34], qq[34]; int sq[34];
        for (int t = 0;; t++) { const u64 m = mobility(p, o); if (!m) { if (!mobility(o, p)) { const int d = pc(p) - pc(o); result = (t & 1 ? -1 : 1) * ((d > 0) - (d < 0)); return act; } std::swap(p, o); continue; }
            const int tt = std::min(t0 + t, MAXT + 7); int n = 0; float s = 0, sm = 0; for (u64 k = m; k; k &= k - 1) { const int x = __builtin_ctzll(k); sq[n] = x; qq[n] = G.q[tt][x]; w[n] = G.w[tt][x]; s += w[n]; sm += w[n] * qq[n]; n++; }
            if (s < 1e-20f) { float top = -1e30f; for (int i = 0; i < n; i++) top = std::max(top, qq[i]); s = sm = 0; for (int i = 0; i < n; i++) { const float q = qq[i] - top; w[i] = std::exp(q); s += w[i]; sm += w[i] * q; } }
            act += (t & 1 ? -1 : 1) * (std::log((double)s) - sm / s); float r = (float)((mix(rng) >> 40) * (1.0 / (1 << 24))) * s; int i = 0; while (i + 1 < n && (r -= w[i]) >= 0) i++; u64 np, no; play(p, o, sq[i], np, no); p = np; o = no; } }
};
extern "C" void xs_moves(int n, const u64 *P, const u64 *O, int sims, int sweeps, u64 seed, signed char *mv, double *logx) {
#pragma omp parallel
    { Work W; Tree T;
#pragma omp for schedule(dynamic, 1)
      for (int i = 0; i < n; i++) { u64 rng = seed * 0x9E3779B97F4A7C15ull ^ P[i] * 31 ^ O[i]; mv[i] = T.run(W, P[i], O[i], sims, sweeps, rng, logx + i); } }
}
