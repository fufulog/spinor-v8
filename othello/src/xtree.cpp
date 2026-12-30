// The equation solved to adaptive depth. The equation itself supplies both rules, so there is nothing to tune:
//   which line to extend:  play a with probability proportional to 1 / X(s.a)
//   how to combine:        X(s) = sum_a 1 / X(s.a)
// Below the tree, X = exp(path entropy + log-odds) measured on the games that passed through that node.
#define NO_MAIN
#include "universal.cpp"
struct XN { S s; int r = 0, k = 0, first = -1, n = 0; bool end = false; double h = 0, w = 0, V = 0; uint8_t id = 0; };
template<class G> struct XTree {
    std::vector<XN> T; double qn[2][256], qh[2][256], qw[2][256]; bool pooled;
    static double leaf(const XN &c) { return c.h / c.n + std::log((c.w + .5) / (c.n - c.w + .5)); }
    // Share of the parent's X that a child starts with: an equal split.
    double share(const XN &p, const XN &c, double base) const { return c.end ? -c.V : (c.n ? (c.n * -c.V + base) / (c.n + 1) : base); }
    double base(const XN &p) const { return leaf(p) - std::log((double)p.k); }
    void refresh(int x) { XN &p = T[x]; if (p.end) return; if (p.first < 0) { p.V = leaf(p); return; }
        const double b = base(p); double top = -1e300; static thread_local double v[256]; for (int i = 0; i < p.k; i++) { v[i] = share(p, T[p.first + i], b); top = std::max(top, v[i]); }
        if (top > 900) { p.V = 1e3; return; } bool lost = true; for (int i = 0; i < p.k; i++) lost &= v[i] < -900; if (lost) { p.V = -1e3; return; }
        double z = 0; for (int i = 0; i < p.k; i++) z += std::exp(v[i] - top); p.V = top + std::log(z); }
    int run(const S &root, int sims, u64 &rng) {
        T.clear(); T.reserve(sims * 12 + 300); XN R; R.s = root; T.push_back(R); uint8_t id[256]; static thread_local double v[256], act[1024]; static thread_local int path[1024];
        for (int it = 0; it < sims; it++) {
            int d = 0, x = 0, len = 0; path[d++] = 0;
            while (!T[x].end && T[x].n > 0) {
                if (T[x].first < 0) { const S s = T[x].s; const int k = G::gen(s, id), f = T.size(); for (int i = 0; i < k; i++) { XN c; c.s = G::next(s, id[i]); c.id = id[i]; c.end = G::over(c.s, c.r); if (c.end) c.V = c.r * 1e3; T.push_back(c); } T[x].first = f; T[x].k = k; }
                const XN &p = T[x]; const double b = base(p); double top = -1e300; for (int i = 0; i < p.k; i++) { v[i] = share(p, T[p.first + i], b); top = std::max(top, v[i]); }
                double z = 0, vq = 0; for (int i = 0; i < p.k; i++) { const double q = v[i] - top; v[i] = std::exp(q); z += v[i]; vq += v[i] * q; }
                act[len++] = std::log(z) - vq / z; double u = uni(rng) * z; int i = 0; while (i + 1 < p.k && (u -= v[i]) >= 0) i++; x = p.first + i; path[d++] = x;
            }
            const int top_len = len; S s = T[x].s; int r = T[x].r; if (!T[x].end) while (!G::over(s, r) && len < 1000) { const int k = G::gen(s, id); act[len++] = std::log((double)k); s = G::next(s, id[(int)(uni(rng) * k)]); }
            double tail = 0; for (int t = len - 1; t >= top_len; t--) tail = act[t] - tail;             // from the leaf mover's point of view
            double win = (1 + ((len - top_len) & 1 ? -r : r)) * .5;
            for (int i = d - 1; i >= 0; i--) { XN &c = T[path[i]]; c.n++; c.h += tail; c.w += win; refresh(path[i]); if (i) { tail = act[i - 1] - tail; win = 1 - win; } }
            if (std::fabs(T[0].V) > 900) break;
        }
        const XN &p = T[0]; const double b = base(p); int best = 0; double bv = -1e300; for (int i = 0; i < p.k; i++) { const double q = share(p, T[p.first + i], b); if (q > bv) { bv = q; best = i; } } return best;
    }
};
template<class G> static void duel(const char *title, const std::vector<Item> &set, const std::vector<int> &budgets) {
    printf("%-20s", title);
    for (int g : budgets) { int a = 0, b = 0;
#pragma omp parallel reduction(+:a, b)
        { XTree<G> X;
#pragma omp for schedule(dynamic, 1)
          for (size_t i = 0; i < set.size(); i++) { const Item &it = set[i]; u64 rng = 99 + 7919 * i; const int top = *std::max_element(it.val.begin(), it.val.end()), k = it.id.size(); a += it.val[X.run(it.s, g * k, rng)] == top; b += it.val[uct<G>(it.s, g * k, rng)] == top; } }
        printf("  %5.1f / %5.1f", 100.0 * a / set.size(), 100.0 * b / set.size()); fflush(stdout); }
    printf("\n");
}
#ifndef NO_DUEL
int main(int argc, char **argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 500; const std::vector<int> g = {25, 100, 400, 1600, 6400};
    printf("%% of critical positions solved: equation / UCT, by games per candidate move\n%-20s", ""); for (int x : g) printf("  %13d", x); printf("\n");
    { typedef Line<3, 3, 3, false, false> T; duel<T>("tic-tac-toe", positions<T>(n, 1, 6, 11), g); }
    { typedef Line<3, 3, 3, false, true> T; duel<T>("misere tic-tac-toe", positions<T>(n, 1, 6, 12), g); }
    { typedef Line<7, 6, 4, true, false> T; std::vector<Item> set; FILE *f = fopen("../c4/labels.txt", "r"); char seq[64]; int sc[7];
      while (f && fscanf(f, "%63s", seq) == 1) { for (int c = 0; c < 7; c++) if (fscanf(f, "%d", sc + c) != 1) return 1; S s = T::start(); uint8_t id[256];
        for (char *p = seq; *p; p++) { const int k = T::gen(s, id); for (int i = 0; i < k; i++) if (id[i] / 7 == *p - '1') { s = T::next(s, id[i]); break; } }
        Item it; it.s = s; it.quiet = true; const int k = T::gen(s, id); int mn = 9, mx = -9; for (int i = 0; i < k; i++) { const int v = sc[id[i] / 7], u = (v > 0) - (v < 0); it.id.push_back(id[i]); it.val.push_back(u); mn = std::min(mn, u); mx = std::max(mx, u); } if (mn != mx) set.push_back(it); }
      duel<T>("connect four 7x6", set, g); }
    { typedef Hex<5> T; duel<T>("hex 5x5", positions<T>(n, 11, 16, 13), g); }
    { typedef Othello<6> T; duel<T>("othello 6x6", positions<T>(n, 14, 26, 14), g); }
    { typedef Domino<6, 6> T; duel<T>("domineering 6x6", positions<T>(n, 4, 12, 15), g); }
    { typedef Clobber<5, 5> T; duel<T>("clobber 5x5", positions<T>(n, 4, 12, 16), g); }
    { typedef Break<5, 5> T; duel<T>("breakthrough 5x5", positions<T>(n, 24, 40, 17, 22), g); }
}
#endif
