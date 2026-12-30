// One equation, any deterministic two-player game, no parameters and no game knowledge.
//
//   X(s) = sum_a 1 / X(s.a)          X = odds of winning for the side to move
//   log X(s) = max_pi min_pi' E[ sum_t (-1)^t H(pi_t) ] + log-odds(end)
//
// Solved on exact paths: play games with pi(a) ~ exp(q[side][a]); q[side][a] is the log-odds plus the signed
// future entropy of the games in which that side played a; repeat with twice as many games each round.
#include "games.h"
#include <vector>
#include <cstdio>
#include <string>
#include <omp.h>
static inline u64 mix(u64 &s) { u64 z = (s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
static inline double uni(u64 &s) { return (mix(s) >> 11) * (1.0 / (1ull << 53)); }
enum { ACTION = 1, ODDS = 2, GUIDE = 4 };

struct Field { double n[2][256], h[2][256], w[2][256], q[2][256], e[2][256]; void clear() { memset(this, 0, sizeof *this); for (auto &r : e) for (double &x : r) x = 1; } };

template<class G> static double functional(const S &root, int games, int mode, u64 &rng) {
    int r; if (G::over(root, r)) return r * 1e3;
    static thread_local Field F; F.clear(); double tn = 0, th = 0, tw = 0, eh = 0, ew = 0, en = 0;
    const int first = mode & GUIDE ? std::max(1, games / 16) : games; int done = 0;
    for (int batch = first; done < games; batch = std::min(games - done, std::max(1, done))) {      // 1/16, 1/16, 1/8, 1/4, 1/2 of the games
        eh = ew = en = 0;
        for (int g = 0; g < batch; g++) {
            S s = root; int len = 0; static thread_local uint8_t id[256], mv[512]; static thread_local double ent[513], p[256];
            while (!G::over(s, r)) {
                const int k = G::gen(s, id), side = len & 1; double tot = 0, sq = 0; int i = 0;
                if (mode & GUIDE) { for (int j = 0; j < k; j++) { p[j] = F.e[side][id[j]]; tot += p[j]; sq += p[j] * F.q[side][id[j]]; } double u = uni(rng) * tot; while (i + 1 < k && (u -= p[i]) >= 0) i++; ent[len] = (side ? -1 : 1) * (std::log(tot) - sq / tot); }
                else { i = (int)(uni(rng) * k); ent[len] = (side ? -1 : 1) * std::log((double)k); }
                mv[len++] = id[i]; s = G::next(s, id[i]); if (len == 512) { r = 0; break; }
            }
            const double win = (1 + (len & 1 ? -r : r)) * .5; double tail = 0;                     // win for the root's mover
            for (int t = len - 1; t >= 0; t--) { const int sd = t & 1, m = mv[t]; F.n[sd][m]++; F.h[sd][m] += tail; F.w[sd][m] += win; tail += ent[t]; }
            eh += tail; ew += win; en++;
        }
        th += eh; tw += ew; tn += en; done += batch;
        if (!(mode & GUIDE) || done >= games) continue;
        const double p0 = (tw + .5) / (tn + 1);
        for (int sd = 0; sd < 2; sd++) { double top = -1e30, hb = 0, hn = 0; for (int m = 0; m < 256; m++) { hb += F.h[sd][m]; hn += F.n[sd][m]; } hb /= std::max(1.0, hn);
            for (int m = 0; m < 256; m++) if (F.n[sd][m] > 0) { const double n = F.n[sd][m], w = F.w[sd][m]; double q = 0;
                if (mode & ACTION) q += (F.h[sd][m] + hb) / (n + 1); if (mode & ODDS) q += std::log((w + p0) / (n - w + 1 - p0));
                F.q[sd][m] = sd ? -q : q; top = std::max(top, F.q[sd][m]); }
            double base = (mode & ACTION ? hb : 0) + (mode & ODDS ? std::log(p0 / (1 - p0)) : 0); if (sd) base = -base; if (top < -1e29) top = base;
            for (int m = 0; m < 256; m++) { if (F.n[sd][m] == 0) F.q[sd][m] = base; F.q[sd][m] = std::max(F.q[sd][m] - top, -40.0); F.e[sd][m] = std::exp(F.q[sd][m]); } }
    }
    double v = 0; if (mode & ACTION) v += eh / en; if (mode & ODDS) v += std::log((ew + .5) / (en - ew + .5)); return v;
}
// log X with the exact sum for `depth` plies and the functional below it.
template<class G> static double logX(const S &s, int depth, int games, int mode, u64 &rng) {
    int r; if (G::over(s, r)) return r * 1e3; if (!depth) return functional<G>(s, games, mode, rng);
    uint8_t id[256]; const int k = G::gen(s, id); double v[256], top = -1e30; for (int i = 0; i < k; i++) { v[i] = -logX<G>(G::next(s, id[i]), depth - 1, games, mode, rng); top = std::max(top, v[i]); }
    double z = 0; for (int i = 0; i < k; i++) z += std::exp(v[i] - top); return top + std::log(z);
}
// ------------------------------------------------ control: ordinary UCT (UCB1, c = sqrt 2) with random playouts
struct Node { S s; int r = 0, k = 0, first = -1, n = 0; bool end = false; double w = 0; };
template<class G> static int uct(const S &root, int sims, u64 &rng) {
    static thread_local std::vector<Node> T; T.clear(); T.push_back({root}); T[0].end = G::over(root, T[0].r); uint8_t id[256];
    for (int it = 0; it < sims; it++) {
        int path[600], d = 0, x = 0; path[d++] = 0;
        while (!T[x].end && T[x].n > 0) {
            if (T[x].first < 0) { const S s = T[x].s; const int k = G::gen(s, id), f = T.size(); for (int i = 0; i < k; i++) { Node c; c.s = G::next(s, id[i]); c.end = G::over(c.s, c.r); T.push_back(c); } T[x].first = f; T[x].k = k; }
            double best = -1e30; int b = 0; const double L = std::log((double)T[x].n); for (int i = 0; i < T[x].k; i++) { const Node &c = T[T[x].first + i]; const double u = c.n ? c.w / c.n + std::sqrt(2 * L / c.n) : 1e9 + uni(rng); if (u > best) { best = u; b = T[x].first + i; } }
            x = b; path[d++] = x;
        }
        S s = T[x].s; int r = T[x].r, flip = 0; if (!T[x].end) while (!G::over(s, r)) { const int k = G::gen(s, id); s = G::next(s, id[(int)(uni(rng) * k)]); flip ^= 1; }
        double v = (1 + (flip ? -r : r)) * .5; v = 1 - v;                                       // node.w counts wins for the side that moved into it
        for (int i = d - 1; i >= 0; i--) { T[path[i]].n++; T[path[i]].w += v; v = 1 - v; }
    }
    int b = 0; for (int i = 1; i < T[0].k; i++) if (T[T[0].first + i].n > T[T[0].first + b].n) b = i; return b;
}
// ------------------------------------------------ exact solver for the answer key
struct Slot { u64 a, b; int8_t t, v; };
template<class G> static int solve(const S &s, int al, int be, std::vector<Slot> &tt, u64 &nodes) {
    int r; if (G::over(s, r)) return r; nodes++;
    u64 h = (s.a * 0x9E3779B97F4A7C15ull ^ (s.b + s.turn) * 0xC2B2AE3D27D4EB4Full); h ^= h >> 29; Slot &e = tt[h & (tt.size() - 1)];
    if (e.a == s.a && e.b == s.b && e.t / 4 == s.turn + 1) { const int f = e.t % 4; if (f == 0) return e.v; if (f == 1 && e.v >= be) return e.v; if (f == 2 && e.v <= al) return e.v; }
    uint8_t id[256]; const int k = G::gen(s, id); int best = -2, a0 = al;
    for (int i = 0; i < k && best < be && best < 1; i++) { const int v = -solve<G>(G::next(s, id[i]), -be, -al, tt, nodes); best = std::max(best, v); al = std::max(al, v); }
    tt[h & (tt.size() - 1)] = {s.a, s.b, (int8_t)((s.turn + 1) * 4 + (best >= be ? 1 : best <= a0 ? 2 : 0)), (int8_t)best}; return best;
}
struct Method { std::string name; int kind, mode, depth, games; };      // kind 0 equation, 1 UCT
struct Item { S s; std::vector<uint8_t> id; std::vector<int> val; bool quiet; };

template<class G> static void score(const char *title, const std::vector<Item> &set, const std::vector<Method> &ms) {
    double rnd = 0; int nq = 0; for (auto &it : set) { const int top = *std::max_element(it.val.begin(), it.val.end()); rnd += (double)std::count(it.val.begin(), it.val.end(), top) / it.val.size(); nq += it.quiet; }
    printf("%s: %zu critical positions (%d with no immediate win), random move %.1f%%\n", title, set.size(), nq, 100 * rnd / set.size());
    for (auto &m : ms) { int ok = 0, okq = 0; double t0 = omp_get_wtime();
#pragma omp parallel for schedule(dynamic, 1) reduction(+:ok, okq)
        for (size_t i = 0; i < set.size(); i++) { const Item &it = set[i]; u64 rng = 1234567 + 7919 * i; const int k = it.id.size(); int pick = 0;
            if (m.kind == 1) pick = uct<G>(it.s, m.games * k, rng);
            else { double best = -1e300; for (int j = 0; j < k; j++) { const double v = -logX<G>(G::next(it.s, it.id[j]), m.depth, m.games, m.mode, rng); if (v > best) { best = v; pick = j; } } }
            const bool good = it.val[pick] == *std::max_element(it.val.begin(), it.val.end()); ok += good; okq += good && it.quiet; }
        const double n = set.size(), p = ok / n, pq = nq ? (double)okq / nq : 0;
        printf("  %-46s %5.1f%% ±%.1f   quiet %5.1f%%   %.1fs\n", m.name.c_str(), 100 * p, 196 * std::sqrt(p * (1 - p) / n), 100 * pq, omp_get_wtime() - t0); fflush(stdout); }
}
template<class G> static std::vector<Item> positions(int want, int lo, int hi, u64 seed, int ttbits = 20) {
    std::vector<Item> out;
#pragma omp parallel
    { std::vector<Slot> tt(1ull << ttbits, Slot{0, 0, 0, 0}); u64 rng = seed + 1000003ull * omp_get_thread_num();
      for (;;) { size_t have;
#pragma omp critical
        have = out.size();
        if (have >= (size_t)want) break;
        S s = G::start(); const int stop = lo + (int)(uni(rng) * (hi - lo + 1)); int r; uint8_t id[256]; int t = 0;
        for (; t < stop && !G::over(s, r); t++) { const int k = G::gen(s, id); s = G::next(s, id[(int)(uni(rng) * k)]); }
        if (t < stop || G::over(s, r)) continue;
        Item it; it.s = s; it.quiet = true; const int k = G::gen(s, id); if (k < 2) continue; u64 nodes = 0; int mn = 9, mx = -9;
        for (int i = 0; i < k; i++) { const S c = G::next(s, id[i]); int rr; if (G::over(c, rr) && rr < 0) it.quiet = false; const int v = -solve<G>(c, -1, 1, tt, nodes); it.id.push_back(id[i]); it.val.push_back(v); mn = std::min(mn, v); mx = std::max(mx, v); }
        if (mn == mx) continue;
#pragma omp critical
        out.push_back(it); } }
    if ((int)out.size() > want) out.resize(want); return out;
}
#ifndef NO_MAIN
int main(int argc, char **argv) {
    const int g = argc > 1 ? atoi(argv[1]) : 400, n = argc > 2 ? atoi(argv[2]) : 500; const std::string only = argc > 3 ? argv[3] : "";
    const std::vector<Method> ms = {{"random games, win rate only", 0, ODDS, 0, g}, {"random games, action only", 0, ACTION, 0, g}, {"random games, action + odds", 0, ACTION | ODDS, 0, g},
        {"self-consistent, odds only", 0, ODDS | GUIDE, 0, g}, {"self-consistent, action + odds  (the equation)", 0, ACTION | ODDS | GUIDE, 0, g}, {"control: UCT, same number of games", 1, 0, 0, g}};
    printf("%d games per candidate move\n", g);
#define RUN(name, ...) if (only.empty() || only == name) { auto set = positions<__VA_ARGS__
    { typedef Line<3, 3, 3, false, false> T; if (only.empty() || only == "ttt") score<T>("tic-tac-toe", positions<T>(n, 1, 6, 11), ms); }
    { typedef Line<3, 3, 3, false, true> T; if (only.empty() || only == "misere") score<T>("misere tic-tac-toe", positions<T>(n, 1, 6, 12), ms); }
    { typedef Line<7, 6, 4, true, false> T; if (only.empty() || only == "c4") { std::vector<Item> set; FILE *f = fopen("../c4/labels.txt", "r"); char seq[64]; int sc[7];
        while (f && fscanf(f, "%63s", seq) == 1) { for (int c = 0; c < 7; c++) if (fscanf(f, "%d", sc + c) != 1) return 1; S s = T::start(); uint8_t id[256];
            for (char *p = seq; *p; p++) { const int k = T::gen(s, id); for (int i = 0; i < k; i++) if (id[i] / 7 == *p - '1') { s = T::next(s, id[i]); break; } }
            Item it; it.s = s; it.quiet = true; const int k = T::gen(s, id); int mn = 9, mx = -9; for (int i = 0; i < k; i++) { const int v = sc[id[i] / 7], u = (v > 0) - (v < 0); it.id.push_back(id[i]); it.val.push_back(u); mn = std::min(mn, u); mx = std::max(mx, u); int rr; if (T::over(T::next(s, id[i]), rr) && rr < 0) it.quiet = false; }
            if (mn != mx) set.push_back(it); }
        score<T>("connect four 7x6 (Pons labels)", set, ms); } }
    { typedef Hex<5> T; if (only.empty() || only == "hex") score<T>("hex 5x5", positions<T>(n, 6, 14, 13), ms); }
    { typedef Othello<6> T; if (only.empty() || only == "othello6") score<T>("othello 6x6", positions<T>(n, 14, 26, 14), ms); }
    { typedef Domino<6, 6> T; if (only.empty() || only == "domineering") score<T>("domineering 6x6", positions<T>(n, 4, 12, 15), ms); }
    { typedef Clobber<5, 5> T; if (only.empty() || only == "clobber") score<T>("clobber 5x5", positions<T>(n, 4, 12, 16), ms); }
    { typedef Break<5, 5> T; if (only.empty() || only == "breakthrough") score<T>("breakthrough 5x5", positions<T>(n, 8, 24, 17), ms); }
}
#endif
