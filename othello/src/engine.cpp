// Our own search: alpha-beta to a node budget, a small formula at the leaves, exact play near the end.
// The formula is linear in NF rule-level quantities; its constants vary linearly between NK knots in time.
#include "board.h"
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <omp.h>

static const int NF = 19, NK = 7, UNIT = 128, INF = 1 << 28;   // UNIT = one disc
static float knots[NK][NF];
static float W[65][NF];                                        // constants at each number of empty squares
static int version = 1;
static float CUT = 0, SIG[3] = {0, 0, 0};                      // selective search: width in standard errors, and the error law
static inline int shallow(int d) { return ((d / 2) & ~1) | (d & 1); }
static inline float spread(int d, int s, int e) { return (SIG[0] + SIG[1] * e) * powf(d - s, SIG[2]); }
static float LOG1P[65];
static const u64 CORNER = 0x8100000000000081ull, CLASS[10] = {
    0x8100000000000081ull, 0x4281000000008142ull, 0x2400810000810024ull, 0x1800008181000018ull, 0x0042000000004200ull,
    0x0024420000422400ull, 0x0018004242001800ull, 0x0000240000240000ull, 0x0000182424180000ull, 0x0000001818000000ull};

static inline u64 around(u64 b) {
    const u64 h = ((b & 0x7F7F7F7F7F7F7F7Full) << 1) | ((b & 0xFEFEFEFEFEFEFEFEull) >> 1) | b;
    return h | (h << 8) | (h >> 8);
}
// Edge discs joined to an own corner along the edge: they can never be flipped.
struct EdgeRuns { uint8_t t[256]; EdgeRuns() { for (int b = 0; b < 256; ++b) { int r = 0; for (int i = 0; i < 8 && b >> i & 1; ++i) r |= 1 << i; for (int i = 7; i >= 0 && b >> i & 1; --i) r |= 1 << i; t[b] = r; } } };
static const EdgeRuns RUN;
static inline u64 anchored(u64 b) {
    const u64 A = 0x0101010101010101ull, H = A << 7;
    return (u64)RUN.t[b & 255] | (u64)RUN.t[b >> 56] << 56 | _pdep_u64(RUN.t[_pext_u64(b, A)], A) | _pdep_u64(RUN.t[_pext_u64(b, H)], H);
}
static inline void features(u64 P, u64 O, float *f) {
    const u64 E = ~(P | O), mp = mobility(P, O), mo = mobility(O, P);
    f[0] = LOG1P[pc(mp)]; f[1] = LOG1P[pc(mo)];
    f[2] = LOG1P[pc(around(O) & E)]; f[3] = LOG1P[pc(around(P) & E)];
    for (int c = 0; c < 9; ++c) f[4 + c] = pc(P & CLASS[c]) - pc(O & CLASS[c]);
    const u64 open = around(E & CORNER), xsq = open & CLASS[4], csq = open & CLASS[1];
    f[13] = pc(P & xsq) - pc(O & xsq); f[14] = pc(P & csq) - pc(O & csq);
    f[15] = (P | O) & CORNER ? pc(anchored(P)) - pc(anchored(O)) : 0;
    f[16] = pc(mp & CORNER); f[17] = pc(mo & CORNER);
    f[18] = pc(E) & 1 ? 1 : -1;
}
static inline int evaluate(u64 P, u64 O) {
    alignas(32) float f[24] = {0}; features(P, O, f);
    const float *w = W[pc(~(P | O))]; float s = 0;
    for (int i = 0; i < NF; ++i) s += w[i] * f[i];
    const int v = (int)lrintf(s * UNIT);
    return v > 63 * UNIT ? 63 * UNIT : v < -63 * UNIT ? -63 * UNIT : v;
}
static inline int final_score(u64 P, u64 O) {                  // empty squares go to the winner
    const int a = pc(P), b = pc(O), e = 64 - a - b;
    return a > b ? a - b + e : a < b ? a - b - e : 0;
}

struct Entry { u64 P, O; int lo, hi; int8_t depth, move; int16_t ver; };
struct Search {
    std::vector<Entry> tt; long nodes = 0, limit = 0; bool stop = false;
    Search() : tt(1 << 18) { for (auto &e : tt) e = {0, 0, 0, 0, -1, PASS, 0}; }
    static inline u64 hash(u64 P, u64 O) { u64 h = P * 0x9E3779B97F4A7C15ull ^ (O * 0xC2B2AE3D27D4EB4Full); h ^= h >> 31; return h * 0xD6E8FEB86659FD93ull >> 46; }
    inline bool tick() { ++nodes; if (nodes > limit) stop = true; return stop; }

    struct Child { u64 P, O; int key; int8_t sq; };
    inline int expand(u64 P, u64 O, u64 m, int first, Child *c, bool deep) {
        int n = 0;
        for (; m; m &= m - 1) {
            const int sq = __builtin_ctzll(m); Child &k = c[n++]; k.sq = sq; play(P, O, sq, k.P, k.O);
            const u64 r = mobility(k.P, k.O);
            k.key = -(pc(r) * 4 + pc(r & CORNER) * 8) + ((1ull << sq) & CORNER ? 12 : 0);
            if (deep) k.key -= pc(around(k.O) & ~(k.P | k.O)) * 2;
            if (sq == first) k.key = INF;
        }
        for (int i = 1; i < n; ++i) { Child t = c[i]; int j = i; while (j && c[j - 1].key < t.key) { c[j] = c[j - 1]; --j; } c[j] = t; }
        return n;
    }
    // ---- fixed-depth search with the formula at the leaves ----
    int mid(u64 P, u64 O, int depth, int a, int b) {
        if (depth <= 0) { ++nodes; return evaluate(P, O); }
        if (tick()) return 0;
        const u64 m = mobility(P, O);
        if (!m) { if (!mobility(O, P)) return final_score(P, O) * UNIT; return -mid(O, P, depth, -b, -a); }
        Entry *t = depth >= 2 ? &tt[hash(P, O)] : nullptr; int first = PASS;
        if (t && t->P == P && t->O == O && t->ver == version) {
            first = t->move;
            if (t->depth == depth) { if (t->lo >= b) return t->lo; if (t->hi <= a) return t->hi; if (t->lo == t->hi) return t->lo; }
        }
        const int a0 = a; int best = -INF, mv = PASS;
        if (CUT > 0 && depth >= 4 && b == a + 1) {                  // a shallow look that misses the window by CUT errors settles the node
            const int e = 64 - pc(P | O), s = shallow(depth), g = (int)(CUT * spread(depth, s, e) * UNIT), now = evaluate(P, O); ++nodes;
            if (now >= b - g / 2 && b + g < 64 * UNIT) { const int v = mid(P, O, s, b + g - 1, b + g); if (stop) return 0; if (v >= b + g) return b; }
            if (now <= a + g / 2 && a - g > -64 * UNIT) { const int v = mid(P, O, s, a - g, a - g + 1); if (stop) return 0; if (v <= a - g) return a; }
        }
        if (depth == 1) {
            for (u64 r = m; r; r &= r - 1) { u64 p, o; play(P, O, __builtin_ctzll(r), p, o); ++nodes; int v;
                if (!(p | 0) || (!mobility(p, o) && !mobility(o, p))) v = -final_score(p, o) * UNIT; else v = -evaluate(p, o);
                if (v > best) { best = v; if (v >= b) break; } }
            return best;
        }
        Child c[34]; const int n = expand(P, O, m, first, c, depth >= 4);
        for (int i = 0; i < n; ++i) {
            int v;
            if (i == 0) v = -mid(c[i].P, c[i].O, depth - 1, -b, -a);
            else { v = -mid(c[i].P, c[i].O, depth - 1, -a - 1, -a); if (v > a && v < b && !stop) v = -mid(c[i].P, c[i].O, depth - 1, -b, -a); }
            if (stop) return 0;
            if (v > best) { best = v; mv = c[i].sq; if (v > a) a = v; if (a >= b) break; }
        }
        *t = {P, O, best > a0 ? best : -INF, best < b ? best : INF, (int8_t)depth, (int8_t)mv, (int16_t)version};
        return best;
    }
    // ---- exact play: final disc difference, window [a, b] ----
    int last(u64 P, u64 O, int a, int b, bool passed) {            // few empties: no tables, no ordering
        ++nodes; int best = -INF; const u64 E = ~(P | O);
        for (u64 r = E & around(O); r; r &= r - 1) {
            const int sq = __builtin_ctzll(r); const u64 f = flips(P, O, sq); if (!f) continue;
            const int v = -last(O ^ f, P ^ f ^ (1ull << sq), -b, -a, false);
            if (v > best) { best = v; if (v > a) a = v; if (a >= b) return best; }
        }
        if (best > -INF) return best;
        return passed ? final_score(P, O) : -last(O, P, -b, -a, true);
    }
    int solve(u64 P, u64 O, int a, int b, int *move = nullptr) {
        const int e = 64 - pc(P | O);
        if (e <= 5 && !move) return last(P, O, a, b, false);
        if (tick()) return 0;
        const u64 m = mobility(P, O);
        if (!m) { if (!mobility(O, P)) return final_score(P, O); return -solve(O, P, -b, -a); }
        Entry *t = e >= 8 ? &tt[hash(P, O)] : nullptr; int first = PASS;
        if (t && t->P == P && t->O == O) {
            first = t->move;
            if (t->depth == 100 && !move) { if (t->lo >= b) return t->lo; if (t->hi <= a) return t->hi; if (t->lo == t->hi) return t->lo; }
        }
        const int a0 = a; int best = -INF, mv = PASS; Child c[34]; const int n = expand(P, O, m, first, c, e >= 12);
        for (int i = 0; i < n; ++i) {
            int v;
            if (i == 0) v = -solve(c[i].P, c[i].O, -b, -a);
            else { v = -solve(c[i].P, c[i].O, -a - 1, -a); if (v > a && v < b && !stop) v = -solve(c[i].P, c[i].O, -b, -a); }
            if (stop) return 0;
            if (v > best) { best = v; mv = c[i].sq; if (v > a) a = v; if (a >= b) break; }
        }
        if (t) *t = {P, O, best > a0 ? best : -INF, best < b ? best : INF, 100, (int8_t)mv, (int16_t)version};
        if (move) *move = mv;
        return best;
    }
    // Deepest finished search inside the budget; near the end, prove win/draw/loss.
    int choose(u64 P, u64 O, long budget, int solve_at, int *score, int *reached) {
        const u64 m = mobility(P, O); *score = 0; *reached = 0; if (!m) return PASS;
        const int e = 64 - pc(P | O); int best = __builtin_ctzll(m);
        nodes = 0; stop = false; limit = e <= solve_at ? budget / 4 : budget;
        for (int d = 1; d < e; ++d) {
            Child c[34]; const Entry &t = tt[hash(P, O)]; const int n = expand(P, O, m, d > 1 ? best : (t.P == P && t.O == O ? t.move : PASS), c, true);
            int a = -INF, mv = best;
            for (int i = 0; i < n; ++i) {
                int v = i == 0 ? -mid(c[i].P, c[i].O, d - 1, -INF, INF) : -mid(c[i].P, c[i].O, d - 1, -a - 1, -a);
                if (i && v > a && !stop) v = -mid(c[i].P, c[i].O, d - 1, -INF, -a);
                if (stop) break;
                if (v > a) a = v, mv = c[i].sq;
            }
            if (stop) break;
            best = mv; *score = a; *reached = d;
            if (nodes > limit / 3) break;                         // the next depth would not finish
        }
        if (e <= solve_at) {
            stop = false; limit = nodes + budget; int mv = PASS;
            const int v = solve(P, O, -1, 1, &mv);
            if (!stop) { *reached = 100; *score = v * UNIT; if (v >= 0) best = mv; }  // if lost, keep the hardest-looking move
        }
        return best;
    }
};
static Search &mine() { static thread_local Search *s = new Search(); return *s; }

extern "C" {
void eg_select(float cut, float a, float b, float c) { CUT = cut; SIG[0] = a; SIG[1] = b; SIG[2] = c; ++version; }
int eg_sizes(int *nf, int *nk) { *nf = NF; *nk = NK; return 0; }
void eg_set(const float *k) {                                      // knots at 4, 12, ..., 52 empties
    for (int i = 0; i < 65; ++i) LOG1P[i] = log1pf(i);
    memcpy(knots, k, sizeof knots); ++version;
    for (int e = 0; e <= 64; ++e) { float x = (e - 4) / 8.f; x = x < 0 ? 0 : x > NK - 1 ? NK - 1 : x; int i = std::min((int)x, NK - 2); float t = x - i;
        for (int f = 0; f < NF; ++f) W[e][f] = (1 - t) * knots[i][f] + t * knots[i + 1][f]; }
}
void eg_table(const float *t) { for (int i = 0; i < 65; ++i) LOG1P[i] = log1pf(i); memcpy(W, t, sizeof W); ++version; }   // constants at every number of empty squares
void eg_features(int n, const u64 *P, const u64 *O, float *out) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) features(P[i], O[i], out + (long)i * NF);
}
void eg_eval(int n, const u64 *P, const u64 *O, float *out) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) out[i] = evaluate(P[i], O[i]) / (float)UNIT;
}
long eg_moves(int n, const u64 *P, const u64 *O, long budget, int solve_at, int threads, int8_t *mv, float *score, int *reached) {
    long total = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+ : total) num_threads(threads)
    for (int i = 0; i < n; ++i) { int s; Search &S = mine(); mv[i] = S.choose(P[i], O[i], budget, solve_at, &s, &reached[i]); score[i] = s / (float)UNIT; total += S.nodes; }
    return total;
}
// Value of each position in discs: exact when few squares are empty, else a depth-d search on the current constants.
long eg_values(int n, const u64 *P, const u64 *O, int depth, int exact_at, int threads, float *out) {
    long total = 0;
    #pragma omp parallel for schedule(dynamic, 16) reduction(+ : total) num_threads(threads)
    for (int i = 0; i < n; ++i) { Search &S = mine(); S.nodes = 0; S.limit = 1l << 60; S.stop = false;
        out[i] = 64 - pc(P[i] | O[i]) <= exact_at ? S.solve(P[i], O[i], -64, 64) : S.mid(P[i], O[i], depth, -INF, INF) / (float)UNIT; total += S.nodes; }
    return total;
}
}
