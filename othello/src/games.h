// Rules only. Every game exposes the same four things, and nothing about strategy:
//   gen(s, ids)   legal moves (ids < 256)       next(s, id)   the position after a move, sides swapped
//   over(s, r)    finished? r = result for the side to move     start()
#pragma once
#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <immintrin.h>
typedef uint64_t u64;
struct S { u64 a, b; int turn; };                    // a = side to move, b = the other side
static inline int cnt(u64 x) { return __builtin_popcountll(x); }
static inline int low(u64 x) { return __builtin_ctzll(x); }
#define EACH(x, bits) for (u64 _m = (bits); _m; _m &= _m - 1) if (int x = low(_m); true)

template<int W, int H, int K, bool GRAV, bool MIS> struct Line {      // K in a row; misere = making the line loses
    static constexpr int C = H + 1;
    static u64 board() { u64 m = 0; for (int c = 0; c < W; c++) m |= ((1ull << H) - 1) << (c * C); return m; }
    static S start() { return {0, 0, 0}; }
    static bool line(u64 p) { for (int d : {1, H, H + 1, H + 2}) { u64 m = p; for (int i = 1; i < K; i++) m &= p >> (d * i); if (m) return true; } return false; }
    static bool over(const S &s, int &r) { if (line(s.b)) { r = MIS ? 1 : -1; return true; } r = 0; return (s.a | s.b) == board(); }
    static int gen(const S &s, uint8_t *id) { const u64 occ = s.a | s.b; int n = 0;
        if (GRAV) { for (int c = 0; c < W; c++) { const int h = cnt(occ >> (c * C) & ((1ull << H) - 1)); if (h < H) id[n++] = c * C + h; } }
        else EACH(x, board() & ~occ) id[n++] = x;
        return n; }
    static S next(const S &s, int x) { return {s.b, s.a | 1ull << x, s.turn ^ 1}; }
};
template<int N> struct Hex {                          // turn 0 joins top to bottom, turn 1 joins left to right
    static u64 all() { return N * N == 64 ? ~0ull : (1ull << (N * N)) - 1; }
    static u64 col(int c) { u64 m = 0; for (int r = 0; r < N; r++) m |= 1ull << (r * N + c); return m; }
    static S start() { return {0, 0, 0}; }
    static bool joined(u64 p, int t) { static const u64 L = col(0), Rr = col(N - 1), top = (1ull << N) - 1, bot = top << (N * (N - 1));
        u64 f = p & (t ? L : top), goal = t ? Rr : bot;
        for (;;) { if (f & goal) return true; const u64 g = (f | (f << N) | (f >> N) | ((f & ~Rr) << 1) | ((f & ~L) >> 1) | ((f & ~Rr) >> (N - 1)) | ((f & ~L) << (N - 1))) & p; if (g == f) return false; f = g; } }
    static bool over(const S &s, int &r) { r = -1; return joined(s.b, s.turn ^ 1); }
    static int gen(const S &s, uint8_t *id) { int n = 0; EACH(x, all() & ~(s.a | s.b)) id[n++] = x; return n; }
    static S next(const S &s, int x) { return {s.b, s.a | 1ull << x, s.turn ^ 1}; }
};
template<int W, int H> struct Domino {                // domineering: turn 0 places upright, turn 1 flat; stuck = lost
    static u64 all() { return W * H == 64 ? ~0ull : (1ull << (W * H)) - 1; }
    static u64 notright() { u64 m = 0; for (int r = 0; r < H; r++) for (int c = 0; c + 1 < W; c++) m |= 1ull << (r * W + c); return m; }
    static S start() { return {0, 0, 0}; }
    static u64 places(const S &s) { static const u64 nr = notright(); const u64 e = all() & ~s.a; return s.turn ? e & (e >> 1) & nr : e & (e >> W); }
    static bool over(const S &s, int &r) { r = -1; return !places(s); }
    static int gen(const S &s, uint8_t *id) { int n = 0; EACH(x, places(s)) id[n++] = x; return n; }
    static S next(const S &s, int x) { return {s.a | 1ull << x | 1ull << (s.turn ? x + 1 : x + W), 0, s.turn ^ 1}; }
};
template<int W, int H> struct Clobber {               // step onto a neighbouring enemy stone and take it; stuck = lost
    static S start() { S s{0, 0, 0}; for (int r = 0; r < H; r++) for (int c = 0; c < W; c++) ((r + c) & 1 ? s.b : s.a) |= 1ull << (r * W + c); return s; }
    static int gen(const S &s, uint8_t *id) { int n = 0; EACH(x, s.a) { const int c = x % W, r = x / W;
        if (c + 1 < W && s.b >> (x + 1) & 1) id[n++] = x * 4; if (c && s.b >> (x - 1) & 1) id[n++] = x * 4 + 1;
        if (r + 1 < H && s.b >> (x + W) & 1) id[n++] = x * 4 + 2; if (r && s.b >> (x - W) & 1) id[n++] = x * 4 + 3; } return n; }
    static bool over(const S &s, int &r) { uint8_t id[256]; r = -1; return !gen(s, id); }
    static S next(const S &s, int m) { static const int d[4] = {1, -1, W, -W}; const int x = m >> 2, y = x + d[m & 3]; return {s.b & ~(1ull << y), (s.a & ~(1ull << x)) | 1ull << y, s.turn ^ 1}; }
};
template<int W, int H> struct Break {                 // breakthrough: pawns race to the far row, take diagonally. Mover always goes up.
    static S start() { S s{0, 0, 0}; for (int c = 0; c < W; c++) for (int r = 0; r < 2; r++) { s.a |= 1ull << (r * W + c); s.b |= 1ull << ((H - 1 - r) * W + c); } return s; }
    static u64 flip(u64 x) { u64 y = 0; for (int r = 0; r < H; r++) y |= (x >> (r * W) & ((1ull << W) - 1)) << ((H - 1 - r) * W); return y; }
    static bool over(const S &s, int &r) { r = -1; return (s.b & ((1ull << W) - 1)) || !s.a; }
    static int gen(const S &s, uint8_t *id) { int n = 0; EACH(x, s.a) { const int c = x % W, y = x + W; if (y >= W * H) continue;
        if (!((s.a | s.b) >> y & 1)) id[n++] = x * 3; if (c && !(s.a >> (y - 1) & 1)) id[n++] = x * 3 + 1; if (c + 1 < W && !(s.a >> (y + 1) & 1)) id[n++] = x * 3 + 2; } return n; }
    static S next(const S &s, int m) { static const int d[3] = {W, W - 1, W + 1}; const int x = m / 3, y = x + d[m % 3]; const u64 a = (s.a & ~(1ull << x)) | 1ull << y; return {flip(s.b & ~(1ull << y)), flip(a), s.turn ^ 1}; }
};
template<int N> struct Othello {                      // N x N in the middle of an 8 x 8 word; id 255 = forced pass
    static u64 all() { u64 m = 0; const int o = (8 - N) / 2; for (int r = 0; r < N; r++) for (int c = 0; c < N; c++) m |= 1ull << ((r + o) * 8 + c + o); return m; }
    static S start() { return {1ull << 28 | 1ull << 35, 1ull << 27 | 1ull << 36, 0}; }
    static u64 mob(u64 p, u64 o) { static const u64 A = all(); static const int sh[4] = {1, 8, 7, 9}; u64 m = 0;
        for (int d = 0; d < 4; d++) { const u64 q = d == 1 ? o : o & 0x7e7e7e7e7e7e7e7eull; const int k = sh[d]; u64 f = q & (p << k), g = q & (p >> k);
            for (int i = 0; i < N - 3; i++) { f |= q & (f << k); g |= q & (g >> k); } m |= f << k | g >> k; } return m & A & ~(p | o); }
    static bool over(const S &s, int &r) { if (mob(s.a, s.b) || mob(s.b, s.a)) return false; const int d = cnt(s.a) - cnt(s.b); r = (d > 0) - (d < 0); return true; }
    static int gen(const S &s, uint8_t *id) { int n = 0; EACH(x, mob(s.a, s.b)) id[n++] = x; if (!n) id[n++] = 255; return n; }
    static S next(const S &s, int x) { if (x == 255) return {s.b, s.a, s.turn ^ 1}; const u64 b = 1ull << x; u64 fl = 0; static const int sh[4] = {1, 8, 7, 9};
        for (int d = 0; d < 4; d++) { const u64 q = d == 1 ? s.b : s.b & 0x7e7e7e7e7e7e7e7eull; const int k = sh[d]; u64 f = q & (b << k), g = q & (b >> k);
            for (int i = 0; i < N - 3; i++) { f |= q & (f << k); g |= q & (g >> k); } if (s.a & (f << k)) fl |= f; if (s.a & (g >> k)) fl |= g; }
        return {s.b & ~fl, s.a | b | fl, s.turn ^ 1}; }
};
