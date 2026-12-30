// Othello rules on bitboards. State = (P, O): P = discs of the side to move.
#pragma once
#include <cstdint>
#include <immintrin.h>

typedef uint64_t u64;
static const u64 NOT_EDGE_FILES = 0x7E7E7E7E7E7E7E7Eull;
static const int PASS = 64;

static inline int pc(u64 x) { return __builtin_popcountll(x); }

// One lane per axis: horizontal, vertical, and the two diagonals.
static inline __m256i axis_shift() { return _mm256_set_epi64x(9, 7, 8, 1); }
static inline __m256i axis_mask(u64 O) {
    const u64 m = O & NOT_EDGE_FILES;
    return _mm256_set_epi64x(m, m, O, m);
}
static inline u64 or_lanes(__m256i v) {
    __m128i x = _mm_or_si128(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return (u64)_mm_cvtsi128_si64(x) | (u64)_mm_extract_epi64(x, 1);
}

static inline u64 mobility(u64 P, u64 O) {
    const __m256i d = axis_shift(), d2 = _mm256_add_epi64(d, d), m = axis_mask(O);
    const __m256i p = _mm256_set1_epi64x(P);
    __m256i l = _mm256_and_si256(m, _mm256_sllv_epi64(p, d));
    __m256i r = _mm256_and_si256(m, _mm256_srlv_epi64(p, d));
    l = _mm256_or_si256(l, _mm256_and_si256(m, _mm256_sllv_epi64(l, d)));
    r = _mm256_or_si256(r, _mm256_and_si256(m, _mm256_srlv_epi64(r, d)));
    const __m256i ml = _mm256_and_si256(m, _mm256_sllv_epi64(m, d));
    const __m256i mr = _mm256_and_si256(m, _mm256_srlv_epi64(m, d));
    l = _mm256_or_si256(l, _mm256_and_si256(ml, _mm256_sllv_epi64(l, d2)));
    r = _mm256_or_si256(r, _mm256_and_si256(mr, _mm256_srlv_epi64(r, d2)));
    l = _mm256_or_si256(l, _mm256_and_si256(ml, _mm256_sllv_epi64(l, d2)));
    r = _mm256_or_si256(r, _mm256_and_si256(mr, _mm256_srlv_epi64(r, d2)));
    return or_lanes(_mm256_or_si256(_mm256_sllv_epi64(l, d), _mm256_srlv_epi64(r, d))) & ~(P | O);
}

static inline u64 flips(u64 P, u64 O, int sq) {
    const __m256i d = axis_shift(), d2 = _mm256_add_epi64(d, d), m = axis_mask(O);
    const __m256i p = _mm256_set1_epi64x(P), x = _mm256_set1_epi64x(1ull << sq);
    const __m256i zero = _mm256_setzero_si256();
    __m256i l = _mm256_and_si256(m, _mm256_sllv_epi64(x, d));
    __m256i r = _mm256_and_si256(m, _mm256_srlv_epi64(x, d));
    l = _mm256_or_si256(l, _mm256_and_si256(m, _mm256_sllv_epi64(l, d)));
    r = _mm256_or_si256(r, _mm256_and_si256(m, _mm256_srlv_epi64(r, d)));
    const __m256i ml = _mm256_and_si256(m, _mm256_sllv_epi64(m, d));
    const __m256i mr = _mm256_and_si256(m, _mm256_srlv_epi64(m, d));
    l = _mm256_or_si256(l, _mm256_and_si256(ml, _mm256_sllv_epi64(l, d2)));
    r = _mm256_or_si256(r, _mm256_and_si256(mr, _mm256_srlv_epi64(r, d2)));
    l = _mm256_or_si256(l, _mm256_and_si256(ml, _mm256_sllv_epi64(l, d2)));
    r = _mm256_or_si256(r, _mm256_and_si256(mr, _mm256_srlv_epi64(r, d2)));
    // A run only flips when one of our own discs closes it.
    const __m256i open_l = _mm256_cmpeq_epi64(_mm256_and_si256(p, _mm256_sllv_epi64(l, d)), zero);
    const __m256i open_r = _mm256_cmpeq_epi64(_mm256_and_si256(p, _mm256_srlv_epi64(r, d)), zero);
    return or_lanes(_mm256_or_si256(_mm256_andnot_si256(open_l, l), _mm256_andnot_si256(open_r, r)));
}

// Play sq for P and hand the turn over: the result is again (side to move, other).
static inline void play(u64 P, u64 O, int sq, u64 &nP, u64 &nO) {
    if (sq == PASS) { nP = O; nO = P; return; }
    const u64 f = flips(P, O, sq);
    nP = O ^ f;
    nO = P ^ f ^ (1ull << sq);
}

static const u64 START_P = (1ull << 28) | (1ull << 35);  // e4, d5
static const u64 START_O = (1ull << 27) | (1ull << 36);  // d4, e5
