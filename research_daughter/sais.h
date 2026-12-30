// Linear-time SA-IS (Nong-Zhang-Chan 2009) suffix array construction in pure C11.
// Supports arbitrary byte arrays T[0..n-1] with sentinel T[n] = 0 (all T[i] > 0 or
// general alphabet >= 0 when called recursively on reduced problems).
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline int sais_is_lms(const uint8_t *t, int32_t i) {
    return i > 0 && ((t[i >> 3] >> (i & 7)) & 1) && !((t[(i - 1) >> 3] >> ((i - 1) & 7)) & 1);
}
static inline int sais_tget(const uint8_t *t, int32_t i) {
    return (t[i >> 3] >> (i & 7)) & 1;
}
static inline void sais_tset(uint8_t *t, int32_t i, int v) {
    if (v) t[i >> 3] |= (uint8_t)(1u << (i & 7));
    else   t[i >> 3] &= (uint8_t)~(1u << (i & 7));
}

static void sais_get_buckets(const int32_t *s, int32_t *bkt, int32_t n, int32_t K, int end) {
    memset(bkt, 0, (size_t)K * sizeof(int32_t));
    for (int32_t i = 0; i < n; i++) bkt[s[i]]++;
    int32_t sum = 0;
    for (int32_t i = 0; i < K; i++) {
        sum += bkt[i];
        bkt[i] = end ? sum : (sum - bkt[i]);
    }
}

static void sais_induce_l(const uint8_t *t, int32_t *SA, const int32_t *s, int32_t *bkt,
                          int32_t n, int32_t K) {
    sais_get_buckets(s, bkt, n, K, 0);
    for (int32_t i = 0; i < n; i++) {
        int32_t j = SA[i] - 1;
        if (j >= 0 && !sais_tget(t, j)) SA[bkt[s[j]]++] = j;
    }
}

static void sais_induce_s(const uint8_t *t, int32_t *SA, const int32_t *s, int32_t *bkt,
                          int32_t n, int32_t K) {
    sais_get_buckets(s, bkt, n, K, 1);
    for (int32_t i = n - 1; i >= 0; i--) {
        int32_t j = SA[i] - 1;
        if (j >= 0 && sais_tget(t, j)) SA[--bkt[s[j]]] = j;
    }
}

static void sais_core(const int32_t *s, int32_t *SA, int32_t n, int32_t K) {
    uint8_t *t = calloc((size_t)(n / 8 + 2), 1);
    int32_t *bkt = malloc((size_t)K * sizeof(int32_t));
    if (!t || !bkt) abort();

    sais_tset(t, n - 1, 1);
    if (n >= 2) sais_tset(t, n - 2, 0);
    for (int32_t i = n - 3; i >= 0; i--) {
        int v = (s[i] < s[i + 1]) || (s[i] == s[i + 1] && sais_tget(t, i + 1));
        sais_tset(t, i, v);
    }

    sais_get_buckets(s, bkt, n, K, 1);
    for (int32_t i = 0; i < n; i++) SA[i] = -1;
    for (int32_t i = 1; i < n; i++) {
        if (sais_is_lms(t, i)) SA[--bkt[s[i]]] = i;
    }
    sais_induce_l(t, SA, s, bkt, n, K);
    sais_induce_s(t, SA, s, bkt, n, K);

    int32_t n1 = 0;
    for (int32_t i = 0; i < n; i++) {
        if (sais_is_lms(t, SA[i])) SA[n1++] = SA[i];
    }
    for (int32_t i = n1; i < n; i++) SA[i] = -1;

    int32_t name = 0, prev = -1;
    for (int32_t i = 0; i < n1; i++) {
        int32_t pos = SA[i];
        int diff = 0;
        for (int32_t d = 0; d < n; d++) {
            if (prev == -1 || s[pos + d] != s[prev + d] ||
                sais_tget(t, pos + d) != sais_tget(t, prev + d)) {
                diff = 1;
                break;
            } else if (d > 0 && (sais_is_lms(t, pos + d) || sais_is_lms(t, prev + d))) {
                break;
            }
        }
        if (diff) { name++; prev = pos; }
        SA[n1 + (pos >> 1)] = name - 1;
    }

    int32_t *s1 = SA + n - n1;
    for (int32_t i = n - 1, j = n - 1; i >= n1; i--) {
        if (SA[i] >= 0) SA[j--] = SA[i];
    }

    if (name < n1) {
        sais_core(s1, SA, n1, name);
    } else {
        for (int32_t i = 0; i < n1; i++) SA[s1[i]] = i;
    }

    int32_t j = 0;
    for (int32_t i = 1; i < n; i++) {
        if (sais_is_lms(t, i)) s1[j++] = i;
    }
    for (int32_t i = 0; i < n1; i++) SA[i] = s1[SA[i]];
    for (int32_t i = n1; i < n; i++) SA[i] = -1;

    sais_get_buckets(s, bkt, n, K, 1);
    for (int32_t i = n1 - 1; i >= 0; i--) {
        int32_t p = SA[i];
        SA[i] = -1;
        SA[--bkt[s[p]]] = p;
    }
    sais_induce_l(t, SA, s, bkt, n, K);
    sais_induce_s(t, SA, s, bkt, n, K);

    free(bkt);
    free(t);
}

// Build SA[0..n] for byte string text[0..n-1] with unique sentinel 0 at index n.
// Maps all input bytes b -> (b == 0 ? 1 : b + 1) so sentinel 0 is strictly unique
// and smallest (alphabet K = 257). Wait: to preserve exact byte values 0..255 with
// document separator 0x01 and unique end sentinel 0x00, pass text in 1..255 and
// sentinel text[n] = 0!
static void sais_bytes(const uint8_t *text, int32_t *SA, int32_t n_with_sentinel) {
    int32_t *s = malloc((size_t)n_with_sentinel * sizeof(int32_t));
    if (!s) abort();
    for (int32_t i = 0; i < n_with_sentinel - 1; i++) s[i] = (int32_t)text[i] + 1;
    s[n_with_sentinel - 1] = 0;
    sais_core(s, SA, n_with_sentinel, 257);
    free(s);
}
