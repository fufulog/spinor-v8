// Pure-CPU unit test for the body-only prompt-masked SFT batch sampler
// (blood_prim_sft_v2.bin) before wiring it into src/engine_v2.c.
// Compile & run with: ftlc run v7/test_prim_mask.c
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t s; } Rng;
static uint64_t rng_u64(Rng *r) {
    uint64_t z = (r->s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

typedef struct {
    size_t off;    // start byte in raw file
    size_t len;    // length up to (excluding) NUL terminator
    size_t split;  // index of FIRST body byte (after "pub fn ... {\n" or "{")
    size_t hdr_len;// length of "namespace sandbox\n\n" prefix (19)
} PrimEp;

typedef struct {
    uint8_t *data;
    size_t len;
    PrimEp *eps;
    size_t n_eps;
} PrimIndex;

static size_t find_sub(const uint8_t *buf, size_t len, size_t start, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0 || start + nlen > len) return (size_t)-1;
    for (size_t i = start; i + nlen <= len; i++) {
        if (memcmp(buf + i, needle, nlen) == 0) return i;
    }
    return (size_t)-1;
}

static PrimIndex prim_index_build(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    assert(sz > 0);
    uint8_t *data = (uint8_t *)malloc((size_t)sz);
    assert(data && fread(data, 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);

    size_t cap = 8192, n = 0;
    PrimEp *eps = (PrimEp *)malloc(cap * sizeof(PrimEp));
    assert(eps);

    const char *hdr = "namespace sandbox\n\n";
    size_t hdr_len = strlen(hdr);
    size_t off = 0;
    while (off < (size_t)sz) {
        size_t end = off;
        while (end < (size_t)sz && data[end] != 0) end++;
        if (end > off) {
            size_t elen = end - off;
            const uint8_t *ep = data + off;
            if (elen > hdr_len && memcmp(ep, hdr, hdr_len) == 0) {
                size_t pfn = find_sub(ep, elen, hdr_len - 1, "\npub fn ");
                if (pfn != (size_t)-1) {
                    size_t ob_nl = find_sub(ep, elen, pfn + 8, "{\n");
                    size_t split = (size_t)-1;
                    if (ob_nl != (size_t)-1) {
                        split = ob_nl + 2;
                    } else {
                        size_t ob = find_sub(ep, elen, pfn + 8, "{");
                        if (ob != (size_t)-1) split = ob + 1;
                    }
                    if (split != (size_t)-1 && split >= 20 && split + 2 < elen) {
                        if (n == cap) {
                            cap *= 2;
                            eps = (PrimEp *)realloc(eps, cap * sizeof(PrimEp));
                            assert(eps);
                        }
                        eps[n++] = (PrimEp){off, elen, split, hdr_len};
                    }
                }
            }
        }
        off = end + 1;
    }
    return (PrimIndex){data, (size_t)sz, eps, n};
}

// Samples B sequences of length T with 100% causal body-only prompt masking:
//   - 80%: single standalone function starting at pos=0 (exact match to prompts 0..13)
//   - 20%: helper function + target function in same namespace sandbox (matches prompts 14..17),
//          masking all of helper + target prompt, training ONLY on target body!
// Returns exact valid_tokens count (> 0).
static int sample_prim_masked_batch(const PrimIndex *pi, int B, int T, Rng *rng, int *hx, int *hy) {
    int valid = 0;
    uint8_t *tmp = (uint8_t *)malloc((size_t)T + 2);
    assert(tmp);
    for (int b = 0; b < B; b++) {
        int *rx = hx + (size_t)b * (size_t)T;
        int *ry = hy + (size_t)b * (size_t)T;
        for (int t = 0; t < T; t++) { rx[t] = '\n'; ry[t] = -1; }

        size_t idx = (size_t)(rng_u64(rng) % (uint64_t)pi->n_eps);
        PrimEp e = pi->eps[idx];
        size_t tot = 0, split = 0;

        // 20% chance: prepend a random helper function if both fit within T bytes
        int use_pair = ((rng_u64(rng) % 5ULL) == 0ULL);
        if (use_pair) {
            size_t h_idx = (size_t)(rng_u64(rng) % (uint64_t)pi->n_eps);
            PrimEp h = pi->eps[h_idx];
            size_t body2_len = e.len - e.hdr_len;
            if (h_idx != idx && h.len + 1 + body2_len <= (size_t)T) {
                memcpy(tmp, pi->data + h.off, h.len);
                tmp[h.len] = '\n';
                memcpy(tmp + h.len + 1, pi->data + e.off + e.hdr_len, body2_len);
                tot = h.len + 1 + body2_len;
                split = h.len + 1 + (e.split - e.hdr_len);
            }
        }
        if (tot == 0) {
            tot = e.len <= (size_t)T ? e.len : (size_t)T;
            memcpy(tmp, pi->data + e.off, tot);
            split = e.split;
        }
        assert(split >= 1 && split < tot);
        for (size_t t = 0; t < tot && (int)t < T; t++) rx[t] = (int)tmp[t];
        // Mask prompt predictions [0 .. split-2]; unmask body predictions [split-1 .. tot-2]
        for (size_t t = split - 1; t + 1 < tot && (int)t < T; t++) {
            ry[t] = (int)tmp[t + 1];
            valid++;
        }
    }
    free(tmp);
    return valid;
}

int main(void) {
    PrimIndex pi = prim_index_build("data/blood_prim_sft_v2.bin");
    printf("Parsed %zu / 6414 verified episodes cleanly.\n", pi.n_eps);
    assert(pi.n_eps == 6414);

    // Check every single episode's boundary properties
    size_t max_len = 0, min_body = 999999;
    for (size_t i = 0; i < pi.n_eps; i++) {
        PrimEp e = pi.eps[i];
        const uint8_t *ep = pi.data + e.off;
        assert(e.len <= 1024);
        assert(ep[e.split - 1] == '\n' || ep[e.split - 1] == '{');
        assert(ep[e.len - 2] == '}' && ep[e.len - 1] == '\n');
        if (e.len > max_len) max_len = e.len;
        if (e.len - e.split < min_body) min_body = e.len - e.split;
    }
    printf("All %zu episodes verified: max_len=%zu, min_body=%zu.\n", pi.n_eps, max_len, min_body);

    // Stress-test 2,000 batches of B=8, T=1024 (16,000 rows)
    const int B = 8, T = 1024;
    int *hx = (int *)malloc((size_t)B * T * sizeof(int));
    int *hy = (int *)malloc((size_t)B * T * sizeof(int));
    Rng rng = {12345ULL};
    long long tot_valid = 0, tot_pos = 0, pair_rows = 0;
    for (int step = 0; step < 2000; step++) {
        int v = sample_prim_masked_batch(&pi, B, T, &rng, hx, hy);
        int cnt = 0;
        for (int b = 0; b < B; b++) {
            int *rx = hx + (size_t)b * T;
            int *ry = hy + (size_t)b * T;
            int first_unmasked = -1, last_unmasked = -1;
            int seen_unmasked = 0, seen_tail_mask = 0;
            int n_pubfn = 0;
            for (int t = 0; t < T; t++) {
                assert(rx[t] >= 0 && rx[t] < 256);
                if (t >= 8 && rx[t-7]=='\n' && rx[t-6]=='p' && rx[t-5]=='u' && rx[t-4]=='b' &&
                    rx[t-3]==' ' && rx[t-2]=='f' && rx[t-1]=='n' && rx[t]==' ') n_pubfn++;
                if (ry[t] >= 0) {
                    assert(ry[t] < 256);
                    assert(!seen_tail_mask); // unmasked region must be a single contiguous block!
                    if (first_unmasked < 0) first_unmasked = t;
                    last_unmasked = t;
                    seen_unmasked = 1;
                    cnt++;
                } else {
                    assert(ry[t] == -1);
                    if (seen_unmasked) seen_tail_mask = 1;
                }
            }
            assert(first_unmasked >= 19);
            assert(rx[first_unmasked] == '\n' || rx[first_unmasked] == '{');
            assert(last_unmasked > first_unmasked);
            assert(rx[last_unmasked] == '}' && ry[last_unmasked] == '\n');
            if (n_pubfn >= 2) pair_rows++;
        }
        assert(cnt == v && v > 0);
        tot_valid += v;
        tot_pos += (long long)B * T;
    }
    printf("2,000 batches (16,000 rows) PASS: mean valid_tokens/row=%.1f (%.1f%% of T=%d), 2-fn helper rows=%lld (%.1f%%)\n",
           (double)tot_valid / 16000.0, 100.0 * (double)tot_valid / (double)tot_pos, T,
           pair_rows, 100.0 * (double)pair_rows / 16000.0);
    free(hx); free(hy); free(pi.eps); free(pi.data);
    return 0;
}
