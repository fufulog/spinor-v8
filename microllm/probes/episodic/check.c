#include "copy_cache.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void push(CopyCache *c, const char *s) {
    while (*s)
        copy_observe(c, (uint8_t)*s++);
}

int main(void) {
    CopyCache c = {0};
    assert(!copy_predict(&c).len);
    push(&c, "abcdefghX/abcdefgh");
    CopyPrediction first = copy_predict(&c);
    assert(first.len == 8 && first.source == 8 && first.byte == 'X');
    push(&c, "Y/abcdefgh");
    assert(copy_predict(&c).byte == 'Y'); // most recent on a tie
    push(&c, "X/123abcdefghA/987abcdefghB/123abcdefgh");
    assert(copy_predict(&c).byte == 'A'); // length over recency

    memset(&c, 0, sizeof(c));
    push(&c, "abcdefghX");
    for (int i = 0; i < COPY_RING; i++)
        copy_observe(&c, 0);
    push(&c, "abcdefgh");
    assert(!copy_predict(&c).len); // overwritten ring bytes
    push(&c, "Q/abcdefgh");
    assert(copy_predict(&c).byte == 'Q');
    memset(&c, 0, sizeof(c));
    push(&c, "abcdefgh");
    assert(!copy_predict(&c).len); // no cross-file recovery

    // Independently check the source and every matched byte through multiple wraps.
    static uint8_t buf[3 * COPY_RING];
    memset(&c, 0, sizeof(c));
    unsigned state = 58, copies = 0;
    for (unsigned i = 0; i < sizeof(buf); i++) {
        CopyPrediction p = copy_predict(&c);
        if (p.len) {
            copies++;
            assert(p.source < i && p.source >= p.len && p.len <= COPY_MAX && p.len >= COPY_MIN);
            assert(i - p.source + p.len <= COPY_RING && buf[p.source] == p.byte);
            assert(!memcmp(buf + p.source - p.len, buf + i - p.len, p.len));
        }
        state = state * 1664525u + 1013904223u;
        buf[i] = i > 101 && (state >> 28) > 0 ? buf[i - 101] : (uint8_t)(state >> 24);
        copy_observe(&c, buf[i]);
    }
    assert(copies > 10000);

    // Probability of a causal sequence must equal the uniform mixture of the
    // complete fixed-gate sequence probabilities. Updating before scoring fails.
    CopyGate g = {0};
    double joint = 1, ref[COPY_LEVELS], expected = 0;
    for (int j = 0; j < COPY_LEVELS; j++)
        ref[j] = 1;
    double prior = copy_weight(&g, 8);
    assert(copy_weight(&g, 0) == 0);
    for (int i = 0; i < 24; i++) {
        int hit = (i % 5) != 1;
        double p = (i + 1) / 30.0, alpha = copy_weight(&g, 8);
        joint *= (1 - alpha) * p + alpha * hit;
        for (int j = 0; j < COPY_LEVELS; j++)
            ref[j] *= (1 - copy_levels[j]) * p + copy_levels[j] * hit;
        copy_update(&g, 8, p, hit);
    }
    for (int j = 0; j < COPY_LEVELS; j++)
        expected += ref[j] / COPY_LEVELS;
    assert(fabs(joint / expected - 1) < 1e-12 && copy_weight(&g, 32) == prior);
    printf("OK, %u checked copies, %zu cache bytes, %zu gate bytes\n", copies, sizeof(c),
           sizeof(g));
}
