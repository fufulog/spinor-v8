// Extract structure without reading tests, references or compiler outcomes.
// Every generation continues a prompt that ends inside a function body.
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_BODY = 180, CAP = MAX_BODY + 2 };
static const char open[] = "([{", close_set[] = ")]}";
static int brackets(const char *src, char out[CAP]) {
    int n = 0, quote = 0;
    out[n++] = '{';
    for (const char *p = src; *p; p++) {
        if (quote) {
            if (*p == '\\' && p[1])
                p++;
            else if (*p == quote)
                quote = 0;
        } else if (*p == '"' || *p == '\'')
            quote = *p;
        else if (p[0] == '/' && p[1] == '/') {
            while (p[1] && p[1] != '\n')
                p++;
        } else if (strchr(open, *p) || strchr(close_set, *p))
            out[n++] = *p;
    }
    out[n] = 0;
    return !quote;
}

// Sparse fixed ReLU map. Inputs are one-hot flags for each delimiter type
// in adjacent live positions. The plateaus give exact 0/1 outputs, even
// with errors up to 1/8 on both inputs. The host wires up the next pair.
static float gate(float a, float b) {
    float z = 2 * (a + b) - 2.5f;
    return fmaxf(0, z) - fmaxf(0, z - 1);
}
static int reduce(const char *seq, int *rounds) {
    char active[CAP];
    size_t n = strlen(seq);
    assert(n < CAP);
    memcpy(active, seq, n);
    *rounds = 0;
    while (n) {
        // Left and right types are disjoint. No two hits can overlap.
        size_t write = 0;
        for (size_t i = 0; i < n; i++) {
            int match = 0;
            if (i + 1 < n)
                for (int t = 0; t < 3; t++)
                    match += (int)gate(active[i] == open[t], active[i + 1] == close_set[t]);
            if (match)
                i++;
            else
                active[write++] = active[i];
        }
        if (write == n)
            return 0;
        n = write;
        ++*rounds;
    }
    return 1;
}

// Independent stack oracle also supplies the answer to the Dyck question
// for each well-formed prefix. EOS is printed as '.' in the case file.
static int oracle(const char *seq, FILE *cases) {
    char stack[CAP];
    int depth = 0;
    for (int i = 0; seq[i]; i++) {
        const char *p = strchr(open, seq[i]);
        if (p)
            stack[depth++] = close_set[p - open];
        else if (!depth || stack[--depth] != seq[i])
            return 0;
        if (cases)
            fprintf(cases, "%.*s\t%c\t%d\n", i + 1, seq, depth ? stack[depth - 1] : '.', depth);
    }
    return depth == 0;
}
static void check(void) {
    int steps;
    char s[CAP];
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++)
            for (int i = -1; i <= 1; i++)
                for (int j = -1; j <= 1; j++)
                    assert(gate(a + .125f * i, b + .125f * j) == (a && b));
    assert(brackets("let s = \"\\\"(}\" // [\n consume(')') }", s) && !strcmp(s, "{()}"));
    assert(!brackets("\"oops}", s));
    assert(!brackets("'oops}", s));
    int count = 0;
    for (int n = 0, total = 1; n <= 7; n++, total *= 6) {
        for (int code = 0; code < total; code++) {
            int w = code;
            for (int i = 0; i < n; i++, w /= 6)
                s[i] = "([{}])"[w % 6];
            s[n] = 0;
            assert(oracle(s, NULL) == reduce(s, &steps));
            count++;
        }
    }
    for (int i = 0; i < 90; i++) {
        s[i] = open[i % 3];
        s[179 - i] = close_set[i % 3];
    }
    s[180] = 0;
    assert(reduce(s, &steps) && steps == 90);
    printf("Fixed map agrees with stack on %d strings. Depth 90 and margin checks passed.\n", count);
}
int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--check")) {
        check();
        return 0;
    }
    if (argc != 4) {
        fprintf(stderr, "usage: cases responses.bin draws prefixes.tsv\n");
        return 2;
    }
    FILE *in = fopen(argv[1], "rb"), *cases = fopen(argv[3], "w");
    const char *arms[] = {"base", "copy", "daughter"};
    int draws = atoi(argv[2]);
    if (!in || !cases || draws < 1 || draws > 32)
        return 1;
    puts("task_index,arm,draw,tokens,ends_brace,balanced,rounds");
    int i = 0;
    char *s = NULL, seq[CAP];
    size_t capacity = 0;
    ssize_t len;
    while ((len = getdelim(&s, &capacity, 0, in)) > 0) {
        if (len > MAX_BODY + 1 || s[len - 1])
            return 1;
        int valid = brackets(s, seq), rounds;
        int balanced = reduce(seq, &rounds);
        if (oracle(seq, cases) != balanced)
            return 1;
        int n = (int)len - 1;
        while (n && isspace((unsigned char)s[n - 1]))
            n--;
        printf("%d,%s,%d,%zu,%d,%d,%d\n", i / (draws * 3), arms[(i / draws) % 3], i % draws,
               strlen(seq), n > 0 && s[n - 1] == '}', balanced && valid, rounds);
        i++;
    }
    free(s);
    return !i || i % (3 * draws) || ferror(in) || fclose(cases) || fclose(in) || ferror(stdout);
}
