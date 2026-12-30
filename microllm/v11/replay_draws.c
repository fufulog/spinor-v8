// Eve's CPU sampling schedule with one checkpoint load and one prefill per
// prompt. Compare all 375 original draws against the frozen serial run.
#define main standalone_generator
#include "gen_cpu.c"
#undef main
#include <stddef.h>

enum { OUTPUT_LIMIT = 320, PROMPT_LIMIT = 4096 };
static void restore_prefix(CState *dst, const CState *src) {
    assert(dst->kv_cap == src->kv_cap && src->pos > 0 && src->pos < src->kv_cap);
    memcpy(dst, src, offsetof(CState, kr)); // retain private allocation pointers
    size_t n = (size_t)src->pos;
    for (int h = 0; h < CNL * CH; h++) {
        size_t k = (size_t)h * src->kv_cap;
        memcpy(dst->G + k, src->G + k, n * sizeof(float));
        k *= CDH;
        memcpy(dst->kr + k, src->kr + k, n * CDH * sizeof(float));
        memcpy(dst->ki + k, src->ki + k, n * CDH * sizeof(float));
        memcpy(dst->vr + k, src->vr + k, n * CDH * sizeof(float));
        memcpy(dst->vi + k, src->vi + k, n * CDH * sizeof(float));
    }
}
static int one_draw(const CModel *m, CState *cur, const float *start, int d, float penalty, int tail) {
    float z[CVOC];
    memcpy(z, start, sizeof z);
    uint8_t buf[OUTPUT_LIMIT];
    int depth = 1, quoted = 0, escaped = 0, n = 0;
    float temp = d == 0 ? 0.0f : d <= 8 ? 0.25f : d <= 16 ? 0.55f : 0.85f;
    uint64_t seed = d == 0 ? 42 : (d - 1) % 8 + 1;
    GenRng rng = {seed * 997ULL + 7ULL};
    for (int i = 0; i < OUTPUT_LIMIT; i++) {
        int x = sample_byte(z, buf, i, temp, 0.92f, penalty, &rng);
        if (!x)
            break;
        buf[n++] = (uint8_t)x;
        if (tail) {
            if (x == '}' && (!i || buf[i - 1] == '\n'))
                break;
        } else if (quoted) {
            if (escaped)
                escaped = 0;
            else if (x == '\\')
                escaped = 1;
            else if (x == '"')
                quoted = 0;
        } else if (x == '"')
            quoted = 1;
        else if (x == '{')
            depth++;
        else if (x == '}' && --depth == 0)
            break;
        if (i + 1 < OUTPUT_LIMIT)
            c_step(m, cur, x, z);
    }
    return fwrite(buf, 1, n, stdout) == (size_t)n && putchar(0) != EOF;
}
int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "replay_draws CHECKPOINT N_DRAWS PENALTY TAIL < prompt\n");
        return 2;
    }
    int draws = atoi(argv[2]), tail = atoi(argv[4]);
    float penalty = strtof(argv[3], NULL);
    uint8_t p[PROMPT_LIMIT + 1];
    size_t len = fread(p, 1, sizeof p, stdin);
    if (!len || len > PROMPT_LIMIT || ferror(stdin) || memchr(p, 0, len) || draws < 1 || draws > 25 ||
        !isfinite(penalty) || penalty < 1.0f || penalty > 2.0f || (tail != 0 && tail != 1))
        return 2;
    CModel *m = calloc(1, sizeof *m);
    CState *prefix = calloc(1, sizeof *prefix), *cur = calloc(1, sizeof *cur);
    assert(m && prefix && cur);
    cmodel_load(m, argv[1]);
    int cap = (int)len + OUTPUT_LIMIT + 64;
    if (cap < 1024)
        cap = 1024;
    cstate_init(prefix, cap);
    cstate_init(cur, cap);
    cstate_reset(prefix, m, 1);
    float z[CVOC];
    for (size_t i = 0; i < len; i++)
        c_step(m, prefix, p[i], z);
    int ok = 1;
    for (int d = 0; d < draws && ok; d++) {
        restore_prefix(cur, prefix);
        ok = one_draw(m, cur, z, d, penalty, tail);
    }
    cstate_free(cur);
    cstate_free(prefix);
    cmodel_free(m);
    free(cur);
    free(prefix);
    free(m);
    return !ok || fflush(stdout) != 0;
}
