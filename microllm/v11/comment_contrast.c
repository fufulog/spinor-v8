// Greedy probe with a contrast context. Standard generation and checkpoints are unchanged.
#define main standalone_generator
#include "gen_cpu.c"
#undef main

enum { MAX_BODY = 320 };
typedef struct {
    CState s;
    float logits[CVOC];
} Stream;

static Stream *prefill(const CModel *m, const char *p) {
    Stream *a = calloc(1, sizeof *a);
    assert(a);
    int cap = (int)strlen(p) + MAX_BODY + 64;
    cstate_init(&a->s, cap < 1024 ? 1024 : cap);
    cstate_reset(&a->s, m, 1);
    for (; *p; p++)
        c_step(m, &a->s, (uint8_t)*p, a->logits);
    return a;
}

typedef enum { GREEDY, FULL, OP_ONLY, DOC_BIAS } Mode;
static int is_operator(int c) { return strchr("+-*/%&|^", c) != NULL; }

static int pick_byte(const float *cond, const float *base, Mode mode, const uint8_t *mentioned) {
    int best = 1;
    for (int j = 2; j < CVOC; j++)
        if (cond[j] > cond[best])
            best = j;
    if (mode == GREEDY || (mode != FULL && !is_operator(best)))
        return best;
    if (mode == DOC_BIAS && mentioned[best])
        return best;
    // Per-context log normalizers are constant across candidates.
    float floor_logit = cond[best] - 0.69314718056f;
    float score = mode == DOC_BIAS ? cond[best] : 2.f * cond[best] - base[best];
    for (int j = 1; j < CVOC; j++) {
        if (cond[j] < floor_logit)
            continue;
        if (mode != FULL && !is_operator(j))
            continue;
        float value =
            mode == DOC_BIAS ? cond[j] + (mentioned[j] ? 0.69314718056f : 0.f) : 2.f * cond[j] - base[j];
        if (value > score) {
            score = value;
            best = j;
        }
    }
    return best;
}

static void release_stream(Stream *a) {
    if (a) {
        cstate_free(&a->s);
        free(a);
    }
}

static int generate_pair_arm(const CModel *m, const char *full, const char *without, Mode mode,
                             const uint8_t *mentioned) {
    Stream *cond = prefill(m, full);
    Stream *base = (mode == OP_ONLY || mode == FULL) ? prefill(m, without) : NULL;
    int quoted = 0, escaped = 0, depth = 1;
    uint8_t output[MAX_BODY];
    int n = 0;
    for (; n < MAX_BODY;) {
        int b = pick_byte(cond->logits, base ? base->logits : NULL, mode, mentioned);
        output[n++] = (uint8_t)b;
        if (quoted) {
            if (escaped)
                escaped = 0;
            else if (b == '\\')
                escaped = 1;
            else if (b == '"')
                quoted = 0;
        } else if (b == '"')
            quoted = 1;
        else if (b == '{')
            depth++;
        else if (b == '}' && --depth == 0)
            break;
        if (n < MAX_BODY) {
            c_step(m, &cond->s, b, cond->logits);
            if (base)
                c_step(m, &base->s, b, base->logits);
        }
    }
    release_stream(base);
    release_stream(cond);
    return fwrite(output, 1, (size_t)n, stdout) == (size_t)n && putchar(0) != EOF;
}

int main(int argc, char **argv) {
    if ((argc != 4 && argc != 5) || !*argv[2] || !*argv[3] || strlen(argv[2]) > 4096 ||
        strlen(argv[3]) > 4096) {
        fprintf(stderr, "comment_contrast CHECKPOINT FULL_PROMPT NO_DOC_PROMPT [operators|all]\n");
        return 2;
    }
    int start = 0, end = 2;
    if (argc == 5) {
        end = 4;
        if (!strcmp(argv[4], "operators"))
            start = 2;
        else if (strcmp(argv[4], "all"))
            return 2;
    }
    size_t nfull = strlen(argv[2]), nnull = strlen(argv[3]), begin = 0;
    if (nfull <= nnull)
        return 2;
    while (begin < nnull && argv[2][begin] == argv[3][begin])
        begin++;
    size_t limit = begin + nfull - nnull;
    if (strcmp(argv[2] + limit, argv[3] + begin))
        return 2;
    uint8_t mentioned[256] = {0};
    for (size_t i = begin; i < limit; i++) {
        if ((i == begin || argv[2][i - 1] == '\n') && limit - i >= 3 && !memcmp(argv[2] + i, "///", 3)) {
            i += 2;
            continue;
        }
        mentioned[(uint8_t)argv[2][i]] = 1;
    }
    CModel *m = calloc(1, sizeof *m);
    assert(m);
    cmodel_load(m, argv[1]);
    int ok = 1;
    for (int arm = start; arm < end && ok; arm++)
        ok = generate_pair_arm(m, argv[2], argv[3], (Mode)arm, mentioned);
    cmodel_free(m);
    free(m);
    return !ok || fflush(stdout) != 0;
}
