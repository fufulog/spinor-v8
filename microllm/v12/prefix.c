// Evaluate sorted byte prompts in a radix tree. Each branch owns its recurrent state.
// Records: [kind:u32,len:u32,bytes]. Kinds 0=greedy body, 1=logits after prefix.
// Answers: [len:u32,bytes], in the same order. No target bodies enter this runner.
#include "../v7/spinor_cpu.h"
#include <stddef.h>
#include <time.h>

enum { LIMIT = 1024, GEN_MAX = 320, MAX_N = 65536, STACK = 25 };
typedef struct {
    uint32_t kind, n;
    uint8_t in[LIMIT + 1];
} Row;
typedef struct {
    CState s;
    float z[CVOC];
} Frame;
static Frame *frames[STACK];
static uint64_t prefill_steps, decode_steps, copies, copy_bytes;
static int cutoff = 160;

static void require_ok(int ok, const char *message) {
    if (!ok) {
        fprintf(stderr, "%s\n", message);
        exit(2);
    }
}

static Frame *child(int layer, const Frame *par) {
    require_ok(layer > 0 && layer < STACK, "prefix tree too deep");
    Frame *f = frames[layer];
    if (!f) {
        frames[layer] = f = calloc(1, sizeof *f);
        require_ok(f != NULL, "out of memory");
        cstate_init(&f->s, LIMIT);
    }
    CState *dst = &f->s;
    const CState *src = &par->s;
    require_ok(src->kv_cap == dst->kv_cap && src->pos <= LIMIT, "inconsistent state size");
    memcpy(dst, src, offsetof(CState, kr));
    memcpy(f->z, par->z, sizeof f->z);
    size_t n = (size_t)src->pos;
    for (size_t h = 0; h < CNL * CH; h++) {
        size_t base = h * src->kv_cap;
        memcpy(dst->G + base, src->G + base, n * sizeof(float));
        base *= CDH;
        size_t size = n * CDH * sizeof(float);
        memcpy(dst->kr + base, src->kr + base, size);
        memcpy(dst->ki + base, src->ki + base, size);
        memcpy(dst->vr + base, src->vr + base, size);
        memcpy(dst->vi + base, src->vi + base, size);
    }
    copies++;
    copy_bytes += offsetof(CState, kr) + sizeof f->z + CNL * CH * n * (1 + 4 * CDH) * sizeof(float);
    return f;
}

static void emit(const void *p, uint32_t n) {
    require_ok(fwrite(&n, sizeof n, 1, stdout) == 1 && fwrite(p, 1, n, stdout) == n, "output failed");
}

static void greedy(const CModel *m, Frame *f) {
    int depth = 1, quoted = 0, escaped = 0;
    uint8_t buf[GEN_MAX];
    int n = 0;
    while (n < cutoff) {
        int b = 1;
        for (int i = 2; i < CVOC; i++)
            if (f->z[i] > f->z[b])
                b = i;
        require_ok(isfinite(f->z[b]), "nonfinite logit");
        buf[n++] = (uint8_t)b;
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
        if (n < cutoff) {
            c_step(m, &f->s, b, f->z);
            decode_steps++;
        }
    }
    emit(buf, (uint32_t)n);
}

static void walk(const CModel *m, Row *r, int l, int h, int level) {
    Frame *s = frames[level];
    size_t pos = (size_t)s->s.pos;
    while (pos < r[l].n && pos < r[h - 1].n && r[l].in[pos] == r[h - 1].in[pos]) {
        c_step(m, &s->s, r[l].in[pos], s->z);
        pos++;
        prefill_steps++;
    }
    while (l < h && r[l].n == pos) {
        if (r[l].kind == 1)
            emit(s->z, sizeof s->z);
        else
            greedy(m, l + 1 < h ? child(level + 1, s) : s);
        l++;
    }
    while (l < h) {
        int end = l + 1;
        while (end < h && r[end].in[pos] == r[l].in[pos])
            end++;
        if (end < h) {
            child(level + 1, s);
            walk(m, r, l, end, level + 1);
        } else
            walk(m, r, l, end, level);
        l = end;
    }
}

int main(int argc, char **argv) {
    require_ok(argc == 3, "prefix CHECKPOINT LIMIT");
    cutoff = atoi(argv[2]);
    require_ok(cutoff > 0 && cutoff <= GEN_MAX, "invalid generation limit");
    uint32_t n = 0;
    uint64_t total = 0;
    require_ok(fread(&n, sizeof n, 1, stdin) == 1 && n > 0 && n <= MAX_N, "invalid record count");
    Row *r = calloc(n, sizeof *r);
    require_ok(r != NULL, "row allocation failed");
    for (uint32_t i = 0; i < n; i++) {
        require_ok(fread(&r[i].kind, 4, 1, stdin) == 1 && fread(&r[i].n, 4, 1, stdin) == 1 &&
                       r[i].kind <= 1 && r[i].n > 0 && r[i].n <= LIMIT,
                   "bad header");
        require_ok(fread(r[i].in, 1, r[i].n, stdin) == r[i].n && !memchr(r[i].in, 0, r[i].n),
                   "bad record");
        require_ok(!i || strcmp((char *)r[i - 1].in, (char *)r[i].in) <= 0, "expected sorted inputs");
        total += r[i].n;
    }
    CModel *m = calloc(1, sizeof *m);
    Frame *root = frames[0] = calloc(1, sizeof *root);
    require_ok(m && root, "model allocation failed");
    cmodel_load(m, argv[1]);
    cstate_init(&root->s, LIMIT);
    cstate_reset(&root->s, m, 1);
    clock_t t = clock();
    walk(m, r, 0, (int)n, 0);
    double cpu = (double)(clock() - t) / CLOCKS_PER_SEC;
    fprintf(stderr,
            "{\"tokens\":%llu,\"prefill\":%llu,\"decode\":%llu,\"forks\":%llu,\"copied\":%llu,\"cpu\":%."
            "6f}\n",
            (unsigned long long)total, (unsigned long long)prefill_steps,
            (unsigned long long)decode_steps, (unsigned long long)copies, (unsigned long long)copy_bytes,
            cpu);
    for (int i = 0; i < STACK; i++)
        if (frames[i]) {
            cstate_free(&frames[i]->s);
            free(frames[i]);
        }
    cmodel_free(m);
    free(m);
    free(r);
    return fflush(stdout) != 0;
}
