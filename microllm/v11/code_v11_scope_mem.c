// Scope-Guarded & Current-Unit-Prioritized Copy Memory for 41.2M Spinor-V7 CPU Blood Coder.
// Modes:
//   --mem-mode 0 : bare neural Spinor-V7
//   --mem-mode 1 : original naive live_mem (unpartitioned, unguarded)
//   --mem-mode 3 : scope_mem (Current-Unit Spec Priority + Blood Lexer Scope Guard on prior fns)
#include "../v7/spinor_cpu.h"
#include "../v8/associative.h"
#include "../v8/transport.h"
#include <ctype.h>
#include <pthread.h>
#include <time.h>

enum { MAX_OUT = 220, MAX_CTX = 1536, W_LIVE12 = 0, W_ROUTES = 5, MAX_SCOPE = 96, MAX_IDLEN = 48 };

typedef struct {
    char key[8];
    int w, version;
    double coef[W_ROUTES][26];
} WarmGates;

typedef struct {
    char names[MAX_SCOPE][MAX_IDLEN];
    int n;
} ScopeSet;

static int is_id_start(uint8_t c) { return isalpha(c) || c == '_'; }
static int is_id_cont(uint8_t c)  { return isalnum(c) || c == '_'; }

static void scope_add(ScopeSet *sc, const char *s, int len) {
    if (len <= 0 || len >= MAX_IDLEN || sc->n >= MAX_SCOPE) return;
    for (int i = 0; i < sc->n; i++) {
        if ((int)strlen(sc->names[i]) == len && memcmp(sc->names[i], s, (size_t)len) == 0) return;
    }
    memcpy(sc->names[sc->n], s, (size_t)len);
    sc->names[sc->n][len] = '\0';
    sc->n++;
}

static int scope_has(const ScopeSet *sc, const char *s, int len) {
    for (int i = 0; i < sc->n; i++) {
        if ((int)strlen(sc->names[i]) == len && memcmp(sc->names[i], s, (size_t)len) == 0) return 1;
    }
    return 0;
}

static void scope_init_keywords(ScopeSet *sc) {
    static const char *KW[] = {
        "let", "if", "else", "for", "in", "while", "loop", "return", "mut", "move",
        "true", "false", "break", "continue", "match", "as", "is", "try", "catch",
        "std", "Vec", "Option", "Result", "Map", "Set", "Bytes", "Some", "None",
        "Ok", "Err", "f32", "f64", "u8", "u16", "u32", "u64", "i8", "i16", "i32", "i64",
        "bool", "str", "len", "view_of", "push", "with_capacity", "to_f32", "to_f64",
        "to_u64", "to_i64", "abs", "sqrt", "min", "max", "clamp", "floor", "ceil",
        NULL
    };
    sc->n = 0;
    for (int i = 0; KW[i]; i++) scope_add(sc, KW[i], (int)strlen(KW[i]));
}

// Parse current function unit start, declared sibling fn names, current params, and let/for locals.
static int parse_blood_scope(const uint8_t *buf, int len, ScopeSet *sc) {
    scope_init_keywords(sc);
    int last_fn = -1;
    for (int i = 0; i + 7 <= len; i++) {
        if ((i == 0 || buf[i - 1] == '\n') && memcmp(buf + i, "pub fn ", 7) == 0) {
            last_fn = i;
            int p = i + 7;
            int s0 = p;
            while (p < len && is_id_cont(buf[p])) p++;
            scope_add(sc, (const char *)(buf + s0), p - s0);
        }
    }
    if (last_fn < 0) return 0;

    // Walk backward across contiguous `///` doc-comment lines directly above last_fn
    int unit_start = last_fn;
    int pos = last_fn;
    while (pos > 0) {
        int line_end = pos - 1;
        if (buf[line_end] != '\n') break;
        int ls = line_end;
        while (ls > 0 && buf[ls - 1] != '\n') ls--;
        if (ls + 3 <= line_end && memcmp(buf + ls, "///", 3) == 0) {
            unit_start = ls;
            pos = ls;
        } else {
            break;
        }
    }

    // Parse parameter identifiers inside `pub fn name(p1: T1, p2: T2, ...)`
    int lp = last_fn + 7;
    while (lp < len && buf[lp] != '(' && buf[lp] != '\n') lp++;
    if (lp < len && buf[lp] == '(') {
        int p = lp + 1;
        while (p < len && buf[p] != ')') {
            while (p < len && (buf[p] == ' ' || buf[p] == ',' || buf[p] == '\t' || buf[p] == '\n')) p++;
            if (p < len && memcmp(buf + p, "mut ", 4) == 0) p += 4;
            if (p < len && memcmp(buf + p, "move ", 5) == 0) p += 5;
            int s0 = p;
            while (p < len && is_id_cont(buf[p])) p++;
            if (p > s0) {
                int q = p;
                while (q < len && buf[q] == ' ') q++;
                if (q < len && buf[q] == ':') {
                    scope_add(sc, (const char *)(buf + s0), p - s0);
                }
            }
            int br = 0;
            while (p < len && (buf[p] != ',' || br > 0) && buf[p] != ')') {
                if (buf[p] == '[' || buf[p] == '<' || buf[p] == '(') br++;
                else if (buf[p] == ']' || buf[p] == '>' || buf[p] == ')') { if (br > 0) br--; else break; }
                p++;
            }
            if (p < len && buf[p] == ',') p++;
        }
    }

    // Scan current function body for `let <id>` and `for <id> in`
    int body = last_fn;
    while (body < len && buf[body] != '{') body++;
    for (int i = body; i + 4 < len; i++) {
        if ((buf[i] == 'l' && memcmp(buf + i, "let ", 4) == 0) ||
            (buf[i] == 'f' && memcmp(buf + i, "for ", 4) == 0)) {
            if (i > 0 && is_id_cont(buf[i - 1])) continue;
            int p = i + 4;
            while (p < len && buf[p] == ' ') p++;
            int s0 = p;
            while (p < len && is_id_cont(buf[p])) p++;
            if (p > s0) scope_add(sc, (const char *)(buf + s0), p - s0);
        }
    }
    return unit_start;
}

static int in_doc_comment_line(const uint8_t *buf, int pos) {
    int ls = pos;
    while (ls > 0 && buf[ls - 1] != '\n') ls--;
    return (ls + 3 <= pos + 1 && memcmp(buf + ls, "///", 3) == 0);
}

// Check whether candidate next byte at `ptr` in `buf` introduces/continues an out-of-scope identifier
static int candidate_out_of_scope(const uint8_t *buf, int len, int ptr, const ScopeSet *sc) {
    uint8_t y = buf[ptr];
    if (!is_id_cont(y)) return 0;
    // Don't filter numeric literals (e.g. `1.0f32` or `0u64`) or member accesses `.len()`
    int s0 = ptr;
    while (s0 > 0 && is_id_cont(buf[s0 - 1])) s0--;
    if (!is_id_start(buf[s0])) return 0; // starts with digit
    if (s0 > 0 && buf[s0 - 1] == '.') return 0; // method/field access
    int s1 = ptr + 1;
    while (s1 < len && is_id_cont(buf[s1])) s1++;
    return !scope_has(sc, (const char *)(buf + s0), s1 - s0);
}

// Exact-byte scan restricted to [range_lo, range_hi), with optional scope guard & doc-punctuation guard.
static Match scan_range_match(const uint8_t *ctx, int ctx_len, int range_lo, int range_hi,
                              int min_span, int apply_scope_guard, const ScopeSet *sc) {
    Match m = {.y = -1};
    if (ctx_len < min_span || range_hi - range_lo < min_span + 1) return m;
    int cap = ctx_len < MATCH_LIMIT ? ctx_len : MATCH_LIMIT;
    uint8_t obs[MAX_CAND], lens[MAX_CAND];

    for (int ptr = range_hi - 1; ptr >= range_lo + min_span && m.total < MAX_CAND; ptr--) {
        if (ctx[ptr - 1] != ctx[ctx_len - 1]) continue;
        int stop = (ptr - range_lo) < cap ? (ptr - range_lo) : cap;
        int l = 0;
        while (l < stop && ctx[ctx_len - 1 - l] == ctx[ptr - 1 - l]) l++;
        if (l < min_span) continue;

        uint8_t y = ctx[ptr];
        // Guard against copying prose doc-comment sentence endings (`.` or `;` before `\n`/EOF) into code
        if (in_doc_comment_line(ctx, ptr)) {
            if (y == '.' && (ptr + 1 >= ctx_len || ctx[ptr + 1] == '\n' || ctx[ptr + 1] == ' ')) continue;
            if (y == ';') continue;
            if (y == '\n' && ptr + 4 <= ctx_len && memcmp(ctx + ptr + 1, "///", 3) == 0) continue;
        }
        // Scope guard on prior sibling functions!
        if (apply_scope_guard && candidate_out_of_scope(ctx, ctx_len, ptr, sc)) continue;

        obs[m.total] = y;
        lens[m.total++] = (uint8_t)l;
        if (l > m.span) {
            m.y = (int)y;
            m.span = l;
            m.distance = ctx_len - ptr;
        }
    }
    for (int i = 0; i < m.total; i++) {
        if (obs[i] == m.y) m.votes++;
        else if (lens[i] > m.rival) m.rival = lens[i];
    }
    return m;
}

static inline double logrest_m(const float *z, int a) {
    double mx = -INFINITY;
    for (int j = 0; j < 256; j++) if (j != a && z[j] > mx) mx = z[j];
    double sum = 0.0;
    for (int j = 0; j < 256; j++) if (j != a) sum += exp(z[j] - mx);
    return mx + log(sum);
}

static inline double prior_odds_m(const float *z, const double *p, int y) {
    if (y < 0) return 0.0;
    if (p[y] > 0.0 && p[y] < 0.99999) return log(p[y]) - log1p(-p[y]);
    return z[y] - logrest_m(z, y);
}

static void apply_logits(const float z_raw[256], const Working *local, const uint8_t *ctx, int ctx_len,
                         int mem_mode, const WarmGates *wg, float z_out[256]) {
    if (mem_mode == 0) {
        memcpy(z_out, z_raw, 256 * sizeof(float));
        return;
    }
    double pr[256];
    distribution(z_raw, 0, pr);
    Match cur = {.y = -1};
    if (mem_mode == 1) {
        cur = working_query(local, ctx + ctx_len - 1, (uint32_t)ctx_len, 0);
    } else if (mem_mode == 3) {
        ScopeSet sc;
        int unit_start = parse_blood_scope(ctx, ctx_len, &sc);
        // 1. Current unit (spec + body so far) has strict priority (min_span=3 on spec/body)!
        Match m_cur = scan_range_match(ctx, ctx_len, unit_start, ctx_len, 3, 0, &sc);
        if (m_cur.y >= 0) {
            cur = m_cur;
        } else if (unit_start > 0) {
            // 2. Fall back to prior sibling functions ONLY with Blood Lexer Scope Guard!
            cur = scan_range_match(ctx, ctx_len, 0, unit_start, 4, 1, &sc);
        }
    }
    for (int c = 0; c < 256; c++) z_out[c] = z_raw[c];
    if (cur.y >= 0) {
        z_out[cur.y] += (float)vote12(&cur, prior_odds_m(z_raw, pr, cur.y), wg->coef[W_LIVE12]);
    }
}

typedef struct { uint64_t s; } Rng;
static uint64_t rng_u64(Rng *r) {
    uint64_t z = (r->s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static float rng_f32(Rng *r) { return (float)((rng_u64(r) >> 40) * (1.0 / 16777216.0)); }
static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

static int choose_byte(float z[256], const uint8_t *out, int pos, float temp, float penalty, Rng *r) {
    z[0] = -1e30f;
    if (penalty > 1.001f && pos >= 8) {
        int win = pos < 96 ? pos : 96;
        for (int k = 1; k <= win - 4; k++) {
            int j = pos - k;
            if (j >= 4 && memcmp(out + j - 4, out + pos - 4, 4) == 0) {
                float *x = &z[out[j]];
                *x = (*x > 0.0f) ? (*x / penalty) : (*x * penalty);
            }
        }
    }
    int best = 1;
    for (int j = 2; j < 256; j++) if (z[j] > z[best]) best = j;
    if (temp <= 1e-5f) return best;
    float mx = z[best], sum = 0.0f;
    int order[256];
    for (int j = 0; j < 256; j++) { z[j] = expf((z[j] - mx) / temp); sum += z[j]; order[j] = j; }
    float cum = 0.0f; int cut = 0;
    while (cut < 256 && cum < 0.9f) {
        int b = cut;
        for (int j = cut + 1; j < 256; j++) if (z[order[j]] > z[order[b]]) b = j;
        int sw = order[cut]; order[cut] = order[b]; order[b] = sw;
        cum += z[order[cut++]] / sum;
    }
    float u = rng_f32(r) * cum, acc = 0.0f;
    for (int i = 0; i < cut; i++) { acc += z[order[i]] / sum; if (acc >= u) return order[i]; }
    return best;
}

static void cstate_copy(CState *dst, const CState *src) {
    dst->pos = src->pos; dst->max_loc_w = src->max_loc_w; dst->policy = src->policy;
    memcpy(dst->history, src->history, sizeof src->history);
    memcpy(dst->key, src->key, sizeof src->key);
    memcpy(dst->Pr, src->Pr, sizeof src->Pr); memcpy(dst->Pi, src->Pi, sizeof src->Pi);
    memcpy(dst->Ar, src->Ar, sizeof src->Ar); memcpy(dst->Ai, src->Ai, sizeof src->Ai);
    memcpy(dst->conv, src->conv, sizeof src->conv);
    memcpy(dst->lag, src->lag, sizeof src->lag);
    memcpy(dst->mr, src->mr, sizeof src->mr); memcpy(dst->mi, src->mi, sizeof src->mi);
    memcpy(dst->er, src->er, sizeof src->er); memcpy(dst->ei, src->ei, sizeof src->ei);
    int n_kv = src->pos < src->kv_cap ? src->pos : src->kv_cap;
    for (int l = 0; l < CNL; l++) {
        for (int h = 0; h < CH; h++) {
            size_t gb = ((size_t)l * CH + h) * src->kv_cap;
            memcpy(dst->G + gb, src->G + gb, (size_t)n_kv * sizeof(float));
            size_t kb = gb * CDH, kn = (size_t)n_kv * CDH * sizeof(float);
            memcpy(dst->kr + kb, src->kr + kb, kn); memcpy(dst->ki + kb, src->ki + kb, kn);
            memcpy(dst->vr + kb, src->vr + kb, kn); memcpy(dst->vi + kb, src->vi + kb, kn);
        }
    }
}

typedef struct {
    const CModel *m;
    const WarmGates *wg;
    const uint8_t **ptrs;
    const size_t *lens;
    int ntasks, draws, policy, mem_mode, seed_base, tid, nthr;
    float penalty;
    uint8_t **outs;
    int *out_lens;
    size_t gen_bytes;
} GenArg;

static void *gen_worker(void *arg) {
    GenArg *ga = (GenArg *)arg;
    CState saved, cur;
    cstate_init(&saved, 1024); cstate_init(&cur, 1024);
    float last_logits[CVOC], z[CVOC], tmp[CVOC];
    Working w_saved, w_cur;
    uint8_t ctx_buf[MAX_CTX];

    for (int t = ga->tid; t < ga->ntasks; t += ga->nthr) {
        cstate_reset(&saved, ga->m, ga->policy);
        working_reset(&w_saved);
        size_t plen = ga->lens[t];
        assert(plen >= 2 && plen + MAX_OUT < MAX_CTX);
        memcpy(ctx_buf, ga->ptrs[t], plen);
        for (size_t i = 0; i < plen; i++) {
            c_step(ga->m, &saved, ga->ptrs[t][i], last_logits);
            if (ga->mem_mode == 1) working_observe(&w_saved, ga->ptrs[t][i]);
        }
        for (int d = 0; d < ga->draws; d++) {
            cstate_copy(&cur, &saved);
            w_cur = w_saved;
            memcpy(z, last_logits, sizeof z);
            Rng rng = {(uint64_t)(ga->seed_base * 1000 + t * 100 + d) * 997ULL + 7ULL};
            float temp = (d == 0) ? 0.0f : 0.40f;
            uint8_t *buf = (uint8_t *)malloc(MAX_OUT); assert(buf);
            int depth = 1, in_str = 0, esc = 0, len = 0;
            for (int i = 0; i < MAX_OUT; i++) {
                int ctx_len = (int)plen + len;
                apply_logits(z, &w_cur, ctx_buf, ctx_len, ga->mem_mode, ga->wg, tmp);
                int pick = choose_byte(tmp, buf, i, temp, ga->penalty, &rng);
                if (!pick) break;
                buf[len++] = (uint8_t)pick;
                ctx_buf[ctx_len] = (uint8_t)pick;
                if (ga->mem_mode == 1) working_observe(&w_cur, (uint8_t)pick);
                if (in_str) {
                    if (esc) esc = 0;
                    else if (pick == '\\') esc = 1;
                    else if (pick == '"') in_str = 0;
                } else if (pick == '"') in_str = 1;
                else if (pick == '{') depth++;
                else if (pick == '}' && --depth == 0) break;
                if (i + 1 < MAX_OUT) c_step(ga->m, &cur, pick, z);
            }
            int idx = t * ga->draws + d;
            ga->outs[idx] = buf;
            ga->out_lens[idx] = len;
            ga->gen_bytes += (size_t)len;
        }
    }
    cstate_free(&saved); cstate_free(&cur);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: code_v11_scope_mem CKPT PROMPTS.bin OUT.bin [--mem-mode 0|1|3] [--gates PATH] [--draws 16] [--seed 101] [--threads 12]\n");
        return 1;
    }
    const char *ckpt = argv[1], *prompts_path = argv[2], *out_path = argv[3];
    const char *gates_path = "runs/v8/working/warm_gates.1024.bin";
    int policy = 1, mem_mode = 3, draws = 16, seed_base = 101, nthr = 12;
    float penalty = 1.00f;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--policy") && i + 1 < argc) policy = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mem-mode") && i + 1 < argc) mem_mode = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--penalty") && i + 1 < argc) penalty = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--gates") && i + 1 < argc) gates_path = argv[++i];
        else if (!strcmp(argv[i], "--draws") && i + 1 < argc) draws = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed_base = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nthr = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }
    if (nthr < 1) nthr = 1;
    if (nthr > 16) nthr = 16;

    WarmGates wg = {0};
    if (mem_mode > 0) {
        FILE *gf = fopen(gates_path, "rb");
        assert(gf && fread(&wg, sizeof wg, 1, gf) == 1 && fgetc(gf) == EOF && !fclose(gf));
        assert(memcmp(wg.key, "WGAT7v1", 8) == 0);
    }

    FILE *pf = fopen(prompts_path, "rb"); assert(pf);
    assert(fseek(pf, 0, SEEK_END) == 0);
    long fsz = ftell(pf); assert(fsz > 0);
    size_t flen = (size_t)fsz;
    rewind(pf);
    uint8_t *pdata = (uint8_t *)malloc(flen + 1);
    assert(pdata && fread(pdata, 1, flen, pf) == flen && fclose(pf) == 0);

    int cap = 256, ntasks = 0;
    const uint8_t **ptrs = (const uint8_t **)malloc((size_t)cap * sizeof *ptrs);
    size_t *lens = (size_t *)malloc((size_t)cap * sizeof *lens);
    for (size_t off = 0; off < flen; ) {
        size_t end = off;
        while (end < flen && pdata[end] != 0) end++;
        if (end > off) {
            if (ntasks == cap) { cap *= 2; ptrs = realloc(ptrs, (size_t)cap * sizeof *ptrs); lens = realloc(lens, (size_t)cap * sizeof *lens); }
            ptrs[ntasks] = pdata + off; lens[ntasks] = end - off; ntasks++;
        }
        off = end + 1;
    }

    CModel m; cmodel_load(&m, ckpt);
    uint8_t **outs = (uint8_t **)calloc((size_t)ntasks * draws, sizeof(uint8_t *));
    int *out_lens = (int *)calloc((size_t)ntasks * draws, sizeof(int));

    double t0 = now_s();
    pthread_t th[16]; GenArg ga[16];
    for (int i = 0; i < nthr; i++) {
        ga[i] = (GenArg){&m, &wg, ptrs, lens, ntasks, draws, policy, mem_mode, seed_base, i, nthr, penalty, outs, out_lens, 0};
        assert(pthread_create(&th[i], NULL, gen_worker, &ga[i]) == 0);
    }
    size_t tot_bytes = 0;
    for (int i = 0; i < nthr; i++) { assert(pthread_join(th[i], NULL) == 0); tot_bytes += ga[i].gen_bytes; }
    double dt = now_s() - t0;

    FILE *of = fopen(out_path, "wb"); assert(of);
    for (int i = 0; i < ntasks * draws; i++) {
        if (out_lens[i] > 0) assert(fwrite(outs[i], 1, (size_t)out_lens[i], of) == (size_t)out_lens[i]);
        assert(fputc(0, of) != EOF);
        free(outs[i]);
    }
    assert(fclose(of) == 0);
    printf("code_v11_scope_mem mode=%d pen=%.2f seed=%d tasks=%d draws=%d bytes=%zu time=%.2fs (%.1f B/s)\n",
           mem_mode, penalty, seed_base, ntasks, draws, tot_bytes, dt, tot_bytes / (dt > 1e-6 ? dt : 1e-6));

    free(outs); free(out_lens); free(ptrs); free(lens); free(pdata); cmodel_free(&m);
    return 0;
}
