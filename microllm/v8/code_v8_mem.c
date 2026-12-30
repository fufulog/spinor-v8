// Live 41.2M Spinor-V7 CPU Blood Coder with Bounded Lexical Working Memory (live_lex & over26+STD64).
// Usage: code_v8_mem CKPT PROMPTS.bin OUT.bin --mem-mode 0|1|2 [--gates PATH] [--bank PATH]
//                    [--policy 1] [--draws 8] [--seed 42] [--threads 12]
#include "../v7/spinor_cpu.h"
#include "associative.h"
#include "transport.h"
#include <pthread.h>
#include <time.h>

enum { MAX_OUT = 180, MAX_CTX = 1280, B64_H = 65536, B64_IDX = 16384, B64_SHIFT = 18 };
enum { W_LIVE12 = 0, W_EXT12 = 1, W_EXT14 = 2, W_JOINT24 = 3, W_JOINT26 = 4, W_ROUTES = 5 };

typedef struct {
    char key[8];
    int w, version;
    double coef[W_ROUTES][26];
} WarmGates;

typedef struct {
    uint32_t used;
    uint8_t *text;
    uint16_t *prev;
    uint32_t *head;
} Bank64;

static void b64_init_from(Bank64 *b, const uint8_t *data, size_t n) {
    b->used = 0;
    b->text = calloc(B64_H, 1);
    b->prev = calloc(B64_H, sizeof(uint16_t));
    b->head = calloc(B64_IDX, sizeof(uint32_t));
    assert(b->text && b->prev && b->head);
    const uint32_t mask = B64_H - 1;
    for (size_t i = 0; i < n; i++) {
        uint32_t t = b->used;
        if (t >= 4) {
            uint32_t h = (uint32_t)b->text[(t - 4) & mask] | ((uint32_t)b->text[(t - 3) & mask] << 8) |
                         ((uint32_t)b->text[(t - 2) & mask] << 16) | ((uint32_t)b->text[(t - 1) & mask] << 24);
            uint32_t s = (h * 2654435761u) >> B64_SHIFT;
            uint32_t old = b->head[s];
            b->prev[(t - 1) & mask] = (old && t - old < B64_H) ? (uint16_t)(t - old) : 0;
            b->head[s] = t;
        }
        b->text[t & mask] = data[i];
        b->used = t + 1;
    }
}
static void b64_free(Bank64 *b) { free(b->text); free(b->prev); free(b->head); }

static inline Match b64_query(const Bank64 *b, const uint8_t *end, uint32_t n, uint32_t gap) {
    Match m = {.y = -1};
    if (!b || !b->text || n < 4 || b->used < 5) return m;
    const uint32_t mask = B64_H - 1;
    const uint32_t floor = b->used > B64_H ? b->used - B64_H : 0;
    uint32_t h = (uint32_t)end[-3] | ((uint32_t)end[-2] << 8) | ((uint32_t)end[-1] << 16) | ((uint32_t)end[0] << 24);
    uint32_t ptr = b->head[(h * 2654435761u) >> B64_SHIFT];
    uint8_t obs[MAX_CAND], lens[MAX_CAND];
    const uint32_t cap = n < MATCH_LIMIT ? n : MATCH_LIMIT;
    for (int scans = 0; scans < MAX_CAND && ptr >= floor + 4; scans++) {
        uint32_t j = ptr - 1;
        uint32_t stop = ptr - floor < cap ? ptr - floor : cap;
        uint32_t l = 0;
        while (l < stop && end[-(int)l] == b->text[(j - l) & mask]) l++;
        if (l >= 4) {
            int y = b->text[ptr & mask];
            obs[m.total] = (uint8_t)y; lens[m.total++] = (uint8_t)l;
            if ((int)l > m.span) { m.y = y; m.span = (int)l; m.distance = (int)(b->used - ptr + gap); }
        }
        uint32_t p = b->prev[j & mask];
        if (!p) break;
        ptr -= p;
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
    double sum = 0;
    for (int j = 0; j < 256; j++) if (j != a) sum += exp(z[j] - mx);
    return mx + log(sum);
}
static inline double prior_odds_m(const float *z, const double *p, int y) {
    if (y < 0) return 0;
    if (p[y] > 0 && p[y] < 0.99999) return log(p[y]) - log1p(-p[y]);
    return z[y] - logrest_m(z, y);
}

static void apply_mem_logits(const float z_raw[256], const Working *local, const Bank64 *ext,
                             const uint8_t *ctx, int ctx_len, int mem_mode, const WarmGates *wg,
                             double odds, float z_out[256], double p_live[256], double p_joint[256]) {
    if (mem_mode == 0) {
        memcpy(z_out, z_raw, 256 * sizeof(float));
        return;
    }
    double pr[256];
    distribution(z_raw, 0, pr);
    double mr = -INFINITY;
    for (int c = 0; c < 256; c++) if (z_raw[c] > mr) mr = z_raw[c];
    double dr = 0;
    for (int c = 0; c < 256; c++) dr += exp((double)z_raw[c] - mr);
    double lse_raw = mr + log(dr);
    Match cur = working_query(local, ctx + ctx_len - 1, (uint32_t)ctx_len, 0);

    double zl[256], ml = -INFINITY;
    for (int c = 0; c < 256; c++) zl[c] = z_raw[c];
    if (cur.y >= 0) zl[cur.y] += vote12(&cur, prior_odds_m(z_raw, pr, cur.y), wg->coef[W_LIVE12]);
    for (int c = 0; c < 256; c++) if (zl[c] > ml) ml = zl[c];
    double dl = 0;
    for (int c = 0; c < 256; c++) { p_live[c] = exp(zl[c] - ml); dl += p_live[c]; }
    for (int c = 0; c < 256; c++) p_live[c] /= dl;

    if (mem_mode == 1) {
        for (int c = 0; c < 256; c++) z_out[c] = (float)zl[c];
        return;
    }

    // mem_mode == 2: W_JOINT26 + guarded sequential 1:1 Bayes mixture over26!
    Match em = b64_query(ext, ctx + ctx_len - 1, (uint32_t)ctx_len, (uint32_t)(wg->w + 1 + ctx_len));
    double zj[256], mj = -INFINITY;
    for (int c = 0; c < 256; c++) zj[c] = z_raw[c];
    if (cur.y >= 0) zj[cur.y] += vote12(&cur, prior_odds_m(z_raw, pr, cur.y), wg->coef[W_JOINT26]);
    if (em.y >= 0) {
        float f[14] = {0};
        features12(&em, prior_odds_m(z_raw, pr, em.y), f);
        if (em.distance > wg->w) { f[12] = 1.0f; f[13] = log1pf((float)em.span); }
        double v = 0; for (int j = 0; j < 14; j++) v += f[j] * wg->coef[W_JOINT26][12 + j];
        zj[em.y] += v;
    }
    for (int c = 0; c < 256; c++) if (zj[c] > mj) mj = zj[c];
    double dj = 0;
    for (int c = 0; c < 256; c++) { p_joint[c] = exp(zj[c] - mj); dj += p_joint[c]; }
    for (int c = 0; c < 256; c++) p_joint[c] /= dj;

    double w_mix = 1.0 / (1.0 + exp(-odds));
    for (int c = 0; c < 256; c++) {
        double pm = w_mix * p_joint[c] + (1.0 - w_mix) * p_live[c];
        // Shift-preserving log-prob: exact identity z_out == z_raw when pm == pr!
        z_out[c] = (float)(log(pm + 1e-30) + lse_raw);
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
            if (j >= 4 && !memcmp(out + j - 4, out + pos - 4, 4)) {
                float *x = &z[out[j]];
                *x = (*x > 0) ? *x / penalty : *x * penalty;
            }
        }
    }
    int best = 0;
    for (int j = 1; j < 256; j++) if (z[j] > z[best]) best = j;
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
    const Bank64 *ext;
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
    double p_live[256], p_joint[256];

    for (int t = ga->tid; t < ga->ntasks; t += ga->nthr) {
        cstate_reset(&saved, ga->m, ga->policy);
        working_reset(&w_saved);
        size_t plen = ga->lens[t];
        assert(plen >= 2 && plen < 1024);
        memcpy(ctx_buf, ga->ptrs[t], plen);
        double odds_saved = 0.0;
        for (size_t i = 0; i < plen; i++) {
            c_step(ga->m, &saved, ga->ptrs[t][i], last_logits);
            if (ga->mem_mode > 0) {
                working_observe(&w_saved, ga->ptrs[t][i]);
                if (ga->mem_mode == 2 && i + 1 < plen) {
                    apply_mem_logits(last_logits, &w_saved, ga->ext, ctx_buf, (int)(i + 1),
                                     2, ga->wg, odds_saved, tmp, p_live, p_joint);
                    uint8_t nxt = ga->ptrs[t][i + 1];
                    update_mix(&odds_saved, log(p_joint[nxt] + 1e-30) - log(p_live[nxt] + 1e-30));
                }
            }
        }
        for (int d = 0; d < ga->draws; d++) {
            cstate_copy(&cur, &saved);
            w_cur = w_saved;
            double odds = odds_saved;
            memcpy(z, last_logits, sizeof z);
            Rng rng = {(uint64_t)(ga->seed_base * 1000 + t * 100 + d) * 997ULL + 7ULL};
            float temp = (d == 0) ? 0.0f : 0.40f;
            uint8_t *buf = malloc(MAX_OUT); assert(buf);
            int depth = 1, in_str = 0, esc = 0, len = 0;
            for (int i = 0; i < MAX_OUT; i++) {
                int ctx_len = (int)plen + len;
                apply_mem_logits(z, &w_cur, ga->ext, ctx_buf, ctx_len,
                                 ga->mem_mode, ga->wg, odds, tmp, p_live, p_joint);
                int pick = choose_byte(tmp, buf, i, temp, ga->penalty, &rng);
                if (!pick) break;
                if (ga->mem_mode == 2)
                    update_mix(&odds, log(p_joint[pick] + 1e-30) - log(p_live[pick] + 1e-30));
                buf[len++] = (uint8_t)pick;
                ctx_buf[ctx_len] = (uint8_t)pick;
                if (ga->mem_mode > 0) working_observe(&w_cur, (uint8_t)pick);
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
        fprintf(stderr, "Usage: code_v8_mem CKPT PROMPTS.bin OUT.bin [--mem-mode 0|1|2] [--gates PATH] [--bank PATH] [--policy 1] [--draws 8] [--seed 42] [--threads 12]\n");
        return 1;
    }
    const char *ckpt = argv[1], *prompts_path = argv[2], *out_path = argv[3];
    const char *gates_path = "runs/v8/working/warm_gates.1024.bin";
    const char *bank_path  = "runs/v8/std64_clean.bin";
    int policy = 1, mem_mode = 0, draws = 8, seed_base = 42, nthr = 12;
    float penalty = 1.18f;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--policy") && i + 1 < argc) policy = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mem-mode") && i + 1 < argc) mem_mode = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--penalty") && i + 1 < argc) penalty = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--gates") && i + 1 < argc) gates_path = argv[++i];
        else if (!strcmp(argv[i], "--bank") && i + 1 < argc) bank_path = argv[++i];
        else if (!strcmp(argv[i], "--draws") && i + 1 < argc) draws = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed_base = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nthr = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }
    if (nthr < 1) nthr = 1;
    if (nthr > 16) nthr = 16;

    WarmGates wg = {0};
    Bank64 ext = {0};
    if (mem_mode > 0) {
        FILE *gf = fopen(gates_path, "rb");
        assert(gf && fread(&wg, sizeof wg, 1, gf) == 1 && fgetc(gf) == EOF && !fclose(gf));
        assert(!memcmp(wg.key, "WGAT7v1", 8));
    }
    if (mem_mode == 2) {
        FILE *bf = fopen(bank_path, "rb"); assert(bf);
        fseek(bf, 0, SEEK_END); size_t blen = (size_t)ftell(bf); rewind(bf);
        uint8_t *bdata = malloc(blen); assert(bdata && fread(bdata, 1, blen, bf) == blen && !fclose(bf));
        b64_init_from(&ext, bdata, blen);
        free(bdata);
    }

    FILE *pf = fopen(prompts_path, "rb"); assert(pf);
    fseek(pf, 0, SEEK_END); size_t flen = (size_t)ftell(pf); rewind(pf);
    uint8_t *pdata = malloc(flen + 1); assert(pdata && fread(pdata, 1, flen, pf) == flen && !fclose(pf));

    int cap = 256, ntasks = 0;
    const uint8_t **ptrs = malloc((size_t)cap * sizeof *ptrs);
    size_t *lens = malloc((size_t)cap * sizeof *lens);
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
    uint8_t **outs = calloc((size_t)ntasks * draws, sizeof(uint8_t *));
    int *out_lens = calloc((size_t)ntasks * draws, sizeof(int));

    double t0 = now_s();
    pthread_t th[16]; GenArg ga[16];
    for (int i = 0; i < nthr; i++) {
        ga[i] = (GenArg){&m, &wg, &ext, ptrs, lens, ntasks, draws, policy, mem_mode, seed_base, i, nthr, penalty, outs, out_lens, 0};
        pthread_create(&th[i], NULL, gen_worker, &ga[i]);
    }
    size_t tot_bytes = 0;
    for (int i = 0; i < nthr; i++) { pthread_join(th[i], NULL); tot_bytes += ga[i].gen_bytes; }
    double dt = now_s() - t0;

    FILE *of = fopen(out_path, "wb"); assert(of);
    for (int i = 0; i < ntasks * draws; i++) {
        if (out_lens[i] > 0) assert(fwrite(outs[i], 1, (size_t)out_lens[i], of) == (size_t)out_lens[i]);
        fputc(0, of);
        free(outs[i]);
    }
    fclose(of);
    printf("code_v8_mem mode=%d pen=%.2f seed=%d tasks=%d draws=%d bytes=%zu time=%.2fs (%.1f B/s)\n",
           mem_mode, penalty, seed_base, ntasks, draws, tot_bytes, dt, tot_bytes / dt);

    if (mem_mode == 2) b64_free(&ext);
    free(outs); free(out_lens); free(ptrs); free(lens); free(pdata); cmodel_free(&m);
    return 0;
}
