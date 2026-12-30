// 16-Thread Pure-CPU Drop-In Generator for Spinor-V7 (exact match to v6/code_v6.c).
// Usage: code_v6_cpu CKPT PROMPTS.bin OUT.responses.bin [--policy 0|1] [--draws 8] [--seed 42] [--threads 16]
#include "spinor_cpu.h"
#include <pthread.h>
#include <time.h>

enum { MAX_OUT = 180 };

typedef struct { uint64_t s; } Rng;
static uint64_t rng_u64(Rng *r) {
    uint64_t z = (r->s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static float rng_f32(Rng *r) { return (float)((rng_u64(r) >> 40) * (1.0 / 16777216.0)); }
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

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
    for (int j = 0; j < 256; j++) {
        z[j] = expf((z[j] - mx) / temp);
        sum += z[j];
        order[j] = j;
    }
    float cum = 0.0f;
    int cut = 0;
    while (cut < 256 && cum < 0.9f) {
        int b = cut;
        for (int j = cut + 1; j < 256; j++) if (z[order[j]] > z[order[b]]) b = j;
        int sw = order[cut]; order[cut] = order[b]; order[b] = sw;
        cum += z[order[cut++]] / sum;
    }
    float u = rng_f32(r) * cum, acc = 0.0f;
    for (int i = 0; i < cut; i++) {
        acc += z[order[i]] / sum;
        if (acc >= u) return order[i];
    }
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
    // Only need to copy the populated prefix [0 .. pos-1] of KV ring (pos < kv_cap)!
    int n_kv = src->pos < src->kv_cap ? src->pos : src->kv_cap;
    for (int l = 0; l < CNL; l++) {
        for (int h = 0; h < CH; h++) {
            size_t gb = ((size_t)l * CH + h) * src->kv_cap;
            memcpy(dst->G + gb, src->G + gb, (size_t)n_kv * sizeof(float));
            size_t kb = gb * CDH, kn = (size_t)n_kv * CDH * sizeof(float);
            memcpy(dst->kr + kb, src->kr + kb, kn);
            memcpy(dst->ki + kb, src->ki + kb, kn);
            memcpy(dst->vr + kb, src->vr + kb, kn);
            memcpy(dst->vi + kb, src->vi + kb, kn);
        }
    }
}

typedef struct {
    const CModel *m;
    const uint8_t **ptrs;
    const size_t *lens;
    int ntasks, draws, policy, seed_base, tid, nthr;
    uint8_t **outs;   // [ntasks * draws]
    int *out_lens;    // [ntasks * draws]
    size_t gen_bytes;
} GenArg;

static void *gen_worker(void *arg) {
    GenArg *ga = (GenArg *)arg;
    CState saved, cur;
    cstate_init(&saved, 1024);
    cstate_init(&cur, 1024);
    float last_logits[CVOC], z[CVOC], tmp[CVOC];
    for (int t = ga->tid; t < ga->ntasks; t += ga->nthr) {
        cstate_reset(&saved, ga->m, ga->policy);
        size_t plen = ga->lens[t];
        assert(plen >= 2 && plen < 1024);
        for (size_t i = 0; i < plen; i++) c_step(ga->m, &saved, ga->ptrs[t][i], last_logits);
        for (int d = 0; d < ga->draws; d++) {
            cstate_copy(&cur, &saved);
            memcpy(z, last_logits, sizeof z);
            Rng rng = {(uint64_t)(ga->seed_base * 1000 + t * 100 + d) * 997ULL + 7ULL};
            float temp = (d == 0) ? 0.0f : 0.40f;
            uint8_t *buf = (uint8_t *)malloc(MAX_OUT);
            assert(buf);
            int depth = 1, in_str = 0, esc = 0, len = 0;
            for (int i = 0; i < MAX_OUT; i++) {
                memcpy(tmp, z, sizeof tmp);
                int pick = choose_byte(tmp, buf, i, temp, 1.18f, &rng);
                if (!pick) break;
                buf[len++] = (uint8_t)pick;
                if (in_str) {
                    if (esc) esc = 0;
                    else if (pick == '\\') esc = 1;
                    else if (pick == '"') in_str = 0;
                } else if (pick == '"') {
                    in_str = 1;
                } else if (pick == '{') {
                    depth++;
                } else if (pick == '}' && --depth == 0) {
                    break;
                }
                if (i + 1 < MAX_OUT) c_step(ga->m, &cur, pick, z);
            }
            int idx = t * ga->draws + d;
            ga->outs[idx] = buf;
            ga->out_lens[idx] = len;
            ga->gen_bytes += (size_t)len;
        }
    }
    cstate_free(&saved);
    cstate_free(&cur);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: code_v6_cpu CKPT PROMPTS.bin OUT.bin [--policy 0|1] [--draws 8] [--seed 42] [--threads 16]\n");
        return 1;
    }
    const char *ckpt = argv[1], *prompts_path = argv[2], *out_path = argv[3];
    int policy = 1, draws = 8, seed_base = 42, nthr = 16;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--policy") && i + 1 < argc) policy = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--draws") && i + 1 < argc) draws = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed_base = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nthr = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }
    if (nthr < 1) nthr = 1;
    if (nthr > 16) nthr = 16;

    FILE *pf = fopen(prompts_path, "rb"); assert(pf);
    fseek(pf, 0, SEEK_END); size_t flen = (size_t)ftell(pf); fseek(pf, 0, SEEK_SET);
    uint8_t *pdata = (uint8_t *)malloc(flen + 1);
    assert(pdata && fread(pdata, 1, flen, pf) == flen);
    fclose(pf);

    int cap = 256, ntasks = 0;
    const uint8_t **ptrs = (const uint8_t **)malloc((size_t)cap * sizeof *ptrs);
    size_t *lens = (size_t *)malloc((size_t)cap * sizeof *lens);
    for (size_t off = 0; off < flen; ) {
        size_t end = off;
        while (end < flen && pdata[end] != 0) end++;
        if (end > off) {
            if (ntasks == cap) {
                cap *= 2;
                ptrs = (const uint8_t **)realloc(ptrs, (size_t)cap * sizeof *ptrs);
                lens = (size_t *)realloc(lens, (size_t)cap * sizeof *lens);
            }
            ptrs[ntasks] = pdata + off;
            lens[ntasks] = end - off;
            ntasks++;
        }
        off = end + 1;
    }

    CModel m;
    cmodel_load(&m, ckpt);
    uint8_t **outs = (uint8_t **)calloc((size_t)ntasks * draws, sizeof(uint8_t *));
    int *out_lens = (int *)calloc((size_t)ntasks * draws, sizeof(int));

    double t0 = now_s();
    pthread_t th[16];
    GenArg ga[16];
    for (int i = 0; i < nthr; i++) {
        ga[i] = (GenArg){&m, ptrs, lens, ntasks, draws, policy, seed_base, i, nthr, outs, out_lens, 0};
        pthread_create(&th[i], NULL, gen_worker, &ga[i]);
    }
    size_t tot_bytes = 0;
    for (int i = 0; i < nthr; i++) {
        pthread_join(th[i], NULL);
        tot_bytes += ga[i].gen_bytes;
    }
    double dt = now_s() - t0;

    FILE *of = fopen(out_path, "wb"); assert(of);
    for (int i = 0; i < ntasks * draws; i++) {
        if (out_lens[i] > 0) fwrite(outs[i], 1, (size_t)out_lens[i], of);
        fputc(0, of);
        free(outs[i]);
    }
    fclose(of);
    fprintf(stderr, "code_v6_cpu(%d thr): tasks=%d draws=%d policy=%d seed=%d total_bytes=%zu elapsed=%.3fs (%.1f B/s)\n",
            nthr, ntasks, draws, policy, seed_base, tot_bytes, dt, (double)tot_bytes / dt);
    free(outs); free(out_lens); free(ptrs); free(lens); free(pdata);
    cmodel_free(&m);
    return 0;
}
