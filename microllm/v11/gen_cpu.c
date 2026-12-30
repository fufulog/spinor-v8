// Standalone CPU byte-level generator compatible with `engine_v2 gen` flags.
// Zero GPU VRAM usage; runs directly on CPU.
#include "../v7/spinor_cpu.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t s; } GenRng;
static uint64_t gen_rng_u64(GenRng *r) {
    uint64_t z = (r->s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static float gen_rng_f32(GenRng *r) {
    return (float)((gen_rng_u64(r) >> 40) * (1.0 / 16777216.0));
}

static int sample_byte(float z[256], const uint8_t *out, int pos,
                       float temp, float top_p, float rep_pen, GenRng *rng) {
    z[0] = -1e30f;
    if (rep_pen > 1.001f && pos >= 8) {
        int win = pos < 96 ? pos : 96;
        for (int k = 1; k <= win - 4; k++) {
            int j = pos - k;
            if (j >= 4 && memcmp(out + j - 4, out + pos - 4, 4) == 0) {
                float *x = &z[out[j]];
                *x = (*x > 0.0f) ? (*x / rep_pen) : (*x * rep_pen);
            }
        }
    }
    int best = 1;
    for (int j = 2; j < 256; j++) {
        if (z[j] > z[best]) best = j;
    }
    if (temp <= 1e-5f) return best;

    float mx = z[best];
    float probs[256];
    float sum = 0.0f;
    int order[256];
    for (int j = 0; j < 256; j++) {
        probs[j] = expf((z[j] - mx) / temp);
        sum += probs[j];
        order[j] = j;
    }
    if (top_p <= 0.0f || top_p > 1.0f) top_p = 1.0f;
    float inv_sum = 1.0f / sum;
    for (int j = 0; j < 256; j++) probs[j] *= inv_sum;

    float cum = 0.0f;
    int cut = 0;
    while (cut < 256 && cum < top_p) {
        int b = cut;
        for (int j = cut + 1; j < 256; j++) {
            if (probs[order[j]] > probs[order[b]]) b = j;
        }
        int sw = order[cut];
        order[cut] = order[b];
        order[b] = sw;
        cum += probs[order[cut++]];
    }
    if (cut == 0) return best;

    float u = gen_rng_f32(rng) * cum;
    float acc = 0.0f;
    for (int i = 0; i < cut; i++) {
        acc += probs[order[i]];
        if (acc >= u) return order[i];
    }
    return order[0];
}

int main(int argc, char **argv) {
    const char *load_path = "";
    const char *prompt_arg = "";
    const char *prompt_file = "";
    const char *score_body_file = "";
    int max_tokens = 320;
    float temp = 0.0f;
    float top_p = 0.92f;
    float rep_pen = 1.0f;
    int stop_brace = 0;
    int policy = 1;
    uint64_t seed = 42ULL;
    int trace_topk = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "gen") == 0 || strcmp(argv[i], "--big") == 0) {
            continue;
        } else if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) {
            i++;
        } else if (strcmp(argv[i], "--load") == 0 && i + 1 < argc) {
            load_path = argv[++i];
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt_arg = argv[++i];
        } else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) {
            prompt_file = argv[++i];
        } else if (strcmp(argv[i], "--score-body") == 0 && i + 1 < argc) {
            score_body_file = argv[++i];
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            max_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            temp = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            top_p = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--rep-pen") == 0 && i + 1 < argc) {
            rep_pen = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--stop-brace") == 0) {
            stop_brace = 1;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--policy") == 0 && i + 1 < argc) {
            policy = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--trace-topk") == 0 && i + 1 < argc) {
            trace_topk = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            fprintf(stderr, "Usage: gen_cpu --load CKPT (--prompt STR | --prompt-file FILE) "
                            "[--max-tokens N] [--temp F] [--top-p F] [--rep-pen F] "
                            "[--stop-brace] [--seed N]\n");
            return 0;
        } else {
            fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 1;
        }
    }

    if (!load_path[0]) {
        fprintf(stderr, "Error: --load CKPT is required\n");
        return 1;
    }

    char *pbuf = NULL;
    const uint8_t *prompt = (const uint8_t *)prompt_arg;
    size_t plen = strlen(prompt_arg);
    if (prompt_file[0]) {
        FILE *pf = fopen(prompt_file, "rb");
        if (!pf) { perror(prompt_file); return 1; }
        if (fseek(pf, 0, SEEK_END) != 0) { (void)fclose(pf); return 1; }
        long sz = ftell(pf);
        if (sz < 0) { (void)fclose(pf); return 1; }
        plen = (size_t)sz;
        rewind(pf);
        pbuf = (char *)malloc(plen + 1);
        if (!pbuf) { (void)fclose(pf); return 1; }
        if (plen > 0 && fread(pbuf, 1, plen, pf) != plen) {
            perror("fread"); free(pbuf); (void)fclose(pf); return 1;
        }
        pbuf[plen] = '\0';
        (void)fclose(pf);
        prompt = (const uint8_t *)pbuf;
    }
    if (plen == 0) {
        fprintf(stderr, "Error: empty prompt\n");
        free(pbuf);
        return 1;
    }
    if (max_tokens < 1) max_tokens = 1;
    if (max_tokens > 4096) max_tokens = 4096;

    CModel m;
    cmodel_load(&m, load_path);
    int ctx_cap = (int)plen + max_tokens + 64;
    if (ctx_cap < 1024) ctx_cap = 1024;
    CState st;
    cstate_init(&st, ctx_cap);
    cstate_reset(&st, &m, policy);

    float logits[CVOC];
    for (size_t i = 0; i < plen; i++) {
        c_step(&m, &st, prompt[i], logits);
    }

    if (score_body_file[0]) {
        FILE *bf = fopen(score_body_file, "rb");
        if (!bf) { perror(score_body_file); cstate_free(&st); cmodel_free(&m); free(pbuf); return 1; }
        if (fseek(bf, 0, SEEK_END) != 0) { (void)fclose(bf); cstate_free(&st); cmodel_free(&m); free(pbuf); return 1; }
        long bsz = ftell(bf);
        if (bsz <= 0) { (void)fclose(bf); cstate_free(&st); cmodel_free(&m); free(pbuf); return 1; }
        rewind(bf);
        uint8_t *bbuf = (uint8_t *)malloc((size_t)bsz);
        if (!bbuf || fread(bbuf, 1, (size_t)bsz, bf) != (size_t)bsz) {
            perror("fread"); free(bbuf); (void)fclose(bf); cstate_free(&st); cmodel_free(&m); free(pbuf); return 1;
        }
        (void)fclose(bf);
        double bits = 0.0;
        for (long i = 0; i < bsz; i++) {
            int y = bbuf[i];
            float mx = logits[0];
            for (int v = 1; v < 256; v++) if (logits[v] > mx) mx = logits[v];
            double s = 0.0;
            for (int v = 0; v < 256; v++) s += exp((double)(logits[v] - mx));
            double lp = (double)(logits[y] - mx) - log(s);
            bits += -lp / log(2.0);
            if (i + 1 < bsz) c_step(&m, &st, y, logits);
        }
        printf("%.6f %ld\n", bits / (double)bsz, bsz);
        free(bbuf); cstate_free(&st); cmodel_free(&m); free(pbuf);
        return 0;
    }

    uint8_t *out = (uint8_t *)malloc((size_t)max_tokens + 4);
    if (!out) { cstate_free(&st); cmodel_free(&m); free(pbuf); return 1; }

    GenRng rng = {seed * 997ULL + 7ULL};
    int depth = 1, in_str = 0, esc = 0, len = 0;
    float tmp[CVOC];
    for (int step = 0; step < max_tokens; step++) {
        memcpy(tmp, logits, sizeof tmp);
        if (trace_topk > 0) {
            float mx = tmp[1];
            for (int v = 2; v < 256; v++) if (tmp[v] > mx) mx = tmp[v];
            double sum = 0.0, p[256];
            for (int v = 0; v < 256; v++) { p[v] = (v == 0) ? 0.0 : exp((double)(tmp[v] - mx)); sum += p[v]; }
            double H = 0.0;
            for (int v = 1; v < 256; v++) { p[v] /= sum; if (p[v] > 1e-12) H -= p[v] * log2(p[v]); }
            int ord[256];
            for (int v = 0; v < 256; v++) ord[v] = v;
            int kmax = trace_topk < 16 ? trace_topk : 16;
            for (int i = 0; i < kmax; i++) {
                int b = i;
                for (int j = i + 1; j < 256; j++) if (p[ord[j]] > p[ord[b]]) b = j;
                int sw = ord[i]; ord[i] = ord[b]; ord[b] = sw;
            }
            fprintf(stderr, "step=%03d H=%.2fb", step, H);
            for (int i = 0; i < kmax; i++) {
                int ch = ord[i];
                if (ch == '\n') fprintf(stderr, " [\\n:%.2f]", p[ch]);
                else if (ch == ' ') fprintf(stderr, " [SP:%.2f]", p[ch]);
                else if (ch >= 33 && ch <= 126) fprintf(stderr, " [%c:%.2f]", ch, p[ch]);
                else fprintf(stderr, " [0x%02x:%.2f]", ch, p[ch]);
            }
            fprintf(stderr, "\n");
        }
        int pick = sample_byte(tmp, out, len, temp, top_p, rep_pen, &rng);
        if (pick == 0) break;
        out[len++] = (uint8_t)pick;
        if (stop_brace) {
            if (in_str) {
                if (esc) esc = 0;
                else if (pick == '\\') esc = 1;
                else if (pick == '"') in_str = 0;
            } else {
                if (pick == '"') in_str = 1;
                else if (pick == '{') depth++;
                else if (pick == '}' && --depth == 0) break;
            }
        }
        if (step + 1 < max_tokens) c_step(&m, &st, pick, logits);
    }

    if (len > 0 && fwrite(out, 1, (size_t)len, stdout) != (size_t)len) {
        perror("fwrite");
        free(out); cstate_free(&st); cmodel_free(&m); free(pbuf);
        return 1;
    }
    free(out);
    cstate_free(&st);
    cmodel_free(&m);
    free(pbuf);
    return 0;
}
