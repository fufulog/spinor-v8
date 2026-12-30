/* The two parent engines have incompatible Model/Workspace layouts. Compile
 * this client twice and reuse the original kernels and checkpoint loaders. */
#define main engine_main
#ifdef SCORE_V5
#include "../src/engine_v2.c"
#define FAMILY "v5"
#else
#include "../src/engine.c"
#define FAMILY "m3"
#endif
#undef main
#include "daughter.h"
#include "history.h"
#include "../probes/episodic/probe.h"
#include <errno.h>
#include <sys/stat.h>

enum { ONLY_PARENT, WITH_COPY, WITH_DAUGHTER, N_MODES };
static const char *modes[] = {"base", "copy", "daughter"};
enum { D_PROMPT = SEQ - SCORED + 1, D_TAIL = 64 };
typedef struct {
    Model model;
    Workspace workspace;
#ifdef SCORE_V5
    int tokens[SEQ], n;
#else
    StreamState prompt, work;
#endif
    Daughter initial, net;
    DaughterMemory context, session;
    float last[VOCAB];
} Live;

static void fail_live(const char *msg) {
    fprintf(stderr, "daughter: %s\n", msg);
    exit(1);
}
static void start_live(Live *l, const char *adapter) {
    if (daughter_load(adapter, &l->initial)) {
        perror(adapter);
        exit(1);
    }
    gpu_init();
#ifdef SCORE_V5
    g_gemmEx = (cublasGemmEx_fn)sym_req(G.h_cublas, "cublasGemmEx");
    g_fp16 = 1;
    kernels_load("src/kernels_v2.cu", "src/kernels_v2.ptx");
    ModelCfg cfg = make_cfg(ARM_V5_W1024_CHAMP, 4, 1);
    const char *parent = "ckpts/blood_v5_w1024_memory.bin";
    int cap = SEQ;
#else
    kernels_load("src/kernels.cu", "src/kernels.ptx");
    stream_kernels_load(".");
    ModelCfg cfg = make_cfg(ARM_TRI_R32_BOLTZ_10M, 8, 0);
    const char *parent = "ckpts/blood_10m_m3.bin";
    int cap = 512;
    stream_state_init(&l->prompt, cfg);
    stream_state_init(&l->work, cfg);
#endif
    model_init(&l->model, cfg, 42);
    model_load(&l->model, parent);
    ws_init(&l->workspace, cfg, 1, cap, cfg.default_K);
}
static void stop_live(Live *l) {
#ifndef SCORE_V5
    stream_state_free(&l->prompt);
    stream_state_free(&l->work);
#endif
    ws_free(&l->workspace);
    model_free(&l->model);
    free(l);
}
#ifdef SCORE_V5
static void full_forward(Live *l, const int *toks, int n) {
    CU_CHK(G.cuMemcpyHtoD(l->workspace.d_idx, toks, n * sizeof(int)));
    model_forward(&l->model, &l->workspace, 1, n, l->model.cfg.default_K, 0, NULL);
}
#endif

// Historical prefix is visible only to memory. Prompt bytes are visible to
// both models. Train on known transitions, including across chunk boundaries.
static void restore(DaughterMemory *m, const char *memory, size_t n) {
    daughter_reset(m);
    if (memory && daughter_history_load(memory, m)) {
        perror(memory);
        exit(1);
    }
    if (n > UINT32_MAX - m->counts[1])
        fail_live("byte counter exhausted, start a new history");
}
static void prepare(Live *l, const uint8_t *past, size_t old, const uint8_t *input, size_t n,
                    float rate, const char *memory) {
    if (!n || n > INT32_MAX)
        fail_live("empty or oversized prompt");
    restore(&l->context, memory, old + n);
    daughter_prime(&l->context, past, old);
    daughter_prime(&l->context, input, 1);
    l->net = l->initial;
    int cap = l->workspace.max_T;
    int toks[SEQ];
    static float logits[SEQ * VOCAB];
#ifndef SCORE_V5
    stream_state_reset(&l->prompt);
#endif
    for (size_t off = 0; off < n;) {
        int count = (n - off > (size_t)cap) ? cap : (int)(n - off);
#ifdef SCORE_V5
        if (!off && n > (size_t)cap)
            count = (int)((n - 1) % cap) + 1;
#endif
        for (int j = 0; j < count; j++)
            toks[j] = input[off + j];
#ifdef SCORE_V5
        full_forward(l, toks, count);
        memcpy(l->tokens, toks, count * sizeof(*toks));
        l->n = count;
#else
        model_stream_chunk(&l->model, &l->workspace, &l->prompt, toks, count);
#endif
        CU_CHK(G.cuMemcpyDtoH(logits, l->workspace.logits, (size_t)count * VOCAB * sizeof(float)));
        for (int j = 0; j < count; j++) {
            float *z = logits + j * VOCAB;
            if (off + j + 1 < n) {
                uint8_t y = input[off + j + 1];
                float path[8];
                daughter_path(z, y, path);
                DScore p = daughter_learn(&l->net, &l->context, path, y, rate);
                if (!isfinite(p.predicted))
                    fail_live("nonfinite prompt prediction");
            } else
                memcpy(l->last, z, sizeof(l->last));
        }
        off += count;
    }
}

static int choose_byte(float z[256], const uint8_t *out, int pos, float temp, float penalty, Rng *r) {
    // Keep logits on the same offset as the parent for the existing repetition rule.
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
    for (int j = 1; j < 256; j++)
        if (z[j] > z[best])
            best = j;
    if (temp <= 1e-5f)
        return best;
    float mx = z[best], sum = 0;
    int order[256];
    for (int j = 0; j < 256; j++) {
        z[j] = expf((z[j] - mx) / temp);
        sum += z[j];
        order[j] = j;
    }
    float cum = 0;
    int cut = 0;
    while (cut < 256 && cum < .9f) {
        int b = cut;
        for (int j = cut + 1; j < 256; j++)
            if (z[order[j]] > z[order[b]])
                b = j;
        int swap = order[cut];
        order[cut] = order[b];
        order[b] = swap;
        cum += z[order[cut++]] / sum;
    }
    float u = rng_f32(r) * cum, acc = 0;
    for (int i = 0; i < cut; i++) {
        acc += z[order[i]] / sum;
        if (acc >= u)
            return order[i];
    }
    return best;
}

static int emit(Live *l, int mode, int count, uint8_t *out, int seed, float temp, float penalty,
                int braces) {
    l->session = l->context;
#ifdef SCORE_V5
    int tokens[SEQ], n = l->n;
    memcpy(tokens, l->tokens, n * sizeof(int));
#else
    stream_state_copy(&l->work, &l->prompt);
#endif
    float z[VOCAB];
    memcpy(z, l->last, sizeof(z));
    Rng rng = {(uint64_t)seed * 997 + 7};
    int depth = 1, in_string = 0, escape = 0;
    for (int i = 0; i < count; i++) {
        if (mode != ONLY_PARENT) {
            double p[256], copy[256];
            daughter_predict(&l->net, &l->session, z, p, copy);
            float peak = z[0];
            for (int j = 1; j < 256; j++)
                peak = fmaxf(peak, z[j]);
            double norm = 0;
            for (int j = 0; j < 256; j++)
                norm += exp((double)z[j] - peak);
            double shift = peak + log(norm);
            for (int j = 0; j < 256; j++)
                z[j] = (float)(log(fmax(1e-300, mode == WITH_COPY ? copy[j] : p[j])) + shift);
        }
        int pick = choose_byte(z, out, i, temp, penalty, &rng);
        if (!pick)
            return i;
        out[i] = pick;
        if (braces) {
            if (in_string) {
                if (escape)
                    escape = 0;
                else if (pick == 92)
                    escape = 1;
                else if (pick == 34)
                    in_string = 0;
            } else if (pick == 34)
                in_string = 1;
            else if (pick == '{')
                depth++;
            else if (pick == '}' && --depth == 0)
                return i + 1;
        }
        if (i + 1 < count) {
            if (mode != ONLY_PARENT)
                daughter_advance(&l->session, pick);
#ifdef SCORE_V5
            if (n == SEQ) {
                memmove(tokens, tokens + 1, (SEQ - 1) * sizeof(int));
                n--;
            }
            tokens[n++] = pick;
            full_forward(l, tokens, n);
            CU_CHK(G.cuMemcpyDtoH(z, l->workspace.logits + (size_t)(n - 1) * sizeof(z), sizeof(z)));
#else
            model_stream_chunk(&l->model, &l->workspace, &l->work, &pick, 1);
            CU_CHK(G.cuMemcpyDtoH(z, l->workspace.logits, sizeof(z)));
#endif
        }
    }
    return count;
}

static int repeated_span(const uint8_t *s, int n) {
    for (int i = 16; i + 16 <= n; i++)
        for (int j = 0; j + 16 <= i; j++)
            if (!memcmp(s + j, s + i, 16))
                return 1;
    return 0;
}
static void continuations(Live *l, ByteData data, float rate) {
    double begin = now_sec();
    unsigned docs = 0;
    puts("file_start,target,arm,matched_prefix,output_length,repeated_16,reference_repeated_16");
    for (size_t f = 0; f < data.len;) {
        const uint8_t *nul = memchr(data.data + f, 0, data.len - f);
        size_t end = nul ? (size_t)(nul - data.data) : data.len;
        if (end - f >= 2 * SEQ + 1) {
            size_t off = f + SEQ + (end - f - 1) % SEQ;
            prepare(l, data.data + f, off - f, data.data + off, D_PROMPT, rate, NULL);
            uint8_t out[N_MODES][D_TAIL];
            int lengths[N_MODES];
            // Finish all arms before reading any reference continuations.
            for (int a = 0; a < N_MODES; a++)
                lengths[a] = emit(l, a, D_TAIL, out[a], 0, 0, 1, 0);
            const uint8_t *truth = data.data + off + D_PROMPT;
            for (int a = 0; a < N_MODES; a++) {
                int good = 0;
                while (good < lengths[a] && truth[good] == out[a][good])
                    good++;
                printf("%zu,%zu,%s,%d,%d,%d,%d\n", f, off + D_PROMPT, modes[a], good, lengths[a],
                       repeated_span(out[a], lengths[a]), repeated_span(truth, D_TAIL));
            }
            if (++docs % 50 == 0) {
                fflush(stdout);
                fprintf(stderr, "%u files, %.2fs\n", docs, now_sec() - begin);
            }
        }
        f = end + 1;
    }
    fprintf(stderr, "%u files, %.2fs\n", docs, now_sec() - begin);
}

// Batch the Blood benchmark prompts through one GPU context. Reference
// implementations and unit tests never enter this process.
static void suite(Live *l, ByteData data, int draws, float rate) {
    unsigned docs = 0;
    for (size_t f = 0; f < data.len;) {
        const uint8_t *nul = memchr(data.data + f, 0, data.len - f);
        if (!nul || nul == data.data + f)
            fail_live("expected NUL-separated prompts");
        size_t n = nul - (data.data + f);
        prepare(l, NULL, 0, data.data + f, n, rate, NULL);
        for (int a = 0; a < N_MODES; a++) {
            for (int seed = 0; seed < draws; seed++) {
                uint8_t out[180];
                int bytes = emit(l, a, 180, out, seed, seed ? .40f : 0, 1.18f, 1);
                if (fwrite(out, 1, bytes, stdout) != (size_t)bytes || fputc(0, stdout) == EOF)
                    fail_live("write failure");
            }
        }
        fflush(stdout);
        fprintf(stderr, "completed prompt %u\n", ++docs);
        f += n + 1;
    }
}
static double arg_number(const char *s, double low, double high) {
    char *tail;
    double x = strtod(s, &tail);
    if (tail == s || *tail || !isfinite(x) || x < low || x > high)
        fail_live("invalid number");
    return x;
}
static void usage(void) {
    fprintf(stderr,
            "Run from microllm. Parent: " FAMILY "\n"
            "  gen FILE [--mode base|copy|daughter] [--bytes N] [--temp T] [--seed N] [--stop-brace]\n"
            "  remember FILE --save NEW_HISTORY [--memory PREVIOUS_HISTORY] (CPU only)\n"
            "  adapt FILE --save NEW_WEIGHTS\n"
            "  complete data/blood_test.bin\n"
            "  suite PROMPTS --draws N\n"
            "gen and adapt accept --memory HISTORY. Histories contain private source statistics.\n"
            "Model commands accept --weights CHECKPOINT and --rate ETA (default .004).\n");
}
int main(int argc, char **argv) {
    if (argc < 3) {
        usage();
        return argc == 2 && !strcmp(argv[1], "--help") ? 0 : 2;
    }
    const char *cmd = argv[1], *input = argv[2], *save = NULL, *memory = NULL;
    int remember = !strcmp(cmd, "remember"), adapt = !strcmp(cmd, "adapt");
    const char *weights = "runs/daughter/models/" FAMILY ".spinor.42.bin";
    int mode = WITH_DAUGHTER, count = 128, draws = 1, seed = 0, braces = 0;
    float rate = .004f, temp = 0;
    for (int i = 3; i < argc; i++) {
        const char *key = argv[i];
        if (remember && strcmp(key, "--memory") && strcmp(key, "--save"))
            fail_live("remember accepts only --save and --memory");
        if (!strcmp(key, "--stop-brace")) {
            braces = 1;
            continue;
        }
        if (i + 1 >= argc)
            fail_live("missing option value");
        const char *v = argv[++i];
        if (!strcmp(key, "--weights"))
            weights = v;
        else if (!strcmp(key, "--memory"))
            memory = v;
        else if (!strcmp(key, "--save"))
            save = v;
        else if (!strcmp(key, "--bytes"))
            count = (int)arg_number(v, 1, 65536);
        else if (!strcmp(key, "--draws"))
            draws = (int)arg_number(v, 1, 32);
        else if (!strcmp(key, "--seed"))
            seed = (int)arg_number(v, 0, INT32_MAX);
        else if (!strcmp(key, "--rate"))
            rate = (float)arg_number(v, 0, .1);
        else if (!strcmp(key, "--temp"))
            temp = (float)arg_number(v, 0, 5);
        else if (!strcmp(key, "--mode")) {
            mode = 0;
            while (mode < N_MODES && strcmp(v, modes[mode]))
                mode++;
            if (mode == N_MODES)
                fail_live("unknown mode");
        } else
            fail_live("unknown option");
    }
    if (!remember && !adapt && strcmp(cmd, "gen") && strcmp(cmd, "complete") && strcmp(cmd, "suite"))
        fail_live("unknown command");
    if ((adapt || remember) != (save != NULL))
        fail_live("adapt and remember require --save, generation never writes a checkpoint");
    if (memory && !(remember || adapt || (!strcmp(cmd, "gen") && mode == WITH_DAUGHTER)))
        fail_live("history is only for remember, adapt and Daughter generation");
    if (save && (!rate || !access(save, F_OK)))
        fail_live("use a new destination and positive rate");
    ByteData data = data_open(input);
    if ((remember || adapt || !strcmp(cmd, "gen")) && (!data.len || memchr(data.data, 0, data.len)))
        fail_live("expected one nonempty file without NUL bytes");
    if (save)
        umask(0077);
    if (remember) {
        DaughterMemory *m = malloc(sizeof(*m));
        if (!m)
            fail_live("out of memory");
        restore(m, memory, data.len);
        daughter_prime(m, data.data, data.len);
        if (daughter_history_save(save, m)) {
            perror(save);
            return 1;
        }
        fprintf(stderr, "saved statistics for %u trusted bytes to %s\n", m->counts[1], save);
        free(m);
        data_close(&data);
        return 0;
    }
    Live *l = calloc(1, sizeof(*l));
    if (!l)
        fail_live("out of memory");
    start_live(l, weights);
    if (!strcmp(cmd, "complete"))
        continuations(l, data, rate);
    else if (!strcmp(cmd, "suite"))
        suite(l, data, draws, rate);
    else {
        prepare(l, NULL, 0, data.data, data.len, rate, memory);
        if (save) {
            if (daughter_save(save, &l->net)) {
                perror(save);
                return 1;
            }
            fprintf(stderr, "updated %zu times, saved %s\n", data.len - 1, save);
        } else {
            uint8_t *out = malloc(count);
            if (!out)
                fail_live("out of memory");
            int n = emit(l, mode, count, out, seed, temp, 1, braces);
            if (fwrite(out, 1, n, stdout) != (size_t)n)
                fail_live("write failure");
            free(out);
        }
    }
    stop_live(l);
    data_close(&data);
    return 0;
}
