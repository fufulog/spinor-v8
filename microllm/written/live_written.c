// Streaming M3 generation for the separate spec-to-code compiler benchmark.
// Daughter mode mirrors daughter/live.c's suite; written mode replaces the
// parent/Daughter prior with the trained written readout. No test or reference
// text enters this process.
#define main engine_main
#include "../src/engine.c"
#undef main
#include "../daughter/daughter.h"
#include "../daughter/history.h"
#include "../probes/episodic/probe.h"
#include "machine.h"
#include "corpus.h"
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

typedef struct {
    Model model;
    Workspace workspace;
    StreamState prompt, work;
    Daughter initial, net;
    DaughterMemory context, session;
    float last[VOCAB];
} Live;

typedef struct {
    const unsigned char *data;
    size_t size;
} Bytes;

static Bytes read_bytes(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        perror(path);
        exit(1);
    }
    struct stat st;
    if (fstat(fd, &st) || st.st_size <= 0 || (uint64_t)st.st_size > UINT32_MAX) {
        fprintf(stderr, "invalid file length: %s\n", path);
        exit(1);
    }
    void *buf = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (buf == MAP_FAILED) {
        perror("mmap");
        exit(1);
    }
    return (Bytes){(const unsigned char *)buf, (size_t)st.st_size};
}

typedef struct {
    WModel w;
    Bytes index;
    Corpus corpus;
    int has_source;
} Written;

static void fail_live(const char *msg) {
    fprintf(stderr, "written live: %s\n", msg);
    exit(1);
}

static void start_live(Live *l, const char *adapter) {
    if (daughter_load(adapter, &l->initial)) {
        perror(adapter);
        exit(1);
    }
    gpu_init();
    kernels_load("src/kernels.cu", "src/kernels.ptx");
    stream_kernels_load(".");
    ModelCfg cfg = make_cfg(ARM_TRI_R32_BOLTZ_10M, 8, 0);
    model_init(&l->model, cfg, 42);
    model_load(&l->model, "ckpts/blood_10m_m3.bin");
    ws_init(&l->workspace, cfg, 1, 512, cfg.default_K);
    stream_state_init(&l->prompt, cfg);
    stream_state_init(&l->work, cfg);
}

static void stop_live(Live *l) {
    stream_state_free(&l->prompt);
    stream_state_free(&l->work);
    ws_free(&l->workspace);
    model_free(&l->model);
    free(l);
}

static void restore(DaughterMemory *m, size_t n) {
    daughter_reset(m);
    if (n > UINT32_MAX - m->counts[1])
        fail_live("byte counter exhausted, start a new history");
}

static void prepare(Live *l, const uint8_t *input, size_t n, float rate) {
    if (!n || n > INT32_MAX)
        fail_live("empty or oversized prompt");
    restore(&l->context, n);
    daughter_prime(&l->context, input, 1);
    l->net = l->initial;
    int cap = l->workspace.max_T;
    int toks[SEQ];
    static float logits[SEQ * VOCAB];
    stream_state_reset(&l->prompt);
    for (size_t off = 0; off < n;) {
        int count = (n - off > (size_t)cap) ? cap : (int)(n - off);
        for (int j = 0; j < count; j++)
            toks[j] = input[off + j];
        model_stream_chunk(&l->model, &l->workspace, &l->prompt, toks, count);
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

// mode 0 = Daughter only (matches daughter/live.c), mode 1 = written readout.
static int emit(Live *l, const Written *wh, int mode, const WMemory *base_mem, const CState *base_cs,
                int count, uint8_t *out, int seed, float temp, float penalty, int braces) {
    l->session = l->context;
    stream_state_copy(&l->work, &l->prompt);
    WMemory *wm = NULL;
    CState cs = {0};
    if (mode) {
        wm = malloc(sizeof(*wm));
        if (!wm)
            fail_live("out of memory");
        *wm = *base_mem;
        cs = *base_cs;
    }
    float z[VOCAB];
    memcpy(z, l->last, sizeof(z));
    Rng rng = {(uint64_t)seed * 997 + 7};
    int depth = 1, in_string = 0, escape = 0;
    for (int i = 0; i < count; i++) {
        double p[VOCAB], copy[VOCAB];
        daughter_predict(&l->net, &l->session, z, p, copy);
        float peak = z[0];
        for (int j = 1; j < 256; j++)
            peak = fmaxf(peak, z[j]);
        double norm = 0;
        for (unsigned j = 0; j < 256; j++)
            norm += exp((double)z[j] - peak);
        double shift = peak + log(norm);
        if (mode) {
            CStat tree[256];
            const CStat *src = NULL;
            if (wh->has_source) {
                corpus_tree(&wh->corpus, &cs, tree);
                src = tree;
            }
            double wprobs[VOCAB];
            written_predict(&wh->w, wm, src, z, p, wprobs);
            float wz[VOCAB];
            for (unsigned j = 0; j < 256; j++)
                wz[j] = (float)(log(fmax(1e-300, wprobs[j])) + shift);
            int pick = choose_byte(wz, out, i, temp, penalty, &rng);
            if (!pick) {
                free(wm);
                return i;
            }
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
                else if (pick == '}' && --depth == 0) {
                    free(wm);
                    return i + 1;
                }
            }
            if (i + 1 < count) {
                daughter_advance(&l->session, pick);
                written_advance(wm, pick);
                if (wh->has_source) {
                    CStat path[8];
                    corpus_observe(&wh->corpus, &cs, pick, path);
                }
                model_stream_chunk(&l->model, &l->workspace, &l->work, &pick, 1);
                CU_CHK(G.cuMemcpyDtoH(z, l->workspace.logits, sizeof(z)));
            }
        } else {
            for (unsigned j = 0; j < 256; j++)
                z[j] = (float)(log(fmax(1e-300, p[j])) + shift);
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
                daughter_advance(&l->session, pick);
                model_stream_chunk(&l->model, &l->workspace, &l->work, &pick, 1);
                CU_CHK(G.cuMemcpyDtoH(z, l->workspace.logits, sizeof(z)));
            }
        }
    }
    free(wm);
    return count;
}

static void suite(Live *l, const Written *wh, int mode, const ByteData *data, int draws, float rate) {
    if (draws < 1 || draws > 32)
        fail_live("invalid suite settings");
    if (mode && wh->has_source && !(wh->w.flags & (W_SOURCE | W_FIXED)))
        fail_live("invalid written settings");
    unsigned docs = 0;
    for (size_t f = 0; f < data->len;) {
        const uint8_t *nul = memchr(data->data + f, 0, data->len - f);
        if (!nul || nul == data->data + f)
            fail_live("expected NUL-separated prompts");
        size_t n = (size_t)(nul - (data->data + f));
        const uint8_t *prompt = data->data + f;
        prepare(l, prompt, n, rate);
        WMemory *base_mem = NULL;
        CState base_cs;
        if (mode) {
            base_mem = malloc(sizeof(*base_mem));
            if (!base_mem)
                fail_live("out of memory");
            written_reset(base_mem);
            written_prime(&wh->w, base_mem, prompt, n);
            if (wh->has_source) {
                corpus_reset(&wh->corpus, &base_cs);
                corpus_prime(&wh->corpus, &base_cs, prompt, n);
            }
        }
        for (int seed = 0; seed < draws; seed++) {
            uint8_t out[180];
            int len = emit(l, wh, mode, base_mem, &base_cs, (int)sizeof(out), out, seed,
                           seed ? .40f : 0.f, 1.18f, 1);
            if (fwrite(out, 1, (size_t)len, stdout) != (size_t)len || fputc(0, stdout) == EOF)
                fail_live("write failure");
        }
        free(base_mem);
        fflush(stdout);
        fprintf(stderr, "completed prompt %u\n", ++docs);
        f = (size_t)(nul - data->data) + 1;
    }
}

static double arg_number(const char *s, double low, double high) {
    char *tail;
    double x = strtod(s, &tail);
    if (tail == s || *tail || !isfinite(x) || x < low || x > high)
        fail_live("invalid number");
    return x;
}

static void load_written(Written *wh, unsigned flags, const char *weights, const char *index) {
    memset(wh, 0, sizeof(*wh));
    if (written_load(weights, &wh->w))
        fail_live("cannot load written readout");
    if (wh->w.flags != flags)
        fail_live("readout flags do not match --flags");
    if (flags & (W_SOURCE | W_FIXED)) {
        if (!index)
            fail_live("source flags require --index");
        wh->index = read_bytes(index);
        if (corpus_view(&wh->corpus, wh->index.data, wh->index.size))
            fail_live("invalid source index");
        wh->has_source = 1;
    }
}

static void usage(void) {
    fprintf(stderr,
            "Run from microllm. M3 only.\n"
            "  suite PROMPTS [--mode daughter|written] [--weights MODEL] [--flags full|local|fixed]\n"
            "                [--index INDEX] [--adapter ADAPTER] [--draws N] [--rate R]\n"
            "Outputs one NUL-terminated completion per draw for each prompt.\n");
}

int main(int argc, char **argv) {
    if (argc < 2 || strcmp(argv[1], "suite")) {
        usage();
        return 2;
    }
    if (argc < 3)
        fail_live("missing prompts");
    const char *prompts = argv[2];
    const char *weights = NULL, *index = NULL;
    const char *adapter = "runs/daughter/models/m3.spinor.42.bin";
    unsigned flags = 255;
    int mode = 1, draws = 8;
    float rate = .004f;
    for (int i = 3; i < argc; i++) {
        const char *key = argv[i];
        if (i + 1 >= argc)
            fail_live("missing option value");
        const char *v = argv[++i];
        if (!strcmp(key, "--weights"))
            weights = v;
        else if (!strcmp(key, "--index"))
            index = v;
        else if (!strcmp(key, "--adapter"))
            adapter = v;
        else if (!strcmp(key, "--mode")) {
            if (!strcmp(v, "daughter"))
                mode = 0;
            else if (!strcmp(v, "written"))
                mode = 1;
            else
                fail_live("mode must be daughter or written");
        } else if (!strcmp(key, "--flags")) {
            if (!strcmp(v, "full"))
                flags = 255;
            else if (!strcmp(v, "local"))
                flags = 191;
            else if (!strcmp(v, "fixed"))
                flags = 256;
            else
                fail_live("flags must be full, local or fixed");
        } else if (!strcmp(key, "--draws"))
            draws = (int)arg_number(v, 1, 32);
        else if (!strcmp(key, "--rate"))
            rate = (float)arg_number(v, 0, .1);
        else
            fail_live("unknown option");
    }
    if (mode && !weights)
        fail_live("missing --weights");
    Written wh;
    memset(&wh, 0, sizeof(wh));
    if (mode)
        load_written(&wh, flags, weights, index);
    ByteData data = data_open(prompts);
    if (!data.len || !memchr(data.data, 0, data.len))
        fail_live("prompts must be NUL-separated");
    Live *l = calloc(1, sizeof(*l));
    if (!l)
        fail_live("out of memory");
    start_live(l, adapter);
    suite(l, &wh, mode, &data, draws, rate);
    stop_live(l);
    if (mode)
        munmap((void *)wh.index.data, wh.index.size);
    data_close(&data);
    return 0;
}
