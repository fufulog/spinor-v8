// Spinor-V8.5 single-core streaming decoder & parity/throughput benchmark:
// Compares r8bus, r8bus_read, r8bus_spin4_kr, and r8bus_spin4_kr_read side-by-side!
#include "vstream.h"
#include <unistd.h>

enum { H_SP = 8, ROT_DIM = 32, SPIN4_NP = 256 * H_SP * 4 * 3 + 256 * H_SP + H_SP * 4 + 256 * ROT_DIM };

typedef struct {
    float ql[256][H_SP][4];   // pre-normalized left unit quaternions
    float qrc[256][H_SP][4];  // pre-normalized conjugated right unit quaternions
    float u[256][H_SP][4];    // pre-normalized reset anchors
    float rg[256][H_SP];      // pre-sigmoid reset gates
    float s0[H_SP][4];        // pre-normalized initial states
    float ro[256][ROT_DIM];   // linear readout W_ro
} Spin4Core;

typedef struct {
    float s[H_SP][4];         // exact 128-byte state!
} Spin4State;

static inline void norm4(const float *x, float y[4]) {
    float n2 = 1e-12f + x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3];
    float iv = 1.0f / sqrtf(n2);
    y[0] = x[0]*iv; y[1] = x[1]*iv; y[2] = x[2]*iv; y[3] = x[3]*iv;
}

static inline void qmul4(const float a[4], const float b[4], float c[4]) {
    c[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    c[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    c[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    c[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}

static void init_spin4_core(Spin4Core *sc, const float *rp) {
    int o = 0;
    const float *p_ql = rp + o; o += 256 * H_SP * 4;
    const float *p_qr = rp + o; o += 256 * H_SP * 4;
    const float *p_u  = rp + o; o += 256 * H_SP * 4;
    const float *p_rg = rp + o; o += 256 * H_SP;
    const float *p_s0 = rp + o; o += H_SP * 4;
    const float *p_ro = rp + o; o += 256 * ROT_DIM;
    assert(o == SPIN4_NP);
    for (int v = 0; v < 256; v++) {
        for (int h = 0; h < H_SP; h++) {
            norm4(p_ql + (v * H_SP + h) * 4, sc->ql[v][h]);
            float qr[4]; norm4(p_qr + (v * H_SP + h) * 4, qr);
            sc->qrc[v][h][0] = qr[0]; sc->qrc[v][h][1] = -qr[1];
            sc->qrc[v][h][2] = -qr[2]; sc->qrc[v][h][3] = -qr[3];
            norm4(p_u + (v * H_SP + h) * 4, sc->u[v][h]);
            sc->rg[v][h] = 1.0f / (1.0f + expf(-p_rg[v * H_SP + h]));
        }
        memcpy(sc->ro[v], p_ro + v * ROT_DIM, ROT_DIM * sizeof(float));
    }
    for (int h = 0; h < H_SP; h++) norm4(p_s0 + h * 4, sc->s0[h]);
}

static inline void spin4_reset(Spin4State *st, const Spin4Core *sc) {
    memcpy(st->s, sc->s0, sizeof st->s);
}

static inline void spin4_step(const Spin4Core *sc, Spin4State *st, uint8_t tok, float z[256]) {
    float flat[ROT_DIM];
    for (int h = 0; h < H_SP; h++) {
        float tmp[4], rot[4], pre[4];
        qmul4(sc->ql[tok][h], st->s[h], tmp);
        qmul4(tmp, sc->qrc[tok][h], rot);
        float r = sc->rg[tok][h], omr = 1.0f - r;
        const float *u = sc->u[tok][h];
        for (int k = 0; k < 4; k++) pre[k] = omr * rot[k] + r * u[k];
        norm4(pre, st->s[h]);
        memcpy(flat + 4 * h, st->s[h], 16);
    }
    for (int c = 0; c < 256; c++) {
        const float *w = sc->ro[c];
        float sum = 0;
        for (int j = 0; j < ROT_DIM; j++) sum += w[j] * flat[j];
        z[c] += sum;
    }
}

typedef struct {
    const char *name, *weights, *bridge;
    int has_spin4;
} Variant85;

static const Variant85 variants[] = {
    {"r8bus",               "r8bus_42_0_0",       NULL,                                          0},
    {"r8bus_read",          "r8bus_42_0_0",       "runs/v8/bridge/r8bus_42_0_0.read8",           0},
    {"r8bus_spin4_kr",      "r8bus_spin4_kr_42",  NULL,                                          1},
    {"r8bus_spin4_kr_read", "r8bus_spin4_kr_42",  "runs/v8/bridge/r8bus_spin4_kr_42_0_0.read8",  1},
};

typedef struct {
    float *p_base;
    VCore core;
    VStream *s;
    Spin4Core *s4;
    Spin4State s4st;
    Compiled *c;
    size_t ckpt_bytes;
} Engine85;

static int choose8(const float z[256]) {
    int y = 0; for (int j = 1; j < 256; j++) if (z[j] > z[y]) y = j; return y;
}

static int open_e85(Engine85 *e, const Variant85 *v) {
    Model m = config("r8bus");
    char path[512]; snprintf(path, sizeof path, "runs/v8/train/%s.f16", v->weights);
    if (access(path, R_OK) || (v->bridge && access(v->bridge, R_OK))) return 0;
    FILE *f = fopen(path, "rb"); assert(f);
    *e = (Engine85){0};
    size_t base_n = m.m.n_params;
    size_t file_n = v->has_spin4 ? (base_n + SPIN4_NP) : m.np;
    float *raw = malloc(file_n * 4); assert(raw);
    for (size_t i = 0; i < file_n; i++) {
        _Float16 a; assert(fread(&a, 2, 1, f) == 1 && isfinite((float)a));
        raw[i] = (float)a;
    }
    assert(fgetc(f) == EOF && !fclose(f));
    e->p_base = calloc(m.np, 4); assert(e->p_base);
    memcpy(e->p_base, raw, base_n * 4);
    e->ckpt_bytes = file_n * 2;
    if (v->has_spin4) {
        e->s4 = calloc(1, sizeof(Spin4Core)); assert(e->s4);
        init_spin4_core(e->s4, raw + base_n);
    }
    free(raw);
    if (v->bridge) e->c = load_compiled(v->bridge);
    init_vcore(&e->core, &m, e->p_base);
    e->s = new_vstream(&e->core);
    return 1;
}

static void close_e85(Engine85 *e) {
    free(e->p_base); free(e->core.p); free(e->s4); free(e->c); free_vstream(e->s);
}

static void reset_e85(Engine85 *e) {
    vstream_reset(e->s, &e->core);
    if (e->s4) spin4_reset(&e->s4st, e->s4);
}

static void decode85(Engine85 *e, uint8_t x, float z[256]) {
    v_step(&e->core, e->s, x, z);
    if (e->s4) spin4_step(e->s4, &e->s4st, x, z);
    if (e->c) readout(e->c, e->s->history, z, 0);
}

static size_t state_bytes(const Engine85 *e) {
    return sizeof(VStream) + (e->s->ridge ? sizeof(Ridge8) : 0) + (e->s4 ? sizeof(Spin4State) : 0);
}

static void verify_e85(Engine85 *e, const Variant85 *v, const uint8_t *x, int rows) {
    Workspace *ws = calloc(1, sizeof *ws);
    float *truth = malloc(VT * 256 * 4); assert(ws && truth);
    int count = 0, matches = 0; double max = 0, bits = 0, ref = 0;
    for (int i = 0; i < 32; i++) {
        const uint8_t *a = x + (rows * i / 32) * STRIDE;
        // Exact batch reference from run_one + exact independent Spin(4)-KR + .read8
        run_one(&e->core.model, e->p_base, NULL, ws, a, NULL, truth);
        Spin4State ref_s4; if (e->s4) spin4_reset(&ref_s4, e->s4);
        reset_e85(e);
        uint64_t h = 0;
        for (int t = 0; t < VT; t++) {
            float z[256]; decode85(e, a[t], z); h = push8(h, a[t]);
            float *g = truth + t * 256;
            if (e->s4) spin4_step(e->s4, &ref_s4, a[t], g);
            if (e->c) readout(e->c, h, g, 0);
            for (int j = 0; j < 256; j++) { assert(isfinite(z[j])); max = fmax(max, fabs(z[j] - g[j])); }
            matches += (choose8(z) == choose8(g)); count++;
            double pr[256]; bits += distribution(z, a[t + 1], pr); ref += distribution(g, a[t + 1], pr);
        }
    }
    printf("verify %-20s N=%d ref=%.8f stream=%.8f max=%.6g top1=%d/%d state=%zuB ckpt=%zuB\n",
           v->name, count, ref / (count * M_LN2), bits / (count * M_LN2), max, matches, count,
           state_bytes(e), e->ckpt_bytes);
    assert(max < 0.001 && matches >= count - 2 && fabs(ref - bits) / (count * M_LN2) < 1e-5);
    free(ws); free(truth);
}

static double rollout85(Engine85 *e, const uint8_t *prefix, uint8_t *out, int N, int cat, uint64_t seed) {
    reset_e85(e);
    float z[256];
    for (int j = 0; j < VT - 1; j++) decode85(e, prefix[j], z);
    Rng rng = {seed}; uint8_t tok = prefix[VT - 1];
    double t0 = now_s();
    for (int t = 0; t < N; t++) {
        decode85(e, tok, z);
        if (!cat) tok = choose8(z);
        else {
            double pr[256]; distribution(z, 0, pr);
            double u = (rng_u64(&rng) >> 11) * 0x1p-53;
            int v = 0; for (; v < 255; v++) { u -= pr[v]; if (u < 0) break; } tok = v;
        }
        out[t] = tok;
    }
    return now_s() - t0;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc != 2 && argc != 4) return 1;
    int count = (int)(sizeof variants / sizeof *variants);
    int rows; uint8_t *x = spans("val", &rows);
    if (!strcmp(argv[1], "check")) {
        for (int k = 0; k < count; k++) {
            Engine85 e; if (!open_e85(&e, variants + k)) { printf("pending %s\n", variants[k].name); continue; }
            verify_e85(&e, variants + k, x, rows);
            close_e85(&e);
        }
    } else if (!strcmp(argv[1], "bench") && argc == 4) {
        int N = atoi(argv[2]), repeats = atoi(argv[3]);
        uint8_t *buf = malloc(N); assert(buf);
        puts("case,mode,round,bytes,seconds,bytes_per_sec,distinct,stream_state,checkpoint_bytes,memory_bytes");
        for (int r = 0; r < repeats; r++) for (int j = 0; j < count; j++) {
            int k = (j + 2 * r) % count;
            Engine85 e; if (!open_e85(&e, variants + k)) continue;
            for (int m = 0; m < 2; m++) {
                int cat = (m + r) % 2;
                const uint8_t *prefix = x + ((37 + 97 * r) % rows) * STRIDE;
                rollout85(&e, prefix, buf, 512, cat, 1337);
                double sec = rollout85(&e, prefix, buf, N, cat, 1337 + r);
                uint8_t seen[256] = {0}; int unique = 0;
                for (int t = 0; t < N; t++) { unique += !seen[buf[t]]; seen[buf[t]] = 1; }
                printf("%s,%s,%d,%d,%.8f,%.2f,%d,%zu,%zu,%zu\n",
                       variants[k].name, cat ? "categorical" : "greedy", r, N, sec, N / sec, unique,
                       state_bytes(&e), e.ckpt_bytes, e.c ? psize(e.c->buckets) : (size_t)0);
            }
            close_e85(&e);
        }
        free(buf);
    }
    free(x);
    return 0;
}
