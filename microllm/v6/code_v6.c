// Spec-to-code benchmark generator for Spinor V6 checkpoints.
// Matches the locked sampling protocol in evidence/written/code_benchmark_protocol.md:
// 18 tasks from prompts.bin, 8 draws/task (draw 0 greedy, draws 1..7 temp=0.40,
// top-p=0.90, 4-gram rep_pen=1.18 over 96 B window, stop at outer '}', max 180 B).
// Optional --z4-guard tests our analytically compiled Z4 Spinor Shift-Stack
// syntax closer mask as a separate arm (never mixed with raw parent or BPB).
#include "shared.h"
#include "../fast/v6_engine.h"

enum { MAX_OUT = 180, VOCAB_SZ = 256, Z4_DEPTH = 30 };

typedef struct { float r, i; } Z4C;
typedef struct { Z4C z[32]; } Z4Stack;

static inline Z4C z4_snap(Z4C z) {
    float n2 = z.r * z.r + z.i * z.i;
    if (n2 < 0.25f) return (Z4C){0.0f, 0.0f};
    if (fabsf(z.r) >= fabsf(z.i)) return (Z4C){z.r >= 0.0f ? 1.0f : -1.0f, 0.0f};
    return (Z4C){0.0f, z.i >= 0.0f ? 1.0f : -1.0f};
}
static inline float z4_relu(float x) { return x > 0.0f ? x : 0.0f; }
static inline float z4_hi(float x) { float u = 4.0f * (x - 0.375f); return z4_relu(u) - z4_relu(u - 1.0f); }

static void z4_init_fn(Z4Stack *s) {
    memset(s, 0, sizeof *s);
    s->z[1] = (Z4C){1.0f, 0.0f}; // Function prompt ends with open '{' -> depth 1
}
static void z4_step(Z4Stack *s, uint8_t b) {
    Z4C m = s->z[0], sub = s->z[31];
    float is_str = z4_hi(m.r), is_lcmt = z4_hi(m.i), is_bcmt = z4_hi(-m.r), is_chr = z4_hi(-m.i);
    float is_code = 1.0f - is_str - is_lcmt - is_bcmt - is_chr;
    float sub_esc = z4_hi(sub.r), sub_slash = z4_hi(sub.i), sub_star = z4_hi(-sub.r), sub_err = z4_hi(-sub.i);
    float b_ob = (b == '{'), b_cb = (b == '}'), b_op = (b == '('), b_cp = (b == ')');
    float b_ok = (b == '['), b_ck = (b == ']'), b_dq = (b == '"'), b_sq = (b == '\'');
    float b_bs = (b == '\\'), b_sl = (b == '/'), b_st = (b == '*'), b_nl = (b == '\n');
    Z4C m_next = {
        is_code * b_dq + is_str * (1.0f - (1.0f - sub_esc) * b_dq) - (is_code * sub_slash * b_st + is_bcmt * (1.0f - sub_star * b_sl)),
        is_code * sub_slash * b_sl + is_lcmt * (1.0f - b_nl) - (is_code * b_sq + is_chr * (1.0f - (1.0f - sub_esc) * b_sq))
    };
    Z4C sub_next = {
        (is_str + is_chr) * (1.0f - sub_esc) * b_bs - is_bcmt * b_st,
        is_code * (1.0f - sub_slash * (b_sl + b_st)) * b_sl
    };
    float active = is_code * (1.0f - sub_err);
    float do_push = active * (b_ob + b_op + b_ok);
    Z4C push_sym = {b_ob - b_ok, b_op};
    float is_close = active * (b_cb + b_cp + b_ck);
    Z4C exp_sym = {b_cb - b_ck, b_cp};
    float matched = z4_hi(exp_sym.r * s->z[1].r + exp_sym.i * s->z[1].i);
    float do_pop = is_close * matched;
    float mismatch = is_close * (1.0f - matched);
    float top_full = z4_hi(s->z[Z4_DEPTH].r * s->z[Z4_DEPTH].r + s->z[Z4_DEPTH].i * s->z[Z4_DEPTH].i);
    float next_err = z4_hi(sub_err + mismatch + do_push * top_full);
    float eff_push = do_push * (1.0f - top_full);
    float do_hold = 1.0f - eff_push - do_pop;
    Z4C nz[32];
    nz[0] = m_next;
    nz[31] = (Z4C){sub_next.r * (1.0f - next_err), next_err > 0.5f ? -1.0f : sub_next.i};
    for (int k = 1; k <= Z4_DEPTH; k++) {
        Z4C prev = (k > 1) ? s->z[k - 1] : push_sym;
        Z4C next = (k < Z4_DEPTH) ? s->z[k + 1] : (Z4C){0.0f, 0.0f};
        nz[k] = (Z4C){do_hold * s->z[k].r + eff_push * prev.r + do_pop * next.r,
                      do_hold * s->z[k].i + eff_push * prev.i + do_pop * next.i};
    }
    for (int k = 0; k < 32; k++) s->z[k] = z4_snap(nz[k]);
}
static int z4_in_code(const Z4Stack *s) {
    return s->z[0].r == 0.0f && s->z[0].i == 0.0f && s->z[31].i >= -0.5f;
}
static uint8_t z4_expected_closer(const Z4Stack *s) {
    if (s->z[1].r >  0.5f) return '}';
    if (s->z[1].i >  0.5f) return ')';
    if (s->z[1].r < -0.5f) return ']';
    return 0;
}

static int choose_byte(float z[256], const uint8_t *out, int pos, float temp, float penalty, Rng *r,
                       const Z4Stack *z4) {
    // Mask NUL always; optionally mask illegal closers in CODE mode via exact Z4 stack
    z[0] = -1e30f;
    if (z4 && z4_in_code(z4)) {
        uint8_t want = z4_expected_closer(z4);
        if (want != '}') z['}'] = -1e30f;
        if (want != ')') z[')'] = -1e30f;
        if (want != ']') z[']'] = -1e30f;
    }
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

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: code_v6 CKPT PROMPTS.bin OUT.responses.bin [--policy 0|1] [--draws 8] [--seed 42] [--z4-guard]\n");
        return 1;
    }
    const char *ckpt = argv[1], *prompts_path = argv[2], *out_path = argv[3];
    int policy = 1, draws = 8, seed_base = 42, z4_guard = 0;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--policy") && i + 1 < argc) policy = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--draws") && i + 1 < argc) draws = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed_base = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--z4-guard")) z4_guard = 1;
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }
    ByteData pf = data_open(prompts_path);
    int cap = 64, ntasks = 0;
    const uint8_t **ptrs = malloc((size_t)cap * sizeof *ptrs);
    size_t *lens = malloc((size_t)cap * sizeof *lens);
    assert(ptrs && lens);
    for (size_t off = 0; off < pf.len; ) {
        size_t end = off;
        while (end < pf.len && pf.data[end] != 0) end++;
        if (end > off) {
            if (ntasks == cap) {
                cap *= 2;
                ptrs = realloc(ptrs, (size_t)cap * sizeof *ptrs);
                lens = realloc(lens, (size_t)cap * sizeof *lens);
                assert(ptrs && lens);
            }
            ptrs[ntasks] = pf.data + off;
            lens[ntasks] = end - off;
            ntasks++;
        }
        off = end + 1;
    }
    init_driver();
    Model m; from_ckpt(&m, ckpt);
    VEngine e; vinit(&e, &m);
    if (!e.live) policy = 0;
    VState *saved = malloc(sizeof *saved); assert(saved);
    FILE *out = fopen(out_path, "wb"); if (!out) { perror(out_path); return 2; }

    double t0 = now_sec();
    size_t total_bytes = 0;
    for (int t = 0; t < ntasks; t++) {
        vreset(&e, policy);
        assert(lens[t] >= 2);
        vprefill(&e, ptrs[t], (int)lens[t] - 1, VT);
        int last_tok = ptrs[t][lens[t] - 1];
        float last_logits[256];
        vrun(&e, &last_tok, 1, last_logits, NULL);
        vout(&e, saved, e.s, sizeof *saved);

        for (int d = 0; d < draws; d++) {
            CU_CHK(FC.cuMemcpyHtoDAsync(e.s, saved, sizeof *saved, e.stream));
            CU_CHK(FC.cuStreamSynchronize(e.stream));
            float z[256];
            memcpy(z, last_logits, sizeof z);
            // Match live_written.c seed formula: seed = task*100 + draw + seed_base
            Rng rng = {(uint64_t)(seed_base * 1000 + t * 100 + d) * 997ULL + 7ULL};
            float temp = (d == 0) ? 0.0f : 0.40f;
            uint8_t buf[MAX_OUT];
            int depth = 1, in_str = 0, esc = 0, len = 0;
            Z4Stack z4; z4_init_fn(&z4);
            for (int i = 0; i < MAX_OUT; i++) {
                float cur[256]; memcpy(cur, z, sizeof cur);
                int pick = choose_byte(cur, buf, i, temp, 1.18f, &rng, z4_guard ? &z4 : NULL);
                if (!pick) break;
                buf[len++] = (uint8_t)pick;
                if (z4_guard) z4_step(&z4, (uint8_t)pick);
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
                if (i + 1 < MAX_OUT) vrun(&e, &pick, 1, z, NULL);
            }
            fwrite(buf, 1, (size_t)len, out);
            fputc(0, out);
            total_bytes += (size_t)len;
        }
    }
    fclose(out);
    fprintf(stderr, "code_v6: tasks=%d draws=%d policy=%d z4_guard=%d seed=%d total_bytes=%zu elapsed=%.3fs (%.1f B/s)\n",
            ntasks, draws, policy, z4_guard, seed_base, total_bytes, now_sec() - t0, total_bytes / (now_sec() - t0));
    free(saved); model_free(&m); data_close(&pf);
    return 0;
}
