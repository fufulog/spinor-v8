// Live KV-Closure Blood Compiler Thinking Loop (`kv_blood_loop.c`).
// Keeps CState (Spinor Ortho, EMA, Complex Ridge, KV ring) continuously hot across turns.
// Decodes byte-by-byte tracking Blood lexer brace/string/comment depth; the exact byte
// `}` closes depth 1 -> 0, runs `blood check` (and optional `blood test --engine vm`) on
// the live KV buffer. On error, injects ONLY the concise `// [blood ...] <diag>\n<sig>`
// bytes straight into the existing live CState (zero prompt/draft re-prefill) and resumes.
#define _POSIX_C_SOURCE 200809L
#include "../v7/spinor_cpu.h"
#include <errno.h>
#include <stddef.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum {
    KV_MAX = 2048,
    MAX_PROMPT = 4096,
    MAX_TESTS = 8192,
    MAX_DRAFT = 1024,
    MAX_DIAG = 240,
    MAX_ROUNDS = 8,
    MAX_BRANCHES = 16
};

typedef struct {
    CState s;
    float z[CVOC];
} LiveFrame;

typedef struct {
    int depth;
    int in_str;
    int in_chr;
    int esc;
    int in_cmt;
    int prev_slash;
} BloodLex;

static void lex_reset(BloodLex *lx) {
    memset(lx, 0, sizeof *lx);
    lx->depth = 1;
}

// Feed one decoded byte into Blood lexer closure tracker; returns 1 iff `}` closed depth 1 -> 0.
static int lex_feed(BloodLex *lx, int b) {
    if (lx->in_cmt) {
        if (b == '\n') lx->in_cmt = 0;
        lx->prev_slash = 0;
        return 0;
    }
    if (lx->in_str) {
        if (lx->esc) lx->esc = 0;
        else if (b == '\\') lx->esc = 1;
        else if (b == '"') lx->in_str = 0;
        lx->prev_slash = 0;
        return 0;
    }
    if (lx->in_chr) {
        if (lx->esc) lx->esc = 0;
        else if (b == '\\') lx->esc = 1;
        else if (b == '\'') lx->in_chr = 0;
        lx->prev_slash = 0;
        return 0;
    }
    if (lx->prev_slash && b == '/') {
        lx->in_cmt = 1;
        lx->prev_slash = 0;
        return 0;
    }
    lx->prev_slash = (b == '/');
    if (b == '"') { lx->in_str = 1; return 0; }
    if (b == '\'') { lx->in_chr = 1; return 0; }
    if (b == '{') { lx->depth++; return 0; }
    if (b == '}') {
        lx->depth--;
        if (lx->depth == 0) return 1;
    }
    return 0;
}

static void frame_init(LiveFrame *f, int kv_cap) {
    memset(f, 0, sizeof *f);
    cstate_init(&f->s, kv_cap);
}

static void frame_free(LiveFrame *f) {
    cstate_free(&f->s);
}

static void frame_copy(LiveFrame *dst, const LiveFrame *src) {
    memcpy(&dst->s, &src->s, offsetof(CState, kr));
    memcpy(dst->z, src->z, sizeof dst->z);
    int n = src->s.pos < src->s.kv_cap ? src->s.pos : src->s.kv_cap;
    size_t nu = (size_t)n;
    for (size_t h = 0; h < CNL * CH; h++) {
        size_t base = h * (size_t)src->s.kv_cap;
        memcpy(dst->s.G + base, src->s.G + base, nu * sizeof(float));
        base *= CDH;
        size_t sz = nu * CDH * sizeof(float);
        memcpy(dst->s.kr + base, src->s.kr + base, sz);
        memcpy(dst->s.ki + base, src->s.ki + base, sz);
        memcpy(dst->s.vr + base, src->s.vr + base, sz);
        memcpy(dst->s.vi + base, src->s.vi + base, sz);
    }
}

static double wall_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

static int sample_token(const float z[CVOC], float temp, float top_p, uint64_t *rng) {
    if (temp <= 1e-6f) {
        int best = 1;
        for (int i = 2; i < CVOC; i++)
            if (z[i] > z[best]) best = i;
        return best;
    }
    float scaled[CVOC];
    float mx = -1e30f;
    for (int i = 1; i < CVOC; i++) {
        float v = z[i] / temp;
        scaled[i] = v;
        if (v > mx) mx = v;
    }
    double probs[CVOC];
    double sum = 0.0;
    for (int i = 1; i < CVOC; i++) {
        double p = exp((double)(scaled[i] - mx));
        probs[i] = p;
        sum += p;
    }
    for (int i = 1; i < CVOC; i++) probs[i] /= sum;

    int idx[CVOC];
    int n = 0;
    for (int i = 1; i < CVOC; i++) idx[n++] = i;
    // Partial selection / insertion sort of top probabilities (CVOC=256 is tiny)
    for (int i = 1; i < n; i++) {
        int key = idx[i];
        double kp = probs[key];
        int j = i - 1;
        while (j >= 0 && probs[idx[j]] < kp) {
            idx[j + 1] = idx[j];
            j--;
        }
        idx[j + 1] = key;
    }
    double cum = 0.0;
    int keep = 0;
    for (int i = 0; i < n; i++) {
        cum += probs[idx[i]];
        keep = i + 1;
        if (cum >= (double)top_p) break;
    }
    double u = ((double)(xorshift64(rng) >> 11) * (1.0 / 9007199254740992.0)) * cum;
    double acc = 0.0;
    for (int i = 0; i < keep; i++) {
        acc += probs[idx[i]];
        if (acc >= u) return idx[i];
    }
    return idx[0];
}

static size_t read_entire_file(const char *path, char *buf, size_t cap) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
        exit(2);
    }
    size_t n = fread(buf, 1, cap - 1, f);
    int ferr = ferror(f);
    if (fclose(f) != 0 || ferr) {
        fprintf(stderr, "read error on %s\n", path);
        exit(2);
    }
    buf[n] = '\0';
    return n;
}

static void write_file_checked(const char *path, const char *a, size_t na,
                               const char *b, size_t nb, const char *c, size_t nc) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s: %s\n", path, strerror(errno));
        exit(2);
    }
    int ok = 1;
    if (na > 0 && fwrite(a, 1, na, f) != na) ok = 0;
    if (ok && nb > 0 && fwrite(b, 1, nb, f) != nb) ok = 0;
    if (ok && nc > 0 && fwrite(c, 1, nc, f) != nc) ok = 0;
    if (fclose(f) != 0 || !ok) {
        fprintf(stderr, "write error on %s\n", path);
        exit(2);
    }
}

static void sanitize_diag_line(const char *src, char *dst, size_t cap) {
    size_t j = 0;
    for (size_t i = 0; src[i] && j + 1 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '\n' || c == '\r') break;
        if (c >= 32 && c < 127) dst[j++] = (char)c;
    }
    while (j > 0 && dst[j - 1] == ' ') j--;
    dst[j] = '\0';
}

// Run a shell command capturing stdout+stderr; returns exit code (0 = ok) and extracts concise diagnostic.
static int run_blood_cmd(const char *cmd, char *diag, size_t diag_cap) {
    diag[0] = '\0';
    FILE *fp = popen(cmd, "r");
    if (!fp) {
        snprintf(diag, diag_cap, "popen_failed");
        return 1;
    }
    char line[512];
    char first_line[512] = "";
    char best_line[512] = "";
    while (fgets(line, sizeof line, fp) != NULL) {
        // Strip leading spaces
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0' || *p == '\n') continue;
        if (first_line[0] == '\0') snprintf(first_line, sizeof first_line, "%s", p);
        if (best_line[0] == '\0' &&
            (strstr(p, "rejected ") || strstr(p, "assertion_failed") ||
             strstr(p, "assert failed") || strstr(p, "fail cases=") ||
             strstr(p, "trap") || strstr(p, "error"))) {
            const char *sub = strstr(p, "rejected ");
            if (sub) sub += 9;
            else if ((sub = strstr(p, "assertion_failed")) != NULL) { /* keep */ }
            else if ((sub = strstr(p, "assert failed")) != NULL) { /* keep */ }
            else sub = p;
            snprintf(best_line, sizeof best_line, "%s", sub);
        }
    }
    int status = pclose(fp);
    if (best_line[0] != '\0') sanitize_diag_line(best_line, diag, diag_cap);
    else if (first_line[0] != '\0') sanitize_diag_line(first_line, diag, diag_cap);
    else snprintf(diag, diag_cap, "unknown_error");
    return (status == 0) ? 0 : 1;
}

// Extract the final `pub fn ... {\n` (plus optional `@overflow(wrap)\n` immediately above) from prompt.
static void extract_target_sig(const char *prompt, size_t plen, char *sig_out, size_t cap) {
    const char *last = NULL;
    const char *p = prompt;
    while ((p = strstr(p, "\npub fn ")) != NULL) {
        last = p + 1;
        p += 8;
    }
    if (!last && plen >= 7 && memcmp(prompt, "pub fn ", 7) == 0) last = prompt;
    if (!last) {
        sig_out[0] = '\0';
        return;
    }
    // Check if preceded by `@overflow(...)` line
    if (last > prompt + 1) {
        const char *q = last - 2;
        while (q > prompt && *q != '\n') q--;
        const char *line_start = (*q == '\n') ? (q + 1) : q;
        if (strncmp(line_start, "@overflow(", 10) == 0) last = line_start;
    }
    size_t slen = (size_t)((prompt + plen) - last);
    if (slen >= cap) slen = cap - 1;
    memcpy(sig_out, last, slen);
    sig_out[slen] = '\0';
}

static void json_escape_print(FILE *out, const char *s) {
    fputc('"', out);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"') fputs("\\\"", out);
        else if (*p == '\\') fputs("\\\\", out);
        else if (*p == '\n') fputs("\\n", out);
        else if (*p == '\r') fputs("\\r", out);
        else if (*p == '\t') fputs("\\t", out);
        else if (*p < 32 || *p >= 127) fprintf(out, "\\u%04x", (unsigned)*p);
        else fputc((int)*p, out);
    }
    fputc('"', out);
}

int main(int argc, char **argv) {
    const char *ckpt_path = NULL;
    const char *prompt_path = NULL;
    const char *tests_path = NULL;
    const char *json_path = NULL;
    const char *engine_mode = "vm";
    int max_rounds = 3;
    int n_branches = 1;
    int max_tokens = 240;
    float base_temp = 0.0f;
    float top_p = 0.92f;
    uint64_t seed = 42;
    int verbose = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--load") == 0 && i + 1 < argc) ckpt_path = argv[++i];
        else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) prompt_path = argv[++i];
        else if (strcmp(argv[i], "--tests-file") == 0 && i + 1 < argc) tests_path = argv[++i];
        else if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) json_path = argv[++i];
        else if (strcmp(argv[i], "--engine") == 0 && i + 1 < argc) engine_mode = argv[++i];
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) max_rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--branches") == 0 && i + 1 < argc) n_branches = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) base_temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "-v") == 0) verbose = 1;
        else {
            fprintf(stderr, "Usage: kv_blood_loop --load CKPT --prompt-file P [--tests-file T] "
                            "[--rounds 3] [--branches 1] [--temp 0] [--seed 42] [--max-tokens 240] "
                            "[--engine vm|native] [--json-out J] [-v]\n");
            return 2;
        }
    }
    if (!ckpt_path || !prompt_path) {
        fprintf(stderr, "missing --load or --prompt-file\n");
        return 2;
    }
    if (max_rounds < 1) max_rounds = 1;
    if (max_rounds > MAX_ROUNDS) max_rounds = MAX_ROUNDS;
    if (n_branches < 1) n_branches = 1;
    if (n_branches > MAX_BRANCHES) n_branches = MAX_BRANCHES;
    if (max_tokens < 16) max_tokens = 16;
    if (max_tokens > MAX_DRAFT - 4) max_tokens = MAX_DRAFT - 4;

    char *prompt_buf = calloc(1, MAX_PROMPT);
    char *tests_buf = calloc(1, MAX_TESTS);
    if (!prompt_buf || !tests_buf) { fprintf(stderr, "oom\n"); return 2; }
    size_t plen = read_entire_file(prompt_path, prompt_buf, MAX_PROMPT);
    size_t tlen = 0;
    if (tests_path) tlen = read_entire_file(tests_path, tests_buf, MAX_TESTS);

    char target_sig[512];
    extract_target_sig(prompt_buf, plen, target_sig, sizeof target_sig);

    // Prepare persistent Blood sandbox directory (one directory reused across all turns for ~15ms warm checks!)
    char sb_dir[128] = "/tmp/kvloop_XXXXXX";
    if (!mkdtemp(sb_dir)) {
        fprintf(stderr, "mkdtemp failed: %s\n", strerror(errno));
        return 2;
    }
    char pkg_path[256], lib_path[256];
    snprintf(pkg_path, sizeof pkg_path, "%s/package.blood", sb_dir);
    snprintf(lib_path, sizeof lib_path, "%s/lib.blood", sb_dir);
    const char *pkg_txt = "Package {\n    name: \"sandbox\"\n    version: \"0.1.0\"\n}\n";
    write_file_checked(pkg_path, pkg_txt, strlen(pkg_txt), "", 0, "", 0);

    char cmd_check[512], cmd_test[512];
    snprintf(cmd_check, sizeof cmd_check, "cd '%s' && blood check --format=compact 2>&1", sb_dir);
    snprintf(cmd_test, sizeof cmd_test,
             "cd '%s' && blood test --engine %s --timeout 3 --format=compact 2>&1",
             sb_dir, engine_mode);

    double t_start = wall_ms();
    CModel *m = calloc(1, sizeof *m);
    LiveFrame *snap = calloc(1, sizeof *snap);
    LiveFrame *cur = calloc(1, sizeof *cur);
    if (!m || !snap || !cur) { fprintf(stderr, "oom\n"); return 2; }

    cmodel_load(m, ckpt_path);
    frame_init(snap, KV_MAX);
    frame_init(cur, KV_MAX);
    cstate_reset(&snap->s, m, 1);

    // Prefill prompt ONCE into snap!
    double t_pf0 = wall_ms();
    for (size_t i = 0; i < plen; i++) {
        c_step(m, &snap->s, (unsigned char)prompt_buf[i], snap->z);
    }
    double prefill_ms = wall_ms() - t_pf0;

    uint64_t kv_prefill_bytes = plen;
    uint64_t kv_decode_bytes = 0;
    uint64_t kv_injected_bytes = 0;
    uint64_t naive_reprefill_bytes = plen;
    double blood_ms_total = 0.0;

    int solved = 0;
    int final_check_ok = 0;
    int solved_branch = -1;
    int solved_round = -1;
    char best_draft[MAX_DRAFT] = "";
    char last_diag[MAX_DIAG] = "";

    // Record per-turn log for JSON trace
    typedef struct {
        int branch, round, closed, check_ok, test_ok, n_bytes;
        double dec_ms, bld_ms;
        char diag[MAX_DIAG];
        char draft[MAX_DRAFT];
    } TurnLog;
    TurnLog *logs = calloc((size_t)(n_branches * max_rounds), sizeof *logs);
    int n_logs = 0;
    if (!logs) { fprintf(stderr, "oom\n"); return 2; }

    const float branch_temps[4] = {0.0f, 0.35f, 0.50f, 0.65f};

    for (int br = 0; br < n_branches && !solved; br++) {
        frame_copy(cur, snap);
        float btemp = (br == 0) ? base_temp : branch_temps[1 + ((br - 1) % 3)];
        uint64_t rng = seed + (uint64_t)br * 1000003ULL;
        size_t running_ctx_len = plen;

        for (int rd = 0; rd < max_rounds && !solved; rd++) {
            if (cur->s.pos + max_tokens + 256 >= KV_MAX) {
                if (verbose) fprintf(stderr, "[kv_loop] br=%d rd=%d kv_cap reached (%d)\n", br, rd, cur->s.pos);
                break;
            }
            if (br > 0 || rd > 0) naive_reprefill_bytes += running_ctx_len;

            BloodLex lx;
            lex_reset(&lx);
            char draft[MAX_DRAFT];
            int dlen = 0;
            int closed = 0;
            double td0 = wall_ms();
            // After first failed turn, add mild exploration if greedy got stuck
            float cur_temp = (rd == 0) ? btemp : (btemp > 0.0f ? btemp : 0.0f);

            while (dlen < max_tokens) {
                int tok = sample_token(cur->z, cur_temp, top_p, &rng);
                draft[dlen++] = (char)tok;
                c_step(m, &cur->s, tok, cur->z);
                kv_decode_bytes++;
                if (lex_feed(&lx, tok)) {
                    closed = 1;
                    break;
                }
            }
            draft[dlen] = '\0';
            double dec_ms = wall_ms() - td0;
            running_ctx_len += (size_t)dlen;

            // Live compiler interrupt at closure `}`!
            double tb0 = wall_ms();
            int check_ok = 0;
            int test_ok = 0;
            char diag[MAX_DIAG] = "";
            const char *phase = "check";

            if (!closed) {
                snprintf(diag, sizeof diag, "unclosed_block: function body exceeded %d bytes without closing '}'", max_tokens);
            } else {
                write_file_checked(lib_path, prompt_buf, plen, draft, (size_t)dlen,
                                   tlen > 0 ? "\n\n" : "\n", tlen > 0 ? 2 : 1);
                if (tlen > 0) {
                    // Append tests cleanly
                    FILE *fa = fopen(lib_path, "ab");
                    if (fa) {
                        if (fwrite(tests_buf, 1, tlen, fa) != tlen) {
                            fprintf(stderr, "append tests failed\n");
                        }
                        if (fclose(fa) != 0) fprintf(stderr, "close failed\n");
                    }
                }
                if (run_blood_cmd(cmd_check, diag, sizeof diag) == 0) {
                    check_ok = 1;
                    if (tlen > 0) {
                        phase = "test";
                        if (run_blood_cmd(cmd_test, diag, sizeof diag) == 0) {
                            test_ok = 1;
                            diag[0] = '\0';
                        }
                    } else {
                        test_ok = 1;
                        diag[0] = '\0';
                    }
                }
            }
            double bld_ms = wall_ms() - tb0;
            blood_ms_total += bld_ms;

            TurnLog *tl = &logs[n_logs++];
            tl->branch = br; tl->round = rd; tl->closed = closed;
            tl->check_ok = check_ok; tl->test_ok = test_ok; tl->n_bytes = dlen;
            tl->dec_ms = dec_ms; tl->bld_ms = bld_ms;
            snprintf(tl->diag, sizeof tl->diag, "%s", diag);
            snprintf(tl->draft, sizeof tl->draft, "%s", draft);

            if (verbose) {
                fprintf(stderr, "[kv_loop] br=%d rd=%d bytes=%d closed=%d check=%d test=%d "
                                "dec=%.1fms bld=%.1fms pos=%d diag=%s\n",
                        br, rd, dlen, closed, check_ok, test_ok, dec_ms, bld_ms, cur->s.pos,
                        diag[0] ? diag : "OK");
            }

            if (check_ok && !final_check_ok) {
                final_check_ok = 1;
                snprintf(best_draft, sizeof best_draft, "%s", draft);
            } else if (best_draft[0] == '\0') {
                snprintf(best_draft, sizeof best_draft, "%s", draft);
            }
            snprintf(last_diag, sizeof last_diag, "%s", diag);

            if (check_ok && test_ok) {
                solved = 1;
                solved_branch = br;
                solved_round = rd;
                snprintf(best_draft, sizeof best_draft, "%s", draft);
                break;
            }

            // Stream ONLY the Blood compiler feedback + signature directly into LIVE CState (zero re-prefill!)
            if (rd + 1 < max_rounds) {
                char inject[1024];
                int n_inj;
                if (!closed) {
                    n_inj = snprintf(inject, sizeof inject,
                                     "\n}\n// [blood %s] %s\n%s", phase, diag, target_sig);
                } else {
                    n_inj = snprintf(inject, sizeof inject,
                                     "\n// [blood %s] %s\n%s", phase, diag, target_sig);
                }
                if (n_inj > 0 && cur->s.pos + n_inj + 32 < KV_MAX) {
                    for (int k = 0; k < n_inj; k++) {
                        c_step(m, &cur->s, (unsigned char)inject[k], cur->z);
                    }
                    kv_injected_bytes += (uint64_t)n_inj;
                    running_ctx_len += (size_t)n_inj;
                }
            }
        }
    }

    double total_ms = wall_ms() - t_start;
    uint64_t saved_bytes = (naive_reprefill_bytes > kv_prefill_bytes)
                               ? (naive_reprefill_bytes - kv_prefill_bytes)
                               : 0;

    // Emit final chosen Blood body to stdout
    fputs(best_draft, stdout);
    if (best_draft[0] == '\0' || best_draft[strlen(best_draft) - 1] != '\n') fputc('\n', stdout);

    if (json_path) {
        FILE *jf = fopen(json_path, "wb");
        if (jf) {
            fprintf(jf, "{\n  \"status\": \"%s\",\n",
                    solved ? (tlen > 0 ? "PASS" : "CHECK_OK") : (final_check_ok ? "CHECK_ONLY" : "FAIL"));
            fprintf(jf, "  \"solved_branch\": %d,\n  \"solved_round\": %d,\n", solved_branch, solved_round);
            fprintf(jf, "  \"prefill_ms\": %.2f,\n  \"blood_ms\": %.2f,\n  \"total_ms\": %.2f,\n",
                    prefill_ms, blood_ms_total, total_ms);
            fprintf(jf, "  \"kv_prefill_bytes\": %llu,\n  \"kv_injected_bytes\": %llu,\n  \"kv_decode_bytes\": %llu,\n",
                    (unsigned long long)kv_prefill_bytes, (unsigned long long)kv_injected_bytes,
                    (unsigned long long)kv_decode_bytes);
            fprintf(jf, "  \"naive_reprefill_bytes_saved\": %llu,\n", (unsigned long long)saved_bytes);
            fputs("  \"best_draft\": ", jf); json_escape_print(jf, best_draft); fputs(",\n", jf);
            fputs("  \"last_diag\": ", jf); json_escape_print(jf, last_diag); fputs(",\n", jf);
            fputs("  \"turns\": [\n", jf);
            for (int i = 0; i < n_logs; i++) {
                TurnLog *tl = &logs[i];
                fprintf(jf, "    {\"branch\":%d,\"round\":%d,\"closed\":%d,\"check_ok\":%d,\"test_ok\":%d,"
                            "\"bytes\":%d,\"dec_ms\":%.1f,\"bld_ms\":%.1f,\"diag\":",
                        tl->branch, tl->round, tl->closed, tl->check_ok, tl->test_ok,
                        tl->n_bytes, tl->dec_ms, tl->bld_ms);
                json_escape_print(jf, tl->diag);
                fputs(",\"draft\":", jf);
                json_escape_print(jf, tl->draft);
                fprintf(jf, "}%s\n", (i + 1 < n_logs) ? "," : "");
            }
            fputs("  ]\n}\n", jf);
            if (fclose(jf) != 0) fprintf(stderr, "json close error\n");
        }
    }

    // Cleanup temp sandbox
    unlink(lib_path);
    unlink(pkg_path);
    rmdir(sb_dir);

    free(logs);
    frame_free(snap);
    frame_free(cur);
    cmodel_free(m);
    free(m);
    free(snap);
    free(cur);
    free(prompt_buf);
    free(tests_buf);
    return 0;
}
