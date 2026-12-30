// Shared Blood 0.0.26 lexer, rich compiler/VM diagnostic extractor,
// failed-draft anti-repeat guard, and JSON helpers for KV-closure engines (GPU + CPU).
#pragma once
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum {
    KV_MAX_PROMPT   = 16384,
    KV_MAX_TESTS    = 32768,
    KV_MAX_DRAFT    = 1024,
    KV_MAX_DIAG     = 384,
    KV_MAX_ROUNDS   = 8,
    KV_MAX_BRANCHES = 32,
    KV_MAX_PREV     = 48
};

static double kv_wall_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t kv_rng_next(uint64_t *st) {
    uint64_t x = *st + 0x9e3779b97f4a7c15ULL;
    *st = x;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static float kv_rng_u01(uint64_t *st) {
    return (float)((kv_rng_next(st) >> 40) * (1.0 / 16777216.0));
}

// Blood lexical brace tracker starting immediately after opening `pub fn ... {\n` (depth = 1).
typedef struct {
    int depth;
    int in_str;
    int in_chr;
    int in_lcmt;
    int in_bcmt;
    int esc;
    int prev;
} BloodLex;

static void kv_lex_reset(BloodLex *lx) {
    memset(lx, 0, sizeof *lx);
    lx->depth = 1;
}

// Feed one decoded byte; returns 1 the exact byte `}` closes depth 1 -> 0.
static int kv_lex_feed(BloodLex *lx, int c) {
    if (lx->in_lcmt) {
        if (c == '\n') lx->in_lcmt = 0;
        lx->prev = c;
        return 0;
    }
    if (lx->in_bcmt) {
        if (lx->prev == '*' && c == '/') { lx->in_bcmt = 0; lx->prev = 0; return 0; }
        lx->prev = c;
        return 0;
    }
    if (lx->in_str) {
        if (lx->esc) lx->esc = 0;
        else if (c == '\\') lx->esc = 1;
        else if (c == '"') lx->in_str = 0;
        lx->prev = c;
        return 0;
    }
    if (lx->in_chr) {
        if (lx->esc) lx->esc = 0;
        else if (c == '\\') lx->esc = 1;
        else if (c == '\'') lx->in_chr = 0;
        lx->prev = c;
        return 0;
    }
    if (lx->prev == '/' && c == '/') { lx->in_lcmt = 1; lx->prev = 0; return 0; }
    if (lx->prev == '/' && c == '*') { lx->in_bcmt = 1; lx->prev = 0; return 0; }
    if (c == '"') { lx->in_str = 1; lx->prev = c; return 0; }
    if (c == '\'') { lx->in_chr = 1; lx->prev = c; return 0; }
    if (c == '{') { lx->depth++; lx->prev = c; return 0; }
    if (c == '}') {
        lx->depth--;
        lx->prev = c;
        return (lx->depth <= 0) ? 1 : 0;
    }
    lx->prev = c;
    return 0;
}

// Exact-prefix anti-repeat mask against prior failed drafts on the same branch.
// Never suppresses all printable tokens; forces divergence before repeating a failed draft.
static void kv_apply_antirepeat(float z[256], const char *draft, int dlen,
                                const char prev_drafts[][KV_MAX_DRAFT],
                                const int *prev_lens, int n_prev, int enabled) {
    if (!enabled || n_prev <= 0 || dlen < 6) return;
    for (int k = 0; k < n_prev; k++) {
        if (prev_lens[k] > dlen && memcmp(prev_drafts[k], draft, (size_t)dlen) == 0) {
            unsigned char bad = (unsigned char)prev_drafts[k][dlen];
            if (dlen >= 20) z[bad] = -1e20f;
            else z[bad] -= 6.0f;
        }
    }
}

static int kv_sample_token(const float logits[256], float temp, float top_p, float rep_pen, uint64_t *rng,
                           const char *draft, int dlen,
                           const char prev_drafts[][KV_MAX_DRAFT],
                           const int *prev_lens, int n_prev, int antirepeat) {
    float z[256];
    memcpy(z, logits, sizeof z);
    z[0] = -1e30f; // forbid NUL
    // Mild 4-byte n-gram repetition penalty over 96-byte trailing window (kills greedy line loops)
    if (rep_pen > 1.001f && dlen >= 8) {
        int win = dlen < 96 ? dlen : 96;
        for (int k = 1; k <= win - 4; k++) {
            int j = dlen - k;
            if (j >= 4 && memcmp(draft + j - 4, draft + dlen - 4, 4) == 0) {
                unsigned char rep = (unsigned char)draft[j];
                z[rep] = (z[rep] > 0.0f) ? (z[rep] / rep_pen) : (z[rep] * rep_pen);
            }
        }
    }
    kv_apply_antirepeat(z, draft, dlen, prev_drafts, prev_lens, n_prev, antirepeat);

    int best = 1;
    for (int i = 2; i < 256; i++) {
        if (z[i] > z[best]) best = i;
    }
    if (temp <= 1e-5f) return best;

    float mx = z[best];
    float probs[256];
    int idx[256];
    float sum = 0.0f;
    for (int i = 0; i < 256; i++) {
        float p = (i == 0 || z[i] < -1e15f) ? 0.0f : expf((z[i] - mx) / temp);
        probs[i] = p;
        idx[i] = i;
        sum += p;
    }
    if (!(sum > 0.0f)) return best;
    for (int i = 0; i < 256; i++) probs[i] /= sum;

    float cum = 0.0f;
    int cut = 0;
    while (cut < 256 && cum < top_p) {
        int b = cut;
        for (int j = cut + 1; j < 256; j++) {
            if (probs[idx[j]] > probs[idx[b]]) b = j;
        }
        int tmp = idx[cut]; idx[cut] = idx[b]; idx[b] = tmp;
        cum += probs[idx[cut]];
        cut++;
        if (cut >= 64) break;
    }
    float u = kv_rng_u01(rng) * cum;
    float acc = 0.0f;
    for (int i = 0; i < cut; i++) {
        acc += probs[idx[i]];
        if (acc >= u) return idx[i];
    }
    return idx[0];
}

static size_t kv_read_file(const char *path, char *buf, size_t cap) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
        exit(2);
    }
    size_t n = fread(buf, 1, cap - 1, f);
    if (fclose(f) != 0) {
        fprintf(stderr, "fclose failed on %s\n", path);
        exit(2);
    }
    buf[n] = '\0';
    return n;
}

static int kv_write_file3(const char *path, const char *a, size_t alen,
                          const char *b, size_t blen, const char *c, size_t clen) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int ok = 1;
    if (alen > 0 && fwrite(a, 1, alen, f) != alen) ok = 0;
    if (blen > 0 && fwrite(b, 1, blen, f) != blen) ok = 0;
    if (clen > 0 && fwrite(c, 1, clen, f) != clen) ok = 0;
    if (fclose(f) != 0) ok = 0;
    return ok ? 0 : -1;
}

static void kv_sanitize_line(const char *src, char *dst, size_t cap) {
    size_t j = 0;
    int prev_sp = 0;
    for (size_t i = 0; src[i] && j + 1 < cap; i++) {
        unsigned char ch = (unsigned char)src[i];
        if (ch == '\r' || ch == '\n' || ch == '\t') ch = ' ';
        if (ch < 32 || ch >= 127) continue;
        if (ch == ' ') {
            if (prev_sp || j == 0) continue;
            prev_sp = 1;
        } else {
            prev_sp = 0;
        }
        dst[j++] = (char)ch;
    }
    while (j > 0 && dst[j - 1] == ' ') j--;
    dst[j] = '\0';
}

// Find a matching `assert(...)` line inside `tests_buf` for the failing test name + optional expected value.
static void kv_find_assert_hint(const char *tests_buf, size_t tlen,
                                const char *test_name, const char *expected_rhs,
                                char *out, size_t out_cap) {
    out[0] = '\0';
    if (!tests_buf || tlen == 0) return;

    const char *start = tests_buf;
    const char *end = tests_buf + tlen;
    if (test_name && test_name[0]) {
        char needle[128];
        snprintf(needle, sizeof needle, "test \"%s\"", test_name);
        const char *hit = strstr(tests_buf, needle);
        if (hit) {
            start = hit;
            const char *nxt = strstr(hit + strlen(needle), "\ntest \"");
            if (nxt) end = nxt;
        }
    }

    char first_assert[160] = "";
    char rhs_assert[160] = "";
    const char *p = start;
    while (p < end) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t llen = nl ? (size_t)(nl - p) : (size_t)(end - p);
        char line[256];
        size_t cp = llen < sizeof(line) - 1 ? llen : sizeof(line) - 1;
        memcpy(line, p, cp);
        line[cp] = '\0';
        char clean[160];
        kv_sanitize_line(line, clean, sizeof clean);
        if (strstr(clean, "assert(") || strstr(clean, "assert_eq(") || strstr(clean, "assert ")) {
            if (first_assert[0] == '\0') snprintf(first_assert, sizeof first_assert, "%s", clean);
            if (expected_rhs && expected_rhs[0] && rhs_assert[0] == '\0') {
                char eq_pat[80];
                snprintf(eq_pat, sizeof eq_pat, "== %s", expected_rhs);
                if (strstr(clean, eq_pat) || strstr(clean, expected_rhs)) {
                    snprintf(rhs_assert, sizeof rhs_assert, "%s", clean);
                }
            }
        }
        if (!nl) break;
        p = nl + 1;
    }
    if (rhs_assert[0]) snprintf(out, out_cap, "%s", rhs_assert);
    else if (first_assert[0]) snprintf(out, out_cap, "%s", first_assert);
}

// Run `blood check` or unified `blood test --engine vm` and extract rich diagnostic + check_ok/phase.
static int kv_run_blood(const char *cmd, const char *tests_buf, size_t tlen,
                        char *diag, size_t diag_cap, int *out_check_ok, const char **out_phase) {
    diag[0] = '\0';
    if (out_check_ok) *out_check_ok = 0;
    if (out_phase) *out_phase = (tests_buf && tlen > 0) ? "test" : "check";
    FILE *fp = popen(cmd, "r");
    if (!fp) {
        snprintf(diag, diag_cap, "popen_failed");
        return 1;
    }
    char line[512];
    char first_line[512] = "";
    char best_line[512] = "";
    char fail_test[96] = "";
    int is_timeout = 0;
    int saw_rejected = 0;
    int saw_executed = 0;

    while (fgets(line, sizeof line, fp) != NULL) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0' || *p == '\n') continue;
        if (first_line[0] == '\0' && strncmp(p, "query-v2 ", 9) != 0) {
            snprintf(first_line, sizeof first_line, "%s", p);
        }
        if (strstr(p, "rejected ") || strstr(p, "[load]")) saw_rejected = 1;
        if (strstr(p, "executed=") && !strstr(p, "executed=0")) saw_executed = 1;
        if (strncmp(p, "sandbox.", 8) == 0 && strstr(p, " (depth ")) {
            const char *nm = p + 8;
            size_t k = 0;
            while (nm[k] && nm[k] != ' ' && k + 1 < sizeof fail_test) {
                fail_test[k] = nm[k];
                k++;
            }
            fail_test[k] = '\0';
        }
        if (strstr(p, "step_budget_exceeded") || strstr(p, "timed out") || strstr(p, "timeout")) {
            is_timeout = 1;
        }
        if (best_line[0] == '\0') {
            const char *sub = NULL;
            if ((sub = strstr(p, "rejected ")) != NULL) {
                sub += 9;
                snprintf(best_line, sizeof best_line, "%s", sub);
            } else if ((sub = strstr(p, "assertion_failed")) != NULL) {
                snprintf(best_line, sizeof best_line, "%s", sub);
            } else if ((sub = strstr(p, "assert failed")) != NULL) {
                snprintf(best_line, sizeof best_line, "%s", sub);
            } else if ((sub = strstr(p, "refused ")) != NULL) {
                snprintf(best_line, sizeof best_line, "%s", sub);
            } else if ((sub = strstr(p, "gap cases=")) != NULL) {
                snprintf(best_line, sizeof best_line, "%s", sub);
            } else if ((sub = strstr(p, "fail cases=")) != NULL) {
                snprintf(best_line, sizeof best_line, "%s", sub);
            } else if (strstr(p, "trap") || strstr(p, "overflow") || strstr(p, "panic") || strstr(p, "error")) {
                snprintf(best_line, sizeof best_line, "%s", p);
            }
        }
    }
    int status = pclose(fp);
    if (status == 0) {
        if (out_check_ok) *out_check_ok = 1;
        diag[0] = '\0';
        return 0;
    }

    if (saw_rejected) {
        if (out_check_ok) *out_check_ok = 0;
        if (out_phase) *out_phase = "check";
    } else if (saw_executed || is_timeout || strstr(best_line, "assertion_failed") || strstr(best_line, "trap")) {
        if (out_check_ok) *out_check_ok = 1;
        if (out_phase) *out_phase = "test";
    }

    if (is_timeout) {
        snprintf(diag, diag_cap, "infinite_loop: step_budget_exceeded (check loop termination)");
        return 1;
    }

    char base_diag[256] = "";
    if (best_line[0]) kv_sanitize_line(best_line, base_diag, sizeof base_diag);
    else if (first_line[0]) kv_sanitize_line(first_line, base_diag, sizeof base_diag);
    else snprintf(base_diag, sizeof base_diag, "test_failed");

    if (!saw_rejected && tests_buf && tlen > 0 && strstr(base_diag, "assertion_failed")) {
        char expected_rhs[64] = "";
        const char *neq = strstr(base_diag, "!= ");
        if (neq) {
            neq += 3;
            size_t k = 0;
            while (neq[k] && neq[k] != ' ' && neq[k] != ')' && k + 1 < sizeof expected_rhs) {
                expected_rhs[k] = neq[k];
                k++;
            }
            expected_rhs[k] = '\0';
        }
        char hint[160] = "";
        kv_find_assert_hint(tests_buf, tlen, fail_test, expected_rhs, hint, sizeof hint);
        if (hint[0]) {
            snprintf(diag, diag_cap, "%s | %s", base_diag, hint);
            return 1;
        }
    }
    snprintf(diag, diag_cap, "%s", base_diag);
    return 1;
}

// Per-prompt draft verdict cache to eliminate redundant Blood runs on identical drafts.
typedef struct {
    int check_ok, test_ok;
    const char *phase;
    char diag[KV_MAX_DIAG];
    char draft[KV_MAX_DRAFT];
} KvVerdictEntry;

static int kv_cache_lookup(const KvVerdictEntry *cache, int n_cache, const char *draft,
                           int *check_ok, int *test_ok, const char **phase,
                           char *diag, size_t diag_cap) {
    for (int i = 0; i < n_cache; i++) {
        if (strcmp(cache[i].draft, draft) == 0) {
            *check_ok = cache[i].check_ok;
            *test_ok = cache[i].test_ok;
            *phase = cache[i].phase;
            snprintf(diag, diag_cap, "%s", cache[i].diag);
            return 1;
        }
    }
    return 0;
}

// Extract final `pub fn ... {\n` (plus optional `@overflow(...)` line above) from prompt.
static void kv_extract_target_sig(const char *prompt, size_t plen, char *sig_out, size_t cap) {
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

static void kv_json_str(FILE *out, const char *s) {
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

// Minimal JSON string extractor for batch-jsonl mode (decodes standard JSON escapes into dst).
static int kv_json_get_str(const char *line, const char *key, char *dst, size_t cap) {
    char pat[96];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(line, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    if (*p != '"') return 0;
    p++;
    size_t j = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            char c = *p;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            else if (c == 'u' && isxdigit((unsigned char)p[1]) && isxdigit((unsigned char)p[2]) &&
                     isxdigit((unsigned char)p[3]) && isxdigit((unsigned char)p[4])) {
                char hx[5] = {p[1], p[2], p[3], p[4], 0};
                c = (char)strtol(hx, NULL, 16);
                p += 4;
            }
            if (j + 1 < cap) dst[j++] = c;
            p++;
        } else {
            if (j + 1 < cap) dst[j++] = *p;
            p++;
        }
    }
    dst[j] = '\0';
    return 1;
}

typedef struct {
    int branch, round, closed, check_ok, test_ok, n_bytes;
    double dec_ms, bld_ms;
    char diag[KV_MAX_DIAG];
    char draft[KV_MAX_DRAFT];
} KvTurnLog;

static void kv_write_trace_json(FILE *jf, const char *id, int solved, int final_check_ok, int has_tests,
                                int solved_branch, int solved_round,
                                double prefill_ms, double blood_ms_total, double total_ms,
                                uint64_t kv_prefill_bytes, uint64_t kv_injected_bytes,
                                uint64_t kv_decode_bytes, uint64_t saved_bytes,
                                const char *best_draft, const char *last_diag,
                                const KvTurnLog *logs, int n_logs, int one_line) {
    const char *sp = one_line ? "" : "\n  ";
    const char *sp2 = one_line ? "" : "\n    ";
    const char *nl = one_line ? "" : "\n";
    fputc('{', jf);
    if (id && id[0]) {
        fprintf(jf, "%s\"id\": ", sp); kv_json_str(jf, id); fputc(',', jf);
    }
    fprintf(jf, "%s\"status\": \"%s\",", sp,
            solved ? (has_tests ? "PASS" : "CHECK_OK") : (final_check_ok ? "CHECK_ONLY" : "FAIL"));
    fprintf(jf, "%s\"solved_branch\": %d,%s\"solved_round\": %d,", sp, solved_branch, sp, solved_round);
    fprintf(jf, "%s\"prefill_ms\": %.2f,%s\"blood_ms\": %.2f,%s\"total_ms\": %.2f,",
            sp, prefill_ms, sp, blood_ms_total, sp, total_ms);
    fprintf(jf, "%s\"kv_prefill_bytes\": %llu,%s\"kv_injected_bytes\": %llu,%s\"kv_decode_bytes\": %llu,",
            sp, (unsigned long long)kv_prefill_bytes,
            sp, (unsigned long long)kv_injected_bytes,
            sp, (unsigned long long)kv_decode_bytes);
    fprintf(jf, "%s\"naive_reprefill_bytes_saved\": %llu,", sp, (unsigned long long)saved_bytes);
    fprintf(jf, "%s\"best_draft\": ", sp); kv_json_str(jf, best_draft); fputc(',', jf);
    fprintf(jf, "%s\"last_diag\": ", sp); kv_json_str(jf, last_diag); fputc(',', jf);
    fprintf(jf, "%s\"turns\": [", sp);
    for (int i = 0; i < n_logs; i++) {
        const KvTurnLog *tl = &logs[i];
        fprintf(jf, "%s{\"branch\":%d,\"round\":%d,\"closed\":%d,\"check_ok\":%d,\"test_ok\":%d,"
                    "\"bytes\":%d,\"dec_ms\":%.1f,\"bld_ms\":%.1f,\"diag\":",
                sp2, tl->branch, tl->round, tl->closed, tl->check_ok, tl->test_ok,
                tl->n_bytes, tl->dec_ms, tl->bld_ms);
        kv_json_str(jf, tl->diag);
        fputs(",\"draft\":", jf);
        kv_json_str(jf, tl->draft);
        fputc('}', jf);
        if (i + 1 < n_logs) fputc(',', jf);
    }
    fprintf(jf, "%s]%s}\n", nl, nl);
}
