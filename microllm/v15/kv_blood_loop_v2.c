// V15 Zero-VRAM CPU Fallback Live KV-Closure Blood Compiler Engine.
// Compiled with `ftlc -O3` and audited with `ftlc-plugins` KRAMPUS (0 warnings in v15 code).
// Matches `kv_blood_gpu.c` v2 behavior: 800 B body cap, KV_MAX=4096, rich Blood 0.0.26
// assertion+timeout diagnostics, and exact-prefix failed-draft anti-repeat masking.
#include "kv_blood_shared.h"
#include "../v7/spinor_cpu.h"
#include <stddef.h>

enum { CPU_KV_MAX = 4096 };

typedef struct {
    CState s;
    float z[CVOC];
} LiveFrame;

static void frame_init(LiveFrame *f, int kv_cap) {
    memset(f, 0, sizeof *f);
    cstate_init(&f->s, kv_cap);
}
static void frame_free(LiveFrame *f) { cstate_free(&f->s); }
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

int main(int argc, char **argv) {
    const char *ckpt_path = NULL;
    const char *prompt_path = NULL;
    const char *tests_path = NULL;
    const char *json_path = NULL;
    const char *engine_mode = "vm";
    int max_rounds = 2;
    int n_branches = 8;
    int max_tokens = 800;
    float base_temp = 0.0f;
    float top_p = 0.92f;
    float rep_pen = 1.0f;
    uint64_t seed = 42;
    int antirepeat = 0;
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
        else if (strcmp(argv[i], "--rep-pen") == 0 && i + 1 < argc) rep_pen = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--no-antirepeat") == 0) antirepeat = 0;
        else if (strcmp(argv[i], "--antirepeat") == 0) antirepeat = 1;
        else if (strcmp(argv[i], "-v") == 0) verbose = 1;
        else {
            fprintf(stderr, "Usage: kv_blood_loop_v2 --load CKPT --prompt-file P [--tests-file T] "
                            "[--rounds 1] [--branches 16] [--max-tokens 800] [--temp 0] [--seed 42] "
                            "[--no-antirepeat] [--json-out J] [-v]\n");
            return 2;
        }
    }
    if (!ckpt_path || !prompt_path) {
        fprintf(stderr, "missing --load or --prompt-file\n");
        return 2;
    }
    if (max_rounds < 1) max_rounds = 1;
    if (max_rounds > KV_MAX_ROUNDS) max_rounds = KV_MAX_ROUNDS;
    if (n_branches < 1) n_branches = 1;
    if (n_branches > KV_MAX_BRANCHES) n_branches = KV_MAX_BRANCHES;
    if (max_tokens < 16) max_tokens = 16;
    if (max_tokens > KV_MAX_DRAFT - 4) max_tokens = KV_MAX_DRAFT - 4;

    char *prompt_buf = calloc(1, KV_MAX_PROMPT);
    char *tests_buf = calloc(1, KV_MAX_TESTS);
    if (!prompt_buf || !tests_buf) { fprintf(stderr, "oom\n"); return 2; }
    size_t plen = kv_read_file(prompt_path, prompt_buf, KV_MAX_PROMPT);
    size_t tlen = tests_path ? kv_read_file(tests_path, tests_buf, KV_MAX_TESTS) : 0;

    char target_sig[512];
    kv_extract_target_sig(prompt_buf, plen, target_sig, sizeof target_sig);

    char sb_dir[128] = "/tmp/kvcpu_XXXXXX";
    if (!mkdtemp(sb_dir)) { fprintf(stderr, "mkdtemp failed\n"); return 2; }
    char pkg_path[256], lib_path[256];
    snprintf(pkg_path, sizeof pkg_path, "%s/package.blood", sb_dir);
    snprintf(lib_path, sizeof lib_path, "%s/lib.blood", sb_dir);
    const char *pkg_txt = "Package {\n    name: \"sandbox\"\n    version: \"0.1.0\"\n}\n";
    kv_write_file3(pkg_path, pkg_txt, strlen(pkg_txt), "", 0, "", 0);

    char cmd_check[512], cmd_test[512];
    snprintf(cmd_check, sizeof cmd_check, "cd '%s' && blood check --format=compact 2>&1", sb_dir);
    snprintf(cmd_test, sizeof cmd_test,
             "cd '%s' && blood test --engine %s --timeout 2 --format=compact 2>&1",
             sb_dir, engine_mode);

    double t_start = kv_wall_ms();
    CModel *m = calloc(1, sizeof *m);
    LiveFrame *snap = calloc(1, sizeof *snap);
    LiveFrame *cur = calloc(1, sizeof *cur);
    if (!m || !snap || !cur) { fprintf(stderr, "oom\n"); return 2; }

    cmodel_load(m, ckpt_path);
    frame_init(snap, CPU_KV_MAX);
    frame_init(cur, CPU_KV_MAX);
    cstate_reset(&snap->s, m, 1);

    double t_pf0 = kv_wall_ms();
    for (size_t i = 0; i < plen; i++) {
        c_step(m, &snap->s, (unsigned char)prompt_buf[i], snap->z);
    }
    double prefill_ms = kv_wall_ms() - t_pf0;

    uint64_t kv_prefill_bytes = plen;
    uint64_t kv_decode_bytes = 0;
    uint64_t kv_injected_bytes = 0;
    uint64_t naive_reprefill_bytes = plen;
    double blood_ms_total = 0.0;

    int solved = 0, final_check_ok = 0, solved_branch = -1, solved_round = -1;
    char best_draft[KV_MAX_DRAFT] = "";
    char last_diag[KV_MAX_DIAG] = "";

    KvTurnLog *logs = calloc((size_t)(n_branches * max_rounds), sizeof *logs);
    int n_logs = 0;
    if (!logs) { fprintf(stderr, "oom\n"); return 2; }

    const float branch_temps[4] = {0.45f, 0.55f, 0.65f, 0.75f};

    char (*prev_drafts)[KV_MAX_DRAFT] = calloc(KV_MAX_PREV, sizeof *prev_drafts);
    int prev_lens[KV_MAX_PREV];
    int n_prev = 0;
    KvVerdictEntry *vcache = calloc(KV_MAX_PREV, sizeof *vcache);
    int n_cache = 0;
    if (!prev_drafts || !vcache) { fprintf(stderr, "oom\n"); return 2; }

    for (int br = 0; br < n_branches && !solved; br++) {
        frame_copy(cur, snap);
        float btemp = (br == 0) ? base_temp : branch_temps[(br - 1) % 4];
        uint64_t rng = seed + (uint64_t)br * 1000003ULL;
        size_t running_ctx_len = plen;
        int branch_repeats = 0;

        for (int rd = 0; rd < max_rounds && !solved; rd++) {
            if (cur->s.pos + max_tokens + 256 >= CPU_KV_MAX) break;
            if (br > 0 || rd > 0) naive_reprefill_bytes += running_ctx_len;

            BloodLex lx;
            kv_lex_reset(&lx);
            char draft[KV_MAX_DRAFT];
            int dlen = 0, closed = 0;
            double td0 = kv_wall_ms();
            float cur_temp = btemp + (branch_repeats > 0 ? 0.45f * (float)branch_repeats : 0.0f);
            if (cur_temp > 0.85f) cur_temp = 0.85f;

            while (dlen < max_tokens) {
                int tok = kv_sample_token(cur->z, cur_temp, top_p, rep_pen, &rng,
                                          draft, dlen, (const char (*)[KV_MAX_DRAFT])prev_drafts,
                                          prev_lens, n_prev,
                                          (rd > 0 && antirepeat));
                draft[dlen++] = (char)tok;
                c_step(m, &cur->s, tok, cur->z);
                kv_decode_bytes++;
                if (kv_lex_feed(&lx, tok)) { closed = 1; break; }
            }
            draft[dlen] = '\0';
            double dec_ms = kv_wall_ms() - td0;
            running_ctx_len += (size_t)dlen;

            double tb0 = kv_wall_ms();
            int check_ok = 0, test_ok = 0, cache_hit = 0;
            char diag[KV_MAX_DIAG] = "";
            const char *phase = "check";

            if (!closed) {
                snprintf(diag, sizeof diag,
                         "unclosed_block: function body exceeded %d bytes without closing '}'",
                         max_tokens);
            } else if ((cache_hit = kv_cache_lookup(vcache, n_cache, draft, &check_ok, &test_ok, &phase, diag, sizeof diag)) == 0) {
                kv_write_file3(lib_path, prompt_buf, plen, draft, (size_t)dlen,
                               tlen > 0 ? "\n\n" : "\n", tlen > 0 ? 2 : 1);
                if (tlen > 0) {
                    FILE *fa = fopen(lib_path, "ab");
                    if (fa) {
                        if (fwrite(tests_buf, 1, tlen, fa) != tlen) fprintf(stderr, "append failed\n");
                        if (fclose(fa) != 0) fprintf(stderr, "close failed\n");
                    }
                    if (kv_run_blood(cmd_test, tests_buf, tlen, diag, sizeof diag, &check_ok, &phase) == 0) {
                        check_ok = 1; test_ok = 1; diag[0] = '\0';
                    }
                } else {
                    if (kv_run_blood(cmd_check, NULL, 0, diag, sizeof diag, &check_ok, &phase) == 0) {
                        check_ok = 1; test_ok = 1; diag[0] = '\0';
                    }
                }
                if (n_cache < KV_MAX_PREV) {
                    vcache[n_cache].check_ok = check_ok;
                    vcache[n_cache].test_ok = test_ok;
                    vcache[n_cache].phase = phase;
                    snprintf(vcache[n_cache].diag, sizeof vcache[n_cache].diag, "%s", diag);
                    snprintf(vcache[n_cache].draft, sizeof vcache[n_cache].draft, "%s", draft);
                    n_cache++;
                }
            }
            double bld_ms = kv_wall_ms() - tb0;
            blood_ms_total += bld_ms;

            KvTurnLog *tl = &logs[n_logs++];
            tl->branch = br; tl->round = rd; tl->closed = closed;
            tl->check_ok = check_ok; tl->test_ok = test_ok; tl->n_bytes = dlen;
            tl->dec_ms = dec_ms; tl->bld_ms = bld_ms;
            snprintf(tl->diag, sizeof tl->diag, "%s", diag);
            snprintf(tl->draft, sizeof tl->draft, "%s", draft);

            if (verbose) {
                fprintf(stderr, "[kv_cpu] br=%d rd=%d bytes=%d closed=%d check=%d test=%d "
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
                solved = 1; solved_branch = br; solved_round = rd;
                snprintf(best_draft, sizeof best_draft, "%s", draft);
                break;
            }
            if (cache_hit) {
                branch_repeats++;
                if (branch_repeats >= 2 && br + 1 < n_branches) break;
            }
            if (n_prev < KV_MAX_PREV) {
                memcpy(prev_drafts[n_prev], draft, (size_t)dlen + 1);
                prev_lens[n_prev] = dlen;
                n_prev++;
            }
            if (rd + 1 < max_rounds) {
                char inject[1280];
                int n_inj = !closed
                    ? snprintf(inject, sizeof inject, "\n}\n// [blood %s] %s\n%s", phase, diag, target_sig)
                    : snprintf(inject, sizeof inject, "\n// [blood %s] %s\n%s", phase, diag, target_sig);
                if (n_inj > 0 && cur->s.pos + n_inj + 32 < CPU_KV_MAX) {
                    for (int k = 0; k < n_inj; k++) c_step(m, &cur->s, (unsigned char)inject[k], cur->z);
                    kv_injected_bytes += (uint64_t)n_inj;
                    running_ctx_len += (size_t)n_inj;
                }
            }
        }
    }

    double total_ms = kv_wall_ms() - t_start;
    uint64_t saved_bytes = (naive_reprefill_bytes > kv_prefill_bytes)
                               ? (naive_reprefill_bytes - kv_prefill_bytes) : 0;

    fputs(best_draft, stdout);
    if (best_draft[0] == '\0' || best_draft[strlen(best_draft) - 1] != '\n') fputc('\n', stdout);
    if (json_path) {
        FILE *jf = fopen(json_path, "wb");
        if (jf) {
            kv_write_trace_json(jf, "", solved, final_check_ok, tlen > 0,
                                solved_branch, solved_round, prefill_ms, blood_ms_total, total_ms,
                                kv_prefill_bytes, kv_injected_bytes, kv_decode_bytes, saved_bytes,
                                best_draft, last_diag, logs, n_logs, 0);
            if (fclose(jf) != 0) fprintf(stderr, "json close error\n");
        }
    }

    unlink(lib_path); unlink(pkg_path); rmdir(sb_dir);
    free(prev_drafts); free(vcache);
    free(logs); frame_free(snap); frame_free(cur); cmodel_free(m);
    free(m); free(snap); free(cur); free(prompt_buf); free(tests_buf);
    return 0;
}
