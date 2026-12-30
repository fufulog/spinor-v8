// V15 CUDA-Graph Live KV-Closure Blood Compiler Engine (RTX 5050 GPU).
// Built directly on Spinor-V7-6L FP16 Tensor-Core VEngine (`fast/v6_engine.h`):
//   1. Prefills prompt ONCE at T=16 Tensor-Core speed (~2 ms), snapshots VState in GPU VRAM.
//   2. Forks B branches via ~20 us device-to-device memcpy (zero prompt re-prefill!).
//   3. Decodes byte-by-byte via CUDA graph (~0.15-0.3 ms/byte) with exact Blood lexical closure.
//   4. Fires warm persistent Blood 0.0.26 `check` + `test --engine vm` strictly on closing `}`.
//   5. On error, streams ONLY `\n// [blood check|test] <rich_diag>\n<target_sig>` straight into
//      live GPU VState (T=16 chunked prefill!) with failed-draft prefix anti-repeat masking.
//   6. Supports both single-prompt CLI AND `--batch-jsonl` (loads model ONCE for 1,000+ prompts!).
//
// Build (from microllm/):
//   clang -std=c11 -O3 -march=native -fno-math-errno -Wall -Wextra -Wno-unused-parameter \
//         -Wno-unused-function -Iruns/v6/build v15/kv_blood_gpu.c -ldl -lm -o runs/v15/build/kv_blood_gpu
#define _DEFAULT_SOURCE
#include "v8_shared.h"
#include "v8_engine.h"
#include "../v15/kv_blood_shared.h"
#include <limits.h>

typedef struct {
    int max_rounds;
    int n_branches;
    int max_tokens;
    float base_temp;
    float top_p;
    float rep_pen;
    uint64_t seed;
    int antirepeat;
    int policy;
    int no_early_stop;
    int verbose;
    const char *engine_mode;
} RunCfg;

static void gpu_prefill_bytes(VEngine *e, const char *buf, size_t len, float last_logits[256]) {
    assert(len >= 1);
    if (len > 1) vprefill(e, (const uint8_t *)buf, (int)len - 1, VT);
    int last_tok = (unsigned char)buf[len - 1];
    vrun(e, &last_tok, 1, last_logits, NULL);
}

static void solve_one_gpu(VEngine *e, CUdeviceptr d_snap, const RunCfg *cfg,
                          const char *sb_dir, const char *lib_path,
                          const char *cmd_check, const char *cmd_test,
                          const char *id, const char *prompt_buf, size_t plen,
                          const char *tests_buf, size_t tlen,
                          FILE *out_body, FILE *out_json, int json_one_line) {
    char target_sig[512];
    kv_extract_target_sig(prompt_buf, plen, target_sig, sizeof target_sig);

    double t_start = kv_wall_ms();
    vreset(e, cfg->policy);

    double t_pf0 = kv_wall_ms();
    float snap_logits[256];
    gpu_prefill_bytes(e, prompt_buf, plen, snap_logits);
    CU_CHK(FC.cuMemcpyDtoDAsync(d_snap, e->s, sizeof(VState), e->stream));
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    double prefill_ms = kv_wall_ms() - t_pf0;

    uint64_t kv_prefill_bytes = plen;
    uint64_t kv_decode_bytes = 0;
    uint64_t kv_injected_bytes = 0;
    uint64_t naive_reprefill_bytes = plen;
    double blood_ms_total = 0.0;

    int solved = 0;
    int final_check_ok = 0;
    int solved_branch = -1;
    int solved_round = -1;
    char best_draft[KV_MAX_DRAFT] = "";
    char last_diag[KV_MAX_DIAG] = "";

    KvTurnLog *logs = calloc((size_t)(cfg->n_branches * cfg->max_rounds), sizeof *logs);
    int n_logs = 0;
    assert(logs);

    const float branch_temps[4] = {0.45f, 0.55f, 0.65f, 0.75f};

    // Shared failed-draft anti-repeat table + verdict cache across ALL branches of this prompt!
    char (*prev_drafts)[KV_MAX_DRAFT] = calloc(KV_MAX_PREV, sizeof *prev_drafts);
    int prev_lens[KV_MAX_PREV];
    int n_prev = 0;
    KvVerdictEntry *vcache = calloc(KV_MAX_PREV, sizeof *vcache);
    int n_cache = 0;
    assert(prev_drafts && vcache);

    for (int br = 0; br < cfg->n_branches && (!solved || cfg->no_early_stop); br++) {
        CU_CHK(FC.cuMemcpyDtoDAsync(e->s, d_snap, sizeof(VState), e->stream));
        CU_CHK(FC.cuStreamSynchronize(e->stream));
        vtmu_sync_pos(e, (int)plen);
        float cur_z[256];
        memcpy(cur_z, snap_logits, sizeof cur_z);

        float btemp = (br == 0) ? cfg->base_temp : branch_temps[(br - 1) % 4];
        uint64_t rng = cfg->seed + (uint64_t)br * 1000003ULL;
        size_t running_ctx_len = plen;
        int branch_repeats = 0;
        int br_solved = 0;

        for (int rd = 0; rd < cfg->max_rounds && !br_solved; rd++) {
            if (br > 0 || rd > 0) naive_reprefill_bytes += running_ctx_len;

            BloodLex lx;
            kv_lex_reset(&lx);
            char draft[KV_MAX_DRAFT];
            int dlen = 0;
            int closed = 0;
            double td0 = kv_wall_ms();
            float cur_temp = btemp + (branch_repeats > 0 ? 0.45f * (float)branch_repeats : 0.0f);
            if (cur_temp > 0.85f) cur_temp = 0.85f;

            while (dlen < cfg->max_tokens) {
                int tok = kv_sample_token(cur_z, cur_temp, cfg->top_p, cfg->rep_pen, &rng,
                                          draft, dlen, (const char (*)[KV_MAX_DRAFT])prev_drafts,
                                          prev_lens, n_prev,
                                          (rd > 0 && cfg->antirepeat));
                draft[dlen++] = (char)tok;
                vrun(e, &tok, 1, cur_z, NULL);
                kv_decode_bytes++;
                if (kv_lex_feed(&lx, tok)) {
                    closed = 1;
                    break;
                }
            }
            draft[dlen] = '\0';
            double dec_ms = kv_wall_ms() - td0;
            running_ctx_len += (size_t)dlen;

            // Live Blood compiler interrupt strictly on closing `}`!
            double tb0 = kv_wall_ms();
            int check_ok = 0;
            int test_ok = 0;
            int cache_hit = 0;
            char diag[KV_MAX_DIAG] = "";
            const char *phase = "check";

            if (!closed) {
                snprintf(diag, sizeof diag,
                         "unclosed_block: function body exceeded %d bytes without closing '}'",
                         cfg->max_tokens);
            } else if ((cache_hit = kv_cache_lookup(vcache, n_cache, draft, &check_ok, &test_ok, &phase, diag, sizeof diag)) == 0) {
                kv_write_file3(lib_path, prompt_buf, plen, draft, (size_t)dlen,
                               tlen > 0 ? "\n\n" : "\n", tlen > 0 ? 2 : 1);
                if (tlen > 0) {
                    FILE *fa = fopen(lib_path, "ab");
                    if (fa) {
                        if (fwrite(tests_buf, 1, tlen, fa) != tlen) {
                            fprintf(stderr, "append tests failed\n");
                        }
                        if (fclose(fa) != 0) fprintf(stderr, "close failed\n");
                    }
                    // Single unified Blood call: checks AND runs VM tests!
                    if (kv_run_blood(cmd_test, tests_buf, tlen, diag, sizeof diag, &check_ok, &phase) == 0) {
                        check_ok = 1;
                        test_ok = 1;
                        diag[0] = '\0';
                    }
                } else {
                    if (kv_run_blood(cmd_check, NULL, 0, diag, sizeof diag, &check_ok, &phase) == 0) {
                        check_ok = 1;
                        test_ok = 1;
                        diag[0] = '\0';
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

            if (cfg->verbose) {
                fprintf(stderr, "[kv_gpu] br=%d rd=%d bytes=%d closed=%d check=%d test=%d "
                                "dec=%.1fms bld=%.1fms diag=%s\n",
                        br, rd, dlen, closed, check_ok, test_ok, dec_ms, bld_ms,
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
                br_solved = 1;
                if (!solved) {
                    solved = 1;
                    solved_branch = br;
                    solved_round = rd;
                    snprintf(best_draft, sizeof best_draft, "%s", draft);
                }
                break;
            }

            if (cache_hit) {
                branch_repeats++;
                // If this branch repeated an already-failed draft twice, abandon it early for a fresh branch!
                if (branch_repeats >= 2 && br + 1 < cfg->n_branches) break;
            }
            if (n_prev < KV_MAX_PREV) {
                memcpy(prev_drafts[n_prev], draft, (size_t)dlen + 1);
                prev_lens[n_prev] = dlen;
                n_prev++;
            }

            // Stream ONLY Blood diagnostic + target signature directly into live GPU VState!
            if (rd + 1 < cfg->max_rounds) {
                char inject[1280];
                int n_inj;
                if (!closed) {
                    n_inj = snprintf(inject, sizeof inject,
                                     "\n}\n// [blood %s] %s\n%s", phase, diag, target_sig);
                } else {
                    n_inj = snprintf(inject, sizeof inject,
                                     "\n// [blood %s] %s\n%s", phase, diag, target_sig);
                }
                if (n_inj > 0) {
                    gpu_prefill_bytes(e, inject, (size_t)n_inj, cur_z);
                    kv_injected_bytes += (uint64_t)n_inj;
                    running_ctx_len += (size_t)n_inj;
                }
            }
        }
    }

    double total_ms = kv_wall_ms() - t_start;
    uint64_t saved_bytes = (naive_reprefill_bytes > kv_prefill_bytes)
                               ? (naive_reprefill_bytes - kv_prefill_bytes)
                               : 0;

    if (out_body) {
        fputs(best_draft, out_body);
        if (best_draft[0] == '\0' || best_draft[strlen(best_draft) - 1] != '\n') fputc('\n', out_body);
    }
    if (out_json) {
        kv_write_trace_json(out_json, id, solved, final_check_ok, tlen > 0,
                            solved_branch, solved_round,
                            prefill_ms, blood_ms_total, total_ms,
                            kv_prefill_bytes, kv_injected_bytes, kv_decode_bytes, saved_bytes,
                            best_draft, last_diag, logs, n_logs, json_one_line);
        fflush(out_json);
    }
    free(prev_drafts);
    free(vcache);
    free(logs);
    (void)sb_dir;
}

int main(int argc, char **argv) {
    const char *ckpt_path = NULL;
    const char *prompt_path = NULL;
    const char *tests_path = NULL;
    const char *json_path = NULL;
    const char *batch_in = NULL;
    const char *batch_out = NULL;
    const char *micro_dir = NULL;
    RunCfg cfg = {
        .max_rounds = 2,
        .n_branches = 8,
        .max_tokens = 800,
        .base_temp = 0.0f,
        .top_p = 0.92f,
        .rep_pen = 1.0f,
        .seed = 42,
        .antirepeat = 0,
        .policy = 1,
        .no_early_stop = 0,
        .verbose = 0,
        .engine_mode = "vm"
    };

    int tmu_ctx = 0, exact_cold = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--load") && i + 1 < argc) ckpt_path = argv[++i];
        else if (!strcmp(argv[i], "--tmu-ctx") && i + 1 < argc) tmu_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--exact-cold")) exact_cold = 1;
        else if (!strcmp(argv[i], "--prompt-file") && i + 1 < argc) prompt_path = argv[++i];
        else if (!strcmp(argv[i], "--tests-file") && i + 1 < argc) tests_path = argv[++i];
        else if (!strcmp(argv[i], "--json-out") && i + 1 < argc) json_path = argv[++i];
        else if (!strcmp(argv[i], "--batch-jsonl") && i + 1 < argc) batch_in = argv[++i];
        else if (!strcmp(argv[i], "--out-jsonl") && i + 1 < argc) batch_out = argv[++i];
        else if (!strcmp(argv[i], "--micro-dir") && i + 1 < argc) micro_dir = argv[++i];
        else if (!strcmp(argv[i], "--engine") && i + 1 < argc) cfg.engine_mode = argv[++i];
        else if (!strcmp(argv[i], "--rounds") && i + 1 < argc) cfg.max_rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--branches") && i + 1 < argc) cfg.n_branches = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc) cfg.max_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) cfg.base_temp = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc) cfg.top_p = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--rep-pen") && i + 1 < argc) cfg.rep_pen = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) cfg.seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--policy") && i + 1 < argc) cfg.policy = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-antirepeat")) cfg.antirepeat = 0;
        else if (!strcmp(argv[i], "--antirepeat")) cfg.antirepeat = 1;
        else if (!strcmp(argv[i], "--no-early-stop")) cfg.no_early_stop = 1;
        else if (!strcmp(argv[i], "-v")) cfg.verbose = 1;
        else {
            fprintf(stderr, "Usage: kv_blood_gpu --load CKPT (--prompt-file P | --batch-jsonl IN --out-jsonl OUT) "
                            "[--tests-file T] [--rounds 1] [--branches 16] [--max-tokens 800] "
                            "[--temp 0] [--seed 42] [--no-antirepeat] [--micro-dir DIR] [--json-out J] [-v]\n");
            return 2;
        }
    }
    if (!ckpt_path || (!prompt_path && !batch_in)) {
        fprintf(stderr, "missing --load or (--prompt-file | --batch-jsonl)\n");
        return 2;
    }
    if (cfg.max_rounds < 1) cfg.max_rounds = 1;
    if (cfg.max_rounds > KV_MAX_ROUNDS) cfg.max_rounds = KV_MAX_ROUNDS;
    if (cfg.n_branches < 1) cfg.n_branches = 1;
    if (cfg.n_branches > KV_MAX_BRANCHES) cfg.n_branches = KV_MAX_BRANCHES;
    if (cfg.max_tokens < 16) cfg.max_tokens = 16;
    if (cfg.max_tokens > KV_MAX_DRAFT - 4) cfg.max_tokens = KV_MAX_DRAFT - 4;

    // Resolve paths to absolute BEFORE chdir(micro_dir) for PTX loading!
    char abs_ckpt[PATH_MAX], abs_prompt[PATH_MAX] = "", abs_tests[PATH_MAX] = "";
    char abs_json[PATH_MAX] = "", abs_bin[PATH_MAX] = "", abs_bout[PATH_MAX] = "";
    if (!realpath(ckpt_path, abs_ckpt)) { perror(ckpt_path); return 2; }
    if (prompt_path && !realpath(prompt_path, abs_prompt)) { perror(prompt_path); return 2; }
    if (tests_path && !realpath(tests_path, abs_tests)) { perror(tests_path); return 2; }
    if (batch_in && !realpath(batch_in, abs_bin)) { perror(batch_in); return 2; }
    if (json_path) {
        if (json_path[0] == '/') snprintf(abs_json, sizeof abs_json, "%s", json_path);
        else {
            char cwd[PATH_MAX];
            if (!getcwd(cwd, sizeof cwd)) return 2;
            snprintf(abs_json, sizeof abs_json, "%s/%s", cwd, json_path);
        }
    }
    if (batch_out) {
        if (batch_out[0] == '/') snprintf(abs_bout, sizeof abs_bout, "%s", batch_out);
        else {
            char cwd[PATH_MAX];
            if (!getcwd(cwd, sizeof cwd)) return 2;
            snprintf(abs_bout, sizeof abs_bout, "%s/%s", cwd, batch_out);
        }
    }

    // Auto-detect micro_dir from binary path `.../microllm/runs/v15/build/kv_blood_gpu` if not passed
    char detected_micro[PATH_MAX] = "";
    if (!micro_dir) {
        char exe[PATH_MAX];
        ssize_t r = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
        if (r > 0) {
            exe[r] = '\0';
            // strip /runs/v15/build/kv_blood_gpu (4 components)
            for (int k = 0; k < 4; k++) {
                char *sl = strrchr(exe, '/');
                if (sl) *sl = '\0';
            }
            snprintf(detected_micro, sizeof detected_micro, "%s", exe);
            micro_dir = detected_micro;
        }
    }
    if (micro_dir && chdir(micro_dir) != 0) {
        fprintf(stderr, "chdir(%s) failed: %s\n", micro_dir, strerror(errno));
        return 2;
    }

    // Prepare persistent warm Blood sandbox
    char sb_dir[128] = "/tmp/kvgpu_XXXXXX";
    if (!mkdtemp(sb_dir)) { perror("mkdtemp"); return 2; }
    char pkg_path[256], lib_path[256];
    snprintf(pkg_path, sizeof pkg_path, "%s/package.blood", sb_dir);
    snprintf(lib_path, sizeof lib_path, "%s/lib.blood", sb_dir);
    const char *pkg_txt = "Package {\n    name: \"sandbox\"\n    version: \"0.1.0\"\n}\n";
    kv_write_file3(pkg_path, pkg_txt, strlen(pkg_txt), "", 0, "", 0);

    char cmd_check[512], cmd_test[512];
    snprintf(cmd_check, sizeof cmd_check, "cd '%s' && blood check --format=compact 2>&1", sb_dir);
    snprintf(cmd_test, sizeof cmd_test,
             "cd '%s' && blood test --engine %s --timeout 2 --format=compact 2>&1",
             sb_dir, cfg.engine_mode);

    init_driver();
    Model m;
    from_ckpt(&m, abs_ckpt);
    VEngine e;
    vinit(&e, &m);
    if (tmu_ctx > VW) {
        vtmu_enable(&e, tmu_ctx, tmu_ctx);
        if (exact_cold) vtmu_set_exact(&e, 1);
    }
    if (!e.live) cfg.policy = 0;
    CUdeviceptr d_snap = gpu_alloc(sizeof(VState));

    size_t prompt_cap = (tmu_ctx > KV_MAX_PROMPT) ? (size_t)tmu_ctx : (size_t)KV_MAX_PROMPT;
    char *prompt_buf = calloc(1, prompt_cap);
    char *tests_buf = calloc(1, KV_MAX_TESTS);
    assert(prompt_buf && tests_buf);

    if (batch_in) {
        FILE *fi = fopen(abs_bin, "rb");
        FILE *fo = abs_bout[0] ? fopen(abs_bout, "wb") : stdout;
        if (!fi || !fo) { perror("batch open"); return 2; }
        size_t lcap = prompt_cap + KV_MAX_TESTS + 4096;
        char *line = malloc(lcap);
        assert(line);
        while (fgets(line, (int)lcap, fi) != NULL) {
            char id[128] = "";
            kv_json_get_str(line, "id", id, sizeof id);
            if (!kv_json_get_str(line, "prompt", prompt_buf, prompt_cap)) continue;
            tests_buf[0] = '\0';
            kv_json_get_str(line, "tests", tests_buf, KV_MAX_TESTS);
            solve_one_gpu(&e, d_snap, &cfg, sb_dir, lib_path, cmd_check, cmd_test,
                          id, prompt_buf, strlen(prompt_buf), tests_buf, strlen(tests_buf),
                          NULL, fo, 1);
        }
        free(line);
        fclose(fi);
        if (fo != stdout) fclose(fo);
    } else {
        size_t plen = kv_read_file(abs_prompt, prompt_buf, prompt_cap);
        size_t tlen = abs_tests[0] ? kv_read_file(abs_tests, tests_buf, KV_MAX_TESTS) : 0;
        FILE *jf = abs_json[0] ? fopen(abs_json, "wb") : NULL;
        solve_one_gpu(&e, d_snap, &cfg, sb_dir, lib_path, cmd_check, cmd_test,
                      "", prompt_buf, plen, tests_buf, tlen, stdout, jf, 0);
        if (jf) fclose(jf);
    }

    unlink(lib_path);
    unlink(pkg_path);
    rmdir(sb_dir);
    vtmu_free(&e);
    free(prompt_buf);
    free(tests_buf);
    model_free(&m);
    return 0;
}
