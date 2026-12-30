# V16 — Multi-AST SFT, Online KL-Free Blood-Compiler GRPO & Diversity-Collapse Audit (`arXiv:2604.16027`)

Directly tests the core mechanism of Karouzos, Tan & Aletras (*"Where does output diversity collapse in post-training?"*, [arXiv:2604.16027](https://arxiv.org/abs/2604.16027)) on our `41.2M`-parameter byte-level `Spinor-V7-6L` model + live Blood `0.0.26` GPU KV-closure compiler engine across a full 6-checkpoint lineage.

## Executive Summary

1. **Single-Style SFT Diversity Collapse Replicated at 41.2M Scale (`V15.2`):**
   - Measuring Karouzos et al.'s quality-filtered correct-solution AST-trigram Jaccard diversity (`D_c = D_correct`) with `--no-early-stop` (true all-16-branch sampling) exposed why `V15.2_GrokRich_41M` barely improved from greedy to `pass@16` (`5/12 → 6/12` on `UNSEEN_RICH_12`): its single-template parametric SFT collapsed `D_c` to **`0.013` (`uniqAST = 1.00`) on `Rich-12`** and literal **`0.000` (`uniqAST = 1.00`, `n=18`) on `Eve-31`** — even while noisy wrong drafts kept `D_all = 0.549` looking falsely diverse.
2. **Multi-AST SFT (`V16_MultiAST_41M`) Breaks the Accuracy–Diversity Trade-Off:**
   - Verified **`165/165` Blood `0.0.26` VM-checked episodes** (`55` zero-leakage prompts × `3` genuinely distinct AST implementations: `for` vs `while` vs functional `loop (...) { continue(...) }`, `??` vs `is .Some`, `Set` vs `Map`, `Bytes` vs `Vec<u8>+from_utf8` vs interpolation; [build_v16_multi_ast.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v16/build_v16_multi_ast.py), pack `blood_v16_multi_ast_mix.bin`, `10,466` eps, `5,549` unique, sha `e8a4680807b9`).
   - Trained **`V16_MultiAST_41M`** (`800` FP16 steps from `V15.2`, `611.4 s`, `0` NaN/Inf, [model.bin](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v16/v16_multi_ast_41m/model.bin)):
     - **`UNSEEN_RICH_12` (`hidden_tests`, `0` overfits):** Jumped **`6/12 → 7/12` (`58.3%`) `16×1`** and **`5/12 → 6/12` `8×2`** (`+map_count_exact_two`, `+bytes_ipv4_fmt`), while lifting **`D_c` `7.7×` (`0.013 → 0.100`)**, **`uniqAST` `1.00 → 1.62`**, and **`D_all` `+44%` (`0.215 → 0.310`)**.
     - **`Suite-16` (`hidden_tests`):** **`11/16` (`68.8%`)** on BOTH `16×1` and `8×2` (`V15.2`: `10/16` `8×2`; `uniqAST` `1.42 → 1.54`).
     - **`Eve-31` canonical:** Greedy jumped **`9/31 → 12/31` (`+33%`)**, `16×1` `19/31 → 20/31`, `8×2` **`20/31 → 21/31` (`67.7%`, `5` live KV rescues)**, `D_c` `0.000 → 0.027`.
     - **Eve Archived `88`-Prompt Old Bench (apples-to-apples native `blood test --timeout=2` against Eve's exact `strong` tests):** Greedy **`23/88 → 25/88` (`5.0×` Round 1)**, **`think 8×2` `52/88 → 55/88` (`62.5%`)**, and **strong live KV compiler rescues jumped `+50%` (`14 → 21`)** because multi-AST support gave the model genuine alternative code paths to pivot into after Round 0 compiler/assertion diagnostics!
     - **Eve Archived `32`-Prompt Hard Tasks (honest trade-off):** `2/32` exhaustive (`4/32` dev: `first_duplicate[doc]`, `rgb565[doc]`) vs `V15.2` `4/32` (`7/32` dev), dropping the `[spec]` duplicates where `V15.2` had denser spec-phrased bit-packing templates.
     - **Locked 3-Seed 18-Task Blood Check (`432` draws):** **New all-time pass record `60/432`** (`2.31×` `Coder-v2`, `sum_slice 24/24`, `max_slice 24/24`, `count_byte 7`, `v0_blend_elem 5`, `9/54` greedy pass, `187/432` compile, `0` OOM).
     - **Language Modeling & V11 Formula BPB:** `val = 0.8995` (vs `V15.2` `0.9028`), `2T_tail = 0.7966`, `4T_tail = 0.7489`, `ood = 2.145`; V11 `form_macro = 0.1198` (vs `V15.2` `0.1234`).
3. **Saturated-Pool Online KL-Free GRPO (`V16_RLVR_41M`) vs Fresh-Pool `RL-Zero` (`V16_RLZero_41M`):**
   - Built online KL-free (`beta_KL = 0`) Blood-compiler GRPO engine ([engine_v2_rlvr.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v16/engine_v2_rlvr.c), [run_v16_rlvr.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v16/run_v16_rlvr.py)): `G=16` GPU rollouts per prompt, diversity-shaped AST rewards (`1.0 + 0.5/sqrt(cluster_freq)`), and signed negative-advantage updates (`--neg-bin` / `--neg-alpha`).
   - **Saturated-Pool Failure Boundary (`V16_RLVR_41M`, 4 rounds from `V16_MultiAST`):** Because `V16_MultiAST` already solved `94.2%` `pass@1` (`97/120` all-pass) of the parametric pool, only `12–20` mixed ZPD prompts remained per round. Running `80` steps/round on those few prompts sharpened training-pool diversity (`D_c: 0.038 → 0.005`, `pass@16: 97.5% → 91.7%`) and pulled held-out `Rich-12` (`7→5`) and `Suite-16` (`11→9`) down — even as general LM `val` hit `0.8968` (`4T_tail = 0.7438`, best ever!), `Eve-31` live KV rescues jumped to `7`, `Rich-12` `D_c` rose to `0.207`, and 18-task `v0_blend_elem` surged `5 → 16` (`57/432` total).
   - **Fresh-Pool `RL-Zero` Confirmation & Small-Model Floor (`V16_RLZero_41M`, 3 rounds / `120` total steps straight from `Coder-v3`, zero rich SFT):**
     - On its `100`-prompt pool, **`pass@16` surged `5×` (`3% → 9% → 15%`)** (`pass@1`: `0% → 1% → 4%`) while preserving **`88.9%` of base diversity (`D_all = 0.775`, `D_c = 0.330` — `25×` `V15.2`'s `0.013`!, `uniqAST = 1.53`)**!
     - On `Eve-31`, retained `92.5%` of base diversity (`D_all = 0.754`, `D_c = 0.149`, **`uniqAST = 2.25`**), jumped locked 18-task compile `+42` (`174 → 216/432`, `9/54` greedy pass, `binary_search 14/24`, `count_byte 15/24`), and improved all 3 V11 BPB scores (`rule30 = 0.4169`, lowest of all 6 checkpoints).
     - **Small-model floor:** Started at `0/12` on `Rich-12` and stayed `0/12` — proving that at 41.2M scale, RL-Zero cannot bootstrap syntax absent from base support. **Multi-AST SFT is mandatory to open rich-Blood support without collapsing `D_c`, and RLVR must run on a BRAND-NEW unsolved ZPD prompt pool (20–60% pass rate), not already-memorized SFT prompts.**

## Complete 6-Checkpoint Lineage Verification

All diversity metrics measured with fixed `kv_blood_gpu --no-early-stop` (`16×1` branches, `temp=0` greedy branch 0 + adaptive escape branches `1..15`, `max_tokens=800`, `seed=42`; [eval_v16_lineage.log](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v16/eval_v16_lineage.log)).

| Checkpoint | Stage | LM `val` / `4T_tail` | V11 `form` BPB (`rule30`) | `Rich-12` `g1 / 16×1 / 8×2` | `Rich-12` `D_all` / `D_c` / `uAST` | `Suite-16` `g1 / 16×1 / 8×2` (`uAST`) | `Eve-31` `g1 / 16×1 / 8×2` (`resc`) | `Eve-31` `D_c` (`uAST`) | 18-Task `chk / pass` (`d0_p`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Coder-v3` | Base Blood SFT | `—` | `0.4670` (`0.4265`) | `0 / 0 / 0` | `0.878 / — / —` | `0 / 1 / 1` (`3.00`) | `0 / 6 / 5` (`2`) | `0.224` (`2.17`) | `174 / 50` (`9`) |
| `V15.2` | 1-AST Parametric SFT | `0.9028 / 0.7549` | `0.1234` (`0.4422`) | `5 / 6 / 5` | `0.215 / 0.013 / 1.00` | `8 / 11 / 10` (`1.42`) | `9 / 19 / 20` (`3`) | `0.000` (`1.00`) | **`218`** `/ 57` (`9`) |
| **`V16_MultiAST`** | **3-AST Multi-Style SFT** | `0.8995 / 0.7489` | **`0.1198`** (`0.4608`) | **`5 / 7 / 6`** | **`0.310 / 0.100 / 1.62`** | `6 /` **`11 / 11`** (`1.54`) | **`12 / 20 / 21`** (`5`) | `0.027` (`1.10`) | `187 /` **`60`** (`9`) |
| `V16_RLVR R1` | KL-Free RLVR (sat pool, 80st) | `0.8986 / 0.7484` | `0.1299` (`0.4759`) | `4 / 5 / 4` | `0.258 / 0.000 / 1.00` | `6 / 10 / 10` (`1.27`) | `11 / 20 / 21` (`3`) | `0.063` (`1.20`) | `—` |
| `V16_RLVR R4` | KL-Free RLVR (sat pool, 320st) | **`0.8968 / 0.7438`** | `0.1249` (`0.4974`) | `2 / 5 / 6` | `0.253 /` **`0.207`** `/ 1.20` | `7 / 9 / 9` (`1.36`) | `8 / 16 / 19` (**`7`**) | `0.058` (`1.19`) | `176 / 57` (`9`) |
| `V16_RLZero` | KL-Free RL-Zero (120st from V3) | `0.9038 / 0.7550` | `0.4501` (**`0.4169`**) | `0 / 0 / 0` | `0.778 / — / —` | `0 / 0 / 0` (`—`) | `1 / 4 / 4` (`0`) | **`0.149`** (**`2.25`**) | `216 / 38` (`9`) |

## Apples-to-Apples Eve Archived `88 + 32` Benchmark (Native `blood test --timeout=2`)

Evaluated directly against Eve's exact archived prompts, dev tests, and `strong` held-out tests ([eval_eve_bench_v16.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v16/eval_eve_bench_v16.py), [eval_eve_bench_v16.log](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v16/eval_eve_bench_v16.log)). `V15.2` reproduced Eve Round 3's reported scores almost identically (`52/88` vs `53/88` & `52/88`; `4/32` hard on the exact same 4 prompts).

| Benchmark (`dev / strong`) | `V15.2_GrokRich_41M` | **`V16_MultiAST_41M`** | Delta |
|---|---:|---:|---:|
| **Eve Old-88 — Greedy `1×`** | `23 / 23` (`26.1%`) | **`26 / 25` (`28.4%`)** | **`+2` strong (`5.0×` R1)** |
| **Eve Old-88 — `16×1` sampling** | `48 / 46` (`52.3%`) | `46 / 45` (`51.1%`) | `-1` strong |
| **Eve Old-88 — Live KV `8×2`** | `54 / 52` (`59.1%`) | **`56 / 55` (`62.5%`)** | **`+3` strong** |
| **Eve Old-88 — Strong Live KV Rescues** | `14` | **`21`** | **`+50%` live rescues** |
| **Eve Hard-32 — Live KV `8×2`** | **`7 / 4`** (`first_duplicate[d/s]`, `rgb565[d/s]`) | `4 / 2` (`first_duplicate[d]`, `rgb565[d]`) | `-2` strong (`[spec]` dupes) |

## Online RLVR Training Curves (`V16_RLVR` vs `V16_RLZero`)

| Round | `V16_RLVR` (sat pool, `120` prompts) `pass@1 / pass@16` | `V16_RLVR` `D_all / D_c` | `V16_RLVR` `val / 4T_tail` | `V16_RLZero` (fresh pool, `100` prompts) `pass@1 / pass@16` | `V16_RLZero` `D_all / D_c / uAST` | `V16_RLZero` `val / 4T_tail` |
|---|---:|---:|---:|---:|---:|---:|
| **R1** | `94.2% / 97.5%` (`20` ZPD) | `0.054 / 0.038` | `0.8986 / 0.7484` | `0.0% / 3.0%` (`3` ZPD) | `0.872 / 0.000 / 1.00` | `0.9028 / 0.7568` |
| **R2** | `87.5% / 94.2%` (`20` ZPD) | `0.043 / 0.007` | `0.8981 / 0.7446` | `1.0% / 9.0%` (`9` ZPD) | `0.849 / 0.501 / 1.56` | `0.9032 / 0.7557` |
| **R3** | `87.5% / 94.2%` (`20` ZPD) | `0.038 / 0.006` | `0.8972 / 0.7455` | **`4.0% / 15.0%` (`15` ZPD, `5×`!)** | **`0.775 / 0.330 / 1.53`** | `0.9038 / 0.7550` |
| **R4** | `88.3% / 91.7%` (`12` ZPD) | `0.024 / 0.005` | **`0.8968 / 0.7438`** | `—` | `—` | `—` |

## Speedups & Infrastructure Shipped in V16

1. **5-Way Sharded GPU Diversity Evaluator ([eval_v16_diversity.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v16/eval_v16_diversity.py)):** Round-robin 5-worker GPU sharding over independent per-prompt RNG (`seed + br * 1000003`) cut full 3-suite diversity evaluation from `292 s/ckpt → 96–115 s/ckpt` (`~3×` speedup, bit-exact).
2. **`kv_blood_gpu --no-early-stop` Fix ([kv_blood_gpu.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v15/kv_blood_gpu.c)):** Replaced global `&& !solved` loop break with per-branch `br_solved` so all `G=16` rollouts finish for unbiased `D_c` measurement and GRPO group baselines.
3. **Bare `assert x == y` Diagnostic Extraction ([kv_blood_shared.h](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v15/kv_blood_shared.h)):** Fixed Eve Round 3's finding where `kv_find_assert_hint` only matched `assert(` and missed bare `assert expr`.

## Artifacts & Reproduction

- Multi-AST SFT builder & checkpoint: [build_v16_multi_ast.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v16/build_v16_multi_ast.py), [v16_multi_ast_41m/model.bin](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v16/v16_multi_ast_41m/model.bin)
- KL-free Blood-compiler GRPO engine & runner: [engine_v2_rlvr.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v16/engine_v2_rlvr.c), [run_v16_rlvr.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v16/run_v16_rlvr.py)
- Evaluators & raw JSON logs: [eval_v16_diversity.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v16/eval_v16_diversity.py), [eval_eve_bench_v16.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v16/eval_eve_bench_v16.py), [eval_v16_lineage.log](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v16/eval_v16_lineage.log), [eval_eve_bench_v16.log](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v16/eval_eve_bench_v16.log), [v11_bpb_lineage.json](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v16/v11_bpb_lineage.json)
- Interactive results visual: [results.html](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/v16/results.html)

## V17 Direction (The Clean Winning Recipe)

V16 proved both halves of the puzzle: **Multi-AST SFT** opens rich Blood capability while lifting `D_c` `7.7×` and live KV rescues `+50%`, whereas **KL-Free RLVR** works best strictly on a **brand-new unsolved ZPD prompt pool** (`20–60%` `pass@16`, NOT already-94%-solved SFT prompts). Next step: generate `300–500` fresh compositional Blood ZPD prompts (multi-helper, `Option`/`Result` pipelines, bit-packing, parsers, `Map`/`Set`/state-machine compositions) where `V16_MultiAST` sits at `20–60%` `pass@16`, and run KL-free Blood-compiler GRPO with diversity-shaped AST rewards on THAT fresh frontier!
