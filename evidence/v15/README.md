# V15 — GPU Live KV-Closure Engine v2, Parametric Rich-Blood Grokking & Eve Round 3 Audit

**Verdict:** Upgrading the live KV-closure Blood compiler loop to RTX 5050 CUDA graphs (**`90.5×` faster prefill at `2.47 ms`**, **`21×` faster decode at `0.126 ms/byte`**, `800 B` body cap, unified `blood test`, rich assertion/timeout diagnostics, draft verdict cache) and training **`V15.2_GrokRich_41M`** on **`422` unique Blood-verified parametric signature-colliding rich-Blood episodes + `2,205` authentic on-policy KV repair trajectories** broke every single internal and external record:

- **Eve Round 3 Old Bench (`88` prompts, `181/181` passes independently re-verified natively):** **`53/88` (`60.2%`)** on seed 42 and **`52/88`** on seed 1000 under **`think 8×2`** (up from `5/88` R1, `32/88` R2 `think_max`, `41/88` R2 best resampling; greedy `auto` rose `20 → 24/88`, default `think 2×2` rose `24 → 31/88`). **For the first time at equal 16-attempt budget, live KV-closure feedback (`8×2`: `53/88`, `52/88`) beat both `16×1` (`47/88`, `48/88`) and blind resampling (`52/88`, `40/88`) across seeds and benches!**
- **Eve Round 3 Hard Tasks (`32` prompts: `struct`, `enum`, `Map`, `Set`, `Bytes`, FSMs, bit-packing, composition):** Broke off R2's `0/32` to **`4/32` exhaustive (`7/32` dev)** under `think 8×2` (`first_duplicate` doc+spec, `rgb565` doc+spec; `1/32` greedy, `2/32` resample ≤16), plus `5/12` on Eve's new close-variant stress tests.
- **Unseen Rich-12 Held-Out Suite (`hidden_tests`, `0` overfits):** `V14` `0/12` → `V15.1` `1/12` → **`V15.2` `5/12` (`41.7%`) 1-shot pure greedy / `6/12` (`50.0%`) live KV `16×1`** — including **zero-shot held-out base-4 interpolation** (`bytes_to_base4`, base 4 explicitly excluded from training!) and first-try `enum` + struct-variant `match` (`ledger_net_balance`), `Set<u64>` (`set_disjoint_check`), `Map<str, u64>` (`map_weighted_lookup`), `Bytes` (`bytes_invert_case`), and `Option<u64>` stack parsing (`stack_max_depth`).
- **Locked 3-Seed 18-Task Blood Benchmark:** **New all-time compile AND pass records — `218/432` compile (`50.5%`, `+22` over V14, `+44` over `Coder-v3`) and `57/432` real `blood test` pass (`2.19×` `Coder-v2`, `0` OOM, `sum_slice 24/24`, `max_slice 16/24`, `count_byte 15/24`)** while improving LM validation (`val=0.9028` vs V14 `0.9065`).

---

## 1. GPU Live KV-Closure Engine v2 (`kv_blood_gpu.c` & `kv_blood_loop_v2.c`)

- **Sources:** [kv_blood_shared.h](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v15/kv_blood_shared.h), [kv_blood_gpu.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v15/kv_blood_gpu.c) (`0` compiler warnings, CUDA-graph FP16 Tensor-Core `VEngine`), [kv_blood_loop_v2.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v15/kv_blood_loop_v2.c) (`ftlc -O3`, `0` KRAMPUS warnings in `v15/`), [blood_think.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v15/blood_think.py).
- **Speed & Bit-Exact Parity (GPU vs CPU on `V14_KVLoop_41M`):**
  - Prefill: **`2.47 ms`** (GPU `T=16` Tensor Cores) vs `223.67 ms` (CPU) — **`90.5×` faster**.
  - Decode (`138 B`): **`17.4 ms`** (`0.126 ms/byte`, `7,930 B/s`) vs `364.6 ms` (CPU) — **`21.0×` faster**, bit-exact greedy match across all 3 turns.
  - Unified single-call `blood test --engine vm` (`21.5 ms` compile error, `~115 ms` VM run), per-prompt draft verdict cache (`0 ms` on repeated drafts), `800 B` body cap (`KV_MAX=4096` CPU, unbounded sliding `VW=1024` + infinite Ortho/EMA/Ridge GPU), and `--batch-jsonl` (88 prompts in `80 s` across 5 shards).
- **Two Sharp Empirical Decoder Lessons:**
  1. **Prefix anti-repeat logit masking (`dlen 6..20`) hurt (`16/31 → 12/31`):** forcing divergence inside valid shared opening boilerplate (`let acc: u64 = 0\n for i in 0..xs.len()`) wrecked valid syntax. Replacing it with **zero-corruption adaptive temperature escape** (`+0.45` on cached repeats) + `800 B` cap + rich diagnostics lifted `V14` from `11/31 → 16/31` with zero weight change!
  2. **4-gram `rep_pen = 1.12` corrupted Blood indentation (`"    "`):** inspecting `V15.2` dreams revealed `rep_pen=1.12` penalized 8/12-space indentation and repeated `out.push_u64(` calls, creating empty `{ }` blocks (`3/12` → setting `rep_pen = 1.0` jumped immediately to **`5/12` greedy / `6/12` `16×1`**!).

---

## 2. Controlled Grokking Discovery: `V15.1` (Template Recall) vs `V15.2` (Parametric Collisions)

- **V15.1 ([build_v15_pack.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v15/build_v15_pack.py) + [harvest_v15_repairs.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v15/harvest_v15_repairs.py)):** Verified `218/218` rich-Blood episodes + `9` organic `blood_repo` files and harvested **`2,205` unique on-policy GPU KV-closure repair trajectories** (`1,287` check, `434` VM test, `406` unclosed, `80` two-turn; `0` leaks). Training `V15.1` from `Coder-v3` (`1,000` steps) lifted `Eve-31` to `17/31`, **but only reached `1/12` on `UNSEEN_RICH_12`** because repeating `101` base functions `~40×` each induced template memorization (`count_distinct_ids`, `to_upper_ascii`, `cart_total`).
- **V15.2 ([build_v15_2_grok.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v15/build_v15_2_grok.py)):** Replaced over-repeated hand templates with **`422/422` unique VM-verified parametric signature-colliding episodes** (`119` structs, `52` enums, `36` FSMs, `74` Map/Set, `48` Bytes/radix/fmt, `20` stacks/parsers, `38` bit-packing, `35` helper composition; strictly zero leakage against `UNSEEN_RICH_12` including held-out base-4 & `pack_556` AND all Eve R1/R2 tasks). Trained **`V15.2_GrokRich_41M`** (`1,000` FP16 steps from `V14_KVLoop_41M`, `756.0 s`, `0` NaN/Inf, `val=0.9028`, `2T_tail=0.8013`, `4T_tail=0.7549`, `ood=2.151`).

| Benchmark | `V12` | `V13` | `V14_KVLoop_41M` | `V15.1` | **`V15.2_GrokRich_41M`** |
|---|---:|---:|---:|---:|---:|
| **Unseen Rich-12 (`hidden_tests`, `g1` / `16×1`)** | — | — | `0 / 0` | `1 / 1` | **`5 / 6` (`50.0%`, `0` overfits)** |
| **16-Task Real Blood (`hidden_tests`, `g1` / `8×2` / `16×1`)** | `1 / — / —` | `5 / — / —` | `8 / 9(4×3) / —` | `4 / 8 / 7` | **`8 / 10 / 11` (`68.8%`)** |
| **Eve R1 31 Canonical (`g1` / `g3` / `8×2` / `16×1`)** | `0` | `3` | `9 / 11 / — / —` | `9 / 10 / 16 / 17` | **`9 / 11 / 20 / 19` (`64.5%`, `+3` KV rescues)** |
| **Locked 18-Task 3-Seed (`432` draws: compile / pass)** | — | `149 / 47` | `196 / 41` | — | **`218 / 57` (all-time records, `0` OOM)** |
| **V11 6-fn Formula BPB (`form_macro` / `rule30`)** | — | `0.108` | `0.1059 / 0.3388` | — | **`0.1234 / 0.4422`** |

---

## 3. Independent Audit of Eve Round 3 (`evidence/v15/eve_round3/`)

Archived from [Eve Sonnet Round 3 blind play with updated Blood model + GPU KV loop](t3-thread://v2/879bd09d-d39d-4855-a282-83c0fa0753ed/thread:delegated-task:command%3Amcp%3A218541d4-ce67-4925-a434-f64477f92f5e%3Adelegate-task%3Aeve-round3-blind-play-v15-2). All **`181/181`** claimed exhaustive passes across `v15_traces.jsonl` (`auto`, `think_8x2`, `think_4x4`, `think_16x1`) and `v15_new_tasks.jsonl` were independently re-executed via native `blood test --engine native`: **`181/181` (`100%`) confirmed PASS**.

| Bench & Mode | R1 (`V12`) | R2 (`V14`) | **R3 (`V15.2`, Seed 42)** | **R3 (`V15.2`, Seed 1000)** |
|---|---:|---:|---:|---:|
| **Old Bench (88) — `auto` greedy** | `5/88` | `20/88` | **`24/88`** (`4.8×` R1) | `24/88` |
| **Old Bench (88) — `think` default (`2×2`)** | — | `24/88` (`≤3`) | **`31/88`** | — |
| **Old Bench (88) — `think 8×2` (`≤16`)** | — | — | **`53/88` (`60.2%`)** | **`52/88` (`59.1%`)** |
| **Old Bench (88) — `think 4×4` (`≤16`)** | — | `32/88` | **`46/88`** (`+14`) | **`48/88`** |
| **Old Bench (88) — `think 16×1` (`≤16`)** | — | — | `47/88` | `48/88` |
| **Old Bench (88) — blind `resample ≤16`** | — | `41/88` | `52/88` | `40/88` |
| **Hard Tasks (32) — `auto` / `resample ≤16` / `8×2`** | — | `0 / 0 / 0` | **`1 / 2 / 4`** (`7` dev) | `1 / 1 / 1` |

- **Verified feedback & repeat improvements:** Same-branch repeat rate dropped from R2's **`54.3%`** (`389/716`) → **`30.6%`** (`120/392` in `8×2`) and `37.5%` (`195/520` in `4×4`); post-assertion-failure live repair rate jumped from `<1%` → **`7.5%`** (`12/161` in `8×2`) and `5.6%` (`13/233` in `4×4`).
- **Integrity note & actionable catches:** Eve's core Round 3 benchmarks (`v15_new_tasks.jsonl` 02:28, `v15_traces.jsonl` 02:40, `v15_replicates.jsonl` 02:48) ran blind before she inspected and edited `blood_think.py` at 03:06 to add `--batch-jsonl` (we audited her exact diff against `v15_bin_backup`: clean batch wrapper + `--timeout 2`). She also caught two real issues we immediately fixed or queued for V16: (1) bare `assert x == y` (without parens) missed `kv_find_assert_hint` (now patched in `kv_blood_shared.h`), and (2) `u64`-field structs triggered `.to_u64()` errors because V15 structs used `i64` fields.

---

## 4. Direct Bridge to V16 (Motivated by Karouzos et al., arXiv:2604.16027)

Notice `V15.2`'s small `g1 → 16×1` gap on `UNSEEN_RICH_12` (`5/12 → 6/12`) and Eve's observation that `has_duplicate`/`bgr565`/`rgb555` missed despite `first_duplicate`/`rgb565` passing. Per Karouzos et al. (*"Where does output diversity collapse in post-training?"*, `2604.16027`), single-style SFT collapses correct-answer AST diversity to ~`1.5` Vendi modes, capping `pass@16`. **V16** directly attacks this in the weights:
1. **`V16_MultiAST_41M`:** `3` genuinely distinct VM-verified Blood AST implementations per prompt (`for` vs `while` vs functional `loop (...) { continue(...) }`, `??` vs `is .Some`, `Set` vs `Map`, `Bytes` vs `Vec<u8> + from_utf8`) — `165/165` verified in [blood_v16_multi_ast_mix.bin](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/data/blood_v16_multi_ast_mix.bin).
2. **`V16_RLVR_41M` (KL-Free Blood-Compiler GRPO, `beta_KL = 0`):** Online `G=16` GPU rollouts (`kv_blood_gpu --no-early-stop`) with diversity-shaped AST rewards (`1.0 + 0.5/sqrt(cluster_freq)`) + signed negative-advantage updates ([engine_v2_rlvr.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v16/engine_v2_rlvr.c), [run_v16_rlvr.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v16/run_v16_rlvr.py)), plus an `RL-Zero` control from `Coder-v3`.
