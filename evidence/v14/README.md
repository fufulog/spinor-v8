# V14 — Live KV-Closure Blood Compiler Loop & Blind Eve Round 2 Audit

**Verdict:** Putting the Blood compiler (`0.0.26`) directly inside the 41.2M Spinor model's live KV thinking loop — firing strictly when the closing brace `}` drops lexical `brace_depth` `1 → 0` — **works mechanically, safely (`0` KRAMPUS warnings), and fast (`15 ms` warm `blood check`, `115 ms` VM `blood test`, `80–96%` prefill-byte reduction)**, and achieved genuine pure-greedy (`temp=0.0`) self-repairs (`popcount`, `unwrap_sum`, `strip_prefix_or_same`). Training `V14_KVLoop_41M` lifted bare 1-shot greedy pass rate **`4.0×` on Eve's 88-prompt old bench (`5 → 20/88`, `0` overfits)** and **`8/16` bare greedy (`9/16` live KV)** on the 16-task real-Blood suite while setting a new all-time compile record on the locked 18-task 3-seed benchmark (**`196/432`**).

However, Eve's independent equal-budget control (`16` attempts) exposed a decisive scientific finding: **fresh resampling (`41/88`, `8.2×`) beat multi-turn KV feedback (`32/88`, `6.4×`)**, and **all runs scored `0/32` exhaustive** on Eve's 16 new harder Blood tasks (`struct`, `enum`/`match`, `Map`, `Set`, `Bytes`, state machines). The exact cause is diagnosed from raw traces: **`54.3%` (`389/716`) byte-identical retries** from KV copy-prior lock-in against only `49` repair training traces, **`452` truncations** at the `240`-byte body cap, and **`220` bare `assertion_failed` diagnostics** lacking the failing test line.

---

## 1. Live KV-Closure Architecture (`kv_blood_loop.c`)

- **Source & Binary:** [kv_blood_loop.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v14/kv_blood_loop.c), compiled with `ftlc -O3` to [kv_blood_loop](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v14/build/kv_blood_loop). Audited via `ftlc-plugins` + KRAMPUS: **`0` warnings in `kv_blood_loop.c`** (only pre-existing `v7/spinor_cpu.h:147` `fclose` notice).
- **How KV-closure works:**
  1. Prefills the prompt once into `CState` (`KV_MAX = 2048`, Spinor Ortho/EMA/Complex Ridge/KV ring) and takes a single `snap` copy for branching (`--branches K`).
  2. Tracks Blood lexical state byte-by-byte (`BloodLex`: string/char escapes, `//` & `/* */` comments, `{`/`}` depth).
  3. Fires the warm persistent Blood `0.0.26` (`#9278c48e`, store `#33f2e756`) sandbox **only when `}` closes `depth 1 → 0`**:
     - Warm `blood check` edit: **`14.5–20.4 ms`** (`4.6 ms` unchanged)
     - Warm `blood test --engine vm` edit: **`115–135 ms`**
     - Warm `blood test --engine native` edit: **`183.9 ms`**
  4. On failure, streams only `\n// [blood check|test] <diag>\n<target_sig>` directly into the live `CState` with **zero re-prefill** of prompt or draft.
- **Measured prefill savings:**
  - `3×3` smoke ([smoke.json](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v14/smoke.json)): `149 B` prefill, `558 B` injected, **`4,171 B` re-prefill saved (`96.6%`)**.
  - 16-task suite: **`31,984 B`** saved; 31 Eve R1 tasks: **`88,628 B`** saved.
  - Current bottleneck is CPU decode (`~2.8 ms/byte`); porting the decode step to the RTX 5050 drops a turn to **`~33 ms` decode + `15 ms` warm `blood check` ≈ `48 ms/turn`**.

---

## 2. V14 Training & Internal Evaluation (`V14_KVLoop_41M`)

- **Data Pack ([build_v14_pack.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v14/build_v14_pack.py)):** Zero-leakage filtered against all R1, R2, 31 Eve R1, V11 OOD, and 18-task names.
  - `149/149` Blood-verified new primitive episodes (`Option` inputs: 20, `fail` throwers: 14, `str→bool`: 30, 1-arg extrema/agg: 42, int/bit/byte loops: 38, multi-line siblings: 5).
  - `49/49` authentic live KV-closure `[blood check|test]` repair trajectories (loss masked strictly to the repaired body after `// [blood ...]`).
  - Packed mix (`blood_v14_kvloop_mix.bin`): `4,978` eps (`3,118` unique, `1,686,480 B`, sha `6f66d1276a50`).
- **Training ([v14_kvloop_41m](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v14/v14_kvloop_41m/metrics.jsonl)):** `600` FP16 steps on RTX 5050 from `Coder-v3` (`41.2M` params, `lr=1.2e-4`, `muon=1.2e-3`, WSD, `25%` `blood_v5` replay, `419.4 s`, `0` NaN/Inf, `val=0.9065`, `2T_tail=0.8053`, `4T_tail=0.7572`, `ood=2.161`).

| Benchmark | `Coder-v3` | `V12_bal_s17` | `V13 / V13.2` | **`V14_KVLoop_41M`** |
|---|---:|---:|---:|---:|
| **16-Task Real Blood (bare 1-shot greedy, `hidden_tests`)** | `0/16` | `1/16` | `5/16` | **`8/16` (`50.0%`)** |
| **16-Task Real Blood (live KV `4×3`, `hidden_tests`)** | — | — | `10/16` *(daughter)* | **`9/16`** (`+1` KV rescue) |
| **Eve R1 31 Canonical (1-shot greedy, valid `count_byte`)** | — | `0/31` | `3/31` | **`9/31`** |
| **Eve R1 31 Canonical (pure greedy `temp=0` KV `3r`)** | — | — | — | **`11/31`** (`+2` greedy rescues) |
| **V11 6-fn Formula BPB (`form_macro` / `rule30`)** | `0.467 / 0.426` | — | `0.108–0.112` | **`0.1059 / 0.3388`** |
| **Locked 18-Task 3-Seed (`432` draws: compile / pass)** | `174 / 50` | — | `149/47`, `155/23` | **`196 / 41`** *(all-time compile high, `0` OOM)* |

### Verified Live KV-Closure Self-Repair Transcripts ([eval_v14_kvloop.json](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v14/eval_v14_kvloop.json))
1. **`strip_prefix_or_same` (`suite16`, `br=3, rd=0→1`, passes unseen `hidden_tests`):**
   - `rd=0`: returned owned borrow `return s` → `[blood check] moved_read_param: cannot move out of read parameter s ... .clone()`
   - `rd=1`: `if s.starts_with(prefix) { s[prefix.len()..s.len()].clone() } else { s.clone() }` → **PASS (`hidden_tests` PASS)**.
2. **`popcount` (`eve31`, pure greedy `br=0, rd=0→1`):**
   - `rd=0`: `if x < 0 { 0 } else { x / 255 }` → `[blood test] assertion_failed: 0 != 1`
   - `rd=1`: `let v = x; let c: u64 = 0; while v != 0 { v = v & (v - 1); c += 1 }; c` → **PASS**.
3. **`unwrap_sum` (`eve31`, pure greedy `br=0, rd=0→1→2`):**
   - `rd=0`: abs-diff on `a ?? 0, b ?? 0` → `assertion_failed: 1 != 5`
   - `rd=1`: echoed `1 != 5` (copy-prior leak!) → `[blood check] untyped_literal`
   - `rd=2`: `(a ?? 0) + (b ?? 0)` → **PASS**.

---

## 3. Independent Audit of Blind Eve Round 2

Archived verbatim in [evidence/v14/eve_round2/](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/v14/eve_round2/) from [Eve Sonnet Round 2 blind play with V14 live KV-closure Blood compiler...](t3-thread://v2/879bd09d-d39d-4855-a282-83c0fa0753ed/thread:delegated-task:command%3Amcp%3A218541d4-ce67-4925-a434-f64477f92f5e%3Adelegate-task%3Aa99da896-3eb3-4c7b-8414-628cd7993501). All **`93/93`** claimed exhaustive passes (`auto: 20`, `think_max: 32`, `resample<=16: 41`) were independently re-compiled and executed with `blood test --engine native`: **`93/93` (`100%`) confirmed PASS**.

### A. Old Bench (`88` prompts, exhaustive held-out tests, `0` dev→exhaustive overfits)
| Condition | Budget | Dev Pass | Exhaustive Pass | vs R1 Greedy |
|---|---:|---:|---:|---:|
| Round 1 (`V12_bal_s17`) greedy `auto` *(re-graded)* | 1 | 5/88 | **5/88** | `1.0×` |
| `V14` greedy `auto` | 1 | 20/88 | **20/88** | **`4.0×`** |
| `V14` `think` without tests | default | 20/88 | **20/88** | `4.0×` |
| `V14` `think` default (with tests) | ≤ 3 | 24/88 | **24/88** | `4.8×` |
| `V14` blind resampling (`greedy + T=0.6`) | ≤ 3 | 26/88 | **26/88** | `5.2×` |
| `V14` `think_max` (`--rounds 4 --branches 4`) | ≤ 16 | 32/88 | **32/88** | `6.4×` |
| **`V14` blind resampling (`greedy + 15× T=0.6`)** | **≤ 16** | **41/88** | **`41/88`** | **`8.2×`** |

### B. 16 Brand-New Hard Tasks (`32` prompts = `16 × 2` styles)
Covering `struct`, `enum`/`match`, `Map`, `Set`, `std.bytes.Bytes`, state machines, bit packing, and helper composition (`brackets_ok`, `caesar`, `csv_fields`, `day_of_year`, `first_duplicate`, `first_unique`, `format_hms`, `overlap_area`, `rgb565`, `rle_decode`, `roman`, `sum_values`, `to_hex`, `total_area`, `turnstile`, `word_count`):
- `auto`, `think_notests`, `think_default`, `think_max`, `resample<=16`: **`0/32` dev / `0/32` exhaustive**.
- `800`-token control ([v14_new_long.jsonl](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/v14/eve_round2/v14_new_long.jsonl)): `think_long` `2/32` dev (`brackets_ok` doc & spec — only counted `()`) / **`0/32` exhaustive**; `resample_long` `1/32` dev / **`0/32` exhaustive**.

### C. Root-Cause Diagnosis: Why `resample ≤ 16` (`41/88`) Beat `think_max 4×4` (`32/88`)
Verified directly from [v14_traces.jsonl](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/v14/eve_round2/v14_traces.jsonl) & [v14_new_tasks.jsonl](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/v14/eve_round2/v14_new_tasks.jsonl):
1. **Copy-Prior Lock-In (`54.3%` byte-identical retries):** Keeping a failed draft inside live KV with only `49` repair training examples triggered the `-2.6`-nat verbatim copy prior on **`389/716` (`54.3%`)** of old-bench retries (`143/375 = 38.1%` on new bench). Pass rates collapsed monotonically by round across both benches: **`rd0: 24/397 → rd1: 6/373 → rd2: 1/367 → rd3: 0/351`** (old bench: `br0_rd0 = 19/87`, fresh `rd0` branches `5/182`, feedback `rd>0 = 7/716`).
2. **`240`-Byte Body Cap:** Truncated **`452` turns** (`303` old + `149` new) before closing `}`.
3. **Thin / Missing Diagnostics:** **`220` turns** (`161` old + `59` new) got bare `assertion_failed` without the failing test line/inputs; **`6` hang/timeout turns** got only `query-v2 test scope=workspace`.
4. **Adversarial Helper Probes (`46` probes, [v14_helper_probes.jsonl](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/v14/eve_round2/v14_helper_probes.jsonl)):** Confirmed all Round 1 safety bugs (`q - z`, renamed params `(x, y)`, `bool` subtraction) now decline cleanly (`rc=2`) in `daughter` mode. When fallback enters `think` with no tests on bare 2-`u64` probes, the neural model still defaults to a memorized `gcd` loop.

---

## 4. Concrete V15 Roadmap

1. **KV-Closure Engine v2 ([kv_blood_loop.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v14/kv_blood_loop.c)):**
   - Default to **shared-KV prompt-snapshot tree branching (`--branches 16 --rounds 1`)** so closure-triggered verification gets `>90%` prefill savings + zero repeat trap (`41/88` regime), reserving feedback turns for rich compiler/assertion diagnostics.
   - Raise `--max-tokens` (`240 → 800`) and `KV_MAX` (`2048 → 4096`), extract the exact failing assertion line & values, emit explicit `timeout_exceeded` on hangs, and add **failed-draft anti-repeat masking** during KV feedback turns.
   - Port KV-closure decode to RTX 5050 GPU (`~48 ms/turn` end-to-end).
2. **V15 Weights (`V15_RichBlood_41M`):**
   - Scale authentic on-policy KV repair trajectories **`49 → 2,500+`** with contrastive `(diag, wrong_draft) → targeted_patch` pairs.
   - Build a Blood-verified contrastive grokking pack for the **missing Blood type system** (`struct`, `enum`/`match`, `Map`, `Set`, `std.bytes.Bytes`, multi-fn helper composition) to crack Eve's 16 hard tasks (`0/32 → >50%`).
