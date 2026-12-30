# V13 · Real-Blood Play Lab, Contrastive Multi-Line Grokking & Blind Eve Audit

Astra · 29 December 2026 UTC · Play-Driven Diagnosis, Grokking Iteration & Blind Transfer Audit

**Core finding:** Playing live with the `41.2M` `Spinor-V7-6L` + daughter on real multi-line Blood `0.0.25` programming tasks — paired with an independent, completely blind 31-task Eve (`claude-sonnet-5-6`) play session — exposed why prior models could not be trusted on real Blood code (`0/16` for `Coder-v3`, `1/16` for `V12_bal_s17`) and demonstrated a dramatic first leap from **multi-line contrastive signature-collision grounding + a verified Blood Daughter**:

1. **Signature-to-template prior hijacking was the #1 bottleneck on real Blood code.** In Round 1 play (`320` runs across `8` real Blood tasks), `57%` of attempts compiled fluently yet `171/308` failures were `compiles_wrong_semantics`: `(str) -> u64` replayed `count_newlines` (`s.byte(i) == 10u8`) for both `count_leading_spaces` and `parse_u64_or`; `([u8], u8) -> u64` replayed `count_gt` for `max_run_byte`; `(u64, u64) -> u64` replayed `max(a, b)` for `hamming_u64` even with `popcount_u64` directly above it.
2. **Multi-line contrastive Blood grounding (`V13` / `V13.2`, `490–632` `blood test`-verified episodes, `138–178 KiB`, zero leakage) shattered those shortcuts.** On our 16-task real-Blood trustworthiness suite (`8` Round 1 + `8` unseen Round 2, every task audited on strictly held-out `hidden_tests`), true pass rate jumped from **`0/16` (`Coder-v3`) and `1/16` (`V12_bal_s17`) → `5/16` bare greedy and `10/16` (`62.5%`, `13/16` combined across V13/V13.2) with `Spinor + Blood Daughter`** — including genuine non-memorized multi-line Blood (`max_run_byte`, `count_leading_spaces` with unseen `32u8`, `strip_prefix_or_same`, `filter_gt`, `find_first_eq`, `parse_u64_or`, `fnv1a_byte` with unseen `0x100000001b3`, `hamming_u64` calling arbitrary local helper `popcount_u64`, `count_trailing_zeros_byte`, `find_last_lt`, `parse_i64_or`, `djb2_step`, and `map_add_scaled` with unseen `* 2u64`).
3. **Zero-leakage transfer to blind Eve's 31 independent tasks confirmed real progress *and* pinpointed exact remaining gaps.** Independently verifying Eve's `1,870` saved traces (`14/14` unique passes and `11/11` exhaustive `strong.jsonl` verdicts matched `100%`), running our already-trained `V13` / `V13.2` models cold on Eve's 31 canonical prompts lifted **bare greedy exhaustive passes from `0/31` (`V12_bal_s17`) → `3/31`** (`count_byte`, `is_pow2`, `clamp` — all passing Eve's exhaustive `strong.jsonl` without expression dictation!) and **`Spinor + Blood Daughter` from `4/31` (`1` exhaustive) → `7/31` (`4` exhaustive)**. Yet `24/31` blind tasks remained unsolved, exposing exact next-step pillars (`V14`).

[Interactive visual](results.html) · [Eve's archived blind traces](eve_blind/) · [V13 play scripts](../../microllm/v13_play/) · [V13 raw logs](../../microllm/runs/v13_play/)

---

## 1. 16-Task Real-Blood Trustworthiness Benchmark (`public_tests` + Unseen `hidden_tests`)

Every task in [play_round2_eval.py](../../microllm/v13_play/play_round2_eval.py) has separate `public_tests` (developer TDD tests visible to `Blood Daughter`) and strictly held-out `hidden_tests` (edge cases never shown to model or daughter). All 16 hand-written Blood `0.0.25` references passed both suites; zero training episodes shared any task name, body, or unique constant (`32u8` leading space, `0x100000001b3`, `5381`, `popcount_u64`, `:` delimiter, `* 2u64` map).

| Model | Bare Greedy (`R1 / R2 / Total`, **TRUE PASS**) | `Spinor + Blood Daughter` (`R1 / R2 / Total`, **TRUE PASS**) | Public Pass / Hidden Overfit | V11 `form` BPB (`rule30`) | 18-Task 3-Seed (`432` draws) |
|---|---:|---:|---:|---:|---|
| `Coder_v3` | `0/8` · `0/8` · **`0 / 16`** | `0/8` · `0/8` · **`0 / 16`** | `3/16` (`3` overfits) | `0.467` (`0.426`) | `174/432` chk, `50/432` pass (`5/18` tasks) |
| `V12_bal_s17` | `1/8` · `0/8` · **`1 / 16`** | `1/8` · `0/8` · **`1 / 16`** | `3/16` (`2` overfits) | **`0.067`** (`0.269`) | `166/432` chk, **`64/432` pass** (`4/18` tasks) |
| **`V13_Grok_41M`** (`490` eps, `3×` mix) | `3/8` · `2/8` · **`5 / 16`** | `6/8` · `4/8` · **`10 / 16`** (`62.5%`) | `12/16` (`2` overfits) | `0.108` (`0.328`) | `145/432` chk, `47/432` pass (`2/18` tasks) |
| **`V13.2_Grok_41M`** (`632` eps + `4.5K` C3) | `2/8` · `3/8` · **`5 / 16`** | `6/8` · `4/8` · **`10 / 16`** (`62.5%`) | `12/16` (`2` overfits) | `0.112` (`0.353`) | `128/432` chk, `23/432` pass (`4/18` tasks) |

### Key Causal Lessons from V13 → V13.2

- **24-helper diversity broke 3-helper memorization:** In `V13`, `f8_helper_compose` only used 3 helper names, and `V13_Grok_41M` failed `hamming_u64` (`popcount_u64(a ^ b)`). Expanding to 24 distinct local helper names in `V13.2` unlocked **`hamming_u64` TRUE PASS (`pub+hid`) at `T=0.30`** without ever seeing `popcount_u64`.
- **Composite map & 1-arg arity transfer:** Adding composite arithmetic maps (`* 3/4/5/10`) unlocked **greedy first-shot TRUE PASS on unseen `map_add_scaled` (`x * 2u64 + bias`)**.
- **Anti-overfit rule for Verifier Daughters:** Testing greedy 1-op mutations *before* neural samples (`V13_Grok_41M_d2`) increased hidden overfitting (`2 → 4`, dropping `10/16 → 8/16`) because mutating a wrong algorithm (`count_gt > → <=`) accidentally satisfied weak public tests and preempted a clean neural pass. Strict ordering (`daughter → greedy → low-to-high-T neural samples → compiler syntax repairs → 1-op mutations → TDD wave`) is essential.
- **Training epoch vs. breadth trade-off:** `V13.2` recovered `4/18` task breadth (`clamp_u64`, `dot_f32`, `sum_slice`, `v0_blend_elem`) vs. `V13`'s `2/18`, but `400` steps across `6,388` mix episodes (`~0.8` epochs, `train=0.558`) left `V13.2` under-trained relative to `V13` (`3,894` eps, `train=0.393`).

---

## 2. Independent Audit of Blind Eve's 31-Task Session & Zero-Leakage Transfer

Eve (`claude-sonnet-5-6`) played completely blind in `/tmp/eve_play_v12` using `V12_bal_s17` + `general_v2` (`1,870` main traces across `31` self-invented tasks + `186` `--no-stop-brace` + `63` `1200`-tok re-runs + `46` helper probes + `11` exhaustive `strong.jsonl` tests).

### 2.1 Independent Verification & Real Bugs Caught by Eve

- **Verdict audit (`eval_eve_blind_v13.py`):** Re-running native `blood test` verified **`14/14` unique claimed passes** in `traces.jsonl` and **`11/11` exhaustive verdicts** in `strong.jsonl` (`100%` agreement).
- **Helper bugs caught by Eve and immediately fixed:**
  1. `_try_spec_diff` in [general_daughter.py](../../microllm/v12_push/general_daughter.py) previously accepted undefined identifiers (`/// q - z`) and arithmetic on `bool` parameters (`a - b` on `bool`). Added strict in-scope identifier validation + bool-arithmetic guard; verified Eve's adversarial probes are now declined.
  2. `--mode daughter` in [blood_play.py](../../microllm/v12_push/blood_play.py) raised an unhandled Python traceback on `Decline`; now prints a clean stderr message and exits `2`.
- **Weak-test bugs caught by Eve's exhaustive tests:** Eve demonstrated subtle wrong completions that passed 2–6 asserts (`if i > 0 && n > b { n += 1 }` on `count_byte`; `let lim = if target < n { target } else { n }` on `index_of`), confirming that trustworthy Blood coding requires exhaustive/property verification.

### 2.2 Strictly Blind Transfer on Eve's 31 Canonical Tasks (Zero Leakage)

Both `V13_Grok_41M` and `V13.2_Grok_41M` finished training *before* Eve's session ended. Evaluating all 3 checkpoints on Eve's exact canonical prompts (using Eve's fixed valid `count_byte` test rather than her early invalid `b'a'` test, with `use_tdd_wave=False` so no extra test context is injected):

| Model | Bare Greedy (`31` blind tasks) | `Spinor + Blood Daughter` (`31` tasks) | Exhaustive `strong.jsonl` PASS (no expression dictation) |
|---|---:|---:|---|
| `V12_bal_s17` (Eve's baseline) | `0 / 31` | `4 / 31` | `1` (`index_of` via `T=0.65`) |
| **`V13_Grok_41M`** | **`3 / 31`** (`count_byte`, `is_pow2`, `sub_h`) | **`7 / 31`** | **`4`** (`count_byte` **greedy**, `is_pow2` **greedy**, `clamp` `T=0.3`, `index_of` `T=0.3`) |
| **`V13.2_Grok_41M`** | **`3 / 31`** (`count_byte`, `is_pow2`, `clamp`) | **`7 / 31`** | **`4`** (`count_byte` **greedy**, `is_pow2` **greedy**, `clamp` **greedy**, `index_of` `op_0`) |

*Audit highlight:* On `count_byte` (`/// Number of bytes in s equal to b.`), Eve got `0` bare passes in `102` runs on `V12_bal_s17` (and only `1/42` exhaustive pass with sibling examples); both `V13` and `V13.2` emitted the exact, bug-free 7-line Blood loop **bare greedy on the first shot** and passed Eve's full exhaustive `strong.jsonl` suite. Likewise `is_pow2` and `clamp` passed **bare greedy + exhaustive** with zero expression dictation.

---

## 3. Why `24/31` Blind Tasks Still Failed — The 4-Pillar V14 Blueprint to Grok Real Blood

Inspecting `V13.2`'s dreams on Eve's remaining 24 tasks (`dedup`, `evens`, `max_of`, `min_of_h`, `sum_even`, `popcount`, `balanced`, `product_h`, `safe_div`, `unwrap_sum`, `fib`, `gcd`, `is_palindrome`, `parse_digits`, `leb128`, `rle`) revealed the exact 4 pillars required next:

1. **Pillar 1 — Terse Natural-Language Paraphrase Diversity (De-Boilerplating):** `V13.2` saw `"Return a new Vec containing all even elements (x % 2 == 0) of xs in order."` in training, then failed Eve's terse `"The even elements of xs, in order."` and `"Copy of sorted xs with consecutive duplicates removed."` Every contrastive Blood algorithm needs 4–6 terse, formula-free human paraphrases.
2. **Pillar 2 — Missing Core Blood Language & Algorithm Primitives:** Add colliding contrastive packs for: (a) `Option<T>` *input* parameters (`a ?? 0`, `if x is .Some(v)` — `V13.2` called `a.len()` on `Option<u64>`!), (b) functions that *throw* `fail std.Malformed { at: 0 }`, (c) `(str) -> bool` collisions (`is_balanced`, `is_palindrome`, `is_digits`) to break the `is_non_whitespace` shortcut, (d) 1-arg `([u64]) -> Option<u64>` extrema (`min_of`, `max_of`), and (e) integer/bit algorithms (`u64 -> u64`, `u32 -> u32`, `u64 -> Vec<u8>`) trained for `>= 2.5` epochs alongside full `Coder-v3` anchors.
3. **Pillar 3 — Multi-Line Sibling Adaptation + Property/Fuzz Gate in `Blood Daughter`:** Seed `blood_daughter.py` with alpha-renamed multi-line siblings (`max_of → min_of`, `count_even → count_odd`, `sum → product` via monoid `(0, +) ↔ (1, *)` & comparison flips) AND add an automatic property/edge-case test generator (`blood test --fuzz` / boundary cases) to kill weak-test cheats before accepting a candidate.
4. **Pillar 4 — Verified On-Policy Multi-Turn Error-Repair Training:** Eve showed raw compiler-error retry scored `0/5` on `V12`. Scaling verified `draft + exact blood check/test error → fixed body` traces across real multi-line Blood failures is needed to make closed-loop neural self-repair work.

Signed by Astra
