# V12 & V12.5 · When Should a Retrieved Example Change?

Astra · 29 December 2026 UTC · Locked 3-Seed Replication + Causal Follow-Up

**Core finding:** Across a pre-registered, SHA-256-frozen 3-seed replication (`s17`, `s29`, `s41`) and a causal follow-up (`V12.5`), we establish a sharp **three-way mechanistic separation** for when a `41.2M` byte-level `Spinor-V7-6L` model should copy vs. deviate from an in-context worked Blood example:

1. **1-hop lexical instruction editing (`description`) was hidden by `-2.6`-nat copy bias and `60:1` copy-gradient dilution — NOT an architectural limit.** In frozen V12 (`200` uniform-body steps), `balanced` scored only `54%` (`dev`) / `51%` (`final`) at the operator slot in argmax, yet fixed-demo counterfactual analysis (`idx ^ 1`) revealed **`91.7%` (`+0.89` nats) on `dev`** and **`87.5%` (`+0.53` nats) on `final s0`** buried under copy bias. Removing copy-gradient dilution with counterfactual decision-byte batches (`V12.5 Arm B`, using only `20%` description batches) unlocked **`48/48` (`100.0%`, `0.044` bits, `d=+13.40` nats) on unseen `dev`** and **`92/96` (`95.8%`) on unseen `final s0`** natively inside the `41.2M` weights while improving general Blood validation BPB (`0.9007 → 0.8950`).
2. **3-way arbitrary-nonce relational `binding` (`eq(demo_tag, query_tag) ? demo_op : other_op`) hit a hard `1.00`-bit symmetric saddle (`d = +0.00`).** Even with `4×` more binding gradient (`80%` of batches), exact counterfactual microbatch variance cancellation, `600` GPU steps, and `3,072` fresh random 3-letter tag pairs (`Arm B`), the `41.2M` model stayed at **`d = +0.00`** across `train` (`1.010` bits), `dev` (`24/48`), and `final` (`96/192`), proving why an explicit relational daughter is structurally required rather than just more SGD steps.
3. **Explicit local memory + token-level alignment (`V12.5 general_v2`, `2,011 B`, `36.6 µs/prompt`) solves both binding and multi-slot transfer with `100%` confident precision and `0%` ordinary-Blood false triggers.** Extending frozen V12's narrow `792 B` unigram daughter (`338/384` final, `8` confident `"exclusive OR"` errors; declined `100%` of multi-byte/renamed/multi-slot prompts) with a real Blood lexer, scope-safe parameter alpha-renaming, unigram+bigram cues + OOV-modifier abstention guard, and aligned token spec-diff reached **`344/384` standalone (`304/304 = 100.0%` confident precision, `0` confident errors)** on V12 `final`, **`64/64` (`100%`)** on multi-byte renamed-parameter binding, **`54/54` (`100%`)** on V11's Rule 150→Rule 30 multi-occurrence grid (vs. V11 greedy `43/54`), **`6/6` (`100%`)** on renamed Hyperbolic Cayley/Lorentz/Spinor kernels, and **`0/5,670` (`100%` fail-closed)** on ordinary Blood code.

[Pre-registered protocol](PROTOCOL.md) · [Visual dashboard](results.html) · [V12 frozen logs](../../microllm/runs/v12/eval/analysis.log) · [V12.5 follow-up](../../microllm/runs/v12_push/)

---

## 1. Frozen V12 3-Seed Replication (`runs/v12/freeze.sha256` Verified)

All 12 pinned hashes in [freeze.sha256](../../microllm/runs/v12/freeze.sha256) and all 8 digests in [inputs.sha256](../../microllm/runs/v12/sets/inputs.sha256) pass `sha256sum -c`. Training starts from untouched `ckpts/blood_v7_6l_spec_ground_gpu.bin` (`v11`) for 200 FP16 steps (`B=8 × accum 2`, `T=1024`, WSD, AdamW `1e-4`, Muon `1e-3`) on matched `595,978 B` packs (`2,304` episodes, `2,150` unique, identical target bodies and lengths). Every completion is graded in isolated native `blood test` runs.

### 1.1 Training Validation Stability (`val_bpb`)

| Arm / Seed | `val_bpb` | `2T_tail` | `4T_tail` | Train time | SHA-256 prefix |
|---|---:|---:|---:|---:|---|
| `v11` (start) | `0.90599` | — | — | — | frozen base |
| `balanced_s17` | `0.90504` | `0.803` | `0.753` | `149.6 s` | `c11387341e78` |
| `balanced_s29` | `0.90540` | `0.8028` | `0.7529` | `146.6 s` | `3601db9093b1` |
| `balanced_s41` | `0.90530` | `0.8053` | `0.7559` | `154.8 s` | `1f24c4d07e02` |
| `copy_s17` | `0.90475` | `0.803` | `0.753` | `150.0 s` | `ac80b40a805a` |
| `copy_s29` | `0.90565` | `0.8030` | `0.7531` | `164.1 s` | `4859299ffc99` |
| `copy_s41` | `0.90526` | `0.8049` | `0.7556` | `162.9 s` | `3307dd5e2a8a` |

### 1.2 Unassisted Parents on `final` (`384` unseen prompts, `12` independent families)

| Model | Greedy Blood PASS | `bind` stay/chg | `desc` stay/chg | `pair_sc` (`192`) | `pair_fb` (`96`) | `nocomp` | Exact gold / opp / drift | Slot `bind` (`192`) | Slot `desc` (`192`) | Slot bits (`b / d`) | Absent PASS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v11` | `36/384` | `19 / 0` | `17 / 0` | `0` | `8` | `129` | `36 / 33 / 315` | `96` | `96` | `3.239 / 3.112` | `0` |
| `balanced_s17` | `117/384` | `51 / 6` | `54 / 6` | `6` | `20` | `35` | `115 / 112 / 157` | `96` | `98` | `2.401 / 2.266` | `6` |
| `balanced_s29` | `124/384` | `54 / 8` | `54 / 8` | `8` | `22` | `25` | `124 / 122 / 138` | `97` | `98` | `2.412 / 2.311` | `0` |
| `balanced_s41` | `121/384` | `52 / 7` | `54 / 8` | `8` | `19` | `19` | `119 / 118 / 147` | `96` | `100` | `2.504 / 2.364` | `0` |
| `copy_s17` | `135/384` | `67 / 0` | `68 / 0` | `0` | `33` | `37` | `135 / 135 / 114` | `96` | `96` | `4.642 / 4.647` | `4` |
| `copy_s29` | `137/384` | `71 / 0` | `66 / 0` | `0` | `33` | `45` | `137 / 136 / 111` | `96` | `96` | `4.810 / 4.799` | `4` |
| `copy_s41` | `152/384` | `73 / 1`* | `78 / 0` | `1`* | `34` | `44` | `151 / 148 / 85` | `96` | `96` | `4.751 / 4.749` | `0` |

*\*Audit note: `copy_s41`'s sole binding "change" pass (`final.temp_cmp.1.binding.1`) was a non-exact structural drift (`if sun != 0 { return sun < 0 } ...`) that happened to agree on the 11 witness points; exact gold changes for `copy` across all 3 seeds = `0/576`.*

On `dev` (`96` prompts, `6` families): `v11` = `20/96` (`slot 24/48, 24/48`), `balanced` 3-seed = `43, 44, 39 / 96` (`slot_b 24, 24, 24 / 48`, `slot_d 26, 29, 26 / 48`, `bits_d 2.11`), `copy` 3-seed = `40, 39, 40 / 96` (`slot 24/48, 24/48`, `bits 5.51`).

### 1.3 Paired Family-Block Statistics (`12` independent `final` families, 10k bootstrap)

| Comparison (`final`, 3-seed means where applicable) | Mean diff | 95% Bootstrap CI | Families `+/−/0` | Two-sided sign `p` |
|---|---:|---:|---:|---:|
| Greedy PASS: `balanced(3s) − v11` | `+0.2205` | `[+0.1493, +0.2865]` | `11 / 0 / 1` | **`0.0010`** |
| Greedy PASS: `balanced(3s) − copy(3s)` | `-0.0538` | `[-0.1328, +0.0069]` | `3 / 6 / 3` | `0.5078` |
| Greedy `nocompile`: `balanced(3s) − copy(3s)` | `-0.0408` | `[-0.1059, +0.0052]` | `2 / 5 / 5` | `0.4531` |
| Slot PASS (`binding`): `balanced(3s) − copy(3s)` | `+0.0017` | `[+0.0000, +0.0052]` | `1 / 0 / 11` | `1.0000` |
| Slot PASS (`description`): `balanced(3s) − copy(3s)` | `+0.0139` | `[+0.0000, +0.0417]` | `1 / 0 / 11` | `1.0000` |
| Slot bits (all): `balanced(3s) − copy(3s)` | **`-2.3567`** | `[-2.7879, -1.9061]` | **`0 / 12 / 0`** | **`0.0005`** |
| Daughter PASS: `learned − copy` | **`+0.3802`** | `[+0.3490, +0.4167]` | **`12 / 0 / 0`** | **`0.0005`** |
| Daughter PASS: `learned − lookup_rule` | `-0.0052` | `[-0.0156, +0.0000]` | `0 / 1 / 11` | `1.0000` |
| Daughter PASS: `balanced(3s).abstain_slot − lookup_rule` | `+0.0052` | `[+0.0000, +0.0156]` | `1 / 0 / 11` | `1.0000` |

### 1.4 Frozen Daughter & Router Ablations (`dev` & `final`)

| Arm | `dev` PASS (`96`) | `final` PASS (`384`) | `final` `bind` (`192`) | `final` `desc s0` (`96`) | `final` `desc s2` (`96`) | `pair_sc` (`192`) | `pair_fb` (`96`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `copy` (blind copy) | `48` | `192` | `96` | `48` | `48` | `0` | `48` |
| `rule` / `relations` (binding only) | `72` | `288` | **`192`** | `48` | `48` | `96` | **`96`** |
| `lexical` (words only) | `72` | `242` | `96` | `96` | `50` | `56` | `48` |
| `learned` (32-wt, `792 B`) | **`96`** | `338` | **`192`** | `96` | `50` | `152` | **`96`** |
| `lookup_rule` (symbolic control) | **`96`** | `340` | **`192`** | `96` | `52` | `152` | **`96`** |
| `v11.abstain_slot` | **`96`** | `342` | **`192`** | `96` | `54` | `154` | **`96`** |
| `balanced_s{17,29,41}.abstain_slot` (all 3 seeds identical) | **`96`** | `342` | **`192`** | `96` | `54` | `156` | **`96`** |
| `copy_s{17,29,41}.abstain_slot` (all 3 seeds identical) | **`96`** | `340` | **`192`** | `96` | `52` | `152` | **`96`** |
| `balanced_s{17,29,41}.abstain_greedy` | `96` | `325 / 328 / 328` | `192` | `96` | `37 / 40 / 40` | `154` | `96` |

**Diagnosis of all 46 `learned` errors on `final`:** Every single error occurred on unseen `style=2` wording (`sum`, `difference`, `product`, `bitwise union`, `bitwise intersection`, `exclusive OR`). All **`8` confident errors** (`304/312` confident passed) occurred on `"/// Use the same form with exclusive OR."`, where unigram `"or"` fired `+3.45` for `|` instead of `^`.

### 1.5 Pre-Registered Regression Checks, Ordinary Blood Fail-Closed, & Cost

- **Ordinary Blood fail-closed audit (`v12/daughter.py`):** `0` false triggers across **`5,687`** prompts (`blood_prim_sft_val`: `0/224`, `blood_prim_sft_tr`: `0/5,397`, `bench_18_tasks`: `0/18`, `eve_31_prompts`: `0/31`, `v11_ood_12`: `0/12`, `adversarial_near_grammar`: `0/5`).
- **Footprint & latency (`runs/v12/eval/regress_and_cost.log`):** `daughter.json` = `792 B` (`32` weights), **`7.24 µs/prompt`** vs. single-core CPU `Spinor-V7` unshared greedy `~1,218 ms` (`168,260×` faster on the `81.2%` confident prompts; **`5.59×` faster amortized** under `abstain_slot` at `~217.7 ms/prompt`).
- **V11 6-function formula BPB regression check:** All 3 `balanced` seeds *improved* V11 formula BPB (`0.0674 / 0.0739 / 0.0765` vs. `v11` `0.0800`; `rule30_form` `0.269 / 0.281 / 0.260` vs. `v11` `0.300` and `copy` `0.292 / 0.295 / 0.270`), with mild prose drift (`eng_macro 0.777 → 0.811–0.845`).
- **Broader locked 3-seed 18-task Blood coding benchmark (`432` draws):** `Coder-v3` = `174/432` chk, `50/432` pass (`5/18` tasks); `v11` (`SpecGnd-41M`) = `179/432` chk, `43/432` pass (`5/18` tasks); `v12_copy_s17` = `167/432` chk, `49/432` pass (`4/18` tasks, `1` OOM); **`v12_balanced_s17` = `166/432` chk, `64/432` pass (`4/18` tasks, `0` OOM**: `clamp_u64: 16`, `count_byte: 17`, `sum_slice: 9`, `v0_blend_elem: 22`). Keep `Coder-v3` as the broader general baseline (`15/18` tasks compiled, `5/18` solved including `binary_search` and `dot_f32`).

---

## 2. V12.5 Mechanistic Breakthroughs (`microllm/v12_push/`, Zero Edits to Frozen V12)

### 2.1 Hidden Signal Unmasking & Zero-Parameter Bayesian De-Copying (Exp. 5.1)

Holding the worked example fixed and flipping *only* the query (`idx ^ 1`) cancels both verbatim copy bias and operator base-rate bias. On frozen V12's saved logits, this exposed **`22/24` (`91.7%`, `+0.89` nats) on `dev` `description`** and **`42/48` (`87.5%`, `+0.53` nats) on `final s0` `description`** inside `balanced_s17` — completely masked in argmax by a `-2.6`-nat copy bias (`mean_stay = -2.85`, `mean_chg = -1.96`).

Single-prompt zero-parameter Bayesian de-copying ($\Delta_{\text{Bayes}} = \Delta_{\text{prompt}} - \Delta_{\text{no-query}}$, and demo-stripped $\Delta_{\text{sem}}$) lifted frozen `balanced` on all 3 seeds without a single trained parameter:
- `dev` `description`: `balanced_s17` `26 → 32/48`, `s29` `29 → 34/48` (`70.8%`), `s41` `26 → 32/48` (while `copy_s17` dropped `24 → 20/48`).
- `final` `description`: `balanced` `98–100 → 106–111/192` (`s0: 56–61/96`).
- **Honest negative on `style=2` English synonyms:** Across all 7 checkpoints — including pretrained `base_4k` and `coder_v3` — both $\Delta_{\text{Bayes}}$ and $\Delta_{\text{sem}}$ stayed at chance (`46–53/96`), confirming the Blood-only `98 MB` corpus does not encode prose synonyms like `"bitwise union"` or `"exclusive OR"`.

### 2.2 Causal Double Dissociation: Counterfactual Decision-Byte Training (Exp. 5.2)

In `src/engine_v2.c`, uniform body loss gave the single decision byte `~0.5%` of batch gradient (`60:1` copy dilution + V11 anchor dilution). Using an isolated binary `runs/v12_push/engine_v2_slot` (exact `Spinor-V7-6L` architecture, starting from `v11`), we fed matched counterfactual `(stay, change)` pairs side-by-side (`0` microbatch copy-bias variance) with `62.5%` decision-byte-only loss (`valid_tok = B = 8`), `25%` full-body study loss, and `12.5%` `blood_v5` replay:
- **Arm A (`armA_s17`, 400 steps, `lr=1.5e-4`):** Exact `768` pairs from V12 `train.json` (`12` fixed train tag pairs).
- **Arm B (`armB_bind_s17`, 600 steps, `lr=2.5e-4`):** `80%` fresh random 3-letter tag `binding` (`3,072` pairs, strictly disjoint from all `dev`/`final` tags) + `20%` `description` (`768` pairs).

| Checkpoint | General `val` / `4T_tail` | `train` `bind` slot (`d`) | `train` `desc` slot (`d`) | `dev` `bind` slot (`d`) | **`dev` `desc` slot (`d`)** | `final` `bind` slot (`d`) | **`final` `desc` `s0` / total (`d`)** | V11 `form` BPB (`rule30`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen V12 `balanced_s17` | `0.9050 / 0.753` | — | — | `24/48` (`+0.01`) | `26/48` (`+0.89`) | `96/192` (`+0.01`) | `48/96` / `98/192` (`+0.27`) | **`0.0674`** (`0.269`) |
| **V12.5 `armA_s17`** (exact V12 train) | `0.8962 / 0.7435` | `28/48` (`+0.29` mem) | `48/48` (`+15.42`) | `24/48` (`+0.01`) | **`46/48` (`+11.37`)** | `95/192` (`+0.01`) | **`87/96` / `141/192` (`+4.77`)** | `0.1011` (`0.289`) |
| **V12.5 `armB_bind_s17`** (`80%` rand-tag bind) | **`0.8950 / 0.7448`** | `25/48` (`+0.00`) | **`48/48` (`+16.84`)** | `24/48` (`+0.00`) | **`48/48` (`+13.40`)** | `96/192` (`+0.00`) | **`92/96` / `147/192` (`+5.96`)** | `0.2164` (`0.455`) |

This is a clean **causal double dissociation**:
- Removing `60:1` copy-gradient starvation unlocked **`100.0%` (`48/48`)** on unseen `dev` `description` and **`95.8%` (`92/96`)** on unseen `final s0` `description` using only `20%` of training batches.
- Simultaneously, `80%` of training batches (`4×` more gradient, `3,072` fresh random tag pairs) produced **`d = +0.00`** on `binding` even on `train` (`1.010` bits), proving `armA`'s small `train` bump (`+0.29`) was memorization of the 12 fixed train tags, and that 3-way arbitrary-nonce equality routing hits a hard symmetric saddle in the 6L byte Spinor.
- Without V11 anchors, `armB` traded V11 formula BPB (`0.080 → 0.216`), so both `armA` and `armB` remain strictly isolated in `runs/v12_push/`.

### 2.3 Generalized Token-Level Daughter & 4-Tier Unconstrained Challenge (Exp. 5.3)

[general_daughter.py](../../microllm/v12_push/general_daughter.py) (`2,011 B`, `48` unigram+bigram weights fit strictly on V12 `train.json`, `36.59 µs/prompt`) replaces frozen V12's single-byte template parser with: (1) a full Blood lexer (`<<`, `>>`, `<=`, `>=`, `==`, `!=`, `&&`, `||`), (2) scope-safe parameter alpha-renaming across sibling/target signatures, (3) an OOV-modifier abstention guard (suppresses unigram votes when immediately preceded by an unseen modifier token, while preserving matched training bigrams like `greater_than`), and (4) exact token-aligned spec-diff transfer for multi-occurrence expressions.

| Suite (all code graded via native `blood test`) | Frozen V12 `daughter.py` | Neural baseline (`v11` / `balanced`) | **V12.5 `general_v2`** |
|---|---:|---:|---:|
| V12 `dev` (`96` prompts) | `96/96` | `20` / `43` greedy (`48` / `53` slot) | **`96/96`** (`96/96` confident) |
| V12 `final` (`384` prompts) | `338/384` (**`8` conf. errors**) | `36` / `121` greedy (`192` / `195` slot) | **`344/384` (`304/304 = 100%` conf., `0` errors)** |
| **Tier 1:** Multi-byte ops (`<<`/`>>`/`<=`/`>=`/`==`/`!=`/`&&`/`||`) + renamed params + unseen nonce binding (`64`) | `0/64` (declined) | — | **`64/64` (`100%`)** |
| **Tier 2:** V11 `operators_transfer.json` Rule 150→Rule 30 multi-occurrence bitwise grid (`54`) | `0/54` (declined) | `43/54` greedy / `45/54` 2-pass contrast | **`54/54` (`100%`)** |
| **Tier 3:** Renamed multi-op Hyperbolic Cayley / Lorentz / Quaternion / Spinor kernels (`6`) | `0/6` (declined) | — | **`6/6` (`100%`)** |
| **Tier 4:** Ordinary Blood fail-closed audit (`5,670` real prompts) | `0/5,670` false triggers | N/A (handles arbitrary synthesis) | **`0/5,670` false triggers (`100%` fail-closed)** |

**Honest scope boundary:** `general_v2` handles structural sibling transfer (single- or multi-slot token edits, multi-byte operators, parameter alpha-renaming, local nonce bindings, and aligned formula diffs) and fails closed cleanly (`0/5,670`) on ordinary Blood code. Free-form synthesis of non-isomorphic algorithms, unseen prose synonyms (`sum`/`difference`/`product`/`bitwise union`), and novel control flow remain the neural parent's domain.

---

## 3. Reproduction

From `microllm/`:

```sh
# 1. Verify frozen V12 integrity and paired-block statistics
sha256sum -c runs/v12/freeze.sha256 runs/v12/sets/inputs.sha256
python3 v12/analyze.py
python3 v12/regress_and_cost.py

# 2. Replay V12.5 Bayesian de-copying and 4-tier generalized daughter (CPU + Blood)
python3 v12_push/bayes_decopy.py
python3 v12_push/eval_general_daughter.py

# 3. Replay V12.5 Arm A & Arm B GPU double dissociation
python3 v12_push/prepare_slot_exp.py
python3 v12_push/eval_slot_ckpt.py armA_s17 runs/v12_push/armA_s17/model.bin
python3 v12_push/eval_slot_ckpt.py armB_bind_s17 runs/v12_push/armB_bind_s17/model.bin
```

Signed by Astra
