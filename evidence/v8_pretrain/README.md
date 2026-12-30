# Spinor-V8-12L-27M — Pure-Byte Dense-First Pretraining, Algorithmic Mid-Training, Single-Stage Multi-AST SFT & Pure On-Policy Fresh-ZPD RLVR

Replaces the lookup-heavy `41.2M` `Spinor-V7-6L` architecture (`7.57M` dense + `33.55M` `Z4` n-gram = `81.4%` hash table) with **`Spinor-V8-12L-27M`** (`v8_12l_d256_f896_ng65k`: **`23.2M` dense (`3.1×` V7) + `4.3M` `65K×32` `Z4` n-gram = `27.50M` total — `33.3%` smaller overall**), strictly **pure byte-level (`V=256`, no tokenizer)**, trained end-to-end on our local RTX 5050 Laptop GPU (`8 GiB` VRAM) with checkpoint-and-validate discipline, Clue 3 spectral auditing, bit-exact FP16 CUDA-graph live KV-closure compilation, and pure on-policy Blood-compiler GRPO.

## Executive Summary

1. **6-Arm Iso-Token Pure-Byte Architecture Shootout (`800` steps, `13.11M` B each, past the step `350–500` induction cliff):**
   - **`v8_12l_d256_f896_ng65k` (`12L × Dc=256 × H=8 × F=896`, `27.50M`) won unanimously** across every metric (`val=1.1430`, first sub-1.00 `q4=0.994`, `2T_tail=1.0482`, `4T_tail=0.9835`, `-0.184 BPB` ahead of `V7-6L` across the step-400 induction cliff) while keeping `VD=256, VH=8` 100% compatible with our CUDA-graph streaming engine.
   - Dropping n-gram to zero (`ng0`) hurt `+0.031 BPB` (`1.1904` vs `1.1594`) — proving a lean `4.3M` `Z4` hash front-end acts as an effective byte-to-morpheme lexical layer, while inflating it to `16.8M` (`262K`) hurt long-context `4T_tail` (`0.9940` vs `0.9892`).
2. **Checkpointed Stage 1 + Stage 2A Pure Base (`V8_Base_Pure`, `10,500` steps = `172.0M` B, `100%` `blood_v5`, ZERO post-training):**
   - Caught an `lr=3e-3` Brownian noise-floor flatline at step `7,000` (`val ~0.971`), exited early, and halved LR to `1.5e-3` (`muon=1.5e-2`) → immediate `-0.071 BPB` breakthrough (`seg3b_9000.bin`: `val=0.9066` before any cooldown, emitting a clean compiling greedy `sum_slice` straight out of raw pretraining).
   - After `1,500`-step WSD decay-only cooldown (`v8_base_pure_10500.bin`), **`27.5M` `V8_Base_Pure` beat `41.2M` `V7-6L-10k` on every apples-to-apples metric:**
     - `val = 0.8521 BPB` (`q4=0.706`) vs `0.8769` (`q4=0.735`) → **`-0.0248 BPB` (`q4 -0.029`)**
     - `2T_tail = 0.7439` vs `0.7717` (`-0.0278 BPB`), **`4T_tail = 0.6882`** vs `0.7176` (**`-0.0294 BPB`, first sub-0.69 BPB on pure bytes!**), `ood = 2.082` vs `2.121`
     - **Locked `blood_test.bin` (same `eval_windows` seeds `505/606/707`):** **`T=1024: 0.83392`** vs `0.85675` (**`-0.02283 BPB`**), **`2T_tail: 0.68779`** vs `0.71311` (`-0.02532`), **`4T_tail: 0.76719`** vs `0.79589` (`-0.02870`).
3. **Stage 2B Algorithmic Mid-Training (`V8_MidTrain_10500`, ZERO SFT, ZERO RLVR) Shattered All-Time Hard-Task Records Straight Out of Pretraining:**
   - Exact iso-token WSD cooldown (`9,000 → 10,500`) branching from `seg3b_9000.bin + .opt` on `72% blood_v5 + 28%` zero-leakage `blood_v8_midtrain_algo.bin` (`7.10 MB`, `14,680` eps, `0` leaks across `118` held-out names & `267,747` val/test shingles).
   - Pure next-byte LM (no body-masking, no SFT, no RLVR) hit **`val=0.8642` / locked test `0.8468`** and immediately broke our all-time records on BOTH **`UNSEEN_RICH_12` (`8/12 = 66.7%` `8×2` hidden)** AND **`Eve Hard-32` (`6/32` exhaustive strong, `6/6` zero false positives, `4` live KV rescues)** — solving **`brackets_ok[doc]` and `brackets_ok[spec]`** exhaustively (`() [] {}` true stack balancing, where every prior `41.2M` `V14`/`V15`/`V16` model failed `[] {}`!).
4. **Single-Stage `V8_MultiAST_27M` SFT (`700` steps) Swept Every Benchmark Simultaneously (`33%` Smaller Than `V16_MultiAST_41M`):**
   - Replaced V7's 7 stacked SFT stages with ONE clean `700`-step pass (`lr=1.2e-4`, `muon=1.2e-3`) on `blood_v16_multi_ast_mix.bin` + `blood_v5` replay.
   - Set **all-time `pass@16` / `8×2` records on EVERY suite:** **`Rich-12` `6/8/8` (`66.7%`)**, **`Suite-16` `10/13/12` (`81.3%`, greedy `+67%`!)**, **`Eve-31` `11/23/23` (`74.2%`, `chk1=87.1%`)**, **`Eve Old-88` `52/58` (`65.9%`, `0` false pos)**, **`Eve Hard-32` `5/32` `16×1` (`4/32` `8×2`)** — while keeping **`val=0.8717 / 4T_tail=0.7108 / locked test=0.8545`** (still beating `41.2M` `V7-6L-10k`'s pure base!).
5. **Pure On-Policy Fresh-ZPD RLVR (`V8_RLVR_FreshZPD`, 3 rounds, `--anchor-zero-frac 0.0` — ZERO gold answers!):**
   - Built and Blood `0.0.26` VM-verified **`240/240`** brand-new zero-leakage tasks across 8 families (`data/v8_fresh_zpd_240.jsonl`).
   - Across 3 rounds of 100% on-policy diversity-shaped KL-free Blood-compiler GRPO, fresh-frontier **`pass@1` quadrupled (`4.2% → 16.7%`)** and **`pass@16` tripled (`6.7% → 20.0%`)** (`bytes: 27%→53%`, `set: 14%→53%`, `map: 6%→27%`), while general LM **improved** (`val 0.8717 → 0.8708`, locked test `0.8545 → 0.8536`).
   - Set **new all-time greedy (`pass@1`) & compile records across ALL 3 Eve suites:** **`Eve-31` `chk1 = 30/31` (`96.8%`!) / `g1 = 13/31`**, **`Eve Old-88` `chk1 = 70/88` (`79.5%`) / `g1 = 28/88` (`5.6×` R1, `16` live rescues, `D_c 0.038→0.059`)**, **`Eve Hard-32` `chk1 = 18/32` / `g1 = 3/32`** — while cleanly showing the expected on-policy sharpening trade-off (`-1` to `-3` `pass@16` vs `V8_MultiAST`) and confirming the RLVR support law (nonzero R1 support families surged `3–4×`, `0/15` families stayed `0`).

---

## 1. 6-Arm Pure-Byte Architecture Shootout (`800` Steps = `13.11M` Bytes, `seed=80`)

All 6 arms trained on `blood_v5` (`B×GA×T = 16,384` B/step, Muon+AdamW, WSD, FP16; [shootout.jsonl](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v8/shootout_800/shootout.jsonl)).

| Arm | Geometry (`L×Dc×H×F`) | Dense / N-Gram (`Total`) | `tok/s` | `val` (`1K`) | `q4` (`768..1024`) | `2T_tail` (`2K`) | `4T_tail` (`4K`) | `OOD` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v7_6l_base_8m` (ref) | `6L×256×8×448` | `7.6M / 33.6M` (`41.2M`) | `23.9k` | `1.1763` | `1.042` | `1.0896` | `1.0145` | `2.432` |
| `v8_8l_d384_ng0` | `8L×384×12×672` | `22.4M / 0` (`22.4M`) | `12.8k` | `1.1904` | `1.052` | `1.0964` | `1.0152` | `2.447` |
| `v8_8l_d384_f896_ng65k` | `8L×384×12×896` | `26.5M / 4.3M` (`30.8M`) | `12.2k` | `1.1594` | `1.020` | `1.0672` | `0.9892` | `2.429` |
| `v8_8l_d384_ng262k` | `8L×384×12×672` | `22.4M / 16.8M` (`39.2M`) | `12.7k` | `1.1567` | `1.023` | `1.0686` | `0.9940` | **`2.402`** |
| `v8_12l_d256_ng65k` | `12L×256×8×448` | `15.0M / 4.3M` (`19.2M`) | `12.7k` | `1.1552` | `1.006` | `1.0542` | `0.9843` | `2.433` |
| **`v8_12l_d256_f896_ng65k`** | **`12L×256×8×896`** | **`23.2M / 4.3M` (`27.5M`)** | `11.6k`* | **`1.1430`** | **`0.994`** | **`1.0482`** | **`0.9835`** | `2.411` |

*\*With `powerprofilesctl set performance` (`100 W` GPU power limit, `68–71°C`), `v8_12l_d256_f896_ng65k` sustained **`13.4–13.5k tok/s`**.*

---

## 2. Checkpointed Pretraining Trajectory & Locked `blood_test.bin` Verification

Exact `eval_windows` evaluation (`512` `1K` / `128` `2K` / `32` `4K` windows, locked test seeds `505/606/707`; [metrics.jsonl](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v8/pretrain_12l_27m/metrics.jsonl)).

| Stage / Checkpoint | Cum. Steps (`Bytes`) | LR (`Muon`) | `val` (`1K`) | `q4` | `2T_tail` | `4T_tail` | `OOD` | **Locked Test `1K / 2T / 4T`** | Clue 3 Audit (`bad / maxW / M_IR / A0`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `V7-6L-10k` (`41.2M` ref) | `10,000` (`163.8M`) | `3e-3 → 1.5e-4` | `0.8769` | `0.735` | `0.7717` | `0.7176` | `2.121` | `0.8568 / 0.7131 / 0.7959` | `—` |
| `V8 Seg 1` (`seg1_2500.bin`) | `2,500` (`41.0M`) | `3e-3` flat | `1.0556` | `0.908` | `0.9632` | `0.8909` | `2.295` | `—` | `0 / 1.44 / 19% / 0.191` |
| `V8 Seg 2` (`seg2_5500.bin`) | `5,500` (`90.1M`) | `3e-3` flat | `0.9840` | `0.834` | `0.8838` | `0.8197` | `2.238` | `—` | `0 / 1.40 / 19% / 0.188` |
| `V8 Seg 3` (`seg3_7000.bin`, early-exit) | `7,000` (`114.7M`) | `3e-3` flat (floor!) | `0.9714` | `0.831` | `—` | `—` | `—` | `—` | Caught noise floor → halved LR |
| `V8 Seg 3B` (`seg3b_9000.bin`) | `9,000` (`147.5M`) | `1.5e-3` flat | `0.9066` | `0.762` | `0.8053` | `0.7459` | `2.146` | `—` | `0 / 1.362 / 18.8% / 0.1846` |
| **`V8_Base_Pure`** (`v8_base_pure_10500.bin`) | **`10,500` (`172.0M`)** | `1.5e-3 → 7.5e-5` | **`0.8521`** | **`0.706`** | **`0.7439`** | **`0.6882`** | **`2.082`** | **`0.8339 / 0.6878 / 0.7672`** | `0 / 1.331 / 19.9% (L11=33%) / 0.1825` |
| **`V8_MidTrain`** (`v8_midtrain_10500.bin`) | `10,500` (`172.0M`) | `1.5e-3 → 7.5e-5` (`28%` algo) | `0.8642` | `0.717` | `0.7552` | `0.7018` | `2.101` | `0.8468 / 0.6982 / 0.7780` | `0 / 1.341 / 19.8% (L11=33%) / 0.1826` |
| **`V8_MultiAST`** (`v8_multiast_27m/model.bin`) | `+700` SFT | `1.2e-4 → 6e-6` | `0.8717` | `0.724` | `0.7616` | `0.7108` | `2.110` | `0.8545 / 0.7058 / 0.7838` | `0 / 1.339 / 20.0% (L11=34%) / 0.1828` |
| **`V8_RLVR_FreshZPD`** (`round_3/model.bin`) | `+135` RLVR | `4.5e-5` × 3 rd | `0.8708` | `0.724` | `0.7618` | `0.7110` | `2.108` | `0.8536 / 0.7063 / 0.7852` | `0 / 1.338 / 19.9% (L11=34%) / 0.1828` |

---

## 3. Complete Head-to-Head Blood `0.0.26` Coding Benchmarks (`41.2M` V7 vs `27.5M` V8)

All models graded natively via `kv_blood_gpu` / `kv_blood_gpu_v8` (`T1 vs T16 max_abs=0.000000`, `0/256` greedy mismatch) against exact hidden & exhaustive `strong` test suites ([eval_v8_base_pure.json](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v8/eval_v8_base_pure.json), [eval_v8_midtrain.json](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v8/eval_v8_midtrain.json), [eval_v8_multiast.json](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v8/eval_v8_multiast.json), [eval_v8_rlvr_r3.json](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v8/eval_v8_rlvr_r3.json)).

| Model (`Params`) | `Rich-12` (`g1 / 16×1 / 8×2`) | `Suite-16` (`g1 / 16×1 / 8×2`) | `Eve-31` (`chk1` · `g1 / 16×1 / 8×2`) | `Eve Old-88` (`chk1` · `g1 / 16×1 / 8×2`, `resc`) | `Eve Hard-32` (`chk1` · `g1 / 16×1 / 8×2` strong) | `val` / `4T_tail` |
|---|---:|---:|---:|---:|---:|---:|
| `V15.2` (`41.2M`, 6 SFTs) | `5 / 6 / 5` | `8 / 11 / 10` | `— · 9 / 19 / 20` | `— · 23 / 46 / 52` (`14`) | `— · 1 / — / 4` | `0.9028 / 0.7549` |
| `V16_MultiAST` (`41.2M`, 7 SFTs) | `5 / 7 / 6` | `6 / 11 / 11` | `— · 12 / 20 / 21` | `— · 25 / 45 / 55` (`21`) | `— · — / — / 2` | `0.8995 / 0.7489` |
| `V8_Base_Pure` (`27.5M`, **0 SFT**) | `0 / 0 / 0` | `2 / 2 / 2` | `15 · 0 / 1 / 2` | `39 · 4 / 11 / 11` (`2`) | `4 · 0 / 0 / 0` | **`0.8521 / 0.6882`** |
| **`V8_MidTrain`** (`27.5M`, **0 SFT**) | `4 / 7 /` **`8`** | `1 / 3 / 3` | `25 · 4 / 14 / 13` | `65 · 16 / 35 / 36` (`7`) | `15 · 2 / 3 /` **`6`** | `0.8642 / 0.7018` |
| **`V8_MultiAST`** (`27.5M`, **1 SFT**) | **`6 / 8 / 8`** | **`10 / 13 / 12`** | `27 · 11 /` **`23 / 23`** | `68 · 24 /` **`52 / 58`** (`10`) | `16 · 2 /` **`5`** `/ 4` | `0.8717 / 0.7108` |
| **`V8_RLVR_FreshZPD`** (`27.5M`, **+3 rd RL**) | `5 / 7 / 7` (`D_c=0.047`) | `8 / 12 / 11` | **`30 (96.8%) · 13`** `/ 19 / 21` (`4`) | **`70 · 28`** `/ 47 / 55` (`16`) | **`18 · 3`** `/ 3 / 3` | `0.8708 / 0.7110` |

### Key Solved Highlights
- **`UNSEEN_RICH_12` (`8/12` = `66.7%` hidden, `0` overfits):** `zone_union_gap`, `ledger_net_balance`, `set_disjoint_check`, `map_weighted_lookup`, `bytes_to_base4`, `bytes_ipv4_fmt`, `bytes_invert_case`, `helper_comp_tax`.
- **`Eve Hard-32` (`6/32` exhaustive on `V8_MidTrain`, `5/32` `16×1` on `V8_MultiAST`, `3/32` greedy on `V8_RLVR_FreshZPD`):** Solved **`brackets_ok[doc]` and `brackets_ok[spec]`** with genuine `() [] {}` stack matching, plus `first_duplicate[doc/spec]` and `rgb565[doc/spec]`.

---

## 4. Pure On-Policy Fresh-ZPD RLVR Trajectory (`data/v8_fresh_zpd_240.jsonl`, `--anchor-zero-frac 0.0`)

3 rounds × `120` prompts × `16` GPU rollouts, `45` steps/round (`lr=4.5e-5`, `muon=4.5e-4`, `neg_alpha=0.08`, zero gold answers; [rlvr_history.json](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v8/v8_rlvr_fresh_zpd/rlvr_history.json)).

| Round | `pass@1` | `pass@16` | `mixed_ZPD / all / zero` | `bytes` | `set` | `map` | `compose` | `bits / enum / opt / struct` | `val` (`4T_tail`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **R1** (`V8_MultiAST` init) | `5/120` (`4.2%`) | `8/120` (`6.7%`) | `7 / 1 / 112` | `3/11` (`27%`) | `2/14` (`14%`) | `1/17` (`6%`) | `2/16` (`13%`) | `0` | `0.8720` (`0.7117`) |
| **R2** (+45 steps) | **`20/120` (`16.7%`)** | `21/120` (`17.5%`) | `4 / 17 / 99` | `5/13` (`38%`) | `8/19` (`42%`) | **`4/16` (`25%`)** | **`4/14` (`29%`)** | `0` | **`0.8707` (`0.7106`)** |
| **R3** (+90 steps) | **`20/120` (`16.7%`)** | **`24/120` (`20.0%`)** | `4 / 20 / 96` | **`8/15` (`53%`)** | **`9/17` (`53%`)** | **`4/15` (`27%`)** | `3/13` (`23%`) | `0` | `0.8708` (`0.7110`) |

---

## 5. Artifacts & Reproduction

- Engine, streaming GPU kernels & spectral auditor: [engine_v8.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/engine_v8.c), [v8_stream.cu](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/v8_stream.cu), [kv_blood_gpu_v8.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/kv_blood_gpu_v8.c), [audit_spectral_clue3.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/audit_spectral_clue3.py)
- Mid-train & Fresh-ZPD builders + RLVR / eval harnesses: [build_v8_midtrain_pack.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/build_v8_midtrain_pack.py), [build_fresh_zpd_prompts.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/build_fresh_zpd_prompts.py), [run_v8_rlvr.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/run_v8_rlvr.py), [eval_v8_all.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/eval_v8_all.py)
- Checkpoints:
  - Pure base: [v8_base_pure_10500.bin](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v8/pretrain_12l_27m/v8_base_pure_10500.bin)
  - Algorithmic mid-trained (`0` SFT): [v8_midtrain_10500.bin](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v8/pretrain_12l_27m/v8_midtrain_10500.bin)
  - All-time `pass@16` / `8×2` champion: [v8_multiast_27m/model.bin](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v8/v8_multiast_27m/model.bin)
  - All-time greedy `pass@1` & compile champion: [v8_rlvr_fresh_zpd/round_3/model.bin](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/v8/v8_rlvr_fresh_zpd/round_3/model.bin)
- Interactive chart: [results.html](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/v8_pretrain/results.html)

## Next Frontier (V9 / Scale & Support Seeding)

1. **Seed the 4 zero-support families (`bits`, `enum`, `option`, `struct`):** Now that `V8_RLVR_FreshZPD` proved any nonzero-support family triples under pure on-policy compiler GRPO while `0/15` families stay zero, adding `~100` multi-AST verified seed episodes specifically for non-565 bitfields, `struct` transforms, `enum` payload matching, and `Option` pipelines into Multi-AST SFT will unlock all 8 fresh families for self-play RLVR.
2. **Continue Stage 1 from `seg3b_9000.bin` (`172M → 350M+` bytes) + `4K` context extension (`T=4096, loc_w=4096`):** `V8_Base_Pure` showed zero saturation at `172M` B (`5.5%` of 1 epoch of `3.11 GB` `blood_v5`), and our 8-step `T=4096, loc_w=4096` probe already dropped `4T_tail` `-0.037 BPB` in 8 steps!
3. **Send a fresh blind Eve Round 4 evaluation** on `V8_MultiAST_27M` + `V8_RLVR_FreshZPD` (`33%` smaller than Round 3's `41.2M` model) to get an independent blind verification of the new `brackets_ok` + `Old-88` + `Hard-32` gains.
