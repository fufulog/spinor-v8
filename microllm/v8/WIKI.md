# `microllm/v8` Wiki — Spinor-V8-12L-27M Pure-Byte Pretraining, GPU Streaming & RLVR

> Entries cite their evidence as `t3:<thread_id>` (open with `t3_thread_read`), `antigravity:<conv-id>` (`~/.gemini/antigravity*/brain/<conv-id>/`), a commit hash, or `code`. If an entry is vague, conflicts with another entry, or does not match what you see, open its source before trusting either.

## Domain Architecture & File Structure

`microllm/v8/` implements the **pure byte-level (`V=256`, no tokenizer)** dense-first **`Spinor-V8-12L-27M`** (`v8_12l_d256_f896_ng65k`: `12L × Dc=256 × H=8 × F=896`, `23.2M` dense + `4.3M` `65K×32` `Z4` n-gram = `27,504,006` params) training engine, bit-exact CUDA-graph FP16 streaming + live Blood `0.0.26` KV-closure runtime, Clue 3 spectral auditor, zero-leakage mid-training/RLVR data builders, and sharded evaluation harness.

## Persistent 256 KiB Session Prototype

A resident byte-stream runner keeps up to 262,144 byte positions addressable in one V8 session, with explicit append, generation, branch, rollback and reset operations. It uses the released 8K coder; this is an experimental KV retrieval path, not a model retrained or validated for general 256 KiB reasoning. Build it from `microllm/` with `make -f v8/Makefile session` (or `session-fp16`). See [CONTEXT_256K.md](CONTEXT_256K.md) for the interface, measurements, limits and next experiments.

```mermaid
flowchart LR
    V5["blood_v5 (3.11 GB)"] --> E8["engine_v8.c<br/>(Stage 1 + 2A/2B WSD + SFT + RLVR)"]
    MID["build_v8_midtrain_pack.py<br/>(7.10 MB, 0 leaks)"] --> E8
    E8 --> CKPT["27.5M .bin + .opt"]
    CKPT --> AUD["audit_spectral_clue3.py"]
    CKPT --> STREAM["v8_stream.cu -> v8_stream.ptx"]
    STREAM --> KV["kv_blood_gpu_v8.c<br/>(live Blood 0.0.26 VM closure)"]
    KV --> EV["eval_v8_all.py<br/>(6-worker sharded 5-suite eval)"]
    ZPD["build_fresh_zpd_prompts.py<br/>(240/240 VM-verified)"] --> RL["run_v8_rlvr.py<br/>(KL-free GRPO)"]
    KV --> RL
    RL --> E8
```

| File | Role |
|---|---|
| [engine_v8.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/engine_v8.c) | FP16 CUDA training & evaluation engine (`MAX_LAYERS=16`, WSD flat/decay-only, `--mix-bin`, `--opt-save`/`--opt-load`, `--neg-bin` RLVR, `--eval-test`). |
| [v8_shared.h](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/v8_shared.h), [v8_layout.h](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/v8_layout.h), [v8_engine.h](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/v8_engine.h) | Fixed `12L × 256 × 8 × 896 × 65K×32` GPU weight/state layout and CUDA-graph `T1`/`T16` runtime header. |
| [v8_stream.cu](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/v8_stream.cu) | NVRTC-compiled FP16 Tensor-Core streaming kernel (`runs/v8/build/v8_stream.ptx`). |
| [kv_blood_gpu_v8.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/kv_blood_gpu_v8.c) | Live Blood `0.0.26` KV-closure compiler loop (`--batch-jsonl`, `--no-early-stop`, `--micro-dir`). |
| [check_v8_stream_parity.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/check_v8_stream_parity.c) | Verifies `T1` vs `T16` (`max_abs=0.000000`) and reference FP32 parity (`0/256` greedy mismatch). |
| [audit_spectral_clue3.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/audit_spectral_clue3.py) | Stdlib-only (`array('f')`, no numpy) Clue 3 spectral, IR-band (`M_IR`), EMA contraction, and Ridge health auditor. |
| [build_v8_midtrain_pack.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/build_v8_midtrain_pack.py) | Builds leak-audited `data/blood_v8_midtrain_algo.bin` (`7.10 MB`, `14,680` eps, `0` leaks). |
| [build_fresh_zpd_prompts.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/build_fresh_zpd_prompts.py) | Generates and Blood `0.0.26` VM-verifies `240/240` brand-new compositional RLVR tasks (`data/v8_fresh_zpd_240.jsonl`). |
| [eval_v8_all.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/eval_v8_all.py) | 6-worker GPU-sharded evaluator across `Rich-12`, `Suite-16`, `Eve-31`, `Eve Old-88`, and `Eve Hard-32` (`~404–460s` full run). |
| [run_v8_rlvr.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/run_v8_rlvr.py) | Online diversity-shaped KL-free Blood-compiler GRPO runner on `data/v8_fresh_zpd_240.jsonl`. |
| [eval_p1_8k_live.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/eval_p1_8k_live.py), [probe_8k_retrieval.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/probe_8k_retrieval.py) | Unconfounded `512 B..7.2 KB` distant graph-binding BPB probe + live `8K-Live-30` & `Contrastive-10` Blood `0.0.26` VM evaluator (runs via `kv_blood_gpu_v8 --tmu-ctx 8192`). |
| [build_v8_p1_packs.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/build_v8_p1_packs.py), [build_v8_p1v2_packs.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/build_v8_p1v2_packs.py), [build_v8_p1v3_packs.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/build_v8_p1v3_packs.py) | VM-verified Multi-AST compositional + anti-overfit randomized `8K` graph-binding & zero-padding packed multi-function SFT pack builders. |
| [bench_bc5_kv.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/bench_bc5_kv.c), [v8_bc5_kv.cu](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/v8_bc5_kv.cu), [test_bc5_spinor_codec.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/test_bc5_spinor_codec.c), [eval_bc5_bpb.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/eval_bc5_bpb.c), [bench_v8_tmu_engine.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/bench_v8_tmu_engine.c), [bench_tmu_mipmap.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/bench_tmu_mipmap.c) | CPU/GPU `CU_AD_FORMAT_BC5_SNORM` (`0x9a`) TMU cold-KV codec, SM 12.0 microbenchmark, 12-layer `8K–64K` live engine benchmark, and adaptive pooling benchmark (audited in [paper/tmu_spinor_kv/NOVELTY_VERDICT.md](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/paper/tmu_spinor_kv/NOVELTY_VERDICT.md)). |
| [bench_parzival_surv_tmu.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/bench_parzival_surv_tmu.c) | Zero-retrain survival-threshold cold-TMU gate benchmark (`-DV8_PARZIVAL_SURV` in `v8_stream.cu`) on `16 × 8 KiB` `blood_test.bin` + `64 KiB` decode. |
| [verify_tmu_bc4_exhaustive.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/verify_tmu_bc4_exhaustive.c), [verify_tmu_bc4_exhaustive.cu](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/verify_tmu_bc4_exhaustive.cu) | Exhaustive `524,288`-state (`4,194,304` `tex2D` samples) SM 12.0 hardware `CU_AD_FORMAT_BC5_SNORM` decoder verifier; proved Blackwell `/43` ramp (`delta*=4.08e-5`). |
| [v8_cert_layout.h](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/v8_cert_layout.h), [v8_cert_tmu.cu](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/v8_cert_tmu.cu), [bench_certified_tmu_gpu.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/bench_certified_tmu_gpu.c) | Certified post-decode hardware BC5_SNORM pruning (`B_all`/`B_pref` + hot-ring `(M0, Z0)` seeding + exact discarded mass + zero-host-sync dense fallback) and 10-policy `64 KiB` Pareto & `12,288`-head verification harness. |
| [spinor_peel_svd.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/spinor_peel_svd.c), [spinor_peel_ode.c](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/spinor_peel_ode.c) | Rung 1–2 pure-C (`ftlc` + `0` KRAMPUS warnings) complex Hermitian SVD, Delta-SVD, depth-collapse PDE & `SL(2,C)` LLG/Hyperbolic rotor peeler. |

## System Invariants & Constraints

> [!IMPORTANT]
> - **Pure Byte-Level Only (`V=256`):** Do NOT introduce a BPE/subword tokenizer into `v8/` — pure bytes are intentionally preserved for high-resolution diagnosis of pretraining failure modes *(Source: `t3:62ef471a-ef64-4292-a33e-5f589178fd98`, `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852`)*.
> - **RTX 5050 `8 GiB` VRAM Budget (`12L × 256 × 896`):** Without `--grad-ckpt`, `B*T <= 4096` (`6,145 MiB`). **With `--grad-ckpt`** (bit-exact per-layer activation checkpointing: `max_abs = 4.82e-5` over `27.5M` weights), **`B=1, T=8192` uses `3,199 MiB`**, **`B=2, T=8192, loc_w=8192` uses `5,385 MiB` (`4.7k tok/s`!)**, and **`B=1, T=16384, loc_w=16384` fits in `5,385 MiB`**. `eval_T1/T2/T4` automatically reports `1K / 4K / 8K` when `--grad-ckpt` and `T >= 4096` *(Source: `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852` · `15c3c26`, `8d27dbd`)*.
> - **`-DV8_CTX8K` Streaming Shared-Memory Constraint (`R <= 8`):** In `v8_stream.cu`, `vtiled6<16>` allocates `__shared__ VC accum[R][16][32]` (`32 KiB` at `R=8`, exceeding `48 KiB` default static shared mem at `R=16`). Therefore `V8_CTX8K` uses `VW=8192, VR=8320, VS=65, VS_TOT=66` (`R = 8320/16/65 = 8`, `sizeof(VState) = 201.48 MiB`, `0/8192` greedy mismatch, `11.8 KB/s` prefill, `1,217 B/s` decode at `8 KB`, `1,834 B/s` at `2 KB` via empty-tile fast-skip) *(Source: `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852` · `f27dc48`)*.
> - **`v8_stream.cu` Fusion Barrier Slots:** `unsigned done[32]` uses `VMAXL + l` and `2*VMAXL` (NOT hardcoded `4 + l` / `8` from 4L/6L code), preventing cross-layer race corruption for `VMAXL=12` *(Source: `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852`, `code`)*.
> - **Always pass `--micro-dir`** when invoking `kv_blood_gpu_v8` from scripts so `runs/v8/build/v8_stream.ptx` resolves regardless of CWD *(Source: `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852` · `e0fe79b`)*.
> - **Dynamic CUDA Linking:** Build `engine_v8.c` and `kv_blood_gpu_v8.c` with `gcc -O3 -march=native -Isrc -Iv8 ... -ldl -lm -lpthread` (they `dlopen` `libcuda.so.1` / `libnvrtc.so`); compile `v8_stream.cu` via NVRTC into `runs/v8/build/v8_stream.ptx` *(Source: `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852`, `code`)*.

## Fast-Path Commands & Operational Shortcuts

- **Enable/restore GPU power cap (`55 W → 100 W`, boosts `12L-27M` from `11.6k → 13.4k tok/s` while cooling `78°C → 68–71°C`):**
  ```bash
  powerprofilesctl set performance   # before long GPU runs
  powerprofilesctl set balanced      # restore after GPU runs finish
  ```
- **Zero-step locked `blood_test.bin` eval (`~10–60 s`):**
  ```bash
  ./runs/v8/build/engine_v8 bench --arm v8_12l_d256_f896_ng65k --dataset blood_v5 \
    --batch 4 --grad-accum 1 --seq 1024 --steps 0 --fp16 --eval-test --load <ckpt.bin>
  ```
- **Exact `T=4096` vs `T=1024` throughput rule:** `B=4, T=1024` runs `3.8×` faster (`13.4k tok/s`) than `B=1, T=4096` (`3.5k tok/s`) because the EMA scan parallelizes over `B × H` (`32` vs `8` blocks). Run main mid-training at `B=4, T=1024` and reserve `B=1, T=4096, loc_w=4096` strictly for short context-extension passes *(Source: `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852`)*.
- **Never use `pkill -f engine_v8`** (matches calling bash command line); use `pkill -x engine_v8` *(Source: `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852`)*.

## Historical Issues & Reasoning Traces

1. **Induction Cliff Cooldown Artifact in 400-Step Shootout**
   - **Symptom:** Early 400-step shootout showed `v8_12l_d256_ng65k` prematurely cooling at step 320 right before the byte-level induction phase transition (`steps 350–500`).
   - **Reasoning Trace:** `blood_v5` pure-byte induction heads snap on between `5.5M–8.0M` bytes; cooling LR before step 500 freezes pre-cliff weights.
   - **Resolution:** Standardized architecture shootouts to `800` steps (`13.11M` B), where `v8_12l_d256_f896_ng65k` won unanimously (`val=1.1430`, `-0.184 BPB` ahead of `V7-6L` at step 400).
   - **Source:** `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852`
2. **Stage 1 `lr=3e-3` Brownian Noise Floor at Step 5,500–7,000**
   - **Symptom:** `seg3` plateaued at `val ~0.961–0.971` for 1,500 steps despite healthy Clue 3 weights (`maxW=1.39, bad=0`).
   - **Reasoning Trace:** The `12L` (`23.2M`-dense) trunk reached the step-size noise floor of `lr=3e-3 / muon=3e-2` earlier than `6L` V7 (`7.6M`-dense).
   - **Resolution:** Exited `seg3` early at step `7,000`, halved LR to `1.5e-3 / 1.5e-2` in `seg3b` → immediate `-0.051 BPB` drop in 500 steps (`0.9714 → 0.9205`, ending at `0.9066` flat before cooldown, then `0.8521` after WSD decay).
   - **Source:** `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852`
3. **`eval_v8_all.py` 17.7-Minute Eval Slowdown on Zero-SFT Base**
   - **Symptom:** `V8_Base_Pure` eval took `1,064 s` while GPU drew only `47 W` and `3.1 GiB / 8.1 GiB` VRAM.
   - **Reasoning Trace:** Unclosed base-model drafts hit `--max-tokens 800`, and `4` workers under-saturated the RTX 5050.
   - **Resolution:** Scaled sharding to `6` workers (`< 4.7 GiB` VRAM) and trimmed `--max-tokens` to `600` (`512` in RLVR), cutting full 5-suite eval time to `404–460 s` (`2.3–2.6×` speedup).
   - **Source:** `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852` · `aea476c`
4. **Pure On-Policy RLVR Support Law (`V8_RLVR_FreshZPD`)**
   - **Symptom:** Under 100% pure on-policy GRPO (`--anchor-zero-frac 0.0`), `bytes`, `set`, `map`, and `compose` surged `3–4×` (`pass@16: 6.7% → 20.0%`), while `bits`, `enum`, `option`, and `struct` stayed `0/15`.
   - **Reasoning Trace:** Pure on-policy RLVR only receives positive signal on tasks with nonzero initial `pass@16`; any family at literal `0%` support has zero gradient signal without SFT seeding.
   - **Resolution:** Documented as a design invariant: seed any `0%`-support family via Multi-AST SFT (or small `--anchor-zero-frac`) before pure on-policy RLVR.
   - **Source:** `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852`
5. **Silent `--loc-w` Ignore in `score-prim` & Unmasked `8 KB` Gradient Dilution**
   - **Symptom:** Initial `probe_8k_retrieval.py` showed identical BPB to 3 decimal places for `--loc-w 1024` vs `--loc-w 8192`; after fixing, Stage 5B (`V8_Base_8K`, `500` steps unmasked `8K` LM) crushed `8K` locked test to `0.5755 BPB` and dropped `2 KB`/`4 KB` probe BPB by `-1.45`/`-0.67 BPB`, yet live greedy `kv_blood_gpu_v8_8k` still echoed local filler or literal `p.field1` words.
   - **Reasoning Trace:** `g_loc_w_override` was only applied inside `run_bench_arm`, not `make_cfg`; and in unmasked `8,192 B` LM windows, a `40 B` target body represents `< 0.5%` of total loss, starving distant exact-binding gradients compared to body-masked SFT.
   - **Resolution:** Moved `if (g_loc_w_override > 0) c.loc_w = g_loc_w_override;` into `make_cfg` (`adb8a1c`), and identified body-masked `8 KB` SFT (`--dataset blood_coder_v3 --seq 8192 --loc-w 8192 --grad-ckpt`) as the direct P1 bridge from BPB gains to `95%+` live execution pass rate.
   - **Source:** `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852` · `adb8a1c`, `f27dc48`
6. **Hardware `BC5_SNORM` TMU Cold-KV Invariants & Refuted Claims (`V8_TMU_KV` Audit)**
   - **Verified Engineering Value:** Unpooled `CU_AD_FORMAT_BC5_SNORM` (`0x9a`, `NumChannels=2`) cold-KV (`Hot 1 KiB FP16 + Cold 1–64 KiB TMU`) achieves `3.64×` real VRAM reduction at `64 KiB` (`436.6` vs `1,588.6 MiB`), `7.05×` smaller `VState` branch snapshots (`28.6` vs `201.5 MiB`), and `+0.000195 BPB` (95% CI `[-0.000070, +0.000448]`) across `16` distinct `8 KiB` `blood_test.bin` records. Production `v6_tmu_attn_t1` now uses the 4-row-per-warp interleaved schedule (`6776dc5f`, `d_agg <= 5e-7` vs `v6_tmu_attn_q4`, `0/64` greedy mismatch): **`1,002 B/s` @ `8 KiB` (`0.998 ms/tok`), `500 B/s` @ `32 KiB`, `427 B/s` @ `64 KiB` (`+36.4%`, beating vectorized FP16 `412 B/s`)**, plus opt-in `--exact-cold` (`VTMUDev.exact_cold` / `vtmu_set_exact`) disabling early-break & Lazy-`V` (`approx-vs-exact = 0.000000` on `pos 2048..2112`).
   - **Critical Constraints / Refuted Claims:** (a) **`max_tok` MUST be a power of 2** (enforced in `vtmu_enable` via `(max_tok & (max_tok - 1)) == 0`; cold reads use `j & (max_tok - 1)`). (b) **`1.10 * |beta|` early-break is approximate, NOT exact:** an explicit unit-norm counterexample hits hardware TMU decoded dot **`1.171910763`** (`> 1.10`; ideal worst-case `< 1.436`), and skipping `e^{-18}` terms discards nonzero tail mass. (c) **Adaptive surprise pooling (`bench_tmu_mipmap.c`)** hurts tail BPB on `14/16` (`+0.00476`) and `16/16` (`+0.00669`) records, hardware linear filtering gives no speed edge over two point reads + software mean, and allocates `0` fewer bytes without compacted storage. (d) **Prior art:** ESE v2.14.0 (`github.com/xero00000/expert-streaming-engine`) already shipped signed `BC5` KV TMU reads (arXiv gate verdict: **NO-GO**).
   - **Source:** `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852`, `t3:thread:delegated-task:command%3Amcp%3Ab46525f4-451f-4fba-bfc7-0623b337e530%3Adelegate-task%3Aarxiv-novelty-gate-astra-persistent-2` · `156220f`, `4aa38bc`, `6776dc5f`
7. **P1-v1/v2/v3/v4 `8 KB` SFT Lineage, 8-Family RLVR Support Breakthrough & `1K`-RLVR Forgetting Trap**
   - **Symptom:** P1-v1 overfit `15` synthetic templates (`mix_*`, `.Shift/.Guard/.Idle`); P1-v2 fixed overfitting (live `4.4 KB` unseen field retrieval!) but padded short `300 B` `v16` eps to `8,192 B` (`96%` wasted compute, `22×` fewer SFT eps); P1-v3 (`build_v8_p1v3_packs.py`, median `5,024 B` packed modules) landed the first live `2,048 B` cold-TMU `blood test` pass (`8K-Live-30 6/30`, `Contrastive-10 3/10`, `Rich-12 7/12`) yet trailed `V8_MultiAST_27M` on `Old-88` (`25/88` vs `58/88`).
   - **Reasoning Trace & P1-v4 Results (`runs/v8/v8_p1v4/`):** Branching `8K` extension directly from `v8_midtrain_10500.bin` (`V8_MidTrain_8K`, 250 steps @ `T=8192`: locked test `8K_tail=0.5919`) → `StageA 1K` (450 steps, `prim_val=0.4839→0.4916`, `-0.055 BPB` ahead of P1-v3) → `StageB Joint8K` ([build_v8_p1v4_packs.py](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/v8/build_v8_p1v4_packs.py): `50%` distance-balanced `450 B–7.35 KB` graph-binding + `30%` packed multi-fn + `20%` standalone `1K`) achieved our best `probe_8k` BPB (`512B: 0.194 | 2048B: 0.447 | 4096B: 1.325 | 6144B: 1.735 | 7200B: 1.824`) and recovered `Old-88 25→38/88`, `Suite-16 6→11/16`, `Hard-32 4/32` (`g1=2/32`), `Contrastive-10` solving `rgb555` + `has_duplicate`. Running 2 rounds of `100%` pure on-policy `1K` RLVR (`--anchor-zero-frac 0.0`) broke the `0%` support wall on `bits` (`0%→46.2%`) and `option`, hitting a new fresh-pool `pass@16=21.7%` (`Old-88 g1 13→18/88`, `D_c 0.036→0.123`), **but `80` steps of `1K`-only RLVR erased `8K` retrieval (`probe_8k 2048B: 0.447→1.722`)**.
   - **Resolution / Invariant:** Keep `runs/v8/v8_p1v4/v8_p1v4_stageB_8k.bin` as the active `8K` SFT checkpoint; any post-`8K` RLVR MUST run at `--seq 8192 --loc-w 8192` with `8K` replay (or freeze `loc_gamma`/`loc_dg_*`).
   - **Source:** `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852` · `294ec69`, `9be4a5e`
8. **Parzival Survival-Threshold Bonds & 3×2 Vernier Factorial (`runs/v8/parzival_shootout/`)**
   - **Zero-Retrain Cold-TMU Gate (`bench_parzival_surv_tmu.c`):** Masking cold bonds with `Re<q,k> < tau` (`tau = 0.00 / +0.10`) improved **both** `4K–8K` BPB on `v8_p1v4_stageB_8k.bin` (`0.69063 → 0.68882`, `-0.00181 BPB`, `11/16` docs better) and `64 KiB` decode (`465.1 → 507.4 B/s`, `+9.1%`); `tau >= 0.30` degraded both (`389.4 B/s`, `+0.00184 BPB`).
   - **Trained 3×2 Factorial (`engine_v8 --omega-mode {0,1,2} --surv-tau {-2,0.05}`, `400` steps `v6_prior_rot1_5m`, `seed=501`):** `Coprime Vernier + Survival (0.05)` (`arm3`) won #1 on every locked `blood_test.bin` horizon (`T=1024: 1.27474` vs baseline `1.31973` [`-0.0450 BPB`]; zero-shot `8K_tail: 1.16557` vs `1.22711` [`-0.0615 BPB`]) with zero extra params/FLOPs; `Shared + Survival (0.05)` (`arm4`) was #2 (`1.28702 / 1.18252`, best OOD FineWeb `3.170`), while `Coprime Vernier` *without* survival (`arm2`) regressed (`1.33519 / 1.25455`). Multi-seed confirmation still needed before locking `omega_mode=2` vs `0`.
   - **Source:** `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852` · `0d59690`
9. **SM 12.0 Hardware `BC5_SNORM` `/43` Ramp Discovery & Certified Post-Decode Pruning (Step 4 Route 2)**
   - **Exhaustive Silicon Verification (`verify_tmu_bc4_exhaustive.c`):** Sampling all `256 × 256 × 8 = 524,288` `(e0, e1, code)` states (`4,194,304` `tex2D` reads across R/G × POINT/LINEAR × 2 slots) on RTX 5050 SM 12.0 proved: `0` slot/filter/cross-channel/range mismatches, `(e0=-127, e1=-128)` triggers 6-value mode (`error=2.0`, proving `[-127..127]` clamp is mandatory!), and the textbook `/7` ramp diverges by up to **`0.026612` (`1/37.6`)** because SM 12.0 actually interpolates using **`/43` weights `{0, 43, 6, 12, 19, 24, 31, 37} / 43`**, which matches real silicon across all `259,080` 8-value `[-127..127]` states to **`0.000040771`** (`652×` tighter, `0` violations).
   - **Certified Post-Decode Pruning + Automatic Dense Fallback (`v8_cert_tmu.cu`, `bench_certified_tmu_gpu.c`):** Real Blood tokens already exceed the heuristic `1.10` norm assumption (`B_all max = 1.1518` on `v8_base_8k`, `1.1387` on `StageB_8K`). Using `/43`-certified `B_all`/`B_pref` + hot-ring `(M0, Z0)` seeding + exact per-warp discarded mass + zero-host-sync automatic dense fallback (`0.75 MiB` = `0.17%` metadata VRAM at `64 KiB`):
     - Caught Astra's adversarial quad (`B_blk = 1.172464` vs `HW dot = 1.171911`; `0.000000e+00` error vs `0.048910` miss on heuristic `1.10`), passed forced-violation dense fallback (`fb=1`, `0.000000e+00` recovery), and achieved **`0 / 12,288`** violations across `16 × 8 KiB` real multi-layer traces on both checkpoints.
     - Delivered **`509.7–555.2 B/s` (`1.88×–2.05×` vs specialized Dense BC5 `271.2 B/s`)** on `v8_base_8k` and **`548.4–576.2 B/s` (`2.09×–2.19×` vs Dense BC5 `262.9 B/s`)** on `StageB_8K` at `eps = 1e-3 / 1e-2` (`94.4%–95.8%` K skipped, `95.3%–96.4%` V skipped), beating both heuristic `Approx Both` (`462.0 / 516.0 B/s`) and vectorized FP16 (`412 B/s` at `3.64×` VRAM). Note: on unit-norm keys, hot-seeded `StaticB1.649` (using our exhaustive `0.026612` SM 12.0 bound) runs ~2–5% faster (`519.4 / 577.7 B/s`) due to 1 fewer register/branch, whereas post-decode `B_all`/`B_pref` skips more keys and generalizes to non-unit-norm LLMs.
   - **Source:** `antigravity:436c99fa-2a72-4ff0-a0c4-d928cc0d5852` · `44fb283`
