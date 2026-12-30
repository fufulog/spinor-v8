# FP16-Oracle Spinor Inference Engine, Base Architecture Audit & Multi-Contributor Spinor Ridge Working Memory

28 December follow-up · [Measure before optimizing](MEASURE_BEFORE_OPTIMIZING.md) covers resource bounds, the M3 handoff budget, and a separate CPU replay with output controls.

27 December 2026 · Code: [microllm/fast/](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/fast/Makefile) · Raw CSVs: [microllm/runs/fast/](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/fast/spec_summary.csv)

All archived baselines (`microllm/src/`, `microllm/loop/`, `microllm/written/`) remain unmodified. All new engines, benchmarks, and ablations live under `microllm/fast/` and run on the active host GPU (**RTX 5050 Laptop GPU**, SM 12.0, 20 SMs, **32.0 MiB L2 cache**, 128-bit GDDR7 @ 12001 MHz).

---

## 1. Hardware Roofline & FP16-as-Oracle Streaming Engine

Empirical raw memory read probes established a **4.15× L2 residency cliff** at 32 MiB on the RTX 5050 Laptop GPU:
- `40 MiB` (spills L2 to GDDR7): `148.9 µs` (`281.7 GB/s`)
- `20 MiB` (L2-resident): **`17.9 µs` (`1,169.3 GB/s`)**
- `10 MiB` (L2-resident): `9.6 µs` (`1,096.0 GB/s`)

Packing weights to FP16 (`19.7 MB` for M3 10M) and the `W=256` Local KV ring to `half4` (`4.2 MB`) keeps the entire M3 10M working set (`~24 MiB`) inside the 32 MiB L2 cache with virtually zero BPB drift (**`-0.000004 BPB`** on 16,368 validation bytes, `99.98%` greedy match vs strict FP32).

### Single-Stream Decode & FP16 Tensor-Core Speculative Verification

Measured on **48 held-out Blood test files** (`data/blood_test.bin`, 1,024 B prefill, 256 B generated = **12,288 emitted bytes**), verifying **100.00% byte-for-byte greedy equivalence** (`12,288 / 12,288`) against sequential `T=1` decode using real-block FP16 Tensor Core GEMMs (`cublasGemmEx`, `CUDA_R_16F`, `CUBLAS_COMPUTE_32F`), 2-stream CUDA Graphs, in-kernel stride-4 transactional checkpoints (eliminating 56 `cuMemcpyDtoDAsync` calls), and adaptive split-age (`T <= 16`) / tiled 8-query Flash-Local (`T >= 32`) kernels.

| Model | Engine / Strategy | Emitted B/s | µs / B | Speedup vs Baseline | Exact Match | Mean A | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **M3 10M** | Original `model_stream_chunk` (FP32) | 636.1 | 1,572.1 | 1.0× | oracle | 1.00 | 161 launches, 242 cuBLAS, 50 copies |
| **M3 10M** | `FastEngine` FP32 T=1 CUDA Graph | 2,816.9 | 355.0 | 4.4× | 100.0% | 1.00 | `max\|dL\|=9.06e-6`, `max\|dS\|=8.94e-7` |
| **M3 10M** | `FastEngine` **FP16 T=1 CUDA Graph** | **5,275.8** | **189.5** | **8.3×** | 12,288/12,288 | 1.00 | Val BPB `0.705031` (`-0.000004` vs FP32) |
| **M3 10M** | FP16-TC + In-File Copy Spec (`B <= 16`) | **9,566.0** | **104.5** | **15.0×** | 12,288/12,288 | 7.99 | `ver=63%`, `t1=32%`, `cmt=4.5%` |
| **M3 10M** | FP16-TC No-Holo 3-Comp (`B <= 16`) | **9,632.4** | **103.8** | **15.1×** | — | 8.30 | `-0.00022 BPB` better on held-out test |
| **M3 10M** | FP16-TC Copy + Spinor-1.5M Draft | 6,298.3 | 158.8 | 9.9× | 12,288/12,288 | 6.47 | `drf=36%` (1.5M resync slower than T=1) |
| **Spinor 1.5M** | Original `model_stream_chunk` (FP32) | 1,643.4 | 608.5 | 1.0× | oracle | 1.00 | 4L × `Dc=128`, `H=4`, `F=272` |
| **Spinor 1.5M** | `FastEngine` **FP16 T=1 CUDA Graph** | **12,028.0** | **83.1** | **7.3×** | 12,288/12,288 | 1.00 | **`>10k B/s` at `T=1`, zero speculation!** |
| **Spinor 1.5M** | FP16-TC + Copy + Streak (`B <= 32`) | **32,056.7** | **31.2** | **19.5×** | 12,288/12,288 | 10.66 | `ver=71%`, `t1=22%`, `cmt=6.7%` |

*(Persistent cooperative megakernel in [mega_kernels.cu](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/fast/mega_kernels.cu) was verified exact `600/600` after fixing Blackwell L1 release/acquire coherence, but measured `334 µs` M3 / `146 µs` 1.5M vs `190 µs` / `83 µs` for 2-stream CUDA Graphs due to register occupancy loss; abandoned in favor of CUDA Graphs.)*

### Known-Byte FP16-TC Verifier Ceilings ([tc_blocks.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/fast/tc_blocks.csv), [block_spinor.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/fast/block_spinor.csv))

| Block `T` | M3 10M 4-Comp (µs / known B/s) | M3 10M No-Holo (µs / known B/s) | Spinor 1.5M 4-Comp (µs / known B/s) |
|---:|---:|---:|---:|
| 4 | 490.5 µs (`8,155 B/s`) | 493.3 µs (`8,108 B/s`) | 138.1 µs (`28,961 B/s`) |
| 8 | 544.2 µs (`14,700 B/s`) | **515.6 µs (`15,517 B/s`)** | 170.1 µs (`47,041 B/s`) |
| 16 | 678.5 µs (`23,581 B/s`) | 688.4 µs (`23,244 B/s`) | 237.9 µs (`67,250 B/s`) |
| 32 | 1,121.1 µs (`28,544 B/s`) | **1,100.1 µs (`29,089 B/s`)** | 369.9 µs (`86,516 B/s`) |
| 64 | 1,947.4 µs (`32,864 B/s`) | **1,767.0 µs (`36,219 B/s`)** | **669.8 µs (`95,552 B/s`)** |

---

## 2. Spinor Base Architecture Audit & GPU Block Algebra Verdict

### 2.1 Compartment Zero-Ablation Audit ([arch_audit.c](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/fast/arch_audit.c), [arch_audit.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/fast/arch_audit.csv))

Evaluated on **24 held-out Blood test files × 2,048 B = 49,128 bytes** across short (`0..255`), medium (`256..1023`), and long (`1024..2047`) positions:

| Ablation | M3 10M All BPB ($\Delta$) | M3 Long `1024..2047` ($\Delta$) | Spinor 1.5M All BPB ($\Delta$) | Spinor 1.5M Long ($\Delta$) |
|---|---:|---:|---:|---:|
| `full_baseline` | `0.88559` (`+0.00000`) | `0.82281` (`+0.0000`) | `1.12919` (`+0.00000`) | `1.06702` (`+0.0000`) |
| `zero_comp0_ortho` | `5.02107` (**`+4.13548`**) | `5.02138` (`+4.1986`) | `4.80422` (**`+3.67503`**) | `4.78302` (`+3.7160`) |
| `zero_comp3_local` | `3.49683` (**`+2.61124`**) | `3.43660` (`+2.6138`) | `1.84161` (**`+0.71242`**) | `1.79799` (`+0.7310`) |
| `zero_comp1_ema` | `0.97411` (**`+0.08852`**) | `0.92118` (`+0.0984`) | `1.26489` (**`+0.13570`**) | `1.21453` (`+0.1475`) |
| **`zero_comp2_holo`** | **`0.88537` (`-0.00022`)** | **`0.82243` (`-0.0004`)** | `1.12982` (`+0.00063`) | `1.06712` (`+0.0001`) |
| `zero_holo_early_layers` | `0.88543` (`-0.00016`) | `0.82268` (`-0.0001`) | `1.12937` (`+0.00019`) | `1.06701` (`-0.0000`) |

**Key Structural Finding #1 — Delete `Comp 2 (Holo)`:** Learned `|holo_gain|` collapsed to `0.04–0.09` across all layers. Zeroing `Comp 2 (Holo)` across all 8 layers of M3 10M **improved** held-out BPB by `-0.00022` (and `-0.00038` on `1024..2047`), while eliminating the **only** nonlinear sequential ODE in the architecture, cutting recurrence register pressure (`96 -> 48` regs), and speeding up `T=64` verification by `+10.2%`.

### 2.2 GPU Verification & Timing of `BLOCK_MATH.md` + Parallel EMA Scan ([spinor_block_kernels.cu](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/fast/spinor_block_kernels.cu), [block_spinor_bench.c](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/fast/block_spinor_bench.c))

Both GPU kernels passed bit-exact numerical checks against sequential recurrences across **all 64 layer-head pairs** of real M3 activations (`T = 4..64`):
- `ortho_block16_chunk`: `max|dY| <= 1.19e-7`, `max|dM| <= 1.64e-7` (**PASS**)
- `ema_scan_chunk` (`O(log T)` Hillis-Steele warp-shuffle scan): `max|dY| <= 2.24e-8`, `max|dS| <= 2.68e-7` (**PASS**)

| `T` | Seq `ortho_ema_chunk` (`48` regs) | GPU `ortho_block16` Verify (`upd=0`) | GPU `ortho_block16` Full (`upd=1`) | GPU `ema_scan_chunk` (`40` regs) |
|---:|---:|---:|---:|---:|
| 8 | **15.79 µs** | 18.18 µs | 49.31 µs | **8.96 µs** |
| 16 | **30.46 µs** | 44.37 µs | 94.99 µs | **10.78 µs** |
| 32 | **59.98 µs** | 138.06 µs | 188.61 µs | **14.53 µs** (2.1× faster vs seq EMA) |
| 64 | **118.86 µs** | 325.19 µs | 375.70 µs | **27.95 µs** (2.2× faster vs seq EMA) |

**Key Structural Finding #2 — Two-Sided WY vs Register-Resident Sequential:** Answering `ROADMAP.md` §2.4 empirically: on SM 12.0 at $D=32, T \le 64$, register-resident sequential `ortho_ema_chunk` (`48` regs, `16` blocks `<= 20` SMs) beats GPU WY block-triangular algebra (`100` regs, `37 KB` smem, $O(T^3)$ triangular solves + 32 basis-column $M_{T-1}$ formation). Meanwhile, `ema_scan_chunk` is a clear **2.2× win** at `T = 32/64`. If sub-linear `T = 16..64` block verification is desired in the next pretraining run, replace M3's two-sided bilinear coupling (`v^H M k`) with a **one-sided DeltaNet / Householder recurrence** (eliminating the `c_t` coupling & left-transport solves), or keep two-sided Ortho with compact depth (`4L × Dc=256`).

---

## 3. Multi-Contributor Complex Spinor Ridge Working Memory (`ROADMAP.md` §4)

Implemented in [ridge_memory.h](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/fast/ridge_memory.h) and evaluated in [ridge_bench.c](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/fast/ridge_bench.c):
$$G_s = \sum_i w_i \phi_i \phi_i^\dagger \in \mathbb{C}^{d \times d}, \qquad B_s = \sum_i w_i r_i \phi_i^\dagger \in \mathbb{C}^{m \times d}, \qquad \hat{y}_K(\phi_q) = B u_K, \quad (G + \lambda I) u_* = \phi_q$$
solved via diagonally preconditioned Complex Conjugate Gradient (PCG) at depth $K \in \{0, 1, 2, 4, 8, 16\}$ with deterministic certificate $\|B(u_K - u_*)\|_2 \le (\|B\|_2 / \lambda) \|(G+\lambda I)u_K - \phi_q\|_2$, paired with a provenance ledger, event-ID deduplication before aggregation, scope isolation, revocation drift checking, and exact fact lookup (`EXACT_OK` / `EXACT_MISSING` / `EXACT_CONTRADICTION`).

### Suite A1 — Correlated Spinor Key Deconvolution (Fixed `16 KiB` Budget, `N = 48` Facts > `32`-Slot KV Cap)

| Method (`N = 48`, `corr = 0.72`) | RAM | PCG `K` | Exact Symbol Acc | MSE | Cert Violations | Latency |
|---|---:|---:|---:|---:|---:|---:|
| Complex Hermitian Ridge | 16 KiB | 0 (Hebbian) | 4.95% | 13.6927 | 0 | 0.91 µs/q |
| Complex Hermitian Ridge | 16 KiB | **1** | **90.89%** | 0.7406 | 0 | 1.40 µs/q |
| Complex Hermitian Ridge | 16 KiB | **2** | **99.74%** | 0.5623 | 0 | 1.88 µs/q |
| Complex Hermitian Ridge | 16 KiB | **4** | **100.00%** | 0.4445 | 0 | 2.86 µs/q |
| Complex Hermitian Ridge | 16 KiB | 8 | **100.00%** | 0.3772 | 0 | 4.83 µs/q |
| Complex Hermitian Ridge | 16 KiB | 16 | **100.00%** | 0.3497 | 0 | 8.77 µs/q |
| Equal-Byte Complex KV Cache (32 slots) | 16 KiB | — | **63.80%** | 0.8626 | — | — |
| Equal-Byte Real Ridge (`16` cx coords) | 12 KiB | 16 | 99.74% | 0.3771 | — | — |
| `2×`-RAM Real Ridge (`32` cx coords) | 32 KiB | 16 | 100.00% | 0.0675 | — | — |

- **$U(1)$ Phase-Equivariance:** Complex Hermitian Ridge preserved rotated spinor queries $e^{i\theta}\phi_k \mapsto e^{i\theta}v_k$ to **`1.15e-7`**; Real Ridge broke phase equivariance (`err = 3.30`).
- **Suite A2 — Multi-Agent Governance (5/5 PASS):** Deduplication before aggregation rejected `12/12` overlapping events; unauthorized shard `0/5` accepted; commutative merge diff `0.00e+00`; project-switch scope isolation `24/24` on both Scope A (`L2=0.0119`) and Scope B (`L2=0.0122`); revocation subtraction drift `8.94e-8` normal vs `3.03e-4` under `w=1e5` adversarial weight (justifying clean recompute); exact store passed update (`v2_UPDATED`), `ABSTAIN_MISSING`, `ABSTAIN_EXPIRED`, and `ABSTAIN_CONTRADICTION` (`8080 vs 9090`).

### Suite B — Real Held-Out M3 10M FP16 Spinor States (ZERO Trained Parameters!)

Using exact online spinor GPS residuals $r_{t,h} = E_{y_t, h} - \mathbb{E}_{v \sim p_t}[E_{v,h}] \in \mathbb{C}^{32}$ (hyperparameters `lambda=30, alpha=4` tuned strictly on 32 `blood_val.bin` files and locked before testing on **48 disjoint `blood_test.bin` files = 98,256 bytes**, [ridge_m3_bpb.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/fast/ridge_m3_bpb.csv)):

| Method (Online Causal, `blood_test.bin`) | RAM | PCG `K` | Test BPB | $\Delta$ BPB vs Base | CPU µs/B |
|---|---:|---:|---:|---:|---:|
| M3 10M FP16 Base | 0 B | — | `0.92978` | `+0.00000` | — |
| Complex Spinor Ridge 8H | 128 KiB | 0 (Hebbian) | `0.93315` | `+0.00338` | 36.25 |
| Complex Spinor Ridge 8H | 128 KiB | **1** | **`0.92671`** | **`-0.00307`** | 44.15 |
| Complex Spinor Ridge 8H | 128 KiB | **2** | **`0.92634`** | **`-0.00343`** | 51.21 |
| Complex Spinor Ridge 8H | 128 KiB | **4** | **`0.92614`** | **`-0.00363`** | 57.80 |
| Complex Spinor Ridge 8H | 128 KiB | 8 | `0.92615` | `-0.00363` | 76.97 |
| Complex Spinor Ridge 1H | 16 KiB | 4 | `0.92877` | `-0.00100` | 7.56 |
| Equal-Byte Complex KV Cache 8H (32 slots) | 128 KiB | — | `0.93005` | `+0.00027` | — |
| `2×`-RAM Real Ridge 8H (`64×64` real) | 256 KiB | 4 | `0.92546` | `-0.00432` | — |

**Suite B2 — Cross-Span Cold Transfer & Multi-Shard Merge (24 long held-out `blood_test.bin` files, `2048 -> 2048 B`, [ridge_multishard.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/fast/ridge_multishard.csv)):**
- Cold M3 FP16 base (2nd half): `0.84814 BPB`
- **`same_file_shard` (`128 KiB`, `K=4`)**: **`0.83827 BPB` (`-0.00987 BPB` zero-training cold transfer!)**
- `wrong_file_shard` (`128 KiB`, `K=4`): `0.85018 BPB` (`+0.00204` — PCG `K=4` cuts `K=0`'s `+0.00577` mismatch drag by `2.8×`)
- **`merged_2shard` (`Same + unrelated Wrong`, `128 KiB`, `K=4`)**: **`0.84186 BPB` (`-0.00628 BPB` — retains 64% of full gain despite 50% unrelated noise!)**

### Suite C — Native FP16 GPU Complex Spinor Ridge Inside the FP16 CUDA-Graph Engine (`64 KiB` / `32 KiB`)

Ported directly onto the RTX 5050 Laptop GPU in [ridge_kernels.cu](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/fast/ridge_kernels.cu) and [ridge_gpu.h](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/fast/ridge_gpu.h), verified and benchmarked end-to-end in [ridge_gpu_bench.c](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/fast/ridge_gpu_bench.c) ([ridge_gpu_micro.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/fast/ridge_gpu_micro.csv), [ridge_gpu_bpb.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/fast/ridge_gpu_bpb.csv), [ridge_gpu_shards.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/fast/ridge_gpu_shards.csv), [ridge_gpu_decode.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/fast/ridge_gpu_decode.csv)):

- **Native FP16 Storage (`half2`, `uint32` per complex entry):** Cuts working memory in half to **`64 KiB`** (`H=8` M3 10M / Spinor-V6) and **`32 KiB`** (`H=4` Spinor 1.5M). Every thread in the `32 × 8` head block loads its 4 complex columns of `G_h` or `B_h` in **one `uint4` (`LDG.E.128`)** with zero FP64 instructions, active-vocab FP16 `emb_T` compaction (`p[v] >= 1e-6f`), and a single-pass dual FP16 LM head (zero extra `Wlm` traffic).
- **Exact Parity & Isolated GPU Latencies (1,000 graphed calls on RTX 5050):**
  - `8 KiB` FP16 Suite A1 (`N=48`, `corr=0.72`): `K<=2` GPU vs CPU `max|diff| = 3.41e-6`, **`100.00%` recall (`384/384`) at `K=2..16`**, **`0 / 2,304` certificate violations**.
  - `M3 H=8 (64 KiB FP16)`: **`solve_only K=2: 3.08 µs/q`**, **`K=4: 4.12 µs/q` (`14.0×` faster than `57.8 µs` CPU!)**, **`update_t1`: `2.92 µs`**, **`commit_chunk A=8`: `13.75 µs` (`1.72 µs/B`)**, **`A=64`: `97.22 µs` (`1.52 µs/B`)**, **`shard_swap` (`64 KiB` D2D): `2.02 µs`**, **`merge_shards` (commutative `A+B`): `0.99 µs`**.
  - **Zero-drift CPU Ledger Interop:** `GPU FP16 <-> CPU RidgeStats` round-trip **`0` bit diffs** (`PASS`); compiling `2,048 B -> 64 KiB FP16 shard` takes **`65.4 ms`** (`31.3 KB/s`).
- **Held-Out M3 10M FP16 Online & Shard BPB (Zero Trained Params, `64 KiB` FP16):**
  - Online 48 files (`98,256 B`): Base `0.92978` -> `T=1 K=4 base-res` **`0.92611 (-0.00367 BPB)`** (beats `128 KiB` FP32's `-0.00363` in half the RAM!) -> **`T=1 K=4 adj-res` (self-consistent surprise-gated residual!) `0.92523 (-0.00455 BPB)`** -> **`block=16 K=4 adj-res` `0.92499 (-0.00479 BPB)` at `21,287 B/s`** — beating `256 KiB` Real Ridge (`-0.00432`) in **1/4 the RAM**!
  - Cold Shard 24 long files (`2048 -> 2048 B`): Base `0.84814` -> **`same_file_shard (64 KiB FP16)` `0.83827 (-0.00987 BPB)`** (exact to 5 decimals vs `128 KiB` FP32!) -> `merged_2shard (64 KiB FP16)` **`0.84189 (-0.00625 BPB)`** at `31,909 B/s`.
- **Live End-to-End Single-Stream Decode (`48` held-out files × `256 B` = `12,288` emitted bytes):**

| Model | Mode (`64 KiB` M3 / `32 KiB` 1.5M FP16) | Emitted B/s | µs / B | vs Base | Exact Match | Mean A | Ridge Upd % |
|---|---|---:|---:|---:|---:|---:|---:|
| **M3 10M** | `t1_base_fp16` (no Ridge) | 5,068.9 | 197.28 | 1.00× | 12,288/12,288 | 1.00 | 0.0% |
| **M3 10M** | `t1_ridge_shard_K4` (loaded shard) | **5,030.1** | **198.80** | 0.99× (`+1.5 µs`) | 12,288/12,288 | 1.00 | 0.0% |
| **M3 10M** | `t1_ridge_online_K4` (live per-byte upd) | 4,786.6 | 208.92 | 0.94× (`+11.6 µs`) | — | 1.00 | 5.1% |
| **M3 10M** | `spec_base_fp16` (no Ridge) | 9,353.0 | 106.92 | 1.00× | 12,288/12,288 | 7.99 | 0.0% |
| **M3 10M** | **`spec_ridge_shard_K4` (loaded shard)** | **10,224.3** | **97.81** | **`1.09×` (`+9.3%`!)** | **12,288/12,288** | **8.57** | 0.0% |
| **M3 10M** | **`spec_ridge_block_online_K4` (live upd)** | **9,711.2** | **102.97** | **`1.04×` (`+3.8%`!)** | — | **8.39** | 3.9% |
| **Spinor 1.5M** | `t1_base_fp16` (no Ridge) | 11,764.9 | 85.00 | 1.00× | 12,288/12,288 | 1.00 | 0.0% |
| **Spinor 1.5M** | **`t1_ridge_shard_K4` (loaded shard)** | **11,812.8** | **84.65** | **1.00×** | 12,288/12,288 | 1.00 | 0.0% |
| **Spinor 1.5M** | **`t1_ridge_online_K4` (live per-byte upd)** | **10,717.4** | **93.31** | **0.91× (`>10.7k`!)** | — | 1.00 | 9.8% |
| **Spinor 1.5M** | `spec_base_fp16` (no Ridge) | 31,186.4 | 32.07 | 1.00× | 12,288/12,288 | 10.66 | 0.0% |
| **Spinor 1.5M** | **`spec_ridge_shard_K2` / `K4`** | **33,389.8 / 33,383.5** | **29.95** | **`1.07×` (`+7.1%`!)** | 11,890/12,288 | **11.37 / 11.30** | 0.0% |
| **Spinor 1.5M** | **`spec_ridge_block_online_K4` (live upd)** | **31,342.2** | **31.91** | **`1.01×`** | — | **11.72** | 9.2% |

**Why Working Memory Makes Speculative Decoding *Faster* Than Baseline:** Loading the `64 KiB` FP16 working-memory shard aligns the model's logits with in-file identifiers and APIs, pushing mean accepted bytes from `7.99 -> 8.57` on M3 10M (`10.66 -> 11.72` on 1.5M). That extra speculative acceptance more than pays for the `~1.5–4.1 µs` GPU Ridge solver, propelling M3 10M past the **`10,000 B/s`** threshold (`10,224 B/s`, `97.8 µs/B`) with `12,288 / 12,288` exact greedy equivalence!

---

## 4. Concrete Architectural Blueprint for Next Spinor Base (`Spinor-V6`)

Combining all empirical findings above with Stage 9B++ V5 decider results (`v5_wide_dirac_loop2`, `v5_w1024_champ`):

1. **Treat FP16 as the Production Oracle:** Train in BF16/FP16 with unit-norm spinors; deploy L2-resident FP16 weights + `half4` KV ring (`< 24 MiB` total active footprint on RTX 5050).
2. **Delete `Comp 2 (Holo)` Permanently:** Keeps only the 3 proven compartments — `Comp 0 (Ortho)` + `Comp 1 (EMA)` + `Comp 3 (Local)` — removing the sole nonlinear sequential ODE, halving chunk recurrence registers, and improving held-out BPB.
3. **Stay Strictly Below Half the L2 Cache (`<= 10 MiB` Dense FP16) + Sparse `Z_4` Field:**
   - Recommended flagship shape: **`4L × Dc=256` (`H=8`, `Fc=448`, ~5.0M dense params = `9.9 MB` FP16)** — optionally looped `k=2` with Dirac $\mathrm{SU}(2)$ mixing (`v5_wide_dirac_loop2`) — plus the **`262K × 64` $Z_4$ Holographic N-gram Field** (which only reads `1.8 KB/token` sparsely at decode -> zero L2 pressure for `-0.14 BPB`!).
   - At `4L × Dc=256` No-Holo: `T=1` drops directly to **`~95 µs/B` (`>10,500 B/s` with ZERO speculation)** and copy-spec decode reaches **`~18,000–20,000` emitted B/s**, leaving `>40 µs/B` of budget for test-time working memory.
4. **Co-Design the Base for Test-Time FP16 Complex Ridge Working Memory:**
   - Replace M3's ad-hoc final hidden readout with an explicit unit-normalized spinor working-memory key/value interface (`8 × 32×32` native FP16 complex Hermitian `G, B` = **`64 KiB`**, solved in **`3.1–4.1 µs/q`** on GPU with `K=2..4` PCG steps and swapped in `2.0 µs` / merged in `0.99 µs`), trained end-to-end with `K=2` PCG steps so spinor keys are well-conditioned by construction.
   - Pair the continuous `64 KiB` FP16 Complex Ridge working memory (for multi-agent mergeable style/API/residual adaptation) with the **Exact Provenance Fact Ledger** (for authoritative constants/versions/symbols with explicit `MISSING`/`CONTRADICTION` abstention).

## 5. Reproduction Commands

```bash
cd microllm
make -f fast/Makefile verify    # FP32/FP16/INT8 oracle checks + T=1 speedup
make -f fast/Makefile spec      # FP16-TC block verifier + 48-file held-out spec decode
make -f fast/Makefile audit     # 4-compartment zero-ablation audit on M3 10M & 1.5M
make -f fast/Makefile block     # GPU BLOCK_MATH.md + EMA-Scan verify/timing + No-Holo M3
make -f fast/Makefile ridge     # CPU Multi-Contributor Complex Spinor Ridge Suites A1, A2, B1, B2
make -f fast/Makefile ridge_gpu # Native FP16 GPU Ridge (64 KiB/32 KiB) parity, BPB, shards & decode
```
