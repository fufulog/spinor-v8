# Dedicated Research Track: Weight-to-Math Surgery & Composable Analytical Bus

*Created: 2026-12-27. Preserved as a standing first-class research program alongside core Spinor-V7 engineering.*

---

## 1. Core Unresolved Scientific Problem

Forward engineering — hand-deriving an analytical algorithm (Complex Spinor Ridge, Clue Sheet 2, restorative $Z_4$ shift-stack) and embedding it into a neural model — is only half the story.

The **deeper unresolved theoretical and engineering problem** is the **inverse problem**:

> **Given trained weights $W$, real context trajectories $h(x)$, and token-level outputs $p(y \mid x)$, what mathematical theories and specialized surgery tools systematically transform learned weight sub-circuits into *composed pure-math analytical functions* — especially iterative/algorithmic ones whose geometry outperforms standard flat pre-training (as in Looped Transformers)?**

Merely eyeballing weights or claiming an interpretation is not enough: every hypothesized analytical replacement must be **directly checked against the live model's weights, context responses, and token outputs** to verify whether the pure-math form is genuinely faithful, lossless, or strictly superior (especially in extrapolation and sample efficiency).

---

## 2. Two Coupled Research Pillars

### Pillar A — Forward Composability: The Typed Algorithmic Bus (Minimum-Loss Addition)
Before we can iteratively peel weights into analytical modules, the architecture must support **adding new analytical solutions later with minimum loss**:
1. **Isolated Native Manifold ($\mathcal{M}_m$, state $S_m$):** Never inject analytical operators into raw, unnormalized internal Dirac residual coordinates (`evidence/v6/NOTES.md` §2.17 proved mid-layer unnormalized Ridge hurts `-0.00335 BPB`). Each module operates on its own invariant geometry ($S^{63} \times \mathbb{H}_{++}^{32}$, $Z_4$ discrete attractors, RoPE merge-tree, or a contractive Lyapunov energy manifold).
2. **Zero-Init Normalized Boundary Port ($\Pi_m^{\text{in}}, \Pi_m^{\text{out}}, \gamma_m = 0$):**
   - *Structural / stateful read-only solvers* (e.g., $Z_4$ stack/lexer) attach at the **input / post-embedding bus**.
   - *Query-dependent iterative/optimization solvers* (e.g., Complex Ridge, contractive Lyapunov fixed-point loops, exact suffix/copy automata) attach at the **normalized post-`norm_f` readout bus**.
   - Initializing $\gamma_m = 0$ guarantees **exact `0.000000 BPB` disruption at insertion**; causal `nll_bma` / Empirical-Bayes Stein gating guarantees $\le 1$-bit worst-case regret even zero-shot before training.
3. **Contractive Iteration + Built-in Stopping Certificate + Implicit Backward:**
   - Unconstrained weight-tied loops drift off-manifold (`NOTES.md` §2.10). Only provably contractive / restorative / energy-minimizing maps extrapolate reliably when iterated deeper ($K \to 2K \to 4K$).
   - Differentiate at the fixed point via the Implicit Function Theorem (`O(1)` activation memory in loop depth $K$, matching `cx_ridge_mem32_bwd`).
4. **Controlled Pre-Training A/B Protocol:**
   - Measure **positive, negative, and interference effects** of each analytical module during matched pre-training (equal bytes, equal seed, equal FP16, strict finite-diff `verify`), AND verify hot-plug addition onto an already-trained base with minimal loss to prior capabilities.

### Pillar B — Inverse Discovery: Specialized Weight-to-Math Surgery Tools
Build a dedicated toolkit whose sole purpose is **inspecting trained Spinor checkpoints and converting discovered sub-circuits into verified pure math**:

1. **Gauge-Canonicalization & Principal-Axis Decomposer (`surgery_canon`):**
   - SGD hides clean analytical operators behind arbitrary basis rotations and $U(1)/\mathrm{SU}(2)$ gauge choices.
   - Automatically rotate complex/Dirac/Ortho/EMA/attention weights into canonical bases (SVD, Schur, Takagi, polar/Cartan decomposition, eigen-phase spectra, rotor angle & decay histograms) to expose low-rank, sparse, block-diagonal, circulant, or Lie-algebraic structure.
   - *Historical precedent already proven here:* `arch_audit.c` exposed `Holo` gain collapse (`0.04–0.09` -> permanent deletion improved BPB); 32-head causal reset isolated `L3 H1`'s `R=I` length-clock (`-2.00 BPB` recovery); `audit_far_attn.c` exposed the 6 empirical long-range heads despite static biases predicting `0/48`.
2. **Context-Response & Dynamical-System Identifier (`surgery_dyn`):**
   - Record real forward trajectories $(x_t, h_t, \Delta h_t, \text{logits}_t)$ on held-out Blood contexts.
   - Test candidate mathematical structures quantitatively against observed responses:
     - **Manifold / Symmetry tests:** unit-sphere / $U(1)$-equivariance, discrete lattice attraction ($Z_n$), low-rank subspace confinement, commutator / Lie-bracket closure.
     - **Dynamical / Algorithmic fits:** Koopman / DMD linear spectral modes, sparse symbolic regression (SINDy) on canonical coordinates, Lyapunov energy monotonicity $E(h^{(k+1)}) < E(h^{(k)})$, Krylov / CG / Newton / Bellman fixed-point residuals.
3. **Surgical Graft & Token-Output Verification Harness (`surgery_graft`):**
   - Given a hypothesized pure-math replacement $\mathcal{A}^*$ for a target sub-circuit (layer, head, channel subspace, or loop), splice $\mathcal{A}^*$ directly into the live checkpoint and measure:
     1. **Subspace activation fidelity:** relative $L_2$ and cosine error vs the original learned sub-circuit across held-out contexts.
     2. **Token-level output fidelity:** logit max-abs / KL divergence, top-1 greedy match rate, and per-position BPB delta (`0..1K`, `1K..4K`, `4K..8K`) vs both the **original model** and the **zero-ablated subspace** (proving the sub-circuit actually mattered and the pure-math graft captures or exceeds its function!).
     3. **Out-of-distribution / length / depth extrapolation:** check whether the analytical graft *beats* the original learned weights outside the training window (as sparse Clue 2 beat exact `8192` on `V7-10K`, and as `ortho_rot=1` + Ridge beat `R=I` at `4T`).
     4. **Functional verification (strictly separate from BPB):** `blood check` / `blood test` impact on the 18-task benchmark.
4. **Iterative Residual Peeling ("Shrink-and-Expose Loop"):**
   - Once a surgical graft passes verification and is locked onto the Typed Algorithmic Bus, **freeze the analytical module**, strip the redundant neural weights, and continue training the smaller residual boundary-condition core — lowering parameter count and exposing the *next* latent analytical mechanism in the remaining weights.

---

## 3. Open Theoretical Questions to Investigate Explicitly
1. **Identifiability under Composition:** When multiple analytical operators compose ($f_K \circ \dots \circ f_1$), what spectral or Jacobian invariants distinguish a single iterative algorithm (Looped Transformer fixed point) from heterogeneous sequential feature maps?
2. **When Does Exact Math Hurt Pre-Training?** If an analytical shortcut solves an easy statistical pattern too early (e.g., exact copying), does it *free* neural capacity for harder reasoning or *starve* early layers of gradient signal? Must be measured empirically in matched pre-training A/Bs, never assumed.
3. **Gauge-Invariant Surgery:** How do we define canonical coordinates across Spinor's coupled `(Left, Right)` Dirac streams, Ortho rotors, and `A0`-Ridge so that a surgical replacement in layer $l$ composes cleanly without breaking downstream phase/norm conventions?
4. **Certificate-Guided Discovery:** Can we automatically rank every head/channel in a trained checkpoint by *"approximation gap to nearest simple analytical family"* (zero-op, pure decay, pure shift/copy, discrete attractor, linear Kalman/RLS, sparse retrieval) so surgery targets the highest-yield sub-circuits first?

---

## 4. Concrete Starting Order & First Empirical Results (CPU Suite Completed 2026-12-27)

1. **`surgery_canon` (`microllm/v7/surgery_canon.c`, [surgery_canon_v7.log](../../microllm/runs/v7/surgery_canon_v7.log)) — DONE:**
   - Profiled `V7-10K`, `V7-4K`, and `Coder-v2`: `A0` is low-rank (`r_eff = 11.9–13.6`, `51–55%` of `V7-4K`'s shift in rank 4); Ortho `SL(2,C)` rotors are hyperbolic-boosted (`|eta|/|om| = 5.6–57.4×`) and bimodal (`median t1/2 = 5.2–7.1 B`, `max s1 = 0.9992`); Dirac `L3–L4` collapsed to identity (`-2.0°/+0.78°`, `|readR|=0.085`); `17/48` EMA heads fell below `|eg| < 0.08`.
2. **`surgery_graft` (`microllm/v7/surgery_graft.c`, [surgery_graft_v7_4k_val.csv](../../microllm/runs/v7/surgery_graft_v7_4k_val.csv), [surgery_graft_v7_4k_test.csv](../../microllm/runs/v7/surgery_graft_v7_4k_test.csv)) — DONE:**
   - Verified on live `V7-4K` (`16 × 2,048 B`, `loc_w=2048`): `svd_A0_rank16` (`test +0.00006 BPB, KL=0.00001 bit, 99.93% Top-1`), `svd_A0_rank08` (`+0.00015, KL=0.00005`), `dirac_L3_L4_id` (`+0.00006, KL=0.00008, 99.73%`), `prune_ema_lt0.05` (`12/48`: `+0.00011, KL=0.00016`), `prune_ema_lt0.08_17h` (`17/48`: `+0.00052, KL=0.00042` vs `prune_ema_ALL_48h +0.40864`). Stacking all three (`combo_ema17_A0r16_dirac`) stayed strictly additive (`KL = 0.00050` vs sum `0.00051`).
   - **Falsified pure-$\mathrm{U}(2)$ Ortho:** `ortho_pure_U2` regressed `+0.01826 val / +0.01633 test` (`KL = 0.01731`), proving the hyperbolic boosts $\eta$ are load-bearing.
   - **Verified causal BMA safety bound:** Naive linear `A_copy` mix on `V7-4K` was auto-rejected (`avg_w=0.000`), capping loss to the exact theoretical `1 bit / 2048 B = +0.00049 BPB`.
3. **`surgery_dyn` (`microllm/v7/surgery_dyn.c`, [surgery_dyn_v7_4k_test.csv](../../microllm/runs/v7/surgery_dyn_v7_4k_test.csv)) — DONE:**
   - Discovered **`48/48` Ortho state matrices $M_{l,h}(t)$ are rank-1 dominated** (`53.0%–95.1%` Frobenius energy in $\sigma_1^2$; `L4 H1` Ortho = `0.1%`, `L5 H1` = `4.4%`).
   - Identified a self-organized **Looped-Transformer interior core (`L1->L4`)**: positive adjacent-step alignment (`cos(dh_l, dh_{l+1}) = +0.425, +0.360, +0.222`), contractive step ratios (`1.33 -> 0.56 -> 0.52`), and steady Dirac alignment (`cos(L,R) = +0.47..+0.48`), flanked by `L0` input lift and `L5` readout.
4. **Controlled Typed Algorithmic Bus Pre-Training, Placebo Controls & 3-Stage Sequential Hot-Plug (`v7/bus_pretrain_cpu.c`, `v7/bus_pretrain_v2.c`, [bus_pretrain_cpu.csv](../../microllm/runs/v7/bus_pretrain_cpu.csv), [bus_pretrain_v2.csv](../../microllm/runs/v7/bus_pretrain_v2.csv)) — DONE:**
   - Verified exact causality (`0.00`), exact Wirtinger + `O(1)`-mem implicit gradients (`<= 6.09e-3`), and exact **`0.00e+00`** step-0 perturbation at every plug-in event.
   - **Placebo-controlled `1,500`-step findings (`3.07M` B, 2 seeds):**
     - `A_lyap` beat parameter-matched `placebo_lyap` (`774` params) by `+0.00850 BPB` on locked `test` (`+0.00305` vs `-0.00545`) and showed strictly monotone Krylov-CG loop convergence at $\kappa(H) \approx 20$: `K=1: 2.71523 -> K=2: 2.64153 -> K=3: 2.63093 -> K=4: 2.62919 -> K=8: 2.62895 -> K=16: 2.62894 == exact` (zero infinite-depth drift).
     - **Important Negative Finding (Placebo Catch):** Mid-file-reset stateful `A_Z4` trailed matched byte-hash `placebo_Z4` on locked `test` on both seeds (`-0.00863` vs `+0.00104` seed 42; `+0.00816` vs `+0.01307` seed 137) because random `T=128` offsets desynchronize the parser stack. Stateful parser buses MUST be initialized from `pos=0` (or carry explicit sync uncertainty).
     - `plus_ALL` beat `base` by `+0.15134` (seed 42) and `+0.16692` (seed 137) on locked `test` (`+0.205–+0.210` `val`) at `+1.8%` step time.
   - **Sequential 3-Stage Hot-Plug Law (`base_1500` $\to$ `+300` `A_Z4` $\to$ `+300` `A_lyap` $\to$ `+300` `A_copy` vs `base_2400`):** Exact `0.00e+00` perturbation on all 3 plug-ins, cumulative `+0.04784 BPB` locked `test` gain (`2.57248 -> 2.52464`), and **`+0.00165 BPB` BETTER backbone retention** (`2.57083` vs `2.57248`) when all 3 modules are unplugged — solving the from-scratch co-adaptation trade-off (`-0.220` in `plus_ALL` v1)!
5. **Surgery v4–v8 — Grand Unified Closed-Form Reduction on Real `41.2M` `V7-4K` (`surgery_ortho_rank.c`, `surgery_gauge.c`, `surgery_extract.c`, `surgery_grand.c`, `surgery_grand_4k.c`) — DONE:**
   - **v4 (Online Ortho Rank):** Projecting all 48 $32\times 32$ Ortho states to **rank 8 (`4×` compression)** cost only **`+0.00011 BPB` (`KL=0.00014, 99.67% Top-1`)** on locked `test` (vs `+0.28715` zero-Ortho).
   - **v5 (Gauge Audit):** Muon dense matrices (`Wq..Wo, W1..W3`) are full-rank (`r_eff=142–189/256`) and distinct under $U(256)$ Procrustes (`0.72–0.92`) — surgery targets dynamical/memory operators, not dense Muon weights.
   - **v6 (EMA-8 $\to$ Pure Static 8-Pole LTI):** All 48 EMA heads have flat softmax entropy (`n_eff=5.46–7.97/8`); replacing ALL 48 query-gated softmaxes (`24,576` `eR/eI` prototypes deleted!) with a static 8-pole LTI linear filter cost only **`+0.00014 BPB` (`KL=0.00061, 99.39% Top-1`, `99.97%` of EMA's `+0.40864 BPB`)**. `22/48` Local Attention heads have static Toeplitz $R^2 > 0.50$ (`9/48` pure 16-tap convs at `+0.00137 BPB`, `-15%` CPU time).
   - **v7 (`4WAY` & `5WAY` Simultaneous Reduction, `16×1024 B` locked `test`, ZERO retraining):** `4WAY` (`ema_LTI_48h + ortho_rank_8_48h + A0_rank_16_8h + dirac_L3_L4_id`) = **`+0.00049 BPB` (`KL=0.00091, 99.19% Top-1`)**; `5WAY (+loc_conv16_pure)` = `+0.00193 BPB`.
   - **v8 (`4K`-Horizon `4WAY + A_copy_12p`, `16×4096 B` locked `test`):** `4WAY` held at `4K` (`+0.00102 BPB`, `KL=0.00104`, `99.21%` Top-1); adding strictly convex **12-parameter** distance-split `A_copy` (zero extra KV cache) made **`4WAY + A_copy_12p` (`0.79387`) BEAT unmodified `41.2M` `V7-4K` (`0.80019`) by `-0.00633 BPB` overall (`-0.01120` on `2K..4K`)**, while `orig + A_copy_12p` (`-0.00748`) captured `31.4%` of the `4×`-KV `loc_w=4096` oracle (`-0.02379`).
6. **`Spinor-V8` From-Scratch Surgical Proof (2-Seed Ablation) & SM 12.0 Zero-Barrier CUDA Kernels (`v8_proto_cpu.c`, `v8_proto_ablation.c`, `fast/v8_kernels.cu`) — DONE:**
   - Verified on `2L × Dc=64` across 2 seeds (`42, 137`): `EMA-LTI + Hybrid Local (2-Conv / 2-Attn)` beat `V7_full` cleanly (`+0.04304 BPB` locked `test`, `2×` less state); one-sided $\mathrm{SL}(2,\mathbb{C})$ DeltaNet-Ortho revealed an **absolute rank invariant $r^* = 8$ slots/head** (`1S8` matched full `1S16` at `2.19403` vs `2.19584`, `1.14×` faster); **`V8_1S8_BUS` hit `+0.12060 val / +0.09281 test` (`2.13481` vs `2.22762`) at `1.10×` speed and `2×` smaller state**.
   - CPU NVRTC (`compute_120`) verified `fast/v8_kernels.cu` (`0` warnings): `v8_ortho_lr8_ema_lti_fused` (1 warp/head, `32` state regs/thread) compiles to **`0` barriers, `0` shuffles, `0` spills, `0` `ex2` softmaxes, `0 B` smem**; `v8_ortho_lr8_wy16` (`0` spills) verified to `2.29e-16` parity.
7. **Pillar C — Suboptimal Zero-SGD Analytical Programs as Frozen Typed Bus Priors (`analytic_subopt_bus.c`, `bus_pretrain_v3.c`, `bus_pretrain_v4.c`) — DONE:**
   - Motivated by Jiayi Weng's *Beating Neural Nets with Code* (`Fisher vectors + Ridge` = `81.15%` CIFAR-100 / `66.0%` ImageNet-1K): even deliberately suboptimal, zero-SGD programs (`0.68 s` 1-pass `HashLM-5` `2.785 BPB` + `3.95 s` closed-form `Fisher-Ridge` `5.274 BPB`) frozen onto a zero-init Typed Bus let a **`6,704`-param neural core (`Dc08`, `8–18 s` CPU)** reach **`2.20357 BPB`** on locked `blood_test.bin` — beating a **`17.5×` larger (`117K`) pure neural model (`2.39439`) by `+0.19082 BPB`** and even edging **`30×` larger (`200K`) `V7_full` (`2.22762`)**, flattening the `17.5×` shrink penalty by **`4.9×`** (`+1.109 -> +0.228 BPB`), while `Dc48 + frozen_HLM` broke `2.00 BPB` (`1.96385`, `+0.43054 BPB`).
   - Bus v4 also proved `lyap_randK1234` (zero Cholesky) eliminates fixed-`K2`'s `K=1` cliff (`2.637 -> 2.374`) and beats `lyap_exact` (`2.37443` vs `2.38905`), while `6`-param `A_ridge` raises the 4-module Shrink-and-Expose bus strictly across all scales (`+0.09084` at `Dc48` to `+0.20448 BPB` at `Dc08`).
8. **Next GPU Steps (Post-Reboot):**
   - Train full-6L `Coder-v3` (`data/blood_coder_v3_tr.bin`) -> verify Phase 3 `stream_far_bench` -> train flagship **`Spinor-V8`** (`EMA-LTI + 1S8 Ortho + Hybrid Local + A0-Ridge + A_copy_12p`) using `fast/v8_kernels.cu`!
