# Spinor Loop Transformer → `Spinor-V8` Actionable Transfer Plan (P0–P2)

**Date:** 2026-12-31  
**Source:** Gemini Neon & Korobochka, *From Non-Local Open Spinor Dynamics to the Looped Transformer* (`evaccorp/spinor_loop_transformer`, Dec 2026, git blob `6f5d3137`, 101 pp. working paper; no upstream code released)  
**Target:** `microllm/v8/` (`Spinor-V8-12L-27M`, `v8_12l_d256_f896_ng65k`) ahead of the fresh Blood corpus pretrain ([missing.md](../../missing.md))  
**Constraints:** Preserve `V=256` pure byte-level invariant (zero BPE/subword tokenizer), `8 GiB` RTX 5050 VRAM budget, and paired file-bootstrap evaluation ([WIKI.md](../../microllm/v8/WIKI.md), [protocol.md](protocol.md)).

---

## Why This Narrow Spec Exists

 Korobochka's working paper shares direct lineage with [CLUES.md](../../CLUES.md), deriving a LayerNorm/RMSNorm-free looped architecture on $S^{D-1}$ under $\mathrm{Spin}^+(D,1)$. Stripping away the paper's biological framing and non-transferable assumptions (its 10M suite uses stride-4 byte patching and co-varies its `MP-2S` optimizer against an AdamW baseline, and its 142M model still scores `3/10` on 8K–15K passkey retrieval), **four concrete mechanisms** directly fix live bottlenecks in `microllm/v8/`.

---

## P0 — Fix Complex Muon $10\times$ Weight-Decay Overdrive & Aspect Starvation (`~30 LOC`, Before Any New Pretrain)

### 1. Exact Bug Diagnosed in `engine_v8.c` / `kernels_v2.cu`

In [`engine_v8.c:L4329-L4412`](../../microllm/v8/engine_v8.c#L4329-L4412) and [`kernels_v2.cu:L5621-L5627`](../../microllm/src/kernels_v2.cu#L5621-L5627):

```c
// engine_v8.c:L4330-4332 & L4372
float scale = sqrtf(fmaxf(1.0f, (float)R / (float)C));
void *aur[] = {&wpr, &xr, &lr_m, &wd_m, &scale, &n}; launch1d(K.muon_apply_update, n, 256, aur);
// where lr_m = lr_muon = 10 * lr_adam (3e-2 vs 3e-3), and wd_m = 0.01f (hardcoded!)

// kernels_v2.cu:L5626
w[i] = w[i] * (1.0f - lr * wd) - lr * scale * x[i];
```

For any complex semi-unitary polar factor $Q = X_r + i X_i \in \mathbb{C}^{R \times C}$ ($Q Q^H = I_R$ when $R \le C$, or $Q^H Q = I_C$ when $R > C$), $\|Q\|_F^2 = \min(R, C)$ across $RC$ complex entries, so its entrywise complex-modulus RMS is **always $1/\sqrt{\max(R, C)}$** (whether tall or wide). Consequently, in `v8_12l_d256_f896_ng65k` (`D=256, F=896, ngd=32`) at base rate $\eta_t = \text{lr\_adam}$:

| 2D Matrix Group | Shape `(R, C)` | Polar Complex RMS | Current `scale` | Actual Step RMS | Actual Weight Decay | Defect |
|---|---|---|---|---:|---:|---|
| `Wq, Wk, Wv, Wo` | `(256, 256)` | `1/16 = 0.0625` | `1.000` | `0.625 η_t` | **`10 η_t · 0.01`** | **$10\times$ WD overdrive** |
| `W1, W2` (FFN up) | `(896, 256)` | `1/√896 = 0.0334` | `√(896/256) = 1.871` | `0.625 η_t` | **`10 η_t · 0.01`** | **$10\times$ WD overdrive** |
| **`W3` (FFN down)** | **`(256, 896)`** | **`1/√896 = 0.0334`** | **`1.000`** | **`0.334 η_t`** | **`10 η_t · 0.01`** | **Starved $1.87\times$ + $10\times$ WD** |
| **`Wng, Wng1, Wngo`** | **`(256, 32)`** | **`1/16 = 0.0625`** | **`√(256/32) = 2.828`** | **`1.768 η_t`** | **`10 η_t · 0.01`** | **Overdriven $2.83\times$ + $10\times$ WD** |

This directly explains why Stage 1 hit a premature Brownian plateau at `lr=3e-3 / muon=3e-2` ([WIKI.md](../../microllm/v8/WIKI.md#L58-L62), Issue #2) while `wd_m = 0.01f` ignored CLI `--wd`.

### 2. Required Code Changes (`P0`)

1. **Moonlight RMS-Matched Update & Decoupled WD (`kernels_v2.cu` + `engine_v8.c`):**
   - Pass `lr_adam` and CLI `wd` (instead of `lr_muon` and hardcoded `0.01f`) to `muon_polar_cx` / `muon_polar_real`.
   - Set symmetric shape scale `scale = c_rms * sqrtf((float)(R > C ? R : C))` so **every** 2D matrix receives uniform complex entrywise update RMS $c_{\text{rms}} \eta_t$ and identical decoupled decay $(1 - \eta_t \lambda_{\text{wd}})$:
     ```c
     // w[i] = w[i] * (1.0f - lr_adam * wd) - (lr_adam * scale) * x[i];
     ```
     *(Note: $c_{\text{rms}} = 0.625$ matches legacy `Wq/W1/W2` step RMS at step 0 while fixing `W3`, `Wng*`, and $10\times$ WD; paper Section 8.2 calibrates $c_{\text{rms}} = 0.45$.)*
2. **Manifold Guardrails (`engine_v8.c`, optional flags `--w3-floor 0.05 --wq-stiefel 0.002`):**
   - **`W3` dead-channel norm floor:** Rescale any column $c \in [0, F)$ of `W3` with complex norm $\|(W_3)_{:,c}\|_2 < 0.05$ back to $0.05$ after update.
   - **Selective Soft-Stiefel on `Wq` only:** Disable WD on `Wq, Wk` (`wd = 0` so `Wk` stays free to allocate unequal plane energy) and blend $W_Q \leftarrow (1 - \rho_t)W_Q + \rho_t \operatorname{polar}_{\text{ex}}(W_Q)$ with $\rho_t = 0.002 (\eta_t / \eta_{\max})$.

### 3. P0 Verification & Acceptance Gate

- **800-Step Iso-Token Shootout (`13.11M` B, `seed=80`, `B=4, GA=4, T=1024`, FP16):**
  Sweep `c_rms ∈ {0.35, 0.45, 0.625}` (+ guardrails on/off) against legacy `v8_12l_d256_f896_ng65k` (`val=1.1430, q4=0.994, 4T_tail=0.9835`).
- **Pass Gate:** Beat legacy `val` and `4T_tail` at step 800 with `0` Clue 3 bad heads (`audit_spectral_clue3.py`) and confirm removal of the step-7,000 noise-floor stall at `lr_adam=3e-3`.

---

## P1 — Three Single-Factor Architecture Shootout Arms (800 Steps Each on Fresh Corpus)

Test each mechanism **individually** on top of the P0 winner before combining.

### P1-A: Chiral-Pair 2:1 GQA (`0.5×` Cold-KV VRAM, Zero Colinear Collapse)

- **Mechanism (Paper Sec. 5.3, Prop. 3):** Pair V8's $H = 8$ complex $\mathbb{C}^{32}$ heads into $4$ doublets $(2d, 2d+1)$ sharing $H_{\text{kv}} = 4$ projected keys/values. Because the paper's real quadrature operator $J$ is simply **multiplication by $i$** on `VC` (`(xr, xi) -> (-xi, xr)` in [`v8_stream.cu`](../../microllm/v8/v8_stream.cu)), set:
  $$k_{2d+1} = i\,k_{2d}, \qquad v_{2d+1} = i\,v_{2d},$$
  coupled inside `Comp 4` via the $2\times 2$ Hermitian Born–Löwdin $\mathrm{SU}(2)$ POVM (`Eqs. 5.9–5.13`) stabilized by the $C^2$ Pauli-radius cap ($R_0 = 3.0, W = 1.0, R_{\max} = 4.0 \implies \kappa(Z_i) < e^8$).
- **Iso-Parameter Budget:** Halving `Wk, Wv` across 12 layers frees `12 × 2 × (2 × 256 × 128) = 1,572,864` floats; reinvest into `F: 896 → 980` (`+1,548,288` floats) to match `27.50M` within `< 0.1%`.
- **Mandatory Control & Gate:** Run paired against **Naive 2:1 GQA** ($k_{2d+1} = k_{2d}$). Pass if Chiral 2:1 GQA beats Naive 2:1 GQA, stays within `<= +0.002 BPB` of full 8-KV V8 at `1K` and `4T_tail`, and halves 64 KiB `BC5_SNORM` cold-KV allocation (`436.6 → ~230 MiB`) and `VState` branch snapshots (`28.6 → ~16 MiB`).

### P1-B: Single-Sphere $\mathrm{Spin}^+(512, 1)$ Möbius Step + Activation-Free Pure Bilinear FFN

- **Mechanism (Paper Sec. 3.3 & Sec. 6.2):**
  1. Replace `cx_rmsnorm` (`norm1`, `norm2`), `dirac_hc`, and head-locked `cx_lie_exp_step` (`(S^{63})^8`) in [`engine_v8.c:L2597-L2656`](../../microllm/v8/engine_v8.c#L2597-L2656) with the **single ambient sphere $S^{511}$** ($\mathbb{C}^{256} \cong \mathbb{R}^{512}$) zero-sqrt conformal Möbius boost $\mathcal{M}_{\tilde{\mathbf{p}}}$ ($\tilde{v}_{\max} = 0.40 \implies \kappa_{\text{conf}} = 5.44\times$, `Eq. 3.5`) + commuting Rodrigues–Cayley gyroscopic precession (`Eq. 3.6`), permitting free cross-head energy allocation.
  2. Replace `swiglu_fwd` in the FFN with the **Activation-Free Pure Bilinear Field** (`Eq. 6.6`):
     $$\mathbf{B}_i^{\text{loc}} = W_{\text{lin}}\mathbf{s}_i + \frac{1}{2\sqrt{D}} W_3\big((\sqrt{D}W_1\mathbf{s}_i) \odot (\sqrt{D}W_2\mathbf{s}_i)\big),$$
     shrinking `F: 896 → 810` (`3 × 2 × 256 × 86 = 132,096` floats saved $\approx 2 \times 256^2 = 131,072$ floats for complex $W_{\text{lin}}$).
- **Pass Gate:** Equal or lower `val` / `4T_tail` BPB vs. P0 baseline, higher coda effective rank $r_{\text{eff}}$, zero NaN steps in FP16 (accumulating $\mathbf{s}_i \in S^{511}$ in FP32), and post-training `W8A8-Block32` drift `< +0.0015 BPB`.

### P1-C: Huginn Prelude–Core–Coda Looped Trunk (Operationalizing `spinor_peel_ode.c` & Curing Clue `B2`)

- **Motivation:** [`spinor_peel_ode.c`](../../microllm/v8/spinor_peel_ode.c) already showed that untied 12L V8 spontaneously collapses into a **3-regime Prelude (`L0`) → Elliptic LLG Core (`L3–L9`, 75–82% rank-1 stencil) → Readout Coda (`L10–L11`)**. Meanwhile, paper Section 7.3 proves why fixed-$R=3$ looped nets blew up at $R=4$ in [`RESULTS.md`](../../RESULTS.md) (ballistic phase-locking + Prop. 6 $(1+\varepsilon)$ Hessian overshoot).
- **Mechanism (Paper Sec. 7.3, Eq. 7.7):**
  - Replace raw-stem `z0` linear injection in [`engine_v8.c:L2660-L2676`](../../microllm/v8/engine_v8.c#L2660-L2676) with `1L` untied Prelude $\mathcal{F}_{\text{pre}}$, `3L` weight-tied Core $\mathcal{F}_{\text{core}}$, and `1L` untied Coda $\mathcal{F}_{\text{coda}}$ (`5` unique blocks, either compact `~13.8M` at `Dc=256` or iso-param `~27.5M` at `Dc=384`).
  - Tie cycle scalars $(\gamma_a, \gamma_m, \lambda_{\text{anc}})$ + optional $\mathrm{SO}(64)^H$ cycle bridge, pin to **post-prelude** Zeeman anchor $\mathbf{S}_{\text{pre}} = \mathcal{F}_{\text{pre}}(\mathbf{S}_0)$, and sample $r_{\text{pre}} \sim \mathrm{Unif}\{0,\dots,5\}$ detached (`stop_grad`) pre-loops + $r_{\text{bptt}} = 2$ full-BPTT cycles per training step.
- **Pass Gate:** Monotonic test BPB improvement across $R = 1 \to 3 \to 6$ (`BPB(R=6) < BPB(R=3)`, zero $R=4\dots 12$ blow-up) and higher `Eve Hard-32` / `Old-88` compile-and-pass rate at test-time $R=6$ vs. $R=3$.

---

## P2 — `10:2` Ewald–TMU Long-Context Hybrid & Gilbert Per-Plane Decay (8K–64K Stage)

Once the P0+P1 dense trunk is locked, upgrade long-context streaming and RLVR retention stability:

1. **Per-Plane Gilbert Damping + Protected Haar Corridors in `Comp 4` (`engine_v8.c:L2441`, `v8_stream.cu`):**
   - Replace scalar per-head `loc_gamma[h]` with per-plane passive decay $\lambda_{h,r} = \operatorname{softplus}(\gamma_{0,h}) + 2\operatorname{softplus}(\alpha_{G,h})|\Omega_{h,r}| + \operatorname{softplus}(\delta_{h,r}) \ge 0$ (`Eq. 5.8`, shifted by $\lambda_{\min,h}$ for overflow-free 64K attention), keeping 2 dedicated $\Omega_{h,r} \equiv 0$ NoPE heads and bounding baseline half-lives inside `[0.68×, 1.50×]` Haar octave corridors so `1K`-window RLVR can no longer erase `8K` retrieval ([WIKI.md](../../microllm/v8/WIKI.md#L82-L87), Issue #7).
   - *(Throughput knob:* Fixing $\alpha_{G,h} = \delta_{h,r} = 0$ inside bulk layers preserves single-GEMM Tensor-Core FlashAttention at $2\times$ speed while keeping protected octave half-lives + NoPE heads.)
2. **Unified `10:2` Ewald Near/Far + Certified `BC5_SNORM` TMU Global Hubs (Paper Sec. 9 × `v8_cert_tmu.cu`):**
   - On **10 of 12 bulk layers**, replace full-window `loc_w = 8192` and unnormalized `add2_inplace` (`Comp 3 EMA + Comp 4`, [`engine_v8.c:L2472`](../../microllm/v8/engine_v8.c#L2472)) with a short hot ring ($r_{\text{ew}} = 128\text{–}256$ B) unified under **one shared Softmax denominator** (`Eq. 9.2`) with the unconditionally positive ($c_\perp = \frac{1}{2\sqrt{2}} < \frac{1}{2}$) $O(1)$-state damped-rotary multipole accumulator (`609` floats/head).
   - On **2 sparse global hubs (`L4, L9`)**, retain full 64 KiB `/43`-certified `CU_AD_FORMAT_BC5_SNORM` TMU cold-KV ([`v8_cert_tmu.cu`](../../microllm/v8/v8_cert_tmu.cu)) + Parzival survival threshold (`tau = 0.05`).
- **P2 Pass Gate:** Cut 64 KiB KV VRAM from `436.6 MiB` to `< 110 MiB` (`< 70 MiB` if combined with P1-A Chiral 2:1 GQA), lift single-stream 64 KiB decode past `1,500 B/s` on RTX 5050, and match or beat 12-layer dense `probe_8k_retrieval.py` (`512B..7.2KB`) and `8K-Live-30` execution scores.
