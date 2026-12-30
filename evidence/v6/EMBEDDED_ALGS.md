# Embedded Analytical Algorithms for Spinor V6

Neon · 27 December 2026 · Companion to [RIDGE.md](RIDGE.md), [NOTES.md](NOTES.md), and [LOOPS.md](../daughter/LOOPS.md).

This note records three analytical constructions derived for the Spinor V6 Complex Ridge / $Z_4$ architecture, along with exact CPU verification receipts and honest boundaries of what each construction proves.

---

## 1. Learned-Prior Tikhonov Ridge & Zero-Cost Inference Identity (`V6.5` design)

### Motivation (from Proven Fact 1.2)
On 64 validation files (`blood_v6_ridge_5m.bin`, [shards_val.summary.csv](../../microllm/runs/v6/v6_ridge_5m/shards_val.summary.csv)), a frozen 64 KiB shard from a **foreign** file (`+32` shift) beat `mute` by **`+0.01857 BPB`** (`64/64` files), accounting for `67%` of `same - mute` (`+0.02757 BPB`), while file-specific transfer `same - foreign` was **`+0.00900 BPB`** (`63/64` files). Because V6 minimizes $\sum \|A p_j - v_j\|^2 + \lambda_h \|A\|_F^2$ with zero prior ($A_0 = 0$), every file shard must spend observations and regularization budget reconstructing the corpus-stationary linear readout $\bar A_h$.

### Exact Identity
Replace the zero prior with a per-head static complex prior $A_{0,h} \in \mathbb{C}^{32\times 32}$ (`16,384` floats = `32 KiB` FP16 across all 8 heads):

$$
\min_{A \in \mathbb{C}^{32\times 32}} \sum_{j<s} \| A p_j - v_j \|_2^2 + \lambda_h \| A - A_{0,h} \|_F^2
\implies
A^* = (B + \lambda_h A_{0,h})(G + \lambda_h I)^{-1}.
$$

**Theorem (Zero-Cost RLS Initialization):** Initializing the exact Sherman–Morrison RLS recurrence at $(P_0, A_0) = (\lambda_h^{-1} I, A_{0,h})$ and running the **identical** update
$$
u = P p,\quad d = 1 + p^\dagger u,\quad
P \leftarrow P - \frac{u u^\dagger}{d},\qquad
A \leftarrow A + \frac{(v - A p) u^\dagger}{d}
$$
produces $P_n = (G_n + \lambda_h I)^{-1}$ and $A_n = (B_n + \lambda_h A_{0,h}) P_n$ identically for all $n \ge 0$. **Inference cost delta: zero FLOPs, zero memory, zero extra kernels.**

**Exact Training Wirtinger Gradients (for chunk-16 Cholesky):**
Let $u_t = (G_c + \lambda_h I)^{-1} p_t$, $r_t = \alpha_h (\partial L / \partial x'_t)$, and $a_t = (G_c + \lambda_h I)^{-1} (B_c + \lambda_h A_{0,h})^\dagger r_t$. Then:
$$
\frac{\partial L}{\partial A_{0,h}} = \lambda_h \sum_{c, t \in c} r_t u_t^\dagger,
\qquad
\frac{\partial L}{\partial \lambda_h} = \operatorname{Re}\!\left\langle A_{0,h}, \sum_{c,t} r_t u_t^\dagger \right\rangle - \sum_{c,t} \operatorname{Re}(a_t^\dagger u_t).
$$
On chunk $c=0$ ($G_0 = B_0 = 0$), $a_t = A_{0,h}^\dagger r_t$, so $\partial L / \partial \lambda_h = 0$ identically and $\partial L / \partial A_{0,h} = \sum_{t<16} r_t p_t^\dagger$.

**Verification ([alg_merge.c](../../microllm/v6/alg_merge.c), [alg_prior_gradcheck.c](../../microllm/v6/alg_prior_gradcheck.c)):** On `N=2032`, `corr=0.72`, non-zero $A_0$, FP64 RLS vs exact Cholesky gave `rel(P) = 7.140e-15`, `rel(A) = 7.477e-15`. Full 3-chunk central finite-difference Wirtinger gradcheck (`eps=1e-6`, including chunk `c=0` where $G_0 = B_0 = 0$) passed `< 3.7e-9` across all five parameter groups (`raw_lam: 1.56e-9`, `alpha: 2.70e-9`, `A0: 2.11e-9`, `phi: 3.64e-9`, `emb: 2.02e-9`).

**End-to-End GPU Training Verification (1,500 steps, `blood_v3`, seed 0, FP16, [v65_val_compare.csv](../../microllm/runs/v6/v65_val_compare.csv), [v65_test_compare.csv](../../microllm/runs/v6/v65_test_compare.csv)):**
- `v6_prior_5m` (`+ A_{0,h}` only, zero extra inference FLOPs/RAM): improved screened `val` by **`+0.00247 BPB`** (`1.02461 -> 1.02214`, `159/243` wins), screened `test` by **`+0.00284 BPB`** (`1.02815 -> 1.02532`, `[0.00184, 0.00386]`, `148/230` wins), more than doubling the Ridge gain over `v6_noholo_5m` (`+0.00203 -> +0.00487` test), and boosted file-specific cold-swap `same - foreign` by `+17%` (`+0.00900 -> +0.01051`, `63/64`).
- `v6_prior_rot1_5m` (`+ A_{0,h}` + contractive `ortho_rot=1`): improved screened `val` by **`+0.00709 BPB`** (`1.01752`, `188/243` wins) and screened `test` by **`+0.00642 BPB`** (`1.02173`, `[0.00523, 0.00760]`, `175/230` wins), boosted `same - foreign` by **`+34%`** (`+0.01206`, `62/64`), and matched `T=1`/`T=16` streaming speed (`86.55 / 233.13 µs`, `0/1,152` greedy mismatches). Honest trade-off: higher learned `alpha` (`1.08..1.15`) amplified unscreened foreign-shard drag (`foreign_live - live = -0.00536`).

---

## 2. Exact Dual Woodbury / Kalman Fusion of Compiled `64 KiB` `.srls` Shards

### Problem
[RIDGE.md](RIDGE.md) notes that additive sufficient statistics $(G, B)$ sum cleanly, whereas compiled RLS matrices $(P, A)$ cannot be summed directly. Re-reading raw source files to rebuild $(G, B)$ loses the benefit of standalone `64 KiB` `.srls` Daughter artifacts.

### Exact Algebraic Fusion Formula
Given two compiled shards $(P_1, A_1)$ and $(P_2, A_2)$ with $P_k^{-1} = G_k + \lambda I$ and $A_k P_k^{-1} = B_k + \lambda A_0$, we seek the weighted merge $(P_w, A_w)$ satisfying
$$
P_w^{-1} = w_1 G_1 + w_2 G_2 + \lambda I, \qquad
A_w P_w^{-1} = w_1 B_1 + w_2 B_2 + \lambda A_0 \qquad (w_1, w_2 > 0).
$$
Multiplying $P_w^{-1}$ on the left by $P_1$ and on the right by $P_2$ avoids inverting $P_1$ or $P_2$:
$$
M_w := w_1 P_2 + w_2 P_1 + (1 - w_1 - w_2)\lambda P_1 P_2,
$$
$$
P_w = P_2 M_w^{-1} P_1, \qquad
A_w = w_1 A_1 (M_w^\dagger)^{-1} P_2 + w_2 A_2 M_w^{-1} P_1 + (1 - w_1 - w_2)\lambda A_0 P_w.
$$

**Special cases:**
- **Exact Disjoint Union ($w_1 = w_2 = 1$):** $M_{12} = P_1 + P_2 - \lambda P_1 P_2$. Counts the prior $\lambda I$ exactly once (never twice).
- **Convex Harmonic Fusion ($w_1 + w_2 = 1$):** The prior term vanishes identically! $M_w = w_1 P_2 + w_2 P_1$ is strictly Hermitian positive definite, solved by Hermitian Cholesky with **zero dependence on $\lambda$ or $A_0$**.

### Empirical CPU Verification ([alg_merge.c](../../microllm/v6/alg_merge.c), [srls_merge.c](../../microllm/v6/srls_merge.c))
- **FP64 exactness (`corr` 0.00–0.99, `N` 64–4096, `union` & `convex`, $A_0 \neq 0$):** max relative error `6.7e-16` to `1.8e-13`.
- **Native FP16 `64 KiB` quantized shards:** `rel(P) = 8.9e-5` to `3.75e-4`, `rel(A) = 1.75e-4` to `3.18e-4` (at the FP16 quantization floor).
- **8-shard associative binary tree merge in FP16 (`16,256` total writes, re-quantized after every merge):** `rel(P) = 1.44e-3`, `rel(A) = 4.29e-3`; tree-vs-fold associativity diff `4.50e-4` / `7.05e-4`.
- **Extreme conditioning boundary (honest comparison vs naive $P_1^{-1} + P_2^{-1} - \lambda I$):**
  - At `N = 50,000, corr = 0.999, lam = 1.2`, FP64 naive inversion and Woodbury tie (`rel(P) = 1.222e-4`, `rel(A) = 2.535e-4`).
  - Under FP16 eigenvalue underflow (`P1[0,0] = 1e-8 -> 0.0` in FP16, representing an authoritative / infinite-precision constraint): naive inversion **fails (`ok=0`, singular)**, whereas Dual Woodbury **succeeds (`ok=1`) and recovers the exact authoritative value `A[0,0] = 0.800 + 0.200i` with `P[0,0] = 0.0`**.
- **Real `.srls` self-idempotency (`srls_merge convex 0.5 0.5` on `runs/v6/v6_ridge_5m/shards_val.csv.srls`):** `max|dP| = 7.75e-6`, **`max|dA| = 0.000e+00`** across all 16,384 FP16 entries.

### Real-Model GPU Verification on `blood_v6_ridge_6k.bin` ([pkg_shards.c](../../microllm/v6/pkg_shards.c))
1. **Disjoint Split-Span Algebraic Reconstruction (`64` files × `2,048 B` held-out suffix `[2048..4096)`):** Compiling `[0..1024)` and `[1024..2048)` independently into two `64 KiB` `.srls` shards and merging on CPU via Dual Woodbury (`union`, zero text re-read):
   - `val` ([split_val.log](../../microllm/runs/v6/v6_ridge_6k/split_val.log)): `wb_union` (`0.83418`) beat ground-truth `full_2048` (`0.83455`, `+0.00037 BPB`, `60/64` wins) and beat `half_A` (`0.83546`, `+0.00128`, `53/64`); recency-only `half_B` (`0.83388`) slightly edged `wb_union` (`-0.00030`, `25/64`).
   - `test` ([split_test.log](../../microllm/runs/v6/v6_ridge_6k/split_test.log)): `wb_union` (`0.85906`) beat `full_2048` (`0.85935`, `+0.00029 BPB`, `57/64` wins) and beat `half_A` (`0.86032`, `+0.00126`, `54/64`); recency-only `half_B` (`0.85881`) edged `wb_union` (`-0.00025`, `27/64`).
2. **Leave-One-Out Cross-File Blood Package Transfer (`219` unseen `val` files / `51` packages; `204` unseen `test` files / `56` packages):** Merging up to 4 sibling files (strictly excluding target) into one `64 KiB` `.srls` shard via Dual Woodbury:
   - `val` ([pkg_val.log](../../microllm/runs/v6/v6_ridge_6k/pkg_val.log)): `same_pkg_merged` (`0.91710`) beat `foreign_merged` (`0.91843`) by **`+0.00132 BPB`** (`[0.00105, 0.00164]`, `174/219` wins), beat single-sibling `same_pkg_1` (`0.91760`) by **`+0.00050 BPB`** (`[0.00032, 0.00070]`), and `same_pkg_live` (`0.91663`) beat fresh `live` (`0.91709`) by **`+0.00047 BPB`** (`139/219`).
   - `test` ([pkg_test.log](../../microllm/runs/v6/v6_ridge_6k/pkg_test.log)): `same_pkg_merged` (`0.93753`) beat `foreign_merged` (`0.93897`) by **`+0.00145 BPB`** (`[0.00111, 0.00183]`, **`158/204` wins**), beat `same_pkg_1` (`0.93806`) by **`+0.00054 BPB`** (`[0.00026, 0.00090]`), and `same_pkg_live` (`0.93705`) beat fresh `live` (`0.93795`) by **`+0.00090 BPB`** (`[0.00062, 0.00119]`, **`146/204` wins**; `+0.00825 BPB` on `first256`).

---

## 3. Analytically Compiled Complex $Z_4$ Spinor Shift-Stack + Blood Lexer (`LOOPS.md` pattern)

### Construction
Directly compiles a finite-depth (depth 30) balanced-delimiter stack (`{}`, `()`, `[]`) + 5-state Blood lexer (`CODE`, `STRING`, `CHAR`, `LINE_COMMENT`, `BLOCK_COMMENT` + escape/slash/star/error flags) into a single `32`-dim complex spinor vector $z_t \in (\mathbb{Z}_4 \cup \{0\})^{32}$ with zero learned weights:
- Slot `0`: lexer mode in $Z_4 \cup \{0\}$; slot `31`: sub-state / error flag; slots `1..30`: stack contents (`{` $\mapsto +1$, `(` $\mapsto +i$, `[` $\mapsto -1$).
- Transition: gated combination of unitary shifts $\{I, S_+, S_+^\dagger\}$ controlled by ReLU threshold indicators (`4(x - 3/8)` clipped to `[0, 1]`, margin `0.25`) followed by coordinatewise $Z_4 \cup \{0\}$ discrete state restoration $\mathcal{Q}(z_k)$.
- **Parseval depth identity:** $\|z_{1..30}\|_2^2 = \text{exact integer nesting depth } d$.

### Empirical CPU Verification ([alg_spinor_stack.c](../../microllm/v6/alg_spinor_stack.c))
1. **Exhaustive length `0..7` delimiter strings (`335,923` strings) with continuous perturbation `|dz| <= 0.20` injected at EVERY step:** **`335,923 / 335,923` exact**.
2. **10,000-step depth-30 rollout with `|dz| <= 0.20` per step:** **`10,000 / 10,000` exact** (zero error drift).
3. **Real Blood corpus (`data/blood_val.bin`, `280` files, `8,593,229` bytes, `0.15` noise/step):**
   - **`280 / 280` (`100.00%`)** exact agreement with explicit reference stack+lexer.
   - **`187,476 / 187,864` (`99.7935%`)** forced-closer accuracy in `CODE` mode (`278/280` balanced; `1` doc tripped on Blood lifetime `'a` vs char-literal syntax — honest lexer limitation).
   - Wired as optional `--z4-guard` arm in [code_v6.c](../../microllm/v6/code_v6.c) for separate functional spec-to-code ablation (never mixed into BPB or raw parent numbers). **Measured result on `blood_v6_ridge_6k.bin` (`seed 42`, [code_seed42.log](../../microllm/runs/v6/v6_ridge_6k/code_seed42.log)):** strictly neutral (`47/144` checked, `0/18` pass vs `47/144`, `0/18` unguarded `v6_live_ridge`; `v6_muted` got `39/144`, `0/18`). Delimiter closer mismatch is not the limiting bottleneck to semantic `blood test` passes.

---

## 4. Zero-Parameter Online Shard Trust Gating & Prior Shrinkage (`V6.5` extension)

### Motivation (from Proven Fact 1.5)
Higher learned `alpha` (`1.08..1.15`) in `V6.5` boosted file-specific transfer `same - foreign` by `+34%` (`+0.00900 -> +0.01206 BPB`), but simultaneously amplified unscreened foreign-shard poisoning (`foreign_live - live = -0.00536 BPB`, `4/64` wins). We need a strictly causal, zero-free-parameter mechanism that suppresses wrong shards (`w -> 0`) while retaining helpful shards (`w -> 1` on same-file, optimal `w in (0, 1)` on sibling-package).

### Exact Analytical Constructions
1. **Exact Prior Shrinkage (`wb_shrink_memory`, [woodbury_merge.h](../../microllm/v6/woodbury_merge.h)):**
   Shrinking a compiled `64 KiB` shard $(P_1, A_1)$ toward the model prior $(\lambda^{-1} I, A_0)$ with weight $w \in [0, 1]$ ($P_w^{-1} = w G_1 + \lambda I$, $A_w P_w^{-1} = w B_1 + \lambda A_0$) simplifies via the commuting Hermitian PD matrix $Q_w = w I + (1 - w)\lambda P_1$:
   $$P_w = Q_w^{-1} P_1, \qquad A_w = A_0 + w (A_1 - A_0) Q_w^{-1}.$$
   More generally, combining a live stream $(P_{\text{cur}}, A_{\text{cur}})$ with a static candidate shard $(P_s, A_s)$ at trust weight $w \in [0, 1]$ via Dual Woodbury (`w1 = 1, w2 = w`) produces $P_{\text{comb}}^{-1} = G_{\text{cur}} + w G_s + \lambda I$, $A_{\text{comb}} P_{\text{comb}}^{-1} = B_{\text{cur}} + w B_s + \lambda A_0$ in a single `64 KiB` FP16 state.
   - **Real V6.5 `.srls` identity test (`blood_v6_prior_rot1_5m.bin`, `a0=1`):** `shrink(1.0) vs orig` `max|dP|=0, max|dA|=0`; `convex(0.5, 0.5) vs orig` `max|dP|=8.11e-6, max|dA|=0`; **`union(shrink(0.5), shrink(0.5)) vs orig`** **`max|dP|=3.05e-5, max|dA|=2.44e-4`** (1 FP16 ULP), confirming exact $A_{0,h}$ accounting.

2. **Sandwich Empirical-Bayes Stein Gate (Zero LM-Head Calls, 5 Floats of State):**
   On each observed transition $(p_t, v_t = E_{y_t})$ prior to chunk update, define live residual $e_{t,h} = v_{t,h} - A_{\text{cur},h} p_{t,h}$ and shard delta $d_{t,h} = (A_{\text{shd},h} - A_{\text{cur},h}) p_{t,h}$, with token scalars $s_t = \sum_h \alpha_h^2 \operatorname{Re}\langle e_{t,h}, d_{t,h}\rangle$ and $q_t = \sum_h \alpha_h^2 \|d_{t,h}\|_2^2$. Maintaining only 5 running sums $(S, Q, SS, SQ, QQ)$ yields the scale-invariant heteroskedasticity-robust OLS estimate $\hat w = S/Q$, sandwich variance $\widehat{\operatorname{Var}}(\hat w) = \frac{n}{n-1}(SS - 2\hat w SQ + \hat w^2 QQ)/Q^2$, and exact positive-part James–Stein trust weight:
   $$w^*_{\text{Stein}} = \operatorname{clip}_{[0, 1]}\!\left( \hat w \cdot \max\!\left(0,\ 1 - \frac{\widehat{\operatorname{Var}}(\hat w)}{\hat w^2}\right) \right).$$
   - **CPU verification ([alg_trust_test.c](../../microllm/v6/alg_trust_test.c)):** Passed 5/5 regimes (`same_file rho=1.0 -> w_avg=0.992`; `same_pkg_hi rho=0.70 -> w_avg=0.316`, beating BOTH `live` and `shd`; `foreign rho=0.0 -> w_avg=0.000`, `vs_live=+0.0000`; `adversarial rho=-0.50 -> w_avg=0.000`).

3. **Exact Causal Byte-NLL Bayesian Model Averaging (`nll_bma`, upper-bound comparator):**
   Maintains the exact causal log-Bayes factor $\Delta_t = \sum_{j<t} (\log p_{\text{shd}}(y_j) - \log p_{\text{cur}}(y_j))$ with equal prior ($w_t = \sigma(\Delta_t)$) and mixes predictive distributions $p_{\text{mix}}(y_t) = (1-w_t) p_{\text{cur}}(y_t) + w_t p_{\text{shd}}(y_t)$, guaranteeing $\le 1\text{ bit} = 0.00049\text{ BPB}$ worst-case regret over $\min(\text{live}, \text{shd\_live})$ on every individual file.

*(Real-Model GPU Verification on `blood_v65_full_6k.bin` — [trust_cold_val.log](../../microllm/runs/v6/v65_full_6k/trust_cold_val.log), [trust_cold_test.log](../../microllm/runs/v6/v65_full_6k/trust_cold_test.log), [trust_pkg_test.log](../../microllm/runs/v6/v65_full_6k/trust_pkg_test.log); parity vs `VEngine` `<= 5.4e-6 BPB`):*
- **Cold swap (`64` test files × `2,048 B`):** `same`: `shd_live = +0.00275` (`58/64`), `stein_wb` (single `64 KiB` state, zero extra LM-head) = **`+0.00263`** (`59/64`, `96%`), `stein_pool = +0.00255`, `nll_bma = +0.00251` (`58/64`; on `val`, `nll_bma +0.00256` beat `shd_live +0.00253`). `foreign`: unscreened `shd_live = -0.00214`, `stein_pool = -0.00086` (**`-60%` drag**), `nll_bma = -0.00021` (**`-90%` drag**, `< 0.5×` the 1-bit bound!).
- **Cross-file Blood packages (`206` unseen test files):** `same_pkg`: unscreened `shd_live = -0.00122`, `stein_pool = -0.00021` (neutral), **`nll_bma = +0.00023` (`[+0.00009, +0.00039]`, rescuing a loss into a significant win!)**. `foreign_pkg`: unscreened `-0.00219`, `stein_pool = -0.00083` (`-62%`), **`nll_bma = -0.00016` (`-93%` drag!)**.
- **Honest mechanism note:** On real Blood text, a foreign shard still beats `prior_only` by `+0.00133 BPB` (shared language syntax beyond $A_0$), causing embedding-MSE `stein_pool` to retain `w_avg ~ 0.60` (`-60%` drag), whereas exact 256-way `nll_bma` distinguishes file-specific errors and cuts foreign drag by `90–93%`.
