# Guided Capacity Expansion with Differential-LR Birth on Spinor-V8 Blood Code

2026-12-27 UTC. Pre-registered before running any expansion training sweeps on `runs/v8/data/`.

## Motivation
SpinorFlow (`E1.3`–`E3.2`) demonstrated `10–33%` wall-clock step efficiency from online capacity expansion (`One-Way Active Channels` + `Bessel rho-melt`), but trailed from-scratch on `6/6` raw validation loss races due to **Trap 5 (Late-Cosine Birth Tax)**, proposing **Differential-LR Birth** as the fix. Here we test exact width+head expansion (`D=16/H=1 -> D=32/H=2 -> D=48/H=3`, invariant `Dh=16`) directly on our Spinor Transformer (`ALayout`) on the matched 264-file locked Blood interior-code benchmark (`2` seeds: `42, 137`).

## Protocol
1. **Exact Matched Data & Baseline (`scratch_D48`):** `D=48, H=3, F=96` (`117,000` params) trained for `1,000` steps (`2,048,000` targets, `B=16, T=128`) on `runs/v8/data/train.bin`, measuring exact wall-clock budget `T_base` per seed and scoring `val.bin` (`1,078` windows) and locked `test.bin` (`1,025` windows, `264` files).
2. **Expansion Mechanics (`16/H1 -> 32/H2` at step 250, `32/H2 -> 48/H3` at step 500):**
   - **RMSNorm dilution compensation:** Pre-existing `n1, n2, norm_f` gains scaled by `sqrt(D_old / D_new)`.
   - **Outgoing isolation:** `emb[:, D_old..D_new] = 0`, `Wo[0..D_old, D_old..D_new] = 0`, `W3[0..D_old, F_old..F_new] = 0`. Verify pure passive zero-shock (`|Delta L_0| < 1e-5`) and measure live One-Way Active shock (`Wq/Wk/Wv/W1/W2` incoming `O(1)` + `Wo/W3[new, :]` `0.3x` incoming into new residual slots so 100% of newborn params receive `O(1)` gradients on step 1).
3. **Four Expansion Arms (2 seeds: `42, 137`):**
   - `expand_freeze_trap1`: Freeze all pre-existing weights after each expansion (`1,000` steps, reproducing Trap 1).
   - `expand_global_cos_trap5`: One-Way Active + whole-system recalibration on a single global cosine schedule (`1,000` steps, testing Trap 5).
   - `expand_difflr_eqsteps`: One-Way Active + Differential-LR Birth (`lr_new` fresh peak cosine `0.003`, `lr_old` damped `0.35x -> 0.5x` with `rho = 0.35` Adam moment melt on pre-existing params) at **equal `1,000` steps** (matched data, faster wall clock).
   - `expand_difflr_eqtime`: Same Differential-LR Birth allowed the **exact same wall-clock budget `T_base`** as `scratch_D48` (measuring `+steps%` and testing whether solving Trap 5 beats `scratch_D48` on raw locked-test Blood BPB).
4. **Diagnostics:** Report step-0 expansion shock, step-1 newborn gradient norm, wall-clock speedup / extra steps, locked `test` BPB with whole-file 10k-draw paired bootstrap 95% CIs vs `scratch_D48`, and layer-0 standalone health / L0->L1 residual ratio.
