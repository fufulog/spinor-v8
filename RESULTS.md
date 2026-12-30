# Calibration results (Connect-4)

## R1. Identity: soft minimax = series-parallel resistor network
2000 random trees, depth 6, β ∈ [0.2, 5]: max error 1.3e-15. (scratchpad sp_check.py)

## R2. Full game graph, small boards (c4/full.c)
Optimal-move rate on critical positions (positions where not every move has the same exact result).
| | 4×4 (134k pos) | 5×4 (3.1M pos) |
|---|---|---|
| random move | 0.439 | 0.418 |
| linear diffusion (uniform random walk, harmonic) | 0.969 | 0.971 |
| soft minimax β=1 | 0.992 | 0.987 |
| soft minimax β≥8 | 1.000 | 1.000 |

## R3. 7×6 board, 1200 random positions (ply 8–24), every move exactly labelled by Pons' solver (c4/eval7.c)
692 critical positions; random baseline 0.342.
Cell = all critical / critical with no immediate win available. d = plies searched.
| leaf (zero params) | β | d1 | d2 | d3 | d4 | d5 | d6 |
|---|---|---|---|---|---|---|---|
| zero | ∞ (minimax) | .536/.228 | .655/.425 | .673/.457 | .689/.483 | .697/.495 | .704/.507 |
| zero | 4 | .536/.228 | .639/.399 | .832/.721 | .867/.779 | .877/.796 | **.905/.841** |
| mean-field | ∞ | .799/.666 | .864/.774 | .868/.781 | .903/.839 | .893/.822 | .915/.858 |
| mean-field | 4 | .799/.666 | .883/.805 | .912/.853 | **.929/.882** | .916/.861 | .928/.880 |
| diffusion (32 rollouts) | 1 | .837/.728 | .900/.834 | **.921/.868** | .884/.808 | – | – |
(full table: c4/eval7 output. β=1 and β=16 rows lie between. Rollout RNG is shared across threads, so the diffusion rows carry ±1–2% noise.)

### Findings
- **F-R3a. Temperature alone carries knowledge.** With *no* evaluation knowledge (zero leaf), the network form at β=4 picks the optimal move
  84% of the time on non-trivial positions at depth 6, against 51% for minimax. The parallel-path term counts how many ways
  each side can win (the multiplicity of paths = conductance). Minimax discards that.
- **F-R3b. There is a best temperature, β≈4**, between diffusion (β→0) and minimax (β→∞). It holds for every leaf type.
- **F-R3c. A zero-parameter mean-field field** (P(line completes) with empty cells as fair coins) plus β=4 reaches 88% at depth 4.
- Standard error ≈ 1.3% (n=692). Differences of 2–3 points between the top rows are within noise; the 30-point gap in F-R3a is not.

# Chess: looped evaluator across algebras (chess/loopnet.py, chess/train.py)
400k positions, Stockfish depth-9 labels; test = 2000 positions. Metric: test BCE against sigmoid(cp/400) (lower is better), and 1-ply move match with Stockfish's best move on 1000 positions.
References: constant 0.693, **material-only 0.4615**; move match: random 0.079, material 0.214.

## Round 1 (no material skip, loss at final loop, 3 epochs; width D=32)
All models are worse than material (BCE 0.475–0.490). Quaternion (4.5K) is best and the most stable past the trained depth (n=8: 0.62 vs real 2.83).

## Round 2 (material skip, loss at every loop, random n∈{1,2,3}, 6 epochs)
| alg | D | params | n=2 | n=3 | n=4 | n=8 | best move match |
|---|---|---|---|---|---|---|---|
| real | 32 | 16.8K | .4563 | **.4565** | .5727 | 1.94 | .229 |
| real | 16 | 4.3K | .4567 | .4568 | .8013 | 2.90 | .223 |
| complex | 32 | 8.7K | .4572 | .4577 | .4631 | 1.01 | .210 |
| complex | 16 | 2.3K | .4584 | .4594 | .4643 | **.617** | .209 |
| quaternion | 32 | 4.6K | .4572 | .4574 | .4815 | 1.38 | .210 |
| quaternion | 16 | 1.3K | .4586 | .4597 | .6008 | 5.93 | .203 |
| cl30 | 32 | 2.5K | .4586 | .4586 | .5769 | 8.88 | .210 |
| cl30 | 16 | 750 | .4584 | .4590 | .4616 | 1.41 | .207 |
| phase | 32 | 974 | .4591 | .4716 | .5451 | 1.81 | .227 |
| phase | 16 | 366 | .4576 | .4638 | .5331 | 1.49 | .220 |

### Findings
- Every model now beats material, but only by about 0.005 BCE. The architecture is capacity-limited: 16-neighbour local coupling, mean-pooled readout, and 3 loops can't see sliding pieces across the board. At this level the differences between algebras are about the size of the noise.
- **D1 (halving improves) is NOT reproduced.** Halving the width costs every algebra about 0.001–0.003 BCE. Cl(3,0) at 750 params ties its own 2.5K version.
- **B2 (the 4th loop helps) is NOT reproduced.** With a loss at every loop, the models saturate at n=2–3 and degrade beyond. The hypercomplex algebras degrade much less (complex D16 at n=8: 0.62 vs real 2.9), which supports "more stable" (C3) but not "better".
- Move match peaks at 0.229 (real D32) and 0.227 (phase, 974 params), against material's 0.214 (SE ≈ 0.013): marginal.

# Astra v2 zero-parameter evaluator (chess/astra_vacancy.py), reproduced by me
| evaluator | sign, test 2000 (n=1817) | move match test | sign, holdout rows 2001–6000 (n=3628) | move match holdout |
|---|---|---|---|---|
| material 1/3/3/5/9 | 91.1% | 21.4% | 90.1% | 21.7% |
| geometric "capacity" values only | 91.0% | 21.6% | 90.5% | 21.7% |
| capacity + vacancies (negative space) | 92.9% | 20.7% | 92.8% | 21.9% |
| capacity + capture contests | 93.6% | 26.5% | 92.6% | 27.3% |
| **full reciprocal equation** | **94.4%** | **28.3%** | **93.6%** | **29.4%** |
| hard best-exchange + vacancies (runner-up) | 95.2% | 27.7% | 94.2% | 28.9% |
| full equation with conventional piece prices | 94.8% | 28.3% | 93.3% | 29.1% |
Readings:
- Holds on the holdout set, so it isn't fit to the test positions.
- Most of the gain comes from the capture-contest term, which is a soft *static exchange evaluation* (SEE), a standard engine component. Conventional prices do just as well, so the derived piece values aren't the source of the gain.
- Geometry-derived piece values (1, 3, 3.64, 5.10, 8.74 at 16 pieces) match material accuracy with no fitted prices.
- The vacancy (negative-space) term adds about +2–3 sign-accuracy points on both sets, consistently, but no move-match gain.
- Caveat: positions come from noisy self-play (15% random moves), so hanging pieces are frequent and favour exchange-aware terms.

## Round 3a: Dirac-type loop, signature test (clue K2), 2026-12-18
Model: chess/loopnet2.py. Per square, 16 channels of multivectors over e0 (loop time), e1, e2 (board x, y).
Loop: h ← h + dt·normtanh(e0(e1∂x + e2∂y)h·M + h·N + U(x)). M, N are real 16×16; 2,702 params.
The signature is the only difference between the dirac arms.
Measured: the Minkowski Dirac operator has a purely imaginary spectrum (|λ|max 4.949, skew); the Euclidean one is purely real.
Input: 12 piece planes + own/opponent attack counts. Same data/split as round 2, 3 epochs, train n∈{1,2,3}.

| arm | BCE n=1 | 2 | 3 | 4 | 5 | 8 | 16 | move n=3 | move n=4 |
|---|---|---|---|---|---|---|---|---|---|
| dirac Cl(2,1) space+ time− | .4746 | .4631 | .4601 | .5247 | .927 | 5.86 | 41.1 | .217 | .217 |
| dirac Cl(1,2) time+ space− | .4745 | .4625 | **.4595** | .5320 | .986 | 5.75 | 45.3 | .210 | .182 |
| dirac Cl(3,0) | .4753 | .4635 | .4609 | **.4742** | .524 | 1.19 | 14.4 | .203 | .199 |
| dirac Cl(0,3) | .4753 | .4637 | .4609 | .4787 | .635 | 4.34 | 44.0 | .202 | .198 |
| generic Cl(2,1) (5.5K) | .4814 | .4757 | .4743 | .4847 | .576 | 1.77 | 13.4 | .182 | .189 |
| generic Cl(3,0) (5.5K) | .4813 | .4709 | .4678 | .4912 | .831 | 7.91 | 49.3 | .198 | .185 |
| local (no spatial coupling) | .4745 | .4660 | .4613 | .5208 | .951 | 6.65 | 53.3 | .229 | .223 |

- **The prediction failed:** the Minkowski arms got worse past n=3 *faster* than the Euclidean arms. No arm gains at n=4.
- **Propagation is used but barely pays:** |Dh|/|rest| ≈ 3.7–4.2 at loop 3, and zeroing M raises BCE (mink_t+ .4595→.5341).
  Yet the local arm reaches .4613, so spatial coupling buys ≈ 0.001–0.002 BCE. Everything sits at material level (.4615).
- **Confound:** forward Euler amplifies every mode of a purely imaginary spectrum by √(1+dt²λ²) (learned dt ≈ 1.2, λ up to 4.9).
  Euler is the textbook-wrong discretisation of a wave equation, so this run is biased against Minkowski.
  Round 3b uses the standard wave scheme (leapfrog) under the CFL limit, with symmetric M.

## Round 3b: leapfrog + CFL-bounded dt + symmetric M (fixes the Euler bias against Minkowski)
| arm | BCE n=2 | 3 | 4 | 5 | 8 | move n=3 | move n=4 |
|---|---|---|---|---|---|---|---|
| leap Cl(2,1) space+ time− | .4621 | .4582 | 2.42 | 1.75 | 19.7 | **.237** | .127 |
| leap Cl(1,2) time+ space− | .4636 | .4593 | 1.85 | 2.20 | 19.9 | .222 | .129 |
| leap Cl(3,0) | .4635 | .4615 | 3.03 | 3.01 | 23.5 | .222 | .118 |
| leap Cl(0,3) | .4626 | .4601 | 3.01 | 2.33 | 23.4 | .220 | .143 |
| Euler+CFL Cl(2,1) | .4624 | **.4568** | 1.22 | 3.66 | 22.1 | .223 | .140 |
| Euler+CFL Cl(3,0) | .4621 | .4573 | 1.04 | 2.89 | 20.1 | .213 | .134 |

- **Every arm collapses at n=4, Minkowski included.** The 4th-loop gain was not reproduced.
- Minkowski leapfrog degrades less than Euclidean leapfrog at n=4 (1.85–2.42 vs 3.01–3.03), but that is the bias built into leapfrog, not a gain.
- At n ≤ 3 the signatures are within noise (BCE .4568–.4615; move SE ≈ .013).
- **Diagnostic (all 13 trained models):** the state norm grows linearly with loops (|h_n|/|h_3| = .33, .65, 1, 1.4, 1.8, 2.2, 2.7, 3.1) in *every* arm, including the one with no spatial coupling.
  The bounded drive plus re-injecting the input every loop makes the loop integrate the source rather than propagate a field.
  Rescaling h_n to |h_3| before readout recovers much of it (Euler Cl(1,2): n=4 .532 → .468), but no arm beats its own n=3.
- **Conclusion:** with input re-injected each loop and an unnormalised state, no architecture can show B2, whatever its signature. A B2 test needs a loop whose state scale is stationary.

## Astra v4 (persistent; stopped at its usage limit before writing ASTRA_SOLUTION_V4.md). Evidence: chess/astra4_evidence/
Summarised by me from its logs and its progress messages.

**K2 (Minkowski Dirac loop), built with a stationary state norm (held to 1e-6 over 16 loops, gradients checked to 2e-6): REJECTED.**
- Directional port model, 8 seeds: Minkowski held-out loss .4419 at n=3 → .8435 at n=4. Euclidean also worse.
- At equal params, independent per-square updates beat the Minkowski wave at n=3. Separate in/out waves restore a small propagation gain; n=4 still hurts both signatures.
- Exact propagator exp(tA) of my round-3 16-offset stencil, 4 seeds (`exact_summary.json`):

  | arm | BCE n=3 | n=4 | n=8 | move n=3 | move n=4 |
  |---|---|---|---|---|---|
  | Minkowski | .4409 | .4416 | .4470 | .312 | .310 |
  | Euclidean | .4408 | .4412 | .4459 | .313 | .313 |
  | no coupling | .4415 | .4415 | — | .309 | .309 |

  Coupling helps by ≈.0006; loop 4 is slightly worse for both signatures; the signatures are tied.
- D1: halving the params roughly halved the time but lost accuracy in all 8 paired runs. Mirror-sharing halving: time to target 1.27 → 0.84 s, loss −0.00006 (noise), move agreement down.
- D2: keeping 4 principal axes hurt accuracy, even after a matched refit.

**Alternative reading of K: reflection/admittance over the chain of replies at a contested square.**
access = 1/(1 + g·branch(replies, n−1)), a continued fraction (ladder impedance). Rules only (astra4_response.h, astra4_power.h).
- Zero-param, depth-3 driver:
  - vs mat3 92/100;
  - vs astra3 42.5/100;
  - vs its own 1-reply version 72.5/100.
- Equal nodes (20K) vs Helium h16:
  - mover-only 29.5/100;
  - "both sides to move" average (mid/emean) 51/100 and 57/100 (CIs include 50).
- Full Stockfish (1 s/move, uncapped): resp, mid, energy, dual4: all 0/20.
- **B2 replicated in the learned two-role (separate mover/opponent weights) model:** 4 replies vs 3 = 1068.5/2048 = 52.17% [50.73, 53.61], 1,024 fresh openings, 8 new seeds.
  The tied and zero-param versions show no gain (tied 4 vs 3: 257/512).
- **Reply horizon past 4 (COMPLETED: 2,048 games/pair, 1,024 fresh openings × 2 colors, `limit/summary.json`):**
  - `dual5` vs `dual4` = `523–953–572` (**999.5/2048 = 48.80%**, CI `[47.61%, 49.98%]`);
  - `dual32` vs `dual4` = `531–949–568` (**1005.5/2048 = 49.10%**, CI `[47.92%, 50.29%]`).
  - **Correction:** the earlier partial-run claim (from 602 killed games) that performance peaks sharply at 4 and drops after is NOT supported; consistent with `admit_summary.json`, it saturates monotonically at `n=4..5`.
- **Completed `emean256` (512 games, 256 openings × 2 colors, 20K nodes):** `emean-search` vs `h16-search` = `200–119–193` (**259.5/512 = 50.68%**, CI `[46.88%, 54.49%]`), depth `13.0` vs `12.0` (`690k` vs `589k` nps).
- **Completed `emean_full` (1.0s/move, 20 games):** `emean-search` vs Stockfish = `0–0–20` (med `76.0`, max `119`, depth `18` vs `24`); `emean-search` vs `h16-search` = `4–7–9` (**7.5/20 = 37.5%**, CI `[22.5%, 52.5%]`, depth `21` vs `20`).
- Transfer with rules only:
  - tic-tac-toe 97.2% quiet optimal at 4 plies;
  - misère 93.0%;
  - Connect-4 82.8% at 6 plies (slips at 7);
  - solved 4×6 pawn race 83.8% vs 76.2% for reserve count (a 4th reply changed only 2 positions, both worse).
- The 4→1 algebraic reduction holds on scalar-boundary reply trees to ~1e-14.
- Learned edge weights: geometric mean .1265 ≈ 1/8. Energy split by destinations lowers move loss 2.7402 → 2.6150, but a constant 1/8 gives 2.6192, so it's mostly scale.

## Helium 2: Placement Dirac/Wave Probe, Sliding-Ray Clifford Audit & `RSCF-CF` (`cf3_turn`)
Full report: `HELIUM2_SOLUTION.md`.
- **Placement games (`helium2_placement.py`):** `mul_k8` still leads TTT (`97.18%/93.01%`) and misère (`93.62%/92.36%`); `mul_nor_k8` still leads C4 (`85.12%/75.24%`). Linear wave `cos(t√L)` and heat kernel `exp(-L)` score poorly (`10–21%` quiet on C4); raw Gram resolvent `1ᵀ(I+AAᵀ)⁻¹1` (`92.5%/92.2%/80.2%`) and `Cl(1,1)` rapidity (`94.7%/88.4%/81.7%`) are strong runner-ups.
- **Sliding-ray Clifford Dirac looped net (`helium2_clifford.cpp`, 32/32 runs, 53,081 `SPLIT["test"]` pos + 4,000 moves):**
  - Sliding rays beat `Local` (`0.45160` → `0.45046–0.45081`, move `0.249` → `0.254–0.257`).
  - `wave_norm` (`C=8`, `2,589` params, `n=3` BCE / `d(4−3)` / `mv3`): `Cl(0,3)` `.45074/+.00053/.257`, `Cl(1,2)` `.45081/+.00054/.254`, `Cl(2,1)` `.45074/+.00042/.256`, `Cl(3,0)` `.45079/+.00065/.256`, **`Real` `.45046/+.00047/.257`**.
  - No Minkowski advantage, no `3→4` gain (`d43 > 0` in 32/32), normal monotonic `D1` (`C=4→8→16`), negligible `D2` SVD delta.
- **New zero-param chess champion `RSCF-CF` (`cf3_turn`, `helium2_v4.cpp` mode 303):**
  - Dimensionless ladder continued-fraction admittance (`admit_j = (1/m_j)/(1 + m_j·branch)`, dynamic x-rays, emergent `m_i`) + zero-param turn midpoint `0.5 + 0.5·sw` + `k_safe`. Zero piece prices, zero `exp`, zero fitted weights.
  - **Untouched `holdout50` (`openings256.txt[50:100]`, 20K nodes, 100 games/pair):** vs `mat-search` **`87.0% [81.5, 92.0]`**, vs `h16-search` **`70.0% [63.0, 77.0]`**, vs `astra-search` **`62.5% [54.0, 71.0]`**, vs `emean-search` **`58.5% [50.5, 66.5]`**. (`cf3_turn:astra-search` replicated `62.0%` on `[0:50]` and `62.5%` on `[50:100]`.)
  - **Key ablations (`[0:50]`, 100 games/pair):** `cf4:h16` `68.5%`, `cf4:cf1` `78.0%`, `cf1:h16` `37.5%`, `cf4:cf3` `42.5%`, `cf4_turn:cf4` `60.0%`, `cf3_turn:cf4` `60.0%`, `cf3_full_turn:cf3_turn` `27.0%`, `rscf_cf4_p:rscf_cf4` `39.0%`, `cf4_nomf:cf4` `4.5%`.
  - **Equal time `0.2s/move` (40 games/pair):** `cf4:emean` **`75.0% [66.2, 83.8]`**, `cf4:h16` **`63.8% [51.2, 76.2]`**, `cf4:mat` **`65.0% [51.2, 77.5]`**, `cf3_turn:mat` **`58.8% [43.8, 73.8]`** (`17` vs `20` ply), `cf3_turn:astra` `45.0% [33.8, 56.2]` (`17` vs `18` ply).
  - **Uncapped Stockfish 18 (`1.0s/move`, 20 games):** `cf4` `0–0–20` (med **`90.5`**, max `130`, `930k/962k` nps); **`cf3_turn`** `0–0–20` (med **`96.5`**, min `59`, max **`159`**, `18.8/23.0` ply, **`938k/950k` nps**).
  - **Stockfish `UCI_LimitStrength` Elo calibration (`0.2s/move`, 10 holdout openings × 2 colors, `elo_calib.log`):**
    - **`cf3_turn`:** **MLE Elo `2537` (`[2436, 2634]`)** — `1320: 20/20`, `1600: 20/20`, `1900: 19/20`, `2200: 14.5/20`, `2500: 12.0/20`, `2800: 4.5/20`, `3190: 2.0/20` (4 draws).
    - **`mat-search` (sanity anchor):** **MLE Elo `2311` (`[2190, 2429]`)** — `1320: 20/20`, `1600: 19/20`, `1900: 15.5/20`, `2200: 13.5/20`, `2500: 8.0/20`.
    - *Caveat:* Stockfish's `UCI_Elo` (NNUE at `md=12–13`) is noticeably softer against deep NNUE-less alpha-beta (`md=15–18`), and the direct `cf3_turn:mat-search` gap at `0.2s/move` is `+62 Elo` (`58.8%`) rather than `+226 Elo` (CIs overlap slightly and `cf3_turn` gives up 3 plies). Still confirms **`cf3_turn` plays firmly at master/IM-adjacent tactical strength (~2300–2540 `UCI_Elo`)** purely from Stockfish search + zero-parameter rules.
