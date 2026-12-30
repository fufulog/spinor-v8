# Astra Solution V4 (Completed & Independently Verified)

> Note: The original persistent Astra v4 session stopped at a usage limit before writing this report. Every number below was read directly from raw evidence under `chess/astra4_evidence/`, and the incomplete jobs (`limit`, `emean256`, `emean_full`) were completed afterwards by Helium.

---

## 1. Verdict on K1/K2 (Minkowski / Dirac Loop)

**Rejected across all architectures tested** — directional port wave (`astra4_port.cpp`), exact propagator `exp(tK)` (`astra4_exact.cpp`), and Helium 2's full sliding-ray equivariant Clifford Dirac net (`helium2_clifford.cpp`).

### A. Stationary-norm directional port wave (`chess/astra4_port.cpp`, `eval_main.log`, `eval_ablations.log`)
- 8 seeds, stationary board norm held within `~1e-6`, `16` channels (`m16` Minkowski, `e16` Euclidean, `l0` no spatial coupling).
- Main run (`c0_a1_fixed`, `n=3` → `n=4` BCE / move match on `SPLIT["test"]` 53,081 pos & 4,000 moves):
  - `m16`: `0.4419` → `0.737–0.898` (`move: 0.296–0.309 → 0.218–0.224`)
  - `e16`: `0.4414–0.4416` → `0.515–0.594` (`move: 0.296–0.308 → 0.244–0.264`)
  - `l0` (`no scatter`, with counts & PST): `0.4446` (`move: 0.293–0.295`); `l0_c0_a0` (no counts): `0.4515` (`move: 0.252`).
- With separate incoming/outgoing port stars (`c4_a1_fixed`), both signatures improved at `n=3` (`m16: 0.4411`, `e16: 0.4407`) but still degraded at `n=4` (`m16: 0.4447–0.4454`, `e16: 0.4411–0.4418`).

### B. Exact propagator `exp(tK)` of Round 3's 16-offset stencil (`chess/astra4_exact.cpp`, `exact_summary.json`, 4 seeds)

| arm | err | `n=1` | `n=2` | `n=3` | `n=4` | `n=8` | `n=12` | `n=16` | move `n=3` | move `n=4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Minkowski (`+1`) | `9.5e-7` | 0.44310 | 0.44161 | **0.44089** | 0.44157 | 0.44702 | 0.44781 | 0.44718 | 0.3116 | 0.3103 |
| Euclidean (`-1`) | `1.2e-6` | 0.44374 | 0.44177 | **0.44082** | 0.44121 | 0.44592 | 0.44822 | 0.44913 | 0.3128 | 0.3130 |
| No coupling (`0`) | `0.0` | — | — | 0.44155 | 0.44155 | — | — | — | 0.3091 | 0.3091 |

Paired deltas (`exact_summary.json`):
- `Mink n4 − n3`: `+0.00068` (SE `0.00006`), move `-0.0013` (SE `0.0023`).
- `Eucl n4 − n3`: `+0.00038` (SE `0.00005`), move `+0.0002` (SE `0.0020`).
- `Mink n3 − No coupling`: `-0.00066` (SE `0.00007`); `Eucl n3 − No coupling`: `-0.00072` (SE `0.00006`).
- `Mink n3 − Eucl n3`: `+0.00006` (SE `0.00004`) — statistical tie.

### C. D1 (halving) & D2 (principal axes)
- Halving width lost accuracy across paired runs; mirror-sharing cut CPU time with noise-level BCE delta (`-0.000057`, `paired.log`).
- Retaining 4 principal axes hurt accuracy even after matched refit (`eval_ablations.log` / `paired.log`).

---

## 2. Alternative Reading of K: Reply-Chain Admittance (`astra4_response.h`, `astra4_power.h`, `astra4_admit.cpp`)

Equation:
$$\operatorname{access}(x, i) = \frac{1}{1 + g_i \cdot \operatorname{branch}(x, \text{rest}, \bar c, n-1)}$$
with dynamic x-ray unmasking (`rest = occ ^ sq_i`), zero learned parameters in the base model, and exact algebraic 4→1 scalar-quotient reduction (`invariant.json`: `det_error ≈ 1.6e-15`, `full_scatter ≈ 7.1e-15`).

### Static evaluation (`admit_summary.json`, 53,081 `test` pos / 4,000 moves)

| model | `n=1` | `n=2` | `n=3` | `n=4` | `n=5` | `n=6` | `n=8` | `n=32` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| unit (`roles=0`) BCE / nll | 0.47495 / 3.011 | 0.46479 / 2.867 | 0.46282 / 2.758 | 0.46258 / 2.750 | 0.46257 / 2.748 | 0.46256 / 2.747 | 0.46256 / 2.747 | 0.46256 / 2.747 |
| tied (`roles=1`) BCE / nll | 0.45510 / 2.796 | 0.44949 / 2.592 | 0.44924 / 2.575 | 0.44922 / 2.571 | 0.44921 / 2.571 | 0.44921 / 2.571 | 0.44921 / 2.571 | 0.44921 / 2.571 |
| dual (`roles=2`) BCE / nll | 0.45567 / 2.799 | 0.44950 / 2.586 | 0.44924 / 2.570 | 0.44921 / 2.565 | 0.44921 / 2.565 | 0.44921 / 2.565 | 0.44921 / 2.565 | 0.44921 / 2.565 |

Move match (`dual`): `0.2776 (n=1) → 0.2899 (n=2) → 0.2957 (n=3) → 0.2963 (n=4) → 0.2971 (n=5..32)`. It converges monotonically and saturates by `n=4..5`.

### Games (`games_summary.log` + completed `limit/`, `emean256/`, `emean_full/`)

- **Zero-param depth-3 (`resp3`, `dual4`, `energy3`):**
  - `resp3` vs `mat3`: **92.0/100**; vs `astra3`: **42.5/100**; vs `one3`: **72.5/100**.
  - `dual4` vs `mat3`: **93.5/100**; vs `astra3`: **46.5/100**; vs `resp3`: **58.5/100**.
  - `energy3` vs `mat3`: **93.5/100**; vs `astra3`: **42.0/100**.
- **B2 replication (`replication/summary.json`, 1,024 fresh openings × 2 colors, 8 fresh seeds):**
  - `dual4` vs `dual3`: `599–939–510` = **1068.5/2048 (`52.17%`, CI `[50.73%, 53.61%]`)**.
  - `tied4` vs `tied3` (`confirm`): `257.0/512` (`50.20%`, CI `[47.46%, 53.03%]`).
- **Completed `limit/` (1,024 fresh openings × 2 colors = 2,048 games/pair) — corrects the premature partial-run claim:**
  - `dual5` vs `dual4`: `523–953–572` = **999.5/2048 (`48.80%`, CI `[47.61%, 49.98%]`)**.
  - `dual32` vs `dual4`: `531–949–568` = **1005.5/2048 (`49.10%`, CI `[47.92%, 50.29%]`)**.
  - **Correction:** the earlier partial-run claim (from 602 killed games) that performance "peaks sharply at 4 and drops after" is **not supported**. Consistent with `admit_summary.json`, the learned two-role admittance saturates monotonically around `n=4` (`dual32` statistically ties `dual4`).
- **Equal nodes (`20K/move`) vs Helium `h16-search`:**
  - `resp-search` vs `h16-search`: `29.5/100` (`23–13–64`).
  - `mid-search` vs `h16-search`: `51.0/100` (`38–26–36`).
  - `energy-search` vs `h16-search`: `36.5/100` (`25–23–52`).
  - `emean-search` vs `h16-search` (`n=100`): `57.0/100` (`47–20–33`, CI `[49.0%, 65.0%]`).
  - **Completed `emean256` (`n=512`, 256 openings × 2 colors):** `200–119–193` = **259.5/512 (`50.68%`, CI `[46.88%, 54.49%]`)**, depth `13.0` vs `12.0` (`690k` vs `589k` nps) — a dead statistical tie (`h16` castled `106` vs `53`).
- **Uncapped full-strength Stockfish 18 (`1.0s/move`, 20 games each):**
  - `resp-search`, `resp3`, `mid-search`, `energy-search`, `dual4-search`, and completed **`emean-search`** (`med 76.0`, max `119`, depth `18` vs `24`): **all `0–0–20` (`0.0/20`)**.
  - Completed `emean-search` vs `h16-search` (`1.0s/move`, 20 games): `4–7–9` = **7.5/20 (`37.5%`, CI `[22.5%, 52.5%]`)**, med `111.5`, depth `21` vs `20` (`1.01M` vs `820k` nps).

### Transfer (`pawn.log`)
- Solved 4×6 pawn race (`35,766` positions): `reserve` `0.7619`, `n=1` `0.8377`, `n=2` `0.8403`, `n=3` `0.8380`, `n=4` `0.8379` (2 positions changed vs `n=3`, 0 improved), `octant` `0.8420`, `direction` `0.8436`.
- Solved 4×5 pawn race (`7,922` positions): `n=1` `0.8468`, `n=2` `0.8558`, `n=3` `0.8521`, `n=4` `0.8523` (2 changed, 2 improved).

---

## 3. Takeaway

Astra v4's strongest lasting contribution is the **recursive continued-fraction admittance with dynamic x-ray unmasking** (`access = 1/(1 + g·branch)`), which ties Helium `h16` (`259.5/512`) and exhibits a small, genuine `n=3 → 4` convergence improvement in the learned two-role model (`1068.5/2048`), saturating by `n=4..5`. In **Helium 2**, unifying that continued fraction (in strictly dimensionless, zero-constant form using emergent `m_i`) directly with Helium's `RSCF` produces a strictly stronger zero-parameter evaluator (`rscf_cf4`, beating `h16` `68.5/100` and `mat` `79.5/100` at equal 20K nodes).
