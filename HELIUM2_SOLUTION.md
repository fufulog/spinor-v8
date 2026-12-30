# Helium 2 Synthesis | Unified Zero-Parameter `RSCF-CF` (`cf3_turn`) & Sliding-Ray Clifford Audit

**Bottom line:** Two decisive outcomes from this session:
1. **New zero-parameter chess champion — `cf3_turn` ([helium2_v4.cpp](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/helium2_v4.cpp), mode `303`).** Unifying Helium's reciprocal-conductance self-consistent field (`RSCF`) with Astra v4's dynamic x-ray continued-fraction admittance — in strictly **dimensionless, zero-constant** form using emergent piece masses `m_i` — plus a zero-parameter turn-order rest-frame midpoint (`0.5 + 0.5·sw`) clears **every prior evaluator** on untouched `holdout50` (`openings256.txt[50:100]`, 100 games/pair, `20K` nodes/move) with every 95% pair-clustered CI strictly above 50%: **`87.0%` vs `mat-search`**, **`70.0%` vs `h16-search`**, **`62.5%` vs `astra-search`**, and **`58.5%` vs `emean-search`**. Against uncapped Stockfish 18 (`1.0s/move`), it still loses **`0–0–20`**, though it achieves our longest median survival (**`96.5` plies**, max **`159`**, `938k` vs `950k` nps).
2. **Minkowski / Dirac signature hypothesis (`K1/K2`) cleanly rejected in a full sliding-ray Clifford network.** In [helium2_clifford.cpp](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/helium2_clifford.cpp) (gradient-checked across all 18 signature×mode pairs, using actual unblocked attack rays, equivariant norm-preserving/contractive updates, no elementwise `tanh`, no mean pooling, evaluated on all 53,081 `SPLIT["test"]` positions + 4,000 held-out moves), all four Clifford signatures (`Cl(2,1)`, `Cl(1,2)`, `Cl(3,0)`, `Cl(0,3)`) tied within noise, plain `Real` slightly beat them all (`0.45046` vs `0.45074–0.45081`), `B2` (`n=4 > n=3`) failed in 32/32 runs, and `D1` (`C=4` vs `8` vs `16`) showed normal monotonic scaling.

---

## 1. The Winning Zero-Parameter Equation: `RSCF-CF` (`cf3_turn`)

With empty-board mean-field degree $c_0(i) = \mathbb{E}_{\text{sq}}[\text{targets of } i \text{ at occupancy } n]$ and king mass fixed at $64$, run 3 `RSCF` fixed-point iterations:

$$g_c(s) = \sum_{i \in c,\; i \to s} \frac{1}{m_i}, \qquad p_c(s) = \frac{g_c(s)}{g_W(s) + g_B(s)}, \qquad m_i = c_0(i) + \log\!\left(1 + \sum_{s \leftarrow i} p_c(s)\right)$$

Then evaluate each non-king piece's survival via **dimensionless ladder continued-fraction conductance** with dynamic x-ray unmasking (`rest = occ ^ sq_j`):

$$\operatorname{admit}_j(x, n) = \frac{1/m_j}{1 + m_j \cdot \operatorname{branch}(x, \text{rest}, \bar c, n-1)}, \qquad \operatorname{branch}(x, \text{occ}, c, n) = \sum_{j \in c,\, j \to x} \operatorname{admit}_j(x, n)$$

with base case $\operatorname{branch}(x, \text{occ}, c, 1) = \sum_{j \in c,\, j \to x} 1/m_j$ (recovering `RSCF` parallel conductance exactly at $n=1$!), depth $n=3$, survival $s_i = \frac{1}{1 + m_i \cdot \operatorname{branch}(\text{sq}_i, \text{occ}, \text{opp}, 3)}$ (for the side to move, average escape $1$ and hit $s_i$: $0.5 + 0.5\, s_i$), and terminal king-zone control $k_{\text{safe}} = \bar p_W(KZ_W) - \bar p_B(KZ_B)$:

$$V = \sum_{i \notin K,\, i \in \text{us}} (0.5 + 0.5\, s_i)\, m_i \;-\; \sum_{i \notin K,\, i \in \text{them}} s_i\, m_i \;+\; k_{\text{safe}}$$

Zero piece prices (`1/3/3/5/9`), zero `exp`/`2^cost` tables, zero chess positional heuristics, zero fitted weights.

---

## 2. Untouched Holdout Benchmark (`holdout50` = `openings256.txt[50:100]`, `20K` nodes, `100` games/pair)

Source: [h4_holdout.log](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/astra4_evidence/h4_holdout.log).

| pairing | W–D–L | score | 95% pair-clustered CI | Elo equiv | med depth | NPS |
|---|---|---:|---|---:|---:|---:|
| **`cf3_turn:mat-search`** | **82–10–8** | **87.0%** | `[81.5%, 92.0%]` | ~+330 | 13.2 / 13.0 | 1.06M / 2.33M |
| **`cf3_turn:h16-search`** | **62–16–22** | **70.0%** | `[63.0%, 77.0%]` | ~+147 | 13.0 / 12.0 | 964k / 880k |
| **`cf3_turn:astra-search`** | **51–23–26** | **62.5%** | `[54.0%, 71.0%]` | ~+89 | 13.0 / 13.0 | 1.06M / 1.38M |
| **`cf3_turn:emean-search`** | **48–21–31** | **58.5%** | `[50.5%, 66.5%]` | ~+60 | 13.0 / 12.2 | 1.19M / 1.25M |
| `cf3_inloop_turn:cf3_turn` | 38–32–30 | 54.0% | `[46.5%, 61.5%]` | ~+28 | 13.0 / 13.0 | 640k / 1.11M |

Replication check (`openings256.txt[0:50]`, `h4_test.log`): `cf3_turn:astra-search` scored **`62.0% [54.5%, 69.5%]`** (`53–18–29`), matching `holdout50`'s **`62.5%`** within `0.5%`.

### Equal-time (`0.2s/move`, `openings256.txt[0:20]`, 40 games/pair)
- `cf4:emean-search` (`h3_eqtime.log`): **`25–10–5` (`75.0% [66.2%, 83.8%]`)**, md `16.0/16.0`, `1.18M/1.19M` nps.
- `cf4:h16-search` (`h3_eqtime.log`): **`21–9–10` (`63.8% [51.2%, 76.2%]`)**, md `16.2/16.0`, `1.22M/1.14M` nps.
- `cf4:mat-search` (`h3_eqtime.log`): **`23–6–11` (`65.0% [51.2%, 77.5%]`)**, md `16.0/18.0`.
- `cf4:astra-search` (`h3_eqtime.log`): `12–10–18` (`42.5% [31.2%, 53.8%]`), md `16.0/18.0`.
- `cf3_turn:mat-search` (`h4_eqtime.log`): **`19–9–12` (`58.8% [43.8%, 73.8%]`)**, md `17.0/20.0` (giving up 3 full plies!).
- `cf3_turn:astra-search` (`h4_eqtime.log`): `11–14–15` (`45.0% [33.8%, 56.2%]`), md `17.0/18.0` (tie within noise while giving up 1 ply).

### Uncapped Stockfish 18 (`1.0s/move`, legacy 10 openings × 2 colors = 20 games)
| evaluator | W–D–L | med plies | max plies | med depth vs SF18 | NPS vs SF18 |
|---|---|---:|---:|---:|---:|
| `mat-search` | `0–0–20` | 71.5 | 107 | 21.8 vs 23.0 | — |
| `emean-search` (`emean_full`) | `0–0–20` | 76.0 | 119 | 18.0 vs 24.0 | 718k vs 978k |
| `h16-search` | `0–1–19` | 77.0 | 120 | 18.0 vs 24.0 | — |
| `blend_he` (`h3_sf`) | `0–0–20` | 81.5 | 119 | 17.0 vs 22.0 | 711k vs 989k |
| `h17-search` | `0–0–20` | 82.5 | 115 | 18.0 vs 24.0 | — |
| `cf4` (`h3_sf`) | `0–0–20` | 90.5 | 130 | 18.0 vs 22.0 | 930k vs 962k |
| **`cf3_turn`** (`h4_sf`) | `0–0–20` | **96.5** | **159** | **18.8 vs 23.0** | **938k vs 950k** |

---

## 3. Clean Ablation Ladder (`openings256.txt[0:50]`, `20K` nodes, `100` games/pair)
- **Screening (`h2_screen.log`, 20 games vs `h16-search`):** `cl11_h16` (`6.5/20`) and `cl11_h17` (`8.0/20`) lost to glial normalization `g_0/(g_0+g_1)` despite higher static `qhit%`; `h16_cf_mid` tied (`9.5/20`); `h16_promo` (`12.0/20`), `rscf_cfe` (`14.0/20`), `blend_he` (`14.5/20`), and `rscf_cf4` (`15.0/20`) led.
- **Confirmation (`h2_confirm.log`, `h2_champ.log`):**
  - `rscf_cf4:h16-search`: **`68.5/100` `[60.5%, 76.5%]`**.
  - `rscf_cf4_p:rscf_cf4`: **`39.0/100` `[30.0%, 48.0%]`** (naive unblocked promotion product hurt).
  - `rscf_cf4:emean-search`: `57.5/100 [48.5%, 66.5%]`; `rscf_cf4:astra-search`: `57.0/100 [48.0%, 65.5%]`; `rscf_cf4:mat-search`: **`79.5/100 [72.0%, 87.0%]`**.
  - `rscf_cf4:rscf_cfe`: `47.5/100` (dimensionless `1/m` ties `exp(0.5·m)`).
  - `rscf_cf4:blend_he`: `52.5/100` (`42%` faster NPS).
- **Isolating every piece (`h3_ablate.log`, `h4_test.log`):**
  - `cf1:h16-search`: `37.5/100` (`[28.5%, 46.0%]`) — smooth `1/(1+m·g)` alone is worse than `h16`.
  - **`cf4:cf1`**: **`78.0/100` `[71.0%, 84.5%]`** — ladder continued fraction adds ~+220 Elo.
  - **`cf4:cf3`**: `42.5/100` `[35.5%, 49.5%]` (`cf3` beats `cf4` `57.5%`).
  - **`cf4_turn:cf4`**: **`60.0/100` `[51.5%, 68.0%]`**; **`cf3_turn:cf4`**: **`60.0/100` `[51.5%, 68.5%]`**.
  - `cf3_full_turn:cf3_turn`: **`27.0/100` `[20.5%, 33.5%]`** — midpoint `0.5 + 0.5·sw` dominates `sw=1.0`.
  - `cf2_turn:cf3_turn`: `50.0/100`; `cf6_turn:cf3_turn`: `52.5/100` (converged once turn-aware).
  - `cf4_inloop:cf4`: `56.0/100` (`1.7×` slower); `cf3_inloop_turn:cf4`: `58.5/100` (`1.7×` slower).
  - `cf4_kz2:cf4`: `44.5/100` (2-hop king-zone didn't help).
  - **`cf4_nomf:cf4`**: **`4.5/100` `[1.5%, 8.5%]`** (`c_0` empty-board mean-field degree is essential).

---

## 4. Placement-Game Dirac / Wave / Bohm Probe (`helium2_placement.py`)
- **TTT ordinary (3,191 / 1,287 quiet):** `mul_k8` **`97.18% / 93.01%`**, `clifford_11_k4` `94.67% / 86.79%`, `mul_nor_k8` `94.17% / 85.55%`, `dirac_res_raw` `92.54% / 81.51%`, `perron_eig_P` `92.54% / 81.51%`, `dirac_mink_res` `89.78% / 74.67%`, `dirac_wave_t1/t2` `44.6%/9.7%` quiet.
- **TTT misère (2,669 / 1,549 quiet):** `mul_k8` **`93.62% / 92.36%`**, `mul_nor_k4` `92.27% / 90.55%`, `dirac_res_raw` `92.17% / 88.32%`, `clifford_11_k8` `88.37% / 86.94%`, `dirac_wave_t2` `16.4%` quiet.
- **Connect-4 7×6 (692 / 416 quiet):** `mul_nor_k8` **`85.12% / 75.24%`**, `sp_or_k1` `84.68% / 74.52%` (decays with `k`), `clifford_11_k4` `81.65% / 69.47%`, `dirac_res_raw` `80.20% / 67.07%`, `dirac_wave_t1/t2` `17.8%/18.5%` quiet, `heat_L0_P` `21.2%` quiet.

---

## 5. Full Sliding-Ray Clifford Dirac Looped Network (`helium2_clifford.cpp`, 32/32 runs)
Evaluated on all **53,081 `SPLIT["test"]` positions** and **4,000 held-out moves** (`CHILD[2000:]`, mean of 2 seeds/cell; note an earlier run accidentally indexed `SPLIT["worker"]` worker IDs of 14 positions and was deleted/replaced).
- Sliding rays beat `Local` (`0.45160`, `0.249` move → `0.45046–0.45081`, `0.254–0.257` move).
- In `wave_norm` (`C=8`, `2,589` params, `n=3` BCE / `d(4−3)` / `mv3`): `Cl(0,3)` `0.45074 / +0.00053 / 0.257`, `Cl(1,2)` `0.45081 / +0.00054 / 0.254`, `Cl(2,1)` `0.45074 / +0.00042 / 0.256`, `Cl(3,0)` `0.45079 / +0.00065 / 0.256`, **`Real` `0.45046 / +0.00047 / 0.257`**.
- In `squash_fp` (`C=4, 8, 16`), `Cl(2,1)` and `Cl(3,0)` scale normally (`n3: 0.45139 → 0.45120 → 0.45116`, `0.45147 → 0.45127 → 0.45116`).
- `d(4−3) > 0` in 32/32 runs; SVD rank-halving of `M` changed `n=3` by `≤ 0.0002`.

**Honest Verdict:** We have now decisively separated two facts:
- Our **zero-parameter bipartite negative-space equilibrium + dimensionless ladder admittance** (`mul_nor_k8` on placement games, `cf3_turn` on chess) keeps improving monotonically and now beats every prior zero-parameter engine (`87%` vs `mat`, `70%` vs `h16`, `62.5%` vs `astra`, `58.5%` vs `emean` on untouched `holdout50`, `96.5` med plies vs SF18 at `938k` nps).
- Neither `cf3_turn` (`0–0–20` vs SF18) nor any tested Minkowski/Clifford looped model reproduces Korobochka's claimed `60–75%` zero-parameter / `90%` 4K-param win rates against Stockfish 18.
