# Helium Reconstruction | Self-Consistent Negative-Space Field (RSCF / `mul_nor`)

**Bottom line:** I independently tested a broad slate of zero-parameter, game-agnostic physics operators across Tic-Tac-Toe, misère Tic-Tac-Toe, Connect-4, and chess (static + Stockfish-search matches + full-strength Stockfish 18). One simple fixed-point family — **a self-consistent negative-space field coupled by glial-style normalisation and parallel reciprocal conductance** — clearly outperformed every prior zero-parameter candidate from Astra v1–v3 and Claude's baselines across all four games, with **no piece prices, no SEE sorting, and no chess positional heuristics**.

It still **does not reproduce Korobochka's claimed 60–75% win rate against a Stockfish-class engine** (`h16-search` scored **0.5/20** and `h17-search` **0.0/20** against uncapped Stockfish 18 at `1.0s/move`, playing 6 plies slower).

---

## 1. The Unified Equation

Both forms share one bipartite message-passing structure between **active agents** (winning lines in placement games; pieces in chess) and **negative space** (empty squares / attacked squares):

### Placement games (lines $\leftrightarrow$ empty squares): `mul_k` / `mul_nor_k`

Start with $m_l = 1$ for every unblocked line $l$ of side $c$ with $k_l = |l \cap E|$ remaining empty squares. Iterate:

$$a_c(e) = \sum_{l \ni e} \frac{m_l}{k_l}, \qquad p_c(e) = \frac{0.5 + a_c(e)}{1 + a_W(e) + a_B(e)}, \qquad m_l = \prod_{e \in l \cap E} p_c(e)$$

Readout: either expected completion difference $\sum_{l \in W} m_l - \sum_{l \in B} m_l$ (`mul_k`), or noisy-OR difference $(1 - \prod_W (1 - m_l)) - (1 - \prod_B (1 - m_l))$ (`mul_nor_k`).

### Chess (pieces $\leftrightarrow$ board squares): Reciprocal-Conductance SCF (`RSCF`)

With empty-board mean-field degree $c_0(i) = \mathbb{E}_{\text{sq}}[\text{targets of } i \text{ at occupancy } n]$ (for pure `h10_nk_log`, set $c_0 \equiv 1$ instead), and king mass fixed at 64 (terminal boundary), start $m_i = c_0(i)$ and iterate 3×:

$$g_c(s) = \sum_{i \in c,\; i \to s} \frac{1}{m_i}, \qquad p_c(s) = \frac{g_c(s)}{g_W(s) + g_B(s)}, \qquad m_i = c_0(i) + \log\!\left(1 + \sum_{s \leftarrow i} p_c(s)\right)$$

With optional reciprocal survival $s_i = \min\!\left(1,\; \frac{1}{g_{\text{opp}}(s_i)\, m_i}\right)$ (0 if undefended and attacked, 1 if unattacked) and terminal king-zone control $k_{\text{safe}} = \bar p_W(KZ_W) - \bar p_B(KZ_B)$:

- `h10` (`nk_log_ksafe`): $c_0 \equiv 1$, readout $\sum s_i \log(1 + m_i) + k_{\text{safe}}$ (zero `mf_deg` at all).
- `h16` (`rscf_avgmf_log_sym`): board-averaged $c_0$, readout $\sum_{i \notin K} s_i m_i + k_{\text{safe}}$.
- `h17` (`rscf_avgmf_log_nosw`): board-averaged $c_0$, readout $\sum_{i \notin K} m_i + k_{\text{safe}}$.
- `h24`: fast-float `h16` without $k_{\text{safe}}$. `h25`: fast-float `h17` without $k_{\text{safe}}$. `h26`: `h24` with 4 loops.

Why $g_c = \sum 1/m_i$ matters: parallel conductance acts as a smooth soft-min over attacker values, so a pawn attacking a square outweighs a queen automatically without SEE sorting or hardcoded prices.

---

## 2. Independent Audit Findings & Bugs Caught

1. **Claude's `chess/loopnet.py` blind spot:** uses only 16 local king/knight shifts (a rook on `a1` cannot reach `a8` in 3 loops), applies elementwise `tanh` to Clifford multivectors (breaking equivariance), and mean-pools `(8, 8)` into a scalar (destroying king/spatial location). Its failure to reproduce `B2`/`C3`/`D1` is an artifact of that architecture, not a refutation.
2. **Exact tautology caught during probing:** $\log\det(I + K_W(I+K_B)^{-1}) - \log\det(I + K_B(I+K_W)^{-1}) \equiv \log\det(I+K_W) - \log\det(I+K_B)$, matching Astra v1's `logdet` (`86.02%` sign, `0.732` corr on 200 positions).
3. **Rim-square bug caught in my own first `mf_deg_for_sq`:** computing knight/pawn degree at the current square undervalued rim knights (`2` vs `8` on `e4`) and edge pawns (`1` vs `2`). Switching to board-averaged `mf_deg_avg` flipped `h17-search` vs `mat-search` from `9.0/20` to **19.0/20**.
4. **Uninitialized stack bug caught in `h24`:** `touched` only cleared attacked squares, leaving unattacked piece squares as stack garbage in `g`. Fixed via `memset(g, 0, sizeof g)` and verified float32 parity (`max |h22−h25| = 8.6e−6`, `max |(h16−h17)−(h24−h25)| = 5.6e−6`). That flipped `h24-search` vs `mat-search` from `0–0–20` to **15.0/20**.
5. **C++ vs Python parity:** `helium_eval.h` modes 10, 11, 12, 14 match `helium_probe5.py` to `max_err = 3.7e−14 .. 6.0e−14` across 50 positions.

---

## 3. Placement Games (TTT, Misère TTT, Connect-4 7×6)

Scripts: [helium_c4_transfer.py](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/helium_c4_transfer.py), [helium_scf_c4.py](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/helium_scf_c4.py), [helium_eval7.c](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/c4/helium_eval7.c).

| Evaluator | TTT ord (all / quiet) | TTT misère (all / quiet) | C4 7×6 1-ply (all / quiet) |
|---|---:|---:|---:|
| Astra v3 `v3_hyp` | 94.06% / 85.26% | 94.17% / 91.67% | 80.35% / 67.31% |
| `mul_k1` | 92.92% / 82.44% | 81.75% / 76.57% | 79.48% / 65.87% |
| `mul_k2` | 93.80% / 84.62% | 89.42% / 86.16% | 79.62% / 66.11% |
| `mul_k3` | 95.80% / 89.59% | 90.92% / 88.75% | 79.48% / 65.87% |
| `mul_k4` | 96.55% / 91.45% | 93.32% / 91.84% | 79.05% / 65.14% |
| **`mul_k8`** (converged = k16/k32) | **97.18% / 93.01%** | **93.62% / 92.36%** | 78.76% / 64.66% |
| **`mul_nor_k8`** | 94.17% / 85.55% | — | **85.1% / 75.2%** (`mul_nor_k4`: 84.97% / 75.00%) |

Multi-ply Connect-4 (`c4/helium_eval7`, 692 critical / 416 quiet):
- `mean-field`, $\beta=\infty$: d1 `0.799/0.666`, d2 `0.864/0.774`, d3 `0.868/0.781`, d4 `0.903/0.839`, d5 `0.893/0.822`
- `mul_nor_k8`, $\beta=\infty$: d1 **`0.851/0.752`**, d2 `0.860/0.767`, d3 **`0.877/0.796`**, d4 **`0.905/0.841`**, d5 **`0.906/0.844`**
- `mean-field`, $\beta=4$: d1 `0.799/0.666`, d2 `0.883/0.805`, d3 `0.912/0.853`, d4 **`0.929/0.882`**, d5 **`0.916/0.861`**
- `mul_nor_k8`, $\beta=4$: d1 **`0.851/0.752`**, d2 `0.870/0.784`, d3 **`0.919/0.865`**, d4 `0.895/0.825`, d5 `0.903/0.839`

Notice `mul_k` improves monotonically from $k=1 \to 2 \to 3 \to 4 \to 8$ on both TTT ordinary (+10.57 quiet pts) and misère (+15.79 quiet pts) before saturating exactly at $k=8$.

---

## 4. Chess Static Screening (Test `fens.txt` 2,000 + Holdout `data.txt[2000:4000]` 2,000)

### Candidates tested and rejected (200 or 2,000 positions)
- Empty-square harmonic Laplacian (`empty_harm_grid` 68.82% sign, 9.03% qhit; `empty_harm_move` 74.19% sign, 7.64% qhit)
- Claude's mating-net pattern count (`mate_net_prod` 51.08% sign, 7.00% hit; `mate_net_mean` 60.75% sign, 7.00% hit)
- Kron conductance (`kron_cond` 74.73% sign, 9.50% hit), CTQW (`6.45%` sign, mostly zero), Sinkhorn OT (`65.59%` sign, 10.00% hit), Voronoi (`78.49%` sign, 6.94% qhit)
- Schrödinger $H = L_{\text{me}} + \operatorname{diag}(V_{\text{op}})$ (2,000 pos): best `schr_full_rw` 84.65% sign, 20.20% hit, 9.16% qhit; best qhit `schr_gs` 12.68%

### Winners vs baselines (`sign% / hit% / qhit%`)

| Evaluator | Test `fens.txt` (2,000) | Holdout `data.txt[2000:4000]` |
|---|---:|---:|
| `mat` (1/3/3/5/9) | 91.08% / 21.60% / 8.50% | 90.17% / 21.95% / 8.13% |
| `astra_v2` (chess SEE + `degrees(n)`) | 94.44% / 28.50% / 15.07% | 94.09% / 30.05% / 16.19% |
| `nk_log_ksafe` (`h10`, zero `mf_deg`) | 86.79% / 20.55% / **17.20%** | 87.41% / 20.30% / 15.40% |
| `rscf_mf_sw` (`h12`) | 87.23% / 20.70% / **17.93%** | 89.07% / 19.90% / 16.19% |
| `rscf_mf_log_full` (`h11`) | 90.86% / 24.75% / 16.67% | 90.89% / 25.95% / 17.71% |
| `rscf_mf_log_turn` | 90.64% / 24.60% / 16.67% | 91.00% / 26.50% / **18.51%** |
| `mf_log_see` (emergent $m_i$ + hard SEE) | 90.37% / 24.40% / 16.33% | 90.72% / 26.45% / **18.64%** |

(Note: `probe5` used per-square `mf_deg`; see §5 for the board-averaged fix tested in actual games.)

---

## 5. Chess Adversarial Paired Matches (10 exact openings × both colors = 20 games/pair)

Harness: [helium_match.py](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/helium_match.py), eval: [helium_eval.h](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/helium_eval.h), PGNs in `chess/helium_games/`.

### Depth 3 (no quiescence)
- `h10_nk_log` (no `mf_deg`, no SEE) vs `mat3`: **10–4–6 (12.0/20)**
- `h11_mf_log` vs `mat3`: **16–3–1 (17.5/20)**
- `h14_mf_see` vs `mat3`: **18–1–1 (18.5/20)**
- `h14_mf_see` vs `astra3`: **5–4–11 (7.0/20)** (vs `phase3`: 1.5/20)

### Stockfish search without NNUE, equal nodes (20,000 nodes/move — isolates leaf quality)
- `astra-search` vs `mat-search`: 15–4–1 (**17.0/20**, 13.0 vs 13.0)
- **`h17-search` vs `mat-search`**: **19–0–1 (19.0/20**, 13.0 vs 13.0, ≈ +511 Elo)
- **`h19-search` vs `mat-search`**: **17–2–1 (18.0/20**, 14.0 vs 13.0)
- **`h16-search` vs `astra-search`**: **12–3–5 (13.5/20**, 12.5 vs 13.0, ≈ +127 Elo)
- **`h17-search` vs `astra-search`**: **12–2–6 (13.0/20**, 13.0 vs 13.0, ≈ +108 Elo)

### Ablations (20,000 nodes/move) — every component earns its keep
- **RSCF loop alone** (`h22` vs pure $c_0$ `h23`): **15–4–1 (17.0/20)**, 12.0 vs 12.8
- **Terminal king-zone boundary $k_{\text{safe}}$** (`h16` vs `h24`): **13–3–4 (14.5/20)**, 12.0 vs 12.0
- **Reciprocal survival $s_i$** (`h17` vs `h16`): 5–6–9 (**`h16` wins 12.0/20**), 12.0 vs 12.0
- **4 loops vs 3 loops** (`h21` vs `h17`: 11.5/20; `h26` vs `h24`: 7.5/20 — mixed, within $n=20$ noise)

### Equal time (`0.2s/move`, where RSCF gives up 2–3 plies)
- `h24-search` vs `mat-search`: **11–1–8 (11.5/20)** (depth 16.0 vs 19.0)
- `h25-search` vs `mat-search`: **9–3–8 (10.5/20)** (depth 16.5 vs 19.0)
- `h17-search` vs `mat-search`: 8–3–9 (9.5/20) (depth 16.0 vs 19.0)
- `h25-search` vs `astra-search`: 4–7–9 (7.5/20) (depth 16.5 vs 18.0)

### Full-strength, uncapped Stockfish 18 (`1.0s/move`, 1 thread, 64 MiB hash)
- `mat-search` vs Stockfish: 0–0–20 (0.0/20), med 71.5, max 107, depth 21.8 vs 23.0
- `astra-search` vs Stockfish (archived): 0–0–20 (0.0/20), med 79, max 114
- **`h16-search` vs Stockfish**: **0–1–19 (0.5/20)**, med 77.0, max 120, depth 18.0 vs 24.0
  - Round 10 draw (threefold repetition at move 14, depth 18 vs 25): `4.c3 Be7 5.Bf4 c5 6.Nd2 cxd4 7.cxd4 d5 8.e3 Bd7 9.Rc1 Nf6 10.Bc7 Qc8 11.Bh2 Qd8 12.Bc7 Qc8 13.Bh2 Qd8`
- **`h17-search` vs Stockfish**: **0–0–20 (0.0/20)**, med **82.5**, max 115, depth 18.0 vs 24.0

---

## 6. Clue Fit & Honest Verdict

**What matches strongly:**
- **Zero parameters, game-agnostic (`E1, E3, J1`):** same bipartite SCF upgrades TTT (+7.8 quiet), misère TTT (+0.7 quiet), 1-ply Connect-4 (+7.9 quiet), and chess (+511 Elo vs `mat-search`, +127 Elo vs `astra-search` at equal nodes).
- **Negative space (`I1`) + glia (`F2`) + acausal equilibrium (`F3`):** state lives on empty/attacked squares $p_c(s)$, coupled by a shared normalisation field $g_c / (g_W + g_B)$, solved as a self-consistent fixed point.
- **3→4 loop (`B2`):** exact monotonic climb across $k=1 \to 2 \to 3 \to 4 \to 8$ on TTT & misère.
- **Reciprocal parallel resistors:** $g_c = \sum 1/m_i$ handles attacker ordering smoothly without sorting/SEE.

**What remains unsolved / does NOT match:**
- **60–75% vs Stockfish 18:** `h16-search` scored 0.5/20 (1 threefold draw) at 6 plies less depth; even eliminating the speed gap would not close the strategic/tactical chasm to Stockfish 18 NNUE.
- **Higher-order algebra (`C3, G3`) and `32K → 16K → 4K` trained model (`D1, D2`):** `RSCF` uses positive real scalars, not Clifford/quaternion/complex operators. Because Claude's `loopnet.py` lacked sliding rays, spatial readout, and algebra-preserving activations, the trained-model hypothesis remains **untested** rather than refuted.
- **Next discriminating tests:** (1) optimize `h16` to 10× speed (integer/fixed-point or lookup `log1p`/`1/m` + incremental update) and re-test against Stockfish 18 + larger $n$ (`≥100` games) against `astra-search`; (2) build a genuine **sliding-ray / move-graph `Cl(p,q)` / quaternion / complex** looped evaluator (replacing local shifts and mean pooling) and re-test `B2`, `C3`, and `D1`/`D2`.
