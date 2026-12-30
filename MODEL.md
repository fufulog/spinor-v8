# Mathematical model: a game evaluator built from a physical field

Working reconstruction of the posted claims. Target game: chess (opponent: Stockfish NNUE as the "50MB model").
Calibration games: Connect-4, which has an exact solver, and checkers endgames, which have exact databases.

## Notation
- G = (S, E): the game graph. A position s has moves a ∈ A(s) leading to s·a.
- T ⊂ S: terminal positions. The outcome r(t) ∈ {+1, 0, −1} is scored for the side to move at t.
- β = 1/temperature.

## Level 1: exact value in the tropical (max-plus) algebra
    V(s) = max_a  −V(s·a),    V(t) = r(t)
This is a fixed point of the Bellman operator B. In the (max,+) semiring it is a *linear* system, V = A ⊗ V ⊕ b.

## Level 2: deform the temperature (Maslov dequantization)
    V_β(s) = β⁻¹ log Σ_a exp(−β V_β(s·a))          V_β → V as β → ∞

## Level 3: lift to an electrical network (proved for trees, checked numerically to 1e-15)
Let X(s) = exp(β · V_β(s)), with V_β measured from the root player's perspective. Then:
    root player to move (max node):  X(s) = Σ_a X(s·a)              children in SERIES
    opponent to move   (min node):   X(s) = (Σ_a X(s·a)⁻¹)⁻¹        children in PARALLEL
    leaf:                            X(t) = exp(β r_root(t))         a resistor
**Theorem:** V_β(root) = β⁻¹ log R_eff, where R_eff is the effective resistance of the
series-parallel network built from the game tree.
A sum is dominated by its largest term, which gives max. A parallel combination is dominated by its smallest term, which gives min.
The zero-temperature limit recovers minimax exactly.
(Check: sp_check.py, 2000 random trees of depth 6 with β ∈ [0.2, 5]; max error 1.3e-15.)

## Level 4: the "different algebra". From a nonlinear recursion to Kirchhoff/Laplace
With transpositions, G is a DAG/graph and not a tree, so series-parallel reduction no longer applies.
Generalise with Kirchhoff's laws on the network: node potentials φ, edge conductances c_e = 1/X_e,
and Dirichlet boundary conditions on terminals:
    (L φ)(s) = 0  for s ∉ T,      φ(t) = boundary value of t
- **Linear** elliptic equation (the discrete Laplace equation). **Correction (Astra review):** this is a *different operator* from
  Level 3. It does NOT agree with Level 3 on trees: two equal zero leaves under a max node give harmonic value 0 but soft value log(2)/β.
  The series-parallel identity (Level 3) survives unfolding transpositions, but it does not by itself derive a board Laplacian.
- φ is harmonic, so φ(s) = P[a random walk from s reaches the win boundary before the loss boundary]
  (Doyle & Snell, *Random Walks and Electric Networks*).
- **Acausal:** φ(s) is fixed by the *future* boundary (the terminals), not computed forward from s.
- Time-dependent form: the heat equation ∂φ/∂t = −Lφ. Steady state means harmonic.

## Level 5: the looped layer is a relaxation sweep
Jacobi / heat-flow step, with the boundary values re-injected on every loop:
    φ_{k+1} = D⁻¹ W φ_k     (with φ|_T clamped)       W = conductances, D = degree
- With Dirichlet boundaries the spectral radius of D⁻¹W restricted to the interior is below 1. So each step is a **contraction**,
  and steps beyond the trained count move closer to the harmonic solution. That predicts **"train with 3, the 4th helps"**.
- Input injection is the clamped boundary. Without it, extra loops drift (the "overthinking" failure).
- Gain per loop shrinks geometrically, at a rate set by the spectral gap. Diagnostic: ‖φ₄−φ₃‖/‖φ₃−φ₂‖ ≈ λ₂.

## Level 6: chess instantiation (the board-level field, zero parameters)
The full chess graph cannot be solved, so the same equation is posed on a *board graph* that acts as a surrogate:
- Nodes: the 64 squares. For side c, edges are its pseudo-legal moves under the current occupancy, unit conductance
  (zero parameters). Own pieces are near-zero-resistance sources; enemy-occupied squares block (except as capture targets).
- Boundary for c: enemy king zone at φ = 1 (mate). For pawns: promotion squares at φ = 1.
- Evaluation: E(s) = log( R_eff(opponent → own king) / R_eff(own forces → enemy king) )
  (precedent: Shannon–Moore's analog Hex machine; Anshelevich's resistance evaluation in Hexy).
- Prediction: piece values should come out *emergently* from conductance (more edges and more paths mean
  lower resistance). Test: do the implied N/B/R/Q ratios come close to 3/3/5/9?

## Level 7: the combined system (the strategy core with the field as boundary condition)
- Search tree of depth d, evaluated as the Level 3/4 network at temperature 1/β.
- Leaf boundary values come from the Level 6 field.
- Learned residual (the "4K parameters", the glia): per-piece-type and per-edge-type conductances plus boundary weights.
  Everything else is fixed physics.

## What each claim maps to
| Claim | Model |
|---|---|
| Loop one layer; 4th loop helps | Level 5 contraction plus a clamped boundary |
| Discretised DE from physics | Laplace/heat equation, Kirchhoff |
| Wrong algebra; lifting it simplifies | tropical recursion → linear Laplacian (Levels 1→4) |
| Fewer params, better, faster | parameters only for conductances/boundary; the dynamics are fixed |
| Zero-parameter equation, works across games | Levels 4–6 with unit conductances; the game is only the graph and the boundary |
| "Reject causality" | Dirichlet boundary-value problem, set by the future terminals |
| Glia | the conductance field that modulates the local discrete computation |

## Experiments (in order)
1. Connect-4: Level 3/4 values against the exact solver. Correlation as a function of β and of the number of relaxation sweeps.
2. Chess: Level 6 field alone against material-only and PeSTO evals, then in fixed-depth search against Stockfish at a capped node budget,
   ≥400 games, colour-swapped, openings varied, Elo with 95% CI.
3. Sweep count k ∈ {1..8} with training at k=3: check whether the k=4 gain appears.
4. Learn conductances only (a few hundred to 4K parameters). Measure how much of the gap they close.
