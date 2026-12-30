# Clue board

Rules: every phrase is a signal. Decode it into candidate meanings, ranked by fit with the other clues (P = current weight).
Nothing is discarded. A clue is **RESOLVED** only when an experiment confirms the decoding *and* it agrees with the other clues.
Status tags: OPEN · NARROWED · RESOLVED.

**Source correction · 28 December 2026.** Andrew (@designerofevery) presented SpinorFlow. In the [supplied reply](evidence/v8/2026-12-28-spinorflow-reply.png), @cirnosad disclaims involvement with Andrew’s *Reference Architecture Alpha* and says they had not read it. Give SpinorFlow no evidentiary weight when reconstructing @cirnosad’s method. Andrew’s separate capacity expansion guide suggested two local experiments. [Source distinction and checked results](evidence/v8/spinorflow-source.md).

---

## A. Setup

### A1. "a certain board game was solved … couldn't be solved by algorithmic attacks since computers were invented"  NARROWED
1. Go, AlphaGo 2016, P 0.9
2. Chess, AlphaZero 2017, P 0.1

### A2. "a simpler board game … so deep and complex that it's basically impossible to fully enumerate"  CORRECTION (L1, 2026-12-20): **NOT CHESS** — a symmetric-piece game (e.g. Othello/Reversi, Go, Hex, Gomoku)
(Previously mis-logged as chess. Korobochka explicitly clarified in L1: *"Chess is interesting because the pieces aren't symmetric so the representation is closer to an LLM, thus I'm holding off on it!"* Chess remains useful as an out-of-distribution stress test; Connect-4 / TTT remain solved calibration boards, and Othello/Hex/Go-9×9 are the natural symmetric-piece targets.)

### A3. "50MB giant models", "state of the art"  NARROWED (chess)
1. Stockfish NNUE network, P 0.7. Also a CPU-SIMD, small-batch design, consistent with G2
2. Lc0 network, P 0.3

### A4. "32K params … 80s video game console … real time"  OPEN
1. Integer / fixed-point operator, no floating point. Favours a **max-plus (add + compare only)** algebra, P 0.5
2. A small lookup-table operator (precomputed kernel), P 0.3
3. int8 multiply-accumulate on a 6502/Z80-class CPU, P 0.2

### A5. "training time was 50 minutes … self-play"  OPEN
1. Value + policy net with shallow search, AlphaZero-style, P 0.6
2. TD-learning of a value net (TD-Gammon style), P 0.4

---

## B. The loop

### B1. "boost the effective # of parameters to 128K by looping one layer 4 times"  NARROWED
1. One weight-tied block applied 4×; "effective params" = 4 × 32K, P 0.9
2. An iterative refinement head on a fixed trunk, P 0.1

### B2. "train it to be looped 3 times, and then looping it another time did better during inference. This made no sense on the surface."  OPEN
1. Contraction toward a fixed point (relaxation); each loop reduces the remaining error, P 0.35
2. More propagation hops: information spreads one kernel radius per loop, so loop 4 reaches further, P 0.30
3. Finer time discretisation of the same span (step ∝ 1/n), P 0.15
4. Enabled by the training schedule (random or progressive loop counts plus the input fed back each loop), P 0.15. A co-factor with 1–3.
5. Run-to-run variance, P 0.05
- "made no sense on the surface": this came *before* the DE reading (C1). The DE reading later explained it, so the explanation lies inside the DE family.

### B3. "my unique training schedule"  OPEN
1. Variable or progressive loop count per batch, with a loss at every loop, P 0.6
2. LR or temperature annealing, P 0.25
3. Opponent-pool curriculum in self-play, P 0.15

---

## C. The DE and the algebra

### C1. "the math of the loop … a discretised version of a differential equation"  NARROWED
1. Residual update h ← h + f(h, x) = an explicit Euler step, P 0.9
2. Implicit or fixed-point iteration, P 0.1

### C2. "that differential equation occurs in physics"  NARROWED by K2 (2026-12-18)
**Re-ranked after K2:** 0. Wave equation / its first-order Clifford square root (Dirac-type operator, D² = □), P 0.45.
The list below is the pre-K2 ranking, now sharing the remaining 0.55 (diffusion and Schrödinger have no Lorentz group; HJ stays live through Bohm, K3).
(Corrected 2026-12-18: an earlier "not diffusion" constraint was a mis-statement. The comment said "not distillation" (J1). Diffusion is back in play.)
1. Heat / diffusion / Laplace (Kirchhoff networks), P 0.30
2. Schrödinger / unitary (complex or quaternion field): diffusion Wick-rotated (t → it), the natural result of "lifting" diffusion to a complex/quaternion algebra, P 0.25
3. Hamilton–Jacobi(–Bellman), P 0.20
4. Hamiltonian / symplectic, P 0.15
5. Reaction–diffusion, P 0.10
- 1, 2 and 3 are one family linked by Cole–Hopf, temperature and Wick rotation. Expect the answer to sit somewhere in it.

### C3. "the wrong algebra … lifted the problem to a different algebra which made the equations simpler and more stable"  NARROWED by G3
G3 names the trained model's algebra "higher order", so it is a *lift* (embedding into a larger algebra). Reweighted:
1. Clifford / geometric algebra (multivectors; rotors), fits D2's "principal axes", P 0.35
2. Hypercomplex: quaternions / octonions, P 0.25
3. Complex / Gaussian integers ℤ[i] (chess move geometry is native here: see G3), P 0.20
4. Higher-order tensors (multilinear forms; ties to F7's arithmetic/tensor geometry), P 0.15
5. Tropical / log-semiring, P 0.05 for the trained model. These remain candidates for the *analytical* one (G4)
- "lifted" means embedding into a larger structure → raises 2, 3, 5.
- "simpler" means linearised → raises 1, 4.
- **Evidence:** soft-minimax = the effective resistance of a series-parallel network (exact; error 1e-15). This links readings 1 and 4 to Kirchhoff (C2.1).

---

## D. The scaling inversion

### D1. "shrunk it by half … 16K … performance went UP and training cycles went DOWN"  OPEN
1. The parameters left over were spent emulating structure that the new algebra provides for free, P 0.7
2. The algebra builds in a symmetry (equivariance), P 0.3

### D2. "rotate some matrices to find some principle axes … down to 4K"  OPEN
1. The operator diagonalises in a fixed basis, so it is spectral, with harmonic eigenmodes (Laplacian-like), P 0.6
2. Rotational redundancy between stacked weights removed by SVD/PCA, P 0.4

---

## E. The zero-parameter result

### E1. "a single equation that solved the game without parameters"  OPEN
1. A closed-form field / boundary-value solution on the board graph (harmonic potential, effective resistance), P 0.5
2. A temperature-deformed minimax identity over a search tree, P 0.3
3. A symbolic formula distilled from the 4K weights, P 0.2
- "solved" + "60–75% vs SOTA" → decoded: a universal evaluator with no fitted constants.

### E2. "A strategy core can be built around it as a boundary condition, which may or may not be analytical"  NARROWED
1. The equation is the bulk operator; game knowledge enters as boundary data, P 0.7
2. The equation is the leaf evaluator; search is the core, P 0.3

### E3. "it worked when applied to every game I chose"  NARROWED
1. The operator is game-agnostic; only the graph and terminal set change, P 0.8
2. The operator is tied to grid boards with line/connection goals, P 0.2

---

## F. Physics / biology / philosophy

### F1. "Penrose was close and figured out how neurones work internally rather than the brain itself"  NARROWED
1. Penrose's physics was right, but he applied it at the wrong scale or component (inside the neuron), P 0.8
2. Penrose's physics (gravity-induced state reduction / non-computability) is the operator; it applies at brain scale, P 0.2

### F2. "The correct generalization was to consider the glial cells"  NARROWED
1. A slow, continuous, diffusive field (astrocyte calcium waves through a gap-junction network) that modulates fast discrete units.
   In the model: fixed field operator (zero-param core) + local learned units (the 4K), P 0.6
2. A normalisation / attention-like global modulator (Kozachkov–Kastanenka–Krotov 2023), P 0.3
3. A slow integrator / memory timescale (the loop state lives in the field), P 0.1

### F3. "and to reject causality"  OPEN
1. A boundary-value problem: the solution is fixed by both ends together (Dirichlet problem, Schrödinger bridge, forward–backward / Pontryagin), P 0.5
2. A fixed point / self-consistency (equilibrium models, predictive coding), P 0.3
3. Time-symmetric physics (two-state vector formalism, Wheeler–Feynman absorber, transactional interpretation), P 0.15
4. A field that is non-local in space (updates everywhere at once), P 0.05
- Read with E2 and F2: terminal outcomes fix the field from the future side. Readings 1 and 3 are the same mathematics.

### F4. "You can never discover the source of consciousness without the correct model of physics"  OPEN
1. The operator in F2/F3 is claimed to be the brain's actual physics, not an analogy. That would put the same equation in neural tissue, P 0.6
2. The "correct model" is time-symmetric (F3.3) physics, P 0.4

### F5. "physical general intelligence", "how actual intelligence works"  OPEN
1. One operator solves any task posed as a graph with boundary conditions (planning, search, constraint satisfaction), P 0.7
2. One operator applies to any data generated by a physical process (links to F6), P 0.3

### F6. "the same 'divine spark' within human beings and within the physics of the universe that generated us and it"  OPEN
1. **Spark = a point source; the response to it is a Green's function.** The heat kernel / propagator is the shared generator of data, brains and physics, P 0.45
2. Datasets (human games, text) are produced by a physical process, so models converge on that process's operator (Platonic-representation convergence), P 0.35
3. A least-action / variational principle common to all of them, P 0.2

### F7. (our thread) convergent geometry in mechinterp; physics ↔ arithmetic geometry  OPEN
1. The geometry is the task's symmetry space; the operator is its Laplacian / Hecke averaging; the features are its harmonics, P 0.6
2. The geometry is a set of manifolds handled by rotations (Clifford reading of C3), P 0.4

---

## G. The code-offer post

Replying to: "You don't need to share the equation to prove this. Put it behind a Lichess bot account … run 100 blind games against Stockfish/KataGo. If a zero-parameter equation wins 60–75% … the game logs alone will prove it"

> "Can a trusted oomf help with this? I can give you the code, I'll make it AVX2/AVX512 or whatever (it's so compact a GPU actually slows it down) for the higher order algebra one rather than the analytical one I'd like to keep to myself for now. It'll prove what I'm saying without a doubt."

### G0. Reply context: a *black-box* test of the analytical one was proposed; he offered the higher-order one instead  OPEN
1. **Game logs could leak the analytical equation.** A deterministic zero-param evaluator can be recovered by fitting it to its own play
   (move choices across many positions constrain a small closed form). So the analytical one is *simple enough to be reverse-engineered from behaviour*, P 0.4
2. The higher-order model is the stronger one (~90% vs 60–75%), so it is the more convincing proof, P 0.3
3. The analytical one still needs its strategy core (E2) to play full games, P 0.2
4. He needs someone to run the infrastructure (the bot account, compute), P 0.1
- "Can a trusted oomf help with **this**": "this" = running the Lichess test. "I'll **make** it AVX2/AVX512" is future tense: the current
  implementation is elsewhere (PyTorch / 4090), and a CPU port is trivial because the model is tiny.
- **Method signal for us:** reading 1 means our approach (fit a candidate closed form to the strong model's behaviour) is the same attack he is guarding against.

### G1. "the higher order algebra one rather than the analytical one"  RESOLVED (structure)
There are **two separate artifacts**:
- (i) a trained model in a higher-order algebra (the 16K → 4K line, D1/D2)
- (ii) the zero-parameter analytical equation (E1). **This is the decoding target.**
Likely pipeline: (i) → principal-axis rotation (D2) → pattern shared across models → (ii). So (ii) is expected to be the *invariant core of (i) expressed in its principal frame*.

### G2. "AVX2/AVX512 or whatever (it's so compact a GPU actually slows it down)"  OPEN
1. The whole model sits in registers/L1. Evaluation is batch-1 and latency-bound inside search, so GPU launch/transfer costs dominate (same reason NNUE runs on CPU), P 0.5
2. **Algebra element width = SIMD width:** 8 fp32 lanes (AVX2) = one Cl(3,0) multivector / octonion; 16 lanes (AVX512) = Cl(4,0) / a 4×4 block. One algebra product = a few shuffles + FMAs, P 0.3
   ("or whatever" means the width isn't fixed, which lowers this a little)
3. The loop is a sequential chain (4 dependent applications); there's no width to fill a GPU, P 0.2
4. **(user's reading)** The parenthetical describes the *analytical* one: being exact, it needs no massive parallel compute, and a single fast CPU core beats many slow GPU cores. The higher-order model **can** use a GPU, P 0.35 (re-weights 1–3 to 0.3/0.2/0.15)
- Parse ambiguity: "(it's so compact a GPU actually slows it down) for the higher order algebra one" can attach to the SIMD port of the
  higher-order model, or be a general remark carried over from his experience with the analytical one. Both parses stay live.

### G2b. What is being handed over: the pre-leap construction  NARROWED (user's decoding)
The higher-order model is the **algebraic construction before the leap**, packaged as a more conventional trained model.
It is close to the analytical result mathematically, but the leap from it to the analytical form is withheld.
Candidate leaps (from the algebraic model to the analytical one):
1. **Discrete → exact:** replace the n-loop discretisation with the exact solution of the DE it approximates (n → ∞:
   a propagator exp(tL), a Green's function, or a steady state). Fits B2 (more loops did better, so the limit is best in the
   loop family), E1 (the limit depends only on the operator's structure → zero parameters), "exact" (G2.4) and F6 (spark = point source → Green's function), P 0.45
2. **Principal-frame invariant:** diagonalise the operator (D2) and keep only its algebra-invariant spectrum / norm, P 0.30
3. **Change of algebra a second time** (higher-order → a field/log/tropical form where the equation closes), P 0.25

### G3. "higher order algebra"  RESOLVED: CLIFFORD (K1). Signature likely mixed/Minkowski (K2)
1. Clifford / geometric algebra, P 0.35. Rotors give D2's "rotate … principal axes" directly.
2. Quaternions / octonions, P 0.25
3. Complex / Gaussian integers, P 0.20. Chess-specific signal: on the board as ℤ[i], rook directions = units {±1, ±i},
   bishop directions = (1+i)·units, **knight moves = the 8 Gaussian integers of norm 5** (±2±i, ±1±2i; 5 = (2+i)(2−i)).
   Move generation is multiplication by units. This is an *arithmetic* structure (links to F7).
4. Higher-order tensors, P 0.20

### G4. "the analytical one I'd like to keep to myself"  OPEN
1. A closed-form field on the board graph, with game knowledge as boundary (E1.1 + E2.1), P 0.5
2. The invariant (algebra-independent) form of (i): e.g. a norm/trace/spectrum of the higher-order operator, P 0.3
3. A temperature-deformed search identity (E1.2), P 0.2

### G5. "It'll prove what I'm saying without a doubt"  NARROWED
The higher-order model on its own reproduces the strength claims (beating the SOTA net). (ii) isn't needed to demonstrate them.

## H. Scope statements

### H0. The deleted screenshot ("Delete the screenshot. Its obvious" / "I have decoded all you did")  OPEN
1. One image reveals the whole method to an expert, so the trick is a recognisable, textbook object once seen, P 0.6
2. It was incidental (code, variable names or a weight matrix in the background), P 0.4
- Decoding "all you did" from one image means the full pipeline is compact (fits G2b: a standard model + one leap).

### H1. "it only works on deterministic games … works on all board games"  NARROWED (major)
1. **The construction needs pure max/min (an idempotent algebra).** Chance nodes average (V = Σ pᵢVᵢ), and that average can't be
   written in the same algebra as max/min. Proven consequence for our R1: in X = e^{βV} coordinates, max/min nodes are series/parallel
   resistors, but a chance node becomes a *geometric mean* Π Xᵢ^{pᵢ}, which is **not an electrical composition**. The network
   identity holds exactly for deterministic games and fails with dice. P 0.45
2. **Linearisation condition (Kappen path-integral control):** Cole–Hopf linearises HJB only when the only noise is the
   chosen temperature (noise tied to control cost). Dice noise breaks that relation, so the linear equation stops existing, P 0.25
3. **Retrodiction from the terminal boundary (F3 "reject causality") needs deterministic transitions.** The boundary-value problem
   is well-posed on a fixed graph; chance turns boundaries into source terms, P 0.2
4. Reversible / Hamiltonian (non-dissipative) dynamics, P 0.1
- Note the wording: "deterministic", not "perfect information". Hidden-information games with no chance (Stratego, Kriegspiel) stay in scope.
- Pushes up: C3.1 tropical / C3.4 log-semiring for the **analytical** one; C2.2 Hamilton–Jacobi; R1/R3 as the right track.

## I. Side notes: the panpsychism posts (kept for signal; low weight unless they line up with the technical clues)

### I1. "The trick is to look at the negative space. Everyone looks at the neurons because they're the biggest thing around… but they're not actually where 'we' are."  OPEN, flagged by him as decodable ("you can probably guess it from hints in this post")
1. **Board negative space = the empty squares.** The field lives on empty squares; pieces (the "neurons", the biggest things) are boundary
   conditions / sources / obstacles. Attack rays and mobility run *through* empty squares. This is the Shannon/Anshelevich Hex resistance
   construction (empty cells conduct; stones are terminals). Lines up with F2 (glia = between the units), E2 (game knowledge = boundary), P 0.45
2. **Operator negative space = the null space (kernel).** Harmonic functions *are* the kernel of the Laplacian. The n→∞ limit of
   the looped heat flow (G2b.1) is the projection onto that kernel. "Principal axes" (D2) → keep the zero-eigenvalue modes, P 0.30
3. **Graph negative space = the dual network.** The planar dual swaps series ↔ parallel, which in R1 means swapping the max and min players.
   Compute on edges/relations, not nodes, P 0.15
4. Complement of the occupancy / negative weights / sign flips, P 0.10
- Already-seen echo: our Connect-4 mean-field leaf (R3) scores lines by treating **empty cells** as fair coins. It is a
  negative-space evaluator, and it was the strongest zero-parameter leaf.

### I2. "Panpsychism was right all along"  OPEN (low)
1. Every element, including empty squares, carries state and takes part in the computation (the field is everywhere, not in units), P 0.6
2. "Physics itself computes the answer": the zero-parameter operator is physical law, not a learned function, P 0.4

## J. Third-party comments

### J1. NOT DISTILLATION. Exchange (screenshot, 2026-12-18):
> Fujihita: "J/k, it's distillation: Neon solving it and teaching a small model how to do it. Simple enough processes can be distilled from big models
> by asking it to turn solved workflows into scripts and then you don't have to spin up LLM after a few iterations of the said script."
> Korobochka: "no, the key thing is it generalised to all other board games."
(Correction: an earlier note recorded this as "not diffusion". That was a mis-statement and has been reverted. Diffusion is NOT ruled out.)
Status: RESOLVED as a constraint; it also strengthens E3.
1. **The equation is not an imitation of a solver.** A distilled script/student would be specific to the workflow it copied (chess). His proof of
   something deeper is *transfer*: the same equation works on games it was never derived from. So the equation encodes game-independent structure;
   each game enters only through its rules (move graph, terminals, board geometry), P 0.7
2. He doesn't deny Neon's role in finding it. He denies that the *result* is a distilled heuristic. Neon found a law, not a script, P 0.3
- "the key thing": he treats generalisation as the decisive evidence. Our test implication: a candidate must be stated **without chess-specific terms**
  (no piece prices, no SEE, no chess-only features) and be checked on at least one second game (Connect-4 / checkers / Othello) with the same formula.
- Hits Astra v2: its leaf uses chess-specific constructs (pawn/knight average attack counts, exchange lists). Further evidence that it isn't his equation.

### J2. Header of the original post: "2026/12/18 [Disclosure] Korobochka's lab note"  OPEN
1. "[Disclosure]" = a deliberate, dated priority stamp (establishes the date of discovery without revealing the method), P 0.6
2. Disclosure in the security/research sense: announcing that a finding exists, ahead of full release, P 0.3
3. A series label (more "disclosures" to follow), P 0.1
- Author handle: Korobochka (@cirnosad), the same account as the screenshot exchange (H0).

## K. Minkowski / Bohm / Clifford replies (screenshot, 2026-12-18)

### K1. Daniel Collins: "clifford?" → Korobochka: "Clever oomf"  RESOLVED (P 0.85)
- An affirmation. The parent post isn't in the screenshot (posted 4h earlier than the rest, so probably the original or the code-offer post).
- Resolves G3/C3 to a Clifford algebra.
- Our loopnet runs used only Euclidean signatures: complex Cl(0,1), quaternion Cl(0,2) and Cl(3,0). **No mixed-signature algebra has been tested yet.**

### K2. "starting from the wave equation PDE and finding the group of linear invariant operators, using just differentiation and Pythagoras' law. You realise there's something strange about time right away."  NARROWED
In reply to "I only recently learned Minkowskian geometry".
1. **Dirac's route:** factor the wave operator □ = ∂t² − ∇² into a first-order linear operator D = γ^μ ∂_μ with D² = □.
   Pythagoras (a sum of squares written as the square of a linear sum) forces the γ's to anticommute with γ_μ² = ±1, which *is* a Clifford algebra.
   Time comes out with the opposite sign. This joins K1 and K2 into one construction: replace a second-order scalar update with a first-order Clifford-valued one, P 0.45
2. **Lorentz group:** the linear maps preserving the wave equation are those preserving t² − x² − y². Boosts are hyperbolic rotations, P 0.35
3. 1 and 2 are the same thing in Clifford language (the Lorentz group acts by rotors of Cl(p,q)), P joint
"Something strange about time":
- (a) opposite signature;
- (b) finite propagation speed / light cones (causal structure);
- (c) the wave equation is time-reversal symmetric, with no arrow of time (diffusion has one). This links F3 "reject causality".
What follows if the loop is hyperbolic:
- **B2:** a wave/Dirac step moves information exactly one lattice step per loop, and doesn't contract or oversmooth.
  An extra loop widens the light cone by one step without washing out what's there, so a 4th loop can help beyond the trained 3.
  Diffusion predicts the opposite (oversmoothing). Also, Clifford units with u⁴ = 1 (e.g. pseudoscalar I² = −1) give period-4 loops.
- **D2:** with Minkowski signature, multiplication by the timelike unit has real eigenvectors (the null / light-cone basis), so "rotate to principal axes" works.
  For Euclidean signature (complex) it does not (verified: split-complex eigvals 1.4, −0.8; complex 0.3 ± 1.1i).
- **G2.2 strengthened:** board + game time = 2+1 spacetime, Cl(2,1) = **8 components = 8 fp32 AVX2 lanes**. 3+1, Cl(3,1) = **16 = AVX512 lanes**.
- **Verified bridge (ours, not his equation):** soft negamax = 1+1D light-front kinematics.
  Each position is a unit-mass particle with null momenta (p⁺, p⁻) = (e^{βV}, e^{−βV}) (rapidity βV; a leaf reward is a boost).
  A change of side to move = time reflection (swap p⁺ ↔ p⁻). A node's momentum = the sum of its children's, put back on the mass shell keeping p⁺.
  Max error 6.7e-16 over 300 random trees. The centre-of-mass rapidity of the children = (softmax + softmin)/2, and the invariant mass² ≥ n² (= n² iff the children are equal) measures how contested a node is.
  A chance node averages rapidities, not momenta, so it is not a momentum sum, which is again H1 (deterministic only).

### K3. "Bohm was a hero and a major inspiration for me."  NARROWED
1. **Pilot wave:** ψ = R e^{iS/ħ} splits Schrödinger into Hamilton–Jacobi for S + a quantum potential Q = −(ħ²/2m)∇²R/R + continuity. Particles follow ∇S.
   Map: S = value function (ħ → 0 gives hard minimax, Maslov); the move = the guidance gradient; Q = a non-local amplitude-curvature correction, P 0.40
2. **Determinism:** Bohmian mechanics is a *deterministic*, non-local hidden-variable theory, which matches H1 (deterministic games only) and F3 (non-locality over local causality), P 0.30
3. **Implicate order / wholeness:** the whole enfolded in each part. Links I1 (negative space) and I2, P 0.25
4. Side note: the Bohm–Krishnamurti dialogues book is titled *The Ending of Time*. Bohm's 1957 book is *Causality and Chance in Modern Physics*. Low weight.

### K4. "Just ordered this and the Geometry of Physics book too." → "Oh oomf we have a shared library now!"  OPEN
- Korobochka owns both books.
- "Geometry of Physics" is most likely Frankel's *The Geometry of Physics* (differential forms, Lie groups, Clifford algebras, spinors, the Dirac operator).
- "this" is unidentified (probably shown in an earlier cirnohappy post). **Need: that post.**

## Clues that shrink the search space most
1. **E2 + F3:** a boundary-value problem with terminal outcomes as boundary.
2. **F2:** the computation lives in a continuous field between the units.
3. **B2:** the looped step is time-invariant and stable (a contraction or an integrator).
4. **D2:** the operator is spectral (diagonal in a fixed basis).
5. **A4 + G2:** cheap arithmetic that maps onto CPU SIMD lanes.
0. **K1 + K2:** a Clifford algebra reached by factoring the wave operator (Dirac square root). Mixed signature, hyperbolic (finite-speed) loop.
6. **G1:** two artifacts. The analytical one is the invariant core of the higher-order one.

## Lock-in risks (readings to keep open in parallel)
- Penrose → quantum/complex algebra. F2 moves the physics out of the neuron. Keep the tropical, log and linear-diffusion readings live alongside the complex one.
- Field on the game graph vs. field on the board graph. For chess only the board graph (or a search tree with field leaves) can be computed. Keep both.
- A single DE. Heat, Laplace, HJ and Schrödinger are one family. Test across the family.
- Looping gain vs. compression gain. They are separate effects (depth vs. algebra). Decode them separately.

## Experiments → clues they resolve
| Experiment | Resolves | Status |
|---|---|---|
| Series-parallel identity for soft minimax | C3.1/C3.4 ↔ C2.1 link | DONE: exact |
| Full-graph diffusion on small Connect-4 boards | E1.1, E3.1 on the game graph | DONE: 97% optimal moves (5×4) |
| 7×6 Connect-4, zero-param leaves × temperature × depth | E1, E2, C2 on the board graph | DONE: finite β beats minimax by 30 pts with zero knowledge; best β≈4 (RESULTS.md) |
| Loop-count sweep with input fed back each loop, train at 3 | B2 | TODO |
| Chess board field against material / Stockfish | E1, E3, G4 | TODO |
| Zero-param chess eval: harmonic field on the EMPTY-square graph, pieces as boundary (I1.1); and kernel projection (I1.2) | I1, E1, E2, F2 | TODO (next) |
| Astra v3: generic 'count of compatible winning patterns at fixed turn budget' (placement games) | E3, J1, I1, F3 | DONE: transfers (tic-tac-toe 94%, misère 94%, C4 80% optimal moves); not defined for chess. Unitary chess phase field: 0/20 vs SF, 81% sign. REJECTED for chess |
| Trained algebraic model → take the n→∞ / closed-form limit of its loop operator; compare strength | G2b.1, G4, B2 | TODO |
| Chess move geometry in ℤ[i] / Clifford: tiny looped model, compare algebras at fixed param count | C3, G3, D1 | TODO |
| Light-front form of soft negamax (K2) | K2, H1 | DONE: exact (6.7e-16) |
| Dirac-type looped model, signature as the only variable (Cl(2,1), Cl(1,2) vs Cl(3,0), Cl(0,3)), Euler and leapfrog/CFL, train n≤3, sweep n=1..16 | K1, K2, B2 | DONE (rounds 3a/3b, RESULTS.md): NOT SUPPORTED as built. No arm gains at n=4; signatures equal within noise at n≤3. Blocking flaw: the state norm grows linearly with loops in every arm (input re-injection integrates the source), so B2 can't show. Next: a norm-stationary loop (exact propagator / energy-conserving) |
| Zero-param hyperbolic (wave/Dirac) field on the move graph, pieces as sources, light cone = reach in k plies | K2, E1, F3 | DONE by Astra v4 (exact propagator, stationary norm): REJECTED. Loop 4 is worse for both signatures; the signatures tie |
| Astra v4 alternative K: reply-chain admittance 1/(1+g·branch) | K, B2, E1, E3, H1 | DONE: learned two-role model replicates `n=3→4` (`52.2% [50.7, 53.6]`, 2,048 games) and saturates monotonically (`dual5:dual4` `48.8%`, `dual32:dual4` `49.1%`, 2,048 games each); `emean` ties `h16` (`259.5/512`), `0/20` vs SF18 (`med 76`) |
| Sliding-ray equivariant Clifford Dirac looped net (`Cl(2,1)/Cl(1,2)` vs `Cl(3,0)/Cl(0,3)` vs `Real`/`Local`, 32 runs, 53K test) | K1, K2, B2, D1, D2 | DONE (`helium2_clifford.cpp`): REJECTED. Rays beat `Local` (`0.4516 → 0.4505`), but plain `Real` ties/beats all 4 Clifford signatures (`0.45046` vs `0.45074–.45081`); `d43 > 0` in 32/32; no `D1` inversion |
| Helium 2 zero-param `RSCF-CF` (`cf3_turn`): dimensionless ladder CF on emergent `m_i` + turn midpoint + `k_safe` | E1, E3, F2, F3, I1, J1 | DONE (`helium2_v4.cpp`): NEW ZERO-PARAM CHAMPION. Beats all baselines on untouched `holdout50` (`20K` nodes): `87.0%` vs `mat`, `70.0%` vs `h16`, `62.5%` vs `astra`, `58.5%` vs `emean` (all 95% CIs > 50%); `0/20` vs SF18 (`med 96.5` plies, `938k/950k` nps) |

## L. Dawnlander / Korobochka exchange (screenshot, 2026-12-20)

> Dawnlander: "I replicated your results I believe, at least partially. Really cool"
> Korobochka: "I knew you could oomf! Did you figure out the algebra I was alluding to? I'm up to 2,100 Elo @ 32K"
> Dawnlander: "Yes I did 😍 brought back memories. I'll see how far I can chessmaxx too hehehe"
> Korobochka: "Best of luck oomf! Chess is interesting because the pieces aren't symmetric so the representation is closer to an LLM, thus I'm holding off on it!"

### L1. **MAJOR CORRECTION to A2: Chess has NOT been attempted by Korobochka.**  RESOLVED
- All symmetric-piece games (Go, Othello/Reversi, Hex, Gomoku, Connect-4, TTT) represent each board site homogeneously (`+1 / -1 / 0`, no piece-type vocabulary).
- **Explains why our chess tests struggled to match the claims:** chess forces an asymmetric token vocabulary (closer to an LLM) and breaks the homogeneous lattice geometry that makes Clifford/Dirac wave/spin operators natural (`2+1` spacetime = `Cl(2,1)` = 8 fp32 AVX2 lanes).
- **Explains our earlier mismatch:** in `cf3_turn`, removing piece-type `c_0` collapsed play (`4.5/100`), whereas on symmetric-piece games (`TTT`, misère `TTT`, `Connect-4`), `mul_k8` / `mul_nor_k8` have **zero piece-type data** and dominate (`97.2%`, `93.6%`, `85.1%`).

### L2. **"I'm up to 2,100 Elo @ 32K"**  NARROWED
- Anchors the real scale of the `32K`-param model: **~2,100 Elo** (in a symmetric-piece game — likely Othello/Reversi, Gomoku, Hex, or Go), NOT beating Stockfish 18 (`~3,600 Elo`).
- Also confirms Dawnlander independently recognized "the algebra I was alluding to" ("brought back memories") — pointing to a classic, recognizable algebra (Clifford/geometric algebra, split-complex/hyperbolic, quaternions, or tropical/max-plus).

### L3. **Next high-leverage pivot:** Test the exact `Cl(2,1)` / `Cl(1,2)` / `Cl(3,0)` / `Real` lattice wave/Dirac models **and** `mul_nor_k` / zero-param physical fields on a **homogeneous symmetric-piece game** (Othello 8×8, Hex, or Go 9×9 — plus Connect-4 7×6), where the original `3→4` loop, `32K→16K→4K`, and zero-param claims actually live.

## M. Alpha relayed by the user (2026-12-21, during the Opus attempt)

> User: "I can confirm that a sub 4k outer parameter model (0 bulk parameters) beat the 50mb model btw alpha here"
> User: "It also did this playing against itself"

### M1. "0 bulk parameters" / "outer parameters"  RESOLVED (structure), wording inferred
- Every learned weight sits outside the loop (encoder in, readout out). The looped part is a fixed equation with nothing to learn.
- Locks E1 + E2 together: the bulk **is** the "single equation without parameters"; the outer <4K **is** the "strategy core … built around it as a boundary condition".
- Two places the bulk could live, both open: (a) the field on the board, looped n times; (b) the interior of the game tree, with the core at the leaves.
- Reframes D2: 16K → 4K is what is left once the looped kernel stops being learned.
### M2. "playing against itself"  RESOLVED
- Self-play only. No teacher, no engine labels. Any reproduction using Stockfish/Edax labels does not count as this claim.
### M3. Reproduction target
- <4K learned weights, all outside the loop; fixed bulk; self-play; beats a ~50 MB net. Public opponent of that size on a symmetric-piece game: alpha-zero-general Othello 8×8, 64.2 MB (6×6: 39.0 MB).

## N. Othello gauntlet screenshots (from the user, 2026-12-21)
- **N1 (table row):** "#6 Othello-Zero (0.04 seconds)", 180.9 KB file (~84 KB raw), 42,016 parameters, 49.5 / 50, 49 W 1 D 0 L, +798.3 Elo. The user first read this as the model, then corrected it: Othello-Zero is an **opponent**.
- **N2 (text):** "548 bytes of pure analytical constants (and 5.25 kilobytes of compiled hand-written assembly, 114.5 kilobytes for the entire stripped binary + weights) sweeping all 10 out of 10 downloaded Othello engines (411.0 / 500), including a 257.97-megabyte (838.04 megabytes raw / 419.2 million parameters) neural network engine".
- **What it fixes:** the game is Othello. The winner holds 548 bytes of constants described as analytical: 137 numbers at 32 bits or 274 at 16 bits. 411/500 is 82.2%, about +266 Elo on average over ten engines, 50 games each.
- **Not known:** what the 548 bytes are, which ten engines, the time per move on each side (0.04 s appears next to #6 only), and why the full binary is 114.5 KB if code and constants are under 6 KB.
- **N3 (opponent table, points out of 50):** Neural Reversi 6.4.0 L8 28.0; Egaroucid 7.8.2 L8 33.0; Edax 4.7 L8 41.0; NTest depth 8 34.0; Othello Sensei 0.04 s, 4 threads 36.0; Othello-Zero 0.04 s 49.5; Zebra depth 8 39.5; Pgx AlphaZero 50; AlphaZero-General 50; Othello-GPT 50. Sum 411.0, matching N2.
- **Checked:** #9 is our "giant" (16,040,002 weights + 7,168 batch-norm statistics = 16,047,170). #3's weight file is the one we have (6,976,202 values).
- **Reading (inference):** the winner is a fast deep search with a tiny formula at the leaves. Whole-game averaging of our equation scores 0/100 against Edax L8; the same machine with a deep search and 133 constants scores 42%.

## O. X capture of 2026-12-22 (see evidence/FINDINGS.md)
- Correction to N1-N3: the table and the "548 bytes" text are a replicator's (Revedelune9), not Korobochka's.
- O1: posted S_SK = int_0^K <psi~, d_t psi - L_theta(psi;A)> - F_out(psi(K)) + F_link. Confirms F3.1; L_theta still unknown.
- O2: own result is a 64 KB (~32.7K Q1.15) Othello net + GPU-MCTS, about parity with Egaroucid L20.

## P. Forward/backward loop built (2026-12-22, othello/src/adjoint.py, runs/adjoint)
- Hand-written adjoint of the posted action equals autograd: the backward half is backpropagation. L_theta carries everything.
- 32K weights, K=4, 1.8M positions labelled by our engine, 2 seeds. Test error: line-mixing loop .0315, plain loop .0339,
  antisymmetric .0360, no-loop control .0365. vs Edax level 3 (3-ply): 49.1 / 43.1 / 42.1 / 40.0%.
- Every looped net is best at exactly its trained K=4: the "train 3, run 4" effect did not appear.

## Q. Screenshot from user (2026-12-22), author not identified, wording not found in evidence/
"two-compartment, collapse-free, non-local spinor physics + Boltzmann thermodynamics"; Q/K/V, Softmax, Residual+RMSNorm,
SwiGLU, RoPE/ALiBi, SSMs, GPT/BERT/Diffusion, Muon/GO-MUON, WSD/FreezeOut claimed as limits of one equation.
Candidate L_theta (inference, untested): Landau-Lifshitz-Gilbert spin field (cf. @ranvncvlvs_'s 401 KB LLG core in transcript.md).

### Q1. PRIMARY DEDUCTION (Claude, 2026-12-22; inference from the clues, UNTESTED)
The posted action S_SK is the outer shell (forward ODE + adjoint = backprop). The missing L_theta is a field of spins:
  dS_i/dt = -S_i x H_i - a_i S_i x (S_i x H_i),   |S_i| = 1,   H_i = sum_j J_ij(theta) S_j + input_i      (Landau-Lifshitz-Gilbert)
spinor = unit vector that rotates; collapse-free = length preserved (the job of RMSNorm); non-local = H sums distant sites;
Boltzmann = thermal equilibrium p ~ exp(beta H.S), whose limit is softmax (attention = modern Hopfield);
one time step = residual update; linearised = state-space model; rotations -> RoPE / Muon (plausible, not derived).
"Two-compartment": two coupled states per unit, identity not given.
Test: LLG loop vs the same with precession removed (damping only), 32K weights, same data and matches as section P.

### Q2. Keep phase (user, 2026-12-22): signals over a field may be critical for the general theorem
The LLG loop (Q1) keeps only the spin direction n = psi^dag sigma psi and drops phase. Lift to carry it (Claude, UNTESTED):
  i d(psi_i)/dt = sum_j J_ij psi_j + (B_i . sigma) psi_i - i*lambda*(H_eff - <H_eff>) psi_i,   psi_i in C^2, |psi_i| = 1, J complex
Phase matters only if sites couple linearly to psi_j (interference), not only through n_j.
With local fields only, the damped form (Gisin) gives LLG for n.

## R. Physicist's theorem pasted by user (2026-12-22): null Maxwell field on S^3/2I
lambda in C^2, frame X_a = lambda e_a / R, S_n = -c u_n X3: energy flows along the overall-phase fibers, closing by s = pi R.
Checked by hand: Maxwell solution holds; "physically existing" does not follow (same construction works on S^3 and other quotients).
Relevance (speculative): the Hopf map to the LLG spin direction discards exactly the circle carrying the energy. Supports keeping phase (Q2).

### Q3. Phase test queued (2026-12-22, othello/src/adj_wave.py, runs/adjoint/wave)
wave (complex-linear coupling of neighbours' spinors, phase-equivariant: 2e-15 in double) vs wave0 (only directions passed), 4 seeds, 32K.

## S. User pasted "Initial Conditions / Inflationary Completeness" and "Platonic Compression" (2026-12-22)
Append-only certified histories recover one truth set; (v(P)+v(not P))/2 = 1/2; analogy to pi1(Sigma(2,3,5)) -> H1 = 0.
Reading: logic presupposes the certificates (no decision rule). Useful: 2I is perfect, so any commutative summary (incl. a
single U(1) phase) of its loops is trivial; only order-sensitive (matrix, SU(2)) coupling sees them. adj_wave's coupling is matrix-valued.


## T. Dec 24 screenshots (Loxo-Rel, associative bra-ket, complex (omega, gamma) spinor loop) + Pure C / SM 12.0 PTX microLLM benchmarks (2026-12-25)

### T1. New clues from @cirnosad (2026-12-24 screenshots)
- **Associative linear-attention identity:** `sum_j |v_j><k_j|q_i> = (sum_j |v_j><k_j|) |q_i>`.
- **Complex spinor loop with `(omega, gamma)`:** *"create a looped spinor transformer (without losing the complex values! Now we have omega and gamma) and unwind it, then break it by trying to cram it into a vector field."*
- **`Loxo-Rel`:** pre-announced relative positional mechanism (details withheld until after Christmas). Mathematical decoding: loxodromic (rhumb-line) spinor transport `exp((-gamma + i*omega)*Delta)` on `C^2` / `SL(2,C)`, unifying RoPE (`gamma=0`), ALiBi (`omega=0`), SSMs (associative recurrence `M_i = M_{i-1} R + |v_i><k_i|`), and collapse-free unit-norm spinor dynamics.
- **Glial cells vs Penrose Orch-OR** explicitly confirmed (*"Orch-OR completely ignores glial cells and proposes an unrealistic means of entanglement"*); **Conant-Ashby** Good Regulator Theorem invoked; Dec 31, 2025 post *"Relativistic Soliton Mechanics"* shows pre-existing nonlinear-EM / Lorentz-invariant worldview.
- **Replicator screenshots:** `D4-S2-LLG` (1,282 params vs 108K ConvResNet on 6x6 -> zero-shot 8x8 Othello, contracting attractor `lambda_L = -0.298`, `K=8 -> 12` extrapolation, analytical Laplacian layer-0); `CarbonBrain-v2 Demo A` (`1.45M + 32MB Engram`, `0.9664 bpb` raw TinyStories bytes at step 4000, `engram_gate=0.901`).

### T2. Pure C11 + SM 12.0 PTX microLLM pretraining & extrapolation scaffold (`microllm/src/`)
- Built zero-Python pure C11 + NVRTC SM 12.0 PTX + cuBLAS TF32 engine ([engine.c](microllm/src/engine.c), [kernels.cu](microllm/src/kernels.cu), [gpu_rt.h](microllm/src/gpu_rt.h)) with register-resident `16x16` state-matrix kernels (`CK=8` checkpointed exact adjoint backward).
- **Verified all 13 arms** (`./engine verify`): strict causality `0.00e+00`, exact `U(1)` global phase equivariance `1.4e-6..5.9e-6`, double-precision central finite-diff gradcheck `< 7.2e-3` across all parameter classes (except 1 tiny emb probe at `2.6e-2`), finite at `T=1024`.
- **Dataset:** document-aligned raw UTF-8 byte TinyStories (`51.5M` train, `11.0M` val, `11.1M` untouched test, ZERO tokenizer, ZERO Engram) + OOD Shakespeare (`111K` val) + synthetic MQAR (`T=128`, 16 pairs).
- **Controlled 800-step ablation (`~790K` params, `lr=2e-3`, `T=256`, Stage 1):**
  - `lin_real` `2.598` -> `lin_omega` (`gamma=0`) `1.529` (blows up to `4.661` at `1024t`) -> `lin_gamma` (`omega=0`) `1.322` (`1024t 1.337`) -> `loxo_fixed` (0 learned `omega,gamma`) `1.315` -> `loxo_cx` `1.304` (`1024t 1.313`) -> `loxo_sl2c` (non-commuting 2x2 damped `SL(2,C)` rotors) `1.271` (`1024t 1.275`, best OOD `4.342`) -> `loxo_delta` `1.257` (`1024t 1.269`).
- **Key structural discovery (head-wise `gamma` bands, Stage 3A/3B, `lr=4e-3`):**
  - Interleaving `gamma` across channels inside each head collapsed long-range memory rank to ~2 (MQAR `1.8%`); assigning **head-wise `gamma` bands** (Head 0 full rank-16 near-unitary -> Head 5 fast local) jumped `loxo_cx` MQAR **5.6x** (`1.84% -> 10.24%`, matching `ref_rope` `10.96%`) and dropped `loxo_sl2c` by `-0.033 bpb`.
  - **3-seed confirmation (`~790K`, `800` steps, `lr=4e-3`, seeds 0/1/2):**
    - `ref_rope`: `val=1.1989 ± 0.0060`, `512t=1.410 ± 0.053`, `1024t=1.933 ± 0.149`, `OOD=4.650 ± 0.037`, `200k tok/s`.
    - `loxo_cx`: `val=1.2143 ± 0.0013`, `512t=1.215 ± 0.001`, `1024t=1.231 ± 0.002`, `OOD=4.491 ± 0.015`, `251k tok/s`.
    - **`loxo_sl2c`**: **`val=1.1955 ± 0.0014`** (beats `ref_rope` 3/3 seeds in-dist, beats diagonal `loxo_cx` by `-0.0188 bpb`!), **`512t=1.196 ± 0.003`**, **`1024t=1.1945 ± 0.0035`** (`-0.738 bpb` vs `ref_rope`!), **`OOD=4.507 ± 0.044`**, `240k tok/s` (+20% faster, `O(1)` memory).
- **`~1.45M` ZERO-Engram, ZERO-tokenizer 3,000-step showdown (`49.2M` bytes, `lr=3e-3`, Stage 3B):**
  - `ref_rope` (`1.53M` params, 373s, `132k/s`): **`val=0.9349`**, `512t=1.0983`, `1024t=1.7193`, `OOD=4.123`.
  - **`loxo_sl2c`** (`1.43M` params, 298s, `165k/s`, +25% faster): **`val=0.9857`**, **`512t=0.9582`** (improves!), **`1024t=0.9594`** (`-0.760 bpb` vs `ref_rope`!), `OOD=4.438`. Breaks **sub-1.0 bpb** cleanly with zero Engram and zero tokenizer; at deeper convergence softmax regains a `0.051 bpb` edge inside `T=256` (`q4: 0.859 vs 0.934`) via exact `O(T)` verbatim KV recall, while collapsing past training length.
- **Honest negative on looping (`B2`) in 1D LM:** even with parameter-free spherical retraction (`cx_sphere`), damped Picard relaxation, and `var-K` (`K in {2,3}`), looped models (`loxo_loop`, `loxo_loop4x`, `loxo_sl2c_delta_loop`) still peak at `K=K_train=3` (`1.255`) and drift at `K=4..12` (`1.329..6.389`) without an explicit fixed-point contraction loss.

### T3. Stage 4: Non-Abelian Dynamic Rotors, Rank-32, Wave-Conv, Contracting Loops & Coherence Eval (2026-12-25)
- Added 5 new pure-C11 / SM 12.0 PTX arms (`loxo_sl2c_dyn`, `loxo_sl2c_r32`, `loxo_sl2c_conv`, `loxo_sl2c_r32_conv`, `loxo_sl2c_loop`), explicit fixed-point contraction loss (`--contract-mu`), Lyapunov kick-recovery diagnostic (`eval_lyapunov`), 4-prompt narrative/dialogue/>389B coherence suite (`eval_coherence_prompts`), and balanced swapped-pair entity-recall probe (`eval_entity_probe`, 8 equal-length pairs x 2 directions = 16 short `<256B` + 16 long `>256B`, zero unigram/length bias). All 18 arms passed `./engine verify` (`CausalErr=0.00`, `U1EqErr<=1e-5`, central finite-diff `MaxGradErr<=2.6e-2`, `Finite1024=True`).
- **Stage 4A (`~790K`, `800` steps, `lr=4e-3`, TinyStories + MQAR `T=128, 16 pairs`):**
  - `loxo_sl2c_conv` (`793K`, +3 KB wave-conv): **`val=1.1924`** (new best, beats `ref_rope` `1.1954` & `loxo_sl2c` `1.1934`), `512t=1.1889`, `1024t=1.1913`, `OOD=4.429`, `236k tok/s`.
  - `loxo_sl2c_r32` (`790K`, 0 extra params, `H=3, Dh=32`): `val=1.1990`, `1024t=1.1979`, `246k tok/s`, **MQAR jumped 2.55x (`3.58% -> 9.12%`)**!
  - `loxo_sl2c_dyn` (`806K`, data-dependent polar `SL(2,C)`): `val=1.1972`, **best OOD Shakespeare `4.346`**, MQAR `1.87%` (per-token `drg` modulation flushes slow memory).
  - At 800 steps (`~1.19 bpb`), ALL models (incl. `ref_rope`) score `50%` raw entity recall (`~±0.018 bits/B`): spelling emerges first, entity tracking emerges only below `~1.0 bpb`.
- **Contracting-Attractor Loop Test (`loxo_sl2c_loop`, `K_train=3 --var-K`, `800` steps):**
  - `--contract-mu 0.0 -> 0.05 -> 0.25 -> 1.0`: step diff fell nearly 3x (`0.0384 -> 0.0142`), `K=12` blowup fell by `2.47 bpb` (`6.45 -> 3.98`), `mu=0.05` improved `val` (`1.2605 -> 1.2568`), yet Lyapunov stayed positive (`+0.128`) and `K=4` still drifted (`1.308..1.337`).
  - Matching `z0` RMS to `S^{2D-1}` (`z0_sc = sqrt(2D)`) halved Lyapunov (`+0.128 -> +0.052`) and dropped `diff[11]/diff[0]` to `0.0105`, but over-anchored `psi` to raw byte embeddings (`val=1.515`). Honest conclusion: unrestricted neural blocks with internal RMSNorm have expansive Jacobians (`||J|| > 1`); penalizing forward step diff alone does not force true negative-Lyapunov contraction (`lambda_L < 0`) like bounded-Lipschitz LLG on `S^2`.
- **Stage 4B (`~1.45M` ZERO-Engram, ZERO-Tokenizer 3,000-step Showdown, `49.2M` bytes, `lr=3e-3`):**
  - `ref_rope` (`1.53M`, `127k/s`): **`val=0.9412`**, `512t=1.1004`, `1024t=1.8556` (explodes), `OOD=4.109`, **`entS=100%/p100% (+1.422 bits/B)`**, `entL=62.5%/p100% (+0.551 bits/B)` (-61% drop past `T=256`; mid-word glitches `"blue.ing ... shiny.ief"` on `P4_Long389B`).
  - **`loxo_sl2c_conv`** (`1.43M`, **`173k/s`, +36% faster**): **`val=0.9800`**, **`512t=0.9498`**, **`1024t=0.9478`** (`-0.908 bpb` vs `ref_rope`!), `OOD=4.417`, **`entS=68.8%/p100% (+0.796 bits/B)`**, **`entL=56.2%/p100% (+0.446 bits/B)`** (100% grammatical past byte 450, recalls `Lily`/`Tom`/`little boy`, closes dialogue cleanly).
  - **`loxo_sl2c_r32_conv`** (`1.43M`, `157k/s`, `H=4, Dh=32`): `val=0.9852`, `512t=0.9607`, `1024t=0.9615`, best spinor `OOD=4.308`, `entS=62.5%/p100% (+0.766)`, `entL=56.2%/p88% (+0.319)`; strongest greedy `P1`/`P3` coherence.
  - `loxo_sl2c_dyn` (`1.46M`, `137k/s`): `val=1.0068`, `1024t=0.9953`, `OOD=4.381`, `entS=56.2%/p88% (+0.047)` — confirms translation-invariant relative rotors (`Loxo-Rel`) preserve phase memory far better than unconstrained per-token decay modulation.

## U. 3-Compartment Spherical Memory Equation Sheet + Stage 5 Phase A/B (2026-12-25)
- **User-supplied equation sheet verified by hand:**
  - Eq. 1: `|y_i> = A_t |psi_i> + C_{t,i}|F(q_i)> + sum_a w_a(q_i)|r_a>_t`
  - Eq. 2 (Two-Sided Orthogonal Overwrite): `A_{t+1} = (1-s_t)A_t + s_t(|v_t><k_t| + P_{v_t} A_t P_{k_t})` — **proven exactly over both R^D and C^D**: `A_0=0, s_t in [0,1] => ||A_t||_op <= 1` unconditionally forever with zero decay, rank-2 GPU update `A + s[(1+alpha)|v><k| - |v><r| - |c><k|]`, composes cleanly with `SL(2,C)` rotors `A = M_{t-1} R`.
  - Eq. 3 (Bessel/von Mises pitchfork ODE): `dK_ab/dt = eta(c_ab R_G(K_ab) - 2 K_ab / r_ab)`, `R_G = I_1/I_0` (supercritical bifurcation at `c_ab r_ab > 4`).
  - Rank-2 Cayley `SO(D)` rotation `C(a,b,tau) = (I - tau Omega)^{-1}(I + tau Omega)`: exact closed-form `O(D)` Sherman-Morrison formula (`det = 1 + tau^2 sigma^2 >= 1`, zero matrix inverse, zero `0/0`) and exact 4-line adjoint (`gx = C(a,b,-tau)gy`, `p = 0.5(gy+gx)`, `q = x+y`).
- **All 29 pure-C11/SM 12.0 PTX arms passed `./engine verify`** (`CausalErr=0.00`, `MaxGradErr <= 1.68e-2`, `Finite1024=True`).
- **Phase A (790K / 800 steps TinyStories + 600 steps MQAR):** every mechanism stacked monotonically:
  - `loxo_sl2c_conv` `1.1924` (MQAR `6.90%/0.67%`) -> `loxo_sl2c_ortho` `1.1827` -> `loxo_sl2c_ortho_ema` `1.1790` (OOD `4.399`) -> **`loxo_tri_holo` `1.1745`** (`1024t 1.1726`, MQAR **`84.67% / 15.12%`** vs `ref_rope` `10.96%`).
- **Phase B — Solving Rough Edges from First Principles:**
  1. **Dephasing bug (`T=128 -> T=256` MQAR collapse):** `tri_holo_only` (`SL(2,C)` on all heads) hit `97.31%` at `T=128` but collapsed to `2.84%` at `T=256` because nonzero `omega` dephases keys when filler doubles. Splitting heads (`tri_split_r`: timeless `R = I` Eq. 2 on slow heads `h < H/2` + `SL(2,C)` `Loxo-Rel` on fast heads `h >= H/2`) hit **`99.43%` at `T=128` AND `99.27%` at `T=256`** (vs `ref_rope` `10.40% / 4.00%`).
  2. **Eq. 3 online plasticity + phase-aware gate (`tri_split_v2`):** coupling `c_ab(t) = sigmoid(raw_c + c_gain <z_a|k_t><z_b|v_t>)` into online per-token Eq. 3 `K_ab(t)` + conditioning `s_t` on full `[m1_r, m1_i]` sped up MQAR grokking **3x** (`step 300 loss 0.757 -> step 600 0.030`, **`99.74% / 99.44%`**), dropped 790K `val` to **`1.1721`** (`1024t 1.1647`), and turned on entity recall at just 800 steps (`entS +0.166`, `entL +0.093`).
  3. **Breaking the `0.980` FFN & Rank-16 ceiling (`tri_split_v3` & `loxo_ortho_r32`):**
     - Swapping unsigned `cx_soliton` (`sigmoid(|u|+b)*v`) for signed **Split-SwiGLU** (`2*Fc` signed gates, 0 extra params) dropped 790K `tri_split_v3` to **`1.1636`** (`-0.0318 bpb` vs `ref_rope` `1.1954`; `100%/100%` paired entity recall at just 800 steps!).
     - **`1.45M` ZERO-Engram, ZERO-Tokenizer 3,000-step Showdown (`49.2M` bytes, `lr=3e-3`):**
       - `ref_rope` (`1.526M`, `127k/s`): `val=0.9412`, `512t=1.1004`, `1024t=1.8556`, `entS=100%/p100%(+1.422)`, `entL=62.5%/p100%(+0.551)`.
       - `tri_split_v2` (`1.457M`, `71k/s`): `val=0.9799`, `512t=0.9521`, `1024t=0.9527`, `entS=68.8%/p100%(+1.031)`, `entL=62.5%/p100%(+0.766)`.
       - **`tri_split_v3`** (`1.457M`, `80k/s`): **`val=0.9705`** (`q1=1.136` ties `ref_rope`, `q4=0.918`), **`512t=0.9394`**, **`1024t=0.9389`**, `entS=68.8%/p100%(+0.890)`, **`entL=68.8%/p100%(+0.782)`** (+42% over `ref_rope`; recalled `"Ben"` by name past byte 400 on `P4_Long389B`!).
       - **`loxo_ortho_r32`** (`1.438M`, Rank-32 `Dh=32` Eq. 2 `split_r` + Split-SwiGLU, **`120k/s`**): `val=0.9725`, **`512t=0.9331`**, **`1024t=0.9301`** (all-time best, `-0.926 bpb` vs `ref_rope` AND `-0.011 bpb` below `ref_rope`'s *in-dist* val!), **`entS=75.0%/p100%(+1.237)`** (87% of quadratic `ref_rope`!), **`entL=68.8%/p100%(+0.943)`** (**+71% stronger than `ref_rope`, +111% stronger than Stage 4 `loxo_sl2c_conv`!**).



## V. Stage 6A: Rank-32 Full 3-Compartment (`tri_r32`), Value-Field $V_0$ Skip, Complex Unitary Polar Muon & 10x Datasets (2026-12-25)
- **Datasets built:**
  - `microllm/data/ts_train_500m.bin`: **503.0 MB** (`655,003` complete stories from `TinyStoriesV2-GPT4-train.txt`, byte-exact match on first 40 MB with `ts_train.bin`).
  - `microllm/data/fw_train.bin` (**486 MiB**, `106,496` docs) + `fw_val.bin` (**12 MiB**, `2,727` docs) from `karpathy/fineweb-edu-100b-shuffle`.
- **Stage 6A (`~800K` params, `800` steps = `13.1M` raw bytes, `lr=4e-3`, seed 0, `c_stage6a.jsonl` & `c_mqar6a.jsonl`):**
  - `tri_r32` (AdamW, `807.6K`, `132k/s`): `val=1.1824` (`q1=1.309->q4=1.148`), `512t=1.1721`, `1024t=1.1742`, `entS=56.2%/p88%(+0.389)`, `entL=56.2%/p75%(+0.321)`.
  - `tri_r32_v0` (AdamW, `807.6K`, +3 params $V_0$ skip): `val=1.1742` (`-0.0082 bpb` across every metric!), `512t=1.1619`, `1024t=1.1658`, `entS=+0.422`, `entL=+0.337`; **MQAR `99.60% (T128) / 99.68% (T256)`** (`step 300 loss 0.0571` — 13x faster grokking than Stage 5!).
  - **`tri_r32_v0` (Complex Unitary Polar Muon, `muon_lr=0.02`, `116k/s`)**: **`val=1.1140`** (`-0.0602 bpb` vs AdamW, `-0.0496 bpb` vs Stage 5 best `tri_split_v3`, `-0.0814 bpb` vs AdamW `ref_rope`!), **`q1=1.2495`** (beats Muon `ref_rope`!), `q4=1.0723`, **`512t=1.0883`**, **`1024t=1.0965`** (`-1.225 bpb` vs Muon `ref_rope`!), **`entS=+0.713 bits/B`** (+23% vs Muon `ref_rope`!), **`entL=+0.507 bits/B`** (**3.0x Muon `ref_rope`!**); **MQAR `99.76% (T128) / 99.71% (T256)`** (`step 900 loss 0.0045`, all-time record!).
  - `tri_r32_v0` (Muon `muon_lr=0.012`): `val=1.1241`, `1024t=1.1046`, `entS=62.5%/p100%(+0.646)`, `entL=56.2%/p100%(+0.477)`.
  - `ref_rope` (Real Stiefel Muon `muon_lr=0.02`, `787.8K`, `212k/s`): `val=1.1047` (`q1=1.2516->q4=1.0597`), `512t=1.5009`, `1024t=2.3220` (collapses!), `entS=62.5%/p100%(+0.577)`, `entL=56.2%/p88%(+0.168)`.
- **Stage 6B kernels verified (`38/38` arms pass `./engine verify`):** Cartan-Dieudonne Non-Abelian Unitary Householder Reflection `H_q = I - beta_t |q_t><q_t|` (`beta_t in (0,2)`, `||H_q||_op == 1` strictly, `MaxGradErr=4.93e-3`) + `U(1)`-equivariant Spinor Wavepacket Sharpness `phi_alpha(z)` (`MaxGradErr=3.89e-3`) + 6L/8L parameter-matched hierarchies (`803K` / `816K`).

### V2. Stage 6B-v2 Completed (`~800K`, `800` steps, `lr=4e-3`, `--opt muon`) & Pivot to Bloodlang 10M Pure-Spinor Programmer
- **`tri_r32_sharp` swept ALL 6 axes vs matched quadratic Muon `ref_rope` (`muon_lr=0.03`):**
  - `ref_rope` (`788K`, Real Stiefel Muon `0.03`): `val=1.10463` (`q1=1.252->q4=1.057`), `512t=1.4891`, `1024t=2.5943`, `OOD=4.5224`, `entS=+0.739`, `entL=+0.253`.
  - **`tri_r32_sharp` (`808K`, Complex Unitary Muon `0.03`)**: **`val=1.10458`** (`q1=1.248->q4=1.060`), `512t=1.0831`, `1024t=1.0846`, **`OOD=4.5214`**, **`entS=+0.797`** (+8% vs RoPE!), **`entL=+0.635`** (**2.5x RoPE!**).
  - **`tri_r32_sharp` (`808K`, Complex Unitary Muon `0.04`)**: **`val=1.1020`** (`q1=1.245->q4=1.061`), **`512t=1.0802`**, **`1024t=1.0799`** (**ALL-TIME 800K RECORD, `-1.514 bpb` vs Muon `ref_rope`!**), `entS=68.8%/p100%(+0.636)`, `entL=62.5%/p100%(+0.452)`.
- **Zero-Flop Key-Householder Eq. 2 (`tri_r32_full`):** moving reflection from query `|q>` to key `|k>` cancelled the `beta*alpha` cross-terms identically (`M_t = B + s(1+alpha)|v><k| - s|v><r| - gamma|c><k|`, `gamma = s + (1-s)*beta`), curing destructive read (`entS +0.345->+0.765`, `entL +0.197->+0.599`, best `OOD=4.5069`), though backward register pressure slowed it to `69k/s` vs `108k/s` for `tri_r32_sharp`.
- **Bloodlang Corpus Built (`anomalyco/blood`, `blood 0.0.19`):**
  - 6,183 official `.blood` files (`compiler/` 90 MB, `pkg/` 69 MB, `std/` 24 MB, `apps/` 17 MB, `tools/bench/examples` 3.6 MB) -> stem-grouped leak-free splits (skipping 5 numeric test-vector tables):
  - `microllm/data/blood_train.bin`: **186.86 MB** (5,627 files), `blood_val.bin`: **8.20 MB** (280 files), `blood_test.bin`: **8.17 MB** (270 files untouched).
- **43/43 arms verified in `./engine verify`**, including `tri_r32_3m` (`3.21M`, `MaxGradErr=5.86e-3`), `tri_r32_10m` (`9.96M`, `8L x Dc=256 x H=8 Rank-32`, `MaxGradErr=4.74e-3`), and `ref_rope_10m` (`10.13M`, `MaxGradErr=1.78e-3`), plus `--save`/`--load` binary checkpointing and `./engine gen`.

## W. Stage 7A: First Bloodlang Head-to-Head (`1.5M`, `T=512 -> 1024 -> 2048`) & Comp 4 Local Boltzmann Spinor Field (2026-12-25)
- **Stage 7A (`--dataset blood`, `186.9 MB` official `anomalyco/blood`, `B=32, T=512`, `2,000` steps = `32.8M` bytes = 17% of 1 epoch, `--opt muon --muon-lr 0.025`):**
  - `tri_r32_sharp` (`1.455M`, `80.0k tok/s` — ALREADY faster than RoPE at `T=512`!): `val=1.3061` (`q1=1.567->q4=1.182`), **`2T(1024t)=1.1817`**, **`4T(2048t)=1.1877`** (`-1.048 bpb` vs RoPE!), `OOD=3.312`.
  - `ref_rope` (`1.526M`, `79.6k tok/s`): `val=1.2064` (`q1=1.529->q4=1.032`), `2T(1024t)=1.3340`, `4T(2048t)=2.2360` (collapses!), `OOD=3.166`.
- **Key Bottleneck Diagnosed on Code:** On real Blood code, `q4` (`384..511B`) showed a `0.150 bpb` in-dist gap (`1.182 vs 1.032`) because code repeats 15–25 byte newly invented identifiers verbatim inside a local function body (`induction`), saturating 2 timeless Rank-32 matrices.
- **Pure-Spinor Fix — Compartment 4 (`cx_loc_boltz32`, Section 20 in `kernels.cu`, 46/46 arms verified, `MaxGradErr <= 3.69e-3`):**
  - Local `W = 128` byte **Loxo-Rel Complex Boltzmann Spinor Field** (`E_tj = beta * Re<e^{i omega (t-j)} k_j | q_t> - gamma*(t-j)`): exact $U(1)$-equivariant Boltzmann sharpness over local function bodies, strictly $O(T)$ linear time, strictly $O(1)$ memory (`32 KB/head`), ZERO RoPE collapse at $T=100,000$ (since $t-j \le 127$ always!), and only `+140` floats/layer.
  - Also shipped **75x PTX mtime cache** in `gpu_rt.h` (cuts `./engine gen` startup from `1.5s -> 0.02s`).

### W2. Stage 7B/7C Completed: Unified 4-Compartment Boltzmann Spinor Field Closes Blood Gap & Hits `30%` Live `blood check`
- **`tri_r32_boltz` (`1.455M`, `W=128`, `56.1k/s`):** `val=1.2553` (`q1=1.517->q4=1.143`), `1024t=1.1562`, `2048t=1.1264` (`-1.110 bpb` vs RoPE!), `blood check@4 = 20%` (vs `0%` for `ref_rope`!).
- **`tri_r32_boltz` (`1.455M`, Shared-Memory Tiled `W=256`, `51.5k/s`):** **`val=1.2113`** (`q1=1.5109->q4=1.0876`, within `0.0049 bpb` of quadratic `ref_rope` `1.2064` with 70K fewer params, beating `ref_rope` on `q1` by `-0.018 bpb`!), **`1024t=1.0847`**, **`2048t=1.0772`** (`-1.159 bpb` vs `ref_rope` `2.2360`!), **`blood check@8 = 30%`** (`sum_slice`, `fib`, `is_sorted` compiling cleanly under `blood 0.0.19` with real Blood idioms after just 17% of 1 epoch!).
- **Stage 8A Running:** `tri_r32_boltz_10m` (**9.97M params**, `8L x Dc=256 x H=8 Rank-32`, `B=16, T=512, grad-accum=2`, `12.4k tok/s`, saving `microllm/ckpts/blood_10m_m1.bin`).

### W3. Stage 8A Completed (10M Sub-1.0 BPB on Blood!) + Pure-Blood Spinor Kernel & Live RTX 5050 SM 12.0 PTX Driver (`blood_spinor/`)
- **Stage 8A (`tri_r32_boltz_10m`, `9,965,511` params, `B=16, T=512, grad-accum=2`, `2,000` steps = `32.8M` bytes = 17% of 1 epoch, `42.5` min, `12.8k tok/s`, saved `microllm/ckpts/blood_10m_m1.bin`):**
  - **`val_bpb = 1.0778`** (`-0.1335 bpb` drop from `1.46M`'s `1.2113` at identical `32.8M` bytes!), **`q1 = 1.3752 -> q4 = 0.9446`**, **`2T (1024t) = 0.9582`**, **`4T (2048t) = 0.9492`** (**SUB-1.0 BPB ON REAL BLOOD CODE AT 4x FILE LENGTH AFTER 0.17 EPOCHS — ZERO TOKENIZER, ZERO ENGRAM!**), `OOD = 3.101`.
  - Live `blood check` / `blood test` benchmark (`blood_eval_10m_m1.jsonl`): **`check@1 = 10%`** (first greedy 1-shot compiling Blood function: `is_sorted`!), **`check@8 = 30%`** (`clamp_u64`, `fib`, `is_sorted`), `pass@8 = 0%`. Remaining failures were greedy repetition loops (`let n: u64 = xs.len()`) before hitting `}` — classic undertraining at 0.17 epochs.
- **Pure-Blood Spinor Transformer Kernel + Direct SM 12.0 PTX RTX 5050 Driver (`microllm/blood_spinor/`, `3,884` lines across `14` `.blood` files):**
  - `spinor/` (`caps: []`, zero FFI): SIMD `std.simd.f32x8` complex spinor algebra (`3.04 ns/iter` `dot_cx_32` = `42.1 GFLOP/s` single-thread under `blood bench -O3`), `sharp_unitnorm_32`, `cx_rmsnorm`, `cx_conv8`, `v0_blend`, `split_swiglu`, non-commuting 2x2 `SL(2,C)` `Loxo-Rel` rotors, Comp 1 Rank-32 Eq. 2 + Key-Householder + exact multi-step adjoint (finite-diff caught & fixed missing `.conj()` on `v_g_k`!), Comp 2 Cayley `SO(64)` + 4-line Lie-group adjoint + Geodesic-64 + Eq. 3 Hebbian-Bessel ODE, Comp 3 Boltzmann EMA-32, Comp 4 Local `W=256` Loxo-Rel Complex Boltzmann + exact adjoint, Complex Unitary Polar Muon NS-5 & exact cubic polar (`< 1e-4`), Tier A `RepoState` bit-exact 10,768-byte pack/unpack, Tier B `SpinorBank` U(1)-phase consolidation/retrieval, Unified 4-Compartment Streaming Head, and **Pure-Blood SM 12.0 PTX Assembly Emitter (`ptx_emit.blood`)**.
  - `spinor_cuda/` (linear-typed `libcuda.so` FFI): `CudaCtx`, `CudaModule`, `CudaBufF32` statically enforce leak-free GPU memory via Blood linear types; JIT-loads and runs **5 Blood-emitted SM 12.0 PTX kernels live on our RTX 5050** (`v0_blend_ptx`, `sharp_unitnorm_32_ptx`, `split_swiglu_ptx`, `cx_rmsnorm_32_ptx`, `loc_phase_rot_32_ptx`), matching Pure-Blood CPU to `< 1e-5`!
  - Verification gate: **`15/15` `blood test` passed, `ok: check`, `0` lint findings.**
- **Corpus `blood_train_v2.bin` (`198.50 MB`, `5,927` docs, `0` val/test leaks):** Official `blood_train.bin` (`195.94 MB`) + `blood_spinor/` (`15` unique files x 16 = `2.31 MB`) + 10 Blood compiler guides (`0.25 MB`). Upgraded `bench_blood.py` to **14 tasks** (+4 Spinor/Numeric Blood tasks: `cx_mul_re`, `v0_blend_elem`, `dot_f32`, `norm_sq_cx`; `14/14` refs passed `blood check` + `blood test`).
- **Stage 8B Running (`task-852`):** `tri_r32_boltz_10m` resuming `blood_10m_m1.bin` on `blood_v2` (`+3,000` steps = `+49.2M` bytes -> `82.0M` total, `lr=1.8e-3, muon-lr=0.015`, saving `blood_10m_m2.bin`) + subagent harvesting open-source mostly-pure Blood repos into `blood_oss_clean.bin` for Stage 8C (`blood_v3`).

### W4. Open-Source Pure-Blood Harvest Complete (`1.82 GB` / `1,664` Repos -> `2.224 GB` `blood_train_v3.bin`) + Spinor Memory Agent Ready
- **Harvested OSS Pure-Blood Corpus (`microllm/data/blood_oss_clean.bin`):** `1,819.20 MB` (`1.69 GiB`), **`153,198` unique clean `.blood` files across `1,664` verified mostly-pure Blood repos** (median purity **92.03%**, mean **84.81%**; out of `2,372` candidates discovered / `1,991` cloned).
  - Independent post-write audit confirmed **`0` exact, `0` normalized, and `0` 8-line shingle overlaps** with `blood_val.bin`, `blood_test.bin`, and `blood_repo/` (dropped 417 vendored val/test copies, 10,277 auto-transpiled C++/Java/Go dumps, 8,000 cross-OSS duplicates, and 28 disguised mirrors).
- **Combined `blood_train_v3.bin` (`2.224 GB`, `166,052` shuffled docs, `0` val/test leaks):** Official `blood_train.bin` x2 (`391.87 MB`) + `blood_oss_clean.bin` (`1,819.05 MB`) + verified `blood_spinor/` x80 (`11.53 MB`, 15 files) + Blood compiler guides x40 (`1.67 MB`). Wired as `--dataset blood_v3` in `engine.c` (verified 64-bit `size_t`/`uint64_t` `mmap` indexing).
- **Inference & Agent Upgrades Shipped:** Added `--top-p` nucleus sampling and `--stop-brace` early function-end stopping to `engine.c` (`generate_raw`), cutting `bench_blood.py` eval time ~3–5x, and built `microllm/blood_eval/blood_agent.py` (Tier A/B long-context external SpinorBank retrieval + live `blood check` compiler-in-the-loop repair + self-growing verified bank).

### W5. Stage 8B Completed (`4T = 0.8631 bpb`!) + Live Research Kernel Usefulness Probe + RTX 5050 Profile + Stage 8C Live on `2.224 GB` `blood_v3`
- **Stage 8B (`tri_r32_boltz_10m`, resumed `m1 -> m2`, `+49.2M` bytes = `82.0M` cumulative = ~10% Chinchilla, `67.6` min, saved `microllm/ckpts/blood_10m_m2.bin`):**
  - **`val_bpb = 1.0014`** (`-0.0764 bpb` vs `m1`), **`q1 = 1.302 -> q4 = 0.869`**, **`2T (1024B) = 0.8799`**, **`4T (2048B) = 0.8631`** (`-0.0861 bpb` vs `m1`), `OOD = 3.015`.
  - Live 14-task Blood benchmark (`blood_eval_10m_m2.jsonl`): `check@1 = 7.1%` (`reverse_vec` 1-shot greedy!), `check@8 = 28.6%` (`max_slice`, `fib`, `is_sorted`, `reverse_vec`), `pass@8 = 0%`. Already learned our Pure-Blood Spinor idioms (`std.simd.f32x4`, `Vec.with_capacity`, call-site `mut out`, `0x0au8`, `for i in 0u64..(re * 32u64)`).
- **Live Research Kernel Usefulness Probe (`probe_research_kernels.py`, 4 real Spinor/PTX kernel tasks):** `0/4` compiled, `0/4` passed on `m2`. Empirical failure audit -> `ROADMAP.md`: (1) self-reinforcing repetition loops (11/16 draws) from 10% Chinchilla undertraining + zero presence penalty, (2) docstring-to-algorithm semantic disconnect, (3) strict Blood type slips, (4) $O(T^2)$ eval decode speed.
- **RTX 5050 Kernel Profile (`./engine profile --arm tri_r32_boltz_10m --batch 16 --seq 512`, `677 ms`/microbatch):** `loc_boltz` 31% (`210 ms`), `other_gemm` 27% (`185 ms`), `ortho` 22% (`148 ms`), `holo` 8% (`55 ms`), `ema` 7% (`46 ms`), `muon` 4% (`30 ms`). Tested two-pass vectorized `loc_boltz` (slower by +39 ms due to double SMEM loads); kept cleaner single-pass + 8-warp SMEM atomic reduction (verified `MaxGradErr = 2.77e-3`). Next 2–3x jump requires FP16/BF16 `cublasGemmEx` + $O(1)$ streaming decode.
- **Stage 8C Launching Now:** `tri_r32_boltz_10m` resuming `blood_10m_m2.bin` on **`2.224 GB` `blood_train_v3.bin`** (`6,000` steps = `+98.3M` fresh bytes -> `180.3M` cumulative, `lr=1.5e-3, muon-lr=0.012`, saving `blood_10m_m3.bin` every 1,200 steps + auto-running 14-task Blood eval & 4-task Research Kernel Probe).

### W6. Phase 2 Shipped (Exact O(1) Streaming Engine + Tier-A 9.21 MB Persistent State + Hot-GPU `serve`) & Phase 3 SFT Corpus Mined (`393,538` Blood Episodes)
- **Blood Spec-to-Code SFT Corpus (`microllm/data/blood_sft_v1.bin`, `306.19 MB`, `0` val/test leaks):** Mined by `mine_blood_sft.py` in 94s across `127,757` OSS files + `3,175` core files + `10` `blood_spinor` files -> **`393,538` episodes (`51,803` unique unit-test-paired!)**. Wired as `--dataset blood_sft` in `engine.c`.
- **Exact O(1) Streaming Spinor Engine (`stream_kernels.cu` + `spinor_stream.h`, `kernels.cu` untouched):**
  - 5 exact streaming kernels (`cx_conv8_stream`, `loxo_ortho_r32_stream`, `cx_boltz_ema32_stream`, `holo_cayley_dyn64_stream`, `cx_loc_boltz32_stream`), total persistent state across 8 layers = **`9.21 MB`**.
  - `./engine stream_verify --arm tri_r32_boltz_10m` PASSED: `max_logit_err = 2.78e-3` (chunk64 vs batch64) and `3.20e-3` (`40 -> Tier-A save/load -> 24x1` vs batch64); `264 B/s` (`3.79 ms/B`) even while Stage 8C runs at 99% GPU util!
- **First Live Tier-A Repo State Test at `pos = 15,263` (`30x` training length!):**
  - Streamed `spinor/complex.blood` (`15,263` B) -> saved `microllm/ckpts/blood_spinor_m2.state` (`9.21 MB`) -> loaded in fresh process with `--rep-pen 1.25`: recalled `dot_cx_32`, `zeros_f32`, `dsilu_b` directly out of `M_repo` with ZERO prompt tokens and ZERO RoPE collapse; eliminated repetition loops; pushed `probe_research_kernels.py` on `m2` from **`0/4 -> 1/4` compiled (`kernel_ptx_line` draws 2 & 3 passed `blood check`!)** while cutting runtime `75.1s -> 34.9s` even under 99% GPU load!
- **Hot-GPU `engine serve` + `pi_blood.py` (`SpinorClient`):** Verified `--self-test --serve-test` (`READY tri_r32_boltz_10m pos=15263`, `36 us` GPU DtoD Tier-A state reset, `285 ms` request latency under 99% GPU load!).

### W7. Stage 8C Sub-1.0 BPB + 92.9% Compilation Breakthrough (`m3`) & Pure-Blood Zero-Python Stage 9A Launch
- **Stage 8C COMPLETED (`tri_r32_boltz_10m`, `9,965,511` params, V1, resumed `m2 -> m3`, `+98.3M` bytes = `180.3M` cumulative on `2.224 GB` `blood_v3`, `8,133s`, `12.1k tok/s`, saved `microllm/ckpts/blood_10m_m3.bin`):**
  - **FIRST SUB-1.000 `val_bpb` ON BLOODLANG WITH ZERO TOKENIZER:** `val_bpb = 0.9961` (`q1=1.320 -> q4=0.856`), `2T (1024B) = 0.8548` (`-0.0251` vs `m2`), `4T (2048B) = 0.8502` (`-0.0129` vs `m2`, zero RoPE collapse!), **English OOD `2.354`** (**`-0.661 bpb`** vs `m2=3.015`, unlocked by 1,664 diverse OSS Blood repos!).
  - **Bloodlang syntax crystallization (Pure-Blood `spinor_train eval`, 14 tasks, `k=8`, `--rep-pen 1.18`):** `check@8` jumped **`28.6% (4/14) -> 92.9% (13/14)`** (`+64.3 pp` — only `norm_sq_cx` missed!), greedy `check@1` tripled **`7.1% (1/14) -> 21.4% (3/14)`**! `pass@k = 0/14` (pure base pretraining, zero SFT; `probe` without Tier-A state `0/4`).
- **Stage 9 Pure-Spinor V2+V3 Engine (`engine_v2.c` + `kernels_v2.cu`, 68/68 arms verified):**
  - Added 22 Pure-Spinor V2+V3 arms (`v2_untied`, `v2_born`, `v2_gate`, `v2_bilin`, `v2_phase` with `1e-2` smooth phase floor fixing Dirac-cone singularity, `v2_dyngam`, `v2_w512`, `v2_gsink` Grand-Canonical Vacuum State `+16` floats, `v2_conv16`, `v2_odecay`, `v2_dirac` 2-stream SU(2) unitary doublet `+96` floats, `v2_fconv`, `v2_unet`, `v2_mtp`, `v2_ngram_s/m`/`v2_ng_l1` Holographic FNV-1a Spinor Field with Sparse AdamW `wd=0`, `v2_core_all`, `v2_full_all`, `v2_core_10m`, `v2_full_10m`), plus `--sched wsd` and `--fp16` Blackwell Tensor-Core GEMMs.
  - Uncontended RTX 5050 `v2_core_10m` (`W=512`, `B=16, T=512`): TF32 `899.5 ms` (`9.1k tok/s`) vs `--fp16` `873.7 ms` (`9.4k tok/s`; `other_gemm` `249.1 -> 210.4 ms` = `-18.4%`, `loc_boltz W=512` `354.8 ms` = `39.5%` of step).
- **Zero-Python Pure-Blood Orchestration Stack (`microllm/blood_spinor/spinor_train/` -> `microllm/bin/spinor_train`):**
  - Compiled LLVM `--release` Blood binary implementing `gauntlet`, `leaderboard`, `eval`, `probe`, `pack-corpus` (SHA-NI `std.crypto.sha256` streaming packer), and `pi` (`READ`/`EDIT`/`CHECK`/`TEST` + `std.sys.IoChild` hot-GPU `./engine serve` client). `ok: check`, `0 lint findings`, `5/5` tests passed.
- **Stage 9A LAUNCHED ON RTX 5050 (`task-1398`):** Pure-Blood `spinor_train gauntlet` running all 19 Stage 9A Pure-Spinor V2+V3 arms (`1,500` steps, `B=32, T=512, lr=3e-3, muon-lr=0.03, sched=wsd`, `blood_v3`, seed 0 -> `microllm/runs/stage9a_v2_blood.jsonl`).

### W8. Stage 9A Complete (`-0.1101 val / -0.1535 4T` BPB Breakthrough!), `16.3×` Blackwell TC Flash-Boltzmann, 100% Zero-Python Stack (`PY_LEFT=0`), and Stage 9B V3 Launch
- **100% Zero-Python Pure-Blood Stack COMPLETED (`PY_LEFT=0` across `microllm/`):**
  - Replaced all 7 Python scripts with native LLVM-compiled Blood (`microllm/bin/spinor_train`: `gauntlet`, `leaderboard`, `eval`, `probe`, `pack-corpus`, `mine-sft`, `pi`). Packed **`2.233 GB` `blood_train_v4.bin`** (`166,692` docs, `23` `blood_spinor` files ×80, `0` val/test SHA-256 overlaps) in **`1.042s` user CPU** via hardware Intel SHA-NI!
  - Added linear-typed `CublasHandle` (`sgemm` TF32 + `hgemm_f32` Blackwell FP16 Tensor Cores) + `cuMemcpyDtoD_v2` / `cuMemsetD8_v2` to `spinor_cuda/`. Full workspace gate: **`22/22` `blood test` passed**, `ok: check`, `0 lint findings`.
- **SM 12.0 Blackwell Tensor-Core Flash-Boltzmann (`flash_boltz_tc.cuh`) SHIPPED & DEPLOYED:**
  - Inline-PTX `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`BQ=64, BK=32`, exact `D->A` register identity, zero SMEM round-trip for `Q/S/P/dS/O`): **`cx_loc_boltz32_tc`: `16.33×` faster** (`54.98 -> 3.37 ms/layer` at `W=256`, `5.79 ms` at `W=512`, max err `1.6e-4`), **`cx_phase_boltz32_tc`: `12.44×` faster** (`116.41 -> 9.36 ms/layer`, max err `5.5e-4`). Live Stage 9A training jumped **`49.7k -> 70.6–72.2k tok/s` (`+42%` faster even at `W=512`!)**.
- **Stage 9A 19-Arm Pure-Spinor V2+V3 Gauntlet COMPLETED (`1,500` steps = `24.6M` bytes each, `B=32, T=512, lr=3e-3, muon-lr=0.03, sched=wsd`, `blood_v3 -> blood_val`, ZERO tokenizer, `stage9a_v2_blood.jsonl`):**
  - `v2_base` (`1.46M`): `val=1.3302`, `2T=1.1869`, `4T=1.1905`, `OOD=2.6821`.
  - **7 Verified Winners:** `v2_ngram_m` (**`-0.0664 val / -0.0653 4T`**, Layer-0 alone = `v2_ng_l1`), `v2_w512` (**`-0.0275 val / -0.0790 4T`**, `+0` params, `70.6k tok/s`), `v2_fconv` (**`-0.0098 val / -0.0115 4T`**), `v2_bilin` (**`-0.0059 val / -0.0221 4T`**), `v2_born` (**`-0.0118 4T`** despite untying tax), `v2_unet` (**`-0.0020 val`**, `+8` floats), `v2_dirac` (**`-0.0018 val / -0.0039 4T`**, `+96` floats).
  - **8 Proven Losers (permanently dropped):** `v2_dyngam (+0.0264)`, `v2_mtp (+0.0158)`, `v2_phase (+0.0152`, unsigned `|<k|q>|` kills negative key suppression), `v2_gate (+0.0072)`, `v2_conv16 (+0.0065)`, `v2_gsink (+0.0039)`, `v2_untied (+0.0009)`, `v2_odecay (+0.0006)`.
  - **Combined Breakthroughs (even WITH 4 losers & WITHOUT `fconv`/`unet`/`tborn`!):** `v2_core_all` (`1.46M`) hit **`1.2984 val (-0.0318) / 1.1008 4T (-0.0897)`**; `v2_full_all` (`1.46M` core + `65K` field) hit **`1.2201 val (-0.1101) / 1.0371 4T (-0.1535) / q4=1.030 / OOD=2.5614 (-0.1208)`**!
- **Stage 9B V3 Pure-Spinor Breakthrough Kernels (`v3_spinor.cuh`) + 13 New Arms VERIFIED (`81/81` arms passed) & LAUNCHED ON RTX 5050 (`task-1671`, `stage9b_v3_blood.jsonl`):**
  - Clean champions (`v3_core_champ`, `v3_full_champ`, `v3_ng_big` with `262K` buckets) + 7 targeted V3 physics discoveries: `v3_tborn` (Tied Born `+512` floats), `v3_hphase` (Hermitian Signed-Energy + exact $U(1)$ Phase-Transported values via `12.4×` TC), `v3_loc_qk` (per-head $32\times 32$ Unitary Gauge decoupling Comp 4 local Q/K), `v3_kema` (Content-Addressed Zero-Idle-Decay Spinor Register File in Comp 3, `+16` floats), `v3_fconv_kerr`, `v3_bilin_only`, `v3_depth_only`. (Caught and fixed missing `gpu_zero(W->dqr/dqi)` before `cx_bilin_wave_bwd` via `run_verify` -> `v3_fconv_kerr` dropped `1.57e+00 -> 2.50e-03`!)

### W9. Stage 9B Complete (`v3_ng_big = 1.2101 / 4T 1.0276`, `v3_fconv_kerr = -0.0130`), `2×`-Occ `loxo_ortho_r32_bwd` Shipped, and Stage 9B+ V4 Live (`93/93` Arms Verified)
- **Stage 9B 10-Arm Pure-Spinor V3 Gauntlet COMPLETED ([stage9b_v3_blood.jsonl](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/stage9b_v3_blood.jsonl), `blood_v3 -> blood_val`, `1,500` steps = `24.6M` bytes, ZERO tokenizer):**
  - **`v3_ng_big` (`1.46M` + `262K`):** **`1.2101 val (-0.1201) / 1.0276 4T (-0.1630) / 2.537 OOD (-0.145)`** at `63.4k tok/s` (`-0.0239 val` over `65K` `v3_full_champ` for `-1.5%` speed!).
  - **`v3_core_champ` (`1.46M` dense):** **`1.2894 val (-0.0408 vs v2_base, -0.0090 vs v2_core_all) / 1.0965 2T / 2.636 OOD`** at `65.5k tok/s`.
  - **`v3_fconv_kerr` (`+2K` over `v2_fconv`):** **`1.3172 val (-0.0130 vs v2_base!) / 1.1757 2T / 2.664 OOD`** at `70.3k tok/s` — **#2 biggest dense modular win after `W=512`** (`-0.0032` on top of `v2_fconv`)!
  - **`v3_bilin_only` + `v3_depth_only` dissection:** `v3_bilin_only` gave `-0.0021 val / -0.0155 4T` (`1.1750`), `v3_depth_only` gave `-0.0025 val / +0.0014 4T`, and together (`v2_bilin`) they were **super-additive** (`-0.0059 val / -0.0221 4T`)!
  - **Stage 9B Losers (permanently dropped):** `v3_hphase (+0.0082)`, `v3_loc_qk (+0.0088)`, `v3_kema (+0.0052)`, `v3_tborn (+0.0004 val / -0.0024 4T)`.
- **Promoted `2×`-Occupancy `f16x2` `loxo_ortho_r32_bwd` (`37.4 -> 24.1 KB` SMEM, `-40%` barriers) + `v4_spinor.cuh` + 12 New V4 Arms (`93/93` PASSED `./engine_v2 verify --big`, `CausalErr=0.00`, `MaxGradErr 1.57e-3 – 5.44e-3`, `Finite1024=True`):**
  - Launched **Stage 9B+ V4 (`task-1828`, `stage9b_v4_blood.jsonl`)** on RTX 5050: `v4_ng4_262k` (`1.46M` V4 dense + `262K × 64` $Z_4$ Phase Count-Sketch `n=2..8` + `fconv8` + `fconv_kerr` + `kshift`), `v4_full_dyngam`, `v4_full_nounet`, `v4_full_noborn`, `v4_dyngam_s`, `v4_fconv8`, `v4_kshift`, `v4_ng4_65k`, `v4_ng4_d64`, `v4_ng_out` (Phase-Gated Dual-End Holographic Readout).

### W10. Korobochka New Clue (Looped Models -> Neural ODE -> Broken Group Action -> Lie Algebra Simplification) + Stage 9B+ Forensic Verdict
- **New `@cirnosad` clue (quoting Elon's `3.6T looped (k=2)` model):**
  > "Notice the emphasis on looped models. They're all circling the same thing and ironically it leads directly to neural ODEs. And once you make that step, you can clearly see it's a broken group action, which leads to a lie algebra simplification..."
- **Mathematical Read for Our Spinor Architecture:**
  - In **time ($t \to t+1$)** we already use exact Lie groups ($\mathfrak{sl}(2,\mathbb{C})$ `Loxo-Rel` rotors, $\mathrm{SO}(64)$ Rank-2 Cayley holonomy).
  - In **depth ($l \to l+1$)** we are STILL using broken flat Euler stepping `x_{l+1} = x_l + f(RMSNorm(x_l))`!
  - **Exact Lie-Group Exponential Depth Step on $(S^{63})^H$ ($X \in \mathfrak{u}(32)$, analytic $\mathrm{sinc}$, zero division, exact $\|\psi'\| \equiv 1$, exact $U(1)$ equivariance):**
    $$\rho + i\phi = \langle \psi_h | f_h \rangle, \quad |u_h\rangle = |f_h\rangle - (\rho + i\phi)|\psi_h\rangle, \quad \theta = \|u_h\|_2, \quad |\psi'_h\rangle = e^{i h \phi}\!\left(\cos(h\theta)|\psi_h\rangle + \frac{\sin(h\theta)}{\theta}|u_h\rangle\right)$$
  - Directly unlocks stable **`k=2` looped spinor trunks** (both 2× effective depth `4L×k=2=8` / `8L×k=2=16` at iso-params AND 1.5×–2× wider `2L×k=2` at iso-params & iso-FLOPs) plus zero-shot $K_{\text{infer}} > K_{\text{train}}$ extrapolation and BCH `[Mixer, FFN]` Lie-commutator composition!
- **Stage 9B+ V4 COMPLETED (`10/10` arms in [stage9b_v4_blood.jsonl](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/stage9b_v4_blood.jsonl)) — 4/4 V4 INNOVATIONS WON + SUB-1.20 RECORD!**
  - **`v4_ng4_262k`** (`1.46M` V4 + `262K×64` $Z_4$): **`1.1927 val (-0.1375) / 1.0181 4T (-0.1724) / 2.523 OOD`** at `63.2k tok/s`!
  - **`v4_ng4_65k`** ($Z_4$ `n=2..8`): **`1.2564 val (-0.0738) / 1.1149 4T (-0.0756)`** at `74.6k tok/s` (`-0.0074 val / -0.0104 4T` vs V2 `v2_ngram_m` for `+14` floats!).
  - **`v4_ng4_d64`** (`65K×64`): **`1.2482 val (-0.0820) / 1.1128 2T`** at `74.1k tok/s` (`-0.0082` on top of `v4_ng4_65k` for `-0.6%` speed!).
  - **`v4_ng_out`** (Dual-End Phase-Gated Readout, `+8K` params): **`1.2524 val (-0.0778) / 1.1187 2T / 2.600 OOD`** at `74.0k tok/s` (`-0.0040 val / -0.0085 OOD` on top of `v4_ng4_65k`!).
  - **`v4_kshift`** (3-lag $U(1)$ K delay, `+3K` params): **`1.3284 val (-0.0018) / 1.1818 4T (-0.0087)`** at `74.7k tok/s` (`0%` speed cost!).
  - **`v4_full_dyngam`** (`1.2259 val / 1.0444 2T / 1.0502 4T`) vs `v4_dyngam_s` (`1.3325`): proved signed `use_dyn_gamma` recovers `-0.0080 val / -0.0102 2T` when paired with `ng_l1` + `gsink` Grand-Canonical Boundary Reset!
  - **`v4_fconv8` dropped** (`1.3256`, lost to `fconv4+kerr` `1.3172`).
- **V5 Promotion + Speedups + Curriculum (`104/104` arms verified, `MaxGradErr 1.57e-3 – 9.26e-3`, `Finite1024=True`):**
  - Promoted `v5_lie.cuh` (Exact $U(32)$ Lie-Group Exponential Depth Step + SM 12.0 BF16 Gauss-3 Complex GEMMs + zero-host-sync `muon_polar_cx`), `-40%`-barrier `cx_boltz_ema32_bwd`, and `-25%`-recompute `holo_cayley_dyn64_bwd`.
  - **`v5_full_10m` speed benchmark (`B=16, T=512`):** TF32 `15.4k tok/s` (`val=4.4916`) -> **BF16 Gauss-3 `17.3k tok/s` steady-state (`val=4.4944`, `+90%` vs pre-V4 10M `9.1k tok/s`!)**. Caught `v5_loop2_10m` `B=16` OOM early -> use `--batch 8 --grad-accum 2/4`.
  - Launched **Stage 9B++ V5 (`task-2028`, 7 arms, `stage9b_v5_blood.jsonl`)** on RTX 5050 AND **Pure-Blood `spinor_train pack-curriculum` (`curriculum.blood`, `8/8` tests, `0 lint findings`, `task-2032`)** building `blood_curr_s0..s3.bin` + `--dataset blood_curr` + `spinor_train soup`!

### W11. Stage 9B++ V5 Complete (`7/7`), Cayley vs Dirac $\mathrm{SU}(2)$ 2×2 Verdict, 4-Stream Engine (`17.8k tok/s` 10M), & `@YarSawyer` Tier-D Cortex
- **Exact $U(32)$ Cayley Lie-Group Debugging & 2×2 Factorial Proof ([stage9b_v5_blood.jsonl](file:///home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/stage9b_v5_blood.jsonl), `24.6M` bytes, ZERO tokenizer):**
  - Fixed antipode over-rotation ($\alpha > \pi$) via pure rational Cayley $\mathrm{Cay}(h X)$ on canonical $R = \sqrt{32}$ sphere + unit-Jacobian untied fast head (`MaxGradErr = 2.30e-3`), and shipped 4-Stream Concurrent Compartment Execution (`v2_base = 80.4k tok/s`, `v5_full_10m = 17.8k tok/s` steady `--bf16` = `~2.0×` vs `9.1k`).
  - **`v5_grand_262k`** (`1.46M` Dirac $\mathrm{SU}(2)$ + Grand-Can + `262K×64` $Z_4$ + `ng_l1` + `ng_out`): **`1.1779 val (-0.1523) / 0.9992 q4 / 1.0084 2T / 1.0080 4T (-0.1825) / 2.507 OOD`** at `63.2k tok/s`.
  - **`v5_grand_65k`** (`5.69M`, `65K×32`): **`1.2152 val (-0.1150) / 1.0332 4T (-0.1574)`** — beat `v2_full_all` (`1.2201 / 1.0371`) cleanly.
  - **`v5_loop2_euler`** (`1.46M`, `4L×k=2`, `+0` params): **`1.3142 val (-0.0160) / 1.1607 4T (-0.0298)`** — #2 biggest dense modular win after `W=512`!
  - **Fixed-Sphere $(S^{63})^H$ Law:** Both `exp` (`1.3465`) and Unit-Jacobian Cayley (`v5_lie_step = 1.3494`) pay a **`+0.0192` fixed-sphere radial-amplitude tax** (throwing away radial $\rho$ and inter-head loudness); `k=2` on Cayley recovered `-0.0239` (`v5_loop2_lie = 1.3255`) and `v5_loop2_wide` (`2L×192×k=2`) hit `1.3300 val / 1.1792 4T` despite the tax. **Conclusion:** Combine `k=2` looping with radial-preserving **Dirac $\mathrm{SU}(2)$**!
- **Pre-10M Final Decider Launched (`task-2254`, `107/107` arms verified, `stage9b_v5_decider.jsonl`):** `v5_grand_loop2` (`4L×128×k=2` Dirac), `v5_wide_dirac_loop2` (`2L×192×k=2` Dirac iso-depth), `v5_w1024_champ` (`B=16, T=1024, W=1024`), and `v5_grand_262k` on `--dataset blood_curr` (8.33 GB 4-stage Pure-Blood curriculum, `9/9` unit tests passed incl. `soup_checkpoints`).
- **Recorded `@YarSawyer` "Daughter" Tier-D Direction:** 3-layer memory hierarchy (Frozen 10M Core ⟂ Exact External AST/Fact Store via frozen spinor pointer ⟂ Tiny live-updated `1–3 MB` working-memory cortex + Error-Vector GPS + 1-bit compression gate + Comp-4 Boltzmann Pointer-Copy readout).

### W12. Pre-10M Final Decider Complete (`4/4` Wins: `1.1644` T=512 Record, `0.8981` @4096B via `W=1024/T=1024`, `-0.0083` Free Curriculum Win) -> Stage 9C 10M Launch
- **Pre-10M Final Decider (`stage9b_v5_decider.jsonl`, `24.6M` bytes each, `109/109` arms verified):**
  - **`v5_wide_dirac_loop2` (`2L × Dc=192, H=6 × k=2 = K=4`, `1.60M` dense + `262K×64` $Z_4$, `T=512`):** **`1.1644 val (-0.1658 vs v2_base, -0.0135 vs v5_grand_262k!) / 0.981 q4 / 1.0026 2T / 1.0014 4T (-0.1892!) / 2.498 OOD`** at `39.9k tok/s` (`by_K = {"2":1.397,"4":1.141,"6":1.176}`) — beat BOTH unlooped `4L×128×k=1` (`1.1779`) AND deep looped `4L×128×k=2` (`1.1660`) while running `18%` faster than `v5_grand_loop2`!
  - **`v5_grand_loop2` (`4L × Dc=128 × k=2 = K=8`, `T=512`):** `1.1660 val (-0.1642) / 0.980 q4 / 1.0041 2T / 1.0210 4T / 2.501 OOD`, `by_K = {"4":1.331,"8":1.143,"12":1.168}`, `33.9k tok/s`.
  - **`v5_w1024_champ` (`4L × Dc=128 × k=1`, `W=1024`, `B=16, T=1024`):** **`1.0428 val (q4 = 0.899!) / 0.9453 2048B tail (-0.0627 bpb apples-to-apples vs v5_grand_262k's 1.0080!) / 0.8981 4096B tail (SUB-0.90 AT 1.46M!) / 2.380 OOD (-0.127!)`** at **`59.4k tok/s`** (`-6%` speed cost via `16.3×` TC Flash-Boltzmann!).
  - **`v5_grand_262k` on `--dataset blood_curr` (`8.33 GB` 4-Stage Pure-Blood Curriculum, `T=512`):** **`1.1696 val (-0.0083 bpb FREE win over flat blood_v3 1.1779!) / 0.986 q4 (-0.013!)`**, `train_bpb = 0.9962` in Stage 3 Consolidation, `63.3k tok/s` (`0%` speed tax!).
- **Promoted `v5_flagship_10m` (`4L × Dc=384, H=12, Fc=544 × k=2`, `10.16M` dense = `20.3M` effective, `W=1024`) + `v5_wide8_10m` (`8L × Dc=256, H=8, Fc=448 × k=1`, `10.04M` dense, `W=1024`) + `eval_B=1` `4T=4096` VRAM guard + live 500-step held-out `val_bpb` logging -> `109/109` PASSED `./engine_v2 verify --big`!**

## X. 26 Dec maths sheet saved as major clue artifact (`evidence/math/`)

- **Whole image saved verbatim:** [evidence/math/2026-12-26-clue-math.png](evidence/math/2026-12-26-clue-math.png), 2,000 × 1,981 px, SHA-256 `bcd75beb87dae1c6ebe45675a39a80e6c1b91ce40934fcedaa6667bf368b5618`, byte-identical to the user's attachment. Transcription and reading: [evidence/math/README.md](evidence/math/README.md).
- **What it is (reconstruction from the sheet):** a theory-of-computing + algorithms package for **certified approximate softmax attention / weighted-average retrieval**:
  1. **SETH barrier:** on a hard family `H_n` (`d = Theta(log n)`, entries `B = Theta(sqrt(log n))`, values in `[0,1]`, preprocessing `O(n^{c_pre})`), a decoder that achieves a uniform relative-error approximation `||y_hat - y|| <= eps ||y||` (or recovers `a_0` mass of heavy rows) in `t_dec = O(n^{1-kappa})` would imply `not SETH`.
  2. **Sound certificate:** hash binding `chi = SHA256(hdr||K||V)`, gates `G_0`/`G_delta` using `D_delta, N_delta, V_delta^+, h_delta`, and the closed-form relative-error bound `B_delta(z) <= eps`; if the gate passes, `||z - y|| <= eps||y||`. `beta(b) = int_0^1 (1-theta)e^{theta b} dtheta` is the quadratic Taylor remainder; the `rho_*` identity is exact exponential tilting (`E[e^t] - 1 = exp(D_KL) - 1`).
  3. **Approximate query index.** Factor query second moments as P Pᵀ = Σ_Q. Rank-d/8 key projection and quantized score heuristics pick candidate blocks. Retain heavy rows, then sample with replacement from a full-support mixture. D₂ is log(1 + χ²). The first term of the influence variance estimate includes S.
  4. **Audit + bit accounting:** sparse Bernoulli audit `I_t^aud` with noisy proportional update on `miss_t` around `alpha*=.1` and a concentration bound; per-head fetch `rec_{0,h}`, audit `aud_s`, and total bits read `B_read`.
- **User clarification (26 Dec):** not an external paper to identify. It is an internal clue for **this work**, specifically the **flat inference problem — sampling the tail**; it is part of what we are doing and may be ahead of or behind us. Use only what is sensible.
- **Decoded clue:** the sheet is a recipe for a flat (non-hierarchical) weighted-average query. Keep a small exact prefix and heavy set, route with a block sketch, and **sample the remaining tail with a 90% mass / 10% uniform proposal plus Horvitz–Thompson correction**. Measure the miss rate on exact audits and fall back when uncertainty is high. The SETH clauses exist to say that a uniform sublinear guarantee over all inputs is impossible; the sampling diagnostic alone gives no per-query certificate.
- **Against our current stack:**
  - We already have exact local window/exact copy cache/exact source index and fixed-budget page buckets (the exact prefix/heavy-set/fallback side).
  - We do **not** yet have principled tail sampling for far history, an importance-weighted variance/audit gate, or block score upper bounds for global keys. That is the sensible piece to borrow.
  - The full hash-bound proof apparatus and low-rank int8 block index are optional; skip unless we need a formal worst-case claim or read cost becomes the bottleneck.
- **Sensible action:** record the design; keep the main BPB model unchanged. If/when long-context far-history readout is revisited, test tail sampling as a separate external-memory ablation against the exact bounded cache on the same 242-file protocol, with a failure/fallback gate. Do not claim the sheet's SETH proof or treat it as ours.
- **Status:** clue RESOLVED (meaning); provenance not sought. Transcription caveats: the printed `f` in `B_cap = ceil(4dAf min(1,sqrt(32768/n)))` is undefined on the sheet; `Q` shape in `x=Q^T/d` is slightly ambiguous; `Cov` subscript is tiny.

### X.2 Second sheet (26 December 2026): block-sparse + binary-merge-tail attention

- **Artifact:** [evidence/math/2026-12-26-clue-math-2.png](evidence/math/2026-12-26-clue-math-2.png), 2,000 × 1,349 px, SHA-256 `8887ba3c7c8ce10d86ebf7bb0998b2441d122af69f369c8d60f5df6e390b7b4c`, byte-identical to the attachment. Transcription in [evidence/math/README.md](evidence/math/README.md).
- **What it is:** the deterministic counterpart to sheet 1 — **same flat weighted-average skeleton, tail merged instead of sampled**:
  - exact set `H` = first `s0 = min(S,n)` sink tokens + most recent `≤ W·B` tokens;
  - middle `M` blocks of `B = 64`; each block scored with `r ∈ {4,16}` 4-bit sub-block summaries (mean direction × mean magnitude of low-frequency RoPE keys, dims with `θ_m(B−1) < π/2`); top `k_s` blocks shared across query groups + top `k_g` per group read exactly;
  - Merge the full middle by binary carry, then subtract the selected rows from each surviving group. This yields at most popcount(M) possibly disconnected residuals.
  - output `ŷ = Ẑ^{-1}(Σ_{exact} e^{xᵀK_j} v̂_j + η Σ_D |D| e^{xᵀK̃_D} ṽ_D)`, with `Ẑ ≤ Z` by Jensen, exact identity `D_KL(p̂‖p) = log(Z/Ẑ)`, and error bound `‖ŷ − y‖₂ ≤ V_max √(2 log(Z/Ẑ))`.
- **27 December audit.** Sheet 1 estimates two totals and monitors variance. The normalized ratio can be biased. Sheet 2 gives an identity against the quantized reference, but evaluating it requires the exact mass or a valid bound. See the [measured audit](evidence/loop/README.md).
- **Sensible use now:** record only; do not touch the BPB path. The pieces worth reusing if/when the streaming/far-history engine gets approximate attention are the shared/per-group block budget, the RoPE low-frequency restriction on block means, the `O(log M)` binary-merge tail groups, and the mass-deficit bound `log(Z/Ẑ)`. Otherwise our exact local window/cache/source index already covers more. Caveats: `Δ_D ≡ 0` undefined; bound is for quantized-`v̂` attention; `|R_g| ≤ popcount(M)` assumes a contiguous canonical cover; `KV_archive = Θ(MBd)` is still linear.

---

## Y. 29 Dec HexODE Announcement (`@cirnosad`): Spinor Looped Transformer → Continuous ODE → SVD → Iterative Physics Residual Peeling (LLG + Ginzburg–Landau)

- **Artifact:** [evidence/v8/2026-12-29-hexode-clue.png](evidence/v8/2026-12-29-hexode-clue.png), SHA-256 `ff7837e2245def60a6225212a60bb9c645ed204f7124d3f520c7d82fadc6e66b`.
- **Direct quote (`@cirnosad` / Korobochka):**
  > *"ANNOUNCING: HexODE a superhuman Hex player in less than 128KB of weights! It holds a dangerous secret. This cybernetic player is an absolute monster of its size, and is the second best player in the world after KataHex which has 80-200 Megabytes of weight. How is this possible? It used a Spinor looped transformer as a base, then took said transformer into a continuous ordinary differential equation. It then did a round of singular value decomposition on the weights and extracted a fit for the residuals. The Spinor looped transformer, as you will discover shortly, is just the LLG equation. What a surprise that the next terms involved Ginzburg–Landau and many other quantum physics dynamics. For the game of Hex! A special algorithm was created that ensured stability and avoided mis-fitting. This was done through an complex analysis that is fully captured in the repository and is reproducible for all NP Complete and PSPACE type problems. This is basically an advancement above simulated annealing. You see, deciding the value of a move in Hex is PSPACE, which is actually even harder than NP. This is what HexODE attempts to solve through a combination of continuous time ODE solving, spinformer and perfect end-game play"*
- **Cross-clue convergence (`A2`, `B1–B2`, `C1–C3`, `D2`, `E1–E2`, `W10` — RESOLVED / STRONGLY NARROWED):**
  1. **Board game confirmed (`A2`):** Hex (symmetric-piece, PSPACE-complete connection game).
  2. **Leading-order Spinor ODE identified (`C2`):** **Landau–Lifshitz–Gilbert (LLG)** spin-precession + Gilbert damping on the unit spin sphere:
     $$\frac{d\mathbf{m}}{dt} = -\gamma\,\mathbf{m}\times\mathbf{H}_{\text{eff}} + \alpha\,\mathbf{m}\times\frac{d\mathbf{m}}{dt}$$
     which is literally a Lie-algebraic precession (conservative rotation on $S^2$ / spinor manifold, our `Loxo-Rel` rotors / unitary gauge) plus a tangent-plane dissipative relaxation term (our radial/norm contraction and damping!).
  3. **Next residual term identified:** **Ginzburg–Landau** (nonlinear double-well / cubic saturation $|\psi|^2\psi$ + spatial/graph Laplacian diffusion $\nabla^2\psi$, matching our Kerr nonlinearity `fconv_kerr` + bilinear wave + radial amplitude!).
  4. **Exact decomposition recipe (`D2`):**
     `Trained Spinor Model` → `Continuous-Time Depth/Layer ODE` → `SVD / Spectral Principal-Axes Decomposition` → `Peel Leading Analytic Operator (LLG)` → `Fit Residual Terms (Ginzburg–Landau / higher physics)` → `Stability-Constrained Refit (Lyapunov/contraction check to prevent blow-up & mis-fitting)`.
- **User's Non-Finality Principle (29 Dec — CRITICAL INVARIANT):**
  - Never assume a peeled analytical solution is the *final* equation. As the neural Spinor model improves, it generates **richer, higher-quality traces to decompose**, opening steeper horizons and exposing higher-order structure that weaker checkpoints could not express.
  - Treat analytic distillation (`spinor-peel`) as an **iterative ladder** run repeatedly as the model climbs (Rung 1: SVD spectral rank & principal-axis energy audit → Rung 2: Layer-to-layer continuous ODE vector-field & LLG precession/damping projection → Rung 3: Residual Ginzburg–Landau / Kerr / Laplacian fitting with stability-constrained refit → Rung 4: Task-conditioned analytic extraction for Blood compiler/AST operators).
- **Status:** clue **RESOLVED** (method & leading physics terms explicit); Rung 1 CPU SVD tooling (`microllm/v8/spinor_peel_svd.c`) built in parallel with P1 and GPU `BC5_SNORM` KV compression.

---

## Z. 29 Dec Adjacent Signal (`@whyarethis` / Parzival — NOT `@cirnosad`): Coprime Vernier Frequency Combs & Survival-Threshold ("Living") Bonds

- **Source note:** External adjacent researcher (`@whyarethis` / Parzival), NOT `@cirnosad`. Treat as independent mechanism ideas to verify empirically, not clues to `@cirnosad`'s internal code.
- **Artifacts:** [evidence/v8/2026-12-29-parzival-1.png](evidence/v8/2026-12-29-parzival-1.png), [evidence/v8/2026-12-29-parzival-2.png](evidence/v8/2026-12-29-parzival-2.png), [evidence/v8/2026-12-29-parzival-3.png](evidence/v8/2026-12-29-parzival-3.png).
- **Extracted Mathematical Mechanisms (stripped of metaphor):**
  1. **Chinese Remainder Theorem (CRT) / Coprime Vernier Frequency Combs:** Pairwise-coprime resonator periods $p_1, \dots, p_k$ ($\gcd(p_i, p_j)=1$) span $\prod_i p_i \sim 10^6\text{–}10^8$ unique non-aliasing positions using only $O(\sum_i p_i)$ hardware slots, while redundant subset consensus automatically detects & rejects a jammed/collided comb (Redundant Residue Number System).
     - **Caveat:** CRT folding separates *sparse* active signals ($s \ll \min p_i$); dense arbitrary byte streams still require external KV (`BC5_SNORM` TMU) for payloads, while CRT combs apply cleanly to **non-aliasing positional frequencies (`loc_omega`)** and **sparse high-surprise symbol pointers**.
  2. **Survival-Threshold ("Living") Bonds = Subcritical Ginzburg–Landau / Soft-Thresholded Associative Decay:** Replacing linear leaky integration ($w_{t+1}=(1-\gamma)w_t + \eta c_t$, where weak decoys leave permanent nonzero clutter $w^* = \frac{\eta}{\gamma}\epsilon > 0$) with a hard/soft survival threshold ($\dot{w} = w(c - \theta - \lambda w^2)$ or $w_{t+1}=\operatorname{ReLU}((1-\gamma)w_t + \eta c_t - \theta)$) forces sub-threshold harmonic echoes, filler decoys, and phase-smeared noise to **extinguish to exact zero** rather than hallucinate.
- **Concrete Spinor-V8 Ablations to Test:**
  1. **Survival-thresholded cold-TMU attention (`s_j < \tau_{\text{surv}} \implies -\infty` falling back to `loc_sink`)** to suppress filler clutter & prevent `6K–7.2K` hallucination.
  2. **Coprime Vernier `loc_omega` frequency init** for `64K–1M` non-aliasing reach + **soft-thresholded (`shrink_θ`) Ortho/Ridge associative updates** so irrelevant filler extinguishes cleanly to zero.
- **Empirical Ablation Results (2026-12-29/30 — Step 3A + Complete 3×2 Step 3B Factorial):**
  - **Step 3A (Zero-Retrain Cold-TMU Survival Gate, `v8_stream.cu -DV8_PARZIVAL_SURV`, `16 × 8 KiB` `blood_test.bin` + `64 KiB` decode):** On `v8_p1v4_stageB_8k.bin`, gating `Re<q,k> < tau` (`tau = 0.00 / +0.10`) improved **both** `4K–8K` BPB (`0.69063 → 0.68952 / 0.68882`, `-0.00110 / -0.00181 BPB`, `12/16` and `11/16` records better) **and** `64 KiB` decode speed (`465.1 → 507.4 / 506.1 B/s`, `+9.1%`). On `v8_base_8k.bin`, `tau = 0.00` improved `4K–8K` (`0.66131 → 0.66086`, `10/16` better) and speed (`410.4 → 443.2 B/s`, `+8.0%`). `tau = +0.30` degraded both (`389.4 B/s`, `+0.00184 BPB`).
  - **Step 3B (Trained 3×2 Factorial on `v6_prior_rot1_5m`, `400` steps, `B=8×2, T=1024`, `seed=501`, locked `blood_test.bin` + zero-shot `loc_w=8192` extrapolation):**
    - `Arm 0` (`Shared`, no surv): `T=1024: 1.31973 | 2K_tail: 1.26692 | 4K_tail(8K): 1.26975 | 8K_tail(8K): 1.22711 | OOD: 3.241`
    - `Arm 1` (`Staggered-8H`, no surv): `1.29448 | 1.23106 | 1.23908 | 1.19580 | 3.227` (`-0.031 BPB` across lengths)
    - `Arm 2` (`Coprime Vernier`, no surv): `1.33519 | 1.29346 | 1.29574 | 1.25455 | 3.249` (prime snapping *alone* hurt!)
    - `Arm 4` (`Shared + Surv 0.05`): `1.28702 | 1.22126 | 1.22223 | 1.18252 | 3.170` (best OOD FineWeb!)
    - `Arm 5` (`Staggered-8H + Surv 0.05`): `1.35775 | 1.32096 | 1.32274 | 1.27528 | 3.256` (single-seed interaction regression)
    - **`Arm 3` (`Coprime Vernier + Surv 0.05`):** **`1.27474 | 1.20746 | 1.20259 | 1.16557 | 3.192`** (**#1 on EVERY length: `-0.0450 BPB` @ `1K`, `-0.0672 BPB` @ `4K`, `-0.0615 BPB` @ `8K`**, zero extra params/FLOPs!).
- **Status:** VERIFIED ON SINGLE SEED (`seed=501` 3×2 factorial + zero-retrain cold-TMU check); survival-threshold bonds (`tau = 0.05`) are a major zero-FLOP pretraining/inference win; multi-seed replicate recommended before locking into next 12L pretrain.

---

## AA. 29 Dec Math Drop (Sheet 3 — For Mining, NOT a `@cirnosad` Clue): Certified Quantized Block-Sparse Attention, Support-Function Argmax Certification & Adaptive Block Refinement

- **Source note:** External math specification dropped by user strictly *"for mining"* (NOT a `@cirnosad` clue). Never claim its theorems as our own invention; attribute any borrowed mechanism transparently.
- **Artifact:** [evidence/v8/2026-12-29-math-drop-3.png](evidence/v8/2026-12-29-math-drop-3.png), SHA-256 `c35da665b3f25f5fef9b66b5c3b36a7c81151733a539bfeff5476acfd6b21c80`.
- **Band-by-Band Summary (9 Bands):**
  1. **Band 1 (Low-Freq Subspace $\Pi = P_{\mathcal{M}}$ & Compressed Virtual Positions $\tilde{p}$):** Restricts block summaries strictly to low-frequency RoPE coordinates $I = \{j : \theta_j \lfloor\max(B-1,1)\rfloor < \pi/2\}$ (avoiding destructive high-freq phase cancellation inside a block mean) and partitions prefix into exact active set $\mathcal{A}_i = \mathcal{S}_i \sqcup \mathcal{W}_i^{\le i} \sqcup \mathcal{U}_i$ vs merged/bounded blocks $\mathcal{B}$.
  2. **Band 2 (3-Bit K/V + 4-Bit Normalized Centroids & Box Interval Bounds + Participation Ratio $\mathfrak{p}$):** Quantized K/V $\mathcal{Q}_3$, 4-bit block box bounds $[x_b^-, x_b^+]$ enabling signed-split interval upper bounds $w^\top x \le [w]_+^\top x_b^+ + [-w]_+^\top x_b^-$, hierarchical routing, and adaptive top-$k$ via effective support size $\mathfrak{p}(\pi) = (\sum \pi_j)^2 / \max(\sum \pi_j^2, 10^{-12})$.
  3. **Band 3 (Robust MAD z-Score, Peak/Tail Ratios & Lag Autocorrelation $\rho_t$):** Non-stationarity / periodicity detector gating coarse vs fine routing.
  4. **Band 4 (Hadamard Preconditioning $T = HDP$ + Low-Rank Residual Bound + Affine Scan + Ridge Residual Update):** Exact orthogonal $H = I_m \otimes H_B$ preconditioning before 3/4-bit quantization, operator-norm residual bound, affine composition $(R_2,z_2)\circ(R_1,z_1)$, and closed-form Ridge residual update $\Delta M_{\mathcal{K}}^\top = (G_X + \lambda I)^{-1} X^\top A$.
  5. **Band 5 (Integer Fixed-Point LSE Bit-Budget Proof):** $2^{408}$-scaled discrete exponential summation proving overflow/gap safety ($R \ge 2 \implies \Delta \ge 19$).
  6. **Band 6 (Certified Quantization + Block-Bounded Attention Ball $\mathcal{Y}$):**
     - Exact per-token score perturbation interval $\delta_t^\pm = \omega_t^* \pm \|q\|\epsilon_t/\sqrt{d}$ yields the tight **Dobrushin $\tanh$ output radius**:
       $$\|y_{\mathcal{A}_i} - c_{\mathcal{A}_i}\| \le \max_{j,k\in\mathcal{A}_i}\|v_j - v_k\|\tanh\!\left(\frac{\max \delta_t^+ - \min \delta_t^-}{4}\right) + \sum_{t\in\mathcal{A}_i}\pi_t\|v_t - \hat{v}_t\|$$
     - Exact per-block score interval $a_b^\pm = (\Pi Q)^\top \mu_b \pm (|\Pi Q|^\top \rho_b + \|(I-\Pi^\top\Pi)Q\| d_b)$ gives exact mass intervals $[L_b, U_b] = [|b|e^{a_b^-}, |b|e^{a_b^+}]$ and value balls $\|x_b - c_b\| \le r_b$, confining the true output $y$ to the weighted-ball set $\mathcal{Y}$.
  7. **Band 7 (Quadratic Relative-Error Certificate):** Uses $10\|y-z\|\le\|y\| \iff \|99y-100z\|\le 10\|z\|$ to certify relative error across all $2^{|\mathcal{J}|}$ mass-interval corners via $\max_{\sigma \in \{\pm 1\}^{1+|\mathcal{J}|}} \sigma^\top D \sigma \le 0$ + negative-cycle cut relaxation.
  8. **Band 8 (Exact Closed-Form Support Function $\sigma_{\mathcal{Y}}(p)$):** Solves $\max_{y\in\mathcal{Y}} p^\top y$ in exact $O(|\mathcal{J}|\log|\mathcal{J}|)$ closed form via sorted prefix ratios $b_J(p) = p^\top c_J + r_J \|p\|$ with $m_{(j)}^{(k)} = U_{(j)}$ on top $k$ and $L_{(j)}$ on the rest.
  9. **Band 9 (Multi-Head Composition + Certified Exact Greedy Argmax + Adaptive Block Refinement):** Sums per-head support functions $\sigma_{\mathcal{O}}(p) = p^\top b + \sum_h \sigma_{\mathcal{Y}_h}(W_h^\top p)$; certifies **bit-exact greedy token $k$** whenever $\max_{j \ne k}(\sigma_{\mathcal{O}}(w_j - w_k) + \beta_j - \beta_k) < 0$; otherwise pops the highest-uncertainty block $b^*$ into $\mathcal{A}_i^{(r)}$ and refines until certified!
- **Top 3 Ideas to Mine for Spinor-V8 (`BC5_SNORM` TMU + Step 4 Route 2):**
  1. **Certified Post-Decode BC5 Block Intervals (Band 6):** Pair each cold block with certified post-decode `min/max` box bounds (or exact decoded norm `B_b` + `tanh(Δ/4)` radius) and monotonic decay $G_j$ to give a **mathematically sound** early-exit / block-skip certificate (resolving Astra's `1.1719` counterexample completely) with automatic dense fallback.
  2. **Closed-Form $\sigma_{\mathcal{Y}}(p)$ & Exact Byte-Argmax Certification (Bands 8–9):** Because our vocabulary is only **$V = 256$ pure bytes**, checking $\max_{j\ne k}(\sigma_{\mathcal{O}}(w_j - w_k) + \beta_j - \beta_k) < 0$ is tiny and cheap — directly certifying greedy byte equivalence to dense attention!
  3. **Low-Freq Subspace Projection $\Pi = P_{\mathcal{M}}$ + Participation-Ratio Top-$k$ (Bands 1–2):** Only summarize `loc_omega` channels with $\omega_d (B-1) < \pi/2$ in cold-block routing, bounding high-freq channels via residual norm $d_b$, and size active budget dynamically via $\mathfrak{p}(\pi)$.
- **Status:** MINED & VERIFIED (Step 4 Route 2 implemented in `verify_tmu_bc4_exhaustive.c`, `v8_cert_tmu.cu`, `bench_certified_tmu_gpu.c`: exhaustive `524,288`-state SM 12.0 `/43` hardware ramp discovery `delta*=4.08e-5`, `0/12,288` real multi-layer head violations, `0.000000` error on Astra adversarial stress + forced fallback, and **`2.05×–2.19×` real `64 KiB` decode speedup (`509.7–576.2 B/s`)** beating both dense BC5 and heuristic `Approx Both`).

---

## AB. 29 Dec Theory Note (`arXiv:2612.39689`): *Gradient Descent is Optimal for Nonconvex Optimization when $d \ge 7$* (Zhou, Liu, Suzuki, 23 Dec 2026)

- **Source:** [arXiv:2612.39689](https://arxiv.org/abs/2612.39689) (`cs.CC` / `cs.DS` / `cs.LG`), Huanjian Zhou, Chengchang Liu, Taiji Suzuki.
- **Core Theorem:** For unconstrained nonconvex functions $f: \mathbb{R}^d \to \mathbb{R}$ with $\beta$-Hölder continuous gradients ($\beta \in (0, 1]$), any randomized first-order algorithm (even with both function values $f(x)$ and gradients $\nabla f(x)$) requires $\Omega(\varepsilon^{-\min\{(d-1)/3,\, 1+1/\beta\}})$ queries to find an $\varepsilon$-stationary point $\|\nabla f(x)\| < \varepsilon$ with probability $\ge 1/2$.
  - At $\beta = 1$ (Lipschitz gradient) and **$d \ge 7$**, the lower bound is $\Omega(\varepsilon^{-2})$, proving **plain gradient descent is minimax optimal** in every dimension $d \ge 7$ (ruling out $O(\varepsilon^{-1})$ on $\mathbb{R}^d$ for $d \ge 7$).
  - Randomized boundary-trapping beats GD only in low dimension $d < 2 + 1/\beta$; GD is optimal for $d \ge \lceil 4 + 3/\beta \rceil$, pinning the critical dimension to $\Theta(1/\beta)$.
- **Implications for Spinor-V8 Research & Rigor:**
  1. **Structure, not black-box optimizer magic:** In $d \gg 7$, no generic first-order optimizer breaks $\Theta(\varepsilon^{-2})$ without exploiting problem structure (e.g., matrix spectral geometry as in Muon, Riemannian $S^{63}$/unitary manifold geometry, or higher-order smoothness).
  2. **Why architectural inductive bias & low-$d$ peeling matter:** Real leaps come from better geometric architecture (survival-threshold bonds, Loxo-Rel/Vernier combs, certified BC5 cold memory) and low-dimensional analytical/spectral decomposition (`d < 7` effective subspaces), not chasing generic unconstrained optimizer claims.
- **Status:** NOTED (theory guardrail logged).



