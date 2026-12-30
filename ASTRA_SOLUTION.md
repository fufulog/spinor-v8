# Best reconstruction — volume of independent options

My pick is a **quaternion field on piece–destination incidences**, reduced to the **log determinant of the space of available attacks**. The strongest clue is the conjunction of negative space and principal axes. Two pieces can each reach ten squares yet offer almost the same options. Rotating to principal axes isolates the redundant direction. Counting the independent directions gives a scalar even when the learned coordinate system changes. This is a hypothesis about the withheld equation. The test below favors it over a local electrical field but leaves a substantial strength gap.

## Exact chess leaf

For each color c separately, make one row per piece including its king and one column per square. Set A[p,x]=1 if p attacks x under the current occupancy and x has no friendly piece, else zero. Sliders stop at the first blocker. Empty squares are open channels, enemies are absorbing capture endpoints, friendly squares closed. Use pawn diagonals, even when empty. Ignore pins, castling, pawn pushes and en passant in this static map. The outer move generator enforces all rules.

    F(c) = log det(I + A Aᵀ) = Σ_j log(1 + σ_j²)
    E(s) = F(side to move) − F(other side)

Use natural logs, unit source variance, unit independent background variance on each square, no fitted temperature or piece prices. Equivalently, inject independent unit Gaussian amplitudes z at pieces and observe Aᵀz plus independent unit noise in the surrounding space. F is twice the mutual information. The identity term keeps unreachable directions finite. This choice of units is an assumption. By Cauchy–Binet the determinant sums squared minors, including the empty minor. Identical rows add power but no new axis. For a lone piece with d targets the score is log(1+d).

For play, impose checkmate = −∞, automatic draw = 0, optional draw claim = a zero-valued action. Use E at the horizon and max of negated child scores inside, i.e. zero search temperature. The benchmark follows the existing material protocol with only a mate override. A game-independent interface uses rows for controllable units or action families and columns for elementary opportunities, with deterministic effects defining incidence. Choosing that factorization is real game knowledge. It is not uniquely determined by the rules.

## Concrete higher-order precursor

Keep the same incidence mask. For each active edge form a real 128-vector f by concatenating one-hot source and destination squares, orienting Black by rank reflection. Pack consecutive groups of four as 32 quaternions. For each of four families (pawn, knight, slider, king) learn a 32×32 quaternion matrix W. Put q[p,x]=sum of the 32 components of Wf divided by √32 on active edges and zero elsewhere. This simple pooling makes some weights redundant. A more expressive implementation uses the output component indexed by x modulo 32 instead of the sum, and I would use that version for training. Four dense matrices use 16,384 reals. Factor each as 32×4 times 4×32 by quaternion SVD and fine-tune both factors for 4,096 reals. For a 32K real precursor use four 64×128 real maps, selecting output x. These dimensions illustrate one possible budget.

    H = I + QQ*                       (* is conjugate transpose)
    a = 1 + ||Q||²_F
    B = I − H/a
    U₀ = I,  U_{k+1} = B U_k
    F_K = m log a − Σ_{k=1..K} Re tr(U_k)/k      (m pieces)

This is Euler integration of dU/dt=−HU with step 1/a, a damped linear field. Eigenvalues of B lie in [0,1), so the trace series converges to the sum of logs of the positive quaternion Hermitian eigenvalues. Train with mean binary cross-entropy over K=1,2,3 using sigmoid of the score difference and self-play outcomes 1,½,0. Test K=4. Each individual truncation error decreases, but accuracy of a difference need not improve. Large a can make four steps quite inaccurate. Quaternion tying gives structured transformations. Positivity and step normalization supply stability even over the reals.

The specific discovery to look for is q[p,x] ≈ u[p] conjugate(v[x]) for unit quaternions on active edges. Row and column frame rotations then remove all learned phases exactly, leaving A. Test by checking unit magnitudes and ordered alternating products q[p,x] conjugate(q[r,x]) q[r,y] conjugate(q[p,y]) around rectangles for identity, extending to a cycle basis for longer loops. This is a falsifiable route to zero weights. Taking infinitely many relaxation steps alone cannot remove learned weights. No such factorization has yet been observed.

## Runner-up — screened electrical coverage

Use the same A. Clamp pieces to +1 and connect each accessible square to ground through one unit conductance. Each incidence is another unit conductance. For d=Aᵀ1 solve du/dt=d−(1+d)u from zero, componentwise. The equilibrium is u=d/(1+d). Sum the ground currents Σu per color and subtract as above with the same terminal and search rules. A trained variant replaces each wire conductance by |q|². This field cares only about column counts. It discards which pieces share targets.

## Evidence by clue

| Signal | Interpretation and remaining gap |
|---|---|
| Earlier hard game, simpler chess, enormous tree | Static board compression avoids enumeration. Earlier game unidentified. |
| Hobby, impatience, console, 32K | Small shared edge maps fit the budget. Console speed untested. |
| 50 minutes, slow steady self-play, 80–90% losses to 50 MB | Outcome training is compatible. Timing, opponent identity and rates unexplained. |
| 4×32K effective, train three, fourth better | Tied multiplication adds a trace term, no new weights. Improvement conditional. |
| Unusual schedule, 40% wins | Per-depth supervision is a guess. Rate unexplained. |
| Physical DE, wrong algebra, simpler and more stable, 70% | Damped field with quaternion adjoint and positive spectrum. Algebra alone does not guarantee the gain. |
| 16K faster saturation and stronger | Structural weight sharing may reduce sample needs. Unverified. |
| Neon rotates principal axes, 4K, 90% | Rank-four factorization has exactly this budget. Rank and win rate unverified. |
| Interpretable weights, common pattern, one analytical equation, 60–75% | Removable local frames leave a unit incidence operator. Removing residual geometry could cost strength. No rate reproduced. |
| Strategy core as boundary, analytical or learned | Leaf supplies horizon data to any search. |
| Every board game, deterministic only | Deterministic effects give a single incidence map. **Weakest fit** since stochastic extensions exist and hidden information needs extra handling. |
| ML accidentally learns physics, divine spark, physical general intelligence, actual intelligence | A shared field law underlying learned representations is compatible. These statements select no unique operator. |
| Penrose close inside neurons, glia, negative space explicitly guessable, panpsychism | State is distributed across interstitial opportunities. Pieces inject signals. No specific neuroscience follows. |
| Reject causality, correct physics needed for consciousness | Simultaneous covariance constraints require no ordering of moves. Weak fit for literal time symmetry. |
| Trusted friend, 100 blind games, AVX2/512, GPU slower | Small batch and structured arithmetic fit CPU use. No timing or match evidence. |
| Offer stronger higher-order code, withhold analytical equation, confidence in proof | Two separate artifacts. The compressed model can run without exposing the frame-removal conjecture. |
| Deleted screenshot, obvious, another reader decoded it | A Gram matrix or singular-value plot could be recognizable. The exchange does not reveal the deleted content. |

## Discrimination and measurements

A controlled test uses four rows 1100,1100,0011,0011 versus 1100,0110,0011,1001. Both electrical scores are 8/3. Determinants are 25 versus 45. Probe a trained model on the latter pair if it accepts synthetic incidence input. For chess-only input compare sibling moves with equal sorted target counts for both sides but different log determinants.

Measured on all 2,000 local FENs, 1,817 with |cp|>50. Positive versus nonpositive follows train.py. Strict sign treats ties as misses. One-ply uses the same seeded random tie ordering as baseline.py.

| Score | Positive classification | Strict sign | Stockfish move match |
|---|---:|---:|---:|
| Material | 1655/1817 = .9108 | .8784 | 427/2000 = .2135 |
| Log determinant | 1513/1817 = .8327 | .8327 | 420/2000 = .2100 |
| Ground current | 1433/1817 = .7887 | .7865 | 315/2000 = .1575 |

The first 1,000 move matches are .214, .208 and .149 respectively. The seven-move overall gap to material is small. Neither equation establishes the reported strength. The local script astra_field.py measures strict sign and move match. For positive classification replace the strict product test with (scores(b)>0)==(int(cp)>0).

One correction to the prior model matters here. A harmonic average on game states is a different operator from effective resistance on the recursively assembled circuit. Two equal zero leaves at a max node yield harmonic value zero but soft value log(2)/β. The circuit identity survives unfolding transpositions. It gives no direct derivation of a board Laplacian. Chance breaks the simple series/parallel rule, which is stronger evidence for that search rule than for either static leaf.
