# Second reconstruction | What disappears when a square is occupied?

**My best candidate is a quaternion field on trees of possible replies. The version with no learned parameters measures the options that survive an opponent’s response.** At each square, an unopposed attacker contributes one. A defended attacker contributes a fraction determined by who can reply, who can reply to that reply, and so on. An extra loop sees one more participant in that contest. The same rule applies to a tree of actual moves.

Two results made me change my first answer.

* A quaternion on an edge can lose three of its four coordinates **exactly** on a tree. No common global principal axis has to be learned. The remaining scalar is a squared length. This explains a fourfold reduction more directly than the low-rank assumption in the [first reconstruction](ASTRA_SOLUTION.md).
* The static chess implementation matched **565 of 2,000** Stockfish moves, against **427** for material and **420** for my first log-determinant model. The advantage held on another 4,000 positions. The test that mattered was giving each apparent opportunity a possible rebuttal.

This is a reconstruction. The algebraic reduction is exact under stated conditions. The choice of chess boundary is my inference. The examples measure agreement with depth-9 Stockfish labels. They establish neither a match win rate nor the identity of the withheld equation.

## 1. The proposed invariant

Take a rooted tree of alternatives. Let \(d_v\ge 0\) be a local option to stop or a boundary load, and let \(q_{vu}\) be the coupling to a reply. My proposed equation is

\[
\boxed{X_v=d_v+\sum_{u\text{ child of }v}\frac{|q_{vu}|^2}{X_u}.}
\]

The analytical rule sets the learned part of every coupling to one. Alternative branches add. Going over to the other player takes the reciprocal. The score in bits is \(\log_2 X\). In particular, two interchangeable moves double the contribution, while at a pure decision node two interchangeable refutations halve the contribution of the move they refute. The runner-up in §5 discards that multiplicity in exchanges.

### Why the higher-order model reduces to this equation

On each vertex put a quaternion amplitude, or equivalently use two complex components with

\[
Q(a,b,c,d)=\begin{pmatrix}a+ib&c+id\\-c+id&a-ib\end{pmatrix},
\qquad QQ^*=|q|^2I_2.
\]

Build a block matrix \(K\) with \(K_{vv}=d_vI\), \(K_{vu}=Q_{vu}\), \(K_{uv}=-Q_{vu}^*\) on parent–child edges. Consider the driven field \(\dot\psi=-K\psi+f\) at steady state. Without drive, the squared norm changes at rate \(-2\sum_v d_v\|\psi_v\|^2\). With zero internal damping the off-diagonal part describes lossless hopping. At equilibrium both endpoints of an edge enter the same equation.

Eliminate the independent child subtrees. The block seen at the parent is
\[
S_v=d_vI+\sum_u Q_{vu}S_u^{-1}Q_{vu}^*.
\]
Every scalar boundary stays scalar by induction. Writing \(S_u=X_uI\) gives the boxed equation. Equivalently, rotate each child's basis to absorb the unit quaternion on its incoming edge. There is one parent per occurrence, so no conflicting rotation is required. This is a **local** choice of axes. The singular values of each quaternion block are equal, so PCA on one such block alone cannot select a unique axis.

This also gives a literal meaning to **negative space**. For the subsystem rooted at \(v\), let \(K_{-v}\) delete the root block. Then
\[
 X_v=\sqrt{\det K/\det K_{-v}},\qquad (K^{-1})_{vv}=I_2/X_v.
\]
After rotating to real scalar edges the square root can be dropped for one copy. The determinant of that scalar tree is a sum over disjoint edge matchings, weighted by \(|q_e|^2\) on paired sites and \(d_v\) on unpaired sites. Only fixed points and two-cycles survive the determinant expansion on a tree. **The observable is a ratio between the intact network and one with a site missing.** That is the specific connection my first determinant guess missed.

I checked the full complex block matrix, the deleted-site ratio and the scalar recursion on 500 random trees. Maximum relative error was \(1.38\times10^{-14}\). For a four-cycle with unit loads and unit edge lengths, reversing the sign of one edge changed the response from \(5/3\) to \(3\). Unfolding a transposition into histories is safe for the recursion. Identifying those histories as a single physical circuit node can change the answer. A harmonic average on the game graph is a separate operator.

### One concrete trained precursor

Index a table by ordered source and target square, reflecting ranks for Black. The legal geometry masks unused entries.

| Stored form | Reals per pair | Dense size | Implementation |
|---|---:|---:|---|
| General two-component block | 8 | 32,768 | Two real arrays for the real and imaginary parts of a general complex 2×2 block. Apply the block recursion and read \(\sqrt{\det S}\). |
| Quaternion block | 4 | 16,384 | Use the displayed structure. The block condition number is one for each nonzero edge. |
| Scalar invariant | 1 | 4,096 | Store \(\theta_{ix}=\log \lvert q_{ix}\rvert^2\) and use \(w_{ix}=e^{\theta_{ix}}\). |
| Analytical | 0 | 0 | Give all permitted primitive attacks the same weight \(w=1\). Geometry, blockers and passive reply loads remain. |

This is one concrete budget match. The real starting architecture is unknown. In my chess implementation only **1,792** ordered pairs received gradients. The 16K→4K transformation preserves predictions exactly for matched weights. An improvement requires different optimization, retraining or a change in model. **The 4K→0 step is a separate symmetry hypothesis.** No rotation makes arbitrary edge magnitudes equal.

One tied layer computes the next message on every local subtree simultaneously. It is a unit forward Euler step of \(\partial_\tau S_v=-S_v+d_vI+\sum Q_{vu}S_u^{-1}Q_{vu}^*\). This relaxation time differs from the physical time of the driven field. The fixed point is also obtained by exact elimination. I would train from self-play by increasing the unroll from one to three and matching the normalized move frequencies from the strategy core by cross-entropy. My actual test used the available Stockfish move labels as one-hot targets.

## 2. A chess leaf with no fitted parameters

Here is the construction tested in [astra_vacancy.py](chess/astra_vacancy.py). Everything below is computed on the current board. The only legal move expansion for the move benchmark is the outer one ply.

**Rule-derived cost.** Let \(N\) count all pieces, including both kings. Imagine a piece at a uniformly chosen origin, with the other \(N-1\) blockers uniformly scattered over the remaining 63 cells. A slider reaches its target if all \(k\) intermediate squares are empty. The target itself may be occupied, since protected or attacked endpoints both count.
\[
p_k=\binom{64-N}{k}/\binom{63}{k},\quad
c_R=4\sum_{r=1}^7(1-r/8)p_{r-1},\quad
c_B=4\sum_{r=1}^7(1-r/8)^2p_{r-1},\quad c_Q=c_R+c_B.
\]
The average pawn attacks \(c_P=7/4\) squares from playable ranks and the average knight attacks \(c_N=21/4\). Treat each potentially controlled endpoint as a binary channel, hence one bit. This last assumption fixes the scale. There are no fitted prices or fitted temperature. In natural log units the inverse temperature is \(\ln 2\) per unit of capacity. At 16 pieces the pawn-normalized capacities are 1, 3, 3.64, 5.10, 8.74. They change as the board clears. A king has no additive cost and cannot be captured.

Write \(H=\sum_{\rm us}c_p-\sum_{\rm them}c_p\), excluding kings. This is material derived from average open paths. It loses positional information, which the next step restores.

**Actual squares.** For each target \(x\) build the two sets \(A_x,B_x\) of pieces attacking it under the current occupancy, including defenders. Rays stop at the first blocker. Use pawn diagonals, knight jumps and adjacent king squares. A local state records the target, who is to act, and which attackers remain. A selected token disappears from that local list. The frozen attack maps do not reveal new slider rays. For sets \(A,B\) in acting-side order define
\[
 J_x(A,B)=\sum_{i\in A}\frac{w_{ix}}{1+2^{c_i}J_x(B,A\setminus\{i\})},\qquad
 J_x(\varnothing,B)=0.
\]
An undefended king entry contributes \(w_{ix}\). Skip king entry altogether when \(B\ne\varnothing\). Distinct pieces of the same type have distinct terms. Use \(w_{ix}=1\) for every analytical run.

The denominator is the opponent's option to decline plus the opportunity to take the arriving piece. In the boxed equation take the incoming victim's cost \(c\), local load 1 and coupling \(2^{c/2}q_{ix}\). Thus \(X=1+2^cJ\). The gain is large for capturing an expensive piece and small for an attack that loses the attacker immediately.

Start \(J_0=0\) and apply the right-hand side repeatedly. The update reverses order. Even iterates give increasing lower bounds and odd iterates decreasing upper bounds on the exact local current. They coincide after all available tokens are exhausted. Loop four can expose a missing recapture at depth three. No general improvement of move accuracy follows from tighter message bounds.

**Readout.** Put \(J_x^+=J_x(A_x,B_x)\) and \(J_x^-=J_x(B_x,A_x)\), with \(+\) denoting the side to move. Let \(U\) be vacant squares and \(T\) enemy-occupied squares excluding their king. Use
\[
\boxed{E=H+
 \log_2\frac{1+\sum_{x\in U}J_x^+}{1+\sum_{x\in U}J_x^-}
 +\log_2\left(1+\sum_{x\in T}2^{c_{p(x)}}J_x^+\right).}
\]
The first ratio gives both sides equal access to vacant space. Only the player on move gets the immediate capture term. Each 1 is the outside option to do nothing in that local contest. Multiplying those three volumes assumes their independence. It is a mean-field closure. The factors are constructed from rules and design choices, with no data fit.

To choose a move, play each legal move once and maximize \(-E(\text{child})\), overriding mate. The outer generator honors pins, castling, promotion, checks and en passant. The static field ignores pins, forced check evasions, quiet pawn pushes and en passant opportunities. The benchmark uses the local material script's mate-only override. For an actual strategy core, also adjudicate draws, handle optional claims as actions and track repetition history.

## 3. The game-independent version and the temperature clue

At a decision node of a finite alternating game, use unit couplings and \(d=0\). Put a formal load \(t^{r}\) on terminals with side-to-move result \(r\in\{-1,0,1\}\), and load 1 on unresolved leaves, or \(2^E\) for the chess boundary above. No large numerical constant is needed. Keep the leading exponent and coefficient \(X\sim t^V D\) as \(t\to\infty\). Then
\[
 V=\max_a(-V_a),\qquad D=\sum_{a:-V_a=V}1/D_a .
\]
Rank actions lexicographically by \((-V_a,1/D_a)\). A forced win beats an unresolved position, and a forced loss ranks last. Draws and unexpanded leaves both have exponent zero. Within the same exponent, retain the multiplicity of alternatives and the reciprocal multiplicity of replies. This is a zero-temperature limit that retains information usually lost to a bare max. At positive temperature the original soft-negamax resistance recursion is recovered in exponential coordinates.

This rule is self-contained for fully observed deterministic alternating games. A chance node with expected log value requires a geometric mean \(\prod X_i^{p_i}\). Treating the outcomes of a die as selectable replies is wrong. The unmodified rule has a real deterministic restriction, although an extension with another operator is possible. Hidden information, simultaneous actions and multiplayer objectives need additional state or rules. The chess closure itself does not transfer automatically.

**New Connect-4 check.** At depth six with neutral leaves, on the 416 critical positions without an immediate win, the original leftmost tie rule gives hard minimax 50.72% and finite \(\beta=4\) 84.13%. Changing only the tie policy gives the following controls.

| Rule | Optimal on the same 416 |
|---|---:|
| Hard minimax, uniform ties | 61.15% |
| Hard minimax, center-first ties | 74.52% |
| Leading exponent and reciprocal coefficient, uniform residual ties | **82.81%** |
| Finite \(\beta=4\), uniform ties | 84.25% |

The zero-temperature coefficient recovers most of the finite-temperature benefit. The earlier 33-point comparison partly reflected the leftmost tie policy. The chess control is equally important. With a **neutral** leaf and four plies of legal moves the coefficient rule gives only 368.25 expected hits out of 2,000 (18.41%), below one-ply material. The chess boundary carries real information. Search alone does not reproduce the leaf result.

## 4. What actually worked in chess

All 2,000 rows of the FEN test set, with 1,817 sign cases satisfying \(|cp|>50\). As in the training script, classify by positive versus nonpositive. For equal moves use the material benchmark's seeded ordering. Rounding to ten decimals removes numerical differences between algebraically equal scores.

| Static evaluator | Correct signs | One-ply matches |
|---|---:|---:|
| Material 1/3/3/5/9 | 1,655 (91.08%) | 427 (21.35%) |
| First-pass log determinant | 1,513 (83.27%) | 420 (21.00%) |
| Derived capacity alone | 1,653 (90.97%) | 432 (21.60%) |
| Capacity plus vacant squares | 1,687 (92.85%) | 414 (20.70%) |
| Capacity plus occupied contests | 1,701 (93.62%) | 529 (26.45%) |
| **Full reciprocal equation** | **1,716 (94.44%)** | **565 (28.25%)** |
| Best exchange plus vacant squares, §5 | 1,729 (95.16%) | 554 (27.70%) |
| Full reciprocal equation with conventional prices | 1,722 (94.77%) | 565 (28.25%) |

The first 1,000 move matches were 214 material, 270 full and 266 runner-up. Under uniform random tie resolution the full 2,000-row expectations are 423.72, 563.72 and 553.22. Removing forced moves and positions with mate in one leaves 1,967 rows, with 398, 536 and 525 hits. Full beat material on 259 positions where only it matched, versus 121 the other way. **Vacancies alone did not drive the improvement.** Most came from scoring whether a capture survives the response. The usual piece prices worked just as well on move match. That limits what the test says about the origin of piece values.

A repeat on rows 2,001–6,000 of the shuffled data gave 866/4,000 material (21.65%), 1,174/4,000 full (29.35%) and 1,155/4,000 runner-up (28.88%). Signs were 3,269, 3,395 and 3,418 out of 3,628 respectively. These are distinct FENs from the same generator. Positions can share a game, so these samples do not establish independent game-level confidence bounds.

### Did the fourth loop help?

I trained two versions on rows 6,001–22,000, omitting forced moves and mate-in-one positions, leaving 15,599 per pass. The curriculum was one pass each at 1, 2 and 3 local iterations. The move logits were \(-\ln(2)E(\text{child})\). I used Adam at 0.02 with batches of 64 and the same shuffled order. Both models began with unit edge masses. The quaternion fit updated all four components via the chain rule. The scalar fit updated log squared lengths. The table gives expected move hits under uniform ties and mean negative log probability of the reference move on the 1,967 nontrivial decisions. Lower loss is better.

| Form | Hits 3 → 4 | Move loss 3 → 4 | Hits at full local depth |
|---|---:|---:|---:|
| No learned weights | 557.72 → 562.72 | 2.60470 → 2.59745 | 563.72 |
| 16K quaternion | 586.08 → 586.08 | 2.59694 → 2.58843 | 585.08 |
| 4K scalar | 594.08 → 591.08 | 2.57783 → 2.56952 | 591.08 |

Every fourth pass improved move loss. First-choice evidence was mixed. The scalar fit did slightly better than quaternion training under this optimizer. A single initialization and a shared learning rate do not establish a general scaling law. The earlier 16-neighbor residual model's second round also lost its apparent quaternion stability advantage. For instance, at width 16 quaternion sign accuracy fell from 92.85% to 74.96% from loop three to four. This is why I put more weight on the reply operator than on the choice of number system alone.

## 5. Runner-up and a cheap way to separate them

**Runner-up — an adversarial best exchange on each occupied square.** Keep the same board, capacities and quiet-space ratio, but give the tactical contest a zero-temperature Bellman rule. With a cost \(c\) for the piece at risk, let

\[
 L_x(c,A,B)=\max\left(0,\max_{i\in A}\{c+\log_2 w_{ix}-L_x(c_i,B,A\setminus\{i\})\}\right).
\]
A player may decline. The empty maximum means no gain. Keep the same special king convention. Replace the entire final log-sum term of \(E\) by \(\max_{x\in T}L_x(c_{p(x)},A_x,B_x)\), or zero if no contest. Use the same unit weights analytically. For the trained version use log squared quaternion lengths as the edge rewards and backpropagate through maximizing branches. Here initiative depends on the single best tactical line. Mutually exclusive chances have no cumulative tactical value. The runner-up wins on sign accuracy on both sets, the full equation on move prediction. I favor the latter for explaining the physics, compression and multiplicity clues jointly.

**Diagnostic.** Holding quiet space and material fixed, give the player one versus two independent undefended pawn targets. The proposed tactical term grows by \(\log_2[(1+2\cdot2^{7/4})/(1+2^{7/4})]\), about 0.824 bits. The runner-up gives exactly the same one-pawn gain. No retraining is needed. For a test against a chess-only oracle, use positions with different unique maximizing moves and query at fixed one ply. Two actual examples are below.

| Test row and FEN | Reciprocal | Best exchange | Stockfish |
|---|---|---|---|
| 949 · `8/8/2k4p/p3p1p1/P1B4P/2P3P1/1BK5/8 b - - 0 44` | g5g4 | c6c7 | g5g4 |
| 156 · `8/8/8/8/4rk2/P3r3/5R1K/8 b - - 27 73` | f4g5 | e3f3 | e3f3 |

On all 344 first-set disagreements the reference chose the full rule 57 times and the runner-up 46 times, choosing neither on the other 241. On 668 repeat-set disagreements those counts were 105 and 86. This is weak separation. An author's blind choices or a restored screenshot showing tree messages, matrix blocks or a deleted-site ratio would carry more identifying information.

## 6. Clue audit

| Public signal | What it predicts here | Fit |
|---|---|---|
| Earlier apparently intractable game, then simpler but unenumerable chess | Local contests replace full enumeration. The earlier game is unspecified. | Compatible |
| Hobby project, impatience, 32K, 1980s console, real time | 64×64 directed pair table, eight reals per pair. Geometry and repeated type lists can be precomputed. | Budget fits, console timing unknown |
| 50 minutes, slow steady self-play, early 80–90% losses, 50 MB opponent | Train against a policy generated by self-play. The opponent may be NNUE. | Elapsed time, identity and rates unexplained |
| Four tied applications counted as 128K | Four applications of the same relation table extend response depth. | Direct structural fit |
| Trained for three, fourth improves, initially surprising | Odd and even truncations bound local currents. A fourth reply corrects an optimistic third. | Measured on move loss, mixed on top choice |
| Unusual schedule, 40% wins | An increasing-depth curriculum fits. | Schedule guessed, rate untested |
| Physical DE, wrong algebra, lift, simpler and more stable | A damped hopping field has a positive scalar response under the quaternion constraint. | Exact steady-state link, proposed discretization |
| Jump to 70%, then halving to 16K improves strength and saturation time | Isotropic two-component blocks remove ill-conditioned directions. | Plausible mechanism, no timing or win-rate reproduction |
| Neon rotates matrices to principal axes, 4K, 90% wins | Per-edge quaternion rotations leave one scalar. A scalar optimizer slightly improved move loss. | Exact reduction, no evidence for literal PCA or the win rate |
| Interpretable weights, compare models, find a single common pattern | Test whether phases drop out, then replace fitted masses by unit mass. | First step exact on trees, second conjectural |
| Analytical, no parameters, weaker 60–75%, strategy core as boundary | The static equation supplies a positive horizon load. Trained weights improve move prediction modestly. | Qualitative ordering only |
| Every chosen board game, deterministic only | Decision branches sum and reverse by reciprocal. Exogenous chance needs a different operation. | Good for alternating perfect-information games, broader claim unresolved |
| ML accidentally reproduces physics, common divine spark, physical general intelligence | The same response formula appears in physical elimination and choice backup. | Mathematical analogy only |
| Penrose close about neuronal interiors, consider glia, reject causality | Two-component fields occupy relations. Boundary data from later replies jointly fix the root. | Suggestive. The equations do not establish any theory of consciousness or literal retrocausality. |
| Negative space strong enough to guess, neurons too conspicuous, panpsychism | Empty targets carry computed contest values. Deleting a site defines the measured response. All local sites participate. | Strong dual reading, no unique identification |
| Trusted helper, blind 100-game Lichess challenge, offer code for higher-order version, withhold analytical one | The trained table and common unweighted law can be shared separately. | Consistent, no inference about private motives |
| AVX2/512, GPU slower | The 4K float table takes 16 KiB. Batch-one evaluation and repeated small state updates suit a CPU. | No hardware timing comparison |
| Deleted screenshot, obvious to another reader who said they decoded it | The surviving exchange shows the warning and deletion. It contains no legible equation or diagram. | No discriminatory evidence |

## Reproduction

From the chess directory run `.venv/bin/python -B astra_vacancy.py` for the 2,000-position static test. Run `.venv/bin/python -B astra_verify.py --benchmark` for all second-pass checks. The latter uses the adjacent Stockfish sources for position handling, attacks and legal move generation only. It uses the existing labels, runs offline and writes compilation outputs to a fresh temporary directory.

* [Static evaluator and controls](chess/astra_vacancy.py)
* [Differentiated scalar and quaternion fits, loop sweep and neutral chess tree](chess/astra_loops.cpp)
* [Connect-4 comparison](chess/astra_c4.cpp)
* [Matrix identity, cycle counterexample, reflection checks and benchmark runner](chess/astra_verify.py)

The fast check without `--benchmark` verifies the matrix calculation and color symmetry without compiling. The full runner overlaps the independent Python position test with one single-threaded native build and test sequence. It reproduced the serial results in 24.6 seconds on this host, with no persistent build artifacts. The direct scalar calculation also avoids materializing a dense quaternion matrix on every position.
