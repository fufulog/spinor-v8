# Third reconstruction | What can the missing information still satisfy?

**The best lead is a normalized count of ways to complete the objective, conditioned on a conserved quantity.** For placement games the conserved quantity is the number of turns available to each player. The count collapses to a short product. Every factor lies in [0,1]. There is no rollout, learned price, temperature or propagation depth in that answer.

I have **not** recovered a chess equation that gives the reported strength. I tested a compact global phase equation for chess and reject its input representation. It lost all 20 games against Stockfish at depth three and all 20 with a full search at equal time. There is also an exact reason to reject that representation independent of the matches. Two positions with the same input have opposite forced results.

I treated the direct instruction excluding diffusion as binding. The current [clue notes](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/CLUES.md) also record a correction about distillation. The construction below uses neither. The earlier transport experiment is kept as a control.

## 1. A bounded analytical candidate

Let the rules supply a family of objective patterns \(\mathcal C\). A pattern is a set of conditions sufficient to complete one objective, such as the cells in one winning line. For each pattern evaluate both players. The score is the mean signed **number of satisfied patterns** under the unresolved assignments. Overlaps count separately. It estimates opportunities, so its value need not equal the probability of winning.

For a game where each turn claims one vacant site permanently, let \(n\) be the number of vacant sites and \(a=\lceil n/2\rceil\) the number the mover would claim if play continued until full. Give every subset of size \(a\) equal weight. This is an explicit symmetry assumption. It ignores early stopping and, in Connect Four, restrictions on the order in which cells can be filled. Exact terminal outcomes take precedence whenever the actual position is terminal.

For side \(c\), set \(a_+=a,\ a_-=n-a\). A pattern already containing an opponent mark contributes zero. Otherwise let \(k\) be its number of unresolved sites. With \(r=1\) for forming the line to win and \(r=-1\) for forming it to lose, the single equation is

\[
\boxed{\quad V(s)=\frac{r}{|\mathcal C|}\sum_{C\in\mathcal C}
      \big[p_+(C)-p_-(C)\big],\qquad
p_c(C)=\mathbf 1_{\text{compatible}}\,
\frac{\binom{n-k}{a_c-k}}{\binom n{a_c}}
=\mathbf 1_{\text{compatible}}\prod_{j=0}^{k-1}\frac{a_c-j}{n-j}.\quad}
\]

Use zero if \(a_c<k\), and one for the empty product. The numerator chooses the remaining sites after reserving the required blanks. The same reasoning gives \(\binom{n-u-v}{a-u}/\binom n a\) for a pattern requiring \(u\) vacant sites for the mover and \(v\) for the other player.

**Why it stays small.** The implementation can multiply at most \(k\) numbers between zero and one, and subtract two such terms before averaging. Thus \(|V|\le1\). Work is linear in the supplied pattern incidences, with constant extra storage per pattern. No factorials, large exponentials or simultaneous assignments are needed. On 7×6 Connect Four this is 69 patterns of length four. This guarantee requires a compact description of the objectives. Calling an exponential list of winning strategies a set of patterns would evade the cost bound.

**Negative space as deletion.** Put \(D_E(z)=\det(I_E+zI_E)=(1+z)^n\) on the set \(E\) of vacant sites. For the required subset \(L=C\cap E\), the ratio above is

\[
p_c(C)=\mathbf 1_{\text{compatible}}
\frac{[z^{a_c-|L|}]D_{E\setminus L}(z)}{[z^{a_c}]D_E(z)}.
\]

Here the coefficient selects the conserved number of assignments. A plain determinant ratio evaluated at \(z=1\) gives the independent fair-coin answer \(2^{-k}\). The two are distinguishable even when no move finishes the game. This is a ratio of **coefficients** of deleted-site determinants. It is related to, but distinct from, the Schur pivot in the chess experiment.

### A trained precursor and a finite loop that admits exact elimination

One implementable hypothesis uses a dense table over ordered pairs \(i,j\). At a free site \(j\), take the mean of \(|q_{ij}|^2\) over the currently present input indices \(i\), with unit weight if there are none. Call this nonnegative number \(w_j\). Use positive weights by excluding zero quaternions. Weight a subset \(S\) by \(\prod_{j\in S}w_j\). The generating function becomes \(\prod_{j\in E}(1+zw_j)\). Forcing \(L\) into \(S\) deletes its factors and multiplies the numerator by \(\prod_{j\in L}w_j\). Forcing sites out just deletes their factors. Equal weights cancel at fixed cardinality. The analytical limit assumes exchangeability, which would have to be discovered in the trained weights.

With \(Q(q)=\left(\begin{smallmatrix}a+ib&c+id\\-c+id&a-ib\end{smallmatrix}\right)\), \(QQ^\dagger=|q|^2I_2\). A general complex 2×2 block costs eight reals. The quaternion form costs four. In this construction each block enters through its local norm before summation, so only one scalar survives. At \(64^2\) pairs that gives 32,768 → 16,384 → 4,096. A local change of basis can absorb each unit quaternion. This argument would fail for independent phases interfering around a cycle. It does not make unequal magnitudes equal or prove that the smaller model trains better.

There is a non-diffusive loop with a precise endpoint. Let \(N\) count assigned sites. Its sectors are just \(j=0,\ldots,n\). The conservative equation \(i\partial_t\psi=(a-N)\psi\) gives a unitary phase per sector. Let \(M\) be the smallest power of two strictly greater than \(\max(a,n-a)\). Start at \(U=\exp(2\pi i(N-a)/M)\) and \(P=I\). Repeat the same simultaneous update

\[
(P,U)\longmapsto\big(P(I+U)/2,\ U^2\big).
\]

After \(\ell\) loops, \(P_\ell=2^{-\ell}\sum_{j=0}^{2^\ell-1}U_0^j\). The sum is a proof, never a list to construct. Each update doubles the phase angle and the number of terms represented. \(\|U\|=1,\ \|P\|\le1\). At \(\log_2 M\) loops, the finite geometric sum is exactly the projector onto \(N=a\). All other sectors cancel by destructive interference. No spatial averaging is involved.

In the unweighted case the intermediate sector masses are \(\binom nj2^{-n}|P_\ell(j)|^2\), divided by their sum. The denominator is at least the central binomial mass, hence at least \(1/(n+1)\). There are \(n+1\) scalars, no \(2^n\)-component vector. At the endpoint one can skip the loop entirely and use the product above. The trained variant could fit self-play choices at loop three and test the same weights at loop four. I tested the untrained projection only.

### Tests that separate the ideas

On a 3×3 board with X to move, compare these two ordinary games.

| Forced win for X | Forced loss for X |
|---|---|
| `... / OOX / X..` | `... / XOX / O..` |
| \(V=+0.0625\) | \(V=-0.0375\) |

The vacancies, available actions and player to move coincide. Neither has an immediate win. Only the lower-right move wins on the left. All five moves lose on the right. An exhaustive solver found 68 vacancy masks with both outcomes even after restricting to equal counts and no immediate terminal move. Reversing the line objective flips the exact nonzero result on 2,060 of 4,520 nonterminal boards. [Witnesses and oracle](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_evidence/boundary.json)

I tested all reachable nonterminal 3×3 positions and the 1,200 existing [Connect Four positions](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/c4/labels.txt). Only cases where legal moves have different exact win/draw/loss values count. The strategy core considers one ply and checks immediate terminals before applying the analytical score. Each tied best move gets equal probability. The reference solver is outside the evaluator.

| Objective | Positions | Terminal checks only | Independent blanks | Fixed count | Fixed count without immediate terminal moves |
|---|---:|---:|---:|---:|---:|
| Three in a row wins | 3,191 | 73.39% | 93.76% | **94.06%** | 85.26% of 1,287 |
| Three in a row loses | 2,669 | 54.52% | 89.49% | **94.17%** | 91.67% of 1,549 |
| Four in a row wins, gravity | 692 | 60.94% | 80.18% | **80.35%** | 67.31% of 416 |

The clearest gain over independent blanks is on the reversed objective. The Connect Four difference is small. As a further control I put the same signed weights on normalized line projectors and read their phase as in §2. That scored 93.57%, 95.54% and 79.77%. The scalar count is simpler and transfers about as well. [Cross-game test](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_transfer.py) · [Results](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_evidence/transfer.json)

**The fourth loop.** Across the 692 Connect Four positions, averaging absolute errors for both players and \(k=1,\ldots,4\) against the exact coefficients, loop three gave 0.002029 and loop four 0.000291. Loop five was exact to floating-point precision. Yet the fraction of optimal choices at each position was unchanged from three to four in **every** game tested. The loop explains better numerical approximation. It has yet to explain better play. [Projection experiment](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_project.py) · [Loop results](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_evidence/projection.json)

### What is missing for chess

The fixed-count derivation requires permanent assignments. Chess can reopen a square repeatedly, erase a token, change its type or alter a right without changing the current occupancy. There is no rule equating the vacant squares with remaining turns. I would reject a purported chess solution that quietly made that substitution.

A general limit is easy to see. Consider a deterministic binary decision tree with a forced opponent pass between choices. If an evaluator leaves one terminal uninspected, changing just that leaf from a loss to the sole win changes the root outcome. No calculation on branching structure alone can distinguish the two instances. A compact formula needs access to **structure in the rules and the objective**. This argument concerns an arbitrary black-box game, and says nothing against a compact solution for a particular structured game.

## 2. Chess v3 tested and rejected

To test whether the relations alone supply that structure, I used every geometric attack from either side to a nonfriendly target, including empty pawn diagonals. Rays stop at the first blocker. Each action \(e\) has a support containing its origin, the intervening vacancies required by a slider and the target. A jump has just two endpoints. Let \(\phi_e\) be its indicator divided by the square root of the support size. Let \(s_e=+1\) for the mover and \(-1\) for the opponent.

\[
H=\sum_e s_e\phi_e\phi_e^T,\qquad
F=\frac{2}{\pi n}\operatorname{Tr}\arctan H
 =\frac{2}{\pi n}\operatorname{Im}\operatorname{Tr}\log(I+iH),\qquad n=64.
\]

Each of the 64 sites is a coordinate. A path can meet many others at vacant sites. An isolated site contributes zero. There are no fitted coefficients, piece prices, exchange recursion, time steps or positional bonuses in this score. The unit dyad per action is a modeling choice. Chess legality, draws and mates enter through the external strategy core. This particular leaf omits pawn pushes, castling rights, en passant rights, pins and history.

**Analytical and bounded are separate requirements.** Here both can be checked. Writing \(K=I+iH\), the singular values are \(\sqrt{1+\lambda_j^2}\ge1\), and \(|F|<1\). The Cayley transform \((I-iH)K^{-1}\) is unitary, the implicit midpoint step of \(i\dot\psi=H\psi\) at step size two. No iteration is used to get \(F\). Forming the matrix costs \(O(\sum_e|\operatorname{supp}\phi_e|^2)\). Elimination costs \(O(n^3)\) time and \(O(n^2)\) storage. No reply tree is hidden in that cost.

Deleting site \(x\) gives the Schur pivot \(\det K/\det K_{-x}=1/(K^{-1})_{xx}\). Eliminate sequentially and add pivot angles. Their real parts are at least one, since for a Schur complement \(S\), eliminating the second component gives \(\operatorname{Re}v^*Sv=\|v\|^2+\|y\|^2\) for the eliminated vector \(y\). The angle sum is continuous from \(H=0\). Taking the principal argument of the final determinant would wrap the result. A common quaternion factor on the column \(\phi_e q_e\) again reduces to \(|q_e|^2\phi_e\phi_e^T\). [C++ equation](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_phase.h) · [Independent eigenvalue calculation](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_phase_check.py)

On the 2,000 positions the maximum absolute discrepancy in \(64F\) was \(5.51\times10^{-14}\). On 100 sampled matrices the largest spectral norm error in unitarity after 64 powers was \(1.03\times10^{-13}\). Numerical instability does not explain the losses. On **1,878 of 1,945** positions with unequal path counts the sign matched the raw count difference, precisely \(\operatorname{Tr}H\). That exposes how little additional information this phase supplied. [Checks](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_evidence/phase_check.json)

### A decisive input collision

Both positions are White to play. The only differing FEN field is the en passant target.

```text
8/4N3/7p/R4Ppk/6pp/6r1/7q/4K3 w - g6 0 60
8/4N3/7p/R4Ppk/6pp/6r1/7q/4K3 w - - 0 60
```

After ...g7–g5, **fxg6 e.p. is checkmate**. It opens the fifth rank. After ...g6–g5, all 19 legal White moves allow **...Rg1#**. I verified both predecessor moves and every response. The matrices agree entry by entry and both give \(F=+0.01590547036\). No readout, temperature, deeper matrix power or change of basis applied solely to this \(H\) can repair that. Even a two-ply legal search distinguishes the positions, so this falsifies the *standalone sufficient representation*, not all uses of a static heuristic. [Exhaustive responses](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_evidence/chess_pair.json) · [Verifier](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_audit.py)

### How v2 lost

I examined [100 archived games](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/games) and used [Stockfish](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/sf/src/stockfish) on all 2,020 turns by the tested engines. I compared the unrestricted depth-12 evaluation and the played move forced at the root from the same player's perspective. The event is the first forced move at or below −150 cp whose next up to two forced evaluations also stay at or below −100 cp. I rechecked that turn and its neighbors at depth 16. This is a reproducible point of sustained disadvantage, not a proof that the position first became lost there. All 100 ended in mate.

In the 20 astra3 games the median flagged ply was 8.5 after the opening. All 20 still had equal conventional material before the flagged move. The median depth-16 loss was 113.5 cp and 19 of the 20 moves scored at most −150 cp. In 10 games astra3 moved its king without castling in the first 20 plies, and it never castled. Across the 60 v2 games 47 still had equal material at the event. Each event received one primary interpretation from the game and principal variation. Motifs overlap.

| Primary issue | astra3 | All v2 | Example from astra3, depth 16, best → played |
|---|---:|---:|---|
| Coordination and development | 7 | 23 | Game 5, 5.Qc2 instead of d4, −31 → −260. The queen becomes a target. |
| King safety | 4 | 8 | Game 18, 14...Kd7 instead of ...Be7, −87 → −331. The knight enters with check. |
| Space or mobility | 4 | 10 | Game 2, 5.c5 allows ...e5, −35 → −199. |
| Pawn structure | 3 | 8 | Game 6, 4...g4 gives up f4, +43 → −186. |
| Horizon tactics | 2 | 11 | Game 9, 7.Qg5 Be7 8.Qg3 Bh4 traps the queen, −114 → −754. |
| Endgame technique | 0 | 0 | Game 20 later loses to a passed pawn. The earlier event is 24.Rc3 Rxc4 25.Rxc4 Bd3+, −124 → −247. |

[Event table with lines](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_evidence/verified/decisions.csv) · [Classifications](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_evidence/motifs.tsv) · [Full evaluations](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_evidence/archive.jsonl) · [Analyzer](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_analyze.py)

**Would the new field prevent them?** I replayed each of those 20 astra3 decisions with the phase leaf at identical depth. Fresh depth-18 forced evaluations improved six, worsened thirteen and tied one. The median change was −8.5 cp. Game 6 changed to ...e5 and improved from −178 to +45. Game 9 changed to Ba6 and worsened from −779 to −928. The global path field still rewards activity that cannot survive the opponent's next constraints. [Counterfactuals](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_evidence/phase_events.jsonl)

### Static and adversarial checks

On [the test positions](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/fens.txt) I used the mover's sign for \(|cp|>50\), one legal ply for best-move agreement, terminal overrides, and seeded random tie breaking. The compiled v2 control gets one more hit than the original Python score of 565. Its terminal handling and tie rounding differ. No significance is attached to that one hit.

| Evaluation | Sign, 1,817 eligible | Move match, 2,000 |
|---|---:|---:|
| Material | 1,655 / 91.08% | 427 / 21.35% |
| v2 | 1,716 / 94.44% | 566 / 28.30% |
| v3 phase | 1,479 / 81.40% | 341 / 17.05% |

I recovered the ten exact opening FENs, played both colors, and checked the fast depth-three implementation against all 849 archived mat3 and astra3 choices, including the seeds for ties. At depth three each root move is searched with alpha-beta and no quiescence. For the equal-time test I linked the installed Stockfish search to the phase leaf, omitting the NNUE evaluation, network loader and weights. Search heuristics remain. I used \(64F\) in pawn units for the adapter, a scale choice that matters to selective search. The opponent was the original binary at full skill, one thread, 64 MiB hash, one second per move, no node or depth cap. The equal-time player had the same settings. Timed results depend on shared CPU load.

| Player | Opponent | W–D–L | Points | Median plies | Max |
|---|---|---:|---:|---:|---:|
| Phase depth 3 | Stockfish | 0–0–20 | 0/20 | 47 | 66 |
| Phase full search | Stockfish | 0–0–20 | 0/20 | 66 | 86 |
| Phase depth 3 | mat3 | 3–4–13 | 5/20 | 82 | 191 |
| Phase depth 3 | astra3 | 1–1–18 | 1.5/20 | 60.5 | 113 |
| v2 full search | Stockfish | 0–0–20 | 0/20 | 79 | 114 |

Plies count from the opening. The cap was absolute game ply 200, then depth-14 adjudication with a 300 cp threshold. One phase game against mat3 reached that cap. Against Stockfish every phase game ended in mate. Median reported depth was 13 for phase full search versus 21 for Stockfish. Median engine times were 1.001 and 1.000 seconds. The lower depth is a real disadvantage at equal time. The equal-depth losses to both baselines independently reject the leaf.

[Paired game logs and PGNs](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_evidence/phase) · [Verified summary](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_evidence/phase_results.json) · [Harness](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_play.py) · [Search adapter](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_bridge.cpp)

### Superseded control

Before the clarification, I tested a [transport model](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_field.h) that kept v2 capture scoring and added hand-specified mobility, safety and pawn terms. It scored 0/20 at depth three against Stockfish (median 53 plies) and 0.5/20 at equal time (median 92.5). At depth three against mat3 and astra3 it scored 18.5/20 and 12/20 (medians 67.5 and 107.5). Its equal-time search beat both depth-three controls 20/20 (medians 37.5 and 49). That mixes different search budgets.

On 50 additional paired openings it scored 55/100 against astra3, **49.5/100 against itself with propagation disabled**, and 89/100 against itself without the capture term. The corresponding medians were 98.5, 100.5 and 74.5 plies. The ablation gives no evidence that transport helped. I exclude it from the candidate. [All controls](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_evidence/verified/results.json) · [Original pairs](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_evidence/paired) · [Fresh pairs](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_evidence/holdout)

## 3. What survives of the clues

The exact series/parallel identity belongs to the optional strategy core. Write \(X=\exp(\beta V)\) from a fixed player's perspective. A soft maximum adds child \(X_i\) and a soft minimum gives \(1/\sum_i X_i^{-1}\). A change of player in mover coordinates reciprocates the value in these coordinates. Chance with expected utility gives \(\prod_i X_i^{p_i}\), generally outside these two compositions. This proves a distinction for that tree identity. It does not prove that a count of compatible patterns requires deterministic rules. None of the new chess matches depended on a fitted soft-search temperature.

| Observation | Fit and limit |
|---|---|
| Chess, impractical enumeration, 50 MB opponent | The local calculation avoids histories. Stockfish NNUE is the tested opponent. The original binary and match conditions remain unknown. |
| 32K, 80s console, 50 minutes, self-play, initial 80–90% losses | The complex table matches the budget. A tiny product is cheap. Hardware, training schedule, time and early results are unverified. |
| Four passes called 128K, trained at three, fourth helps, unique schedule, 40% wins | Weight reuse accounts for four applications. Projection error fell at four. The optimal-move scores did not improve. Neither the original training nor the claimed win rate was reproduced. |
| Discretized physical equation, new algebra, stability and 70% wins | Number-sector phase rotation and quaternion norms give a stable example. The repeated update doubles the represented interval, so it is a specific integrator hypothesis. The strength gain is unexplained. |
| 16K faster saturation, rotation to 4K, 90% wins | The norm reduction is exact under the stated local factorization. Compression by itself preserves predictions. The claimed gains, PCA procedure and saturation rate remain unexplained. |
| Neon identified a common pattern, zero weights, no distillation | Equal weights at fixed cardinality cancel. Coefficient extraction eliminates the loop. No solver labels are used in the formula. No evidence identifies the author's learned invariant uniquely. |
| 60–75% analytical wins | **Failed** for both tested chess search budgets. The completion formula has no valid chess realization yet. |
| Strategy core as boundary condition | Either bounded scalar can be placed at a search frontier. True terminals supply the exact outcomes. The strategy core can be more expensive than its leaf. |
| All board games, deterministic games only | The placement rule transferred to two games and a reversed objective. Irreversible placement is a real limitation. Only the external series/parallel rule gives a clean distinction at chance nodes. |
| Negative space, glia and panpsychism | Every unresolved site contributes even if it lies outside the chosen line, through \(n\) and the turn budget. Opposing objectives share those degrees of freedom. The biological and philosophical claims are analogies. |
| Reject causality, Penrose, physical intelligence, common spark, consciousness | A global final constraint conditions present possibilities without a forward simulation. This is a mathematical reading of the future boundary. It provides no evidence about neural mechanisms or consciousness. |
| Higher-order code offered, analytical version withheld, SIMD, GPU overhead, 100-game proposal | The weighted table and the collapsed product are separate implementations. Both permit small CPU kernels. The offer, hidden line of code and original benchmark cannot be reconstructed from that distinction. |
| Deleted screenshot, “obvious”, disclosure title | A short recognizable equation is consistent with these remarks. No equation can be read from the surviving exchange. |
| No diffusion, no runaway propagation | The product has no propagation. Phase evolution is norm preserving, and the projector norm never exceeds one. Both computational cost and amplitude have explicit bounds given compact inputs. |

## 4. Next discriminating experiment

**Find the conserved quantity first.** In a reversible game, enumerate only a small solved test domain and look for two states with identical proposed sufficient statistics and opposite exact values. One collision eliminates every scalar function of those statistics as an exact solver. Start with a reversible capture game, complete rights and turn data, then test a compressed representation of the terminal predicate. Require a derivation of its size before another match. A compact factorization of that predicate is the missing mathematical step. Appending mobility or safety terms does not supply it.

The clean diagnostic for the proposed loop is a board-size dependence. The exact projector saturates after \(\lceil\log_2(1+\max(a,n-a))\rceil\) passes. It must stop changing at that point. A model whose outputs continue oscillating or improving past that count rules out this particular closure.

## Reproduction and cost

From [the chess directory](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess), the fast check reuses the logs. It verifies the exact mate pair, the loop endpoint for zero through 64 blanks, the one-ply results and all 540 new games against their PGNs, including legal moves and recorded adjudications. This avoids rerunning one-second moves for an audit. Only the slower commands rebuild and play. The build uses the local Stockfish sources and caches their object files in a new temporary directory.

```bash
.venv/bin/python -B v3_audit.py --games

work=$(mktemp -d)
.venv/bin/python -B v3_phase.py build "$work"
.venv/bin/python -B v3_phase_check.py "$work/phase" "$work/phase_check.json"
.venv/bin/python -B v3_phase.py "$work/phase" "$work/matches" \
  phase-search:Stockfish phase3:Stockfish phase3:mat3 phase3:astra3 --workers 10
.venv/bin/python -B v3_phase_events.py "$work/phase" "$work/decisions.jsonl"
.venv/bin/python -B v3_boundary.py "$work/boundary.json"
.venv/bin/python -B v3_transfer.py "$work/transfer.json"
.venv/bin/python -B v3_project.py "$work/transfer.json" "$work/projection.json"
```

[Offline audit](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_audit.py) · [Build and match driver](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_phase.py) · [Original control results](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_evidence/verified/results.json) · [New results](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/chess/v3_evidence/phase_results.json)
