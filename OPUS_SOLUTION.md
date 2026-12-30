# Opus attempt: a small formula inside a deep search (2026-12-21)

**Status: partly reproduced.** Row #9 of the opponent table is matched (50/50). Row #3 is not (42% against the table's 82%).

## The engine
- `othello/src/engine.cpp`: our own alpha-beta search and exact endgame solver. No borrowed engine code. 11.1 KB of code (stripped build).
- Leaf formula: 19 rule-level quantities (own and opposing move counts, frontier, square classes, corner state, parity), each constant varying linearly between 7 points in the game. 133 constants, 532 bytes, plus 3 for the search's error law.
- The constants are **computed, not derived in closed form**: least squares on V(s) = max -V(s.a) with the final disc count as boundary, using only the rules and the engine's own games (`solve_constants.py`, `final_engine.py`).

## Results (fresh openings, colours swapped)
| Match | Score | Games |
|---|---|---|
| 64 MB AlphaZero-General, raw policy, 2M nodes | 100% | 50 |
| 64 MB AlphaZero-General, 50-simulation search, 2M nodes | 100% | 50 |
| Edax 4.7 level 8, 2M nodes | 35.8% ± 5.3 | 200 |
| Edax 4.7 level 8, 10M nodes | 42.0% ± 6.9 | 100 |
| Table's engine against Edax level 8 | 82% | 50 |

Node figures are caps per move. We used more computing time than Edax did. The table does not state the winner's time per move.

## What was learned
- The earlier equation solver (whole-game averaging, 0 constants) scores 0/100 against Edax level 8 at 12,000 games per move and 3.5% at 100,000. The 64 MB network was a weak yardstick: it scores 38% against Edax level 1.
- Exactness check: 3,300 of 3,300 endings equal Edax's solved scores; search equals plain minimax.
- With the first constants, going from depth 13 to 16 did not change the score. Re-solving the same 133 constants raised it (32.5% to 42.0% at 10M nodes, different openings, intervals overlap).
- More kinds of terms help little: 502 terms per phase cut the error only from 4.90 to 4.40 discs.
- 3,224-weight physics core, 800 games: 91.0% raw, 75.7% against 50 simulations; same-size control without the physics 76.6% and 50.9%.

## Not done
The rest of the 64 MB network exam, the holdout half and the universality rerun were stopped as no longer useful. Eight of the ten opponents have not been played.

# The closed form behind the 133 constants (2026-12-21, later)

u = empty squares / 60, v = 1 - u, value for the side to move in discs:

    V = 16 { v [ ln(1+moves) - 5/8 ln(1+opp moves) ]
           + u [ D ln(1+frontier) + D corners - 5/8 D X - 3/8 D C + 1/4 D corner access - 1/32 D discs ] }
      + D anchored

D = mine minus yours. My frontier = empty squares touching your discs. X, C = discs diagonally / directly beside a corner that is still empty.
Corner access = corners that can be taken now. Discs exclude the four centre squares. Anchored = edge discs joined to an owned corner, corner included.
Code: `formula(16, 5/8, 16/60, 10/60, 6/60, 4/60, .5/60, 1)` in `othello/src/one_formula.py`; saved as `runs/engine/formula_clean.npy`.

## Strength against Edax level 8 (fresh openings)
| Constants | 2M nodes, 400 games | 10M nodes, 200 games |
|---|---|---|
| 133 solved constants | 34.8% ± 3.9 | 44.2% ± 5.0 |
| one line, round fractions | 32.4% ± 3.5 (second set: 30.1% ± 3.6) | 40.8% ± 4.6 |
| nine numbers taken from the equation itself | 24.0% ± 3.4 (second set) | not played |

Head to head, 400 games: the line scores 47.5% ± 3.8 against the 133 constants. The first 39.2% result (200 games) did not hold up.

## Where the numbers come from (moves = 1)
| | opp moves | frontier | corner | X | C | access | discs | anchored |
|---|---|---|---|---|---|---|---|---|
| deep-search values | .63 | .53 | 1.05 | .63 | .38 | .30 | .03 | .06 |
| X = sum 1/X' solved on its own paths | .51 | .63 | .39 | .14 | .08 | .10 | .03 | .02 |
| mean-field closed form | .47 | .69 | .12 | .04 | -.11 | .07 | -.02 | .06 |
| used in the line | 5/8 | 1 | 1 | 5/8 | 3/8 | 1/4 | 1/32 | 1/16 |

- Derived: the terms for moves, frontier and plain discs. Replacing those columns by the closed form's own numbers cost nothing measurable (29.5% ± 4.9 against 31.5% ± 5.0). The n/4 scale used there was read off.
- Not derived: the corner fractions. The equation gives the right signs, but 0.2 to 0.4 of the size, and they grow as the paths get stronger (.12, .39, 1.05 for the corner).
- Frontier weight 1 is a simplification: the free fit gives .53. It costs error but no measurable strength.
- A scale common to all terms at one ply cannot change a fixed-depth search, so only the ratios carry meaning.
Logs: `othello/runs/engine/{ablate,corner_laws,one_formula,confirm,corner_origin}.txt`.
