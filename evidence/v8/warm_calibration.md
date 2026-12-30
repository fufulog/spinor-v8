# Warm-prefill calibration and KV-eviction boundary routing

2026-12-27 UTC. Pre-registered before inspecting any locked `warmtest` losses or generating any `warmfit` trajectories.

## Motivation from `warmval` transfer
Transferring cold-fit gates unchanged onto warm-prefilled `Spinor-V7-4K` (`W=4096`, n=61 monitor files) improved overall loss (`0.66652 -> 0.65041` guarded `over_live`, 55/61 wins), but unguarded `external` only won `35/61` (`28/61` on `0-1k`), losing to `over_live` by `0.0059 BPB`. Cold-fit coefficients were trained when the preceding 4,096-byte block was completely unseen, whereas under warm prefill any match with `distance <= W` remains live inside V7-4K's local sliding attention KV cache and only exits the attention window once `distance > W`.

## Protocol
1. **Disjoint fit split (`warmfit`):** Generate warm-prefill trajectories for the `125` eligible validation files with `id % 3 != 0` (exact same `v7_block` bit-exact binary pinned in `runs/v8/v7/block.sha256`, `512,000` next-byte labels per window `W in {1024, 4096}`). Never use `id % 3 == 0` (`61` monitor files) or any `test` file (`179` regression files) during fitting.
2. **Two convex router arms (exact Newton-Raphson with finite-difference gradient/Hessian verification):**
   - `warm_same`: Identical `vote12` / `JOINT24` feature map and `1e-5` L2 penalty as `working.c`, refitted on `warmfit` to isolate pure cold-to-warm distribution shift.
   - `warm_evict`: Extends the external expert's 12 features with 2 eviction-boundary features for `evicted = (m->distance > W)`: `[evicted, evicted * log1p(m->span)]` (14 features for `external`, 26 for `joint`), explicitly testing whether separating in-KV-window (`distance <= W`) from KV-evicted (`distance > W`) external hits improves calibration across `0-1k`, `1-2k`, and `2-4k`.
3. **Required controls on `warmval` (n=61) and locked `warmtest` (n=179):**
   - Unmodified warm V7-4K baseline (`original`).
   - Unchanged cold-fit transfer (`cold_gates` from `runs/v8/working/gates.{W}.bin`).
   - Wrong-file external memory (`wrong`, `wrong_mix`, `bad_pair`, `bad_over_live`) evaluated with the exact fitted coefficients (zero refitting).
   - Guarded 1:1 sequential Bayes mixture (`over_live`, `bad_over_live`) verifying the mathematical `<= 1.0 bit` per-file regret bound vs `warm_live`.
4. **Reporting:** Whole-file paired bootstrap 95% CIs (10,000 draws, identical seed/resample to `summarize.py`), per-file wins, clean-file sensitivity (`flags_1500_0.csv`), max regret bits, and segment breakdowns (`0-1k`, `1-2k`, `2-4k`, `all`). Evaluate `W=1024` and `W=4096` independently.
