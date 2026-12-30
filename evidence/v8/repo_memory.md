# Cross-file same-repo bounded lexical memory on Spinor-V7-4K

2026-12-27 UTC. Pre-registered before running any sibling-file evaluations on `warmval` or locked `warmtest`.

## Protocol
1. **Unchanged neural trajectories:** Reuse exact cached `warmfit.{W}` (`n=125`), `warmval.{W}` (`n=61`), and locked `warmtest.{W}` (`n=179`) logits for `W in {1024, 4096}`.
2. **Strictly excluded target file & deterministic sibling bank (`SIB64`, `256 KiB`):**
   - Parse `// file:` path metadata from each split's own documents (never touching `train` or the target document `i`).
   - Fill up to `65,536` bytes into `SIB64` with sibling documents in priority order: (a) same parent directory, (b) same 2-level package (`top/sub`), (c) same top-level tree, placing closest siblings most recently so freshest hash chains correspond to nearest project neighbors.
   - **Wrong-repo control (`WRONG_SIB64`, `65,536` bytes):** Fill strictly from documents with a *different* 2-level package and directory within the same split (zero refitting).
3. **Three evaluated configurations (disjoint `warmfit` convex Newton fit, finite-difference grad/Hessian `< 1e-7`, dense 256-way softmax `< 1e-7`, `<= 1.0 bit` Bayes regret bound asserted):**
   - `SIB64_only` (`12 live + 14 sib = 26` params, `256 KiB`): tests pure cross-file project context vs `WRONG_SIB64`.
   - `UNIFIED_256K` (`12 live + 14 unified = 26` params, single `256 KiB` bank): feeds `SIB64` followed by current-file `[-64K, 0)` into one `65,536`-byte ring buffer (same RAM as `FILE_B64`).
   - `DUAL_TRI` (`12 live + 14 file + 14 sib = 40` params, `512 KiB`): separate `FILE_B64` and `SIB64` experts, guarded via sequential 1:1 Bayes mixture against `FILE_B64` (`over_file`), paired with wrong-repo control `DUAL_BAD_SIB` (`over_file` guarded).
4. **Reporting:** Whole-file paired bootstrap 95% CIs (10,000 draws), file wins, clean-file sensitivity (`flags_1500_0.csv`), same-directory (`same_dir`) and same-package (`same_pkg`) subsets alongside full `179`-file locked `test` and `61`-file `val`.
