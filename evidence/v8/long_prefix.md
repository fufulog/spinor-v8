# Bounded long-prefix lexical memory beyond V7-4K warm prefill

2026-12-27 UTC. Pre-registered before running any `>4 KiB` prefix evaluations on `warmval` or locked `warmtest`.

## Hypothesis
Warm-prefilled `Spinor-V7-4K` (`W=4096`) sees the preceding `4,096` bytes (`[-4K, 0)`) in full attention, and our KV-eviction router (`over26`, `16 KiB` index on `[-4K, 0)`) gained `+0.02037 BPB` (`169/179` files) on locked `test` mainly by recovering exact identifiers after they slide past `W=4096`. Eligible Blood files have median `14.2 KiB` (`mean 20.5 KiB`, up to `117 KiB`) of preceding file body before the scored window. Indexing up to `16 KiB` (`64 KiB` struct) or `64 KiB` (`256 KiB` struct) of the same file's preceding body costs microseconds on CPU and zero extra neural prefill.

## Protocol
1. **Unchanged neural trajectories:** Reuse the exact bit-verified `warmfit.{W}` (`n=125`), `warmval.{W}` (`n=61`), and locked `warmtest.{W}` (`n=179`) logits for `W in {1024, 4096}` (`0` new neural forward passes).
2. **Bounded exact-byte lexical banks (`uint16_t` predecessor offsets, cap 64 probes, span 4-48, verified against brute force):**
   - `B4` (`H=4,096`, `1,024` buckets, `16 KiB` RAM): `[-4K, 0)` (exact reproduction of `warm_cal.c`).
   - `B16` (`H=16,384`, `4,096` buckets, `64 KiB` RAM): `[-min(pre, 16K), 0)` of same-file body.
   - `B64` (`H=65,536`, `16,384` buckets, `256 KiB` RAM): `[-min(pre, 64K), 0)` of same-file body.
   - `FAR64` (`H=65,536`, `256 KiB` RAM): strictly earlier body `[-min(pre, 68K), -4K)` — **100% disjoint** from the 4K warm neural prefill block, isolating pure beyond-prefill recall.
3. **Transfer vs refit & controls:**
   - **Zero-retrain transfer:** Apply the frozen `B4`-fitted `warm_gates.{W}.bin` (`joint26` / `over26`) unchanged to `B16`, `B64`, and `FAR64`.
   - **Disjoint refit:** Fit `joint26` (`12 live + 14 external` with `evicted = distance > W`) on `warmfit` (`id % 3 != 0`, `125` files) for each bank (`B16`, `B64`, `FAR64`), checking finite-difference gradient/Hessian `< 1e-7` and dense 256-way softmax equivalence `< 1e-7`.
   - **Mandatory controls:** Unmodified warm baseline, `warm_live`, cyclic wrong-file bank of identical capacity `H` (`wrong`, `bad_pair`, `bad_over` with zero refitting), and guarded sequential 1:1 Bayes mixture (`over_live` certifying `<= 1.0 bit` per-file regret vs `warm_live`).
4. **Separate timing:** Measure uncontended P-core construction (`compile`) and query cost for `B4`, `B16`, and `B64` on locked `test`.
5. **Reporting:** Whole-file paired bootstrap 95% CIs (10,000 draws), file wins, clean-file sensitivity, max regret bits, and `0-1k`/`1-2k`/`2-4k`/`all` breakdowns on both `warmval` (61) and locked `warmtest` (179). Also report the subset of files with `pre > 4,096` (`>=8K` / `>=16K`) alongside the full `179`-file locked panel.
