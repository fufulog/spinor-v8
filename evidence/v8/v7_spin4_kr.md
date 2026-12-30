# Zero-Shock Hot-Plug of Krohn-Rhodes Spin(4) Rotors onto Frozen 41.2M Spinor-V7-4K

2026-12-28 UTC. Pre-registered before fitting or evaluating any rotor module on `warmfit`, `warmval`, or locked `warmtest`.

## Protocol
1. **Strict Split Hygiene:** Use ONLY the `125` `warmfit.4096` files (`val id % 3 != 0`) for training (`100` files train, `25` files internal early-stop checkpointing). `warmval.4096` (`61` files) and locked `warmtest.4096` (`179` files, `733,184` targets) are strictly held out.
2. **Exact Warm Synchronization & Zero-Shock Init:** Before scoring each 4,096-byte span `x[0..4095]`, warm-synchronize the rotor state over the exact preceding 4,096 bytes `x[-4096..-1]` (same history as warm `V7-4K`). Initialize linear readout `W_ro = 0` (`0.000e+00` step-0 shock). Verify central finite-difference gradcheck `< 1e-3` across all parameter blocks before training.
3. **Three Hot-Plugged Arms (trained with AdamW + L2 decay on frozen `V7-4K` logits):**
   - `ab_u1_12`: Matched-capacity Abelian $U(1)$ + spherical reset control (`H=12`, `24`-float state, `18,456` params).
   - `spin4_kr_h4`: Krohn-Rhodes resettable `Spin(4) = S^3 x S^3` (`H=4`, `16`-float state, `17,424` params — strictly fewer params & state than `ab_u1_12`).
   - `spin4_kr_h8`: Krohn-Rhodes resettable `Spin(4)` (`H=8`, `32`-float state, `34,848` params).
4. **Orthogonality Test with `DUAL_TRI` (`0.58948 BPB`):** Evaluate each hot-plugged rotor both standalone on frozen `V7-4K` (`0.63565`) and stacked onto the exact `DUAL_TRI` (`FILE_B64 + SIB64`) logits via guarded sequential 1:1 Bayes mixture (`<= 1.0 bit` regret asserted).
5. **Mechanistic Readout:** Report learned byte-level reset rates `r(b)` and non-commutativity `||R(a)R(b) - R(b)R(a)||_F` on Blood syntax bytes (`{ } ( ) [ ] ; \n " ' /`).
