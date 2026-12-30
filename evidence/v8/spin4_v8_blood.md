# Spin(4) Bi-Quaternion Non-Abelian Rotor Heads in Spinor-V8 on Real Blood Code

2026-12-27 UTC. Pre-registered after `s4z2_audit` proved `V8_Ortho (beta1)` collapses on non-Abelian `S_4 x Z_2` (`1.8-2.0%`) while `Spin(4) = S^3 x S^3` bi-quaternion rotors hit `100.00%` at `L=6..256` on both seeds.

## Protocol
1. **Exact Matched Data & Baseline:** Reuse the exact `runs/v8/data/train.bin` (`16,000` interior Blood spans, `2,048,000` next-byte targets), `val.bin` (`1,078` windows), and locked `test.bin` (`1,025` windows across `264` files) with identical span order, batch size (`16`), schedule (`1,000` steps, `lr=0.003`), and seeds (`42, 137`) as `v8/fit.c`. Compare directly against the completed `r8bus_{42,137}_0_0` baseline (`2.23573` test BPB).
2. **Three Matched-State (`32`-float recurrent state) Rotor Arms Attached to `r8bus` (zero-init readout -> `0.000e+00` step-0 shock, `19/19` causal prefix tests, finite-difference gradcheck `< 1e-2`):**
   - `r8bus_ab_u1` (Abelian control): `H=16` complex $U(1)$ rotor channels with per-token spherical reset (`32`-float state, `256 x 32` linear readout).
   - `r8bus_spin4_pure`: `H=8` strictly unitary `Spin(4) = S^3 x S^3` bi-quaternion rotor heads (`s_t = q_L(x_t) * s_{t-1} * conj(q_R(x_t))`, exact `||s_t|| = 1`, `32`-float state, `256 x 32` linear readout).
   - `r8bus_spin4_kr` (Krohn-Rhodes resettable `Spin(4)`): `H=8` `Spin(4)` heads with per-token reset gate `r_t = sigmoid(rho(x_t))` and anchor spinor `u(x_t) in S^3` (`s_t = normalize((1 - r_t) * q_L s_{t-1} conj(q_R) + r_t u)`, exact `||s_t|| = 1`, `32`-float state, `256 x 32` linear readout).
3. **Evaluation:** Score per-window NLL on `val` (`1,078` windows) and locked `test` (`1,025` windows, `264` files), plus paired whole-file bootstrap 95% CIs (`10,000` draws) comparing each arm vs `r8bus`, `spin4_pure` vs `ab_u1`, and `spin4_kr` vs `ab_u1` / `spin4_pure`. Also report wall-clock speed delta vs `r8bus`.
