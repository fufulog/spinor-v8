# Non-Abelian Group Composition Audit (S4 x Z2): V8 DeltaNet-Ortho vs Spin(4) Bi-Quaternion Rotors

2026-12-27 UTC. Pre-registered before running any training sweeps on `S_4 x Z_2`.

## Purpose
Inspired by SpinorFlow `E1.2` (`S_4 x Z_2` non-Abelian group composition, `L_train = 6 -> L = 256`), this diagnostic tests whether our `Spinor-V8` one-sided DeltaNet-Ortho recurrence already solves non-Abelian state tracking or exhibits an Abelian / positive-eigenvalue ceiling, and whether `Spin(4) = S^3 x S^3` bi-quaternion rotor heads (pure spinor algebra, zero `sin/cos`, exact unit norm) cure it — both from scratch and via zero-shock isometric head grafting.

## Protocol
1. **Exact Group `G = S_4 x Z_2` (`|G| = 48`):** Verify closure, associativity across all `48^3 = 110,592` triples, identity, inverses, and non-commutativity at startup.
2. **Task:** Train exclusively on length `L_train = 6` uniform random sequences `(g_0, ..., g_5) -> (p_0, ..., p_5)` where `p_t = g_0 * ... * g_t` (causal next-state prediction). Evaluate zero-shot length extrapolation on `1,024` fixed held-out sequences at `L in {6, 16, 32, 64, 128, 256}` (exact final-position accuracy `acc@L` and tail accuracy `[L/2, L)`).
3. **Matched Arms (all verified by central finite-difference gradcheck `< 1e-4` before training; 2 seeds: 42, 137):**
   - `abelian_u1`: Diagonal $U(1)$ complex phase rotor control (`H=16` complex channels, exact unit circle).
   - `ortho_beta1`: Exact `Spinor-V8` one-sided DeltaNet-Ortho (`H=8` `4x4` matrix heads, $\alpha = \sigma(\cdot) \in (0,1)$, $\beta = \sigma(\cdot) \in (0,1)$, positive eigenvalues only).
   - `ortho_beta2`: Householder-unlocked DeltaNet-Ortho (`H=8` `4x4` matrix heads, $\beta = 2\sigma(\cdot) \in (0,2)$, allowing negative reflection eigenvalues; also test `ortho_beta2_nodamp` with $\alpha = 1$).
   - `spin4_h4` / `spin4_h8`: Exact `Spin(4) = S^3 x S^3` bi-quaternion rotor heads (`s_t = q_L(x_t) * s_{t-1} * conj(q_R(x_t))`, exact `||s_t|| = 1`, `H = 4` and `H = 8` heads, 4-float state per head).
   - `graft_ab_to_spin4`: Start from converged `abelian_u1` seed, perform exact zero-shock isometric head graft (`|Delta L_0| < 1e-6`, outgoing readout weights initialized to 0) adding `+2` vs `+4` vs `+8` `Spin(4)` heads (testing the non-Abelian percolation threshold).
4. **Decision Rule for Track B -> Step 3:** Any spinor mechanism (`ortho_beta2` or `spin4`) that achieves `>95%` extrapolation at `L=64..256` where `ortho_beta1` fails will be directly integrated into `Spinor-V8 r8bus` and tested on our matched 264-file locked Blood interior-code benchmark.
