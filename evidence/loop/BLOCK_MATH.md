# Exact triangular block algebra for M3's two-sided spinor memory

Verified by [algebra.c](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/loop/algebra.c) and [head.c](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/loop/head.c) · Logs: [algebra.log](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/loop/checks/algebra.log), [chunk.log](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/loop/checks/chunk.log)

M3's first compartment (`loxo_ortho_r32_stream`) updates a complex $D \times D$ matrix ($D=32$ per head, 8 heads per layer across 8 layers) with a two-sided rank-1 orthogonal overwrite and a right-acting $SL(2,\mathbb{C})$ block-diagonal rotor. Naive parallelization fails because the two-sided projection mixes the left and right subspaces through a bilinear coupling term. Below is the exact triangular factorization that preserves the update **without** dropping the coupling term, **without** inverting the rotor $R_t$, and **without** materializing intermediate $D \times D$ memory states inside a chunk of length $N$.

## 1. Exact cross-factorized step identity

Let $M_{-1} \in \mathbb{C}^{D \times D}$ be the head memory entering a chunk of length $N$. At step $t \in \{0,\dots,N-1\}$, let $k_t, v_t, q_t \in \mathbb{C}^D$ be the unit-normalized key, value, and query vectors, $g_t \in (0,1)$ the scalar write gate, and $R_t \in \mathbb{C}^{D \times D}$ the right rotor (in M3, fixed per head across $t$ and equal to $I$ on timeless heads $h < H/2$, though the identity holds for arbitrary step-varying $R_t$).

Define $A_t = M_{t-1} R_t$. The literal sequential update in `loxo_ortho_r32_stream` is:

$$
M_t = (1 - g_t) A_t + g_t \Big( v_t k_t^\dagger + (I - v_t v_t^\dagger) A_t (I - k_t k_t^\dagger) \Big),
\qquad
y_t = M_t q_t.
$$

Expanding $(I - v_t v_t^\dagger) A_t (I - k_t k_t^\dagger)$ gives:

$$
M_t = A_t - g_t v_t v_t^\dagger A_t - g_t A_t k_t k_t^\dagger + g_t \big(1 + v_t^\dagger A_t k_t\big) v_t k_t^\dagger.
$$

Compare this with the two-sided rank-1 product:

$$
(I - g_t v_t v_t^\dagger) A_t (I - g_t k_t k_t^\dagger)
= A_t - g_t v_t v_t^\dagger A_t - g_t A_t k_t k_t^\dagger + g_t^2 (v_t^\dagger A_t k_t) v_t k_t^\dagger.
$$

Subtracting the two expressions cancels the three linear terms identically and leaves a single rank-1 complex scalar residual $c_t$:

$$
M_t = (I - g_t v_t v_t^\dagger) A_t (I - g_t k_t k_t^\dagger) + c_t v_t k_t^\dagger,
\qquad
c_t := g_t + g_t(1 - g_t) \langle v_t, A_t k_t \rangle \in \mathbb{C}.
$$

This is the core observation: the bilinear discrepancy between the literal update and the factorized Householder-like product lives entirely along $v_t k_t^\dagger$ with one complex scalar coefficient $c_t$ per step.

## 2. Unrolling into left and right transport operators

For $-1 \le j \le t < N$, define the left product of projections and the right product of rotor-coupled projections:

$$
L_{t,j} := \prod_{s=t}^{j+1} (I - g_s v_s v_s^\dagger),
\qquad
P_{j,t} := \prod_{s=j+1}^{t} R_s (I - g_s k_s k_s^\dagger),
$$

with empty products equal to $I$. Unrolling $M_t$ from $M_{-1}$ gives:

$$
M_t = L_{t,-1} M_{-1} P_{-1,t} + \sum_{j=0}^{t} c_j \big(L_{t,j} v_j\big) \big(k_j^\dagger P_{j,t}\big),
$$

and therefore $A_t = M_{t-1} R_t$ satisfies:

$$
\langle v_t, A_t k_t \rangle
= \underbrace{\big(v_t^\dagger L_{t-1,-1}\big)}_{\mathrm{bra}_t} M_{-1} \underbrace{\big(P_{-1,t-1} R_t k_t\big)}_{w_t}
+ \sum_{j=0}^{t-1} c_j \underbrace{\big(v_t^\dagger L_{t-1,j} v_j\big)}_{h^L_{t,j}} \underbrace{\big(k_j^\dagger P_{j,t-1} R_t k_t\big)}_{h^R_{t,j}}.
$$

Notice that **no inverse $R_t^{-1}$ appears anywhere**: every right-side term applies $R_s$ forward to a vector ($k_t$ or $q_t$) moving backward from step $t$ to step $0$.

## 3. Strictly lower-triangular solves (WY form)

Define the strictly lower-triangular Gram matrices ($0 \le j < t < N$) and the lower-triangular query overlap matrix ($0 \le j \le t < N$):

$$
G^L_{t,j} := v_t^\dagger v_j,
\qquad
G^R_{t,j} := k_j^\dagger \Big(\prod_{s=j+1}^{t} R_s\Big) k_t,
\qquad
F_{t,j} := k_j^\dagger \Big(\prod_{s=j+1}^{t} R_s\Big) q_t,
$$

with $F_{t,t} = k_t^\dagger q_t$. Expanding the leftmost factor $(I - g_s v_s v_s^\dagger)$ in $L_{t-1,j}$ and the rightmost factor $(I - g_s k_s k_s^\dagger)$ in $P_{j,t-1}$ yields three exact unit-lower-triangular systems:

1. **Left transport solve** ($j < t$):
   $$
   h^L_{t,j} = G^L_{t,j} - \sum_{s=j+1}^{t-1} G^L_{t,s} g_s h^L_{s,j},
   \qquad
   \mathrm{bra}_t = v_t^\dagger - \sum_{j=0}^{t-1} G^L_{t,j} g_j \mathrm{bra}_j.
   $$
2. **Right transport solve** ($j < t$):
   $$
   h^R_{t,j} = G^R_{t,j} - \sum_{s=j+1}^{t-1} G^R_{t,s} g_s h^R_{s,j},
   \qquad
   w_t = \Big(\prod_{s=0}^{t} R_s\Big) k_t - \sum_{j=0}^{t-1} G^R_{t,j} g_j w_j.
   $$
3. **Scalar coupling solve** ($0 \le t < N$):
   $$
   c_t = g_t + g_t(1 - g_t) \left( \mathrm{bra}_t M_{-1} w_t + \sum_{j=0}^{t-1} h^L_{t,j} h^R_{t,j} c_j \right).
   $$

## 4. Parallel readout and boundary state formation

Once $(\mathrm{bra}, w, h^L, h^R, c)$ are known, each output $y_t = M_t q_t$ is independent across $t$:

1. Transport $q_t$ to the chunk start and project out the keys:
   $$
   u_t = \Big(\prod_{s=0}^{t} R_s\Big) q_t - \sum_{j=0}^{t} F_{t,j} g_j w_j,
   \qquad
   y_t^{(0)} = M_{-1} u_t.
   $$
2. Compute the right-transported scalar weights for $0 \le j \le t$:
   $$
   r_{t,j} = F_{t,j} - \sum_{s=j+1}^{t} F_{t,s} g_s h^R_{s,j},
   \qquad
   \eta_{t,j} = c_j r_{t,j}.
   $$
3. Apply $L_{t,j}$ in one pass over $j = 0,\dots,t$:
   $$
   a_{t,j} = \mathrm{bra}_j y_t^{(0)} + \sum_{i=0}^{j-1} h^L_{j,i} \eta_{t,i},
   \qquad
   y_t = y_t^{(0)} + \sum_{j=0}^{t} (\eta_{t,j} - g_j a_{t,j}) v_j.
   $$

Replacing $q_t$ with the standard basis vectors $e_0,\dots,e_{D-1}$ at any accepted boundary $t = A - 1$ recovers the exact $D \times D$ checkpoint matrix $M_{A-1}$ column-by-column without replaying rejected steps.

## 5. Numerical verification

| Check | Scope | Precision | Max $|\Delta c|$ | Max $|\Delta y|$ | Max $|\Delta\text{ vs GPU}|$ |
|---|---|---|---:|---:|---:|
| Synthetic (`algebra.c`, 4 modes incl. repeated keys & non-unitary rotors) | 48 blocks × 64 × 32 | FP64 | `2.22e-16` | `2.30e-16` | — |
| Synthetic (`algebra32`) | 48 blocks × 64 × 32 | FP32 | `1.20e-07` | `1.25e-07` | — |
| Real M3 activations (`head.c`, `blood_10m_m3.bin`) | 64 heads × 64 × 32 | FP64 | `1.21e-16` | `3.17e-16` | `6.93e-08` |
| Real M3 activations (`head32`) | 64 heads × 64 × 32 | FP32 | `6.14e-08` | `1.60e-07` | `1.79e-07` |

These tests verify algebraic exactness only; GPU timing and chunk-size trade-offs against the sequential kernel require a dedicated GPU benchmark.
