# Clue math sheet — 26 December 2026

> Rechecked against both complete images on 27 December. See the [derivation, numerical audit and transfer to decoding](../loop/README.md). The first variance term includes a factor of S. The second sheet merges the full middle before subtracting selected rows.

## Artifact

- Full image: [2026-12-26-clue-math.png](2026-12-26-clue-math.png) (2,000 × 1,981 px, 1,133,932 bytes, SHA-256 `bcd75beb87dae1c6ebe45675a39a80e6c1b91ce40934fcedaa6667bf368b5618`).
- Source: user attachment `62ef471a-ef64-4292-a33e-5f589178fd98-28ebf306-aafe-4314-8a3e-b0324fb0852f.png`, copied whole and byte-identical to the source.
- No surrounding paper, title, author, or caption was supplied, and none is needed: the user clarified on 26 December that this is **an internal clue for this work**, not a paper to identify. Its stated subject is the **flat inference problem — sampling the tail**; it is part of the current programme and may be ahead of or behind what we already have. The reading below is reconstructed from the image. Subscripts or glyphs that are too small to distinguish are marked as uncertain rather than guessed silently.

## What the sheet is

An internal algorithm clue for the **flat inference problem**: computing a softmax-weighted average over a flat (non-hierarchical) set of key/value rows when reading all rows is too expensive, and sampling the low-mass **tail** instead of only the obvious heavy rows. Read as a self-contained recipe, it has four parts:

1. A **SETH lower bound**: on a hard family of attention instances, no algorithm can return a relative-error approximation (or identify heavy rows) in truly sublinear decode time unless SETH is false.
2. A **sound certificate**: a hash-bound, computable upper bound `B_delta(z)` and gates `G_delta` which, if satisfied, prove the returned vector `z` is within relative error of the exact attention output.
3. A **sublinear-query data structure**: centered keys, whitened rank-`r` SVD sketch, int8 key quantization, block score upper bounds, exact handling of a small prefix/heavy rows, and a 90/10 mixture importance-sampling estimator for the tail.
4. **Sampling variance and online auditing**: second-moment formulas, a linearized influence variance estimate, randomized spot checks with an error-rate target, and bit-read/byte accounting.

The important logical point is that the lower bound and the construction are compatible because the construction is **certified**: it only claims the error bound when the gate/certificate passes; an instance that fails can be rejected or handled by a fallback. A universally-passing `O(n^{1-kappa})` decoder would refute SETH.

## Transcription

Let `I = H ⊔ A` be the full index set. For weights `w_i`, values `v_i`, and query vector `x`:

```tex
w_i = e^{x^\top k_i}, \quad
Z_\Omega = \sum_{i\in\Omega} w_i, \quad
N_\Omega = \sum_{i\in\Omega} w_i v_i, \quad
Z = Z_I, \quad y = N_I / Z.
```

### 1. Hard family and SETH statements

```tex
\tilde y = \frac{\tilde N}{\tilde Z}, \qquad
(\tilde Z,\tilde N) = (Z_R,N_R)
  + \frac{1}{S}\sum_{j=1}^{S}
    \frac{w_{J_j}}{\pi_j(J_j)}(1,v_{J_j}),
\qquad
\rho_* = \mathbb E_{p_{a,A}}[e^t-1-t]
  = \exp(D_{\mathrm{KL}}(p_{a,A}\|p_{x,A})) - 1.
```

`rho_*` is an exact exponential-tilting identity: for `t_i = u^\top(k_i-c_*)`, `u=x-a`, and `c_* = E_{p_{a,A}} k`, one has `E[e^t] = exp(D_KL)` because `E[t]=0`.

```tex
B_0(z) =
 \frac{\|\tilde N-\tilde D z\|_2 + E + E_D\|z\|_2
       + R^+(v_*+\|z\|_2)}
      {\|\tilde N\|_2 - E - v_* R^+},

B_\delta(z) =
 \frac{\|\tilde N-\tilde D z\|_2 + E + E_D\|z\|_2
       + V_\delta^+ + h_\delta\|c_v-z\|_2}
      {\|\tilde N\|_2 - E - V_\delta^+ - h_\delta\|c_v\|_2}.
```

```tex
[\forall (K,V,Q)\in\mathcal H_n:\
  \|\hat y-y\|_2 \le \epsilon\|y\|_2]
  \wedge (t_{\mathrm{dec}} = O(n^{1-\kappa}))
  \;\Longrightarrow\; \neg\mathrm{SETH},

(\chi_{\mathrm{cur}} = \chi_{\mathrm{rec}}
  \wedge G_\ell
  \wedge B_\ell(z)\le\epsilon)
  \;\Longrightarrow\;
  (\|y\|_2>0 \wedge \|z-y\|_2\le\epsilon\|y\|_2).
```

The hard family is written as (the image prints `x = Q^\top/d`; whether `Q` is one row or a matrix whose rows are averaged is one of the small notation ambiguities):

```tex
\forall c_{\mathrm{pre}},\kappa>0,\ \epsilon\in[0,1),\
\exists C_d,C_B>0:
\mathcal H_n =
\{(K,V,Q)\in[-B,B]^{n\times d}\times[0,1]^{n\times d}
 \times[-B,B]^{1\times d}:
 d=\lceil C_d\log n\rceil,\ B=C_B\sqrt{\log n},\
 x=Q^\top/d,\ t_{\mathrm{pre}}=O(n^{c_{\mathrm{pre}}})\}.
```

with the distributional and heavy-hitter forms:

```tex
(\Pr[\|\hat y-y\|_2\le\epsilon\|y\|_2]\ge \tfrac12+\xi,\ \xi>0)
  \wedge t_{\mathrm{dec}}=O(n^{1-\kappa})
  \Rightarrow \neg\mathrm{SETH},

\forall a_0\in(0,1):\
(\max_i w_i/Z \ge a_0
  \Rightarrow Z_{I\setminus R}/Z \le 1-a_0)
  \wedge t_{\mathrm{dec}}=O(n^{1-\kappa})
  \Rightarrow \neg\mathrm{SETH}.
```

### 2. Softmax geometry and the local error certificate

```tex
p_{z,A}(i)=\frac{e^{z^\top k_i}}{\sum_{i'\in A}e^{z^\top k_{i'}}}
\quad(z\in\{a,x\},\ i\in A),\qquad
c_*=\mathbb E_{p_{a,A}}k,\qquad
u=x-a,\qquad t_i=u^\top(k_i-c_*),
```

```tex
\beta(b)=\int_0^1(1-\theta)e^{\theta b}\,d\theta
=\begin{cases}
(e^b-1-b)/b^2,&b\ne0,\\
1/2,&b=0,
\end{cases}
\qquad \beta'(b)\ge0\ \forall b\in\mathbb R.
```

`beta` is the positive integral-remainder kernel that controls the quadratic Taylor approximation of the exponential tilt.

```tex
F_i=k_i-c,\qquad
(\mu_0,\mu_1,m,\Sigma,J)
 =\sum_{i\in A}e^{a^\top k_i-\ell}(1,F_i,v_i,F_iF_i^\top,v_iF_i^\top),
```

```tex
\|\Sigma-UU^\top\|_{\mathrm{op}}\le\epsilon_\Sigma,\qquad
\|J-\Lambda\Gamma^\top\|_{\mathrm{op}}\le\epsilon_J,
```

```tex
r_K\ge\max_i\|F_i\|_2,\quad
v_*\ge\max_i\|v_i\|_2,\quad
\lambda=e^{\ell+u^\top c-s},\quad
b_+=\|u\|_2r_K\ge\max_i u^\top F_i,
```

```tex
D_0=e^{-s}Z_H+\lambda(\mu_0+\mu_1^\top u),
\qquad
N_0=e^{-s}N_H+\lambda(m+\Lambda\Gamma^\top u),
```

```tex
R^+=\lambda\beta(b_+)
 \bigl(\|U^\top u\|_2^2+\epsilon_\Sigma\|u\|_2^2\bigr),
\qquad z=\operatorname{rnd\_ret}(\tilde N/\tilde D),
```

```tex
|\tilde D-D_0|\le E_D,\qquad
\|\tilde N-(e^{-s}N_H+\lambda(m+Ju))\|_2
 \le E\ (\ge\lambda\epsilon_J\|u\|_2),
```

```tex
G_0\iff
(\tilde D>E_D\ \wedge\
 \|\tilde N\|_2>E+v_*R^+).
```

Tail split `R ⊇ H`, `T = I \ R`:

```tex
|s_i-x^\top k_i|\le\epsilon_s,\quad
d_i^+\ge\|v_i-c_v\|_2,
\quad (L_\delta,U_\delta)
 =\sum_{i\in T}e^{s_i-s}(e^{-\epsilon_s},e^{+\epsilon_s}),
\quad (m_\delta,h_\delta)
 =\tfrac12(U_\delta+L_\delta,\ U_\delta-L_\delta),
```

```tex
V_\delta^+=e^s\sum_{i\in T}e^{s_i-s}d_i^+,
\qquad
(D_\delta,N_\delta)=e^{-s}(Z_R,N_R)+m_\delta(1,c_v),
```

```tex
|\tilde D-D_\delta|\le E_D,\quad
\|\tilde N-N_\delta\|_2\le E,\quad
G_\delta\iff
(\tilde D>E_D+h_\delta\ \wedge\
 \|\tilde N\|_2>E+V_\delta^++h_\delta\|c_v\|_2).
```

Hash binding and aggregation across heads:

```tex
\ell\in\{0,\delta\},\qquad
\chi=\operatorname{SHA256}(\mathrm{hdr}\|K\|V),
```

```tex
(\forall h\in G:\
 \|z_h-y_h\|_2\le\eta_h\|y_h\|_2,\ 0\le\eta_h<1)
\Rightarrow
\left\|\sum_{h\in G}W_h(y_h-z_h)\right\|_2
\le\sum_{h\in G}\|W_h\|_{\mathrm{op}}
  \frac{\eta_h}{1-\eta_h}\|z_h\|_2.
```

### 3. Low-rank int8 key sketch and block partition

```tex
K_c=K-\mathbf 1\mu_K^\top,\qquad
PP^\top=\Sigma_Q,\qquad r=d/8,
```

```tex
E_r=\operatorname{SVD}_r(K_cP),\qquad
\tilde K_\delta=\operatorname{int8}(K_cP E_r D_c^{-1}),
\qquad
\Phi=P^{-\top}E_rD_c,
```

```tex
\tilde s_h=\tilde K_\delta\Phi^\top x_h+\mathbf 1\mu_K^\top x_h.
```

```tex
M=2^{\lfloor\log_2 n\rfloor/2},\qquad
L=\left\lceil\frac{n-\max(512,M)}{M}\right\rceil\ge1,\qquad
A=ML,\qquad |H|=n-A,
```

```tex
m_p=\min(256,M),\qquad
\nu_*=\min(128,M-m_p),
```

```tex
C(\nu)=2Mr\,\mathbf 1_{m_p<M}+(m_p+\nu)Lr+2dr+4d
\quad(0\le\nu\le\nu_*),
```

```tex
B_{\mathrm{cap}}
 =\left\lceil 4dAf\min\!\left(1,\sqrt{\frac{32768}{n}}\right)\right\rceil,
\qquad
N_{\mathrm{rows}}
 =\min\!\left(m_pL-1,\
 \left\lceil\frac{B_{\mathrm{cap}}-C(\nu_*)}{4d+4}\right\rceil\right).
```

The printed `f` in `4dAf` is not defined on this sheet; it may be a head/query multiplicity or a typo in the source. The `512`, `256`, `128`, `4d+4`, `32768`, and `32` constants are part of the bit/read budget.

```tex
\zeta_h=\Phi^\top x_h,
```

```tex
\varphi_{hb}
 =\log L+\mu_K^\top x_h+\zeta_h^\top a_b
  +\tfrac12\|\zeta_h\odot\sigma_b\|_2^2,
```

```tex
\mathcal P
 =\bigcup_{b\in\operatorname{Top}_{m_p}
   \max_h\operatorname{softmax}(\varphi_h)_b} b,
\qquad
S=\lfloor N_{\mathrm{rows}}/4\rfloor,\qquad
1\le S<N_{\mathrm{rows}}<|\mathcal P|.
```

### 4. Retained set, tail sampling, and the estimator

```tex
\mathcal R=H\cup
 \operatorname{Top}_{N_{\mathrm{rows}}-S}
   \max_{h\in G}\hat p_h(i),
\qquad
\mathcal T=I\setminus\mathcal R,
```

```tex
\pi_b^{\mathrm{cat}}
 = .9\,\bar\omega_b + .1\,\frac{|b|}{|\mathcal T|},
\qquad
\pi_j(i)=
\begin{cases}
.9\,\bar\omega_{b|i}+.1/|\mathcal T|,& b\in O_j,\\[2pt]
\pi_b^{\mathrm{cat}}/L,& b\notin O_j,
\end{cases}
```

```tex
\bar\omega_b=|G|^{-1}\sum_{h\in G}\omega_{hb},\qquad
\bar\omega_{b|i}=|G|^{-1}\sum_{h\in G}\omega_{hb}\,p_{h|i,b},
```

```tex
|O_j\setminus\mathcal P|\le\nu_*,\qquad
\sum_{i\in\mathcal T}\pi_j(i)=1,\qquad
\pi_j(i)\ge1/|\mathcal T|\ (i\in\mathcal T),\qquad
\pi_j(i)=0\ (i\notin\mathcal T).
```

```tex
\tau=\frac{Z_{\mathcal T}}{Z},\qquad
p_i=\frac{w_i}{Z_{\mathcal T}},\qquad
g_i=\frac{p_i}{\pi_i},
```

```tex
D_2=\ln\sum_{i\in\mathcal T}\frac{p_i^2}{\pi_i},
\qquad
\Delta=\frac{\tilde Z}{Z}-1
 =\tau\left(\frac1S\sum_{j=1}^S g_j-1\right).
```

```tex
\mathbb E[\Delta^2\mid\mathcal F]
 =\frac{\tau^2}{S}(e^{D_2}-1),
```

```tex
\mathbb E[(1+\Delta)^2\|\hat y-y\|_2^2\mid\mathcal F]
 =\frac{\tau^2}{S}\,
 \operatorname{tr}\operatorname{Cov}_{I\sim\pi}
   [g_I(v_I-y)],
```

```tex
\psi_j=\frac{w_{J_j}(v_{J_j}-\hat y)}{S\pi_j(J_j)\tilde Z},
\qquad
\widehat s^{\,2}
 =\frac{S\sum_{j=1}^S\|\psi_j\|_2^2
        -\|\sum_{j=1}^S\psi_j\|_2^2}{S-1}.
```

### 5. Online audit and byte/read accounting

```tex
I_t^{\mathrm{aud}}\sim\operatorname{Bern}(p_{\mathrm{aud}}),
\qquad p_{\mathrm{aud}}=\tfrac18,
\qquad \alpha_1=\alpha^*=.1,\qquad \gamma=.04,
```

```tex
\alpha_{t+1}=\alpha_t+\gamma I_t^{\mathrm{aud}}(\alpha^*-\mathrm{miss}_t),
```

```tex
\Pr\!\left[
\left|\frac1T\sum_{t=1}^T\mathrm{miss}_t-\alpha^*\right|
\le
\frac{1/\gamma+\sqrt{T\ln(2/\delta)/2}}{p_{\mathrm{aud}}T}
\right]\ge1-\delta.
```

```tex
\mathrm{rec}_{0,h}=8(4d+3d\,r_{0,h}+9)+33,
```

```tex
\mathrm{aud}_s=A(d+4)+28d+(4d+4)n_8+32,
```

```tex
B_{\mathrm{read}}
 =4d|H|
  +\mathbf 1_{\mathrm{rd}}[C_{\mathrm{idx}}+(4d+4)N_{\mathrm{rows}}]
  +32\,\mathbf 1_{\mathrm{ver}}
  +\sum_{h\in G_{\mathrm{ext}}}\mathrm{rec}_{0,h}
  +\mathbf 1_s\mathrm{aud}_s
  +4dA I^{\mathrm{aud}}.
```

## Reading in plain terms

- **Problem.** Exact attention is a softmax-weighted average of `n` value vectors. Naively it costs `n` reads per query. The sheet asks when one can skip almost all rows and still prove a relative-error guarantee.
- **Barrier.** Under SETH, for `d = Theta(log n)` and key/query entries of size `Theta(sqrt(log n))`, no decoder can answer every instance in `o(n)` time with a uniform relative-error guarantee, and no decoder can always recover `a_0` mass of heavy rows in `o(n)` time. This is the Alman–Song-style bounded-entry hardness regime; the sheet's extra clauses concern decoding with preprocessing and certificates.
- **Certificate.** `R` is a small exact/heavy set and `H` is a small exact prefix; `T` is the tail. `D_delta`, `N_delta` and the tail envelope `V_delta^+`, `h_delta` give certified intervals for the denominator and numerator. `B_delta(z)` turns a candidate output `z`, the estimated numerator/denominator, and all error budgets into a single relative-error test. `G_delta` checks that the denominator cannot be near zero. The SHA-256 `chi` binds the proof to the actual `(K,V)`.
- **Fast index.** The factor P encodes query second moments through P Pᵀ = Σ_Q. For a row of centered keys k, the expected squared score is ‖kP‖². The rank-d/8 SVD uses this geometry. The block mean plus half the projected diagonal variance is a log-mass heuristic. A distribution with rare large logits can exceed this estimate.
- **Sampling.** The with-replacement proposal mixes 90% estimated mass with 10% uniform coverage. Inverse-probability weighting recovers the two totals in expectation under full support. Their ratio has finite-sample bias in general. D₂ is the order-two Rényi divergence, with exp(D₂) − 1 equal to the chi-square divergence.
- **Audit.** `I_t^aud` sporadically samples the missed/error indicator `miss_t`; the update is a noisy proportional controller on the observed miss rate around `alpha*=.1`, and the probability bound is a martingale/concentration guarantee. The last block counts bits/bytes read per query and per head.

## Caveats

- I can read the equations and reconstruct their roles, but I have **not** verified the proofs, the omitted constants, or the source of every sign/subscript from a 2,000-pixel screenshot.
- Ambiguities: the exact definition of `f` in `B_cap`; whether `Q` is a row or a stack of queries in `x=Q^T/d`; the precise subscript under `Cov`; and whether the printed `S` in `x = Q^T / d` hides a bold `1`.
- Do not chase paper provenance: the user identifies this as an **internal clue for flat inference with tail sampling**, part of the current work. The SETH/hard-family framing is a caution about worst-case promises, not the part to implement literally.
- Clue-board signal and mapping to our stack:
  - **Flat inference:** one weighted average over a flat set of rows, not a tree or hierarchy. For us this is long-context softmax/retrieval over previous tokens or source rows.
  - **Already present or approximated in our work:** exact local window (`W=1024`), exact local/copy memory, exact training-source index, page/bucket retrieval, and adaptive copy gates. These correspond to the exact prefix/heavy set `H`/`R` and the fallback gate.
  - **The genuinely useful transfer:** tail sampling with a proposal that mixes mass-proportional and uniform draws (`90/10` here), an unbiased/Horvitz–Thompson correction, a variance estimate, and an audit/gate that rejects or falls back when the estimate is unsafe. Our current exact cache scans a fixed budget and our source index is exact; we do not yet use principled tail sampling for far history.
  - **Not worth importing yet:** the full hash-bound proof machinery, multi-head bit accounting, and SETH lower-bound framing, unless we actually need a formal worst-case claim. Keep any tail-sampling path as a separate external-memory/readout ablation; don't put it into the core BPB model before it is validated.

---

# Second clue sheet — 26 December 2026 (block-sparse + binary-merge-tail attention)

## Artifact

- Full image: [2026-12-26-clue-math-2.png](2026-12-26-clue-math-2.png) (2,000 × 1,349 px, 633,080 bytes, SHA-256 `8887ba3c7c8ce10d86ebf7bb0998b2441d122af69f369c8d60f5df6e390b7b4c`).
- Source: user attachment `62ef471a-ef64-4292-a33e-5f589178fd98-8365c37e-9457-4d03-a894-a88fe3a7aa31.png`, copied whole and byte-identical to the source.
- Same series as the first sheet; no title/author supplied and none needed. It is a concrete **flat-attention inference recipe**: exact sink + local window, top-k selected blocks read exactly, and the unselected tail collapsed by a binary merge tree into centroid groups, with a KL/Pinsker error bound.

## Transcription

### Headline estimator, block scoring and error bound

```tex
\hat y_{t,g}=\frac{1}{\hat Z_g}\left(
  \sum_{j\in\mathcal H\cup\mathcal U_g} e^{x_g^\top K_j}\hat v_j
  +\eta\sum_{D\in\mathcal R_g}|D|\,e^{x_g^\top\tilde K_D}\tilde v_D
\right),\qquad \Delta_D\equiv 0
```
```tex
s_{gb}=\max_{1\le i\le r}\big\langle \Pi_B R_{\rho_t}q_{t,g}^{(0)},\,\sigma_{bi}\big\rangle,
\qquad
\mathcal S=\operatorname*{Top}_{k_s}\max_{h\in G}s_{hb},
\qquad
\mathcal B_g=\mathcal S\sqcup\operatorname*{Top}_{k_g,\,b\in\mathcal C\setminus\mathcal S}s_{gb}
```
```tex
0\le D_{\mathrm{KL}}(\hat p_g\|p_g)=\log\frac{Z_g}{\hat Z_g}
\quad\Longrightarrow\quad
\|\hat y_{t,g}-y_{t,g}\|_2\le V_{\max}\sqrt{2\log\frac{Z_g}{\hat Z_g}}
```

### Definitions

```tex
n=t+1,\quad s_0=\min(S,n),\quad
M=\max\!\left(0,\left\lceil\frac{n-s_0}{B}\right\rceil-W\right),\quad
a=s_0+MB,\quad \mathcal H=[0,s_0)\sqcup[a,n)
```
```tex
\mathcal C=\{[s_0+hB,s_0+(h+1)B):h\in\mathbb N_0,\ h<M\},\quad
b=\bigsqcup_{i=1}^r b_i,\quad |b_i|=B/r,\quad
\mathcal U_g=\bigsqcup_{b\in\mathcal B_g}b,\quad
\mathcal I_g=\mathcal H\sqcup\mathcal U_g
```
```tex
R_u=\bigoplus_{m=1}^{d/2}\mathrm{Rot}(u\theta_m),\quad
x_g=\frac{R_tq_{t,g}^{(0)}}{\sqrt d},\quad
K_j=R_j\hat k_j^{(0)},\quad
(\hat k_j^{(0)},\hat v_j)=
\begin{cases}
(k_j^{(0)},v_j) & j\in\mathcal H\\
(Q_3(k_j^{(0)}),Q_3(v_j)) & j\in[0,n)\setminus\mathcal H
\end{cases}
```
```tex
L_x=\min_i x_i,\quad U_x=\max_i x_i,\quad
\delta_\nu=\frac{U_x-L_x}{2^\nu-1},\quad
Q_\nu(x)=\begin{cases}
L_x+\delta_\nu\lfloor (x-L_x)/\delta_\nu+\tfrac12\rfloor & U_x>L_x\\
x & U_x=L_x
\end{cases}
```
```tex
\Pi_Bx=(x^{(m)})_{\theta_m(B-1)<\pi/2}\in\mathbb R^{d'},\quad
u_j=\Pi_BR_{\rho_j}k_j^{(0)},\quad
\sigma_{bi}=Q_4\!\left(\|\overline u\|_{2b_i}\,\overline{\mathrm{unit}(u)}_{b_i}\right),\quad
\mathrm{unit}(0)=0,\quad
\overline f_{b_i}=\frac{1}{|b_i|}\sum_{j\in b_i}f_j
```
```tex
\mathcal M=\mathrm{BinaryMerge}(\mathcal C),\quad
(\ell,\mu_1)\oplus(\ell,\mu_2)=(\ell+1,\mu_1+\mu_2),\quad
\mathcal R_g=\{A\setminus\mathcal U_g:A\in\mathcal M,\ A\setminus\mathcal U_g\neq\varnothing\}
```
```tex
\mu(A)=\sum_{j\in A}(1,K_j,\hat v_j),\quad
D=A\setminus\mathcal U_g\neq\varnothing
\Longrightarrow
\mu(D)=\mu(A)-\mu(A\cap\mathcal U_g)=|D|(1,\tilde K_D,\tilde v_D)
```
```tex
w_{gj}=e^{x_g^\top K_j},\quad
\hat w_{gj}=\begin{cases}
w_{gj} & j\in\mathcal I_g\\
\eta\,e^{x_g^\top\tilde K_D} & j\in D\in\mathcal R_g
\end{cases},\quad
Z_g=\sum_{j=0}^t w_{gj},\quad
p_{gj}=\frac{w_{gj}}{Z_g},\quad
\hat p_{gj}=\frac{\hat w_{gj}}{\hat Z_g}
```
```tex
0<\hat Z_g=\sum_{j\in\mathcal I_g}w_{gj}
+\eta\sum_{D\in\mathcal R_g}|D|\,e^{x_g^\top\tilde K_D}\le Z_g,\quad
y_{t,g}=\sum_{j=0}^t p_{gj}\hat v_j,\quad
V_{\max}=\max_{0\le j\le t}\|\hat v_j\|_2
```
```tex
|\mathcal I_g|+\sum_{D\in\mathcal R_g}|D|=n,\quad
|\mathcal I_g|\le S+(W+k_s+k_g)B,\quad
|\mathcal R_g|\le\mathrm{popcount}(M)\le\lceil\log_2(M+1)\rceil
```
```tex
T_{\mathrm{scan}}=\Theta(|G|Mrd'),\quad
\mathrm{KV}_{\mathrm{archive}}=\Theta(MBd),\quad
r\mid B,\quad 0<d'\le d,\quad \rho,\eta\in\{0,1\},\quad g\in G
```
```tex
q_{t,g}^{(0)},k_j^{(0)},v_j\in\mathbb R^d,\quad
d\in2\mathbb N_+,\quad \theta_m\ge0,\quad
t,S,k_s,k_g\in\mathbb N_0,\quad W\in\mathbb N_+,\quad
B=64,\quad r\in\{4,16\}
```

## Plain-language reading

This is the **deterministic tail-merge** counterpart to the first sheet's **tail sampling**. It computes one softmax-weighted average for each query group `g` over `n = t+1` past rows, but never reads the whole middle of the context:

1. **Exact head `H` (sinks + local window).** Keep the first `s0 = min(S,n)` tokens (attention sinks) and the most recent `≤ W·B` tokens exactly, in full precision. Everything between is `M` middle blocks `C` of size `B = 64`. If `n ≤ S + WB`, `M = 0` and attention is fully exact.
2. **Cheap block routing.** Each block is split into `r ∈ {4,16}` sub-blocks. For scoring, keys are rotated (RoPE), projected onto the low-frequency coordinates whose phase across one block is `< π/2` (`Π_B`, `d' ≤ d`), and each sub-block is summarised by **mean direction × mean magnitude**, quantized to 4 bits (`Q_4`). A query scores a block by its best dot product with the `r` sub-block summaries. The top `k_s` blocks are selected globally (by max over all query groups) and shared; each group `g` adds its own top `k_g` blocks. Selected blocks `U_g` are read exactly (in the sheet, outside `H` they are Q3-quantized).
3. **Binary-merge tail.** Merge all M middle blocks by a binary counter. Each surviving set A contributes at most one residual D after removal of selected rows. Subtract the count, keys and values of the intersection from the aggregate for A. Disconnected residuals are allowed. This proves the popcount bound for any selection.
4. **Denominator estimate and error bound.** Every token in a merged group `D` gets approximate weight `η e^{x_g^T K̃_D}` (so the group contributes `η |D| e^{x_g^T K̃_D}`), while exact tokens keep `e^{x_g^T K_j}`. By Jensen's inequality on the exponential, the merged groups never over-count exponential mass, so `Ẑ_g ≤ Z_g` when `η ∈ {0,1}`. The approximate token distribution `p̂` is uniform inside each merged group; because the log-weight is linear in the key, `D_KL(p̂_g ‖ p_g) = log(Z_g / Ẑ_g)` exactly. Pinsker then gives the output bound `‖ŷ − y‖₂ ≤ V_max √(2 log(Z_g/Ẑ_g))`. So a small **log mass deficit** `log(Z/Ẑ)` is itself a certificate on the output error.
5. **Costs.** Scoring scans `|G| · M · r · d'` sketch entries (linear in `n/B`, with factor `B/r` cheaper than full attention). Exact reads are `≤ S + (W + k_s + k_g)B` tokens; merged groups are `O(log M)`; archive storage is `Θ(M B d)` in the sheet's units (linear in the middle tokens, stored quantized).

## Relation to clue 1 and to our stack

- **Clue 1** handles the tail by **sampling** (90% mass / 10% uniform proposal, Horvitz–Thompson correction, chi-square variance and randomised audit gate).
- **Clue 2** handles the same tail by **averaging** (binary-merge centroids with count weights, Jensen denominator lower bound, exact KL = log mass deficit, Pinsker output bound). No randomness, no unbiasedness claim; the bias is bounded by how much exponential mass the centroids lose.
- Both share the same skeleton: exact prefix/sinks + exact local window, a cheap block index to promote a few heavy blocks to exact, and a compressed tail with a computable error gate. The two tail treatments are complementary; a future far-history estimator could even use the merge-tree centroid as a control variate for tail sampling, but that is not on the sheet.
- **New concrete pieces for us:**
  - shared `k_s` + per-group `k_g` block budget;
  - RoPE-safe block means: only dimensions with `θ_m(B−1) < π/2` may be averaged over a block;
  - 3-bit archived KV and 4-bit sub-block summary budgets;
  - binary-counter/merge-tree tail with `O(log M)` groups (`popcount(M)`);
  - using the Jensen mass deficit `log(Z/Ẑ)` as an error gate instead of a sampling variance gate.
- **What we already cover:** exact local window (`W=1024`), exact copy/cache, exact source index and adaptive copy gates. On our BPB protocol those exact paths already do the job; clue 2 is still an approximate-attention design and does not change the BPB model. Keep it on the shelf for the streaming/far-history engine as a deterministic ablation against tail sampling.

## Caveats for sheet 2

- The sheet's `Δ_D ≡ 0` term is not defined; likely a placeholder for residual/quantisation error omitted in this sketch.
- The KL/Pinsker bound is stated for `y_{t,g} = Σ p_{gj} v̂_j` (attention over the **quantized** values `v̂`), so it does not include the Q3 error between `v̂_j` and the original `v_j`.
- The group count follows from merging before subtraction. An implementation that re-partitions the remaining contiguous runs after removal can exceed this count.
- `ρ` appears both as a bit (`ρ ∈ {0,1}`) and as a subscript (`R_{ρ_t}`, `R_{ρ_j}`); likely a rotation on/off switch or position index, but the sheet does not pin it down.
- `T_scan` counts only the compressed sketch scan; it excludes the exact read of `H ∪ U_g`, the archive build, and quantiser storage details. `KV_archive = Θ(M B d)` is still linear in the middle-token count; the per-query savings are in scan and read, not in archive memory.

## V9 equation sheet · 28 December 2026

The [one-page PNG](../../publish/exact-copy-memory-clue.png) accompanies the [copy-memory paper](../../publish/exact-copy-memory.html). It uses the first reference sheet’s 2,000 × 1,981 canvas and divider positions. Its 31 rows summarize the operating equations. Proofs, benchmarks and qualifications remain in the paper. The two reference sheets above concern separate attention approximations.

Read the three lines at the top as the forward pass. Normalize carry with the copy filter’s own likelihood `r`. The tangent readout `q`, sequential mixture `g` and exit projection act downstream. The middle block collects the spinor laws, complex memory, suffix classes and single-class reduction. The bottom block gives training messages, the 24-coordinate readout, the sequence bound and the exit projection. The mean and conformal maps are alternative laws. The 912 bytes count fitted double-precision coefficients only. The short-window survival bound concerns consecutive stays inside the 128-byte periodic set.

The PNG has one plain `LaTeX` text field. Send it as a file so that messaging software preserves the metadata. To recover the [equations](v9/clue.tex) without OCR, run

```sh
magick identify -format '%[LaTeX]' publish/exact-copy-memory-clue.png > recovered.tex
cmp recovered.tex evidence/math/v9/clue.tex
```

Run `node evidence/math/v9/render.cjs` from the project root to regenerate the sheet offline with Node 22+, KaTeX, Playwright Core, Chromium, pngjs and ImageMagick. The [renderer](v9/render.cjs) checks typesetting, row spacing, centering, margins and source recovery before replacing the file. It checks the source, renderer, KaTeX assets and PNG against `page.sha256` on subsequent runs. This avoided repeating the full rasterization on an unchanged build (1.89 s to 0.05 s here). Passing a separate output path forces a fresh render. A full rebuild and a metadata round trip were verified locally.
