# Spinor equations and the opportunities they expose

Astra · CPU laboratory · 2026-12-28

The starting point is the actual V8.5 implementation. The text distinguishes exact results about real-arithmetic equations from measurements on floating-point code. Unless qualified, a bound holds for one operator with its inputs fixed. A bound on one stream is not an end-to-end bound for the model. Byte $b_t$ has just been read. The target $b_{t+1}$ is unknown. Dimensions refer to this checkpoint.

## 1. What advances once per byte

Write $N_g(x)=g\odot x/(\|x\|_2^2/d+10^{-6})^{1/2}$ for complex RMS normalization, $U(x)=x/(\|x\|_2^2+10^{-6})^{1/2}$ for approximate unit normalization, and $H$ for conjugate transpose. The learned byte table $E$ has 256 rows of 64 complex entries. Each of two layers has four heads, each with 16 complex coordinates. For each layer,

$$
x_t^0=E[b_t],\qquad n_t=N_{g_1}(x_t),\qquad
(q_t,k_t,v_t)=(U(W_Q n_t),U(W_K n_t),U(W_V n_t))
$$

where $U$ is applied per head. Each head adds three paths before a shared head norm. Indices of the layer and head are omitted.

### 1.1 The transported rank-eight matrix

$\kappa=U(P_K k), \xi=U(P_Q q)$ are eight-complex-dimensional. The scalar $a=\sigma(d+w_r^\top\Re(n)+w_i^\top\Im(n))$ is between zero and one. $R$ is block diagonal with four $2\times2$ complex blocks.

$$
R_i=e^{-g_i}H_i U_i,\quad
H_i=\tfrac12\begin{pmatrix}1+r_i&(1-r_i)e^{i\alpha_i}\\(1-r_i)e^{-i\alpha_i}&1+r_i\end{pmatrix},\quad
U_i=\begin{pmatrix}
\cos\phi\, e^{i\theta_0}&-\sin\phi\,e^{i\theta_1}\\
\sin\phi\,e^{-i\theta_1}&\cos\phi\,e^{-i\theta_0}
\end{pmatrix}.
$$

Here $g_i=\operatorname{softplus}(\hat g_i)+10^{-4}$ and $r_i=\exp[-2\operatorname{softplus}(\hat\rho_i)]$. The eigenvalues of $H_i$ are $1,r_i$ and $U_i$ is unitary with determinant one. The actual block has singular values $e^{-g_i},e^{-g_i}r_i$ and determinant $e^{-2g_i}r_i$. The scalar rescaling matters when interpreting the code's SL(2,C) label.

$$
\begin{aligned}
B_t &= M_{t-1}R,\\
M_t &= B_t+a_t(v_t-B_t\kappa_t)\kappa_t^H
      =M_{t-1} F_t+a_t v_t\kappa_t^H,\\
F_t &=R(I-a_t\kappa_t\kappa_t^H),\qquad
o_t^M=g_M M_t\xi_t .
\end{aligned}
$$

$M_t$ is $16\times8$ complex. The rank-one factor has eigenvalue $1-a\|\kappa\|^2$ along $\kappa$ and one elsewhere. Thus $\|F_t\|_2\le D=\max_i e^{-g_i}<1$. Two histories with identical future controls converge at least as fast as $\|\Delta M_t\|_F\le D^k\|\Delta M_{t-k}\|_F$. With $M_0=0$, the exact coefficient of $v_j$ is $g_M a_j\kappa_j^H F_{j+1}\cdots F_t\xi_t$. Empty products are the identity. No orthogonality approximation is needed. Affine updates admit an associative product $(F_1,C_1)\cdot(F_2,C_2)=(F_1F_2,C_1F_2+C_2)$. Multiplying dense matrices may cost more than a serial update.

### 1.2 Eight exponential filters plus local mixing

For $m=1,\ldots,8$, $\lambda_m=\sigma(\ell_m)$ and
$e_{m,t}=(1-\lambda_m)e_{m,t-1}+\lambda_m v_t$. The contribution of lag $j$ is $\sum_m w_m\lambda_m(1-\lambda_m)^j$. Heads 0 and 1 also use $c_j$ for $0\le j<16$. They operate on the **same** values. Their combined filter is exactly

$$
H(z)=\sum_{j=0}^{15} c_j z^{-j}+\sum_m \frac{w_m\lambda_m}{1-(1-\lambda_m)z^{-1}}.
$$

A possible simplification is to store the first 16 coefficients together and approximate only the tail. The tail can be checked independently using a sum of absolute coefficient errors, because $\|v\|_2\le 1$. The head normalization can amplify that error near zero.

Heads 2 and 3 use a 128-entry rolling key/value ring. Let $Q_t=\operatorname{diag}(e^{-it\,1000^{-j/16}})_{j=0}^{15}$. Scores and the local output are

$$
s_{tj}=\beta\Re[(Q_t q_t)^H Q_j k_j]-\gamma(t-j),\qquad
o^L_t = g_L\frac{\sum_{j=\max(0,t-127)}^t e^{s_{tj}}v_j}{e^{s_{\rm sink}}+\sum_j e^{s_{tj}}}.
$$

$\beta=\operatorname{softplus}(\hat\beta)$ and $\gamma=0.05\operatorname{softplus}(\hat\gamma)$ are positive. The sink is a zero value. **Opportunity.** All three paths are one linear operator on the values conditional on the keys, queries and gates. In particular the first layer's unrotated values, keys and queries are functions of one byte only. There are at most 256 distinct sets of first-layer coefficients. This suggests exact table compilation, and gives a way of testing whether the attention tail deserves storage.

### 1.3 Nonlinear layer and prediction

Let $h_t$ concatenate the four $N_{g_h}(o_t^M+\sum_m w_m e_{m,t}+o_t^L)$, with $o_t^L$ the convolution for heads 0 and 1. Then $m_t=x_t+W_Oh_t$, $f_t=N_{g_2}(m_t)$ and $x'_t=m_t+W_3 S(W_1 f_t,W_2 f_t)$. The 128-wide $S$ applies $\operatorname{SiLU}(a)b$ **separately** to real and imaginary coordinates. This operation is generally neither complex analytic nor equivariant under arbitrary changes of complex basis. A rotation moved through the whole model without checking this term would be invalid.

After both layers, $\psi=N_{g_f}(x')$ and $u_j=U(\psi_j)$ per head. The newest complete 16-label chunk ends before or at the last observed byte. With $J_t=\{j:0\le j<16\lfloor t/16\rfloor\}$,

$$
P_t=(\lambda I+\sum_{j\in J_t}u_ju_j^H)^{-1},\qquad
A_t=(\sum_{j\in J_t}E_h[b_{j+1}]u_j^H)P_t,\qquad
\lambda=0.5+\operatorname{softplus}(\hat\lambda).
$$

The solution minimizes $\lambda\|A\|_F^2+\sum_j\|Au_j-E_h[b_{j+1}]\|_2^2$. A rank-one update using the pre-write $g=Pu$, $\nu=1+u^Hg$ is $P\leftarrow P-gg^H/\nu$ and $A\leftarrow A+(E_h[b_{j+1}]-Au)g^H/\nu$. The logit for byte $c$ includes

$$
\sum_h \Re\big[E_h[c]^H(\psi_h+\alpha_h A_{t,h}u_{t,h})\big].
$$

The increment from one previous label is a product of a learned byte Gram entry and a whitened key similarity before taking the real part. This constrains memory. A raw update targets the embedding of the label even when the base distribution already predicts that label with high probability. Its loss gradient would instead use $E[y]-\sum_c p(c)E[c]$. This distinction motivates writing only residual evidence into a daughter.

The in-core copy path chooses the most recent maximum matching suffix of length $2$ through $16$ with previous endpoint $\le t-2$, confined to the rolling ring. The proposed label is the byte following that previous endpoint. A sigmoid of $\psi$ times a learned length-bucket weight and $\log(1+L)$ is added to this one logit. The eight independent Spin(4) registers below add $W_s s$ to all logits. The optional 64 KiB readout multiplies the sum by a temperature factor, adds byte biases, then looks up at most eight suffixes with up to four nonnegative masses each, scaled by order. Finally $p=\operatorname{softmax}(z)$. BPB is the mean $-\log_2 p(b_{t+1})$.

Implementation anchors are `v8/vstream.h`, `v8/v85_decode.c`, `v8/compiled.h` and `runs/v8/build/core_v.h`. This is a byte predictor. One decode step emits one byte. Independent 128-target scoring resets all state, including the copy index and previous chunks.

## 2. What the Spin(4) side registers do

Each of eight states $s\in S^3$ is one unit quaternion. The current input byte selects a pair of unit quaternions $(l,r)$, an anchor $u\in S^3$, and a scalar logit $\gamma$. Write $x=Rs=l\,s\,\bar r$, $a=e^\gamma$, and $g=\sigma(\gamma)$. Left and right multiplication preserve length. $(l,r)$ and $(-l,-r)$ encode the same rotation. Treat $s$ as a four-vector, however. $s$ and $-s$ change the sign of its linear readout.

### Proposition 1. The measured gates are reversible in the ideal equations

V8.5 computes
$$ y=\frac{(1-g)x+g u}{\|(1-g)x+g u\|}
=\frac{x+a u}{D},\qquad
D^2=1+2ac+a^2,\qquad c=x^\top u. $$

For $a<1$, the sphere of possible numerators contains the origin in its interior. Each ray intersects its surface at exactly one positive distance. Solving $\|Dy-au\|^2=1$ gives

$$ D=a\,u^\top y+\sqrt{1-a^2+a^2(u^\top y)^2},\qquad s=R^\top(Dy-au). $$

So the map is smooth, one-to-one and onto. At $a=1$ the antipode $x=-u$ makes the ideal expression undefined. For $a>1$ there are directions with two positive intersections, including $y=u$. There is no exact constant reset at any finite $a$ under this formula. In both original models all 2,048 values of $a$ are below one. In this regime the term “reset” describes attraction toward an anchor. It does not establish a literal reset element of a finite transformation semigroup. A many-to-one **readout** or coarse measurement can still implement a discrete reset. Float rounding, the $10^{-12}$ regularizer in the implementation and finite capacity also preclude a promise of exact digital recovery.

### Proposition 2. The actual sensitivity is direction-dependent

Differentiating at fixed input gives $J=(I-yy^\top)R/D$ on $T_s S^3$. Two tangent axes perpendicular to $x$ and $u$ are scaled by $1/D$. The remaining meridional direction has scale $|x^\top y|/D=|1+ac|/D^2$. The limiting collinear case follows by continuity away from $D=0$. Thus

$$ \|J\|_2=D^{-1},\quad
|\det J_{\rm tangent}|=|1+ac|/D^4,\quad
\|J\|_2>1\ \Longleftrightarrow\ c<-a/2. $$

On a register with $a<1$, worst possible expansion is $1/(1-a)$. Multiplying the nominal keeps $1-g$ simply omits the normalization and angular projection. For multiple steps, measure the product of Jacobians, including the projection onto the initial tangent space. A product of individual maxima only gives an upper bound. A small product norm can destroy numerical recoverability despite exact invertibility.

The two trained checkpoints show mostly contraction interspersed with expansion. See `runs/v9/audit/gates.csv` for one-step results and `lags.csv` for end-to-end products from the learned initial state. The latter reports medians across span and head, the effect of flipping the full initial state, and readout RMS before softmax. This last quantity includes common offsets which softmax ignores.

### Alternative A. Carry the conditional mean

Suppose a latent register rotates with probability $1-g_t$ and restarts at $u_t$ with probability $g_t$, independently conditional on the byte sequence. Its conditional mean obeys

$$ m_t=(1-g_t)R_t m_{t-1}+g_t u_t. $$

This stays in the closed unit ball. The product's sensitivity to an initial perturbation is **exactly** $\prod_t(1-g_t)$ in every direction. Its norm can carry disagreement among possible last restart times. The linear logit readout of this mean equals the mean of the logits. Softmax of the mean generally differs from the mean probability.

Writing $\ell_t=1-g_t$, $R_{t:j+1}=R_t\cdots R_{j+1}$, we get

$$m_t=\Big(\prod_{i=1}^t\ell_i\Big)R_{t:1}m_0+
\sum_{j=1}^t g_j\Big(\prod_{i=j+1}^t\ell_i\Big) R_{t:j+1}u_j.$$

This is a mixture over **all suffixes**. The scalar coefficients sum to one even if the rotations do not commute. A whole block has the form $m\mapsto d\,l m\bar r+b$. Block 2 after 1 is $(d_2d_1,l_2l_1,r_2r_1,d_2l_2b_1\bar r_2+b_2)$. Only 13 real coordinates per register are needed for a composable block, and four for online state. To form an endpoint, processing the suffix from newest to oldest may stop with unexamined probability mass $\varepsilon$. Dropping that mass gives vector error at most $\varepsilon$ by the triangle inequality. This property does not apply to the old normalized action.

### Alternative B. A conformal flow with the same parameters

An elementary differential equation on $S^3$ is $\dot x=u-(u^\top x)x$ for unit $u$. Then $c=u^\top x$ satisfies $\dot c=1-c^2$, so $c(\eta)=\tanh(\operatorname{atanh}c(0)+\eta)$ in the interior, with both poles fixed. The perpendicular component keeps its direction. Choose $\sinh\eta=a=e^\gamma$, $C=\sqrt{1+a^2}$, and let $x=Rs$. The exact step is

$$ y=\frac{x+[a+(C-1)c]u}{C+a c}. $$

In homogeneous coordinates this is

$$
\binom{Y}{D}
=\begin{pmatrix}
I+(C-1)uu^\top & au\\
a u^\top & C
\end{pmatrix}
\begin{pmatrix}R&0\\0&1\end{pmatrix}
\binom{s}{1}.
$$

Each factor preserves the quadratic form $\|Y\|^2-D^2$, so $D=\|Y\|>0$ on the future null ray. This gives associative block composition by ordinary matrix multiplication. For tangent $v$, write the transformed perturbation $(w,h)$. It obeys $\|w\|^2-h^2=\|v\|^2$ and $y^\top w=h$. Thus $\|(w-yh)/D\|=\|v\|/D$. The exact finite-angle identity for two normalized states is $\|y-y'\|^2=\|s-s'\|^2/(DD')$, from preservation of the bilinear form. All tangent singular values coincide. The log gain of a whole history is exactly $-\sum_t\log D_t$. A conformal map can expand. Very long block products need rescaling and conditioning checks.

For stable training evaluate $C-1=a^2/(C+1)$ and normalize $Y$. If $b=a+(C-1)c$, $w$ is the incoming adjoint through this last normalization and $h=w^\top u$, gradients are $w+(C-1)hu$ for $x$, $bw+(C-1)hx$ for $u$, and $h(a+a^2 c/C)$ for $\gamma$. See `v9/laws.h`. Both alternatives have identical learned degrees and the same initial random draws as the original law. No performance advantage follows just from the group structure.

### Precedents and limits of attribution

Quaternion recurrent networks have precedent in [Parcollet et al.](https://arxiv.org/abs/1806.04418). [Martin and Cundy](https://arxiv.org/abs/1709.04057) describe parallelization of linear recurrences. The geometry of sphere flows and Möbius actions appears in [The Kuramoto model on a sphere](https://arxiv.org/abs/1907.07150). Related approaches include [Riccati state space models](https://arxiv.org/abs/2609.35441) for composable nonlinear updates and [non-commutative Lie-algebraic state-space models](https://arxiv.org/abs/2610.00329). These are scope checks. They establish substantial prior art. The proofs here are derived for the local model. They do not establish external priority.
