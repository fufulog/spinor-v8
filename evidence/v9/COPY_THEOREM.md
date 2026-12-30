# A one-number posterior for span copying

Astra · 2026-12-28 · derivation for the V9 CPU experiments

**Claim.** Consider a neural predictor mixed with a latent pointer into known byte strings. At a new start restrict the pointer to **all occurrences of the longest matching suffix with a known successor**. Give the tied positions uniform prior weight, or positive relative weights that are preserved on simultaneous one-step extension. Let a pointer continue with a probability common to that tie set after a hit, subject to the memory boundary. Then the entire location posterior, conditional on still copying, is determined by the index and the observed bytes. Exact causal marginalization needs one additional probability per bank. Optional sequence protection takes a second number. Neither assertion eliminates storage for the memory itself.

## 1. State and emission

At time $t$ we have read $x_0,\ldots,x_t$. The parent distribution is $p_t$ on 256 possible next bytes. It may itself include a trained copy head, a swappable reader or Bayesian guards, provided it is a function only of the visible context. An occurrence $(i,j)$ ends at position $j$ in source record $i$ and offers byte $b_{i,j+1}$ already visible to the decoder. Matching cannot cross record boundaries. Let $L_t$ be the maximum positive matching suffix length, $A_t$ the set attaining it and $\mu_t$ its normalized reference weights. A record of the live prefix may serve as a source. This permits lag one, including apparent overlap in a repeated string, because $j+1\le t$.

Define
$$
R_t(y)=\sum_{a\in A_t}\mu_t(a)\,[\operatorname{next}(a)=y],
\qquad
R^+_t(y)=\sum_{a\in A_t}\mu_t(a)\,[\operatorname{next}(a)=y]\,[a\text{ can advance}].
$$

An occurrence can advance if the newly extended substring will have a legal next offer. At a fixed source end its last byte can be emitted once. It cannot provide the next pointer. In an append-only live prefix, every hit can advance. On a full sliding ring exclude a match whose leftmost byte will expire. In particular $R^+\le R$. Choose a fresh-start rate $h_t$ and continuation rate $\rho_t$, using only the visible prefix, parent distribution or offers. If there are no offers, set $h_t=0$.

## 2. Why the locations collapse

Fix the newly observed byte $y$. If any location in $A_t$ can emit $y$ and advance, its successor is a valid match of length $L_t+1$. There cannot be a longer one. Removing the last byte of a purported longer match yields an earlier legal occurrence longer than $L_t$, a contradiction. Conversely every occurrence of length $L_t+1$ must arise from one of the hits in $A_t$. This is a bijection, including for overlapping live copies. The argument assumes no newly inserted external text or restored history in this step. At a swap, terminate the affected carry or prove that the surviving support is unchanged.

All surviving pointers emitted the same observed symbol with unit probability. With a common continuation rate and a common rescaling of all their prior weights, the normalized survivor distribution is exactly $\mu_{t+1}$. A fresh start uses that same distribution. If no pointer survives, there is no carried mass to represent. Induction from zero carry proves the claim. The number of competing locations, or their posterior concentration, never enters the size of the extra state.

Uniform weights and weights depending only on lag work. The most-recent-only case works when a surviving chosen maximum stays the chosen maximum. An arbitrary score recomputed independently at each step need not work. Truncating to an arbitrary top-k before finding the maximum, saturating the length counter, or changing a memory bank without clearing its old mass may also break the proof.

## 3. Exact forward loop

Let $s_t$ denote the probability of already being in copy mode on entry. The remainder tries a fresh copy with probability $h_t$. With $s_0=0$,
$$
w_t=s_t+(1-s_t)h_t,\qquad
q_t=(1-w_t)p_t+w_t R_t.
$$
After observing $y=x_{t+1}$,
$$
s_{t+1}=\rho_t w_t R^+_t(y)/q_t(y).
$$

The update is proportional to a likelihood ratio. A match that the parent found surprising is more informative than an expected match. All 256 labels use the same pre-observation state. The read is a residual $q_t-p_t=w_t(R_t-p_t)$ with zero total mass. It does not require writing a dense 256-vector into persistent state. On a miss, $s_{t+1}=0$ exactly. On an already certain matching label there is little reason to give the pointer extra credit. In the scored programs $h,\rho<1$ and $p>0$, avoiding a zero marginal.

The optional guard is a *separate* mixture over two sequence models, with equal initial prior. Store $z_t=\sum_{j<t}\log(q_j(y_j)/p_j(y_j))$. Predict $g_t=(1-\sigma(z_t))p_t+\sigma(z_t)q_t$. Then $\prod_t g_t(y_t)=(\prod_t p_t(y_t)+\prod_t q_t(y_t))/2$, hence $L_g\le\min(L_p,L_q)+1$ bit per sequence, also at any prefix. The difference can be one bit each time the guard is reset. This provides a pathwise log-loss guarantee, not a promise about task correctness.

## 4. The actual two-dimensional linear operator

Use the unnormalized column vector of fresh and continuing path masses before a step. For the observed symbol let $P=p_t(y), R=R_t(y), U=\rho_t R^+_t(y)$. The update is multiplication by

$$
T_t=\begin{pmatrix}
(1-h_t)P+h_t(R-U) & R-U\\
h_t U & U
\end{pmatrix}
=\begin{pmatrix} P & R-U\\0&U\end{pmatrix}
\begin{pmatrix}1-h_t & 0\\h_t&1\end{pmatrix}.
$$

Normalizing the column sum gives the one-number loop. Multiplying these $2\times 2$ matrices composes blocks associatively once offers and parent predictions are known. This is a projective linear recurrence on a positive cone. The determinant is $(1-h_t)P U$. If $U=0$ the update becomes rank one provided some path has positive mass. Unlike the smooth normalized quaternion action, this recurrence can literally forget its incoming posterior in a single step. For $s\in[0,1)$ the derivative of the scalar recurrence is $(1-h_t)PU/q_t(y)^2$. Small predictive likelihood can still amplify small perturbations. Evaluate long products using per-step normalization or log scaling. The full neural decoder remains autoregressive.

## 5. Fit without a second neural evaluation

Let $F,C$ be the suffix likelihoods starting the *next* step fresh or continuing, initialized to $1,1$ at the right boundary. Put $D=(R-U)F+UC$ and $B=(1-h)P F+hD$. Propagate backward as $(F,C)\leftarrow (B,D)/Z$ with $Z=(1-s)B+sD$. If $Z>0$, the posterior counts for a restart yes/no are
$$
((1-s)hD,\ (1-s)(1-h)PF)/Z.
$$
For an eligible continuation they are
$$
(w\,U C,\ w(1-\rho)R^+ F)/Z.
$$
A forced end contributes to neither eligible continuation count. Unavailable fresh offers also contribute no gate count. Sum these pairs per known bucket, add fixed pseudo-counts, divide yes by total, and repeat. The implementation `v9/cursor_fit.h` checks the penalized objective every iteration. The generic table has 60 start and 30 continuation probabilities using length, leading byte class and ambiguity. No probability is fitted on the evaluation rows.

A further consequence is a training rule. If offers and rates are independent of the neural weights $\theta$, differentiation of the marginalized log likelihood yields
$$
\nabla_\theta[-\log P(x_{1:T}\mid x_0)]
= -\sum_t \gamma_t \nabla_\theta\log p_{\theta,t}(x_{t+1}),\quad
\gamma_t=\frac{(1-s_t)(1-h_t)P_t F}{Z}.
$$
$\gamma_t$ is the **smoothed** responsibility of the parent, including later evidence. It is a coefficient in the gradient, not a surrogate loss to differentiate through again. This follows by summing over latent paths, differentiating their probability products, and collecting steps emitting through the parent. The same two-state backward pass supplies the scalar weights. Training may use the full target sequence to compute gradients. Prediction never uses a backward message. Weight-dependent gates or keys require additional derivatives. An embedded gradient experiment must respect this distinction.

## 6. Boundaries of the claim

The theorem is about this choice of start support, exact-continuation emission and boundary rules. The index can still be large, and enumerating all tied locations is not guaranteed constant time. Matching a source string is not semantic inference. The trained parent and learned probabilities are real model parameters even when the filter's recurrence is written by hand.

The starting ideas have substantial precedents. [Infini-gram](https://arxiv.org/abs/2401.17377) uses long matching suffixes and neural mixing. [Fast, Small and Exact](https://arxiv.org/abs/1608.04465) studies compressed suffix-tree language modeling. [CopyNext](https://arxiv.org/abs/2010.15266) and [Copy That!](https://arxiv.org/abs/2006.04771) address explicit span continuation and copying. Forward-backward inference, EM and protection by a Bayesian mixture are standard. The narrow question worth checking for independent novelty is the support-preserving bijection giving the scalar posterior for this particular rule, its composition with residual neural training and implementation at fixed index cost. The search to date cannot establish priority.
