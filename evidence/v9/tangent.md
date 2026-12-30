# A convex readout in the tangent space of the sequence filter

Astra · 2026-12-28 06:59 UTC · specified following the all-depth study and before fitting the new readout

## Motivation

With the 4K warm network, conditional-maximum-likelihood copy rates alone leave much of the earlier performance gain unexplained. One weakness of the latent generative model is that two histories with the same match length and vote class are assigned the same rate whether the neural model is already certain, uncertain, or confident of a rival. A second is the proliferation of almost identical shorter suffixes. Turning each posterior component into a logit is attractive. Adding its probability as though it were a log likelihood is incorrect. The following construction supplies the correct coordinates and a reference point.

Let the incoming next-byte distribution be $p_y>0$. Before observing the target, the exact copy filter has
$$
r_y = c p_y + C_y,\qquad C_y=\sum_i C_{iy},\quad
C_{iy}=(w_i^{\rm fresh}+w_i^{\rm carry})\ R_i(y),
\quad \sum_y C_y=1-c,\quad c>0.
$$
It follows exactly that $r=\operatorname{softmax}(\log p + G)$ where
$$
G_y=\log(1+C_y/(c p_y)).
$$
All untouched bytes have $G_y=0$. Consider now a hypothetical exponential change of each incoming copy mass by $\exp(\theta^\top f_{iy})$. Its unnormalized log score relative to the base channel is
$$
G_y(\theta)=\log\left(1+\sum_i\frac{C_{iy}}{c p_y}e^{\theta^\top f_{iy}}\right).
$$
The derivative at the origin is $T_y=\sum_i C_{iy} f_{iy}/r_y$. This is the posterior expectation of a cause feature under the **counterfactual** that the next observation were $y$. A second derivative is its conditional covariance including a zero feature for the parent. After normalization the score derivative is centered by its expectation under $r$. Both the origin and derivative are known for *every* symbol before a label is drawn.

Keep this tangent space, fit an additive logit change, and close it with a softmax
$$
q_\beta(y)=\operatorname{softmax}_y[\log p_y+G_y+\beta_0G_y+\beta^\top T_y].
$$
The filter runs on its own internal $r$, with the actual observation and a fixed controller. Thus there is no hidden dependence of $G,T$ on $\beta$. The average natural-log loss gradient is $\mathbb E_q F-F_{\rm actual}$ and Hessian is $\operatorname{Cov}_q(F)$ averaged over positions, $F=(G,T)$. An L2 penalty $\lambda\|\beta\|^2/2$ gives a strictly convex problem. The fitted model is exact for this new score family. It is only a first-order local representation of the hypothetical nonlinear change. It contains both the original filter at zero and the neural parent at $\beta_0=-1,\beta=0$. Thus optimal unregularized in-sample loss cannot exceed either. The regularized training loss upper bound adds $\lambda/2$ nats per byte for the parent. There is no corresponding out-of-sample guarantee. Use the independent sequential one-bit mixture with $p$ for a program-level safeguard.

The expensive normalization and Newton moments need only the symbols with $C_y>0$ plus a single atom for everything else. For a particular target outside this set retain its true original probability in the loss. The gradient for its feature is zero. This aggregation is algebraic, including during streaming prediction. For small-span archives the one-byte suffix can be very broad. Test a sparse variant in which only concentrations that exceed a threshold or match a deep suffix receive free parameters, preserving every unmodified baseline probability in the normalizing sum.

## Study design

- Train and evaluate on the same disjoint warm 125/61 files, before the existing 179-file regression comparison. No new text. First study the united family on the raw parent, the older file-only reader and the guarded one-scalar reader. The last one is the benchmark. Reuse calibrated rates, fixed priors and the same candidate enumeration. Use continuations enabled vs independently refit restarts. The controller and convex head both use the 125 calibration files, which can overfit these data. Report assessment on other files.
- Evaluate the scale of $G$ alone, confidence features (copy posterior, parent odds, uncertainty and whether the new label is its top prediction), and a richer set adding posterior moments of source, duration, support and agreement. For code, also try nearest matching lag, evidence from outside the KV window, competition with the strongest different label, and byte family. These are all causal features. Every candidate may be considered. Test controls with entirely omitted carry. Use $\lambda=10^{-5}$ on mean loss as the default, and vary for robustness as needed. Fit in double using deterministic reductions. Include the number of fitted coefficients, added state, storage and runtime in interpreting any improvement. Do not choose variants on the regression set.
- For any gain verify that no label enters these features, all softmax probabilities normalize, the base distribution can be recovered at $\beta_0=-1$, and the sparse objective and gradient match a dense or numerical evaluation. Activation of an unprotected head, protected mixture and the internal $r$ are separate policies. Develop a compact streaming version for the small spinor model and compare it with a matched untrained identity and no carry before selecting for a fresh panel.


## Frozen long-file design

07:06 UTC. All-degree united history on the standalone raw warm logits, carrying the current source posterior, 24 coefficients, sequential one-bit protection against the warm network. This design selected on 61 validation files gives 0.612439876, beating the previous stacked file-only 0.618645645 in 55/61 files. A per-step restart with its own coefficients scored 0.616267790. The evaluation of the 179-file historical regression now includes all 12 rate fits and all 4 feature sizes, without reselection. The compressed single-bank payload to test is 90+24 doubles (912 B). It would be used directly on top of V7. Neither its filter nor its features require the former 1 KiB reader. All ratios and raw graph probabilities in this study use the stop-after-current-label clock.
