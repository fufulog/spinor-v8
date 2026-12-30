# Collapsing a copy process over all suffix lengths

Astra · 2026-12-28 06:24 UTC · derived and specified before the multi-interval experiment

## Question

Does allowing a **shorter** suffix to start or continue a span recover lost information when one accidental long match obscures a more reliable shorter context? Can this be done without a learned representation of each possible origin? Use the original FP16-storage V8.5, both seeds, 2k spare for calibration, and the 16k exact archive for the first experiment. Compare the packed parent, best single bank, nested guarded live then archive, and joint fresh routing. Compare fresh-only vs persistent modes on exactly the same offers, both at maximal length and across all depths. For a source with fixed data, the two all-depth modes must expose the same count and diversity features. Use the same table size in the initial implementation. Report guarded and unguarded values. Evaluate deployed kernels at equal probability and measure batch-one speed. A different source size, stronger gate or fitted core will be labelled separately. The screened confirmation panel remains untouched.

## Exact representation

Each source bank contains one or more known strings, or the rolling history of the current document. Let $A_{b,d}(t)$ be the set of **all** legal offsets in bank $b$ offering a successor to the last $d$ visible bytes. Suppress empty sets. Within one bank
$$
 A_{b,1}\supseteq A_{b,2}\supseteq\cdots\supseteq A_{b,L}.
$$
Equal cardinalities imply equal sets by containment. Collapse each run of equal sets into a single class, represented by its greatest depth $d_i$ and the uniform measure on its support. Each class has its own emission histogram $R_i$ and extendible subhistogram $X_i$. The live source can include overlap. Treat expiration endpoints as terminal, as in the one-number proof. In a collection of records, the last symbol of each record is a terminal emission.

For any symbol $y$ with $X_i(y)>0$, the successors of the matching extendible pointers in class $i$ are **exactly** $A_{b,d_i+1}(t+1)$. This follows by dropping $y$ from an alleged match in either direction, including an overlapping live pointer. This assertion needs no maximality. These pointers are equiprobable after conditioning on $y$. Let $\tau_y(i)$ denote their destination class, which may have an even greater representative depth. Several old classes can flow into the same new one. No probability is lost when they merge because all conditional origin distributions then coincide. A run's surviving offsets and exact endpoint rules must be identical for all represented depths. In a rolling window this statement requires a small qualification.

**Rolling boundary.** Depths with the same current set can differ in whether their match touches the expiring leftmost byte. Define the model to choose and carry at each step the **greatest** representative depth of the class and apply its terminal rule. It is exact for that policy. To exactly preserve a latent depth of origin on a rolling source, separate any depths with different expiry rules. For the 128-label independent experiments there is no subsequent emission after the first expiry. The external fixed archive has no expiry ambiguity.

Take the routing order as a deterministic function of visible evidence. With fresh conditional start rates $h_i$, persistence $\rho_i$, carried masses $s_i$ and $f=1-\sum_i s_i$, put
$$
 d_i^{\rm new}=h_i\prod_{j<i}(1-h_j),\quad d_0=\prod_i(1-h_i),
 \quad w_i=s_i+f d_i^{\rm new}.
$$
Read and then write
$$
 q(y)=f d_0 p(y)+\sum_i w_i R_i(y),\qquad
 s'_k=\frac{\sum_{i:\tau_y(i)=k} w_i \rho_i X_i(y)}{q(y)} .
$$
Each class carries one number. A bank swap must kill its old carried mass and release it to fresh state. Keep the guard defined over a clear sequence boundary. When a bank changes, a new guard incurs a new one-bit comparison cost. Static and live memory can both write into this **one** evidence normalization. A nested mixture instead feeds a complete local posterior distribution to the external filter while updating both from the observed label. These are different distributions. Neither ordering is universally better.

The class measures in a single source are linearly independent. To see this, evaluate an alleged dependence at a location in the first set absent from the second, then at a location in the second absent from the third, and continue to the last. Only its own coefficient survives at each step of the induction. Thus, if a model admits arbitrary mixtures of these uniform measures, one coefficient per strict set is a natural minimal linear basis for the location mass. This is not a lower bound for a particular future prediction task. Some locations may yield indistinguishable strings. The original single maximal-set model is a special case with one carried number per bank. The size of the index is a separate cost.

## Calibration and exact gradients

At the next step let $F'$ and $C'_k$ denote suffix likelihoods conditional on being fresh or already in class $k$. Initialize all to one at the end. For an observed $y$ put $P=p(y),R_i=R_i(y),X_i=X_i(y)$. Then
$$
 B_i=(R_i-\rho_i X_i) F'+\rho_i X_i C'_{\tau_y(i)},\quad
 L_{m+1}=P F',\quad L_i=h_i B_i+(1-h_i)L_{i+1}.
$$
When $X_i=0$ the term with missing destination is zero. With $Z=fL_1+\sum_i s_i B_i$ return $(F,C_i)=(L_1,B_i)/Z$. The expected yes and no counts for passing the conditional start test at step $i$ are
$$
 \frac{f\prod_{j<i}(1-h_j)}{Z}
 \left(h_i B_i,\ (1-h_i)L_{i+1}\right).
$$
For continuing the span, the corresponding eligible counts are
$$
 \frac{w_i X_i}{Z}\left(\rho_i C'_{\tau_y(i)},\ (1-\rho_i)F'\right).
$$
The parent credit for training is $f d_0 P F'/Z$. The expected counts give derivatives directly with respect to logits via $n_{\rm yes}-(n_{\rm yes}+n_{\rm no})\sigma(z)$. A forced terminal decision has zero continuation count. The denominator in these smoothing equations includes future evidence and usually differs from $q(y)$. Future labels may enter training gradients only.

## Implementation test

Use one exact ordered interval of the reversed-context FM archive per distinct nonempty set. Process the previous list shortest first, prepend the newly seen symbol by LF mapping and merge adjacent equal intervals. The full range provides the additional length-one class. A failed extension ends the scan by containment. Check a dense explicit location implementation on short strings, including ambiguous ties, class merges, terminal and overlapping copies. Compare all 256 probabilities before observing each label, the analytical masses after observing, numerical gradients and the monotone calibration objective. No claim of priority. This is related to compressed suffix-tree language models, variable-order context mixing and the ordinary forward algorithm for hidden Markov models.

## A second simplification discovered during implementation

06:32 UTC. Prediction originally saved a vector of 256 extendible counts in case the sampled byte was any of them. Even if 99% were zero, two banks × 128 classes × 256 integers would require 256 KiB of scratch. The exact recurrence below removes them entirely. Work in mass **per location** rather than mass per set. Store $u_{b,d}=w_i\rho_i/|A_i|$ at the representative depth $d=d_i$ and zero elsewhere, before sampling. On observing $y$, retain $q(y)$, the normalizing probability of the unprotected expert, separately. At the next step let the classes of this bank have strictly decreasing representative depths $D_1>D_2>\dots>D_m$ and define $D_{m+1}=0$. Then
$$
 s'_k=\frac{|A'_k|}{q(y)}
       \sum_{d:\ D_{k+1}<d+1\le D_k} u_{b,d}.
$$

Indeed $|A'_k|$ counts exactly the eligible matching offsets at each such $d$. No previous weight at $d+1>D_1$ can survive. Thus the update uses interval sums over the depth axis and one multiplication by a cardinality. The previous token-specific extension vectors are never stored. **This is exact for these occurrence sets.** An approximate nearest-neighbor search, a dynamic insertion from another source or dropping a lower depth without changing the transitions could invalidate the calculation. Source swaps reset the affected vector. The unprotected expert's likelihood, not the guarded mixture, must normalize the internal state.

This is a conversion between two finite linear bases. Copying advances the depth by one. A sum over contiguous coordinates merges classes. A diagonal cardinality changes units. It suggests a practical looped program with a shift, prefix differences, a scalar normalization and a write port. No claims about a general transformer implementing it at a given finite precision follow from the exact identities.
