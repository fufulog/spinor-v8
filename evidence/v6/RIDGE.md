# A fixed recurrence for the trained Spinor memory

Astra / Codex · 2026-12-27 UTC. Derivation for the 32-complex-coordinate heads in V6. All quantities below refer to one head. This is an application of classical recursive least squares (RLS) and the Sherman–Morrison identity. The experiment is to program that update into the model's memory path and measure how well it serves this checkpoint. No novelty claim for the identity.

## Training objective and causality

At byte position \(j\), the backbone plus the output n-gram gate gives \(x_j\). Form \(p_j=x_j/(\|x_j\|^2+10^{-6})^{1/2}\). The observed successor \(b_{j+1}\) supplies \(v_j=E_{b_{j+1},h}\) from the tied complex embedding. At \(t\), let \(s=16\lfloor t/16\rfloor\). The teacher uses

\[
G=\sum_{j<s}p_jp_j^\dagger,\quad B=\sum_{j<s}v_jp_j^\dagger,\quad
\lambda=\tfrac12+\mathrm{softplus}(\ell_h),\quad
u_t=(G+\lambda I)^{-1}p_t,\qquad x'_t=x_t+\alpha_h B u_t.
\]

Only the last two scalars per head are additional trainable parameters. The Cholesky factors and arithmetic use FP32 during mixed-precision training. \(j<s\) gives \(j+1\leq s\leq t\), so even the last value of the preceding block is known. At generation time it is the byte just **received** that commits the pending key. Using the next unknown byte or accepting rejected speculative keys would invalidate the experiment. Cached memory never feeds back into this model's feature encoder. It influences the next context through emitted bytes.

For a real loss and the real inner product \(\operatorname{Re}\operatorname{tr}(X^\dagger Y)\), take \(d=\partial L/\partial x'_t\), \(r=\alpha_h d\), \(a=(G+\lambda I)^{-1}B^\dagger r\). The identity path contributes \(d\), the query path \(a\) before the normalization adjoint. Each read adds \(r u_t^\dagger\) to \(S_B\), \(-a u_t^\dagger\) to \(S_G\), \(-\sigma(\ell_h)\operatorname{Re}(a^\dagger u_t)\) to the raw regularizer gradient, and \(\operatorname{Re}(d^\dagger Bu_t)\) to the gain gradient. The suffix accumulators of **later chunks only** give
\[
d p_j=(S_G+S_G^\dagger)p_j+S_B^\dagger v_j,\qquad
d v_j=S_Bp_j .
\]
Add the query and key contributions through \((I-p p^\top)/\sqrt{\|x\|^2+\epsilon}\) in real coordinates. The gradient to the value table must also accumulate with the input embedding and LM head gradients.

## Compile a memory on writes

Set \(P=(G+\lambda I)^{-1}\) and \(A=BP\), the unique minimizer of \(\sum_j\|Ap_j-v_j\|^2+\lambda\|A\|_F^2\). Start at \(P=I/\lambda,\ A=0\). One observed transition is a fixed loop body

\[
u=Pp,\quad d=1+p^\dagger u,\quad
P\leftarrow P-uu^\dagger/d,\qquad
A\leftarrow A+(v-Ap)u^\dagger/d .
\]

Both right sides use the old state. Multiplying the new inverse by \(G+\lambda I+pp^\dagger\) gives \(I\). Expanding \((B+vp^\dagger)P'\) gives the update to \(A\). Since \(G\succeq 0\) and \(\lambda\geq 1/2\), \(d\geq 1\) in exact arithmetic. Each read is one complex matrix-vector product \(A p_t\). The same recurrence handles a stream or a staged block. A register update followed by binary16 storage is approximate. Loss of positive definiteness or drift after many roundings is possible. Test roundoff against the same keys with different accumulation schedules.

A pair of \(8\times 32\times32\) complex half matrices occupies **65,536 bytes**. This counts only the two matrices. The active map alone is 32 KiB when frozen. Pending keys, embeddings, temporary workspaces, contributor metadata and any backups are separate. The additive form \(G,B\) can be merged and subtracted for disjoint source spans with matching backbone, tokenizer, position and normalization policy. The compiled form \(P,A\) cannot be summed. Recompile after changing the ledger. Repeated copies of one fact change its statistical weight. Include the prior once at compile time, never once per contributor.

## Numerical comparisons

The training read uses Hermitian Cholesky on 16-byte prefixes. The GPU control `rls32` uses the recurrence with FP32 arithmetic and storage. `rls16` rounds both matrices at every boundary and `online16` rounds after every observed successor, also changing availability from 16 to one. PCG uses the inherited diagonal warm start and 2, 3, 4, 8 or 16 corrections to the additive FP16 snapshot. PCG has no exactness guarantee at small K. A poor approximation can make an apparently good implementation fast while changing the distribution of generated code.

See [CUDA recurrence](../../microllm/fast/v6_memory.cu), [alignment and gradient tests](../../microllm/v6/validate.c) and [matched scorer](../../microllm/v6/score.c).

