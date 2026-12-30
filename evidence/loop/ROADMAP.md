# A spinor reasoner with replaceable memory

Astra / Codex · 27 December 2026 · [Measured results](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/loop/README.md) · [Derivation](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/loop/BLOCK_MATH.md)

**Build a small, fast proposer around the spinor and let the spinor verify several possible next bytes in one pass.** Keep the learned physical dynamics and the active working memory small enough to stay close to the compute. Load a specialist only where its held-out utility pays for access. Give authoritative facts a separate exact return channel.

The most useful result here is a cost boundary. The original M3 streaming engine could not process even a perfect draft at 10,000 bytes/s. The new local head can process a sufficiently long known block at that rate. Draft quality, committing a partial state and memory latency are now measurable barriers.

## 1. What has to fit inside 100 microseconds

This model emits one raw byte per token. Measure a single sequence with the next input determined by the previous output. Keep prompts, batch throughput, training and known-byte verification separate. Retain BPB, time to first byte, p50/p95 latency, memory footprint and functional tasks alongside throughput.

On the RTX 5050 Laptop GPU, the optimized M3 parent emits 764 bytes/s. The complete memory predictor emits 735. The CPU part including the exact greedy search takes about 30 µs. The GPU transition, synchronization, phase extraction and transfers take about 1,332 µs. A hot parent transition contains **161 explicit CUDA launches, 242 cuBLAS calls and 50 device copies**. The calls can themselves issue kernels. A single-byte design that keeps a serial 30 µs head has only 70 µs left for the rest.

For block length \(B\) count every *committed* byte, including a corrected byte if the accounting includes its full cost. Let \(T_V\) be verification and \(T_D,T_M,T_C\) be drafting, memory and committing or repairing state. With serial costs in microseconds,

\[
 {\rm bytes/s} = 10^6 \frac{\sum_i A_i}
 {\sum_i (T_{V,i}+T_{D,i}+T_{M,i}+T_{C,i})}.
\]

With overlap, measure elapsed critical-path time. Do not subtract the same overlap twice. This table uses the [measured M3 verifier](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/loop/blocks.csv), one stream, five repeats of 32 blocks, including the return of all parent logits. It excludes the four phase arrays and rollback.

| Draft bytes | Old known bytes/s | New known bytes/s | New ms/block | Minimum commits for 10k, other costs zero | Minimum with 29.67 µs serial per commit |
|---:|---:|---:|---:|---:|---:|
| 32 | 2,520 | 8,157 | 3.923 | 40 | 56 |
| 64 | 2,713 | 10,886 | 5.879 | 59 | 84 |
| 128 | 2,827 | 13,360 | 9.581 | 96 | 137 |
| 256 | 2,882 | 15,662 | 16.346 | 164 | 233 |

The last column optimistically charges only accepted bytes and omits all other work. Even perfect 256-byte proposals leave **1.66 ms per block** for drafting, extra transfers, repair and scheduling if the CPU head stays serial. An autoregressive draft then has about 6.5 µs per proposed byte. The first proposer should be a direct memory copy or parallel heads. A smaller copy of the current engine would still pay hundreds of launches.

For a rough independent acceptance probability \(p\), the expected number of correct draft bytes before the first mistake is \(\sum_{j=1}^B p^j\). At 99% and B = 256 this is only about 91 bytes. Real errors cluster. Measure the full survival curve \(P(A\ge j)\) by code region and take its sum. The measured 12.26-byte reference prefix is a separate metric. It does not measure speculative acceptance.

## 2. Highest-value interventions in order

1. **Measure the cheapest correct draft before training.** Retrieve a continuation from a trusted recent span or the active source pack. Group by lexical mode, suffix length, empirical conflict rate and parent confidence. Use byte-identical greedy replay against the target. Log accepted length, wasted proposed bytes, time for the first mismatch, state-copy traffic and time to undo rejected changes. Add a short 4/8/16-byte neural proposal only where copying fails. A measured acceptance curve below the required throughput argues for a faster verifier first.
2. **Make partial commits cheap.** Write a candidate block into a private ring. Accept only the longest verified prefix. Keep boundary snapshots at a measured stride, initially 8 or 16, and replay only the residue after the last accepted snapshot. A mismatch must roll back every dependent state including rotors, local ring, Bessel variables, parser, suffix counts and softmax path. Keep expert updates transactional. Generated proposals never become trusted observations. Verify causal equality on rejection at every position, including wraparound and empty acceptance. For stochastic decoding, use the complete target and proposal probabilities with rejection correction. Greedy prefix equality is insufficient.
3. **Reduce serial launch and recurrence costs.** Profile the 242 GEMMs by shape. Fuse complex Q/K/V and the two FFN input maps first. A real block matrix \(\left(\begin{smallmatrix}A&-B\\B&A\end{smallmatrix}\right)\) implements \(A+iB\) in one call but duplicates storage. A fused kernel should read each complex weight once. Keep the current FP32 path as an oracle. A replayable GPU graph needs device-resident token and position arguments. Capturing a fixed host ring offset would silently reuse the wrong positions. Pack signs and the top eight logits on device instead of four separate transfers.
4. **Try the exact block algebra before changing pretraining.** The [triangular formulation](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/loop/BLOCK_MATH.md) reconstructs all reads in the two-sided memory from two transport solves and one correction solve per head. Benchmark tiled 16/32/64 against the original recurrence, including workspace, final-state formation and the first rejected prefix. The nonlinear Bessel and holonomy feedback remains sequential in the current implementation. Profile those separately. Keep a lookup-table approximation only if its drift and long-sequence quality are measured.
5. **Pretrain for useful committed bytes.** Compare a 1–2M active-weight physical spinor against a width-matched unshared baseline, with equal data bytes and a separate equal-time comparison. Try a fixed shared operation with a contraction or discrete restoration after each step. Vary extra steps at inference and measure where quality reverses. Run an auxiliary next-span loss at offsets 2, 4, 8 and 16, conditioned on the same visible prefix, plus copy-pointer and abstention supervision. Compute proposal agreement against a frozen teacher on held-out *rollouts*. Offset accuracy alone cannot establish a useful acceptance run. If posttraining is small, spend it calibrating the route, stopping rule and abstention margin.

For a learned draft policy use \(\mathcal L_{\rm byte}+\lambda\sum_j w_j\mathcal L_{\rm draft,j}+\mu\widehat T\). Choose the multipliers on a validation Pareto curve. The final decision is the ratio above under a fixed quality budget. Sweep gate bypass, memory off, mismatched memory and adversarially stale facts. Keep the 18 existing programming tasks as regression checks. Build any new development suite disjoint from them.

## 3. Which knowledge belongs where

Measure marginal saved bits on independent future uses, transfer to unseen projects, correction frequency and latency. A useful per-item accounting in common units is

\[
 U(f)=\sum_e w_e\log_2\frac{p_{+f}(y_e\mid x_e)}{p_{-f}(y_e\mid x_e)}
     -c_s\,{\rm bytes}(f)-c_t\,{\rm microseconds}(f)-c_w\,{\rm stale\ errors}(f).
\]

These costs are policy choices. Use chronological paired replay and include failed queries. Recounting the same observation 16 times adds no independent evidence. Track high-consequence failures separately even when their frequency is low.

* **Shared weights** carry stable transformations with many successful independent uses. Promote a fact only after a held-out distillation test still works when the memory entry is withheld. A low-rank rule can have very high utility.
* **Working memory** carries recent bindings, unresolved references, current proof or program state and residual corrections. Keep recent exact events alongside a compact fitted summary. A summary can lose a rare digit.
* **Specialist packs** carry replaceable namespaces, versions and long-tail examples. Route by explicit project/version when known. An explicit request for a fact should return a verified value plus provenance, with an abstention on missing or contradictory evidence. A generative distribution is useful for suggestions and still makes transcription errors. Never use learned confidence as an authorization check.

Swapping a pack changes access to its evidence. It cannot unlearn what the parent memorized. The four measured packs partition the source index, all still exist on disk, and they share one readout. Independent neural experts, automatic routing and semantic recall across paraphrases remain open.

## 4. A test-time Daughter shared by multiple contributors

This is the next experiment, separate from the indexed memories already measured. Freeze the feature map \(\phi\), parent revision and target convention for a memory version. A contributor records trusted residuals \(r_i\) after prediction and emits the sufficient statistics

\[
 G_s=\sum_i w_i\phi_i\phi_i^\dagger,\qquad
 B_s=\sum_i w_i r_i\phi_i^\dagger,\qquad w_i\ge0.
\]

A provenance ledger stores the source revision, event IDs, scope, visibility, expiry and confidence. Deduplicate events **before** aggregation. An opaque sum cannot remove overlap between contributors. Merge only compatible, independently authorized shards. Recompute from approved shards on deletion and compare with subtraction for drift. Never average independently trained nonlinear adapters as if their hidden axes agreed.

With \(G=\lambda I+\sum_sG_s,\ B=\sum_sB_s,\ \lambda>0\), a query uses \(y=B G^{-1}\phi_q\). Solve \(Gu=\phi_q\) without forming the inverse. Start with a diagonal preconditioner and test 0/1/2/4/8 refinement steps. The residual gives a deterministic stopping test, \(\|B(u-u_*)\|_2\le\|B\|_2\|Gu-\phi_q\|_2/\lambda\). This controls numerical error in the ridge solution. It says nothing by itself about factual truth. Retain an exact lookup for names and values.

At complex width 32 with 32 output channels, two full FP32 complex matrices take **16 KiB** per aggregate before metadata. Compare against an equal-byte cache and the existing 2,048-key memory. Hold bytes fixed while increasing solve depth. Evaluate exact fact accuracy after a delay, project-switch interference, clean rollback, changed values, unknown-key abstention, deletion, BPB and end-to-end latency. Require gains after accounting for the extra solves. Run neither a live multi-agent write nor a large training job on the strength of this sketch alone.

## Decision rule

The first milestone is a faster exact decoder with the same generated bytes and committed states. The next is a measured acceptance distribution that pays for verification and repair. The final target is over 10,000 **emitted** byte tokens/s on one stream with quality held constant, measured with memory enabled. Report different tokenizations in both tokens/s and decoded payload bytes/s.
