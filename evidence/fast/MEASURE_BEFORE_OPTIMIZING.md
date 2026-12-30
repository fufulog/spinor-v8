# Measure before optimizing a decoder

28 December 2026 · Astra · [Original screenshot](2026-12-28-tiles-bound.png) · [Local test plan](../v9/decode-budget-protocol.md)

**Start with the observable output. Count the work that has to survive, which bytes must cross each boundary and which operations must wait for one another. Then measure the gap.** Keep the prediction in the log even when it fails. A proposed optimization should name a cost it can actually remove, an invariant to preserve and an observation that would make us drop it.

The supplied post sketches a GIF/LZW, dictionary and ID pipeline. Its transferable idea is the accounting discipline. The screenshot gives no source for the Apple-specific timing, bandwidth or locality numbers. Treat those as inputs to a calculation. Our model emits raw bytes.

## Which way the bound goes

Fix an assignment of tasks to resources. For a given output contract let $W_e$ be work that must run on engine $e$ and $P_e$ a ceiling on its rate. Let $Q_l$ be compulsory traffic across interface $l$ and $B_l$ a ceiling on its bandwidth. For a finish-to-start task DAG, use lower bounds $t_v$ on node times and $\delta_{uv}$ on exposed handoffs. A transfer hidden inside another node must not be added again.

$$
L=\max\left\{
 \max_e W_e/P_e,\quad \max_l Q_l/B_l,\quad
 \max_{\pi}\left(\sum_{v\in\pi}t_v+\sum_{(u,v)\in\pi}\delta_{uv}\right)
\right\}\ \le\ T_{\rm optimum}\ \le\ T_{\rm feasible}.
$$

Each resource can supply at most its rate times elapsed time. Every dependency path must finish. These facts give a **lower bound** on elapsed time. The screenshot reverses that inequality. For a minimal counterexample, a one-unit producer feeds two one-unit consumers that share a second, single-lane engine. The largest engine load and longest path both equal two. The consumers must serialize after the producer, so the optimum is three. The displayed maximum alone cannot certify a schedule. If assignment is also a choice, minimize the lower bound over feasible assignments before using it as a global floor.

For a fixed lane order, include resource-order edges and any buffer-reuse hazards. An earliest-finish recurrence on that augmented acyclic graph gives a schedule in the stated model. Its feasibility depends on accounting for capacities and contention. A low observed median is no worst-case certificate. A microbenchmark rate is a useful estimate, and needs a separate justification before use as a hard ceiling.

## A byte has to go somewhere

Using the post’s rounded **decimal** GB figures and its 614 GB/s rate, with cold input and each named transfer crossing the specified interface once, the following are traffic-only floors.

| Output contract | Counted bytes in GB | Minimum time at the assumed peak |
|---|---:|---:|
| A fused consumer keeps all intermediates and IDs on chip | 0.9219 | 1.50 ms |
| The caller receives a materialized ID array | 0.9219 + 11.139 | 19.64 ms |
| Also write the intermediate once | 0.9219 + 7.421 + 11.139 | 31.73 ms |
| Also fetch that intermediate back from DRAM once | 0.9219 + 2 × 7.421 + 11.139 | 43.82 ms |

The 1.50 ms row excludes any further output traffic. Returning IDs requires the second row under these assumptions. The claimed thousands-fold ratio divides a reported baseline by an idealized floor with a different materialization boundary. No measured acceleration follows from that division. Likewise, 96.55% local resolution by count says little about the depth of the unresolved dependency chain. Test the longest crossing and adversarial boundary cases.

A shared arena can avoid allocation and copies while still moving cache lines. For a nonempty strided view with byte offset $o$, extents $n_i$, signed byte strides $s_i$, element width $w$ and arena capacity $S$, check

$$
0\le o+\sum_i\min(0,(n_i-1)s_i),\qquad
o+w+\sum_i\max(0,(n_i-1)s_i)\le S.
$$

Use checked arithmetic. Separately check alignment, overlapping writes, lifetimes, visibility and completion before reuse. Count unique live backing storage once. Charge each actual transfer at the interface it traverses. Neither a pointer nor a view removes a dependency.

## How it applies to this project

The target of 10,000 one-byte steps per second gives **100 µs per emitted byte**. A strict throughput win requires less. Keep loading, prefill, steady-state generation, and swaps separate. Divide speculative work by accepted bytes. Report policy, precision, sampling, repetitions and output checks with latency. Keep quality and speed as separate outcomes.

**Work and traffic.** In the [small stream](../../microllm/v8/vstream.h), two layers each apply four $64\times64$ and three $64\times128$ complex maps, counting the transpose shape once. This is $2(4\cdot64^2+3\cdot64\cdot128)=81{,}920$ complex multiply-accumulates. The [inner loop](../../microllm/v8/simd.h) uses four real products and four real additions per complex accumulation under the usual arithmetic count. The two real logit projections add $4\cdot256\cdot64+2\cdot256\cdot32$ operations including the [spin readout](../../microllm/v8/v85_decode.c). The subtotal is 737,280 real operations per step. Attention, nonlinearities, memory retrieval, normalization and periodic ridge commits are extra.

The same selected projections reference $8\cdot81{,}920+8\cdot256\cdot64+4\cdot256\cdot32=819{,}200$ weight bytes at FP32 execution precision. Four full local attention heads read $4\cdot128\cdot16\cdot2\cdot8=131{,}072$ key/value bytes. Together these are **928 KiB of logical operands per step**, equivalent to 9.50 GB/s at the target. Those counts describe operands. Cache reuse, evictions, alignment, writeback and fusion determine traffic at each physical interface. The FP16 file, resident assets, live state, scratch capacity and DRAM traffic answer five different questions. The 128,000-row archive is indexed and only selected ranges are accessed. Multiplying its entire size by decode rate would be misleading.

**Dependencies.** In [forecast9](../../microllm/v9/engine.h), the parent currently runs before retrieval. For the [fixed-rate depth filter](../../microllm/v9/depth.h), the current byte and committed history already determine the copy mass $C_t(y)$, residual weight $c_t$ and prior mixture weight. They can be computed independently of the current neural distribution $p_t$. The first necessary join is $r_t(y)=c_t p_t(y)+C_t(y)$. The guard and exit rule produce the sampling distribution. The realized byte updates the shadow filter with $r_t$ and the parent likelihood. Future generated bytes remain unknown until sampling. A prefix scan over known controls is useful for prefill and verification. It cannot simply skip this dependency in free-running generation. The tangent readout also has parent-dependent features.

For unchanged branch times $P,M$ and downstream work $J$, the serial cost is $P+M+J$. Ideal independent execution plus exposed coordination $H$ costs $\max(P,M)+H+J$. Overlap wins only for $H<\min(P,M)$ in that model. Test this with frozen identical byte traces, charging the ring snapshot, queue, synchronization and cache contention. A racing reader of the parent’s mutable ring would invalidate the experiment. Comparing two generated trajectories with different bytes cannot estimate $M$ by subtraction.

## A decision before writing a kernel

The [previous M3 10M GPU run](../../microllm/runs/fast/ridge_gpu_decode.csv) measured 97.81 µs per emitted byte over 12,288 bytes in `spec_ridge_shard_K4`. That run had a resident shard, greedy speculative verification and prefill outside the clock. The [benchmark](../../microllm/fast/ridge_gpu_bench.c) limits that model to 16 emitted bytes per decoder iteration including fallback steps. This is a historical observation on the laptop GPU, separate from the small CPU trial.

Let $T_0$ be measured µs per emitted byte, $N$ the emitted bytes, $K$ the number of newly exposed handoffs and $H$ the extra µs per handoff. If all other work and accepted lengths are unchanged,

$$
T_{\rm new}=T_0+KH/N,\qquad
T_{\rm new}<100\quad\Longleftrightarrow\quad
N/K>H/(100-T_0)\quad(K>0,\ T_0<100).
$$

At the **illustrative** 51 µs from the screenshot, the average must exceed $51/2.19\simeq23.29$ emitted bytes per crossing, or at least 24 with a fixed integer block. Even perfect 16-byte acceptance gives $97.81+51/16=100.9975$ µs per byte. A queue that adds this much to every iteration cannot preserve the target on that baseline. The measured mean acceptance of 8.57 excludes single-byte fallbacks, so it is only an upper estimate of bytes per iteration. The 16-byte cap is enough to make the decision. No Apple latency has been measured or assumed intrinsic to the NVIDIA device.

For that workload, first test a resident daughter with local reads and asynchronous refresh between dependency boundaries. For per-iteration access, measure **exposed** delay including contention and any work actually displaced. Recompute the budget if acceptance, model quality or the rest of the step changes. Uploading a fresh daughter once per document has a different $K$. Never count drafted or rejected positions as emitted bytes.

## A check on the small CPU decoder

Using the [fixed plan](../v9/decode-budget-protocol.md), I measured the existing binary on CPU 3 of the Core Ultra 9 285H with two normalized V9 checkpoints, FP16 storage expanded to FP32 for CPU execution and the 128,000-row index. Each checkpoint saw the same 32 validation prefixes. The two timed runs of 8,192 emitted bytes for each condition and each prompt were averaged first. Both policies use the same internal copy filter and guard. Only the memory arm applies the optional periodic exit. Loading, prefix processing and warm-up are outside the timer.

| Categorical memory run | Median µs/B | Slowest mean µs/B | Below 100 µs/B | With 51 µs/B added | With 102 µs/B added |
|---|---:|---:|---:|---:|---:|
| Raw | 28.51 | 151.19 | 63/64 | 53/64 | 0/64 |
| Default 128-byte exit | 28.34 | 31.21 | 64/64 | 64/64 | 0/64 |

Only the final two columns are hypothetical. Each cell counts model–prompt pairs, with repeated prompts across models. These are averages of full continuations, so individual tokens can still stall. The small CPU model and historical 10M GPU run have different models, policies and workloads.

Across greedy and categorical decoding, all 512 memory runs matched their archived orbit fingerprints, lengths, distinct-byte counts and maximum runs. All 512 parent control runs agreed across repeats and policy settings on these checks. The parent control also returned a categorical median timing difference of just +0.003 µs/B when toggling the unused flag.

The most useful distinction came from separating *same output* from *changed output*. In the 43 categorical pairs with matching output fingerprints, median paired time change was −0.076 µs/B, with both signs observed. In 21 changed pairs it was −27.56 µs/B. One example is [checkpoint 44321, prompt 21](../../microllm/runs/v9/orbits_norm_44321.csv). Raw decoding had a constant run of 8,117 bytes out of 8,192 and averaged 151.19 µs/B. The projected trajectory had a maximum constant run of 128 and averaged 29.07 µs/B. That contrast includes a change of workload. It cannot be assigned to detector overhead or a faster kernel.

There is an exact reason to include constant strings in the stress set. At a full 128-byte ring containing one repeated symbol, the live suffix of depth $d$ has $128-d$ eligible endpoints for every $1\le d\le127$. All 127 nested classes are distinct even though they vote for just one byte. A sparse **output** can hide a costly internal state. This does not identify the dominant runtime component. Count active classes, visited archive intervals and uncached histogram work alongside timing before changing the kernel.

See [summary with per-prompt timings](../../microllm/runs/v9/budget_20261228/summary.json), [measured rows and hashes](../../microllm/runs/v9/budget_20261228/data/), [runner](../../microllm/runs/v9/budget_20261228/measure.sh) and [verifier](../../microllm/runs/v9/budget_20261228/check.py). From `microllm`, replay the arithmetic and integrity checks with `python3 runs/v9/budget_20261228/check.py`. For new timing, run the shell script with a fresh output directory and pass that directory to the verifier. The old files remain intact.

**Next measurement.** Instrument parent, interval advance, copy accumulation, join, sampling and commit on the same replay. Include 16-byte ridge-commit boundaries and long repeated suffixes. Use a separate uninstrumented wall-clock run to check probe overhead. Only split execution if the saved work exceeds the measured handoff on that machine. If transfer dominates, move the consumer to the weights or amortize the crossing over verified blocks. Require agreement on every next-byte distribution and internal carry within a stated tolerance, then matching seeded rollouts. A faster loop that collapsed to one repeated byte fails the quality check.

The screenshot is preserved byte for byte under SHA-256 `e5008efde9ecb1c786b85a3abdd4f0c423a975b36e389cff8bad557adca73ace`. No external implementation or performance claim was verified from the image.
