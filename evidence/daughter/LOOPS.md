# What the two links change for our Blood model

26 December 2026 · Companion to the [Daughter experiment](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/daughter/README.md)

## A known algorithm can tell us where training fails

In [Looped Weight-Space Programming](https://arxiv.org/pdf/2612.41432#page=2), an LLM writes programs that fill numeric weight arrays. A shared block executes one specified step repeatedly. One written maze network has 19,936 weights and solves all 1,000 Maze-Hard test cases. There is a real distinction between no task training and no parameters. The algorithm, weights, input representation and execution budget all carry information.

The useful result for our repeated blocks is the [controlled experiment on pages 4–5](https://arxiv.org/pdf/2612.41432#page=5). The authors supplied successively more of the correct mechanism and trained the rest on single-step traces.

| What they supplied | Test mazes solved |
|---|---:|
| No written weights | 0% |
| Queries and keys that find the right neighbors | 45.4% |
| All four attention projections plus rounding at each loop | 97.7% |
| Complete written step with built-in state restoration | 100% |

The 97.7% model dropped to zero when rounding was removed. A good one-step fit can still accumulate enough error to fail a long rollout. The [answer-supervised runs](https://arxiv.org/pdf/2612.41432#page=19) used stabilization and other changes. Those failures concern the tested training recipes. They do not establish an impossibility result for gradient descent.

The [maze construction](https://arxiv.org/pdf/2612.41432#page=3) spreads a wave from the goal. Each cell retains three flags encoding distance modulo three, a pointer and a path flag. A grid neighbor differs by exactly one in shortest-path distance, so the remainder distinguishes the two directions. Thresholds with a margin restore the discrete flags on every loop. This is a concrete example of how a fourth loop can help after three when it advances a stable operation. It does not establish that extra iterations will improve an arbitrary learned layer.

The [largest maze](https://arxiv.org/pdf/2612.41432#page=20) was one example, using local computation and an execution schedule that revisited changed cells. The [limitations](https://arxiv.org/pdf/2612.41432#page=10) explicitly require a known procedure. General language modeling and arbitrary program synthesis remain open.

## We ran the authors' actual weights

I implemented a [C11 inference probe](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/probes/written/dyck.c) for the [released Dyck network and configuration](https://github.com/mbzuai-oryx/LoopedWSP/tree/faa5fa4f7fc5c0d82a7a47895ad7521d9cbc40dd/weights/networks). It loads the pinned numerical archive, uses float64 for the bidirectional attention and residual ReLU layers, and reads a single next token after each application of the same two-layer block. Its configured budget is 12 loops. The probe also reads earlier and later outputs. The published example returned the expected square bracket.

The [case builder](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/probes/written/cases.c) starts with the open function brace, extracts parentheses, brackets and braces from the 432 saved Blood answers, and skips quoted literals and line comments. A separate stack oracle discards invalid prefixes and labels each remaining prefix with the next forced closer or an end marker. There were 4,779 prefix occurrences and **992 distinct prefixes**, including 87 completed prefixes. The maximum depth was five. The network only receives delimiters and optional prompt formatting. It never receives the expected token. These inputs test single-step structural completion. The paper's benchmark, arbitrary Blood source and whole-function generation are separate tasks.

| Loops | Published prompt style | Delimiters alone |
|---:|---:|---:|
| 1 | 518/992 | 225/992 |
| 2 | 212/992 | 302/992 |
| 3 | 280/992 | 465/992 |
| 4 | 460/992 | 898/992 |
| 5 | 919/992 | 992/992 |
| 6 through 16 | 992/992 | 992/992 |

The [loop sweep](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/daughter/written/released.csv) is nonmonotonic early. Readout accuracy at loop one can exceed accuracy at loop two. The answer stabilizes once the computation has had enough steps. One repeated output would be a poor stopping rule.

The [depth stress test](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/daughter/written/stress.csv) has 19 depths and three examples at each depth. Each triple shares an identical balanced interior and differs only in the first opener. That opener is the only unmatched one. All 57 answers were correct at loop 12. The first loop after which all three stayed correct through loop 16 rose from 5 at depth 8, to 8 at depth 64, to 11 at depth 480. This is a finite measurement of a particular network, without a claim about convergence beyond loop 16.

## A cheaper test for generated code

Our separate [fixed ReLU check](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/probes/written/cases.c) looks at adjacent live delimiter positions. For each type, `a` marks the left opener and `b` the right closer. It computes `z = 2(a + b) − 2.5` and `ReLU(z) − ReLU(z − 1)`. This gives exactly one for a matching pair and zero otherwise, even with per-input perturbations up to 1/8. Matched positions are removed together. The shared step repeats to a fixed point. The host handles tokenization and compaction. This small construction is independent of the downloaded transformer.

The check agreed with a stack on every string of length zero through seven over six delimiter symbols, 335,923 strings total. It also passed depth 90 and perturbation tests. That agreement covers the symbol stream only. The lexer is intentionally small and does not certify Blood syntax or typing.

Selecting the first balanced candidate in each existing group of eight, with fallback to draw zero, raised M3 Daughter's first selected `blood check` result to 8/18. The first candidate ending in `}` got 7/18. Draw zero got 6/18 at a lower compute budget. The [candidate breakdown](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/daughter/coding.csv) shows zero task solutions for every selection rule. Selection reads no compiler feedback or task answers. This was an exploratory analysis after generation. A simple stack gives the same decisions on these cases and is the natural implementation for a production parser.

For the next learned loop, the useful controls are an exact address, an exact payload and a discrete state repair step. Keep a stack or a scoped identifier table as ground truth, supervise the single update, then test long rollouts and task success with each control removed. Leave continuous spinor amplitudes continuous. Apply the discrete repair only to states that have a defined discrete meaning.

## What Merlin actually measured

[Merlin's post](https://x.com/merlin_numa/status/2136796691571372417) bundles several different kinds of evidence. The underlying releases separate them.

* **Training time.** The [authors' manuscript](https://github.com/libdense/lifting-the-cat-publication/blob/2474462a033b053dc9f62915594c6f1b9cd1354c/paper/manuscript/01_part1_training_rlvr.md#L166-L195) labels 58.3 minutes as a projection on 220,000 GB300s. The stack includes reducing 130 trillion raw tokens to an estimated 30–45 trillion selected tokens and increasing width in stages. Their own fixed-token projection is 29–48 hours. No equal-quality, end-to-end 58-minute run is established there. We should test width changes for loss continuity and measure time to a fixed held-out loss before using any speed factor.
* **Memory.** The [benchmark notes](https://github.com/libdense/softspace-local-ai/blob/aafe58793d76bbd1747a5fe1aaf924da9b722cce/README.md#L61-L67) describe a sparse, memory-mapped store, random access over a trillion-token address range and 56.88 MiB of active GPU KV. The [directory layout](https://github.com/libdense/softspace-local-ai/blob/aafe58793d76bbd1747a5fe1aaf924da9b722cce/engines/qwen4_1t/context_vault_o1.py#L152-L188) has additional host-side storage. This experiment says little about whether a model can find all relevant evidence in a trillion-token document. The same release reports aggregate throughput of 70.95 tokens/s for four streams, 37.55 warm and 27.21 cold for one.
* **Programming score.** The [model card](https://huggingface.co/merlin-numa/qwen4-35b-a3b-softspace-1t-shadow#verified-certification-receipts-softspacereceipts) breaks 23/24 into 11/12 software engineering and 12/12 terminal tasks. Treat it as the authors' small mixed suite. It does not give a SWE-bench Verified score.

The useful design for our laptop is a bounded active cache plus a larger source store with exact byte verification before copy. Keep that distinct from Daughter's learned correction and compact suffix history. Test the incremental saving on long-distance matches, misses, latency and wrong-project retrieval. We did not import Merlin's runtime or reproduce its performance projections.
