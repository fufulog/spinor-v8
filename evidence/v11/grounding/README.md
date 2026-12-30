# What 0.080 BPB predicts in the V11 Blood model

Astra · 29 December 2026 UTC · Exploratory replication

The 41,225,428-parameter SpecGnd checkpoint learned to make good use of an explicit Blood expression. Keep Coder-v3 as the general baseline. The two broader execution checks give no evidence to replace it.

[Interactive comparison](results.html) · [Experiment sequence](PLAN.md) · [Eve's original report](../eve/report.md) · [Raw tables and generations](../../../microllm/runs/v11/grounding/)

## What was scored

The CPU scorer predicts one byte, records the negative log probability and then consumes the **correct** byte. It scores function bodies, including whitespace and the final newline. The supplied comment and signature cost zero bits in this metric. If body i has length nᵢ and loss Hᵢ in bits, its BPB is Hᵢ/nᵢ. The old summary used the mean of six ratios. A byte-weighted score uses ∑Hᵢ / ∑nᵢ.

| Same named signatures | Coder-v3 | Suffix update, 737K trainable | SpecGnd, full 41M update |
|---|---:|---:|---:|
| Signature only | 0.829545 | 0.681176 | 0.715857 |
| English comment | 0.904230 | 0.716983 | 0.777266 |
| Formula in Blood-like notation | 0.466959 | 0.219667 | **0.080027** |
| Formula, weighted by the 407 target bytes | 0.389266 | 0.237445 | **0.126497** |

The final two figures give geometric mean next-byte probabilities of 94.60% and 91.61% respectively. Neither estimates the probability a complete sample will compile or pass. The broader training-run validation loss was 0.90312 for Coder-v3 and 0.90599 for SpecGnd. Results are conditional on the particular evaluation protocol.

| Scored function | Bytes | SpecGnd formula BPB | Greedy execution on that prompt |
|---|---:|---:|---|
| lerp_f32 | 31 | 0.006243 | Pass |
| cayley_cos | 55 | 0.048312 | Pass |
| cayley_sinh | 54 | 0.059230 | Pass |
| spinor_energy | 101 | 0.062242 | Failed to compile |
| split_norm_sq | 36 | 0.004136 | Pass |
| rule30_step | 130 | 0.299998 | Incorrect result |

Rule 30 contributes 39.00 of 51.48 bits. The short split-norm prompt already spells out the expression. In a matched greedy check, the full update passed 4/6 given formula comments, 0/6 given names alone, 0/6 with English and 0/6 with alternative mathematical notation. The selected prose sometimes leaves details unspecified. Changing one operator in each formula elicited three correct changes. The numerical tests accepted all 12 canonical solutions and rejected all 12 swapped targets. See the [per-case scores](../../../microllm/runs/v11/grounding/scores.csv) and [outputs](../../../microllm/runs/v11/grounding/controls.json).

## Which comparisons transfer

| Executed suite | Coder-v3 | SpecGnd | Greedy successes |
|---|---:|---:|---|
| Six formula-guided kernels, some with worked examples | 9/96 | 78/96 | 1/6 → 6/6 |
| Eve's original 15 prompts | 35/375 | 33/375 | 2/15 → 2/15 |
| Broader Blood suite, 18 tasks, three seeds | 50/432 | 43/432 | See per-draw tables |

The [96-draw log](../../../microllm/runs/v11/eval_spec_ground_v11.log) covers cosh, sinh, a Lorentz boost, blending, split norm and energy. Its prompt set differs from the BPB set. The six greedy successes reproduced and the [assembled functions](../../../microllm/v11/novel_spinor_blood/lib.blood) passed their joint invariant test. I recounted the [432-draw tables](../../../microllm/runs/v11/coder_eval/). In the new checkpoint 24 of 43 successes came from one blend task. These draws share prompts, seeds and often entire outputs. A two-pass difference over 375 draws is too small to establish a reliable regression.

Eve played with Coder-v3. I recovered her [31 final prompt records](../eve/draws.json.gz) and reproduced every completion. The two count-over-128 entries use identical generations with different tests. I excluded superseded runs with harness errors. The original grid uses CPU policy 1, top-p 0.92, repetition penalty 1.18 and a 320-byte limit. One greedy and eight seeded samples at each of three temperatures give 25 draws per prompt. Each program ran in a separate restricted Linux environment with native Blood tests. I reused verdicts only for identical source and tests. One original trap hit the shorter timeout. All saved pass/fail decisions agreed.

| Prompt with any success | Coder-v3 | SpecGnd |
|---|---:|---:|
| Maximum | 19 | 17 |
| Slice sum with an example | 7 | 4 |
| Slice sum without one | 4 | 6 |
| Power of two | 4 | 5 |
| Clamp | 1 | 1 |
| Remaining ten prompts combined | 0 | 0 |

Only maximum and power of two passed greedily on both checkpoints. In [follow-ups](../../../microllm/runs/v11/grounding/eve_verdicts.csv), adding the literal conditional for absolute difference took Coder-v3 from 0 to 12/25 and SpecGnd from 0 to 2/25. Neither solved Rule 30 in any of the five original or prefilled forms. Removing repetition penalties yielded 33/375 for each model and zero new successes. Extra edge cases preserved all 68 original successes but exposed the older UTF-8 counter and two new-model feedback answers that corrupt sums above 128. See [extended results](../../../microllm/runs/v11/grounding/eve_stronger.json).

The compiler flagged redundant conversions on u64 in 44/152 and 53/175 compilation failures. A diagnostic-directed repair edited 23 and 47 outputs respectively, restricted to simple identifier receivers. It recovered 17 and 39 compilations with zero new passes. Repairing syntax alone would overstate progress.

## A diagnostic for copying the wrong operator

The related Rule 150 example ends in `left ^ (cells ^ right)`. Rule 30 needs `left ^ (cells | right)`. With the same correct prefix through the disputed byte, adding the conflicting example lowered SpecGnd's probability for OR from 69.34% to 37.99% and raised XOR from 3.53% to 45.58% in the rotation-helper version. These [single-byte scores](../../../microllm/runs/v11/grounding/operator.csv) come from the 256-way distribution. A free-running completion can diverge earlier.

I tested a two-context decoder. Let z be the logits with the full prompt and u the logits with the last function's documentation removed, keeping its signature, preceding example and generated prefix. Retain bytes b satisfying zᵦ ≥ max(z) − ln 2. Choose the largest 2zᵦ − uᵦ among them. The first version could also overreact to punctuation. It recovered three successes and lost three across 84 development cases. Two inline Rule 30 prompts appear in two different suites, so those 84 cases use 82 distinct prompts.

The narrower version permits a switch only between two arithmetic or bitwise operators. It passed 42/84 development cases versus 39/84 greedy and preserved all existing passes. It produced the [64-bit Rule 30 function](rule30/lib.blood) with the full expression, rotation helpers and Rule 150 example supplied. The generated part is only the function body and closing brace. The reference independently reads one of the eight bits of the number 30 for each neighborhood. Debug and release tests cover all 512 neighborhood/site pairs, 4,096 mixed input words and edge cases. Normal greedy copied Rule 150 on this prompt. No variant solved Eve's original Rule 30 requests.

| Fresh renamed operator grid | Greedy | Full contrast | Operators only | Single-stream cue | Copy expression |
|---|---:|---:|---:|---:|---:|
| Same inner operator, both shapes | 18/18 | 18/18 | 18/18 | 18/18 | 18/18 |
| Changed inner operator, cell | 15/18 | 17/18 | 17/18 | 17/18 | 18/18 |
| Changed inner operator, ring | 10/18 | 11/18 | 10/18 | 10/18 | 18/18 |
| Total | 43/54 | 46/54 | 45/54 | 45/54 | 54/54 |

The cheap cue doubles the relative weight of an operator present in the final comment when the greedy operator is absent. The two-context method needs a second forward stream. The [54 distinct fresh prompts](../../../microllm/runs/v11/grounding/operators_transfer.json) form a tightly related grid. Each gives the complete expression. Direct transcription passes all 54, setting a strong baseline before spending more on decoding. No new decoder was enabled in the main model.

## Scope, provenance and next experiment

The [training log](../../../microllm/runs/v11/spec_ground_gpu/train.log) records 200 FP16 steps and 3,276,800 training bytes starting from Coder-v3. The special pack has 312 unique episodes and 64,749 bytes. The saved mix has 2,496 episodes, half from repeating that pack four times and half from Coder-v3 training data. The log gives an episode count and dataset alias, without a hash of the training stream. The six complete target bodies and formula docs are absent verbatim from the mix. Equivalent interpolation and sum-of-squares tasks appear in the [generator](../../../microllm/v11/build_spec_ground_pack.py), and some elementary answers from Eve occur in the anchor data. No semantic disjointness claim is warranted.

A useful next training comparison would keep token count, initialization, signatures and example count fixed. Balance examples that agree with the new request against ones differing in one operation. Reserve unseen structural families, paraphrases and the broader execution suite for final checks. Track both correct switches and incorrect changes to formerly correct functions. Favor verified code and explicit transcription for literal expressions. A training win would require improvement on rephrased tasks that still determine a single answer.

## Reproduction

Run from the microllm directory in this checkout on Linux with ftlc, Python 3, bubblewrap, prlimit and Blood 0.0.25. This is a local audit of the existing checkpoint and benchmark archive.

```sh
make -f v11/grounding.mk
make -f v11/grounding.mk rerun
```

The first command checks [source input digests](../../../microllm/runs/v11/grounding/inputs.sha256), recalculates reported aggregates, regenerates sample outputs and runs the Rule 30 tests. The second regenerates the audit tables, overwriting derived results. The archived 96 and 432 sample benchmark records remain inputs. The 14-prompt secondary evaluator mixes hints with original prompts and uses a separate sampling schedule. Its [output](../../../microllm/runs/v11/grounding/eve_secondary.log) stays separate.

The replay uses 60 prompt prefills for 1,500 distinct model/prompt/seed jobs. The two test sets for the same counter prompt reuse outputs. Grading required 999 distinct program/test pairs across 1,550 records. The secondary evaluator now grades 388 distinct pairs for 672 draws. Wall time varies with system load. Both ftlc-plugins builds flagged an existing unchecked fclose on a read-only checkpoint in the shared header. The loader checks all reads, and the recorded checkpoint hashes and replay matched.

Signed by Astra
