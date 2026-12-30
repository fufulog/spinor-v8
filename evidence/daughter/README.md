# Daughter for Blood

26 December 2026 · Two frozen byte models · RTX 5050 laptop and CPU replay

**Daughter helps predict code within a file. After a break, carry forward the suffix counts and start with the trained adapter.** Retaining the last online weight updates alone was slightly harmful. No candidate solved a compiler benchmark task, even with eight attempts.

This is our own design inspired by [Yar Sawyer's memory proposal](https://x.com/YarSawyer/status/2136255217725309013). It adds a small learned predictor to the existing parent. It does not implement the author's unpublished system. The [looped programming experiment](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/daughter/LOOPS.md) tests the newer paper on the same generated samples.

## Prediction on held-out files

Values are bits per byte (BPB). Lower is better. The 231 eligible files contribute 3,911,680 predictions. Each parent had its own fitted adapter. The real and spinor rows average seeds 42, 43 and 44 by file before aggregating by byte count. Each seed runs separately.

| Predictor | M3 test | V5 test | M3 validation | V5 validation |
|---|---:|---:|---:|---:|
| Frozen parent | 0.80812 | 0.84861 | 0.82077 | 0.88017 |
| Parent and adaptive exact copy | 0.69913 | 0.77431 | 0.72264 | 0.80612 |
| Statistical mixture of copy and suffix backoff | 0.65575 | 0.72477 | 0.67877 | 0.75366 |
| Same parameter budget, normalized real coordinates | 0.60194 | 0.68027 | 0.62747 | 0.71074 |
| **Spinor Daughter** | **0.59825** | **0.67601** | **0.62397** | **0.70653** |

Compared with the parent, the reductions were 25.97% on M3 and 20.34% on V5. Compared with adaptive copy they were **14.43%** on M3 (231 of 231 files improved) and **12.70%** on V5 (230 of 231). A statistical mixture with access to the same history already did well. The neural model saved a further 8.77% and 6.73% over that mixture. The spinor readout saved about 0.6% over this specific real control. Most of the observed benefit survives without the spinor readout.

| Test saving in BPB | M3, paired 95% interval | V5, paired 95% interval |
|---|---:|---:|
| Over adaptive copy | 0.10089 [0.09423, 0.10778] | 0.09831 [0.09159, 0.10527] |
| Over the statistical mixture | 0.05750 [0.05496, 0.06000] | 0.04876 [0.04659, 0.05087] |
| Over the matched real control | 0.00369 [0.00335, 0.00406] | 0.00426 [0.00387, 0.00466] |

The [paired comparisons](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/daughter/summary.csv) use 20,000 bootstrap replicates of whole files. They describe these checkpoints and this evaluation split. They do not measure uncertainty across parent training runs or other languages.

### What the adapter adds

At seed 42 on M3, the live spinor scored 0.59838. Freezing its neural weights gave 0.62264 while adapting a fresh model from scratch gave 0.62143. A linear correction gave 0.61792. Removing exact copy while retaining the suffix statistics gave 0.60097. Both pretraining and online learning contribute. The [audit by file and position](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/daughter/audit.txt) found a 0.05201 BPB gain over copy in each file's first scored window and 0.10403 in subsequent windows. A gain of 0.10187 remained where the copy mechanism abstained.

On the 141 test files whose paths do not end in `test.blood` or `tests.blood`, copy → Daughter went from 0.72933 to 0.63898 on M3 and 0.81256 to 0.72403 on V5. This filename filter is only a heuristic. An [exact body comparison](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/daughter/overlap.csv) found zero eligible validation or test bodies in the official, v2 and v3 training corpora after removing repository and path comments and boundary whitespace. Shared snippets, similar files and related projects remain possible.

## What survives a break

This follow-up diagnostic uses the 165 test files with at least six eligible windows. The weights-only result prompted the additional table comparison. Treat it as exploratory. For each file, Daughter saw the opening segment and received 4,096 supervised byte updates over its first four windows. We skipped at least one window and scored the last 1,024 targets. Each arm saw the same 1,025 bytes of new context followed by the observed query history. Neural weights stayed frozen throughout the query. All raw copy bytes, recent suffix bytes, gate weights and parent state were discarded at the break.

| Carried from the opening segment | M3 BPB | V5 BPB |
|---|---:|---:|
| Nothing, use the original trained Daughter | 0.67116 | 0.76880 |
| Updated weights from another file | 0.67856 | 0.78004 |
| Updated weights from this file | 0.67506 | 0.77605 |
| Suffix and unigram counts from another file | 0.67761 | 0.77296 |
| **Counts from this file, original trained weights** | **0.63827** | **0.71097** |
| Counts and updated weights from this file | 0.63834 | 0.71578 |

Keeping just this file's counts helped in 125 of 165 M3 files and 145 of 165 V5 files. The saving against a reset was 0.03289 [0.02660, 0.03942] BPB and 0.05783 [0.04907, 0.06692]. Continuing with both was indistinguishable on M3 and worse on V5. Carrying the adapted weights alone beat the wrong weights but lost to a clean reset. A different learning rate or update rule could change that result.

The [retention probe](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/daughter/retention.c) permutes files with a fixed seed into 55 disjoint triples. Each target's two donors have equal update budgets. The [retention intervals](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/daughter/retention.csv) average the three seeds and resample whole triples 20,000 times. The donor arms are intentionally mismatched diagnostic controls. No donor files enter the principal BPB benchmark.

## Does it write better programs?

**M3 only.** [Greedy continuations](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/daughter/continuations.csv) used the first eligible window per test file, allowed 64 output bytes and used no repetition penalty. Both memory arms could see older text. The parent saw 1,025 prompt bytes. No generated text became a source or a training example.

| Arm | Mean exact prefix | At least 16 bytes | All 64 | Repeated 16-byte span |
|---|---:|---:|---:|---:|
| Parent | 8.23 | 42 | 2 | 77 |
| Adaptive copy | 8.80 | 39 | 4 | 66 |
| Daughter | 10.39 | 50 | 4 | 53 |

Daughter gained 1.59 bytes [0.26, 3.02] over copy, with 38 wins, 16 losses and 177 ties. True continuations contained a repeated nonoverlapping 16-byte span in 17 cases. Repetition remains a problem.

The [Blood harness](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/blood_spinor/spinor_train/daughter_eval.blood) used 14 existing coding tasks and four research kernels. The generator received only prompts. Each arm got greedy draw 0 and seven matched random seeds at temperature 0.40 and nucleus 0.90. All draws used repetition penalty 1.18, a 180-byte cap and brace stopping. The [raw verdicts](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/daughter/test/compiled.csv) were independently regenerated with Blood's verdict cache disabled. All 18 reference solutions passed. Each generated test had a two-second execution timeout.

| Arm | First draw checked | Any of eight checked | Candidates checked | Tasks passing tests |
|---|---:|---:|---:|---:|
| Parent | 3/18 | 13/18 | 40/144 | 0/18 |
| Adaptive copy | 4/18 | 13/18 | 45/144 | 0/18 |
| Daughter | 6/18 | 14/18 | 49/144 | 0/18 |

The [suite breakdown](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/daughter/coding.csv) matters. With eight attempts, coverage on the core tasks fell from 13/14 to 11/14 while coverage on the kernels rose from 0/4 to 3/4. A successful `blood check` establishes type checking. Unit tests are the functional criterion. These small counts give no evidence of a functional coding gain. Keep the parent defaults unchanged.

## Implementation and evaluation

* The [adapter](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/daughter/daughter.c) applies a residual to the frozen parent's next-byte log odds. Each byte is factored into eight conditional bits, most significant first. Inputs include parent confidence, an adaptive exact-copy proposal, discounted suffix backoff, previous bytes and agreement indicators. Five sparse lookups and a 32-feature projection supply eight normalized pairs of complex amplitudes. Their three Pauli expectations feed a learned readout plus a linear skip. The real control uses the first three normalized coordinates of each four-vector.
* The checkpoint has 263,224 learned real scalars and occupies 1,052,928 bytes. Runtime file state takes 1,182,032 bytes, including the [128 KiB exact copy cache](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/probes/episodic/copy_cache.h). The live client also keeps clean copies to branch draws. The 65,536 suffix records use 32-bit tags and at most four distinct continuations at each of 13 suffix lengths from 1 through 64. Collisions and eviction are possible. Exact copy verifies the source bytes.
* [M3](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/ckpts/blood_10m_m3.bin) has 9,965,511 parameters. [V5 W1024](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/ckpts/blood_v5_w1024_memory.bin) has 35,074,446 including 33,554,432 n-gram entries. Each parent stays frozen. Daughter trains on the first 63 eligible files of `blood_train.bin`, ending at a file boundary after 1,067,008 scored bytes. The development sweep on validation selected 0.002 for training and 0.004 online. Fitting each spinor took about 2.5 CPU seconds **after** caching the GPU predictions.
* Each file starts with a clean training checkpoint and empty state. Windows use 2,048 input bytes after at least 2,048 bytes of older context. Only the last 1,024 predictions per window count. The window schedule aligns the last target to the file's end. Prior unscored bytes may update suffix and copy records. Only scored bytes update neural parameters and gate probabilities. This long-file, online protocol differs from the project's random-window validation metric.
* The [GPU scorer](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/probes/episodic/score.c) caches eight conditional log odds on each observed bit path, checking their sum against the 256-class loss. Each branch sees only earlier bits. All eight decisions use pre-update weights. The [sanitized tests](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/daughter/check.c) independently compare each observed-path score to the label-free full decoder, verify global phase invariance and finite differences, and exercise corruption, boundary resets and generated-text handling. The largest decoder discrepancy was below 0.000001 nats. The validation parent and copy scores reproduce the [previous probe](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/spinormind/README.md) within 0.000000005 BPB per file.

## Running it

From [microllm](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm), the [Makefile](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/daughter/Makefile) provides these commands.

```sh
make -f daughter/Makefile
make -f daughter/Makefile live
make -f daughter/Makefile paper
make -f daughter/Makefile regrade
make -f daughter/Makefile overlap
```

The default verifies inputs and replays saved observations on CPU. `live` builds both GPU clients. `paper` adds the fixed-weight sweep with libzip and OpenMP, downloading the pinned 33,974-byte numerical archive only if absent or damaged. `regrade` repeats the compiler checks in a fresh package. `restore` can recreate missing parent paths and samples with the original GPU, kernels and Blood toolchain. It requires byte-identical observations before replacing a missing file. The recorded data and parent checkpoints must be present.

To continue work in the same source file after a break, give `remember` an earlier trusted segment, then pass the current prompt to `gen`. Keep these segments disjoint. To reproduce the frozen-query setting add `--rate 0`. A new checkpoint path is required for each save.

```sh
client=runs/daughter/build/daughter_m3
"$client" remember previous.blood --save working.mem
"$client" gen prompt.blood --memory working.mem --bytes 96
"$client" remember next.blood --memory working.mem --save updated.mem
"$client" adapt previous.blood --save experiment.bin
"$client" gen prompt.blood --weights experiment.bin --bytes 96
```

The [memory snapshot](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/daughter/history.c) takes 1,050,640 bytes, uses owner-only permissions and excludes the text ring, suffix cursor and copy gate. Counts and continuations may reveal sensitive source patterns. Keep them private. The two clients can share the same memory snapshot. Their trained [M3](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/daughter/models/m3.spinor.42.bin) and [V5](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/daughter/models/v5.spinor.42.bin) adapters are specific to their parent. V5 uses a rolling full forward pass when generating. M3 has streaming kernels.

### Speedup retro

One GPU pass per split supplies compact conditional paths to all the CPU trials. The default [runner](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/daughter/experiment.sh) checks inputs, executable, settings, weights and result hashes. A warm run including the retention analysis and sanitizer tests took about 2.2 seconds. An isolated corruption check recomputed only the changed trial and reproduced its original CSV. The compiler now processes a whole batch, verifies duplicate answers only once per task and enforces timeouts inside the native test runner. The outer process timeout alone previously left looping child binaries behind. The repeated full grade took about 66 seconds with no residual test processes.
