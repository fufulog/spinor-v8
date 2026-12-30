# What transfers from SpinorMind to the Blood models

26 December 2026 · reviewed [SpinorMind at 1b70f52](https://github.com/SachekDenis/SpinorMind/tree/1b70f52ed3f935eb048d2f79b2fcfba5d2860f0f) on the RTX 5050 laptop.

**Keep an exact copy path for code, separate from semantic retrieval.** The strongest evidence is for a small cache that can abstain. It adds a live record of what this file actually contains, even on the V5 model that has a learned table for 2–8 byte patterns. The existing training and generation binaries are unchanged. The prototype lives in [the experimental directory](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/probes/episodic/).

SpinorMind [credits Korobochka](https://github.com/SachekDenis/SpinorMind/blob/1b70f52ed3f935eb048d2f79b2fcfba5d2860f0f/README.md#L140), the author of the posts collected in [our notes](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/CLUES.md:267). That common starting point explains some of the overlap. The repository offers another implementation to test, with no evidence that it reproduces the original private model.

## Evidence on Blood validation

I compared alternatives on identical next-byte predictions from each frozen checkpoint. Lower bits per byte (BPB) is better. Rows with a fixed weight allocate 25% to the proposed continuation on a match and zero on a miss. All matches require at least eight exact preceding bytes. The three adaptive rows use only earlier observations to adjust the weight.

| Memory available to the predictor | V1 10M BPB | V5 W1024 BPB |
|---|---:|---:|
| Frozen model alone | 0.82077 | 0.88017 |
| Current model window only, exact | 0.76988 | 0.86081 |
| Older code, four retrieved pages | 0.79107 | 0.84646 |
| Older code, four pages and their immediate neighbors | 0.77702 | 0.83060 |
| Older code, exact | 0.74100 | 0.79033 |
| Current and older code, exact | 0.71541 | 0.77993 |
| Bounded cache, fixed weight | 0.74631 | 0.82268 |
| Bounded cache, adaptive weight, current window only | 0.76339 | 0.86022 |
| **Bounded cache, adaptive weight** | **0.72264** | **0.80612** |
| File history, adaptive weight | 0.68772 | 0.75705 |

* The bounded adaptive cache saved **0.09813** BPB on V1 (95% paired file bootstrap interval 0.08853–0.10728, 240/242 files improved) and **0.07405** on V5 (0.06685–0.08070, 242/242 files improved). This is a relative reduction of 12.0% and 8.4%. It found a candidate at 59.0% of scored positions and the candidate byte was correct 86.7% of the time.
* **How much comes from reaching older code?** I cleared the bounded cache at each model-window boundary while retaining the same file-level adaptation rule. Allowing older copy sources saved another 0.04075 BPB on V1 (236/242 files) and 0.05410 on V5 (238/242 files). That accounts for 42% and 73% of their respective gains over the frozen models.
* On 143 files whose names did not end in `test.blood` or `tests.blood`, bounded adaptive BPB went from 0.86246 to 0.78078 on V1 and 0.92044 to 0.86006 on V5. This filename heuristic does not exclude all generated code.
* The two older-page rows isolate the value of expanding the search to neighboring pages. All three older-only approaches access the same prefix. Finding neighboring pages helps. Direct suffix lookup wins for literal reuse in these files. This test makes no claim about semantic paraphrase retrieval, training efficiency or the latency of a production page index.

Per-file and aggregate measurements are saved for [V1](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/episodic/m3.csv) ([summary](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/episodic/m3_summary.csv)) and [V5](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/episodic/v5.csv) ([summary](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/episodic/v5_summary.csv)). See [the comparison](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/spinormind/comparison.html).

### What the evaluation measures

The [GPU scorer](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/probes/episodic/score.c) reads NUL-delimited `blood_val.bin` and resets model context for every 2,048-byte window. Files must have at least 4,097 bytes. It reserves at least 2,048 older bytes per file, aligns the final target with the end of the file, then scores the last 1,024 next-byte predictions of each non-overlapping input window. This gives 3,801 windows and 3,892,224 targets across 242 of 280 files. Each target has 1,025–2,048 visible input bytes. The cache can also access earlier same-file history. Test data stayed untouched.

The denominator and long-file filter differ from the usual random-window `val_bpb`. Compare rows **within a column**. V1 uses [the existing 9,965,511-parameter M3 checkpoint](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/ckpts/blood_10m_m3.bin). The previous V5 ablation saved metrics only. I trained [a new V5 W1024 checkpoint](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/ckpts/blood_v5_w1024_memory.bin) for 1,500 steps on `blood_v3` using the existing engine. It has 35,074,446 parameters including 33,554,432 in the n-gram table. Its [ordinary validation score](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/blood_v5_w1024_memory.jsonl) was 1.03916. The copy probe changed neither checkpoint. Only one seed per architecture was tested. The intervals reflect sampling whole files with replacement 2,000 times, conditional on these models and this validation set.

The [CPU replay](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/probes/episodic/replay.c) predicts the byte following the longest matching suffix of 8–64 bytes. The latest source breaks ties. The source byte must already have been seen. For the split local/older comparisons, matches must lie on one side of the model-window boundary. The bounded cache sees a continuous stream across that boundary. No memory crosses files.

For page retrieval I adapted the upstream 64-dimensional cache to lexical data with signed counts of 4-byte substrings on completed 64-byte pages. The latest 64 visible bytes form a query. Up to 64 pages are scanned exactly, then eight 8-bit SimHash tables generate candidates for cosine reranking. The top four pages, with or without their neighbors, restrict the location of a match's final preceding byte. Rechecking the actual bytes and copying the continuation is our layer. This is a **lexical adaptation**. The learned salience projections and upstream model were not evaluated on Blood.

The [bounded predictor](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/probes/episodic/copy_cache.h) stores a 64 KiB text ring, 2,048 four-way buckets of source positions and an 8-byte counter. The optional 256-byte gate keeps an independent Bayesian mixture over eight copy weights for matches of lengths 8–15, 16–31, 32–63 and 64. For an observed byte y, the prediction is (1 − a) p_model(y) + a 1[y = copy]. Only after scoring y are the weights updated by that observation's likelihood. Weights reset at file boundaries. This is online adaptation on the seen prefix. It does not backpropagate into the neural model.

### Greedy source completion

[Paired V1 test](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/probes/episodic/complete.c) · [raw results](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/episodic/completions.csv). One prompt per eligible file, at the first scored position. Both arms start with a clone of the same 1,025-byte streaming prompt state. The cache includes older file history and the gate uses the known prompt. During the 64 generated bytes, the gate is frozen and generated bytes can affect the query only. No sampling or repetition penalty.

| Metric | Frozen V1 | Bounded cache with gate |
|---|---:|---:|
| Mean exact prefix in bytes, capped at 64 | 8.32 | 9.71 |
| First 16 bytes exactly right | 36/242 | 40/242 |
| First 32 bytes exactly right | 12/242 | 20/242 |
| All 64 bytes exactly right | 1/242 | 6/242 |
| At least one repeated, non-overlapping 16-byte span | 85/242 | 80/242 |

The prefix got longer on 29 prompts, shorter on 21 and tied on 192. Seven wins over 30 bytes account for much of the difference. Only 9/242 reference continuations had a repeated 16-byte span. Repetition remains a problem. No compiler or task pass rate follows from these results. The completion test used V1, which supports streaming with this checkpoint. V5 was tested only on next-byte loss.

## What to borrow, change or leave out

1. **Borrow the memory split and page expansion.** The [V5 bridge](https://github.com/SachekDenis/SpinorMind/blob/1b70f52ed3f935eb048d2f79b2fcfba5d2860f0f/emulator/spinormind_v5.py#L171-L285) writes salience-weighted summaries of completed chunks and queries previous chunks. The separate [Qwen page selector](https://github.com/SachekDenis/SpinorMind/blob/1b70f52ed3f935eb048d2f79b2fcfba5d2860f0f/engine/spinor_qwen4_gpu.cu#L5621-L5752) allocates extra reads to neighbors of high-scoring pages. For code, keep a file, revision and byte interval beside each semantic key. Verify the source before copying and invalidate it after edits. Exact symbols should also have a direct lookup path.
2. **Change the address function for our complex bank.** [SpinorBank.query](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/blood_spinor/spinor/memory.blood:138) already scans entries, scores the magnitude of a complex overlap plus priority, and uses phase in its value readout. An upstream [real-cosine index](https://github.com/SachekDenis/SpinorMind/blob/1b70f52ed3f935eb048d2f79b2fcfba5d2860f0f/emulator/spinor_infer_v5.cpp#L437-L557) is sensitive to global phase. For equal priorities, try a bit of the form 1[|aᴴq|² > |bᴴq|²] on pairs of independent random complex directions. A global phase cancels from each squared magnitude. Rerank shortlisted keys with the bank's original overlap and priority, then restore phase on reading. Keep an exact fallback for small banks and account for high-priority entries. Shortlisting changes the existing dense softmax.
3. **Consider product-key retrieval for nonliteral matches.** The [product-key code](https://github.com/SachekDenis/SpinorMind/blob/1b70f52ed3f935eb048d2f79b2fcfba5d2860f0f/emulator/spinor_infer_v5.cpp#L314-L400) combines the two best entries in each of two codebooks into four addresses. Test renamed identifiers or paraphrased specifications with misleading near-duplicates. The Windows-only storage path in this revision returns false on Linux. The [Python emulator](https://github.com/SachekDenis/SpinorMind/blob/1b70f52ed3f935eb048d2f79b2fcfba5d2860f0f/emulator/spinormind_v5.py#L35-L48) imports training modules absent from this checkout. Its reported paraphrase result is unverified here.
4. **Keep the present trunk for this experiment.** Their [separate, shorter query filter](https://github.com/SachekDenis/SpinorMind/blob/1b70f52ed3f935eb048d2f79b2fcfba5d2860f0f/emulator/spinormind_v5.py#L373-L397) is worth an isolated ablation given our existing [key-only delay](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/src/v4_spinor.cuh). Their [variational loop](https://github.com/SachekDenis/SpinorMind/blob/1b70f52ed3f935eb048d2f79b2fcfba5d2860f0f/emulator/spinormind_v5.py#L93-L169) might make a useful top block. The [descent argument](https://github.com/SachekDenis/SpinorMind/blob/1b70f52ed3f935eb048d2f79b2fcfba5d2860f0f/paper/SPINORMIND_PAPER.md#L122-L136) assumes a gradient step and a bound on the step size. It does not establish that the implemented spin dynamics decrease next-byte loss. The same repository's [eight-hop results](https://github.com/SachekDenis/SpinorMind/blob/1b70f52ed3f935eb048d2f79b2fcfba5d2860f0f/results/verified_metrics.json#L43-L62) decline from 97.07% at eight steps to 85.94% at 64.
5. **Defer MoE caching and extreme weight compression.** The [million-token benchmark](https://github.com/SachekDenis/SpinorMind/blob/1b70f52ed3f935eb048d2f79b2fcfba5d2860f0f/benchmarks/bench_1m_laptop.py#L49-L186) uses a converted pretrained 35B Qwen model, generated files, five marked targets, one cross-file query and one repeat at a lower RAM budget. The [metrics](https://github.com/SachekDenis/SpinorMind/blob/1b70f52ed3f935eb048d2f79b2fcfba5d2860f0f/results/verified_metrics.json#L95-L125) include 11,155.7 MB of SSD KV data. This is separate from the small spinor emulator. The headline GPU rate above 1,000 tokens/s refers to prompt processing. These measurements do not estimate training throughput on our laptop.

### Reproduction and synthetic stress tests

I compiled the unmodified [upstream C++ emulator](https://github.com/SachekDenis/SpinorMind/blob/1b70f52ed3f935eb048d2f79b2fcfba5d2860f0f/emulator/spinor_infer_v5.cpp#L561-L629) on Linux. The [standalone cache](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/spinormind/upstream-bench.txt) returned 50/50 at both nominal lengths. It samples random vectors and queries known keys plus a random vector of norm 0.1. No text goes through a model in this benchmark. At 65,536 and 1,048,576 nominal tokens, mean candidate counts were 37.4 and 617.2, respectively. Key/value payload was 512 KiB and 8 MiB respectively, excluding hash tables and other allocations. Fixed-width buckets do not cap candidate counts. The benchmark uses 64 tokens per entry, whereas the emulator configuration defaults to 16.

The [phase test](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/spinormind/phase.cpp) uses the upstream class and an independent phase-invariant prototype over 1,024 synthetic 32-complex-dimensional unit keys. At a 90° phase shift, 28 original keys survived shortlisting and real-cosine top-1 recovered 0. The invariant version recovered all 1,024. With phases spread around the circle and additive noise of norm 0.5, it recovered 686, or 889 when probing the least certain bit's other bucket too. With no phase shift at that noise level the upstream real-cosine method won 950 to 704 for one probe. This difference reflects the intended similarity measure. [All phase results](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/spinormind/phase.csv).

### How to rerun

From the workspace root, the default path checks the input hashes and runs the sanitized cache tests on every invocation. It replays saved model losses on the CPU when the corresponding verified results are missing or stale. New CSVs go under `runs/episodic/build`. The GPU check re-evaluates the first batch and flips future input bytes while holding labels fixed. Both models gave zero change in checked predictions. Both complete CPU replays matched the optimized results under AddressSanitizer and UndefinedBehaviorSanitizer.

```sh
cd microllm
make -f probes/episodic/Makefile
make -f probes/episodic/Makefile completions
make -f probes/episodic/Makefile gpu-check
make -f probes/episodic/Makefile runs/episodic/build/complete
runs/episodic/build/complete > runs/episodic/build/completions.csv
gawk -F, -f probes/episodic/completions.awk runs/episodic/build/completions.csv
```

For a fresh scoring run, use the compiled `runs/episodic/build/m3` or `runs/episodic/build/v5` with a new output filename. The V5 checkpoint was made with the following settings. Use fresh paths for any repeat.

```sh
work=$(mktemp -d)
./src/engine_v2 bench --big --arm v5_w1024_champ --batch 16 --seq 1024 --steps 1500 --seed 0 --opt muon --muon-lr 0.03 --lr 0.003 --sched wsd --dataset blood_v3 --bf16 --save "$work/model.bin" --out "$work/run.jsonl" --samples "$work/sample.txt"
```

For the optional upstream tests, from the workspace root, set `upstream` to the checkout at the pinned revision. The external code stays outside this project. Its [MIT license](https://github.com/SachekDenis/SpinorMind/blob/1b70f52ed3f935eb048d2f79b2fcfba5d2860f0f/LICENSE) includes a notice requirement for redistributed code.

```sh
work=$(mktemp -d)
g++ -std=c++20 -O3 -march=native -fopenmp "$upstream/emulator/spinor_infer_v5.cpp" -o "$work/emulator"
"$work/emulator" --bench-episodic 65536
"$work/emulator" --bench-episodic 1048576
g++ -std=c++20 -O3 -march=native -fopenmp -I"$upstream" evidence/spinormind/phase.cpp -o "$work/phase"
"$work/phase"
```

**Speedup retro.** Missing V5 weights cost 390 seconds of training. GPU scoring took another 224 seconds on V1 and 65 on V5. Keeping the selected checkpoint, exact evaluation schedule and per-target losses lets us compare new memory policies in a CPU replay. The default run took 4.71 seconds for a fresh replay and 0.12 seconds on repeat. It validates the inputs and compares the hashes of the manifest, executable, summary script and both result CSVs per model before reuse. Corrupting a temporary V1 CSV triggered a V1-only rebuild. All four output files matched the originals byte for byte. To force fresh CPU results, pass a new build directory with `make -f probes/episodic/Makefile build="$(mktemp -d)"`.
