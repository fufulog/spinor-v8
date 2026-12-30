# NO-GO — Spinor V8, BC5 KV storage and adaptive texture pooling

**Decision on 29 December 2026 · Do not post an arXiv paper on the current claims.** This is an internal reproducibility and novelty review. The most useful result is a compact, working cold cache for one custom model. I found public code for the broad hardware idea, falsified the claimed safety bound, and reproduced the headline quality and speed numbers in ways that change their interpretation.

| Claim under review | Evidence that decides it |
|---|---|
| First hardware texture decompression of an LLM KV cache | [Expert Streaming Engine v2.14.0](https://github.com/xero00000/expert-streaming-engine/releases/tag/v2.14.0) already shipped signed BC5 KV reads in attention and reported tests on Qwen. |
| 4× smaller | True for the K+V payload relative to FP16. At 64 KiB, the matched hot state, cold arrays and decay values occupy 436.6 vs 1,588.6 MiB. The full process uses more. Pooling saves zero allocated KV bytes. |
| 5.75× faster at 64 KiB | A fairer synthetic split benchmark retains 3.75×. In the engine the submitted point kernel gets 313 bytes/s vs 412 for vectorized FP16. Applying a similar schedule to BC5 gives 423 bytes/s in a private review kernel. |
| Surprise pooling improves quality and gives 377 / 451 bytes/s | On 16 distinct records, tail loss worsened on 14/16 and 16/16. Those speeds were for unconditional pooling. The adaptive paths reached 328 / 349 bytes/s. |
| 0.38500 vs 0.38546 proves retrieval | Reproduced. Only 203 of 32,768 scored bytes were answers. On those bytes the simulated hybrid scored **1.74709 vs 1.72804 BPB**, worse in all four cases. |
| Exact Cauchy–Schwarz early exit | An explicit unit query and four unit keys give a decoded dot of **1.17191076** on the actual GPU. The kernel assumes at most 1.10. The additional softmax cutoff also discards nonzero mass. |

**Why NO-GO instead of CONDITIONAL-GO.** The baseline method has a direct public precedent. The distinctive combination of a scale-free complex layout, temporal filtering and surprise gating might be new in detail. Its claimed advantage over simpler implementations fails the controls below. The theoretical claim is false. A publishable contribution still needs to be discovered and demonstrated. A larger evaluation alone would leave those issues intact.

Throughout, 1 KiB means 1,024 byte positions. One decoding step predicts one of 256 bytes. Lower bits per byte (BPB) is better. All GPU results below are local measurements on one RTX 5050 Laptop GPU, SM 12.0, driver 620.85.02, unless marked as a source's own claim. No production code was changed.

## What was already public

I searched public repositories, release notes, forums, web and arXiv literature through 29 December 2026, including alternate names for BCn, BC4/5, S3TC, ASTC, hardware texture filtering, KV quantization, entropy and surprisal, cache merging, and certified attention. I checked implementations or primary papers where accessible. A missing search result is weak evidence of priority. The overlap below is sufficient for a decision without claiming an exhaustive priority search.

### Closest match to the Qwen article

The strongest match is the [LocalLLaMA announcement for Expert Streaming Engine (ESE) v2.14.0](https://www.reddit.com/r/LocalLLaMA/comments/1yw42oz/ese_v2140_your_gpus_idle_gaming_texture_units_now/). The title survives and the body was removed by moderators. I cannot establish which page the user read. The [tagged release notes](https://github.com/xero00000/expert-streaming-engine/blob/v2.14.0/docs/releases/v2.14.0.md#L7-L15) describe on-demand TMU decompression of K/V inside FlashAttention for Qwen4-35B-Alembic-v5 and an experimental BC6H alternative. The [public release](https://github.com/xero00000/expert-streaming-engine/releases/tag/v2.14.0) is dated 29 December at 02:00 UTC, before local codec commit `f4af3f3f` at 18:29 UTC and hardware benchmark commit `6d81e9a3` at 18:34 UTC that day. These timestamps establish a public precedent. They do not establish who first conceived the method. No performance or quality figure from ESE is treated as independently verified.

| Evidence | ESE v2.14.0 | Spinor V8 | Surviving distinction |
|---|---|---|---|
| [Block format](https://github.com/xero00000/expert-streaming-engine/blob/v2.14.0/ggml/include/ggml-tmu-kv.h#L9-L28) and [codec](https://github.com/xero00000/expert-streaming-engine/blob/v2.14.0/ggml/src/ggml-tmu-kv.cpp#L130-L175) | 128 scalars, Walsh–Hadamard rotation, FP16 scale, four signed BC5 blocks. 66 B. | Same scalar count costs 64 B. Each block covers four times by four complex channels. Real and imaginary values have separate BC4 endpoint pairs. | No external scale or extra mixing transform. That saves **2/66 = 3.03%** of this particular encoded payload. Different models and grouping preclude a direct quality comparison. |
| [CUDA storage and texture objects](https://github.com/xero00000/expert-streaming-engine/blob/v2.14.0/ggml/src/ggml-cuda/tmu-kv.cu#L240-L318) | Signed compressed resource views, point samples, surface writes. | Direct `CU_AD_FORMAT_BC5_SNORM` array, staged copies, point or linear reads. | Same basic hardware decoding idea. The different resource API and the complex channel interpretation are implementation choices. |
| Pooling | I found point sampling on this path. | Neighboring times are adjacent texels, so one midpoint lookup can average a pair. | A plausible implementation delta. Its advantage over explicit averaging must be measured. |

The CUDA [driver format enumeration](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TYPES.html) and the local format probe support `0x9a` and the tested two-channel configuration. The GPU **encodes** these blocks with CUDA code and **decodes** them through the texture unit. This does not demonstrate a hardware encoder, free bandwidth, or that all competing workloads leave texture units idle. I could not verify a separate publication named *TextureKV* for this exact idea. ESE alone defeats the broad priority claim.

### Prior-art matrix

| Proposed contribution | Closest relevant work and overlap | What V8 would have to add |
|---|---|---|
| Repurpose graphics codecs for neural data | [Sharma et al., Hot Chips 2017](https://old.hotchips.org/wp-content/uploads/hc_archives/hc29/HC29.23-Posters-Pub/HC29.23.p10-Texture-Compression-Sharma-GeorgiaTech-v02.pdf) studied ASTC for DNN weights. [Texelator](https://github.com/hp0303/Texelator) uses BC4 weight reads for LLM inference. [Neural texture compression](https://arxiv.org/abs/2305.17105) uses neural networks to encode/decode materials, a different direction. [Block-compressed neural features](https://arxiv.org/abs/2311.16121) put neural features in GPU-native compressed formats. | Distinguish streaming K/V from fixed weights and graphics features. ESE already does streaming KV. |
| Unit vectors enable scale-free BC5 | [QKNorm](https://arxiv.org/abs/2010.04245) normalizes per-head Q/K. [nGPT](https://arxiv.org/abs/2410.01131) uses hyperspherical representations. [PolarQuant](https://arxiv.org/abs/2502.00527) codes coordinate pairs via radius and angle. | V8's normalized V and post-rotation real/imaginary pairing simplify packing. There is no comparison with simply pairing adjacent real features, separately reshuffling the two channels, or applying a scale to the same model. BC5 codes both channels independently. |
| Recent FP16, older quantized memory | [KIVI](https://arxiv.org/abs/2402.02750) keeps a recent full-precision residual and groups K and V differently. [KVQuant](https://arxiv.org/abs/2401.18079) studies pre-RoPE keys, outliers and low-bit grouping. [Compressive Transformer](https://arxiv.org/abs/1911.05507) maintains recent and compressed older memory. | The ring, four-row commit and CUDA graph integration are specific. Their memory, accuracy, branch and throughput advantages need matched tests. |
| Avoid transformations or extra metadata | [QuaRot](https://arxiv.org/abs/2404.00456) uses rotations to manage outliers. [SpinQuant](https://arxiv.org/abs/2405.16406) learns rotations. [QJL](https://arxiv.org/abs/2406.03482) uses a sign sketch for inner products. [TurboQuant](https://arxiv.org/abs/2504.19874) supplies data-independent rotational quantization and inner-product estimation. | Compare total effective bits, writes, dequantization, latency and error at equal quality. The word “spin” does not establish technical equivalence. |
| Protect important history | [ZipCache](https://arxiv.org/abs/2405.14256) gives salient tokens higher precision. [GEAR](https://arxiv.org/abs/2403.05527) combines low-bit, low-rank and sparse corrections. [PyramidKV](https://arxiv.org/abs/2406.02069) varies per-layer allocation, [SnapKV](https://arxiv.org/abs/2404.14469) selects via an observation window and [H₂O](https://arxiv.org/abs/2306.14048) keeps heavy hitters and recent entries. | V8 selects the resolution of a read while retaining every row. Eviction and variable-bit methods address a different memory budget. |
| Entropy or surprise changes granularity | [SirLLM](https://arxiv.org/pdf/2405.12528) already uses observed token self-information for cache retention. [InfoKV](https://arxiv.org/abs/2606.26875) combines uncertainty with attention and representation change. [SeKV](https://arxiv.org/abs/2606.31145) uses high-surprisal boundaries, summaries and learned recovery of fine detail. | The particular fixed four-byte mask needs no training. Evaluate the selector against alternative gates at equal read cost. |
| Byte patching and tokenizer-free execution | [MEGABYTE](https://arxiv.org/abs/2305.07185) uses fixed byte patches. [BLT](https://arxiv.org/abs/2412.09871) allocates computation using predictive entropy. [H-Net](https://arxiv.org/abs/2507.07955) learns dynamic chunking. [SpaceByte](https://arxiv.org/abs/2404.14408) schedules extra computation at boundaries. [MambaByte](https://arxiv.org/abs/2401.13660) models raw bytes with a state-space model. | Here every byte still enters the network, receives a prediction and writes KV. Only an old-history attention read changes. Call this **adaptive cold-KV pooling**. |
| Merge K/V and compensate scores with `ln M` | [ToMe, Eq. 1](https://arxiv.org/pdf/2210.09461) adds log cardinality. [WeightedKV](https://arxiv.org/abs/2503.01330), [D2O](https://arxiv.org/abs/2406.13035) and [SelKV](https://arxiv.org/abs/2607.16213) cover weighted or selective KV merging and compensation. [Learning to Correct Attention Output](https://arxiv.org/abs/2612.43487) treats the errors of mean K/V and more complete corrections. | The new candidate is temporal midpoint sampling of signed BC5, with a simple gating rule. Arithmetic mean and log multiplicity are established ideas. |
| Bilinear hardware as an arithmetic unit | NVIDIA's [box-filter discussion](https://developer.nvidia.com/gpugems/gpugems/part-iv-image-processing/chapter-24-high-quality-filtering) and [linear-fetch construction](https://developer.nvidia.com/gpugems/gpugems2/part-iii-high-quality-rendering/chapter-20-fast-third-order-texture-filtering) describe this use of texture hardware. Neural feature filtering is also established in graphics. | Show a benefit over two point reads and an explicit mean inside the same attention algorithm. The submitted code creates no mip chain and issues no LOD selection. |
| Exact tiled softmax and split decoding | [FlashAttention](https://arxiv.org/abs/2205.14135) tiles attention with online softmax. [Flash-Decoding](https://pytorch.org/blog/flash-decoding/) parallelizes over context and merges rescaled partials. | Count final reduction, compare split schedules, and separate the effect of skipping. Using more blocks to fill a GPU is a baseline optimization. |
| Decay and early termination | [ALiBi](https://arxiv.org/abs/2108.12409) supplies a distance penalty. [Receptive-field analysis](https://arxiv.org/abs/2212.10356) studies the effective horizon. [Quest](https://arxiv.org/abs/2406.10774) bounds page scores. [BLASST](https://arxiv.org/abs/2512.12087) uses running-maximum thresholds to skip softmax work and values. [ART](https://arxiv.org/abs/2606.00024) terminates on small output updates. | V8's positive, content-dependent increments give a useful monotone scan property. A sound bound on the *decoded* vectors and total residual is missing. |
| Certified bounds and branch-and-bound | [RBS-Attention](https://arxiv.org/abs/2609.20971) uses radius information. [Canopy](https://arxiv.org/abs/2612.21620) bounds retained attention mass using balls and ranges. [Penumbra](https://arxiv.org/abs/2612.23910) uses low-bit shadow keys with error norms and deterministic branch-and-bound. | Merely invoking Cauchy–Schwarz does not establish novelty. A cheap, correct certificate that exploits this decay and this codec could be investigated. |

I also found secondary listings for [BNB-Attention](https://acceptodds.com/papers/iclr2027-60075) and [MipKV](https://lacuna.tiptreesystems.com/work/mipkv-a-sparsify-then-recover-paradigm-for-accelerating). Their OpenReview pages challenged automated access. I did not rely on a publication status, proof or performance result from either listing. I found no verified earlier implementation of the **exact** V8 combination. The empirical tests below are what prevent that narrow combination from clearing the gate.

## A. How much speed and fidelity survive fair controls?

### The CPU comparison is a useful proxy with two confounds

I reproduced the original `0.06647 / 0.02570 = 2.59` ratio. The original Q3 uses pre-RoPE per-channel keys in 64-time groups, per-token values and FP16 endpoints. That costs **56 B** per head per position for K+V. BC5-A uses **64 B**, post-RoPE keys and much smaller groups. I reran post-RoPE Q3 at the same 64 B by using two FP16 endpoints per 32 scalar samples, varying the time × channel shape independently for the real and imaginary planes, with the same shape for K and V.

| CPU codec | B per head | Relative L2 of attention output |
|---|---:|---:|
| Original asymmetric Q3 | 56 | 0.06647 |
| Q3, 4 × 8 | 64 | 0.03291 |
| Q3, 32 × 1, best of six shapes on this sample | 64 | 0.03111 |
| BC5-A, 4 × 4, gain 1 | 64 | 0.02570 |

A **1.21× error ratio** survives against the best of that small sweep. Selecting the best on the test sample makes this exploratory. The [CPU source](../../microllm/v8/test_bc5_spinor_codec.c) skips the n-gram component (line 188), uses raw sharpening parameters with `1e-4` (295–299), and scores only the final 128 of 1,024 queries with simple dot-product attention (352–389). The [engine](../../microllm/v8/v8_engine.h) transforms sharpening and beta (81–86). The [live kernel](../../microllm/v8/v8_stream.cu) uses `SHARP_EPS = 1e-5`, learned decay and additional normalization. The proxy's complete blocks can include later positions when scoring partial blocks. All 1,024 positions would still be hot in the real engine. This is a checkpoint-derived proxy. A direct cold-path trace would need the full computation above. See [original run](data/raw/codec_original.log), [matched-rate sweep](data/raw/codec.log) and [control source](experiments/codec.c).

### Dense single-query kernel

The [original benchmark](../../microllm/v8/bench_bc5_kv.c) generates synthetic queries, keys with a planted match, sinusoidal values and fixed head temperatures (335–401). It times a single layer of eight heads. The memory column multiplies by twelve. [Both original kernels](../../microllm/v8/v8_bc5_kv.cu) launch only one 256-thread block per head. The FP16 path has coalesced 32-bit complex-pair reads and the TMU path unrolls four rows. Neither has the live decay or early stopping. The **eight-block grid** is the main fairness problem. Merely unrolling the FP16 loop did not fix it.

I added four-row unrolling, split scans with a final log-sum-exp merge for all three formats, and aligned `uint4` FP16 reads with eight lanes per row. I swept 4, 8, 16, 32, 64 and 128 splits. Each of 28 variants per length had a warm-up and 11 shuffled CUDA-event rounds. I fixed each format's winner from pass one and report fresh pass-two medians, including the merge. Relative L2 against each format's own unsplit output stayed below 0.000002 in pass two.

| Context | Supplied speedup | FP16 µs (splits) | BC5 TMU µs (splits) | TMU vs FP16 | Both at 8 splits | TMU vs split software BC5 |
|---|---:|---:|---:|---:|---:|---:|
| 8 KiB | 2.41× | 16.52 (32) | 18.65 (32) | 0.89× | 0.72× | 3.07× |
| 32 KiB | 6.11× | 241.56 (32) | 64.52 (64) | 3.74× | 2.81× | 3.30× |
| 64 KiB | 5.75× | 480.46 (8) | 128.14 (128) | 3.75× | 2.72× | 3.33× |

This is real long-scan throughput on repeated buffers. It excludes cache construction and the rest of the model. The 8 KiB FP16 working set here is only 16 MiB, with different cache behavior possible. Synthetic BC5 TMU output relative L2 vs FP16 was **0.14778, 0.13222, 0.05781**. The often cited `0.000234` is the *maximum absolute difference of the software and TMU attention outputs* at 64 KiB. It measures neither FP16 fidelity nor per-texel rounding. See [supplied log](../../microllm/runs/v8/bench_bc5_kv.log), [selected results](data/micro_selected.csv), [all medians and quartiles](data/micro_summary.csv), [GPU checks](data/raw/micro_repeat.stderr) and [split kernels](experiments/split.cu).

### Full 12-layer byte engine

I kept the same hot ring, eight splits, newest-first scan, G values, heuristic early exit and Lazy-V for both formats. A private FP16 cold array bypasses BC5 encoding and array copies. A second FP16 version stores data head-major and reads four complex coordinates per lane with `uint4`. Four eight-lane groups process four rows per warp, using a prefix maximum to preserve the order of eligibility decisions. I gave BC5 the same schedule, fetching four interleaved coordinates per lane. Floating-point reduction order changes. On the 16 records, vectorized FP16 differed from full-window FP16 by **+0.00000094 BPB** overall, with four fewer correct next-byte predictions. Vectorized BC5 differed from vectorized FP16 by **+0.000203 BPB** (paired 95% interval −0.000057 to +0.000459). See [private FP16 storage](experiments/raw_kv.cu), [scheduler](experiments/vector_live.cu) and [generation script](scripts/vector_live.py).

| Context | Same scalar loop, raw FP16 | Submitted BC5 point | Vector FP16 | Rescheduled BC5 point | Submitted / vector FP16 | Rescheduled / vector FP16 |
|---|---:|---:|---:|---:|---:|---:|
| 8 KiB | 587 | 869 | 993 | 1,023 | 0.875× | 1.030× |
| 32 KiB | 221 | 375 | 476 | 496 | 0.786× | 1.040× |
| 64 KiB | 186 | 313 | 412 | 423 | 0.759× | 1.026× |

These are median **input bytes/s** for single-byte steps on the same teacher-forced tail, after original T=16 prefill and one warm step. Seven rounds each time 255 steps with normal cache writes, logit readback and synchronization. Prefill, snapshot restoration and compilation are outside the timer. Sampling, compiler tests and branch search are absent. The original 8 KiB full-window tensor-core engine reached 840 bytes/s. The submitted 32→64 KiB point-path increase of **0.53 ms/byte** reproduces. A second BC5 mapping using contiguous coordinates reached 422 bytes/s at 64 KiB. The private scheduling result is an optimization lead. This is one prompt prefix and no vendor-tuned library comparison, so a 2.6% difference warrants caution. [Per-run medians and quartiles](data/speed.csv) · [original engine log](../../microllm/runs/v8/bench_v8_tmu_engine_v3.log)

### Isolate pooling from filtering

The supplied [mipmap harness](../../microllm/v8/bench_tmu_mipmap.c) times only modes 0, 1 and 2 at 64 KiB (143–166). Modes 3 and 4 implement surprise gating. I timed all five, rotating their order over five rounds, then repeated in reverse order. Each saw the same 65,280-byte unpooled prefix and a mask computed during prefill. Of 16,064 eligible prefix groups, 8,048 qualified. Timed gated steps include next-byte loss and one mask-byte transfer per completed group. The 255-step tail never ages into cold memory. The software control retains hardware **BC5 decoding**, substitutes two point samples plus a mean for each linearly filtered pair, and keeps the same grouping and log weights.

| 64 KiB path | Linear, bytes/s | Reverse repeat | Point + software mean | Gain over linear Mip0 |
|---|---:|---:|---:|---:|
| Unpooled Mip0 | 296.4 | 296.5 | 303.2 | — |
| Always pairs | 376.1 | 376.6 | 382.5 | +26.9% |
| Always groups of four | 450.8 | 451.0 | 451.9 | +52.1% |
| Surprise-gated pairs | 328.0 | 328.1 | 333.1 | +10.7% |
| Surprise-gated groups of four | 349.3 | 349.6 | 352.4 | +17.8% |

Relative to the standalone 312.6 bytes/s point path, the adaptive gains shrink to **4.9% and 11.7%**. The unconditional modes that produced the headlines also had markedly worse tail BPB in the [original two-window log](../../microllm/runs/v8/bench_tmu_mipmap.log). Explicit averaging was slightly faster here. Kernel specialization, filter mode and register counts differ, so this does not establish that linear filtering is intrinsically slower. It removes the case for a demonstrated hardware-filter advantage.

## B. Does adaptive pooling improve likelihood or preserve exact retrieval?

### Sampling and causality

The [submitted mipmap test](../../microllm/v8/bench_tmu_mipmap.c) uses two byte windows, records losses during a previous Mip0 pass, and then replays the masks. For each group of four positions `p` it allows pooling only if all four observed next-byte losses `−log₂ P(x[p+1] | x[0..p])` are at most 0.5 bits. This measures realized surprise, unlike the entropy of the whole predictive distribution. The last label arrives one step after the group. This can be causal because the group first becomes fully cold over 1,024 positions later. I tested both frozen Mip0 masks and masks computed from each arm's own predictions as those labels became available. The shipped Q4 cold prefill kernel ignores pooling. For teacher-forced quality, I parallelized the existing T1 equations across independent query blocks and checked whole-logit digests against single-byte execution. The shipping speed results never use this acceleration.

There is also an endpoint error. The test file is 8,570,525 bytes. Both [the two-window code](../../microllm/v8/bench_tmu_mipmap.c) and [the four-window TMU code](../../microllm/v8/bench_v8_tmu_engine.c) can use `data[len]` as the final target. A mapped partial page can make that look plausible. It is outside the file. The [FP16 evaluator](../../microllm/v8/eval_bc5_bpb.c) backs up one position. With the same valid four starts I get **0.497798 FP16 vs 0.498327 BC5**, a difference of +0.000529 BPB, and 89.615% vs 89.603% next-byte accuracy before rounding. The logged 0.49836, +0.00056 and identical rounded accuracy are not an exact matched-window comparison. On the corrected two windows, tail BPB is 0.413117 → 0.411917 / 0.413630. Even a one-byte alignment change reverses the four-byte result. The original log itself shows 90.66% for gated pairs and 90.70% for Mip0 and gated fours. [Window replay](data/legacy.csv) · [FP16 and simulated log](../../microllm/runs/v8/eval_bc5_bpb.log)

### Sixteen distinct records, Base-8K

I sampled 16 of 212 eligible NUL-delimited records without replacement (seed 20261229), using the first 8,192 inputs and one valid next label per record. The tail is positions 4,096–8,191 inclusive, 65,536 predictions overall. Each comparison below pairs identical records. The intervals are descriptive 95% percentile bootstraps over records, 20,000 resamples with seed 8327633. They do not account for threshold selection on this corpus or multiple comparisons. Byte-level independence would badly overstate precision.

| Arm | All BPB | Tail BPB | Tail change vs unpooled BC5 [95% interval] | Tail worse | Tail top-1 |
|---|---:|---:|---:|---:|---:|
| Full-window FP16 | 0.739190 | 0.667390 | −0.000056 [−0.000446, +0.000335] | — | 86.208% |
| Unpooled BC5 | 0.739385 | 0.667446 | reference | — | 86.189% |
| Live pairs | 0.742362 | 0.672202 | +0.004756 [+0.002708, +0.007118] | 14/16 | 86.075% |
| Live fours | 0.743659 | 0.674134 | +0.006688 [+0.004093, +0.009854] | 16/16 | 86.037% |
| Frozen pairs | 0.742543 | 0.672525 | +0.005079 [+0.002899, +0.007653] | 14/16 | 86.061% |
| Frozen fours | 0.744061 | 0.674858 | +0.007412 [+0.004391, +0.011304] | 15/16 | 86.015% |
| Shuffled pairs | 0.751405 | 0.685423 | +0.017977 [+0.012843, +0.023561] | 16/16 | 85.788% |
| Shuffled fours | 0.755596 | 0.691170 | +0.023724 [+0.016681, +0.031568] | 16/16 | 85.661% |

- **Unpooled BC5 looks promising.** The all-position change vs FP16 is +0.000195 [−0.000070, +0.000448] BPB. Without a predeclared noninferiority margin this is not proof of equivalence.
- **Adaptive pooling costs accuracy.** Live pairs and fours lost 75 and 100 correct tail predictions respectively. Two-sided paired sign tests give p = 0.00418 and 0.0000305. With the original evenly spaced rule extended to 16 windows, frozen tail changes were +0.001521 [−0.000416, +0.003607] and +0.003238 [+0.000663, +0.006059]. The first interval includes zero. Content and alignment matter.
- **Surprise does contain information.** Shuffling each frozen mask among the eligible quads preserves its count and does more damage. This is a single offline permutation per record. It matches the final count, not the number of times a group is visited, its age or its compute cost. Live pairs and fours classified 41.27% and 41.17% of the 1,792 eventually cold groups per record as coarse. The cited 53% includes groups that never went cold and comes from different windows.
- **Overlap sensitivity.** I searched every offset of the [base and mixed training files](data/training.sha256) for each nonoverlapping 128-byte block in the test inputs. All 1,024 sampled blocks were distinct. Six matched `blood_train_v5.bin` across three records and zero matched the long-context or algorithm packs. This could be shared boilerplate. Dropping the three records leaves live tail penalties of +0.003575 (11/13 worse) and +0.005002 (13/13 worse). This limited exact-match check cannot certify training independence.

[Record IDs and offsets](data/windows.tsv) · [paired summaries](data/documents.csv) · [raw live rows](data/raw/docs_live.csv) · [sampling and overlap sensitivity](data/sensitivity.csv) · [exact block audit](data/overlap.csv)

### Reconstruction of the claimed needle gain

I recovered the original invocation and reconstructed the inputs from [the live-suite generator](../../microllm/v8/eval_p1_8k_live.py). It selected jobs **12, 13, 18, 24** on `v8_p1_multiast_8k/model.bin` (P1), concatenated prompt and answer, padded each with newlines to 8,193 bytes, and ran the all-position evaluator. This repeats case 0 three times and uses only two case identities. The hybrid was `V8_BC5_KV_SIM=3`, a software rounding simulation in the full 8 KiB FP16 ring, with T1 execution. It did not exercise native texture reads. My [reconstruction](scripts/targets.py) and [disjoint scoring code](experiments/padded.h) recover both headline values.

| P1, four padded cases | All 32,768 BPB | Prompt 22,423 BPB | Padding 10,142 BPB | Answer 203 BPB | Answer hits |
|---|---:|---:|---:|---:|---:|
| FP16 | 0.385464 | 0.532099 | 0.034393 | 1.728037 | 142 |
| Simulated hybrid | 0.385003 | 0.531285 | 0.034323 | 1.747089 | 140 |
| Actual TMU unpooled | 0.384102 | 0.530087 | 0.034343 | 1.733076 | 140 |
| Actual TMU, live pairs | 0.392884 | 0.543043 | 0.033985 | 1.737458 | 141 |
| Actual TMU, live fours | 0.392987 | 0.543516 | 0.033943 | 1.703810 | 142 |

The simulated hybrid saves 18.26 bits on prompts and 0.72 bits on padding but **loses 3.87 bits on the answers**. Equal aggregate 93.43% top-1 accuracy hides two fewer correct answer bytes. The apparently favorable result for live fours on 203 target bytes is also too small to establish a retrieval benefit. [Breakdown](data/packed.csv) · [FP16 by case](data/raw/packed_fp16.csv) · [simulation by case](data/raw/packed_sim.csv)

### Target-only likelihood and free generation

I rescored all 18 far cases of that live suite. I also used the separate [retrieval probe](../../microllm/v8/probe_8k_retrieval.py) with eight families at nominal 4,096, 6,144 and 7,200 bytes. Padding ends at a line boundary and signatures add length. [Metadata](data/probes.json) records the actual target starts. For a stronger test I replaced each helper and all three fields with seeded, equal-length random letters in the header and answer, checking that the intervening prompt contained none of those strings. This breaks the class-to-helper name hint. All 24 original field words occur in the base corpus. The 8 original class names and 8 helpers did not occur as whole identifiers in the five packs checked. Two of the 72 random field words occurred. See [identifier audit](data/identifier_hits.csv).

Each arm scored only the gold body after the final opening brace and newline. I restored the same prefix and generated greedily for exactly the gold body length, without using gold suffix bytes as inputs. Each table entry is mean per-episode **teacher-forced body BPB / correctly ordered generated field slots**. Fields are the first three `p.name` occurrences in order, out of 72 slots for 24 episodes or 54 for 18. Exact-body matching includes whitespace. No model generated a correct helper anywhere as a whole identifier, even under a permissive metric.

| Suite and model | FP16 | BC5 | Live pairs | Live fours | Exact bodies per arm |
|---|---:|---:|---:|---:|---:|
| Live generator, P1 | 1.747 / 0 | 1.751 / 0 | 1.744 / 0 | 1.717 / 0 | 0/18 |
| Retrieval probe, Base | 1.698 / 0 | 1.687 / 0 | 1.693 / 0 | 1.683 / 0 | 0/24 |
| Random identifiers, Base | 3.298 / 0 | 3.266 / 0 | 3.233 / 0 | 3.197 / 0 | 0/24 |
| Retrieval probe, P1 | 0.805 / 39 | 0.825 / 33 | 0.847 / 36 | 0.839 / 38 | 0/24 |
| Random identifiers, P1 | 1.869 / 28 | 1.846 / 30 | 1.776 / 31 | 1.719 / 34 | 0/24 |

The [original live VM results](../../microllm/runs/v8/eval_p1_live_v8_p1_ma8k.json) independently show 0/18 far successes on that suite. My greedy field test is a different metric. With only the hot 1 KiB enabled, P1 body BPB rose to 2.232 on the live suite and 2.425 on the retrieval probe, with zero correct fields. Some signal clearly travels through long memory. P1 retrieves some individual fields even after removing the two random field names found in training. The corresponding counts are 28, 30, 31 and 34 out of 70. All four arms failed all 22 fully unseen-name bodies.

The sign of the P1 pooling effect on BPB depends on the prompt and identifier distribution. Treat the six or eight families as clusters. On the ordinary P1 probe, the live-four field-slot difference vs unpooled BC5 was +6.9 percentage points, with a descriptive case-bootstrap interval of −1.4 to +15.3. **The exact-body endpoint is at its floor.** These data show neither that pooling preserves exact retrieval nor that it breaks a working exact retriever. A functioning positive control is essential. [Distance breakdown and additional checkpoint checks](data/retrieval.csv) · [case-level results](data/retrieval_cases.csv) · [field-slot checks and clustered intervals](data/fields.csv) · [unseen subset](data/absent_fields.csv)

## C. What is exact, and what occupies memory?

### A four-row counterexample to the 1.10 bound

The [live encoder and attention code](../../microllm/v8/v8_stream.cu) are the relevant definitions (363–412, 415–515, 548–624 and 693–728). Each vector has 32 complex coordinates, hence 64 real scalars. An ideal unit vector has scalar RMS 1/8. This controls the input norm. Quantization can increase it. The live implementation also uses epsilon normalization, rotation and FP16 packing.

Take a unit query and four unit keys. In each of the eight groups of four complex coordinates use the following values in **both** the real and imaginary channels.

| Vector | Four successive scalar values in each plane |
|---|---|
| Query, key 0 and key 3 | +1/8, +1/8, +1/8, +1/8 |
| Key 1 | −1/8, −1/8, −1/8, −1/8 |
| Key 2 | +1/4, 0, 0, 0 |

The constant rows have squared norm `64/64 = 1`. Row 2 has `8 × 2 / 16 = 1`. All numbers are exactly representable in FP16. Each BC4 plane has signed endpoints 32 and −16 after multiplying by 127 and rounding. For +1/8 the encoder chooses step 2, stored code 3. The ideal ramp gives

$$
\hat k_i=\frac{5(32)+2(-16)}{7\cdot127}=\frac{128}{889},\qquad
\operatorname{Re}\langle q,\hat k\rangle=\|\hat k\|_2=\frac{1024}{889}\simeq1.151856.
$$

The [CPU round trip](data/raw/codec.log) agrees. The [hardware test](experiments/micro.c) encodes into a real CUDA array through the supplied GPU codec. The first BC4 word was `6dbdb02496dbf020`. Both point and linear filters at texel centers returned **0.146488845** per component, producing **1.171910763** for the dot in [run one](data/raw/micro.stderr) and [run two](data/raw/micro_repeat.stderr). This also disproves bit-exact CPU emulation of the hardware ramp. BC5 is a block format, not an IEEE floating-point codec.

A concrete decision mismatch follows. With beta 10, running peak 0 and decay gap 29.3, the kernel tests `11 − 29.3 = −18.3 < −18` and would break. The measured row-3 score is about `−17.581`, which passes its own Lazy-V threshold. This is a constructed violation of a universal claim. I did not establish that this particular configuration occurred in the corpus.

**What monotonicity really gives.** In exact arithmetic each positive softplus increment makes G nondecreasing. The newest G in a group bounds the older entries' decay contribution. For a stopping test one also needs a valid upper bound for every unread decoded key norm, the actual query norm, rounding error and, when pooling, the largest remaining log multiplicity. A conservative score bound would have the form

$$
U=|\beta|\,\|q_{\rm stored}\|_2 B_{\rm unread}
 -(G_{\rm now}-G_{\rm top})+\log M_{\rm max}+\delta_{\rm arithmetic}.
$$

A suffix maximum of certified decoded norms could supply B. A bound on the original vectors alone cannot. For perspective, under *ideal* nearest-ramp decoding a loose bound follows from the 16 real-plane tiles per head across four rows. For tile range $r_b$, each scalar error is at most $r_b/14+1/254$ by endpoint rounding and nearest choice, including coincident rounded endpoints because one is retained. The sum of squared ranges is at most 8 since $(a-b)^2\le2(a^2+b^2)$ and the four rows have total energy 4. Each row contains four scalars per tile. Thus $\|\hat k\|_2\le1+2\sqrt{8}/14+8/254<1.436$. This derivation deliberately excludes real TMU interpolation error and floating arithmetic. **Do not replace 1.10 with 1.436 in production on this evidence.**

Even an admissible score bound would only make the threshold decision safe. Skipping a finite term loses nonzero softmax mass. Conditional on a sound cutoff, at most 64,512 singleton cold terms each below $e^{-18}$ relative to a retained peak could still sum to about $9.83\times10^{-4}$ of that peak. With discarded unnormalized mass W, retained mass Z and bounded values of norm at most V, the output norm error is at most $2V W/(Z+W)$ by comparing the two weighted means. That gives no automatic downstream BPB guarantee. Pooled terms have a separate approximation error.

**Practical check.** I disabled both the break and Lazy-V, preserving invalid-row masks, over the same 16 records. Compared with their heuristic counterparts, dense unpooled / pairs / fours had different full-logit digests on **2 / 2 / 7** records. Mean tail BPB shifted by +0.000000092 / −0.000000154 / +0.000000812, with net hit changes 0 / −1 / +1. These jointly disabled tests measure the whole approximation and compiled path. They do not isolate a particular bad break. [Dense controls](data/raw/docs_dense.csv) · [aggregates](data/documents.csv)

### What the texture filter computes

At a column center and vertical midpoint, one linear lookup per complex column reads a neighboring pair. Four rows use two such lookups and an arithmetic average. K, V and G are averaged, then `ln 2` or `ln 4` is added to the score. Both modes halve the number of K texture lookups for a completely pooled four-row group. The numbers of dot products and exponentials fall to one half or one quarter. V reads also depend on the skip decision. Lookup count does not determine bytes read from DRAM.

Even with ideal linear interpolation, this approximation has a precise failure mode. For scores $s_i$, replacing the group by $\bar s+\log M$ omits $\log(\frac1M\sum_i e^{s_i-\bar s})\ge0$ of log mass. The exact conditional value is the score-weighted mean, while the kernel uses a plain mean. For two scores $\bar s\pm d$ the missing terms are $\log\cosh d$ in the log mass and $(v_1-v_2)\tanh(d)/2$ in the value. Equality holds for equal scores. Low next-byte surprise does not imply equal future attention scores. These are standard identities, also discussed in the [KV correction literature](https://arxiv.org/html/2612.43487v1).

### Allocation accounting

A 32-complex head has 128 scalar components across K and V. FP16 needs 256 B and BC5 needs 64 B amortized, including endpoint bytes. With 12 layers and eight heads this is 24,576 vs 6,144 B per input byte. The FP32 prefix decay G adds 384 B in either matched cold tier. The [allocator](../../microllm/v8/v8_engine.h) creates the full arrays for capacity C in addition to the hot ring (286–359), even for positions also present in the ring.

| Capacity | BC5 K+V | G | Hot state + BC5 + G | Hot state + raw FP16 + G | Ratio |
|---|---:|---:|---:|---:|---:|
| 8 KiB | 48 MiB | 3 MiB | 79.57 MiB | 223.57 MiB | 2.81× |
| 32 KiB | 192 MiB | 12 MiB | 232.57 MiB | 808.57 MiB | 3.48× |
| 64 KiB | 384 MiB | 24 MiB | 436.57 MiB | 1,588.57 MiB | 3.64× |

The [printed comparison](../../microllm/v8/bench_v8_tmu_engine.c) omits G for FP16 and labels the sum total VRAM (132–137). The matching 8 KiB *single-ring* baseline is a different implementation. Its [VState is 211,271,968 bytes](data/raw/speed8_full.stderr) vs [29,962,528](data/raw/speed64_point.stderr) for the hot ring, a **7.05×** snapshot ratio. A copied VState excludes shared cold arrays. Snapshot size alone does not establish restoration safety if a branch overwrites earlier cold rows on wrap.

Additional allocations include packed weights (53.12 MiB), the hot execution buffer (6.41 MiB), two 192 KiB staging areas, a 216-byte device descriptor, rotor arrays, model data, graphs, CUDA overhead and any extra snapshots. Device-wide usage rose from 1,068 to 1,476 MiB on enabling 64 KiB BC5 and to 2,628 MiB in the [matched raw run](data/raw/speed64_vector.stderr). These are global snapshots, not process peaks. **Pooling allocates the same arrays** plus a one-byte-per-four-positions mask (16 KiB at 64 KiB). No 8× or 16× compacted cache exists. The hot/BC5 implementation also accepts capacities divisible by 16, while reads use `index & (C−1)`, requiring powers of two for modulo equivalence. All measured sizes satisfy that condition.

## D. What would justify reopening the gate?

A 27,504,006-parameter byte model trained chiefly on Blood and tested on one laptop can support a narrow systems result. It cannot establish general LLM performance or the superiority of complex features. The [8 KiB training log](../../microllm/runs/v8/pretrain_12l_27m/stage5b_8k.log) shows 8,192-byte training. Timing the end of a 65,536-byte prefix establishes execution at that depth. It does not establish use of distant content. Learned decay could be doing most of the work. A run on Qwen by itself would repeat the strongest existing public example.

I would reopen review only after **one** of the following hypotheses wins against its simplest alternative.

1. **A measurable systems advance over ESE-style BC5.** On the same model, compare direct packing with scaled/FWHT BC5, ordinary real-coordinate pairing, shuffled pairing, equal-bit groupwise quantization, and an optimized split or vendor FP16 implementation. Match hot area, decay, approximation policy, batching and effective storage. Measure actual peak and incremental memory, prefill, commit, decode and long-running wrap/branch correctness. A representative open Qwen or Llama model plus the custom model, varied heads and a second device would support transfer. Ordinary RMS normalization alone does not force every scalar into [−1, 1].
2. **A certified approximation with a useful runtime gain.** Prove a post-decode bound covering stored query norm, filter precision, log multiplicity and rounding. Bound accumulated discarded mass or output error and keep a dense fallback. Demonstrate the error–latency trade-off against dense, Lazy-V alone, break alone, both heuristics and an existing threshold or certified method. Include extremal vectors, real multi-layer traces, and counts of keys, values and bytes actually skipped.
3. **Pooling that beats a simple implementation at matched quality.** Compare hardware filtering against explicit means, a recent-window or strided baseline, a shuffled gate, and similarity- or score-based merging. Fix the threshold on validation data. Report throughput and quality for the **same** policy, including the gate, prefill and any fallback. If claiming extra memory savings, first build and measure the compaction and indexing path.

For any route, set a practically meaningful accuracy or BPB tolerance **before** evaluation. Use independent documents, multiple contexts and confidence intervals. Demonstrate a positive FP16 identifier-retrieval baseline above both chance and hot-only, randomize identifiers and filler, counterbalance byte alignment, and test retrieval at the lengths being advertised. For an open-model claim, add varied tasks such as [RULER](https://arxiv.org/abs/2404.06654) and [LongBench v2](https://arxiv.org/abs/2412.15204). Report prompt count, exact matches and per-distance degradation. A null test at zero recall cannot establish noninferiority.

## Reproducibility and limits

The audited source was present at `294ec69407a18ce09d3770587357f85b53e82c95`. The [input digests](data/inputs.sha256), [other checkpoints](data/alternate.sha256), [training files](data/training.sha256) and [target reconstruction](data/targets.sha256) identify the actual inputs. See [how to verify or rerun the controls](README.md), the [56 invocations](data/jobs.tsv) and the [interactive comparison](controls.html).

- I checked `pgrep`, process names and GPU memory before CUDA launches, serialized the jobs and limited each to 165 seconds. All 56 successful controls started with 417 MiB in use. The longest took 78.11 seconds. After other desktop usage rose to 1,130 MiB, the [guard declined a supplementary FP16 repeat](data/raw/speed64_vector_repeat.failed). The main 64 KiB vectorized FP16 result contains seven rounds. The BC5 reschedule also had a later repeat, but desktop allocation changed during that run. The comparison uses the original runs. Timings quantify repeatability on this device and prefix, not variability across requests.
- The [submitted parity test](../../microllm/v8/bench_v8_tmu_engine.c) prints six decimal places and checks 256 initial positions and 64 positions beginning at 2,048. My whole-logit FNV-1a digests matched for one 8 KiB record for T1 vs the parallel quality path in all three modes, for two records for unpooled stock Q4 vs that path, and for the two private vectorized single-query controls on one record each. This checks sampled executions. It does not prove all-length parity or equivalence to FP16. The [point-kernel diagnostic](data/raw/speed64_point.stderr) reported 38/60 registers and zero local bytes per thread for T1/Q4 on this build. No cross-device or profiler claim follows.
- The microbenchmark and engine variants are review-only code. I did not reproduce ESE, test open-model transfer, profile DRAM traffic, establish 64 KiB task accuracy, or validate arbitrary wraparound. These are independent limits on the claims. No paper or publication package was prepared.

**Recommendation.** Keep the unpooled BC5 implementation as an engineering option, qualify the pruning as approximate, and remove the tokenizer, exactness, unconditional retrieval and multi-fold engine speed claims. The most useful next comparison is the direct layout against the scaled ESE-style layout on exactly the same K/V and task.
