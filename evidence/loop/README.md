# Spinor loops, specialist memory, and decode limits — measured results

Evaluation lock: [protocol.md](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/loop/protocol.md) (`SHA-256 f2b689ed...dc7d8`) · Roadmap: [ROADMAP.md](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/loop/ROADMAP.md) · Derivation: [BLOCK_MATH.md](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/loop/BLOCK_MATH.md)

All numbers below are verified directly from [comparisons.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/loop/comparisons.csv), [speed.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/loop/speed.csv), [fast-speed.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/loop/fast-speed.csv), [blocks.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/loop/blocks.csv), [continuations.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/loop/continuations.csv), [grading.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/loop/grading.csv), and `microllm/runs/loop/checks/`.

## 1. Clue-sheet verification

Before designing the recurrent loop, both clue sheets were checked numerically against their exact formulas:

- **Sheet 1 (tail sampling):** The variance expression on the sheet already includes the sample count factor $S$; no missing-$S$ discrepancy remains.
- **Sheet 2 (binary-merge tail):** Merging blocks first and subtracting selected rows (`merge_then_subtract`) reduced popcount group-count violations from `45,705` (`split_runs`) to **`0`** across `52,144` tail queries ([merge.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/loop/checks/merge.csv)), with exact KL identity gap `5.24e-15` and mean group count `2.78`. Both variants still lost `+0.172 BPB` on exact-value code attention (`2.9279 -> 3.0996`), motivating exact match grouping rather than value averaging for code.

## 2. Primary BPB results (3-seed average, file-paired 20,000× bootstrap)

Adding a 32-step compiled 4-rail recurrent program over text (`program.c`) plus a 2,048-state complex spinor-phase memory (`field.c`, two fidelity squarings, 16 neighbors/channel) on top of the locked written-full baseline:

| Split & Parent | Bytes | Files | Written-Full BPB | Joint Loop+Spinor BPB | Saved BPB (95% CI) | File Wins |
|---|---:|---:|---:|---:|---:|---:|
| M3 val (seeds 42–44) | 3,892,224 | 242 | 0.54700 | **0.53308** | `0.01391` (`0.01284–0.01494`) | 233 / 242 |
| V5 val (seeds 42–44) | 3,892,224 | 242 | 0.58733 | **0.57409** | `0.01324` (`0.01218–0.01427`) | 235 / 242 |
| **M3 test (seeds 42–44)** | **3,911,680** | **231** | **0.52725** | **0.51262** | **`0.01463` (`0.01338–0.01585`)** | **225 / 231** |
| **V5 test (seeds 42–44)** | **3,911,680** | **231** | **0.56770** | **0.55438** | **`0.01332` (`0.01227–0.01433`)** | **224 / 231** |

Each readout model checkpoint is `641 KiB` (`runs/loop/models/*.bin`). All 256 binary transitions (including 16 noise corners and 8,192 unrolled steps), name transport, generated-byte isolation, and ASan/UBSan checks passed ([program.log](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/loop/checks/program.log)).

## 3. Ablations & "train at 3, run at 4+" check (M3 test, seed 42, ref `0.52728`)

| Arm | Test BPB | Saved vs ref | Wins / 231 | Finding |
|---|---:|---:|---:|---|
| Calibration only (zero loop features) | 0.52734 | `-0.00006` | 104 | Readout alone adds zero gain |
| Fixed text vote (`0.025`, zero learned weights) | 0.52678 | `+0.00049` | 160 | Non-trivial zero-parameter signal |
| Lookup only (`0` loop steps) | 0.52551 | `+0.00177` | 190 | Static bucket match baseline |
| 32-step text loop only | 0.51923 | `+0.00805` | 215 | `+0.00628` over 0-step lookup |
| 32-step text + parent confidence | 0.51855 | `+0.00873` | 221 | Confidence modulation helps |
| Spinor phase memory + confidence (no text) | 0.51913 | `+0.00815` | 224 | Independent gain matching text loop |
| Joint without phase sharpening (`r=0`) | 0.51379 | `+0.01349` | 223 | Two fidelity squarings add `+0.00115` |
| Joint without name-transport channel | 0.51380 | `+0.01348` | 224 | Analogous-rename transport adds `+0.00116` |
| **Complete joint model** | **0.51264** | **`+0.01464`** | **225** | Both memory sources stack nearly additively |

**Frozen 3-step depth extrapolation** (text readout fitted at `steps=3` and frozen during test):
- `steps=3`: `0.52454` (`+0.00274`)
- `steps=4`: `0.52426` (`+0.00027` over 3, 164/231 wins)
- `steps=8`: `0.52419` (`+0.00034` over 3, 114/231 wins)
- `steps=32`: `0.52441` (`-0.00022` worse than 8, 55/231 wins)

Modest extra steps (`3 -> 4 -> 8`) help under a frozen readout before over-extending (`32`) slightly regresses.

## 4. Specialist domain routing and synthetic fact-swap

The `207.5 MiB` training source index was partitioned by source path into four disjoint training-only domain packs: `compiler` (`92 MiB`), `pkg` (`71 MiB`), `std` (`25 MiB`), and `other` (`21 MiB`), sharing the same parent and seed-42 readout:

| Split | Full Index (`207.5 MiB`) | Routed Pack (`21–92 MiB`, shared readout) | Routed Pack (fitted readout) | Deliberately Mismatched Pack |
|---|---:|---:|---:|---:|
| M3 val (242 files) | 0.54702 | **0.54659** | **0.54637** | 0.60810 (`+0.06108`) |
| M3 test (231 files) | **0.52728** | 0.52801 (`+0.00074`, CI overlaps 0) | 0.52791 (`+0.00063`) | 0.58064 (`+0.05336`, 0/231 wins) |

**Controlled synthetic fact swap** ([swap.csv](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/loop/live/swap.csv), 64 conflicting key-value pairs across packs A/B + 16 unknown keys):
- **1 copy/fact:** `64/64` switched prediction; A correct `57/64`, B correct `50/64`, both correct `43/64`; switching back restored `64/64` exactly; `16/16` unknown keys unchanged.
- **16 copies/fact:** `64/64` switched, `64/64` A correct, `64/64` B correct, `64/64` both correct, `64/64` restored, `16/16` unknown unchanged.

Conclusion: swapping domain memory shrinks active footprint `2.3–10×` while keeping nearly full BPB utility, but routing errors are costly (`+0.053 BPB`) and authoritative facts need an exact lookup channel rather than probabilistic repetition.

## 5. Separate code generation and continuations

- **Greedy 64-byte continuations** (231 test files, M3 seed 42): written-full mean prefix `12.671` (`13` exact-64), joint `12.264` (`9` exact-64); file-level comparison: `13` shorter, `204` tied, `14` longer.
- **18-prompt Blood compiler suite** (8 draws × 3 seeds = 432 draws/arm): written-full `116` checked / `2` passed (1 task: `sum_slice`), greedy `13/54` checked; joint `94` checked / `1` passed (`sum_slice`), greedy `9/54` checked.

Prediction-only BPB improvements did not transfer to functional code generation; keep the existing code-generation default unchanged.

## 6. Single-stream decode speed and parallel local kernel

On the RTX 5050 Laptop GPU (`blood_10m_m3.bin`, 1,792 single-stream emitted bytes, 7 repeats):

- **Exact branch-and-bound greedy pruning** (`decode.c`): passed `768/768` exhaustive comparisons, reducing bit-tree evaluations from `255` nodes (`230.3 µs`) to `8.03` nodes (`29.7 µs` full joint head, `11.6 µs` written-only head).
- **Parallel local attention kernel** (`local.cu`): matched the original sequential kernel **bit-for-bit across `609,519,360` float comparisons** (3 streams × 2,349 tokens, including ring wraparound) and reproduced all archived completions identically ([gpu.log](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/loop/checks/gpu.log), [live.txt](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm/runs/loop/checks/live.txt)).
- **Hot-step launch instrumentation** (`cost.c`): one single-byte M3 transition issues **`161` explicit CUDA kernel launches, `242` cuBLAS SGEMMs, and `50` D2D copies**, putting single-byte decode at `763.8 bytes/s` (`1,308.7 µs/byte` parent) and `734.5 bytes/s` (`1,331.7 µs` GPU + `29.7 µs` CPU head).
- **Known-byte block verification ceiling** (`blocks.csv`): `T=32 -> 8,157 B/s` (`3.92 ms`), `T=64 -> 10,886 B/s` (`5.88 ms`), `T=128 -> 13,360 B/s` (`9.58 ms`), `T=256 -> 15,662 B/s` (`16.35 ms`, up `5.4×` from `2,882 B/s`).

See [ROADMAP.md](/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/evidence/loop/ROADMAP.md) for the exact throughput budget and ordered interventions toward `>10,000` emitted bytes/s.
