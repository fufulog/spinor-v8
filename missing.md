# What is not in this repo

For agents and people picking this up from GitHub. The published repo is a single snapshot of a working tree of about 115 GB; about 0.7 GB of it is here. Sizes were measured on 2026-12-30.

## What needs doing

One thing: a new V8 pretrain. `blood_train_v5.bin`, which the released base was trained on, is getting old, so build a fresh corpus for it instead of trying to reproduce v5. Everything else below is reference.

## Weights

In the [v0.1 release](https://github.com/fufulog/spinor-v8/releases/tag/v0.1) (all `v8_12l_d256_f896_ng65k`):

| Release file | Original path under `microllm/runs/v8/` |
|---|---|
| `spinor-v8-coder-8k.bin` | `v8_p1v4/v8_p1v4_stageB_8k.bin` |
| `spinor-v8-base-8k.bin` | `pretrain_12l_27m/v8_base_8k.bin` |
| `spinor-v8-posttrain-multiast.bin` | `v8_multiast_27m/model.bin` |

Not published:

- `microllm/runs/**/*.bin` (619 files, 56 GB, includes some non-checkpoint data): every other checkpoint, including all intermediate stages in the lineages below.
- `microllm/ckpts/` (50 files, 6.8 GB): earlier model generations (V6, V7 and before).
- `*.opt` optimizer states (0.4 GB). Continuing a run that loaded one will not be exact.

## Regenerating the released weights

Only exact-input reruns have a chance of matching, and bit-exact reproduction has not been tested.

Build the engine from `microllm/` (CUDA GPU required; the runs used an 8 GB RTX 5050). Read [microllm/v8/WIKI.md](microllm/v8/WIKI.md) first:

```bash
gcc -O3 -march=native -Isrc -Iv8 v8/engine_v8.c -o runs/v8/build/engine_v8 -ldl -lm -lpthread
```

All runs use `--arm v8_12l_d256_f896_ng65k` with `--fp16`. `lr / muon` and the other settings below come from the training logs. The logs are not full command lines: check `engine_v8.c` for flag names. Runs 2, 3, 6 and 7 also restored optimizer state (`--opt-load`).

| # | Output | Starts from | Data (+ mix, ratio) | Seed | B × T | Steps | lr / muon |
|---|---|---|---|---|---|---|---|
| 1 | `seg1_2500` | scratch | blood_v5 | 101 | 4×1024 (accum 4) | 2500 | 3e-3 / 3e-2 |
| 2 | `seg2_5500` | 1 | blood_v5 | 102 | 4×1024 (accum 4) | 3000 | 3e-3 / 3e-2 |
| 3 | `seg3_7000` | 2 | blood_v5 | 103 | 4×1024 (accum 4) | stopped at 1500 of 3000 | 3e-3 / 3e-2 |
| 4 | `seg3b_9000` | 3 | blood_v5 | 104 | 4×1024 (accum 4) | 2000 | 1.5e-3 / 1.5e-2 |
| 5 | `v8_base_pure_10500` | 4 | blood_v5 | 105 | 4×1024 (accum 4) | 1500 | 1.5e-3 / 1.5e-2 |
| 6 | `v8_midtrain_10500` | 4 | blood_v5 + `blood_v8_midtrain_algo.bin`, 0.28 | 106 | 4×1024 (accum 4) | 1500 | 1.5e-3 / 1.5e-2 |
| 7 | `v8_base_4k_bridge` | 5 | blood_v5 + `blood_v8_long8k.bin`, 0.45 | 301 | 4×4096, grad-ckpt | 200 | 6e-4 / 6e-3 |
| 8 | **`v8_base_8k`** (released) | 7 | blood_v5 + `blood_v8_long8k.bin`, 0.50 | 302 | 2×8192, grad-ckpt | 500 | 5e-4 / 5e-3 |
| 9 | **`v8_multiast_27m`** (released) | 6 | blood_coder_v3 | 207 | 4×1024 (accum 4) | 700 | 1.2e-4 / 1.2e-3 |
| 10 | `v8_midtrain_8k` | 6 | blood_v5 + `blood_v8_long8k.bin`, 0.55 | 401 | 2×8192, grad-ckpt | 250 | 4e-4 / 4e-3 |
| 11 | `v8_p1v4_stageA_1k` | 10 | blood_coder_v3 | 402 | 4×1024 (accum 4) | 450 | 1.2e-4 / 1.2e-3 |
| 12 | **`v8_p1v4_stageB_8k`** (released) | 11 | blood_coder_v3 | 403 | 2×8192 (accum 2), grad-ckpt | 240 | 9e-5 / 9e-4 |

`loc_w` equals `T` in every run. Runs 9, 11 and 12 use different training packs under the `blood_coder_v3` dataset name (passed with `--train-bin`); see `microllm/v8/build_v8_*packs.py` and the WIKI.

## Training and eval data (`microllm/data/`, 24 GB)

None of it is published.

| Files | How to get it back |
|---|---|
| `blood_train_v5.bin` (3.1 GB), `blood_val.bin`, `blood_test.bin` | **No builder script was found in this tree.** It was assembled from public Blood repositories; `CLUES.md` describes the sources and leak checks. It is dated: for the new pretrain, build a fresh corpus. |
| `blood_train*.bin` (v1–v4), `blood_oss*`, `blood_sft*`, `blood_curr_s*` | Earlier corpora, also not needed for the runs above |
| `blood_v8_midtrain_algo.bin` | `microllm/v8/build_v8_midtrain_pack.py` |
| `blood_v8_long8k.bin` | `microllm/v8/build_v8_long8k_pack.py` (needs `blood_train_v5.bin`) |
| `blood_v8_p1*.bin` | `microllm/v8/build_v8_p1*_packs.py` |
| `blood_coder_v3*.bin` | `microllm/v7/build_coder_v3_data.py` |
| `fw_train.bin`, `fw_val.bin` | `karpathy/fineweb-edu-100b-shuffle` on Hugging Face |
| TinyStories and Shakespeare files | public datasets |

## Tensor dumps and build output

- `microllm/runs/**/*.f32` (7.2 GB, mostly `runs/v8/v7/`): written by the programs in `microllm/v8/` (see the `v7cache`, `warmcache` and `scalar-cache` targets in `microllm/v8/Makefile`). Needs `ckpts/blood_v7_6l_4k.bin`, which is not published.
- `.blood/` stores, `*.ptx`, `*.so`, `*.o`, compiled executables, `__pycache__/`, `chess/.venv/`: rebuild from source.
- `*.rdidx`, `*.srls` indexes: rebuilt by their tools.

## Board-game data

- `chess/X2.npy` (358 MB), `chess/data.npz` (308 MB): `chess/prep2.py` rebuilds `X2.npy` and `chess/prep.py` rebuilds `data.npz` from the included `chess/data.txt`.
- `chess/astra4_cache/` (0.9 GB): `chess/astra4_build.py <name>` builds the binaries, then `chess/astra4_prep.py` rebuilds `root.dat`, `children.dat` and `split.npz`. Trained results in it are not regenerated by those two.
- `othello/opponents/**/*.pth.tar` (64 MB): pretrained checkpoint from `suragnair/alpha-zero-general`.
- `othello/opponents/edax*`: Edax 4.7 binaries and eval data, from the Edax project's releases.
- Images and PDFs (`*.png`, `*.jpg`, `*.pdf`) are ignored everywhere, including figures.

## Third-party repositories to clone

| Path | Source | Commit |
|---|---|---|
| `chess/sf/` | `github.com/official-stockfish/Stockfish` | `84eda06` |
| `c4/pons/` | `github.com/PascalPons/connect4` | `d6ba50d` |
| `evidence/coherence-lattice/` | `github.com/project-89/coherence-lattice` (with submodules) | `1e67381` |
| `microllm/data/blood_repo/` | `github.com/anomalyco/blood` | `d04d1ba` |

## Left out on purpose (other people's material)

Do not add these back to the public repo: captured posts and browser captures (`evidence/raw_1224/`, `evidence/transcript*.md`, `evidence/tweets*.json`, `evidence/images/`, `evidence/FINDINGS.md`) and a copy of a third party's paper (`evidence/cirno_paper/`). Scripts and notes here may refer to them.

## Unfinished work that exists only on the original machine

- The planned `Spinor-V8.2` pretrain was cancelled, not run (see "What needs doing").
- The survival-threshold / Vernier result rests on one seed (501).

## Missing from the repo itself

- No license file. Until one is added, others have no granted right to reuse the code or weights.
- No local git history (one snapshot commit).
- Some docs link to absolute paths on the original machine.
