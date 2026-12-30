# Spinor-V8 research

A small byte-level (no tokenizer) spinor language model, `Spinor-V8-12L-27M`, trained to write [Blood](https://github.com/anomalyco/blood) programs: code, experiment logs, some data, and released weights. The repo also holds earlier board-game experiments (chess, Connect Four, Othello).

## Model

12 layers, width 256, 8 heads, feed-forward 896, byte vocabulary (256), plus a 65K-bucket n-gram table: 27.5M parameters. The arm name in the code is `v8_12l_d256_f896_ng65k`.

## Weights

In the [v0.1 release](https://github.com/fufulog/spinor-v8/releases/tag/v0.1):

| File | What it is | Measured |
|---|---|---|
| `spinor-v8-base-8k.bin` | pretrained base, 8K context | 0.5755 bits/byte on the locked 8K test |
| `spinor-v8-coder-8k.bin` | best 8K coder | 38/88 on the Old-88 Blood suite |
| `spinor-v8-posttrain-multiast.bin` | best posttrain on the Blood suites, short context | 58/88 on Old-88 |

## Run it

Needs Linux, gcc and an NVIDIA GPU with CUDA. Tested on an 8 GB RTX 5050.

```bash
git clone https://github.com/fufulog/spinor-v8 && cd spinor-v8/microllm
mkdir -p runs/v8/build
gcc -O3 -march=native -Isrc -Iv8 v8/engine_v8.c -o runs/v8/build/engine_v8 -ldl -lm -lpthread
gh release download v0.1 -R fufulog/spinor-v8 -p 'spinor-v8-base-8k.bin'
./runs/v8/build/engine_v8 gen --arm v8_12l_d256_f896_ng65k --fp16 \
  --load spinor-v8-base-8k.bin --prompt 'fn main() {' --max-tokens 80 --temp 0.2
```

This is the plain sampling path. The 8K runtime that compiles and runs the model's Blood output is described in the V8 notes.

## What to do next

A new V8 pretrain on a fresh corpus; the one used for v0.1 is getting old. See [missing.md](missing.md), which also lists everything left out of this repo and how to rebuild it.

## Layout

| Path | Contents |
|---|---|
| [microllm/v8/](microllm/v8/WIKI.md) | V8 engine, kernels, data builders, evals. Start with its `WIKI.md` |
| `microllm/` (other folders) | earlier and later model generations and side experiments |
| `evidence/` | experiment write-ups and analysis scripts |
| [CLUES.md](CLUES.md) | research log for the model |
| [MODEL.md](MODEL.md), [RESULTS.md](RESULTS.md), `*_SOLUTION*.md` | the board-game evaluator work |
| `chess/`, `c4/`, `othello/` | board-game code and data |
| `paper/`, `publish/` | write-ups |

This is a snapshot of a working research tree, so some notes use paths from the original machine and not every result can be reproduced from the repo alone. There is no license file yet.
