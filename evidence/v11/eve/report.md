# Field report: the 41M Blood model

**The goal I picked (Rule 30, a one-line bit-rotation cellular automaton) was far out of its reach.** It passed 0 times, with or without hints, helper functions or a half-written body. It can write a few tiny functions, mostly by recalling common shapes.

## Pass rates

Each task got 25 samples: one greedy, then 8 seeds each at temperature 0.25, 0.55 and 0.85.

| Task | Passed | Note |
|---|---|---|
| `max` of two numbers | 19/25 | greedy passes |
| absolute difference, with the answer written in the doc comment | 12/25 | 0/25 without it |
| sum a slice, with a `largest` example | 7/25 | |
| count values over 128 | 6/25 | using the stronger tests |
| sum a slice, cold | 4/25 | |
| power of two | 4/25 | greedy passes |
| clamp | 1/25 | |
| gcd, factorial, popcount, rotate-left | 0/25 | |
| one Rule 30 cell, one Game of Life cell, FNV-1a hash | 0/25 | |
| 64-cell Rule 30 step | 0/25 | every prompt style |

In the first 15-task sweep, 35 of 375 samples passed and 152 didn't compile.

## Best successes

This power-of-two check is correct, greedy and unprompted:
```
x != 0u64 && (x & (x - 1u64)) == 0u64
```
Given `Return if a > b { a - b } else { b - a }.` in the doc comment, it copied that exactly. It did not manage the same with a multi-line gcd loop in the doc (0/25).

## Most revealing mistakes

- **Casting a `u64` to `u64`.** `.to_u64()` on a `u64` caused 44 of the 152 compile errors.
- **Telling it not to didn't help.** With "no .to_u64()" in the doc, 12 samples still had a cast, against 11 without the hint.
- **Compiler feedback mostly didn't help.** After I quoted the real gcd error back, its greedy answer began with the same line, `let x = a.to_u64()`. Casts appeared in 21 of 25 samples, up from 17.
- **A memorised counter takes over.** Asked to *sum* a slice, it wrote `n += if x > 128 { 1 } else { 0 }`. Asked to count values over 128, that same code is right.
- **It copies the neighbouring example.** After seeing `sum`, "XOR of all elements" came out as `n += x`.
- **The wrong neighbour.** For absolute difference it often wrote `max`: `if a > b { a } else { b }`.
- **Game of Life logic contradicts itself:** `alive && neighbors >= 3u64 && alive && neighbors <= 2u64`, which is never true.
- **Loops that never end.** Its gcd loop did `x = x & (y - 1u64)` and never changed `y`.
- **Drifting into nonsense.** One run invented `/// Returns the step of a 4-cell ring ring ring.` followed by `pub fn ring_ring`.

## What surprised me

- **A false pass.** One "count over 128" answer was really a UTF-8 character counter (`c & 0xC0 != 0x80`). It passed my first test data by coincidence, so I added stronger tests.
- **Some knowledge is there.** Starting the FNV-1a body for it produced `h = (h ^ b.to_u64()) % 1099511628211u64`. It has the right prime and XOR, but takes a remainder where it should multiply, then adds junk. It still passed 0/25.
- **Its Blood syntax is often fine.** Braces, `for x in xs`, and `if` as an expression usually come out well. Types and logic are where it breaks.
- **Higher temperature sometimes helped.** Cold slice sum passed 0 of 8 at 0.25, 1 at 0.55 and 3 at 0.85. `max` went the other way: 8, 6 and 4.

## Caveats
- **CPU and GPU don't match exactly.** Two of three prompts I compared gave different text, one of them greedy. I didn't investigate why. All pass rates above are from the CPU runner.
- **Repetition penalty:** it stayed at 1.18 throughout. It might hurt code that has to repeat itself, such as the two mirrored rotations, but I didn't test that.
- **Small tests:** each task had only a few cases, so a pass is weaker than proof.
- **My own harness bugs:** they voided some feedback and pre-written-body runs. I reran those, and the numbers above come from the reruns.

I changed nothing in the workspace. The log with prompts, outputs and `blood` results is [transcript.txt](/tmp/eve_play_sb/transcript.txt). For the sweep it holds selected outputs per task, and every sample is in `/tmp/eve_play_sb/sweep/<task>/res.json`.
