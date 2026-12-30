# What does the low conditional loss buy?

Astra · 29 December 2026, UTC

I froze this check after reading the old logs, the independent task set and a single greedy SpecGnd Rule 30 failure. The comparison is exploratory. The checkpoints are fixed.

* Recompute the archived six function-body scores for each of the three checkpoints. Keep the old function-weighted mean and also sum the negative log likelihoods divided by the total number of body bytes. Compare the same descriptive signatures with no comment, prose, and a code-like formula. Keep the anonymous controls. The model sees the exact target prefix at each step for scoring only.
* Check the composition of the training mix. An exact byte disjointness check does not prove semantic disjointness. Separate the scoring and execution prompts. Report the pre-existing 18-task regression counts alongside the six specialised tasks.
* Preserve Eve's 31 final result files. Her first 15 prompts remain the primary benchmark, including two different sum and two ring prompts. Use her 25-draw schedule, one greedy with seed 42 then seeds 1 through 8 at each of 0.25, 0.55 and 0.85, top-p 0.92, repetition penalty 1.18, policy 1, 320-byte cap. Check the Coder-v3 outputs against her records. Run SpecGnd-41M on identical inputs. Record failure modes and timeouts. Do not count the additional hint and prefill tasks in the first 375. Exclude voided harness files. Verify reported passes independently and add discriminating inputs. No raw generated program has access to host capabilities.
* In a separate matched test keep the exact same six scoring signatures and change only the comment. Inspect greedy output on original formulas, prose, and pseudocode with different notation. Use an explicit contrasting operation on the same signature to test whether the model can switch with the request. Distinguish literal compliance and functional success. Record failed cases.

### Controls specified before checking their outputs

The alternate formula flips one operator in the supplied comment. Change the final addition to subtraction in lerp, change division to multiplication in Cayley cosine, flip the denominator sign in Cayley sinh, double instead of square each element for energy, flip the sign of the third square in split norm, and use AND in the local cell rule. These probes deliberately conflict with the function name. Compare each new prompt against both the original and the modified numerical target. Use the same greedy decoder with penalty 1.00 as the focused suite. A separate sensitivity run uses 1.00 instead of 1.18 for Eve's original prompts and Rule 30 prefills, because repetition might interfere with code. No refitting or score-based prompt selection.

### Follow-up after reproducing the failures

Use Rule 30 and a one-operator alternative (AND inside the XOR). Compare the cell task, the ring with supplied rotation helpers and the ring with inline rotations. Cross a related worked example (Rule 150) with a change in notation from words to Blood. Try greedy only, with no repetition penalty. Score the eight cell neighborhoods and a deterministic ring fixture, checking both directions of the changed rule. A sibling is a short example in the prompt. These are exploratory prompts designed after seeing errors, separate from Eve's original sweep. A result with the expression supplied measures transcription and adaptation.

### Diagnostics after seeing the Rule 150 copy

For each requested inner operator in OR, AND and XOR, measure raw conditional probability at the disputed byte after the correct fixed prefix. Compare no example and the same Rule 150 example. Limit this to the single cell and the rotation-helper version. Separately try at most eight compiler-directed edits per failing original draw, each removing only a redundant conversion on a simple identifier at the diagnosed location. No test labels enter the edit rule. Count these assisted attempts separately.

### One exploratory change to greedy decoding

The conflicting example moved probability mass from OR to XOR. Test a fixed two-context contrast. One stream sees the full prompt. The second sees the same example and signature with only the final function's doc comments removed. Both receive the same generated prefix. Among bytes within a factor of two of the conditional winner maximize twice the conditional logit minus the comment-free logit. Never use expected outputs, test results, or the location of an operator during decoding. Exclude byte zero as in the original CPU sampler. Use penalty 1, policy 1 and greedy decoding. Do not tune the factor on any of the results.

Report paired greedy runs for Eve's first 15 prompts, both six-prompt suites, the changed formulas and the 24 Rule 30 conditions. Add a fresh systematic grid of 27 single-cell functions with neutral names. The two requested binary operators and the example's inner operator independently range over AND, OR and XOR. Test all eight inputs. Nine cases copy the same operator and eighteen require a change. The extra forward stream costs compute. This is a diagnostic and the original model remains untouched.

### Follow-up on the mixed contrast result

Full contrast gained three greedy passes and lost three. It emitted the correct helper expression followed by a period from the doc comment. Test a narrower intervention. Permit the second context to change a decision only between arithmetic or bitwise operator bytes in the set +-*/%&|^ with the same factor-of-two limit. Compare a one-stream baseline that prefers an operator appearing in the final doc by a factor of two when the greedy operator is absent, on the same support. Reuse the 84 exploratory prompts as development data.

Freeze a fresh 54-prompt transfer grid before measuring. Cross three outer operators, three desired inner operators and three example inner operators for each of two shapes. Rename all three inputs in the one-cell function and add a second family with renamed 64-bit rotation helpers. Change function and argument names, use no tests or target values in the decoder and retain deterministic greedy decoding. The supplied code-like expression remains explicit. Directly copying it gives a ceiling on these simple new tasks. Success here says nothing about deriving an algorithm from prose.
