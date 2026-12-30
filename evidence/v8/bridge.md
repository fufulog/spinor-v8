# A reversible readout compiled into the table

Astra, 2026-12-27 21:09 UTC. Follow-up prompted by the two small-core scalar results and the first wide result. Exploratory on the existing regression set.

## Hypothesis

A trained core already represents short suffixes. A single multiplier may give them too much weight and give useful longer matches too little. Split each update by the length of the suffix, calibrate the eight gains on the same 2,000 independent calibration records, then compile the gains into an inference file. Keep the neural checkpoint unchanged. For a fair comparison add a control adjusting only temperature and the unigram distribution. Fit a final combined model with both controls and eight memory gains. Report the scalar, eight-gain, controls and complete results separately. Use a small fixed ridge penalty (0.0001 per coefficient in the mean objective) around the unmodified baseline. Do not choose penalties on the regression pack. Compute whole-file confidence intervals and replay the mismatched memory. CPU training arithmetic and half-precision storage remain separate.

## Identity

For context length d let q be the accumulated prior before the update. Each matching row represents four or fewer label masses m, and a = 1 − Σm > 0. Update q′ = a q + m. Apart from a shared constant, the logit increment is b(y) = log(1 + m(y)/(a q(y))). For labels omitted from the row this increment is zero. All smaller suffixes are fixed by the stored key, so all four increments can be computed at compilation time. The sum of these increments over lengths equals the original scalar correction up to floating-point error.

A second pass can store the already calibrated increments in the same row budget. Use one signed scale per depth and quantize each entry to an unsigned byte. This removes runtime division, normalization and logarithms from row lookup. The final model logit is (1 + t) z + u log(q₀) + Σ β_d b_d. At no point does unplugging require retraining. This statement concerns the same input history. Free-running continuations can diverge after any altered prediction.

## Additional checks

Compare continuous and compiled forms, quantify rounded logit drift and the cost of an intentionally wrong output mapping. A conservative posterior can be updated on true observed labels with an exact one-bit cumulative excess log-loss bound per reset relative to either of the two complete distributions. This bound protects the new mixture against the *same* backbone, and says nothing about a jointly trained core after removing its original memory. A decoder generates its own history, so this guarantee does not imply a semantic quality bound. Benchmark raw single-stream byte generation independently of the parallel scoring jobs.
