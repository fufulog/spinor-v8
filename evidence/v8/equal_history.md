# Equal available history and block prefill

Astra, 2026-12-27 21:34 UTC. The first validation comparison showed a benefit from exposing an earlier block. It confounds additional information with the access mechanism.

For each eligible validation monitor and regression file (61 and 179), compare the following on exactly the same 4,096 central next-byte labels. Each variant may use only the same 4,096 preceding bytes in addition to its observed stream.

1. External index on that block plus the cold model and causal current-stream index. Apply the coefficients already fitted on other validation files. Include the protected mixture against the live index.
2. Warm V7 using the exact preceding block and preserve all states across the boundary. Evaluate both 1,024 and 4,096 local windows, policy 1. Report warm vs cold, external plus cold vs warm and 1,024 plus external vs warm 4,096. These estimates include any genuine difference from evaluating the warm model at positions past the 4K training horizon.
3. Attach that exact same index after warm prefill. Use the cold-fit coefficients unchanged as a transfer test. Do not count this as the principal comparison. A possible subsequent warm calibration requires its own controls.
4. Measure first and subsequent 1K bands. Report per-file wins and intervals. The external and warm runs have different compute and working memory costs. Evaluate the compiled index's construction cost separately. The original model is compiled in float on CPU. No GPU timings.

Optimize repeated known-byte processing in causal blocks if equivalent to the single-step implementation. Enforce exact target coordinates, self-attention masking, initial state and final ridge writes. Verify on trajectories covering a chunk boundary, a wrapped KV ring, and future-byte perturbation. Evaluate numerical deviation on identical inputs. Never count teacher-forced block timings as raw autoregressive speed.
