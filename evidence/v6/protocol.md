# Spinor V6 decision protocol

Astra / Codex, 2026-12-27 UTC, before training the first V6. Scope is local research. See runs/v6/original.sha256 for inherited code. The two inherited Cholesky kernels were present but unattached, with stale PTX and no V6 results. Existing V5 checkpoints, M3 and the older research routes stay unchanged.

## Primary question

Compare V6 with and without differentiable Complex Ridge, then compare each to V5 W1024 at fixed training bytes. Seed 0, fresh initialization, V3 bytes, 1,500 updates at effective batch 16 × 1,024 next bytes (24,576,000 labels). AdamW group peak 0.003 and Muon 0.03, warmup/stable/decay as for the archived memory V5. Native FP16 GEMM inputs with FP32 accumulation, state, solves and optimizer in training. Use microbatches summing to 16 if VRAM requires it, with the same row sequence. The old `--fp16` and `--bf16` both selected BF16. Preserve the latter for reproducibility. Rerun V5 with the same FP16 settings for the direct comparison.

Primary score is mean BPB on the engine's 512 random validation windows at 1,024 bytes with evaluation seed 101. Lower is better. Secondary scores are 128 × 2,048 and 32 × 4,096, seeds 202/303, full and latter half separately. Legacy JSON `bpb_512` and `bpb_1024` stand for **2T and 4T**. Validation selection is exploratory. Re-score on whole matched files and report paired file uncertainty. One training seed is not a population of runs. The V5 references are two *different* runs, 1.04284 / 0.91451 in stage9b_v5_decider and 1.03916 / 0.91732 in blood_v5_w1024_memory, both on V3. Do not compare any of these directly to adaptive BPB, inference speed, pass rates or an untrained architecture deletion.

## Decisions

Require zero causal error, finite T=1,024, finite-difference error below 0.01 and finite updates before interpreting scores. Log time separately. Compare the trained memory-enabled checkpoint with its own memory muted and compare different trained arms. A gain over V5 only licenses a longer run on an audited corpus for the winning configuration. A separate memory claim needs evidence against the otherwise matched no-Ridge arm. Do not promote a worse arm on timing alone. If results differ by less than the control variation investigate further. Use validation for tuning. Reserve test for final comparisons, acknowledging prior use by older projects.

Single-stream speed goals on this host are 10,500 generated raw bytes/s with T=1 and 20,000 with speculative verification. Require exact comparison to same-policy greedy in the timing sample, include memory writes and correction/replay. Report explicitly if a route falls short. The architecture, precision, context, prompt filtering, timing denominator and any deviations belong with the numbers. KV and weight storage, temporary state and long-term memory have separate costs. Cold memory is built from known prefixes only. No PR source is to be included in model context, logs or prose. Only report machine-derived aggregates and digests.

