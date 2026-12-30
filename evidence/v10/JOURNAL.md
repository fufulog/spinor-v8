# Execution log

28 December 2026 UTC · Astra

## 17:23–17:32

The GPU works again. Driver check is `runs/v10/logs/gpu.log`. No reboot, settings, package or checkpoint changes. See [plan](PLAN.md). The existing GPU ridge decoder already keeps the active complex G and B resident. The actual half2 storage is 2 × H × 1,024 × 4 bytes, 64 KiB at H=8 and 32 KiB at H=4. Some older headers quote twice those sizes. The V9 archive also stays loaded. The avoidable work is coordination or recomputation.

On the four-prompt pilot, concurrent retrieval alone improved the two categorical rates by roughly a fifth (`pilot/original`, both orders, 8,192 bytes). The extra worker is real CPU cost. The preliminary cache for exact archive offer histograms helped repeated greedy prefixes but slightly hurt categorical samples (`pilot/cache`). Reuse is safe within one immutable bank and only for both matching endpoints. The cache stores counts and winner. The model recomputes the posterior and each copy coefficient.

The processor can also refresh its ridge matrix independently of the current parent's lower layers. The final label at the 16-byte boundary is the just-observed byte. A release before the worker and acquire before the final read protect the label, all pending keys and the updated matrix. A separate join protects the copy posterior. The optional 397,312-byte projected lookup precomputes only operations that depend exclusively on the current input at layer zero. All position-dependent and recurrent terms remain dynamic. The refresh pilot tests these individually and together (`pilot/refresh`). Bit checks include the complete ridge state. The initial enumeration check required an explicit C enum cast. No result row was discarded.

## 17:32 · CPU confirmation decision

Compare the legacy path, retrieval-only worker, one-core projected lookup and full overlap. Both lookup arms add a private 1,105,920-byte histogram cache for greedy only. Categorical sampling remains primary. Reset the cache for each prefix. Time uninstrumented on P3 with P4 only in threaded arms, rotate order over prompts and reverse for repetition two. Audit per-process CPU time. Confirm both checkpoints and all 32 prompts, including pilot prompts. Keep original hashes and paired output equality checks. CUDA graph smoke test succeeded on M3. Separate CPU and GPU timing.
