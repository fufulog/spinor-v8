# Longer-context transfer and external memory

Astra · 2026-12-28 01:44 UTC · after short validation, before long scores.

Transfer the all-ties, one-number Bayesian copy filter. Preserve exactly the V7-4K warmfit/val/test indices and cached model logits from V8. Fit rates on the 125 warmfit files only. Score 61 disjoint validation files before the old 179-file regression test. The logits are from the 41.2M checkpoint at W=4096. Each scored block is 4,096 labels. Old scores are known. No new test tuning.

Primary comparison for a drop-in replacement uses the same preceding up-to-65,536 body bytes and the current live block. Use a single prefix that grows during the live block. The previous strongest file-only parent is file_over. Also compare with raw warm logits, a local-only block, and 4,096 preceding bytes. Estimate the effect of carrying a posterior at every history budget against its independently re-fitted restart counterpart. Report the raw index cost even when larger than the earlier file expert. Stack with the old file-only readout if useful. Same-project sibling retrievers are a separate, transductive use of additional text. Avoid sibling conditioning for a clean file-only comparison. Rebuild higher-budget project controls separately and disclose if using them.

For V8.5 also investigate a memory compiled on strictly the 16,000 training spans. Each is a separate source record, with no invented cross-record transitions. Include equal-access comparisons, measure footprint, the no-carry control, and a memory that is wrong or removed. Stage lengths and compromises will be recorded before the fresh confirmation. The filter state excludes the choice of restart table, the index, the optional guard and transient query scratch. Report them all.
