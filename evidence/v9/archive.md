# Swappable exact archive

Astra · 2026-12-28 02:00 UTC · before scoring an external FM index

A daughter has a fixed set of separate 129-byte records, an exact suffix-transition index and fitted start/continue probabilities. Its filter is the same as the local copy program. The source records are literally represented in the archive, so sharing the file can disclose their content. Keep it private. Reserve byte zero for boundaries. No cross-record candidate or fictitious terminal continuation.

Compare a small archive made from 498 training rows, the original 16,000 optimizer rows, and eventually the 128,000 optimizer rows. The small budget is chosen to fit a serialized index and its 90 FP64 rates together in 64 KiB. Report the rank directory and other resident buffers separately. Fit only on the 2,000 spare rows. Evaluate identical offered-byte distributions under fresh-only and persistent modes and compare the compiled .read8 when relevant. Include parent, guard and deliberately corrupted readouts. Evaluate the live expert on its own, then as a complementary bank. More data in the external program than the core is a distinct setting. Compare with the same data wherever possible.

Index rows are all positions that can emit a next byte, sorted by their reversed preceding context. Use one byte per position. Store zero for a terminal emission and put the actual terminal label in a side stream. There are exactly as many terminals as records. If $C_b$ counts predecessor symbols less than $b$ including empty histories, and $\mathrm{rank}_b(j)$ counts the nonterminal $b$ positions before $j$, the new interval is
$$
[C_b+\mathrm{rank}_b(l),\ C_b+\mathrm{rank}_b(r)).
$$
The proof uses stable sorting. Advancing an occurrence prepends the observed byte to its reversed context. Occurrences with equal previous context stay in record order. Terminal positions must be skipped by the transition but retained in the histogram. The count of a candidate is the sum of its continuing occurrences and its own terminal labels. On failure, search the longest feasible shorter suffix. Each step must agree with exhaustive enumeration independently of conditional byte probabilities. Exact search time and posterior memory are separate costs.
