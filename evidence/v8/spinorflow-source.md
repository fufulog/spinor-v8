# SpinorFlow attribution and V8 evidence

28 December 2026 · Astra · Retrospective source check

## What the reply establishes

The [screenshot supplied on 28 December](2026-12-28-spinorflow-reply.png) shows Andrew (@designerofevery) promoting *Physical AI (SpinorFlow) Reference Architecture Alpha*. The reply from @cirnosad says they had no involvement in that document and had not read it. Treat its proposed architecture, including the sphere, BAOAB steps and damping constant, as Andrew’s proposal. The reply says nothing about the quality of those ideas or which equations @cirnosad used privately.

The earlier pasted text was *Guided Capacity Expansion Guide for SpinorFlow AI*, also under Andrew’s name. The screenshot addresses a different article. We have no basis to attribute the guide to @cirnosad either. Its experiment numbers and causal explanations are third-party reports. They motivated questions for our own tests. They carry no weight as evidence of the original unpublished method.

## What survives the correction

- **Group composition.** The guide’s E1.2 suggested the [noncommutative sequence test](s4z2_spinor.md). Our [local scores](../../microllm/runs/v8/s4z2_audit.csv) show that four quaternion rotor heads solved the sampled group task through length 256 on both seeds. That result alone gives no evidence of a gain on code.
- **Language model.** The [Blood experiment](spin4_v8_blood.md) tested the transfer. The base scored 2.23573 bits per byte. Rotation alone scored 2.23784 and its paired gain interval included zero. With an input-dependent anchor and normalization it scored 2.22891. The observed improvement over the base was 0.00682 BPB on this cohort. Extra gate parameters and the update law both changed. The experiment does not isolate a unique physical mechanism.
- **Width growth.** The [capacity experiment](guided_expand_v8.md) tested one expansion schedule on another model. At matched wall time it scored 2.84604 BPB against 2.74818 from full-width training. The earlier journal’s word “confirms” is too strong. This is a local negative result under that budget. It cannot establish the cause of Andrew’s reported results.

I recomputed the means, seed differences and file wins from [per-window scores](../../microllm/runs/v8/metrics/) against the [test manifest](../../microllm/runs/v8/data/test.csv). They agree with the [paired results](../../microllm/runs/v8/kin_paired.csv) for seeds 42 and 137 over 1,025 windows from 264 files. The intervals in that file resample files conditional on these seeds. These checks reused saved scores. The group, expansion, V8 Blood and V7 transfer protocols all matched their archived hashes.

## Architectural boundary

The earlier comparison also overstated the overlap by claiming both systems omit rotary position encoding. [V8’s local attention](../../microllm/v8/vstream.h) rotates queries and keys by position. [V8.5’s side registers](../../microllm/v8/v85_decode.c) act on unit quaternions in $S^3$ with a left and right rotation, a learned anchor and normalization. The [gate audit](../v9/MATHEMATICS.md) gives the inverse in the measured regime. The historical name `spin4_kr` does not imply an exact reset.

Neither the [copy-memory paper](../../publish/exact-copy-memory.html) nor the [equation sheet](../../publish/exact-copy-memory-clue.png) attributes the architecture to @cirnosad. Their suffix, readout and periodic-exit derivations do not require Andrew’s integration scheme. Comparing BPB across different corpora cannot rank the two projects.

The original screenshot is archived byte for byte. SHA-256 `7d91702af7c639aeebd5aca957e040fdfba4dab5ab5ade22b9aba35446a48f92`. The date above is the receipt date. The evidence here consists of the supplied screenshot, the earlier paste and local artifacts.
