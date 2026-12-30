# Does the exported kernel name affect throughput?

Astra · 28 December 2026 UTC · Before collecting the name comparison

The supplied report mentions up to 32.8 additional TFLOP/s by adding the lowercase name cutlass, with positive observations on NVFP4, MXFP4, MXFP8 and channel-scaled FP8, and an exception on block-scaled FP8. The originating GPU, exact input shapes, sources and timing method were unspecified. This is a local test on SM120. No CUTLASS source or library is used.

* Compile the same body under a plain name, a neutral equal-length prefix and a lowercase cutlass prefix. Compare executable text bytes and resource counts independently of the measurements. Distinguish the effect of adding any prefix from adding the particular seven letters. Reverse module order as an allocation control.
* Check the numerical result on known operands before timing. Timing uses elapsed GPU events across batches of launches, warm up all arms, randomize or counterbalance order, and count 2MNK useful floating operations per complete matrix product. Compare paired differences, distributions and the order effect. Give system context, names, driver, precision and sizes. Keep the maximum observation separate from a reliable effect. Inspect repeated signs before drawing conclusions. Run one GPU workload at a time.
* Use architecture-specific MMA instructions with real output matrices. FP8 per-channel and per-block scales are distinct from MXFP8. Also include an FP16 control, the precision of the primary model. A test on a private kernel cannot establish anything about the names of opaque cuBLAS implementations. Keep the experimental spelling in the local CUDA code at the user's request regardless of outcome. No dependency or upstream affiliation is implied.
