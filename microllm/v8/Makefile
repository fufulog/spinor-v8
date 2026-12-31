# Always run in microllm. The old experiments remain read-only.
out := runs/v8
build := $(out)/build
cc := gcc
cpu := -std=gnu11 -O3 -march=native -fno-math-errno -fopenmp -Wall -Wextra -Wno-unused-parameter -Wno-unused-function
lib := -lm -pthread
export OMP_NUM_THREADS ?= 12
export OMP_WAIT_POLICY := PASSIVE
.DELETE_ON_ERROR:
$(build):
	mkdir -p $@
$(build)/replay: v8/replay.c v7/analytic_subopt_bus.c v8/windows.h | $(build)
	$(cc) $(cpu) $< -o $@ $(lib)
.PHONY: replay
replay: $(build)/replay
	mkdir -p $(out)/replay
	$(build)/replay $(out)/replay

$(build)/cohort: v8/cohort.cpp v6/corpus.cpp | $(build)
	g++ -O3 -march=native -std=c++17 -Wall -Wextra -Werror $< -lcrypto -o $@
.PHONY: cohort
cohort: $(build)/cohort
	@set -eu; if [ -f $(out)/data.sha256 ]; then sha256sum -c --quiet $(out)/data.sha256; else \
	sha256sum -c runs/v6/corpus.sha256 && $(build)/cohort $(out)/data > $(out)/data.log && cat $(out)/data.log && \
	sha256sum $(out)/data/* v8/cohort.cpp v6/corpus.cpp > $(out)/data.sha256; fi

$(build)/v7_cache: v8/v7_cache.c v8/windows.h v7/spinor_cpu.h | $(build)
	$(cc) $(cpu) $< -o $@ $(lib)
.PHONY: scalar-cache
scalar-cache: $(build)/v7_cache
	@set -eu; mkdir -p $(out)/v7; \
	if [ -f $(out)/v7/origin.sha256 ]; then sha256sum -c --quiet $(out)/v7/origin.sha256; else \
	sha256sum -c --quiet $(out)/inputs.sha256; \
	sha256sum v7/spinor_cpu.h v8/windows.h v8/v7_cache.c $(build)/v7_cache data/blood_val.bin data/blood_test.bin ckpts/blood_v7_6l_4k.bin > $(out)/v7/origin.sha256; fi; \
	for split in val test; do for W in 1024 4096; do $(build)/v7_cache $(out)/v7 $$split $$W; done; done


$(build)/compile: v8/compile.c v8/memory.h | $(build)
	$(cc) $(cpu) -Werror $< -o $@ $(lib)
.PHONY: memory
memory: cohort $(build)/compile
	@set -eu; if [ -f $(out)/memory.sha256 ]; then sha256sum -c --quiet $(out)/memory.sha256; else \
	d=$$(mktemp -d $(out)/mem.XXXXXXXX); $(build)/compile $(out)/data/train.bin $$d; \
	test ! -e $(out)/memory; mv $$d $(out)/memory; sha256sum v8/compile.c v8/memory.h $(out)/memory/*.pm > $(out)/memory.sha256; fi

$(build)/memory_test: v8/memory_test.c v8/compile.c v8/memory.h | $(build)
	$(cc) $(cpu) -Werror $< -o $@ $(lib)
.PHONY: check-memory
check-memory: memory $(build)/memory_test
	$(build)/memory_test

$(build)/core_a.h: v8/instrument.py v7/analytic_subopt_bus.c $(out)/inputs.sha256 | $(build)
	python3 $< a > $@
$(build)/core_v.h: v8/instrument.py v7/v8_proto_ablation.c $(out)/inputs.sha256 | $(build)
	python3 $< v > $@
core = v8/model.h v8/memory.h $(build)/core_a.h $(build)/core_v.h
$(build)/%_a: v8/%.c $(core) | $(build)
	$(cc) -I$(build) $(cpu) $< -o $@ $(lib)
$(build)/%_v: v8/%.c $(core) | $(build)
	$(cc) -I$(build) $(cpu) -DCORE_V $< -o $@ $(lib)


.PHONY: check-model
check-model: memory $(build)/fit_a $(build)/fit_v
	@set -eu; for family in small wide; do $(build)/fit_a $$family 42 0 0 verify; done; \
	for family in full r8 r8bus r4bus; do $(build)/fit_v $$family 42 0 0 verify; done

.PHONY: fit
fit: check-model
	python3 v8/study.py fit

$(build)/score_a $(build)/score_v: v8/transport.h
.PHONY: score study
score: memory $(build)/score_a $(build)/score_v
	python3 v8/study.py score
study: check-memory check-model $(build)/score_a $(build)/score_v
	python3 v8/study.py study

bridge_headers = v8/bridge_fit.h v8/compiled.h v8/lift.h v8/newton.h v8/transport.h
$(build)/bridge_a $(build)/bridge_v: $(bridge_headers)
.PHONY: bridge
bridge: memory $(build)/bridge_a $(build)/bridge_v
	python3 v8/bridge.py

py := uv run --no-project --offline --python 3.12 --with numpy==2.5.5 python
export OPENBLAS_NUM_THREADS := 1
.PHONY: summarize
summarize:
	$(py) v8/summarize.py

$(build)/equal_compile: v8/equal_compile.c v8/compile.c v8/memory.h | $(build)
	$(cc) $(cpu) -Werror $< -o $@ $(lib)
$(build)/equal_a: v8/bridge.c $(bridge_headers)
.PHONY: equal
equal: memory $(build)/equal_a $(build)/equal_compile $(build)/fit_a
	@set -eu; if [ -f $(out)/equal_input.sha256 ]; then sha256sum -c --quiet $(out)/equal_input.sha256; else \
	d=$$(mktemp -d $(out)/equal.XXXXXXXX); $(build)/equal_compile $$d; \
	mv -n $$d/*.pm $(out)/memory/; rmdir $$d; \
	sha256sum v8/equal_compile.c $(out)/memory/*.215.pm > $(out)/equal_input.sha256; fi
	python3 v8/equal.py

$(build)/decode: v8/decode.c v8/stream.h v8/simd.h v8/transport.h v8/compiled.h $(core) | $(build)
	$(cc) $(cpu) -I$(build) $< -o $@ $(lib)
.PHONY: check-decode
check-decode: $(build)/decode
	$(build)/decode check

$(build)/challenge_docs: v8/challenge.cpp v6/corpus.cpp | $(build)
	g++ -std=c++17 -march=native -O3 -Wall -Wextra -Werror $< -lcrypto -o $@
.PHONY: challenge replicate
challenge: cohort $(build)/challenge_docs
	@set -eu; if [ -f $(out)/challenge.sha256 ]; then sha256sum -c --quiet $(out)/challenge.sha256; else \
	$(build)/challenge_docs $(out)/challenge; \
	sha256sum v8/challenge.cpp $(out)/challenge.csv $(out)/challenge.bin > $(out)/challenge.sha256; fi
replicate: challenge equal $(build)/challenge_a
	$(py) v8/equal_stats.py
	python3 v8/replicate.py

$(build)/copy_ref.h: v7/surgery_grand_4k.c | $(build)
	(printf 'enum {S4_NF=16,S4_LEN=4096};\n'; sed -n '/^\/\/ 12-bucket distance-split/,/^static void build_copy_cache/p' $<; sed -n '/^static void build_copy_cache/,/^}/p' $< | tail -n+2) > $@
$(build)/assoc_test: v8/assoc_test.c v8/associative.h v8/memory.h $(build)/copy_ref.h
	$(cc) $(cpu) -Werror -I$(build) $< -o $@ $(lib)
.PHONY: check-assoc
check-assoc: $(build)/assoc_test
	$(build)/assoc_test

$(build)/working: v8/working.c v8/router.h v8/associative.h v8/newton.h v8/transport.h v8/memory.h v8/v7io.h v8/windows.h | $(build)
	$(cc) $(cpu) -Werror $< -o $@ $(lib)
.PHONY: working
working: memory check-assoc $(build)/working
	python3 v8/working.py

vstream_headers = v8/vstream.h v8/simd.h v8/compiled.h v8/transport.h $(core)
$(build)/vdecode: v8/vdecode.c $(vstream_headers)
	$(cc) $(cpu) -I$(build) $< -o $@ $(lib)
$(build)/vdecode64: v8/vdecode.c $(vstream_headers)
	$(cc) $(cpu) -I$(build) -DDOUBLE_RLS $< -o $@ $(lib)
.PHONY: check-vdecode
check-vdecode: $(build)/vdecode $(build)/vdecode64
	$(build)/vdecode check
	$(build)/vdecode64 check

$(build)/fragments.stamp: v8/fragments.py v7/spinor_cpu.h $(out)/inputs.sha256 | $(build)
	python3 $< $(build)
	touch $@
block := $(build)/fragments.stamp v8/block7.h v7/spinor_cpu.h v8/v7io.h v8/transport.h v8/memory.h v8/windows.h
$(build)/check_block: v8/check_block.c $(block)
	$(cc) $(cpu) -I$(build) $< -o $@ $(lib)
.PHONY: check-block
check-block: $(build)/check_block
	$(build)/check_block 1024 4112
	$(build)/check_block 4096 8192

$(build)/v7_block: v8/v7_block.c v8/v7_cache.c $(block)
	$(cc) $(cpu) -I$(build) -Werror $< -o $@ $(lib)
$(build)/warm: v8/warm.c v8/working.c v8/router.h v8/associative.h v8/newton.h v8/transport.h v8/memory.h v8/v7io.h v8/windows.h | $(build)
	$(cc) $(cpu) -Werror $< -o $@ $(lib)
.PHONY: block-origin v7cache warmcache
block-origin: $(build)/v7_block
	@set -eu; mkdir -p $(out)/v7; if [ -f $(out)/v7/block.sha256 ]; then sha256sum -c --quiet $(out)/v7/block.sha256; else \
	sha256sum -c --quiet $(out)/inputs.sha256; \
	sha256sum $(build)/v7_block v8/v7_block.c v8/v7_cache.c v8/fragments.py v8/block7.h v7/spinor_cpu.h v8/windows.h data/blood_val.bin data/blood_test.bin ckpts/blood_v7_6l_4k.bin > $(out)/v7/block.sha256; fi
v7cache: block-origin
	@set -eu; for split in val test; do for W in 1024 4096; do $(build)/v7_block $$split $$W cold; done; done
warmcache: block-origin
	@set -eu; for split in val test; do for W in 1024 4096; do $(build)/v7_block $$split $$W warm; done; done

# Reuse the same CUDA graph bindings and device math as V6. The runner must
# dynamically load CUDA/NVRTC/cuBLAS, so use the system compiler for linking.
session_src := v8/kv_session_v8.c v8/v8_engine.h v8/v8_layout.h v8/v8_shared.h v8/engine_v8.c src/gpu_rt.h runs/v6/build/api.h
runs/v6/build/api.h: fast/fast_stream.h
	$(MAKE) -f v6/Makefile $@
runs/v6/build/stream.cu: fast/v6_layout.h fast/fast_kernels.cu fast/ridge_kernels.cu fast/v6_memory.cu fast/v6_stream.cu
	$(MAKE) -f v6/Makefile $@
$(build)/session.cu: v8/v8_layout.h runs/v6/build/stream.cu v8/v8_stream.cu v8/kv_session.cu | $(build)
	{ echo '#define V8_SESSION 1'; cat v8/v8_layout.h; \
	  sed -n '/^\/\* =====/,$$p' runs/v6/build/stream.cu | sed '/^\/\/ V6, prefix-causal/,$$d'; \
	  cat v8/v8_stream.cu v8/kv_session.cu; } > $@.new
	grep -q 'void rls_write(' $@.new
	mv $@.new $@
	$(RM) $(build)/session.ptx
$(build)/session_fp16.cu: $(build)/session.cu
	{ echo '#define V8_KV_FP16 1'; cat $<; } > $@.new
	mv $@.new $@
	$(RM) $(build)/session_fp16.ptx
.PHONY: session session-fp16
session: $(build)/kv_session_v8
session-fp16: $(build)/kv_session_v8_fp16
$(build)/kv_session_v8: $(session_src) $(build)/session.cu
	$(cc) -O3 -march=native -Isrc -Iruns/v6/build $< -o $@ -ldl -lm -lpthread
$(build)/kv_session_v8_fp16: $(session_src) $(build)/session_fp16.cu
	$(cc) -O3 -march=native -DV8_KV_FP16 -Isrc -Iruns/v6/build $< -o $@ -ldl -lm -lpthread

cxx ?= c++
$(build)/corpus_v6: v8/corpus_v6.cpp | $(build)
	$(cxx) -O3 -std=c++17 -Wall -Wextra -Werror $< -o $@

.PHONY: corpus-v6 eval-guards check-corpus-v6 check-slt-p0 check-slt-p1 check-slt-nvrtc
corpus-v6: $(build)/corpus_v6
eval-guards:
	python3 v8/export_eval_guards.py
check-corpus-v6: $(build)/corpus_v6
	@set -eu; \
	$(build)/corpus_v6 --selftest; \
	python3 v8/leak_guard.py --selftest; \
	python3 v8/harvest_blood_v6.py --selftest; \
	python3 v8/build_v8_midtrain_pack.py --selftest; \
	python3 v8/build_v8_long8k_pack.py --selftest; \
	python3 v8/build_v8_p1v2_packs.py --selftest; \
	python3 v8/build_v8_p1v3_packs.py --selftest; \
	python3 v8/build_v8_p1v4_packs.py --selftest

$(build)/test_slt_p0_muon: v8/test_slt_p0_muon.c v8/slt_opt.h | $(build)
	cc -std=c11 -O3 -Wall -Wextra -Werror -Iv8 $< -o $@ -lm
$(build)/test_slt_p1_arms: v8/test_slt_p1_arms.c v8/slt_p1.h | $(build)
	cc -std=c11 -O3 -Wall -Wextra -Werror -Iv8 $< -o $@ -lm
$(build)/engine_v8: v8/engine_v8.c v8/slt_opt.h v8/slt_p1.h src/spinor_stream.h src/gpu_rt.h | $(build)
	cc -O3 -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-function -Isrc -Iv8 $< -o $@ -ldl -lm -lpthread
check-slt-p0: $(build)/test_slt_p0_muon $(build)/engine_v8
	$(build)/test_slt_p0_muon
check-slt-p1: $(build)/test_slt_p1_arms $(build)/engine_v8
	$(build)/test_slt_p1_arms
	python3 v8/audit_spectral_clue3.py --selftest
check-slt-nvrtc: $(build)/engine_v8
	python3 v8/check_slt_nvrtc.py
