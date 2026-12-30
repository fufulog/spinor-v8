# Run from microllm. Every primary measurement has its own result directory.
out := runs/v6
build := $(out)/build
ccflags := -std=c11 -O3 -march=native -fno-math-errno -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-function
.PHONY: check corpus verify engine
$(build):
	mkdir -p $@
$(build)/corpus: v6/corpus.cpp | $(build)
	clang++ -O3 -march=native -std=c++17 -Wall -Wextra -Werror $< -lcrypto -o $@
check: $(build)/corpus
	$<
corpus: $(build)/corpus
	@set -eu; if test -e data/blood_train_v5.bin; then sha256sum -c $(out)/corpus.sha256; else \
	$< $(out)/corpus data/blood_train_v5.bin > $(out)/corpus.log && cat $(out)/corpus.log && \
	sha256sum data/blood_train_v5.bin $(out)/corpus/audit.tsv $(out)/corpus/manifest.tsv > $(out)/corpus.sha256; fi
engine:
	$(MAKE) -C src engine_v2
verify: engine
	./src/engine_v2 verify --arm v6_noholo_5m --arm v6_ridge_5m


$(build)/exposure: v6/exposure.cpp v6/corpus.cpp | $(build)
	clang++ -O3 -march=native -std=c++17 -Wall -Wextra -Werror $< -lcrypto -o $@
exposure: $(build)/exposure
	$< > $(out)/exposure.log && cat $(out)/exposure.log

$(build)/memory.cu: fast/ridge_kernels.cu fast/v6_memory.cu | $(build)
	cat $^ > $@.new
	mv $@.new $@
	rm -f $(build)/memory.ptx
$(build)/score: v6/score.c v6/shared.h src/gpu_rt.h src/engine_v2.c $(build)/memory.cu | $(build)
	clang $(ccflags) $< -ldl -lm -o $@

$(build)/validate: v6/validate.c v6/shared.h src/gpu_rt.h src/engine_v2.c $(build)/memory.cu | $(build)
	clang $(ccflags) $< -ldl -lm -o $@

# Share the inherited two-component recurrence and CUDA graph bindings without
# depending on the V1 model structs. Explicit anchors keep changes detectable.
$(build)/api.h: fast/fast_stream.h | $(build)
	sed -n '/^typedef void \*CUgraph;/,/^static void fast_cuda_api_init(void)/p; /^static void fast_cuda_api_init(void)/,/^}/ { /^static void fast_cuda_api_init(void)/!p; }' $< >$@
	grep -q 'FC.loaded = 1;' $@
$(build)/stream.cu: fast/v6_layout.h fast/fast_kernels.cu fast/ridge_kernels.cu fast/v6_memory.cu fast/v6_stream.cu | $(build)
	{ cat fast/v6_layout.h; sed -n '1,/^__device__ __forceinline__ float dot64(/{ /^__device__ __forceinline__ float dot64(/!p; }; /^__device__ __forceinline__ float f16_to_f32(/,/^}/p; /^__device__ __forceinline__ unsigned short f32_to_f16(/,/^}/p; /^__device__ __forceinline__ void unpack_u32_f16(/,/^}/p; /^__device__ __forceinline__ unsigned int pack_u32_f16(/,/^}/p; /^extern "C" __global__ void ortho_ema_chunk(/,/^}/p' fast/fast_kernels.cu; \
	  sed -n '/^__device__ __forceinline__ float reduce8(/,/^}/p; /^__device__ __forceinline__ void ridge_pcg_head_256(/,/^}/p' fast/ridge_kernels.cu; \
	  sed '/^\/\/ Training-policy/,$$d' fast/v6_memory.cu; cat fast/v6_stream.cu; } > $@.new
	mv $@.new $@
	rm -f $(build)/stream.ptx
$(build)/compile: v6/compile.c $(build)/stream.cu $(build)/api.h | $(build)
	clang $(ccflags) $< -ldl -lm -o $@

streamdeps := v6/shared.h src/gpu_rt.h src/engine_v2.c fast/v6_engine.h fast/v6_layout.h $(build)/api.h $(build)/stream.cu
$(build)/stream_check: v6/stream_check.c $(streamdeps) | $(build)
	clang $(ccflags) -I$(build) $< -ldl -lm -o $@
$(build)/decode: v6/decode.c $(streamdeps) | $(build)
	clang $(ccflags) -I$(build) $< -ldl -lm -o $@
$(build)/profile: v6/profile.c $(streamdeps) | $(build)
	clang $(ccflags) -I$(build) $< -ldl -lm -o $@
$(build)/shards: v6/shards.c fast/v6_shard.h $(streamdeps) | $(build)
	clang $(ccflags) -I$(build) $< -lcrypto -ldl -lm -o $@
$(build)/daughter: v6/daughter.c v6/woodbury_merge.h fast/v6_shard.h $(streamdeps) | $(build)
	clang $(ccflags) -I$(build) $< -lcrypto -ldl -lm -o $@
$(build)/srls_merge: v6/srls_merge.c v6/woodbury_merge.h fast/v6_layout.h | $(build)
	clang $(ccflags) $< -lcrypto -lm -o $@
$(build)/pkg_shards: v6/pkg_shards.c v6/woodbury_merge.h fast/v6_shard.h $(streamdeps) | $(build)
	clang $(ccflags) -I$(build) $< -lcrypto -ldl -lm -o $@
$(build)/trust_shards: v6/trust_shards.c v6/woodbury_merge.h fast/v6_shard.h $(streamdeps) | $(build)
	clang $(ccflags) -I$(build) $< -lcrypto -ldl -lm -o $@
$(build)/code_v6: v6/code_v6.c $(streamdeps) | $(build)
	clang $(ccflags) -I$(build) $< -ldl -lm -o $@
.PHONY: stream research daughter
stream: $(addprefix $(build)/,stream_check decode shards daughter srls_merge pkg_shards trust_shards code_v6 profile compile)
	$(build)/compile
daughter: $(build)/daughter
research: stream $(build)/score $(build)/validate
