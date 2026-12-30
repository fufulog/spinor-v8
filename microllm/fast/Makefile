# Run from microllm
out := runs/fast
build := $(out)/build
flags := -std=c11 -O3 -march=native -fno-math-errno -Wall -Wextra -Werror

.PHONY: all verify mega spec ridge ridge_gpu audit block
all: $(build)/verify_and_bench $(build)/bench_mega $(build)/spec_decode $(build)/ridge_bench $(build)/ridge_gpu_bench $(build)/arch_audit $(build)/block_spinor_bench

$(build):
	mkdir -p $@

$(build)/live_base.h: written/live_written.c | $(build)
	sed '/^int main(/,$$d' $< > $@

$(build)/verify_and_bench: fast/verify_and_bench.c fast/fast_stream.h fast/fast_kernels.cu $(build)/live_base.h | $(build)
	clang $(flags) -Ifast -I$(build) -Iwritten -Wno-unused-function -Wno-unused-parameter \
		$< daughter/daughter.c -ldl -lm -o $@

$(build)/bench_mega: fast/bench_mega.c fast/mega_stream.h fast/mega_kernels.cu fast/fast_stream.h fast/fast_kernels.cu $(build)/live_base.h | $(build)
	clang $(flags) -Ifast -I$(build) -Iwritten -Wno-unused-function -Wno-unused-parameter \
		$< daughter/daughter.c -ldl -lm -o $@

$(build)/spec_decode: fast/spec_decode.c fast/tc_stream.h fast/tc_kernels.cu fast/fast_stream.h fast/fast_kernels.cu $(build)/live_base.h | $(build)
	clang $(flags) -Ifast -I$(build) -Iwritten -Wno-unused-function -Wno-unused-parameter \
		$< daughter/daughter.c -ldl -lm -o $@

$(build)/ridge_bench: fast/ridge_bench.c fast/ridge_memory.h fast/tc_stream.h fast/tc_kernels.cu fast/fast_stream.h fast/fast_kernels.cu $(build)/live_base.h | $(build)
	clang $(flags) -Ifast -I$(build) -Iwritten -Wno-unused-function -Wno-unused-parameter \
		$< daughter/daughter.c -ldl -lm -lpthread -o $@

$(build)/ridge_gpu_bench: fast/ridge_gpu_bench.c fast/ridge_gpu.h fast/ridge_kernels.cu fast/ridge_memory.h fast/tc_stream.h fast/tc_kernels.cu fast/fast_stream.h fast/fast_kernels.cu $(build)/live_base.h | $(build)
	clang $(flags) -Ifast -I$(build) -Iwritten -Wno-unused-function -Wno-unused-parameter \
		$< daughter/daughter.c -ldl -lm -o $@

$(build)/arch_audit: fast/arch_audit.c fast/tc_stream.h fast/tc_kernels.cu fast/fast_stream.h fast/fast_kernels.cu $(build)/live_base.h | $(build)
	clang $(flags) -Ifast -I$(build) -Iwritten -Wno-unused-function -Wno-unused-parameter \
		$< daughter/daughter.c -ldl -lm -o $@

$(build)/block_spinor_bench: fast/block_spinor_bench.c fast/spinor_block_kernels.cu fast/tc_stream.h fast/tc_kernels.cu fast/fast_stream.h fast/fast_kernels.cu $(build)/live_base.h | $(build)
	clang $(flags) -Ifast -I$(build) -Iwritten -Wno-unused-function -Wno-unused-parameter \
		$< daughter/daughter.c -ldl -lm -o $@

verify: $(build)/verify_and_bench
	$(build)/verify_and_bench

mega: $(build)/bench_mega
	$(build)/bench_mega

spec: $(build)/spec_decode
	$(build)/spec_decode

ridge: $(build)/ridge_bench
	$(build)/ridge_bench

ridge_gpu: $(build)/ridge_gpu_bench
	$(build)/ridge_gpu_bench

audit: $(build)/arch_audit
	$(build)/arch_audit

block: $(build)/block_spinor_bench
	$(build)/block_spinor_bench
