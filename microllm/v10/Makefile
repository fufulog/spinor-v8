# From microllm. V9 uses libgomp. The CUDA driver is dynamically loaded.
# Both backends are in-process shared libraries, with no Python per token.
B := runs/v10/build
FLAGS := -O3 -march=native -fno-math-errno -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -fPIC -shared -MMD
CPU := -std=gnu11 -fopenmp -fmax-errors=4 -Iv8 -Iv9 -Iruns/v8/build -iquote runs/v9/build
GPU := -std=c11 -Ifast -I$(B) -Iwritten
.DELETE_ON_ERROR:
.PHONY: cpu gpu
cpu: $(B)/cpu.so
gpu: $(B)/gpu.so
$(B):
	mkdir -p $@
$(B)/stream9.h: v9/stream.c | $(B)
	sed '/^int main(/,$$d' $< >$@
	grep -q 'static void known9(' $@
$(B)/cpu.so: v10/cpu.c $(B)/stream9.h v10/parallel.h | $(B)
	gcc $(CPU) $(FLAGS) -iquote $(B) $< -lm -pthread -o $@
$(B)/live_base.h: written/live_written.c | $(B)
	sed '/^int main(/,$$d' $< >$@
$(B)/ridge_reference.h: fast/ridge_gpu_bench.c | $(B)
	sed '/^static void run_part1_parity_and_micro/,$$d' $< >$@
	grep -q '^static int lsi_propose' $@
$(B)/gpu.so: v10/gpu.c $(B)/live_base.h $(B)/ridge_reference.h daughter/daughter.c | $(B)
	clang $(GPU) $(FLAGS) -MF $(B)/gpu.d $< daughter/daughter.c -ldl -lm -o $@
-include $(B)/cpu.d $(B)/gpu.d
$(B)/reader10.h: v10/extract.py v9/depth.h | $(B)
	python3 $< reader > $@
$(B)/cpu.so: $(B)/reader10.h v10/reader.h
$(B)/step10.h: v10/extract.py v8/vstream.h | $(B)
	python3 $< step > $@
$(B)/cpu.so: $(B)/step10.h v10/resident.h
$(B)/commit10.h: v10/extract.py fast/fast_stream.h | $(B)
	python3 $< commit > $@
$(B)/gpu.so: $(B)/commit10.h v10/resident_gpu.h fast/ridge_gpu.h fast/tc_stream.h fast/fast_stream.h src/gpu_rt.h src/engine.c src/spinor_stream.h
