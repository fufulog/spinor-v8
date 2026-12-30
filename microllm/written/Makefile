# Run from microllm. All experimental outputs live outside the original study.
out := runs/written
build := $(out)/build
flags := -std=c11 -O3 -march=native -fno-math-errno -Wall -Wextra -Werror
base := daughter/daughter.c daughter/daughter.h probes/episodic/copy_cache.h
replay := daughter/replay.h probes/episodic/probe.h
export OMP_NUM_THREADS ?= 6
export LC_ALL := C
.DELETE_ON_ERROR:
$(build):
	mkdir -p $@
$(build)/trace: written/trace.c $(replay) $(base) | $(build)
	gcc $(flags) -Wno-unused-function -fopenmp $< daughter/daughter.c -lm -o $@
machine := written/machine.c written/machine.h written/corpus.h
$(build)/score: written/score.c $(machine) $(replay) $(base) | $(build)
	gcc $(flags) -Wno-unused-function -fopenmp $< written/machine.c -lm -o $@
corpus := written/corpus.c written/corpus.h
$(build)/compress: written/compress.c $(corpus) $(replay) $(base) | $(build)
	gcc $(flags) -Wno-unused-function -fopenmp $< written/corpus.c -lm -o $@
$(build)/hints: written/hints.c $(corpus) $(replay) $(base) | $(build)
	gcc $(flags) -Wno-unused-function -fopenmp $< written/corpus.c -lm -o $@
$(build)/live_written: written/live_written.c $(machine) $(corpus) $(base) \
		daughter/history.c daughter/history.h probes/episodic/probe.h \
		src/engine.c src/spinor_stream.h src/gpu_rt.h | $(build)
	clang $(flags) -Wno-unused-parameter -Wno-unused-function $< written/machine.c \
		written/corpus.c daughter/daughter.c daughter/history.c -ldl -lm -o $@
.PHONY: check
check: $(build)/check
	$(build)/check
$(build)/check: written/check.c $(machine) $(corpus) $(base) | $(build)
	clang $(flags) -O1 -g -Wno-unknown-pragmas -fsanitize=address,undefined -fno-sanitize-recover=all $< daughter/daughter.c -lm -o $@
