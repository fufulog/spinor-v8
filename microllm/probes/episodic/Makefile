# From microllm: make -f probes/episodic/Makefile
# The default path never trains or runs a GPU pass.
src := probes/episodic
out := runs/episodic
build ?= $(out)/build
flags := -std=c11 -O3 -march=native -Wall -Wextra -Werror
engineflags := $(flags) -Wno-unused-parameter
export OMP_NUM_THREADS ?= 6
export LC_ALL := C

.PHONY: replay check gpu-check completions
replay: check $(build)/replay
	sha256sum --check $(out)/inputs.sha256
	@set -e; scratch=$$(mktemp -d "$(build)/replay.XXXXXX"); \
	trap 'rm -f "$$scratch/rows" "$$scratch/summary" "$$scratch/hash"; rmdir "$$scratch"' EXIT; \
	for model in m3 v5; do \
		rows=$(build)/$$model.csv; summary=$(build)/$${model}_summary.csv; \
		stamp=$(build)/$$model.sha256; \
		fingerprint() { sha256sum $(out)/inputs.sha256 $(build)/replay $(src)/summary.awk "$$rows" "$$summary"; }; \
		if test -f "$$stamp" && fingerprint > "$$scratch/hash" 2>/dev/null && cmp -s "$$scratch/hash" "$$stamp"; then \
			echo "$$model (verified cache)"; \
		else \
			echo "$$model (replaying)"; \
			$(build)/replay $(out)/$$model.scores > "$$scratch/rows"; \
			gawk -F, -f $(src)/summary.awk "$$scratch/rows" > "$$scratch/summary"; \
			mv "$$scratch/rows" "$$rows"; mv "$$scratch/summary" "$$summary"; \
			fingerprint > "$$scratch/hash"; mv "$$scratch/hash" "$$stamp"; \
		fi; \
		cat "$$summary"; \
	done

completions: | $(build)
	gawk -F, -f $(src)/completions.awk $(out)/completions.csv > $(build)/completions_summary.csv
	cat $(build)/completions_summary.csv

check: $(build)/check
	$(build)/check

gpu-check: $(build)/m3 $(build)/v5
	$(build)/m3 --check $(out)/m3.scores
	$(build)/v5 --check $(out)/v5.scores

$(build):
	mkdir -p $@

$(build)/replay: $(src)/replay.c $(src)/probe.h $(src)/copy_cache.h $(src)/Makefile | $(build)
	gcc $(flags) -fopenmp $< -lm -o $@

$(build)/check: $(src)/check.c $(src)/copy_cache.h | $(build)
	clang $(flags) -O1 -g -fsanitize=address,undefined $< -lm -o $@

$(build)/m3: $(src)/score.c $(src)/probe.h src/engine.c src/gpu_rt.h src/spinor_stream.h | $(build)
	clang $(engineflags) $< -ldl -lm -o $@

$(build)/v5: $(src)/score.c $(src)/probe.h src/engine_v2.c src/gpu_rt.h src/spinor_stream.h | $(build)
	clang $(engineflags) -DSCORE_V5 $< -ldl -lm -o $@

$(build)/complete: $(src)/complete.c $(src)/probe.h $(src)/copy_cache.h src/engine.c src/gpu_rt.h src/spinor_stream.h | $(build)
	clang $(engineflags) $< -ldl -lm -o $@
