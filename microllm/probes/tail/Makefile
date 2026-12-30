# From microllm: make -f probes/tail/Makefile
# CPU-only flat-attention tail ablation; never trains or touches a GPU/BPB model.
src := probes/tail
out := runs/tail
build ?= $(out)/build
flags := -std=c11 -O3 -march=native -Wall -Wextra -Werror
export LC_ALL := C

.PHONY: all check run
all: check run

$(build):
	mkdir -p $@

$(build)/tail_ablation: $(src)/tail_ablation.c $(src)/Makefile | $(build)
	gcc $(flags) $< -lm -o $@

check: $(build)/tail_ablation
	$(build)/tail_ablation --check | tee $(out)/check.txt

run: $(build)/tail_ablation $(src)/run.sh $(src)/analyze.py
	$(src)/run.sh
