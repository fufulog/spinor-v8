# From microllm: make -f daughter/Makefile
# The default verifies and replays the saved experiment offline on CPU.
.DEFAULT_GOAL := report
.DELETE_ON_ERROR:
out := runs/daughter
build := $(out)/build
src := daughter
cflags := -std=c11 -march=native -O3 -fno-math-errno -Wall -Wextra -Werror
core := $(src)/daughter.c $(src)/daughter.h probes/episodic/copy_cache.h
history := $(src)/history.c $(src)/history.h
export OMP_NUM_THREADS ?= 6
export LC_ALL := C

$(build)/bench: $(src)/bench.c $(src)/replay.h $(core) probes/episodic/probe.h | $(build)
	gcc $(cflags) -fopenmp $(src)/bench.c $(src)/daughter.c -lm -o $@
$(build):
	mkdir -p $@

.PHONY: check
check: $(build)/check $(build)/cases
	$(build)/check
	$(build)/cases --check

$(build)/check: $(src)/check.c $(core) $(history) | $(build)
	clang $(cflags) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all $< $(src)/history.c -lm -o $@

.PHONY: validation test
validation test: $(build)/bench check
	bash $(src)/experiment.sh $(if $(filter validation,$@),val,test)

.PHONY: live
live: $(build)/daughter_m3 $(build)/daughter_v5
$(build)/daughter_m3: $(src)/live.c $(core) $(history) probes/episodic/probe.h src/engine.c src/spinor_stream.h src/gpu_rt.h | $(build)
	clang $(cflags) -Wno-unused-parameter $< $(src)/daughter.c $(src)/history.c -ldl -lm -o $@
$(build)/daughter_v5: $(src)/live.c $(core) $(history) probes/episodic/probe.h src/engine_v2.c src/spinor_stream.h src/gpu_rt.h | $(build)
	clang $(cflags) -DSCORE_V5 -Wno-unused-parameter $< $(src)/daughter.c $(src)/history.c -ldl -lm -o $@

$(build)/report: $(src)/report.c | $(build)
	gcc $(cflags) $< -lm -o $@
$(build)/retention: $(src)/retention.c $(src)/replay.h $(src)/history.h $(core) probes/episodic/probe.h | $(build)
	gcc $(cflags) -fopenmp $< $(src)/daughter.c -lm -o $@
$(build)/cases: probes/written/cases.c | $(build)
	clang $(cflags) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all $< -lm -o $@
$(build)/dyck: probes/written/dyck.c | $(build)
	gcc $(cflags) -ffp-contract=off -fopenmp $< -lzip -lm -o $@

.PHONY: report paper inputs samples regrade restore overlap
paper: $(build)/dyck
report paper: $(build)/bench $(build)/report $(build)/retention check
	bash $(src)/experiment.sh both
	bash $(src)/analyze.sh $@

# Recovery commands never replace measurements with different results.
# Rebuild only missing or corrupt observations. The GPU is needed on a miss.
inputs:
	$(MAKE) -f probes/episodic/Makefile build=$(build) $(build)/m3 $(build)/v5
	bash $(src)/rebuild.sh paths
$(build)/spinor_train: $(wildcard blood_spinor/spinor/*.blood blood_spinor/spinor_train/*.blood) blood_spinor/workspace.blood | $(build)
	cd blood_spinor/spinor_train && blood build -o ../../$@
samples: $(build)/spinor_train $(build)/daughter_m3
	bash $(src)/rebuild.sh samples
regrade: $(build)/spinor_train
	bash $(src)/rebuild.sh regrade
overlap: | $(build)
	@set -e; t=$$(mktemp "$(build)/overlap.XXXXXX"); trap 'rm -f "$$t"' EXIT; \
	gawk -f daughter/overlap.awk data/blood_val.bin data/blood_test.bin data/blood_train.bin \
	    data/blood_train_v2.bin data/blood_train_v3.bin > "$$t"; \
	mv "$$t" $(out)/overlap.csv; cat $(out)/overlap.csv
restore: inputs
	$(MAKE) -f daughter/Makefile test
	$(MAKE) -f daughter/Makefile samples
	$(MAKE) -f daughter/Makefile report
