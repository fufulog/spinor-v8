# Run from microllm.
out := runs/loop
build := $(out)/build
cache := $(out)/cache
flags := -std=c11 -O3 -march=native -fno-math-errno -Wall -Wextra -Werror
replay := daughter/replay.h daughter/daughter.h probes/episodic/probe.h probes/episodic/copy_cache.h
written := written/machine.c written/machine.h written/corpus.h
export OMP_NUM_THREADS ?= 6
export LC_ALL := C
.DELETE_ON_ERROR:
$(build):
	mkdir -p $@
$(build)/prior: loop/prior.c $(written) $(replay) | $(build)
	gcc $(flags) -Wno-unused-function -fopenmp $< -lm -o $@
$(build)/merge_check: loop/merge_check.c probes/tail/tail_ablation.c | $(build)
	gcc $(flags) -fopenmp $< -lm -o $@
program := loop/program.h loop/program.c
$(build)/recall: loop/recall.c $(program) $(replay) | $(build)
	gcc $(flags) -Wno-unused-function -fopenmp $< loop/program.c -lm -o $@
field := loop/field.c loop/field.h loop/phase.h
mix := loop/mix.h loop/mix.c loop/program.h $(field)
$(build)/score: loop/score.c $(mix) $(replay) | $(build)
	gcc $(flags) -Wno-unused-function -fopenmp $< loop/mix.c loop/field.c -lm -o $@
phase_src := loop/phase.c loop/phase.h
phase_inputs := loop/phase_extract.c $(phase_src) src/gpu_rt.h probes/episodic/probe.h
$(build)/phase_m3: $(phase_inputs) src/engine.c src/spinor_stream.h | $(build)
	clang $(flags) -Wno-unused-parameter $< loop/phase.c -ldl -lm -o $@
$(build)/phase_v5: $(phase_inputs) src/engine_v2.c | $(build)
	clang $(flags) -DSCORE_V5 -Wno-unused-parameter $< loop/phase.c -ldl -lm -o $@
$(build)/field_cache: loop/field_cache.c $(field) $(replay) | $(build)
	gcc $(flags) -Wno-unused-function -fopenmp $< loop/field.c -lm -o $@
domains := specialist/domains.c specialist/domain.h written/corpus.c written/corpus.h
$(build)/domains: $(domains) $(replay) | $(build)
	gcc $(flags) -Wno-unused-function -fopenmp $< written/corpus.c -lm -o $@
decode := loop/decode.c loop/decode.h $(written) $(program) $(mix) $(phase_src) \
    daughter/daughter.c written/corpus.c $(replay)
impl := loop/decode.c loop/program.c loop/mix.c loop/phase.c loop/field.c
# Reuse the archived internal helpers. Its main function already redefines
# main around the engine, so omit the old CLI at the local build boundary.
$(build)/live_base.h: written/live_written.c | $(build)
	sed '/^int main(/,$$d' $< >$@
$(build)/live $(build)/live_ref: loop/live.c loop/swap.h $(build)/live_base.h $(decode) src/engine.c src/spinor_stream.h src/gpu_rt.h daughter/history.h $(build)/local_forward.h loop/parallel.h loop/local.cu | $(build)
	clang $(flags) $(localflags) -I$(build) -Iwritten -Wno-unused-function -Wno-unused-parameter \
		-Wno-unknown-pragmas $< $(impl) -ldl -lm -o $@
$(build)/check: loop/check.c $(decode) | $(build)
	clang $(flags) -O1 -g -Wno-unknown-pragmas -fsanitize=address,undefined \
		-fno-sanitize-recover=all -fno-omit-frame-pointer $< $(impl) -lm -o $@
.PHONY: check
check: $(build)/check
	@set -e; d=$$(mktemp -d); trap 'rm -rf -- "$$d"' EXIT; $(build)/check "$$d/check.bin"
$(build)/cost $(build)/cost_ref: loop/cost.c $(build)/live_base.h src/engine.c src/spinor_stream.h src/gpu_rt.h $(replay) $(build)/local_forward.h loop/parallel.h loop/local.cu | $(build)
	clang $(flags) $(localflags) -I$(build) -Iwritten -Wno-unused-function -Wno-unused-parameter \
	    $< daughter/daughter.c -ldl -lm -o $@
$(build)/local_forward.h: src/spinor_stream.h | $(build)
	sed -n '/^static void model_stream_chunk(/,/^}/p' $< | \
		sed 's/model_stream_chunk(/parallel_chunk(/;s/launch_grid(SK.cx_loc_boltz32_stream, 1, H, 32, alb);/parallel_local(alb,T,H);/' > $@
	@test "$$(grep -c 'parallel_local(' $@)" = 1
local := $(build)/local_forward.h loop/parallel.h loop/local.cu
$(build)/equivalence: loop/equivalence.c $(local) $(build)/live_base.h src/engine.c src/gpu_rt.h $(replay) | $(build)
	clang $(flags) $(localflags) -I$(build) -Iwritten -Wno-unused-function -Wno-unused-parameter $< daughter/daughter.c -ldl -lm -o $@
$(build)/live_ref $(build)/cost_ref: localflags = -DORIGINAL_LOCAL
$(build)/algebra $(build)/algebra32: loop/algebra.c | $(build)
	gcc $(flags) $(if $(filter %32,$@),-DSINGLE) $< -lm -o $@
.PHONY: algebra
algebra: $(build)/algebra $(build)/algebra32
	$(build)/algebra
	$(build)/algebra32
$(build)/head $(build)/head32: loop/head.c loop/head.h loop/algebra.c $(build)/live_base.h src/engine.c src/spinor_stream.h src/gpu_rt.h $(replay) | $(build)
	clang $(flags) -DCHECK_REAL $(if $(filter %32,$@),-DSINGLE) -I$(build) -Iwritten \
		-Wno-unused-function -Wno-unused-parameter $< loop/algebra.c daughter/daughter.c -ldl -lm -o $@
.PHONY: head
head: $(build)/head $(build)/head32
	$(build)/head
	$(build)/head32
