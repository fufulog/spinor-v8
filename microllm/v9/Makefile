# Run from microllm. Keep V8 immutable.
out := runs/v9
b := $(out)/build
CC := gcc
CFLAGS := -std=gnu11 -O3 -march=native -fno-math-errno -fopenmp -fmax-errors=4 -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Iv8 -Iv9 -Iruns/v8/build -iquote $(b)
LDLIBS := -lm -pthread
export OMP_WAIT_POLICY := PASSIVE
export OMP_NUM_THREADS ?= 12
export OPENBLAS_NUM_THREADS := 1
py := uv run --no-project --offline --python 3.12 --with numpy==2.5.5 python
.DELETE_ON_ERROR:
.PHONY: check-inputs geometry dirs
check-inputs:
	sha256sum -c --quiet $(out)/inputs.sha256 $(out)/protocol.sha256
dirs:
	mkdir -p $(b) $(out)/audit $(out)/model $(out)/logs $(out)/scores $(out)/panel
geometry: dirs check-inputs
	$(py) v9/geometry.py > $(out)/logs/geometry.log
	cat $(out)/logs/geometry.log
$(b)/port.h: v9/instrument.py v8/spin4_blood.c | dirs
	python3 $< > $@
$(b)/fit: v9/fit.c $(b)/port.h $(b)/fast_core_v.h v9/laws.h v9/fast.h | dirs
	$(CC) -DFAST9 $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: check
check: check-inputs $(b)/fit
	$(b)/fit verify
.PHONY: trace
$(b)/orig_trace: v9/check_replay.c v8/spin4_blood.c | dirs
	$(CC) $(CFLAGS) -DORIGINAL $< -o $@ $(LDLIBS)
$(b)/new_trace: v9/check_replay.c $(b)/port.h v9/laws.h | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
trace: $(b)/orig_trace $(b)/new_trace
	$(b)/orig_trace >$(out)/audit/orig.trace
	$(b)/new_trace >$(out)/audit/new.trace
	cmp $(out)/audit/orig.trace $(out)/audit/new.trace
$(b)/check_cursor: v9/check_cursor.c v9/cursor.h | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: cursor-check
cursor-check: $(b)/check_cursor
	$< >$(out)/logs/cursor.log
	cat $(out)/logs/cursor.log
$(b)/panel: v9/panel.c v8/v85_decode.c v8/vstream.h v8/model.h | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: panel
panel: check-inputs $(b)/panel
	$(b)/panel cal val
$(b)/study: v9/study.c v9/cursor.h v9/cursor_fit.h | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: local
local: cursor-check panel $(b)/study
	$(b)/study fit >$(out)/logs/local.log
	grep ' val ' $(out)/logs/local.log
$(b)/long: v9/long.c v9/study.c v9/cursor_fit.h v9/cursor.h v8/repo_memory.c | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: long
long: $(b)/long
	$< 4096 fit >$(out)/logs/long_fit.log
	$< 4096 val >$(out)/logs/long_val.log
	cat $(out)/logs/long_val.log
$(b)/check_shared: v9/check_shared.c v9/shared7.h v9/cursor.h v8/repo_memory.c | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: shared
shared: $(b)/check_shared
	@for part in fit val test;do $< $$part verify || exit 1;done
$(b)/reader7: v9/reader7.c v9/reader7.h v9/shared7.h v9/cursor.h v8/repo_memory.c | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: reader
reader: $(b)/reader7
	$< pack
	@for part in fit val test;do $< $$part || exit 1;done
$(b)/decode: v9/decode.c v9/cursor.h v9/ring.h v8/v85_decode.c v8/vstream.h | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: decode bench
decode: $(b)/decode
	$< pack
	$< check val
bench: $(b)/decode
	taskset -c 3 $< bench 8192 9 >$(out)/bench.csv
$(b)/fast_core_v.h: v9/fastgen.py runs/v8/build/core_v.h | dirs
	python3 $< > $@
$(b)/fast: v9/fit.c $(b)/port.h $(b)/fast_core_v.h v9/laws.h v9/fast.h | dirs
	$(CC) -DFAST9 -iquote $(b) $(CFLAGS) $< -o $@ $(LDLIBS)
$(b)/cohort: v9/cohort.cpp v6/corpus.cpp | dirs
	g++ -O3 -march=native -std=c++17 -fmax-errors=4 -Wall -Wextra -Werror $< -lcrypto -o $@
.PHONY: cohort
cohort: $(b)/cohort check-inputs
	@set -eu;sha256sum -c --quiet $(out)/cohort_input.sha256 $(out)/scale.sha256; \
	if [ -e $(out)/cohort.sha256 ]; then sha256sum -c --quiet $(out)/cohort.sha256;else \
	stage=$$(mktemp -d $(out)/cohort.XXXXXXX);$< $$stage/new > $(out)/logs/cohort.log; \
	for p in $$stage/new/*;do test ! -e $(out)/$$(basename $$p);done; \
	mv $$stage/new/* $(out)/;rmdir $$stage/new $$stage; \
	sha256sum v9/cohort.cpp $(out)/expanded.* $(out)/confirm.* >$(out)/cohort.sha256;fi
$(b)/joint_core_v.h: $(b)/fast_core_v.h v9/jointgen.py | dirs
	python3 v9/jointgen.py >$@
$(b)/joint: v9/joint.c v9/fit.c $(b)/port.h $(b)/joint_core_v.h v9/latent.h v9/fast.h v9/laws.h v9/cursor.h v9/cursor_fit.h v9/ring.h | dirs
	$(CC) -DFAST9 -DJOINT9 $(CFLAGS) $< -o $@ $(LDLIBS)
$(b)/check_latent: v9/check_latent.c v9/latent.h v9/cursor.h v9/cursor_fit.h v9/ring.h | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: check-joint
check-joint: $(b)/joint $(b)/check_latent
	$(b)/check_latent
	$(b)/joint verify
$(b)/archive: v9/archive.cpp v9/fm_format.h | dirs
	g++ -O3 -march=native -std=c++17 -fmax-errors=4 -Wall -Wextra -Werror -fopenmp $< -o $@
.PHONY: archives
archives: cohort $(b)/archive
	@set -eu; if test -e $(out)/archives.sha256;then sha256sum -c --quiet $(out)/archives.sha256;else \
	for size in 498 16000 128000;do $(b)/archive $$size $(out)/model/$$size.fm; done; \
	sha256sum v9/archive.cpp v9/fm_format.h $(out)/model/*.fm >$(out)/archives.sha256;fi
$(b)/check_fm: v9/check_fm.c v9/fm.h v9/fm_format.h v9/cursor.h | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: check-fm
check-fm: $(b)/check_fm
	$< >$(out)/logs/check_fm.log
	cat $(out)/logs/check_fm.log
$(b)/external: v9/external.c v9/study.c v9/fm.h v9/cursor.h v9/cursor_fit.h | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: external
external: $(b)/external
	@set -eu;for size in 16000 498 128000;do $< $$size fit >$(out)/logs/external_$$size.log;grep ' val ' $(out)/logs/external_$$size.log;done
graph_deps := v9/levels.h v9/fm.h v9/fm_format.h v9/cursor.h v9/ring.h v9/cascade.h v9/cursor_fit.h v9/online.h
$(b)/check_levels: v9/check_levels.c $(graph_deps) | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: check-levels
check-levels: $(b)/check_levels
	$< >$(out)/logs/check_levels.log
	cat $(out)/logs/check_levels.log
$(b)/compare: v9/compare.c v9/study.c $(graph_deps) | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: depths
depths: $(b)/compare check-levels
	@set -eu;for design in joint all external swap both reverse live;do \
		log=$(out)/logs/graph_$${design}_16000.log; \
		$< $$design 16000 fit pack v85_42 v85_137 >$$log;grep ' val ' $$log;done
$(b)/static: v9/static.c v8/compile.c v8/memory.h | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
$(out)/model/expanded.pm: $(b)/static $(out)/expanded.bin
	@test ! -e $@ && $< >$(out)/logs/expanded_pm.log
	cat $(out)/logs/expanded_pm.log
parent_deps := v9/parent.h v8/v85_decode.c v8/vstream.h v8/model.h v8/bridge_fit.h v8/compiled.h
$(b)/measure: v9/measure.c v9/compare.c v9/study.c $(parent_deps) $(graph_deps) | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
$(b)/check_depth: v9/check_depth.c v9/depth.h v9/hot.h $(graph_deps) | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: check-depth
check-depth: $(b)/check_depth
	$< >$(out)/logs/check_depth.log
	cat $(out)/logs/check_depth.log
stream_deps := v9/engine.h v9/compare.c v9/study.c v9/depth.h v9/hot.h $(graph_deps) $(parent_deps)
$(b)/stream: v9/stream.c v9/cycle.h v9/period.h $(stream_deps) | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: stream-check
stream-check: $(b)/stream
	$< check val all 128000 bare norm_31337 norm_44321 mean_31337 mean_44321
$(b)/archive_core.h: v9/archive.cpp | dirs
	sed '/^int main/,$$d' $< >$@
$(b)/repack: v9/repack.cpp $(b)/archive_core.h v9/fm_format.h | dirs
	g++ -O3 -march=native -fopenmp -std=c++17 -fmax-errors=4 -Wall -Wextra -Werror -iquote $(b) -Iv9 $< -o $@
.PHONY: halves
halves: $(b)/repack cohort
	@set -eu; if test -e $(out)/halves.sha256; then sha256sum -c --quiet $(out)/halves.sha256;else \
	for i in 0 1;do $< $(out)/expanded.bin $(out)/model/half$$i.fm $$((i*64000)) 64000;done; \
	sha256sum $(out)/model/half?.fm $(out)/expanded.* ../evidence/v9/scale2.md >$(out)/halves.sha256;fi
$(b)/cross_fit.h $(b)/cross_verify.h $(b)/cross_port.h $(b)/cross_core_v.h &: v9/crossgen.py v9/joint.c v9/fit.c $(b)/port.h $(b)/fast_core_v.h
	python3 v9/crossgen.py
$(b)/cross: v9/cross.c v9/cross.h $(b)/cross_fit.h $(b)/cross_verify.h $(b)/cross_port.h $(b)/cross_core_v.h v9/laws.h v9/fast.h $(graph_deps) | dirs
	$(CC) -DFAST9 -DJOINT9 $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: check-cross
check-cross: $(b)/cross halves
	$< verify >$(out)/logs/cross_verify.log
	cat $(out)/logs/cross_verify.log
$(b)/check_period: v9/check_period.c v9/period.h v9/hot.h $(graph_deps) | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: check-period
check-period: $(b)/check_period
	$< >$(out)/logs/check_period.log
	cat $(out)/logs/check_period.log
$(b)/orbits: v9/orbits.c v9/period.h v9/cycle.h $(stream_deps) | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
$(b)/check_cycle: v9/check_cycle.c v9/cycle.h v9/period.h v9/hot.h $(graph_deps) | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: check-cycle
check-cycle: $(b)/check_cycle
	$< >$(out)/logs/check_cycle.log
	cat $(out)/logs/check_cycle.log
$(b)/longgraph.h: v9/longgraph.py v9/compare.c v9/cascade.h | dirs
	python3 $<
hist_deps := v9/history.h v9/reader7.h v9/shared7.h v8/repo_memory.c $(b)/longgraph.h $(graph_deps)
$(b)/history: v9/history.c $(hist_deps) | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
$(b)/check_history: v9/check_history.c v9/history.c v9/history_stream.h $(hist_deps) | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
.PHONY: gpu-check
gpu-check: dirs
	python3 v9/gpu_check.py
$(b)/tangent7: v9/tangent7.c v9/tangent7.h v9/tangent.h v9/history.c v9/history_stream.h $(hist_deps) | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
