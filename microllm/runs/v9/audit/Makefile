# Run from microllm. Keep V8 immutable.
out := runs/v9
b := $(out)/build
CC := gcc
CFLAGS := -std=gnu11 -O3 -march=native -fno-math-errno -fopenmp -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Iv8 -Iv9 -Iruns/v8/build -I$(b)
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
$(b)/fit: v9/fit.c $(b)/port.h v9/laws.h runs/v8/build/core_v.h | dirs
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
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
