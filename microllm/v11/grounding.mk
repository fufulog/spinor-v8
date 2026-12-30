# Run from microllm. A single immutable model prefill serves each group of draws.
dir := runs/v11/grounding
bin := $(dir)/replay_draws
src := v11/replay_draws.c
krampus := /media/joseph/LinuxD/Projects/Repos/krampus/on.cpp
deps := $(src) v11/gen_cpu.c v7/spinor_cpu.h
.DELETE_ON_ERROR:
$(bin): $(deps)
	mkdir -p $(dir)
	ftlc -O3 $(src) -lm -o $@
$(bin)-checked: $(deps) $(krampus)
	mkdir -p $(dir)
	ftlc-plugins -O3 $(src) $(krampus) -lm -o $@
.PHONY: checked
checked: $(bin)-checked

contrast := $(dir)/comment_contrast
$(contrast): v11/comment_contrast.c v11/gen_cpu.c v7/spinor_cpu.h
	mkdir -p $(dir)
	ftlc -O3 $< -lm -o $@
$(contrast)-checked: v11/comment_contrast.c v11/gen_cpu.c v7/spinor_cpu.h $(krampus)
	mkdir -p $(dir)
	ftlc-plugins -O3 $< $(krampus) -lm -o $@
checked: $(contrast)-checked

# Verify the saved audit by default. Rerun the full fixed protocol with 'make -f v11/grounding.mk rerun'.
SHELL := /bin/bash
.SHELLFLAGS := -eo pipefail -c
.DEFAULT_GOAL := verify
.PHONY: verify rerun binaries
binaries: $(bin) $(contrast)
verify: binaries
	sha256sum --quiet -c $(dir)/inputs.sha256
	python3 v11/verify_grounding.py
	cd ../evidence/v11/grounding/rule30 && BLOOD_NO_VERDICT_CACHE=1 blood test --engine native

rerun: binaries
	sha256sum --quiet -c $(dir)/inputs.sha256
	python3 -u v11/audit_grounding.py | tee $(dir)/scores.log
	python3 -u v11/eve_replay.py | tee $(dir)/eve_replay.log
	python3 -u v11/grade_eve.py | tee $(dir)/eve_grade.log
	python3 -u v11/verify_eve_passes.py | tee $(dir)/eve_stronger.log
	python3 -u v11/penalty_replay.py | tee $(dir)/penalty.log
	python3 -u v11/repair_cast_probe.py | tee $(dir)/repair.log
	python3 -u v11/eval_eve_blind_transfer.py | tee $(dir)/eve_secondary.log
	python3 -u v11/ground_controls.py | tee $(dir)/controls.log
	python3 -u v11/rule30_transfer.py | tee $(dir)/rule30.log
	python3 -u v11/operator_probe.py | tee $(dir)/operator.log
	python3 -u v11/test_comment_contrast.py | tee $(dir)/contrast.log
	python3 -u v11/operator_transfer.py | tee $(dir)/operator_transfer.log
	$(MAKE) -f v11/grounding.mk verify
