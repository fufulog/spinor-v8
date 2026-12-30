# Invoke from microllm with make -f v12/Makefile.
out := runs/v12/build
krampus := /media/joseph/LinuxD/Projects/Repos/krampus/on.cpp
bins := $(out)/prefix
.DELETE_ON_ERROR:
.PHONY: all checked
all: $(bins)
checked: $(addsuffix -checked,$(bins))
$(out)/%: v12/%.c v7/spinor_cpu.h
	@mkdir -p $(out)
	ftlc -O3 $< -lm -o $@
$(out)/%-checked: v12/%.c v7/spinor_cpu.h $(krampus)
	@mkdir -p $(out)
	ftlc-plugins -O3 $< $(krampus) -lm -o $@
