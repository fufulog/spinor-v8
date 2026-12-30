CC := clang
CFLAGS := -O3 -march=native -Wall -Wextra -Wno-unused-parameter -std=c11
LDFLAGS := -ldl -lm

engine: engine.c gpu_rt.h
	$(CC) $(CFLAGS) engine.c -o engine $(LDFLAGS)

engine_v2: engine_v2.c gpu_rt.h
	$(CC) $(CFLAGS) engine_v2.c -o engine_v2.tmp $(LDFLAGS)
	mv engine_v2.tmp engine_v2

clean:
	rm -f engine kernels.ptx
