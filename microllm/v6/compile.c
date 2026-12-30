#define _POSIX_C_SOURCE 200809L
#include "../src/gpu_rt.h"
int main(void) {
    gpu_init();
    return gpu_compile_ptx_file("runs/v6/build/stream.cu","runs/v6/build/stream.ptx")?0:1;
}
