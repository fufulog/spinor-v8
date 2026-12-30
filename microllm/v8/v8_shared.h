#pragma once
#define main v8_training_main
#include "engine_v8.c"
#undef main
#include <assert.h>

static void init_driver(void) {
    gpu_init();
    g_gemmEx = (cublasGemmEx_fn)sym_req(G.h_cublas, "cublasGemmEx");
    kernels_load("src/kernels_v2.cu", "src/kernels_v2.ptx");
    g_fp16 = MIXED_HALF;
}

static void from_ckpt(Model *m, const char *file) {
    uint32_t hdr[4];
    FILE *f = fopen(file, "rb");
    if (!f || fread(hdr, 4, 4, f) != 4 || hdr[0] != 0x53504e31u || hdr[3] < 1 || hdr[3] > MAX_LAYERS) {
        fprintf(stderr, "Missing or invalid checkpoint %s\n", file);
        exit(1);
    }
    fclose(f);
    ArmKind kind = (ArmKind)hdr[1];
    assert(kind == ARM_V8_12L_D256_F896_NG65K || kind == ARM_V8_12L_D256_NG65K ||
           kind == ARM_V7_6L_BASE_8M);
    ModelCfg cfg = make_cfg(kind, (int)hdr[3], 1);
    assert(hdr[2] == (unsigned)cfg.dim);
    model_init(m, cfg, 42);
    model_load(m, file);
}
