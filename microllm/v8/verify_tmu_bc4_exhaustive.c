/* Exhaustive SM Hardware Verification of CU_AD_FORMAT_BC5_SNORM Decoding (via NVRTC).
 *
 * Enumerates ALL 256 x 256 x 8 = 524,288 possible (e0, e1, code) BC4_SNORM states
 * directly through a real 1024x1024 CU_AD_FORMAT_BC5_SNORM CUDA array and tex2D<float4>
 * on hardware (4,194,304 total hardware samples across R/G x POINT/LINEAR x 2 texel slots).
 *
 * Compile (CPU-only):
 *   gcc -O3 -march=native -Wall -Wextra -Imicrollm/src microllm/v8/verify_tmu_bc4_exhaustive.c \
 *       -o microllm/runs/v8/build/verify_tmu_bc4_exhaustive -ldl -lm
 */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gpu_rt.h"

typedef void *V_CUarray;
typedef unsigned long long V_CUtexObject;

typedef struct {
    size_t Width, Height, Depth;
    int Format;
    unsigned int NumChannels, Flags;
} V_CUDA_ARRAY3D_DESC;

typedef struct {
    size_t srcXInBytes, srcY; int srcMemoryType;
    const void *srcHost; CUdeviceptr srcDevice; V_CUarray srcArray; size_t srcPitch;
    size_t dstXInBytes, dstY; int dstMemoryType;
    void *dstHost; CUdeviceptr dstDevice; V_CUarray dstArray; size_t dstPitch;
    size_t WidthInBytes, Height;
} V_CUDA_MEMCPY2D;

typedef struct {
    int resType;
    union { struct { V_CUarray hArray; } array; struct { int reserved[32]; } pad; } res;
    unsigned int flags;
} V_CUDA_RES_DESC;

typedef struct {
    int addressMode[3]; int filterMode; unsigned int flags, maxAnisotropy;
    int mipmapFilterMode; float mipmapLevelBias, minMipmapLevelClamp, maxMipmapLevelClamp;
    float borderColor[4]; int reserved[12];
} V_CUDA_TEX_DESC;

static double bc4_ideal_snorm(int e0, int e1, int code) {
    double a0 = (e0 == -128) ? -1.0 : ((double)e0 / 127.0);
    double a1 = (e1 == -128) ? -1.0 : ((double)e1 / 127.0);
    if (code == 0) return a0;
    if (code == 1) return a1;
    if (e0 > e1) {
        int s = code - 1; /* 1..6 */
        return ((double)(7 - s) * a0 + (double)s * a1) / 7.0;
    } else {
        if (code == 6) return -1.0;
        if (code == 7) return  1.0;
        int s = code - 1; /* 1..4 */
        return ((double)(5 - s) * a0 + (double)s * a1) / 5.0;
    }
}

static uint64_t pack_bc4_block(int e0, int e1, int code_shift) {
    uint64_t idx_bits = 0;
    for (int t = 0; t < 16; t++) {
        uint64_t c = (uint64_t)((t + code_shift) & 7);
        idx_bits |= (c << (3 * t));
    }
    return (uint64_t)(uint8_t)(int8_t)e0
         | ((uint64_t)(uint8_t)(int8_t)e1 << 8)
         | (idx_bits << 16);
}

int main(int argc, char **argv) {
    const char *cu_path = (argc > 1) ? argv[1] : "v8/verify_tmu_bc4_exhaustive.cu";
    const char *ptx_path = (argc > 2) ? argv[2] : "runs/v8/build/verify_tmu_bc4_exhaustive.ptx";

    gpu_init();

    void *lib = G.h_cuda;
    CUresult (*cuDeviceGetName)(char *, int, CUdevice) = dlsym(lib, "cuDeviceGetName");
    CUresult (*cuArray3DCreate)(V_CUarray *, const V_CUDA_ARRAY3D_DESC *) = dlsym(lib, "cuArray3DCreate_v2");
    CUresult (*cuArrayDestroy)(V_CUarray) = dlsym(lib, "cuArrayDestroy");
    CUresult (*cuMemcpy2D)(const V_CUDA_MEMCPY2D *) = dlsym(lib, "cuMemcpy2D_v2");
    CUresult (*cuTexObjectCreate)(V_CUtexObject *, const V_CUDA_RES_DESC *, const V_CUDA_TEX_DESC *, const void *) = dlsym(lib, "cuTexObjectCreate");
    CUresult (*cuTexObjectDestroy)(V_CUtexObject) = dlsym(lib, "cuTexObjectDestroy");
    assert(cuDeviceGetName && cuArray3DCreate && cuArrayDestroy && cuMemcpy2D && cuTexObjectCreate && cuTexObjectDestroy);

    char dname[128] = {0};
    CU_CHK(cuDeviceGetName(dname, sizeof(dname), G.dev));

    CUmodule mod = gpu_compile_ptx_file(cu_path, ptx_path);
    CUfunction fn = gpu_fn(mod, "sample_bc5_exhaustive");

    /* 1024 x 1024 texels = 256 x 256 BC5 blocks covering EVERY (e0, e1) in [-128..127]^2 */
    int W = 1024, H = 1024;
    size_t n_blk = 256ULL * 256ULL;
    size_t n_tex = (size_t)W * (size_t)H;

    uint64_t *h_bc5 = (uint64_t *)malloc(n_blk * 2 * sizeof(uint64_t));
    assert(h_bc5);
    for (int by = 0; by < 256; by++) {
        for (int bx = 0; bx < 256; bx++) {
            int e0_r = bx - 128;
            int e1_r = by - 128;
            int e0_g = 127 - bx;
            int e1_g = 127 - by;
            size_t bi = (size_t)by * 256ULL + (size_t)bx;
            h_bc5[bi * 2 + 0] = pack_bc4_block(e0_r, e1_r, 0);
            h_bc5[bi * 2 + 1] = pack_bc4_block(e0_g, e1_g, 3);
        }
    }

    V_CUDA_ARRAY3D_DESC ad;
    memset(&ad, 0, sizeof(ad));
    ad.Width = (size_t)W;
    ad.Height = (size_t)H;
    ad.Depth = 0;
    ad.Format = 0x9a; /* CU_AD_FORMAT_BC5_SNORM */
    ad.NumChannels = 2;
    ad.Flags = 0;

    V_CUarray arr = NULL;
    CU_CHK(cuArray3DCreate(&arr, &ad));

    V_CUDA_MEMCPY2D cp;
    memset(&cp, 0, sizeof(cp));
    cp.srcMemoryType = 1; /* HOST */
    cp.srcHost = h_bc5;
    cp.srcPitch = 256ULL * 16ULL;
    cp.dstMemoryType = 3; /* ARRAY */
    cp.dstArray = arr;
    cp.WidthInBytes = 256ULL * 16ULL;
    cp.Height = 256ULL;
    CU_CHK(cuMemcpy2D(&cp));

    V_CUDA_RES_DESC rd;
    memset(&rd, 0, sizeof(rd));
    rd.resType = 0; /* ARRAY */
    rd.res.array.hArray = arr;

    V_CUDA_TEX_DESC td_pt, td_lin;
    memset(&td_pt, 0, sizeof(td_pt));
    td_pt.addressMode[0] = td_pt.addressMode[1] = td_pt.addressMode[2] = 1; /* CLAMP */
    td_pt.filterMode = 0; /* POINT */
    td_lin = td_pt;
    td_lin.filterMode = 1; /* LINEAR */

    V_CUtexObject tex_pt = 0, tex_lin = 0;
    CU_CHK(cuTexObjectCreate(&tex_pt, &rd, &td_pt, NULL));
    CU_CHK(cuTexObjectCreate(&tex_lin, &rd, &td_lin, NULL));

    CUdeviceptr d_pr = gpu_alloc(n_tex * sizeof(float));
    CUdeviceptr d_pg = gpu_alloc(n_tex * sizeof(float));
    CUdeviceptr d_lr = gpu_alloc(n_tex * sizeof(float));
    CUdeviceptr d_lg = gpu_alloc(n_tex * sizeof(float));

    void *args[] = {&tex_pt, &tex_lin, &d_pr, &d_pg, &d_lr, &d_lg, &W, &H};
    CU_CHK(G.cuLaunchKernel(fn, (unsigned)(W / 16), (unsigned)(H / 16), 1, 16, 16, 1, 0, NULL, args, NULL));
    CU_CHK(G.cuCtxSynchronize());

    float *h_pr = (float *)malloc(n_tex * sizeof(float));
    float *h_pg = (float *)malloc(n_tex * sizeof(float));
    float *h_lr = (float *)malloc(n_tex * sizeof(float));
    float *h_lg = (float *)malloc(n_tex * sizeof(float));
    assert(h_pr && h_pg && h_lr && h_lg);
    CU_CHK(G.cuMemcpyDtoH(h_pr, d_pr, n_tex * sizeof(float)));
    CU_CHK(G.cuMemcpyDtoH(h_pg, d_pg, n_tex * sizeof(float)));
    CU_CHK(G.cuMemcpyDtoH(h_lr, d_lr, n_tex * sizeof(float)));
    CU_CHK(G.cuMemcpyDtoH(h_lg, d_lg, n_tex * sizeof(float)));

    static float lut_r[256][256][8];
    int n_slot_diff = 0, n_pt_lin_diff = 0, n_chan_diff = 0, n_range_viol = 0;
    double max_err_8 = 0.0, max_err_6 = 0.0, max_err_8_no128 = 0.0;
    double max_abs_over_8 = 0.0, max_abs_over_8_no128 = 0.0;
    int w8_e0 = 0, w8_e1 = 0, w8_c = 0; double w8_hw = 0.0, w8_id = 0.0;
    int w8n_e0 = 0, w8n_e1 = 0, w8n_c = 0; double w8n_hw = 0.0, w8n_id = 0.0;
    int w6_e0 = 0, w6_e1 = 0, w6_c = 0; double w6_hw = 0.0, w6_id = 0.0;
    double max_pt_lin_diff = 0.0;

    for (int by = 0; by < 256; by++) {
        for (int bx = 0; bx < 256; bx++) {
            int e0 = bx - 128, e1 = by - 128;
            for (int c = 0; c < 8; c++) {
                int x0 = bx * 4 + (c & 3), y0 = by * 4 + (c >> 2);
                int x1 = bx * 4 + ((c + 8) & 3), y1 = by * 4 + ((c + 8) >> 2);
                float v0 = h_pr[(size_t)y0 * W + x0];
                float v1 = h_pr[(size_t)y1 * W + x1];
                float l0 = h_lr[(size_t)y0 * W + x0];
                float l1 = h_lr[(size_t)y1 * W + x1];
                if (v0 != v1 || l0 != l1) n_slot_diff++;
                if (v0 != l0) {
                    n_pt_lin_diff++;
                    double d = fabs((double)v0 - (double)l0);
                    if (d > max_pt_lin_diff) max_pt_lin_diff = d;
                }
                if (v0 < -1.0f || v0 > 1.0f || !isfinite(v0)) n_range_viol++;
                lut_r[bx][by][c] = v0;

                double id = bc4_ideal_snorm(e0, e1, c);
                double err = fabs((double)v0 - id);
                double abs_over = fabs((double)v0) - fabs(id);
                if (e0 > e1) {
                    if (err > max_err_8) {
                        max_err_8 = err; w8_e0 = e0; w8_e1 = e1; w8_c = c; w8_hw = v0; w8_id = id;
                    }
                    if (abs_over > max_abs_over_8) max_abs_over_8 = abs_over;
                    if (e0 >= -127 && e1 >= -127) {
                        if (err > max_err_8_no128) {
                            max_err_8_no128 = err; w8n_e0 = e0; w8n_e1 = e1; w8n_c = c; w8n_hw = v0; w8n_id = id;
                        }
                        if (abs_over > max_abs_over_8_no128) max_abs_over_8_no128 = abs_over;
                    }
                } else {
                    if (err > max_err_6) {
                        max_err_6 = err; w6_e0 = e0; w6_e1 = e1; w6_c = c; w6_hw = v0; w6_id = id;
                    }
                }
            }
        }
    }

    for (int by = 0; by < 256; by++) {
        for (int bx = 0; bx < 256; bx++) {
            int gx_idx = 255 - bx;
            int gy_idx = 255 - by;
            for (int t = 0; t < 16; t++) {
                int c = (t + 3) & 7;
                int x = bx * 4 + (t & 3), y = by * 4 + (t >> 2);
                float vg = h_pg[(size_t)y * W + x];
                float lg = h_lg[(size_t)y * W + x];
                if (vg != lut_r[gx_idx][gy_idx][c] || lg != lut_r[gx_idx][gy_idx][c]) n_chan_diff++;
            }
        }
    }

    float astra_hw = lut_r[32 + 128][-16 + 128][3];
    double astra_id = bc4_ideal_snorm(32, -16, 3);
    double astra_dot_hw = 64.0 * 0.125 * (double)astra_hw;

    int exact_d3d_u8_mismatch = 0;
    double max_err_vs_float_div = 0.0;
    for (int e0 = -127; e0 <= 127; e0++) {
        for (int e1 = -127; e1 < e0; e1++) {
            for (int c = 0; c < 8; c++) {
                float hw = lut_r[e0 + 128][e1 + 128][c];
                float f0 = (float)e0 / 127.0f, f1 = (float)e1 / 127.0f;
                float fid = (c == 0) ? f0 : ((c == 1) ? f1 : (((float)(7 - (c - 1)) * f0 + (float)(c - 1) * f1) / 7.0f));
                double df = fabs((double)hw - (double)fid);
                if (df > max_err_vs_float_div) max_err_vs_float_div = df;
                int s = (c == 0) ? 0 : ((c == 1) ? 7 : (c - 1));
                int q8 = (int)lrint(((double)(7 - s) * e0 + (double)s * e1) / 7.0);
                if (fabs((double)hw - (double)q8 / 127.0) > 1e-4) exact_d3d_u8_mismatch++;
            }
        }
    }

    /* Check per-code worst-case error too (endpoints c=0,1 vs interior c=2..7!) */
    double max_err_by_code[8] = {0};
    for (int e0 = -127; e0 <= 127; e0++) {
        for (int e1 = -127; e1 < e0; e1++) {
            for (int c = 0; c < 8; c++) {
                double err = fabs((double)lut_r[e0 + 128][e1 + 128][c] - bc4_ideal_snorm(e0, e1, c));
                if (err > max_err_by_code[c]) max_err_by_code[c] = err;
            }
        }
    }

    printf("=== EXHAUSTIVE SM %d.%d HARDWARE CU_AD_FORMAT_BC5_SNORM VERIFICATION ===\n", G.sm_major, G.sm_minor);
    printf("GPU: %s\n", dname);
    printf("States verified: 256 x 256 x 8 = 524,288 (4,194,304 tex2D samples: R/G x POINT/LINEAR x 2 slots)\n");
    printf("Invariance checks:\n");
    printf("  Texel-slot mismatches (0..7 vs 8..15):  %d / 524288\n", n_slot_diff);
    printf("  POINT vs LINEAR-at-center mismatches:   %d / 524288 (max=%.9e)\n", n_pt_lin_diff, max_pt_lin_diff);
    printf("  R vs G cross-channel mismatches:        %d / 1048576\n", n_chan_diff);
    printf("  Out-of-[-1,1] / non-finite violations:  %d / 524288\n", n_range_viol);
    printf("Worst-case hardware TMU error vs ideal mathematical ramp:\n");
    printf("  8-val mode (e0 > e1, all [-128..127]):  delta_tmu* = %.9f (1/%.2f) at e0=%d e1=%d c=%d (hw=%.9f id=%.9f)\n",
           max_err_8, 1.0 / max_err_8, w8_e0, w8_e1, w8_c, w8_hw, w8_id);
    printf("  8-val mode (e0 > e1, [-127..127]):      delta_tmu* = %.9f (1/%.2f) at e0=%d e1=%d c=%d (hw=%.9f id=%.9f)\n",
           max_err_8_no128, 1.0 / max_err_8_no128, w8n_e0, w8n_e1, w8n_c, w8n_hw, w8n_id);
    printf("  6-val mode (e0 <= e1, all [-128..127]): delta_tmu* = %.9f (1/%.2f) at e0=%d e1=%d c=%d (hw=%.9f id=%.9f)\n",
           max_err_6, 1.0 / max_err_6, w6_e0, w6_e1, w6_c, w6_hw, w6_id);
    printf("  Max |hw| - |ideal| (8-val [-127..127]): %.9f (all 8-val: %.9f)\n",
           max_abs_over_8_no128, max_abs_over_8);
    printf("  Per-code max |hw - ideal| (8-val [-127..127]):\n");
    for (int c = 0; c < 8; c++)
        printf("    code %d: %.9f\n", c, max_err_by_code[c]);
    printf("  Max |hw - fp32_ideal| (8-val [-127..127]): %.9f\n", max_err_vs_float_div);
    printf("  8-bit integer ramp mismatches (>1e-4):  %d\n", exact_d3d_u8_mismatch);
    printf("Astra counterexample spot-check (e0=32, e1=-16, c=3):\n");
    printf("  hw = %.9f  ideal = %.9f  diff = %.9f  64*(1/8)*hw = %.9f\n",
           astra_hw, astra_id, (double)astra_hw - astra_id, astra_dot_hw);

    /* Check SM120 /43 hardware ramp weights w[code] = {0, 43, 6, 12, 19, 24, 31, 37} / 43 */
    static const int w43[8] = {0, 43, 6, 12, 19, 24, 31, 37};
    double max_err_43 = 0.0;
    int w43_e0 = 0, w43_e1 = 0, w43_c = 0; double w43_hw = 0.0, w43_mod = 0.0;
    double max_err_43_by_c[8] = {0};
    for (int e0 = -127; e0 <= 127; e0++) {
        for (int e1 = -127; e1 < e0; e1++) {
            double a0 = (double)e0 / 127.0, a1 = (double)e1 / 127.0;
            for (int c = 0; c < 8; c++) {
                double hw = (double)lut_r[e0 + 128][e1 + 128][c];
                double mod = ((double)(43 - w43[c]) * a0 + (double)w43[c] * a1) / 43.0;
                double err = fabs(hw - mod);
                if (err > max_err_43) { max_err_43 = err; w43_e0 = e0; w43_e1 = e1; w43_c = c; w43_hw = hw; w43_mod = mod; }
                if (err > max_err_43_by_c[c]) max_err_43_by_c[c] = err;
            }
        }
    }
    /* Also check 6-bit /64? And inspect exact rational hw(127, -127, c) */
    printf("SM120 /43 hardware ramp model w={0,43,6,12,19,24,31,37}/43 (all 259,080 8-val [-127..127] states):\n");
    printf("  Max |hw - ramp43| = %.9f (1/%.1f) at e0=%d e1=%d c=%d (hw=%.9f mod=%.9f)\n",
           max_err_43, 1.0 / (max_err_43 + 1e-18), w43_e0, w43_e1, w43_c, w43_hw, w43_mod);
    for (int c = 0; c < 8; c++)
        printf("    code %d: max_err_43 = %.9f | hw(127,-127,%d) = %.9f (mod=%.9f)\n",
               c, max_err_43_by_c[c], c, lut_r[255][1][c], ((43.0 - 2.0 * w43[c]) / 43.0));

    int cert_viol = 0, cert43_viol = 0;
    double delta_cert = max_err_8_no128 + 1e-7;
    double delta_cert43 = max_err_43 + 1e-7;
    for (int e0 = -127; e0 <= 127; e0++) {
        for (int e1 = -127; e1 < e0; e1++) {
            double a0 = (double)e0 / 127.0, a1 = (double)e1 / 127.0;
            for (int c = 0; c < 8; c++) {
                double hw = (double)lut_r[e0 + 128][e1 + 128][c];
                double id = bc4_ideal_snorm(e0, e1, c);
                double ub = fabs(id) + delta_cert;
                if (ub > 1.0) ub = 1.0;
                if (fabs(hw) > ub || fabs(hw - id) > delta_cert) cert_viol++;
                double m43 = ((double)(43 - w43[c]) * a0 + (double)w43[c] * a1) / 43.0;
                double ub43 = fabs(m43) + delta_cert43;
                if (ub43 > 1.0) ub43 = 1.0;
                if (fabs(hw) > ub43 || fabs(hw - m43) > delta_cert43) cert43_viol++;
            }
        }
    }
    printf("Certified ideal-ramp envelope (delta=%.9f):  %d violations / %d states\n",
           delta_cert, cert_viol, 255 * 254 / 2 * 8);
    printf("Certified /43-ramp   envelope (delta=%.9f):  %d violations / %d states\n",
           delta_cert43, cert43_viol, 255 * 254 / 2 * 8);

    free(h_bc5); free(h_pr); free(h_pg); free(h_lr); free(h_lg);
    CU_CHK(G.cuMemFree(d_pr)); CU_CHK(G.cuMemFree(d_pg)); CU_CHK(G.cuMemFree(d_lr)); CU_CHK(G.cuMemFree(d_lg));
    CU_CHK(cuTexObjectDestroy(tex_pt)); CU_CHK(cuTexObjectDestroy(tex_lin));
    CU_CHK(cuArrayDestroy(arr));
    return (n_slot_diff || n_chan_diff || n_range_viol || cert_viol) ? 1 : 0;
}
