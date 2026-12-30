/* Experiment A: "Can the GPU TMU Act as a Hardware Foveated Subword-Patch Tokenizer?"
 * Uses REAL Blackwell SM 12.0 CU_AD_FORMAT_BC5_SNORM + CU_TR_FILTER_MODE_LINEAR hardware
 * bilinear filtering (sampling at vertical midpoint fy = 2k + 1.0f averages 2 bytes in 1 TMU op!)
 * on 12-layer Spinor-V8-12L-27M (V8_Base_8K) across 4 x 8 KB = 32,768 B of blood_test.bin!
 *
 * Compares 6 modes (zero retraining!):
 *   0: Mip 0  (1B byte-level BC5_SNORM, 4x VRAM)
 *   1: Mip 1  (2B HW bilinear bigram patch at fy=2k+1.0f, 8x VRAM eq, 2x fewer cold ops!)
 *   2: Mip 2  (4B subword patch, 16x VRAM eq, 4x fewer cold ops!)
 *   3: Foveated BLT-Mip1 (surprise > tau -> 1B Mip0; boilerplate -> 2B HW bilinear Mip1!)
 *   4: Foveated BLT-Mip2 (surprise > tau -> 1B Mip0; boilerplate -> 4B subword Mip2!)
 *   Plus live 64 KB T=1 decode throughput comparison (Mip0 vs HW-Linear Mip1 vs Mip2)!
 *
 * Build:
 *   gcc -O3 -march=native -Wall -Wno-unused-function -Wno-unused-variable -Isrc -Iv8 -Iruns/v6/build \
 *       v8/bench_tmu_mipmap.c -o runs/v8/build/bench_tmu_mipmap -ldl -lm -lpthread
 */
#define _DEFAULT_SOURCE
#include "v8_shared.h"
#include "v8_engine.h"

static double bpb_logits(const float *logits, int tgt, int *am_out) {
    float mx = logits[0]; int am = 0;
    for (int v = 1; v < 256; v++) if (logits[v] > mx) { mx = logits[v]; am = v; }
    double s = 0.0;
    for (int v = 0; v < 256; v++) s += exp((double)(logits[v] - mx));
    if (am_out) *am_out = am;
    return ((double)mx + log(s) - (double)logits[tgt]) / log(2.0);
}

/* Re-create texture objects with CU_TR_FILTER_MODE_LINEAR (1) for hardware bilinear subword merge! */
static void vtmu_set_linear_filter(VEngine *e, int linear) {
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    VTMUDev hd;
    CU_CHK(G.cuMemcpyDtoH(&hd, e->tmu_dev, sizeof hd));
    V_CUDA_TEX_DESC td;
    memset(&td, 0, sizeof td);
    td.addressMode[0] = td.addressMode[1] = td.addressMode[2] = 1; /* CLAMP */
    td.filterMode = linear ? 1 : 0; /* 1=LINEAR, 0=POINT */
    for (int l = 0; l < e->nl; l++) {
        VTMU_API.cuTexObjectDestroy(e->tmu_texK[l]);
        VTMU_API.cuTexObjectDestroy(e->tmu_texV[l]);
        V_CUDA_RES_DESC rk, rv;
        memset(&rk, 0, sizeof rk); rk.resType = 0; rk.res.array.hArray = e->tmu_arrK[l];
        memset(&rv, 0, sizeof rv); rv.resType = 0; rv.res.array.hArray = e->tmu_arrV[l];
        CU_CHK(VTMU_API.cuTexObjectCreate(&e->tmu_texK[l], &rk, &td, NULL));
        CU_CHK(VTMU_API.cuTexObjectCreate(&e->tmu_texV[l], &rv, &td, NULL));
        hd.texK[l] = e->tmu_texK[l];
        hd.texV[l] = e->tmu_texV[l];
    }
    CU_CHK(G.cuMemcpyHtoD(e->tmu_dev, &hd, sizeof hd));
}

static void vtmu_set_mip_mode(VEngine *e, int mode) {
    CU_CHK(G.cuMemcpyHtoD(e->tmu_dev + offsetof(VTMUDev, committed), &mode, sizeof mode));
}

int main(int argc, char **argv) {
    const char *ckpt = (argc > 1) ? argv[1] : "runs/v8/pretrain_12l_27m/v8_base_8k.bin";
    const char *dpath = (argc > 2) ? argv[2] : "data/blood_test.bin";
    g_loc_w_override = VW;
    g_v8_cu_override = "runs/v8/build/v8_stream_mip.cu";
    g_v8_ptx_override = "runs/v8/build/v8_stream_mip.ptx";
    init_driver();
    Model m; from_ckpt(&m, ckpt);
    m.cfg.loc_w = VW;
    VEngine e; vinit(&e, &m);
    ByteData td = data_open(dpath);

    const int T = 8192, n_docs = 2; /* 16,384 real bytes @ T=1 streaming */
    assert(td.len > (size_t)T);
    size_t stride = (td.len - (size_t)T - 1) / (size_t)(n_docs > 1 ? n_docs - 1 : 1);
    vtmu_enable(&e, T, T);
    vtmu_set_linear_filter(&e, 1); /* Enable HW bilinear TMU subword filter! */

    /* First pass (Mip 0) to record per-byte surprise for Foveated BLT masks */
    float *surp = calloc((size_t)n_docs * T, sizeof(float));
    CUdeviceptr d_sal = gpu_alloc((size_t)(T / 4));
    uint8_t *h_sal = calloc((size_t)(T / 4), 1);
    float logits[256];

    struct { const char *name; int mode; float tau; } arms[6] = {
        {"Mip0: 1B exact BC5_SNORM (4x)",          0, 0.0f},
        {"Mip1: 2B HW-Linear bigram (8x eq)",      1, 0.0f},
        {"Mip2: 4B HW subword patch (16x eq)",     2, 0.0f},
        {"Foveated BLT-Mip1 (tau=0.5b)",           3, 0.5f},
        {"Foveated BLT-Mip2 (tau=0.5b)",           4, 0.5f},
        {"Foveated BLT-Mip2 (tau=1.5b)",           4, 1.5f},
    };

    printf("=== TMU-AS-HARDWARE-FOVEATED-SUBWORD-TOKENIZER (12L Spinor-V8, %dx8KB blood_test.bin) ===\n", n_docs);
    printf("%-36s | ColdPatched | all BPB  | 1K-4K    | 4K-8K    | 4K-8K Acc | Time\n", "TMU Subword Mode");
    printf("----------------------------------------------------------------------------------------------------\n");

    for (int ai = 0; ai < 6; ai++) {
        vtmu_set_mip_mode(&e, arms[ai].mode);
        double b_all = 0, b_1k4k = 0, b_4k8k = 0;
        long long n_all = 0, n_1k4k = 0, n_4k8k = 0, h_4k8k = 0;
        long long q_coarse = 0, q_tot = 0;
        double t0 = now_sec();

        for (int di = 0; di < n_docs; di++) {
            size_t off = (size_t)di * stride;
            /* Build foveated salience mask from byte surprise (0=boilerplate->coarse, 1=salient->Mip0) */
            if (arms[ai].mode >= 3) {
                for (int q = 0; q < T / 4; q++) {
                    float mx = 0.0f;
                    for (int dy = 0; dy < 4; dy++) {
                        float s = surp[(size_t)di * T + q * 4 + dy];
                        if (s > mx) mx = s;
                    }
                    h_sal[q] = (mx > arms[ai].tau) ? 1 : 0;
                    if (!h_sal[q]) q_coarse++;
                    q_tot++;
                }
                CU_CHK(G.cuMemcpyHtoD(d_sal, h_sal, (size_t)(T / 4)));
            } else {
                q_coarse += (arms[ai].mode > 0) ? (T / 4) : 0;
                q_tot += T / 4;
            }
            vreset(&e, 1);
            unsigned long long sptr = (arms[ai].mode >= 3) ? (unsigned long long)d_sal : 0ULL;
            CU_CHK(G.cuMemcpyHtoD(VS_PTR(&e, far_dev), &sptr, sizeof sptr));

            for (int pos = 0; pos < T; pos++) {
                int tok = td.data[off + pos];
                int tgt = td.data[off + pos + 1];
                int am = 0;
                vrun(&e, &tok, 1, logits, NULL);
                double loss = bpb_logits(logits, tgt, &am);
                if (ai == 0) surp[(size_t)di * T + pos] = (float)loss;
                b_all += loss; n_all++;
                if (pos >= 1024 && pos < 4096) { b_1k4k += loss; n_1k4k++; }
                else if (pos >= 4096) { b_4k8k += loss; n_4k8k++; if (am == tgt) h_4k8k++; }
            }
        }
        double dt = now_sec() - t0;
        printf("%-36s |   %5.1f%%    | %.5f | %.5f | %.5f |  %6.2f%%  | %4.1fs\n",
               arms[ai].name, 100.0 * q_coarse / (q_tot ? q_tot : 1),
               b_all / n_all, b_1k4k / n_1k4k, b_4k8k / n_4k8k, 100.0 * h_4k8k / n_4k8k, dt);
        fflush(stdout);
    }

    /* Bonus: measure 64 KB decode speed for Mip0 (1B) vs HW-Linear Mip1 (2B) vs Mip2 (4B)! */
    printf("\n=== 64 KB STREAMING DECODE SPEEDUP (12L Spinor-V8 @ pos=65,280..65,536) ===\n");
    vtmu_enable(&e, 65536, 65536);
    vtmu_set_linear_filter(&e, 1);
    vreset(&e, 1);
    vtmu_set_mip_mode(&e, 0);
    vprefill(&e, td.data, 65280, 16);
    CUdeviceptr d_snap = gpu_alloc(sizeof(VState));
    CU_CHK(FC.cuMemcpyDtoDAsync(d_snap, e.s, sizeof(VState), e.stream));
    CU_CHK(FC.cuStreamSynchronize(e.stream));
    for (int mode = 0; mode <= 2; mode++) {
        CU_CHK(FC.cuMemcpyDtoDAsync(e.s, d_snap, sizeof(VState), e.stream));
        CU_CHK(FC.cuStreamSynchronize(e.stream));
        vtmu_sync_pos(&e, 65280);
        vtmu_set_mip_mode(&e, mode);
        int warm = td.data[65280]; vrun(&e, &warm, 1, logits, NULL);
        double t0 = now_sec();
        for (int i = 1; i < 256; i++) {
            int tok = td.data[(65280 + i) % (int)td.len];
            vrun(&e, &tok, 1, logits, NULL);
        }
        double dt = now_sec() - t0;
        const char *lbl = (mode == 0) ? "Mip0 (1B)" : (mode == 1) ? "Mip1 (2B HW-Linear)" : "Mip2 (4B subword)";
        printf("  %-20s: %6.0f B/s (%5.3f ms/tok)\n", lbl, 255.0 / dt, dt * 1e3 / 255.0);
    }

    G.cuMemFree(d_snap); G.cuMemFree(d_sal); free(h_sal); free(surp);
    vtmu_free(&e); data_close(&td); model_free(&m);
    return 0;
}
