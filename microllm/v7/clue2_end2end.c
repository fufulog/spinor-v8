// Direction 4: Live End-to-End 6-Layer GPU BPB & Decode Speed Benchmark for
// Clue Sheet 2 Far-History Attention on Spinor-V7 (blood_v7_6l_10k.bin).
// Compiles & links against engine_v2 via shared.h without editing src/!
#include "../v6/shared.h"

enum { N_SEQ = 8192, MAX_FILES = 16 };

static int encode_clue2(int H_far, int K_top, int use_tail) {
    assert(H_far % 256 == 0 && H_far >= 256 && K_top >= 0 && K_top <= 31);
    return ((H_far / 256) << 16) | ((K_top & 31) << 4) | (use_tail & 1);
}

static void run_e2e_split(Model *m, CUfunction clue2_fn, const char *split, FILE *csv) {
    ByteData bd = open_split(split);
    const uint8_t *files[MAX_FILES];
    int nf = 0;
    for (size_t off = 0; off < bd.len && nf < MAX_FILES; ) {
        size_t end = off;
        while (end < bd.len && bd.data[end] != 0) end++;
        if (end - off >= N_SEQ + 1) files[nf++] = bd.data + off;
        off = end + 1;
    }
    assert(nf >= 8);

    Workspace w; ws_init(&w, m->cfg, 1, N_SEQ, m->cfg.default_K);
    int *hx = malloc(N_SEQ * sizeof(int));
    float *logits = malloc((size_t)N_SEQ * 256 * sizeof(float));
    assert(hx && logits);

    struct { const char *name; int use_c2; int lw; } arms[] = {
        {"win1024_exact",    0, 1024},
        {"exact_2048",       0, 2048},
        {"clue2_2048_k4_nt", 1, encode_clue2(2048, 4, 0)},
        {"clue2_2048_k4",    1, encode_clue2(2048, 4, 1)},
        {"exact_4096",       0, 4096},
        {"clue2_4096_k4_nt", 1, encode_clue2(4096, 4, 0)},
        {"clue2_4096_k4",    1, encode_clue2(4096, 4, 1)},
        {"exact_8192",       0, 8192},
        {"clue2_8192_k4_nt", 1, encode_clue2(8192, 4, 0)},
        {"clue2_8192_k8_nt", 1, encode_clue2(8192, 8, 0)},
        {"clue2_8192_k4",    1, encode_clue2(8192, 4, 1)},
        {"clue2_8192_k8",    1, encode_clue2(8192, 8, 1)},
    };
    const int NA = (int)(sizeof(arms) / sizeof(arms[0]));
    double ref_far[MAX_FILES];

    printf("\n=== END-TO-END 6-LAYER LIVE GPU BPB (%d files x %d B, split=%s) ===\n", nf, N_SEQ, split);
    int orig_lw = m->cfg.loc_w;
    int orig_ref = g_use_ref_boltz;
    CUfunction orig_fn = K.cx_loc_boltz32_fwd;

    for (int ai = 0; ai < NA; ai++) {
        g_use_ref_boltz = 1;
        K.cx_loc_boltz32_fwd = arms[ai].use_c2 ? clue2_fn : orig_fn;
        m->cfg.loc_w = arms[ai].lw;

        double tot_bits = 0.0, far_bits = 0.0;
        double band_b[4] = {0};
        long long band_n[4] = {0};
        int wins = 0;
        double dsum = 0.0;

        for (int fi = 0; fi < nf; fi++) {
            for (int t = 0; t < N_SEQ; t++) hx[t] = (int)files[fi][t];
            CU_CHK(G.cuMemcpyHtoD(w.d_idx, hx, N_SEQ * sizeof(int)));
            model_forward(m, &w, 1, N_SEQ, m->cfg.default_K, 0, NULL);
            CU_CHK(G.cuMemcpyDtoH(logits, w.logits, (size_t)N_SEQ * 256 * sizeof(float)));
            double fb = 0.0, ffar = 0.0;
            for (int t = 0; t < N_SEQ; t++) {
                const float *lg = logits + (size_t)t * 256;
                float mx = lg[0];
                for (int v = 1; v < 256; v++) if (lg[v] > mx) mx = lg[v];
                double s = 0.0;
                for (int v = 0; v < 256; v++) s += exp((double)(lg[v] - mx));
                double b = ((double)(mx - lg[files[fi][t + 1]]) + log(s)) / LN2;
                fb += b;
                if (t >= 1024) ffar += b;
                int bi = (t < 1024) ? 0 : (t < 2048 ? 1 : (t < 4096 ? 2 : 3));
                band_b[bi] += b;
                band_n[bi]++;
            }
            double f_far_bpb = ffar / (N_SEQ - 1024);
            if (ai == 0) ref_far[fi] = f_far_bpb;
            else {
                double diff = ref_far[fi] - f_far_bpb;
                dsum += diff;
                if (diff > 0) wins++;
            }
            tot_bits += fb;
            far_bits += ffar;
        }
        double b_all = tot_bits / (nf * N_SEQ);
        double b_far = far_bits / (nf * (N_SEQ - 1024));
        double d_far = (ai == 0) ? 0.0 : (dsum / nf);
        printf("  %-18s all=%.6f far=%.6f (vs1024=%+.6f wins=%2d/%2d) | 0-1K=%.5f 1-2K=%.5f 2-4K=%.5f 4-8K=%.5f\n",
               arms[ai].name, b_all, b_far, d_far, wins, nf,
               band_b[0] / band_n[0], band_b[1] / band_n[1], band_b[2] / band_n[2], band_b[3] / band_n[3]);
        if (csv) fprintf(csv, "e2e,%s,%s,%.7f,%.7f,%.7f,%d,%d,%.7f,%.7f,%.7f,%.7f\n",
                         split, arms[ai].name, b_all, b_far, d_far, wins, nf,
                         band_b[0] / band_n[0], band_b[1] / band_n[1], band_b[2] / band_n[2], band_b[3] / band_n[3]);
    }
    m->cfg.loc_w = orig_lw;
    g_use_ref_boltz = orig_ref;
    K.cx_loc_boltz32_fwd = orig_fn;
    free(hx); free(logits);
    ws_free(&w);
    data_close(&bd);
}

static void run_t1_speed_bench(Model *m, CUmodule mod, FILE *csv) {
    printf("\n=== RTX 5050 SINGLE-TOKEN (T=1) ATTENTION DECODE LATENCY (1 layer = 8 heads, real L5 weights) ===\n");
    CUfunction fn_build = gpu_fn(mod, "clue2_build_archive");
    CUfunction fn_exact = gpu_fn(mod, "exact_decode_t1");
    CUfunction fn_clue2 = gpu_fn(mod, "clue2_decode_t1_fast");

    const int MAXN = 32768, MAXM = MAXN / 64, D = 256;
    int H = 8;
    CUdeviceptr d_qr = gpu_alloc(D * 4), d_qi = gpu_alloc(D * 4);
    CUdeviceptr d_kr = gpu_alloc((size_t)MAXN * D * 4), d_ki = gpu_alloc((size_t)MAXN * D * 4);
    CUdeviceptr d_vr = gpu_alloc((size_t)MAXN * D * 4), d_vi = gpu_alloc((size_t)MAXN * D * 4);
    CUdeviceptr d_G  = gpu_alloc((size_t)MAXN * H * 4);
    CUdeviceptr d_bkr = gpu_alloc((size_t)H * MAXM * 32 * 4), d_bki = gpu_alloc((size_t)H * MAXM * 32 * 4);
    CUdeviceptr d_bvr = gpu_alloc((size_t)H * MAXM * 32 * 4), d_bvi = gpu_alloc((size_t)H * MAXM * 32 * 4);
    CUdeviceptr d_bG  = gpu_alloc((size_t)H * MAXM * 4);
    CUdeviceptr d_skr = gpu_alloc((size_t)H * MAXM * 4 * 32 * 4), d_ski = gpu_alloc((size_t)H * MAXM * 4 * 32 * 4);
    CUdeviceptr d_sG  = gpu_alloc((size_t)H * MAXM * 4 * 4);
    CUdeviceptr d_or = gpu_alloc(D * 4), d_oi = gpu_alloc(D * 4);

    // Populate synthetic unit-norm keys/values and REAL L5 empirical decay profile (3 long heads, 5 local heads!)
    float *hG = malloc((size_t)MAXN * H * 4);
    float *hk = malloc((size_t)MAXN * D * 4);
    const float emp_dg[8] = {0.018f, 0.0009f, 0.025f, 0.030f, 0.028f, 0.035f, 0.0020f, 0.0005f}; // real L5!
    for (int t = 0; t < MAXN; t++) {
        for (int h = 0; h < H; h++) hG[t * H + h] = emp_dg[h] * (float)t;
        for (int d = 0; d < D; d++) hk[t * D + d] = 0.1f * sinf((float)(t * 17 + d));
    }
    CU_CHK(G.cuMemcpyHtoD(d_G, hG, (size_t)MAXN * H * 4));
    CU_CHK(G.cuMemcpyHtoD(d_kr, hk, (size_t)MAXN * D * 4));
    CU_CHK(G.cuMemcpyHtoD(d_ki, hk, (size_t)MAXN * D * 4));
    CU_CHK(G.cuMemcpyHtoD(d_vr, hk, (size_t)MAXN * D * 4));
    CU_CHK(G.cuMemcpyHtoD(d_vi, hk, (size_t)MAXN * D * 4));
    CU_CHK(G.cuMemcpyHtoD(d_qr, hk, D * 4));
    CU_CHK(G.cuMemcpyHtoD(d_qi, hk, D * 4));
    free(hG); free(hk);

    CUdeviceptr d_beta = ptr_off(m->p, m->L[5].loc_beta);
    CUdeviceptr d_sink = ptr_off(m->p, m->L[5].loc_sink);

    int Ns[6] = {1024, 2048, 4096, 8192, 16384, 32768};
    printf("  %6s  %12s  %12s  %12s  %9s  %9s\n", "N_ctx", "exact_us", "clue2_k4_us", "clue2_k8_us", "spd_k4", "spd_k8");
    for (int ni = 0; ni < 6; ni++) {
        int N = Ns[ni];
        int M = (N > 1024) ? ((N - 1024) / 64) : 0;
        if (M > 0) {
            void *ab[] = {&d_kr, &d_ki, &d_vr, &d_vi, &d_G, &d_bkr, &d_bki, &d_bvr, &d_bvi, &d_bG,
                          &d_skr, &d_ski, &d_sG, &M, &H};
            launch_grid(fn_build, M, H, 128, ab);
            CU_CHK(G.cuCtxSynchronize());
        }
        const int WARM = 30, REPS = 200;
        void *ae[] = {&d_qr, &d_qi, &d_kr, &d_ki, &d_vr, &d_vi, &d_G, &d_beta, &d_sink, &d_or, &d_oi, &N, &H};
        for (int r = 0; r < WARM; r++) launch_grid(fn_exact, H, 1, 128, ae);
        CU_CHK(G.cuCtxSynchronize());
        double t0 = now_sec();
        for (int r = 0; r < REPS; r++) launch_grid(fn_exact, H, 1, 128, ae);
        CU_CHK(G.cuCtxSynchronize());
        double us_ex = (now_sec() - t0) * 1e6 / REPS;

        double us_c2[2];
        int ks[2] = {4, 8};
        for (int ki = 0; ki < 2; ki++) {
            int K = ks[ki];
            void *ac[] = {&d_qr, &d_qi, &d_kr, &d_ki, &d_vr, &d_vi, &d_G,
                          &d_bkr, &d_bki, &d_bvr, &d_bvi, &d_bG, &d_skr, &d_ski, &d_sG,
                          &d_beta, &d_sink, &d_or, &d_oi, &N, &M, &K, &H};
            for (int r = 0; r < WARM; r++) launch_grid(fn_clue2, H, 1, 128, ac);
            CU_CHK(G.cuCtxSynchronize());
            t0 = now_sec();
            for (int r = 0; r < REPS; r++) launch_grid(fn_clue2, H, 1, 128, ac);
            CU_CHK(G.cuCtxSynchronize());
            us_c2[ki] = (now_sec() - t0) * 1e6 / REPS;
        }
        printf("  %6d  %10.2f us  %10.2f us  %10.2f us  %8.2fx  %8.2fx\n",
               N, us_ex, us_c2[0], us_c2[1], us_ex / us_c2[0], us_ex / us_c2[1]);
        if (csv) fprintf(csv, "speed,L5_t1,N_%d,%.4f,%.4f,%.4f,%.4f,%.4f,0,0,0,0\n",
                         N, us_ex, us_c2[0], us_c2[1], us_ex / us_c2[0], us_ex / us_c2[1]);
    }
    CU_CHK(G.cuMemFree(d_qr)); CU_CHK(G.cuMemFree(d_qi));
    CU_CHK(G.cuMemFree(d_kr)); CU_CHK(G.cuMemFree(d_ki));
    CU_CHK(G.cuMemFree(d_vr)); CU_CHK(G.cuMemFree(d_vi));
    CU_CHK(G.cuMemFree(d_G));
    CU_CHK(G.cuMemFree(d_bkr)); CU_CHK(G.cuMemFree(d_bki));
    CU_CHK(G.cuMemFree(d_bvr)); CU_CHK(G.cuMemFree(d_bvi)); CU_CHK(G.cuMemFree(d_bG));
    CU_CHK(G.cuMemFree(d_skr)); CU_CHK(G.cuMemFree(d_ski)); CU_CHK(G.cuMemFree(d_sG));
    CU_CHK(G.cuMemFree(d_or)); CU_CHK(G.cuMemFree(d_oi));
}

int main(int argc, char **argv) {
    const char *ckpt = argc > 1 ? argv[1] : "ckpts/blood_v7_6l_10k.bin";
    const char *csv_path = argc > 2 ? argv[2] : "runs/v7/clue2_end2end.csv";
    init_driver();
    CUmodule mod = gpu_compile_ptx_file("v7/clue2_gpu.cu", "runs/v6/build/clue2_gpu.ptx");
    CUfunction clue2_fn = gpu_fn(mod, "cx_far_boltz32_clue2_fwd");

    Model m; from_ckpt(&m, ckpt);
    FILE *csv = fopen(csv_path, "w");
    assert(csv);
    fprintf(csv, "suite,split,arm,m1,m2,m3,c1,c2,b0,b1,b2,b3\n");

    run_e2e_split(&m, clue2_fn, "val", csv);
    run_e2e_split(&m, clue2_fn, "test", csv);
    run_t1_speed_bench(&m, mod, csv);

    fclose(csv);
    model_free(&m);
    return 0;
}
