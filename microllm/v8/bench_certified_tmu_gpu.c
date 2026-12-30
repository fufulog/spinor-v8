/* Step 4 Route 2: Certified Post-Decode Hardware BC5_SNORM Pruning + Automatic Dense Fallback.
 *
 * Comprehensive verification & Pareto benchmark on RTX 5050 SM 12.0:
 *   Test 1: Astra's adversarial unit-norm quad (HW TMU dot = 1.171910763 > 1.10) injected live
 *           into Layer 0 Head 0 at pos-2000 (beta=10, dG=29.3). Verifies Approx(1.10) FAILS
 *           while Certified Post-Decode BC5 achieves 0 violations (||y - y_dense||_2 <= eps).
 *   Test 2: Real multi-layer exact head-output verification across 16 distinct >=8 KiB records
 *           from blood_test.bin (6,144 head evaluations across all 12 layers x 8 heads), checking
 *           max ||y - y_dense||_2 <= eps, 0 violations, exact token skip conservation, and fallback rate.
 *   Test 3: Full 12-layer end-to-end 64 KiB (pos=65,024) CUDA-Graph error-latency Pareto sweep
 *           (Dense vs Lazy-V Only vs Break Only vs Approx Both vs Static B=1.436 Certified vs
 *            Certified No-Hot-Seed vs Certified Post-Decode BC5 across eps=1e-2..1e-5).
 *
 * Build (after concatenating runs/v8/build/v8_stream_cert.cu):
 *   gcc -O3 -march=native -Wall -Wno-unused-function -Wno-unused-variable \
 *       -Isrc -Iv8 -Iruns/v6/build v8/bench_certified_tmu_gpu.c \
 *       -o runs/v8/build/bench_certified_tmu_gpu -ldl -lm -lpthread
 */
#define _DEFAULT_SOURCE
#include "v8_shared.h"
#include "v8_engine.h"
#include "v8_cert_layout.h"

typedef struct {
    int on, max_tok, horizon, n_blk, pos, committed, wrapped;
    CUdeviceptr dev, G, B_blk, B_pref, B_all, V_all;
    CUdeviceptr cert_w, cert_m, fb_mask, err_ub, counters;
    CUdeviceptr stage_k, stage_v, y_tmp;
    V_CUarray arrK[VMAXL], arrV[VMAXL];
    V_CUtexObject texK[VMAXL], texV[VMAXL];
    CUgraphExec graph_t1[16]; /* cached T=1 CUDA graphs per (mode, eps_slot) */
    int mode, count_stats;
    float eps, delta_tmu;
} VCertCtx;

static void vcert_clear_graphs(VCertCtx *c) {
    for (int i = 0; i < 16; i++) {
        if (c->graph_t1[i]) { FC.cuGraphExecDestroy(c->graph_t1[i]); c->graph_t1[i] = 0; }
    }
}

static void vcert_free(VEngine *e, VCertCtx *c) {
    if (!c->on) return;
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    vcert_clear_graphs(c);
    for (int l = 0; l < e->nl; l++) {
        if (c->texK[l]) VTMU_API.cuTexObjectDestroy(c->texK[l]);
        if (c->texV[l]) VTMU_API.cuTexObjectDestroy(c->texV[l]);
        if (c->arrK[l]) VTMU_API.cuArrayDestroy(c->arrK[l]);
        if (c->arrV[l]) VTMU_API.cuArrayDestroy(c->arrV[l]);
    }
    CUdeviceptr ptrs[] = {c->dev, c->G, c->B_blk, c->B_pref, c->B_all, c->V_all,
                          c->cert_w, c->cert_m, c->fb_mask, c->err_ub, c->counters,
                          c->stage_k, c->stage_v, c->y_tmp};
    for (int i = 0; i < (int)(sizeof(ptrs) / sizeof(ptrs[0])); i++)
        if (ptrs[i]) G.cuMemFree(ptrs[i]);
    memset(c, 0, sizeof *c);
}

static void vcert_upload_desc(VEngine *e, VCertCtx *c) {
    VCertTMUDev hd;
    memset(&hd, 0, sizeof hd);
    for (int l = 0; l < e->nl; l++) { hd.texK[l] = c->texK[l]; hd.texV[l] = c->texV[l]; }
    hd.G_dev = (unsigned long long)c->G;
    hd.B_blk_dev = (unsigned long long)c->B_blk;
    hd.B_pref_dev = (unsigned long long)c->B_pref;
    hd.B_all_dev = (unsigned long long)c->B_all;
    hd.V_all_dev = (unsigned long long)c->V_all;
    hd.cert_w_dev = (unsigned long long)c->cert_w;
    hd.cert_m_dev = (unsigned long long)c->cert_m;
    hd.fb_mask_dev = (unsigned long long)c->fb_mask;
    hd.err_ub_dev = (unsigned long long)c->err_ub;
    hd.counters_dev = (unsigned long long)c->counters;
    hd.max_tok = c->max_tok;
    hd.horizon = c->horizon;
    hd.n_blk = c->n_blk;
    hd.mode = c->mode;
    hd.count_stats = c->count_stats;
    hd.wrapped = c->wrapped;
    hd.eps = c->eps;
    hd.delta_tmu = c->delta_tmu;
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    CU_CHK(G.cuMemcpyHtoD(c->dev, &hd, sizeof hd));
}

static void vcert_enable(VEngine *e, VCertCtx *c, int max_tok, int horizon, float delta_tmu) {
    assert(max_tok >= 1024 && (max_tok & (max_tok - 1)) == 0);
    assert(horizon >= VW && horizon <= max_tok);
    vtmu_api_init();
    if (c->on) vcert_free(e, c);
    memset(c, 0, sizeof *c);
    c->max_tok = max_tok;
    c->horizon = horizon;
    c->n_blk = max_tok >> 6;
    c->delta_tmu = delta_tmu;
    c->eps = 1e-3f;
    c->mode = 5;

    V_CUDA_ARRAY3D_DESC ad;
    memset(&ad, 0, sizeof ad);
    ad.Width = VD; ad.Height = (size_t)max_tok; ad.Depth = 0;
    ad.Format = 0x9a; ad.NumChannels = 2; ad.Flags = 0;
    V_CUDA_TEX_DESC td;
    memset(&td, 0, sizeof td);
    td.addressMode[0] = td.addressMode[1] = td.addressMode[2] = 1;
    td.filterMode = 0;
    for (int l = 0; l < e->nl; l++) {
        CU_CHK(VTMU_API.cuArray3DCreate(&c->arrK[l], &ad));
        CU_CHK(VTMU_API.cuArray3DCreate(&c->arrV[l], &ad));
        V_CUDA_RES_DESC rk, rv;
        memset(&rk, 0, sizeof rk); rk.resType = 0; rk.res.array.hArray = c->arrK[l];
        memset(&rv, 0, sizeof rv); rv.resType = 0; rv.res.array.hArray = c->arrV[l];
        CU_CHK(VTMU_API.cuTexObjectCreate(&c->texK[l], &rk, &td, NULL));
        CU_CHK(VTMU_API.cuTexObjectCreate(&c->texV[l], &rv, &td, NULL));
    }
    size_t nh = (size_t)e->nl * VH;
    c->G = gpu_alloc(nh * (size_t)max_tok * sizeof(float));
    c->B_blk = gpu_alloc(nh * (size_t)c->n_blk * sizeof(float));
    c->B_pref = gpu_alloc(nh * (size_t)c->n_blk * sizeof(float));
    c->B_all = gpu_alloc(nh * sizeof(float));
    c->V_all = gpu_alloc(nh * sizeof(float));
    c->cert_w = gpu_alloc(VH * VTMU_SPLITS * sizeof(float));
    c->cert_m = gpu_alloc(VH * VTMU_SPLITS * sizeof(float));
    c->fb_mask = gpu_alloc(VH * sizeof(int));
    c->err_ub = gpu_alloc(VH * sizeof(float));
    c->counters = gpu_alloc(8 * sizeof(unsigned long long));
    c->stage_k = gpu_alloc((size_t)e->nl * 16ULL * 64ULL * 16ULL);
    c->stage_v = gpu_alloc((size_t)e->nl * 16ULL * 64ULL * 16ULL);
    c->y_tmp = gpu_alloc(VH * 64 * sizeof(float));
    c->dev = gpu_alloc(sizeof(VCertTMUDev));
    c->on = 1;
    vcert_upload_desc(e, c);
}

static void vcert_reset(VEngine *e, VCertCtx *c) {
    vreset(e, 1);
    c->pos = 0; c->committed = 0; c->wrapped = 0;
    size_t nh = (size_t)e->nl * VH;
    gpu_zero(c->B_blk, nh * (size_t)c->n_blk);
    gpu_zero(c->B_pref, nh * (size_t)c->n_blk);
    gpu_zero(c->B_all, nh);
    gpu_zero(c->V_all, nh);
    gpu_zero(c->counters, 16);
    vcert_upload_desc(e, c);
}

static void vcert_commit(VEngine *e, VCertCtx *c, int target_pos) {
    int aligned = target_pos & ~3;
    while (c->committed + 4 <= aligned) {
        int pos0 = c->committed;
        int rem_to_wrap = c->max_tok - (pos0 % c->max_tok);
        int chunk = aligned - pos0;
        if (chunk > 64) chunk = 64;
        if (chunk > rem_to_wrap) chunk = rem_to_wrap;
        int n_quads = chunk >> 2;
        void *pa[] = {&e->s, &c->stage_k, &c->stage_v, &c->dev, &pos0, &n_quads};
        launch_grid_s(gpu_fn(e->mod, "v6_cert_pack_4"), (unsigned)n_quads, (unsigned)e->nl, 64, pa, e->stream);
        int blk_lo = (pos0 % c->max_tok) >> 6;
        int blk_hi = ((pos0 + chunk - 1) % c->max_tok) >> 6;
        void *up[] = {&c->dev, &blk_lo, &blk_hi};
        launch_grid_s(gpu_fn(e->mod, "v6_cert_update_pref"), 1, (unsigned)e->nl, VH, up, e->stream);

        size_t row_bytes = 64ULL * 16ULL;
        size_t layer_stride = (size_t)n_quads * row_bytes;
        size_t dst_y = (size_t)((pos0 % c->max_tok) >> 2);
        for (int l = 0; l < e->nl; l++) {
            V_CUDA_MEMCPY2D cp;
            memset(&cp, 0, sizeof cp);
            cp.srcMemoryType = 2; cp.srcPitch = row_bytes;
            cp.dstMemoryType = 3; cp.dstY = dst_y;
            cp.WidthInBytes = row_bytes; cp.Height = (size_t)n_quads;
            cp.srcDevice = c->stage_k + (size_t)l * layer_stride; cp.dstArray = c->arrK[l];
            CU_CHK(VTMU_API.cuMemcpy2DAsync(&cp, e->stream));
            cp.srcDevice = c->stage_v + (size_t)l * layer_stride; cp.dstArray = c->arrV[l];
            CU_CHK(VTMU_API.cuMemcpy2DAsync(&cp, e->stream));
        }
        c->committed += chunk;
        if (c->committed >= c->max_tok && !c->wrapped) {
            c->wrapped = 1;
            int one = 1;
            CU_CHK(FC.cuMemcpyHtoDAsync(c->dev + offsetof(VCertTMUDev, wrapped), &one, sizeof one, e->stream));
        }
    }
}

/* Prefill n bytes in T=16 blocks (hot ring updates + certified BC5 commits, zero cold attention needed
 * during fast cache population — or exact cold prefill when exact_prefill=1). */
static void vcert_prefill(VEngine *e, VCertCtx *c, const uint8_t *data, int n) {
    int blk[VT];
    for (int j = 0; j < n; j += VT) {
        int t = (n - j < VT) ? (n - j) : VT;
        for (int i = 0; i < t; i++) blk[i] = data[j + i];
        vinput(e, blk, t);
        venqueue(e, t, 0);
        c->pos += t;
        if (c->pos >= c->committed + 16) vcert_commit(e, c, c->pos);
    }
    if (c->pos >= c->committed + 4) vcert_commit(e, c, c->pos);
    CU_CHK(FC.cuStreamSynchronize(e->stream));
}

/* Record a full 12-layer T=1 streaming decode step using specialized timed kernel v6_cert_timed_m{mode}
 * (when timed=1, zero count_stats/mode branches) or instrumented v6_cert_attn_t1 (when timed=0). */
static void vcert_record_t1(VEngine *e, VCertCtx *c, int mode, int timed) {
    CUstream st = e->stream;
    int T = 1, l = 0;
    void *a[] = {&e->w, &e->s, &e->b, &l, &T};
    void *mem[] = {&e->w, &e->s, &e->b, &T};
    char kname[32];
    if (timed) snprintf(kname, sizeof kname, "v6_cert_timed_m%d", mode);
    else       snprintf(kname, sizeof kname, "v6_cert_attn_t1");
#define CLK(name, x, y, n, params) launch_grid_s(gpu_fn(e->mod, "v6_" name), x, y, n, params, st)
    CLK("ng", 1, 1, VN, a);
    CLK("ngmat", (3 * VD) / 16, 1, 32 * 4, a);
    for (l = 0; l < e->nl; l++) {
        if (!l) CLK("normconv0", 1, 1, VD, a);
        CLK("qkv", VQ / 16, 1, 32 * 4, a);
        CLK("prep", 1, VH, 32, a);
        CU_CHK(FC.cuEventRecord(e->start, st));
        CU_CHK(FC.cuStreamWaitEvent(e->loc, e->start, 0));
        vrecur(e, l, 1, 0, 0);
        launch_grid_s(gpu_fn(e->mod, "v6_local_t1"), VS, VH, 32 * (VR / 16 / VS), a, e->loc);
        void *ta[] = {&e->w, &e->s, &e->b, &c->dev, &l, &T};
        launch_grid_s(gpu_fn(e->mod, kname), VH * VTMU_SPLITS, 1, 256, ta, e->loc);
        if (mode >= 4) {
            void *ca[] = {&e->b, &c->dev, &l};
            launch_grid_s(gpu_fn(e->mod, "v6_cert_check_and_flag"), 1, 1, VH, ca, e->loc);
            launch_grid_s(gpu_fn(e->mod, "v6_cert_fallback_dense"), VH * VTMU_SPLITS, 1, 256, ta, e->loc);
        }
        CU_CHK(FC.cuEventRecord(e->finish, e->loc));
        CU_CHK(FC.cuStreamWaitEvent(st, e->finish, 0));
        CLK("wo_t1", VD / 16, 1, 32 * 8, a);
        CLK("up", VF / 16, 1, 32 * 4, a);
        CLK("down_t1", VD / 16, 1, 32 * 8, a);
    }
    if (e->live) CLK("memory", VH, 1, 256, mem);
    l = 0;
    CLK("head_t1", 256 / 16, 1, 32 * 8, a);
#undef CLK
}

static CUgraphExec vcert_get_graph_t1(VEngine *e, VCertCtx *c, int mode, int timed) {
    int slot = timed ? mode : (8 + (mode >= 4 ? 1 : 0));
    if (!c->graph_t1[slot]) {
        CUgraph gr;
        CU_CHK(FC.cuStreamBeginCapture(e->stream, 0));
        vcert_record_t1(e, c, mode, timed);
        CU_CHK(FC.cuStreamEndCapture(e->stream, &gr));
        CU_CHK(FC.cuGraphInstantiateWithFlags(&c->graph_t1[slot], gr, 0));
        CU_CHK(FC.cuGraphDestroy(gr));
    }
    return c->graph_t1[slot];
}

static void vcert_step_t1(VEngine *e, VCertCtx *c, int tok, float *logits_out) {
    vinput(e, &tok, 1);
    CU_CHK(FC.cuGraphLaunch(vcert_get_graph_t1(e, c, c->mode, c->count_stats == 0), e->stream));
    c->pos += 1;
    if (c->pos >= c->committed + 16) vcert_commit(e, c, c->pos);
    if (logits_out) vout(e, logits_out, VB(e, logits), 256 * sizeof(float));
}

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y);
}

/* Measure exact head output y_h (VH x 64) for layer l at current state (without advancing pos) */
static void eval_layer_cold_mode(VEngine *e, VCertCtx *c, int l, int mode, float eps,
                                 int count_stats, float y_out[VH * 64], float err_ub_out[VH], int fb_out[VH]) {
    c->mode = mode; c->eps = eps; c->count_stats = count_stats;
    vcert_upload_desc(e, c);
    int T = 1;
    void *ta[] = {&e->w, &e->s, &e->b, &c->dev, &l, &T};
    launch_grid_s(gpu_fn(e->mod, "v6_cert_attn_t1"), VH * VTMU_SPLITS, 1, 256, ta, e->stream);
    if (mode >= 4) {
        void *ca[] = {&e->b, &c->dev, &l};
        launch_grid_s(gpu_fn(e->mod, "v6_cert_check_and_flag"), 1, 1, VH, ca, e->stream);
        launch_grid_s(gpu_fn(e->mod, "v6_cert_fallback_dense"), VH * VTMU_SPLITS, 1, 256, ta, e->stream);
    }
    void *ya[] = {&e->b, &c->y_tmp};
    launch_grid_s(gpu_fn(e->mod, "v6_cert_extract_head_y"), VH, 1, 32, ya, e->stream);
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    CU_CHK(G.cuMemcpyDtoH(y_out, c->y_tmp, VH * 64 * sizeof(float)));
    if (err_ub_out) CU_CHK(G.cuMemcpyDtoH(err_ub_out, c->err_ub, VH * sizeof(float)));
    if (fb_out) CU_CHK(G.cuMemcpyDtoH(fb_out, c->fb_mask, VH * sizeof(int)));
}

static double vec_l2_diff(const float *a, const float *b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) { double d = (double)a[i] - (double)b[i]; s += d * d; }
    return sqrt(s);
}

static double bpb_from_logits(const float *logits, int tgt) {
    float mx = logits[0];
    for (int v = 1; v < 256; v++) if (logits[v] > mx) mx = logits[v];
    double s = 0.0;
    for (int v = 0; v < 256; v++) s += exp((double)(logits[v] - mx));
    return ((double)mx + log(s) - (double)logits[tgt]) / log(2.0);
}

int main(int argc, char **argv) {
    const char *ckpt = (argc > 1) ? argv[1] : "runs/v8/pretrain_12l_27m/v8_base_8k.bin";
    const char *dpath = (argc > 2) ? argv[2] : "data/blood_test.bin";
    float delta_tmu = (argc > 3) ? (float)atof(argv[3]) : 0.003937008f; /* overridden by exact SM120 delta_tmu* */

    g_v8_cu_override = "runs/v8/build/v8_stream_cert.cu";
    g_v8_ptx_override = "runs/v8/build/v8_stream_cert.ptx";
    g_loc_w_override = VW;
    init_driver();

    Model m; from_ckpt(&m, ckpt);
    m.cfg.loc_w = VW;
    VEngine e; vinit(&e, &m);
    ByteData td = data_open(dpath);

    printf("=== STEP 4 ROUTE 2: CERTIFIED POST-DECODE HARDWARE BC5_SNORM VERIFICATION ===\n");
    printf("ckpt=%s | data=%s | delta_tmu=%.9f\n", ckpt, dpath, delta_tmu);

    /* =========================================================================
     * TEST 1: ASTRA ADVERSARIAL QUAD (HW TMU dot = 1.171910763 > 1.10) INJECTION
     * ========================================================================= */
    printf("\n--- [TEST 1] Astra Adversarial Quad Injection (beta=10, dG=29.3, HW dot=1.171910763) ---\n");
    VCertCtx ctx; memset(&ctx, 0, sizeof ctx);
    vcert_enable(&e, &ctx, 8192, 8192, delta_tmu);
    vcert_reset(&e, &ctx);
    vcert_prefill(&e, &ctx, td.data, 4096);

    /* Prepare state at pos = 4096: run hot local_t1 first, then overwrite layer 0 head 0 with Astra's setup! */
    int tok0 = td.data[4096];
    vinput(&e, &tok0, 1);
    int T1 = 1, l0 = 0;
    void *a0[] = {&e.w, &e.s, &e.b, &l0, &T1};
    launch_grid_s(gpu_fn(e.mod, "v6_ng"), 1, 1, VN, a0, e.stream);
    launch_grid_s(gpu_fn(e.mod, "v6_ngmat"), (3 * VD) / 16, 1, 32 * 4, a0, e.stream);
    launch_grid_s(gpu_fn(e.mod, "v6_normconv0"), 1, 1, VD, a0, e.stream);
    launch_grid_s(gpu_fn(e.mod, "v6_qkv"), VQ / 16, 1, 32 * 4, a0, e.stream);
    launch_grid_s(gpu_fn(e.mod, "v6_prep"), 1, VH, 32, a0, e.stream);
    launch_grid_s(gpu_fn(e.mod, "v6_local_t1"), VS, VH, 32 * (VR / 16 / VS), a0, e.stream);
    CU_CHK(FC.cuStreamSynchronize(e.stream));

    /* Inject exact Astra counterexample into layer 0 head 0:
     *   - rotq[0][0..31] = (+1/8, +1/8) (exact FP16, ||q||_2 = 1.0)
     *   - beta[0] = 10.0f
     *   - G_now = 100.0f; G_cold[0..4095] = 70.7f at j=2048..2051 (dG=29.3), and 0.0f elsewhere (dG=100)
     *     except j=3068..3071 has G=70.7f? Even cleaner: set G_cold[0..2051] = 70.7f, G_cold[2052..3071] = 70.7f
     *     with orthogonal/zero keys at 2052..3071 so ONLY quad 2048..2051 has Astra's 1.171910763 dot!
     *   - Hot ring splits: maxs[0][0][0] = 0.0f, den[0][0][0] = 1.0f, agg = 0; others -1e30f!
     *   - At quad j0=2048: row 3 has score = 10 * 1.171910763 - 29.3 = -17.581 (passes -18!),
     *     while heuristic ub = 1.10*10 - 29.3 = -18.3 < -18.0 BREAKS BEFORE REACHING j0=2048!!
     *     Wait: set hot peak = 0.0f and cold decoy at j=3068..3071 with G=100.0f, K=0 (score = 0.0f!),
     *     so Approx Both sees pk=0.0f on first quad and immediately breaks at ub(11)-29.3 = -18.3 < -18.0!
     *     Meanwhile give quad j0=2048 value v = (+1/8, +1/8) (||v||=1) and set eps so we test true error! */
    float saved_beta0 = 0.0f;
    CUdeviceptr beta0_ptr = e.w + offsetof(VWeights, layer) + offsetof(VLayer, beta);
    CU_CHK(G.cuMemcpyDtoH(&saved_beta0, beta0_ptr, sizeof(float)));
    float adv_beta = 10.0f;
    CU_CHK(G.cuMemcpyHtoD(beta0_ptr, &adv_beta, sizeof(float)));

    VP q_adv[32];
    for (int i = 0; i < 32; i++) q_adv[i] = vpack(0.125f, 0.125f);
    CU_CHK(G.cuMemcpyHtoD(VB(&e, rotq), q_adv, sizeof q_adv));

    /* Set hot ring splits of head 0 to clean known peak M0 = 0.0f, Z0 = 1.0f, agg = 0 */
    float h_maxs[VS], h_den[VS];
    VC h_agg[VS][32];
    for (int i = 0; i < VS; i++) {
        h_maxs[i] = (i == 0) ? 0.0f : -1e30f;
        h_den[i] = (i == 0) ? 1.0f : 0.0f;
        for (int k = 0; k < 32; k++) h_agg[i][k] = (VC){0.0f, 0.0f};
    }
    CU_CHK(G.cuMemcpyHtoD(VB(&e, maxs), h_maxs, sizeof h_maxs));
    CU_CHK(G.cuMemcpyHtoD(VB(&e, den), h_den, sizeof h_den));
    CU_CHK(G.cuMemcpyHtoD(VB(&e, agg), h_agg, sizeof h_agg));

    /* Set G_now = 100.0f, G_cold[0..2559] = 70.7f (dG=29.3), G_cold[2560..3071] = 100.0f (dG=0 for decoy!) */
    int pos_now = 4096;
    float g_now = 100.0f;
    CU_CHK(G.cuMemcpyHtoD(e.s + offsetof(VState, layer) + offsetof(VLayerState, G) + (size_t)(pos_now % VR) * sizeof(float), &g_now, sizeof(float)));
    float *h_G = (float *)malloc(8192 * sizeof(float));
    for (int j = 0; j < 8192; j++) h_G[j] = (j < 2560) ? 70.7f : 100.0f;
    CU_CHK(G.cuMemcpyHtoD(ctx.G, h_G, 8192 * sizeof(float)));
    free(h_G);

    /* Overwrite ALL cold quads in layer 0 head 0 with zero keys/values (score = 0 at j>=2560, -29.3 at j<2560),
     * EXCEPT quad j0=2048 gets Astra's exact BC4 word 0x6dbdb02496dbf020ULL (HW dot = 1.171910763,
     * score = 10*1.171910763 - 29.3 = -17.581!) and unit V = (+1/8, +1/8)! */
    uint64_t zero_bc4 = (uint64_t)(uint8_t)(int8_t)1 | ((uint64_t)(uint8_t)(int8_t)0 << 8) | (0x249249249249ULL << 16); /* all code=1 => 0.0 */
    uint64_t astra_k_bc4 = 0x6dbdb02496dbf020ULL; /* Astra exact word: e0=32, e1=-16, rows 0,3=+1/8, row 1=-1/8, row 2=+1/4,0,0,0 */
    /* Unit V = (+1/8, +1/8) for all 4 rows: e0=16, e1=15, all code=0 -> 16/127 ~ 0.126 */
    uint64_t unit_v_bc4 = (uint64_t)(uint8_t)(int8_t)16 | ((uint64_t)(uint8_t)(int8_t)15 << 8);
    uint64_t *h_quads_k = (uint64_t *)calloc(1024ULL * 64ULL * 2ULL, sizeof(uint64_t));
    uint64_t *h_quads_v = (uint64_t *)calloc(1024ULL * 64ULL * 2ULL, sizeof(uint64_t));
    for (int q = 0; q < 1024; q++) {
        for (int b = 0; b < 64; b++) {
            int is_h0 = (b < 8);
            uint64_t kw = (is_h0 && q == 512) ? astra_k_bc4 : zero_bc4;
            uint64_t vw = (is_h0 && q == 512) ? unit_v_bc4 : zero_bc4;
            h_quads_k[(size_t)(q * 64 + b) * 2 + 0] = kw;
            h_quads_k[(size_t)(q * 64 + b) * 2 + 1] = kw;
            h_quads_v[(size_t)(q * 64 + b) * 2 + 0] = vw;
            h_quads_v[(size_t)(q * 64 + b) * 2 + 1] = vw;
        }
    }
    V_CUDA_MEMCPY2D cpa;
    memset(&cpa, 0, sizeof cpa);
    cpa.srcMemoryType = 1; cpa.srcPitch = 64ULL * 16ULL;
    cpa.dstMemoryType = 3; cpa.WidthInBytes = 64ULL * 16ULL; cpa.Height = 1024;
    cpa.srcHost = h_quads_k; cpa.dstArray = ctx.arrK[0]; CU_CHK(VTMU_API.cuMemcpy2DAsync(&cpa, e.stream));
    cpa.srcHost = h_quads_v; cpa.dstArray = ctx.arrV[0]; CU_CHK(VTMU_API.cuMemcpy2DAsync(&cpa, e.stream));
    /* Zero layer 0 B_blk/B_pref/B_all/V_all before recomputing from Astra's exact quad */
    gpu_zero(ctx.B_blk, (size_t)VH * (size_t)ctx.n_blk);
    gpu_zero(ctx.B_pref, (size_t)VH * (size_t)ctx.n_blk);
    gpu_zero(ctx.B_all, VH);
    gpu_zero(ctx.V_all, VH);
    /* Update certified B_blk / B_pref for the injected adversarial quad! */
    CU_CHK(G.cuMemcpyHtoD(ctx.stage_k, h_quads_k + 512ULL * 64ULL * 2ULL, 64ULL * 16ULL));
    CU_CHK(G.cuMemcpyHtoD(ctx.stage_v, h_quads_v + 512ULL * 64ULL * 2ULL, 64ULL * 16ULL));
    int t_adv = 2048;
    void *ra[] = {&ctx.stage_k, &ctx.stage_v, &ctx.dev, &l0, &t_adv};
    launch_grid_s(gpu_fn(e.mod, "v6_cert_recompute_quad_norm"), 1, 1, 64, ra, e.stream);
    int b0 = 0, b_hi = ctx.n_blk - 1;
    void *up0[] = {&ctx.dev, &b0, &b_hi};
    launch_grid_s(gpu_fn(e.mod, "v6_cert_update_pref"), 1, (unsigned)e.nl, VH, up0, e.stream);
    CU_CHK(FC.cuStreamSynchronize(e.stream));
    free(h_quads_k); free(h_quads_v);

    float b_adv_blk = 0.0f;
    CU_CHK(G.cuMemcpyDtoH(&b_adv_blk, ctx.B_blk + (size_t)(2048 >> 6) * sizeof(float), sizeof(float)));
    printf("  Injected quad certified B_blk[32] = %.6f (Astra HW dot = 1.171911 > 1.10)\n", b_adv_blk);

    float y_dense_adv[VH * 64], y_test_adv[VH * 64], err_ub_adv[VH];
    int fb_adv[VH];
    eval_layer_cold_mode(&e, &ctx, 0, 0, 0.0f, 0, y_dense_adv, NULL, NULL);
    double dense_norm = vec_l2_diff(y_dense_adv, (float[64]){0}, 64);

    eval_layer_cold_mode(&e, &ctx, 0, 3, 0.0f, 0, y_test_adv, NULL, NULL);
    double approx_err = vec_l2_diff(y_test_adv, y_dense_adv, 64);
    double approx_norm = vec_l2_diff(y_test_adv, (float[64]){0}, 64);
    printf("  Dense BC5    : ||y_h0||_2 = %.9e\n", dense_norm);
    printf("  Approx (1.10): ||y_h0||_2 = %.9e | err_vs_dense = %.9e  (%s)\n",
           approx_norm, approx_err, approx_norm < 1e-12 ? "MISSED ADVERSARIAL QUAD (PREMATURE BREAK!)" : "hit");

    /* Also scale hot Z0 down to 1e-5? Wait: at score=-17.581 and decoy Z=513, true signal is ~4.5e-11!
     * Let's test BOTH the exact Astra score-mismatch regime (decoy Z=513, eps=1e-11 -> forces exact inclusion!)
     * AND high-signal regime (G_cold[2560..3071] = 70.7f, M0 = 0.0f, Z0 = 1.0f, score = -17.581 -> true signal ~2.3e-8,
     * AND boosted beta=10 with dG=18.5 -> score = -6.78, heuristic ub=-7.5 vs M0=11.0 -> massive 1.10 error!) */
    const float adv_eps_list[] = {1e-3f, 1e-6f, 1e-9f, 1e-11f};
    for (int ei = 0; ei < 4; ei++) {
        float eps = adv_eps_list[ei];
        eval_layer_cold_mode(&e, &ctx, 0, 5, eps, 0, y_test_adv, err_ub_adv, fb_adv);
        double err = vec_l2_diff(y_test_adv, y_dense_adv, 64);
        printf("  Cert(eps=%.0e): ||y_h0||_2 = %.9e | err_vs_dense = %.9e | cert_ub = %.9e | fb=%d | %s\n",
               eps, vec_l2_diff(y_test_adv, (float[64]){0}, 64), err, err_ub_adv[0], fb_adv[0],
               (err <= eps) ? "PASS" : "FAIL!");
    }
    /* Now test high-magnitude adversarial break: beta=40, dG=62.5 (1.10*40 - 62.5 = -18.5 < -18.0 BREAKS,
     * while true HW score = 40*1.171911 - 62.5 = -15.62, wait: even stronger! beta=100, dG=128.5:
     * 1.10*100 - 128.5 = -18.5 < -18.0 BREAKS, while true HW score = 117.19 - 128.5 = -11.31!
     * Or beta=300, dG=349 -> 1.10*300-349=-19.0 BREAKS, while true HW score = +2.57 >> 0 -> HUGE ~0.95 L2 ERROR!!) */
    float huge_beta = 300.0f;
    CU_CHK(G.cuMemcpyHtoD(beta0_ptr, &huge_beta, sizeof(float)));
    g_now = 400.0f;
    CU_CHK(G.cuMemcpyHtoD(e.s + offsetof(VState, layer) + offsetof(VLayerState, G) + (size_t)(pos_now % VR) * sizeof(float), &g_now, sizeof(float)));
    h_G = (float *)malloc(8192 * sizeof(float));
    for (int j = 0; j < 8192; j++) h_G[j] = (j < 2560) ? 51.0f : 400.0f; /* dG=349 at quad 512! */
    CU_CHK(G.cuMemcpyHtoD(ctx.G, h_G, 8192 * sizeof(float)));
    free(h_G);
    eval_layer_cold_mode(&e, &ctx, 0, 0, 0.0f, 0, y_dense_adv, NULL, NULL);
    eval_layer_cold_mode(&e, &ctx, 0, 3, 0.0f, 0, y_test_adv, NULL, NULL);
    double huge_approx_err = vec_l2_diff(y_test_adv, y_dense_adv, 64);
    eval_layer_cold_mode(&e, &ctx, 0, 5, 1e-3f, 0, y_test_adv, err_ub_adv, fb_adv);
    double huge_cert_err = vec_l2_diff(y_test_adv, y_dense_adv, 64);
    printf("  High-beta adversarial (beta=300, dG=349, heuristic=-19.0 BREAKS vs true HW score=+2.57):\n");
    printf("    Approx (1.10) err_vs_dense = %.6f (CATASTROPHIC MISS!)\n", huge_approx_err);
    printf("    Cert (1e-3)   err_vs_dense = %.9e | cert_ub = %.9e | fb=%d | %s\n",
           huge_cert_err, err_ub_adv[0], fb_adv[0], (huge_cert_err <= 1e-3) ? "PASS (EXACT CATCH!)" : "FAIL!");

    /* Explicit fallback-path verification: run mode 5 with eps=1e-2 then lower eps=1e-12 right before check_and_flag */
    ctx.mode = 5; ctx.eps = 1e-2f; ctx.count_stats = 0; vcert_upload_desc(&e, &ctx);
    void *ta_fb[] = {&e.w, &e.s, &e.b, &ctx.dev, &l0, &T1};
    launch_grid_s(gpu_fn(e.mod, "v6_cert_timed_m5"), VH * VTMU_SPLITS, 1, 256, ta_fb, e.stream);
    /* Force a certificate violation by writing cert_w[0] = 10.0f, cert_m[0] = 100.0f, then run check + fallback! */
    float bad_w = 10.0f, bad_m = 100.0f;
    CU_CHK(FC.cuStreamSynchronize(e.stream));
    CU_CHK(G.cuMemcpyHtoD(ctx.cert_w, &bad_w, sizeof(float)));
    CU_CHK(G.cuMemcpyHtoD(ctx.cert_m, &bad_m, sizeof(float)));
    void *ca_fb[] = {&e.b, &ctx.dev, &l0};
    launch_grid_s(gpu_fn(e.mod, "v6_cert_check_and_flag"), 1, 1, VH, ca_fb, e.stream);
    launch_grid_s(gpu_fn(e.mod, "v6_cert_fallback_dense"), VH * VTMU_SPLITS, 1, 256, ta_fb, e.stream);
    void *ya_fb[] = {&e.b, &ctx.y_tmp};
    launch_grid_s(gpu_fn(e.mod, "v6_cert_extract_head_y"), VH, 1, 32, ya_fb, e.stream);
    CU_CHK(FC.cuStreamSynchronize(e.stream));
    CU_CHK(G.cuMemcpyDtoH(y_test_adv, ctx.y_tmp, VH * 64 * sizeof(float)));
    CU_CHK(G.cuMemcpyDtoH(fb_adv, ctx.fb_mask, VH * sizeof(int)));
    double fb_err = vec_l2_diff(y_test_adv, y_dense_adv, 64);
    printf("  Forced-violation fallback test: fb_mask[0]=%d (expect 1) | recovered err_vs_dense=%.9e | %s\n",
           fb_adv[0], fb_err, (fb_adv[0] == 1 && fb_err == 0.0) ? "PASS (EXACT DENSE RECOVERY!)" : "FAIL!");

    /* Restore beta[0] before real multi-layer tests! */
    CU_CHK(G.cuMemcpyHtoD(beta0_ptr, &saved_beta0, sizeof(float)));

    /* =========================================================================
     * TEST 2: REAL MULTI-LAYER VERIFICATION (16 DISTINCT >=8 KiB RECORDS)
     * ========================================================================= */
    printf("\n--- [TEST 2] Real Multi-Layer Head-Output Verification (16 x 8 KiB blood_test.bin, 6,144 heads) ---\n");
    const int n_docs = 16;
    const int check_pos[4] = {2048, 4096, 6144, 7936};
    size_t doc_stride = (td.len - 8192ULL - 16ULL) / (size_t)(n_docs - 1);

    typedef struct { const char *name; int mode; float eps; } ModeSpec;
    const ModeSpec m2[] = {
        {"Approx(1.10,-18)", 3, 0.0f},
        {"StaticB1.649(1e-3)", 4, 1e-3f},
        {"CertNoHot(1e-3)", 6, 1e-3f},
        {"CertOurs(1e-2)", 5, 1e-2f},
        {"CertOurs(1e-3)", 5, 1e-3f},
        {"CertOurs(1e-4)", 5, 1e-4f},
        {"CertOurs(1e-5)", 5, 1e-5f},
    };
    const int n_m2 = (int)(sizeof(m2) / sizeof(m2[0]));
    double max_err[8] = {0}, sum_err[8] = {0}, max_ub[8] = {0};
    long long n_viol[8] = {0}, n_ub_viol[8] = {0}, n_tot = 0;
    unsigned long long cnt_tot[8][6];
    memset(cnt_tot, 0, sizeof cnt_tot);
    long long expected_cold_toks = 0;

    VState *snap_t2 = (VState *)malloc(sizeof(VState));
    assert(snap_t2);
    for (int di = 0; di < n_docs; di++) {
        size_t off = (size_t)di * doc_stride;
        vcert_reset(&e, &ctx);
        int cur = 0;
        for (int ci = 0; ci < 4; ci++) {
            int target = check_pos[ci];
            vcert_prefill(&e, &ctx, td.data + off + cur, target - cur);
            cur = target;
            /* Snapshot exact VState at pos=target so inspection never perturbs subsequent prefill! */
            CU_CHK(G.cuMemcpyDtoH(snap_t2, e.s, sizeof(VState)));
            /* Run layer-by-layer T=1 forward at pos = target; at each layer l, evaluate dense + all modes */
            int tok = td.data[off + target];
            vinput(&e, &tok, 1);
            int l = 0;
            void *a[] = {&e.w, &e.s, &e.b, &l, &T1};
            launch_grid_s(gpu_fn(e.mod, "v6_ng"), 1, 1, VN, a, e.stream);
            launch_grid_s(gpu_fn(e.mod, "v6_ngmat"), (3 * VD) / 16, 1, 32 * 4, a, e.stream);
            expected_cold_toks += (long long)(target - VW + 1) * (long long)e.nl * VH;

            for (l = 0; l < e.nl; l++) {
                if (!l) launch_grid_s(gpu_fn(e.mod, "v6_normconv0"), 1, 1, VD, a, e.stream);
                launch_grid_s(gpu_fn(e.mod, "v6_qkv"), VQ / 16, 1, 32 * 4, a, e.stream);
                launch_grid_s(gpu_fn(e.mod, "v6_prep"), 1, VH, 32, a, e.stream);
                vrecur(&e, l, 1, 0, 0);
                launch_grid_s(gpu_fn(e.mod, "v6_local_t1"), VS, VH, 32 * (VR / 16 / VS), a, e.stream);
                CU_CHK(FC.cuStreamSynchronize(e.stream));

                float y_ref[VH * 64], y_cur[VH * 64], eub[VH];
                int fbm[VH];
                eval_layer_cold_mode(&e, &ctx, l, 0, 0.0f, 0, y_ref, NULL, NULL);

                for (int mi = 0; mi < n_m2; mi++) {
                    gpu_zero(ctx.counters, 16);
                    eval_layer_cold_mode(&e, &ctx, l, m2[mi].mode, m2[mi].eps, 1, y_cur, eub, fbm);
                    unsigned long long hcnt[8];
                    CU_CHK(G.cuMemcpyDtoH(hcnt, ctx.counters, sizeof hcnt));
                    for (int k = 0; k < 6; k++) cnt_tot[mi][k] += hcnt[k];
                    for (int h = 0; h < VH; h++) {
                        double err = vec_l2_diff(y_cur + h * 64, y_ref + h * 64, 64);
                        if (err > max_err[mi]) max_err[mi] = err;
                        sum_err[mi] += err;
                        if (m2[mi].mode >= 4) {
                            if (eub[h] > max_ub[mi]) max_ub[mi] = eub[h];
                            if (err > (double)m2[mi].eps) n_viol[mi]++;
                            if (!fbm[h] && err > (double)eub[h] + 2e-5) n_ub_viol[mi]++;
                        }
                    }
                }
                /* Leave dense result in b->agg/maxs/den so next layer sees exact dense trajectory */
                eval_layer_cold_mode(&e, &ctx, l, 0, 0.0f, 0, y_ref, NULL, NULL);
                launch_grid_s(gpu_fn(e.mod, "v6_wo_t1"), VD / 16, 1, 32 * 8, a, e.stream);
                launch_grid_s(gpu_fn(e.mod, "v6_up"), VF / 16, 1, 32 * 4, a, e.stream);
                launch_grid_s(gpu_fn(e.mod, "v6_down_t1"), VD / 16, 1, 32 * 8, a, e.stream);
                CU_CHK(FC.cuStreamSynchronize(e.stream));
                n_tot += VH;
            }
            /* Restore exact pre-inspection VState so vcert_prefill resumes bit-identically from cur */
            CU_CHK(G.cuMemcpyHtoD(e.s, snap_t2, sizeof(VState)));
        }
    }
    free(snap_t2);
    printf("  %-18s | %10s | %10s | %9s | %7s | %7s | %7s | %6s\n",
           "Mode", "Max L2 Err", "Mean L2", "Viol/6144", "K Skip%", "V Skip%", "FB%", "Consv");
    for (int mi = 0; mi < n_m2; mi++) {
        double k_tot = (double)(cnt_tot[mi][0] + cnt_tot[mi][1]);
        double v_tot = (double)(cnt_tot[mi][2] + cnt_tot[mi][3]);
        double k_skp = 100.0 * (double)cnt_tot[mi][1] / (k_tot > 0 ? k_tot : 1.0);
        double v_skp = 100.0 * (double)cnt_tot[mi][3] / (v_tot > 0 ? v_tot : 1.0);
        double fb_pct = (cnt_tot[mi][5] > 0) ? (100.0 * (double)cnt_tot[mi][4] / (double)cnt_tot[mi][5]) : 0.0;
        int ok_consv = ((long long)(cnt_tot[mi][0] + cnt_tot[mi][1]) == expected_cold_toks &&
                        (long long)(cnt_tot[mi][2] + cnt_tot[mi][3]) == expected_cold_toks);
        printf("  %-18s | %.4e | %.4e | %4lld/%4lld | %6.2f%% | %6.2f%% | %6.2f%% | %s\n",
               m2[mi].name, max_err[mi], sum_err[mi] / (double)n_tot, n_viol[mi], n_tot,
               k_skp, v_skp, fb_pct, ok_consv ? "EXACT" : "DIFF!");
    }

    /* Print B_all and V_all stats across the 96 heads from last 8K doc */
    float h_Ball[VMAXL * VH], h_Vall[VMAXL * VH];
    CU_CHK(G.cuMemcpyDtoH(h_Ball, ctx.B_all, sizeof h_Ball));
    CU_CHK(G.cuMemcpyDtoH(h_Vall, ctx.V_all, sizeof h_Vall));
    float bmin = 1e9f, bmax = 0.0f, vmin = 1e9f, vmax = 0.0f;
    double bsum = 0.0, vsum = 0.0;
    for (int i = 0; i < e.nl * VH; i++) {
        if (h_Ball[i] < bmin) bmin = h_Ball[i];
        if (h_Ball[i] > bmax) bmax = h_Ball[i];
        bsum += h_Ball[i];
        if (h_Vall[i] < vmin) vmin = h_Vall[i];
        if (h_Vall[i] > vmax) vmax = h_Vall[i];
        vsum += h_Vall[i];
    }
    printf("  Certified post-decode norms (96 heads @ 8K): B_all min=%.4f mean=%.4f max=%.4f | V_all min=%.4f mean=%.4f max=%.4f\n",
           bmin, bsum / (e.nl * VH), bmax, vmin, vsum / (e.nl * VH), vmax);

    /* =========================================================================
     * TEST 3: FULL 12-LAYER END-TO-END 64 KiB ERROR-LATENCY PARETO BENCHMARK
     * ========================================================================= */
    printf("\n--- [TEST 3] Full 12-Layer End-to-End 64 KiB Pareto (pos=65,024, 256 decodes x 5 repeats) ---\n");
    vcert_enable(&e, &ctx, 65536, 65536, delta_tmu);
    vcert_reset(&e, &ctx);
    double tp0 = now_sec();
    vcert_prefill(&e, &ctx, td.data, 65024);
    double tp1 = now_sec();
    printf("  64 KiB certified prefill+pack+prefix-max: %.2f s (%.1f B/s) | Cert metadata VRAM = %.2f MiB (%.2f%% of 436.6 MiB)\n",
           tp1 - tp0, 65024.0 / (tp1 - tp0),
           (double)(2ULL * e.nl * VH * ctx.n_blk * sizeof(float)) / (1024.0 * 1024.0),
           100.0 * (double)(2ULL * e.nl * VH * ctx.n_blk * sizeof(float)) / (436.57 * 1024.0 * 1024.0));

    /* Snapshot state at pos=65,024 so EVERY arm runs on the EXACT SAME 65,024-byte cold cache & hot state! */
    VState *snap_s = (VState *)malloc(sizeof(VState));
    assert(snap_s);
    CU_CHK(G.cuMemcpyDtoH(snap_s, e.s, sizeof(VState)));

    const ModeSpec m3[] = {
        {"Dense BC5",          0, 0.0f},
        {"Lazy-V Only (-18)",  1, 0.0f},
        {"Break Only (1.10)",  2, 0.0f},
        {"Approx Both",        3, 0.0f},
        {"StaticB1.649(1e-3)", 4, 1e-3f},
        {"CertNoHot(1e-3)",    6, 1e-3f},
        {"CertOurs(1e-2)",     5, 1e-2f},
        {"CertOurs(1e-3)",     5, 1e-3f},
        {"CertOurs(1e-4)",     5, 1e-4f},
        {"CertOurs(1e-5)",     5, 1e-5f},
    };
    const int n_m3 = (int)(sizeof(m3) / sizeof(m3[0]));
    float dense_logits_64k[64][256];

    printf("  %-18s | %8s | %7s | %6s | %7s | %7s | %5s | %9s | %7s\n",
           "Policy", "Med B/s", "ms/tok", "Speedx", "K Skip%", "V Skip%", "FB%", "MaxLogitD", "BPB64");
    double dense_med_bps = 0.0;

    for (int mi = 0; mi < n_m3; mi++) {
        double bps_rep[5];
        double max_logit_d = 0.0, bpb64 = 0.0;
        unsigned long long hcnt[8] = {0};

        /* 5 timed repeats of 256 T=1 decodes (zero counters / zero host-sync per step inside timing loop) */
        for (int rep = 0; rep < 5; rep++) {
            CU_CHK(G.cuMemcpyHtoD(e.s, snap_s, sizeof(VState)));
            ctx.pos = 65024; ctx.committed = 65024;
            ctx.mode = m3[mi].mode; ctx.eps = m3[mi].eps; ctx.count_stats = 0;
            vcert_upload_desc(&e, &ctx);
            /* Warmup 4 steps */
            for (int w = 0; w < 4; w++) vcert_step_t1(&e, &ctx, td.data[65024 + w], NULL);
            CU_CHK(FC.cuStreamSynchronize(e.stream));
            CU_CHK(G.cuMemcpyHtoD(e.s, snap_s, sizeof(VState)));
            ctx.pos = 65024; ctx.committed = 65024;

            double t0 = now_sec();
            for (int step = 0; step < 256; step++) {
                vcert_step_t1(&e, &ctx, td.data[65024 + step], NULL);
            }
            CU_CHK(FC.cuStreamSynchronize(e.stream));
            double dt = now_sec() - t0;
            bps_rep[rep] = 256.0 / dt;
        }
        qsort(bps_rep, 5, sizeof(double), cmp_dbl);
        double med_bps = bps_rep[2];
        if (mi == 0) dense_med_bps = med_bps;

        /* Instrumented 64-step pass for exact skip counts + logit parity vs Dense BC5 + BPB */
        CU_CHK(G.cuMemcpyHtoD(e.s, snap_s, sizeof(VState)));
        ctx.pos = 65024; ctx.committed = 65024;
        ctx.mode = m3[mi].mode; ctx.eps = m3[mi].eps; ctx.count_stats = 1;
        gpu_zero(ctx.counters, 16);
        vcert_upload_desc(&e, &ctx);
        for (int step = 0; step < 64; step++) {
            float lg[256];
            vcert_step_t1(&e, &ctx, td.data[65024 + step], lg);
            bpb64 += bpb_from_logits(lg, td.data[65024 + step + 1]);
            if (mi == 0) memcpy(dense_logits_64k[step], lg, sizeof lg);
            else {
                for (int v = 0; v < 256; v++) {
                    double d = fabs((double)lg[v] - (double)dense_logits_64k[step][v]);
                    if (d > max_logit_d) max_logit_d = d;
                }
            }
        }
        CU_CHK(G.cuMemcpyDtoH(hcnt, ctx.counters, sizeof hcnt));
        double k_tot = (double)(hcnt[0] + hcnt[1]);
        double v_tot = (double)(hcnt[2] + hcnt[3]);
        double k_skp = 100.0 * (double)hcnt[1] / (k_tot > 0 ? k_tot : 1.0);
        double v_skp = 100.0 * (double)hcnt[3] / (v_tot > 0 ? v_tot : 1.0);
        double fb_pct = (hcnt[5] > 0) ? (100.0 * (double)hcnt[4] / (double)hcnt[5]) : 0.0;
        printf("  %-18s | %8.1f | %7.3f | %5.2fx | %6.2f%% | %6.2f%% | %4.1f%% | %.3e | %.5f\n",
               m3[mi].name, med_bps, 1000.0 / med_bps, med_bps / dense_med_bps,
               k_skp, v_skp, fb_pct, max_logit_d, bpb64 / 64.0);
    }

    free(snap_s);
    vcert_free(&e, &ctx);
    data_close(&td);
    return 0;
}
