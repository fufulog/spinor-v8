// Direction 4 (Step 5): End-to-End Far-History Attention Beyond VW=1024
//   Part 1: Exact GPU end-to-end BPB sweep of Spinor-V7 (loc_w = 1024, 2048, 4096, 8192)
//           across 16 real >=8 KB Blood files (zero weight changes!).
//   Part 2: Head-level exact verification & comparison of Clue Sheet 1 (90/10 tail IS +
//           variance s^2), Clue Sheet 2 (RoPE-safe Pi_16 sub-block routing + merge_then_subtract
//           binary-merge tail + exact Jensen KL & Pinsker certificate), and Clue 1+2 Control-Variate
//           hybrid on Spinor-V7's actual long-range heads (L1 H0, L2 H0, L3 H0, L5 H1, L5 H6, L5 H7)
//           at N = 8,192 B (up to M = 112 far blocks of B = 64).
#include "../v6/shared.h"
#include "../fast/v6_engine.h"

enum {
    N_SEQ = 8192,
    W_LOC = 1024,
    BLK_B = 64,
    SUB_R = 4,          // 4 sub-blocks of 16 bytes per 64-byte block
    SUB_LEN = BLK_B / SUB_R,
    MAX_M = N_SEQ / BLK_B,
    MAX_FILES = 16
};

static float softp(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return x * 0x2545F4914F6CDD1DULL;
}
static inline double rand_u01(void) {
    return (double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0);
}

// =========================================================================
// PART 1: Exact GPU End-to-End BPB Sweep (loc_w = 1024, 2048, 4096, 8192)
// =========================================================================
static void run_part1_oracle(Model *m, const uint8_t *files[MAX_FILES], int nf, const char *split, FILE *csv) {
    printf("\n=== PART 1: EXACT GPU END-TO-END BPB ORACLE SWEEP (T=%d, %d files >= %d B, split=%s) ===\n",
           N_SEQ, nf, N_SEQ + 1, split);
    Workspace w; ws_init(&w, m->cfg, 1, N_SEQ, m->cfg.default_K);
    int *hx = malloc(N_SEQ * sizeof(int));
    float *logits = malloc((size_t)N_SEQ * 256 * sizeof(float));
    assert(hx && logits);

    const int lws[4] = {1024, 2048, 4096, 8192};
    double file_bpb[4][MAX_FILES];
    double file_far[4][MAX_FILES]; // pos [1024..8191]
    double band_bits[4][4] = {{0}};
    long long band_n[4] = {0};

    int orig_lw = m->cfg.loc_w;
    for (int li = 0; li < 4; li++) {
        m->cfg.loc_w = lws[li];
        double tot_bits = 0.0, far_bits = 0.0;
        long long tot_n = 0, far_n = 0;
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
                band_bits[li][bi] += b;
                if (li == 0) band_n[bi]++;
            }
            file_bpb[li][fi] = fb / N_SEQ;
            file_far[li][fi] = ffar / (N_SEQ - 1024);
            tot_bits += fb; tot_n += N_SEQ;
            far_bits += ffar; far_n += (N_SEQ - 1024);
        }
        double b_all = tot_bits / tot_n;
        double b_far = far_bits / far_n;
        double d_far = (li == 0) ? 0.0 : (file_far[0][0] * 0.0);
        int wins = 0;
        if (li > 0) {
            double s = 0.0;
            for (int fi = 0; fi < nf; fi++) {
                double diff = file_far[0][fi] - file_far[li][fi];
                s += diff;
                if (diff > 0) wins++;
            }
            d_far = s / nf;
        }
        printf("  loc_w=%4d  all=%.6f  far(1K..8K)=%.6f (vs1024=%+.6f wins=%2d/%2d) | 0-1K=%.5f 1-2K=%.5f 2-4K=%.5f 4-8K=%.5f\n",
               lws[li], b_all, b_far, d_far, wins, nf,
               band_bits[li][0] / band_n[0], band_bits[li][1] / band_n[1],
               band_bits[li][2] / band_n[2], band_bits[li][3] / band_n[3]);
        if (csv) fprintf(csv, "oracle,%s,loc_w_%d,%.7f,%.7f,%.7f,%d,%d,%.7f,%.7f,%.7f,%.7f\n",
                         split, lws[li], b_all, b_far, d_far, wins, nf,
                         band_bits[li][0] / band_n[0], band_bits[li][1] / band_n[1],
                         band_bits[li][2] / band_n[2], band_bits[li][3] / band_n[3]);
    }
    m->cfg.loc_w = orig_lw;
    free(hx); free(logits);
    ws_free(&w);
}

// =========================================================================
// PART 2: Clue Sheet 1 vs Clue Sheet 2 vs Clue 1+2 CV on Spinor-V7 Long Heads
// =========================================================================
typedef struct {
    int cnt;
    double kr[32], ki[32];
    double vr[32], vi[32];
    double G;
} BlockAgg;

static inline void agg_zero(BlockAgg *a) { memset(a, 0, sizeof *a); }
static inline void agg_add(BlockAgg *dst, const BlockAgg *src) {
    dst->cnt += src->cnt;
    dst->G += src->G;
    for (int d = 0; d < 32; d++) {
        dst->kr[d] += src->kr[d]; dst->ki[d] += src->ki[d];
        dst->vr[d] += src->vr[d]; dst->vi[d] += src->vi[d];
    }
}
static inline void agg_sub(BlockAgg *dst, const BlockAgg *src) {
    dst->cnt -= src->cnt;
    dst->G -= src->G;
    for (int d = 0; d < 32; d++) {
        dst->kr[d] -= src->kr[d]; dst->ki[d] -= src->ki[d];
        dst->vr[d] -= src->vr[d]; dst->vi[d] -= src->vi[d];
    }
}

typedef struct {
    double kr[SUB_R][32], ki[SUB_R][32]; // RoPE-safe Pi_16 mean-dir * mean-mag summary
    double mean_G[SUB_R];
} BlockSketch;

typedef struct {
    double rel_l2_sum, jensen_gap_sum, kl_id_err_max, pinsker_sum;
    double mean_s2_sum;
    long long n_q, pop_viol, jensen_viol, pinsker_viol;
    double groups_sum;
} MethodStat;

static void run_part2_clues(Model *m, const float *p, const uint8_t *files[MAX_FILES], int nf, const char *split, FILE *csv) {
    // Audit Spinor-V7's 6 strongest far-history heads identified in Step 4!
    const int heads[6][2] = {{1, 0}, {2, 0}, {3, 0}, {5, 1}, {5, 6}, {5, 7}};
    const char *hnames[6] = {"L1_H0", "L2_H0", "L3_H0", "L5_H1", "L5_H6", "L5_H7"};
    const int n_eval_files = nf < 4 ? nf : 4; // 4 real 8KB files x 6 heads x 192 queries = 4,608 queries!
    const float LIM16 = 1.57079632679f / (float)(SUB_LEN - 1);

    printf("\n=== PART 2: CLUE SHEET 1 vs CLUE SHEET 2 vs CLUE 1+2 CV (N=%d, W=%d, B=%d, r=%d, %d files, split=%s) ===\n",
           N_SEQ, W_LOC, BLK_B, SUB_R, n_eval_files, split);

    VEngine e; vinit(&e, m);
    float *G_hist = malloc((size_t)6 * N_SEQ * sizeof(float));
    VC *Q_hist = malloc((size_t)6 * N_SEQ * 32 * sizeof(VC));
    VC *K_hist = malloc((size_t)6 * N_SEQ * 32 * sizeof(VC));
    VC *V_hist = malloc((size_t)6 * N_SEQ * 32 * sizeof(VC));
    assert(G_hist && Q_hist && K_hist && V_hist);

    // Methods:
    // 0: win1024 (baseline truncated)
    // 1: clue2_top4_only  (RoPE-safe top-4 blocks = 256 exact far keys, no tail)
    // 2: clue2_top8_only  (RoPE-safe top-8 blocks = 512 exact far keys, no tail)
    // 3: clue2_binmerge_k4 (Clue 2: top-4 + merge_then_subtract binary-merge tail + Jensen/Pinsker cert!)
    // 4: clue2_binmerge_k8 (Clue 2: top-8 + merge_then_subtract binary-merge tail + Jensen/Pinsker cert!)
    // 5: clue1_is_k4_S32  (Clue 1: top-4 + 90/10 mixture IS S=32)
    // 6: clue1_is_k4_S64  (Clue 1: top-4 + 90/10 mixture IS S=64)
    // 7: clue12_cv_k4_S32 (Clue 1+2 Control-Variate Hybrid: top-4 + merge centroid CV + S=32 IS!)
    // 8: clue12_cv_k8_S32 (Clue 1+2 Control-Variate Hybrid: top-8 + merge centroid CV + S=32 IS!)
    enum { NM = 9 };
    const char *mnames[NM] = {
        "win1024", "c2_top4_only", "c2_top8_only",
        "c2_merge_k4", "c2_merge_k8",
        "c1_is_k4_S32", "c1_is_k4_S64",
        "c12_cv_k4_S32", "c12_cv_k8_S32"
    };
    MethodStat hstats[6][NM];
    memset(hstats, 0, sizeof hstats);

    for (int fi = 0; fi < n_eval_files; fi++) {
        vreset(&e, 1);
        int tok[VT];
        for (int pos = 0; pos < N_SEQ; pos += VT) {
            for (int i = 0; i < VT; i++) tok[i] = files[fi][pos + i];
            vrun(&e, tok, VT, NULL, NULL);
            for (int hi = 0; hi < 6; hi++) {
                int l = heads[hi][0], h = heads[hi][1];
                VRec rec;
                vout(&e, &rec, VB(&e, rec) + (size_t)l * sizeof(VRec), sizeof rec);
                CUdeviceptr gbase = VS_PTR(&e, layer) + (size_t)l * sizeof(VLayerState) + offsetof(VLayerState, G);
                float gh[VR];
                vout(&e, gh, gbase + (size_t)h * VR * sizeof(float), VR * sizeof(float));
                for (int i = 0; i < VT; i++) {
                    int t = pos + i;
                    G_hist[(size_t)hi * N_SEQ + t] = gh[t % VR];
                    for (int d = 0; d < 32; d++) {
                        int off = i * VD + h * 32 + d;
                        float om = p[m->L[l].loc_omega + h * 32 + d];
                        float cs = cosf(om * t), sn = sinf(om * t);
                        float qr = rec.qr[off], qi = rec.qi[off];
                        float kr = rec.kr[off], ki = rec.ki[off];
                        Q_hist[((size_t)hi * N_SEQ + t) * 32 + d] = (VC){cs * qr + sn * qi, cs * qi - sn * qr};
                        K_hist[((size_t)hi * N_SEQ + t) * 32 + d] = (VC){cs * kr + sn * ki, cs * ki - sn * kr};
                        V_hist[((size_t)hi * N_SEQ + t) * 32 + d] = (VC){rec.vr[off], rec.vi[off]};
                    }
                }
            }
        }

        // Precompute block aggregates & Clue Sheet 2 RoPE-safe Pi_16 sketches for all M=MAX_M blocks
        for (int hi = 0; hi < 6; hi++) {
            int l = heads[hi][0], h = heads[hi][1];
            double beta = (double)softp(p[m->L[l].loc_beta + h]);
            double sink = (double)p[m->L[l].loc_sink + h];
            int safe16[32];
            for (int d = 0; d < 32; d++) safe16[d] = (fabsf(p[m->L[l].loc_omega + h * 32 + d]) < LIM16);

            const float *Gh = G_hist + (size_t)hi * N_SEQ;
            const VC *Qh = Q_hist + (size_t)hi * N_SEQ * 32;
            const VC *Kh = K_hist + (size_t)hi * N_SEQ * 32;
            const VC *Vh = V_hist + (size_t)hi * N_SEQ * 32;

            static BlockAgg blk[MAX_M];
            static BlockSketch sk[MAX_M];
            double vmax = 0.0;
            for (int b = 0; b < MAX_M; b++) {
                agg_zero(&blk[b]);
                blk[b].cnt = BLK_B;
                for (int j = b * BLK_B; j < (b + 1) * BLK_B; j++) {
                    blk[b].G += (double)Gh[j];
                    double vn2 = 0.0;
                    for (int d = 0; d < 32; d++) {
                        double kr = Kh[(size_t)j * 32 + d].x, ki = Kh[(size_t)j * 32 + d].y;
                        double vr = Vh[(size_t)j * 32 + d].x, vi = Vh[(size_t)j * 32 + d].y;
                        blk[b].kr[d] += kr; blk[b].ki[d] += ki;
                        blk[b].vr[d] += vr; blk[b].vi[d] += vi;
                        vn2 += vr * vr + vi * vi;
                    }
                    if (sqrt(vn2) > vmax) vmax = sqrt(vn2);
                }
                // RoPE-safe Pi_16 sub-block summaries: mean direction * mean magnitude
                for (int s = 0; s < SUB_R; s++) {
                    double mr[32] = {0}, mi[32] = {0}, mag_sum = 0.0, gs = 0.0;
                    int j0 = b * BLK_B + s * SUB_LEN;
                    for (int j = j0; j < j0 + SUB_LEN; j++) {
                        gs += (double)Gh[j];
                        double n2 = 0.0;
                        for (int d = 0; d < 32; d++) if (safe16[d]) {
                            double kr = Kh[(size_t)j * 32 + d].x, ki = Kh[(size_t)j * 32 + d].y;
                            mr[d] += kr; mi[d] += ki;
                            n2 += kr * kr + ki * ki;
                        }
                        mag_sum += sqrt(n2);
                    }
                    double dir_n2 = 0.0;
                    for (int d = 0; d < 32; d++) dir_n2 += mr[d] * mr[d] + mi[d] * mi[d];
                    double scale = (dir_n2 > 1e-24) ? ((mag_sum / SUB_LEN) / sqrt(dir_n2)) : 0.0;
                    for (int d = 0; d < 32; d++) {
                        sk[b].kr[s][d] = mr[d] * scale;
                        sk[b].ki[s][d] = mi[d] * scale;
                    }
                    sk[b].mean_G[s] = gs / SUB_LEN;
                }
            }

            // Evaluate 192 queries per file across t in [2048 .. 8191] (stride 32)
            static double sc[N_SEQ];
            for (int t = 2048; t < N_SEQ; t += 32) {
                const VC *qt = Qh + (size_t)t * 32;
                double gt = (double)Gh[t];
                int w0 = t - W_LOC + 1;
                int M = w0 / BLK_B; // number of complete far middle blocks [0 .. M*B - 1]
                int rem_start = M * BLK_B; // remainder tokens [rem_start .. w0-1] included in exact H

                // Exact scores over 0..t
                double mx = sink;
                for (int j = 0; j <= t; j++) {
                    const VC *kj = Kh + (size_t)j * 32;
                    double dot = 0.0;
                    for (int d = 0; d < 32; d++) dot += (double)qt[d].x * kj[d].x + (double)qt[d].y * kj[d].y;
                    double s = beta * dot - (gt - (double)Gh[j]);
                    sc[j] = s;
                    if (s > mx) mx = s;
                }
                double z_sink = exp(sink - mx);
                double z_H = z_sink, z_tot = z_sink;
                double nH_r[32] = {0}, nH_i[32] = {0}, nT_r[32] = {0}, nT_i[32] = {0};
                for (int j = 0; j <= t; j++) {
                    double wj = exp(sc[j] - mx);
                    const VC *vj = Vh + (size_t)j * 32;
                    z_tot += wj;
                    for (int d = 0; d < 32; d++) {
                        nT_r[d] += wj * vj[d].x;
                        nT_i[d] += wj * vj[d].y;
                    }
                    if (j >= rem_start) {
                        z_H += wj;
                        for (int d = 0; d < 32; d++) {
                            nH_r[d] += wj * vj[d].x;
                            nH_i[d] += wj * vj[d].y;
                        }
                    }
                }
                double yex_r[32], yex_i[32], yex_n2 = 0.0;
                for (int d = 0; d < 32; d++) {
                    yex_r[d] = nT_r[d] / z_tot;
                    yex_i[d] = nT_i[d] / z_tot;
                    yex_n2 += yex_r[d] * yex_r[d] + yex_i[d] * yex_i[d];
                }
                double yex_norm = sqrt(yex_n2 > 1e-24 ? yex_n2 : 1e-24);

                // Method 0: win1024 baseline
                {
                    double err2 = 0.0;
                    for (int d = 0; d < 32; d++) {
                        double dr = nH_r[d] / z_H - yex_r[d], di = nH_i[d] / z_H - yex_i[d];
                        err2 += dr * dr + di * di;
                    }
                    hstats[hi][0].rel_l2_sum += sqrt(err2) / yex_norm;
                    hstats[hi][0].n_q++;
                }

                // Clue Sheet 2 cheap RoPE-safe Pi_16 block scoring over all M middle blocks
                double bsc[MAX_M];
                int order[MAX_M];
                double bsc_mx = -1e30;
                for (int b = 0; b < M; b++) {
                    double best_s = -1e30;
                    for (int s = 0; s < SUB_R; s++) {
                        double dot = 0.0;
                        for (int d = 0; d < 32; d++) if (safe16[d]) {
                            dot += (double)qt[d].x * sk[b].kr[s][d] + (double)qt[d].y * sk[b].ki[s][d];
                        }
                        double val = beta * dot - (gt - sk[b].mean_G[s]);
                        if (val > best_s) best_s = val;
                    }
                    bsc[b] = best_s;
                    if (best_s > bsc_mx) bsc_mx = best_s;
                    order[b] = b;
                }
                // Partial sort top-8 blocks descending
                int Kmax = M < 8 ? M : 8;
                for (int k = 0; k < Kmax; k++) {
                    int best = k;
                    for (int j = k + 1; j < M; j++) if (bsc[order[j]] > bsc[order[best]]) best = j;
                    int tmp = order[k]; order[k] = order[best]; order[best] = tmp;
                }

                // Evaluate K in {4, 8}
                int ks[2] = {4, 8};
                for (int ki = 0; ki < 2; ki++) {
                    int K = ks[ki] < M ? ks[ki] : M;
                    uint8_t is_sel[MAX_M]; memset(is_sel, 0, sizeof is_sel);
                    double z_R = z_H, nR_r[32], nR_i[32];
                    memcpy(nR_r, nH_r, sizeof nR_r); memcpy(nR_i, nH_i, sizeof nR_i);
                    for (int k = 0; k < K; k++) {
                        int b = order[k];
                        is_sel[b] = 1;
                        for (int j = b * BLK_B; j < (b + 1) * BLK_B; j++) {
                            double wj = exp(sc[j] - mx);
                            z_R += wj;
                            const VC *vj = Vh + (size_t)j * 32;
                            for (int d = 0; d < 32; d++) { nR_r[d] += wj * vj[d].x; nR_i[d] += wj * vj[d].y; }
                        }
                    }

                    // Methods 1 & 2: top-K exact only (no tail)
                    {
                        int mi = (ki == 0) ? 1 : 2;
                        double err2 = 0.0;
                        for (int d = 0; d < 32; d++) {
                            double dr = nR_r[d] / z_R - yex_r[d], di = nR_i[d] / z_R - yex_i[d];
                            err2 += dr * dr + di * di;
                        }
                        hstats[hi][mi].rel_l2_sum += sqrt(err2) / yex_norm;
                        hstats[hi][mi].n_q++;
                    }

                    // Methods 3 & 4: EXACT Clue Sheet 2 `merge_then_subtract` binary-counter tail!
                    // Partition [0..M-1] by binary decomposition of M (MSB -> LSB), each bit p
                    // gives one contiguous dyadic set A of size 2^p; subtract selected blocks inside A.
                    BlockAgg groups[16];
                    int grp_blk_map[MAX_M];
                    for (int b = 0; b < M; b++) grp_blk_map[b] = -1;
                    int ng = 0, cur_b = 0;
                    int popM = __builtin_popcount((unsigned)M);
                    for (int bit = 10; bit >= 0; bit--) {
                        if ((M >> bit) & 1) {
                            int sz = 1 << bit;
                            BlockAgg g; agg_zero(&g);
                            for (int b = cur_b; b < cur_b + sz; b++) agg_add(&g, &blk[b]);
                            for (int b = cur_b; b < cur_b + sz; b++) {
                                if (is_sel[b]) agg_sub(&g, &blk[b]);
                                else grp_blk_map[b] = ng;
                            }
                            if (g.cnt > 0) groups[ng++] = g;
                            cur_b += sz;
                        }
                    }
                    int mi_m = (ki == 0) ? 3 : 4;
                    if (ng > popM) hstats[hi][mi_m].pop_viol++;
                    hstats[hi][mi_m].groups_sum += ng;

                    double z_hat = z_R, nhat_r[32], nhat_i[32];
                    memcpy(nhat_r, nR_r, sizeof nhat_r); memcpy(nhat_i, nR_i, sizeof nhat_i);
                    double g_w_per_tok[16] = {0};
                    double g_vr[16][32], g_vi[16][32];
                    double kl_direct = 0.0;
                    // First pass to compute z_hat and group centroids
                    for (int g = 0; g < ng; g++) {
                        double invc = 1.0 / (double)groups[g].cnt;
                        double dot = 0.0;
                        for (int d = 0; d < 32; d++) {
                            dot += (double)qt[d].x * (groups[g].kr[d] * invc)
                                 + (double)qt[d].y * (groups[g].ki[d] * invc);
                            g_vr[g][d] = groups[g].vr[d] * invc;
                            g_vi[g][d] = groups[g].vi[d] * invc;
                        }
                        double sg = beta * dot - (gt - groups[g].G * invc);
                        double wt = exp(sg - mx);
                        g_w_per_tok[g] = wt;
                        double gw = (double)groups[g].cnt * wt;
                        z_hat += gw;
                        for (int d = 0; d < 32; d++) {
                            nhat_r[d] += gw * g_vr[g][d];
                            nhat_i[d] += gw * g_vi[g][d];
                        }
                    }
                    // Verify exact Jensen lower bound z_hat <= z_tot and exact KL identity!
                    double log_gap = log(z_tot / z_hat);
                    if (z_hat > z_tot * (1.0 + 1e-12)) hstats[hi][mi_m].jensen_viol++;
                    // Direct KL(p_hat || p_exact) = sum_i p_hat(i) log(p_hat(i) / p_exact(i))
                    if (z_sink > 0) kl_direct += (z_sink / z_hat) * log((z_sink / z_hat) / (z_sink / z_tot));
                    for (int j = 0; j <= t; j++) {
                        double pe = exp(sc[j] - mx) / z_tot;
                        double ph;
                        if (j >= rem_start || is_sel[j / BLK_B]) {
                            ph = exp(sc[j] - mx) / z_hat;
                        } else {
                            int g = grp_blk_map[j / BLK_B];
                            ph = g_w_per_tok[g] / z_hat;
                        }
                        if (ph > 1e-300 && pe > 1e-300) kl_direct += ph * log(ph / pe);
                    }
                    double kl_err = fabs(kl_direct - log_gap);
                    if (kl_err > hstats[hi][mi_m].kl_id_err_max) hstats[hi][mi_m].kl_id_err_max = kl_err;

                    double err2 = 0.0;
                    for (int d = 0; d < 32; d++) {
                        double dr = nhat_r[d] / z_hat - yex_r[d], di = nhat_i[d] / z_hat - yex_i[d];
                        err2 += dr * dr + di * di;
                    }
                    double abs_err = sqrt(err2);
                    double pinsker = vmax * sqrt(2.0 * (log_gap > 0.0 ? log_gap : 0.0));
                    if (abs_err > pinsker + 1e-10) hstats[hi][mi_m].pinsker_viol++;
                    hstats[hi][mi_m].rel_l2_sum += abs_err / yex_norm;
                    hstats[hi][mi_m].jensen_gap_sum += (log_gap > 0.0 ? log_gap : 0.0);
                    hstats[hi][mi_m].pinsker_sum += pinsker / yex_norm;
                    hstats[hi][mi_m].n_q++;

                    // Clue Sheet 1: 90/10 mixture importance sampling over unselected tail T + Clue 1+2 CV!
                    int tail_blks[MAX_M], n_tb = 0;
                    double omega_sum = 0.0, omega_b[MAX_M];
                    for (int b = 0; b < M; b++) if (!is_sel[b]) {
                        tail_blks[n_tb] = b;
                        omega_b[n_tb] = exp(bsc[b] - bsc_mx);
                        omega_sum += omega_b[n_tb];
                        n_tb++;
                    }
                    if (n_tb > 0) {
                        double cdf[MAX_M], pi_tok[MAX_M];
                        double acc = 0.0;
                        int T_sz = n_tb * BLK_B;
                        for (int i = 0; i < n_tb; i++) {
                            double pb = 0.9 * (omega_b[i] / omega_sum) + 0.1 * ((double)BLK_B / (double)T_sz);
                            pi_tok[i] = pb / (double)BLK_B;
                            acc += pb;
                            cdf[i] = acc;
                        }
                        cdf[n_tb - 1] = 1.0;

                        int S_list[2] = {32, 64};
                        int nS = (ki == 0) ? 2 : 1; // k4 tests S=32,64; k8 tests CV S=32
                        for (int si = 0; si < nS; si++) {
                            int S = S_list[si];
                            double z_is = z_R, nis_r[32], nis_i[32];
                            memcpy(nis_r, nR_r, sizeof nis_r); memcpy(nis_i, nR_i, sizeof nis_i);
                            double z_cv = z_hat, ncv_r[32], ncv_i[32];
                            memcpy(ncv_r, nhat_r, sizeof ncv_r); memcpy(ncv_i, nhat_i, sizeof ncv_i);
                            double psi_r[64][32], psi_i[64][32];
                            int s_idx[64]; double s_w[64], s_pi[64];

                            for (int j = 0; j < S; j++) {
                                double u = rand_u01();
                                int lo = 0, hi_i = n_tb - 1;
                                while (lo < hi_i) { int mid = (lo + hi_i) >> 1; if (cdf[mid] < u) lo = mid + 1; else hi_i = mid; }
                                int b = tail_blks[lo];
                                int tok_j = b * BLK_B + (int)(xorshift64() % BLK_B);
                                double pj = pi_tok[lo];
                                double wj = exp(sc[tok_j] - mx);
                                double iw = wj / (pj * (double)S);
                                s_idx[j] = tok_j; s_w[j] = wj; s_pi[j] = pj;
                                z_is += iw;
                                const VC *vj = Vh + (size_t)tok_j * 32;
                                for (int d = 0; d < 32; d++) {
                                    nis_r[d] += iw * vj[d].x;
                                    nis_i[d] += iw * vj[d].y;
                                }
                                // Control variate: subtract merge group's surrogate at tok_j
                                int g = grp_blk_map[b];
                                double wg = g_w_per_tok[g];
                                z_cv += (wj - wg) / (pj * (double)S);
                                for (int d = 0; d < 32; d++) {
                                    ncv_r[d] += (wj * vj[d].x - wg * g_vr[g][d]) / (pj * (double)S);
                                    ncv_i[d] += (wj * vj[d].y - wg * g_vi[g][d]) / (pj * (double)S);
                                }
                            }
                            // Clue 1 raw IS metrics + exact influence variance s^2
                            if (ki == 0) {
                                int mi_is = (si == 0) ? 5 : 6;
                                double yis_r[32], yis_i[32], e2 = 0.0;
                                for (int d = 0; d < 32; d++) {
                                    yis_r[d] = nis_r[d] / z_is; yis_i[d] = nis_i[d] / z_is;
                                    double dr = yis_r[d] - yex_r[d], di = yis_i[d] - yex_i[d];
                                    e2 += dr * dr + di * di;
                                }
                                double sum_n2 = 0.0, mean_r[32] = {0}, mean_i[32] = {0};
                                for (int j = 0; j < S; j++) {
                                    const VC *vj = Vh + (size_t)s_idx[j] * 32;
                                    double fac = s_w[j] / ((double)S * s_pi[j] * z_is);
                                    for (int d = 0; d < 32; d++) {
                                        psi_r[j][d] = fac * (vj[d].x - yis_r[d]);
                                        psi_i[j][d] = fac * (vj[d].y - yis_i[d]);
                                        sum_n2 += psi_r[j][d] * psi_r[j][d] + psi_i[j][d] * psi_i[j][d];
                                        mean_r[d] += psi_r[j][d]; mean_i[d] += psi_i[j][d];
                                    }
                                }
                                double tot_n2 = 0.0;
                                for (int d = 0; d < 32; d++) tot_n2 += mean_r[d] * mean_r[d] + mean_i[d] * mean_i[d];
                                double s2 = ((double)S * sum_n2 - tot_n2) / (double)(S - 1);
                                hstats[hi][mi_is].rel_l2_sum += sqrt(e2) / yex_norm;
                                hstats[hi][mi_is].mean_s2_sum += sqrt(s2 > 0 ? s2 : 0) / yex_norm;
                                hstats[hi][mi_is].n_q++;
                            }
                            // Clue 1+2 Control Variate hybrid (S=32 for k4 and k8)
                            if (si == 0) {
                                int mi_cv = (ki == 0) ? 7 : 8;
                                if (z_cv <= 1e-12) z_cv = z_hat;
                                double e2 = 0.0;
                                for (int d = 0; d < 32; d++) {
                                    double dr = ncv_r[d] / z_cv - yex_r[d], di = ncv_i[d] / z_cv - yex_i[d];
                                    e2 += dr * dr + di * di;
                                }
                                hstats[hi][mi_cv].rel_l2_sum += sqrt(e2) / yex_norm;
                                hstats[hi][mi_cv].n_q++;
                            }
                        }
                    }
                }
            }
        }
    }

    // Print head-by-head and overall summary!
    printf("\n--- HEAD-LEVEL RELATIVE L2 ERROR vs EXACT 8KB ATTENTION (%d files x 192 queries = %d queries/head) ---\n",
           n_eval_files, n_eval_files * 192);
    printf("%-6s %-9s %-9s %-9s %-9s %-9s %-9s %-9s %-9s %-9s | C2_k4: popV jenV pinV maxKLerr meanLogGap meanGrps\n",
           "Head", "win1024", "top4", "top8", "C2_mrg4", "C2_mrg8", "C1_IS32", "C1_IS64", "C12_CV4", "C12_CV8");
    double tot_rel[NM] = {0};
    long long tot_popV = 0, tot_jenV = 0, tot_pinV = 0;
    double max_kl_all = 0.0;
    for (int hi = 0; hi < 6; hi++) {
        printf("%-6s", hnames[hi]);
        for (int mi = 0; mi < NM; mi++) {
            double v = hstats[hi][mi].n_q ? (hstats[hi][mi].rel_l2_sum / hstats[hi][mi].n_q) : 0.0;
            tot_rel[mi] += v;
            printf("  %7.4f ", v);
        }
        MethodStat *c2 = &hstats[hi][3];
        tot_popV += c2->pop_viol; tot_jenV += c2->jensen_viol; tot_pinV += c2->pinsker_viol;
        if (c2->kl_id_err_max > max_kl_all) max_kl_all = c2->kl_id_err_max;
        printf("|   %lld    %lld    %lld  %.2e    %.4f    %.2f\n",
               c2->pop_viol, c2->jensen_viol, c2->pinsker_viol,
               c2->kl_id_err_max, c2->jensen_gap_sum / c2->n_q, c2->groups_sum / c2->n_q);
        if (csv) {
            for (int mi = 0; mi < NM; mi++) {
                MethodStat *st = &hstats[hi][mi];
                fprintf(csv, "head,%s_%s,%s,%.7f,%.7f,%.3e,%lld,%lld,%lld,%.4f,%.4f\n",
                        split, hnames[hi], mnames[mi],
                        st->n_q ? st->rel_l2_sum / st->n_q : 0.0,
                        st->n_q ? st->jensen_gap_sum / st->n_q : 0.0,
                        st->kl_id_err_max, st->pop_viol, st->jensen_viol, st->pinsker_viol,
                        st->n_q ? st->pinsker_sum / st->n_q : 0.0,
                        st->n_q ? st->mean_s2_sum / st->n_q : 0.0);
            }
        }
    }
    printf("MEAN  ");
    for (int mi = 0; mi < NM; mi++) printf("  %7.4f ", tot_rel[mi] / 6.0);
    printf("|   %lld    %lld    %lld  %.2e\n", tot_popV, tot_jenV, tot_pinV, max_kl_all);

    free(G_hist); free(Q_hist); free(K_hist); free(V_hist);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "Usage: far_attn_bench CKPT val|test [out_csv]\n"); return 1; }
    const char *ckpt = argv[1], *split = argv[2];
    const char *csv_path = argc > 3 ? argv[3] : NULL;
    ByteData bd = open_split(split);

    const uint8_t *files[MAX_FILES];
    int nf = 0;
    for (size_t off = 0; off < bd.len && nf < MAX_FILES; ) {
        size_t end = off;
        while (end < bd.len && bd.data[end] != 0) end++;
        if (end - off >= N_SEQ + 1) files[nf++] = bd.data + off;
        off = end + 1;
    }
    assert(nf >= 4);

    init_driver();
    Model m; from_ckpt(&m, ckpt);
    float *p = malloc(m.n_params * sizeof(float));
    assert(p);
    CU_CHK(G.cuMemcpyDtoH(p, m.p, m.n_params * sizeof(float)));

    FILE *csv = csv_path ? fopen(csv_path, "w") : NULL;
    if (csv) fprintf(csv, "suite,target,method,m1,m2,m3,c1,c2,c3,extra1,extra2\n");

    run_part1_oracle(&m, files, nf, split, csv);
    run_part2_clues(&m, p, files, nf, split, csv);

    if (csv) fclose(csv);
    free(p);
    model_free(&m);
    data_close(&bd);
    return 0;
}
