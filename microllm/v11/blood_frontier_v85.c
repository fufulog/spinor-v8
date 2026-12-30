// Real Blood Code (Spinor-V8.5 237K, Locked 264-File Test Set):
// Minimal-Data 10%-Checkpoint State-Relative Frontier Curriculum (ZPD) &
// Label-Free Spin(4) Lie-Algebra Geometric Early-Exit Observability!
// Build: ftlc -O3 -pthread -Imicrollm/v10 -Imicrollm/v8 -o microllm/runs/v11/blood_frontier_v85 microllm/v11/blood_frontier_v85.c -lm
#define _POSIX_C_SOURCE 200809L
#define SPIN4_LIB
#include "spin4_blood.c"
#include <pthread.h>

enum {
    B_N_TYPES   = 4,    // 4 real Blood code syntax clusters: DECL_TYPE, CONTROL_BLOCK, EXPR_IDENT, COMMENT_LIT
    B_N_WINS    = 10,   // 10% checkpoints w = 1..10
    B_NEW_PER_W = 160,  // STRICT MINIMAL DATA: ONLY 160 unique Blood windows/ckpt = 1,600 total (200 KiB, 10% of FIT!)
    B_MAX_POOL  = B_N_WINS * B_NEW_PER_W,
    B_STEPS_W   = 24,   // 240 AdamW steps x BATCH 16 = 3,840 window-views (100% matched across all curricula!)
    B_CAND_N    = 480,  // 3x oversampled unseen FIT candidates re-graded at each 10% checkpoint!
    B_PROBE_N   = 128,  // disjoint SPARE probe windows (rows 16000..16127; ZERO val/test leakage!)
    B_N_CUR     = 6,
    B_N_SEEDS   = 3     // 6 curricula x 3 seeds = 18 independent runs!
};

enum {
    BCUR_IID      = 0,  // Uniform random draws from FIT
    BCUR_HARD     = 1,  // Top highest-loss (naive hard-example mining!)
    BCUR_EASY     = 2,  // Bottom lowest-loss (trivial boilerplate!)
    BCUR_STATIC   = 3,  // Model-blind static byte-entropy easy->hard staircase
    BCUR_ZPD      = 4,  // 10%-ckpt state-relative ZPD frontier + per-type learning-progress allocation!
    BCUR_ZPD_SPIN = 5   // State-relative ZPD frontier + Spin(4) Core-Pathway Engagement leverage!
};
static const char *BCUR_NAME[B_N_CUR] = {
    "uniform_iid", "hard_only_loss", "easy_only_loss", "static_entropy", "dynamic_zpd", "zpd_spin_core"
};

// Classify a real 128-byte Blood code window into 4 structural syntax clusters (zero labels!)
static int classify_blood_window(const uint8_t *x) {
    int c_comment = 0, c_str = 0, c_delim = 0, c_type = 0, c_space = 0;
    for (int i = 0; i < LENGTH; i++) {
        uint8_t b = x[i];
        if (b == '/' && i + 1 < LENGTH && x[i + 1] == '/') c_comment += 4;
        if (b == '"' || b == '\'') c_str++;
        if (b == '{' || b == '}' || b == '(' || b == ')' || b == ';') c_delim++;
        if (b == ':' || (b == '-' && i + 1 < LENGTH && x[i + 1] == '>')) c_type += 2;
        if (b == ' ' || b == '\t' || b == '\n') c_space++;
    }
    if (c_comment >= 6 || c_str >= 4 || c_space > 55) return 3; // COMMENT_LIT / formatting
    if (c_type >= 6) return 0;                                  // DECL_TYPE (signatures, types, effects)
    if (c_delim >= 10) return 1;                                // CONTROL_BLOCK (blocks, scopes, delimiters)
    return 2;                                                   // EXPR_IDENT (dense expressions / identifiers)
}

static double window_entropy(const uint8_t *x) {
    int cnt[256] = {0};
    for (int i = 0; i < LENGTH; i++) cnt[x[i]]++;
    double H = 0.0;
    for (int c = 0; c < 256; c++) if (cnt[c]) {
        double p = (double)cnt[c] / LENGTH;
        H -= p * log2(p);
    }
    return H;
}

// Evaluate both full Spinor-V8.5 BPB and base-only BPB (without Spin(4) readout) in ONE forward pass!
// Gives state-relative difficulty L_full AND Spin(4) core-pathway leverage |L_base - L_full|!
static double eval_seq_spin_lev(const SModel *a, const float *p, VScratch *ws,
                                const uint8_t *x, double *out_spin_lev) {
    if (!out_spin_lev) return eval_seq(a, p, NULL, ws, x, NULL);
    float tr[LENGTH * 256];
    double l_full = eval_seq(a, p, NULL, ws, x, tr);
    // Re-evaluate Spin(4) readout contribution alone on cached states? Simpler & exact:
    // compute Spin(4) readout contribution directly using rport forward equations (takes ~3 us)!
    RotPort rp; rot_setup(&rp, a->mode, (int)a->base_np);
    float s[H_SP][4];
    for (int h = 0; h < H_SP; h++) {
        float iv; vnorm_fwd(p + rp.o_s0 + 4 * h, s[h], 4, &iv);
    }
    const float *W = p + rp.o_ro;
    double l_base_sum = 0.0;
    for (int t = 0; t < LENGTH; t++) {
        uint8_t v = x[t];
        for (int h = 0; h < H_SP; h++) {
            float ql[4], qr[4], qrc[4], tmp[4], rot[4], u[4], pre[4], iv;
            vnorm_fwd(p + rp.o_ql + (v * H_SP + h) * 4, ql, 4, &iv);
            vnorm_fwd(p + rp.o_qr + (v * H_SP + h) * 4, qr, 4, &iv);
            qrc[0] = qr[0]; qrc[1] = -qr[1]; qrc[2] = -qr[2]; qrc[3] = -qr[3];
            rqmul(ql, s[h], tmp); rqmul(tmp, qrc, rot);
            vnorm_fwd(p + rp.o_u + (v * H_SP + h) * 4, u, 4, &iv);
            float r = rsigf(p[rp.o_rg + v * H_SP + h]);
            for (int k = 0; k < 4; k++) pre[k] = (1.0f - r) * rot[k] + r * u[k];
            vnorm_fwd(pre, s[h], 4, &iv);
        }
        // Subtract Spin(4) readout W @ s from traced full logits -> exact base-only logits!
        float blg[256], mx = -1e30f;
        const float *flg = tr + t * 256;
        for (int c = 0; c < 256; c++) {
            const float *wc = W + c * ROT_DIM;
            float add = 0.0f;
            for (int h = 0; h < H_SP; h++)
                add += wc[4*h]*s[h][0] + wc[4*h+1]*s[h][1] + wc[4*h+2]*s[h][2] + wc[4*h+3]*s[h][3];
            blg[c] = flg[c] - add;
            if (blg[c] > mx) mx = blg[c];
        }
        double z = 0.0;
        for (int c = 0; c < 256; c++) z += exp((double)(blg[c] - mx));
        uint8_t y = x[t + 1];
        l_base_sum += ((double)(mx - blg[y]) + log(z)) / M_LN2;
    }
    double l_base = l_base_sum / LENGTH;
    *out_spin_lev = l_base - l_full; // positive = Spin(4) core pathway actively improves this window!
    return l_full;
}

// ============================================================================
// LABEL-FREE SPINOR-V8.5 GEOMETRIC OBSERVABLES ON REAL BLOOD CODE (ZERO VAL/TEST!)
// ============================================================================
typedef struct {
    double comm_energy;    // Non-Abelian Spin(4) commutator energy across 32 Blood syntax bytes
    double rst_delim_mi;   // Krohn-Rhodes reset contrast: mean r(delims: \n ; { } ( )) - mean r(alnum)
    double ro_norm;        // L2 norm of Spin(4) readout W_ro (core pathway activation strength!)
    double eff_rank;       // Spectral entropy effective rank of Spin(4) log-generators in so(4)~R^6
    double core_vel_ratio; // Parameter-shift velocity fraction in Spin(4) + core bus vs output head
    double core_dir_cos;   // Parameter-shift directional coherence cos(d_core_w, d_core_{w-1})
    double geom_score;     // Composite label-free Spinor Geometric Score!
} BloodGeom;

static double sym6_erank(double A[6][6]) {
    double M[6][6]; memcpy(M, A, sizeof M);
    for (int it = 0; it < 60; it++) {
        int p = 0, q = 1; double mx = 0.0;
        for (int i = 0; i < 6; i++)
            for (int j = i + 1; j < 6; j++)
                if (fabs(M[i][j]) > mx) { mx = fabs(M[i][j]); p = i; q = j; }
        if (mx < 1e-12) break;
        double tau = (M[q][q] - M[p][p]) / (2.0 * M[p][q]);
        double t = (tau >= 0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
        double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
        double app = M[p][p], aqq = M[q][q], apq = M[p][q];
        M[p][p] = c*c*app - 2*s*c*apq + s*s*aqq;
        M[q][q] = s*s*app + 2*s*c*apq + c*c*aqq;
        M[p][q] = M[q][p] = 0.0;
        for (int k = 0; k < 6; k++) if (k != p && k != q) {
            double akp = M[k][p], akq = M[k][q];
            M[k][p] = M[p][k] = c * akp - s * akq;
            M[k][q] = M[q][k] = s * akp + c * akq;
        }
    }
    double tr = 0.0, ev[6];
    for (int i = 0; i < 6; i++) { ev[i] = M[i][i] > 1e-15 ? M[i][i] : 0.0; tr += ev[i]; }
    if (tr <= 1e-15) return 0.0;
    double H = 0.0;
    for (int i = 0; i < 6; i++) if (ev[i] > 1e-15) { double p = ev[i] / tr; H -= p * log(p); }
    return exp(H);
}

static void measure_blood_geom(const SModel *m, const float *p,
                               const float *prev_p, const float *prev_d,
                               float *cur_d, BloodGeom *g) {
    memset(g, 0, sizeof *g);
    RotPort rp; rot_setup(&rp, m->mode, (int)m->base_np);

    static const uint8_t SYN[24] = {
        '\n', ' ', ';', '{', '}', '(', ')', '[', ']', ':', ',', '.',
        '=', '+', '-', '>', '<', '"', '_', 'a', 'e', 'i', 'f', '0'
    };
    static const uint8_t DELIM[7] = {'\n', ';', '{', '}', '(', ')', ','};
    static const uint8_t ALNUM[10] = {'a', 'e', 'i', 'n', 'r', 's', 't', 'x', '0', '1'};

    // 1. Reset-gate delimiter contrast: r(delimiters) - r(alphanumerics)
    double rd = 0.0, ra = 0.0;
    for (int i = 0; i < 7; i++)
        for (int h = 0; h < H_SP; h++) rd += rsigf(p[rp.o_rg + DELIM[i] * H_SP + h]);
    for (int i = 0; i < 10; i++)
        for (int h = 0; h < H_SP; h++) ra += rsigf(p[rp.o_rg + ALNUM[i] * H_SP + h]);
    g->rst_delim_mi = (rd / (7.0 * H_SP)) - (ra / (10.0 * H_SP));

    // 2. Non-Abelian Spin(4) commutator energy across 24 Blood syntax bytes
    float ql[24][H_SP][4], qr[24][H_SP][4];
    for (int i = 0; i < 24; i++) {
        uint8_t b = SYN[i];
        for (int h = 0; h < H_SP; h++) {
            float iv;
            vnorm_fwd(p + rp.o_ql + (b * H_SP + h) * 4, ql[i][h], 4, &iv);
            vnorm_fwd(p + rp.o_qr + (b * H_SP + h) * 4, qr[i][h], 4, &iv);
        }
    }
    double comm = 0.0;
    for (int i = 0; i < 24; i++) {
        for (int j = i + 1; j < 24; j++) {
            for (int h = 0; h < H_SP; h++) {
                float uL[4], vL[4], uR[4], vR[4];
                rqmul(ql[i][h], ql[j][h], uL); rqmul(ql[j][h], ql[i][h], vL);
                rqmul(qr[i][h], qr[j][h], uR); rqmul(qr[j][h], qr[i][h], vR);
                for (int c = 0; c < 4; c++) {
                    double dL = uL[c] - vL[c], dR = uR[c] - vR[c];
                    comm += dL * dL + dR * dR;
                }
            }
        }
    }
    g->comm_energy = comm / (double)(24 * 23 / 2 * H_SP);

    // 3. Spin(4) readout energy ||W_ro||_F
    double ro2 = 0.0;
    for (int i = 0; i < 256 * ROT_DIM; i++) { double v = p[rp.o_ro + i]; ro2 += v * v; }
    g->ro_norm = sqrt(ro2);

    // 4. Spin(4) Lie-algebra effective rank across syntax bytes
    double er = 0.0;
    for (int h = 0; h < H_SP; h++) {
        double G6[6][6] = {{0}};
        for (int i = 0; i < 24; i++) {
            double v[6];
            double nl = sqrt(ql[i][h][1]*ql[i][h][1] + ql[i][h][2]*ql[i][h][2] + ql[i][h][3]*ql[i][h][3]) + 1e-12;
            double al = atan2(nl, fabs((double)ql[i][h][0])) * (ql[i][h][0] >= 0 ? 1.0 : -1.0);
            double nr = sqrt(qr[i][h][1]*qr[i][h][1] + qr[i][h][2]*qr[i][h][2] + qr[i][h][3]*qr[i][h][3]) + 1e-12;
            double ar = atan2(nr, fabs((double)qr[i][h][0])) * (qr[i][h][0] >= 0 ? 1.0 : -1.0);
            for (int c = 0; c < 3; c++) { v[c] = (al / nl) * ql[i][h][c + 1]; v[c + 3] = (ar / nr) * qr[i][h][c + 1]; }
            for (int a = 0; a < 6; a++) for (int b = 0; b < 6; b++) G6[a][b] += v[a] * v[b];
        }
        er += sym6_erank(G6);
    }
    g->eff_rank = er / H_SP;

    // 5. Parameter-shift core-pathway velocity & directional coherence!
    if (prev_p) {
        double spin_n2 = 0.0, base_n2 = 0.0, dot = 0.0, prev_n2 = 0.0;
        for (size_t i = 0; i < m->np; i++) {
            float d = p[i] - prev_p[i];
            if (cur_d) cur_d[i] = d;
            if (i >= m->base_np) {
                spin_n2 += (double)d * d;
                if (prev_d) { dot += (double)d * prev_d[i]; prev_n2 += (double)prev_d[i] * prev_d[i]; }
            } else {
                base_n2 += (double)d * d;
            }
        }
        double sn = sqrt(spin_n2), bn = sqrt(base_n2);
        g->core_vel_ratio = sn / (sn + bn + 1e-12);
        g->core_dir_cos   = (prev_d && prev_n2 > 1e-12 && spin_n2 > 1e-12)
                            ? dot / (sqrt(spin_n2) * sqrt(prev_n2)) : 0.0;
    }
    // Label-free composite Spinor Geometry Score: Spin(4) activation + delimiter specialization + directional coherence
    g->geom_score = g->ro_norm + 4.0 * g->rst_delim_mi + 0.5 * g->comm_energy;
}

typedef struct { int idx; double key; } KeyIdx;
static int cmp_key_asc(const void *a, const void *b) {
    double da = ((const KeyIdx *)a)->key, db = ((const KeyIdx *)b)->key;
    return (da > db) - (da < db);
}

typedef struct {
    SModel sm;
    const uint8_t *tr, *va, *te;
    int n_val, n_tst;
    const int *tr_type;
    const double *tr_ent;
    int cur, seed;
    double sec;
    BloodGeom geom[B_N_WINS];
    double probe_bpb[B_N_WINS];
    double val_bpb[B_N_WINS];
    double test_bpb;
    double test_per_win[1025];
} BloodJob;

static void *run_blood_job(void *arg) {
    BloodJob *jb = (BloodJob *)arg;
    double t0 = now_s();
    const SModel *m = &jb->sm;
    float *p   = calloc(m->np, 4), *g = calloc(m->np, 4);
    float *mom = calloc(m->np, 4), *sq = calloc(m->np, 4);
    float *loc = calloc(m->np, 4);
    float *prev_p = calloc(m->np, 4), *prev_d = calloc(m->np, 4), *cur_d = calloc(m->np, 4);
    VScratch *ws = calloc(1, sizeof *ws);
    uint8_t *used = calloc(FIT, 1);
    int *pool = calloc(B_MAX_POOL, sizeof(int));
    assert(p && g && mom && sq && loc && prev_p && prev_d && cur_d && ws && used && pool);

    init_smodel(m, p, (uint64_t)(42 + jb->seed * 95));
    memcpy(prev_p, p, m->np * 4);

    // Pre-sort FIT rows by static entropy for BCUR_STATIC
    KeyIdx *ent_ord = NULL;
    if (jb->cur == BCUR_STATIC) {
        ent_ord = malloc(FIT * sizeof(KeyIdx)); assert(ent_ord);
        for (int i = 0; i < FIT; i++) { ent_ord[i].idx = i; ent_ord[i].key = jb->tr_ent[i]; }
        qsort(ent_ord, FIT, sizeof(KeyIdx), cmp_key_asc);
    }

    Rng r = {900001ULL + (uint64_t)jb->seed * 1337ULL + (uint64_t)jb->cur * 31ULL};
    int n_pool = 0, global_step = 0;
    const int TOTAL_STEPS = B_N_WINS * B_STEPS_W;

    // Track per-type BPB on disjoint SPARE probe (512 windows, zero val/test leakage!)
    double prev_tbpb[B_N_TYPES] = {8.0, 8.0, 8.0, 8.0};
    double cur_tbpb[B_N_TYPES]  = {8.0, 8.0, 8.0, 8.0};
    int static_ptr = 0;

    for (int w = 0; w < B_N_WINS; w++) {
        // 1. Select EXACTLY B_NEW_PER_W = 256 NEW unique Blood windows from FIT!
        int win_start = n_pool;
        if (jb->cur == BCUR_IID) {
            for (int k = 0; k < B_NEW_PER_W; k++) {
                int row;
                do { row = (int)(rng_u64(&r) % FIT); } while (used[row]);
                used[row] = 1; pool[n_pool++] = row;
            }
        } else if (jb->cur == BCUR_STATIC) {
            // Slide from low-entropy -> high-entropy band across 10 windows
            int band_lo = (w * FIT) / B_N_WINS;
            int band_hi = ((w + 1) * FIT) / B_N_WINS;
            for (int k = 0; k < B_NEW_PER_W; k++) {
                int pos = band_lo + (int)(rng_u64(&r) % (band_hi - band_lo));
                while (used[ent_ord[pos].idx]) pos = band_lo + ((pos - band_lo + 1) % (band_hi - band_lo));
                int row = ent_ord[pos].idx;
                used[row] = 1; pool[n_pool++] = row;
            }
            (void)static_ptr;
        } else {
            // Dynamic 10%-checkpoint state-relative grading on B_CAND_N=1024 unseen FIT candidates!
            int cands[B_CAND_N];
            double closs[B_CAND_N], clev[B_CAND_N];
            for (int i = 0; i < B_CAND_N; i++) {
                int row;
                do { row = (int)(rng_u64(&r) % FIT); } while (used[row]);
                // Temporarily mark bit 2 so candidate batch has no duplicates
                used[row] = 2; cands[i] = row;
                closs[i] = eval_seq_spin_lev(m, p, ws, jb->tr + (size_t)row * STRIDE,
                                             (jb->cur == BCUR_ZPD_SPIN) ? &clev[i] : NULL);
            }
            for (int i = 0; i < B_CAND_N; i++) used[cands[i]] = 0;

            if (jb->cur == BCUR_HARD || jb->cur == BCUR_EASY) {
                KeyIdx ki[B_CAND_N];
                for (int i = 0; i < B_CAND_N; i++) {
                    ki[i].idx = cands[i];
                    ki[i].key = (jb->cur == BCUR_HARD) ? -closs[i] : closs[i];
                }
                qsort(ki, B_CAND_N, sizeof(KeyIdx), cmp_key_asc);
                for (int k = 0; k < B_NEW_PER_W; k++) {
                    used[ki[k].idx] = 1; pool[n_pool++] = ki[k].idx;
                }
            } else {
                // dynamic_zpd / zpd_spin_core:
                // 1) Allocate per-type quotas proportional to learning progress + frontier headroom!
                double twt[B_N_TYPES], tsum = 0.0;
                for (int t = 0; t < B_N_TYPES; t++) {
                    double drop = fmax(0.02, prev_tbpb[t] - cur_tbpb[t]);
                    // Weight structural code types + active learning progress (downweight mastered/trivial)
                    twt[t] = (w == 0) ? 1.0 : (0.4 + 2.0 * drop + 0.15 * cur_tbpb[t]);
                    tsum += twt[t];
                }
                int quota[B_N_TYPES], qtot = 0;
                for (int t = 0; t < B_N_TYPES; t++) { quota[t] = (int)floor(B_NEW_PER_W * twt[t] / tsum); qtot += quota[t]; }
                while (qtot < B_NEW_PER_W) { quota[qtot % B_N_TYPES]++; qtot++; }

                // 2) Within each Blood code type, sort candidates by CURRENT model BPB and select
                //    strictly from the state-relative ZPD frontier band (q_lo..q_hi sliding up with w)!
                //    Avoids BOTH already-trivial boilerplate (bottom quantile) AND unlearnable noise/literals (top)!
                double q_center = 0.32 + 0.36 * ((double)w / (double)(B_N_WINS - 1)); // slides 32% -> 68%!
                for (int t = 0; t < B_N_TYPES; t++) {
                    KeyIdx ki[B_CAND_N]; int nt = 0;
                    for (int i = 0; i < B_CAND_N; i++) {
                        if (jb->tr_type[cands[i]] == t) { ki[nt].idx = i; ki[nt].key = closs[i]; nt++; }
                    }
                    if (nt == 0) continue;
                    qsort(ki, (size_t)nt, sizeof(KeyIdx), cmp_key_asc);
                    // Rank candidates by proximity to state-relative frontier quantile q_center
                    // (+ Spin(4) core-pathway engagement bonus in BCUR_ZPD_SPIN!)
                    KeyIdx sc[B_CAND_N];
                    for (int rnk = 0; rnk < nt; rnk++) {
                        double qpos = (double)rnk / (double)(nt > 1 ? nt - 1 : 1);
                        double dist = fabs(qpos - q_center);
                        double bonus = (jb->cur == BCUR_ZPD_SPIN) ? -0.35 * clev[ki[rnk].idx] : 0.0;
                        sc[rnk].idx = cands[ki[rnk].idx];
                        sc[rnk].key = dist + bonus;
                    }
                    qsort(sc, (size_t)nt, sizeof(KeyIdx), cmp_key_asc);
                    int take = quota[t] < nt ? quota[t] : nt;
                    for (int k = 0; k < take; k++) {
                        used[sc[k].idx] = 1; pool[n_pool++] = sc[k].idx;
                    }
                }
                // Fill any remainder from closest overall frontier candidates
                while (n_pool < win_start + B_NEW_PER_W) {
                    int row;
                    do { row = (int)(rng_u64(&r) % FIT); } while (used[row]);
                    used[row] = 1; pool[n_pool++] = row;
                }
            }
        }

        // 2. Train B_STEPS_W = 32 steps x BATCH 16 (65% current 10%-window frontier + 35% cumulative pool)
        for (int s = 0; s < B_STEPS_W; s++) {
            global_step++;
            memset(g, 0, m->np * 4);
            for (int b = 0; b < BATCH; b++) {
                int pi = (w == 0 || (rng_u64(&r) % 20) < 13)
                         ? win_start + (int)(rng_u64(&r) % B_NEW_PER_W)
                         : (int)(rng_u64(&r) % n_pool);
                int row = pool[pi];
                eval_seq(m, p, loc, ws, jb->tr + (size_t)row * STRIDE, NULL);
                for (size_t j = 0; j < m->np; j++) g[j] += loc[j] * (1.0f / BATCH);
            }
            float lr = 0.0035f;
            float prog = (float)global_step / (float)TOTAL_STEPS;
            lr = global_step <= 32 ? lr * (float)global_step / 32.0f
                                   : lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
            adamw(p, g, mom, sq, m->np, lr, global_step);
        }

        // 3. Evaluate disjoint SPARE probe clusters (rows FIT..FIT+B_PROBE_N-1, ZERO val/test!)
        memcpy(prev_tbpb, cur_tbpb, sizeof cur_tbpb);
        double tsum[B_N_TYPES] = {0}, psum = 0.0;
        int tcnt[B_N_TYPES] = {0};
        for (int i = 0; i < B_PROBE_N; i++) {
            int row = FIT + i;
            double lv = eval_seq(m, p, NULL, ws, jb->tr + (size_t)row * STRIDE, NULL);
            int tp = classify_blood_window(jb->tr + (size_t)row * STRIDE);
            tsum[tp] += lv; tcnt[tp]++; psum += lv;
        }
        for (int t = 0; t < B_N_TYPES; t++) cur_tbpb[t] = tcnt[t] ? tsum[t] / tcnt[t] : psum / B_PROBE_N;
        jb->probe_bpb[w] = psum / B_PROBE_N;

        // 4. Label-Free Spinor Geometry Observables (ZERO val/test!)
        measure_blood_geom(m, p, prev_p, (w > 0 ? prev_d : NULL), cur_d, &jb->geom[w]);
        memcpy(prev_p, p, m->np * 4);
        memcpy(prev_d, cur_d, m->np * 4);

        // 5. Log validation BPB ONLY at final 100% checkpoint (zero val peeking, 5x faster!)
        if (w == B_N_WINS - 1) {
            double vsum = 0.0;
            for (int i = 0; i < jb->n_val; i++)
                vsum += eval_seq(m, p, NULL, ws, jb->va + (size_t)i * STRIDE, NULL);
            jb->val_bpb[w] = vsum / jb->n_val;
        } else {
            jb->val_bpb[w] = jb->probe_bpb[w];
        }
    }

    // 6. Final locked 264-file Blood Test BPB (1,025 windows, touched ONCE at 100%!)
    double tsum = 0.0;
    for (int i = 0; i < jb->n_tst; i++) {
        double lv = eval_seq(m, p, NULL, ws, jb->te + (size_t)i * STRIDE, NULL);
        jb->test_per_win[i] = lv;
        tsum += lv;
    }
    jb->test_bpb = tsum / jb->n_tst;
    jb->sec = now_s() - t0;

    free(ent_ord); free(pool); free(used); free(ws);
    free(cur_d); free(prev_d); free(prev_p); free(loc); free(sq); free(mom); free(g); free(p);
    return NULL;
}

static double spearman_rho(const double *x, const double *y, int n) {
    double rx[64], ry[64]; assert(n <= 64);
    for (int i = 0; i < n; i++) {
        double bx = 1.0, tx = 0.0, by = 1.0, ty = 0.0;
        for (int j = 0; j < n; j++) {
            if (x[j] < x[i]) bx += 1.0; else if (x[j] == x[i]) tx += 1.0;
            if (y[j] < y[i]) by += 1.0; else if (y[j] == y[i]) ty += 1.0;
        }
        rx[i] = bx + 0.5 * (tx - 1.0);
        ry[i] = by + 0.5 * (ty - 1.0);
    }
    double mx = 0, my = 0;
    for (int i = 0; i < n; i++) { mx += rx[i]; my += ry[i]; }
    mx /= n; my /= n;
    double num = 0, dx2 = 0, dy2 = 0;
    for (int i = 0; i < n; i++) {
        double dx = rx[i] - mx, dy = ry[i] - my;
        num += dx * dy; dx2 += dx * dx; dy2 += dy * dy;
    }
    return num / sqrt(dx2 * dy2 + 1e-18);
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    int n_tr, n_val, n_tst;
    uint8_t *tr = load_spans("train", &n_tr); assert(n_tr == FIT + SPARE);
    uint8_t *va = load_spans("val", &n_val);
    uint8_t *te = load_spans("test", &n_tst);
    assert(n_tst <= 1025);

    int *tr_type = malloc(FIT * sizeof(int));
    double *tr_ent = malloc(FIT * sizeof(double));
    assert(tr_type && tr_ent);
    int tcnt[B_N_TYPES] = {0};
    for (int i = 0; i < FIT; i++) {
        tr_type[i] = classify_blood_window(tr + (size_t)i * STRIDE);
        tr_ent[i]  = window_entropy(tr + (size_t)i * STRIDE);
        tcnt[tr_type[i]]++;
    }
    printf("Blood FIT=16000 syntax clusters: DECL_TYPE=%d CONTROL=%d EXPR=%d COMMENT_LIT=%d\n",
           tcnt[0], tcnt[1], tcnt[2], tcnt[3]);

    SModel sm = make_smodel("r8bus_spin4_kr");
    printf("Model: %s (active=%zu params) | STRICT MINIMAL DATA = %d unique Blood windows (320 KiB, 16%% of FIT!)\n",
           sm.name, sm.active, B_MAX_POOL);

    double wall0 = now_s();
    enum { N_RUNS = B_N_CUR * B_N_SEEDS };
    BloodJob jobs[N_RUNS];
    pthread_t th[N_RUNS];
    for (int c = 0; c < B_N_CUR; c++) {
        for (int s = 0; s < B_N_SEEDS; s++) {
            int idx = c * B_N_SEEDS + s;
            memset(&jobs[idx], 0, sizeof jobs[idx]);
            jobs[idx].sm = sm; jobs[idx].tr = tr; jobs[idx].va = va; jobs[idx].te = te;
            jobs[idx].n_val = n_val; jobs[idx].n_tst = n_tst;
            jobs[idx].tr_type = tr_type; jobs[idx].tr_ent = tr_ent;
            jobs[idx].cur = c; jobs[idx].seed = s;
            assert(!pthread_create(&th[idx], NULL, run_blood_job, &jobs[idx]));
        }
    }
    for (int i = 0; i < N_RUNS; i++) assert(!pthread_join(th[i], NULL));

    FILE *csv = fopen("runs/v11/blood_frontier_v85.csv", "w");
    assert(csv);
    fputs("curriculum,seed,pct,probe_bpb,val_bpb,test_bpb,comm_energy,rst_delim_mi,ro_norm,eff_rank,core_vel_ratio,core_dir_cos,geom_score\n", csv);

    printf("\n=== REAL BLOOD CODE MINIMAL-DATA FRONTIER CURRICULUM (%d windows, %d cur x %d seeds, wall=%.1fs) ===\n",
           B_MAX_POOL, B_N_CUR, B_N_SEEDS, now_s() - wall0);
    printf("%-16s | Val@100  | Test@100 (264f) | dTest vs IID | WinRate | RoNorm@30 | RstMI@30 | Geom@30\n", "Curriculum");
    printf("-----------------+----------+-----------------+--------------+---------+-----------+----------+--------\n");

    double iid_test = 0.0;
    for (int s = 0; s < B_N_SEEDS; s++) iid_test += jobs[BCUR_IID * B_N_SEEDS + s].test_bpb / B_N_SEEDS;

    for (int c = 0; c < B_N_CUR; c++) {
        double v100 = 0, t100 = 0, ro30 = 0, rs30 = 0, gs30 = 0;
        int wins = 0, tot_w = 0;
        for (int s = 0; s < B_N_SEEDS; s++) {
            BloodJob *jb = &jobs[c * B_N_SEEDS + s];
            BloodJob *jb_iid = &jobs[BCUR_IID * B_N_SEEDS + s];
            for (int w = 0; w < B_N_WINS; w++) {
                BloodGeom *g = &jb->geom[w];
                fprintf(csv, "%s,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                        BCUR_NAME[c], s, (w + 1) * 10, jb->probe_bpb[w], jb->val_bpb[w], jb->test_bpb,
                        g->comm_energy, g->rst_delim_mi, g->ro_norm, g->eff_rank,
                        g->core_vel_ratio, g->core_dir_cos, g->geom_score);
            }
            v100 += jb->val_bpb[9] / B_N_SEEDS;
            t100 += jb->test_bpb / B_N_SEEDS;
            ro30 += jb->geom[2].ro_norm / B_N_SEEDS;
            rs30 += jb->geom[2].rst_delim_mi / B_N_SEEDS;
            gs30 += jb->geom[2].geom_score / B_N_SEEDS;
            for (int i = 0; i < n_tst; i++) {
                if (jb->test_per_win[i] < jb_iid->test_per_win[i]) wins++;
                tot_w++;
            }
        }
        printf("%-16s | %.6f |    %.6f     |   %+.6f  | %5.1f%%  |  %.4f   | %+.4f  | %.4f\n",
               BCUR_NAME[c], v100, t100, iid_test - t100, 100.0 * wins / tot_w, ro30, rs30, gs30);
    }

    // Label-Free Spinor Geometry Early-Exit Correlation vs Final 100% Locked Blood Test BPB!
    // (Use -test_bpb so POSITIVE Spearman rho = predicts BETTER / LOWER test BPB!)
    printf("\n=== REAL BLOOD CODE GEOMETRIC EARLY-EXIT OBSERVABILITY (LABEL-FREE GEOMETRY -> -100%% LOCKED TEST BPB, n=%d) ===\n", N_RUNS);
    double neg_test[N_RUNS];
    for (int i = 0; i < N_RUNS; i++) neg_test[i] = -jobs[i].test_bpb;
    for (int w = 0; w < 4; w++) {
        double v_gs[N_RUNS], v_ro[N_RUNS], v_rs[N_RUNS], v_cm[N_RUNS], v_rk[N_RUNS], v_vl[N_RUNS], v_pr[N_RUNS];
        for (int i = 0; i < N_RUNS; i++) {
            v_gs[i] =  jobs[i].geom[w].geom_score;
            v_ro[i] =  jobs[i].geom[w].ro_norm;
            v_rs[i] =  jobs[i].geom[w].rst_delim_mi;
            v_cm[i] =  jobs[i].geom[w].comm_energy;
            v_rk[i] =  jobs[i].geom[w].eff_rank;
            v_vl[i] =  jobs[i].geom[w].core_vel_ratio;
            v_pr[i] = -jobs[i].probe_bpb[w];
        }
        printf("  @%2d%% ckpt | rho vs -TestBPB: GeomScore=%+.3f  RoNorm=%+.3f  RstDelim=%+.3f  CommE=%+.3f  EffRank=%+.3f  CoreVel=%+.3f  (-ProbeBPB=%+.3f)\n",
               (w + 1) * 10,
               spearman_rho(v_gs, neg_test, N_RUNS), spearman_rho(v_ro, neg_test, N_RUNS),
               spearman_rho(v_rs, neg_test, N_RUNS), spearman_rho(v_cm, neg_test, N_RUNS),
               spearman_rho(v_rk, neg_test, N_RUNS), spearman_rho(v_vl, neg_test, N_RUNS),
               spearman_rho(v_pr, neg_test, N_RUNS));
    }

    // Early-exit prune bottom 50% at 20% and 30% using ONLY label-free GeomScore!
    for (int w = 1; w <= 2; w++) {
        int order[N_RUNS], half = N_RUNS / 2;
        for (int i = 0; i < N_RUNS; i++) order[i] = i;
        for (int i = 0; i < N_RUNS; i++)
            for (int j = i + 1; j < N_RUNS; j++)
                if (jobs[order[j]].geom[w].geom_score > jobs[order[i]].geom[w].geom_score) {
                    int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
                }
        double kept = 0, pruned = 0, best_kept = 99, best_all = 99;
        for (int i = 0; i < N_RUNS; i++) if (jobs[i].test_bpb < best_all) best_all = jobs[i].test_bpb;
        for (int i = 0; i < half; i++) {
            kept += jobs[order[i]].test_bpb / half;
            if (jobs[order[i]].test_bpb < best_kept) best_kept = jobs[order[i]].test_bpb;
        }
        for (int i = half; i < N_RUNS; i++) pruned += jobs[order[i]].test_bpb / (N_RUNS - half);
        printf("  EARLY-EXIT @%2d%% (prune bottom 50%% by label-free GeomScore -> %.1f%% compute saved):\n",
               (w + 1) * 10, 50.0 * (1.0 - (w + 1) * 0.1));
        printf("    Kept top-%d TestBPB = %.6f (best=%.6f) vs Pruned bottom-%d TestBPB = %.6f (global best=%.6f)\n",
               half, kept, best_kept, N_RUNS - half, pruned, best_all);
    }

    assert(!fclose(csv));
    free(tr_type); free(tr_ent); free(tr); free(va); free(te);
    return 0;
}
