// Weight-to-Math Surgery v2 (`surgery_graft.c`, Pure CPU, 16-thread):
// Live surgical replacement & token-output verification on trained Spinor-V7 checkpoints.
// Tests 5 concrete surgical hypotheses discovered by `surgery_canon.c`:
//   1. Dead-EMA Head Pruning (|ema_gain| < 0.05, < 0.08 [17/48], < 0.15, and ALL 48!)
//   2. Low-Rank SVD Compression of Complex Ridge A0 (rank 16, rank 12, rank 8, rank 0)
//   3. Pure-U(2) Unitary Projection of Ortho SL(2,C) Rotors (eta -> 0)
//   4. Dirac SU(2) Identity Surgery on L3-L4 (theta -> 0, exact identity rotation)
//   5. Zero-Param Analytical Suffix-Copy Bus Hot-Plug (A_copy + calibrated c(L) + causal nll_bma)
// Usage: surgery_graft CHECKPOINT val|test [out.csv] [loc_w=1024] [len=2048]
#include "spinor_cpu.h"
#include <pthread.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Exact Hermitian 32x32 Jacobi eigendecomposition of G = A^H A -> returns eigenvectors V and sigmas
// so we can reconstruct exact rank-r complex SVD: A_r = sum_{k<r} (A v_k) v_k^H !
static void lowrank_svd_cx32(float *Ar_f, float *Ai_f, int rank) {
    if (rank >= 32) return;
    if (rank <= 0) {
        memset(Ar_f, 0, 1024 * sizeof(float));
        memset(Ai_f, 0, 1024 * sizeof(float));
        return;
    }
    double Ar[32][32], Ai[32][32], Hr[32][32], Hi[32][32];
    for (int i = 0; i < 32; i++) for (int j = 0; j < 32; j++) {
        Ar[i][j] = Ar_f[i * 32 + j]; Ai[i][j] = Ai_f[i * 32 + j];
    }
    for (int i = 0; i < 32; i++) for (int j = 0; j < 32; j++) {
        double sr = 0, si = 0;
        for (int k = 0; k < 32; k++) {
            sr += Ar[k][i]*Ar[k][j] + Ai[k][i]*Ai[k][j];
            si += Ar[k][i]*Ai[k][j] - Ai[k][i]*Ar[k][j];
        }
        Hr[i][j] = sr; Hi[i][j] = si;
    }
    // 64x64 real symmetric embedding S and eigenvectors V
    static double S[64][64], V[64][64];
    for (int i = 0; i < 32; i++) for (int j = 0; j < 32; j++) {
        S[i][j] = Hr[i][j];    S[i][j+32] = -Hi[i][j];
        S[i+32][j] = Hi[i][j]; S[i+32][j+32] = Hr[i][j];
    }
    for (int i = 0; i < 64; i++) for (int j = 0; j < 64; j++) V[i][j] = (i == j) ? 1.0 : 0.0;
    for (int sw = 0; sw < 25; sw++) {
        double off = 0;
        for (int p = 0; p < 64; p++) for (int q = p + 1; q < 64; q++) off += S[p][q]*S[p][q];
        if (off < 1e-20) break;
        for (int p = 0; p < 64; p++) {
            for (int q = p + 1; q < 64; q++) {
                double apq = S[p][q];
                if (fabs(apq) < 1e-13) continue;
                double tau = (S[q][q] - S[p][p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                double app = S[p][p], aqq = S[q][q];
                S[p][p] = app - t * apq; S[q][q] = aqq + t * apq; S[p][q] = S[q][p] = 0.0;
                for (int r = 0; r < 64; r++) {
                    if (r != p && r != q) {
                        double arp = S[r][p], arq = S[r][q];
                        S[r][p] = S[p][r] = c * arp - s * arq;
                        S[r][q] = S[q][r] = s * arp + c * arq;
                    }
                    double vrp = V[r][p], vrq = V[r][q];
                    V[r][p] = c * vrp - s * vrq;
                    V[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }
    // Sort column indices by descending eigenvalue S[idx][idx]
    int ord[64];
    for (int i = 0; i < 64; i++) ord[i] = i;
    for (int i = 0; i < 64; i++) for (int j = i + 1; j < 64; j++)
        if (S[ord[j]][ord[j]] > S[ord[i]][ord[i]]) { int tmp = ord[i]; ord[i] = ord[j]; ord[j] = tmp; }

    // Extract top `rank` complex orthonormal right singular vectors via Gram-Schmidt on top real pairs
    double vr[32][32], vi[32][32];
    int got = 0;
    for (int idx = 0; idx < 64 && got < rank; idx++) {
        int col = ord[idx];
        double cr[32], ci[32];
        for (int k = 0; k < 32; k++) { cr[k] = V[k][col]; ci[k] = V[k + 32][col]; }
        // Complex Gram-Schmidt against already extracted complex eigenvectors
        for (int p = 0; p < got; p++) {
            double dr = 0, di = 0;
            for (int k = 0; k < 32; k++) {
                dr += vr[p][k]*cr[k] + vi[p][k]*ci[k];
                di += vr[p][k]*ci[k] - vi[p][k]*cr[k];
            }
            for (int k = 0; k < 32; k++) {
                cr[k] -= dr*vr[p][k] - di*vi[p][k];
                ci[k] -= dr*vi[p][k] + di*vr[p][k];
            }
        }
        double n2 = 0;
        for (int k = 0; k < 32; k++) n2 += cr[k]*cr[k] + ci[k]*ci[k];
        if (n2 < 1e-4) continue; // duplicate i*v pair from 64x64 embedding!
        double inv = 1.0 / sqrt(n2);
        for (int k = 0; k < 32; k++) { vr[got][k] = cr[k]*inv; vi[got][k] = ci[k]*inv; }
        got++;
    }
    // Reconstruct A_r = A * (sum_{p<got} v_p v_p^H)
    double Pr[32][32] = {{0}}, Pi[32][32] = {{0}};
    for (int p = 0; p < got; p++)
        for (int i = 0; i < 32; i++) for (int j = 0; j < 32; j++) {
            Pr[i][j] += vr[p][i]*vr[p][j] + vi[p][i]*vi[p][j];
            Pi[i][j] += vi[p][i]*vr[p][j] - vr[p][i]*vi[p][j];
        }
    for (int i = 0; i < 32; i++) for (int j = 0; j < 32; j++) {
        double sr = 0, si = 0;
        for (int k = 0; k < 32; k++) {
            sr += Ar[i][k]*Pr[k][j] - Ai[i][k]*Pi[k][j];
            si += Ar[i][k]*Pi[k][j] + Ai[i][k]*Pr[k][j];
        }
        Ar_f[i * 32 + j] = (float)sr;
        Ai_f[i * 32 + j] = (float)si;
    }
}

// Re-build rotors in pure-U(2) mode directly from checkpoint raw_arena!
static void apply_pure_u2_rotors(CModel *m) {
    const float *p = m->raw_arena;
    size_t c = 0;
    c += 2*(size_t)CVOC*CD + 2*(size_t)CNG*CNGD + 6*(size_t)CD*CNGD + 3 + 14 + 2*(CNL+1) + CD;
    for (int l = 0; l < CNL; l++) {
        c += 2*CD + 2*CD*8 + 4*CD + 8*CD*CD + CD;
        int HP = CH * 16;
        size_t rg = c; c += HP;
        size_t om = c; c += HP * 3;
        size_t et = c; c += HP * 3;
        c_build_rotors(p + et, p + om, p + rg, m->L[l].Rr, m->L[l].Ri, HP, 1);
        c += 2*CH*CD + CH + 2*CH*CEMA*CDH + CH*CEMA + 2*CH + CH*2*CDH + CH;
        if (l >= 1) c += 1;
        c += 2*CH + CH*CDH + 4*CH + 2*CH*CD + CH + 24 + 2*CD*4 + 4*CD + 6*CD + 6*CF*CD + CF;
    }
}

// Replace Dirac SU(2) mixing rotation angle theta -> 0 on layers l_lo..l_hi (exact identity rotation!)
static void apply_dirac_id(CModel *m, int l_lo, int l_hi) {
    const float *p = m->raw_arena;
    size_t c = 0;
    c += 2*(size_t)CVOC*CD + 2*(size_t)CNG*CNGD + 6*(size_t)CD*CNGD + 3 + 14 + 2*(CNL+1) + CD;
    for (int l = 0; l < CNL; l++) {
        c += 2*CD + 2*CD*8 + 4*CD + 8*CD*CD + CD;
        int HP = CH * 16;
        c += HP + HP*3 + HP*3 + 2*CH*CD + CH + 2*CH*CEMA*CDH + CH*CEMA + 2*CH + CH*2*CDH + CH;
        if (l >= 1) c += 1;
        c += 2*CH + CH*CDH + 4*CH + 2*CH*CD + CH;
        size_t dm = c; c += 12;
        size_t df = c; c += 12;
        if (l >= l_lo && l <= l_hi) {
            float pm[12], pf[12];
            memcpy(pm, p + dm, sizeof pm); memcpy(pf, p + df, sizeof pf);
            pm[4] = 0.0f; pf[4] = 0.0f;
            m->L[l].part[0].mix = c_dirac(pm);
            m->L[l].part[1].mix = c_dirac(pf);
        }
        c += 2*CD*4 + 4*CD + 6*CD + 6*CF*CD + CF;
    }
}

typedef struct {
    const CModel *m;
    const uint8_t **files;
    int nf, len, loc_w, tid, nthr;
    int record_ref;       // 1: store ref probs/argmax; 0: compare against ref
    int do_copy_bus;      // 1: also evaluate zero-param A_copy + causal nll_bma on live logits!
    float *ref_probs;     // [nf * len * 256] (only allocated for base!)
    uint8_t *ref_top1;    // [nf * len]
    double sum_bpb, sum_0_1k, sum_far, sum_kl, sum_copy_bpb, sum_copy_far;
    long long match_top1, tot_tok;
    double sum_copy_w;
} SurgArg;

// Calibrated reliability c(L) from blood_val.bin (strictly causal, zero trained params!)
static inline double copy_conf_val(int L) {
    if (L < 4) return 0.0;
    if (L == 4) return 0.674;
    if (L == 5) return 0.717;
    if (L == 6) return 0.783;
    if (L == 7) return 0.798;
    if (L < 12) return 0.812 + (L - 8) * (0.045 / 4.0);
    if (L < 16) return 0.857 + (L - 12) * (0.030 / 4.0);
    if (L < 24) return 0.887 + (L - 16) * (0.032 / 8.0);
    if (L < 32) return 0.919 + (L - 24) * (0.038 / 8.0);
    return 0.957;
}

static void *surg_worker(void *arg) {
    SurgArg *wa = (SurgArg *)arg;
    CState st;
    cstate_init(&st, wa->loc_w);
    float logits[CVOC];
    int *ht4 = wa->do_copy_bus ? (int *)malloc((1 << 16) * sizeof(int)) : NULL;

    for (int fi = wa->tid; fi < wa->nf; fi += wa->nthr) {
        cstate_reset(&st, wa->m, 1);
        const uint8_t *buf = wa->files[fi];
        if (ht4) memset(ht4, -1, (1 << 16) * sizeof(int));
        double sa = 0, s0 = 0, sf = 0, skl = 0, sc_a = 0, sc_f = 0;
        double log_bma_base = 0.0, log_bma_mix = 0.0; // exact causal BMA log-weights!

        for (int t = 0; t < wa->len; t++) {
            // Causal suffix lookup BEFORE observing buf[t+1]
            int best_L = 0, pred = -1;
            if (ht4 && t >= 3) {
                uint32_t h4 = ((uint32_t)buf[t-3] | ((uint32_t)buf[t-2]<<8) | ((uint32_t)buf[t-1]<<16) | ((uint32_t)buf[t]<<24));
                h4 = (h4 * 2654435761u) >> 16;
                int prev = ht4[h4 & 65535u];
                if (prev >= 3 && prev < t) {
                    int L = 0;
                    while (L < 32 && t - L >= 0 && prev - L >= 0 && buf[t - L] == buf[prev - L]) L++;
                    if (L >= 4) { best_L = L; pred = buf[prev + 1]; }
                }
                ht4[h4 & 65535u] = t;
            }

            c_step(wa->m, &st, buf[t], logits);
            float mx = logits[0]; int argm = 0;
            for (int v = 1; v < CVOC; v++) if (logits[v] > mx) { mx = logits[v]; argm = v; }
            double p[CVOC], sm = 0;
            for (int v = 0; v < CVOC; v++) { p[v] = exp((double)(logits[v] - mx)); sm += p[v]; }
            double invs = 1.0 / sm;
            for (int v = 0; v < CVOC; v++) p[v] *= invs;

            int y = buf[t + 1];
            double b = -log(p[y] + 1e-30) / M_LN2;
            sa += b;
            if (t < 1024) s0 += b;
            else sf += b;

            size_t roff = ((size_t)fi * wa->len + t);
            if (wa->record_ref) {
                wa->ref_top1[roff] = (uint8_t)argm;
                for (int v = 0; v < CVOC; v++) wa->ref_probs[roff * CVOC + v] = (float)p[v];
            } else {
                if (argm == wa->ref_top1[roff]) wa->match_top1++;
                const float *rp = wa->ref_probs + roff * CVOC;
                double kl = 0;
                for (int v = 0; v < CVOC; v++) {
                    double rpv = rp[v];
                    if (rpv > 1e-12) kl += rpv * log((rpv + 1e-30) / (p[v] + 1e-30));
                }
                skl += kl / M_LN2;
            }
            wa->tot_tok++;

            // Zero-param causal A_copy + causal nll_bma hot-plug test!
            if (wa->do_copy_bus) {
                // Candidate mixture p_mix = (1 - lam_L) * p_base + lam_L * q_copy (only when L>=6)
                double p_cand = p[y];
                if (best_L >= 6 && pred >= 0) {
                    double conf = copy_conf_val(best_L);
                    // Blend weight proportional to (conf - 0.65) capped at 0.35
                    double lam = fmin(0.35, fmax(0.0, (conf - 0.65) * 1.15));
                    double q_y = (y == pred) ? conf : ((1.0 - conf) / 255.0);
                    p_cand = (1.0 - lam) * p[y] + lam * q_y;
                }
                // Causal BMA weight w_t from past bytes 0..t-1 (50/50 prior -> <= 1 bit worst-case regret!)
                double m_bma = fmax(log_bma_base, log_bma_mix);
                double wb = exp(log_bma_base - m_bma), wm = exp(log_bma_mix - m_bma);
                double w_mix = wm / (wb + wm);
                double p_bma = (1.0 - w_mix) * p[y] + w_mix * p_cand;
                double bc = -log(p_bma + 1e-30) / M_LN2;
                sc_a += bc;
                if (t >= 1024) sc_f += bc;
                // Update exact causal BMA posteriors after observing y
                log_bma_base += log(p[y] + 1e-30);
                log_bma_mix  += log(p_cand + 1e-30);
                if (t == wa->len - 1) wa->sum_copy_w += w_mix;
            }
        }
        wa->sum_bpb += sa / wa->len;
        wa->sum_0_1k += s0 / 1024.0;
        wa->sum_far += (wa->len > 1024) ? (sf / (wa->len - 1024)) : 0.0;
        wa->sum_kl += skl / wa->len;
        wa->sum_copy_bpb += sc_a / wa->len;
        wa->sum_copy_far += (wa->len > 1024) ? (sc_f / (wa->len - 1024)) : 0.0;
    }
    free(ht4);
    cstate_free(&st);
    return NULL;
}

typedef struct {
    double bpb, b0, bfar, kl, top1_match, dt, copy_bpb, copy_far, copy_w;
} ArmRes;

static ArmRes run_arm(const CModel *m, const uint8_t **files, int nf, int len, int loc_w,
                      int record_ref, int do_copy, float *ref_probs, uint8_t *ref_top1) {
    int nthr = 16;
    pthread_t th[16];
    SurgArg wa[16];
    double t0 = now_s();
    for (int i = 0; i < nthr; i++) {
        wa[i] = (SurgArg){m, files, nf, len, loc_w, i, nthr, record_ref, do_copy,
                          ref_probs, ref_top1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        pthread_create(&th[i], NULL, surg_worker, &wa[i]);
    }
    ArmRes r = {0};
    long long mt = 0, tt = 0;
    for (int i = 0; i < nthr; i++) {
        pthread_join(th[i], NULL);
        r.bpb += wa[i].sum_bpb; r.b0 += wa[i].sum_0_1k; r.bfar += wa[i].sum_far;
        r.kl += wa[i].sum_kl; r.copy_bpb += wa[i].sum_copy_bpb; r.copy_far += wa[i].sum_copy_far;
        r.copy_w += wa[i].sum_copy_w;
        mt += wa[i].match_top1; tt += wa[i].tot_tok;
    }
    r.dt = now_s() - t0;
    r.bpb /= nf; r.b0 /= nf; r.bfar /= nf; r.kl /= nf;
    r.copy_bpb /= nf; r.copy_far /= nf; r.copy_w /= nf;
    r.top1_match = record_ref ? 100.0 : (100.0 * (double)mt / (double)tt);
    return r;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: surgery_graft CHECKPOINT val|test [out.csv] [loc_w=1024] [len=2048]\n");
        return 1;
    }
    const char *ckpt = argv[1], *split = argv[2];
    const char *csv_path = argc > 3 ? argv[3] : NULL;
    int loc_w = argc > 4 ? atoi(argv[4]) : 1024;
    int len   = argc > 5 ? atoi(argv[5]) : 2048;

    char dpath[256];
    snprintf(dpath, sizeof dpath, "data/blood_%s.bin", split);
    FILE *f = fopen(dpath, "rb"); assert(f);
    fseek(f, 0, SEEK_END); size_t flen = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *bd = (uint8_t *)malloc(flen); assert(bd && fread(bd, 1, flen, f) == flen);
    fclose(f);

    const uint8_t *files[16];
    int nf = 0;
    for (size_t off = 0; off < flen && nf < 16; ) {
        size_t end = off;
        while (end < flen && bd[end] != 0) end++;
        if (end - off >= 8193) files[nf++] = bd + off;
        off = end + 1;
    }
    assert(nf == 16);

    float *ref_probs = (float *)malloc((size_t)nf * len * CVOC * sizeof(float));
    uint8_t *ref_top1 = (uint8_t *)malloc((size_t)nf * len);
    assert(ref_probs && ref_top1);

    FILE *csv = csv_path ? fopen(csv_path, "w") : NULL;
    if (csv) fprintf(csv, "ckpt,split,loc_w,len,graft,bpb,delta_bpb,b0_1k,bfar,kl_bits,top1_match_pct,sec\n");

    printf("=====================================================================================================\n");
    printf("  WEIGHT-TO-MATH SURGERY v2 (LIVE GRAFT VERIFICATION): %s (%s, %dx%d B, loc_w=%d)\n",
           ckpt, split, nf, len, loc_w);
    printf("=====================================================================================================\n");
    printf("%-24s  %8s  %9s  %8s  %8s  %8s  %7s  %5s\n",
           "Graft", "BPB", "dBPB", "0-1K", "1K+", "KL(bit)", "Top1%", "Sec");

    CModel base_m;
    cmodel_load(&base_m, ckpt);
    ArmRes r0 = run_arm(&base_m, files, nf, len, loc_w, 1, 1, ref_probs, ref_top1);
    printf("%-24s  %8.5f  %+9.5f  %8.5f  %8.5f  %8.5f  %6.2f%%  %4.1fs\n",
           "original", r0.bpb, 0.0, r0.b0, r0.bfar, 0.0, 100.0, r0.dt);
    printf("%-24s  %8.5f  %+9.5f  %8.5f  %8.5f  (avg_w_bma=%.3f)\n",
           "hotplug_A_copy_bma", r0.copy_bpb, r0.copy_bpb - r0.bpb, r0.b0, r0.copy_far, r0.copy_w);
    if (csv) {
        fprintf(csv, "%s,%s,%d,%d,original,%.7f,0.0,%.7f,%.7f,0.0,100.0,%.2f\n", ckpt, split, loc_w, len, r0.bpb, r0.b0, r0.bfar, r0.dt);
        fprintf(csv, "%s,%s,%d,%d,hotplug_A_copy_bma,%.7f,%.7f,%.7f,%.7f,0.0,100.0,%.2f\n", ckpt, split, loc_w, len, r0.copy_bpb, r0.copy_bpb - r0.bpb, r0.b0, r0.copy_far, r0.dt);
    }

    const char *names[] = {
        "prune_ema_lt0.05",
        "prune_ema_lt0.08_17h",
        "prune_ema_ALL_48h",
        "svd_A0_rank16",
        "svd_A0_rank12",
        "svd_A0_rank08",
        "ortho_pure_U2",
        "dirac_L3_L4_id",
        "combo_ema17_A0r16_dirac"
    };
    int ng = (int)(sizeof(names) / sizeof(names[0]));
    for (int gi = 0; gi < ng; gi++) {
        CModel m;
        cmodel_load(&m, ckpt);
        int pruned = 0;
        if (gi == 0 || gi == 1 || gi == 2 || gi == 8) {
            float thr = (gi == 0) ? 0.05f : ((gi == 1 || gi == 8) ? 0.08f : 1e9f);
            for (int l = 0; l < CNL; l++) for (int h = 0; h < CH; h++)
                if (fabsf(m.L[l].eg[h]) < thr) { m.L[l].eg[h] = 0.0f; pruned++; }
        }
        if (gi == 3 || gi == 4 || gi == 5 || gi == 8) {
            int rk = (gi == 3 || gi == 8) ? 16 : (gi == 4 ? 12 : 8);
            for (int h = 0; h < CH; h++) lowrank_svd_cx32(m.A0r + h*1024, m.A0i + h*1024, rk);
        }
        if (gi == 6) apply_pure_u2_rotors(&m);
        if (gi == 7 || gi == 8) apply_dirac_id(&m, 3, 4);

        ArmRes r = run_arm(&m, files, nf, len, loc_w, 0, 0, ref_probs, ref_top1);
        printf("%-24s  %8.5f  %+9.5f  %8.5f  %8.5f  %8.5f  %6.2f%%  %4.1fs%s",
               names[gi], r.bpb, r.bpb - r0.bpb, r.b0, r.bfar, r.kl, r.top1_match, r.dt,
               pruned ? "" : "\n");
        if (pruned) printf("  (pruned=%d/48)\n", pruned);
        fflush(stdout);
        if (csv) fprintf(csv, "%s,%s,%d,%d,%s,%.7f,%.7f,%.7f,%.7f,%.7f,%.3f,%.2f\n",
                         ckpt, split, loc_w, len, names[gi], r.bpb, r.bpb - r0.bpb,
                         r.b0, r.bfar, r.kl, r.top1_match, r.dt);
        cmodel_free(&m);
    }

    if (csv) fclose(csv);
    cmodel_free(&base_m);
    free(ref_probs); free(ref_top1); free(bd);
    return 0;
}
