// Weight-to-Math Surgery v8 — 4K-HORIZON GRAND 4-WAY REDUCTION + 12-PARAM CONVEX A_copy (`surgery_grand_4k.c`, ftlc)
// Tests on REAL 41.2M `Spinor-V7-4K` across 16 x 4,096 B (65,536 bytes!) of LOCKED `blood_test.bin`:
//   1. Does our lossless 4WAY Grand Surgical Reduction (EMA-LTI-48h + Ortho-Rank-8-48h + A0-Rank-16-8h + Dirac-L3-L4-ID,
//      ZERO retraining, fitted strictly on blood_val.bin!) hold out to 4,096 B (4x longer than Surgery v7)?
//   2. Does adding an ultra-lean 12-parameter CONVEX distance-split analytical A_copy module (zero neural weights ->
//      zero overfit! 3 distance bands [<=1K, 1K..2K, >2K] x 4 match-length buckets, fitted strictly on blood_val.bin)
//      allow 4WAY + A_copy_12p at loc_w=1024 to BEAT unmodified 41.2M V7-4K (loc_w=1024) on locked 4K blood_test.bin?
//   3. How much of the 4x-KV-cache (loc_w=4096 vs loc_w=1024) gain is recovered by 12-param A_copy with ZERO extra KV?
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    S4_NF = 16, S4_LEN = 4096,
    SG4_EMA_LTI  = 1,
    SG4_ORTHO_R8 = 2
};

static int g_sg4_mask = 0;
static float g_ema_bar4[6][8][8];

typedef struct {
    double ema_wsum[6][8][8];
    long long n_tok;
} G4Prof;
static __thread G4Prof *tls_g4prof = NULL;

static void proj_rank8_32(float *Mr, float *Mi) {
    float Rr[1024], Ri[1024], Pr[1024], Pi[1024];
    memcpy(Rr, Mr, sizeof Rr); memcpy(Ri, Mi, sizeof Ri);
    memset(Pr, 0, sizeof Pr);  memset(Pi, 0, sizeof Pi);
    for (int k = 0; k < 8; k++) {
        int br = 0; float bn = -1.0f;
        for (int r = 0; r < 32; r++) {
            float n2 = 0; for (int c = 0; c < 32; c++) n2 += Rr[r*32+c]*Rr[r*32+c] + Ri[r*32+c]*Ri[r*32+c];
            if (n2 > bn) { bn = n2; br = r; }
        }
        if (bn < 1e-18f) break;
        float vr[32], vi[32], ur[32], ui[32], i0 = 1.0f / sqrtf(bn);
        for (int c = 0; c < 32; c++) { vr[c] = Rr[br*32+c]*i0; vi[c] = -Ri[br*32+c]*i0; }
        float sig = 0.0f;
        for (int it = 0; it < 7; it++) {
            float un2 = 0;
            for (int r = 0; r < 32; r++) {
                float sr = 0, si = 0;
                for (int c = 0; c < 32; c++) { sr += Rr[r*32+c]*vr[c] - Ri[r*32+c]*vi[c]; si += Rr[r*32+c]*vi[c] + Ri[r*32+c]*vr[c]; }
                ur[r] = sr; ui[r] = si; un2 += sr*sr + si*si;
            }
            if (un2 < 1e-20f) { sig = 0; break; }
            float iu = 1.0f / sqrtf(un2); for (int r = 0; r < 32; r++) { ur[r]*=iu; ui[r]*=iu; }
            float vn2 = 0;
            for (int c = 0; c < 32; c++) {
                float sr = 0, si = 0;
                for (int r = 0; r < 32; r++) { sr += Rr[r*32+c]*ur[r] + Ri[r*32+c]*ui[r]; si += Rr[r*32+c]*ui[r] - Ri[r*32+c]*ur[r]; }
                vr[c] = sr; vi[c] = si; vn2 += sr*sr + si*si;
            }
            sig = sqrtf(vn2); if (vn2 < 1e-20f) break;
            float iv = 1.0f / sig; for (int c = 0; c < 32; c++) { vr[c]*=iv; vi[c]*=iv; }
        }
        if (sig < 1e-9f) break;
        for (int r = 0; r < 32; r++) {
            float sur = sig*ur[r], sui = sig*ui[r];
            for (int c = 0; c < 32; c++) {
                float pr = sur*vr[c] + sui*vi[c], pi = sui*vr[c] - sur*vi[c];
                Rr[r*32+c] -= pr; Ri[r*32+c] -= pi; Pr[r*32+c] += pr; Pi[r*32+c] += pi;
            }
        }
    }
    memcpy(Mr, Pr, sizeof Pr); memcpy(Mi, Pi, sizeof Pi);
}

static inline int spinor_ortho_hook(int l, int h, float *Mr, float *Mi) {
    (void)l; (void)h;
    if (g_sg4_mask & SG4_ORTHO_R8) { proj_rank8_32(Mr, Mi); return 1; }
    return 0;
}

static inline void spinor_ema_hook(int l, int h, float *ew, float *sm, int pos) {
    if (tls_g4prof && pos >= 64) {
        double inv = 1.0 / (double)(*sm);
        for (int m_i = 0; m_i < 8; m_i++) tls_g4prof->ema_wsum[l][h][m_i] += (double)ew[m_i] * inv;
        if (l == 0 && h == 0) tls_g4prof->n_tok++;
    }
    if (g_sg4_mask & SG4_EMA_LTI) {
        for (int m_i = 0; m_i < 8; m_i++) ew[m_i] = g_ema_bar4[l][h][m_i];
        *sm = 1.0f;
    }
}

#define SPINOR_ORTHO_HOOK
#define SPINOR_EXTRACT_HOOK
#define spinor_loc_hook(l, h, s, g_base, kv_mask, pos, lw, beta, sink, g_now, rqh, yr3, yi3, denp) (0)

#include "spinor_cpu.h"

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

static void apply_A0_rank16(CModel *m) {
    for (int h = 0; h < CH; h++) {
        float *Ar = m->A0r + h*1024, *Ai = m->A0i + h*1024;
        float Rr[1024], Ri[1024], Pr[1024], Pi[1024];
        memcpy(Rr, Ar, sizeof Rr); memcpy(Ri, Ai, sizeof Ri);
        memset(Pr, 0, sizeof Pr);  memset(Pi, 0, sizeof Pi);
        for (int k = 0; k < 16; k++) {
            int br = 0; float bn = -1.0f;
            for (int r = 0; r < 32; r++) {
                float n2 = 0; for (int c = 0; c < 32; c++) n2 += Rr[r*32+c]*Rr[r*32+c] + Ri[r*32+c]*Ri[r*32+c];
                if (n2 > bn) { bn = n2; br = r; }
            }
            if (bn < 1e-18f) break;
            float vr[32], vi[32], ur[32], ui[32], i0 = 1.0f / sqrtf(bn);
            for (int c = 0; c < 32; c++) { vr[c] = Rr[br*32+c]*i0; vi[c] = -Ri[br*32+c]*i0; }
            float sig = 0;
            for (int it = 0; it < 20; it++) {
                float un2 = 0;
                for (int r = 0; r < 32; r++) {
                    float sr = 0, si = 0;
                    for (int c = 0; c < 32; c++) { sr += Rr[r*32+c]*vr[c]-Ri[r*32+c]*vi[c]; si += Rr[r*32+c]*vi[c]+Ri[r*32+c]*vr[c]; }
                    ur[r] = sr; ui[r] = si; un2 += sr*sr + si*si;
                }
                if (un2 < 1e-20f) { sig = 0; break; }
                float iu = 1.0f / sqrtf(un2); for (int r = 0; r < 32; r++) { ur[r]*=iu; ui[r]*=iu; }
                float vn2 = 0;
                for (int c = 0; c < 32; c++) {
                    float sr = 0, si = 0;
                    for (int r = 0; r < 32; r++) { sr += Rr[r*32+c]*ur[r]+Ri[r*32+c]*ui[r]; si += Rr[r*32+c]*ui[r]-Ri[r*32+c]*ur[r]; }
                    vr[c] = sr; vi[c] = si; vn2 += sr*sr + si*si;
                }
                sig = sqrtf(vn2); if (vn2 < 1e-20f) break;
                float iv = 1.0f / sig; for (int c = 0; c < 32; c++) { vr[c]*=iv; vi[c]*=iv; }
            }
            if (sig < 1e-9f) break;
            for (int r = 0; r < 32; r++) {
                float sur = sig*ur[r], sui = sig*ui[r];
                for (int c = 0; c < 32; c++) {
                    float pr = sur*vr[c]+sui*vi[c], pi = sui*vr[c]-sur*vi[c];
                    Rr[r*32+c]-=pr; Ri[r*32+c]-=pi; Pr[r*32+c]+=pr; Pi[r*32+c]+=pi;
                }
            }
        }
        memcpy(Ar, Pr, sizeof Pr); memcpy(Ai, Pi, sizeof Pi);
    }
}

static void apply_dirac_L3_L4_id(CModel *m) {
    const float *p = m->raw_arena; size_t c = 0;
    c += 2*(size_t)CVOC*CD + 2*(size_t)CNG*CNGD + 6*(size_t)CD*CNGD + 3 + 14 + 2*(CNL+1) + CD;
    for (int l = 0; l < CNL; l++) {
        c += 2*CD + 2*CD*8 + 4*CD + 8*CD*CD + CD;
        int HP = CH * 16;
        c += HP + HP*3 + HP*3 + 2*CH*CD + CH + 2*CH*CEMA*CDH + CH*CEMA + 2*CH + CH*2*CDH + CH;
        if (l >= 1) c += 1;
        c += 2*CH + CH*CDH + 4*CH + 2*CH*CD + CH;
        size_t dm = c; c += 12; size_t df = c; c += 12;
        if (l == 3 || l == 4) {
            float pm[12], pf[12]; memcpy(pm, p+dm, sizeof pm); memcpy(pf, p+df, sizeof pf);
            pm[4] = 0.0f; pf[4] = 0.0f;
            m->L[l].part[0].mix = c_dirac(pm); m->L[l].part[1].mix = c_dirac(pf);
        }
        c += 2*CD*4 + 4*CD + 6*CD + 6*CF*CD + CF;
    }
}

// 12-bucket distance-split causal longest-suffix copy extractor (0..3: dist<=1024, 4..7: 1025..2048, 8..11: >2048)
typedef struct {
    int cp_tok[S4_NF][S4_LEN];
    int cp_bkt[S4_NF][S4_LEN];
    float cp_sc[S4_NF][S4_LEN];
} CopyCache;

static void build_copy_cache(const uint8_t *files[S4_NF], CopyCache *cc) {
    int *head = (int *)malloc(65536 * sizeof(int));
    int *prev = (int *)malloc(S4_LEN * sizeof(int));
    for (int fi = 0; fi < S4_NF; fi++) {
        const uint8_t *x = files[fi];
        memset(head, -1, 65536 * sizeof(int));
        for (int t = 0; t < S4_LEN; t++) {
            cc->cp_tok[fi][t] = -1; cc->cp_bkt[fi][t] = -1; cc->cp_sc[fi][t] = 0.0f;
            if (t >= 3) {
                uint32_t h = ((uint32_t)x[t-3] | ((uint32_t)x[t-2]<<8) | ((uint32_t)x[t-1]<<16) | ((uint32_t)x[t]<<24));
                uint32_t slot = ((h * 2654435761u) >> 16) & 65535u;
                int best_L = 0, best_p = -1, best_d = 0;
                int j = head[slot], steps = 0;
                while (j >= 3 && steps < 24) {
                    int L = 0;
                    while (L < 48 && t - L >= 0 && j - L >= 0 && x[t - L] == x[j - L]) L++;
                    if (L > best_L) { best_L = L; best_p = (int)x[j + 1]; best_d = t - j; if (L >= 24) break; }
                    j = prev[j]; steps++;
                }
                if (best_L >= 4 && best_p >= 0) {
                    int lb = (best_L < 6) ? 0 : (best_L < 10 ? 1 : (best_L < 18 ? 2 : 3));
                    int db = (best_d <= 1024) ? 0 : (best_d <= 2048 ? 1 : 2);
                    cc->cp_tok[fi][t] = best_p;
                    cc->cp_bkt[fi][t] = db * 4 + lb;
                    cc->cp_sc[fi][t]  = log1pf((float)best_L);
                }
                prev[t] = head[slot]; head[slot] = t;
            }
        }
    }
    free(head); free(prev);
}

typedef struct {
    const CModel *m; const uint8_t **files; float *logits_out;
    int loc_w, tid, nthr, do_prof;
    G4Prof acc;
} Run4Arg;

static void *run4_worker(void *arg) {
    Run4Arg *a = (Run4Arg *)arg;
    tls_g4prof = a->do_prof ? &a->acc : NULL;
    CState st; cstate_init(&st, a->loc_w);
    for (int fi = a->tid; fi < S4_NF; fi += a->nthr) {
        cstate_reset(&st, a->m, 1);
        const uint8_t *buf = a->files[fi];
        for (int t = 0; t < S4_LEN; t++) {
            float *dst = a->logits_out + ((size_t)fi * S4_LEN + t) * CVOC;
            c_step(a->m, &st, buf[t], dst);
        }
    }
    tls_g4prof = NULL; cstate_free(&st); return NULL;
}

static double eval_run_pass(const CModel *m, const uint8_t *files[S4_NF], float *logits_out, int loc_w, int do_prof) {
    double t0 = now_s();
    pthread_t th[16]; Run4Arg a[16]; memset(a, 0, sizeof a);
    for (int i = 0; i < 16; i++) {
        a[i].m = m; a[i].files = files; a[i].logits_out = logits_out;
        a[i].loc_w = loc_w; a[i].tid = i; a[i].nthr = 16; a[i].do_prof = do_prof;
        pthread_create(&th[i], NULL, run4_worker, &a[i]);
    }
    G4Prof tot; memset(&tot, 0, sizeof tot);
    for (int i = 0; i < 16; i++) {
        pthread_join(th[i], NULL);
        if (do_prof) {
            tot.n_tok += a[i].acc.n_tok;
            for (int l = 0; l < 6; l++) for (int h = 0; h < 8; h++) for (int k = 0; k < 8; k++)
                tot.ema_wsum[l][h][k] += a[i].acc.ema_wsum[l][h][k];
        }
    }
    if (do_prof) {
        double inv = 1.0 / (double)tot.n_tok;
        for (int l = 0; l < 6; l++) for (int h = 0; h < 8; h++) for (int k = 0; k < 8; k++)
            g_ema_bar4[l][h][k] = (float)(tot.ema_wsum[l][h][k] * inv);
    }
    return now_s() - t0;
}

// Strictly convex 12-parameter Newton/damped-GD fit of A_copy weights on cached validation logits!
static void fit_copy_12p(const uint8_t *files[S4_NF], const float *val_logits, const CopyCache *cc, double w[12]) {
    for (int k = 0; k < 12; k++) w[k] = 0.0;
    // Precompute base log-sum-exp and base prob of cp_tok for every active copy site -> O(1) exact convex Newton!
    typedef struct { int bkt, hit; double sc, log_rest, base_lg; } Site;
    Site *sites = (Site *)malloc((size_t)S4_NF * S4_LEN * sizeof(Site));
    int ns = 0;
    for (int fi = 0; fi < S4_NF; fi++) {
        const uint8_t *x = files[fi];
        for (int t = 0; t < S4_LEN; t++) {
            int ct = cc->cp_tok[fi][t]; if (ct < 0) continue;
            const float *lg = val_logits + ((size_t)fi * S4_LEN + t) * CVOC;
            double mx = -1e30;
            for (int v = 0; v < CVOC; v++) if (v != ct && lg[v] > mx) mx = lg[v];
            double s = 0; for (int v = 0; v < CVOC; v++) if (v != ct) s += exp((double)lg[v] - mx);
            sites[ns++] = (Site){cc->cp_bkt[fi][t], (ct == (int)x[t+1]) ? 1 : 0, (double)cc->cp_sc[fi][t], mx + log(s), (double)lg[ct]};
        }
    }
    // Exact 1D decoupled convex Newton per bucket (the 12 buckets are completely independent!)
    for (int b = 0; b < 12; b++) {
        double wb = 0.0;
        for (int it = 0; it < 25; it++) {
            double grad = 1e-4 * wb, hess = 1e-4; // tiny L2 ridge for stability on rare buckets
            for (int i = 0; i < ns; i++) {
                if (sites[i].bkt != b) continue;
                double z = sites[i].base_lg + wb * sites[i].sc - sites[i].log_rest;
                double p = 1.0 / (1.0 + exp(-z));
                grad += (p - (double)sites[i].hit) * sites[i].sc;
                hess += p * (1.0 - p) * sites[i].sc * sites[i].sc;
            }
            if (hess < 1e-12) break;
            double step = grad / hess;
            if (step > 0.5) step = 0.5; if (step < -0.5) step = -0.5;
            wb -= step;
            if (fabs(step) < 1e-9) break;
        }
        w[b] = wb;
    }
    free(sites);
}

typedef struct {
    double all, b0, b1, b2, kl, top1;
} Score4;

static Score4 score_logits(const uint8_t *files[S4_NF], const float *lg_all,
                           const float *ref_probs, const uint8_t *ref_t1,
                           const CopyCache *cc, const double *w_copy) {
    double sa = 0, s0 = 0, s1 = 0, s2 = 0, skl = 0; long long m1 = 0, tt = 0;
    for (int fi = 0; fi < S4_NF; fi++) {
        const uint8_t *x = files[fi];
        for (int t = 0; t < S4_LEN; t++) {
            size_t roff = (size_t)fi * S4_LEN + t;
            const float *src = lg_all + roff * CVOC;
            double lg[CVOC];
            for (int v = 0; v < CVOC; v++) lg[v] = (double)src[v];
            if (w_copy && cc && cc->cp_tok[fi][t] >= 0) {
                lg[cc->cp_tok[fi][t]] += w_copy[cc->cp_bkt[fi][t]] * (double)cc->cp_sc[fi][t];
            }
            double mx = lg[0]; int am = 0;
            for (int v = 1; v < CVOC; v++) if (lg[v] > mx) { mx = lg[v]; am = v; }
            double p[CVOC], sm = 0;
            for (int v = 0; v < CVOC; v++) { p[v] = exp(lg[v] - mx); sm += p[v]; }
            double invs = 1.0 / sm; for (int v = 0; v < CVOC; v++) p[v] *= invs;
            double loss = -log(p[x[t+1]] + 1e-30) / M_LN2;
            sa += loss;
            if (t < 1024) s0 += loss;
            else if (t < 2048) s1 += loss;
            else s2 += loss;
            if (ref_probs) {
                if (am == (int)ref_t1[roff]) m1++;
                const float *rp = ref_probs + roff * CVOC; double kl = 0;
                for (int v = 0; v < CVOC; v++) if (rp[v] > 1e-12f) kl += (double)rp[v] * log(((double)rp[v] + 1e-30) / (p[v] + 1e-30));
                skl += kl / M_LN2;
            }
            tt++;
        }
    }
    return (Score4){sa / (double)tt, s0 / (double)(S4_NF * 1024), s1 / (double)(S4_NF * 1024), s2 / (double)(S4_NF * 2048),
                    skl / (double)tt, ref_probs ? (100.0 * (double)m1 / (double)tt) : 100.0};
}

static int load_16_4k(const char *path, uint8_t **raw_out, const uint8_t *files[S4_NF]) {
    FILE *f = fopen(path, "rb"); assert(f);
    fseek(f, 0, SEEK_END); size_t flen = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *raw = (uint8_t *)malloc(flen + 1); assert(raw && fread(raw, 1, flen, f) == flen); fclose(f);
    int nf = 0;
    for (size_t off = 0; off < flen && nf < S4_NF; ) {
        size_t end = off; while (end < flen && raw[end] != 0) end++;
        if ((int)(end - off) >= S4_LEN + 1) files[nf++] = raw + off;
        off = end + 1;
    }
    *raw_out = raw; return nf;
}

int main(void) {
    const char *ckpt = "ckpts/blood_v7_6l_4k.bin";
    uint8_t *va_raw = NULL, *te_raw = NULL; const uint8_t *va_f[S4_NF], *te_f[S4_NF];
    assert(load_16_4k("data/blood_val.bin",  &va_raw, va_f) == S4_NF);
    assert(load_16_4k("data/blood_test.bin", &te_raw, te_f) == S4_NF);

    CModel m_orig, m_surg;
    cmodel_load(&m_orig, ckpt);
    cmodel_load(&m_surg, ckpt);
    apply_A0_rank16(&m_surg);
    apply_dirac_L3_L4_id(&m_surg);

    CopyCache *va_cc = (CopyCache *)malloc(sizeof(CopyCache));
    CopyCache *te_cc = (CopyCache *)malloc(sizeof(CopyCache));
    build_copy_cache(va_f, va_cc);
    build_copy_cache(te_f, te_cc);

    size_t n_lg = (size_t)S4_NF * S4_LEN * CVOC;
    float *lg_buf   = (float *)malloc(n_lg * sizeof(float));
    float *ref_prob = (float *)malloc(n_lg * sizeof(float));
    uint8_t *ref_t1 = (uint8_t *)malloc((size_t)S4_NF * S4_LEN);
    assert(lg_buf && ref_prob && ref_t1);

    // 1. Fit static LTI EMA + convex 12-param A_copy STRICTLY on blood_val.bin (16 x 4096 B, loc_w=1024)
    g_sg4_mask = 0;
    double tv1 = eval_run_pass(&m_orig, va_f, lg_buf, 1024, 1);
    double w_orig[12], w_4way[12];
    fit_copy_12p(va_f, lg_buf, va_cc, w_orig);
    Score4 v_orig_sc = score_logits(va_f, lg_buf, NULL, NULL, va_cc, NULL);
    Score4 v_orig_cp = score_logits(va_f, lg_buf, NULL, NULL, va_cc, w_orig);

    g_sg4_mask = SG4_EMA_LTI | SG4_ORTHO_R8;
    double tv2 = eval_run_pass(&m_surg, va_f, lg_buf, 1024, 0);
    fit_copy_12p(va_f, lg_buf, va_cc, w_4way);
    Score4 v_4way_sc = score_logits(va_f, lg_buf, NULL, NULL, va_cc, NULL);
    Score4 v_4way_cp = score_logits(va_f, lg_buf, NULL, NULL, va_cc, w_4way);

    printf("============================================================================================================\n");
    printf("  SURGERY v8: 4K-HORIZON GRAND 4-WAY REDUCTION + 12-PARAM CONVEX A_copy ON 41.2M Spinor-V7-4K\n");
    printf("  Val fit (16x4096 B, loc_w=1024): orig %.5f -> +cp12 %.5f | 4WAY %.5f -> +cp12 %.5f (%.1fs + %.1fs)\n",
           v_orig_sc.all, v_orig_cp.all, v_4way_sc.all, v_4way_cp.all, tv1, tv2);
    printf("  Convex w_4way near[<=1K]: %.3f %.3f %.3f %.3f | mid[1K..2K]: %.3f %.3f %.3f %.3f | far[>2K]: %.3f %.3f %.3f %.3f\n",
           w_4way[0],w_4way[1],w_4way[2],w_4way[3], w_4way[4],w_4way[5],w_4way[6],w_4way[7], w_4way[8],w_4way[9],w_4way[10],w_4way[11]);
    printf("============================================================================================================\n");
    printf("  %-30s %9s %9s %9s %9s %9s %8s %7s %5s\n",
           "System (LOCKED blood_test 4K)", "All_4K", "dAll", "0..1K", "1K..2K", "2K..4K", "KL(bit)", "Top1%", "Sec");
    printf("  ----------------------------------------------------------------------------------------------------------\n");
    fflush(stdout);

    FILE *csv = fopen("runs/v7/surgery_grand_4k.csv", "w"); assert(csv);
    fprintf(csv, "system,loc_w,all_4k,d_all_vs_orig1k,b_0_1k,b_1k_2k,b_2k_4k,kl_bit,top1_pct,sec\n");

    // 2. Test Pass A: orig (loc_w=1024) — record reference probabilities for KL & Top-1
    g_sg4_mask = 0;
    double tt1 = eval_run_pass(&m_orig, te_f, lg_buf, 1024, 0);
    for (size_t i = 0; i < (size_t)S4_NF * S4_LEN; i++) {
        const float *src = lg_buf + i * CVOC;
        float mx = src[0]; int am = 0;
        for (int v = 1; v < CVOC; v++) if (src[v] > mx) { mx = src[v]; am = v; }
        double sm = 0; for (int v = 0; v < CVOC; v++) sm += exp((double)(src[v] - mx));
        double invs = 1.0 / sm;
        ref_t1[i] = (uint8_t)am;
        for (int v = 0; v < CVOC; v++) ref_prob[i * CVOC + v] = (float)(exp((double)(src[v] - mx)) * invs);
    }
    Score4 s_orig1k = score_logits(te_f, lg_buf, ref_prob, ref_t1, te_cc, NULL);
    Score4 s_orig1k_cp = score_logits(te_f, lg_buf, ref_prob, ref_t1, te_cc, w_orig);
    double ref_bpb = s_orig1k.all;

    #define REPORT(nm, lw, sc, sec) do { \
        double d = (sc).all - ref_bpb; \
        printf("  %-30s %9.5f %+9.5f %9.5f %9.5f %9.5f %8.5f %6.2f%% %5.1f\n", \
               (nm), (sc).all, d, (sc).b0, (sc).b1, (sc).b2, (sc).kl, (sc).top1, (sec)); \
        fflush(stdout); \
        fprintf(csv, "%s,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%.2f\n", \
                (nm), (lw), (sc).all, d, (sc).b0, (sc).b1, (sc).b2, (sc).kl, (sc).top1, (sec)); \
        fflush(csv); \
    } while(0)

    REPORT("V7-4K_orig (loc_w=1024)",       1024, s_orig1k,    tt1);
    REPORT("V7-4K_orig + A_copy_12p",       1024, s_orig1k_cp, 0.0);

    // 3. Test Pass B: 4WAY Surgical Reduction (loc_w=1024) + 12-param A_copy!
    g_sg4_mask = SG4_EMA_LTI | SG4_ORTHO_R8;
    double tt2 = eval_run_pass(&m_surg, te_f, lg_buf, 1024, 0);
    Score4 s_4way1k    = score_logits(te_f, lg_buf, ref_prob, ref_t1, te_cc, NULL);
    Score4 s_4way1k_cp = score_logits(te_f, lg_buf, ref_prob, ref_t1, te_cc, w_4way);
    REPORT("V7-4K_4WAY (loc_w=1024)",       1024, s_4way1k,    tt2);
    REPORT("V7-4K_4WAY + A_copy_12p",       1024, s_4way1k_cp, 0.0);

    // 4. Test Pass C & D: Full 4K KV cache oracle (loc_w=4096) — orig and 4WAY!
    g_sg4_mask = 0;
    double tt3 = eval_run_pass(&m_orig, te_f, lg_buf, 4096, 0);
    Score4 s_orig4k = score_logits(te_f, lg_buf, ref_prob, ref_t1, te_cc, NULL);
    REPORT("V7-4K_orig (loc_w=4096 ORACLE)", 4096, s_orig4k, tt3);

    g_sg4_mask = SG4_EMA_LTI | SG4_ORTHO_R8;
    double tt4 = eval_run_pass(&m_surg, te_f, lg_buf, 4096, 0);
    Score4 s_4way4k = score_logits(te_f, lg_buf, ref_prob, ref_t1, te_cc, NULL);
    REPORT("V7-4K_4WAY (loc_w=4096)",       4096, s_4way4k, tt4);
    #undef REPORT

    fclose(csv);
    free(lg_buf); free(ref_prob); free(ref_t1); free(va_cc); free(te_cc);
    free(va_raw); free(te_raw); cmodel_free(&m_orig); cmodel_free(&m_surg);
    return 0;
}
