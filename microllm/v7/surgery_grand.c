// Weight-to-Math Surgery v7 — GRAND UNIFIED CLOSED-FORM REDUCTION (`surgery_grand.c`, 16-thread CPU, ftlc)
// Simultaneously replaces FIVE distinct learned neural sub-circuits of trained 41.2M `Spinor-V7-4K`
// with exact pure-math closed-form operators (fitted strictly on `val`, verified on LOCKED `test`, ZERO retraining!):
//   1. EMA-8 -> Pure Static 8-Pole LTI Linear Filter (ALL 48 heads: deletes 24,576 eR/eI prototypes, Q-dot & softmax!)
//   2. Local Boltzmann Attention -> Exact 16-tap Static Toeplitz Convolution on pure-conv heads (val R^2>0.65 & far16<10%)
//   3. Ortho 32x32 Associative State -> Exact Rank-8 Eckart-Young Factorized State (ALL 48 heads: 4x state compression!)
//   4. Complex Ridge Prior A0 -> Exact Rank-16 SVD Compression (ALL 8 heads: 2x prior compression!)
//   5. Dirac SU(2) Mixing L3-L4 -> Exact Identity Rotation (theta = 0!)
// Also tests 64-tap Static Toeplitz on ALL R^2>0.55 heads (testing whether far16>10% heads were just truncated at lag 16!).
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { GR_LAG = 64 };

// Bitmask of active surgical replacements
enum {
    SG_EMA_LTI   = 1,  // Pure static 8-pole LTI on all 48 EMA heads
    SG_LOC_C16   = 2,  // Exact 16-tap Toeplitz conv on val(R^2>0.65 && far16<10%) heads
    SG_LOC_C64   = 4,  // Exact 64-tap Toeplitz conv on val(R^2>0.55 && far64<10%) heads
    SG_ORTHO_R8  = 8,  // Exact rank-8 online projection of all 48 Ortho M_{l,h} states
    SG_A0_R16    = 16, // Exact rank-16 SVD of all 8 Complex Ridge A0 heads
    SG_DIRAC_ID  = 32  // Exact identity Dirac SU(2) on L3-L4
};

static int g_sg_mask = 0;
static float g_ema_bar[6][8][8];
static float g_loc_bar[6][8][GR_LAG];
static int   g_loc_c16_mask[6][8], g_loc_c64_mask[6][8];

typedef struct {
    double ema_wsum[6][8][8];
    double loc_wsum[6][8][GR_LAG], loc_far16[6][8], loc_far64[6][8], loc_tot_w2[6][8];
    long long n_tok;
} GProf;
static __thread GProf *tls_gprof = NULL;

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
    if (g_sg_mask & SG_ORTHO_R8) { proj_rank8_32(Mr, Mi); return 1; }
    return 0;
}

static inline void spinor_ema_hook(int l, int h, float *ew, float *sm, int pos) {
    if (tls_gprof && pos >= 64) {
        double inv = 1.0 / (double)(*sm);
        for (int m_i = 0; m_i < 8; m_i++) tls_gprof->ema_wsum[l][h][m_i] += (double)ew[m_i] * inv;
        if (l == 0 && h == 0) tls_gprof->n_tok++;
    }
    if (g_sg_mask & SG_EMA_LTI) {
        for (int m_i = 0; m_i < 8; m_i++) ew[m_i] = g_ema_bar[l][h][m_i];
        *sm = 1.0f;
    }
}

static int spinor_loc_hook_impl(int l, int h, const float *kr, const float *ki, const float *vr, const float *vi,
                                const float *G, int g_base, int kv_mask, int pos, int lw,
                                float beta, float sink, float g_now, const float *rq_r, const float *rq_i,
                                float *yr3, float *yi3, float *den_out) {
    int max_taps = 0;
    if ((g_sg_mask & SG_LOC_C16) && g_loc_c16_mask[l][h]) max_taps = 16;
    if ((g_sg_mask & SG_LOC_C64) && g_loc_c64_mask[l][h]) max_taps = 64;
    if (max_taps > 0) {
        const float *kw = g_loc_bar[l][h];
        int ml = (pos + 1 < max_taps) ? (pos + 1) : max_taps;
        for (int lag = 0; lag < ml; lag++) {
            float wt = kw[lag];
            if (wt < 1e-7f) continue;
            int js = (pos - lag) & kv_mask;
            const float *vrj = vr + (g_base + js) * 32, *vij = vi + (g_base + js) * 32;
            for (int c = 0; c < 32; c++) { yr3[c] += wt * vrj[c]; yi3[c] += wt * vij[c]; }
        }
        *den_out = 1.0f;
        return 1;
    }
    if (tls_gprof && pos >= 64) {
        int j_lo = (pos - lw + 1 > 0) ? (pos - lw + 1) : 0;
        float pk = sink;
        static __thread float sc_buf[2048];
        int n = pos - j_lo + 1;
        for (int k = 0; k < n; k++) {
            int js = (j_lo + k) & kv_mask;
            const float *krj = kr + (g_base + js) * 32, *kij = ki + (g_base + js) * 32;
            float dot = 0; for (int c = 0; c < 32; c++) dot += rq_r[c]*krj[c] + rq_i[c]*kij[c];
            float sc = beta * dot - (g_now - G[g_base + js]);
            sc_buf[k] = sc; if (sc > pk) pk = sc;
        }
        double den = exp((double)(sink - pk));
        for (int k = 0; k < n; k++) { sc_buf[k] = expf(sc_buf[k] - pk); den += sc_buf[k]; }
        double invd = 1.0 / den, f16 = 0, f64 = 0, w2 = 0;
        for (int k = 0; k < n; k++) {
            int lag = (n - 1) - k;
            double w = (double)sc_buf[k] * invd;
            w2 += w * w;
            if (lag < GR_LAG) tls_gprof->loc_wsum[l][h][lag] += w;
            else f64 += w;
            if (lag >= 16) f16 += w;
            int js = (j_lo + k) & kv_mask;
            const float *vrj = vr + (g_base + js) * 32, *vij = vi + (g_base + js) * 32;
            float wf = (float)w;
            for (int c = 0; c < 32; c++) { yr3[c] += wf*vrj[c]; yi3[c] += wf*vij[c]; }
        }
        tls_gprof->loc_far16[l][h] += f16; tls_gprof->loc_far64[l][h] += f64; tls_gprof->loc_tot_w2[l][h] += w2;
        *den_out = 1.0f;
        return 1;
    }
    return 0;
}

#define SPINOR_ORTHO_HOOK
#define SPINOR_EXTRACT_HOOK
#define spinor_loc_hook(l, h, s, g_base, kv_mask, pos, lw, beta, sink, g_now, rqh, yr3, yi3, denp) \
    ({ float _rqr[32], _rqi[32]; for (int _c=0;_c<32;_c++){_rqr[_c]=(rqh)[_c].r;_rqi[_c]=(rqh)[_c].i;} \
       spinor_loc_hook_impl((l),(h),(s)->kr,(s)->ki,(s)->vr,(s)->vi,(s)->G,(g_base),(kv_mask),(pos),(lw),(beta),(sink),(g_now),_rqr,_rqi,(yr3),(yi3),(denp)); })

#include "spinor_cpu.h"

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

static void apply_A0_rank16(CModel *m) {
    // Exact rank-16 complex SVD truncation on each of the 8 heads using 16 deflated power iterations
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

typedef struct {
    const CModel *m; const uint8_t **files; int nf, len, loc_w, tid, nthr, rec, do_prof;
    float *rp; uint8_t *rt1; GProf acc;
    double sbpb, skl; long long m1, tt;
} GArg;

static void *g_worker(void *arg) {
    GArg *ga = (GArg *)arg;
    tls_gprof = ga->do_prof ? &ga->acc : NULL;
    CState st; cstate_init(&st, ga->loc_w);
    float lg[CVOC];
    for (int fi = ga->tid; fi < ga->nf; fi += ga->nthr) {
        cstate_reset(&st, ga->m, 1);
        const uint8_t *buf = ga->files[fi];
        double sa = 0, skl = 0;
        for (int t = 0; t < ga->len; t++) {
            c_step(ga->m, &st, buf[t], lg);
            float mx = lg[0]; int am = 0;
            for (int v = 1; v < CVOC; v++) if (lg[v] > mx) { mx = lg[v]; am = v; }
            double p[CVOC], sm = 0;
            for (int v = 0; v < CVOC; v++) { p[v] = exp((double)(lg[v] - mx)); sm += p[v]; }
            double invs = 1.0 / sm; for (int v = 0; v < CVOC; v++) p[v] *= invs;
            sa += -log(p[buf[t + 1]] + 1e-30) / M_LN2;
            size_t roff = (size_t)fi * ga->len + t;
            if (ga->rec) { ga->rt1[roff] = (uint8_t)am; for (int v = 0; v < CVOC; v++) ga->rp[roff*CVOC+v] = (float)p[v]; }
            else if (ga->rp) {
                if (am == ga->rt1[roff]) ga->m1++;
                const float *rp = ga->rp + roff * CVOC; double kl = 0;
                for (int v = 0; v < CVOC; v++) if (rp[v] > 1e-12) kl += rp[v] * log((rp[v] + 1e-30) / (p[v] + 1e-30));
                skl += kl / M_LN2;
            }
            ga->tt++;
        }
        ga->sbpb += sa / ga->len; ga->skl += skl / ga->len;
    }
    tls_gprof = NULL; cstate_free(&st); return NULL;
}

static int load_16(const char *path, int len, uint8_t **raw_out, const uint8_t *files[16]) {
    FILE *f = fopen(path, "rb"); assert(f);
    fseek(f, 0, SEEK_END); size_t flen = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *raw = (uint8_t *)malloc(flen + 1); assert(raw && fread(raw, 1, flen, f) == flen); fclose(f);
    int nf = 0;
    for (size_t off = 0; off < flen && nf < 16; ) {
        size_t end = off; while (end < flen && raw[end] != 0) end++;
        if ((int)(end - off) >= len + 1) files[nf++] = raw + off;
        off = end + 1;
    }
    *raw_out = raw; return nf;
}

int main(void) {
    const char *ckpt = "ckpts/blood_v7_6l_4k.bin";
    int len = 1024, loc_w = 1024;
    uint8_t *va_raw = NULL, *te_raw = NULL; const uint8_t *va_f[16], *te_f[16];
    assert(load_16("data/blood_val.bin",  len, &va_raw, va_f) == 16);
    assert(load_16("data/blood_test.bin", len, &te_raw, te_f) == 16);
    CModel m_orig, m_surg;
    cmodel_load(&m_orig, ckpt);
    cmodel_load(&m_surg, ckpt);
    apply_A0_rank16(&m_surg);
    apply_dirac_L3_L4_id(&m_surg);

    // 1. Fit static LTI & Toeplitz kernels strictly on blood_val.bin
    g_sg_mask = 0;
    pthread_t th[16]; GArg ga[16]; memset(ga, 0, sizeof ga);
    for (int i = 0; i < 16; i++) {
        ga[i].m = &m_orig; ga[i].files = va_f; ga[i].nf = 16; ga[i].len = len; ga[i].loc_w = loc_w;
        ga[i].tid = i; ga[i].nthr = 16; ga[i].do_prof = 1;
        pthread_create(&th[i], NULL, g_worker, &ga[i]);
    }
    GProf tot; memset(&tot, 0, sizeof tot);
    for (int i = 0; i < 16; i++) {
        pthread_join(th[i], NULL); tot.n_tok += ga[i].acc.n_tok;
        for (int l = 0; l < 6; l++) for (int h = 0; h < 8; h++) {
            for (int k = 0; k < 8; k++) tot.ema_wsum[l][h][k] += ga[i].acc.ema_wsum[l][h][k];
            for (int k = 0; k < GR_LAG; k++) tot.loc_wsum[l][h][k] += ga[i].acc.loc_wsum[l][h][k];
            tot.loc_far16[l][h] += ga[i].acc.loc_far16[l][h];
            tot.loc_far64[l][h] += ga[i].acc.loc_far64[l][h];
            tot.loc_tot_w2[l][h] += ga[i].acc.loc_tot_w2[l][h];
        }
    }
    double inv_n = 1.0 / (double)tot.n_tok;
    int n_c16 = 0, n_c64 = 0;
    for (int l = 0; l < 6; l++) for (int h = 0; h < 8; h++) {
        for (int k = 0; k < 8; k++) g_ema_bar[l][h][k] = (float)(tot.ema_wsum[l][h][k] * inv_n);
        double e16 = 0, e64 = 0, et = tot.loc_tot_w2[l][h] * inv_n;
        for (int k = 0; k < GR_LAG; k++) {
            double bw = tot.loc_wsum[l][h][k] * inv_n;
            g_loc_bar[l][h][k] = (float)bw;
            e64 += bw * bw; if (k < 16) e16 += bw * bw;
        }
        double r2_16 = (et > 1e-12) ? (e16 / et) : 0.0;
        double r2_64 = (et > 1e-12) ? (e64 / et) : 0.0;
        double f16 = tot.loc_far16[l][h] * inv_n, f64 = tot.loc_far64[l][h] * inv_n;
        g_loc_c16_mask[l][h] = (r2_16 > 0.65 && f16 < 0.10) ? 1 : 0;
        g_loc_c64_mask[l][h] = (r2_64 > 0.55 && f64 < 0.10) ? 1 : 0;
        if (g_loc_c16_mask[l][h]) n_c16++;
        if (g_loc_c64_mask[l][h]) n_c64++;
    }
    printf("==============================================================================================\n");
    printf("  SURGERY v7 (GRAND UNIFIED CLOSED-FORM REDUCTION ON LOCKED blood_test.bin, 16x1024 B)\n");
    printf("  Val-selected pure-conv Local heads: C16(R2>0.65,far16<10%%)=%d/48 | C64(R2>0.55,far64<10%%)=%d/48\n", n_c16, n_c64);
    printf("==============================================================================================\n");
    printf("  %-34s %9s %10s %9s %8s %6s\n", "Graft", "BPB", "dBPB", "KL(bit)", "Top1%", "Sec");

    float *rp = (float *)malloc((size_t)16 * len * CVOC * sizeof(float));
    uint8_t *rt1 = (uint8_t *)malloc((size_t)16 * len);
    FILE *csv = fopen("runs/v7/surgery_grand_test.csv", "w"); assert(csv);
    fprintf(csv, "graft,bpb,dbpb,kl_bit,top1_pct,sec\n");

    struct { const char *name; const CModel *mod; int mask; int rec; } jobs[] = {
        {"original",                         &m_orig, 0,                                                       1},
        {"loc_conv16_pure (short-lag)",      &m_orig, SG_LOC_C16,                                              0},
        {"loc_conv64_pure (mid-lag)",        &m_orig, SG_LOC_C64,                                              0},
        {"4WAY: emaLTI+orthoR8+A0r16+dirac", &m_surg, SG_EMA_LTI | SG_ORTHO_R8,                                0},
        {"5WAY: +loc_conv16_pure",           &m_surg, SG_EMA_LTI | SG_ORTHO_R8 | SG_LOC_C16,                   0},
        {"5WAY: +loc_conv64_pure",           &m_surg, SG_EMA_LTI | SG_ORTHO_R8 | SG_LOC_C64,                   0},
    };
    double base_bpb = 0;
    for (int ji = 0; ji < 6; ji++) {
        g_sg_mask = jobs[ji].mask;
        double ts = now_s();
        memset(ga, 0, sizeof ga);
        for (int i = 0; i < 16; i++) {
            ga[i].m = jobs[ji].mod; ga[i].files = te_f; ga[i].nf = 16; ga[i].len = len; ga[i].loc_w = loc_w;
            ga[i].tid = i; ga[i].nthr = 16; ga[i].rec = jobs[ji].rec; ga[i].rp = rp; ga[i].rt1 = rt1;
            pthread_create(&th[i], NULL, g_worker, &ga[i]);
        }
        double sb = 0, sk = 0; long long m1 = 0, tt = 0;
        for (int i = 0; i < 16; i++) { pthread_join(th[i], NULL); sb += ga[i].sbpb; sk += ga[i].skl; m1 += ga[i].m1; tt += ga[i].tt; }
        sb /= 16.0; sk /= 16.0; double t1p = jobs[ji].rec ? 100.0 : (100.0*(double)m1/(double)tt);
        if (ji == 0) base_bpb = sb;
        printf("  %-34s %9.5f %+10.5f %9.5f %7.2f%% %5.1fs\n", jobs[ji].name, sb, sb - base_bpb, sk, t1p, now_s() - ts);
        fprintf(csv, "%s,%.7f,%.7f,%.7f,%.3f,%.2f\n", jobs[ji].name, sb, sb - base_bpb, sk, t1p, now_s() - ts);
        fflush(stdout);
    }
    fclose(csv); free(rp); free(rt1); free(va_raw); free(te_raw); cmodel_free(&m_orig); cmodel_free(&m_surg);
    return 0;
}
