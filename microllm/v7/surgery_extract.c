// Weight-to-Math Surgery v6 (`surgery_extract.c`, Pure CPU, 16-thread, ftlc):
// Symbolic / Closed-Form Operator Extraction of Learned EMA-8 & Local Boltzmann Attention Heads in Spinor-V7!
//   Part 1 (Profile on blood_val.bin):
//     - Profiles all 48 EMA-8 heads: effective active taps n_eff = exp(H(ew)), top-1 tap share,
//       and average weight per tap `bar_ew[l][h][0..7]`!
//     - Profiles all 48 Local Boltzmann Attention heads: sink mass, lag-0..15 mean kernel `bar_w[l][h][0..15]`,
//       far mass (lag >= 16), and exact Toeplitz predictability R^2 (fraction of attention weight variance
//       explained by a pure fixed translation-invariant lag convolution kernel `bar_w[lag]` with ZERO Q·K dot products!).
//   Part 2 (Live Surgical Replacement on LOCKED blood_test.bin, 16 x 1024 B):
//     - `ema_static_mean`: replace ALL 48 nonlinear query-gated EMA-8 softmaxes with static mean tap weights `bar_ew`
//       (tests whether EMA-8's query gating actually matters, or if it's purely a static multi-rate linear LTI filter!!).
//     - `ema_top2_static`: keep ONLY top-2 taps per head as a static 2-tap LTI filter (75% EMA state/FLOP cut, zero Q-gating!).
//     - `ema_top1_static`: collapse ALL 48 EMA-8 heads to a single 1-tap LTI exponential filter (87.5% cut!).
//     - `loc_toeplitz_R2gt50` / `loc_toeplitz_R2gt35`: replace Local Attention heads whose Toeplitz R^2 exceeds threshold
//       (computed strictly on `val`!) with exact closed-form 16-tap causal linear convolution `sum_{lag<16} bar_w[lag]*V[t-lag]`
//       (ZERO Q, ZERO K, ZERO RoPE, ZERO softmax, O(1) memory!).
//     - `loc_ALL_toeplitz`: control replacing ALL 48 Local Attention heads with static Toeplitz convolutions!
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { EXT_LAG = 16 };

// Thread-safe read-only mode & per-head extracted closed-form kernels (learned strictly from `val`!)
static int g_ext_mode = 0;
// Modes:
//   0 = normal (no replacement; profiling only if g_prof_en)
//   1 = ema_static_mean (replace ALL 48 EMA-8 softmaxes with static val-mean tap weights -> pure LTI!)
//   2 = ema_top2_static (keep top-2 taps per head as static 2-tap LTI)
//   3 = ema_top1_static (keep top-1 tap per head as static 1-tap LTI)
//   4 = loc_toeplitz_hi (replace Local heads with val R^2 > 0.50 with exact 16-tap linear conv!)
//   5 = loc_toeplitz_med (replace Local heads with val R^2 > 0.30 with exact 16-tap linear conv!)
//   6 = loc_ALL_toeplitz (control: replace ALL 48 Local heads with 16-tap static conv!)
//   7 = combo_ema_static_plus_loc_hi (stack both exact closed-form LTI replacements!)

static float g_ema_bar[6][8][8];       // mean EMA softmax weight per (l,h,tap) from val
static int   g_ema_top1[6][8], g_ema_top2[6][8];
static float g_loc_bar[6][8][EXT_LAG]; // mean Local attention weight per (l,h,lag) from val
static int   g_loc_mask_hi[6][8], g_loc_mask_med[6][8];

// Per-thread profiling accumulator (only used during Part 1 on val!)
typedef struct {
    double ema_wsum[6][8][8], ema_ent[6][8], ema_top1_mass[6][8];
    double loc_wsum[6][8][EXT_LAG], loc_sink[6][8], loc_far[6][8];
    double loc_w2sum[6][8][EXT_LAG], loc_tot_w2[6][8]; // for exact variance & Toeplitz R^2!
    long long n_tok;
} ProfAcc;

static __thread ProfAcc *tls_prof = NULL;

static inline void spinor_ema_hook(int l, int h, float *ew, float *sm, int pos) {
    if (tls_prof && pos >= 64) {
        double inv = 1.0 / (double)(*sm);
        double ent = 0.0, mx = 0.0;
        for (int m_i = 0; m_i < 8; m_i++) {
            double p = (double)ew[m_i] * inv;
            tls_prof->ema_wsum[l][h][m_i] += p;
            if (p > 1e-12) ent -= p * log(p);
            if (p > mx) mx = p;
        }
        tls_prof->ema_ent[l][h] += exp(ent);
        tls_prof->ema_top1_mass[l][h] += mx;
        if (l == 0 && h == 0) tls_prof->n_tok++;
    }
    if (g_ext_mode == 1 || g_ext_mode == 7) {
        for (int m_i = 0; m_i < 8; m_i++) ew[m_i] = g_ema_bar[l][h][m_i];
        *sm = 1.0f;
    } else if (g_ext_mode == 2) {
        int a = g_ema_top1[l][h], b = g_ema_top2[l][h];
        float wa = g_ema_bar[l][h][a], wb = g_ema_bar[l][h][b], s = wa + wb + 1e-12f;
        for (int m_i = 0; m_i < 8; m_i++) ew[m_i] = 0.0f;
        ew[a] = wa / s; ew[b] = wb / s; *sm = 1.0f;
    } else if (g_ext_mode == 3) {
        int a = g_ema_top1[l][h];
        for (int m_i = 0; m_i < 8; m_i++) ew[m_i] = (m_i == a) ? 1.0f : 0.0f;
        *sm = 1.0f;
    }
}

// Forward-declare C2 & CState? Instead include spinor_cpu.h after defining hook prototype!
#define SPINOR_EXTRACT_HOOK
// Wait: spinor_loc_hook needs CState & C2! Let's split clean forward hook via macro after types, OR inline inside spinor_loc_hook!
static int spinor_loc_hook_impl(int l, int h, const float *kr, const float *ki, const float *vr, const float *vi,
                                const float *G, int g_base, int kv_mask, int pos, int lw,
                                float beta, float sink, float g_now, const float *rq_r, const float *rq_i,
                                float *yr3, float *yi3, float *den_out) {
    // Check if surgically replacing this head with exact closed-form 16-tap Toeplitz convolution!
    int replace = 0;
    if (g_ext_mode == 4 || g_ext_mode == 7) replace = g_loc_mask_hi[l][h];
    else if (g_ext_mode == 5) replace = g_loc_mask_med[l][h];
    else if (g_ext_mode == 6) replace = 1;

    if (replace) {
        const float *kw = g_loc_bar[l][h];
        int max_lag = (pos + 1 < EXT_LAG) ? (pos + 1) : EXT_LAG;
        for (int lag = 0; lag < max_lag; lag++) {
            float wt = kw[lag];
            if (wt < 1e-7f) continue;
            int js = (pos - lag) & kv_mask;
            const float *vrj = vr + (g_base + js) * 32;
            const float *vij = vi + (g_base + js) * 32;
            for (int c = 0; c < 32; c++) { yr3[c] += wt * vrj[c]; yi3[c] += wt * vij[c]; }
        }
        *den_out = 1.0f;
        return 1;
    }

    // If profiling on val (pos >= 64), record exact attention weights by lag for Toeplitz R^2!
    if (tls_prof && pos >= 64) {
        int j_lo = (pos - lw + 1 > 0) ? (pos - lw + 1) : 0;
        float pk = sink;
        static __thread float sc_buf[2048];
        int n = pos - j_lo + 1;
        for (int k = 0; k < n; k++) {
            int j = j_lo + k;
            int js = j & kv_mask;
            const float *krj = kr + (g_base + js) * 32;
            const float *kij = ki + (g_base + js) * 32;
            float dot = 0;
            for (int c = 0; c < 32; c++) dot += rq_r[c] * krj[c] + rq_i[c] * kij[c];
            float sc = beta * dot - (g_now - G[g_base + js]);
            sc_buf[k] = sc;
            if (sc > pk) pk = sc;
        }
        double den = exp((double)(sink - pk));
        for (int k = 0; k < n; k++) { sc_buf[k] = expf(sc_buf[k] - pk); den += sc_buf[k]; }
        double invd = 1.0 / den;
        tls_prof->loc_sink[l][h] += exp((double)(sink - pk)) * invd;
        double far_m = 0.0, w2_tot = 0.0;
        for (int k = 0; k < n; k++) {
            int lag = (n - 1) - k;
            double w = (double)sc_buf[k] * invd;
            w2_tot += w * w;
            if (lag < EXT_LAG) {
                tls_prof->loc_wsum[l][h][lag] += w;
                tls_prof->loc_w2sum[l][h][lag] += w * w;
            } else {
                far_m += w;
            }
            int js = (j_lo + k) & kv_mask;
            const float *vrj = vr + (g_base + js) * 32;
            const float *vij = vi + (g_base + js) * 32;
            float wf = (float)w;
            for (int c = 0; c < 32; c++) { yr3[c] += wf * vrj[c]; yi3[c] += wf * vij[c]; }
        }
        tls_prof->loc_far[l][h] += far_m;
        tls_prof->loc_tot_w2[l][h] += w2_tot;
        *den_out = 1.0f;
        return 1;
    }
    return 0;
}

#define spinor_loc_hook(l, h, s, g_base, kv_mask, pos, lw, beta, sink, g_now, rqh, yr3, yi3, denp) \
    ({ float _rqr[32], _rqi[32]; for (int _c=0;_c<32;_c++){_rqr[_c]=(rqh)[_c].r;_rqi[_c]=(rqh)[_c].i;} \
       spinor_loc_hook_impl((l),(h),(s)->kr,(s)->ki,(s)->vr,(s)->vi,(s)->G,(g_base),(kv_mask),(pos),(lw),(beta),(sink),(g_now),_rqr,_rqi,(yr3),(yi3),(denp)); })

#include "spinor_cpu.h"

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct {
    const CModel *m; const uint8_t **files; int nf, len, loc_w, tid, nthr, rec, do_prof;
    float *rp; uint8_t *rt1;
    ProfAcc acc;
    double sbpb, skl; long long m1, tt;
} ExtArg;

static void *ext_worker(void *arg) {
    ExtArg *ea = (ExtArg *)arg;
    tls_prof = ea->do_prof ? &ea->acc : NULL;
    CState st; cstate_init(&st, ea->loc_w);
    float lg[CVOC];
    for (int fi = ea->tid; fi < ea->nf; fi += ea->nthr) {
        cstate_reset(&st, ea->m, 1);
        const uint8_t *buf = ea->files[fi];
        double sa = 0, skl = 0;
        for (int t = 0; t < ea->len; t++) {
            c_step(ea->m, &st, buf[t], lg);
            float mx = lg[0]; int am = 0;
            for (int v = 1; v < CVOC; v++) if (lg[v] > mx) { mx = lg[v]; am = v; }
            double p[CVOC], sm = 0;
            for (int v = 0; v < CVOC; v++) { p[v] = exp((double)(lg[v] - mx)); sm += p[v]; }
            double invs = 1.0 / sm; for (int v = 0; v < CVOC; v++) p[v] *= invs;
            sa += -log(p[buf[t + 1]] + 1e-30) / M_LN2;
            size_t roff = (size_t)fi * ea->len + t;
            if (ea->rec) {
                ea->rt1[roff] = (uint8_t)am;
                for (int v = 0; v < CVOC; v++) ea->rp[roff * CVOC + v] = (float)p[v];
            } else if (ea->rp) {
                if (am == ea->rt1[roff]) ea->m1++;
                const float *rp = ea->rp + roff * CVOC;
                double kl = 0;
                for (int v = 0; v < CVOC; v++) if (rp[v] > 1e-12) kl += rp[v] * log((rp[v] + 1e-30) / (p[v] + 1e-30));
                skl += kl / M_LN2;
            }
            ea->tt++;
        }
        ea->sbpb += sa / ea->len; ea->skl += skl / ea->len;
    }
    tls_prof = NULL;
    cstate_free(&st);
    return NULL;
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

int main(int argc, char **argv) {
    const char *ckpt = (argc > 1) ? argv[1] : "ckpts/blood_v7_6l_4k.bin";
    int len = 1024, loc_w = 1024;
    uint8_t *va_raw = NULL, *te_raw = NULL;
    const uint8_t *va_f[16], *te_f[16];
    assert(load_16("data/blood_val.bin",  len, &va_raw, va_f) == 16);
    assert(load_16("data/blood_test.bin", len, &te_raw, te_f) == 16);

    CModel m; cmodel_load(&m, ckpt);

    // PART 1: Profile EMA-8 & Local Attention strictly on blood_val.bin!
    double t0 = now_s();
    g_ext_mode = 0;
    pthread_t th[16]; ExtArg ea[16]; memset(ea, 0, sizeof ea);
    for (int i = 0; i < 16; i++) {
        ea[i].m = &m; ea[i].files = va_f; ea[i].nf = 16; ea[i].len = len; ea[i].loc_w = loc_w;
        ea[i].tid = i; ea[i].nthr = 16; ea[i].do_prof = 1;
        pthread_create(&th[i], NULL, ext_worker, &ea[i]);
    }
    ProfAcc tot; memset(&tot, 0, sizeof tot);
    for (int i = 0; i < 16; i++) {
        pthread_join(th[i], NULL);
        tot.n_tok += ea[i].acc.n_tok;
        for (int l = 0; l < 6; l++) for (int h = 0; h < 8; h++) {
            tot.ema_ent[l][h] += ea[i].acc.ema_ent[l][h];
            tot.ema_top1_mass[l][h] += ea[i].acc.ema_top1_mass[l][h];
            tot.loc_sink[l][h] += ea[i].acc.loc_sink[l][h];
            tot.loc_far[l][h] += ea[i].acc.loc_far[l][h];
            tot.loc_tot_w2[l][h] += ea[i].acc.loc_tot_w2[l][h];
            for (int k = 0; k < 8; k++) tot.ema_wsum[l][h][k] += ea[i].acc.ema_wsum[l][h][k];
            for (int k = 0; k < EXT_LAG; k++) {
                tot.loc_wsum[l][h][k] += ea[i].acc.loc_wsum[l][h][k];
                tot.loc_w2sum[l][h][k] += ea[i].acc.loc_w2sum[l][h][k];
            }
        }
    }
    double inv_n = 1.0 / (double)tot.n_tok;
    printf("==============================================================================================\n");
    printf("  SURGERY v6 (SYMBOLIC / LTI OPERATOR EXTRACTION): %s (val profile %.1fs)\n", ckpt, now_s() - t0);
    printf("==============================================================================================\n");
    printf("\n[1] VAL PROFILE OF ALL 48 HEADS: EMA-8 Tap Collapse & Local Attention Toeplitz R^2\n");
    printf("  L H | EMA: n_eff  top1%%  top1_tap | Local: sink%%  lag0%%  lag1%%  far16%%  Toep_R2 | Tag\n");
    int cnt_hi = 0, cnt_med = 0, cnt_ema_lt2 = 0;
    for (int l = 0; l < 6; l++) for (int h = 0; h < 8; h++) {
        int b1 = 0, b2 = 1;
        for (int k = 0; k < 8; k++) g_ema_bar[l][h][k] = (float)(tot.ema_wsum[l][h][k] * inv_n);
        for (int k = 0; k < 8; k++) if (g_ema_bar[l][h][k] > g_ema_bar[l][h][b1]) b1 = k;
        b2 = (b1 == 0) ? 1 : 0;
        for (int k = 0; k < 8; k++) if (k != b1 && g_ema_bar[l][h][k] > g_ema_bar[l][h][b2]) b2 = k;
        g_ema_top1[l][h] = b1; g_ema_top2[l][h] = b2;
        double neff = tot.ema_ent[l][h] * inv_n, t1m = 100.0 * tot.ema_top1_mass[l][h] * inv_n;
        if (neff < 2.0) cnt_ema_lt2++;

        double e_bar2 = 0.0, e_tot2 = tot.loc_tot_w2[l][h] * inv_n;
        for (int k = 0; k < EXT_LAG; k++) {
            double bw = tot.loc_wsum[l][h][k] * inv_n;
            g_loc_bar[l][h][k] = (float)bw;
            e_bar2 += bw * bw;
        }
        // Fraction of total squared attention energy captured by static 16-tap Toeplitz lag kernel:
        double r2 = (e_tot2 > 1e-12) ? (e_bar2 / e_tot2) : 0.0;
        g_loc_mask_hi[l][h]  = (r2 > 0.50) ? 1 : 0;
        g_loc_mask_med[l][h] = (r2 > 0.30) ? 1 : 0;
        if (g_loc_mask_hi[l][h]) cnt_hi++;
        if (g_loc_mask_med[l][h]) cnt_med++;
        const char *tag = (r2 > 0.50) ? "STATIC_CONV" : ((r2 > 0.30) ? "SEMI_CONV" : "CONTENT_ATTN");
        printf("  %d %d |      %4.2f  %5.1f%%    tap%d   |        %5.1f%% %5.1f%% %5.1f%%  %5.1f%%   %.3f  | %s\n",
               l, h, neff, t1m, b1,
               100.0*tot.loc_sink[l][h]*inv_n, 100.0*g_loc_bar[l][h][0], 100.0*g_loc_bar[l][h][1],
               100.0*tot.loc_far[l][h]*inv_n, r2, tag);
    }
    printf("  Summary: EMA n_eff<2.0: %d/48 | Local Toeplitz R^2>0.50: %d/48 | R^2>0.30: %d/48\n",
           cnt_ema_lt2, cnt_hi, cnt_med);
    fflush(stdout);

    // PART 2: Live Surgical Replacement Verification on LOCKED blood_test.bin!
    float *rp = (float *)malloc((size_t)16 * len * CVOC * sizeof(float));
    uint8_t *rt1 = (uint8_t *)malloc((size_t)16 * len);
    FILE *csv = fopen("runs/v7/surgery_extract_test.csv", "w"); assert(csv);
    fprintf(csv, "graft,bpb,dbpb,kl_bit,top1_pct,sec\n");
    printf("\n[2] LIVE CLOSED-FORM LTI GRAFT VERIFICATION ON LOCKED blood_test.bin (16x1024 B)\n");
    printf("  %-28s %9s %10s %9s %8s %6s\n", "Graft", "BPB", "dBPB", "KL(bit)", "Top1%", "Sec");

    struct { const char *name; int mode; int rec; } runs[] = {
        {"original",                  0, 1},
        {"ema_static_mean_LTI_48h",   1, 0},
        {"ema_top2_static_LTI_48h",   2, 0},
        {"ema_top1_static_LTI_48h",   3, 0},
        {"loc_toeplitz16_R2gt50",     4, 0},
        {"loc_toeplitz16_R2gt30",     5, 0},
        {"combo_emaLTI_plus_toep50",  7, 0},
        {"loc_ALL_48h_toeplitz16",    6, 0},
    };
    double base_bpb = 0;
    for (int ri = 0; ri < 8; ri++) {
        g_ext_mode = runs[ri].mode;
        double ts = now_s();
        memset(ea, 0, sizeof ea);
        for (int i = 0; i < 16; i++) {
            ea[i].m = &m; ea[i].files = te_f; ea[i].nf = 16; ea[i].len = len; ea[i].loc_w = loc_w;
            ea[i].tid = i; ea[i].nthr = 16; ea[i].rec = runs[ri].rec; ea[i].rp = rp; ea[i].rt1 = rt1;
            pthread_create(&th[i], NULL, ext_worker, &ea[i]);
        }
        double sb = 0, sk = 0; long long m1 = 0, tt = 0;
        for (int i = 0; i < 16; i++) { pthread_join(th[i], NULL); sb += ea[i].sbpb; sk += ea[i].skl; m1 += ea[i].m1; tt += ea[i].tt; }
        sb /= 16.0; sk /= 16.0; double t1p = runs[ri].rec ? 100.0 : (100.0*(double)m1/(double)tt);
        if (ri == 0) base_bpb = sb;
        printf("  %-28s %9.5f %+10.5f %9.5f %7.2f%% %5.1fs\n", runs[ri].name, sb, sb - base_bpb, sk, t1p, now_s() - ts);
        fprintf(csv, "%s,%.7f,%.7f,%.7f,%.3f,%.2f\n", runs[ri].name, sb, sb - base_bpb, sk, t1p, now_s() - ts);
        fflush(stdout);
    }
    fclose(csv); free(rp); free(rt1); free(va_raw); free(te_raw); cmodel_free(&m);
    return 0;
}
