// Weight-to-Math Surgery v3 (Pillar B.2): Context-Response & Dynamical-System Identifier (`surgery_dyn`)
// Profiles live Spinor-V7 forward trajectories on real held-out Blood contexts (16-thread CPU, ftlc):
//   1. Layer-by-layer residual & Dirac stream geometry: ||h_L||, ||h_R||, cos(h_L, h_R),
//      step-size ratio ||dh_l||/||h_l||, and adjacent-layer velocity alignment cos(dh_l, dh_{l+1})
//      (distinguishing contractive iterative fixed points from heterogeneous feature maps!).
//   2. Live per-head component energy share (%Ortho, %EMA, %Local), Ortho overwrite gate E[sv],
//      and Ortho matrix M_{l,h}(t) Frobenius norm & top-1 singular-value rank-1 dominance (sigma1^2 / ||M||_F^2).
//   3. Automated "Nearest Analytical Family" classification across all 48 heads.
#define SPINOR_CPU_TAP
#include "spinor_cpu.h"
#include <pthread.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Power iteration for top singular value squared (sigma_1^2) of complex 32x32 matrix M
static double top_sv2_32(const float *Mr, const float *Mi) {
    double vr[CDH], vi[CDH], ur[CDH], ui[CDH];
    for (int i = 0; i < CDH; i++) { vr[i] = (double)((i % 5) - 2) * 0.25 + 0.1; vi[i] = (double)((i % 3) - 1) * 0.15; }
    double s2 = 0;
    for (int it = 0; it < 12; it++) {
        // u = M v
        double un2 = 0;
        for (int r = 0; r < CDH; r++) {
            double sr = 0, si = 0;
            for (int c = 0; c < CDH; c++) {
                sr += (double)Mr[r*CDH+c]*vr[c] - (double)Mi[r*CDH+c]*vi[c];
                si += (double)Mr[r*CDH+c]*vi[c] + (double)Mi[r*CDH+c]*vr[c];
            }
            ur[r] = sr; ui[r] = si; un2 += sr*sr + si*si;
        }
        if (un2 < 1e-24) return 0.0;
        double iu = 1.0 / sqrt(un2);
        for (int r = 0; r < CDH; r++) { ur[r] *= iu; ui[r] *= iu; }
        // v = M^H u
        double vn2 = 0;
        for (int c = 0; c < CDH; c++) {
            double sr = 0, si = 0;
            for (int r = 0; r < CDH; r++) {
                sr += (double)Mr[r*CDH+c]*ur[r] + (double)Mi[r*CDH+c]*ui[r];
                si += (double)Mr[r*CDH+c]*ui[r] - (double)Mi[r*CDH+c]*ur[r];
            }
            vr[c] = sr; vi[c] = si; vn2 += sr*sr + si*si;
        }
        s2 = vn2;
        if (vn2 < 1e-24) return 0.0;
        double iv = 1.0 / sqrt(vn2);
        for (int c = 0; c < CDH; c++) { vr[c] *= iv; vi[c] *= iv; }
    }
    return s2;
}

typedef struct {
    const CModel *m;
    const uint8_t **files;
    int nf, len, loc_w, tid, nthr;
    // Layer trajectory accumulators
    double norm_L[CNL + 1], norm_R[CNL + 1], cos_LR[CNL + 1];
    double step_ratio[CNL], cos_dhdh[CNL - 1], cos_hdh[CNL];
    // Per-head energy & Ortho state accumulators
    double e0[CNL][CH], e1[CNL][CH], e3[CNL][CH], sv[CNL][CH];
    double m_frob[CNL][CH], m_r1[CNL][CH];
    long long n_tok, n_msamp;
} DynArg;

static void *dyn_worker(void *arg) {
    DynArg *da = (DynArg *)arg;
    CState st;
    cstate_init(&st, da->loc_w);
    float logits[CVOC];
    for (int fi = da->tid; fi < da->nf; fi += da->nthr) {
        cstate_reset(&st, da->m, 1);
        const uint8_t *buf = da->files[fi];
        for (int t = 0; t < da->len; t++) {
            c_step(da->m, &st, buf[t], logits);
            if (t < 64) continue; // skip transient start-of-file warmup
            da->n_tok++;
            // Layer trajectory geometry on combined stream h_l = left_l + right_l
            double dh_r[CNL][CD], dh_i[CNL][CD], dh_n[CNL];
            for (int l = 0; l <= CNL; l++) {
                double nL = 0, nR = 0, dLR = 0;
                for (int d = 0; d < CD; d++) {
                    C2 L = st.tap_left[l][d], R = st.tap_right[l][d];
                    nL += c2_norm2(L); nR += c2_norm2(R);
                    dLR += L.r * R.r + L.i * R.i;
                }
                da->norm_L[l] += sqrt(nL);
                da->norm_R[l] += sqrt(nR);
                da->cos_LR[l] += dLR / (sqrt(nL * nR) + 1e-12);
            }
            for (int l = 0; l < CNL; l++) {
                double hn2 = 0, dn2 = 0, hdot = 0;
                for (int d = 0; d < CD; d++) {
                    double hr0 = st.tap_left[l][d].r + st.tap_right[l][d].r;
                    double hi0 = st.tap_left[l][d].i + st.tap_right[l][d].i;
                    double hr1 = st.tap_left[l+1][d].r + st.tap_right[l+1][d].r;
                    double hi1 = st.tap_left[l+1][d].i + st.tap_right[l+1][d].i;
                    double dr = hr1 - hr0, di = hi1 - hi0;
                    dh_r[l][d] = dr; dh_i[l][d] = di;
                    hn2 += hr0*hr0 + hi0*hi0; dn2 += dr*dr + di*di;
                    hdot += hr0*dr + hi0*di;
                }
                dh_n[l] = sqrt(dn2);
                da->step_ratio[l] += dh_n[l] / (sqrt(hn2) + 1e-12);
                da->cos_hdh[l] += hdot / (sqrt(hn2 * dn2) + 1e-12);
                if (l > 0) {
                    double dd = 0;
                    for (int d = 0; d < CD; d++) dd += dh_r[l-1][d]*dh_r[l][d] + dh_i[l-1][d]*dh_i[l][d];
                    da->cos_dhdh[l - 1] += dd / (dh_n[l - 1] * dh_n[l] + 1e-12);
                }
            }
            for (int l = 0; l < CNL; l++) for (int h = 0; h < CH; h++) {
                da->e0[l][h] += st.tap_y0[l][h];
                da->e1[l][h] += st.tap_y1[l][h];
                da->e3[l][h] += st.tap_y3[l][h];
                da->sv[l][h] += st.tap_sv[l][h];
            }
            // Sample Ortho M_{l,h}(t) spectrum every 64 tokens
            if ((t & 63) == 63) {
                da->n_msamp++;
                for (int l = 0; l < CNL; l++) for (int h = 0; h < CH; h++) {
                    const float *Mr = st.mr[l][h], *Mi = st.mi[l][h];
                    double f2 = 0;
                    for (int k = 0; k < 1024; k++) f2 += (double)Mr[k]*Mr[k] + (double)Mi[k]*Mi[k];
                    double s1_2 = top_sv2_32(Mr, Mi);
                    da->m_frob[l][h] += sqrt(f2);
                    da->m_r1[l][h] += (f2 > 1e-12) ? (s1_2 / f2) : 0.0;
                }
            }
        }
    }
    cstate_free(&st);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: surgery_dyn CKPT SPLIT [LEN=1024] [LOC_W=2048] [CSV_OUT]\n");
        return 1;
    }
    const char *ckpt = argv[1], *split = argv[2];
    int len = (argc > 3) ? atoi(argv[3]) : 1024;
    int loc_w = (argc > 4) ? atoi(argv[4]) : 2048;
    const char *csv_out = (argc > 5) ? argv[5] : NULL;
    char dpath[256];
    snprintf(dpath, sizeof dpath, "data/blood_%s.bin", split);
    FILE *f = fopen(dpath, "rb"); assert(f);
    fseek(f, 0, SEEK_END); size_t flen = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *raw = (uint8_t *)malloc(flen + 1); assert(raw && fread(raw, 1, flen, f) == flen); fclose(f);

    const uint8_t *files[16]; int nf = 0;
    for (size_t off = 0; off < flen && nf < 16; ) {
        size_t end = off;
        while (end < flen && raw[end] != 0) end++;
        if ((int)(end - off) >= len + 1) files[nf++] = raw + off;
        off = end + 1;
    }
    assert(nf == 16);

    CModel m;
    cmodel_load(&m, ckpt);
    double t0 = now_s();
    pthread_t th[16]; DynArg da[16];
    memset(da, 0, sizeof da);
    for (int i = 0; i < 16; i++) {
        da[i].m = &m; da[i].files = files; da[i].nf = nf; da[i].len = len; da[i].loc_w = loc_w;
        da[i].tid = i; da[i].nthr = 16;
        pthread_create(&th[i], NULL, dyn_worker, &da[i]);
    }
    DynArg tot; memset(&tot, 0, sizeof tot);
    for (int i = 0; i < 16; i++) {
        pthread_join(th[i], NULL);
        tot.n_tok += da[i].n_tok; tot.n_msamp += da[i].n_msamp;
        for (int l = 0; l <= CNL; l++) {
            tot.norm_L[l] += da[i].norm_L[l]; tot.norm_R[l] += da[i].norm_R[l]; tot.cos_LR[l] += da[i].cos_LR[l];
        }
        for (int l = 0; l < CNL; l++) {
            tot.step_ratio[l] += da[i].step_ratio[l]; tot.cos_hdh[l] += da[i].cos_hdh[l];
            if (l < CNL - 1) tot.cos_dhdh[l] += da[i].cos_dhdh[l];
            for (int h = 0; h < CH; h++) {
                tot.e0[l][h] += da[i].e0[l][h]; tot.e1[l][h] += da[i].e1[l][h];
                tot.e3[l][h] += da[i].e3[l][h]; tot.sv[l][h] += da[i].sv[l][h];
                tot.m_frob[l][h] += da[i].m_frob[l][h]; tot.m_r1[l][h] += da[i].m_r1[l][h];
            }
        }
    }
    double dt = now_s() - t0;
    double it = 1.0 / (double)tot.n_tok, im = 1.0 / (double)tot.n_msamp;

    printf("==============================================================================================\n");
    printf("  SURGERY_DYN (LIVE TRAJECTORY & DYNAMICAL IDENTIFIER): %s (%s, 16x%d B, %.1fs)\n", ckpt, split, len, dt);
    printf("==============================================================================================\n");
    printf("\n[1] LAYER TRAJECTORY & DIRAC STREAM GEOMETRY (Looped-Transformer Fixed-Point Diagnostic)\n");
    printf("  Stage      ||h_L||    ||h_R||   cos(L,R)  ||dh||/||h||  cos(h,dh)  cos(dh_l,dh_{l+1})\n");
    for (int l = 0; l <= CNL; l++) {
        if (l < CNL) {
            printf("  L%d->L%d    %8.3f   %8.3f    %+.4f       %.4f      %+.4f",
                   l, l+1, tot.norm_L[l]*it, tot.norm_R[l]*it, tot.cos_LR[l]*it,
                   tot.step_ratio[l]*it, tot.cos_hdh[l]*it);
            if (l < CNL - 1) printf("         %+.4f\n", tot.cos_dhdh[l]*it);
            else printf("            --\n");
        } else {
            printf("  Out(L6)   %8.3f   %8.3f    %+.4f          --          --            --\n",
                   tot.norm_L[l]*it, tot.norm_R[l]*it, tot.cos_LR[l]*it);
        }
    }

    printf("\n[2] PER-HEAD LIVE COMPONENT ENERGY & ORTHO STATE RANK-1 SPECTRUM (48 heads)\n");
    printf("  L H |  %%Ortho   %%EMA  %%Local |  |eg|   E[sv]  ||M||_F  r1(s1^2/F^2) | Family\n");
    int cnt_dead_ema = 0, cnt_ortho_dom = 0, cnt_loc_dom = 0, cnt_ema_dom = 0, cnt_r1_high = 0;
    FILE *cf = csv_out ? fopen(csv_out, "w") : NULL;
    if (cf) fprintf(cf, "layer,head,pct_ortho,pct_ema,pct_local,abs_eg,mean_sv,m_frob,m_r1_frac,family\n");
    for (int l = 0; l < CNL; l++) {
        for (int h = 0; h < CH; h++) {
            double o = tot.e0[l][h]*it, e = tot.e1[l][h]*it, lo = tot.e3[l][h]*it;
            double s = o + e + lo + 1e-12;
            double po = 100.0*o/s, pe = 100.0*e/s, pl = 100.0*lo/s;
            double aeg = fabs((double)m.L[l].eg[h]);
            double msv = tot.sv[l][h]*it, mf = tot.m_frob[l][h]*im, r1 = tot.m_r1[l][h]*im;
            if (pe < 3.0) cnt_dead_ema++;
            if (r1 > 0.50) cnt_r1_high++;
            const char *fam = "MIXED";
            if (po >= 60.0) { fam = (r1 > 0.50) ? "ORTHO_RANK1" : "ORTHO_FULL"; cnt_ortho_dom++; }
            else if (pl >= 60.0) { fam = "LOCAL_ATTN"; cnt_loc_dom++; }
            else if (pe >= 40.0) { fam = "EMA_DOM"; cnt_ema_dom++; }
            else if (pe < 3.0) fam = "ORTHO+LOC(noEMA)";
            printf("  %d %d |  %5.1f%%  %5.1f%%  %5.1f%% | %.3f   %.3f   %6.2f      %.3f      | %s\n",
                   l, h, po, pe, pl, aeg, msv, mf, r1, fam);
            if (cf) fprintf(cf, "%d,%d,%.3f,%.3f,%.3f,%.5f,%.5f,%.5f,%.5f,%s\n",
                            l, h, po, pe, pl, aeg, msv, mf, r1, fam);
        }
    }
    if (cf) fclose(cf);
    printf("\n[3] AUTOMATED FAMILY SUMMARY (48 heads):\n");
    printf("  EMA < 3%% live energy: %d/48 | Ortho-dominant (>=60%%): %d/48 | Local-dominant (>=60%%): %d/48 | EMA-dominant (>=40%%): %d/48 | Ortho M rank-1 (>50%% energy in s1): %d/48\n",
           cnt_dead_ema, cnt_ortho_dom, cnt_loc_dom, cnt_ema_dom, cnt_r1_high);
    free(raw); cmodel_free(&m);
    return 0;
}
