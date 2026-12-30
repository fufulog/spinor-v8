// Weight-to-Math Surgery v1 (Pure CPU, ftlc-compiled):
// Canonical spectral, principal-axis, Lie-group, and delta-weight analysis of
// Spinor-V7 6L checkpoints (41,225,428 params) to identify pure-math replacement
// candidates and measure exact geometric shifts across 10k -> 4k -> coder_v2.
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { VOCAB = 256, D = 256, H = 8, DH32 = 32, F = 448, NL = 6, NG = 262144, NGD = 64, EMA_M = 8 };

typedef struct {
    size_t norm1, norm2, conv_r, conv_i, bilin_ar, bilin_ai, bilin_br, bilin_bi;
    size_t wqr, wkr, wvr, wor, wqi, wki, wvi, woi;
    size_t head_norm, raw_gamma, omega, eta;
    size_t ctrl_w, ctrl_wi, ctrl_b;
    size_t ema_zr, ema_zi, ema_alpha, ema_beta, ema_gain;
    size_t geo_pole, geo_gamma;
    size_t vlam;
    size_t q_sharp, k_sharp;
    size_t loc_omega, loc_beta, loc_gamma, loc_gain, loc_sink, loc_dg_wr, loc_dg_wi, loc_dg_b;
    size_t dirac_m, dirac_f;
    size_t fconv_r, fconv_i, fkerr_ar, fkerr_ai, fkerr_br, fkerr_bi;
    size_t kshift_r, kshift_i;
    size_t w1r, w2r, w3r, w1i, w2i, w3i, gate_b;
} LOff;

typedef struct {
    size_t emb_r, emb_i;
    size_t ng_tab_r, ng_tab_i, wngr, wngi, ng_bias, ng_wr, ng_wi;
    size_t wng1r, wng1i, ng1_bias, wngor, wngoi, ngo_bias;
    size_t depth_ar, depth_ai, norm_f;
    LOff L[NL];
    size_t ridge_log_lam, ridge_alpha, ridge_A0r, ridge_A0i;
    size_t n_params;
} V7Layout;

static size_t add_off(size_t *cur, size_t n) { size_t p = *cur; *cur += n; return p; }

static V7Layout v7_layout(void) {
    V7Layout m;
    memset(&m, 0, sizeof m);
    size_t c = 0;
    m.emb_r = add_off(&c, (size_t)VOCAB * D);
    m.emb_i = add_off(&c, (size_t)VOCAB * D);
    m.ng_tab_r = add_off(&c, (size_t)NG * NGD);
    m.ng_tab_i = add_off(&c, (size_t)NG * NGD);
    m.wngr = add_off(&c, (size_t)D * NGD);
    m.wngi = add_off(&c, (size_t)D * NGD);
    m.ng_bias = add_off(&c, 1);
    m.ng_wr = add_off(&c, 7);
    m.ng_wi = add_off(&c, 7);
    m.wng1r = add_off(&c, (size_t)D * NGD);
    m.wng1i = add_off(&c, (size_t)D * NGD);
    m.ng1_bias = add_off(&c, 1);
    m.wngor = add_off(&c, (size_t)D * NGD);
    m.wngoi = add_off(&c, (size_t)D * NGD);
    m.ngo_bias = add_off(&c, 1);
    m.depth_ar = add_off(&c, NL + 1);
    m.depth_ai = add_off(&c, NL + 1);
    m.norm_f = add_off(&c, D);
    for (int l = 0; l < NL; l++) {
        LOff *o = &m.L[l];
        o->norm1 = add_off(&c, D); o->norm2 = add_off(&c, D);
        o->conv_r = add_off(&c, D * 8); o->conv_i = add_off(&c, D * 8);
        o->bilin_ar = add_off(&c, D); o->bilin_ai = add_off(&c, D);
        o->bilin_br = add_off(&c, D); o->bilin_bi = add_off(&c, D);
        o->wqr = add_off(&c, D * D); o->wkr = add_off(&c, D * D);
        o->wvr = add_off(&c, D * D); o->wor = add_off(&c, D * D);
        o->wqi = add_off(&c, D * D); o->wki = add_off(&c, D * D);
        o->wvi = add_off(&c, D * D); o->woi = add_off(&c, D * D);
        o->head_norm = add_off(&c, D);
        int HP = H * (DH32 / 2);
        o->raw_gamma = add_off(&c, HP);
        o->omega = add_off(&c, HP * 3);
        o->eta = add_off(&c, HP * 3);
        o->ctrl_w = add_off(&c, H * D);
        o->ctrl_wi = add_off(&c, H * D);
        o->ctrl_b = add_off(&c, H);
        o->ema_zr = add_off(&c, H * EMA_M * DH32);
        o->ema_zi = add_off(&c, H * EMA_M * DH32);
        o->ema_alpha = add_off(&c, H * EMA_M);
        o->ema_beta = add_off(&c, H);
        o->ema_gain = add_off(&c, H);
        o->geo_pole = add_off(&c, H * 2 * DH32);
        o->geo_gamma = add_off(&c, H);
        if (l >= 1) o->vlam = add_off(&c, 1);
        o->q_sharp = add_off(&c, H); o->k_sharp = add_off(&c, H);
        o->loc_omega = add_off(&c, H * DH32);
        o->loc_beta = add_off(&c, H); o->loc_gamma = add_off(&c, H);
        o->loc_gain = add_off(&c, H); o->loc_sink = add_off(&c, H);
        o->loc_dg_wr = add_off(&c, H * D); o->loc_dg_wi = add_off(&c, H * D);
        o->loc_dg_b = add_off(&c, H);
        o->dirac_m = add_off(&c, 12); o->dirac_f = add_off(&c, 12);
        o->fconv_r = add_off(&c, D * 4); o->fconv_i = add_off(&c, D * 4);
        o->fkerr_ar = add_off(&c, D); o->fkerr_ai = add_off(&c, D);
        o->fkerr_br = add_off(&c, D); o->fkerr_bi = add_off(&c, D);
        o->kshift_r = add_off(&c, 3 * D); o->kshift_i = add_off(&c, 3 * D);
        o->w1r = add_off(&c, F * D); o->w2r = add_off(&c, F * D); o->w3r = add_off(&c, D * F);
        o->w1i = add_off(&c, F * D); o->w2i = add_off(&c, F * D); o->w3i = add_off(&c, D * F);
        o->gate_b = add_off(&c, F);
    }
    m.ridge_log_lam = add_off(&c, H);
    m.ridge_alpha = add_off(&c, H);
    m.ridge_A0r = add_off(&c, H * DH32 * DH32);
    m.ridge_A0i = add_off(&c, H * DH32 * DH32);
    m.n_params = c;
    return m;
}

static float *load_ckpt_cpu(const char *path, size_t expect_np) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    uint32_t hdr[4]; uint64_t np = 0;
    assert(fread(hdr, sizeof(uint32_t), 4, f) == 4 && fread(&np, sizeof(uint64_t), 1, f) == 1);
    assert(hdr[0] == 0x53504E31u && hdr[2] == D && hdr[3] == NL && np == expect_np);
    float *p = (float *)malloc(expect_np * sizeof(float));
    assert(p && fread(p, sizeof(float), expect_np, f) == expect_np);
    fclose(f);
    return p;
}

static double softplus(double x) { return x > 20.0 ? x : log1p(exp(x)); }
static double sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }

// Exact Hermitian 32x32 Jacobi eigensolver -> eigenvalues in descending order
// Uses real 64x64 block embedding [[Hr, -Hi], [Hi, Hr]] (each eigenvalue appears twice!)
static void svd_cx32(const double *Ar, const double *Ai, double sig[32]) {
    // Build Gram G = A^H A (32x32 Hermitian)
    double Hr[32][32], Hi[32][32];
    for (int i = 0; i < 32; i++) {
        for (int j = 0; j < 32; j++) {
            double sr = 0.0, si = 0.0;
            for (int k = 0; k < 32; k++) {
                // conj(A[k,i]) * A[k,j]
                double ar = Ar[k*32+i], ai = Ai[k*32+i];
                double br = Ar[k*32+j], bi = Ai[k*32+j];
                sr += ar*br + ai*bi;
                si += ar*bi - ai*br;
            }
            Hr[i][j] = sr; Hi[i][j] = si;
        }
    }
    // 64x64 real symmetric matrix S
    double S[64][64];
    for (int i = 0; i < 32; i++) {
        for (int j = 0; j < 32; j++) {
            S[i][j] = Hr[i][j];       S[i][j+32] = -Hi[i][j];
            S[i+32][j] = Hi[i][j];    S[i+32][j+32] = Hr[i][j];
        }
    }
    // Cyclic Jacobi sweeps on 64x64 real symmetric matrix
    for (int sw = 0; sw < 25; sw++) {
        double off = 0.0;
        for (int p = 0; p < 64; p++)
            for (int q = p + 1; q < 64; q++) off += S[p][q] * S[p][q];
        if (off < 1e-22) break;
        for (int p = 0; p < 64; p++) {
            for (int q = p + 1; q < 64; q++) {
                double apq = S[p][q];
                if (fabs(apq) < 1e-13) continue;
                double tau = (S[q][q] - S[p][p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                double app = S[p][p], aqq = S[q][q];
                S[p][p] = app - t * apq;
                S[q][q] = aqq + t * apq;
                S[p][q] = S[q][p] = 0.0;
                for (int r = 0; r < 64; r++) {
                    if (r == p || r == q) continue;
                    double arp = S[r][p], arq = S[r][q];
                    S[r][p] = S[p][r] = c * arp - s * arq;
                    S[r][q] = S[q][r] = s * arp + c * arq;
                }
            }
        }
    }
    double ev[64];
    for (int i = 0; i < 64; i++) ev[i] = S[i][i] > 0.0 ? S[i][i] : 0.0;
    // Sort descending
    for (int i = 0; i < 64; i++)
        for (int j = i + 1; j < 64; j++)
            if (ev[j] > ev[i]) { double tmp = ev[i]; ev[i] = ev[j]; ev[j] = tmp; }
    // Take pairs (2k, 2k+1)
    for (int k = 0; k < 32; k++) sig[k] = sqrt(0.5 * (ev[2*k] + ev[2*k+1]));
}

static void rel_diff_stats(const float *a, const float *b, size_t off, size_t n,
                           double *norm_a, double *norm_d) {
    double sa = 0.0, sd = 0.0;
    for (size_t i = 0; i < n; i++) {
        double va = a[off + i], vb = b[off + i], d = vb - va;
        sa += va * va; sd += d * d;
    }
    *norm_a += sa; *norm_d += sd;
}

int main(void) {
    V7Layout m = v7_layout();
    assert(m.n_params == 41225428ULL);
    float *w10 = load_ckpt_cpu("ckpts/blood_v7_6l_10k.bin", m.n_params);
    float *w4k = load_ckpt_cpu("ckpts/blood_v7_6l_4k.bin", m.n_params);
    float *wc2 = load_ckpt_cpu("ckpts/blood_v7_6l_coder_v2.bin", m.n_params);

    printf("==================================================================================\n");
    printf("  WEIGHT-TO-MATH SURGERY v1: CANONICAL SPECTRAL & DELTA AUDIT (Spinor-V7 6L)\n");
    printf("==================================================================================\n");

    // 1. Complex Ridge A0 Canonical SVD & Algebraic Structure
    printf("\n[1] COMPLEX RIDGE A0 CANONICAL SVD (V7-10K vs V7-4K vs Coder-v2)\n");
    printf("H   lam10  alp10  ||A0||  s1     s32    cond   r_eff  r90 r99  unit_err herm_err | d4k/||A0|| dc2/||A0|| d4k_r4%%\n");
    for (int h = 0; h < H; h++) {
        double Ar[1024], Ai[1024], d4r[1024], d4i[1024];
        double f2 = 0, d4_2 = 0, dc2_2 = 0, herm2 = 0;
        for (int i = 0; i < 1024; i++) {
            size_t ir = m.ridge_A0r + h * 1024 + i, ii = m.ridge_A0i + h * 1024 + i;
            Ar[i] = w10[ir]; Ai[i] = w10[ii];
            f2 += Ar[i]*Ar[i] + Ai[i]*Ai[i];
            d4r[i] = w4k[ir] - w10[ir]; d4i[i] = w4k[ii] - w10[ii];
            d4_2 += d4r[i]*d4r[i] + d4i[i]*d4i[i];
            double dr2 = wc2[ir] - w10[ir], di2 = wc2[ii] - w10[ii];
            dc2_2 += dr2*dr2 + di2*di2;
        }
        for (int r = 0; r < 32; r++) for (int c = 0; c < 32; c++) {
            double er = Ar[r*32+c] - Ar[c*32+r], ei = Ai[r*32+c] + Ai[c*32+r];
            herm2 += er*er + ei*ei;
        }
        double sig[32], dsig[32];
        svd_cx32(Ar, Ai, sig);
        svd_cx32(d4r, d4i, dsig);
        double s2sum = 0, s4sum = 0, ds2sum = 0, ds2_top4 = 0;
        for (int k = 0; k < 32; k++) {
            s2sum += sig[k]*sig[k]; s4sum += sig[k]*sig[k]*sig[k]*sig[k];
            ds2sum += dsig[k]*dsig[k];
            if (k < 4) ds2_top4 += dsig[k]*dsig[k];
        }
        double reff = (s2sum * s2sum) / (s4sum + 1e-30);
        int r90 = 32, r99 = 32; double acc = 0;
        for (int k = 0; k < 32; k++) {
            acc += sig[k]*sig[k];
            if (r90 == 32 && acc >= 0.90 * s2sum) r90 = k + 1;
            if (r99 == 32 && acc >= 0.99 * s2sum) r99 = k + 1;
        }
        // Unitary proximity: std(sig^2) / mean(sig^2) = ||A^H A - cI||_F / ||A^H A||_F
        double mean_ev = s2sum / 32.0, diff2 = 0.0;
        for (int k = 0; k < 32; k++) { double d = sig[k]*sig[k] - mean_ev; diff2 += d * d; }
        double uerr = sqrt(diff2 / (s4sum + 1e-30));
        double lam10 = 0.5 + softplus(w10[m.ridge_log_lam + h]);
        double alp10 = w10[m.ridge_alpha + h];
        printf("%d  %5.2f  %5.3f  %6.2f  %5.3f  %5.3f  %5.1f  %5.1f  %2d  %2d   %6.3f   %6.3f  |   %6.3f     %6.3f    %5.1f%%\n",
               h, lam10, alp10, sqrt(f2), sig[0], sig[31], sig[0]/(sig[31]+1e-9), reff, r90, r99,
               uerr, sqrt(herm2/(f2+1e-30)), sqrt(d4_2/f2), sqrt(dc2_2/f2), 100.0*ds2_top4/(ds2sum+1e-30));
    }

    // 2. Ortho SL(2,C) Rotor Geometry (Pure U(2) vs Hyperbolic Boost vs Contraction Half-Life)
    printf("\n[2] ORTHO SL(2,C) ROTOR LIE-GROUP AUDIT (6L x 8H x 16 = 768 rotors, V7-10K)\n");
    printf("L   mean_s1   min_s1  max_s1  median_t1/2  mean_smax(boost)  pure_U2(smax<1.05)  mean_|eta|/|om|\n");
    for (int l = 0; l < NL; l++) {
        LOff *o = &m.L[l];
        int HP = H * 16;
        double sum_s1 = 0, min_s1 = 1e9, max_s1 = 0, sum_smax = 0, sum_ratio = 0;
        double hls[128];
        int n_u2 = 0;
        for (int idx = 0; idx < HP; idx++) {
            double zxr = 0.5*w10[o->eta+idx*3+0], zxi = 0.5*w10[o->omega+idx*3+0];
            double zyr = 0.5*w10[o->eta+idx*3+1], zyi = 0.5*w10[o->omega+idx*3+1];
            double zzr = 0.5*w10[o->eta+idx*3+2], zzi = 0.5*w10[o->omega+idx*3+2];
            double en = sqrt(zxr*zxr+zyr*zyr+zzr*zzr), on = sqrt(zxi*zxi+zyi*zyi+zzi*zzi);
            sum_ratio += en / (on + 1e-6);
            double z2r = (zxr*zxr-zxi*zxi)+(zyr*zyr-zyi*zyi)+(zzr*zzr-zzi*zzi);
            double z2i = 2.0*(zxr*zxi+zyr*zyi+zzr*zzi);
            double mod = sqrt(z2r*z2r+z2i*z2i+1e-24);
            double zr = sqrt(0.5*fmax(mod+z2r, 0.0)), zi = sqrt(0.5*fmax(mod-z2r, 0.0));
            if (z2i < 0) zi = -zi;
            double czr = cosh(zr)*cos(zi), czi = sinh(zr)*sin(zi);
            double szr = sinh(zr)*cos(zi), szi = cosh(zr)*sin(zi);
            double z2a = zr*zr+zi*zi;
            double scr = z2a > 1e-6 ? (szr*zr+szi*zi)/z2a : (1.0+z2r/6.0);
            double sci = z2a > 1e-6 ? (szi*zr-szr*zi)/z2a : (z2i/6.0);
            double bxr = scr*zxr-sci*zxi, bxi = scr*zxi+sci*zxr;
            double byr = scr*zyr-sci*zyi, byi = scr*zyi+sci*zyr;
            double bzr = scr*zzr-sci*zzi, bzi = scr*zzi+sci*zzr;
            double m00r = czr+bzr, m00i = czi+bzi, m01r = bxr+byi, m01i = bxi-byr;
            double m10r = bxr-byi, m10i = bxi+byr, m11r = czr-bzr, m11i = czi-bzi;
            double f2 = m00r*m00r+m00i*m00i+m01r*m01r+m01i*m01i+m10r*m10r+m10i*m10i+m11r*m11r+m11i*m11i;
            double smax = 0.5*(sqrt(f2+2.0)+sqrt(fmax(f2-2.0,0.0)+1e-3));
            double g = softplus(w10[o->raw_gamma+idx]) + 1e-4;
            double s1 = exp(-g);
            sum_s1 += s1; if (s1 < min_s1) min_s1 = s1; if (s1 > max_s1) max_s1 = s1;
            sum_smax += smax; if (smax < 1.05) n_u2++;
            hls[idx] = log(2.0) / g;
        }
        // sort hls for median
        for (int i = 0; i < HP; i++) for (int j = i+1; j < HP; j++)
            if (hls[j] < hls[i]) { double t = hls[i]; hls[i] = hls[j]; hls[j] = t; }
        printf("%d    %.4f   %.4f  %.4f     %7.1f B         %.4f          %3d/128 (%4.1f%%)       %.3f\n",
               l, sum_s1/HP, min_s1, max_s1, hls[HP/2], sum_smax/HP, n_u2, 100.0*n_u2/HP, sum_ratio/HP);
    }

    // 3. Dirac SU(2) Mixing Geometry & vlam
    printf("\n[3] DIRAC SU(2) MIXING & RESIDUAL COUPLING (V7-10K)\n");
    printf("L   mix_theta(deg)  ffn_theta(deg)  |readL|/|readR|(mix)  |readL|/|readR|(ffn)  vlam\n");
    for (int l = 0; l < NL; l++) {
        LOff *o = &m.L[l];
        const float *dm = w10 + o->dirac_m, *df = w10 + o->dirac_f;
        double tm = dm[4] * 180.0 / 3.141592653589793, tf = df[4] * 180.0 / 3.141592653589793;
        double rml = hypot(dm[0], dm[1]), rmr = hypot(dm[2], dm[3]);
        double rfl = hypot(df[0], df[1]), rfr = hypot(df[2], df[3]);
        double vl = l ? 0.5 * sigmoid(w10[o->vlam]) : 0.0;
        printf("%d      %7.2f         %7.2f         %5.3f / %5.3f         %5.3f / %5.3f       %.4f\n",
               l, tm, tf, rml, rmr, rfl, rfr, vl);
    }

    // 4. Analytical-Family Head Audit (Prunable / Low-Gain / Sharp / EMA-Dominated)
    printf("\n[4] HEAD-LEVEL SURGERY CANDIDATE RANKING (48 heads, V7-10K -> V7-4K shift)\n");
    int n_low_ema = 0, n_low_loc = 0;
    printf("Smallest |ema_gain| heads (potential pruning candidates):\n");
    for (int l = 0; l < NL; l++) {
        LOff *o = &m.L[l];
        for (int h = 0; h < H; h++) {
            double eg = fabs(w10[o->ema_gain + h]), lg = fabs(w10[o->loc_gain + h]);
            if (eg < 0.08) n_low_ema++;
            if (lg < 0.15) n_low_loc++;
            if (eg < 0.05 || lg < 0.12) {
                printf("  L%d H%d: |ema_gain|=%.4f  |loc_gain|=%.4f  loc_beta=%.2f  loc_sink=%.2f  ctrl_b=%+.2f\n",
                       l, h, eg, lg, softplus(w10[o->loc_beta+h]), w10[o->loc_sink+h], w10[o->ctrl_b+h]);
            }
        }
    }
    printf("Summary: heads with |ema_gain|<0.08: %d/48 | heads with |loc_gain|<0.15: %d/48\n", n_low_ema, n_low_loc);

    // 5. Exact Delta-Weight Surgery by Parameter Group (10K -> 4K vs 10K -> Coder-v2)
    printf("\n[5] DELTA-WEIGHT SURGERY BY SUBSYSTEM (||W_new - W_10k|| / ||W_10k||)\n");
    printf("Subsystem            Params      ||W_10k||    d(V7-4K)%%   d(Coder-v2)%%   Ratio(4K/C2)\n");
    const char *gnames[] = {
        "emb (byte)", "ng_table (Z4)", "wng_proj", "depth/norm_f",
        "conv+bilin", "wqkv (mix)", "wo (mix)", "ortho_rot (SL2C)",
        "ctrl_gate", "ema (poles)", "loc_dg (decay)", "loc_scalars",
        "dirac_su2", "fconv+kshift", "ffn (w1/w2/w3)", "ridge_A0", "ridge_lam/alp"
    };
    double na_g[17]={0}, d4_g[17]={0}, dc_g[17]={0};
    size_t np_g[17]={0};
    #define ACC_G(id, off, cnt) do { \
        np_g[id] += (cnt); \
        rel_diff_stats(w10, w4k, (off), (cnt), &na_g[id], &d4_g[id]); \
        double _tmp=0; rel_diff_stats(w10, wc2, (off), (cnt), &_tmp, &dc_g[id]); \
    } while(0)
    ACC_G(0, m.emb_r, 2*(size_t)VOCAB*D);
    ACC_G(1, m.ng_tab_r, 2*(size_t)NG*NGD);
    ACC_G(2, m.wngr, 2*(size_t)D*NGD); ACC_G(2, m.wng1r, 2*(size_t)D*NGD); ACC_G(2, m.wngor, 2*(size_t)D*NGD);
    ACC_G(3, m.depth_ar, 2*(NL+1)+D);
    for (int l = 0; l < NL; l++) {
        LOff *o = &m.L[l];
        ACC_G(4, o->conv_r, 2*D*8 + 4*D);
        ACC_G(5, o->wqr, 3*D*D); ACC_G(5, o->wqi, 3*D*D);
        ACC_G(6, o->wor, D*D);   ACC_G(6, o->woi, D*D);
        ACC_G(7, o->raw_gamma, H*16*7);
        ACC_G(8, o->ctrl_w, 2*H*D + H);
        ACC_G(9, o->ema_zr, 2*H*EMA_M*DH32 + H*EMA_M + 2*H);
        ACC_G(10, o->loc_dg_wr, 2*H*D + H);
        ACC_G(11, o->loc_omega, H*DH32 + 4*H);
        ACC_G(12, o->dirac_m, 24);
        ACC_G(13, o->fconv_r, 2*D*4 + 4*D + 6*D);
        ACC_G(14, o->w1r, 3*F*D); ACC_G(14, o->w1i, 3*F*D + F);
    }
    ACC_G(15, m.ridge_A0r, 2*H*DH32*DH32);
    ACC_G(16, m.ridge_log_lam, 2*H);
    #undef ACC_G
    for (int g = 0; g < 17; g++) {
        double n10 = sqrt(na_g[g]), r4 = 100.0*sqrt(d4_g[g]/(na_g[g]+1e-30)), rc = 100.0*sqrt(dc_g[g]/(na_g[g]+1e-30));
        printf("%-18s %10zu   %9.2f     %6.2f%%       %6.2f%%        %5.2fx\n",
               gnames[g], np_g[g], n10, r4, rc, r4/(rc+1e-9));
    }

    free(w10); free(w4k); free(wc2);
    return 0;
}
