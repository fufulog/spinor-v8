// Zero-shock hot-plug of Krohn-Rhodes Spin(4) bi-quaternion rotors vs Abelian U(1)
// onto frozen 41.2M Spinor-V7-4K (W=4096) cached trajectories + orthogonality with DUAL_TRI.
#include "v7io.h"
#include "associative.h"
#include "transport.h"
#include <omp.h>
#include <ctype.h>

enum { M_AB12 = 0, M_SP4 = 1, M_SP8 = 2, MAX_H = 12, MAX_RD = 32, BPTT_CHUNK = 128 };

typedef struct {
    int mode, H, rdim, np;
    int o_ql, o_qr, o_u, o_rg, o_s0, o_ro;
    const char *name;
    float *p, *g, *m, *v;
} HotRot;

static inline float hsig(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline void hqmul(const float a[4], const float b[4], float c[4]) {
    c[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    c[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    c[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    c[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}
static inline void hqmul_bwd(const float a[4], const float b[4], const float dc[4],
                             float da[4], float db[4]) {
    da[0] +=  dc[0]*b[0] + dc[1]*b[1] + dc[2]*b[2] + dc[3]*b[3];
    da[1] += -dc[0]*b[1] + dc[1]*b[0] - dc[2]*b[3] + dc[3]*b[2];
    da[2] += -dc[0]*b[2] + dc[1]*b[3] + dc[2]*b[0] - dc[3]*b[1];
    da[3] += -dc[0]*b[3] - dc[1]*b[2] + dc[2]*b[1] + dc[3]*b[0];
    db[0] +=  dc[0]*a[0] + dc[1]*a[1] + dc[2]*a[2] + dc[3]*a[3];
    db[1] += -dc[0]*a[1] + dc[1]*a[0] + dc[2]*a[3] - dc[3]*a[2];
    db[2] += -dc[0]*a[2] - dc[1]*a[3] + dc[2]*a[0] + dc[3]*a[1];
    db[3] += -dc[0]*a[3] + dc[1]*a[2] - dc[2]*a[1] + dc[3]*a[0];
}
static inline void hnorm_f(const float *x, float *y, int d, float *inv) {
    float n2 = 1e-12f;
    for (int i = 0; i < d; i++) n2 += x[i] * x[i];
    float iv = 1.0f / sqrtf(n2);
    *inv = iv;
    for (int i = 0; i < d; i++) y[i] = x[i] * iv;
}
static inline void hnorm_b(const float *y, float inv, const float *dy, float *dx, int d) {
    float dot = 0;
    for (int i = 0; i < d; i++) dot += y[i] * dy[i];
    for (int i = 0; i < d; i++) dx[i] += (dy[i] - dot * y[i]) * inv;
}

typedef struct { uint64_t s; } HRng;
static inline uint64_t hrng_u(HRng *r) {
    uint64_t x = r->s += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline float hgauss(HRng *r) {
    float u = (float)((hrng_u(r) >> 40) * (1.0 / 16777216.0)) + 1e-7f;
    float v = (float)((hrng_u(r) >> 40) * (1.0 / 16777216.0));
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}

static void hrot_init(HotRot *h, int mode, uint64_t seed) {
    memset(h, 0, sizeof *h);
    h->mode = mode;
    int o = 0;
    if (mode == M_AB12) {
        h->name = "ab_u1_12"; h->H = 12; h->rdim = 24;
        h->o_ql = o; o += 256 * h->H;
        h->o_u  = o; o += 256 * h->H * 2;
        h->o_rg = o; o += 256 * h->H;
        h->o_s0 = o; o += h->H * 2;
        h->o_ro = o; o += 256 * h->rdim;
    } else {
        h->H = (mode == M_SP4) ? 4 : 8;
        h->name = (mode == M_SP4) ? "spin4_kr_h4" : "spin4_kr_h8";
        h->rdim = 4 * h->H;
        h->o_ql = o; o += 256 * h->H * 4;
        h->o_qr = o; o += 256 * h->H * 4;
        h->o_u  = o; o += 256 * h->H * 4;
        h->o_rg = o; o += 256 * h->H;
        h->o_s0 = o; o += h->H * 4;
        h->o_ro = o; o += 256 * h->rdim;
    }
    h->np = o;
    h->p = calloc(h->np, 4); h->g = calloc(h->np, 4);
    h->m = calloc(h->np, 4); h->v = calloc(h->np, 4);
    assert(h->p && h->g && h->m && h->v);
    HRng r = {seed};
    if (mode == M_AB12) {
        for (int i = 0; i < 256 * h->H; i++) h->p[h->o_ql + i] = hgauss(&r) * 0.5f;
        for (int i = 0; i < 256 * h->H * 2; i++) h->p[h->o_u + i] = hgauss(&r);
        for (int i = 0; i < 256 * h->H; i++) h->p[h->o_rg + i] = -2.0f;
        for (int i = 0; i < h->H * 2; i++) h->p[h->o_s0 + i] = hgauss(&r);
    } else {
        for (int i = 0; i < 256 * h->H; i++) {
            h->p[h->o_ql + 4 * i] = 1.0f; h->p[h->o_qr + 4 * i] = 1.0f;
            for (int k = 1; k < 4; k++) {
                h->p[h->o_ql + 4 * i + k] = hgauss(&r) * 0.25f;
                h->p[h->o_qr + 4 * i + k] = hgauss(&r) * 0.25f;
            }
        }
        for (int i = 0; i < 256 * h->H * 4; i++) h->p[h->o_u + i] = hgauss(&r);
        for (int i = 0; i < 256 * h->H; i++) h->p[h->o_rg + i] = -2.0f;
        for (int i = 0; i < h->H * 4; i++) h->p[h->o_s0 + i] = hgauss(&r);
    }
    // W_ro = 0 -> exact zero shock!
}

static void hrot_free(HotRot *h) { free(h->p); free(h->g); free(h->m); free(h->v); }

static void step_state_fwd(const HotRot *h, const float *p, uint8_t v, const float *s_in, float *s_out) {
    int H = h->H;
    if (h->mode == M_AB12) {
        for (int j = 0; j < H; j++) {
            float th = p[h->o_ql + v * H + j], cs = cosf(th), sn = sinf(th);
            float sr = s_in[2 * j], si = s_in[2 * j + 1];
            float rr = cs * sr - sn * si, ri = sn * sr + cs * si;
            float u[2], iu, inv; hnorm_f(p + h->o_u + (v * H + j) * 2, u, 2, &iu);
            float r = hsig(p[h->o_rg + v * H + j]);
            float pre[2] = {(1.0f - r) * rr + r * u[0], (1.0f - r) * ri + r * u[1]};
            hnorm_f(pre, s_out + 2 * j, 2, &inv);
        }
    } else {
        for (int j = 0; j < H; j++) {
            float ql[4], qr[4], u[4], qrc[4], tmp[4], rot[4], pre[4], iv;
            hnorm_f(p + h->o_ql + (v * H + j) * 4, ql, 4, &iv);
            hnorm_f(p + h->o_qr + (v * H + j) * 4, qr, 4, &iv);
            hnorm_f(p + h->o_u  + (v * H + j) * 4, u,  4, &iv);
            qrc[0] = qr[0]; qrc[1] = -qr[1]; qrc[2] = -qr[2]; qrc[3] = -qr[3];
            hqmul(ql, s_in + 4 * j, tmp);
            hqmul(tmp, qrc, rot);
            float r = hsig(p[h->o_rg + v * H + j]);
            for (int k = 0; k < 4; k++) pre[k] = (1.0f - r) * rot[k] + r * u[k];
            hnorm_f(pre, s_out + 4 * j, 4, &iv);
        }
    }
}

// Forward + truncated-BPTT (chunk=128) on one 4,096-byte file with warm prefix x[-4096..-1].
// Returns sum NLL in nats over the 4,096 targets. If `out_nll != NULL`, fills per-token nats.
static double file_fwd_bwd(const HotRot *h, const float *p, const uint8_t *x, const float *logits,
                           int warm_len, int T, float *grad, double *out_nll) {
    int H = h->H, RD = h->rdim;
    float s_cur[MAX_RD], s_nxt[MAX_RD];
    // Init s0
    if (h->mode == M_AB12) {
        for (int j = 0; j < H; j++) { float iv; hnorm_f(p + h->o_s0 + 2 * j, s_cur + 2 * j, 2, &iv); }
    } else {
        for (int j = 0; j < H; j++) { float iv; hnorm_f(p + h->o_s0 + 4 * j, s_cur + 4 * j, 4, &iv); }
    }
    // Warm-synchronize rotor over preceding block x[-warm_len..-1] (no grad needed on warm prefix)
    for (int t = -warm_len; t < 0; t++) {
        step_state_fwd(h, p, x[t], s_cur, s_nxt);
        memcpy(s_cur, s_nxt, RD * sizeof(float));
    }

    double tot_nats = 0.0;
    const float *W = p + h->o_ro;

    if (!grad) {
        for (int t = 0; t < T; t++) {
            step_state_fwd(h, p, x[t], s_cur, s_nxt);
            memcpy(s_cur, s_nxt, RD * sizeof(float));
            const float *z = logits + (size_t)t * 256;
            double lg[256], mx = -1e30;
            for (int c = 0; c < 256; c++) {
                const float *wc = W + c * RD;
                double s = (double)z[c];
                for (int j = 0; j < RD; j++) s += (double)wc[j] * (double)s_cur[j];
                lg[c] = s; if (s > mx) mx = s;
            }
            double den = 0;
            for (int c = 0; c < 256; c++) den += exp(lg[c] - mx);
            double nll = mx - lg[x[t + 1]] + log(den);
            tot_nats += nll;
            if (out_nll) out_nll[t] = nll;
        }
        return tot_nats;
    }

    // Truncated BPTT over chunks of BPTT_CHUNK = 128
    float sc[BPTT_CHUNK + 1][MAX_RD];
    float qlc[BPTT_CHUNK][MAX_H][4], iqlc[BPTT_CHUNK][MAX_H];
    float qrc[BPTT_CHUNK][MAX_H][4], iqrc[BPTT_CHUNK][MAX_H];
    float tmpc[BPTT_CHUNK][MAX_H][4], unc[BPTT_CHUNK][MAX_H][4], iunc[BPTT_CHUNK][MAX_H];
    float rgc[BPTT_CHUNK][MAX_H], snic[BPTT_CHUNK][MAX_H];
    float abc[BPTT_CHUNK][MAX_H], absn[BPTT_CHUNK][MAX_H], abu[BPTT_CHUNK][MAX_H][2], abiu[BPTT_CHUNK][MAX_H];
    float dfeat[BPTT_CHUNK][MAX_RD];

    for (int t0 = 0; t0 < T; t0 += BPTT_CHUNK) {
        int clen = (T - t0 < BPTT_CHUNK) ? (T - t0) : BPTT_CHUNK;
        memcpy(sc[0], s_cur, RD * sizeof(float));
        for (int k = 0; k < clen; k++) {
            uint8_t v = x[t0 + k];
            if (h->mode == M_AB12) {
                for (int j = 0; j < H; j++) {
                    float th = p[h->o_ql + v * H + j], cs = cosf(th), sn = sinf(th);
                    abc[k][j] = cs; absn[k][j] = sn;
                    float sr = sc[k][2 * j], si = sc[k][2 * j + 1];
                    float rr = cs * sr - sn * si, ri = sn * sr + cs * si;
                    hnorm_f(p + h->o_u + (v * H + j) * 2, abu[k][j], 2, &abiu[k][j]);
                    float r = hsig(p[h->o_rg + v * H + j]); rgc[k][j] = r;
                    float pre[2] = {(1.0f - r) * rr + r * abu[k][j][0], (1.0f - r) * ri + r * abu[k][j][1]};
                    hnorm_f(pre, sc[k + 1] + 2 * j, 2, &snic[k][j]);
                }
            } else {
                for (int j = 0; j < H; j++) {
                    float qrcj[4], rot[4], pre[4];
                    hnorm_f(p + h->o_ql + (v * H + j) * 4, qlc[k][j], 4, &iqlc[k][j]);
                    hnorm_f(p + h->o_qr + (v * H + j) * 4, qrc[k][j], 4, &iqrc[k][j]);
                    hnorm_f(p + h->o_u  + (v * H + j) * 4, unc[k][j], 4, &iunc[k][j]);
                    qrcj[0] = qrc[k][j][0]; qrcj[1] = -qrc[k][j][1]; qrcj[2] = -qrc[k][j][2]; qrcj[3] = -qrc[k][j][3];
                    hqmul(qlc[k][j], sc[k] + 4 * j, tmpc[k][j]);
                    hqmul(tmpc[k][j], qrcj, rot);
                    float r = hsig(p[h->o_rg + v * H + j]); rgc[k][j] = r;
                    for (int i = 0; i < 4; i++) pre[i] = (1.0f - r) * rot[i] + r * unc[k][j][i];
                    hnorm_f(pre, sc[k + 1] + 4 * j, 4, &snic[k][j]);
                }
            }
            const float *z = logits + (size_t)(t0 + k) * 256;
            const float *st = sc[k + 1];
            double lg[256], mx = -1e30;
            for (int c = 0; c < 256; c++) {
                const float *wc = W + c * RD;
                double s = (double)z[c];
                for (int j = 0; j < RD; j++) s += (double)wc[j] * (double)st[j];
                lg[c] = s; if (s > mx) mx = s;
            }
            double den = 0, pr[256];
            for (int c = 0; c < 256; c++) { pr[c] = exp(lg[c] - mx); den += pr[c]; }
            double invd = 1.0 / den;
            int y = x[t0 + k + 1];
            double nll = mx - lg[y] + log(den);
            tot_nats += nll;
            if (out_nll) out_nll[t0 + k] = nll;
            memset(dfeat[k], 0, RD * sizeof(float));
            float *gW = grad + h->o_ro;
            for (int c = 0; c < 256; c++) {
                float dz = (float)(pr[c] * invd - (c == y ? 1.0 : 0.0));
                const float *wc = W + c * RD;
                float *gwc = gW + c * RD;
                for (int j = 0; j < RD; j++) { gwc[j] += dz * st[j]; dfeat[k][j] += dz * wc[j]; }
            }
        }
        memcpy(s_cur, sc[clen], RD * sizeof(float));
        float ds[MAX_RD] = {0};
        for (int k = clen - 1; k >= 0; k--) {
            uint8_t v = x[t0 + k];
            for (int j = 0; j < RD; j++) ds[j] += dfeat[k][j];
            if (h->mode == M_AB12) {
                for (int j = 0; j < H; j++) {
                    float dpre[2] = {0};
                    hnorm_b(sc[k + 1] + 2 * j, snic[k][j], ds + 2 * j, dpre, 2);
                    float r = rgc[k][j], cs = abc[k][j], sn = absn[k][j];
                    float sr = sc[k][2 * j], si = sc[k][2 * j + 1];
                    float rr = cs * sr - sn * si, ri = sn * sr + cs * si;
                    float dr = dpre[0] * (abu[k][j][0] - rr) + dpre[1] * (abu[k][j][1] - ri);
                    grad[h->o_rg + v * H + j] += dr * r * (1.0f - r);
                    float du[2] = {dpre[0] * r, dpre[1] * r};
                    hnorm_b(abu[k][j], abiu[k][j], du, grad + h->o_u + (v * H + j) * 2, 2);
                    float drr = dpre[0] * (1.0f - r), dri = dpre[1] * (1.0f - r);
                    grad[h->o_ql + v * H + j] += drr * (-sn * sr - cs * si) + dri * (cs * sr - sn * si);
                    ds[2 * j]     = drr * cs + dri * sn;
                    ds[2 * j + 1] = -drr * sn + dri * cs;
                }
            } else {
                for (int j = 0; j < H; j++) {
                    float dpre[4] = {0}, rot[4], drot[4], du[4];
                    float qrcj[4] = {qrc[k][j][0], -qrc[k][j][1], -qrc[k][j][2], -qrc[k][j][3]};
                    hqmul(tmpc[k][j], qrcj, rot);
                    hnorm_b(sc[k + 1] + 4 * j, snic[k][j], ds + 4 * j, dpre, 4);
                    float r = rgc[k][j], dr = 0;
                    for (int i = 0; i < 4; i++) {
                        dr += dpre[i] * (unc[k][j][i] - rot[i]);
                        du[i] = dpre[i] * r;
                        drot[i] = dpre[i] * (1.0f - r);
                    }
                    grad[h->o_rg + v * H + j] += dr * r * (1.0f - r);
                    hnorm_b(unc[k][j], iunc[k][j], du, grad + h->o_u + (v * H + j) * 4, 4);
                    float dtmp[4] = {0}, dqrc[4] = {0}, dql[4] = {0}, ds_prev[4] = {0};
                    hqmul_bwd(tmpc[k][j], qrcj, drot, dtmp, dqrc);
                    float dqr[4] = {dqrc[0], -dqrc[1], -dqrc[2], -dqrc[3]};
                    hqmul_bwd(qlc[k][j], sc[k] + 4 * j, dtmp, dql, ds_prev);
                    hnorm_b(qlc[k][j], iqlc[k][j], dql, grad + h->o_ql + (v * H + j) * 4, 4);
                    hnorm_b(qrc[k][j], iqrc[k][j], dqr, grad + h->o_qr + (v * H + j) * 4, 4);
                    memcpy(ds + 4 * j, ds_prev, 16);
                }
            }
        }
    }
    return tot_nats;
}

static Study7 *open_warm_panel(const char *part, int w) {
    Study7 *s = open7(part, w);
    int n = 0;
    for (int i = 0; i < s->n; i++) if (s->a[i].external) s->a[n++] = s->a[i];
    s->n = n;
    snprintf(s->split, sizeof s->split, "warm%s", part);
    return s;
}

static void verify_hrot(int mode, const uint8_t *x, const float *lg) {
    HotRot h; hrot_init(&h, mode, 123);
    // 1. Zero-shock check
    double b0 = 0;
    for (int t = 0; t < BPTT_CHUNK; t++) { double pr[256]; b0 += distribution(lg + t * 256, x[t + 1], pr); }
    double l0 = file_fwd_bwd(&h, h.p, x, lg, 0, BPTT_CHUNK, NULL, NULL);
    assert(fabs(l0 - b0) < 1e-9);
    // 2. Gradcheck on active blocks with perturbed W_ro
    HRng r = {999};
    for (int i = 0; i < 256 * h.rdim; i++) h.p[h.o_ro + i] = hgauss(&r) * 0.1f;
    file_fwd_bwd(&h, h.p, x, lg, 0, BPTT_CHUNK, h.g, NULL);
    int starts[5] = {h.o_ql, h.o_qr, h.o_u, h.o_rg, h.o_ro};
    int lens[5];
    if (mode == M_AB12) {
        int L[5] = {256*h.H, 0, 256*h.H*2, 256*h.H, 256*h.rdim}; memcpy(lens, L, sizeof L);
    } else {
        int L[5] = {256*h.H*4, 256*h.H*4, 256*h.H*4, 256*h.H, 256*h.rdim}; memcpy(lens, L, sizeof L);
    }
    double mr = 0;
    for (int b = 0; b < 5; b++) {
        if (!lens[b]) continue;
        int best = starts[b];
        for (int i = starts[b]; i < starts[b] + lens[b]; i++)
            if (fabsf(h.g[i]) > fabsf(h.g[best])) best = i;
        float orig = h.p[best], eps = 3e-4f;
        h.p[best] = orig + eps; double hi = file_fwd_bwd(&h, h.p, x, lg, 0, BPTT_CHUNK, NULL, NULL);
        h.p[best] = orig - eps; double lo = file_fwd_bwd(&h, h.p, x, lg, 0, BPTT_CHUNK, NULL, NULL);
        h.p[best] = orig;
        double fd = (hi - lo) / ((double)(orig + eps) - (double)(orig - eps));
        double rel = fabs(fd - h.g[best]) / fmax(0.01, fabs(fd) + fabs(h.g[best]));
        if (rel > mr) mr = rel;
        assert(isfinite(fd) && rel < 5e-3);
    }
    printf("verify %-12s np=%5d rdim=%2d zero_shock=%.2e grad_rel=%.3e\n",
           h.name, h.np, h.rdim, fabs(l0 - b0), mr);
    hrot_free(&h);
}

// Compute 4x4 SO(4) rotation matrix for bi-quaternion (qL, qR) acting on v -> qL * v * conj(qR)
static void biquat_mat(const float ql[4], const float qr[4], float R[4][4]) {
    float qrc[4] = {qr[0], -qr[1], -qr[2], -qr[3]};
    for (int col = 0; col < 4; col++) {
        float e[4] = {0}, t[4], o[4]; e[col] = 1.0f;
        hqmul(ql, e, t); hqmul(t, qrc, o);
        for (int row = 0; row < 4; row++) R[row][col] = o[row];
    }
}

static void inspect_spin4_algebra(const HotRot *h) {
    if (h->mode == M_AB12) return;
    int H = h->H;
    // Report mean reset gate r(b) for key Blood syntax bytes vs alphanumerics
    const char *delims = "{}()[];\n\"'/,.:= ";
    printf("  [Mech %s] byte reset gates r(b) (mean across %d heads):\n    ", h->name, H);
    for (int k = 0; delims[k]; k++) {
        uint8_t b = (uint8_t)delims[k];
        double rsum = 0;
        for (int j = 0; j < H; j++) rsum += hsig(h->p[h->o_rg + b * H + j]);
        if (b == '\n') printf("\\n:%.2f ", rsum / H);
        else if (b == ' ') printf("SP:%.2f ", rsum / H);
        else printf("%c:%.2f ", b, rsum / H);
    }
    double r_alpha = 0; int na = 0;
    for (int b = 'a'; b <= 'z'; b++) {
        for (int j = 0; j < H; j++) r_alpha += hsig(h->p[h->o_rg + b * H + j]);
        na++;
    }
    printf("a-z:%.2f\n", r_alpha / (na * H));
    // Non-commutativity ||R(a)R(b) - R(b)R(a)||_F on delimiter pairs
    const char pairs[4][2] = {{'{', '('}, {'{', '}'}, {'(', '"'}, {';', '\n'}};
    printf("  [Mech %s] non-commutativity ||[R(a),R(b)]||_F (max head):", h->name);
    for (int pi = 0; pi < 4; pi++) {
        uint8_t a = (uint8_t)pairs[pi][0], b = (uint8_t)pairs[pi][1];
        double max_c = 0;
        for (int j = 0; j < H; j++) {
            float qla[4], qra[4], qlb[4], qrb[4], iv, Ra[4][4], Rb[4][4];
            hnorm_f(h->p + h->o_ql + (a * H + j) * 4, qla, 4, &iv);
            hnorm_f(h->p + h->o_qr + (a * H + j) * 4, qra, 4, &iv);
            hnorm_f(h->p + h->o_ql + (b * H + j) * 4, qlb, 4, &iv);
            hnorm_f(h->p + h->o_qr + (b * H + j) * 4, qrb, 4, &iv);
            biquat_mat(qla, qra, Ra); biquat_mat(qlb, qrb, Rb);
            double f2 = 0;
            for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) {
                double ab = 0, ba = 0;
                for (int k = 0; k < 4; k++) { ab += Ra[r][k] * Rb[k][c]; ba += Rb[r][k] * Ra[k][c]; }
                f2 += (ab - ba) * (ab - ba);
            }
            if (sqrt(f2) > max_c) max_c = sqrt(f2);
        }
        printf(" [%c,%c]=%.3f", a == '\n' ? 'N' : a, b == '\n' ? 'N' : b, max_c);
    }
    printf("\n");
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    const int W = 4096;
    Study7 *sfit = open_warm_panel("fit", W);
    Study7 *sval = open_warm_panel("val", W);
    Study7 *stst = open_warm_panel("test", W);

    // Preload warmfit (125 files = 500 MiB) into RAM for ultra-fast multi-epoch training!
    float **fit_lg = calloc(sfit->n, sizeof(float *));
    assert(fit_lg);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < sfit->n; i++) {
        fit_lg[i] = malloc((size_t)T7 * 256 * 4); assert(fit_lg[i]);
        read7(sfit, i, fit_lg[i]);
    }
    for (int m = 0; m < 3; m++) verify_hrot(m, sfit->a[0].x, fit_lg[0]);

    // Disjoint internal split inside warmfit (100 train / 25 early-stop val; warmval & warmtest UNTOUCHED!)
    int n_tr = 100, n_iv = sfit->n - n_tr;
    double orig_iv = 0;
    #pragma omp parallel for reduction(+:orig_iv)
    for (int i = n_tr; i < sfit->n; i++) {
        for (int t = 0; t < T7; t++) {
            double pr[256];
            orig_iv += distribution(fit_lg[i] + (size_t)t * 256, sfit->a[i].x[t + 1], pr) / (M_LN2 * T7);
        }
    }
    orig_iv /= n_iv;
    printf("warmfit internal_val (n=%d) original=%.6f\n", n_iv, orig_iv);

    // Preload warmval (61) and warmtest (179) logits too (240 * 4 MiB = 960 MiB)
    float **val_lg = calloc(sval->n, sizeof(float *));
    float **tst_lg = calloc(stst->n, sizeof(float *));
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < sval->n; i++) { val_lg[i] = malloc((size_t)T7 * 256 * 4); read7(sval, i, val_lg[i]); }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < stst->n; i++) { tst_lg[i] = malloc((size_t)T7 * 256 * 4); read7(stst, i, tst_lg[i]); }

    // Baseline per-file NLLs on val & test
    double *val_orig = calloc((size_t)sval->n * T7, sizeof(double));
    double *tst_orig = calloc((size_t)stst->n * T7, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < sval->n; i++)
        for (int t = 0; t < T7; t++) { double pr[256]; val_orig[(size_t)i * T7 + t] = distribution(val_lg[i] + (size_t)t * 256, sval->a[i].x[t + 1], pr); }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < stst->n; i++)
        for (int t = 0; t < T7; t++) { double pr[256]; tst_orig[(size_t)i * T7 + t] = distribution(tst_lg[i] + (size_t)t * 256, stst->a[i].x[t + 1], pr); }

    FILE *fval = fopen("runs/v8/working/v7_spin4_val.csv", "w");
    FILE *ftst = fopen("runs/v8/working/v7_spin4_test.csv", "w");
    assert(fval && ftst);
    fputs("file,original,ab_u1_12,ab_u1_12_mix,spin4_h4,spin4_h4_mix,spin4_h8,spin4_h8_mix\n", fval);
    fputs("file,original,ab_u1_12,ab_u1_12_mix,spin4_h4,spin4_h4_mix,spin4_h8,spin4_h8_mix\n", ftst);
    double val_res[3][2][MAX_FILES7] = {{{0}}}, tst_res[3][2][MAX_FILES7] = {{{0}}};

    for (int mode = 0; mode < 3; mode++) {
        HotRot h; hrot_init(&h, mode, 4242 + (uint64_t)mode * 137);
        float *best_p = malloc((size_t)h.np * 4); assert(best_p);
        memcpy(best_p, h.p, (size_t)h.np * 4);
        double best_iv = orig_iv; int best_ep = 0;
        double t0 = omp_get_wtime();

        int epochs = 18, step = 0, mb = 10;
        for (int ep = 1; ep <= epochs; ep++) {
            for (int b0 = 0; b0 < n_tr; b0 += mb) {
                int b1 = b0 + mb < n_tr ? b0 + mb : n_tr;
                step++;
                memset(h.g, 0, (size_t)h.np * 4);
                #pragma omp parallel
                {
                    float *lg = calloc(h.np, 4);
                    #pragma omp for schedule(dynamic, 1)
                    for (int i = b0; i < b1; i++)
                        file_fwd_bwd(&h, h.p, sfit->a[i].x, fit_lg[i], T7, T7, lg, NULL);
                    #pragma omp critical
                    { for (int k = 0; k < h.np; k++) h.g[k] += lg[k]; }
                    free(lg);
                }
                float inv = 1.0f / (float)((b1 - b0) * T7);
                float prog = (float)step / (float)(epochs * (n_tr / mb));
                float lr = 0.004f * (step < 15 ? (float)step / 15.0f : 0.5f * (1.0f + cosf(3.14159265f * prog)));
                if (lr < 1e-4f) lr = 1e-4f;
                float b1a = 0.9f, b2a = 0.99f;
                float bc1 = 1.0f - powf(b1a, (float)step), bc2 = 1.0f - powf(b2a, (float)step);
                for (int k = 0; k < h.np; k++) {
                    float gi = h.g[k] * inv;
                    h.m[k] = b1a * h.m[k] + (1.0f - b1a) * gi;
                    h.v[k] = b2a * h.v[k] + (1.0f - b2a) * gi * gi;
                    float wd = (k >= h.o_ro) ? 0.08f : 0.01f;
                    h.p[k] -= lr * ((h.m[k] / bc1) / (sqrtf(h.v[k] / bc2) + 1e-8f) + wd * h.p[k]);
                }
            }
            double iv = 0;
            #pragma omp parallel for reduction(+:iv)
            for (int i = n_tr; i < sfit->n; i++)
                iv += file_fwd_bwd(&h, h.p, sfit->a[i].x, fit_lg[i], T7, T7, NULL, NULL) / (M_LN2 * T7);
            iv /= n_iv;
            if (iv < best_iv) { best_iv = iv; best_ep = ep; memcpy(best_p, h.p, (size_t)h.np * 4); }
        }
        memcpy(h.p, best_p, (size_t)h.np * 4);
        double sec = omp_get_wtime() - t0;

        // Evaluate best checkpoint on held-out warmval (61) and locked warmtest (179) + guarded Bayes mix!
        double vm = 0, vmm = 0, tm = 0, tmm = 0;
        #pragma omp parallel for reduction(+:vm,vmm)
        for (int i = 0; i < sval->n; i++) {
            double nll[T7], odds = 0, s_raw = 0, s_mix = 0, s_base = 0;
            file_fwd_bwd(&h, h.p, sval->a[i].x, val_lg[i], T7, T7, NULL, nll);
            for (int t = 0; t < T7; t++) {
                double base = val_orig[(size_t)i * T7 + t], alt = nll[t];
                double mix = base - update_mix(&odds, base - alt);
                s_base += base; s_raw += alt; s_mix += mix;
            }
            assert(s_mix / M_LN2 <= fmin(s_base, s_raw) / M_LN2 + 1.0000001);
            val_res[mode][0][i] = s_raw / (M_LN2 * T7);
            val_res[mode][1][i] = s_mix / (M_LN2 * T7);
            vm += val_res[mode][0][i]; vmm += val_res[mode][1][i];
        }
        #pragma omp parallel for reduction(+:tm,tmm)
        for (int i = 0; i < stst->n; i++) {
            double nll[T7], odds = 0, s_raw = 0, s_mix = 0, s_base = 0;
            file_fwd_bwd(&h, h.p, stst->a[i].x, tst_lg[i], T7, T7, NULL, nll);
            for (int t = 0; t < T7; t++) {
                double base = tst_orig[(size_t)i * T7 + t], alt = nll[t];
                double mix = base - update_mix(&odds, base - alt);
                s_base += base; s_raw += alt; s_mix += mix;
            }
            assert(s_mix / M_LN2 <= fmin(s_base, s_raw) / M_LN2 + 1.0000001);
            tst_res[mode][0][i] = s_raw / (M_LN2 * T7);
            tst_res[mode][1][i] = s_mix / (M_LN2 * T7);
            tm += tst_res[mode][0][i]; tmm += tst_res[mode][1][i];
        }
        printf("RESULT %-12s np=%5d %.1fs ep=%2d iv=%.6f | val=%.6f mix=%.6f | test=%.6f mix=%.6f\n",
               h.name, h.np, sec, best_ep, best_iv,
               vm / sval->n, vmm / sval->n, tm / stst->n, tmm / stst->n);
        inspect_spin4_algebra(&h);
        free(best_p);
        hrot_free(&h);
    }

    for (int i = 0; i < sval->n; i++) {
        double b = 0; for (int t = 0; t < T7; t++) b += val_orig[(size_t)i * T7 + t] / (M_LN2 * T7);
        fprintf(fval, "%d,%.10f,%.10f,%.10f,%.10f,%.10f,%.10f,%.10f\n", sval->a[i].id, b,
                val_res[0][0][i], val_res[0][1][i], val_res[1][0][i], val_res[1][1][i], val_res[2][0][i], val_res[2][1][i]);
    }
    for (int i = 0; i < stst->n; i++) {
        double b = 0; for (int t = 0; t < T7; t++) b += tst_orig[(size_t)i * T7 + t] / (M_LN2 * T7);
        fprintf(ftst, "%d,%.10f,%.10f,%.10f,%.10f,%.10f,%.10f,%.10f\n", stst->a[i].id, b,
                tst_res[0][0][i], tst_res[0][1][i], tst_res[1][0][i], tst_res[1][1][i], tst_res[2][0][i], tst_res[2][1][i]);
    }
    assert(!fclose(fval) && !fclose(ftst));
    for (int i = 0; i < sfit->n; i++) free(fit_lg[i]);
    for (int i = 0; i < sval->n; i++) free(val_lg[i]);
    for (int i = 0; i < stst->n; i++) free(tst_lg[i]);
    free(fit_lg); free(val_lg); free(tst_lg); free(val_orig); free(tst_orig);
    free7(sfit); free7(sval); free7(stst);
    return 0;
}
