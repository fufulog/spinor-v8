// Pure-C11 16-Thread AVX2 CPU Forward, Generation & Surgical-Graft Engine for Spinor-V7 6L.
// Exact match to fast/v6_stream.cu & src/engine_v2.c; zero CUDA dependency.
// Supports live surgical hooks (EMA head mask, A0 SVD rank cap, Ortho pure-U(2) projection,
// Dirac SU(2) identity override, runtime loc_w 1024..8192, and Ridge policy 0/1).
#pragma once
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    CD = 256, CH = 8, CDH = 32, CF = 448, CNL = 6,
    CNG = 262144, CNGD = 64, CEMA = 8, CVOC = 256
};

#ifndef M_LN2
#define M_LN2 0.69314718055994530942
#endif

typedef struct { float r, i; } C2;
static inline C2 c2_add(C2 a, C2 b) { return (C2){a.r + b.r, a.i + b.i}; }
static inline C2 c2_mul(C2 a, C2 b) { return (C2){a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r}; }
static inline C2 c2_scale(C2 a, float s) { return (C2){a.r * s, a.i * s}; }
static inline C2 c2_outer(C2 a, C2 b) { return (C2){a.r * b.r + a.i * b.i, a.i * b.r - a.r * b.i}; }
static inline float c2_norm2(C2 a) { return a.r * a.r + a.i * a.i; }
static inline float c2_dot(C2 a, C2 b) { return a.r * b.r + a.i * b.i; }
static inline float c_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
static inline float c_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

typedef struct { C2 read[2], u[4], v[2]; } CDirac;
typedef struct {
    float norm[CD];
    CDirac mix;
    C2 conv[8][CD], a[CD], b[CD];
} CSub;

typedef struct {
    CSub part[2];
    C2 shift[3][CD], pole[CD];
    float qsh[CH], ksh[CH], geo[CH], ctrl_b[CH], vlam;
    float omega[CD], beta[CH], sink[CH], gain[CH], dgb[CH], hn[CD];
    float eR[CH * CEMA * CDH], eI[CH * CEMA * CDH], ea[CH * CEMA], eb[CH], eg[CH];
    float Rr[CH * 16 * 4], Ri[CH * 16 * 4]; // 2x2 SL(2,C) rotors per (h, pair)
    // Split real/imag row-major weights for clean AVX2 vectorization
    float *wqr, *wqi, *wkr, *wki, *wvr, *wvi, *wor, *woi;
    float *ctrl_wr, *ctrl_wi, *dg_wr, *dg_wi;
    float *w1r, *w1i, *w2r, *w2i, *w3r, *w3i;
} CLayer;

typedef struct {
    CLayer L[CNL];
    C2 depth[CNL + 1], amp[7];
    float norm_f[CD], ngbias[3], rl[CH], alpha[CH];
    float emb_r[CVOC * CD], emb_i[CVOC * CD];
    float wngr[CD * CNGD], wngi[CD * CNGD];
    float wng1r[CD * CNGD], wng1i[CD * CNGD];
    float wngor[CD * CNGD], wngoi[CD * CNGD];
    float *tab_r, *tab_i; // CNG * CNGD
    float A0r[CH * 1024], A0i[CH * 1024];
    float *raw_arena; // backing float allocation for layer matrices
} CModel;

// Per-thread streaming state (allocated once per worker thread)
typedef struct {
    int pos, max_loc_w, policy;
    int history[64];
    C2 key[64][CD];
    double Pr[CH][1024], Pi[CH][1024], Ar[CH][1024], Ai[CH][1024];
    // Per-layer recurrent & KV ring state
    C2 conv[CNL][2][32][CD];
    C2 lag[CNL][32][CD];
    float mr[CNL][CH][1024], mi[CNL][CH][1024];
    float er[CNL][CH][CEMA * CDH], ei[CNL][CH][CEMA * CDH];
    int kv_cap; // power of 2 or >= max_loc_w
    float *kr, *ki, *vr, *vi; // [CNL * CH * kv_cap * CDH]
    float *G;                 // [CNL * CH * kv_cap]
#ifdef SPINOR_CPU_TAP
    C2 tap_left[CNL + 1][CD], tap_right[CNL + 1][CD];
    float tap_y0[CNL][CH], tap_y1[CNL][CH], tap_y3[CNL][CH], tap_sv[CNL][CH];
#endif
#ifdef SPINOR_L5_CACHE
    C2 c_left[CD], c_right[CD], c_depth[CD];
    float c_ffnr[CD], c_ffni[CD], c_ngr[CNGD], c_ngi[CNGD];
#endif
#ifdef SPINOR_ZOUT_TAP
    float tap_zr[CD], tap_zi[CD];
#endif
} CState;

static inline size_t c_add(size_t *cur, size_t n) { size_t p = *cur; *cur += n; return p; }

static CDirac c_dirac(const float *p) {
    float c = cosf(p[4]), s = sinf(p[4]), cp = cosf(p[5]), sp = sinf(p[5]), cs = cosf(p[6]), ss = sinf(p[6]);
    CDirac d = {{{p[0], p[1]}, {p[2], p[3]}},
                {{c * cp, c * sp}, {s * cs, s * ss}, {-s * cs, s * ss}, {c * cp, -c * sp}},
                {{p[7], p[8]}, {p[9], p[10]}}};
    return d;
}

static void c_build_rotors(const float *eta, const float *om, const float *rg,
                           float *Rr, float *Ri, int HP, int pure_u2) {
    for (int idx = 0; idx < HP; idx++) {
        float zxr = pure_u2 ? 0.0f : (0.5f * eta[idx * 3 + 0]), zxi = 0.5f * om[idx * 3 + 0];
        float zyr = pure_u2 ? 0.0f : (0.5f * eta[idx * 3 + 1]), zyi = 0.5f * om[idx * 3 + 1];
        float zzr = pure_u2 ? 0.0f : (0.5f * eta[idx * 3 + 2]), zzi = 0.5f * om[idx * 3 + 2];
        float z2r = (zxr*zxr - zxi*zxi) + (zyr*zyr - zyi*zyi) + (zzr*zzr - zzi*zzi);
        float z2i = 2.0f * (zxr*zxi + zyr*zyi + zzr*zzi);
        float mod = sqrtf(z2r*z2r + z2i*z2i + 1e-24f);
        float zr = sqrtf(0.5f * fmaxf(mod + z2r, 0.0f));
        float zi = sqrtf(0.5f * fmaxf(mod - z2r, 0.0f));
        if (z2i < 0.0f) zi = -zi;
        float czr = coshf(zr)*cosf(zi), czi = sinhf(zr)*sinf(zi);
        float szr = sinhf(zr)*cosf(zi), szi = coshf(zr)*sinf(zi);
        float z2a = zr*zr + zi*zi;
        float scr = z2a > 1e-6f ? (szr*zr + szi*zi)/z2a : (1.0f + z2r/6.0f);
        float sci = z2a > 1e-6f ? (szi*zr - szr*zi)/z2a : (z2i/6.0f);
        float bxr = scr*zxr - sci*zxi, bxi = scr*zxi + sci*zxr;
        float byr = scr*zyr - sci*zyi, byi = scr*zyi + sci*zyr;
        float bzr = scr*zzr - sci*zzi, bzi = scr*zzi + sci*zzr;
        float m00r = czr + bzr, m00i = czi + bzi;
        float m01r = bxr + byi, m01i = bxi - byr;
        float m10r = bxr - byi, m10i = bxi + byr;
        float m11r = czr - bzr, m11i = czi - bzi;
        float f2 = m00r*m00r + m00i*m00i + m01r*m01r + m01i*m01i
                 + m10r*m10r + m10i*m10i + m11r*m11r + m11i*m11i;
        float smax = 0.5f * (sqrtf(f2 + 2.0f) + sqrtf(fmaxf(f2 - 2.0f, 0.0f) + 1e-3f));
        float g = c_softplus(rg[idx]) + 1e-4f;
        float sc = expf(-g) / smax;
        Rr[idx*4+0] = m00r*sc; Ri[idx*4+0] = m00i*sc;
        Rr[idx*4+1] = m01r*sc; Ri[idx*4+1] = m01i*sc;
        Rr[idx*4+2] = m10r*sc; Ri[idx*4+2] = m10i*sc;
        Rr[idx*4+3] = m11r*sc; Ri[idx*4+3] = m11i*sc;
    }
}

static void cmodel_load(CModel *m, const char *path) {
    memset(m, 0, sizeof *m);
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    uint32_t hdr[4]; uint64_t np = 0;
    assert(fread(hdr, sizeof(uint32_t), 4, f) == 4 && fread(&np, sizeof(uint64_t), 1, f) == 1);
    assert(hdr[0] == 0x53504E31u && hdr[2] == CD && hdr[3] == CNL && np == 41225428ULL);
    float *p = (float *)malloc(np * sizeof(float));
    assert(p && fread(p, sizeof(float), np, f) == np);
    fclose(f);
    m->raw_arena = p;

    size_t c = 0;
    size_t emb_r = c_add(&c, (size_t)CVOC * CD), emb_i = c_add(&c, (size_t)CVOC * CD);
    size_t ng_tr = c_add(&c, (size_t)CNG * CNGD), ng_ti = c_add(&c, (size_t)CNG * CNGD);
    size_t wngr = c_add(&c, CD * CNGD), wngi = c_add(&c, CD * CNGD), ng_b = c_add(&c, 1);
    size_t ng_wr = c_add(&c, 7), ng_wi = c_add(&c, 7);
    size_t wng1r = c_add(&c, CD * CNGD), wng1i = c_add(&c, CD * CNGD), ng1_b = c_add(&c, 1);
    size_t wngor = c_add(&c, CD * CNGD), wngoi = c_add(&c, CD * CNGD), ngo_b = c_add(&c, 1);
    size_t dar = c_add(&c, CNL + 1), dai = c_add(&c, CNL + 1), nf = c_add(&c, CD);

    memcpy(m->emb_r, p + emb_r, sizeof m->emb_r);
    memcpy(m->emb_i, p + emb_i, sizeof m->emb_i);
    m->tab_r = p + ng_tr; m->tab_i = p + ng_ti;
    memcpy(m->wngr, p + wngr, sizeof m->wngr); memcpy(m->wngi, p + wngi, sizeof m->wngi);
    memcpy(m->wng1r, p + wng1r, sizeof m->wng1r); memcpy(m->wng1i, p + wng1i, sizeof m->wng1i);
    memcpy(m->wngor, p + wngor, sizeof m->wngor); memcpy(m->wngoi, p + wngoi, sizeof m->wngoi);
    m->ngbias[0] = p[ng_b]; m->ngbias[1] = p[ng1_b]; m->ngbias[2] = p[ngo_b];
    for (int j = 0; j < 7; j++) m->amp[j] = (C2){p[ng_wr + j], p[ng_wi + j]};
    for (int j = 0; j <= CNL; j++) m->depth[j] = (C2){p[dar + j], p[dai + j]};
    memcpy(m->norm_f, p + nf, sizeof m->norm_f);

    for (int l = 0; l < CNL; l++) {
        CLayer *a = &m->L[l];
        size_t n1 = c_add(&c, CD), n2 = c_add(&c, CD);
        size_t cr = c_add(&c, CD * 8), ci = c_add(&c, CD * 8);
        size_t bar = c_add(&c, CD), bai = c_add(&c, CD), bbr = c_add(&c, CD), bbi = c_add(&c, CD);
        a->wqr = p + c_add(&c, CD*CD); a->wkr = p + c_add(&c, CD*CD);
        a->wvr = p + c_add(&c, CD*CD); a->wor = p + c_add(&c, CD*CD);
        a->wqi = p + c_add(&c, CD*CD); a->wki = p + c_add(&c, CD*CD);
        a->wvi = p + c_add(&c, CD*CD); a->woi = p + c_add(&c, CD*CD);
        size_t hn = c_add(&c, CD);
        int HP = CH * 16;
        size_t rg = c_add(&c, HP), om = c_add(&c, HP * 3), et = c_add(&c, HP * 3);
        a->ctrl_wr = p + c_add(&c, CH * CD); a->ctrl_wi = p + c_add(&c, CH * CD);
        size_t cb = c_add(&c, CH);
        size_t ezr = c_add(&c, CH * CEMA * CDH), ezi = c_add(&c, CH * CEMA * CDH);
        size_t ea = c_add(&c, CH * CEMA), eb = c_add(&c, CH), eg = c_add(&c, CH);
        size_t gp = c_add(&c, CH * 2 * CDH), gg = c_add(&c, CH);
        size_t vl = (l >= 1) ? c_add(&c, 1) : 0;
        size_t qs = c_add(&c, CH), ks = c_add(&c, CH);
        size_t lom = c_add(&c, CH * CDH), lb = c_add(&c, CH), lg = c_add(&c, CH);
        size_t lgn = c_add(&c, CH), ls = c_add(&c, CH);
        a->dg_wr = p + c_add(&c, CH * CD); a->dg_wi = p + c_add(&c, CH * CD);
        size_t dgb = c_add(&c, CH);
        size_t dm = c_add(&c, 12), df = c_add(&c, 12);
        size_t fcr = c_add(&c, CD * 4), fci = c_add(&c, CD * 4);
        size_t far = c_add(&c, CD), fai = c_add(&c, CD), fbr = c_add(&c, CD), fbi = c_add(&c, CD);
        size_t ksr = c_add(&c, 3 * CD), ksi = c_add(&c, 3 * CD);
        a->w1r = p + c_add(&c, CF * CD); a->w2r = p + c_add(&c, CF * CD); a->w3r = p + c_add(&c, CD * CF);
        a->w1i = p + c_add(&c, CF * CD); a->w2i = p + c_add(&c, CF * CD); a->w3i = p + c_add(&c, CD * CF);
        (void)c_add(&c, CF); // gate_b unused in V6/V7

        c_build_rotors(p + et, p + om, p + rg, a->Rr, a->Ri, HP, 0);
        memcpy(a->hn, p + hn, sizeof a->hn);
        memcpy(a->ctrl_b, p + cb, sizeof a->ctrl_b);
        memcpy(a->eg, p + eg, sizeof a->eg);
        memcpy(a->omega, p + lom, sizeof a->omega);
        memcpy(a->gain, p + lgn, sizeof a->gain);
        memcpy(a->sink, p + ls, sizeof a->sink);
        memcpy(a->dgb, p + dgb, sizeof a->dgb);
        (void)lg;
        a->vlam = l ? 0.5f * c_sigmoid(p[vl]) : 0.0f;
        for (int h = 0; h < CH; h++) {
            a->geo[h] = c_softplus(p[gg + h]);
            a->qsh[h] = 0.5f * c_softplus(p[qs + h]);
            a->ksh[h] = 0.5f * c_softplus(p[ks + h]);
            a->beta[h] = c_softplus(p[lb + h]);
            a->eb[h] = c_softplus(p[eb + h]);
            // Normalize geo pole & EMA poles
            for (int j = -1; j < CEMA; j++) {
                int e = CEMA * h + j;
                if (j >= 0) a->ea[e] = c_sigmoid(p[ea + e]);
                int off = (j < 0) ? (h * 64) : (e * 32);
                size_t rr = (j < 0) ? gp : ezr, ii = (j < 0) ? (gp + 32) : ezi;
                double s2 = 1e-6;
                for (int k = 0; k < 32; k++) {
                    double x = p[rr + off + k], y = p[ii + off + k];
                    s2 += x * x + y * y;
                }
                float inv = (float)(1.0 / sqrt(s2));
                for (int k = 0; k < 32; k++) {
                    float xr = p[rr + off + k] * inv, xi = p[ii + off + k] * inv;
                    if (j < 0) a->pole[h * 32 + k] = (C2){xr, xi};
                    else { a->eR[off + k] = xr; a->eI[off + k] = xi; }
                }
            }
        }
        for (int d = 0; d < CD; d++)
            for (int j = 0; j < 3; j++) a->shift[j][d] = (C2){p[ksr + j * CD + d], p[ksi + j * CD + d]};
        for (int j = 0; j < 2; j++) {
            CSub *sb = &a->part[j];
            memcpy(sb->norm, p + (j ? n2 : n1), sizeof sb->norm);
            sb->mix = c_dirac(p + (j ? df : dm));
            int taps = j ? 4 : 8;
            for (int d = 0; d < CD; d++) {
                for (int k = 0; k < taps; k++)
                    sb->conv[k][d] = (C2){p[(j ? fcr : cr) + d * taps + k], p[(j ? fci : ci) + d * taps + k]};
                sb->a[d] = (C2){p[(j ? far : bar) + d], p[(j ? fai : bai) + d]};
                sb->b[d] = (C2){p[(j ? fbr : bbr) + d], p[(j ? fbi : bbi) + d]};
            }
        }
    }
    size_t rll = c_add(&c, CH), ralp = c_add(&c, CH);
    size_t ra0r = c_add(&c, CH * 1024), ra0i = c_add(&c, CH * 1024);
    assert(c == np);
    memcpy(m->rl, p + rll, sizeof m->rl);
    memcpy(m->alpha, p + ralp, sizeof m->alpha);
    memcpy(m->A0r, p + ra0r, sizeof m->A0r);
    memcpy(m->A0i, p + ra0i, sizeof m->A0i);
}

static void cmodel_free(CModel *m) { free(m->raw_arena); memset(m, 0, sizeof *m); }

static void cstate_init(CState *s, int max_loc_w) {
    memset(s, 0, sizeof *s);
    s->max_loc_w = max_loc_w;
    int cap = 1024;
    while (cap < max_loc_w + 64) cap <<= 1;
    s->kv_cap = cap;
    size_t kv_n = (size_t)CNL * CH * cap * CDH;
    s->kr = (float *)calloc(kv_n, sizeof(float));
    s->ki = (float *)calloc(kv_n, sizeof(float));
    s->vr = (float *)calloc(kv_n, sizeof(float));
    s->vi = (float *)calloc(kv_n, sizeof(float));
    s->G  = (float *)calloc((size_t)CNL * CH * cap, sizeof(float));
    assert(s->kr && s->ki && s->vr && s->vi && s->G);
}

static void cstate_free(CState *s) {
    free(s->kr); free(s->ki); free(s->vr); free(s->vi); free(s->G);
    memset(s, 0, sizeof *s);
}

static void cstate_reset(CState *s, const CModel *m, int policy) {
    s->pos = 0; s->policy = policy;
    memset(s->history, 0, sizeof s->history);
    memset(s->key, 0, sizeof s->key);
    memset(s->conv, 0, sizeof s->conv);
    memset(s->lag, 0, sizeof s->lag);
    memset(s->mr, 0, sizeof s->mr); memset(s->mi, 0, sizeof s->mi);
    memset(s->er, 0, sizeof s->er); memset(s->ei, 0, sizeof s->ei);
    for (int h = 0; h < CH; h++) {
        double il = 1.0 / (0.5 + (double)c_softplus(m->rl[h]));
        for (int i = 0; i < 1024; i++) {
            s->Pr[h][i] = (i % 33 == 0) ? il : 0.0;
            s->Pi[h][i] = 0.0;
            s->Ar[h][i] = (double)m->A0r[h * 1024 + i];
            s->Ai[h][i] = (double)m->A0i[h * 1024 + i];
        }
    }
}

// Vectorizable complex matvec: y[o] = sum_k W[o,k] * x[k]
static inline void cx_matvec(const float * restrict wr, const float * restrict wi,
                             const float * restrict xr, const float * restrict xi,
                             float * restrict yr, float * restrict yi, int out_n, int in_n) {
    for (int o = 0; o < out_n; o++) {
        const float *rr = wr + (size_t)o * in_n;
        const float *ri = wi + (size_t)o * in_n;
        float sr = 0.0f, si = 0.0f;
        for (int k = 0; k < in_n; k++) {
            float a = rr[k], b = ri[k], c = xr[k], d = xi[k];
            sr += a * c - b * d;
            si += a * d + b * c;
        }
        yr[o] = sr; yi[o] = si;
    }
}

// Vectorizable real-part inner product: y[o] = Re(<W[o] | x>) = sum_k (wr*xr + wi*xi)
static inline void cx_real_matvec(const float * restrict wr, const float * restrict wi,
                                  const float * restrict xr, const float * restrict xi,
                                  float * restrict out, int out_n, int in_n) {
    for (int o = 0; o < out_n; o++) {
        const float *rr = wr + (size_t)o * in_n;
        const float *ri = wi + (size_t)o * in_n;
        float s = 0.0f;
        for (int k = 0; k < in_n; k++) s += rr[k] * xr[k] + ri[k] * xi[k];
        out[o] = s;
    }
}

static inline void c_gate(C2 *x, const float *yr, const float *yi, float bias) {
    float z = 0.0f;
    for (int d = 0; d < CD; d++) z += x[d].r * yr[d] + x[d].i * yi[d];
    float g = c_sigmoid(z * (1.0f / 16.0f) + bias);
    for (int d = 0; d < CD; d++) { x[d].r += g * yr[d]; x[d].i += g * yi[d]; }
}

static inline void c_mix(C2 *left, C2 *right, const float *mr, const float *mi, const CDirac *p) {
    for (int d = 0; d < CD; d++) {
        C2 a = left[d], b = right[d], o = {mr[d], mi[d]};
        C2 x = c2_add(c2_add(c2_mul(a, p->u[0]), c2_mul(b, p->u[1])), c2_mul(o, p->v[0]));
        C2 y = c2_add(c2_add(c2_mul(a, p->u[2]), c2_mul(b, p->u[3])), c2_mul(o, p->v[1]));
        left[d] = x; right[d] = y;
    }
}

static inline void c_norm_conv(const CSub *f, CState *s, int l, int P, int pos,
                               const C2 *x, float *xr, float *xi) {
    float s2 = 0.0f;
    for (int d = 0; d < CD; d++) s2 += c2_norm2(x[d]);
    float ir = 1.0f / sqrtf(s2 * (1.0f / CD) + 1e-6f);
    int taps = P ? 4 : 8;
    for (int d = 0; d < CD; d++) {
        C2 z = c2_scale(x[d], ir * f->norm[d]);
        s->conv[l][P][pos & 31][d] = z;
        C2 c = c2_mul(z, f->conv[0][d]);
        for (int j = 1; j < taps; j++)
            if (pos >= j) c = c2_add(c, c2_mul(f->conv[j][d], s->conv[l][P][(pos - j) & 31][d]));
        C2 p = c2_mul(z, c), q = c2_outer(z, c);
        C2 out = c2_add(c, c2_add(c2_mul(f->a[d], p), c2_mul(f->b[d], q)));
        xr[d] = out.r; xi[d] = out.i;
    }
}

static inline C2 c_z4(float r, float i, uint32_t h) {
    int n = (h >> 28) & 3;
    C2 z = (n & 1) ? (C2){-i, r} : (C2){r, i};
    return (n & 2) ? (C2){-z.r, -z.i} : z;
}

// Single-token exact causal forward step -> writes 256 logits, advances s->pos by 1!
static void c_step(const CModel *m, CState *s, int tok, float logits[CVOC]) {
    int pos = s->pos;
    s->history[pos & 63] = tok;

    // 0. If policy == 1 and crossing a 16-byte chunk boundary (pos > 0 && (pos & 15) == 0),
    //    commit the completed chunk [pos-16 .. pos-1] into Complex Ridge RLS!
    if (s->policy == 1 && pos > 0 && (pos & 15) == 0) {
        int p0 = pos - 16;
        for (int h = 0; h < CH; h++) {
            double *Pr = s->Pr[h], *Pi = s->Pi[h], *Ar = s->Ar[h], *Ai = s->Ai[h];
            for (int k = 0; k < 16; k++) {
                int j = p0 + k;
                int ytok = s->history[(j + 1) & 63];
                const C2 *pk = &s->key[j & 63][h * CDH];
                double ur[CDH], ui[CDH], vr[CDH], vi[CDH];
                for (int r = 0; r < CDH; r++) {
                    double sur = 0, sui = 0, svr = 0, svi = 0;
                    for (int c = 0; c < CDH; c++) {
                        double pr = pk[c].r, pi = pk[c].i;
                        int idx = r * CDH + c;
                        sur += Pr[idx] * pr - Pi[idx] * pi;
                        sui += Pr[idx] * pi + Pi[idx] * pr;
                        svr += Ar[idx] * pr - Ai[idx] * pi;
                        svi += Ar[idx] * pi + Ai[idx] * pr;
                    }
                    ur[r] = sur; ui[r] = sui; vr[r] = svr; vi[r] = svi;
                }
                double denom = 1.0;
                for (int r = 0; r < CDH; r++) denom += pk[r].r * ur[r] + pk[r].i * ui[r];
                double inv = 1.0 / denom;
                for (int r = 0; r < CDH; r++) {
                    double ar = -ur[r] * inv, ai = -ui[r] * inv;
                    double er = m->emb_r[ytok * CD + h * CDH + r];
                    double ei = m->emb_i[ytok * CD + h * CDH + r];
                    double dvr = (er - vr[r]) * inv, dvi = (ei - vi[r]) * inv;
                    for (int c = 0; c < CDH; c++) {
                        double fr = ur[c], fi = ui[c];
                        int idx = r * CDH + c;
                        Pr[idx] += ar * fr + ai * fi;
                        Pi[idx] += ai * fr - ar * fi;
                        Ar[idx] += dvr * fr + dvi * fi;
                        Ai[idx] += dvi * fr - dvr * fi;
                    }
                }
            }
        }
    }

    // 1. Z4 Holographic N-gram field (7 pairs, lengths 2..8)
    uint32_t hashes[14];
    for (int i = 0; i < 14; i++) {
        int n = 2 + i / 2;
        uint32_t h = ((i & 1) ? (0x811c9dc5u ^ 0x5bd1e995u) : 2166136261u) ^ (uint32_t)(n * 0x9e3779b9u);
        uint32_t pr = (i & 1) ? 0x27d4eb2du : 16777619u;
        for (int k = 0; k < n; k++) {
            uint32_t v = (pos - k < 0) ? 256u : (uint32_t)s->history[(pos - k) & 63];
            h = (h ^ v) * pr;
        }
        h = (h ^ (h >> 16)) * 0x85ebca6bu;
        hashes[i] = h ^ (h >> 13);
    }
    float ngr[CNGD], ngi[CNGD];
    for (int d = 0; d < CNGD; d++) {
        C2 z = {0, 0};
        for (int j = 0; j < 7; j++) {
            uint32_t ha = hashes[2 * j], hb = hashes[2 * j + 1];
            size_t oa = (size_t)(ha & 262143u) * CNGD + d;
            size_t ob = (size_t)(hb & 262143u) * CNGD + d;
            C2 x = c_z4(m->tab_r[oa], m->tab_i[oa], ha);
            C2 y = c_z4(m->tab_r[ob], m->tab_i[ob], hb);
            z = c2_add(z, c2_mul(m->amp[j], c2_add(x, y)));
        }
        ngr[d] = z.r; ngi[d] = z.i;
    }
#ifdef SPINOR_L5_CACHE
    memcpy(s->c_ngr, ngr, sizeof ngr);
    memcpy(s->c_ngi, ngi, sizeof ngi);
#endif
    float ngp0r[CD], ngp0i[CD], ngp1r[CD], ngp1i[CD], ngpor[CD], ngpoi[CD];
    cx_matvec(m->wngr,  m->wngi,  ngr, ngi, ngp0r, ngp0i, CD, CNGD);
    cx_matvec(m->wng1r, m->wng1i, ngr, ngi, ngp1r, ngp1i, CD, CNGD);
    cx_matvec(m->wngor, m->wngoi, ngr, ngi, ngpor, ngpoi, CD, CNGD);

    // 2. Initial Dirac bispinor (left, right) + depth accumulator
    C2 left[CD], right[CD], depth[CD], v0[CD];
    for (int d = 0; d < CD; d++) left[d] = (C2){m->emb_r[tok * CD + d], m->emb_i[tok * CD + d]};
    c_gate(left, ngp0r, ngp0i, m->ngbias[0]);
    for (int d = 0; d < CD; d++) { right[d] = c2_scale(left[d], 0.5f); depth[d] = (C2){0, 0}; }

    int kv_mask = s->kv_cap - 1;
    int lw = s->max_loc_w;
    float xr[CD], xi[CD], qr[CD], qi[CD], kr[CD], ki[CD], vr[CD], vi[CD];
    float midr[CD], midi[CD], ctrl_raw[CH], dg_raw[CH];
    float ur[CF], ui[CF], vfr[CF], vfi[CF], hidr[CF], hidi[CF];

    for (int l = 0; l < CNL; l++) {
#ifdef SPINOR_CPU_TAP
        if (l == 0) { memcpy(s->tap_left[0], left, sizeof left); memcpy(s->tap_right[0], right, sizeof right); }
#endif
        const CLayer *a = &m->L[l];
        if (l == 1) c_gate(left, ngp1r, ngp1i, m->ngbias[1]);

        // Mixer sub-layer norm + conv8
        C2 x_in[CD];
        for (int d = 0; d < CD; d++) {
            x_in[d] = c2_add(c2_mul(left[d], a->part[0].mix.read[0]), c2_mul(right[d], a->part[0].mix.read[1]));
            depth[d] = c2_add(depth[d], c2_mul(m->depth[l], x_in[d]));
        }
        c_norm_conv(&a->part[0], s, l, 0, pos, x_in, xr, xi);

        // Q, K, V, ctrl, dg projections
        cx_matvec(a->wqr, a->wqi, xr, xi, qr, qi, CD, CD);
        cx_matvec(a->wkr, a->wki, xr, xi, kr, ki, CD, CD);
        cx_matvec(a->wvr, a->wvi, xr, xi, vr, vi, CD, CD);
        cx_real_matvec(a->ctrl_wr, a->ctrl_wi, xr, xi, ctrl_raw, CH, CD);
        cx_real_matvec(a->dg_wr,   a->dg_wi,   xr, xi, dg_raw,   CH, CD);
        for (int d = 0; d < CD; d++) s->lag[l][pos & 31][d] = (C2){kr[d], ki[d]};

        // Per-head prep + Ortho + EMA + Local Boltzmann attention
        float outr[CD], outi[CD];
        for (int h = 0; h < CH; h++) {
            C2 qh[CDH], kh[CDH], vh[CDH], psih[CDH], rqh[CDH], rkh[CDH];
            for (int c = 0; c < CDH; c++) {
                int d = h * CDH + c;
                C2 kv = {kr[d], ki[d]};
                for (int j = 1; j <= 3; j++)
                    if (pos >= j) kv = c2_add(kv, c2_mul(a->shift[j - 1][d], s->lag[l][(pos - j) & 31][d]));
                C2 vv = {vr[d], vi[d]};
                if (l == 0) v0[d] = vv;
                else vv = c2_add(c2_scale(vv, 1.0f - a->vlam), c2_scale(v0[d], a->vlam));
                qh[c] = (C2){qr[d], qi[d]}; kh[c] = kv; vh[c] = vv;
            }
            // Unit-norm + power sharpening
            float nq = 0, nk = 0, nv = 0;
            for (int c = 0; c < CDH; c++) { nq += c2_norm2(qh[c]); nk += c2_norm2(kh[c]); nv += c2_norm2(vh[c]); }
            float iq = 1.0f / sqrtf(nq + 1e-6f), ik = 1.0f / sqrtf(nk + 1e-6f), iv = 1.0f / sqrtf(nv + 1e-6f);
            float nq2 = 0, nk2 = 0;
            for (int c = 0; c < CDH; c++) {
                qh[c] = c2_scale(qh[c], iq); kh[c] = c2_scale(kh[c], ik); vh[c] = c2_scale(vh[c], iv);
                qh[c] = c2_scale(qh[c], powf(c2_norm2(qh[c]) + 1e-5f, a->qsh[h]));
                kh[c] = c2_scale(kh[c], powf(c2_norm2(kh[c]) + 1e-5f, a->ksh[h]));
                nq2 += c2_norm2(qh[c]); nk2 += c2_norm2(kh[c]);
            }
            iq = 1.0f / sqrtf(nq2 + 1e-6f); ik = 1.0f / sqrtf(nk2 + 1e-6f);
            for (int c = 0; c < CDH; c++) { qh[c] = c2_scale(qh[c], iq); kh[c] = c2_scale(kh[c], ik); }

            // Geodesic exponential map around geo_pole
            float pq = 0;
            for (int c = 0; c < CDH; c++) pq += c2_dot(a->pole[h * CDH + c], qh[c]);
            C2 zh[CDH]; float zn2 = 0;
            for (int c = 0; c < CDH; c++) {
                zh[c] = c2_add(qh[c], c2_scale(a->pole[h * CDH + c], -pq));
                zn2 += c2_norm2(zh[c]);
            }
            float th = a->geo[h] * sqrtf(zn2 + 1e-7f);
            float cs = cosf(th), sn = sinf(th);
            float zsc = a->geo[h] * (th < 1e-3f ? (1.0f - th * th * (1.0f / 6.0f)) : (sn / th));
            for (int c = 0; c < CDH; c++)
                psih[c] = c2_add(c2_scale(a->pole[h * CDH + c], cs), c2_scale(zh[c], zsc));

            // RoPE & write KV ring + cumulative decay G
            size_t g_base = ((size_t)l * CH + h) * s->kv_cap;
            int slot = pos & kv_mask;
            float g_prev = pos ? s->G[g_base + ((pos - 1) & kv_mask)] : 0.0f;
            float g_now = g_prev + 0.05f * c_softplus(dg_raw[h] + a->dgb[h]);
            s->G[g_base + slot] = g_now;
            size_t kv_off = (g_base + slot) * CDH;
            for (int c = 0; c < CDH; c++) {
                float ang = a->omega[h * CDH + c] * (float)pos;
                C2 rot = {cosf(ang), -sinf(ang)};
                rqh[c] = c2_mul(rot, qh[c]);
                rkh[c] = c2_mul(rot, kh[c]);
                s->kr[kv_off + c] = rkh[c].r; s->ki[kv_off + c] = rkh[c].i;
                s->vr[kv_off + c] = vh[c].r;  s->vi[kv_off + c] = vh[c].i;
            }

            // Comp 0: Ortho SL(2,C) Rotor + rank-1 orthogonal overwrite
            float sv = c_sigmoid(ctrl_raw[h] + a->ctrl_b[h]);
            float *Mr = s->mr[l][h], *Mi = s->mi[l][h];
            float Ar[1024], Ai[1024], cvr[CDH], cvi[CDH], sr_v[CDH] = {0}, si_v[CDH] = {0};
            for (int r = 0; r < CDH; r++) {
                float cr_s = 0, ci_s = 0;
                for (int p2 = 0; p2 < 16; p2++) {
                    int c0 = 2 * p2, c1 = c0 + 1;
                    int hp = h * 16 + p2;
                    float m0r = Mr[r*CDH+c0], m0i = Mi[r*CDH+c0];
                    float m1r = Mr[r*CDH+c1], m1i = Mi[r*CDH+c1];
                    float r00r = a->Rr[hp*4+0], r00i = a->Ri[hp*4+0];
                    float r01r = a->Rr[hp*4+1], r01i = a->Ri[hp*4+1];
                    float r10r = a->Rr[hp*4+2], r10i = a->Ri[hp*4+2];
                    float r11r = a->Rr[hp*4+3], r11i = a->Ri[hp*4+3];
                    float a0r = (m0r*r00r - m0i*r00i) + (m1r*r10r - m1i*r10i);
                    float a0i = (m0r*r00i + m0i*r00r) + (m1r*r10i + m1i*r10r);
                    float a1r = (m0r*r01r - m0i*r01i) + (m1r*r11r - m1i*r11i);
                    float a1i = (m0r*r01i + m0i*r01r) + (m1r*r11i + m1i*r11r);
                    Ar[r*CDH+c0] = a0r; Ai[r*CDH+c0] = a0i;
                    Ar[r*CDH+c1] = a1r; Ai[r*CDH+c1] = a1i;
                    cr_s += (a0r*kh[c0].r - a0i*kh[c0].i) + (a1r*kh[c1].r - a1i*kh[c1].i);
                    ci_s += (a0r*kh[c0].i + a0i*kh[c0].r) + (a1r*kh[c1].i + a1i*kh[c1].r);
                    sr_v[c0] += vh[r].r*a0r + vh[r].i*a0i; si_v[c0] += vh[r].r*a0i - vh[r].i*a0r;
                    sr_v[c1] += vh[r].r*a1r + vh[r].i*a1i; si_v[c1] += vh[r].r*a1i - vh[r].i*a1r;
                }
                cvr[r] = cr_s; cvi[r] = ci_s;
            }
            float alr = 0, ali = 0;
            for (int c = 0; c < CDH; c++) {
                alr += vh[c].r * cvr[c] + vh[c].i * cvi[c];
                ali += vh[c].r * cvi[c] - vh[c].i * cvr[c];
            }
            C2 y0[CDH];
            for (int r = 0; r < CDH; r++) {
                float vr_r = vh[r].r, vr_i = vh[r].i, cr_r = cvr[r], ci_r = cvi[r];
                float yr_s = 0, yi_s = 0;
                for (int c = 0; c < CDH; c++) {
                    float kr_c = kh[c].r, ki_c = kh[c].i;
                    float vkr = vr_r*kr_c + vr_i*ki_c, vki = vr_i*kr_c - vr_r*ki_c;
                    float t1r = (1.0f + alr)*vkr - ali*vki, t1i = (1.0f + alr)*vki + ali*vkr;
                    float t2r = vr_r*sr_v[c] - vr_i*si_v[c], t2i = vr_r*si_v[c] + vr_i*sr_v[c];
                    float t3r = cr_r*kr_c + ci_r*ki_c, t3i = ci_r*kr_c - cr_r*ki_c;
                    float mnr = Ar[r*CDH+c] + sv*(t1r - t2r - t3r);
                    float mni = Ai[r*CDH+c] + sv*(t1i - t2i - t3i);
                    Mr[r*CDH+c] = mnr; Mi[r*CDH+c] = mni;
                    yr_s += mnr * psih[c].r - mni * psih[c].i;
                    yi_s += mnr * psih[c].i + mni * psih[c].r;
                }
                y0[r] = (C2){yr_s, yi_s};
            }
#ifdef SPINOR_ORTHO_HOOK
            if (spinor_ortho_hook(l, h, Mr, Mi)) {
                for (int r = 0; r < CDH; r++) {
                    float yr_s = 0, yi_s = 0;
                    for (int c = 0; c < CDH; c++) {
                        float mnr = Mr[r*CDH+c], mni = Mi[r*CDH+c];
                        yr_s += mnr * psih[c].r - mni * psih[c].i;
                        yi_s += mnr * psih[c].i + mni * psih[c].r;
                    }
                    y0[r] = (C2){yr_s, yi_s};
                }
            }
#endif

            // Comp 1: EMA-8
            C2 y1[CDH];
            for (int c = 0; c < CDH; c++) y1[c] = (C2){0, 0};
            if (a->eg[h] != 0.0f) {
                float sc[CEMA], mx = -1e30f;
                for (int m_i = 0; m_i < CEMA; m_i++) {
                    int eoff = (h * CEMA + m_i) * CDH;
                    float alp = a->ea[h * CEMA + m_i];
                    float dr = 0, di = 0;
                    for (int c = 0; c < CDH; c++) {
                        float rr = (1.0f - alp) * s->er[l][h][m_i * CDH + c] + alp * vh[c].r;
                        float ri = (1.0f - alp) * s->ei[l][h][m_i * CDH + c] + alp * vh[c].i;
                        s->er[l][h][m_i * CDH + c] = rr; s->ei[l][h][m_i * CDH + c] = ri;
                        float zr = a->eR[eoff + c], zi = a->eI[eoff + c];
                        dr += zr * qh[c].r + zi * qh[c].i;
                        di += zr * qh[c].i - zi * qh[c].r;
                    }
                    sc[m_i] = a->eb[h] * (dr * dr + di * di);
                    if (sc[m_i] > mx) mx = sc[m_i];
                }
                float ew[CEMA], sm = 0;
                for (int m_i = 0; m_i < CEMA; m_i++) { ew[m_i] = expf(sc[m_i] - mx); sm += ew[m_i]; }
#ifdef SPINOR_EXTRACT_HOOK
                spinor_ema_hook(l, h, ew, &sm, pos);
#endif
                float invs = a->eg[h] / sm;
                for (int m_i = 0; m_i < CEMA; m_i++) {
                    float wt = ew[m_i] * invs;
                    for (int c = 0; c < CDH; c++) {
                        y1[c].r += wt * s->er[l][h][m_i * CDH + c];
                        y1[c].i += wt * s->ei[l][h][m_i * CDH + c];
                    }
                }
            }

            // Comp 3: Local Boltzmann attention over [max(0, pos - lw + 1) .. pos]
            float pk = a->sink[h], den = 1.0f;
            float yr3[CDH] = {0}, yi3[CDH] = {0};
#ifdef SPINOR_EXTRACT_HOOK
            int loc_replaced = spinor_loc_hook(l, h, s, g_base, kv_mask, pos, lw, a->beta[h], a->sink[h], g_now, rqh, yr3, yi3, &den);
            if (!loc_replaced && a->gain[h] != 0.0f) {
#else
            if (a->gain[h] != 0.0f) {
#endif
                int j_lo = (pos - lw + 1 > 0) ? (pos - lw + 1) : 0;
                float beta = a->beta[h];
                for (int j = j_lo; j <= pos; j++) {
                    int js = j & kv_mask;
                    const float *krj = s->kr + (g_base + js) * CDH;
                    const float *kij = s->ki + (g_base + js) * CDH;
                    float dot = 0;
                    for (int c = 0; c < CDH; c++) dot += rqh[c].r * krj[c] + rqh[c].i * kij[c];
                    float sc = beta * dot - (g_now - s->G[g_base + js]);
                    if (sc > pk) {
                        float eo = expf(pk - sc);
                        den = den * eo + 1.0f;
                        const float *vrj = s->vr + (g_base + js) * CDH;
                        const float *vij = s->vi + (g_base + js) * CDH;
                        for (int c = 0; c < CDH; c++) {
                            yr3[c] = yr3[c] * eo + vrj[c];
                            yi3[c] = yi3[c] * eo + vij[c];
                        }
                        pk = sc;
                    } else {
                        float ec = expf(sc - pk);
                        den += ec;
                        const float *vrj = s->vr + (g_base + js) * CDH;
                        const float *vij = s->vi + (g_base + js) * CDH;
                        for (int c = 0; c < CDH; c++) {
                            yr3[c] += ec * vrj[c];
                            yi3[c] += ec * vij[c];
                        }
                    }
                }
            }
            float lsc = a->gain[h] / den;
#ifdef SPINOR_CPU_TAP
            float e0 = 0, e1 = 0, e3 = 0;
            for (int c = 0; c < CDH; c++) {
                e0 += c2_norm2(y0[c]); e1 += c2_norm2(y1[c]);
                float r3 = lsc * yr3[c], i3 = lsc * yi3[c]; e3 += r3*r3 + i3*i3;
            }
            s->tap_y0[l][h] = sqrtf(e0); s->tap_y1[l][h] = sqrtf(e1); s->tap_y3[l][h] = sqrtf(e3);
            s->tap_sv[l][h] = sv;
#endif
            float hn2 = 0;
            C2 yt[CDH];
            for (int c = 0; c < CDH; c++) {
                yt[c].r = y0[c].r + y1[c].r + lsc * yr3[c];
                yt[c].i = y0[c].i + y1[c].i + lsc * yi3[c];
                hn2 += c2_norm2(yt[c]);
            }
            float ihr = 1.0f / sqrtf(hn2 * (1.0f / CDH) + 1e-6f);
            for (int c = 0; c < CDH; c++) {
                int d = h * CDH + c;
                outr[d] = yt[c].r * a->hn[d] * ihr;
                outi[d] = yt[c].i * a->hn[d] * ihr;
            }
        }

        // Wo + Dirac mix
        cx_matvec(a->wor, a->woi, outr, outi, midr, midi, CD, CD);
        c_mix(left, right, midr, midi, &a->part[0].mix);

        // FFN sub-layer norm + conv4 + Split-SwiGLU + W3 + Dirac mix
        for (int d = 0; d < CD; d++)
            x_in[d] = c2_add(c2_mul(left[d], a->part[1].mix.read[0]), c2_mul(right[d], a->part[1].mix.read[1]));
        c_norm_conv(&a->part[1], s, l, 1, pos, x_in, xr, xi);
#ifdef SPINOR_L5_CACHE
        if (l == CNL - 1) {
            memcpy(s->c_left, left, sizeof left);
            memcpy(s->c_right, right, sizeof right);
            memcpy(s->c_depth, depth, sizeof depth);
            memcpy(s->c_ffnr, xr, sizeof xr);
            memcpy(s->c_ffni, xi, sizeof xi);
            s->pos = pos + 1;
            return;
        }
#endif
        cx_matvec(a->w1r, a->w1i, xr, xi, ur, ui, CF, CD);
        cx_matvec(a->w2r, a->w2i, xr, xi, vfr, vfi, CF, CD);
        for (int f = 0; f < CF; f++) {
            hidr[f] = ur[f] * c_sigmoid(ur[f]) * vfr[f];
            hidi[f] = ui[f] * c_sigmoid(ui[f]) * vfi[f];
        }
        cx_matvec(a->w3r, a->w3i, hidr, hidi, midr, midi, CD, CF);
        c_mix(left, right, midr, midi, &a->part[1].mix);
#ifdef SPINOR_CPU_TAP
        memcpy(s->tap_left[l + 1], left, sizeof left);
        memcpy(s->tap_right[l + 1], right, sizeof right);
#endif
    }

    // Final depth residual + norm_f + ng_out gate + Complex Ridge readout + LM head
    C2 fin[CD]; float f2 = 0;
    for (int d = 0; d < CD; d++) {
        fin[d] = c2_add(depth[d], c2_mul(m->depth[CNL], c2_add(left[d], right[d])));
        f2 += c2_norm2(fin[d]);
    }
    float fir = 1.0f / sqrtf(f2 * (1.0f / CD) + 1e-6f);
    for (int d = 0; d < CD; d++) fin[d] = c2_scale(fin[d], m->norm_f[d] * fir);
    c_gate(fin, ngpor, ngpoi, m->ngbias[2]);

    // Store unit-norm key per head & apply Complex Ridge readout
    for (int h = 0; h < CH; h++) {
        float n2 = 0;
        for (int c = 0; c < CDH; c++) n2 += c2_norm2(fin[h * CDH + c]);
        float inv = 1.0f / sqrtf(n2 + 1e-6f);
        for (int c = 0; c < CDH; c++) s->key[pos & 63][h * CDH + c] = c2_scale(fin[h * CDH + c], inv);
        if (s->policy > 0) {
            const C2 *pk = &s->key[pos & 63][h * CDH];
            const double *Ar = s->Ar[h], *Ai = s->Ai[h];
            float alp = m->alpha[h];
            for (int r = 0; r < CDH; r++) {
                double sr = 0, si = 0;
                for (int c = 0; c < CDH; c++) {
                    int idx = r * CDH + c;
                    sr += Ar[idx] * pk[c].r - Ai[idx] * pk[c].i;
                    si += Ar[idx] * pk[c].i + Ai[idx] * pk[c].r;
                }
                xr[h * CDH + r] = fin[h * CDH + r].r + alp * (float)sr;
                xi[h * CDH + r] = fin[h * CDH + r].i + alp * (float)si;
            }
        } else {
            for (int c = 0; c < CDH; c++) {
                xr[h * CDH + c] = fin[h * CDH + c].r;
                xi[h * CDH + c] = fin[h * CDH + c].i;
            }
        }
    }
#ifdef SPINOR_ZOUT_TAP
    memcpy(s->tap_zr, xr, sizeof xr);
    memcpy(s->tap_zi, xi, sizeof xi);
#endif
    cx_real_matvec(m->emb_r, m->emb_i, xr, xi, logits, CVOC, CD);
    s->pos = pos + 1;
}
