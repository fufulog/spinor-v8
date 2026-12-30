// Spinor-V8 Surgical Architecture From-Scratch Pretraining Prototype (`v8_proto_cpu.c`, Pure C11, 16-thr CPU, ftlc)
// Tests whether the Grand Surgical Blueprint discovered post-hoc on trained 41.2M V7-4K transfers FORWARD
// into from-scratch pretraining (speed, state size, AND locked blood_test.bin BPB):
//   Arm 0: V7_full         — 16x16 two-sided SL(2,C) Ortho + Q-gated EMA-8 softmax + 4/4 Local Boltzmann Attn
//   Arm 1: V8_ema_LTI      — ONLY replaces Comp 1 with Pure Static 8-Pole LTI filter (0 prototypes, 0 softmax)
//   Arm 2: V8_lr4_ortho    — ONLY replaces Comp 0 with One-Sided Rank-4 (16x4) SL(2,C) DeltaNet-Ortho (4x less state, WY-ready)
//   Arm 3: V8_hyb_loc      — ONLY replaces 2/4 Local Attn heads with Pure Static 16-Tap Causal Toeplitz Conv (2x less KV)
//   Arm 4: V8_surgical_ALL — ALL THREE surgical reductions simultaneously!
//   Arm 5: V8_surgical_BUS — V8_surgical_ALL + Online Complex Hermitian Ridge (A_ridge, 2*H params) + A_copy!
// Exact analytical Wirtinger backward verified via central finite-difference gradcheck + causality check on EVERY arm!
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    VNL = 2, VD = 64, VH = 4, VDH = 16, VR_MAX = 8, VF = 128, VVOC = 256,
    VEMA = 8, VCONV = 16, VT = 128, VB = 16, VCHUNKS = VT / 16
};
#ifndef M_LN2
#define M_LN2 0.69314718055994530942
#endif

enum {
    FL_EMA_LTI    = 1,
    FL_ORTHO_LR4  = 2,
    FL_LOC_HYB    = 4,
    FL_BUS_RD     = 8,
    FL_BUS_CP     = 16,
    FL_ORTHO_LR8  = 32,
    FL_ORTHO_1S16 = 64
};

static inline int ortho_mode_r(int fl) {
    if (fl & FL_ORTHO_LR4) return 4;
    if (fl & FL_ORTHO_LR8) return 8;
    return VDH;
}
static inline int ortho_is_onesided(int fl) {
    return (fl & (FL_ORTHO_LR4 | FL_ORTHO_LR8 | FL_ORTHO_1S16)) != 0;
}
static inline int ortho_uses_proj(int fl) {
    return (fl & (FL_ORTHO_LR4 | FL_ORTHO_LR8)) != 0;
}

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

typedef struct { uint64_t s; } Rng;
static uint64_t rng_u64(Rng *r) {
    uint64_t z = (r->s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static float rng_f32(Rng *r) { return (float)((rng_u64(r) >> 40) * (1.0 / 16777216.0)); }
static float rng_n(Rng *r) {
    float u1 = rng_f32(r); if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853071795864f * rng_f32(r));
}
static inline float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

typedef struct {
    size_t emb_r, emb_i;
    struct {
        size_t n1, n2, hn;
        size_t wqr, wqi, wkr, wki, wvr, wvi, wor, woi;
        size_t ctrl_wr, ctrl_wi, ctrl_b, ortho_g;
        // Rotors: max(VDH/2)=8 blocks per head, 6 params each: rg, rho_raw, alpha, phi, th0, th1
        size_t rot;
        // Low-rank key/query projections for FL_ORTHO_LR: VH * VR * VDH complex each
        size_t pkr, pki, pqr, pqi;
        // Comp 1 EMA-8:
        size_t ema_a;            // VH * VEMA
        size_t ema_er, ema_ei;   // VH * VEMA * VDH (V7 Q-gated)
        size_t ema_b, ema_g;     // VH each (V7 Q-gated)
        size_t ema_w;            // VH * VEMA (V8 static LTI)
        // Comp 3 Local:
        size_t loc_gamma, loc_beta, loc_sink, loc_gain; // VH each
        size_t loc_cw;           // VH * VCONV (V8 static 16-tap Toeplitz conv)
        // FFN:
        size_t w1r, w1i, w2r, w2i, w3r, w3i;
    } L[VNL];
    size_t norm_f;
    // Bus: Online Complex Hermitian Ridge + distance-split Copy
    size_t rd_rl, rd_alp;        // VH each
    size_t cp_w, cp_gwr, cp_gwi, cp_gb;
    size_t n_params;
} VLayout;

static size_t va_alloc(size_t *c, size_t n) { size_t p = *c; *c += n; return p; }
static VLayout make_vlayout(void) {
    VLayout m; memset(&m, 0, sizeof m);
    size_t c = 0;
    m.emb_r = va_alloc(&c, (size_t)VVOC * VD);
    m.emb_i = va_alloc(&c, (size_t)VVOC * VD);
    for (int l = 0; l < VNL; l++) {
        m.L[l].n1 = va_alloc(&c, VD); m.L[l].n2 = va_alloc(&c, VD); m.L[l].hn = va_alloc(&c, VD);
        m.L[l].wqr = va_alloc(&c, VD*VD); m.L[l].wqi = va_alloc(&c, VD*VD);
        m.L[l].wkr = va_alloc(&c, VD*VD); m.L[l].wki = va_alloc(&c, VD*VD);
        m.L[l].wvr = va_alloc(&c, VD*VD); m.L[l].wvi = va_alloc(&c, VD*VD);
        m.L[l].wor = va_alloc(&c, VD*VD); m.L[l].woi = va_alloc(&c, VD*VD);
        m.L[l].ctrl_wr = va_alloc(&c, VH*VD); m.L[l].ctrl_wi = va_alloc(&c, VH*VD);
        m.L[l].ctrl_b  = va_alloc(&c, VH);    m.L[l].ortho_g = va_alloc(&c, VH);
        m.L[l].rot = va_alloc(&c, VH * (VDH / 2) * 6);
        m.L[l].pkr = va_alloc(&c, VH * VR_MAX * VDH); m.L[l].pki = va_alloc(&c, VH * VR_MAX * VDH);
        m.L[l].pqr = va_alloc(&c, VH * VR_MAX * VDH); m.L[l].pqi = va_alloc(&c, VH * VR_MAX * VDH);
        m.L[l].ema_a  = va_alloc(&c, VH * VEMA);
        m.L[l].ema_er = va_alloc(&c, VH * VEMA * VDH); m.L[l].ema_ei = va_alloc(&c, VH * VEMA * VDH);
        m.L[l].ema_b  = va_alloc(&c, VH); m.L[l].ema_g = va_alloc(&c, VH);
        m.L[l].ema_w  = va_alloc(&c, VH * VEMA);
        m.L[l].loc_gamma = va_alloc(&c, VH); m.L[l].loc_beta = va_alloc(&c, VH);
        m.L[l].loc_sink  = va_alloc(&c, VH); m.L[l].loc_gain = va_alloc(&c, VH);
        m.L[l].loc_cw = va_alloc(&c, VH * VCONV);
        m.L[l].w1r = va_alloc(&c, VF*VD); m.L[l].w1i = va_alloc(&c, VF*VD);
        m.L[l].w2r = va_alloc(&c, VF*VD); m.L[l].w2i = va_alloc(&c, VF*VD);
        m.L[l].w3r = va_alloc(&c, VD*VF); m.L[l].w3i = va_alloc(&c, VD*VF);
    }
    m.norm_f = va_alloc(&c, VD);
    m.rd_rl = va_alloc(&c, VH); m.rd_alp = va_alloc(&c, VH);
    m.cp_w = va_alloc(&c, 4); m.cp_gwr = va_alloc(&c, VD); m.cp_gwi = va_alloc(&c, VD); m.cp_gb = va_alloc(&c, 1);
    m.n_params = c;
    return m;
}

static size_t active_vparams(const VLayout *m, int fl) {
    size_t tot = (size_t)VVOC * VD * 2 + VD; // emb + norm_f
    for (int l = 0; l < VNL; l++) {
        tot += 3 * VD + 8 * VD * VD + 6 * VF * VD; // norms, QKVO, SwiGLU
        tot += 2 * VH * VD + 2 * VH; // ctrl_w, ctrl_b, ortho_g
        int rd = ortho_mode_r(fl);
        if (ortho_uses_proj(fl)) {
            tot += VH * (rd / 2) * 6 + 4 * VH * rd * VDH;
        } else {
            tot += VH * (VDH / 2) * 6;
        }
        tot += VH * VEMA; // ema_a
        if (fl & FL_EMA_LTI) tot += VH * VEMA;
        else tot += 2 * VH * VEMA * VDH + 2 * VH;
        if (fl & FL_LOC_HYB) tot += (VH / 2) * VCONV + (VH / 2) * 4;
        else tot += VH * 4;
    }
    if (fl & FL_BUS_RD) tot += 2 * VH;
    if (fl & FL_BUS_CP) tot += 4 + 2 * VD + 1;
    (void)m;
    return tot;
}

// Per-token FP16 recurrent + KV state bytes for inference at context window W=1024
static size_t state_bytes_fp16(int fl, int loc_w) {
    int rd = ortho_mode_r(fl);
    size_t ortho_c = (size_t)VNL * VH * VDH * (size_t)rd;
    size_t ema_c   = (size_t)VNL * VH * VEMA * VDH;
    size_t n_attn_h = (fl & FL_LOC_HYB) ? (VH / 2) : VH;
    size_t n_conv_h = (fl & FL_LOC_HYB) ? (VH / 2) : 0;
    // Attn KV ring: K+V complex per token; Conv ring: V complex only for VCONV=16 tokens!
    size_t kv_c = (size_t)VNL * (n_attn_h * (size_t)loc_w * 2 * VDH + n_conv_h * (size_t)VCONV * VDH);
    size_t ridge_c = (fl & FL_BUS_RD) ? (size_t)VH * 2 * VDH * VDH : 0; // P and A (or G and B)
    return (ortho_c + ema_c + kv_c + ridge_c) * 4; // 4 bytes per FP16 complex (half2)
}

static void init_vparams(const VLayout *m, float *p, uint64_t seed) {
    memset(p, 0, m->n_params * sizeof(float));
    Rng r = {seed};
    float se = 1.0f / sqrtf((float)VD);
    for (size_t i = 0; i < (size_t)VVOC * VD; i++) {
        p[m->emb_r + i] = 0.5f * se * rng_n(&r);
        p[m->emb_i + i] = 0.5f * se * rng_n(&r);
    }
    float sd = 1.0f / sqrtf(2.0f * (float)VD), sf = 1.0f / sqrtf(2.0f * (float)VF);
    float sp = 1.0f / sqrtf((float)VDH);
    for (int l = 0; l < VNL; l++) {
        for (int d = 0; d < VD; d++) { p[m->L[l].n1+d]=1.0f; p[m->L[l].n2+d]=1.0f; p[m->L[l].hn+d]=1.0f; }
        for (size_t i = 0; i < (size_t)VD*VD; i++) {
            p[m->L[l].wqr+i]=sd*rng_n(&r); p[m->L[l].wqi+i]=sd*rng_n(&r);
            p[m->L[l].wkr+i]=sd*rng_n(&r); p[m->L[l].wki+i]=sd*rng_n(&r);
            p[m->L[l].wvr+i]=sd*rng_n(&r); p[m->L[l].wvi+i]=sd*rng_n(&r);
            p[m->L[l].wor+i]=0.7f*sd*rng_n(&r); p[m->L[l].woi+i]=0.7f*sd*rng_n(&r);
        }
        for (size_t i = 0; i < (size_t)VH*VD; i++) {
            p[m->L[l].ctrl_wr+i] = 0.3f*sd*rng_n(&r);
            p[m->L[l].ctrl_wi+i] = 0.3f*sd*rng_n(&r);
        }
        for (int h = 0; h < VH; h++) {
            p[m->L[l].ctrl_b + h] = -1.0f;
            p[m->L[l].ortho_g + h] = 0.5f;
            for (int b = 0; b < VDH/2; b++) {
                float *rp = p + m->L[l].rot + (h*(VDH/2) + b)*6;
                rp[0] = -2.0f + 0.25f * rng_n(&r); // rg -> exp(-softplus(-2)) ~ 0.88
                rp[1] = -1.5f + 0.25f * rng_n(&r); // rho_raw -> gentle SL(2,C) boost
                rp[2] = 0.3f * rng_n(&r);          // alpha
                rp[3] = 0.2f * rng_n(&r);          // phi
                rp[4] = 0.3f * rng_n(&r);          // th0
                rp[5] = 0.3f * rng_n(&r);          // th1
            }
            for (int m_i = 0; m_i < VEMA; m_i++) {
                p[m->L[l].ema_a + h*VEMA + m_i] = -0.7f * (float)m_i; // alpha: 0.50 .. 0.0074
                p[m->L[l].ema_w + h*VEMA + m_i] = 0.5f / (float)VEMA; // matches V7 init scale!
                for (int c = 0; c < VDH; c++) {
                    size_t idx = (size_t)(h*VEMA + m_i)*VDH + c;
                    p[m->L[l].ema_er + idx] = 0.5f * sp * rng_n(&r);
                    p[m->L[l].ema_ei + idx] = 0.5f * sp * rng_n(&r);
                }
            }
            p[m->L[l].ema_b + h] = 1.0f;
            p[m->L[l].ema_g + h] = 0.5f;
            p[m->L[l].loc_gamma + h] = -2.0f + 0.7f * (float)h;
            p[m->L[l].loc_beta  + h] = 1.0f;
            p[m->L[l].loc_sink  + h] = 0.0f;
            p[m->L[l].loc_gain  + h] = 0.5f;
            float zc = 0.0f;
            for (int k = 0; k < VCONV; k++) zc += expf(-0.35f * (float)k);
            for (int k = 0; k < VCONV; k++) p[m->L[l].loc_cw + h*VCONV + k] = 0.5f * expf(-0.35f * (float)k) / zc;
        }
        for (size_t i = 0; i < (size_t)VH*VR_MAX*VDH; i++) {
            p[m->L[l].pkr+i] = sp*rng_n(&r); p[m->L[l].pki+i] = sp*rng_n(&r);
            p[m->L[l].pqr+i] = sp*rng_n(&r); p[m->L[l].pqi+i] = sp*rng_n(&r);
        }
        for (size_t i = 0; i < (size_t)VF*VD; i++) {
            p[m->L[l].w1r+i]=sd*rng_n(&r); p[m->L[l].w1i+i]=sd*rng_n(&r);
            p[m->L[l].w2r+i]=sd*rng_n(&r); p[m->L[l].w2i+i]=sd*rng_n(&r);
            p[m->L[l].w3r+i]=0.7f*sf*rng_n(&r); p[m->L[l].w3i+i]=0.7f*sf*rng_n(&r);
        }
    }
    for (int d = 0; d < VD; d++) p[m->norm_f + d] = 1.0f;
    for (int h = 0; h < VH; h++) { p[m->rd_rl + h] = 1.5f; p[m->rd_alp + h] = 0.15f; }
    for (int d = 0; d < VD; d++) { p[m->cp_gwr+d] = 0.2f*se*rng_n(&r); p[m->cp_gwi+d] = 0.2f*se*rng_n(&r); }
}

// Cartan-normalized SL(2,C) rotor: R = exp(-softplus(rg)-1e-4) * H_norm(rho,alpha) * U(phi,th0,th1)
// Exact sigma_max(R) = exp(-g) < 1, exact singular value ratio exp(+2*rho), zero singularities!
typedef struct {
    float r00r, r00i, r01r, r01i, r10r, r10i, r11r, r11i;
    float d, e2r, c, s, ca, sa, cp, sp, c0, s0, c1, s1;
    float u00r, u00i, u01r, u01i, u10r, u10i, u11r, u11i;
    float h00r, h01r, h01i, h10r, h10i, h11r;
    float sg_rg, sg_rho;
} Rotor2;

static void rotor_fwd(const float *rp, Rotor2 *o) {
    float g = softplusf(rp[0]) + 1e-4f, rho = softplusf(rp[1]);
    o->sg_rg = sigmoidf(rp[0]); o->sg_rho = sigmoidf(rp[1]);
    o->d = expf(-g); o->e2r = expf(-2.0f * rho);
    o->c = 0.5f * (1.0f + o->e2r); o->s = 0.5f * (1.0f - o->e2r);
    o->ca = cosf(rp[2]); o->sa = sinf(rp[2]);
    o->cp = cosf(rp[3]); o->sp = sinf(rp[3]);
    o->c0 = cosf(rp[4]); o->s0 = sinf(rp[4]);
    o->c1 = cosf(rp[5]); o->s1 = sinf(rp[5]);
    o->h00r = o->c; o->h11r = o->c;
    o->h01r = o->s * o->ca; o->h01i =  o->s * o->sa;
    o->h10r = o->s * o->ca; o->h10i = -o->s * o->sa;
    o->u00r =  o->cp * o->c0; o->u00i =  o->cp * o->s0;
    o->u01r = -o->sp * o->c1; o->u01i = -o->sp * o->s1;
    o->u10r =  o->sp * o->c1; o->u10i = -o->sp * o->s1;
    o->u11r =  o->cp * o->c0; o->u11i = -o->cp * o->s0;
    // R = d * H * U
    float hu00r = o->h00r*o->u00r + (o->h01r*o->u10r - o->h01i*o->u10i);
    float hu00i = o->h00r*o->u00i + (o->h01r*o->u10i + o->h01i*o->u10r);
    float hu01r = o->h00r*o->u01r + (o->h01r*o->u11r - o->h01i*o->u11i);
    float hu01i = o->h00r*o->u01i + (o->h01r*o->u11i + o->h01i*o->u11r);
    float hu10r = (o->h10r*o->u00r - o->h10i*o->u00i) + o->h11r*o->u10r;
    float hu10i = (o->h10r*o->u00i + o->h10i*o->u00r) + o->h11r*o->u10i;
    float hu11r = (o->h10r*o->u01r - o->h10i*o->u01i) + o->h11r*o->u11r;
    float hu11i = (o->h10r*o->u01i + o->h10i*o->u01r) + o->h11r*o->u11i;
    o->r00r = o->d * hu00r; o->r00i = o->d * hu00i;
    o->r01r = o->d * hu01r; o->r01i = o->d * hu01i;
    o->r10r = o->d * hu10r; o->r10i = o->d * hu10i;
    o->r11r = o->d * hu11r; o->r11i = o->d * hu11i;
}

static void rotor_bwd(const Rotor2 *o,
                      float dr00r, float dr00i, float dr01r, float dr01i,
                      float dr10r, float dr10i, float dr11r, float dr11i,
                      float *grp) {
    // dL/dg = -Re<dR, R>
    float dot_dR_R = dr00r*o->r00r + dr00i*o->r00i + dr01r*o->r01r + dr01i*o->r01i
                   + dr10r*o->r10r + dr10i*o->r10i + dr11r*o->r11r + dr11i*o->r11i;
    grp[0] += -dot_dR_R * o->sg_rg;
    // d(HU) = d * dR
    float a00r = o->d*dr00r, a00i = o->d*dr00i, a01r = o->d*dr01r, a01i = o->d*dr01i;
    float a10r = o->d*dr10r, a10i = o->d*dr10i, a11r = o->d*dr11r, a11i = o->d*dr11i;
    // dH = d(HU) * U^H
    float dh00r = (a00r*o->u00r + a00i*o->u00i) + (a01r*o->u01r + a01i*o->u01i);
    float dh01r = (a00r*o->u10r + a00i*o->u10i) + (a01r*o->u11r + a01i*o->u11i);
    float dh01i = (a00i*o->u10r - a00r*o->u10i) + (a01i*o->u11r - a01r*o->u11i);
    float dh10r = (a10r*o->u00r + a10i*o->u00i) + (a11r*o->u01r + a11i*o->u01i);
    float dh10i = (a10i*o->u00r - a10r*o->u00i) + (a11i*o->u01r - a11r*o->u01i);
    float dh11r = (a10r*o->u10r + a10i*o->u10i) + (a11r*o->u11r + a11i*o->u11i);
    // dU = H^H * d(HU) = H * d(HU) (since H is Hermitian!)
    float du00r = o->h00r*a00r + (o->h01r*a10r - o->h01i*a10i);
    float du00i = o->h00r*a00i + (o->h01r*a10i + o->h01i*a10r);
    float du01r = o->h00r*a01r + (o->h01r*a11r - o->h01i*a11i);
    float du01i = o->h00r*a01i + (o->h01r*a11i + o->h01i*a11r);
    float du10r = (o->h10r*a00r - o->h10i*a00i) + o->h11r*a10r;
    float du10i = (o->h10r*a00i + o->h10i*a00r) + o->h11r*a10i;
    float du11r = (o->h10r*a01r - o->h10i*a01i) + o->h11r*a11r;
    float du11i = (o->h10r*a01i + o->h10i*a01r) + o->h11r*a11i;
    // H: c=(1+e2r)/2 (dc/drho=-e2r), s=(1-e2r)/2 (ds/drho=+e2r)
    float dc = dh00r + dh11r;
    float ds = (dh01r + dh10r)*o->ca + (dh01i - dh10i)*o->sa;
    float dalpha = o->s * (-(dh01r + dh10r)*o->sa + (dh01i - dh10i)*o->ca);
    grp[1] += (-dc + ds) * o->e2r * o->sg_rho;
    grp[2] += dalpha;
    // U(phi, th0, th1):
    float dphi = -o->sp*(du00r*o->c0 + du00i*o->s0 + du11r*o->c0 - du11i*o->s0)
                 +o->cp*(-du01r*o->c1 - du01i*o->s1 + du10r*o->c1 - du10i*o->s1);
    float dth0 = o->cp*(-du00r*o->s0 + du00i*o->c0 - du11r*o->s0 - du11i*o->c0);
    float dth1 = o->sp*( du01r*o->s1 - du01i*o->c1 - du10r*o->s1 - du10i*o->c1);
    grp[3] += dphi; grp[4] += dth0; grp[5] += dth1;
}

static inline void lin_fwd(const float *wr, const float *wi, const float *xr, const float *xi, float *yr, float *yi, int O, int I) {
    for (int o = 0; o < O; o++) {
        const float *wrr = wr + o*I, *wii = wi + o*I; float sr = 0, si = 0;
        for (int i = 0; i < I; i++) { sr += wrr[i]*xr[i] - wii[i]*xi[i]; si += wrr[i]*xi[i] + wii[i]*xr[i]; }
        yr[o] = sr; yi[o] = si;
    }
}
static inline void lin_bwd(const float *wr, const float *wi, const float *xr, const float *xi,
                           const float *dyr, const float *dyi, float *gwr, float *gwi, float *dxr, float *dxi, int O, int I) {
    for (int o = 0; o < O; o++) {
        float dr = dyr[o], di = dyi[o];
        const float *wrr = wr + o*I, *wii = wi + o*I; float *gwrr = gwr + o*I, *gwii = gwi + o*I;
        for (int i = 0; i < I; i++) {
            gwrr[i] += dr*xr[i] + di*xi[i]; gwii[i] += di*xr[i] - dr*xi[i];
            dxr[i]  += wrr[i]*dr + wii[i]*di; dxi[i] += wrr[i]*di - wii[i]*dr;
        }
    }
}

static void extract_copy(const uint8_t *x, int T, int pt[VT], int pb[VT], float ps[VT]) {
    for (int t = 0; t < T; t++) {
        pt[t] = -1; pb[t] = 0; ps[t] = 0.0f;
        int bl = 0, bs = -1;
        for (int j = t - 1; j >= 0; j--) {
            int l = 0; while (l < 16 && l <= j && x[t - l] == x[j - l]) l++;
            if (l > bl && j + 1 < t) { bl = l; bs = j; if (bl == 16) break; }
        }
        if (bl >= 2 && bs >= 0) {
            pt[t] = (int)x[bs + 1];
            pb[t] = (bl == 2) ? 0 : (bl == 3 ? 1 : (bl <= 5 ? 2 : 3));
            ps[t] = logf(1.0f + (float)bl);
        }
    }
}

static void chol_f(int Dh, const double Hr[VDH][VDH], const double Hi[VDH][VDH],
                   double Lr[VDH][VDH], double Li[VDH][VDH]) {
    for (int i = 0; i < Dh; i++) for (int j = 0; j < Dh; j++) { Lr[i][j]=0; Li[i][j]=0; }
    for (int j = 0; j < Dh; j++) {
        double d = Hr[j][j]; for (int k = 0; k < j; k++) d -= Lr[j][k]*Lr[j][k] + Li[j][k]*Li[j][k];
        double ljj = sqrt(d > 1e-12 ? d : 1e-12); Lr[j][j] = ljj; double inv = 1.0 / ljj;
        for (int i = j + 1; i < Dh; i++) {
            double sr = Hr[i][j], si = Hi[i][j];
            for (int k = 0; k < j; k++) { sr -= Lr[i][k]*Lr[j][k] + Li[i][k]*Li[j][k]; si -= Li[i][k]*Lr[j][k] - Lr[i][k]*Li[j][k]; }
            Lr[i][j] = sr * inv; Li[i][j] = si * inv;
        }
    }
}
static void chol_s(int Dh, const double Lr[VDH][VDH], const double Li[VDH][VDH],
                   const double br[VDH], const double bi[VDH], double xr[VDH], double xi[VDH]) {
    double yr[VDH], yi[VDH];
    for (int i = 0; i < Dh; i++) {
        double sr = br[i], si = bi[i];
        for (int k = 0; k < i; k++) { sr -= Lr[i][k]*yr[k] - Li[i][k]*yi[k]; si -= Lr[i][k]*yi[k] + Li[i][k]*yr[k]; }
        yr[i] = sr / Lr[i][i]; yi[i] = si / Lr[i][i];
    }
    for (int i = Dh - 1; i >= 0; i--) {
        double sr = yr[i], si = yi[i];
        for (int k = i + 1; k < Dh; k++) { sr -= Lr[k][i]*xr[k] + Li[k][i]*xi[k]; si -= Lr[k][i]*xi[k] - Li[k][i]*xr[k]; }
        xr[i] = sr / Lr[i][i]; xi[i] = si / Lr[i][i];
    }
}

// Per-thread scratch buffer (allocated on heap so stack stays tiny!)
typedef struct {
    float xr[VNL+1][VT][VD], xi[VNL+1][VT][VD];
    float n1r[VNL][VT][VD], n1i[VNL][VT][VD], ir1[VNL][VT];
    float qr[VNL][VT][VD], qi[VNL][VT][VD], kr[VNL][VT][VD], ki[VNL][VT][VD];
    float vr[VNL][VT][VD], vi[VNL][VT][VD];
    float uqr[VNL][VT][VD], uqi[VNL][VT][VD], ukr[VNL][VT][VD], uki[VNL][VT][VD];
    float uvr[VNL][VT][VD], uvi[VNL][VT][VD];
    float iq[VNL][VT][VH], ik[VNL][VT][VH], iv[VNL][VT][VH];
    float rqr[VNL][VT][VD], rqi[VNL][VT][VD], rkr[VNL][VT][VD], rki[VNL][VT][VD];
    float ctrl_g[VNL][VT][VH];
    // Low-rank Ortho intermediates (up to VR_MAX = 8):
    float kpr[VNL][VT][VH][VR_MAX], kpi[VNL][VT][VH][VR_MAX], qpr[VNL][VT][VH][VR_MAX], qpi[VNL][VT][VH][VR_MAX];
    float tk_r[VNL][VT][VH][VR_MAX], tk_i[VNL][VT][VH][VR_MAX], tq_r[VNL][VT][VH][VR_MAX], tq_i[VNL][VT][VH][VR_MAX];
    float itk[VNL][VT][VH], itq[VNL][VT][VH];
    // Ortho state history per layer, head, token (max 16x16 per head):
    // M_prev[t] = state BEFORE step t (0 at t=0), A_st[t] = M_prev[t]*R, M_st[t] = state AFTER step t
    float Mr[VNL][VH][VT+1][VDH*VDH], Mi[VNL][VH][VT+1][VDH*VDH];
    float Ar[VNL][VH][VT][VDH*VDH],   Ai[VNL][VH][VT][VDH*VDH];
    float o_cvr[VNL][VH][VT][VDH], o_cvi[VNL][VH][VT][VDH];
    float o_svr[VNL][VH][VT][VDH], o_svi[VNL][VH][VT][VDH];
    float o_alr[VNL][VH][VT],      o_ali[VNL][VH][VT];
    // EMA-8 state history & weights:
    float esr[VNL][VH][VT+1][VEMA][VDH], esi[VNL][VH][VT+1][VEMA][VDH];
    float ew[VNL][VH][VT][VEMA], edr[VNL][VH][VT][VEMA], edi[VNL][VH][VT][VEMA];
    // Local attention weights:
    float attn_w[VNL][VH][VT][VT];
    // Combined head outputs & post-norm:
    float ytr[VNL][VT][VD], yti[VNL][VT][VD], ihr[VNL][VT][VH];
    float aor[VNL][VT][VD], aoi[VNL][VT][VD], midr[VNL][VT][VD], midi[VNL][VT][VD];
    float n2r[VNL][VT][VD], n2i[VNL][VT][VD], ir2[VNL][VT];
    float ur[VNL][VT][VF], ui[VNL][VT][VF], vfr[VNL][VT][VF], vfi[VNL][VT][VF];
    float hr[VNL][VT][VF], hi[VNL][VT][VF];
    Rotor2 rot[VNL][VH][VDH/2];
    // Final + Bus:
    float psir[VT][VD], psii[VT][VD], irf[VT], outr[VT][VD], outi[VT][VD];
    float u_inv[VT][VH], ur_n[VT][VD], ui_n[VT][VD];
    double rd_Lr[VCHUNKS][VH][VDH][VDH], rd_Li[VCHUNKS][VH][VDH][VDH];
    double rd_Br[VCHUNKS][VH][VDH][VDH], rd_Bi[VCHUNKS][VH][VDH][VDH];
    double rd_wr[VT][VD], rd_wi[VT][VD];
    float  rd_yr[VT][VD], rd_yi[VT][VD];
    float  cp_gate[VT], dlog[VT][VVOC];
} VScratch;

static double seq_fwd_bwd(const VLayout *m, const float *p, float *g, VScratch *s,
                          const uint8_t *x, const uint8_t *y_tgt, int T, int fl, int do_bwd) {
    float om[VDH];
    for (int c = 0; c < VDH; c++) om[c] = powf(1000.0f, -(float)c / (float)VDH);
    int use_lti  = (fl & FL_EMA_LTI) != 0;
    int use_1s   = ortho_is_onesided(fl);
    int use_proj = ortho_uses_proj(fl);
    int use_hyb  = (fl & FL_LOC_HYB) != 0;
    int Rdim     = ortho_mode_r(fl);
    int n_rot    = Rdim / 2;
    int nc = (T + 15) / 16;

    int cp_tok[VT], cp_bkt[VT]; float cp_sc[VT];
    if (fl & FL_BUS_CP) extract_copy(x, T, cp_tok, cp_bkt, cp_sc);

    for (int t = 0; t < T; t++) {
        int tok = x[t];
        for (int d = 0; d < VD; d++) {
            s->xr[0][t][d] = p[m->emb_r + tok*VD + d];
            s->xi[0][t][d] = p[m->emb_i + tok*VD + d];
        }
    }

    for (int l = 0; l < VNL; l++) {
        // Build rotors for all heads
        for (int h = 0; h < VH; h++) {
            for (int b = 0; b < n_rot; b++) {
                rotor_fwd(p + m->L[l].rot + (h*(VDH/2) + b)*6, &s->rot[l][h][b]);
            }
        }
        // Step 1: norm + Q,K,V,ctrl + unit norms + RoPE
        for (int t = 0; t < T; t++) {
            float s2 = 0;
            for (int d = 0; d < VD; d++) s2 += s->xr[l][t][d]*s->xr[l][t][d] + s->xi[l][t][d]*s->xi[l][t][d];
            s->ir1[l][t] = 1.0f / sqrtf(s2 * (1.0f / VD) + 1e-6f);
            for (int d = 0; d < VD; d++) {
                s->n1r[l][t][d] = s->xr[l][t][d] * s->ir1[l][t] * p[m->L[l].n1 + d];
                s->n1i[l][t][d] = s->xi[l][t][d] * s->ir1[l][t] * p[m->L[l].n1 + d];
            }
            lin_fwd(p+m->L[l].wqr, p+m->L[l].wqi, s->n1r[l][t], s->n1i[l][t], s->qr[l][t], s->qi[l][t], VD, VD);
            lin_fwd(p+m->L[l].wkr, p+m->L[l].wki, s->n1r[l][t], s->n1i[l][t], s->kr[l][t], s->ki[l][t], VD, VD);
            lin_fwd(p+m->L[l].wvr, p+m->L[l].wvi, s->n1r[l][t], s->n1i[l][t], s->vr[l][t], s->vi[l][t], VD, VD);
            for (int h = 0; h < VH; h++) {
                float cg = p[m->L[l].ctrl_b + h];
                const float *cwr = p + m->L[l].ctrl_wr + h*VD, *cwi = p + m->L[l].ctrl_wi + h*VD;
                for (int d = 0; d < VD; d++) cg += cwr[d]*s->n1r[l][t][d] + cwi[d]*s->n1i[l][t][d];
                s->ctrl_g[l][t][h] = sigmoidf(cg);
                float nq = 0, nk = 0, nv = 0;
                for (int c = 0; c < VDH; c++) {
                    int d = h*VDH + c;
                    nq += s->qr[l][t][d]*s->qr[l][t][d] + s->qi[l][t][d]*s->qi[l][t][d];
                    nk += s->kr[l][t][d]*s->kr[l][t][d] + s->ki[l][t][d]*s->ki[l][t][d];
                    nv += s->vr[l][t][d]*s->vr[l][t][d] + s->vi[l][t][d]*s->vi[l][t][d];
                }
                s->iq[l][t][h] = 1.0f / sqrtf(nq + 1e-6f);
                s->ik[l][t][h] = 1.0f / sqrtf(nk + 1e-6f);
                s->iv[l][t][h] = 1.0f / sqrtf(nv + 1e-6f);
                for (int c = 0; c < VDH; c++) {
                    int d = h*VDH + c;
                    float q0r = s->qr[l][t][d]*s->iq[l][t][h], q0i = s->qi[l][t][d]*s->iq[l][t][h];
                    float k0r = s->kr[l][t][d]*s->ik[l][t][h], k0i = s->ki[l][t][d]*s->ik[l][t][h];
                    float v0r = s->vr[l][t][d]*s->iv[l][t][h], v0i = s->vi[l][t][d]*s->iv[l][t][h];
                    s->uqr[l][t][d] = q0r; s->uqi[l][t][d] = q0i;
                    s->ukr[l][t][d] = k0r; s->uki[l][t][d] = k0i;
                    s->uvr[l][t][d] = v0r; s->uvi[l][t][d] = v0i;
                    float cs = cosf(om[c]*(float)t), sn = -sinf(om[c]*(float)t);
                    s->rqr[l][t][d] = q0r*cs - q0i*sn; s->rqi[l][t][d] = q0r*sn + q0i*cs;
                    s->rkr[l][t][d] = k0r*cs - k0i*sn; s->rki[l][t][d] = k0r*sn + k0i*cs;
                }
                if (use_proj) {
                    const float *pkr = p + m->L[l].pkr + h*VR_MAX*VDH, *pki = p + m->L[l].pki + h*VR_MAX*VDH;
                    const float *pqr = p + m->L[l].pqr + h*VR_MAX*VDH, *pqi = p + m->L[l].pqi + h*VR_MAX*VDH;
                    lin_fwd(pkr, pki, s->ukr[l][t] + h*VDH, s->uki[l][t] + h*VDH, s->kpr[l][t][h], s->kpi[l][t][h], Rdim, VDH);
                    lin_fwd(pqr, pqi, s->uqr[l][t] + h*VDH, s->uqi[l][t] + h*VDH, s->qpr[l][t][h], s->qpi[l][t][h], Rdim, VDH);
                    float nk2 = 0, nq2 = 0;
                    for (int c = 0; c < Rdim; c++) {
                        nk2 += s->kpr[l][t][h][c]*s->kpr[l][t][h][c] + s->kpi[l][t][h][c]*s->kpi[l][t][h][c];
                        nq2 += s->qpr[l][t][h][c]*s->qpr[l][t][h][c] + s->qpi[l][t][h][c]*s->qpi[l][t][h][c];
                    }
                    s->itk[l][t][h] = 1.0f / sqrtf(nk2 + 1e-6f);
                    s->itq[l][t][h] = 1.0f / sqrtf(nq2 + 1e-6f);
                    for (int c = 0; c < Rdim; c++) {
                        s->tk_r[l][t][h][c] = s->kpr[l][t][h][c]*s->itk[l][t][h];
                        s->tk_i[l][t][h][c] = s->kpi[l][t][h][c]*s->itk[l][t][h];
                        s->tq_r[l][t][h][c] = s->qpr[l][t][h][c]*s->itq[l][t][h];
                        s->tq_i[l][t][h][c] = s->qpi[l][t][h][c]*s->itq[l][t][h];
                    }
                }
            }
        }

        // Step 2: Per-head Comp 0 (Ortho) + Comp 1 (EMA-8) + Comp 3 (Local) -> y_tot
        for (int t = 0; t < T; t++) { memset(s->ytr[l][t], 0, VD*sizeof(float)); memset(s->yti[l][t], 0, VD*sizeof(float)); }

        for (int h = 0; h < VH; h++) {
            float og = p[m->L[l].ortho_g + h];
            // --- Comp 0: Ortho ---
            memset(s->Mr[l][h][0], 0, (size_t)VDH * Rdim * sizeof(float));
            memset(s->Mi[l][h][0], 0, (size_t)VDH * Rdim * sizeof(float));
            for (int t = 0; t < T; t++) {
                const float *Mpr = s->Mr[l][h][t],   *Mpi = s->Mi[l][h][t];
                float       *Atr = s->Ar[l][h][t],   *Ati = s->Ai[l][h][t];
                float       *Mnr = s->Mr[l][h][t+1], *Mni = s->Mi[l][h][t+1];
                const float *vh_r = s->uvr[l][t] + h*VDH, *vh_i = s->uvi[l][t] + h*VDH;
                float sv = s->ctrl_g[l][t][h];
                // A = M_prev * R (right multiply by 2x2 rotor blocks)
                for (int r = 0; r < VDH; r++) {
                    for (int b = 0; b < n_rot; b++) {
                        int c0 = 2*b, c1 = c0 + 1;
                        const Rotor2 *R = &s->rot[l][h][b];
                        float m0r = Mpr[r*Rdim+c0], m0i = Mpi[r*Rdim+c0];
                        float m1r = Mpr[r*Rdim+c1], m1i = Mpi[r*Rdim+c1];
                        Atr[r*Rdim+c0] = (m0r*R->r00r - m0i*R->r00i) + (m1r*R->r10r - m1i*R->r10i);
                        Ati[r*Rdim+c0] = (m0r*R->r00i + m0i*R->r00r) + (m1r*R->r10i + m1i*R->r10r);
                        Atr[r*Rdim+c1] = (m0r*R->r01r - m0i*R->r01i) + (m1r*R->r11r - m1i*R->r11i);
                        Ati[r*Rdim+c1] = (m0r*R->r01i + m0i*R->r01r) + (m1r*R->r11i + m1i*R->r11r);
                    }
                }
                if (!use_1s) {
                    // Exact V7 two-sided Ortho on 16x16
                    const float *kh_r = s->ukr[l][t] + h*VDH, *kh_i = s->uki[l][t] + h*VDH;
                    const float *qh_r = s->uqr[l][t] + h*VDH, *qh_i = s->uqi[l][t] + h*VDH;
                    float *cvr = s->o_cvr[l][h][t], *cvi = s->o_cvi[l][h][t];
                    float *svr = s->o_svr[l][h][t], *svi = s->o_svi[l][h][t];
                    memset(svr, 0, VDH*sizeof(float)); memset(svi, 0, VDH*sizeof(float));
                    for (int r = 0; r < VDH; r++) {
                        float cr = 0, ci = 0;
                        for (int c = 0; c < VDH; c++) {
                            float ar = Atr[r*VDH+c], ai = Ati[r*VDH+c];
                            cr += ar*kh_r[c] - ai*kh_i[c]; ci += ar*kh_i[c] + ai*kh_r[c];
                            svr[c] += vh_r[r]*ar + vh_i[r]*ai; svi[c] += vh_r[r]*ai - vh_i[r]*ar;
                        }
                        cvr[r] = cr; cvi[r] = ci;
                    }
                    float alr = 0, ali = 0;
                    for (int r = 0; r < VDH; r++) {
                        alr += vh_r[r]*cvr[r] + vh_i[r]*cvi[r];
                        ali += vh_r[r]*cvi[r] - vh_i[r]*cvr[r];
                    }
                    s->o_alr[l][h][t] = alr; s->o_ali[l][h][t] = ali;
                    for (int r = 0; r < VDH; r++) {
                        float yr = 0, yi = 0;
                        for (int c = 0; c < VDH; c++) {
                            float vkr = vh_r[r]*kh_r[c] + vh_i[r]*kh_i[c], vki = vh_i[r]*kh_r[c] - vh_r[r]*kh_i[c];
                            float t1r = (1.0f+alr)*vkr - ali*vki, t1i = (1.0f+alr)*vki + ali*vkr;
                            float t2r = vh_r[r]*svr[c] - vh_i[r]*svi[c], t2i = vh_r[r]*svi[c] + vh_i[r]*svr[c];
                            float t3r = cvr[r]*kh_r[c] + cvi[r]*kh_i[c], t3i = cvi[r]*kh_r[c] - cvr[r]*kh_i[c];
                            float mnr = Atr[r*VDH+c] + sv*(t1r - t2r - t3r);
                            float mni = Ati[r*VDH+c] + sv*(t1i - t2i - t3i);
                            Mnr[r*VDH+c] = mnr; Mni[r*VDH+c] = mni;
                            yr += mnr*qh_r[c] - mni*qh_i[c]; yi += mnr*qh_i[c] + mni*qh_r[c];
                        }
                        s->ytr[l][t][h*VDH+r] += og * yr; s->yti[l][t][h*VDH+r] += og * yi;
                    }
                } else {
                    // V8 One-Sided SL(2,C) DeltaNet-Ortho (Rdim = 4, 8, or 16!): M = A + sv*(v - A*tk)*tk^H
                    const float *tkr = use_proj ? s->tk_r[l][t][h] : (s->ukr[l][t] + h*VDH);
                    const float *tki = use_proj ? s->tk_i[l][t][h] : (s->uki[l][t] + h*VDH);
                    const float *tqr = use_proj ? s->tq_r[l][t][h] : (s->uqr[l][t] + h*VDH);
                    const float *tqi = use_proj ? s->tq_i[l][t][h] : (s->uqi[l][t] + h*VDH);
                    float *cvr = s->o_cvr[l][h][t], *cvi = s->o_cvi[l][h][t];
                    for (int r = 0; r < VDH; r++) {
                        float cr = 0, ci = 0;
                        for (int c = 0; c < Rdim; c++) {
                            float ar = Atr[r*Rdim+c], ai = Ati[r*Rdim+c];
                            cr += ar*tkr[c] - ai*tki[c]; ci += ar*tki[c] + ai*tkr[c];
                        }
                        cvr[r] = cr; cvi[r] = ci;
                        float dlr = vh_r[r] - cr, dli = vh_i[r] - ci;
                        float yr = 0, yi = 0;
                        for (int c = 0; c < Rdim; c++) {
                            float mnr = Atr[r*Rdim+c] + sv*(dlr*tkr[c] + dli*tki[c]);
                            float mni = Ati[r*Rdim+c] + sv*(dli*tkr[c] - dlr*tki[c]);
                            Mnr[r*Rdim+c] = mnr; Mni[r*Rdim+c] = mni;
                            yr += mnr*tqr[c] - mni*tqi[c]; yi += mnr*tqi[c] + mni*tqr[c];
                        }
                        s->ytr[l][t][h*VDH+r] += og * yr; s->yti[l][t][h*VDH+r] += og * yi;
                    }
                }
            }

            // --- Comp 1: EMA-8 (V7 Q-gated vs V8 Pure Static 8-Pole LTI) ---
            float alp[VEMA];
            for (int m_i = 0; m_i < VEMA; m_i++) alp[m_i] = sigmoidf(p[m->L[l].ema_a + h*VEMA + m_i]);
            memset(s->esr[l][h][0], 0, sizeof(s->esr[l][h][0]));
            memset(s->esi[l][h][0], 0, sizeof(s->esi[l][h][0]));
            float eb = p[m->L[l].ema_b + h], eg = p[m->L[l].ema_g + h];
            for (int t = 0; t < T; t++) {
                const float *vh_r = s->uvr[l][t] + h*VDH, *vh_i = s->uvi[l][t] + h*VDH;
                const float *qh_r = s->uqr[l][t] + h*VDH, *qh_i = s->uqi[l][t] + h*VDH;
                for (int m_i = 0; m_i < VEMA; m_i++) {
                    float a = alp[m_i], ma = 1.0f - a;
                    for (int c = 0; c < VDH; c++) {
                        s->esr[l][h][t+1][m_i][c] = ma*s->esr[l][h][t][m_i][c] + a*vh_r[c];
                        s->esi[l][h][t+1][m_i][c] = ma*s->esi[l][h][t][m_i][c] + a*vh_i[c];
                    }
                }
                if (use_lti) {
                    const float *wl = p + m->L[l].ema_w + h*VEMA;
                    for (int m_i = 0; m_i < VEMA; m_i++) {
                        float wm = wl[m_i];
                        for (int c = 0; c < VDH; c++) {
                            s->ytr[l][t][h*VDH+c] += wm * s->esr[l][h][t+1][m_i][c];
                            s->yti[l][t][h*VDH+c] += wm * s->esi[l][h][t+1][m_i][c];
                        }
                    }
                } else {
                    float sc[VEMA], mx = -1e30f;
                    for (int m_i = 0; m_i < VEMA; m_i++) {
                        const float *er = p + m->L[l].ema_er + (h*VEMA+m_i)*VDH;
                        const float *ei = p + m->L[l].ema_ei + (h*VEMA+m_i)*VDH;
                        float dr = 0, di = 0;
                        for (int c = 0; c < VDH; c++) {
                            dr += er[c]*qh_r[c] + ei[c]*qh_i[c];
                            di += er[c]*qh_i[c] - ei[c]*qh_r[c];
                        }
                        s->edr[l][h][t][m_i] = dr; s->edi[l][h][t][m_i] = di;
                        sc[m_i] = eb * (dr*dr + di*di);
                        if (sc[m_i] > mx) mx = sc[m_i];
                    }
                    float sm = 0;
                    for (int m_i = 0; m_i < VEMA; m_i++) { sc[m_i] = expf(sc[m_i] - mx); sm += sc[m_i]; }
                    float invs = 1.0f / sm;
                    for (int m_i = 0; m_i < VEMA; m_i++) {
                        float wm = sc[m_i] * invs; s->ew[l][h][t][m_i] = wm;
                        float wmg = wm * eg;
                        for (int c = 0; c < VDH; c++) {
                            s->ytr[l][t][h*VDH+c] += wmg * s->esr[l][h][t+1][m_i][c];
                            s->yti[l][t][h*VDH+c] += wmg * s->esi[l][h][t+1][m_i][c];
                        }
                    }
                }
            }

            // --- Comp 3: Local (V8 Static 16-Tap Toeplitz Conv on h < VH/2 vs Full RoPE Boltzmann Attn) ---
            if (use_hyb && h < VH / 2) {
                const float *cw = p + m->L[l].loc_cw + h*VCONV;
                for (int t = 0; t < T; t++) {
                    int kmax = (t + 1 < VCONV) ? (t + 1) : VCONV;
                    for (int k = 0; k < kmax; k++) {
                        float ck = cw[k];
                        const float *vrk = s->uvr[l][t-k] + h*VDH, *vik = s->uvi[l][t-k] + h*VDH;
                        for (int c = 0; c < VDH; c++) {
                            s->ytr[l][t][h*VDH+c] += ck * vrk[c];
                            s->yti[l][t][h*VDH+c] += ck * vik[c];
                        }
                    }
                }
            } else {
                float gam = 0.05f * softplusf(p[m->L[l].loc_gamma + h]);
                float beta = softplusf(p[m->L[l].loc_beta + h]);
                float sink = p[m->L[l].loc_sink + h], gn = p[m->L[l].loc_gain + h];
                for (int t = 0; t < T; t++) {
                    float sc[VT], mx = sink;
                    for (int j = 0; j <= t; j++) {
                        float dot = 0;
                        for (int c = 0; c < VDH; c++) {
                            int d = h*VDH + c;
                            dot += s->rqr[l][t][d]*s->rkr[l][j][d] + s->rqi[l][t][d]*s->rki[l][j][d];
                        }
                        sc[j] = beta*dot - gam*(float)(t - j);
                        if (sc[j] > mx) mx = sc[j];
                    }
                    float den = expf(sink - mx);
                    for (int j = 0; j <= t; j++) { sc[j] = expf(sc[j] - mx); den += sc[j]; }
                    float invd = 1.0f / den;
                    for (int j = 0; j <= t; j++) {
                        float wj = sc[j] * invd; s->attn_w[l][h][t][j] = wj;
                        float wjg = wj * gn;
                        for (int c = 0; c < VDH; c++) {
                            int d = h*VDH + c;
                            s->ytr[l][t][d] += wjg * s->uvr[l][j][d];
                            s->yti[l][t][d] += wjg * s->uvi[l][j][d];
                        }
                    }
                }
            }
        }

        // Step 3: Per-head RMSNorm -> Wo -> Residual -> SwiGLU FFN
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < VH; h++) {
                float hn2 = 0;
                for (int c = 0; c < VDH; c++) {
                    int d = h*VDH + c;
                    hn2 += s->ytr[l][t][d]*s->ytr[l][t][d] + s->yti[l][t][d]*s->yti[l][t][d];
                }
                s->ihr[l][t][h] = 1.0f / sqrtf(hn2 * (1.0f / VDH) + 1e-6f);
                for (int c = 0; c < VDH; c++) {
                    int d = h*VDH + c;
                    s->aor[l][t][d] = s->ytr[l][t][d] * s->ihr[l][t][h] * p[m->L[l].hn + d];
                    s->aoi[l][t][d] = s->yti[l][t][d] * s->ihr[l][t][h] * p[m->L[l].hn + d];
                }
            }
            float wro[VD], wio[VD];
            lin_fwd(p+m->L[l].wor, p+m->L[l].woi, s->aor[l][t], s->aoi[l][t], wro, wio, VD, VD);
            float s2 = 0;
            for (int d = 0; d < VD; d++) {
                s->midr[l][t][d] = s->xr[l][t][d] + wro[d];
                s->midi[l][t][d] = s->xi[l][t][d] + wio[d];
                s2 += s->midr[l][t][d]*s->midr[l][t][d] + s->midi[l][t][d]*s->midi[l][t][d];
            }
            s->ir2[l][t] = 1.0f / sqrtf(s2 * (1.0f / VD) + 1e-6f);
            for (int d = 0; d < VD; d++) {
                s->n2r[l][t][d] = s->midr[l][t][d] * s->ir2[l][t] * p[m->L[l].n2 + d];
                s->n2i[l][t][d] = s->midi[l][t][d] * s->ir2[l][t] * p[m->L[l].n2 + d];
            }
            lin_fwd(p+m->L[l].w1r, p+m->L[l].w1i, s->n2r[l][t], s->n2i[l][t], s->ur[l][t], s->ui[l][t], VF, VD);
            lin_fwd(p+m->L[l].w2r, p+m->L[l].w2i, s->n2r[l][t], s->n2i[l][t], s->vfr[l][t], s->vfi[l][t], VF, VD);
            for (int f = 0; f < VF; f++) {
                s->hr[l][t][f] = s->ur[l][t][f] * sigmoidf(s->ur[l][t][f]) * s->vfr[l][t][f];
                s->hi[l][t][f] = s->ui[l][t][f] * sigmoidf(s->ui[l][t][f]) * s->vfi[l][t][f];
            }
            float fr[VD], fi2[VD];
            lin_fwd(p+m->L[l].w3r, p+m->L[l].w3i, s->hr[l][t], s->hi[l][t], fr, fi2, VD, VF);
            for (int d = 0; d < VD; d++) {
                s->xr[l+1][t][d] = s->midr[l][t][d] + fr[d];
                s->xi[l+1][t][d] = s->midi[l][t][d] + fi2[d];
            }
        }
    }

    // Final norm_f -> optional Online Complex Hermitian Ridge + A_copy -> LM Head
    for (int t = 0; t < T; t++) {
        float s2 = 0;
        for (int d = 0; d < VD; d++) s2 += s->xr[VNL][t][d]*s->xr[VNL][t][d] + s->xi[VNL][t][d]*s->xi[VNL][t][d];
        s->irf[t] = 1.0f / sqrtf(s2 * (1.0f / VD) + 1e-6f);
        for (int d = 0; d < VD; d++) {
            s->psir[t][d] = s->xr[VNL][t][d] * s->irf[t] * p[m->norm_f + d];
            s->psii[t][d] = s->xi[VNL][t][d] * s->irf[t] * p[m->norm_f + d];
            s->outr[t][d] = s->psir[t][d]; s->outi[t][d] = s->psii[t][d];
        }
        if (fl & FL_BUS_RD) {
            for (int h = 0; h < VH; h++) {
                float n2 = 0;
                for (int c = 0; c < VDH; c++) { int d=h*VDH+c; n2 += s->psir[t][d]*s->psir[t][d] + s->psii[t][d]*s->psii[t][d]; }
                s->u_inv[t][h] = 1.0f / sqrtf(n2 + 1e-6f);
                for (int c = 0; c < VDH; c++) { int d=h*VDH+c; s->ur_n[t][d]=s->psir[t][d]*s->u_inv[t][h]; s->ui_n[t][d]=s->psii[t][d]*s->u_inv[t][h]; }
            }
        }
    }

    if (fl & FL_BUS_RD) {
        for (int h = 0; h < VH; h++) {
            double lam = 0.5 + (double)softplusf(p[m->rd_rl + h]);
            float alp = p[m->rd_alp + h];
            double Gr[VDH][VDH]={{0}}, Gi[VDH][VDH]={{0}}, Br[VDH][VDH]={{0}}, Bi[VDH][VDH]={{0}};
            for (int c = 0; c < nc; c++) {
                int t0 = c*16, t1 = (t0+16 < T) ? (t0+16) : T;
                double Hr[VDH][VDH], Hi[VDH][VDH];
                for (int i = 0; i < VDH; i++) for (int j = 0; j < VDH; j++) {
                    Hr[i][j] = Gr[i][j] + ((i == j) ? lam : 0.0); Hi[i][j] = Gi[i][j];
                    s->rd_Br[c][h][i][j] = Br[i][j]; s->rd_Bi[c][h][i][j] = Bi[i][j];
                }
                chol_f(VDH, Hr, Hi, s->rd_Lr[c][h], s->rd_Li[c][h]);
                for (int t = t0; t < t1; t++) {
                    double pr[VDH], pi[VDH], wtr[VDH], wti[VDH];
                    for (int k = 0; k < VDH; k++) { pr[k]=s->ur_n[t][h*VDH+k]; pi[k]=s->ui_n[t][h*VDH+k]; }
                    chol_s(VDH, s->rd_Lr[c][h], s->rd_Li[c][h], pr, pi, wtr, wti);
                    for (int k = 0; k < VDH; k++) { s->rd_wr[t][h*VDH+k]=wtr[k]; s->rd_wi[t][h*VDH+k]=wti[k]; }
                    for (int i = 0; i < VDH; i++) {
                        double sr = 0, si = 0;
                        for (int j = 0; j < VDH; j++) { sr += Br[i][j]*wtr[j] - Bi[i][j]*wti[j]; si += Br[i][j]*wti[j] + Bi[i][j]*wtr[j]; }
                        int d = h*VDH + i; s->rd_yr[t][d] = (float)sr; s->rd_yi[t][d] = (float)si;
                        s->outr[t][d] += alp*(float)sr; s->outi[t][d] += alp*(float)si;
                    }
                }
                for (int t = t0; t < t1; t++) {
                    int ytok = x[t + 1]; // strictly causal: t+1 <= 16*(c+1) <= next query
                    const float *er = p + m->emb_r + ytok*VD + h*VDH, *ei = p + m->emb_i + ytok*VD + h*VDH;
                    const float *pr = s->ur_n[t] + h*VDH, *pi = s->ui_n[t] + h*VDH;
                    for (int i = 0; i < VDH; i++) for (int j = 0; j < VDH; j++) {
                        Gr[i][j] += (double)pr[i]*pr[j] + (double)pi[i]*pi[j];
                        Gi[i][j] += (double)pi[i]*pr[j] - (double)pr[i]*pi[j];
                        Br[i][j] += (double)er[i]*pr[j] + (double)ei[i]*pi[j];
                        Bi[i][j] += (double)ei[i]*pr[j] - (double)er[i]*pi[j];
                    }
                }
            }
        }
    }

    double loss_sum = 0.0;
    for (int t = 0; t < T; t++) {
        float lg[VVOC], mx = -1e30f;
        for (int v = 0; v < VVOC; v++) {
            float sc = 0; const float *er = p + m->emb_r + v*VD, *ei = p + m->emb_i + v*VD;
            for (int d = 0; d < VD; d++) sc += er[d]*s->outr[t][d] + ei[d]*s->outi[t][d];
            lg[v] = sc;
        }
        s->cp_gate[t] = 0.0f;
        if ((fl & FL_BUS_CP) && cp_tok[t] >= 0) {
            float gz = p[m->cp_gb];
            for (int d = 0; d < VD; d++) gz += p[m->cp_gwr+d]*s->psir[t][d] + p[m->cp_gwi+d]*s->psii[t][d];
            s->cp_gate[t] = sigmoidf(gz);
            lg[cp_tok[t]] += s->cp_gate[t] * p[m->cp_w + cp_bkt[t]] * cp_sc[t];
        }
        for (int v = 0; v < VVOC; v++) if (lg[v] > mx) mx = lg[v];
        float sm = 0; for (int v = 0; v < VVOC; v++) { s->dlog[t][v] = expf(lg[v] - mx); sm += s->dlog[t][v]; }
        loss_sum += (double)(mx - lg[y_tgt[t]]) + log((double)sm);
        if (do_bwd) {
            float invs = 1.0f / sm, sc = 1.0f / (float)T;
            for (int v = 0; v < VVOC; v++) s->dlog[t][v] = (s->dlog[t][v]*invs - (v == y_tgt[t] ? 1.0f : 0.0f)) * sc;
        }
    }
    if (!do_bwd) return loss_sum / ((double)T * M_LN2);

    // ======================== EXACT ANALYTICAL BACKWARD ========================
    float dour[VT][VD], doui[VT][VD], dpsir[VT][VD], dpsii[VT][VD], dur_n[VT][VD], dui_n[VT][VD];
    memset(dur_n, 0, sizeof dur_n); memset(dui_n, 0, sizeof dui_n);
    for (int t = 0; t < T; t++) {
        memset(dour[t], 0, VD*sizeof(float)); memset(doui[t], 0, VD*sizeof(float));
        memset(dpsir[t], 0, VD*sizeof(float)); memset(dpsii[t], 0, VD*sizeof(float));
        if ((fl & FL_BUS_CP) && cp_tok[t] >= 0) {
            float dl = s->dlog[t][cp_tok[t]], cw = p[m->cp_w+cp_bkt[t]], sc = cp_sc[t], cg = s->cp_gate[t];
            g[m->cp_w + cp_bkt[t]] += dl * cg * sc;
            float dgz = dl * cw * sc * cg * (1.0f - cg);
            g[m->cp_gb] += dgz;
            for (int d = 0; d < VD; d++) {
                g[m->cp_gwr+d] += dgz * s->psir[t][d]; g[m->cp_gwi+d] += dgz * s->psii[t][d];
                dpsir[t][d] += dgz * p[m->cp_gwr+d]; dpsii[t][d] += dgz * p[m->cp_gwi+d];
            }
        }
        for (int v = 0; v < VVOC; v++) {
            float dl = s->dlog[t][v];
            const float *er = p + m->emb_r + v*VD, *ei = p + m->emb_i + v*VD;
            float *ger = g + m->emb_r + v*VD, *gei = g + m->emb_i + v*VD;
            for (int d = 0; d < VD; d++) {
                ger[d] += dl * s->outr[t][d]; gei[d] += dl * s->outi[t][d];
                dour[t][d] += dl * er[d]; doui[t][d] += dl * ei[d];
            }
        }
        for (int d = 0; d < VD; d++) { dpsir[t][d] += dour[t][d]; dpsii[t][d] += doui[t][d]; }
    }

    if (fl & FL_BUS_RD) {
        for (int h = 0; h < VH; h++) {
            float alp = p[m->rd_alp + h];
            double dalp = 0.0, dlam = 0.0;
            double dGr[VDH][VDH]={{0}}, dGi[VDH][VDH]={{0}}, dBr[VDH][VDH]={{0}}, dBi[VDH][VDH]={{0}};
            for (int c = nc - 1; c >= 0; c--) {
                int t0 = c*16, t1 = (t0+16 < T) ? (t0+16) : T;
                if (c < nc - 1) {
                    for (int t = t0; t < t1; t++) {
                        int ytok = x[t + 1];
                        const float *er = p + m->emb_r + ytok*VD + h*VDH, *ei = p + m->emb_i + ytok*VD + h*VDH;
                        float *ger = g + m->emb_r + ytok*VD + h*VDH, *gei = g + m->emb_i + ytok*VD + h*VDH;
                        const float *pr = s->ur_n[t] + h*VDH, *pi = s->ui_n[t] + h*VDH;
                        for (int i = 0; i < VDH; i++) {
                            double ger_i = 0, gei_i = 0, gpr_i = 0, gpi_i = 0;
                            for (int j = 0; j < VDH; j++) {
                                ger_i += dBr[i][j]*pr[j] - dBi[i][j]*pi[j];
                                gei_i += dBr[i][j]*pi[j] + dBi[i][j]*pr[j];
                                gpr_i += (dBr[j][i]*er[j] + dBi[j][i]*ei[j]) + (dGr[i][j]*pr[j] - dGi[i][j]*pi[j]) + (dGr[j][i]*pr[j] + dGi[j][i]*pi[j]);
                                gpi_i += (dBr[j][i]*ei[j] - dBi[j][i]*er[j]) + (dGr[i][j]*pi[j] + dGi[i][j]*pr[j]) + (dGr[j][i]*pi[j] - dGi[j][i]*pr[j]);
                            }
                            ger[i] += (float)ger_i; gei[i] += (float)gei_i;
                            dur_n[t][h*VDH+i] += (float)gpr_i; dui_n[t][h*VDH+i] += (float)gpi_i;
                        }
                    }
                }
                for (int t = t0; t < t1; t++) {
                    double dyr[VDH], dyi[VDH], dwr[VDH]={0}, dwi[VDH]={0}, qr[VDH], qi[VDH];
                    for (int i = 0; i < VDH; i++) {
                        int d = h*VDH + i;
                        dalp += (double)dour[t][d]*s->rd_yr[t][d] + (double)doui[t][d]*s->rd_yi[t][d];
                        dyr[i] = (double)alp * dour[t][d]; dyi[i] = (double)alp * doui[t][d];
                    }
                    const double *wtr = s->rd_wr[t] + h*VDH, *wti = s->rd_wi[t] + h*VDH;
                    for (int i = 0; i < VDH; i++) for (int j = 0; j < VDH; j++) {
                        dBr[i][j] += dyr[i]*wtr[j] + dyi[i]*wti[j];
                        dBi[i][j] += dyi[i]*wtr[j] - dyr[i]*wti[j];
                        dwr[j] += s->rd_Br[c][h][i][j]*dyr[i] + s->rd_Bi[c][h][i][j]*dyi[i];
                        dwi[j] += s->rd_Br[c][h][i][j]*dyi[i] - s->rd_Bi[c][h][i][j]*dyr[i];
                    }
                    chol_s(VDH, s->rd_Lr[c][h], s->rd_Li[c][h], dwr, dwi, qr, qi);
                    for (int i = 0; i < VDH; i++) {
                        dur_n[t][h*VDH+i] += (float)qr[i]; dui_n[t][h*VDH+i] += (float)qi[i];
                        dlam -= qr[i]*wtr[i] + qi[i]*wti[i];
                        for (int j = 0; j < VDH; j++) {
                            dGr[i][j] -= qr[i]*wtr[j] + qi[i]*wti[j];
                            dGi[i][j] -= qi[i]*wtr[j] - qr[i]*wti[j];
                        }
                    }
                }
            }
            g[m->rd_alp + h] += (float)dalp;
            g[m->rd_rl  + h] += (float)(dlam * (double)sigmoidf(p[m->rd_rl + h]));
        }
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < VH; h++) {
                float dot = 0;
                for (int c = 0; c < VDH; c++) { int d=h*VDH+c; dot += dur_n[t][d]*s->ur_n[t][d] + dui_n[t][d]*s->ui_n[t][d]; }
                for (int c = 0; c < VDH; c++) {
                    int d = h*VDH + c;
                    dpsir[t][d] += s->u_inv[t][h] * (dur_n[t][d] - dot * s->ur_n[t][d]);
                    dpsii[t][d] += s->u_inv[t][h] * (dui_n[t][d] - dot * s->ui_n[t][d]);
                }
            }
        }
    }

    float dxr[VT][VD], dxi[VT][VD];
    for (int t = 0; t < T; t++) {
        float dot = 0;
        for (int d = 0; d < VD; d++) {
            g[m->norm_f + d] += (dpsir[t][d]*s->xr[VNL][t][d] + dpsii[t][d]*s->xi[VNL][t][d]) * s->irf[t];
            dot += (dpsir[t][d]*s->xr[VNL][t][d] + dpsii[t][d]*s->xi[VNL][t][d]) * p[m->norm_f + d];
        }
        float c0 = dot * (s->irf[t]*s->irf[t]*s->irf[t] / (float)VD);
        for (int d = 0; d < VD; d++) {
            dxr[t][d] = dpsir[t][d]*p[m->norm_f+d]*s->irf[t] - s->xr[VNL][t][d]*c0;
            dxi[t][d] = dpsii[t][d]*p[m->norm_f+d]*s->irf[t] - s->xi[VNL][t][d]*c0;
        }
    }

    for (int l = VNL - 1; l >= 0; l--) {
        // FFN + Wo backward
        float dmidr[VT][VD], dmidi[VT][VD], dytr[VT][VD], dyti[VT][VD];
        for (int t = 0; t < T; t++) {
            float dhr[VF]={0}, dhi[VF]={0};
            lin_bwd(p+m->L[l].w3r, p+m->L[l].w3i, s->hr[l][t], s->hi[l][t], dxr[t], dxi[t], g+m->L[l].w3r, g+m->L[l].w3i, dhr, dhi, VD, VF);
            float dur[VF], dui[VF], dvfr[VF], dvfi[VF];
            for (int f = 0; f < VF; f++) {
                float sr = sigmoidf(s->ur[l][t][f]), si = sigmoidf(s->ui[l][t][f]);
                dvfr[f] = dhr[f] * s->ur[l][t][f] * sr;
                dvfi[f] = dhi[f] * s->ui[l][t][f] * si;
                dur[f]  = dhr[f] * s->vfr[l][t][f] * (sr*(1.0f + s->ur[l][t][f]*(1.0f - sr)));
                dui[f]  = dhi[f] * s->vfi[l][t][f] * (si*(1.0f + s->ui[l][t][f]*(1.0f - si)));
            }
            float dn2r[VD]={0}, dn2i[VD]={0};
            lin_bwd(p+m->L[l].w1r, p+m->L[l].w1i, s->n2r[l][t], s->n2i[l][t], dur, dui, g+m->L[l].w1r, g+m->L[l].w1i, dn2r, dn2i, VF, VD);
            lin_bwd(p+m->L[l].w2r, p+m->L[l].w2i, s->n2r[l][t], s->n2i[l][t], dvfr, dvfi, g+m->L[l].w2r, g+m->L[l].w2i, dn2r, dn2i, VF, VD);
            float dot2 = 0;
            for (int d = 0; d < VD; d++) {
                g[m->L[l].n2 + d] += (dn2r[d]*s->midr[l][t][d] + dn2i[d]*s->midi[l][t][d]) * s->ir2[l][t];
                dot2 += (dn2r[d]*s->midr[l][t][d] + dn2i[d]*s->midi[l][t][d]) * p[m->L[l].n2 + d];
            }
            float c2 = dot2 * (s->ir2[l][t]*s->ir2[l][t]*s->ir2[l][t] / (float)VD);
            for (int d = 0; d < VD; d++) {
                dmidr[t][d] = dxr[t][d] + dn2r[d]*p[m->L[l].n2+d]*s->ir2[l][t] - s->midr[l][t][d]*c2;
                dmidi[t][d] = dxi[t][d] + dn2i[d]*p[m->L[l].n2+d]*s->ir2[l][t] - s->midi[l][t][d]*c2;
            }
            float daor[VD]={0}, daoi[VD]={0};
            lin_bwd(p+m->L[l].wor, p+m->L[l].woi, s->aor[l][t], s->aoi[l][t], dmidr[t], dmidi[t], g+m->L[l].wor, g+m->L[l].woi, daor, daoi, VD, VD);
            for (int h = 0; h < VH; h++) {
                float dot = 0;
                for (int c = 0; c < VDH; c++) {
                    int d = h*VDH + c;
                    g[m->L[l].hn + d] += (daor[d]*s->ytr[l][t][d] + daoi[d]*s->yti[l][t][d]) * s->ihr[l][t][h];
                    dot += (daor[d]*s->ytr[l][t][d] + daoi[d]*s->yti[l][t][d]) * p[m->L[l].hn + d];
                }
                float ch = dot * (s->ihr[l][t][h]*s->ihr[l][t][h]*s->ihr[l][t][h] / (float)VDH);
                for (int c = 0; c < VDH; c++) {
                    int d = h*VDH + c;
                    dytr[t][d] = daor[d]*p[m->L[l].hn+d]*s->ihr[l][t][h] - s->ytr[l][t][d]*ch;
                    dyti[t][d] = daoi[d]*p[m->L[l].hn+d]*s->ihr[l][t][h] - s->yti[l][t][d]*ch;
                }
            }
        }

        // Accumulate gradients onto unit-normalized (uq, uk, uv), RoPE (rq, rk), and ctrl_g
        float duqr[VT][VD], duqi[VT][VD], dukr[VT][VD], duki[VT][VD], duvr[VT][VD], duvi[VT][VD];
        float drqr[VT][VD], drqi[VT][VD], drkr[VT][VD], drki[VT][VD], dctrl[VT][VH];
        memset(duqr,0,sizeof duqr); memset(duqi,0,sizeof duqi);
        memset(dukr,0,sizeof dukr); memset(duki,0,sizeof duki);
        memset(duvr,0,sizeof duvr); memset(duvi,0,sizeof duvi);
        memset(drqr,0,sizeof drqr); memset(drqi,0,sizeof drqi);
        memset(drkr,0,sizeof drkr); memset(drki,0,sizeof drki);
        memset(dctrl,0,sizeof dctrl);

        for (int h = 0; h < VH; h++) {
            // --- Comp 3 Backward ---
            if (use_hyb && h < VH / 2) {
                const float *cw = p + m->L[l].loc_cw + h*VCONV;
                float *gcw = g + m->L[l].loc_cw + h*VCONV;
                for (int t = 0; t < T; t++) {
                    int kmax = (t + 1 < VCONV) ? (t + 1) : VCONV;
                    for (int k = 0; k < kmax; k++) {
                        float ck = cw[k], dot = 0;
                        const float *vrk = s->uvr[l][t-k] + h*VDH, *vik = s->uvi[l][t-k] + h*VDH;
                        for (int c = 0; c < VDH; c++) {
                            int d = h*VDH + c;
                            dot += dytr[t][d]*vrk[c] + dyti[t][d]*vik[c];
                            duvr[t-k][d] += dytr[t][d]*ck; duvi[t-k][d] += dyti[t][d]*ck;
                        }
                        gcw[k] += dot;
                    }
                }
            } else {
                float raw_gam = p[m->L[l].loc_gamma+h], raw_beta = p[m->L[l].loc_beta+h];
                float beta = softplusf(raw_beta), gn = p[m->L[l].loc_gain+h];
                float dgam_t = 0, dbeta_t = 0, dsink_t = 0, dgn_t = 0;
                for (int t = 0; t < T; t++) {
                    float dwo[VT], sum_w = 0, sw_dwo = 0;
                    for (int j = 0; j <= t; j++) {
                        float wj = s->attn_w[l][h][t][j]; sum_w += wj; float dv_dot = 0;
                        for (int c = 0; c < VDH; c++) {
                            int d = h*VDH + c;
                            dv_dot += dytr[t][d]*s->uvr[l][j][d] + dyti[t][d]*s->uvi[l][j][d];
                            duvr[j][d] += dytr[t][d]*wj*gn; duvi[j][d] += dyti[t][d]*wj*gn;
                        }
                        dgn_t += wj*dv_dot; dwo[j] = gn*dv_dot; sw_dwo += wj*dwo[j];
                    }
                    dsink_t += -(1.0f - sum_w)*sw_dwo;
                    for (int j = 0; j <= t; j++) {
                        float ds = s->attn_w[l][h][t][j]*(dwo[j] - sw_dwo);
                        dgam_t -= ds*(float)(t - j); float dot = 0;
                        for (int c = 0; c < VDH; c++) {
                            int d = h*VDH + c;
                            dot += s->rqr[l][t][d]*s->rkr[l][j][d] + s->rqi[l][t][d]*s->rki[l][j][d];
                            drqr[t][d] += ds*beta*s->rkr[l][j][d]; drqi[t][d] += ds*beta*s->rki[l][j][d];
                            drkr[j][d] += ds*beta*s->rqr[l][t][d]; drki[j][d] += ds*beta*s->rqi[l][t][d];
                        }
                        dbeta_t += ds*dot;
                    }
                }
                g[m->L[l].loc_gamma+h] += dgam_t*0.05f*sigmoidf(raw_gam);
                g[m->L[l].loc_beta+h]  += dbeta_t*sigmoidf(raw_beta);
                g[m->L[l].loc_sink+h]  += dsink_t;
                g[m->L[l].loc_gain+h]  += dgn_t;
            }

            // --- Comp 1 Backward (EMA-8) ---
            float alp[VEMA], dalp_a[VEMA] = {0};
            for (int m_i = 0; m_i < VEMA; m_i++) alp[m_i] = sigmoidf(p[m->L[l].ema_a + h*VEMA + m_i]);
            float dsr[VEMA][VDH] = {{0}}, dsi[VEMA][VDH] = {{0}};
            float eb = p[m->L[l].ema_b + h], eg = p[m->L[l].ema_g + h];
            float deb_t = 0, deg_t = 0;
            for (int t = T - 1; t >= 0; t--) {
                if (use_lti) {
                    const float *wl = p + m->L[l].ema_w + h*VEMA;
                    float *gwl = g + m->L[l].ema_w + h*VEMA;
                    for (int m_i = 0; m_i < VEMA; m_i++) {
                        float wm = wl[m_i], dwm = 0;
                        for (int c = 0; c < VDH; c++) {
                            int d = h*VDH + c;
                            dwm += dytr[t][d]*s->esr[l][h][t+1][m_i][c] + dyti[t][d]*s->esi[l][h][t+1][m_i][c];
                            dsr[m_i][c] += dytr[t][d]*wm; dsi[m_i][c] += dyti[t][d]*wm;
                        }
                        gwl[m_i] += dwm;
                    }
                } else {
                    float dwo[VEMA], sw = 0;
                    for (int m_i = 0; m_i < VEMA; m_i++) {
                        float wm = s->ew[l][h][t][m_i], dot = 0;
                        for (int c = 0; c < VDH; c++) {
                            int d = h*VDH + c;
                            dot += dytr[t][d]*s->esr[l][h][t+1][m_i][c] + dyti[t][d]*s->esi[l][h][t+1][m_i][c];
                            dsr[m_i][c] += dytr[t][d]*(wm*eg); dsi[m_i][c] += dyti[t][d]*(wm*eg);
                        }
                        deg_t += wm*dot; dwo[m_i] = eg*dot; sw += wm*dwo[m_i];
                    }
                    const float *qh_r = s->uqr[l][t] + h*VDH, *qh_i = s->uqi[l][t] + h*VDH;
                    for (int m_i = 0; m_i < VEMA; m_i++) {
                        float dsc = s->ew[l][h][t][m_i]*(dwo[m_i] - sw);
                        float dr = s->edr[l][h][t][m_i], di = s->edi[l][h][t][m_i];
                        deb_t += dsc*(dr*dr + di*di);
                        float ddr = 2.0f*eb*dsc*dr, ddi = 2.0f*eb*dsc*di;
                        const float *er = p + m->L[l].ema_er + (h*VEMA+m_i)*VDH;
                        const float *ei = p + m->L[l].ema_ei + (h*VEMA+m_i)*VDH;
                        float *ger = g + m->L[l].ema_er + (h*VEMA+m_i)*VDH;
                        float *gei = g + m->L[l].ema_ei + (h*VEMA+m_i)*VDH;
                        // dr = er*qr + ei*qi, di = er*qi - ei*qr
                        for (int c = 0; c < VDH; c++) {
                            int d = h*VDH + c;
                            ger[c] += ddr*qh_r[c] + ddi*qh_i[c];
                            gei[c] += ddr*qh_i[c] - ddi*qh_r[c];
                            duqr[t][d] += ddr*er[c] - ddi*ei[c];
                            duqi[t][d] += ddr*ei[c] + ddi*er[c];
                        }
                    }
                }
                const float *vh_r = s->uvr[l][t] + h*VDH, *vh_i = s->uvi[l][t] + h*VDH;
                for (int m_i = 0; m_i < VEMA; m_i++) {
                    float a = alp[m_i], ma = 1.0f - a, da = 0;
                    for (int c = 0; c < VDH; c++) {
                        int d = h*VDH + c;
                        da += dsr[m_i][c]*(vh_r[c] - s->esr[l][h][t][m_i][c]) + dsi[m_i][c]*(vh_i[c] - s->esi[l][h][t][m_i][c]);
                        duvr[t][d] += a * dsr[m_i][c]; duvi[t][d] += a * dsi[m_i][c];
                        dsr[m_i][c] *= ma; dsi[m_i][c] *= ma;
                    }
                    dalp_a[m_i] += da;
                }
            }
            for (int m_i = 0; m_i < VEMA; m_i++) g[m->L[l].ema_a + h*VEMA + m_i] += dalp_a[m_i]*alp[m_i]*(1.0f - alp[m_i]);
            if (!use_lti) { g[m->L[l].ema_b + h] += deb_t; g[m->L[l].ema_g + h] += deg_t; }

            // --- Comp 0 Backward (Ortho) ---
            float og = p[m->L[l].ortho_g + h], dog = 0;
            float dMr[VDH*VDH] = {0}, dMi[VDH*VDH] = {0};
            float dR00r[VDH/2]={0}, dR00i[VDH/2]={0}, dR01r[VDH/2]={0}, dR01i[VDH/2]={0};
            float dR10r[VDH/2]={0}, dR10i[VDH/2]={0}, dR11r[VDH/2]={0}, dR11i[VDH/2]={0};
            for (int t = T - 1; t >= 0; t--) {
                const float *Mpr = s->Mr[l][h][t],   *Mpi = s->Mi[l][h][t];
                const float *Atr = s->Ar[l][h][t],   *Ati = s->Ai[l][h][t];
                const float *Mnr = s->Mr[l][h][t+1], *Mni = s->Mi[l][h][t+1];
                const float *vh_r = s->uvr[l][t] + h*VDH, *vh_i = s->uvi[l][t] + h*VDH;
                float sv = s->ctrl_g[l][t][h];
                float dy0r[VDH], dy0i[VDH];
                for (int r = 0; r < VDH; r++) {
                    dy0r[r] = og * dytr[t][h*VDH+r]; dy0i[r] = og * dyti[t][h*VDH+r];
                }
                float dAr[VDH*VDH], dAi[VDH*VDH];
                if (!use_1s) {
                    const float *kh_r = s->ukr[l][t] + h*VDH, *kh_i = s->uki[l][t] + h*VDH;
                    const float *qh_r = s->uqr[l][t] + h*VDH, *qh_i = s->uqi[l][t] + h*VDH;
                    const float *cvr = s->o_cvr[l][h][t], *cvi = s->o_cvi[l][h][t];
                    const float *svr = s->o_svr[l][h][t], *svi = s->o_svi[l][h][t];
                    float alr = s->o_alr[l][h][t], ali = s->o_ali[l][h][t];
                    // y0 = M_t * q -> dog, dM += dy0 * q^H, dq += M_t^H * dy0
                    for (int r = 0; r < VDH; r++) {
                        float y0r = 0, y0i = 0;
                        for (int c = 0; c < VDH; c++) {
                            float mnr = Mnr[r*VDH+c], mni = Mni[r*VDH+c];
                            y0r += mnr*qh_r[c] - mni*qh_i[c]; y0i += mnr*qh_i[c] + mni*qh_r[c];
                            dMr[r*VDH+c] += dy0r[r]*qh_r[c] + dy0i[r]*qh_i[c];
                            dMi[r*VDH+c] += dy0i[r]*qh_r[c] - dy0r[r]*qh_i[c];
                            duqr[t][h*VDH+c] += mnr*dy0r[r] + mni*dy0i[r];
                            duqi[t][h*VDH+c] += mnr*dy0i[r] - mni*dy0r[r];
                        }
                        dog += dytr[t][h*VDH+r]*y0r + dyti[t][h*VDH+r]*y0i;
                    }
                    // dsv, p = G*k, u = v^H*G (G = sv*dM), gamma = v^H*p
                    float pr[VDH]={0}, pi[VDH]={0}, ur_v[VDH]={0}, ui_v[VDH]={0}, dsv = 0;
                    for (int r = 0; r < VDH; r++) {
                        for (int c = 0; c < VDH; c++) {
                            float dmr = dMr[r*VDH+c], dmi = dMi[r*VDH+c];
                            float vkr = vh_r[r]*kh_r[c] + vh_i[r]*kh_i[c], vki = vh_i[r]*kh_r[c] - vh_r[r]*kh_i[c];
                            float t1r = (1.0f+alr)*vkr - ali*vki, t1i = (1.0f+alr)*vki + ali*vkr;
                            float t2r = vh_r[r]*svr[c] - vh_i[r]*svi[c], t2i = vh_r[r]*svi[c] + vh_i[r]*svr[c];
                            float t3r = cvr[r]*kh_r[c] + cvi[r]*kh_i[c], t3i = cvi[r]*kh_r[c] - cvr[r]*kh_i[c];
                            dsv += dmr*(t1r - t2r - t3r) + dmi*(t1i - t2i - t3i);
                            float gr = sv*dmr, gi = sv*dmi;
                            pr[r] += gr*kh_r[c] - gi*kh_i[c]; pi[r] += gr*kh_i[c] + gi*kh_r[c];
                            ur_v[c] += vh_r[r]*gr + vh_i[r]*gi; ui_v[c] += vh_r[r]*gi - vh_i[r]*gr;
                        }
                    }
                    dctrl[t][h] += dsv * sv * (1.0f - sv);
                    float gamr = 0, gami = 0;
                    for (int r = 0; r < VDH; r++) { gamr += vh_r[r]*pr[r] + vh_i[r]*pi[r]; gami += vh_r[r]*pi[r] - vh_i[r]*pr[r]; }
                    // dbar_c = gamma*v - p
                    float dcr[VDH], dci[VDH];
                    for (int r = 0; r < VDH; r++) {
                        dcr[r] = (gamr*vh_r[r] - gami*vh_i[r]) - pr[r];
                        dci[r] = (gamr*vh_i[r] + gami*vh_r[r]) - pi[r];
                    }
                    // dv: +(1+al)*p_conj? NO: ((1+al)^* * p) + gam^* * c - G*(s_v^H)^H - A*u^*
                    // dk: +(1+al)*u^* - G^H*c + A^H*dbar_c
                    // dA: dM + dbar_c*k^H - v*u (where u_c = (v^H G)_c)
                    for (int r = 0; r < VDH; r++) {
                        // Direct dv terms 1 & 3:
                        float t1vr = (1.0f+alr)*pr[r] + ali*pi[r], t1vi = (1.0f+alr)*pi[r] - ali*pr[r];
                        float t3vr = gamr*cvr[r] + gami*cvi[r],    t3vi = gamr*cvi[r] - gami*cvr[r];
                        float dvr_acc = t1vr + t3vr, dvi_acc = t1vi + t3vi;
                        for (int c = 0; c < VDH; c++) {
                            float gr = sv*dMr[r*VDH+c], gi = sv*dMi[r*VDH+c];
                            float ar = Atr[r*VDH+c], ai = Ati[r*VDH+c];
                            // -G * (s_v^H)^H: (s_v^H)_c^* = (svr[c], -svi[c])
                            dvr_acc -= (gr*svr[c] + gi*svi[c]); dvi_acc -= (-gr*svi[c] + gi*svr[c]);
                            // -A * u^*: u_c^* = (ur_v[c], -ui_v[c])
                            dvr_acc -= (ar*ur_v[c] + ai*ui_v[c]); dvi_acc -= (-ar*ui_v[c] + ai*ur_v[c]);
                            // dk: -G^H * c + A^H * dbar_c
                            dukr[t][h*VDH+c] += -(gr*cvr[r] + gi*cvi[r]) + (ar*dcr[r] + ai*dci[r]);
                            duki[t][h*VDH+c] += -(gr*cvi[r] - gi*cvr[r]) + (ar*dci[r] - ai*dcr[r]);
                            // dA = dM + dbar_c * k^H - v * u
                            dAr[r*VDH+c] = dMr[r*VDH+c] + (dcr[r]*kh_r[c] + dci[r]*kh_i[c]) - (vh_r[r]*ur_v[c] - vh_i[r]*ui_v[c]);
                            dAi[r*VDH+c] = dMi[r*VDH+c] + (dci[r]*kh_r[c] - dcr[r]*kh_i[c]) - (vh_r[r]*ui_v[c] + vh_i[r]*ur_v[c]);
                        }
                        duvr[t][h*VDH+r] += dvr_acc; duvi[t][h*VDH+r] += dvi_acc;
                    }
                    // dk term 1: +(1+al)*u^*
                    for (int c = 0; c < VDH; c++) {
                        dukr[t][h*VDH+c] += (1.0f+alr)*ur_v[c] + ali*ui_v[c];
                        duki[t][h*VDH+c] += -(1.0f+alr)*ui_v[c] + ali*ur_v[c];
                    }
                } else {
                    // Exact One-Sided SL(2,C) DeltaNet-Ortho Backward (Rdim = 4, 8, or 16!)
                    const float *tkr = use_proj ? s->tk_r[l][t][h] : (s->ukr[l][t] + h*VDH);
                    const float *tki = use_proj ? s->tk_i[l][t][h] : (s->uki[l][t] + h*VDH);
                    const float *tqr = use_proj ? s->tq_r[l][t][h] : (s->uqr[l][t] + h*VDH);
                    const float *tqi = use_proj ? s->tq_i[l][t][h] : (s->uqi[l][t] + h*VDH);
                    const float *cvr = s->o_cvr[l][h][t], *cvi = s->o_cvi[l][h][t];
                    float dtqr[VDH]={0}, dtqi[VDH]={0}, dtkr[VDH]={0}, dtki[VDH]={0};
                    for (int r = 0; r < VDH; r++) {
                        float y0r = 0, y0i = 0;
                        for (int c = 0; c < Rdim; c++) {
                            float mnr = Mnr[r*Rdim+c], mni = Mni[r*Rdim+c];
                            y0r += mnr*tqr[c] - mni*tqi[c]; y0i += mnr*tqi[c] + mni*tqr[c];
                            dMr[r*Rdim+c] += dy0r[r]*tqr[c] + dy0i[r]*tqi[c];
                            dMi[r*Rdim+c] += dy0i[r]*tqr[c] - dy0r[r]*tqi[c];
                            dtqr[c] += mnr*dy0r[r] + mni*dy0i[r];
                            dtqi[c] += mnr*dy0i[r] - mni*dy0r[r];
                        }
                        dog += dytr[t][h*VDH+r]*y0r + dyti[t][h*VDH+r]*y0i;
                    }
                    float dsv = 0;
                    for (int r = 0; r < VDH; r++) {
                        float dlr = vh_r[r] - cvr[r], dli = vh_i[r] - cvi[r];
                        float pr = 0, pi = 0;
                        for (int c = 0; c < Rdim; c++) {
                            float gr = sv*dMr[r*Rdim+c], gi = sv*dMi[r*Rdim+c];
                            pr += gr*tkr[c] - gi*tki[c]; pi += gr*tki[c] + gi*tkr[c];
                            float dtr = dlr*tkr[c] + dli*tki[c], dti = dli*tkr[c] - dlr*tki[c];
                            dsv += dMr[r*Rdim+c]*dtr + dMi[r*Rdim+c]*dti;
                            dtkr[c] += gr*dlr + gi*dli; dtki[c] += gr*dli - gi*dlr;
                        }
                        duvr[t][h*VDH+r] += pr; duvi[t][h*VDH+r] += pi;
                        for (int c = 0; c < Rdim; c++) {
                            float ar = Atr[r*Rdim+c], ai = Ati[r*Rdim+c];
                            dtkr[c] += -(ar*pr + ai*pi); dtki[c] += -(ar*pi - ai*pr);
                            dAr[r*Rdim+c] = dMr[r*Rdim+c] - (pr*tkr[c] + pi*tki[c]);
                            dAi[r*Rdim+c] = dMi[r*Rdim+c] - (pi*tkr[c] - pr*tki[c]);
                        }
                    }
                    dctrl[t][h] += dsv * sv * (1.0f - sv);
                    if (use_proj) {
                        float dotk = 0, dotq = 0, dkpr[VR_MAX], dkpi[VR_MAX], dqpr[VR_MAX], dqpi[VR_MAX];
                        for (int c = 0; c < Rdim; c++) {
                            dotk += dtkr[c]*tkr[c] + dtki[c]*tki[c];
                            dotq += dtqr[c]*tqr[c] + dtqi[c]*tqi[c];
                        }
                        for (int c = 0; c < Rdim; c++) {
                            dkpr[c] = s->itk[l][t][h]*(dtkr[c] - dotk*tkr[c]);
                            dkpi[c] = s->itk[l][t][h]*(dtki[c] - dotk*tki[c]);
                            dqpr[c] = s->itq[l][t][h]*(dtqr[c] - dotq*tqr[c]);
                            dqpi[c] = s->itq[l][t][h]*(dtqi[c] - dotq*tqi[c]);
                        }
                        lin_bwd(p+m->L[l].pkr+h*VR_MAX*VDH, p+m->L[l].pki+h*VR_MAX*VDH, s->ukr[l][t]+h*VDH, s->uki[l][t]+h*VDH,
                                dkpr, dkpi, g+m->L[l].pkr+h*VR_MAX*VDH, g+m->L[l].pki+h*VR_MAX*VDH, dukr[t]+h*VDH, duki[t]+h*VDH, Rdim, VDH);
                        lin_bwd(p+m->L[l].pqr+h*VR_MAX*VDH, p+m->L[l].pqi+h*VR_MAX*VDH, s->uqr[l][t]+h*VDH, s->uqi[l][t]+h*VDH,
                                dqpr, dqpi, g+m->L[l].pqr+h*VR_MAX*VDH, g+m->L[l].pqi+h*VR_MAX*VDH, duqr[t]+h*VDH, duqi[t]+h*VDH, Rdim, VDH);
                    } else {
                        for (int c = 0; c < VDH; c++) {
                            dukr[t][h*VDH+c] += dtkr[c]; duki[t][h*VDH+c] += dtki[c];
                            duqr[t][h*VDH+c] += dtqr[c]; duqi[t][h*VDH+c] += dtqi[c];
                        }
                    }
                }
                // Propagate dA = d(M_prev * R) -> dM_prev = dA * R^H and dR += M_prev^H * dA!
                for (int r = 0; r < VDH; r++) {
                    for (int b = 0; b < n_rot; b++) {
                        int c0 = 2*b, c1 = c0 + 1;
                        const Rotor2 *R = &s->rot[l][h][b];
                        float a0r = dAr[r*Rdim+c0], a0i = dAi[r*Rdim+c0];
                        float a1r = dAr[r*Rdim+c1], a1i = dAi[r*Rdim+c1];
                        float m0r = Mpr[r*Rdim+c0], m0i = Mpi[r*Rdim+c0];
                        float m1r = Mpr[r*Rdim+c1], m1i = Mpi[r*Rdim+c1];
                        // dR += M_prev^H * dA
                        dR00r[b] += m0r*a0r + m0i*a0i; dR00i[b] += m0r*a0i - m0i*a0r;
                        dR01r[b] += m0r*a1r + m0i*a1i; dR01i[b] += m0r*a1i - m0i*a1r;
                        dR10r[b] += m1r*a0r + m1i*a0i; dR10i[b] += m1r*a0i - m1i*a0r;
                        dR11r[b] += m1r*a1r + m1i*a1i; dR11i[b] += m1r*a1i - m1i*a1r;
                        // dM_prev = dA * R^H
                        dMr[r*Rdim+c0] = (a0r*R->r00r + a0i*R->r00i) + (a1r*R->r01r + a1i*R->r01i);
                        dMi[r*Rdim+c0] = (a0i*R->r00r - a0r*R->r00i) + (a1i*R->r01r - a1r*R->r01i);
                        dMr[r*Rdim+c1] = (a0r*R->r10r + a0i*R->r10i) + (a1r*R->r11r + a1i*R->r11i);
                        dMi[r*Rdim+c1] = (a0i*R->r10r - a0r*R->r10i) + (a1i*R->r11r - a1r*R->r11i);
                    }
                }
            }
            g[m->L[l].ortho_g + h] += dog;
            for (int b = 0; b < n_rot; b++) {
                rotor_bwd(&s->rot[l][h][b], dR00r[b], dR00i[b], dR01r[b], dR01i[b],
                          dR10r[b], dR10i[b], dR11r[b], dR11i[b],
                          g + m->L[l].rot + (h*(VDH/2) + b)*6);
            }
        }

        // Step 4: RoPE -> unit-norm(Q,K,V) -> Wq,Wk,Wv,ctrl -> RMSNorm1 -> dx
        for (int t = 0; t < T; t++) {
            float dqr[VD], dqi[VD], dkr[VD], dki[VD], dvr[VD], dvi[VD];
            float dn1r[VD]={0}, dn1i[VD]={0};
            for (int h = 0; h < VH; h++) {
                float dcg = dctrl[t][h];
                g[m->L[l].ctrl_b + h] += dcg;
                const float *cwr = p + m->L[l].ctrl_wr + h*VD, *cwi = p + m->L[l].ctrl_wi + h*VD;
                float *gcwr = g + m->L[l].ctrl_wr + h*VD, *gcwi = g + m->L[l].ctrl_wi + h*VD;
                for (int d = 0; d < VD; d++) {
                    gcwr[d] += dcg * s->n1r[l][t][d]; gcwi[d] += dcg * s->n1i[l][t][d];
                    dn1r[d] += dcg * cwr[d]; dn1i[d] += dcg * cwi[d];
                }
                // Merge RoPE adjoint into unit-norm (uq, uk)
                for (int c = 0; c < VDH; c++) {
                    int d = h*VDH + c;
                    float cs = cosf(om[c]*(float)t), sn = -sinf(om[c]*(float)t);
                    duqr[t][d] +=  drqr[t][d]*cs + drqi[t][d]*sn;
                    duqi[t][d] += -drqr[t][d]*sn + drqi[t][d]*cs;
                    dukr[t][d] +=  drkr[t][d]*cs + drki[t][d]*sn;
                    duki[t][d] += -drkr[t][d]*sn + drki[t][d]*cs;
                }
                float dotq = 0, dotk = 0, dotv = 0;
                for (int c = 0; c < VDH; c++) {
                    int d = h*VDH + c;
                    dotq += duqr[t][d]*s->uqr[l][t][d] + duqi[t][d]*s->uqi[l][t][d];
                    dotk += dukr[t][d]*s->ukr[l][t][d] + duki[t][d]*s->uki[l][t][d];
                    dotv += duvr[t][d]*s->uvr[l][t][d] + duvi[t][d]*s->uvi[l][t][d];
                }
                for (int c = 0; c < VDH; c++) {
                    int d = h*VDH + c;
                    dqr[d] = s->iq[l][t][h]*(duqr[t][d] - dotq*s->uqr[l][t][d]);
                    dqi[d] = s->iq[l][t][h]*(duqi[t][d] - dotq*s->uqi[l][t][d]);
                    dkr[d] = s->ik[l][t][h]*(dukr[t][d] - dotk*s->ukr[l][t][d]);
                    dki[d] = s->ik[l][t][h]*(duki[t][d] - dotk*s->uki[l][t][d]);
                    dvr[d] = s->iv[l][t][h]*(duvr[t][d] - dotv*s->uvr[l][t][d]);
                    dvi[d] = s->iv[l][t][h]*(duvi[t][d] - dotv*s->uvi[l][t][d]);
                }
            }
            lin_bwd(p+m->L[l].wqr, p+m->L[l].wqi, s->n1r[l][t], s->n1i[l][t], dqr, dqi, g+m->L[l].wqr, g+m->L[l].wqi, dn1r, dn1i, VD, VD);
            lin_bwd(p+m->L[l].wkr, p+m->L[l].wki, s->n1r[l][t], s->n1i[l][t], dkr, dki, g+m->L[l].wkr, g+m->L[l].wki, dn1r, dn1i, VD, VD);
            lin_bwd(p+m->L[l].wvr, p+m->L[l].wvi, s->n1r[l][t], s->n1i[l][t], dvr, dvi, g+m->L[l].wvr, g+m->L[l].wvi, dn1r, dn1i, VD, VD);
            float dot1 = 0;
            for (int d = 0; d < VD; d++) {
                g[m->L[l].n1 + d] += (dn1r[d]*s->xr[l][t][d] + dn1i[d]*s->xi[l][t][d]) * s->ir1[l][t];
                dot1 += (dn1r[d]*s->xr[l][t][d] + dn1i[d]*s->xi[l][t][d]) * p[m->L[l].n1 + d];
            }
            float c1 = dot1 * (s->ir1[l][t]*s->ir1[l][t]*s->ir1[l][t] / (float)VD);
            for (int d = 0; d < VD; d++) {
                dxr[t][d] = dmidr[t][d] + dn1r[d]*p[m->L[l].n1+d]*s->ir1[l][t] - s->xr[l][t][d]*c1;
                dxi[t][d] = dmidi[t][d] + dn1i[d]*p[m->L[l].n1+d]*s->ir1[l][t] - s->xi[l][t][d]*c1;
            }
        }
    }
    for (int t = 0; t < T; t++) {
        int tok = x[t];
        for (int d = 0; d < VD; d++) { g[m->emb_r+tok*VD+d] += dxr[t][d]; g[m->emb_i+tok*VD+d] += dxi[t][d]; }
    }
    return loss_sum / ((double)T * M_LN2);
}

typedef struct {
    const VLayout *m; const float *p; float *g_local; VScratch *scr;
    const uint8_t *data; const size_t *offs; int n_seq, fl, do_bwd, tid, nthr;
    double bpb_sum;
} VArg;
static void *v_worker(void *arg) {
    VArg *a = (VArg *)arg;
    if (a->do_bwd) memset(a->g_local, 0, a->m->n_params * sizeof(float));
    double sm = 0;
    for (int i = a->tid; i < a->n_seq; i += a->nthr) {
        const uint8_t *pt = a->data + a->offs[i];
        sm += seq_fwd_bwd(a->m, a->p, a->g_local, a->scr, pt, pt+1, VT, a->fl, a->do_bwd);
    }
    a->bpb_sum = sm; return NULL;
}
static double run_vbatch(const VLayout *m, const float *p, float *gt, float **gth, VScratch **scrs,
                         const uint8_t *data, const size_t *offs, int n, int fl, int bwd) {
    pthread_t th[16]; VArg a[16]; int nt = n < 16 ? n : 16;
    for (int i = 0; i < nt; i++) {
        a[i] = (VArg){m, p, gth[i], scrs[i], data, offs, n, fl, bwd, i, nt, 0};
        pthread_create(&th[i], NULL, v_worker, &a[i]);
    }
    double sum = 0; if (bwd) memset(gt, 0, m->n_params * sizeof(float));
    for (int i = 0; i < nt; i++) {
        pthread_join(th[i], NULL); sum += a[i].bpb_sum;
        if (bwd) { float inv = 1.0f / (float)n; for (size_t k = 0; k < m->n_params; k++) gt[k] += a[i].g_local[k]*inv; }
    }
    return sum / (double)n;
}

static void adamw(float *p, const float *g, float *m1, float *v2, size_t np, float lr, int st) {
    float b1 = 0.9f, b2 = 0.99f, wd = 0.02f;
    float bc1 = 1.0f - powf(b1, (float)st), bc2 = 1.0f - powf(b2, (float)st);
    double gn2 = 0; for (size_t i = 0; i < np; i++) gn2 += (double)g[i]*g[i];
    float cl = (gn2 > 1.0) ? (float)(1.0 / sqrt(gn2)) : 1.0f;
    for (size_t i = 0; i < np; i++) {
        float gi = g[i]*cl;
        m1[i] = b1*m1[i] + (1.0f - b1)*gi;
        v2[i] = b2*v2[i] + (1.0f - b2)*gi*gi;
        p[i] = p[i]*(1.0f - lr*wd) - lr*(m1[i]/bc1)/(sqrtf(v2[i]/bc2) + 1e-8f);
    }
}

static uint8_t *load_file(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb"); assert(f); fseek(f, 0, SEEK_END); *n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = (uint8_t *)malloc(*n + 1); assert(b && fread(b, 1, *n, f) == *n); fclose(f); return b;
}
typedef struct { size_t *offs; int n; } FIdx;
static FIdx idx_files(const uint8_t *b, size_t l) {
    int cap = 1024, n = 0; size_t *o = (size_t *)malloc((size_t)cap * sizeof(size_t));
    for (size_t i = 0; i < l; ) {
        size_t j = i; while (j < l && b[j] != 0) j++;
        if ((int)(j - i) >= VT + 2) {
            if (n == cap) { cap *= 2; o = (size_t *)realloc(o, (size_t)cap * sizeof(size_t)); }
            o[n++] = i;
        }
        i = j + 1;
    }
    return (FIdx){o, n};
}

static double check_causality(const VLayout *m, const float *p, VScratch *sc, const uint8_t *orig, int fl) {
    int cuts[2] = {16, 24}; // t_cut=16 tests exact Ridge chunk-16 boundary; t_cut=24 tests mid-chunk!
    double mx = 0.0;
    for (int ci = 0; ci < 2; ci++) {
        int tc = cuts[ci];
        uint8_t x0[48], x1[48]; memcpy(x0, orig, 48); memcpy(x1, orig, 48);
        x1[tc] ^= 0x55;
        float p0[VVOC], p1[VVOC];
        seq_fwd_bwd(m, p, NULL, sc, x0, x0+1, 40, fl, 0); memcpy(p0, sc->dlog[tc - 1], sizeof p0);
        seq_fwd_bwd(m, p, NULL, sc, x1, x1+1, 40, fl, 0); memcpy(p1, sc->dlog[tc - 1], sizeof p1);
        for (int v = 0; v < VVOC; v++) { double d = fabs((double)p0[v] - (double)p1[v]); if (d > mx) mx = d; }
    }
    return mx;
}

static size_t argmax_g(const float *g, size_t off, size_t n) {
    size_t bi = off; float bm = -1.0f;
    for (size_t i = 0; i < n; i++) { float a = fabsf(g[off + i]); if (a > bm) { bm = a; bi = off + i; } }
    return bi;
}

static double run_gradcheck(const VLayout *m, VScratch *sc, const uint8_t *s, int fl, const char *name) {
    float *p = (float *)malloc(m->n_params * sizeof(float));
    float *g = (float *)calloc(m->n_params, sizeof(float));
    init_vparams(m, p, 777ULL);
    for (int k = 0; k < 4; k++) p[m->cp_w + k] = 0.25f;
    int T = 40;
    seq_fwd_bwd(m, p, g, sc, s, s+1, T, fl, 1);
    double caus = check_causality(m, p, sc, s, fl);
    size_t probes[28]; const char *pnames[28]; int np = 0;
    #define ADD_P(nm, idx) do { pnames[np] = (nm); probes[np] = (idx); np++; } while(0)
    int n_rot = ortho_mode_r(fl) / 2;
    // Pick argmax-|g| index within each parameter family (so signal >> float32 FD rounding floor)
    for (int k = 0; k < 6; k++) {
        static const char *rn[6] = {"rot.rg","rot.rho","rot.alpha","rot.phi","rot.th0","rot.th1"};
        size_t bi = m->L[0].rot + k; float bm = -1.0f;
        for (int h = 0; h < VH; h++) for (int b = 0; b < n_rot; b++) {
            size_t ii = m->L[0].rot + (h*(VDH/2)+b)*6 + k;
            if (fabsf(g[ii]) > bm) { bm = fabsf(g[ii]); bi = ii; }
        }
        ADD_P(rn[k], bi);
    }
    ADD_P("ctrl_b",  argmax_g(g, m->L[0].ctrl_b, VH));
    ADD_P("ctrl_wr", argmax_g(g, m->L[0].ctrl_wr, VH*VD));
    ADD_P("ortho_g", argmax_g(g, m->L[0].ortho_g, VH));
    ADD_P("ema_a",   argmax_g(g, m->L[0].ema_a, VH*VEMA));
    if (fl & FL_EMA_LTI) ADD_P("ema_w", argmax_g(g, m->L[0].ema_w, VH*VEMA));
    else {
        ADD_P("ema_er", argmax_g(g, m->L[0].ema_er, VH*VEMA*VDH));
        ADD_P("ema_b",  argmax_g(g, m->L[0].ema_b, VH));
        ADD_P("ema_g",  argmax_g(g, m->L[0].ema_g, VH));
    }
    if (ortho_uses_proj(fl)) {
        ADD_P("pkr", argmax_g(g, m->L[0].pkr, VH*VR_MAX*VDH));
        ADD_P("pqr", argmax_g(g, m->L[0].pqr, VH*VR_MAX*VDH));
    }
    if (fl & FL_LOC_HYB) {
        ADD_P("loc_cw",  argmax_g(g, m->L[0].loc_cw, (VH/2)*VCONV));
        ADD_P("loc_gam", argmax_g(g, m->L[0].loc_gamma + VH/2, VH/2));
        ADD_P("loc_bet", argmax_g(g, m->L[0].loc_beta + VH/2, VH/2));
    } else {
        ADD_P("loc_gam", argmax_g(g, m->L[0].loc_gamma, VH));
        ADD_P("loc_bet", argmax_g(g, m->L[0].loc_beta, VH));
    }
    ADD_P("L0.wqr", argmax_g(g, m->L[0].wqr, VD*VD));
    ADD_P("L0.wkr", argmax_g(g, m->L[0].wkr, VD*VD));
    ADD_P("L0.wvr", argmax_g(g, m->L[0].wvr, VD*VD));
    ADD_P("L1.hn",  argmax_g(g, m->L[1].hn, VD));
    ADD_P("L1.ctrl_b", argmax_g(g, m->L[1].ctrl_b, VH));
    if (fl & FL_BUS_RD) { ADD_P("rd_rl", argmax_g(g, m->rd_rl, VH)); ADD_P("rd_alp", argmax_g(g, m->rd_alp, VH)); }
    if (fl & FL_BUS_CP) { ADD_P("cp_w", argmax_g(g, m->cp_w, 4)); }
    ADD_P("emb_r", argmax_g(g, m->emb_r, VVOC*VD));
    #undef ADD_P

    double max_rel = 0.0; const char *w_name = ""; double w_ana = 0, w_num = 0;
    for (int k = 0; k < np; k++) {
        size_t idx = probes[k]; float old = p[idx]; float eps = 3e-3f;
        p[idx] = old + eps; double lp = seq_fwd_bwd(m, p, NULL, sc, s, s+1, T, fl, 0) * M_LN2;
        p[idx] = old - eps; double lm = seq_fwd_bwd(m, p, NULL, sc, s, s+1, T, fl, 0) * M_LN2;
        p[idx] = old;
        double num = (lp - lm) / (2.0 * eps), ana = (double)g[idx];
        double denom = fabs(num) + fabs(ana);
        double rel = (denom > 1e-3) ? fabs(num - ana) / (denom + 1e-8) : fabs(num - ana) / 1e-3;
        if (rel > 5e-3) printf("    [mismatch %-10s] ana=%+.7f num=%+.7f rel=%.5f\n", pnames[k], ana, num, rel);
        if (rel > max_rel) { max_rel = rel; w_name = pnames[k]; w_ana = ana; w_num = num; }
    }
    printf("  VERIFY %-16s | CausalErr=%.2e | MaxGradRelErr=%.5f (%s ana=%.6f num=%.6f) | %s\n",
           name, caus, max_rel, w_name, w_ana, w_num, (caus == 0.0 && max_rel < 1e-2) ? "PASS" : "FAIL");
    fflush(stdout);
    assert(caus == 0.0 && max_rel < 1e-2);
    free(p); free(g);
    return max_rel;
}

int main(int argc, char **argv) {
    int verify_only = (argc > 1 && strcmp(argv[1], "--verify-only") == 0);
    VLayout m = make_vlayout();
    size_t tr_l = 64*1024*1024, va_l = 0, te_l = 0;
    FILE *ft = fopen("data/blood_train_v5.bin", "rb"); assert(ft);
    uint8_t *tr = (uint8_t *)malloc(tr_l); assert(tr && fread(tr, 1, tr_l, ft) == tr_l); fclose(ft);
    uint8_t *va = load_file("data/blood_val.bin",  &va_l);
    uint8_t *te = load_file("data/blood_test.bin", &te_l);
    FIdx tr_f = idx_files(tr, tr_l), va_f = idx_files(va, va_l), te_f = idx_files(te, te_l);
    int n_ev_va = va_f.n < 64 ? va_f.n : 64;
    int n_ev_te = te_f.n < 64 ? te_f.n : 64;

    VScratch *scrs[16]; float *gth[16];
    for (int i = 0; i < 16; i++) {
        scrs[i] = (VScratch *)calloc(1, sizeof(VScratch));
        gth[i]  = (float *)malloc(m.n_params * sizeof(float));
        assert(scrs[i] && gth[i]);
    }

    typedef struct { const char *name; int fl; } Arm;
    Arm arms[] = {
        {"V7_full",          0},
        {"V8_LTI_HYB_2S16",  FL_EMA_LTI | FL_LOC_HYB},
        {"V8_LTI_HYB_1S16",  FL_EMA_LTI | FL_LOC_HYB | FL_ORTHO_1S16},
        {"V8_LTI_HYB_1S8",   FL_EMA_LTI | FL_LOC_HYB | FL_ORTHO_LR8},
        {"V8_LTI_HYB_1S4",   FL_EMA_LTI | FL_LOC_HYB | FL_ORTHO_LR4},
        {"V8_1S8_BUS",       FL_EMA_LTI | FL_LOC_HYB | FL_ORTHO_LR8 | FL_BUS_RD | FL_BUS_CP},
        {"V8_1S4_BUS",       FL_EMA_LTI | FL_LOC_HYB | FL_ORTHO_LR4 | FL_BUS_RD | FL_BUS_CP},
    };
    int n_arms = (int)(sizeof(arms) / sizeof(arms[0]));

    printf("=======================================================================================================\n");
    printf("  SPINOR-V8 2-SEED ORTHO RANK & ONE-SIDED ABLATION (2L x Dc=64, H=4, Dh=16, F=128, 1000 steps x 2 seeds)\n");
    printf("=======================================================================================================\n");

    for (int a = 0; a < n_arms; a++) run_gradcheck(&m, scrs[0], va + va_f.offs[0], arms[a].fl, arms[a].name);
    if (verify_only) return 0;

    int steps = 1000;
    float lr_max = 3.0e-3f;
    float *p  = (float *)malloc(m.n_params * sizeof(float));
    float *gt = (float *)malloc(m.n_params * sizeof(float));
    float *m1 = (float *)malloc(m.n_params * sizeof(float));
    float *v2 = (float *)malloc(m.n_params * sizeof(float));
    uint64_t seeds[2] = {42ULL, 137ULL};

    FILE *csv = fopen("runs/v7/v8_proto_ablation.csv", "w"); assert(csv);
    fprintf(csv, "arm,seed,active_params,state_kb_w1024,ms_per_step,tok_per_s,val_bpb,test_bpb,sec\n");

    double va_m[8]={0}, te_m[8]={0}, ms_m[8]={0};
    printf("\n  %-16s %4s %7s %7s %7s %9s %9s %9s %5s\n",
           "Arm", "Seed", "Params", "StKB", "ms/st", "tok/s", "ValBPB", "TestBPB", "Sec");
    printf("  -----------------------------------------------------------------------------------------------\n");
    for (int si = 0; si < 2; si++) {
        for (int a = 0; a < n_arms; a++) {
            int fl = arms[a].fl;
            init_vparams(&m, p, seeds[si]);
            memset(m1, 0, m.n_params * sizeof(float));
            memset(v2, 0, m.n_params * sizeof(float));
            Rng br = {1337ULL + (uint64_t)si * 7919ULL};
            double t0 = now_s();
            for (int st = 1; st <= steps; st++) {
                size_t bo[VB];
                for (int b = 0; b < VB; b++) bo[b] = tr_f.offs[rng_u64(&br) % (size_t)tr_f.n];
                float lr = (st <= 100) ? (lr_max * (float)st / 100.0f)
                         : (st <= 800 ? lr_max : lr_max * (0.1f + 0.9f * (float)(steps - st) / (float)(steps - 800)));
                run_vbatch(&m, p, gt, gth, scrs, tr, bo, VB, fl, 1);
                adamw(p, gt, m1, v2, m.n_params, lr, st);
            }
            double tr_sec = now_s() - t0;
            double va_bpb = run_vbatch(&m, p, gt, gth, scrs, va, va_f.offs, n_ev_va, fl, 0);
            double te_bpb = run_vbatch(&m, p, gt, gth, scrs, te, te_f.offs, n_ev_te, fl, 0);
            double ms_st = (tr_sec * 1000.0) / (double)steps;
            double tps   = ((double)steps * VB * VT) / tr_sec;
            size_t ap    = active_vparams(&m, fl);
            double st_kb = (double)state_bytes_fp16(fl, 1024) / 1024.0;
            va_m[a] += 0.5 * va_bpb; te_m[a] += 0.5 * te_bpb; ms_m[a] += 0.5 * ms_st;
            printf("  %-16s %4llu %7zu %7.1f %7.2f %9.0f %9.5f %9.5f %5.1f\n",
                   arms[a].name, (unsigned long long)seeds[si], ap, st_kb, ms_st, tps, va_bpb, te_bpb, tr_sec);
            fflush(stdout);
            fprintf(csv, "%s,%llu,%zu,%.2f,%.3f,%.1f,%.6f,%.6f,%.2f\n",
                    arms[a].name, (unsigned long long)seeds[si], ap, st_kb, ms_st, tps, va_bpb, te_bpb, tr_sec);
            fflush(csv);
        }
    }
    printf("\n=== 2-SEED MEAN SUMMARY (vs V7_full) ===\n");
    for (int a = 0; a < n_arms; a++) {
        printf("  %-16s | mean_ms=%.2f (%.2fx) | mean_Val=%.5f (%+.5f) | mean_Test=%.5f (%+.5f)\n",
               arms[a].name, ms_m[a], ms_m[0]/ms_m[a], va_m[a], va_m[0]-va_m[a], te_m[a], te_m[0]-te_m[a]);
    }
    fflush(stdout);
    fclose(csv);
    free(p); free(gt); free(m1); free(v2);
    for (int i = 0; i < 16; i++) { free(scrs[i]); free(gth[i]); }
    free(tr); free(va); free(te); free(tr_f.offs); free(va_f.offs); free(te_f.offs);
    return 0;
}
