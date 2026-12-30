// Matched-data Blood interior-code evaluation of Spin(4) bi-quaternion non-Abelian rotors
// (pure unitary & Krohn-Rhodes resettable) vs matched-state Abelian U(1) control on V8 r8bus.
#include "memory.h"
#include <omp.h>
#include <unistd.h>
#include <errno.h>

enum { LENGTH = 128, BATCH = 16, FIT = 16000, SPARE = 2000, STRIDE = 129 };
enum { ROT_NONE = 0, ROT_AB_U1 = 1, ROT_SPIN4_PURE = 2, ROT_SPIN4_KR = 3, ROT_AB_U1_24 = 4 };
enum { H_AB = 16, H_AB24 = 24, H_SP = 8, ROT_DIM = 32, MAX_RDIM = 48 }; // up to 48-float state for H_AB24 control

typedef struct {
    int mode, rdim, hab;
    int off_base; // offset of rotor params inside flat p[]
    int o_ql, o_qr, o_u, o_rg, o_s0, o_ro;
    int np_rot;
    // Per-sequence forward cache for exact BPTT
    uint8_t x[LENGTH];
    float s[LENGTH + 1][MAX_RDIM];
    float ql[LENGTH][H_SP][4], iql[LENGTH][H_SP];
    float qr[LENGTH][H_SP][4], iqr[LENGTH][H_SP];
    float tmp[LENGTH][H_SP][4];
    float un[LENGTH][H_SP][4], iun[LENGTH][H_SP];
    float rg[LENGTH][H_AB24];
    float sn_inv[LENGTH][H_AB24];
    float ab_c[LENGTH][H_AB24], ab_s[LENGTH][H_AB24];
    float ab_u[LENGTH][H_AB24][2], ab_iu[LENGTH][H_AB24];
    float s0_inv[H_AB24];
    float dfeat[LENGTH][MAX_RDIM];
    float *trace;
} RotPort;

static _Thread_local RotPort rport;

static inline float rsigf(float x) { return 1.0f / (1.0f + expf(-x)); }

static inline void rqmul(const float a[4], const float b[4], float c[4]) {
    c[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    c[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    c[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    c[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}
static inline void rqmul_bwd(const float a[4], const float b[4], const float dc[4],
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
static inline void vnorm_fwd(const float *x, float *y, int d, float *invn) {
    float n2 = 1e-12f;
    for (int i = 0; i < d; i++) n2 += x[i] * x[i];
    float iv = 1.0f / sqrtf(n2);
    *invn = iv;
    for (int i = 0; i < d; i++) y[i] = x[i] * iv;
}
static inline void vnorm_bwd(const float *y, float invn, const float *dy, float *dx, int d) {
    float dot = 0;
    for (int i = 0; i < d; i++) dot += y[i] * dy[i];
    for (int i = 0; i < d; i++) dx[i] += (dy[i] - dot * y[i]) * invn;
}

static void rot_setup(RotPort *rp, int mode, int base) {
    memset(rp, 0, sizeof *rp);
    rp->mode = mode; rp->off_base = base;
    rp->rdim = (mode == ROT_AB_U1_24) ? 48 : ROT_DIM;
    rp->hab  = (mode == ROT_AB_U1_24) ? H_AB24 : H_AB;
    int o = base;
    if (mode == ROT_AB_U1 || mode == ROT_AB_U1_24) {
        int H = rp->hab, RD = rp->rdim;
        rp->o_ql = o; o += 256 * H;        // angles theta(x,h)
        rp->o_u  = o; o += 256 * H * 2;    // anchor unit complex u(x,h)
        rp->o_rg = o; o += 256 * H;        // reset gate logit
        rp->o_s0 = o; o += H * 2;          // initial state
        rp->o_ro = o; o += 256 * RD;       // linear readout [256][RD]
    } else if (mode == ROT_SPIN4_PURE) {
        rp->o_ql = o; o += 256 * H_SP * 4;
        rp->o_qr = o; o += 256 * H_SP * 4;
        rp->o_s0 = o; o += H_SP * 4;
        rp->o_ro = o; o += 256 * ROT_DIM;
    } else if (mode == ROT_SPIN4_KR) {
        rp->o_ql = o; o += 256 * H_SP * 4;
        rp->o_qr = o; o += 256 * H_SP * 4;
        rp->o_u  = o; o += 256 * H_SP * 4;
        rp->o_rg = o; o += 256 * H_SP;
        rp->o_s0 = o; o += H_SP * 4;
        rp->o_ro = o; o += 256 * ROT_DIM;
    }
    rp->np_rot = o - base;
}

static inline void read_port(int t, uint8_t v, float *lg, const float *p) {
    RotPort *rp = &rport;
    if (rp->mode != ROT_NONE) {
        rp->x[t] = v;
        if (t == 0) {
            if (rp->mode == ROT_AB_U1 || rp->mode == ROT_AB_U1_24) {
                for (int h = 0; h < rp->hab; h++)
                    vnorm_fwd(p + rp->o_s0 + 2 * h, rp->s[0] + 2 * h, 2, &rp->s0_inv[h]);
            } else {
                for (int h = 0; h < H_SP; h++)
                    vnorm_fwd(p + rp->o_s0 + 4 * h, rp->s[0] + 4 * h, 4, &rp->s0_inv[h]);
            }
        }
        if (rp->mode == ROT_AB_U1 || rp->mode == ROT_AB_U1_24) {
            int H = rp->hab;
            for (int h = 0; h < H; h++) {
                float th = p[rp->o_ql + v * H + h];
                float cs = cosf(th), sn = sinf(th);
                rp->ab_c[t][h] = cs; rp->ab_s[t][h] = sn;
                float sr = rp->s[t][2 * h], si = rp->s[t][2 * h + 1];
                float rr = cs * sr - sn * si, ri = sn * sr + cs * si;
                float u[2]; vnorm_fwd(p + rp->o_u + (v * H + h) * 2, u, 2, &rp->ab_iu[t][h]);
                rp->ab_u[t][h][0] = u[0]; rp->ab_u[t][h][1] = u[1];
                float r = rsigf(p[rp->o_rg + v * H + h]);
                rp->rg[t][h] = r;
                float pre[2] = {(1.0f - r) * rr + r * u[0], (1.0f - r) * ri + r * u[1]};
                vnorm_fwd(pre, rp->s[t + 1] + 2 * h, 2, &rp->sn_inv[t][h]);
            }
        } else {
            for (int h = 0; h < H_SP; h++) {
                float ql[4], qr[4], qrc[4], tmp[4], rot[4];
                vnorm_fwd(p + rp->o_ql + (v * H_SP + h) * 4, ql, 4, &rp->iql[t][h]);
                vnorm_fwd(p + rp->o_qr + (v * H_SP + h) * 4, qr, 4, &rp->iqr[t][h]);
                memcpy(rp->ql[t][h], ql, 16); memcpy(rp->qr[t][h], qr, 16);
                qrc[0] = qr[0]; qrc[1] = -qr[1]; qrc[2] = -qr[2]; qrc[3] = -qr[3];
                rqmul(ql, rp->s[t] + 4 * h, tmp);
                memcpy(rp->tmp[t][h], tmp, 16);
                rqmul(tmp, qrc, rot);
                if (rp->mode == ROT_SPIN4_PURE) {
                    memcpy(rp->s[t + 1] + 4 * h, rot, 16);
                } else {
                    float u[4]; vnorm_fwd(p + rp->o_u + (v * H_SP + h) * 4, u, 4, &rp->iun[t][h]);
                    memcpy(rp->un[t][h], u, 16);
                    float r = rsigf(p[rp->o_rg + v * H_SP + h]);
                    rp->rg[t][h] = r;
                    float pre[4];
                    for (int k = 0; k < 4; k++) pre[k] = (1.0f - r) * rot[k] + r * u[k];
                    vnorm_fwd(pre, rp->s[t + 1] + 4 * h, 4, &rp->sn_inv[t][h]);
                }
            }
        }
        // Add linear readout W_ro @ s[t+1] to logits
        const float *st = rp->s[t + 1];
        const float *W = p + rp->o_ro;
        int RD = rp->rdim;
        for (int c = 0; c < 256; c++) {
            const float *wc = W + c * RD;
            float sum = 0;
            for (int j = 0; j < RD; j++) sum += wc[j] * st[j];
            lg[c] += sum;
        }
    }
    if (rp->trace) memcpy(rp->trace + t * 256, lg, 256 * sizeof *lg);
}

// Called inside core_v.h right at token t during forward/loss computation!
// Wait: core_v.h calls grad_port(g, dz) inside the t=0..T-1 loop where dz is dL/d(lg[t])!
static _Thread_local int rport_t;
static inline void grad_port(float *g, const float *dz) {
    RotPort *rp = &rport;
    if (rp->mode == ROT_NONE) return;
    int t = rport_t++;
    int RD = rp->rdim;
    const float *st = rp->s[t + 1];
    float *df = rp->dfeat[t];
    memset(df, 0, RD * sizeof(float));
    extern const float *get_p_ref(void);
    const float *W = get_p_ref() + rp->o_ro;
    float *gW = g + rp->o_ro;
    for (int c = 0; c < 256; c++) {
        float d = dz[c];
        const float *wc = W + c * RD;
        float *gwc = gW + c * RD;
        for (int j = 0; j < RD; j++) {
            gwc[j] += d * st[j];
            df[j] += d * wc[j];
        }
    }
}
static _Thread_local const float *rport_p_ref;
const float *get_p_ref(void) { return rport_p_ref; }

static void rot_bptt(const float *p, float *g) {
    RotPort *rp = &rport;
    if (rp->mode == ROT_NONE) return;
    assert(rport_t == LENGTH);
    int RD = rp->rdim, H = rp->hab;
    float ds[MAX_RDIM] = {0};
    for (int t = LENGTH - 1; t >= 0; t--) {
        int v = rp->x[t];
        for (int j = 0; j < RD; j++) ds[j] += rp->dfeat[t][j];
        if (rp->mode == ROT_AB_U1 || rp->mode == ROT_AB_U1_24) {
            for (int h = 0; h < H; h++) {
                float dpre[2] = {0};
                vnorm_bwd(rp->s[t + 1] + 2 * h, rp->sn_inv[t][h], ds + 2 * h, dpre, 2);
                float r = rp->rg[t][h], cs = rp->ab_c[t][h], sn = rp->ab_s[t][h];
                float sr = rp->s[t][2 * h], si = rp->s[t][2 * h + 1];
                float rr = cs * sr - sn * si, ri = sn * sr + cs * si;
                float dr = dpre[0] * (rp->ab_u[t][h][0] - rr) + dpre[1] * (rp->ab_u[t][h][1] - ri);
                g[rp->o_rg + v * H + h] += dr * r * (1.0f - r);
                float du[2] = {dpre[0] * r, dpre[1] * r};
                vnorm_bwd(rp->ab_u[t][h], rp->ab_iu[t][h], du, g + rp->o_u + (v * H + h) * 2, 2);
                float drr = dpre[0] * (1.0f - r), dri = dpre[1] * (1.0f - r);
                g[rp->o_ql + v * H + h] += drr * (-sn * sr - cs * si) + dri * (cs * sr - sn * si);
                ds[2 * h]     = drr * cs + dri * sn;
                ds[2 * h + 1] = -drr * sn + dri * cs;
            }
        } else {
            for (int h = 0; h < H_SP; h++) {
                float drot[4] = {0};
                const float *ql = rp->ql[t][h], *qr = rp->qr[t][h], *tmp = rp->tmp[t][h];
                float qrc[4] = {qr[0], -qr[1], -qr[2], -qr[3]};
                if (rp->mode == ROT_SPIN4_PURE) {
                    memcpy(drot, ds + 4 * h, 16);
                } else {
                    float dpre[4] = {0}, rot[4];
                    rqmul(tmp, qrc, rot);
                    vnorm_bwd(rp->s[t + 1] + 4 * h, rp->sn_inv[t][h], ds + 4 * h, dpre, 4);
                    float r = rp->rg[t][h], dr = 0;
                    float du[4];
                    for (int k = 0; k < 4; k++) {
                        dr += dpre[k] * (rp->un[t][h][k] - rot[k]);
                        du[k] = dpre[k] * r;
                        drot[k] = dpre[k] * (1.0f - r);
                    }
                    g[rp->o_rg + v * H_SP + h] += dr * r * (1.0f - r);
                    vnorm_bwd(rp->un[t][h], rp->iun[t][h], du, g + rp->o_u + (v * H_SP + h) * 4, 4);
                }
                float dtmp[4] = {0}, dqrc[4] = {0}, dql[4] = {0}, ds_prev[4] = {0};
                rqmul_bwd(tmp, qrc, drot, dtmp, dqrc);
                float dqr[4] = {dqrc[0], -dqrc[1], -dqrc[2], -dqrc[3]};
                rqmul_bwd(ql, rp->s[t] + 4 * h, dtmp, dql, ds_prev);
                vnorm_bwd(ql, rp->iql[t][h], dql, g + rp->o_ql + (v * H_SP + h) * 4, 4);
                vnorm_bwd(qr, rp->iqr[t][h], dqr, g + rp->o_qr + (v * H_SP + h) * 4, 4);
                memcpy(ds + 4 * h, ds_prev, 16);
            }
        }
    }
    if (rp->mode == ROT_AB_U1 || rp->mode == ROT_AB_U1_24) {
        for (int h = 0; h < H; h++)
            vnorm_bwd(rp->s[0] + 2 * h, rp->s0_inv[h], ds + 2 * h, g + rp->o_s0 + 2 * h, 2);
    } else {
        for (int h = 0; h < H_SP; h++)
            vnorm_bwd(rp->s[0] + 4 * h, rp->s0_inv[h], ds + 4 * h, g + rp->o_s0 + 4 * h, 4);
    }
    (void)p;
}

#define main archived_main
#include "core_v.h"
#undef main

enum { V8_FLAGS = FL_EMA_LTI | FL_LOC_HYB | FL_ORTHO_LR8 | FL_BUS_RD | FL_BUS_CP };

typedef struct {
    VLayout m;
    int mode;
    size_t np, base_np, active;
    const char *name;
} SModel;

static SModel make_smodel(const char *name) {
    SModel a = {.name = name};
    a.m = make_vlayout();
    a.base_np = a.m.n_params;
    if (!strcmp(name, "r8bus")) a.mode = ROT_NONE;
    else if (!strcmp(name, "r8bus_ab_u1")) a.mode = ROT_AB_U1;
    else if (!strcmp(name, "r8bus_ab_u1_24")) a.mode = ROT_AB_U1_24;
    else if (!strcmp(name, "r8bus_spin4_pure")) a.mode = ROT_SPIN4_PURE;
    else if (!strcmp(name, "r8bus_spin4_kr")) a.mode = ROT_SPIN4_KR;
    else { fprintf(stderr, "bad arm %s\n", name); exit(1); }
    RotPort tmp; rot_setup(&tmp, a.mode, (int)a.base_np);
    a.np = a.base_np + (size_t)tmp.np_rot;
    a.active = active_vparams(&a.m, V8_FLAGS) + (size_t)tmp.np_rot;
    return a;
}

static inline float r_gauss(Rng *r) {
    float u = (float)((rng_u64(r) >> 40) * (1.0 / 16777216.0)) + 1e-7f;
    float v = (float)((rng_u64(r) >> 40) * (1.0 / 16777216.0));
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}

static void init_smodel(const SModel *a, float *p, uint64_t seed) {
    init_vparams(&a->m, p, seed);
    if (a->mode == ROT_NONE) return;
    RotPort rp; rot_setup(&rp, a->mode, (int)a->base_np);
    Rng r = {seed ^ 0x51a49e13ULL};
    if (a->mode == ROT_AB_U1 || a->mode == ROT_AB_U1_24) {
        int H = rp.hab;
        for (int i = 0; i < 256 * H; i++) p[rp.o_ql + i] = r_gauss(&r) * 0.5f;
        for (int i = 0; i < 256 * H * 2; i++) p[rp.o_u + i] = r_gauss(&r);
        for (int i = 0; i < 256 * H; i++) p[rp.o_rg + i] = -2.0f; // mostly conservative at init
        for (int i = 0; i < H * 2; i++) p[rp.o_s0 + i] = r_gauss(&r);
    } else {
        // Near-identity + isotropic perturbation on S^3 so initial rotations start smooth & non-singular
        for (int i = 0; i < 256 * H_SP; i++) {
            p[rp.o_ql + 4*i + 0] = 1.0f;
            p[rp.o_qr + 4*i + 0] = 1.0f;
            for (int k = 1; k < 4; k++) {
                p[rp.o_ql + 4*i + k] = r_gauss(&r) * 0.25f;
                p[rp.o_qr + 4*i + k] = r_gauss(&r) * 0.25f;
            }
        }
        if (a->mode == ROT_SPIN4_KR) {
            for (int i = 0; i < 256 * H_SP * 4; i++) p[rp.o_u + i] = r_gauss(&r);
            for (int i = 0; i < 256 * H_SP; i++) p[rp.o_rg + i] = -2.0f;
        }
        for (int i = 0; i < H_SP * 4; i++) p[rp.o_s0 + i] = r_gauss(&r);
    }
    // Exact zero-shock outgoing isolation: W_ro = 0 at init!
    memset(p + rp.o_ro, 0, 256 * rp.rdim * sizeof(float));
}

static double eval_seq(const SModel *a, const float *p, float *g, VScratch *ws,
                       const uint8_t *x, float *trace) {
    rot_setup(&rport, a->mode, (int)a->base_np);
    rport.trace = trace;
    rport_p_ref = p;
    rport_t = 0;
    if (g) memset(g, 0, a->np * sizeof(float));
    double loss = seq_fwd_bwd(&a->m, p, g, ws, x, x + 1, LENGTH, V8_FLAGS, !!g);
    if (g) rot_bptt(p, g);
    rport.mode = ROT_NONE; rport.trace = NULL;
    return loss;
}

static void verify_smodel(const SModel *a, const uint8_t *x) {
    VScratch *w = calloc(1, sizeof *w);
    float *p = calloc(a->np, 4), *g = calloc(a->np, 4);
    float *b = malloc(LENGTH * 256 * 4), *c = malloc(LENGTH * 256 * 4);
    assert(w && p && g && b && c);
    init_smodel(a, p, 777);
    // 1. Verify exact 0.000e+00 zero-shock vs bare r8bus at init
    SModel base = make_smodel("r8bus");
    double l0 = eval_seq(&base, p, NULL, w, x, b);
    double l1 = eval_seq(a, p, NULL, w, x, c);
    assert(l0 == l1 && !memcmp(b, c, LENGTH * 256 * 4));

    // Perturb W_ro to test live rotor dynamics, causality, and finite-diff gradients!
    RotPort rp; rot_setup(&rp, a->mode, (int)a->base_np);
    Rng r = {12345};
    if (a->mode != ROT_NONE)
        for (int i = 0; i < 256 * rp.rdim; i++) p[rp.o_ro + i] = r_gauss(&r) * 0.15f;

    double loss = eval_seq(a, p, g, w, x, b);
    assert(isfinite(loss));
    // 2. 19 causal prefix tests
    for (int t = 0; t < LENGTH; t += 7) {
        uint8_t other[STRIDE]; memcpy(other, x, STRIDE);
        for (int j = t + 1; j < STRIDE; j++) other[j] = other[j] == 1 ? 2 : 1;
        eval_seq(a, p, NULL, w, other, c);
        assert(!memcmp(b, c, (t + 1) * 256 * 4));
    }
    // 3. Central finite-diff gradcheck on largest rotor params (ql, qr, u, rg, s0, ro)
    double max_rel = 0;
    if (a->mode != ROT_NONE) {
        int starts[6] = {rp.o_ql, rp.o_qr, rp.o_u, rp.o_rg, rp.o_s0, rp.o_ro};
        int lens[6];
        if (a->mode == ROT_AB_U1 || a->mode == ROT_AB_U1_24) {
            int H = rp.hab;
            int L[6] = {256 * H, 0, 256 * H * 2, 256 * H, H * 2, 256 * rp.rdim};
            memcpy(lens, L, sizeof L);
        } else if (a->mode == ROT_SPIN4_PURE) {
            int L[6] = {256 * H_SP * 4, 256 * H_SP * 4, 0, 0, H_SP * 4, 256 * ROT_DIM};
            memcpy(lens, L, sizeof L);
        } else {
            int L[6] = {256 * H_SP * 4, 256 * H_SP * 4, 256 * H_SP * 4, 256 * H_SP, H_SP * 4, 256 * ROT_DIM};
            memcpy(lens, L, sizeof L);
        }
        for (int blk = 0; blk < 6; blk++) {
            if (!lens[blk]) continue;
            int best = starts[blk];
            for (int i = starts[blk]; i < starts[blk] + lens[blk]; i++)
                if (fabsf(g[i]) > fabsf(g[best])) best = i;
            float old = p[best], eps = 3e-4f;
            p[best] = old + eps; double hi = eval_seq(a, p, NULL, w, x, NULL) * M_LN2;
            p[best] = old - eps; double lo = eval_seq(a, p, NULL, w, x, NULL) * M_LN2;
            p[best] = old;
            double fd = (hi - lo) / ((double)(old + eps) - (double)(old - eps));
            double rel = fabs(fd - g[best]) / fmax(0.002, fabs(fd) + fabs(g[best]));
            if (rel > max_rel) max_rel = rel;
            if (rel >= 0.01)
                fprintf(stderr, "FAIL %s blk=%d idx=%d fd=%.8g ana=%.8g rel=%.4f\n",
                        a->name, blk, best, fd, g[best], rel);
            assert(isfinite(fd) && rel < 0.01);
        }
    }
    printf("verify %-17s active=%6zu zero_shock=0 causal=19/19 max_rel=%.3e\n",
           a->name, a->active, max_rel);
    free(p); free(g); free(w); free(b); free(c);
}

static uint8_t *load_spans(const char *split, int *rows) {
    char file[160]; snprintf(file, sizeof file, "runs/v8/data/%s.bin", split);
    size_t n; uint8_t *b = load_file(file, &n);
    assert(n % STRIDE == 0); *rows = (int)(n / STRIDE);
    return b;
}

static double score_split(const SModel *a, const float *p, const char *split,
                          const uint8_t *data, int n, const char *csv_path) {
    double *losses = calloc(n, sizeof(double)); assert(losses);
    #pragma omp parallel
    {
        VScratch *ws = calloc(1, sizeof *ws); assert(ws);
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < n; i++)
            losses[i] = eval_seq(a, p, NULL, ws, data + (size_t)i * STRIDE, NULL);
        free(ws);
    }
    FILE *f = fopen(csv_path, "w"); assert(f);
    fputs("window,bpb\n", f);
    double sum = 0;
    for (int i = 0; i < n; i++) {
        fprintf(f, "%d,%.10f\n", i, losses[i]);
        sum += losses[i];
    }
    assert(!fclose(f)); free(losses);
    (void)split;
    return sum / n;
}

#ifndef SPIN4_LIB
int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    int n_tr, n_val, n_tst;
    uint8_t *tr = load_spans("train", &n_tr); assert(n_tr == FIT + SPARE);
    uint8_t *va = load_spans("val", &n_val);
    uint8_t *te = load_spans("test", &n_tst);

    const char *arms[4] = {"r8bus_ab_u1", "r8bus_ab_u1_24", "r8bus_spin4_pure", "r8bus_spin4_kr"};
    for (int ai = 0; ai < 4; ai++) {
        SModel m = make_smodel(arms[ai]);
        verify_smodel(&m, tr);
    }
    if (argc == 2 && !strcmp(argv[1], "verify")) { free(tr); free(va); free(te); return 0; }

    // Same deterministic span order as v8/fit.c!
    int *order = calloc(FIT, sizeof(int)); assert(order);
    for (int t = 0; t < FIT; t++) {
        int fold = t & 1;
        order[t] = t / 2 + fold * (FIT / 2);
    }

    int seeds[2] = {42, 137};
    for (int si = 0; si < 2; si++) {
        int seed = seeds[si];
        for (int ai = 0; ai < 4; ai++) {
            SModel m = make_smodel(arms[ai]);
            char vcsv[256], tcsv[256];
            snprintf(vcsv, sizeof vcsv, "runs/v8/metrics/%s_%d.val.csv", m.name, seed);
            snprintf(tcsv, sizeof tcsv, "runs/v8/metrics/%s_%d.test.csv", m.name, seed);
            if (!access(tcsv, F_OK)) {
                printf("skip existing %s seed=%d\n", m.name, seed);
                continue;
            }
            float *p = calloc(m.np, 4), *g = calloc(m.np, 4), *mom = calloc(m.np, 4), *sq = calloc(m.np, 4);
            float *local[BATCH]; VScratch *w[BATCH];
            for (int i = 0; i < BATCH; i++) {
                local[i] = calloc(m.np, 4); w[i] = calloc(1, sizeof(VScratch));
                assert(local[i] && w[i]);
            }
            init_smodel(&m, p, seed);
            double t0 = now_s(), tr_sum = 0;
            for (int step = 1; step <= FIT / BATCH; step++) {
                double bp[BATCH];
                #pragma omp parallel
                {
                    #pragma omp for schedule(dynamic, 1)
                    for (int i = 0; i < BATCH; i++) {
                        int row = order[(step - 1) * BATCH + i];
                        bp[i] = eval_seq(&m, p, local[i], w[i], tr + (size_t)row * STRIDE, NULL);
                    }
                    #pragma omp for schedule(static)
                    for (size_t j = 0; j < m.np; j++) {
                        float s = 0; for (int i = 0; i < BATCH; i++) s += local[i][j];
                        g[j] = s * (1.0f / BATCH);
                    }
                }
                for (int i = 0; i < BATCH; i++) { assert(isfinite(bp[i])); tr_sum += bp[i] / BATCH; }
                float lr = 0.003f;
                lr = step <= 100 ? lr * (float)step / 100.0f : step <= 800 ? lr : lr * (0.1f + 0.9f * (float)(1000 - step) / 200.0f);
                adamw(p, g, mom, sq, m.np, lr, step);
            }
            double sec = now_s() - t0;
            double vb = score_split(&m, p, "val", va, n_val, vcsv);
            double tb = score_split(&m, p, "test", te, n_tst, tcsv);
            printf("DONE %-17s seed=%d active=%6zu wall=%.1fs tok/s=%.0f train=%.6f val=%.6f test=%.6f\n",
                   m.name, seed, m.active, sec, (double)FIT * LENGTH / sec, tr_sum / (FIT / BATCH), vb, tb);
            for (int i = 0; i < BATCH; i++) { free(w[i]); free(local[i]); }
            free(p); free(g); free(mom); free(sq);
        }
    }
    free(order); free(tr); free(va); free(te);
    return 0;
}
#endif
