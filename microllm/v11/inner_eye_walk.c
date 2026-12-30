// Spinor as Inner Eye: Looped Unified Complex Ridge Associative Walk + Hopfield Attractor Snap
// + Non-Abelian Spin(4) Mental Rotation + Self-Supervised Inner-Eye Homomorphism Dreaming!
// Trains ONLY on shallow end-only walks K_train in {1, 2, 3} (zero intermediate pose labels!);
// tests zero-shot extrapolation on brand-new unseen random correlated worlds up to K = 128 hops!
// Build: ftlc -O3 -pthread -o microllm/runs/v11/inner_eye_walk microllm/v11/inner_eye_walk.c -lm
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    G_N      = 48,   // |S_4 x Z_2| = 48 (full 3D octahedral symmetry group)
    N_ENT    = 12,   // entities/rooms per simulated world
    N_REL    = 2,    // directed relation/action types per entity -> 24 edges per world!
    M_EDGES  = N_ENT * N_REL,
    D_CX     = 28,   // unified complex key dim storing ALL 24 (entity, action) edges in ONE matrix!
    D_ROT    = 16,   // compact continuous rotation descriptor retrieved from associative memory
    H_SP     = 8,    // Spin(4) = S^3 x S^3 heads (32-dim spinor frame)
    H_AB     = 16,   // Abelian U(1) complex phase heads (32-dim matched state!)
    STATE_D  = 32,   // matched hidden state dimension across all architectures
    HID_E    = 48,   // front encoder width mapping continuous retrieved d_hat -> generators
    MAX_K    = 128
};

static uint8_t G_MUL[G_N][G_N];

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void init_s4z2(void) {
    uint8_t perms[24][4];
    int np = 0;
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 4; b++) if (b != a)
            for (int c = 0; c < 4; c++) if (c != a && c != b) {
                int d = 6 - a - b - c;
                perms[np][0] = (uint8_t)a; perms[np][1] = (uint8_t)b;
                perms[np][2] = (uint8_t)c; perms[np][3] = (uint8_t)d;
                np++;
            }
    assert(np == 24);
    for (int i = 0; i < 24; i++) {
        for (int j = 0; j < 24; j++) {
            uint8_t comp[4];
            for (int k = 0; k < 4; k++) comp[k] = perms[i][perms[j][k]];
            int pid = -1;
            for (int m = 0; m < 24; m++) if (!memcmp(comp, perms[m], 4)) { pid = m; break; }
            assert(pid >= 0);
            for (int sa = 0; sa < 2; sa++)
                for (int sb = 0; sb < 2; sb++)
                    G_MUL[2 * i + sa][2 * j + sb] = (uint8_t)(2 * pid + (sa ^ sb));
        }
    }
}

typedef struct { uint64_t s; } Rng;
static inline uint64_t rng_u64(Rng *r) {
    uint64_t x = r->s += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline float rng_f(Rng *r) { return (float)((rng_u64(r) >> 40) * (1.0 / 16777216.0)); }
static inline float rng_g(Rng *r) {
    float u = rng_f(r) + 1e-7f, v = rng_f(r);
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}

static inline void qmul(const float a[4], const float b[4], float c[4]) {
    c[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    c[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    c[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    c[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}
static inline void qmul_bwd(const float a[4], const float b[4], const float dc[4],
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
static inline void qnorm_fwd(const float x[4], float y[4], float *invn) {
    float n2 = x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3] + 1e-12f;
    float iv = 1.0f / sqrtf(n2);
    *invn = iv;
    for (int i = 0; i < 4; i++) y[i] = x[i] * iv;
}
static inline void qnorm_bwd(const float y[4], float invn, const float dy[4], float dx[4]) {
    float dot = y[0]*dy[0] + y[1]*dy[1] + y[2]*dy[2] + y[3]*dy[3];
    for (int i = 0; i < 4; i++) dx[i] += (dy[i] - dot * y[i]) * invn;
}

typedef struct {
    int next_ent[N_ENT][N_REL];
    int edge_rot[N_ENT][N_REL];
} World;

typedef struct {
    float ent_r[N_ENT][D_CX], ent_i[N_ENT][D_CX];
    float rel_r[N_REL][D_CX], rel_i[N_REL][D_CX];
    float rot_emb[G_N][D_ROT];
} WorldCodebook;

static void init_codebook(WorldCodebook *cb, uint64_t seed) {
    Rng r = {seed};
    float base_r[D_CX], base_i[D_CX];
    for (int d = 0; d < D_CX; d++) { base_r[d] = rng_g(&r); base_i[d] = rng_g(&r); }
    for (int e = 0; e < N_ENT; e++) {
        float n2 = 0.0f;
        for (int d = 0; d < D_CX; d++) {
            float xr = 0.72f * base_r[d] + 0.69f * rng_g(&r);
            float xi = 0.72f * base_i[d] + 0.69f * rng_g(&r);
            cb->ent_r[e][d] = xr; cb->ent_i[e][d] = xi;
            n2 += xr * xr + xi * xi;
        }
        float iv = 1.0f / sqrtf(n2 + 1e-12f);
        for (int d = 0; d < D_CX; d++) { cb->ent_r[e][d] *= iv; cb->ent_i[e][d] *= iv; }
    }
    for (int rel = 0; rel < N_REL; rel++) {
        for (int d = 0; d < D_CX; d++) {
            float th = rng_f(&r) * 6.2831853f;
            cb->rel_r[rel][d] = cosf(th);
            cb->rel_i[rel][d] = sinf(th);
        }
    }
    for (int g = 0; g < G_N; g++) {
        float n2 = 0.0f;
        for (int d = 0; d < D_ROT; d++) { cb->rot_emb[g][d] = rng_g(&r); n2 += cb->rot_emb[g][d] * cb->rot_emb[g][d]; }
        float iv = 1.0f / sqrtf(n2 + 1e-12f);
        for (int d = 0; d < D_ROT; d++) cb->rot_emb[g][d] *= iv;
    }
}

static void sample_world(Rng *r, World *w) {
    for (int u = 0; u < N_ENT; u++) {
        for (int rel = 0; rel < N_REL; rel++) {
            w->next_ent[u][rel] = (int)(rng_u64(r) % N_ENT);
            w->edge_rot[u][rel] = (int)(rng_u64(r) % G_N);
        }
    }
}

typedef struct {
    float We_r[D_CX][D_CX], We_i[D_CX][D_CX];
    float Wr_r[D_ROT][D_CX], Wr_i[D_ROT][D_CX];
} AssocMem;

static void compile_assoc_mem(const WorldCodebook *cb, const World *w, int use_ridge, AssocMem *mem) {
    memset(mem, 0, sizeof *mem);
    double Gr[D_CX][D_CX] = {{0}}, Gi[D_CX][D_CX] = {{0}};
    double Ber[D_CX][D_CX] = {{0}}, Bei[D_CX][D_CX] = {{0}};
    double Brr[D_ROT][D_CX] = {{0}}, Bri[D_ROT][D_CX] = {{0}};

    for (int rel = 0; rel < N_REL; rel++) {
        for (int u = 0; u < N_ENT; u++) {
            double kr[D_CX], ki[D_CX];
            for (int d = 0; d < D_CX; d++) {
                double er = cb->ent_r[u][d], ei = cb->ent_i[u][d];
                double rr = cb->rel_r[rel][d], ri = cb->rel_i[rel][d];
                kr[d] = er * rr - ei * ri;
                ki[d] = er * ri + ei * rr;
            }
            int v = w->next_ent[u][rel];
            int rot = w->edge_rot[u][rel];
            for (int a = 0; a < D_CX; a++) {
                double vr = cb->ent_r[v][a], vi = cb->ent_i[v][a];
                for (int b = 0; b < D_CX; b++) {
                    Gr[a][b]  += kr[a] * kr[b] + ki[a] * ki[b];
                    Gi[a][b]  += ki[a] * kr[b] - kr[a] * ki[b];
                    Ber[a][b] += vr * kr[b] + vi * ki[b];
                    Bei[a][b] += vi * kr[b] - vr * ki[b];
                }
            }
            for (int a = 0; a < D_ROT; a++) {
                double dv = cb->rot_emb[rot][a];
                for (int b = 0; b < D_CX; b++) {
                    Brr[a][b] += dv * kr[b];
                    Bri[a][b] += -dv * ki[b];
                }
            }
        }
    }
    if (!use_ridge) {
        double inv = 1.0 / (double)M_EDGES;
        for (int a = 0; a < D_CX; a++)
            for (int b = 0; b < D_CX; b++) {
                mem->We_r[a][b] = (float)(Ber[a][b] * inv);
                mem->We_i[a][b] = (float)(Bei[a][b] * inv);
            }
        for (int a = 0; a < D_ROT; a++)
            for (int b = 0; b < D_CX; b++) {
                mem->Wr_r[a][b] = (float)(Brr[a][b] * inv);
                mem->Wr_i[a][b] = (float)(Bri[a][b] * inv);
            }
        return;
    }
    double lam = 0.05;
    for (int a = 0; a < D_CX; a++) Gr[a][a] += lam;
    double Lr[D_CX][D_CX] = {{0}}, Li[D_CX][D_CX] = {{0}};
    for (int i = 0; i < D_CX; i++) {
        for (int j = 0; j <= i; j++) {
            double sr = Gr[i][j], si = Gi[i][j];
            for (int k = 0; k < j; k++) {
                sr -= Lr[i][k] * Lr[j][k] + Li[i][k] * Li[j][k];
                si -= Li[i][k] * Lr[j][k] - Lr[i][k] * Li[j][k];
            }
            if (i == j) {
                assert(sr > 0.0);
                Lr[i][i] = sqrt(sr); Li[i][i] = 0.0;
            } else {
                double iv = 1.0 / Lr[j][j];
                Lr[i][j] = sr * iv; Li[i][j] = si * iv;
            }
        }
    }
    for (int a = 0; a < D_CX; a++) {
        double yr[D_CX], yi[D_CX], zr[D_CX], zi[D_CX], xr[D_CX], xi[D_CX];
        for (int b = 0; b < D_CX; b++) { yr[b] = Ber[a][b]; yi[b] = -Bei[a][b]; }
        for (int i = 0; i < D_CX; i++) {
            double sr = yr[i], si = yi[i];
            for (int k = 0; k < i; k++) {
                sr -= Lr[i][k] * zr[k] - Li[i][k] * zi[k];
                si -= Lr[i][k] * zi[k] + Li[i][k] * zr[k];
            }
            zr[i] = sr / Lr[i][i]; zi[i] = si / Lr[i][i];
        }
        for (int i = D_CX - 1; i >= 0; i--) {
            double sr = zr[i], si = zi[i];
            for (int k = i + 1; k < D_CX; k++) {
                sr -= Lr[k][i] * xr[k] + Li[k][i] * xi[k];
                si -= Lr[k][i] * xi[k] - Li[k][i] * xr[k];
            }
            xr[i] = sr / Lr[i][i]; xi[i] = si / Lr[i][i];
        }
        for (int b = 0; b < D_CX; b++) {
            mem->We_r[a][b] = (float)xr[b];
            mem->We_i[a][b] = (float)(-xi[b]);
        }
    }
    for (int a = 0; a < D_ROT; a++) {
        double yr[D_CX], yi[D_CX], zr[D_CX], zi[D_CX], xr[D_CX], xi[D_CX];
        for (int b = 0; b < D_CX; b++) { yr[b] = Brr[a][b]; yi[b] = -Bri[a][b]; }
        for (int i = 0; i < D_CX; i++) {
            double sr = yr[i], si = yi[i];
            for (int k = 0; k < i; k++) {
                sr -= Lr[i][k] * zr[k] - Li[i][k] * zi[k];
                si -= Lr[i][k] * zi[k] + Li[i][k] * zr[k];
            }
            zr[i] = sr / Lr[i][i]; zi[i] = si / Lr[i][i];
        }
        for (int i = D_CX - 1; i >= 0; i--) {
            double sr = zr[i], si = zi[i];
            for (int k = i + 1; k < D_CX; k++) {
                sr -= Lr[k][i] * xr[k] + Li[k][i] * xi[k];
                si -= Lr[k][i] * xi[k] - Li[k][i] * xr[k];
            }
            xr[i] = sr / Lr[i][i]; xi[i] = si / Lr[i][i];
        }
        for (int b = 0; b < D_CX; b++) {
            mem->Wr_r[a][b] = (float)xr[b];
            mem->Wr_i[a][b] = (float)(-xi[b]);
        }
    }
}

static void assoc_walk_step(const WorldCodebook *cb, const AssocMem *mem, int rel, int snap_mode,
                            const float u_r[D_CX], const float u_i[D_CX],
                            float out_ur[D_CX], float out_ui[D_CX], float out_rot[D_ROT],
                            int *pred_ent) {
    float qr[D_CX], qi[D_CX];
    for (int d = 0; d < D_CX; d++) {
        qr[d] = u_r[d] * cb->rel_r[rel][d] - u_i[d] * cb->rel_i[rel][d];
        qi[d] = u_r[d] * cb->rel_i[rel][d] + u_i[d] * cb->rel_r[rel][d];
    }
    float vr[D_CX], vi[D_CX];
    for (int a = 0; a < D_CX; a++) {
        float sr = 0.0f, si = 0.0f;
        for (int b = 0; b < D_CX; b++) {
            sr += mem->We_r[a][b] * qr[b] - mem->We_i[a][b] * qi[b];
            si += mem->We_r[a][b] * qi[b] + mem->We_i[a][b] * qr[b];
        }
        vr[a] = sr; vi[a] = si;
    }
    float rraw[D_ROT];
    for (int a = 0; a < D_ROT; a++) {
        float sr = 0.0f;
        for (int b = 0; b < D_CX; b++)
            sr += mem->Wr_r[a][b] * qr[b] - mem->Wr_i[a][b] * qi[b];
        rraw[a] = sr;
    }
    if (snap_mode >= 2) {
        float rsc[G_N], rmx = -1e30f;
        for (int g = 0; g < G_N; g++) {
            float dot = 0.0f;
            for (int d = 0; d < D_ROT; d++) dot += cb->rot_emb[g][d] * rraw[d];
            rsc[g] = 40.0f * dot;
            if (rsc[g] > rmx) rmx = rsc[g];
        }
        float rz = 0.0f, ra[G_N];
        for (int g = 0; g < G_N; g++) { ra[g] = expf(rsc[g] - rmx); rz += ra[g]; }
        float riv = 1.0f / rz;
        for (int d = 0; d < D_ROT; d++) out_rot[d] = 0.0f;
        for (int g = 0; g < G_N; g++) {
            float a = ra[g] * riv;
            for (int d = 0; d < D_ROT; d++) out_rot[d] += a * cb->rot_emb[g][d];
        }
    } else {
        memcpy(out_rot, rraw, sizeof rraw);
    }

    float sc[N_ENT], mx = -1e30f;
    int best = 0;
    for (int e = 0; e < N_ENT; e++) {
        float dot = 0.0f;
        for (int d = 0; d < D_CX; d++) dot += cb->ent_r[e][d] * vr[d] + cb->ent_i[e][d] * vi[d];
        sc[e] = 32.0f * dot;
        if (sc[e] > mx) { mx = sc[e]; best = e; }
    }
    *pred_ent = best;
    if (snap_mode == 0) {
        float n2 = 0.0f;
        for (int d = 0; d < D_CX; d++) n2 += vr[d] * vr[d] + vi[d] * vi[d];
        float iv = 1.0f / sqrtf(n2 + 1e-12f);
        for (int d = 0; d < D_CX; d++) { out_ur[d] = vr[d] * iv; out_ui[d] = vi[d] * iv; }
        return;
    }
    float z = 0.0f, alpha[N_ENT];
    for (int e = 0; e < N_ENT; e++) { alpha[e] = expf(sc[e] - mx); z += alpha[e]; }
    float iv = 1.0f / z;
    for (int d = 0; d < D_CX; d++) { out_ur[d] = 0.0f; out_ui[d] = 0.0f; }
    for (int e = 0; e < N_ENT; e++) {
        float a = alpha[e] * iv;
        for (int d = 0; d < D_CX; d++) {
            out_ur[d] += a * cb->ent_r[e][d];
            out_ui[d] += a * cb->ent_i[e][d];
        }
    }
}

enum { ARCH_SPIN4 = 0, ARCH_ABELIAN = 1, ARCH_RNN = 2 };

typedef struct {
    int arch, use_ridge, snap_mode, np;
    int o_we, o_be, o_dyn, o_s0, o_wro, o_bro;
    float *p, *g, *m, *v;
} EyeModel;

static void eye_init(EyeModel *m, int arch, int use_ridge, int snap_mode, uint64_t seed) {
    memset(m, 0, sizeof *m);
    m->arch = arch; m->use_ridge = use_ridge; m->snap_mode = snap_mode;
    int off = 0;
    m->o_we = off; off += HID_E * D_ROT;
    m->o_be = off; off += HID_E;
    m->o_dyn = off;
    if (arch == ARCH_SPIN4)   off += H_SP * 8 * (HID_E + 1);
    if (arch == ARCH_ABELIAN) off += H_AB * (HID_E + 1);
    if (arch == ARCH_RNN)     off += STATE_D * (STATE_D + HID_E + 1);
    m->o_s0 = off;  off += STATE_D;
    m->o_wro = off; off += G_N * STATE_D;
    m->o_bro = off; off += G_N;
    m->np = off;

    m->p = calloc((size_t)m->np, sizeof(float));
    m->g = calloc((size_t)m->np, sizeof(float));
    m->m = calloc((size_t)m->np, sizeof(float));
    m->v = calloc((size_t)m->np, sizeof(float));
    assert(m->p && m->g && m->m && m->v);

    Rng r = {seed};
    float sc_we = 1.0f / sqrtf((float)D_ROT);
    for (int i = 0; i < HID_E * D_ROT; i++) m->p[m->o_we + i] = rng_g(&r) * sc_we;
    for (int i = 0; i < HID_E; i++) m->p[m->o_be + i] = rng_g(&r) * 0.2f;

    if (arch == ARCH_SPIN4) {
        int nd = H_SP * 8 * (HID_E + 1);
        float sc = 1.0f / sqrtf((float)HID_E);
        for (int i = 0; i < nd; i++) m->p[m->o_dyn + i] = rng_g(&r) * sc;
        for (int i = 0; i < STATE_D; i++) m->p[m->o_s0 + i] = rng_g(&r);
    } else if (arch == ARCH_ABELIAN) {
        int nd = H_AB * (HID_E + 1);
        float sc = 1.5f / sqrtf((float)HID_E);
        for (int i = 0; i < nd; i++) m->p[m->o_dyn + i] = rng_g(&r) * sc;
        for (int h = 0; h < H_AB; h++) {
            float a = rng_f(&r) * 6.2831853f;
            m->p[m->o_s0 + 2 * h] = cosf(a);
            m->p[m->o_s0 + 2 * h + 1] = sinf(a);
        }
    } else {
        int nd = STATE_D * (STATE_D + HID_E + 1);
        float sc = 1.0f / sqrtf((float)(STATE_D + HID_E));
        for (int i = 0; i < nd; i++) m->p[m->o_dyn + i] = rng_g(&r) * sc;
        for (int i = 0; i < STATE_D; i++) m->p[m->o_s0 + i] = rng_g(&r) * 0.5f;
    }
    float sc_ro = 1.0f / sqrtf((float)STATE_D);
    for (int i = 0; i < G_N * STATE_D; i++) m->p[m->o_wro + i] = rng_g(&r) * sc_ro;
}

static void eye_free(EyeModel *m) { free(m->p); free(m->g); free(m->m); free(m->v); }

static void spin4_encode_rot(const EyeModel *m, const float d[D_ROT],
                             float hid[HID_E], float ql[H_SP][4], float qr[H_SP][4],
                             float inv_l[H_SP], float inv_r[H_SP]) {
    const float *We = m->p + m->o_we, *be = m->p + m->o_be;
    for (int i = 0; i < HID_E; i++) {
        float z = be[i];
        for (int j = 0; j < D_ROT; j++) z += We[i * D_ROT + j] * d[j];
        hid[i] = tanhf(z);
    }
    for (int h = 0; h < H_SP; h++) {
        float rl[4], rr[4];
        for (int c = 0; c < 4; c++) {
            const float *wl = m->p + m->o_dyn + (h * 8 + c) * (HID_E + 1);
            const float *wr = m->p + m->o_dyn + (h * 8 + 4 + c) * (HID_E + 1);
            float zl = wl[HID_E], zr = wr[HID_E];
            for (int i = 0; i < HID_E; i++) { zl += wl[i] * hid[i]; zr += wr[i] * hid[i]; }
            rl[c] = zl; rr[c] = zr;
        }
        qnorm_fwd(rl, ql[h], &inv_l[h]);
        qnorm_fwd(rr, qr[h], &inv_r[h]);
    }
}

static void spin4_encode_rot_bwd(EyeModel *m, const float d[D_ROT], const float hid[HID_E],
                                 const float ql[H_SP][4], const float qr[H_SP][4],
                                 const float inv_l[H_SP], const float inv_r[H_SP],
                                 const float dql[H_SP][4], const float dqr[H_SP][4]) {
    float dhid[HID_E] = {0};
    for (int h = 0; h < H_SP; h++) {
        float drl[4] = {0}, drr[4] = {0};
        qnorm_bwd(ql[h], inv_l[h], dql[h], drl);
        qnorm_bwd(qr[h], inv_r[h], dqr[h], drr);
        for (int c = 0; c < 4; c++) {
            float *gwl = m->g + m->o_dyn + (h * 8 + c) * (HID_E + 1);
            float *gwr = m->g + m->o_dyn + (h * 8 + 4 + c) * (HID_E + 1);
            const float *wl = m->p + m->o_dyn + (h * 8 + c) * (HID_E + 1);
            const float *wr = m->p + m->o_dyn + (h * 8 + 4 + c) * (HID_E + 1);
            gwl[HID_E] += drl[c]; gwr[HID_E] += drr[c];
            for (int i = 0; i < HID_E; i++) {
                gwl[i] += drl[c] * hid[i];
                gwr[i] += drr[c] * hid[i];
                dhid[i] += drl[c] * wl[i] + drr[c] * wr[i];
            }
        }
    }
    float *gWe = m->g + m->o_we, *gbe = m->g + m->o_be;
    for (int i = 0; i < HID_E; i++) {
        float dz = dhid[i] * (1.0f - hid[i] * hid[i]);
        gbe[i] += dz;
        for (int j = 0; j < D_ROT; j++) gWe[i * D_ROT + j] += dz * d[j];
    }
}

// Self-Supervised Inner-Eye SO(4) = Spin(4)/{+-1} Homomorphism Closure Dreaming!
// ZERO external labels! Given two dreamed continuous retrieved steps (d0, d1), the model's
// own K=2 inner eye predicts c_hat = argmax p(T(d1) T(d0) s0). If confidence >= thresh,
// enforce exact projective SO(4) homomorphism:
//   L_hom = (1/H) sum_h (1 - <qL(d1) qL(d0), qL(c_hat)> * <qR(d1) qR(d0), qR(c_hat)>) >= 0
// Exact equality iff T(d1) T(d0) == T(c_hat) on ALL of S^3 (zero multi-hop angular drift!).
static float dream_hom_step(EyeModel *m, const WorldCodebook *cb,
                            const float d0[D_ROT], const float d1[D_ROT],
                            int forced_c, float weight, int do_bwd, int *fired) {
    assert(m->arch == ARCH_SPIN4);
    float h0[HID_E], h1[HID_E], ql0[H_SP][4], qr0[H_SP][4], il0[H_SP], ir0[H_SP];
    float ql1[H_SP][4], qr1[H_SP][4], il1[H_SP], ir1[H_SP];
    spin4_encode_rot(m, d0, h0, ql0, qr0, il0, ir0);
    spin4_encode_rot(m, d1, h1, ql1, qr1, il1, ir1);

    int c_hat = forced_c;
    if (c_hat < 0) {
        // Run model's own 2-hop inner eye from s0 to infer c_hat with confidence check
        float s2[STATE_D];
        for (int h = 0; h < H_SP; h++) {
            float s0n[4], invs, t0[4], s1[4], t1[4];
            qnorm_fwd(m->p + m->o_s0 + h * 4, s0n, &invs);
            float rc0[4] = {qr0[h][0], -qr0[h][1], -qr0[h][2], -qr0[h][3]};
            qmul(ql0[h], s0n, t0); qmul(t0, rc0, s1);
            float rc1[4] = {qr1[h][0], -qr1[h][1], -qr1[h][2], -qr1[h][3]};
            qmul(ql1[h], s1, t1); qmul(t1, rc1, s2 + h * 4);
        }
        const float *Wro = m->p + m->o_wro, *bro = m->p + m->o_bro;
        float logits[G_N], mx = -1e30f;
        int best = 0;
        for (int g = 0; g < G_N; g++) {
            float z = bro[g];
            for (int i = 0; i < STATE_D; i++) z += Wro[g * STATE_D + i] * s2[i];
            logits[g] = z;
            if (z > mx) { mx = z; best = g; }
        }
        float sum = 0.0f;
        for (int g = 0; g < G_N; g++) sum += expf(logits[g] - mx);
        float conf = 1.0f / sum; // exp(0)/sum
        if (conf < 0.85f) { if (fired) *fired = 0; return 0.0f; }
        c_hat = best;
    }
    if (fired) *fired = 1;

    float hc[HID_E], qlc[H_SP][4], qrc[H_SP][4], ilc[H_SP], irc[H_SP];
    spin4_encode_rot(m, cb->rot_emb[c_hat], hc, qlc, qrc, ilc, irc);

    float loss = 0.0f;
    float dql0[H_SP][4] = {{0}}, dqr0[H_SP][4] = {{0}};
    float dql1[H_SP][4] = {{0}}, dqr1[H_SP][4] = {{0}};
    float dqlc[H_SP][4] = {{0}}, dqrc[H_SP][4] = {{0}};
    float sc = weight / (float)H_SP;

    for (int h = 0; h < H_SP; h++) {
        float uL[4], uR[4];
        qmul(ql1[h], ql0[h], uL);
        qmul(qr1[h], qr0[h], uR);
        float dL = uL[0]*qlc[h][0] + uL[1]*qlc[h][1] + uL[2]*qlc[h][2] + uL[3]*qlc[h][3];
        float dR = uR[0]*qrc[h][0] + uR[1]*qrc[h][1] + uR[2]*qrc[h][2] + uR[3]*qrc[h][3];
        loss += sc * (1.0f - dL * dR);
        if (do_bwd) {
            float duL[4], duR[4];
            for (int k = 0; k < 4; k++) {
                duL[k]     = -sc * dR * qlc[h][k];
                dqlc[h][k] = -sc * dR * uL[k];
                duR[k]     = -sc * dL * qrc[h][k];
                dqrc[h][k] = -sc * dL * uR[k];
            }
            qmul_bwd(ql1[h], ql0[h], duL, dql1[h], dql0[h]);
            qmul_bwd(qr1[h], qr0[h], duR, dqr1[h], dqr0[h]);
        }
    }
    if (do_bwd) {
        spin4_encode_rot_bwd(m, d0, h0, ql0, qr0, il0, ir0, dql0, dqr0);
        spin4_encode_rot_bwd(m, d1, h1, ql1, qr1, il1, ir1, dql1, dqr1);
        spin4_encode_rot_bwd(m, cb->rot_emb[c_hat], hc, qlc, qrc, ilc, irc, dqlc, dqrc);
    }
    return loss;
}

// Measure exact mean Spin(4)/{+-1} homomorphism defect across all 48x48 group pairs!
static double measure_hom_defect(const EyeModel *m, const WorldCodebook *cb) {
    if (m->arch != ARCH_SPIN4) return -1.0;
    float ql[G_N][H_SP][4], qr[G_N][H_SP][4], h[HID_E], il[H_SP], ir[H_SP];
    for (int g = 0; g < G_N; g++) spin4_encode_rot(m, cb->rot_emb[g], h, ql[g], qr[g], il, ir);
    double tot = 0.0;
    for (int a = 0; a < G_N; a++) {
        for (int b = 0; b < G_N; b++) {
            int c = G_MUL[b][a]; // step a then step b -> G_MUL[b][a]
            for (int hd = 0; hd < H_SP; hd++) {
                float uL[4], uR[4];
                qmul(ql[b][hd], ql[a][hd], uL);
                qmul(qr[b][hd], qr[a][hd], uR);
                double dL = uL[0]*ql[c][hd][0] + uL[1]*ql[c][hd][1] + uL[2]*ql[c][hd][2] + uL[3]*ql[c][hd][3];
                double dR = uR[0]*qr[c][hd][0] + uR[1]*qr[c][hd][1] + uR[2]*qr[c][hd][2] + uR[3]*qr[c][hd][3];
                tot += 1.0 - dL * dR;
            }
        }
    }
    return tot / (double)(G_N * G_N * H_SP);
}

static float eye_step_episode(EyeModel *m, const WorldCodebook *cb, const AssocMem *mem,
                              int u0, const int *rels, int K, int target_g,
                              int do_bwd, int *out_pred_ent, int *out_pred_g) {
    float cur_ur[D_CX], cur_ui[D_CX];
    memcpy(cur_ur, cb->ent_r[u0], sizeof cur_ur);
    memcpy(cur_ui, cb->ent_i[u0], sizeof cur_ui);
    float d_seq[MAX_K][D_ROT];
    int pred_e = u0;
    for (int t = 0; t < K; t++) {
        float nxt_ur[D_CX], nxt_ui[D_CX];
        assoc_walk_step(cb, mem, rels[t], m->snap_mode, cur_ur, cur_ui, nxt_ur, nxt_ui, d_seq[t], &pred_e);
        memcpy(cur_ur, nxt_ur, sizeof cur_ur);
        memcpy(cur_ui, nxt_ui, sizeof cur_ui);
    }
    if (out_pred_ent) *out_pred_ent = pred_e;

    float hid[MAX_K][HID_E];
    const float *We = m->p + m->o_we, *be = m->p + m->o_be;
    for (int t = 0; t < K; t++) {
        for (int i = 0; i < HID_E; i++) {
            float z = be[i];
            for (int j = 0; j < D_ROT; j++) z += We[i * D_ROT + j] * d_seq[t][j];
            hid[t][i] = tanhf(z);
        }
    }

    float st[MAX_K + 1][STATE_D];
    float ql_n[MAX_K][H_SP][4], qr_n[MAX_K][H_SP][4], tmp_q[MAX_K][H_SP][4];
    float inv_l[MAX_K][H_SP], inv_r[MAX_K][H_SP], inv_s0[H_SP];
    float ab_c[MAX_K][H_AB], ab_s[MAX_K][H_AB];

    if (m->arch == ARCH_SPIN4) {
        for (int h = 0; h < H_SP; h++)
            qnorm_fwd(m->p + m->o_s0 + h * 4, st[0] + h * 4, &inv_s0[h]);
        for (int t = 0; t < K; t++) {
            for (int h = 0; h < H_SP; h++) {
                float rl[4], rr[4];
                for (int c = 0; c < 4; c++) {
                    const float *wl = m->p + m->o_dyn + (h * 8 + c) * (HID_E + 1);
                    const float *wr = m->p + m->o_dyn + (h * 8 + 4 + c) * (HID_E + 1);
                    float zl = wl[HID_E], zr = wr[HID_E];
                    for (int i = 0; i < HID_E; i++) { zl += wl[i] * hid[t][i]; zr += wr[i] * hid[t][i]; }
                    rl[c] = zl; rr[c] = zr;
                }
                qnorm_fwd(rl, ql_n[t][h], &inv_l[t][h]);
                qnorm_fwd(rr, qr_n[t][h], &inv_r[t][h]);
                float rc[4] = {qr_n[t][h][0], -qr_n[t][h][1], -qr_n[t][h][2], -qr_n[t][h][3]};
                qmul(ql_n[t][h], st[t] + h * 4, tmp_q[t][h]);
                qmul(tmp_q[t][h], rc, st[t + 1] + h * 4);
            }
        }
    } else if (m->arch == ARCH_ABELIAN) {
        memcpy(st[0], m->p + m->o_s0, STATE_D * sizeof(float));
        for (int t = 0; t < K; t++) {
            for (int h = 0; h < H_AB; h++) {
                const float *w = m->p + m->o_dyn + h * (HID_E + 1);
                float th = w[HID_E];
                for (int i = 0; i < HID_E; i++) th += w[i] * hid[t][i];
                float c = cosf(th), s = sinf(th);
                ab_c[t][h] = c; ab_s[t][h] = s;
                float xr = st[t][2*h], xi = st[t][2*h + 1];
                st[t + 1][2*h]     = c * xr - s * xi;
                st[t + 1][2*h + 1] = s * xr + c * xi;
            }
        }
    } else {
        memcpy(st[0], m->p + m->o_s0, STATE_D * sizeof(float));
        const float *W = m->p + m->o_dyn;
        int stride = STATE_D + HID_E + 1;
        for (int t = 0; t < K; t++) {
            for (int i = 0; i < STATE_D; i++) {
                const float *wi = W + i * stride;
                float z = wi[STATE_D + HID_E];
                for (int j = 0; j < STATE_D; j++) z += wi[j] * st[t][j];
                for (int j = 0; j < HID_E; j++)   z += wi[STATE_D + j] * hid[t][j];
                st[t + 1][i] = tanhf(z);
            }
        }
    }

    float logits[G_N], mx = -1e30f;
    const float *Wro = m->p + m->o_wro, *bro = m->p + m->o_bro;
    int best_g = 0;
    for (int g = 0; g < G_N; g++) {
        float z = bro[g];
        for (int i = 0; i < STATE_D; i++) z += Wro[g * STATE_D + i] * st[K][i];
        logits[g] = z;
        if (z > mx) { mx = z; best_g = g; }
    }
    if (out_pred_g) *out_pred_g = best_g;
    float sum = 0.0f, prob[G_N];
    for (int g = 0; g < G_N; g++) { prob[g] = expf(logits[g] - mx); sum += prob[g]; }
    float iv = 1.0f / sum;
    for (int g = 0; g < G_N; g++) prob[g] *= iv;
    float loss = -logf(fmaxf(prob[target_g], 1e-12f));
    if (!do_bwd) return loss;

    float ds[STATE_D] = {0};
    float *gWro = m->g + m->o_wro, *gbro = m->g + m->o_bro;
    for (int g = 0; g < G_N; g++) {
        float dl = prob[g] - (g == target_g ? 1.0f : 0.0f);
        gbro[g] += dl;
        for (int i = 0; i < STATE_D; i++) {
            gWro[g * STATE_D + i] += dl * st[K][i];
            ds[i] += dl * Wro[g * STATE_D + i];
        }
    }

    float dhid[MAX_K][HID_E];
    memset(dhid, 0, sizeof dhid);

    if (m->arch == ARCH_SPIN4) {
        for (int t = K - 1; t >= 0; t--) {
            float ds_prev[STATE_D] = {0};
            for (int h = 0; h < H_SP; h++) {
                float rc[4] = {qr_n[t][h][0], -qr_n[t][h][1], -qr_n[t][h][2], -qr_n[t][h][3]};
                float dtmp[4] = {0}, drc[4] = {0}, dql[4] = {0}, dqr[4] = {0};
                qmul_bwd(tmp_q[t][h], rc, ds + h * 4, dtmp, drc);
                dqr[0] = drc[0]; dqr[1] = -drc[1]; dqr[2] = -drc[2]; dqr[3] = -drc[3];
                qmul_bwd(ql_n[t][h], st[t] + h * 4, dtmp, dql, ds_prev + h * 4);
                float drl[4] = {0}, drr[4] = {0};
                qnorm_bwd(ql_n[t][h], inv_l[t][h], dql, drl);
                qnorm_bwd(qr_n[t][h], inv_r[t][h], dqr, drr);
                for (int c = 0; c < 4; c++) {
                    float *gwl = m->g + m->o_dyn + (h * 8 + c) * (HID_E + 1);
                    float *gwr = m->g + m->o_dyn + (h * 8 + 4 + c) * (HID_E + 1);
                    const float *wl = m->p + m->o_dyn + (h * 8 + c) * (HID_E + 1);
                    const float *wr = m->p + m->o_dyn + (h * 8 + 4 + c) * (HID_E + 1);
                    gwl[HID_E] += drl[c]; gwr[HID_E] += drr[c];
                    for (int i = 0; i < HID_E; i++) {
                        gwl[i] += drl[c] * hid[t][i];
                        gwr[i] += drr[c] * hid[t][i];
                        dhid[t][i] += drl[c] * wl[i] + drr[c] * wr[i];
                    }
                }
            }
            memcpy(ds, ds_prev, sizeof ds);
        }
        for (int h = 0; h < H_SP; h++)
            qnorm_bwd(st[0] + h * 4, inv_s0[h], ds + h * 4, m->g + m->o_s0 + h * 4);
    } else if (m->arch == ARCH_ABELIAN) {
        for (int t = K - 1; t >= 0; t--) {
            float ds_prev[STATE_D] = {0};
            for (int h = 0; h < H_AB; h++) {
                float c = ab_c[t][h], s = ab_s[t][h];
                float xr = st[t][2*h], xi = st[t][2*h + 1];
                float dyr = ds[2*h], dyi = ds[2*h + 1];
                ds_prev[2*h]     =  c * dyr + s * dyi;
                ds_prev[2*h + 1] = -s * dyr + c * dyi;
                float dth = dyr * (-s * xr - c * xi) + dyi * (c * xr - s * xi);
                float *gw = m->g + m->o_dyn + h * (HID_E + 1);
                const float *w = m->p + m->o_dyn + h * (HID_E + 1);
                gw[HID_E] += dth;
                for (int i = 0; i < HID_E; i++) { gw[i] += dth * hid[t][i]; dhid[t][i] += dth * w[i]; }
            }
            memcpy(ds, ds_prev, sizeof ds);
        }
        for (int i = 0; i < STATE_D; i++) m->g[m->o_s0 + i] += ds[i];
    } else {
        const float *W = m->p + m->o_dyn;
        float *gW = m->g + m->o_dyn;
        int stride = STATE_D + HID_E + 1;
        for (int t = K - 1; t >= 0; t--) {
            float ds_prev[STATE_D] = {0};
            for (int i = 0; i < STATE_D; i++) {
                float dz = ds[i] * (1.0f - st[t + 1][i] * st[t + 1][i]);
                const float *wi = W + i * stride;
                float *gwi = gW + i * stride;
                gwi[STATE_D + HID_E] += dz;
                for (int j = 0; j < STATE_D; j++) { gwi[j] += dz * st[t][j]; ds_prev[j] += dz * wi[j]; }
                for (int j = 0; j < HID_E; j++)   { gwi[STATE_D + j] += dz * hid[t][j]; dhid[t][j] += dz * wi[STATE_D + j]; }
            }
            memcpy(ds, ds_prev, sizeof ds);
        }
        for (int i = 0; i < STATE_D; i++) m->g[m->o_s0 + i] += ds[i];
    }

    float *gWe = m->g + m->o_we, *gbe = m->g + m->o_be;
    for (int t = 0; t < K; t++) {
        for (int i = 0; i < HID_E; i++) {
            float dz = dhid[t][i] * (1.0f - hid[t][i] * hid[t][i]);
            gbe[i] += dz;
            for (int j = 0; j < D_ROT; j++) gWe[i * D_ROT + j] += dz * d_seq[t][j];
        }
    }
    return loss;
}

static void adamw_step(EyeModel *m, int step, float lr, float wd, float inv_bsz) {
    float b1 = 0.9f, b2 = 0.99f, eps = 1e-8f;
    float c1 = 1.0f / (1.0f - powf(b1, (float)step));
    float c2 = 1.0f / (1.0f - powf(b2, (float)step));
    for (int i = 0; i < m->np; i++) {
        float g = m->g[i] * inv_bsz;
        m->g[i] = 0.0f;
        m->m[i] = b1 * m->m[i] + (1.0f - b1) * g;
        m->v[i] = b2 * m->v[i] + (1.0f - b2) * g * g;
        float mh = m->m[i] * c1, vh = m->v[i] * c2;
        m->p[i] = m->p[i] * (1.0f - lr * wd) - lr * mh / (sqrtf(vh) + eps);
    }
}

static void gradcheck(const WorldCodebook *cb) {
    World w; Rng r = {999}; sample_world(&r, &w);
    AssocMem mem; compile_assoc_mem(cb, &w, 1, &mem);
    int rels[3] = {0, 1, 0};
    for (int arch = 0; arch < 3; arch++) {
        EyeModel m; eye_init(&m, arch, 1, 2, 77 + (uint64_t)arch);
        eye_step_episode(&m, cb, &mem, 3, rels, 3, 17, 1, NULL, NULL);
        float eps = 1e-3f, max_err = 0.0f;
        for (int i = 0; i < m.np; i += 23) {
            float orig = m.p[i];
            m.p[i] = orig + eps; float lp = eye_step_episode(&m, cb, &mem, 3, rels, 3, 17, 0, NULL, NULL);
            m.p[i] = orig - eps; float lm = eye_step_episode(&m, cb, &mem, 3, rels, 3, 17, 0, NULL, NULL);
            m.p[i] = orig;
            float num = (lp - lm) / (2.0f * eps);
            float err = fabsf(num - m.g[i]);
            if (err > max_err) max_err = err;
        }
        printf("gradcheck arch=%d (np=%d): max|err|=%.3e\n", arch, m.np, max_err);
        assert(max_err < 3e-3f);
        eye_free(&m);
    }
    // Also finite-difference verify Self-Supervised SO(4) Homomorphism Dreaming gradient!
    {
        EyeModel m; eye_init(&m, ARCH_SPIN4, 1, 2, 123);
        dream_hom_step(&m, cb, cb->rot_emb[5], cb->rot_emb[19], 11, 2.0f, 1, NULL);
        float eps = 1e-3f, max_err = 0.0f;
        for (int i = 0; i < m.np; i += 19) {
            float orig = m.p[i];
            m.p[i] = orig + eps; float lp = dream_hom_step(&m, cb, cb->rot_emb[5], cb->rot_emb[19], 11, 2.0f, 0, NULL);
            m.p[i] = orig - eps; float lm = dream_hom_step(&m, cb, cb->rot_emb[5], cb->rot_emb[19], 11, 2.0f, 0, NULL);
            m.p[i] = orig;
            float num = (lp - lm) / (2.0f * eps);
            float err = fabsf(num - m.g[i]);
            if (err > max_err) max_err = err;
        }
        printf("gradcheck dream_hom (np=%d): max|err|=%.3e\n", m.np, max_err);
        assert(max_err < 2e-3f);
        eye_free(&m);
    }
}

static const int EVAL_KS[11] = {1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128};

typedef struct {
    const WorldCodebook *cb;
    const char *name;
    int arm_idx, arch, ridge, snap_mode, dream_hom, seed;
    int np;
    double sec, hom_def;
    long dream_fires;
    double ent[11], pose[11], jnt[11];
} Job;

static void *run_job(void *arg) {
    Job *jb = (Job *)arg;
    double t0 = now_s();
    EyeModel m;
    eye_init(&m, jb->arch, jb->ridge, jb->snap_mode,
             42 + (uint64_t)(jb->seed * 1000 + jb->arm_idx * 17));
    jb->np = m.np;
    Rng tr = {100001ULL + (uint64_t)jb->seed * 777ULL};
    // STRICTLY equal labeled budget across ALL arms: end-only shallow walks K in {1, 2, 3}!
    const int STEPS = 18000, BSZ = 32;
    long fires = 0;
    for (int step = 1; step <= STEPS; step++) {
        float prog = (float)step / (float)STEPS;
        float lr = 0.02f * (step < 300 ? (float)step / 300.0f
                                       : 0.01f + 0.99f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
        World w; AssocMem mem;
        for (int b = 0; b < BSZ; b++) {
            if ((b & 7) == 0) {
                sample_world(&tr, &w);
                compile_assoc_mem(jb->cb, &w, jb->ridge, &mem);
            }
            int K = 1 + (int)(rng_u64(&tr) % 3); // STRICTLY K in {1, 2, 3}!
            int u0 = (int)(rng_u64(&tr) % N_ENT), u = u0, g = 0;
            int rels[3];
            for (int t = 0; t < K; t++) {
                rels[t] = (int)(rng_u64(&tr) % N_REL);
                int rot = w.edge_rot[u][rels[t]];
                u = w.next_ent[u][rels[t]];
                g = G_MUL[rot][g];
            }
            eye_step_episode(&m, jb->cb, &mem, u0, rels, K, g, 1, NULL, NULL);
        }
        // Self-Supervised Inner-Eye Homomorphism Dreaming (ZERO extra labels!):
        // Dreams 8 random 2-hop associative walks on the current simulated world and enforces
        // exact Spin(4)/{+-1} group closure whenever the model's own K=2 inner eye is >= 85% confident!
        if (jb->dream_hom && step > 4000) {
            for (int dm = 0; dm < 8; dm++) {
                int u0 = (int)(rng_u64(&tr) % N_ENT);
                int r0 = (int)(rng_u64(&tr) % N_REL), r1 = (int)(rng_u64(&tr) % N_REL);
                float u1r[D_CX], u1i[D_CX], u2r[D_CX], u2i[D_CX], d0[D_ROT], d1[D_ROT];
                int pe = 0;
                assoc_walk_step(jb->cb, &mem, r0, m.snap_mode, jb->cb->ent_r[u0], jb->cb->ent_i[u0], u1r, u1i, d0, &pe);
                assoc_walk_step(jb->cb, &mem, r1, m.snap_mode, u1r, u1i, u2r, u2i, d1, &pe);
                int f = 0;
                dream_hom_step(&m, jb->cb, d0, d1, -1, 4.0f, 1, &f);
                fires += f;
            }
        }
        adamw_step(&m, step, lr, 1e-4f, 1.0f / (float)BSZ);
    }
    jb->dream_fires = fires;
    jb->hom_def = measure_hom_defect(&m, jb->cb);

    Rng ev = {9999991ULL + (uint64_t)jb->seed * 31337ULL};
    for (int ki = 0; ki < 11; ki++) {
        int K = EVAL_KS[ki];
        int ok_e = 0, ok_g = 0, ok_j = 0;
        const int NEV = 512;
        for (int i = 0; i < NEV; i++) {
            World w; AssocMem mem;
            sample_world(&ev, &w);
            compile_assoc_mem(jb->cb, &w, jb->ridge, &mem);
            int u0 = (int)(rng_u64(&ev) % N_ENT), u = u0, g = 0;
            int rels[MAX_K];
            for (int t = 0; t < K; t++) {
                rels[t] = (int)(rng_u64(&ev) % N_REL);
                int rot = w.edge_rot[u][rels[t]];
                u = w.next_ent[u][rels[t]];
                g = G_MUL[rot][g];
            }
            int pe = -1, pg = -1;
            eye_step_episode(&m, jb->cb, &mem, u0, rels, K, g, 0, &pe, &pg);
            if (pe == u) ok_e++;
            if (pg == g) ok_g++;
            if (pe == u && pg == g) ok_j++;
        }
        jb->ent[ki]  = (double)ok_e / NEV;
        jb->pose[ki] = (double)ok_g / NEV;
        jb->jnt[ki]  = (double)ok_j / NEV;
    }
    jb->sec = now_s() - t0;
    eye_free(&m);
    return NULL;
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    init_s4z2();
    WorldCodebook cb;
    init_codebook(&cb, 20261228ULL);
    gradcheck(&cb);

    struct { const char *name; int arch; int ridge; int snap; int dream; } arms[7] = {
        {"Abelian_U1+Ridge",     ARCH_ABELIAN, 1, 2, 0},
        {"Real_RNN+Ridge",       ARCH_RNN,     1, 2, 0},
        {"Spin4+HebbianDot",     ARCH_SPIN4,   0, 2, 0},
        {"Spin4+Ridge(NoSnap)",  ARCH_SPIN4,   1, 0, 0},
        {"Spin4+Ridge(EntSnap)", ARCH_SPIN4,   1, 1, 0},
        {"SpinorInnerEye",       ARCH_SPIN4,   1, 2, 0},
        {"SpinorInnerEye+Dream", ARCH_SPIN4,   1, 2, 1},
    };

    double wall0 = now_s();
    Job jobs[14];
    pthread_t th[14];
    for (int a = 0; a < 7; a++) {
        for (int s = 0; s < 2; s++) {
            int idx = a * 2 + s;
            memset(&jobs[idx], 0, sizeof jobs[idx]);
            jobs[idx].cb = &cb;
            jobs[idx].name = arms[a].name;
            jobs[idx].arm_idx = a;
            jobs[idx].arch = arms[a].arch;
            jobs[idx].ridge = arms[a].ridge;
            jobs[idx].snap_mode = arms[a].snap;
            jobs[idx].dream_hom = arms[a].dream;
            jobs[idx].seed = s;
            assert(!pthread_create(&th[idx], NULL, run_job, &jobs[idx]));
        }
    }
    for (int i = 0; i < 14; i++) assert(!pthread_join(th[i], NULL));

    FILE *csv = fopen("runs/v11/inner_eye_walk.csv", "w");
    assert(csv);
    fputs("arm,seed,params,hom_defect,K,ent_acc,pose_acc,joint_acc\n", csv);

    printf("\n=== SPINOR AS INNER EYE: END-ONLY K in {1,2,3} -> ZERO-SHOT K = 1..128 (wall=%.2fs) ===\n",
           now_s() - wall0);
    printf("    (Unified 28-dim Complex Ridge storing 24 correlated edges/world, |S_4 x Z_2|=48)\n");

    for (int a = 0; a < 7; a++) {
        double mj[11] = {0}, mhd = 0.0;
        int np_rec = jobs[a * 2].np;
        for (int s = 0; s < 2; s++) {
            Job *jb = &jobs[a * 2 + s];
            mhd += 0.5 * jb->hom_def;
            for (int ki = 0; ki < 11; ki++) {
                mj[ki] += 0.5 * jb->jnt[ki];
                fprintf(csv, "%s,%d,%d,%.6e,%d,%.6f,%.6f,%.6f\n",
                        jb->name, jb->seed, jb->np, jb->hom_def, EVAL_KS[ki],
                        jb->ent[ki], jb->pose[ki], jb->jnt[ki]);
            }
            printf("  [%-20s s=%d | %4dp | hom=%.2e | %.1fs] K=3:%5.1f%% K=16:%5.1f%% K=32:%5.1f%% K=128:%5.1f%%\n",
                   jb->name, jb->seed, jb->np, jb->hom_def, jb->sec,
                   100.0 * jb->jnt[2], 100.0 * jb->jnt[7], 100.0 * jb->jnt[8], 100.0 * jb->jnt[10]);
        }
        printf("MEAN %-20s (%4dp | hom=%.2e):\n    ", arms[a].name, np_rec, mhd);
        for (int ki = 0; ki < 11; ki++) printf("K=%-3d:%5.1f%% ", EVAL_KS[ki], 100.0 * mj[ki]);
        puts("\n");
    }
    assert(!fclose(csv));
    return 0;
}
