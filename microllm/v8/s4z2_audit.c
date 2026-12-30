// Non-Abelian S_4 x Z_2 (|G|=48) length-extrapolation audit (L_train=6 -> L=256):
// Abelian U(1) vs V8 DeltaNet-Ortho (beta1 vs beta2) vs Spin(4) = S^3 x S^3 bi-quaternion rotors
// + zero-shock isometric head grafting.
#include <assert.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { G_N = 48, L_TR = 6, MAX_L = 256, MAX_H = 16, EVAL_N = 1024 };
static uint8_t G_MUL[G_N][G_N];

// Build and exhaustively verify S_4 x Z_2 (|G|=48)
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
            for (int m = 0; m < 24; m++)
                if (!memcmp(comp, perms[m], 4)) { pid = m; break; }
            assert(pid >= 0);
            for (int sa = 0; sa < 2; sa++)
                for (int sb = 0; sb < 2; sb++)
                    G_MUL[2 * i + sa][2 * j + sb] = (uint8_t)(2 * pid + (sa ^ sb));
        }
    }
    int noncomm = 0;
    for (int a = 0; a < G_N; a++) {
        assert(G_MUL[0][a] == a && G_MUL[a][0] == a);
        int inv = 0;
        for (int b = 0; b < G_N; b++) {
            if (G_MUL[a][b] == 0) inv++;
            if (G_MUL[a][b] != G_MUL[b][a]) noncomm++;
            for (int c = 0; c < G_N; c++)
                assert(G_MUL[G_MUL[a][b]][c] == G_MUL[a][G_MUL[b][c]]);
        }
        assert(inv == 1);
    }
    assert(noncomm > 0);
    printf("OK S4xZ2 verified: |G|=48, 110592 associative triples, noncomm_pairs=%d\n", noncomm);
}

typedef struct { uint64_t s; } Rng;
static inline uint64_t rng_next(Rng *r) {
    uint64_t x = r->s += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline float rng_f(Rng *r) { return (float)((rng_next(r) >> 40) * (1.0 / 16777216.0)); }
static inline float rng_gauss(Rng *r) {
    float u = rng_f(r) + 1e-7f, v = rng_f(r);
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}

// Quaternion ops: q = (w, x, y, z)
static inline void qmul(const float a[4], const float b[4], float c[4]) {
    c[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    c[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    c[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    c[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}
static inline void qmul_bwd(const float a[4], const float b[4], const float dc[4],
                            float da[4], float db[4]) {
    da[0] += dc[0]*b[0] + dc[1]*b[1] + dc[2]*b[2] + dc[3]*b[3];
    da[1] += -dc[0]*b[1] + dc[1]*b[0] - dc[2]*b[3] + dc[3]*b[2];
    da[2] += -dc[0]*b[2] + dc[1]*b[3] + dc[2]*b[0] - dc[3]*b[1];
    da[3] += -dc[0]*b[3] - dc[1]*b[2] + dc[2]*b[1] + dc[3]*b[0];

    db[0] += dc[0]*a[0] + dc[1]*a[1] + dc[2]*a[2] + dc[3]*a[3];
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

// Unified model supporting:
// - Abelian U(1) complex rotor heads (H_ab complex channels = 2*H_ab readout dims)
// - V8 DeltaNet-Ortho heads (H_or 4x4 matrix heads, readout = 4*H_or dims via M*q_h or 16*H_or full state)
//   mode: ortho_mode 1 = beta in (0,1) + alpha in (0,1); 2 = beta in (0,2) + alpha in (0,1);
//         3 = pure Householder M_t = M_{t-1}(I - beta k k^T) + beta v k^T, alpha=1, beta in (0,2)
//         4 = pure orthogonal 2-reflection Householder M_t = M_{t-1}(I - b1 k1 k1^T)(I - b2 k2 k2^T), b in (0,2)
// - Spin(4) = S^3 x S^3 bi-quaternion heads (H_sp unit 4-spinor heads = 4*H_sp readout dims)
// All share a single flat parameter buffer `p` for clean AdamW + gradcheck + zero-shock grafting!
typedef struct {
    int H_ab, H_or, H_sp, ortho_mode;
    int read_dim, np;
    // Offsets into p[]
    int o_ab_th, o_ab_s0;        // [G_N][H_ab], [H_ab][2]
    int o_or_k, o_or_v, o_or_bg, o_or_q; // per token [G_N][H_or][4], ..., [G_N][H_or][2], [H_or][4]
    int o_sp_ql, o_sp_qr, o_sp_s0; // [G_N][H_sp][4], [G_N][H_sp][4], [H_sp][4]
    int o_ro_w, o_ro_b;          // [G_N][read_dim], [G_N]
    float *p, *g, *m, *v;
} Model;

static void model_layout(Model *m, int H_ab, int H_or, int H_sp, int ortho_mode) {
    memset(m, 0, sizeof *m);
    m->H_ab = H_ab; m->H_or = H_or; m->H_sp = H_sp; m->ortho_mode = ortho_mode;
    m->read_dim = 2 * H_ab + 16 * H_or + 4 * H_sp;
    int off = 0;
    m->o_ab_th = off; off += G_N * H_ab;
    m->o_ab_s0 = off; off += H_ab * 2;
    m->o_or_k  = off; off += G_N * H_or * 4;
    m->o_or_v  = off; off += G_N * H_or * 4;
    m->o_or_bg = off; off += G_N * H_or * 2;
    m->o_or_q  = off; off += H_or * 4;
    m->o_sp_ql = off; off += G_N * H_sp * 4;
    m->o_sp_qr = off; off += G_N * H_sp * 4;
    m->o_sp_s0 = off; off += H_sp * 4;
    m->o_ro_w  = off; off += G_N * m->read_dim;
    m->o_ro_b  = off; off += G_N;
    m->np = off;
    m->p = calloc(m->np, sizeof(float));
    m->g = calloc(m->np, sizeof(float));
    m->m = calloc(m->np, sizeof(float));
    m->v = calloc(m->np, sizeof(float));
    assert(m->p && m->g && m->m && m->v);
}

static void model_free(Model *m) { free(m->p); free(m->g); free(m->m); free(m->v); memset(m, 0, sizeof *m); }

static void model_init(Model *m, uint64_t seed) {
    Rng r = {seed};
    for (int i = 0; i < G_N * m->H_ab; i++) m->p[m->o_ab_th + i] = rng_gauss(&r) * 1.5f;
    for (int h = 0; h < m->H_ab; h++) {
        float a = rng_f(&r) * 6.2831853f;
        m->p[m->o_ab_s0 + 2 * h] = cosf(a);
        m->p[m->o_ab_s0 + 2 * h + 1] = sinf(a);
    }
    for (int i = 0; i < G_N * m->H_or * 4; i++) {
        m->p[m->o_or_k + i] = rng_gauss(&r) * 0.5f;
        m->p[m->o_or_v + i] = rng_gauss(&r) * 0.5f;
    }
    for (int i = 0; i < G_N * m->H_or; i++) {
        m->p[m->o_or_bg + 2 * i] = 0.0f;     // beta logit
        m->p[m->o_or_bg + 2 * i + 1] = 2.0f; // alpha (or beta2) logit
    }
    for (int h = 0; h < m->H_or; h++)
        for (int j = 0; j < 4; j++) m->p[m->o_or_q + 4 * h + j] = (j == 0) ? 1.0f : 0.0f;
    // Haar-like isotropic Gaussian init on S^3 for Spin(4) rotors & initial spinors
    for (int i = 0; i < G_N * m->H_sp * 4; i++) {
        m->p[m->o_sp_ql + i] = rng_gauss(&r);
        m->p[m->o_sp_qr + i] = rng_gauss(&r);
    }
    for (int i = 0; i < m->H_sp * 4; i++) m->p[m->o_sp_s0 + i] = rng_gauss(&r);
    float sc = 1.0f / sqrtf((float)(m->read_dim > 0 ? m->read_dim : 1));
    for (int i = 0; i < G_N * m->read_dim; i++) m->p[m->o_ro_w + i] = rng_gauss(&r) * sc;
}

// Zero-shock isometric graft: copy existing Abelian/Ortho/Spin4 heads and append `add_sp` new Spin(4) heads
// with Haar O(1) incoming rotors and ZERO outgoing readout weights!
static void model_graft_spin4(const Model *src, Model *dst, int add_sp, uint64_t seed) {
    model_layout(dst, src->H_ab, src->H_or, src->H_sp + add_sp, src->ortho_mode);
    model_init(dst, seed);
    // Copy exact pre-existing weights
    memcpy(dst->p + dst->o_ab_th, src->p + src->o_ab_th, G_N * src->H_ab * sizeof(float));
    memcpy(dst->p + dst->o_ab_s0, src->p + src->o_ab_s0, src->H_ab * 2 * sizeof(float));
    memcpy(dst->p + dst->o_or_k,  src->p + src->o_or_k,  G_N * src->H_or * 4 * sizeof(float));
    memcpy(dst->p + dst->o_or_v,  src->p + src->o_or_v,  G_N * src->H_or * 4 * sizeof(float));
    memcpy(dst->p + dst->o_or_bg, src->p + src->o_or_bg, G_N * src->H_or * 2 * sizeof(float));
    memcpy(dst->p + dst->o_or_q,  src->p + src->o_or_q,  src->H_or * 4 * sizeof(float));
    for (int tok = 0; tok < G_N; tok++) {
        memcpy(dst->p + dst->o_sp_ql + (tok * dst->H_sp) * 4,
               src->p + src->o_sp_ql + (tok * src->H_sp) * 4, src->H_sp * 4 * sizeof(float));
        memcpy(dst->p + dst->o_sp_qr + (tok * dst->H_sp) * 4,
               src->p + src->o_sp_qr + (tok * src->H_sp) * 4, src->H_sp * 4 * sizeof(float));
    }
    memcpy(dst->p + dst->o_sp_s0, src->p + src->o_sp_s0, src->H_sp * 4 * sizeof(float));
    // Readout: copy old columns, ZERO new columns (exact outgoing isolation -> zero shock!)
    for (int c = 0; c < G_N; c++) {
        memset(dst->p + dst->o_ro_w + c * dst->read_dim, 0, dst->read_dim * sizeof(float));
        memcpy(dst->p + dst->o_ro_w + c * dst->read_dim,
               src->p + src->o_ro_w + c * src->read_dim, src->read_dim * sizeof(float));
    }
    memcpy(dst->p + dst->o_ro_b, src->p + src->o_ro_b, G_N * sizeof(float));
}

static inline float sigf(float x) { return 1.0f / (1.0f + expf(-x)); }

// Forward + optional BPTT backward on one sequence x[0..L-1] -> y[0..L-1].
// Returns sum cross-entropy loss across t=0..L-1; optionally fills last-pos/tail hits.
static double seq_fwd_bwd(const Model *m, const uint8_t *x, const uint8_t *y, int L,
                          float *grad, int *last_ok, int *tail_ok) {
    // States saved across t=0..L (only need MAX_L for eval without grad, L<=L_TR for grad)
    const int H_ab = m->H_ab, H_or = m->H_or, H_sp = m->H_sp, RD = m->read_dim;
    float ab_s[MAX_L + 1][MAX_H][2];
    float or_M[MAX_L + 1][MAX_H][16];
    float sp_s[MAX_L + 1][MAX_H][4];
    float feat[MAX_L][2 * MAX_H + 16 * MAX_H + 4 * MAX_H];

    // Cached intermediates for BPTT (only used when grad != NULL, L <= L_TR)
    float c_ab_c[L_TR][MAX_H], c_ab_s[L_TR][MAX_H];
    float c_or_kn[L_TR][MAX_H][4], c_or_ik[L_TR][MAX_H];
    float c_or_vn[L_TR][MAX_H][4], c_or_iv[L_TR][MAX_H];
    float c_or_b[L_TR][MAX_H], c_or_a[L_TR][MAX_H];
    float c_or_mid[L_TR][MAX_H][16];
    float c_sp_ql[L_TR][MAX_H][4], c_sp_iql[L_TR][MAX_H];
    float c_sp_qr[L_TR][MAX_H][4], c_sp_iqr[L_TR][MAX_H];
    float c_sp_tmp[L_TR][MAX_H][4], c_sp_s0i[MAX_H];

    // Initial states at t=0
    for (int h = 0; h < H_ab; h++) {
        ab_s[0][h][0] = m->p[m->o_ab_s0 + 2 * h];
        ab_s[0][h][1] = m->p[m->o_ab_s0 + 2 * h + 1];
    }
    for (int h = 0; h < H_or; h++) {
        memset(or_M[0][h], 0, 16 * sizeof(float));
        for (int i = 0; i < 4; i++) or_M[0][h][i * 4 + i] = 1.0f; // M_0 = I_4
    }
    for (int h = 0; h < H_sp; h++) {
        qnorm_fwd(m->p + m->o_sp_s0 + 4 * h, sp_s[0][h], &c_sp_s0i[h]);
    }

    double loss = 0.0;
    float dfeat[L_TR][2 * MAX_H + 16 * MAX_H + 4 * MAX_H];
    int tok_tail = 0;

    for (int t = 0; t < L; t++) {
        int tok = x[t];
        int foff = 0;
        // 1. Abelian U(1)
        for (int h = 0; h < H_ab; h++) {
            float th = m->p[m->o_ab_th + tok * H_ab + h];
            float cs = cosf(th), sn = sinf(th);
            float sr = ab_s[t][h][0], si = ab_s[t][h][1];
            float nr = cs * sr - sn * si, ni = sn * sr + cs * si;
            ab_s[t + 1][h][0] = nr; ab_s[t + 1][h][1] = ni;
            if (grad) { c_ab_c[t][h] = cs; c_ab_s[t][h] = sn; }
            feat[t][foff++] = nr; feat[t][foff++] = ni;
        }
        // 2. V8 DeltaNet-Ortho (4x4 real state M_t)
        for (int h = 0; h < H_or; h++) {
            const float *M = or_M[t][h];
            float *Mn = or_M[t + 1][h];
            const float *kr = m->p + m->o_or_k + (tok * H_or + h) * 4;
            const float *vr = m->p + m->o_or_v + (tok * H_or + h) * 4;
            float bl = m->p[m->o_or_bg + (tok * H_or + h) * 2];
            float al = m->p[m->o_or_bg + (tok * H_or + h) * 2 + 1];
            float kn[4], ik; qnorm_fwd(kr, kn, &ik);
            float sb = sigf(bl), sa = sigf(al);
            float beta = (m->ortho_mode == 1) ? sb : 2.0f * sb;
            float alpha = (m->ortho_mode == 3) ? 1.0f : (m->ortho_mode == 4 ? 2.0f * sa : sa);
            if (m->ortho_mode == 4) {
                // Exact 2-Householder orthogonal transform: M' = M (I - beta k1 k1^T)(I - alpha k2 k2^T)
                float k2[4], ik2; qnorm_fwd(vr, k2, &ik2);
                float mid[16];
                for (int r = 0; r < 4; r++) {
                    float mk = M[r*4+0]*kn[0] + M[r*4+1]*kn[1] + M[r*4+2]*kn[2] + M[r*4+3]*kn[3];
                    for (int c = 0; c < 4; c++) mid[r*4+c] = M[r*4+c] - beta * mk * kn[c];
                }
                for (int r = 0; r < 4; r++) {
                    float mk2 = mid[r*4+0]*k2[0] + mid[r*4+1]*k2[1] + mid[r*4+2]*k2[2] + mid[r*4+3]*k2[3];
                    for (int c = 0; c < 4; c++) Mn[r*4+c] = mid[r*4+c] - alpha * mk2 * k2[c];
                }
                if (grad) {
                    memcpy(c_or_kn[t][h], kn, 16); c_or_ik[t][h] = ik;
                    memcpy(c_or_vn[t][h], k2, 16); c_or_iv[t][h] = ik2;
                    c_or_b[t][h] = beta; c_or_a[t][h] = alpha;
                    memcpy(c_or_mid[t][h], mid, 64);
                }
            } else {
                // Standard V8 DeltaNet-Ortho: M' = alpha * M - beta * (alpha*M*k - v) * k^T
                for (int r = 0; r < 4; r++) {
                    float mk = M[r*4+0]*kn[0] + M[r*4+1]*kn[1] + M[r*4+2]*kn[2] + M[r*4+3]*kn[3];
                    float diff = alpha * mk - vr[r];
                    for (int c = 0; c < 4; c++) Mn[r*4+c] = alpha * M[r*4+c] - beta * diff * kn[c];
                }
                if (grad) {
                    memcpy(c_or_kn[t][h], kn, 16); c_or_ik[t][h] = ik;
                    c_or_b[t][h] = beta; c_or_a[t][h] = alpha;
                }
            }
            for (int i = 0; i < 16; i++) feat[t][foff++] = Mn[i];
        }
        // 3. Spin(4) = S^3 x S^3 bi-quaternion rotor: s_{t+1} = q_L * s_t * conj(q_R)
        for (int h = 0; h < H_sp; h++) {
            float ql[4], qr[4], iql, iqr, qrc[4], tmp[4];
            qnorm_fwd(m->p + m->o_sp_ql + (tok * H_sp + h) * 4, ql, &iql);
            qnorm_fwd(m->p + m->o_sp_qr + (tok * H_sp + h) * 4, qr, &iqr);
            qrc[0] = qr[0]; qrc[1] = -qr[1]; qrc[2] = -qr[2]; qrc[3] = -qr[3];
            qmul(ql, sp_s[t][h], tmp);
            qmul(tmp, qrc, sp_s[t + 1][h]);
            if (grad) {
                memcpy(c_sp_ql[t][h], ql, 16); c_sp_iql[t][h] = iql;
                memcpy(c_sp_qr[t][h], qr, 16); c_sp_iqr[t][h] = iqr;
                memcpy(c_sp_tmp[t][h], tmp, 16);
            }
            for (int i = 0; i < 4; i++) feat[t][foff++] = sp_s[t + 1][h][i];
        }

        // Readout logits & cross-entropy (double sum for exact finite-diff precision)
        double logits[G_N], mx = -1e30;
        int best = 0;
        for (int c = 0; c < G_N; c++) {
            const float *wc = m->p + m->o_ro_w + c * RD;
            double s = (double)m->p[m->o_ro_b + c];
            for (int j = 0; j < RD; j++) s += (double)wc[j] * (double)feat[t][j];
            logits[c] = s;
            if (s > mx) { mx = s; best = c; }
        }
        double z = 0.0, prob[G_N];
        for (int c = 0; c < G_N; c++) { prob[c] = exp(logits[c] - mx); z += prob[c]; }
        double invz = 1.0 / z;
        for (int c = 0; c < G_N; c++) prob[c] *= invz;
        loss += mx - logits[y[t]] + log(z);
        if (t == L - 1 && last_ok) *last_ok = (best == y[t]);
        if (t >= L / 2 && best == y[t]) tok_tail++;

        if (grad) {
            memset(dfeat[t], 0, RD * sizeof(float));
            for (int c = 0; c < G_N; c++) {
                float dz = (float)(prob[c] - (c == y[t] ? 1.0 : 0.0));
                grad[m->o_ro_b + c] += dz;
                float *gw = grad + m->o_ro_w + c * RD;
                const float *wc = m->p + m->o_ro_w + c * RD;
                for (int j = 0; j < RD; j++) {
                    gw[j] += dz * feat[t][j];
                    dfeat[t][j] += dz * wc[j];
                }
            }
        }
    }
    if (tail_ok) *tail_ok = tok_tail;
    if (!grad) return loss;

    // BPTT backward
    float dab[MAX_H][2] = {{0}};
    float dor[MAX_H][16] = {{0}};
    float dsp[MAX_H][4] = {{0}};

    for (int t = L - 1; t >= 0; t--) {
        int tok = x[t];
        int foff = 0;
        // 1. Abelian backward
        for (int h = 0; h < H_ab; h++) {
            float dr = dab[h][0] + dfeat[t][foff++];
            float di = dab[h][1] + dfeat[t][foff++];
            float cs = c_ab_c[t][h], sn = c_ab_s[t][h];
            float sr = ab_s[t][h][0], si = ab_s[t][h][1];
            float dth = dr * (-sn * sr - cs * si) + di * (cs * sr - sn * si);
            grad[m->o_ab_th + tok * H_ab + h] += dth;
            dab[h][0] = dr * cs + di * sn;
            dab[h][1] = -dr * sn + di * cs;
        }
        // 2. Ortho backward
        for (int h = 0; h < H_or; h++) {
            float dMn[16];
            for (int i = 0; i < 16; i++) dMn[i] = dor[h][i] + dfeat[t][foff++];
            const float *M = or_M[t][h];
            const float *kn = c_or_kn[t][h];
            float beta = c_or_b[t][h], alpha = c_or_a[t][h];
            float dM[16] = {0};
            if (m->ortho_mode == 4) {
                const float *mid = c_or_mid[t][h];
                const float *k2 = c_or_vn[t][h];
                float dmid[16] = {0}, dk2[4] = {0}, dalpha = 0;
                for (int r = 0; r < 4; r++) {
                    float mk2 = mid[r*4+0]*k2[0] + mid[r*4+1]*k2[1] + mid[r*4+2]*k2[2] + mid[r*4+3]*k2[3];
                    float dm_k2 = 0;
                    for (int c = 0; c < 4; c++) {
                        float g = dMn[r*4+c];
                        dmid[r*4+c] += g;
                        dalpha -= g * mk2 * k2[c];
                        dk2[c] -= g * alpha * mk2;
                        dm_k2 += g * k2[c];
                    }
                    for (int c = 0; c < 4; c++) {
                        dmid[r*4+c] -= alpha * dm_k2 * k2[c];
                        dk2[c] -= alpha * dm_k2 * mid[r*4+c];
                    }
                }
                float dk1[4] = {0}, dbeta = 0;
                for (int r = 0; r < 4; r++) {
                    float mk = M[r*4+0]*kn[0] + M[r*4+1]*kn[1] + M[r*4+2]*kn[2] + M[r*4+3]*kn[3];
                    float dm_k = 0;
                    for (int c = 0; c < 4; c++) {
                        float g = dmid[r*4+c];
                        dM[r*4+c] += g;
                        dbeta -= g * mk * kn[c];
                        dk1[c] -= g * beta * mk;
                        dm_k += g * kn[c];
                    }
                    for (int c = 0; c < 4; c++) {
                        dM[r*4+c] -= beta * dm_k * kn[c];
                        dk1[c] -= beta * dm_k * M[r*4+c];
                    }
                }
                qnorm_bwd(kn, c_or_ik[t][h], dk1, grad + m->o_or_k + (tok * H_or + h) * 4);
                qnorm_bwd(k2, c_or_iv[t][h], dk2, grad + m->o_or_v + (tok * H_or + h) * 4);
                float sb = beta * 0.5f, sa = alpha * 0.5f;
                grad[m->o_or_bg + (tok * H_or + h) * 2] += dbeta * 2.0f * sb * (1.0f - sb);
                grad[m->o_or_bg + (tok * H_or + h) * 2 + 1] += dalpha * 2.0f * sa * (1.0f - sa);
            } else {
                const float *vr = m->p + m->o_or_v + (tok * H_or + h) * 4;
                float *gv = grad + m->o_or_v + (tok * H_or + h) * 4;
                float dk[4] = {0}, dbeta = 0, dalpha = 0;
                for (int r = 0; r < 4; r++) {
                    float mk = M[r*4+0]*kn[0] + M[r*4+1]*kn[1] + M[r*4+2]*kn[2] + M[r*4+3]*kn[3];
                    float diff = alpha * mk - vr[r];
                    float gdotk = 0;
                    for (int c = 0; c < 4; c++) {
                        float g = dMn[r*4+c];
                        dM[r*4+c] += alpha * g;
                        dalpha += g * M[r*4+c];
                        dbeta -= g * diff * kn[c];
                        dk[c] -= g * beta * diff;
                        gdotk += g * kn[c];
                    }
                    float ddiff = -beta * gdotk;
                    gv[r] -= ddiff;
                    dalpha += ddiff * mk;
                    for (int c = 0; c < 4; c++) {
                        dM[r*4+c] += ddiff * alpha * kn[c];
                        dk[c] += ddiff * alpha * M[r*4+c];
                    }
                }
                qnorm_bwd(kn, c_or_ik[t][h], dk, grad + m->o_or_k + (tok * H_or + h) * 4);
                float scale_b = (m->ortho_mode == 1) ? 1.0f : 2.0f;
                float sb = beta / scale_b;
                grad[m->o_or_bg + (tok * H_or + h) * 2] += dbeta * scale_b * sb * (1.0f - sb);
                if (m->ortho_mode != 3)
                    grad[m->o_or_bg + (tok * H_or + h) * 2 + 1] += dalpha * alpha * (1.0f - alpha);
            }
            memcpy(dor[h], dM, 64);
        }
        // 3. Spin(4) backward
        for (int h = 0; h < H_sp; h++) {
            float dsn[4];
            for (int i = 0; i < 4; i++) dsn[i] = dsp[h][i] + dfeat[t][foff++];
            const float *ql = c_sp_ql[t][h], *qr = c_sp_qr[t][h], *tmp = c_sp_tmp[t][h];
            float qrc[4] = {qr[0], -qr[1], -qr[2], -qr[3]};
            float dtmp[4] = {0}, dqrc[4] = {0}, dql[4] = {0}, ds_prev[4] = {0};
            qmul_bwd(tmp, qrc, dsn, dtmp, dqrc);
            float dqr[4] = {dqrc[0], -dqrc[1], -dqrc[2], -dqrc[3]};
            qmul_bwd(ql, sp_s[t][h], dtmp, dql, ds_prev);
            qnorm_bwd(ql, c_sp_iql[t][h], dql, grad + m->o_sp_ql + (tok * H_sp + h) * 4);
            qnorm_bwd(qr, c_sp_iqr[t][h], dqr, grad + m->o_sp_qr + (tok * H_sp + h) * 4);
            memcpy(dsp[h], ds_prev, 16);
        }
    }
    for (int h = 0; h < H_ab; h++) {
        grad[m->o_ab_s0 + 2 * h] += dab[h][0];
        grad[m->o_ab_s0 + 2 * h + 1] += dab[h][1];
    }
    for (int h = 0; h < H_sp; h++)
        qnorm_bwd(sp_s[0][h], c_sp_s0i[h], dsp[h], grad + m->o_sp_s0 + 4 * h);
    return loss;
}

static void verify_grad(Model *m, const char *name) {
    uint8_t x[L_TR] = {3, 17, 42, 9, 31, 5}, y[L_TR];
    uint8_t cur = 0;
    for (int t = 0; t < L_TR; t++) { cur = G_MUL[cur][x[t]]; y[t] = cur; }
    memset(m->g, 0, m->np * sizeof(float));
    seq_fwd_bwd(m, x, y, L_TR, m->g, NULL, NULL);
    // Probe all active nonzero-gradient parameters (up to 128 evenly spaced active params)
    int active[1024], na = 0;
    for (int i = 0; i < m->np && na < 1024; i++)
        if (fabsf(m->g[i]) > 1e-4f) active[na++] = i;
    assert(na > 0);
    double max_rel = 0.0, max_abs = 0.0;
    int worst_i = -1; double w_num = 0, w_ana = 0;
    int stride = na > 128 ? na / 128 : 1;
    for (int k = 0; k < na; k += stride) {
        int idx = active[k];
        float orig = m->p[idx], eps = 2e-3f;
        m->p[idx] = orig + eps; double lp = seq_fwd_bwd(m, x, y, L_TR, NULL, NULL, NULL);
        m->p[idx] = orig - eps; double lm = seq_fwd_bwd(m, x, y, L_TR, NULL, NULL, NULL);
        m->p[idx] = orig;
        double num = (lp - lm) / (2.0 * eps), ana = (double)m->g[idx];
        double abse = fabs(num - ana);
        double rel = abse / fmax(1e-2, fmax(fabs(num), fabs(ana)));
        if (abse > max_abs) max_abs = abse;
        if (rel > max_rel) { max_rel = rel; worst_i = idx; w_num = num; w_ana = ana; }
    }
    printf("  gradcheck %-18s np=%6d active=%4d max_rel=%.3e max_abs=%.3e (idx=%d num=%.5g ana=%.5g)\n",
           name, m->np, na, max_rel, max_abs, worst_i, w_num, w_ana);
    assert(max_rel < 5e-3);
}

static uint8_t EV_X[EVAL_N][MAX_L], EV_Y[EVAL_N][MAX_L];
static void init_eval(void) {
    Rng r = {20261227ULL};
    for (int i = 0; i < EVAL_N; i++) {
        uint8_t cur = 0;
        for (int t = 0; t < MAX_L; t++) {
            uint8_t tok = (uint8_t)(rng_next(&r) % G_N);
            cur = G_MUL[cur][tok];
            EV_X[i][t] = tok; EV_Y[i][t] = cur;
        }
    }
}

static void eval_extrap(const Model *m, const char *tag, FILE *csv, int seed, double sec) {
    static const int Ls[6] = {6, 16, 32, 64, 128, 256};
    double acc[6] = {0}, l6 = 0;
    for (int li = 0; li < 6; li++) {
        int L = Ls[li], ok = 0;
        double lsum = 0;
        #pragma omp parallel for reduction(+:ok,lsum)
        for (int i = 0; i < EVAL_N; i++) {
            int hit = 0;
            double lv = seq_fwd_bwd(m, EV_X[i], EV_Y[i], L, NULL, &hit, NULL);
            ok += hit;
            if (li == 0) lsum += lv / L;
        }
        acc[li] = 100.0 * ok / EVAL_N;
        if (li == 0) l6 = lsum / EVAL_N;
    }
    printf("RESULT %-20s s=%-3d np=%6d %.1fs L6_loss=%.4f | L6=%6.2f%% L16=%6.2f%% L32=%6.2f%% L64=%6.2f%% L128=%6.2f%% L256=%6.2f%%\n",
           tag, seed, m->np, sec, l6, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5]);
    if (csv)
        fprintf(csv, "%s,%d,%d,%.3f,%.6f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                tag, seed, m->np, sec, l6, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5]);
}

static double train_model(Model *m, int steps, int batch, float lr_max, uint64_t seed) {
    double t0 = omp_get_wtime();
    Rng r = {seed ^ 0xabcdef123456ULL};
    uint8_t bx[256][L_TR], by[256][L_TR];
    assert(batch <= 256);
    for (int step = 1; step <= steps; step++) {
        for (int b = 0; b < batch; b++) {
            uint8_t cur = 0;
            for (int t = 0; t < L_TR; t++) {
                uint8_t tok = (uint8_t)(rng_next(&r) % G_N);
                cur = G_MUL[cur][tok];
                bx[b][t] = tok; by[b][t] = cur;
            }
        }
        memset(m->g, 0, m->np * sizeof(float));
        #pragma omp parallel
        {
            float *lg = calloc(m->np, sizeof(float));
            #pragma omp for schedule(static)
            for (int b = 0; b < batch; b++) seq_fwd_bwd(m, bx[b], by[b], L_TR, lg, NULL, NULL);
            #pragma omp critical
            { for (int i = 0; i < m->np; i++) m->g[i] += lg[i]; }
            free(lg);
        }
        float inv = 1.0f / (float)(batch * L_TR);
        float prog = (float)step / (float)steps;
        float lr = lr_max * (step < 100 ? (float)step / 100.0f : 0.5f * (1.0f + cosf(3.14159265f * prog)));
        if (lr < lr_max * 0.02f) lr = lr_max * 0.02f;
        float b1 = 0.9f, b2 = 0.99f, bc1 = 1.0f - powf(b1, (float)step), bc2 = 1.0f - powf(b2, (float)step);
        for (int i = 0; i < m->np; i++) {
            float g = m->g[i] * inv;
            m->m[i] = b1 * m->m[i] + (1.0f - b1) * g;
            m->v[i] = b2 * m->v[i] + (1.0f - b2) * g * g;
            float mh = m->m[i] / bc1, vh = m->v[i] / bc2;
            m->p[i] -= lr * (mh / (sqrtf(vh) + 1e-8f) + 1e-4f * m->p[i]);
        }
    }
    return omp_get_wtime() - t0;
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    init_s4z2();
    init_eval();

    // 1. Gradcheck all distinct operator modes first
    {
        Model t;
        model_layout(&t, 8, 0, 0, 0); model_init(&t, 1); verify_grad(&t, "abelian_u1"); model_free(&t);
        model_layout(&t, 0, 4, 0, 1); model_init(&t, 2); verify_grad(&t, "ortho_beta1"); model_free(&t);
        model_layout(&t, 0, 4, 0, 2); model_init(&t, 3); verify_grad(&t, "ortho_beta2"); model_free(&t);
        model_layout(&t, 0, 4, 0, 3); model_init(&t, 4); verify_grad(&t, "ortho_b2_nodamp"); model_free(&t);
        model_layout(&t, 0, 4, 0, 4); model_init(&t, 5); verify_grad(&t, "ortho_2house"); model_free(&t);
        model_layout(&t, 0, 0, 4, 0); model_init(&t, 6); verify_grad(&t, "spin4_biquat"); model_free(&t);
    }

    FILE *csv = fopen("runs/v8/s4z2_audit.csv", "w");
    assert(csv);
    fputs("arm,seed,params,seconds,L6_loss,L6,L16,L32,L64,L128,L256\n", csv);

    const int seeds[2] = {42, 137};
    const int steps = 2500, batch = 128;

    for (int si = 0; si < 2; si++) {
        int seed = seeds[si];
        // Arm 1: Abelian U(1) control
        Model ab;
        model_layout(&ab, 16, 0, 0, 0); model_init(&ab, seed + 10);
        double sec = train_model(&ab, steps, batch, 0.03f, seed + 100);
        eval_extrap(&ab, "abelian_u1", csv, seed, sec);

        // Arm 2: V8 DeltaNet-Ortho beta in (0,1)
        Model ob1;
        model_layout(&ob1, 0, 8, 0, 1); model_init(&ob1, seed + 20);
        sec = train_model(&ob1, steps, batch, 0.02f, seed + 200);
        eval_extrap(&ob1, "v8_ortho_beta1", csv, seed, sec);

        // Arm 3a: V8 DeltaNet-Ortho beta in (0,2)
        Model ob2;
        model_layout(&ob2, 0, 8, 0, 2); model_init(&ob2, seed + 30);
        sec = train_model(&ob2, steps, batch, 0.02f, seed + 300);
        eval_extrap(&ob2, "v8_ortho_beta2", csv, seed, sec);

        // Arm 3b: V8 DeltaNet-Ortho beta in (0,2), alpha=1 (no decay)
        Model ob3;
        model_layout(&ob3, 0, 8, 0, 3); model_init(&ob3, seed + 35);
        sec = train_model(&ob3, steps, batch, 0.02f, seed + 350);
        eval_extrap(&ob3, "v8_ortho_b2_nodamp", csv, seed, sec);

        // Arm 3c: Pure 2-Householder orthogonal O(4) heads (beta1, beta2 in (0,2))
        Model oh2;
        model_layout(&oh2, 0, 8, 0, 4); model_init(&oh2, seed + 38);
        sec = train_model(&oh2, steps, batch, 0.02f, seed + 380);
        eval_extrap(&oh2, "v8_ortho_2house", csv, seed, sec);

        // Arm 4a: Spin(4) = S^3 x S^3 bi-quaternion rotors (H=4)
        Model sp4;
        model_layout(&sp4, 0, 0, 4, 0); model_init(&sp4, seed + 40);
        sec = train_model(&sp4, steps, batch, 0.03f, seed + 400);
        eval_extrap(&sp4, "spin4_h4", csv, seed, sec);

        // Arm 4b: Spin(4) = S^3 x S^3 bi-quaternion rotors (H=8)
        Model sp8;
        model_layout(&sp8, 0, 0, 8, 0); model_init(&sp8, seed + 50);
        sec = train_model(&sp8, steps, batch, 0.03f, seed + 500);
        eval_extrap(&sp8, "spin4_h8", csv, seed, sec);

        // Arm 5: Zero-shock isometric graft of +2 vs +4 Spin(4) heads onto converged v8_ortho_beta1!
        double pre_loss = 0;
        for (int i = 0; i < 64; i++) pre_loss += seq_fwd_bwd(&ob1, EV_X[i], EV_Y[i], L_TR, NULL, NULL, NULL) / (64 * L_TR);
        int adds[2] = {2, 4};
        for (int ai = 0; ai < 2; ai++) {
            Model gr;
            model_graft_spin4(&ob1, &gr, adds[ai], seed + 70 + ai);
            double post_loss = 0;
            for (int i = 0; i < 64; i++) post_loss += seq_fwd_bwd(&gr, EV_X[i], EV_Y[i], L_TR, NULL, NULL, NULL) / (64 * L_TR);
            double shock = fabs(post_loss - pre_loss);
            printf("  graft ob1 -> +spin4(%d) zero_shock=%.3e\n", adds[ai], shock);
            assert(shock < 1e-5);
            sec = train_model(&gr, steps, batch, 0.03f, seed + 700 + ai);
            char name[32]; snprintf(name, sizeof name, "graft_ob1_sp%d", adds[ai]);
            eval_extrap(&gr, name, csv, seed, sec);
            model_free(&gr);
        }

        model_free(&ab); model_free(&ob1); model_free(&ob2);
        model_free(&ob3); model_free(&oh2); model_free(&sp4); model_free(&sp8);
    }
    fclose(csv);
    return 0;
}
