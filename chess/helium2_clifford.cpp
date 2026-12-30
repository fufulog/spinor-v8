// SPDX-License-Identifier: GPL-3.0-or-later
// Clean sliding-ray Clifford Dirac looped network on chess Record structs.
// Tests K1/K2 (Cl(2,1), Cl(1,2) Minkowski vs Cl(3,0), Cl(0,3) Euclidean vs real graph vs local),
// B2 (train n<=3 with loss at every loop, evaluate n=1..12),
// D1 (halving width C: 16 -> 8 -> 4), and D2 (SVD/spectral compression of channel mixer M).
//
// Spatial operator uses ACTUAL unblocked attack rays from Record::targets[a],
// symmetrically normalized by 1/sqrt(deg[i]*deg[j]) and skew-symmetrized (j<-i = +u, i<-j = -u).
// Left multiplication by e0*(ux*e1 + uy*e2) gives:
//   Minkowski (s0*s1 = -1): L is symmetric, S is skew => D^T = -D (purely imaginary spectrum, wave!)
//   Euclidean (s0*s1 = +1): L is skew,      S is skew => D^T = +D (purely real spectrum, diffusive!)
// No elementwise tanh on multivectors (uses equivariant per-square radial squash or global norm).
// No mean pooling (spatial piece-token + multivector readout).

#include "astra4_record.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// Basis order: 0:1, 1:e0, 2:e1, 3:e2, 4:e01, 5:e02, 6:e12, 7:e012
// sig: 0=Cl(2,1)[-1,1,1], 1=Cl(1,2)[1,-1,-1], 2=Cl(3,0)[1,1,1], 3=Cl(0,3)[-1,-1,-1],
//      4=Real(symmetric A, no skew/clifford), 5=Local(no spatial coupling)
inline void get_metric(int sig, float& s0, float& s1) {
    if (sig == 0) { s0 = -1.f; s1 = 1.f; }
    else if (sig == 1) { s0 = 1.f; s1 = -1.f; }
    else if (sig == 2) { s0 = 1.f; s1 = 1.f; }
    else { s0 = -1.f; s1 = -1.f; }
}

// out += coeff * L_{e01} * h   (where e0^2 = s0, e1^2 = s1, e2^2 = s1)
inline void add_L01(const float* h, float* out, float coeff, float s0, float s1) {
    float p = -s0 * s1;
    out[4] += coeff * h[0];
    out[0] += coeff * p * h[4];
    out[2] += coeff * (-s0) * h[1];
    out[1] += coeff * s1 * h[2];
    out[7] += coeff * h[3];
    out[3] += coeff * p * h[7];
    out[6] += coeff * (-s0) * h[5];
    out[5] += coeff * s1 * h[6];
}

// adjoint: out += coeff * L_{e01}^T * h
inline void add_L01T(const float* h, float* out, float coeff, float s0, float s1) {
    float p = -s0 * s1;
    out[0] += coeff * h[4];
    out[4] += coeff * p * h[0];
    out[1] += coeff * (-s0) * h[2];
    out[2] += coeff * s1 * h[1];
    out[3] += coeff * h[7];
    out[7] += coeff * p * h[3];
    out[5] += coeff * (-s0) * h[6];
    out[6] += coeff * s1 * h[5];
}

// out += coeff * L_{e02} * h
inline void add_L02(const float* h, float* out, float coeff, float s0, float s1) {
    float p = -s0 * s1;
    out[5] += coeff * h[0];
    out[0] += coeff * p * h[5];
    out[3] += coeff * (-s0) * h[1];
    out[1] += coeff * s1 * h[3];
    out[7] += coeff * (-1.f) * h[2];
    out[2] += coeff * (-p) * h[7];
    out[6] += coeff * s0 * h[4];
    out[4] += coeff * (-s1) * h[6];
}

// adjoint: out += coeff * L_{e02}^T * h
inline void add_L02T(const float* h, float* out, float coeff, float s0, float s1) {
    float p = -s0 * s1;
    out[0] += coeff * h[5];
    out[5] += coeff * p * h[0];
    out[1] += coeff * (-s0) * h[3];
    out[3] += coeff * s1 * h[1];
    out[2] += coeff * (-1.f) * h[7];
    out[7] += coeff * (-p) * h[2];
    out[4] += coeff * s0 * h[6];
    out[6] += coeff * (-s1) * h[4];
}

struct Edge {
    int a, b;      // a attacks b
    float wx, wy;  // (ux, uy) * norm_weight
    float w;       // plain symmetric norm_weight (for real control)
};

static int build_edges(const Record& r, Edge* edges) {
    int deg[64]{};
    int ne = 0;
    for (int i = 0; i < r.n; ++i) {
        int a = r.src[i];
        uint64_t mask = r.targets[i];
        while (mask) {
            int b = __builtin_ctzll(mask);
            mask &= mask - 1;
            int dx = (b & 7) - (a & 7);
            int dy = (b >> 3) - (a >> 3);
            float inv = 1.f / std::sqrt(float(dx * dx + dy * dy));
            edges[ne++] = {a, b, dx * inv, dy * inv, 1.f};
            deg[a]++;
            deg[b]++;
        }
    }
    for (int k = 0; k < ne; ++k) {
        float w = 1.f / std::sqrt(float(deg[edges[k].a] * deg[edges[k].b]));
        edges[k].wx *= w;
        edges[k].wy *= w;
        edges[k].w = w;
    }
    return ne;
}

// Parameter layout (W = 8 * C):
//   base[13]       : learned piece material weights (0..12, init to 0 or mat skip)
//   bias[1]        : global bias
//   rights[4]      : castling rights
//   ep[8]          : en passant file
//   check[1]       : check flag
//   E_tok[13 * W]  : initial multivector embedding per token
//   E_pos[12 * W]  : rank(8) + mirrored file(4) position embedding added to h0
//   M[C * C]       : real channel mixer (commutes with Clifford multiplication!)
//   N[C * C]       : self-mixing real matrix on current h (optional damping/rotation)
//   dt[1]          : scalar step size (raw, soft-bounded in forward)
//   beta[1]        : source re-injection weight (fixed 0 in unitary mode)
//   W_out[13 * W]  : readout multivector inner product per token at each square
// Total params:
//   C=4  (W=32):  27 + 25*32 + 32 + 2 + 13*32 = 1,277
//   C=8  (W=64):  27 + 25*64 + 128 + 2 + 13*64 = 2,589
//   C=16 (W=128): 27 + 25*128 + 512 + 2 + 13*128 = 5,405
// (Note: we can also test larger C=32 (~12K)!)
inline int param_count(int C) {
    int W = 8 * C;
    return 27 + 13 * W + 12 * W + 2 * C * C + 2 + 13 * W;
}

struct Offsets {
    int base, bias, rights, ep, check, E_tok, E_pos, M, N, dt, beta, W_out, total;
    explicit Offsets(int C) {
        int W = 8 * C;
        int o = 0;
        base = o; o += 13;
        bias = o; o += 1;
        rights = o; o += 4;
        ep = o; o += 8;
        check = o; o += 1;
        E_tok = o; o += 13 * W;
        E_pos = o; o += 12 * W;
        M = o; o += C * C;
        N = o; o += C * C;
        dt = o; o += 1;
        beta = o; o += 1;
        W_out = o; o += 13 * W;
        total = o;
    }
};

// Apply D_move * src -> dst (dst zeroed inside).
static void apply_D(const Edge* edges, int ne, int C, int sig, const float* src, float* dst) {
    int W = 8 * C;
    std::memset(dst, 0, 64 * W * sizeof(float));
    if (sig == 5) return; // local control
    if (sig == 4) {
        // Real control: symmetric normalized graph adjacency on ALL W scalars
        for (int k = 0; k < ne; ++k) {
            const Edge& e = edges[k];
            const float* sa = src + e.a * W;
            const float* sb = src + e.b * W;
            float* da = dst + e.a * W;
            float* db = dst + e.b * W;
            float w = e.w;
            for (int c = 0; c < W; ++c) {
                db[c] += w * sa[c];
                da[c] += w * sb[c];
            }
        }
        return;
    }
    float s0, s1;
    get_metric(sig, s0, s1);
    for (int k = 0; k < ne; ++k) {
        const Edge& e = edges[k];
        const float* sa = src + e.a * W;
        const float* sb = src + e.b * W;
        float* da = dst + e.a * W;
        float* db = dst + e.b * W;
        for (int c = 0; c < C; ++c) {
            int o = c * 8;
            add_L01(sa + o, db + o, e.wx, s0, s1);
            add_L02(sa + o, db + o, e.wy, s0, s1);
            // Skew-symmetric backward edge (i <- j has -u)
            add_L01(sb + o, da + o, -e.wx, s0, s1);
            add_L02(sb + o, da + o, -e.wy, s0, s1);
        }
    }
}

// Adjoint: g_src += D_move^T * g_dst
static void apply_DT(const Edge* edges, int ne, int C, int sig, const float* g_dst, float* g_src) {
    int W = 8 * C;
    std::memset(g_src, 0, 64 * W * sizeof(float));
    if (sig == 5) return;
    if (sig == 4) {
        for (int k = 0; k < ne; ++k) {
            const Edge& e = edges[k];
            const float* ga = g_dst + e.a * W;
            const float* gb = g_dst + e.b * W;
            float* oa = g_src + e.a * W;
            float* ob = g_src + e.b * W;
            float w = e.w;
            for (int c = 0; c < W; ++c) {
                oa[c] += w * gb[c];
                ob[c] += w * ga[c];
            }
        }
        return;
    }
    float s0, s1;
    get_metric(sig, s0, s1);
    for (int k = 0; k < ne; ++k) {
        const Edge& e = edges[k];
        const float* ga = g_dst + e.a * W;
        const float* gb = g_dst + e.b * W;
        float* oa = g_src + e.a * W;
        float* ob = g_src + e.b * W;
        for (int c = 0; c < C; ++c) {
            int o = c * 8;
            add_L01T(gb + o, oa + o, e.wx, s0, s1);
            add_L02T(gb + o, oa + o, e.wy, s0, s1);
            add_L01T(ga + o, ob + o, -e.wx, s0, s1);
            add_L02T(ga + o, ob + o, -e.wy, s0, s1);
        }
    }
}

// Channel mix: dst[sq, cout, b] = sum_{cin} mat[cout, cin] * src[sq, cin, b] (add into dst)
static void add_cmix(const float* src, const float* mat, int C, float scale, float* dst) {
    int W = 8 * C;
    for (int sq = 0; sq < 64; ++sq) {
        const float* s = src + sq * W;
        float* d = dst + sq * W;
        for (int co = 0; co < C; ++co) {
            float* do_ = d + co * 8;
            for (int ci = 0; ci < C; ++ci) {
                float a = scale * mat[co * C + ci];
                const float* si = s + ci * 8;
                for (int b = 0; b < 8; ++b) do_[b] += a * si[b];
            }
        }
    }
}

// Adjoint of add_cmix: accumulates g_src, g_mat from g_dst
static void back_cmix(const float* src, const float* mat, const float* g_dst,
                      int C, float scale, float* g_src, float* g_mat) {
    int W = 8 * C;
    for (int sq = 0; sq < 64; ++sq) {
        const float* s = src + sq * W;
        const float* gd = g_dst + sq * W;
        float* gs = g_src + sq * W;
        for (int co = 0; co < C; ++co) {
            const float* gdo = gd + co * 8;
            for (int ci = 0; ci < C; ++ci) {
                float m = mat[co * C + ci];
                float a = scale * m;
                const float* si = s + ci * 8;
                float* gsi = gs + ci * 8;
                float acc = 0.f;
                for (int b = 0; b < 8; ++b) {
                    gsi[b] += a * gdo[b];
                    acc += gdo[b] * si[b];
                }
                g_mat[co * C + ci] += scale * acc;
            }
        }
    }
}

inline float sigmoid_d(double x) {
    if (x >= 0) {
        double e = std::exp(-x);
        return float(1.0 / (1.0 + e));
    }
    double e = std::exp(x);
    return float(e / (1.0 + e));
}

// mode:
//   0 = contractive radial squash per square: h_{t+1} = u / sqrt(1 + ||u||^2 / W),
//       u = h_t + dt * (D h_t) M + h_t * N + beta * h_0   (bounded fixed-point!)
//   1 = global energy-conserving propagator (beta=0): h_{t+1} = u * (||h_0|| / ||u||),
//       u = h_t + dt * (D h_t) M + h_t * N
//   2 = contractive damped: u = (1 - dt) * h_t + dt * ((D h_t) M + h_t * N) + beta * h_0, radial squash
// Note: when train_all=1, loss averages over loops 1..loops; when 0, loss at final loop only.
static double run_one(const Record& r, int C, int sig, int mode, int loops, int train_all,
                      const float* w, float* dw, float* out_preds, float* out_norms) {
    Offsets O(C);
    int W = 8 * C;
    constexpr int MAXL = 16;
    if (loops > MAXL) loops = MAXL;
    Edge edges[32 * 27];
    int ne = build_edges(r, edges);

    // Scratch buffers (stack/thread_local for max C=32 -> W=256 -> 64*256=16384 floats = 64KB)
    constexpr int MAXSZ = 64 * 256;
    static thread_local float H[MAXL + 1][MAXSZ];
    static thread_local float U[MAXL][MAXSZ];
    static thread_local float Dh[MAXL][MAXSZ];
    static thread_local float invs[MAXL][64];
    static thread_local float g_h[MAXSZ], g_u[MAXSZ], g_dh[MAXSZ], g_h0[MAXSZ], g_tmp[MAXSZ];
    static thread_local float g_dt_acc, g_beta_acc;

    double raw_dt = w[O.dt];
    float dt_val = float(0.45 / (1.0 + std::exp(-raw_dt)));
    float ddt_draw = dt_val * (1.f - dt_val / 0.45f);
    float beta_val = (mode == 1) ? 0.f : float(1.0 / (1.0 + std::exp(-double(w[O.beta]))));
    float dbeta_draw = (mode == 1) ? 0.f : (beta_val * (1.f - beta_val));

    // Encode h0
    float* h0 = H[0];
    std::memset(h0, 0, 64 * W * sizeof(float));
    double h0_nsq = 0.0;
    float base_lin = w[O.bias];
    for (int k = 0; k < 4; ++k) if (r.rights & (1 << k)) base_lin += w[O.rights + k];
    if (r.ep < 64) base_lin += w[O.ep + (r.ep & 7)];
    if (r.check) base_lin += w[O.check];
    for (int sq = 0; sq < 64; ++sq) {
        int t = r.token[sq];
        base_lin += w[O.base + t];
        const float* et = w + O.E_tok + t * W;
        int rk = sq >> 3;
        int fl = sq & 7;
        int mf = std::min(fl, 7 - fl);
        const float* er = w + O.E_pos + rk * W;
        const float* ef = w + O.E_pos + (8 + mf) * W;
        float* dst = h0 + sq * W;
        for (int c = 0; c < W; ++c) {
            float v = et[c] + er[c] + ef[c];
            dst[c] = v;
            h0_nsq += double(v) * double(v);
        }
    }
    float h0_norm = std::sqrt(float(h0_nsq) + 1e-8f);
    if (out_norms) out_norms[0] = h0_norm;

    // Forward loop
    const float* M = w + O.M;
    const float* N = w + O.N;
    float global_inv[MAXL]{};
    for (int l = 0; l < loops; ++l) {
        const float* cur = H[l];
        apply_D(edges, ne, C, sig, cur, Dh[l]);
        float* u = U[l];
        float keep = (mode == 2) ? (1.f - dt_val) : 1.f;
        for (int i = 0; i < 64 * W; ++i) u[i] = keep * cur[i] + beta_val * h0[i];
        add_cmix(Dh[l], M, C, dt_val, u);
        add_cmix(cur, N, C, dt_val, u);
        float* nxt = H[l + 1];
        if (mode == 1) {
            double nsq = 0.0;
            for (int i = 0; i < 64 * W; ++i) nsq += double(u[i]) * double(u[i]);
            float inv = h0_norm / std::sqrt(float(nsq) + 1e-8f);
            global_inv[l] = inv;
            for (int i = 0; i < 64 * W; ++i) nxt[i] = u[i] * inv;
            if (out_norms) out_norms[l + 1] = h0_norm;
        } else {
            double tot = 0.0;
            for (int sq = 0; sq < 64; ++sq) {
                const float* us = u + sq * W;
                float nsq = 0.f;
                for (int c = 0; c < W; ++c) nsq += us[c] * us[c];
                float inv = 1.f / std::sqrt(1.f + nsq / float(W));
                invs[l][sq] = inv;
                float* ns = nxt + sq * W;
                for (int c = 0; c < W; ++c) {
                    float v = us[c] * inv;
                    ns[c] = v;
                    tot += double(v) * double(v);
                }
            }
            if (out_norms) out_norms[l + 1] = std::sqrt(float(tot));
        }
    }

    // Readout per loop
    double target = 1.0 / (1.0 + std::exp(-double(r.cp) / 400.0));
    double loss = 0.0;
    float dloss_loop[MAXL]{};
    int start_l = train_all ? 0 : (loops - 1);
    float n_active = float(loops - start_l);
    for (int l = 0; l < loops; ++l) {
        const float* hl = H[l + 1];
        float z = base_lin;
        for (int sq = 0; sq < 64; ++sq) {
            int t = r.token[sq];
            const float* wo = w + O.W_out + t * W;
            const float* hs = hl + sq * W;
            for (int c = 0; c < W; ++c) z += wo[c] * hs[c];
        }
        if (out_preds) out_preds[l] = z;
        if (l >= start_l) {
            double az = std::abs(double(z));
            double bce = std::max(double(z), 0.0) - target * double(z) + std::log1p(std::exp(-az));
            loss += bce / n_active;
            double p = 1.0 / (1.0 + std::exp(-double(z)));
            dloss_loop[l] = float((p - target) / n_active);
        }
    }
    if (!dw) return loss;

    // Backward pass
    std::memset(g_h, 0, 64 * W * sizeof(float));
    std::memset(g_h0, 0, 64 * W * sizeof(float));
    g_dt_acc = 0.f;
    g_beta_acc = 0.f;
    float g_base = 0.f;
    for (int l = loops - 1; l >= 0; --l) {
        float dl = dloss_loop[l];
        if (dl != 0.f) {
            g_base += dl;
            const float* hl = H[l + 1];
            for (int sq = 0; sq < 64; ++sq) {
                int t = r.token[sq];
                const float* wo = w + O.W_out + t * W;
                float* gwo = dw + O.W_out + t * W;
                const float* hs = hl + sq * W;
                float* gh = g_h + sq * W;
                for (int c = 0; c < W; ++c) {
                    gh[c] += dl * wo[c];
                    gwo[c] += dl * hs[c];
                }
            }
        }
        // Back through normalization: H[l+1] = norm(U[l])
        const float* u = U[l];
        if (mode == 1) {
            float inv = global_inv[l];
            double dot_gu = 0.0;
            for (int i = 0; i < 64 * W; ++i) dot_gu += double(g_h[i]) * double(u[i]);
            float coef = float(dot_gu) * (inv * inv) / (h0_norm * h0_norm);
            for (int i = 0; i < 64 * W; ++i) g_u[i] = inv * (g_h[i] - u[i] * coef);
            // Gradient w.r.t. h0_norm
            float dh0n = float(dot_gu) * inv / h0_norm;
            for (int i = 0; i < 64 * W; ++i) g_h0[i] += dh0n * (h0[i] / h0_norm);
        } else {
            for (int sq = 0; sq < 64; ++sq) {
                const float* us = u + sq * W;
                const float* gh = g_h + sq * W;
                float* gu = g_u + sq * W;
                float inv = invs[l][sq];
                float dot = 0.f;
                for (int c = 0; c < W; ++c) dot += gh[c] * us[c];
                float coef = dot * (inv * inv) / float(W);
                for (int c = 0; c < W; ++c) gu[c] = inv * (gh[c] - us[c] * coef);
            }
        }
        // Back through u = keep*H[l] + beta*h0 + dt*cmix(Dh[l], M) + dt*cmix(H[l], N)
        std::memset(g_h, 0, 64 * W * sizeof(float));
        std::memset(g_dh, 0, 64 * W * sizeof(float));
        float keep = (mode == 2) ? (1.f - dt_val) : 1.f;
        for (int i = 0; i < 64 * W; ++i) {
            g_h[i] += keep * g_u[i];
            g_h0[i] += beta_val * g_u[i];
            g_beta_acc += g_u[i] * h0[i];
            if (mode == 2) g_dt_acc -= g_u[i] * H[l][i];
        }
        // Track dt grad from cmix terms: compute temp without scaling
        std::memset(g_tmp, 0, 64 * W * sizeof(float));
        add_cmix(Dh[l], M, C, 1.f, g_tmp);
        add_cmix(H[l], N, C, 1.f, g_tmp);
        for (int i = 0; i < 64 * W; ++i) g_dt_acc += g_u[i] * g_tmp[i];

        back_cmix(Dh[l], M, g_u, C, dt_val, g_dh, dw + O.M);
        back_cmix(H[l], N, g_u, C, dt_val, g_h, dw + O.N);
        apply_DT(edges, ne, C, sig, g_dh, g_tmp);
        for (int i = 0; i < 64 * W; ++i) g_h[i] += g_tmp[i];
    }
    dw[O.dt] += g_dt_acc * ddt_draw;
    dw[O.beta] += g_beta_acc * dbeta_draw;
    // Linear skip grads
    dw[O.bias] += g_base;
    for (int k = 0; k < 4; ++k) if (r.rights & (1 << k)) dw[O.rights + k] += g_base;
    if (r.ep < 64) dw[O.ep + (r.ep & 7)] += g_base;
    if (r.check) dw[O.check] += g_base;
    for (int sq = 0; sq < 64; ++sq) {
        int t = r.token[sq];
        dw[O.base + t] += g_base;
        const float* gh = g_h + sq * W;
        const float* gh0 = g_h0 + sq * W;
        float* ge = dw + O.E_tok + t * W;
        int rk = sq >> 3;
        int mf = std::min(sq & 7, 7 - (sq & 7));
        float* gr = dw + O.E_pos + rk * W;
        float* gf = dw + O.E_pos + (8 + mf) * W;
        for (int c = 0; c < W; ++c) {
            float g = gh[c] + gh0[c];
            ge[c] += g;
            gr[c] += g;
            gf[c] += g;
        }
    }
    return loss;
}

} // namespace

extern "C" int clifford_param_count(int C) {
    return param_count(C);
}

extern "C" double clifford_batch(const Record* data, const int* ids, int n,
                                 int C, int sig, int mode, int loops, int train_all,
                                 const float* w, float* dw, float* out_preds, float* out_norms) {
    int np = param_count(C);
    if (dw) std::memset(dw, 0, np * sizeof(float));
    double tot = 0.0;
    for (int i = 0; i < n; ++i) {
        float* pr = out_preds ? (out_preds + i * loops) : nullptr;
        float* nr = out_norms ? (out_norms + i * (loops + 1)) : nullptr;
        tot += run_one(data[ids[i]], C, sig, mode, loops, train_all, w, dw, pr, nr);
    }
    if (dw) {
        float inv = 1.f / float(n);
        for (int j = 0; j < np; ++j) dw[j] *= inv;
    }
    return tot / double(n);
}
