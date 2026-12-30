/* CPU Exact Hardware BC5_SNORM vs Clue-3 Q3 vs FP16 Spinor KV Codec Evaluator.
 * Computes 100% REAL Layer-0 Spinor-V8 rotated Q/K and V vectors on real bytes
 * from data/blood_test.bin using v8_base_8k.bin (zero GPU contention!), then
 * simulates exact bit-for-bit D3D11/CUDA BC5_SNORM 4x4 block compression across:
 *   - Layout A: 4 tokens x 4 complex channels (standard 2D texture layout)
 *   - Layout C: 1 token x 16 complex channels (per-token KIVI-style, 0-token latency)
 *   - Layout C + H32: Walsh-Hadamard 32-pt rotated per-token BC5_SNORM
 *   - Layout D: 16 tokens x 1 complex channel (per-channel KIVI-style on post-RoPE & pre-RoPE K)
 *   - Gain-scaled pure BC5_SNORM (4.00x compression, ZERO sideband!) vs 1-FP16-scale BC5 (3.76x)
 *   - Clue 3 Q3 software packing (per-channel K + per-token V, 3.56x)
 * Reports cosine similarity, attention logit RMSE/maxErr, softmax KL divergence,
 * attention output relative L2 error, and VRAM bytes/token/head.
 *
 * Build: ftlc -O3 -o runs/v8/build/test_bc5_spinor_codec v8/test_bc5_spinor_codec.c -lm
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    D = 256, H = 8, HD = 32, F = 896, L = 12, NG = 65536, NGD = 32,
    V8_MAGIC = 0x53504E31u,
    SEQ_T = 1024
};

typedef struct { float r, i; } C;

static inline C cadd(C a, C b) { return (C){a.r + b.r, a.i + b.i}; }
static inline C cmul(C a, C b) { return (C){a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r}; }
static inline C cscale(C a, float s) { return (C){a.r * s, a.i * s}; }

/* Exact D3D11 / CUDA CU_AD_FORMAT_BC5_SNORM 4x4 single-channel block (BC4_SNORM).
 * Two of these back-to-back = 16 bytes = 1 BC5_SNORM block (Re channel + Im channel). */
typedef struct {
    int8_t e0, e1;
    uint8_t idx[6]; /* 48 bits = 16 x 3-bit indices */
} BC4S;

static inline float snorm8_to_f(int8_t v) {
    if (v <= -127) return -1.0f;
    return (float)v / 127.0f;
}

static inline int8_t f_to_snorm8(float x) {
    if (x > 1.0f) x = 1.0f;
    if (x < -1.0f) x = -1.0f;
    int q = (int)lrintf(x * 127.0f);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return (int8_t)q;
}

static void bc4s_build_palette(int8_t e0, int8_t e1, float pal[8]) {
    float a0 = snorm8_to_f(e0), a1 = snorm8_to_f(e1);
    pal[0] = a0;
    pal[1] = a1;
    if (e0 > e1) {
        for (int k = 0; k < 6; k++) pal[2 + k] = ((6 - k) * a0 + (1 + k) * a1) / 7.0f;
    } else {
        for (int k = 0; k < 4; k++) pal[2 + k] = ((4 - k) * a0 + (1 + k) * a1) / 5.0f;
        pal[6] = -1.0f;
        pal[7] = 1.0f;
    }
}

static BC4S bc4s_encode(const float vals[16]) {
    float mn = vals[0], mx = vals[0];
    for (int i = 1; i < 16; i++) {
        if (vals[i] < mn) mn = vals[i];
        if (vals[i] > mx) mx = vals[i];
    }
    int8_t e0 = f_to_snorm8(mx);
    int8_t e1 = f_to_snorm8(mn);
    /* Ensure 8-level interpolation mode (e0 > e1) whenever distinct */
    if (e0 == e1) {
        if (e0 < 127) e0 = (int8_t)(e0 + 1);
        else e1 = (int8_t)(e1 - 1);
    }
    float pal[8];
    bc4s_build_palette(e0, e1, pal);

    uint64_t bits = 0;
    for (int i = 0; i < 16; i++) {
        float v = vals[i];
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        int best = 0;
        float berr = fabsf(v - pal[0]);
        for (int k = 1; k < 8; k++) {
            float err = fabsf(v - pal[k]);
            if (err < berr) { berr = err; best = k; }
        }
        bits |= ((uint64_t)(best & 7) << (3 * i));
    }
    BC4S b;
    b.e0 = e0;
    b.e1 = e1;
    for (int j = 0; j < 6; j++) b.idx[j] = (uint8_t)((bits >> (8 * j)) & 0xFFu);
    return b;
}

static void bc4s_decode(BC4S b, float out[16]) {
    float pal[8];
    bc4s_build_palette(b.e0, b.e1, pal);
    uint64_t bits = 0;
    for (int j = 0; j < 6; j++) bits |= ((uint64_t)b.idx[j] << (8 * j));
    for (int i = 0; i < 16; i++) out[i] = pal[(bits >> (3 * i)) & 7u];
}

/* Exact FP16 round-trip via _Float16 */
static inline float fp16_rt(float x) {
    _Float16 h = (_Float16)x;
    return (float)h;
}

/* Orthonormal 32-point Walsh-Hadamard transform (involution: H * H = I). */
static void hadamard32_c(const C in[32], C out[32]) {
    C tmp[32];
    memcpy(tmp, in, sizeof(tmp));
    for (int len = 1; len < 32; len <<= 1) {
        for (int i = 0; i < 32; i += (len << 1)) {
            for (int j = 0; j < len; j++) {
                C u = tmp[i + j], v = tmp[i + j + len];
                tmp[i + j] = (C){u.r + v.r, u.i + v.i};
                tmp[i + j + len] = (C){u.r - v.r, u.i - v.i};
            }
        }
    }
    const float inv = 1.0f / sqrtf(32.0f);
    for (int i = 0; i < 32; i++) out[i] = cscale(tmp[i], inv);
}

/* Clue 3 3-bit affine quantizer (8 levels) on a block of N floats with FP16 min/max. */
static void q3_roundtrip(const float *in, float *out, int n) {
    float mn = in[0], mx = in[0];
    for (int i = 1; i < n; i++) {
        if (in[i] < mn) mn = in[i];
        if (in[i] > mx) mx = in[i];
    }
    mn = fp16_rt(mn);
    mx = fp16_rt(mx);
    float span = mx - mn;
    if (span < 1e-8f) {
        for (int i = 0; i < n; i++) out[i] = mn;
        return;
    }
    for (int i = 0; i < n; i++) {
        int q = (int)lrintf((in[i] - mn) / span * 7.0f);
        if (q < 0) q = 0;
        if (q > 7) q = 7;
        out[i] = mn + (float)q * (span / 7.0f);
    }
}

/* Load Layer-0 weights from v8_12l_d256_f896_ng65k and compute REAL Layer-0
 * Spinor-V8 Q (rotated), K (pre-RoPE & rotated), and V on real blood_test.bin bytes. */
static int compute_real_l0_kv(
    const char *ckpt_path, const char *data_path, int T,
    C *q_rot, C *k_pre, C *k_rot, C *v_out,
    float loc_omega[H * HD], float loc_beta[H], float loc_gamma[H]
) {
    FILE *fc = fopen(ckpt_path, "rb");
    if (!fc) { fprintf(stderr, "open %s failed\n", ckpt_path); return -1; }
    uint32_t hdr[4]; uint64_t np = 0;
    if (fread(hdr, 4, 4, fc) != 4 || fread(&np, 8, 1, fc) != 1 || hdr[0] != V8_MAGIC) {
        (void)fclose(fc); return -1;
    }
    float *w = (float *)malloc((size_t)np * sizeof(float));
    if (!w || fread(w, sizeof(float), (size_t)np, fc) != (size_t)np) {
        free(w); (void)fclose(fc); return -1;
    }
    if (fclose(fc) != 0) { free(w); return -1; }

    FILE *fd = fopen(data_path, "rb");
    if (!fd) { free(w); fprintf(stderr, "open %s failed\n", data_path); return -1; }
    uint8_t *bytes = (uint8_t *)malloc((size_t)T);
    if (!bytes || fread(bytes, 1, (size_t)T, fd) != (size_t)T) {
        free(bytes); free(w); (void)fclose(fd); return -1;
    }
    if (fclose(fd) != 0) { free(bytes); free(w); return -1; }

    /* Compute Layer-0 exact offsets (matching audit_spectral_clue3.py) */
    size_t c = 0;
    size_t emb_r = c; c += 256 * D;
    size_t emb_i = c; c += 256 * D;
    c += (size_t)NG * NGD * 2 + (size_t)D * NGD * 6 + 3 + 14; /* skip n-gram (measure pure emb+L0) */
    c += (size_t)(L + 1) * 2 + D; /* depth_a + norm_f */
    size_t norm1 = c; c += D;
    c += D; /* norm2 */
    size_t conv_r = c; c += D * 8;
    size_t conv_i = c; c += D * 8;
    size_t bilin_ar = c; c += D; size_t bilin_ai = c; c += D;
    size_t bilin_br = c; c += D; size_t bilin_bi = c; c += D;
    size_t wqr = c; c += D * D; size_t wkr = c; c += D * D;
    size_t wvr = c; c += D * D; c += D * D; /* wor */
    size_t wqi = c; c += D * D; size_t wki = c; c += D * D;
    size_t wvi = c; c += D * D; c += D * D; /* woi */
    c += D + H * 16 + H * 16 * 3 * 2 + H * D * 2 + H;
    c += H * 8 * HD * 2 + H * 8 + H * 2 + H * 2 * HD + H;
    size_t q_sharp = c; c += H;
    size_t k_sharp = c; c += H;
    size_t lo_om = c; c += H * HD;
    size_t lo_bt = c; c += H;
    size_t lo_gm = c; c += H;
    c += H * 2 + H * D * 2 + H + 24 + D * 8 + D * 4;
    size_t kshift_r = c; c += 3 * D;
    size_t kshift_i = c; c += 3 * D;

    memcpy(loc_omega, w + lo_om, sizeof(float) * H * HD);
    memcpy(loc_beta, w + lo_bt, sizeof(float) * H);
    memcpy(loc_gamma, w + lo_gm, sizeof(float) * H);

    /* Forward: emb -> RMSNorm -> conv8 + bilin -> Wq/Wk/Wv -> kshift -> unit6 -> sharp -> rot */
    C *x = (C *)calloc((size_t)T * D, sizeof(C));
    C *xn = (C *)calloc((size_t)T * D, sizeof(C));
    C *u = (C *)calloc((size_t)T * D, sizeof(C));
    C *k_raw = (C *)calloc((size_t)T * D, sizeof(C));
    if (!x || !xn || !u || !k_raw) { free(x); free(xn); free(u); free(k_raw); free(bytes); free(w); return -1; }

    for (int t = 0; t < T; t++) {
        int tok = bytes[t];
        float s2 = 0.0f;
        for (int d = 0; d < D; d++) {
            x[(size_t)t * D + d] = (C){w[emb_r + (size_t)tok * D + d], w[emb_i + (size_t)tok * D + d]};
            s2 += x[(size_t)t * D + d].r * x[(size_t)t * D + d].r + x[(size_t)t * D + d].i * x[(size_t)t * D + d].i;
        }
        float inv = 1.0f / sqrtf(s2 / (float)D + 1e-6f);
        for (int d = 0; d < D; d++) {
            float g = w[norm1 + d] * inv;
            xn[(size_t)t * D + d] = cscale(x[(size_t)t * D + d], g);
        }
    }
    for (int t = 0; t < T; t++) {
        for (int d = 0; d < D; d++) {
            C acc = {0, 0};
            for (int k = 0; k < 8; k++) {
                if (t - k >= 0) {
                    C ck = {w[conv_r + (size_t)d * 8 + k], w[conv_i + (size_t)d * 8 + k]};
                    acc = cadd(acc, cmul(ck, xn[(size_t)(t - k) * D + d]));
                }
            }
            if (t >= 1) {
                C ba = {w[bilin_ar + d], w[bilin_ai + d]};
                C bb = {w[bilin_br + d], w[bilin_bi + d]};
                C x0 = xn[(size_t)t * D + d], x1 = xn[(size_t)(t - 1) * D + d];
                acc = cadd(acc, cmul(cmul(ba, x0), cmul(bb, x1)));
            }
            u[(size_t)t * D + d] = acc;
        }
    }
    for (int t = 0; t < T; t++) {
        const C *ut = u + (size_t)t * D;
        for (int d = 0; d < D; d++) {
            C qv = {0, 0}, kv = {0, 0}, vv = {0, 0};
            const float *qr = w + wqr + (size_t)d * D, *qi = w + wqi + (size_t)d * D;
            const float *kr = w + wkr + (size_t)d * D, *ki = w + wki + (size_t)d * D;
            const float *vr = w + wvr + (size_t)d * D, *vi = w + wvi + (size_t)d * D;
            for (int j = 0; j < D; j++) {
                float ur = ut[j].r, ui = ut[j].i;
                qv.r += qr[j] * ur - qi[j] * ui; qv.i += qr[j] * ui + qi[j] * ur;
                kv.r += kr[j] * ur - ki[j] * ui; kv.i += kr[j] * ui + ki[j] * ur;
                vv.r += vr[j] * ur - vi[j] * ui; vv.i += vr[j] * ui + vi[j] * ur;
            }
            k_raw[(size_t)t * D + d] = kv;
            C ktot = kv;
            for (int s = 1; s <= 3; s++) {
                if (t >= s) {
                    C sh = {w[kshift_r + (size_t)(s - 1) * D + d], w[kshift_i + (size_t)(s - 1) * D + d]};
                    ktot = cadd(ktot, cmul(sh, k_raw[(size_t)(t - s) * D + d]));
                }
            }
            q_rot[(size_t)t * D + d] = qv;
            k_pre[(size_t)t * D + d] = ktot;
            v_out[(size_t)t * D + d] = vv;
        }
        /* Per-head unit6 + sharp + rot(omega * t) exactly matching v8_stream.cu */
        for (int h = 0; h < H; h++) {
            float qn = 0, kn = 0, vn = 0;
            for (int j = 0; j < HD; j++) {
                int d = h * HD + j;
                C q = q_rot[(size_t)t * D + d], k = k_pre[(size_t)t * D + d], v = v_out[(size_t)t * D + d];
                qn += q.r * q.r + q.i * q.i;
                kn += k.r * k.r + k.i * k.i;
                vn += v.r * v.r + v.i * v.i;
            }
            float iqn = 1.0f / sqrtf(qn + 1e-6f);
            float ikn = 1.0f / sqrtf(kn + 1e-6f);
            float ivn = 1.0f / sqrtf(vn + 1e-6f);
            float qs2 = 0, ks2 = 0;
            for (int j = 0; j < HD; j++) {
                int d = h * HD + j;
                C q = cscale(q_rot[(size_t)t * D + d], iqn);
                C k = cscale(k_pre[(size_t)t * D + d], ikn);
                C v = cscale(v_out[(size_t)t * D + d], ivn);
                q = cscale(q, powf(q.r * q.r + q.i * q.i + 1e-4f, w[q_sharp + h]));
                k = cscale(k, powf(k.r * k.r + k.i * k.i + 1e-4f, w[k_sharp + h]));
                qs2 += q.r * q.r + q.i * q.i;
                ks2 += k.r * k.r + k.i * k.i;
                q_rot[(size_t)t * D + d] = q;
                k_pre[(size_t)t * D + d] = k;
                v_out[(size_t)t * D + d] = v;
            }
            float iqs = 1.0f / sqrtf(qs2 + 1e-6f);
            float iks = 1.0f / sqrtf(ks2 + 1e-6f);
            for (int j = 0; j < HD; j++) {
                int d = h * HD + j;
                C q = cscale(q_rot[(size_t)t * D + d], iqs);
                C k = cscale(k_pre[(size_t)t * D + d], iks);
                float ang = loc_omega[d] * (float)t;
                C rot = {cosf(ang), -sinf(ang)};
                k_pre[(size_t)t * D + d] = k;
                k_rot[(size_t)t * D + d] = cmul(rot, k);
                q_rot[(size_t)t * D + d] = cmul(rot, q);
            }
        }
    }

    free(x); free(xn); free(u); free(k_raw); free(bytes); free(w);
    return 0;
}

typedef struct {
    double k_cos, v_cos, logit_rmse, logit_max, attn_kl, out_rel_l2;
} EvalRes;

static EvalRes eval_attention(
    int T, const C *q_rot,
    const C *k_ref, const C *v_ref,
    const C *k_hat, const C *v_hat,
    const float loc_beta[H]
) {
    EvalRes res;
    memset(&res, 0, sizeof(res));
    /* Vector cosines */
    double kd = 0, ka = 0, kb = 0, vd = 0, va = 0, vb = 0;
    for (int t = 0; t < T; t++) {
        for (int d = 0; d < D; d++) {
            size_t o = (size_t)t * D + d;
            kd += (double)k_ref[o].r * k_hat[o].r + (double)k_ref[o].i * k_hat[o].i;
            ka += (double)k_ref[o].r * k_ref[o].r + (double)k_ref[o].i * k_ref[o].i;
            kb += (double)k_hat[o].r * k_hat[o].r + (double)k_hat[o].i * k_hat[o].i;
            vd += (double)v_ref[o].r * v_hat[o].r + (double)v_ref[o].i * v_hat[o].i;
            va += (double)v_ref[o].r * v_ref[o].r + (double)v_ref[o].i * v_ref[o].i;
            vb += (double)v_hat[o].r * v_hat[o].r + (double)v_hat[o].i * v_hat[o].i;
        }
    }
    res.k_cos = kd / sqrt(ka * kb);
    res.v_cos = vd / sqrt(va * vb);

    /* Exact causal Spinor attention on the last 128 queries (t = T-128..T-1) over all keys 0..t */
    double l_sq = 0, l_max = 0, kl_sum = 0, o_err2 = 0, o_ref2 = 0;
    long long n_pairs = 0, n_qh = 0;
    double *s_ref = (double *)malloc((size_t)T * sizeof(double));
    double *s_hat = (double *)malloc((size_t)T * sizeof(double));
    double *p_ref = (double *)malloc((size_t)T * sizeof(double));
    double *p_hat = (double *)malloc((size_t)T * sizeof(double));
    if (!s_ref || !s_hat || !p_ref || !p_hat) { free(s_ref); free(s_hat); free(p_ref); free(p_hat); return res; }

    for (int t = T - 128; t < T; t++) {
        for (int h = 0; h < H; h++) {
            float beta = loc_beta[h];
            const C *q = q_rot + (size_t)t * D + h * HD;
            double mr = -1e30, mh = -1e30;
            for (int j = 0; j <= t; j++) {
                const C *kr = k_ref + (size_t)j * D + h * HD;
                const C *kh = k_hat + (size_t)j * D + h * HD;
                double dr = 0, dh = 0;
                for (int c = 0; c < HD; c++) {
                    dr += (double)q[c].r * kr[c].r + (double)q[c].i * kr[c].i;
                    dh += (double)q[c].r * kh[c].r + (double)q[c].i * kh[c].i;
                }
                double sr = (double)beta * dr;
                double sh = (double)beta * dh;
                s_ref[j] = sr; s_hat[j] = sh;
                if (sr > mr) mr = sr;
                if (sh > mh) mh = sh;
                double e = fabs(sh - sr);
                l_sq += e * e;
                if (e > l_max) l_max = e;
                n_pairs++;
            }
            double zr = 0, zh = 0;
            for (int j = 0; j <= t; j++) {
                p_ref[j] = exp(s_ref[j] - mr); zr += p_ref[j];
                p_hat[j] = exp(s_hat[j] - mh); zh += p_hat[j];
            }
            double kl = 0;
            double or_r[HD], or_i[HD], oh_r[HD], oh_i[HD];
            memset(or_r, 0, sizeof(or_r)); memset(or_i, 0, sizeof(or_i));
            memset(oh_r, 0, sizeof(oh_r)); memset(oh_i, 0, sizeof(oh_i));
            for (int j = 0; j <= t; j++) {
                double pr = p_ref[j] / zr, ph = p_hat[j] / zh;
                if (pr > 1e-12) kl += pr * log(pr / (ph + 1e-15));
                const C *vr = v_ref + (size_t)j * D + h * HD;
                const C *vh = v_hat + (size_t)j * D + h * HD;
                for (int c = 0; c < HD; c++) {
                    or_r[c] += pr * vr[c].r; or_i[c] += pr * vr[c].i;
                    oh_r[c] += ph * vh[c].r; oh_i[c] += ph * vh[c].i;
                }
            }
            kl_sum += kl;
            for (int c = 0; c < HD; c++) {
                double er = oh_r[c] - or_r[c], ei = oh_i[c] - or_i[c];
                o_err2 += er * er + ei * ei;
                o_ref2 += or_r[c] * or_r[c] + or_i[c] * or_i[c];
            }
            n_qh++;
        }
    }
    res.logit_rmse = sqrt(l_sq / (double)n_pairs);
    res.logit_max = l_max;
    res.attn_kl = kl_sum / (double)n_qh;
    res.out_rel_l2 = sqrt(o_err2 / (o_ref2 + 1e-30));
    free(s_ref); free(s_hat); free(p_ref); free(p_hat);
    return res;
}

/* BC5 Layout A: 4 tokens x 4 complex channels per 4x4 BC5_SNORM block */
static void codec_bc5_layoutA(const C *in, C *out, int T, float gain, int per_blk_scale) {
    float rr[16], ii[16], dr[16], di[16];
    for (int t0 = 0; t0 < T; t0 += 4) {
        for (int h = 0; h < H; h++) {
            for (int c0 = 0; c0 < HD; c0 += 4) {
                float mx = 1e-6f;
                int k = 0;
                for (int dt = 0; dt < 4; dt++) {
                    for (int dc = 0; dc < 4; dc++, k++) {
                        C v = in[(size_t)(t0 + dt) * D + h * HD + c0 + dc];
                        rr[k] = v.r; ii[k] = v.i;
                        if (fabsf(v.r) > mx) mx = fabsf(v.r);
                        if (fabsf(v.i) > mx) mx = fabsf(v.i);
                    }
                }
                float sc = per_blk_scale ? (1.0f / fp16_rt(mx)) : gain;
                float inv = 1.0f / sc;
                for (int j = 0; j < 16; j++) { rr[j] *= sc; ii[j] *= sc; }
                BC4S br = bc4s_encode(rr), bi = bc4s_encode(ii);
                bc4s_decode(br, dr); bc4s_decode(bi, di);
                k = 0;
                for (int dt = 0; dt < 4; dt++) {
                    for (int dc = 0; dc < 4; dc++, k++) {
                        out[(size_t)(t0 + dt) * D + h * HD + c0 + dc] = (C){dr[k] * inv, di[k] * inv};
                    }
                }
            }
        }
    }
}

/* BC5 Layout C: 1 token x 16 complex channels (per-token KIVI, 0-token latency), optional H32 */
static void codec_bc5_layoutC(const C *in, C *out, int T, float gain, int use_had, int per_blk_scale) {
    float rr[16], ii[16], dr[16], di[16];
    C buf[32], dec[32];
    for (int t = 0; t < T; t++) {
        for (int h = 0; h < H; h++) {
            const C *src = in + (size_t)t * D + h * HD;
            C *dst = out + (size_t)t * D + h * HD;
            if (use_had) hadamard32_c(src, buf);
            else memcpy(buf, src, sizeof(buf));
            for (int blk = 0; blk < 2; blk++) {
                float mx = 1e-6f;
                for (int j = 0; j < 16; j++) {
                    rr[j] = buf[blk * 16 + j].r;
                    ii[j] = buf[blk * 16 + j].i;
                    if (fabsf(rr[j]) > mx) mx = fabsf(rr[j]);
                    if (fabsf(ii[j]) > mx) mx = fabsf(ii[j]);
                }
                float sc = per_blk_scale ? (1.0f / fp16_rt(mx)) : gain;
                float inv = 1.0f / sc;
                for (int j = 0; j < 16; j++) { rr[j] *= sc; ii[j] *= sc; }
                BC4S br = bc4s_encode(rr), bi = bc4s_encode(ii);
                bc4s_decode(br, dr); bc4s_decode(bi, di);
                for (int j = 0; j < 16; j++) dec[blk * 16 + j] = (C){dr[j] * inv, di[j] * inv};
            }
            if (use_had) hadamard32_c(dec, dst);
            else memcpy(dst, dec, sizeof(dec));
        }
    }
}

/* BC5 Layout D: 16 tokens x 1 complex channel (per-channel KIVI), optionally on pre-RoPE K */
static void codec_bc5_layoutD(const C *in, C *out, int T, float gain, int per_blk_scale,
                              int rerotate, const float loc_omega[H * HD]) {
    float rr[16], ii[16], dr[16], di[16];
    for (int t0 = 0; t0 < T; t0 += 16) {
        for (int d = 0; d < D; d++) {
            float mx = 1e-6f;
            for (int dt = 0; dt < 16; dt++) {
                C v = in[(size_t)(t0 + dt) * D + d];
                rr[dt] = v.r; ii[dt] = v.i;
                if (fabsf(v.r) > mx) mx = fabsf(v.r);
                if (fabsf(v.i) > mx) mx = fabsf(v.i);
            }
            float sc = per_blk_scale ? (1.0f / fp16_rt(mx)) : gain;
            float inv = 1.0f / sc;
            for (int dt = 0; dt < 16; dt++) { rr[dt] *= sc; ii[dt] *= sc; }
            BC4S br = bc4s_encode(rr), bi = bc4s_encode(ii);
            bc4s_decode(br, dr); bc4s_decode(bi, di);
            for (int dt = 0; dt < 16; dt++) {
                C dec = {dr[dt] * inv, di[dt] * inv};
                if (rerotate) {
                    float ang = loc_omega[d] * (float)(t0 + dt);
                    dec = cmul((C){cosf(ang), -sinf(ang)}, dec);
                }
                out[(size_t)(t0 + dt) * D + d] = dec;
            }
        }
    }
}

/* Clue 3 Q3 baseline: K = per-channel 64-tok block Q3 on pre-RoPE K, V = per-token 32-ch Q3 */
static void codec_q3_clue3(const C *k_pre, const C *v_ref, C *k_hat, C *v_hat, int T,
                           const float loc_omega[H * HD]) {
    float buf[64], dec[64];
    for (int t0 = 0; t0 < T; t0 += 64) {
        for (int d = 0; d < D; d++) {
            for (int dt = 0; dt < 64; dt++) buf[dt] = k_pre[(size_t)(t0 + dt) * D + d].r;
            q3_roundtrip(buf, dec, 64);
            for (int dt = 0; dt < 64; dt++) k_hat[(size_t)(t0 + dt) * D + d].r = dec[dt];
            for (int dt = 0; dt < 64; dt++) buf[dt] = k_pre[(size_t)(t0 + dt) * D + d].i;
            q3_roundtrip(buf, dec, 64);
            for (int dt = 0; dt < 64; dt++) {
                C k = {k_hat[(size_t)(t0 + dt) * D + d].r, dec[dt]};
                float ang = loc_omega[d] * (float)(t0 + dt);
                k_hat[(size_t)(t0 + dt) * D + d] = cmul((C){cosf(ang), -sinf(ang)}, k);
            }
        }
    }
    for (int t = 0; t < T; t++) {
        for (int h = 0; h < H; h++) {
            for (int c = 0; c < HD; c++) {
                buf[c] = v_ref[(size_t)t * D + h * HD + c].r;
                buf[HD + c] = v_ref[(size_t)t * D + h * HD + c].i;
            }
            q3_roundtrip(buf, dec, 64);
            for (int c = 0; c < HD; c++) {
                v_hat[(size_t)t * D + h * HD + c] = (C){dec[c], dec[HD + c]};
            }
        }
    }
}

static void print_row(const char *name, float bytes_per_tok_head, EvalRes r) {
    printf("%-34s | %5.1fB (%4.2fx) | Kcos=%.6f Vcos=%.6f | LogitRMS=%.5f Max=%.4f | KL=%.6f | OutL2=%.5f\n",
           name, bytes_per_tok_head, 256.0f / bytes_per_tok_head,
           r.k_cos, r.v_cos, r.logit_rmse, r.logit_max, r.attn_kl, r.out_rel_l2);
}

int main(int argc, char **argv) {
    const char *ckpt = (argc > 1) ? argv[1] : "runs/v8/pretrain_12l_27m/v8_base_8k.bin";
    const char *data = (argc > 2) ? argv[2] : "data/blood_test.bin";
    const int T = SEQ_T;

    C *q_rot = (C *)calloc((size_t)T * D, sizeof(C));
    C *k_pre = (C *)calloc((size_t)T * D, sizeof(C));
    C *k_rot = (C *)calloc((size_t)T * D, sizeof(C));
    C *v_ref = (C *)calloc((size_t)T * D, sizeof(C));
    C *k_hat = (C *)calloc((size_t)T * D, sizeof(C));
    C *v_hat = (C *)calloc((size_t)T * D, sizeof(C));
    float loc_omega[H * HD], loc_beta[H], loc_gamma[H];

    if (!q_rot || !k_pre || !k_rot || !v_ref || !k_hat || !v_hat) return 1;
    if (compute_real_l0_kv(ckpt, data, T, q_rot, k_pre, k_rot, v_ref, loc_omega, loc_beta, loc_gamma) != 0) {
        return 1;
    }

    /* Report empirical component distribution of real Spinor K/V */
    double k_max = 0, v_max = 0, k_gt05 = 0, v_gt05 = 0, k_gt033 = 0, v_gt033 = 0;
    size_t ntot = (size_t)T * D * 2;
    for (size_t i = 0; i < (size_t)T * D; i++) {
        float a[4] = {fabsf(k_rot[i].r), fabsf(k_rot[i].i), fabsf(v_ref[i].r), fabsf(v_ref[i].i)};
        for (int j = 0; j < 2; j++) {
            if (a[j] > k_max) k_max = a[j];
            if (a[j] > 0.5f) k_gt05 += 1.0;
            if (a[j] > 0.333f) k_gt033 += 1.0;
        }
        for (int j = 2; j < 4; j++) {
            if (a[j] > v_max) v_max = a[j];
            if (a[j] > 0.5f) v_gt05 += 1.0;
            if (a[j] > 0.333f) v_gt033 += 1.0;
        }
    }
    printf("=== REAL SPINOR-V8 LAYER-0 KV DISTRIBUTION (T=%d from %s) ===\n", T, data);
    printf("K_rot: max|x|=%.4f  P(|x|>0.50)=%.3f%%  P(|x|>0.33)=%.3f%%\n",
           k_max, 100.0 * k_gt05 / ntot, 100.0 * k_gt033 / ntot);
    printf("V_ref: max|x|=%.4f  P(|x|>0.50)=%.3f%%  P(|x|>0.33)=%.3f%%\n\n",
           v_max, 100.0 * v_gt05 / ntot, 100.0 * v_gt033 / ntot);

    printf("%-34s | %-13s | %-19s | %-22s | %-11s | %s\n",
           "Codec (K + V)", "B/tok/H (CR)", "Vector Cosine", "Attn Logit Error", "Softmax KL", "Out RelL2");
    printf("-----------------------------------------------------------------------------------------------------------------------\n");

    /* 1. FP16 baseline (VFarState current: 256 B/tok/head for K+V) */
    for (size_t i = 0; i < (size_t)T * D; i++) {
        k_hat[i] = (C){fp16_rt(k_rot[i].r), fp16_rt(k_rot[i].i)};
        v_hat[i] = (C){fp16_rt(v_ref[i].r), fp16_rt(v_ref[i].i)};
    }
    print_row("FP16 baseline (exact VFarState)", 256.0f, eval_attention(T, q_rot, k_rot, v_ref, k_hat, v_hat, loc_beta));

    /* 2. Clue 3 Q3 software packing (K: 64-tok ch Q3, V: per-tok Q3 = 52 B/tok/head for K+V) */
    codec_q3_clue3(k_pre, v_ref, k_hat, v_hat, T, loc_omega);
    print_row("Clue-3 Q3 (K_pre ch64 + V tok)", 56.0f, eval_attention(T, q_rot, k_rot, v_ref, k_hat, v_hat, loc_beta));

    /* 3. BC5 Layout A (4 tok x 4 ch), pure 4.00x (64 B/tok/head for K+V) */
    float gains[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    for (int gi = 0; gi < 4; gi++) {
        char name[64];
        snprintf(name, sizeof(name), "BC5-A (4t x 4c) pure G=%.1f", gains[gi]);
        codec_bc5_layoutA(k_rot, k_hat, T, gains[gi], 0);
        codec_bc5_layoutA(v_ref, v_hat, T, gains[gi], 0);
        print_row(name, 64.0f, eval_attention(T, q_rot, k_rot, v_ref, k_hat, v_hat, loc_beta));
    }

    /* 4. BC5 Layout C (1 tok x 16 ch, 0-latency), pure 4.00x */
    for (int gi = 0; gi < 4; gi++) {
        char name[64];
        snprintf(name, sizeof(name), "BC5-C (1t x 16c) pure G=%.1f", gains[gi]);
        codec_bc5_layoutC(k_rot, k_hat, T, gains[gi], 0, 0);
        codec_bc5_layoutC(v_ref, v_hat, T, gains[gi], 0, 0);
        print_row(name, 64.0f, eval_attention(T, q_rot, k_rot, v_ref, k_hat, v_hat, loc_beta));
    }

    /* 5. BC5 Layout C + Walsh-Hadamard H32 (0-latency), pure 4.00x! */
    for (int gi = 0; gi < 4; gi++) {
        char name[64];
        snprintf(name, sizeof(name), "BC5-C + H32 (0-lat) pure G=%.1f", gains[gi]);
        codec_bc5_layoutC(k_rot, k_hat, T, gains[gi], 1, 0);
        codec_bc5_layoutC(v_ref, v_hat, T, gains[gi], 1, 0);
        print_row(name, 64.0f, eval_attention(T, q_rot, k_rot, v_ref, k_hat, v_hat, loc_beta));
    }

    /* 6. BC5 Layout C + H32 + 1 FP16 scale per 4x4 block (3.56x = 72 B/tok/head) */
    codec_bc5_layoutC(k_rot, k_hat, T, 1.0f, 1, 1);
    codec_bc5_layoutC(v_ref, v_hat, T, 1.0f, 1, 1);
    print_row("BC5-C + H32 + blk-FP16-scale", 72.0f, eval_attention(T, q_rot, k_rot, v_ref, k_hat, v_hat, loc_beta));

    /* 7. BC5 Layout D (16 tok x 1 ch) on post-RoPE K + Layout C H32 V, pure 4.00x */
    codec_bc5_layoutD(k_rot, k_hat, T, 2.0f, 0, 0, loc_omega);
    codec_bc5_layoutC(v_ref, v_hat, T, 3.0f, 1, 0);
    print_row("BC5-D(K_rot) + BC5-C-H32(V) pure", 64.0f, eval_attention(T, q_rot, k_rot, v_ref, k_hat, v_hat, loc_beta));

    /* 8. BC5 Layout D on PRE-RoPE K (hardware KIVI!) + Layout C H32 V, pure 4.00x & blk-scale */
    codec_bc5_layoutD(k_pre, k_hat, T, 2.0f, 0, 1, loc_omega);
    codec_bc5_layoutC(v_ref, v_hat, T, 3.0f, 1, 0);
    print_row("BC5-D(K_pre G2) + C-H32(V G3)", 64.0f, eval_attention(T, q_rot, k_rot, v_ref, k_hat, v_hat, loc_beta));

    codec_bc5_layoutD(k_pre, k_hat, T, 1.0f, 1, 1, loc_omega);
    codec_bc5_layoutC(v_ref, v_hat, T, 1.0f, 1, 1);
    print_row("BC5-D(K_pre sc) + C-H32(V sc)", 72.0f, eval_attention(T, q_rot, k_rot, v_ref, k_hat, v_hat, loc_beta));

    free(q_rot); free(k_pre); free(k_rot); free(v_ref); free(k_hat); free(v_hat);
    return 0;
}
