// Direction 3: Repo-scale (32 KB - 1 MB) FP16 Complex Spinor RLS saturation,
// Prior-Anchored Forgetting (exact A0-aware wb_shrink), and Cold Repo Shard
// Transfer + Live Trust Gating (nll_bma & stein_pool) benchmark.
// Compile from microllm/:
//   clang -std=c11 -O3 -march=native -fno-math-errno -Wall -Wextra -Werror \
//     -Wno-unused-parameter -Wno-unused-function -pthread -Iruns/v6/build \
//     v7/repo_streams.c -lcrypto -ldl -lm -o runs/v6/build/repo_streams
#include "../v6/shared.h"
#include "../fast/v6_engine.h"
#include "../fast/v6_shard.h"
#include "../v6/woodbury_merge.h"
#include <pthread.h>

enum { MAX_DOCS = 512, SHRINK_STRIDE = 256, LOGIT_CHUNK = 4096 };

typedef struct {
    const uint8_t *p;
    size_t len;
    char pkg[64];
} DocRec;

static void extract_pkg(const uint8_t *p, size_t len, char out[64]) {
    size_t n = len < 256 ? len : 256;
    const char *s = (const char *)p;
    for (size_t i = 0; i + 10 < n; i++) {
        if (!memcmp(s + i, "namespace ", 10) && (i == 0 || s[i - 1] == '\n')) {
            size_t j = i + 10, k = 0;
            while (j < n && k < 62 && s[j] != '\n' && s[j] != '\r' && s[j] != ' ' && s[j] != ';')
                out[k++] = s[j++];
            out[k] = 0;
            if (k > 0) return;
        }
    }
    strcpy(out, "_none_");
}

static int parse_all_docs(ByteData d, DocRec *out, int cap) {
    int n = 0;
    for (size_t off = 0; off < d.len && n < cap; ) {
        size_t end = off;
        while (end < d.len && d.data[end] != 0) end++;
        if (end > off) {
            out[n].p = d.data + off;
            out[n].len = end - off;
            extract_pkg(out[n].p, out[n].len, out[n].pkg);
            n++;
        }
        off = end + 1;
    }
    return n;
}

static int cmp_doc_len_desc(const void *a, const void *b) {
    size_t la = ((const DocRec *)a)->len, lb = ((const DocRec *)b)->len;
    return (la < lb) - (la > lb);
}

static int cmp_doc_pkg_len(const void *a, const void *b) {
    const DocRec *x = (const DocRec *)a, *y = (const DocRec *)b;
    int c = strcmp(x->pkg, y->pkg);
    if (c != 0) return c;
    return (x->len < y->len) - (x->len > y->len);
}

// Extract streaming backbone (psi, unit-norm key) via VEngine in 16-byte chunks.
// Input length n_bytes must be a multiple of 16; predicts bytes[1..n_bytes].
static void extract_stream(VEngine *e, const uint8_t *bytes, int n_bytes,
                           VC *psi_out, VC *key_out) {
    assert(n_bytes > 0 && (n_bytes % VT) == 0);
    vreset(e, 0);
    int tok[VT];
    int nch = n_bytes / VT;
    for (int c = 0; c < nch; c++) {
        for (int i = 0; i < VT; i++) tok[i] = bytes[c * VT + i];
        vrun(e, tok, VT, NULL, NULL);
        vout(e, psi_out + (size_t)c * VT * VD, VB(e, psi), VT * VD * sizeof(VC));
        int slot = (c * VT) & 63;
        vout(e, key_out + (size_t)c * VT * VD,
             VS_PTR(e, key) + (size_t)slot * VD * sizeof(VC), VT * VD * sizeof(VC));
    }
}

// Exact SPD projection fallback: only invoked if FP16 rounding pushed an
// eigenvalue of P <= 0 (never triggers when P is already strictly SPD).
static int wb_is_spd(const WbMat *H) {
    WbMat L; memset(&L, 0, sizeof L);
    for (int i = 0; i < 32; i++) {
        for (int j = 0; j <= i; j++) {
            WbC64 s = H->a[i][j];
            for (int k = 0; k < j; k++) s = wbc_sub(s, wbc_mul(L.a[i][k], wbc_conj(L.a[j][k])));
            if (i == j) {
                if (!isfinite(s.r) || s.r <= 1e-18) return 0;
                L.a[i][i] = (WbC64){sqrt(s.r), 0.0};
            } else {
                L.a[i][j] = wbc_scale(s, 1.0 / L.a[j][j].r);
            }
        }
    }
    return 1;
}

static void wb_ensure_spd(WbMat *P, double min_floor, double max_cap) {
    wb_hermitize(P);
    if (wb_is_spd(P)) return;
    double jit = min_floor;
    for (int it = 0; it < 16; it++) {
        WbMat T = *P;
        for (int i = 0; i < 32; i++) {
            if (T.a[i][i].r < min_floor) T.a[i][i].r = min_floor;
            T.a[i][i].r += jit;
            if (T.a[i][i].r > max_cap) T.a[i][i].r = max_cap;
        }
        if (wb_is_spd(&T)) { *P = T; return; }
        jit *= 2.0;
    }
    memset(P, 0, sizeof *P);
    for (int i = 0; i < 32; i++) P->a[i][i] = (WbC64){max_cap, 0.0};
}

// Exact prior-anchored shrinkage on a single head in FP64:
//   P_w^{-1} = w * G + lam * I,   A_w P_w^{-1} = w * B + lam * A0.
static void head_shrink_fp64(WbMat *P, WbMat *A, double w, double lam, const WbMat *A0) {
    if (w >= 1.0 - 1e-15) return;
    wb_ensure_spd(P, 1e-5, 1.0 / lam);
    if (w <= 1e-15) {
        double il = 1.0 / lam;
        memset(P, 0, sizeof *P);
        for (int i = 0; i < 32; i++) P->a[i][i] = (WbC64){il, 0.0};
        if (A0) *A = *A0; else memset(A, 0, sizeof *A);
        return;
    }
    WbMat Q, Qinv_P, diff, tmp, rhs;
    double c = (1.0 - w) * lam;
    for (int i = 0; i < 32; i++)
        for (int j = 0; j < 32; j++) {
            WbC64 q = wbc_scale(P->a[i][j], c);
            if (i == j) q.r += w;
            Q.a[i][j] = q;
        }
    wb_hermitize(&Q);
    if (!wb_chol_solve(&Q, P, &Qinv_P)) {
        if (!wb_solve(&Q, P, &Qinv_P)) return;
    }
    wb_ensure_spd(&Qinv_P, 1e-5, 1.0 / lam);
    // A_w = A0 + w * (A - A0) * Q^{-1} = A0 + w * (Q^{-H} (A - A0)^H)^H
    for (int i = 0; i < 32; i++)
        for (int j = 0; j < 32; j++) {
            WbC64 d = A0 ? wbc_sub(A->a[i][j], A0->a[i][j]) : A->a[i][j];
            diff.a[j][i] = wbc_conj(d);
        }
    if (!wb_chol_solve(&Q, &diff, &tmp)) {
        if (!wb_solve(&Q, &diff, &tmp)) return;
    }
    wb_conjT(&tmp, &rhs);
    for (int i = 0; i < 32; i++)
        for (int j = 0; j < 32; j++) {
            WbC64 base = A0 ? A0->a[i][j] : (WbC64){0.0, 0.0};
            A->a[i][j] = wbc_add(base, wbc_scale(rhs.a[i][j], w));
        }
    *P = Qinv_P;
}

typedef struct {
    int h;
    int n_bytes;
    int fp16_round;   // 1 = FP16-rounded P,A at chunk boundaries; 0 = exact FP64
    int prior_only;   // 1 = never update A,P (A = A0)
    double horizon;   // 0 = undecayed (gamma=1), >0 = prior-anchored L_eff in bytes
    const uint8_t *reset_mask; // optional [n_bytes/16] flag: 1 = reset to prior at chunk start
    const VC *psi;
    const VC *keys;
    const uint8_t *targets;
    const float *emb_r, *emb_i;
    double lam, alpha;
    const WbMat *A0;
    float *xr_out, *xi_out; // [n_bytes * VD]
    // Outputs / numerical diagnostics:
    double min_diag_P, min_denom;
    long long subnorm_P, neg_diag_P, nonfinite_P;
    WbMat final_P, final_A;
} HeadJob;

static inline double r16(double x) { return (double)(_Float16)x; }

static void *run_head_worker(void *arg) {
    HeadJob *J = (HeadJob *)arg;
    int h = J->h, nch = J->n_bytes / 16;
    WbMat P, A;
    double il = 1.0 / J->lam;
    memset(&P, 0, sizeof P);
    for (int i = 0; i < 32; i++) P.a[i][i] = (WbC64){il, 0.0};
    if (J->A0) A = *J->A0; else memset(&A, 0, sizeof A);

    double min_dp = 1e30, min_den = 1e30;
    long long subnorm = 0, neg_d = 0, nonfin = 0;
    double w_shrink = (J->horizon > 0.0) ? exp(-(double)SHRINK_STRIDE / J->horizon) : 1.0;

    for (int c = 0; c < nch; c++) {
        if (J->reset_mask && J->reset_mask[c]) {
            memset(&P, 0, sizeof P);
            for (int i = 0; i < 32; i++) P.a[i][i] = (WbC64){il, 0.0};
            if (J->A0) A = *J->A0; else memset(&A, 0, sizeof A);
        }
        if (J->fp16_round) {
            for (int i = 0; i < 32; i++)
                for (int j = 0; j < 32; j++) {
                    double pr = r16(P.a[i][j].r), pi = r16(P.a[i][j].i);
                    double ar = r16(A.a[i][j].r), ai = r16(A.a[i][j].i);
                    if (!isfinite(pr) || !isfinite(pi)) nonfin++;
                    if (pr != 0.0 && fabs(pr) < 6.103515625e-5) subnorm++;
                    if (pi != 0.0 && fabs(pi) < 6.103515625e-5) subnorm++;
                    P.a[i][j] = (WbC64){pr, pi};
                    A.a[i][j] = (WbC64){ar, ai};
                }
        }
        for (int i = 0; i < 32; i++) {
            double d = P.a[i][i].r;
            if (d < min_dp) min_dp = d;
            if (d <= 0.0) neg_d++;
        }

        // 1. Predict all 16 tokens in chunk c
        for (int k = 0; k < 16; k++) {
            int t = c * 16 + k;
            const VC *kp = J->keys + (size_t)t * VD + h * 32;
            const VC *pp = J->psi + (size_t)t * VD + h * 32;
            float *or_ = J->xr_out + (size_t)t * VD + h * 32;
            float *oi_ = J->xi_out + (size_t)t * VD + h * 32;
            for (int r = 0; r < 32; r++) {
                double sr = 0.0, si = 0.0;
                for (int j = 0; j < 32; j++) {
                    double ar = A.a[r][j].r, ai = A.a[r][j].i;
                    double kr = kp[j].x, ki = kp[j].y;
                    sr += ar * kr - ai * ki;
                    si += ar * ki + ai * kr;
                }
                double xr = (double)pp[r].x + J->alpha * sr;
                double xi = (double)pp[r].y + J->alpha * si;
                or_[r] = (float)(_Float16)xr;
                oi_[r] = (float)(_Float16)xi;
            }
        }

        if (J->prior_only || c + 1 == nch) continue;

        // 2. Exact Sherman-Morrison rank-1 updates for chunk c's 16 transitions
        for (int k = 0; k < 16; k++) {
            int t = c * 16 + k;
            const VC *kp = J->keys + (size_t)t * VD + h * 32;
            double ur[32], ui[32], vr[32], vi[32];
            double denom = 1.0;
            for (int r = 0; r < 32; r++) {
                double zur = 0.0, zui = 0.0, zvr = 0.0, zvi = 0.0;
                for (int j = 0; j < 32; j++) {
                    double kr = kp[j].x, ki = kp[j].y;
                    zur += P.a[r][j].r * kr - P.a[r][j].i * ki;
                    zui += P.a[r][j].r * ki + P.a[r][j].i * kr;
                    zvr += A.a[r][j].r * kr - A.a[r][j].i * ki;
                    zvi += A.a[r][j].r * ki + A.a[r][j].i * kr;
                }
                ur[r] = zur; ui[r] = zui; vr[r] = zvr; vi[r] = zvi;
                denom += (double)kp[r].x * zur + (double)kp[r].y * zui;
            }
            if (denom < min_den) min_den = denom;
            double inv = (denom > 1e-12) ? (1.0 / denom) : 0.0;
            int tok = J->targets[t];
            const float *er = J->emb_r + (size_t)tok * VD + h * 32;
            const float *ei = J->emb_i + (size_t)tok * VD + h * 32;
            for (int r = 0; r < 32; r++) {
                double dr = (double)er[r] - vr[r];
                double di = (double)ei[r] - vi[r];
                double ar = -ur[r] * inv, ai = -ui[r] * inv;
                double br = dr * inv, bi = di * inv;
                for (int j = 0; j < 32; j++) {
                    double ucr = ur[j], uci = -ui[j];
                    P.a[r][j].r += ar * ucr - ai * uci;
                    P.a[r][j].i += ar * uci + ai * ucr;
                    A.a[r][j].r += br * ucr - bi * uci;
                    A.a[r][j].i += br * uci + bi * ucr;
                }
            }
        }

        // 3. Prior-anchored forgetting every SHRINK_STRIDE bytes
        if (J->horizon > 0.0 && (((c + 1) * 16) % SHRINK_STRIDE) == 0) {
            head_shrink_fp64(&P, &A, w_shrink, J->lam, J->A0);
        }
    }
    J->min_diag_P = min_dp;
    J->min_denom = min_den;
    J->subnorm_P = subnorm;
    J->neg_diag_P = neg_d;
    J->nonfinite_P = nonfin;
    J->final_P = P;
    J->final_A = A;
    return NULL;
}

typedef struct {
    double bpb_all;
    double band_bits[5];
    long long band_n[5];
    double min_diag_P, min_denom, max_A_drift;
    long long subnorm_P, neg_diag_P;
} ArmRes;

// Score xr/xi through GPU Model LM head in LOGIT_CHUNK slices -> exact BPB & depth bands.
static void score_stream_gpu(Model *m, Workspace *w, const float *xr, const float *xi,
                             const uint8_t *targets, int n_bytes, ArmRes *out) {
    static float logits[LOGIT_CHUNK * 256];
    double tot_bits = 0.0;
    for (int i = 0; i < 5; i++) { out->band_bits[i] = 0.0; out->band_n[i] = 0; }
    for (int off = 0; off < n_bytes; off += LOGIT_CHUNK) {
        int n = n_bytes - off;
        if (n > LOGIT_CHUNK) n = LOGIT_CHUNK;
        CU_CHK(G.cuMemcpyHtoD(w->fn_r, xr + (size_t)off * VD, (size_t)n * VD * sizeof(float)));
        CU_CHK(G.cuMemcpyHtoD(w->fn_i, xi + (size_t)off * VD, (size_t)n * VD * sizeof(float)));
        head_out(m, w, n, w->fn_r, w->fn_i);
        CU_CHK(G.cuMemcpyDtoH(logits, w->logits, (size_t)n * 256 * sizeof(float)));
        for (int t = 0; t < n; t++) {
            const float *lg = logits + (size_t)t * 256;
            float mx = lg[0];
            for (int v = 1; v < 256; v++) if (lg[v] > mx) mx = lg[v];
            double s = 0.0;
            for (int v = 0; v < 256; v++) s += exp((double)(lg[v] - mx));
            double b = ((double)(mx - lg[targets[off + t]]) + log(s)) / LN2;
            tot_bits += b;
            int pos = off + t;
            int bi = (pos < 2048) ? 0 : (pos < 8192 ? 1 : (pos < 32768 ? 2 : (pos < 131072 ? 3 : 4)));
            out->band_bits[bi] += b;
            out->band_n[bi]++;
        }
    }
    out->bpb_all = tot_bits / (double)n_bytes;
}

static void eval_arm(const char *name, Model *m, Workspace *w,
                     const VC *psi, const VC *keys, const uint8_t *targets, int n_bytes,
                     const float *emb_r, const float *emb_i,
                     const double lam[VH], const double alpha[VH], const WbMat A0[VH],
                     int fp16_round, int prior_only, double horizon, const uint8_t *reset_mask,
                     float *xr, float *xi, const WbMat *ref_A, WbMat out_A[VH], ArmRes *res) {
    pthread_t th[VH];
    HeadJob jobs[VH];
    for (int h = 0; h < VH; h++) {
        jobs[h] = (HeadJob){
            .h = h, .n_bytes = n_bytes, .fp16_round = fp16_round,
            .prior_only = prior_only, .horizon = horizon, .reset_mask = reset_mask,
            .psi = psi, .keys = keys, .targets = targets,
            .emb_r = emb_r, .emb_i = emb_i, .lam = lam[h], .alpha = alpha[h],
            .A0 = &A0[h], .xr_out = xr, .xi_out = xi
        };
        pthread_create(&th[h], NULL, run_head_worker, &jobs[h]);
    }
    res->min_diag_P = 1e30; res->min_denom = 1e30;
    res->subnorm_P = 0; res->neg_diag_P = 0; res->max_A_drift = 0.0;
    for (int h = 0; h < VH; h++) {
        pthread_join(th[h], NULL);
        if (jobs[h].min_diag_P < res->min_diag_P) res->min_diag_P = jobs[h].min_diag_P;
        if (jobs[h].min_denom < res->min_denom) res->min_denom = jobs[h].min_denom;
        res->subnorm_P += jobs[h].subnorm_P;
        res->neg_diag_P += jobs[h].neg_diag_P;
        if (out_A) out_A[h] = jobs[h].final_A;
        if (ref_A) {
            for (int i = 0; i < 32; i++)
                for (int j = 0; j < 32; j++) {
                    double dr = jobs[h].final_A.a[i][j].r - ref_A[h].a[i][j].r;
                    double di = jobs[h].final_A.a[i][j].i - ref_A[h].a[i][j].i;
                    double d = sqrt(dr * dr + di * di);
                    if (d > res->max_A_drift) res->max_A_drift = d;
                }
        }
    }
    score_stream_gpu(m, w, xr, xi, targets, n_bytes, res);
    printf("  %-18s bpb=%.6f | 0-2K=%.5f 2-8K=%.5f 8-32K=%.5f 32-128K=%.5f 128K+=%.5f | minP=%.2e minD=%.4f subN=%lld badP=%lld dA=%.2e\n",
           name, res->bpb_all,
           res->band_n[0] ? res->band_bits[0] / res->band_n[0] : 0.0,
           res->band_n[1] ? res->band_bits[1] / res->band_n[1] : 0.0,
           res->band_n[2] ? res->band_bits[2] / res->band_n[2] : 0.0,
           res->band_n[3] ? res->band_bits[3] / res->band_n[3] : 0.0,
           res->band_n[4] ? res->band_bits[4] / res->band_n[4] : 0.0,
           res->min_diag_P, res->min_denom, res->subnorm_P, res->neg_diag_P, res->max_A_drift);
    fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: repo_streams CKPT val|test [out_csv]\n");
        return 1;
    }
    const char *ckpt = argv[1], *split = argv[2];
    const char *csv_path = argc > 3 ? argv[3] : NULL;
    ByteData bd = open_split(split);
    DocRec docs[MAX_DOCS];
    int ndocs = parse_all_docs(bd, docs, MAX_DOCS);

    init_driver();
    Model m; from_ckpt(&m, ckpt);
    assert(m.cfg.use_ridge == 2);
    VEngine e; vinit(&e, &m);
    Workspace w; ws_init(&w, m.cfg, 1, LOGIT_CHUNK, m.cfg.default_K);

    // Load Ridge prior & embeddings from checkpoint
    float rl_h[VH], al_h[VH], a0r_h[VH * 1024], a0i_h[VH * 1024];
    static float emb_r[256 * VD], emb_i[256 * VD];
    CU_CHK(G.cuMemcpyDtoH(rl_h, ptr_off(m.p, m.ridge_log_lam), sizeof rl_h));
    CU_CHK(G.cuMemcpyDtoH(al_h, ptr_off(m.p, m.ridge_alpha), sizeof al_h));
    CU_CHK(G.cuMemcpyDtoH(a0r_h, ptr_off(m.p, m.ridge_A0r), sizeof a0r_h));
    CU_CHK(G.cuMemcpyDtoH(a0i_h, ptr_off(m.p, m.ridge_A0i), sizeof a0i_h));
    CU_CHK(G.cuMemcpyDtoH(emb_r, ptr_off(m.p, m.emb_r), sizeof emb_r));
    CU_CHK(G.cuMemcpyDtoH(emb_i, ptr_off(m.p, m.emb_i), sizeof emb_i));
    double lam[VH], alpha[VH];
    WbMat A0[VH];
    for (int h = 0; h < VH; h++) {
        lam[h] = (double)(rl_h[h] > 20.0f ? rl_h[h] : log1pf(expf(rl_h[h]))) + 0.5;
        alpha[h] = (double)al_h[h];
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++)
                A0[h].a[i][j] = (WbC64){(double)a0r_h[h * 1024 + i * 32 + j],
                                        (double)a0i_h[h * 1024 + i * 32 + j]};
    }

    FILE *csv = csv_path ? fopen(csv_path, "w") : NULL;
    if (csv) fprintf(csv, "suite,stream,bytes,arm,bpb,b0_2k,b2_8k,b8_32k,b32_128k,b128k_plus,min_diag_P,min_denom,subnorm_P,neg_diag_P,max_A_drift\n");

    // -------------------------------------------------------------------------
    // PART A: Top 4 longest single files (continuous 175 KB - 304 KB streams)
    // -------------------------------------------------------------------------
    DocRec sorted[MAX_DOCS];
    memcpy(sorted, docs, (size_t)ndocs * sizeof(DocRec));
    qsort(sorted, (size_t)ndocs, sizeof(DocRec), cmp_doc_len_desc);

    printf("\n=== PART A: LONG SINGLE-FILE STREAMS (%s, top 4 files, continuous) ===\n", split);
    struct { const char *name; int fp16; int prior; double L; } arms_single[] = {
        {"prior_only",   1, 1,     0.0},
        {"fp64_inf",     0, 0,     0.0},
        {"fp16_inf",     1, 0,     0.0},
        {"fp16_L512",    1, 0,   512.0},
        {"fp16_L1K",     1, 0,  1024.0},
        {"fp16_L2K",     1, 0,  2048.0},
        {"fp16_L4K",     1, 0,  4096.0},
        {"fp16_L8K",     1, 0,  8192.0},
        {"fp16_L16K",    1, 0, 16384.0},
        {"fp16_L32K",    1, 0, 32768.0},
        {"fp64_L2K",     0, 0,  2048.0},
    };
    const int NA = (int)(sizeof(arms_single) / sizeof(arms_single[0]));
    double sum_bits_a[16] = {0};
    double sum_band_bits_a[16][5] = {{0}};
    long long sum_band_n_a[5] = {0};
    long long tot_n_a = 0;

    for (int fi = 0; fi < 4 && fi < ndocs; fi++) {
        int n_bytes = (int)(((sorted[fi].len - 1) / 16) * 16);
        printf("\n[File %d: pkg=%s len=%d B (%.1f KB)]\n", fi, sorted[fi].pkg, n_bytes, n_bytes / 1024.0);
        VC *psi = malloc((size_t)n_bytes * VD * sizeof(VC));
        VC *keys = malloc((size_t)n_bytes * VD * sizeof(VC));
        float *xr = malloc((size_t)n_bytes * VD * sizeof(float));
        float *xi = malloc((size_t)n_bytes * VD * sizeof(float));
        assert(psi && keys && xr && xi);
        double t0 = now_sec();
        extract_stream(&e, sorted[fi].p, n_bytes, psi, keys);
        printf("  Extracted backbone in %.2fs (%.1f KB/s)\n", now_sec() - t0, n_bytes / 1024.0 / (now_sec() - t0));
        WbMat ref_inf[VH], ref_16k[VH];
        for (int ai = 0; ai < NA; ai++) {
            ArmRes r;
            const WbMat *ref = (!strcmp(arms_single[ai].name, "fp16_inf")) ? ref_inf : NULL;
            WbMat *save = (!strcmp(arms_single[ai].name, "fp64_inf")) ? ref_inf :
                          (!strcmp(arms_single[ai].name, "fp64_L2K") ? ref_16k : NULL);
            eval_arm(arms_single[ai].name, &m, &w, psi, keys, sorted[fi].p + 1, n_bytes,
                     emb_r, emb_i, lam, alpha, A0,
                     arms_single[ai].fp16, arms_single[ai].prior, arms_single[ai].L,
                     NULL, xr, xi, ref, save, &r);
            sum_bits_a[ai] += r.bpb_all * n_bytes;
            for (int b = 0; b < 5; b++) sum_band_bits_a[ai][b] += r.band_bits[b];
            if (ai == 0) {
                for (int b = 0; b < 5; b++) sum_band_n_a[b] += r.band_n[b];
                tot_n_a += n_bytes;
            }
            if (csv) fprintf(csv, "single,file%d_%s,%d,%s,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.3e,%.5f,%lld,%lld,%.3e\n",
                             fi, sorted[fi].pkg, n_bytes, arms_single[ai].name, r.bpb_all,
                             r.band_n[0]?r.band_bits[0]/r.band_n[0]:0, r.band_n[1]?r.band_bits[1]/r.band_n[1]:0,
                             r.band_n[2]?r.band_bits[2]/r.band_n[2]:0, r.band_n[3]?r.band_bits[3]/r.band_n[3]:0,
                             r.band_n[4]?r.band_bits[4]/r.band_n[4]:0,
                             r.min_diag_P, r.min_denom, r.subnorm_P, r.neg_diag_P, r.max_A_drift);
        }
        free(psi); free(keys); free(xr); free(xi);
    }
    printf("\n--- PART A AGGREGATE (%lld bytes across 4 long files, %s) ---\n", tot_n_a, split);
    for (int ai = 0; ai < NA; ai++) {
        printf("  %-18s bpb=%.6f | 0-2K=%.5f 2-8K=%.5f 8-32K=%.5f 32-128K=%.5f 128K+=%.5f\n",
               arms_single[ai].name, sum_bits_a[ai] / tot_n_a,
               sum_band_n_a[0] ? sum_band_bits_a[ai][0] / sum_band_n_a[0] : 0.0,
               sum_band_n_a[1] ? sum_band_bits_a[ai][1] / sum_band_n_a[1] : 0.0,
               sum_band_n_a[2] ? sum_band_bits_a[ai][2] / sum_band_n_a[2] : 0.0,
               sum_band_n_a[3] ? sum_band_bits_a[ai][3] / sum_band_n_a[3] : 0.0,
               sum_band_n_a[4] ? sum_band_bits_a[ai][4] / sum_band_n_a[4] : 0.0);
    }

    // -------------------------------------------------------------------------
    // PART B: 1.00 MiB (1,048,576 B) Multi-File blood.* Repository Stream
    // -------------------------------------------------------------------------
    DocRec bdocs[MAX_DOCS];
    int nb = 0;
    for (int i = 0; i < ndocs; i++) {
        if (!strncmp(docs[i].pkg, "blood.", 6)) bdocs[nb++] = docs[i];
    }
    qsort(bdocs, (size_t)nb, sizeof(DocRec), cmp_doc_pkg_len);
    const int REPO_LEN = 1048576; // exact 1.00 MiB
    uint8_t *repo_buf = malloc((size_t)REPO_LEN + 16);
    uint8_t *reset_mask = calloc((size_t)(REPO_LEN / 16) + 2, 1);
    assert(repo_buf && reset_mask);
    int rpos = 0, n_files_used = 0;
    for (int i = 0; i < nb && rpos < REPO_LEN + 1; i++) {
        if (rpos > 0 && rpos + 2 < REPO_LEN + 1) {
            repo_buf[rpos++] = '\n'; repo_buf[rpos++] = '\n';
        }
        reset_mask[rpos / 16] = 1;
        size_t take = bdocs[i].len;
        if (rpos + (int)take > REPO_LEN + 1) take = (size_t)(REPO_LEN + 1 - rpos);
        memcpy(repo_buf + rpos, bdocs[i].p, take);
        rpos += (int)take;
        n_files_used++;
    }
    int repo_n = ((rpos - 1) / 16) * 16;
    printf("\n=== PART B: 1.00 MiB MULTI-FILE REPO STREAM (%s blood.*, %d bytes, %d files) ===\n",
           split, repo_n, n_files_used);
    VC *psi = malloc((size_t)repo_n * VD * sizeof(VC));
    VC *keys = malloc((size_t)repo_n * VD * sizeof(VC));
    float *xr = malloc((size_t)repo_n * VD * sizeof(float));
    float *xi = malloc((size_t)repo_n * VD * sizeof(float));
    assert(psi && keys && xr && xi);
    double t0 = now_sec();
    extract_stream(&e, repo_buf, repo_n, psi, keys);
    printf("  Extracted 1 MiB backbone in %.2fs (%.1f KB/s)\n", now_sec() - t0, repo_n / 1024.0 / (now_sec() - t0));

    WbMat rref_inf[VH], rref_16k[VH];
    for (int ai = 0; ai < NA; ai++) {
        ArmRes r;
        const WbMat *ref = (!strcmp(arms_single[ai].name, "fp16_inf")) ? rref_inf : NULL;
        WbMat *save = (!strcmp(arms_single[ai].name, "fp64_inf")) ? rref_inf :
                      (!strcmp(arms_single[ai].name, "fp64_L2K") ? rref_16k : NULL);
        eval_arm(arms_single[ai].name, &m, &w, psi, keys, repo_buf + 1, repo_n,
                 emb_r, emb_i, lam, alpha, A0,
                 arms_single[ai].fp16, arms_single[ai].prior, arms_single[ai].L,
                 NULL, xr, xi, ref, save, &r);
        if (csv) fprintf(csv, "repo_1mb,blood_all,%d,%s,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.3e,%.5f,%lld,%lld,%.3e\n",
                         repo_n, arms_single[ai].name, r.bpb_all,
                         r.band_n[0]?r.band_bits[0]/r.band_n[0]:0, r.band_n[1]?r.band_bits[1]/r.band_n[1]:0,
                         r.band_n[2]?r.band_bits[2]/r.band_n[2]:0, r.band_n[3]?r.band_bits[3]/r.band_n[3]:0,
                         r.band_n[4]?r.band_bits[4]/r.band_n[4]:0,
                         r.min_diag_P, r.min_denom, r.subnorm_P, r.neg_diag_P, r.max_A_drift);
    }
    // Also evaluate file-boundary reset control (measures cross-file carry gain vs single-file)
    {
        ArmRes r;
        eval_arm("fp16_file_reset", &m, &w, psi, keys, repo_buf + 1, repo_n,
                 emb_r, emb_i, lam, alpha, A0, 1, 0, 0.0, reset_mask, xr, xi, NULL, NULL, &r);
        if (csv) fprintf(csv, "repo_1mb,blood_all,%d,fp16_file_reset,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.3e,%.5f,%lld,%lld,%.3e\n",
                         repo_n, r.bpb_all,
                         r.band_n[0]?r.band_bits[0]/r.band_n[0]:0, r.band_n[1]?r.band_bits[1]/r.band_n[1]:0,
                         r.band_n[2]?r.band_bits[2]/r.band_n[2]:0, r.band_n[3]?r.band_bits[3]/r.band_n[3]:0,
                         r.band_n[4]?r.band_bits[4]/r.band_n[4]:0,
                         r.min_diag_P, r.min_denom, r.subnorm_P, r.neg_diag_P, r.max_A_drift);
    }
    // And check fp16_L2K drift vs fp64_L2K explicitly!
    {
        ArmRes r;
        eval_arm("fp16_L2K_chk", &m, &w, psi, keys, repo_buf + 1, repo_n,
                 emb_r, emb_i, lam, alpha, A0, 1, 0, 2048.0, NULL, xr, xi, rref_16k, NULL, &r);
    }

    if (csv) fclose(csv);
    free(psi); free(keys); free(xr); free(xi); free(repo_buf); free(reset_mask);
    ws_free(&w); model_free(&m); data_close(&bd);
    return 0;
}
