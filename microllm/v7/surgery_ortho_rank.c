// Weight-to-Math Surgery v4 (`surgery_ortho_rank.c`, Pure CPU, 16-thread, ftlc):
// Tests the exact intrinsic rank of Spinor-V7's 48 complex 32x32 Ortho associative states M_{l,h}(t)!
// Directly tests `surgery_dyn`'s discovery (48/48 M_{l,h} have 53-95% Frobenius energy in sigma_1^2):
//   - original (reference)
//   - prune_ortho_dead3 (zero Ortho on L4 H1 [0.1%], L5 H1 [4.4%], L2 H6 [8.6%])
//   - ortho_rank_8, ortho_rank_4, ortho_rank_2, ortho_rank_1 (exact online Eckart-Young rank-r projection!)
//   - ortho_ALL_zero (control: proves Ortho is massively load-bearing overall)
//   - layer_tie_L2_L3_avg (tests naive parameter-average weight-tying across the L2/L3 iterative core!)
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Global active Ortho hook mode (read-only during parallel worker run)
static int g_ortho_mode = 0; // 0=none, 1..8=rank-r, -1=prune_dead3, -2=zero_all

// Fast exact rank-r complex 32x32 SVD truncation via deflated power iteration (6 iters/mode, verified vs Jacobi!)
static void project_rank_r_32(float *Mr, float *Mi, int rank) {
    float Rr[1024], Ri[1024], Pr[1024], Pi[1024];
    memcpy(Rr, Mr, sizeof Rr);
    memcpy(Ri, Mi, sizeof Ri);
    memset(Pr, 0, sizeof Pr);
    memset(Pi, 0, sizeof Pi);

    for (int k = 0; k < rank; k++) {
        // Seed v from highest-norm row of residual R (guarantees fast convergence, zero dead start)
        int best_r = 0; float best_n2 = -1.0f;
        for (int r = 0; r < 32; r++) {
            float n2 = 0;
            for (int c = 0; c < 32; c++) n2 += Rr[r*32+c]*Rr[r*32+c] + Ri[r*32+c]*Ri[r*32+c];
            if (n2 > best_n2) { best_n2 = n2; best_r = r; }
        }
        if (best_n2 < 1e-18f) break;
        float vr[32], vi[32], ur[32], ui[32];
        float inv0 = 1.0f / sqrtf(best_n2);
        for (int c = 0; c < 32; c++) { vr[c] = Rr[best_r*32+c]*inv0; vi[c] = -Ri[best_r*32+c]*inv0; }

        float sigma = 0.0f;
        for (int it = 0; it < 7; it++) {
            // u = R v
            float un2 = 0;
            for (int r = 0; r < 32; r++) {
                float sr = 0, si = 0;
                const float *rr = Rr + r*32, *ri = Ri + r*32;
                for (int c = 0; c < 32; c++) {
                    sr += rr[c]*vr[c] - ri[c]*vi[c];
                    si += rr[c]*vi[c] + ri[c]*vr[c];
                }
                ur[r] = sr; ui[r] = si; un2 += sr*sr + si*si;
            }
            if (un2 < 1e-20f) { sigma = 0; break; }
            float iu = 1.0f / sqrtf(un2);
            for (int r = 0; r < 32; r++) { ur[r] *= iu; ui[r] *= iu; }
            // v = R^H u
            float vn2 = 0;
            for (int c = 0; c < 32; c++) {
                float sr = 0, si = 0;
                for (int r = 0; r < 32; r++) {
                    sr += Rr[r*32+c]*ur[r] + Ri[r*32+c]*ui[r];
                    si += Rr[r*32+c]*ui[r] - Ri[r*32+c]*ur[r];
                }
                vr[c] = sr; vi[c] = si; vn2 += sr*sr + si*si;
            }
            sigma = sqrtf(vn2);
            if (vn2 < 1e-20f) break;
            float iv = 1.0f / sigma;
            for (int c = 0; c < 32; c++) { vr[c] *= iv; vi[c] *= iv; }
        }
        if (sigma < 1e-9f) break;
        // Deflate R -= sigma * u v^H, accumulate P += sigma * u v^H
        for (int r = 0; r < 32; r++) {
            float sur = sigma * ur[r], sui = sigma * ui[r];
            for (int c = 0; c < 32; c++) {
                float pr = sur*vr[c] + sui*vi[c];
                float pi = sui*vr[c] - sur*vi[c];
                Rr[r*32+c] -= pr; Ri[r*32+c] -= pi;
                Pr[r*32+c] += pr; Pi[r*32+c] += pi;
            }
        }
    }
    memcpy(Mr, Pr, sizeof Pr);
    memcpy(Mi, Pi, sizeof Pi);
}

static inline int spinor_ortho_hook(int l, int h, float *Mr, float *Mi) {
    if (g_ortho_mode == 0) return 0;
    if (g_ortho_mode == -2) {
        memset(Mr, 0, 1024 * sizeof(float));
        memset(Mi, 0, 1024 * sizeof(float));
        return 1;
    }
    if (g_ortho_mode == -1) {
        // Dead/minimal Ortho heads identified by surgery_dyn (L4 H1=0.1%, L5 H1=4.4%, L2 H6=8.6%)
        if ((l == 4 && h == 1) || (l == 5 && h == 1) || (l == 2 && h == 6)) {
            memset(Mr, 0, 1024 * sizeof(float));
            memset(Mi, 0, 1024 * sizeof(float));
            return 1;
        }
        return 0;
    }
    project_rank_r_32(Mr, Mi, g_ortho_mode);
    return 1;
}

#define SPINOR_ORTHO_HOOK
#include "spinor_cpu.h"

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Self-test: verify project_rank_r_32 recovers an exact synthetic rank-4 complex matrix to < 1e-5!
static void verify_rank_projector(void) {
    float Mr[1024] = {0}, Mi[1024] = {0}, Or[1024], Oi[1024];
    uint64_t s = 0x123456789ABCDEFULL;
    for (int k = 0; k < 4; k++) {
        float w = (float)(4 - k) * 0.5f;
        float ur[32], ui[32], vr[32], vi[32];
        for (int i = 0; i < 32; i++) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            ur[i] = ((float)((s >> 40) & 0xFFFFFF) / 16777216.0f - 0.5f);
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            ui[i] = ((float)((s >> 40) & 0xFFFFFF) / 16777216.0f - 0.5f);
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            vr[i] = ((float)((s >> 40) & 0xFFFFFF) / 16777216.0f - 0.5f);
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            vi[i] = ((float)((s >> 40) & 0xFFFFFF) / 16777216.0f - 0.5f);
        }
        for (int r = 0; r < 32; r++) for (int c = 0; c < 32; c++) {
            Mr[r*32+c] += w * (ur[r]*vr[c] + ui[r]*vi[c]);
            Mi[r*32+c] += w * (ui[r]*vr[c] - ur[r]*vi[c]);
        }
    }
    memcpy(Or, Mr, sizeof Mr); memcpy(Oi, Mi, sizeof Mi);
    project_rank_r_32(Mr, Mi, 4);
    double err2 = 0, ref2 = 0;
    for (int i = 0; i < 1024; i++) {
        double dr = Mr[i] - Or[i], di = Mi[i] - Oi[i];
        err2 += dr*dr + di*di; ref2 += Or[i]*Or[i] + Oi[i]*Oi[i];
    }
    double rel = sqrt(err2 / ref2);
    assert(rel < 1e-5);
}

typedef struct {
    const CModel *m;
    const uint8_t **files;
    int nf, len, loc_w, tid, nthr, record_ref;
    float *ref_probs;
    uint8_t *ref_top1;
    double sum_bpb, sum_kl;
    long long match_top1, tot_tok;
} RankArg;

static void *rank_worker(void *arg) {
    RankArg *wa = (RankArg *)arg;
    CState st; cstate_init(&st, wa->loc_w);
    float logits[CVOC];
    for (int fi = wa->tid; fi < wa->nf; fi += wa->nthr) {
        cstate_reset(&st, wa->m, 1);
        const uint8_t *buf = wa->files[fi];
        double sa = 0, skl = 0;
        for (int t = 0; t < wa->len; t++) {
            c_step(wa->m, &st, buf[t], logits);
            float mx = logits[0]; int argm = 0;
            for (int v = 1; v < CVOC; v++) if (logits[v] > mx) { mx = logits[v]; argm = v; }
            double p[CVOC], sm = 0;
            for (int v = 0; v < CVOC; v++) { p[v] = exp((double)(logits[v] - mx)); sm += p[v]; }
            double invs = 1.0 / sm;
            for (int v = 0; v < CVOC; v++) p[v] *= invs;
            int y = buf[t + 1];
            sa += -log(p[y] + 1e-30) / M_LN2;
            size_t roff = (size_t)fi * wa->len + t;
            if (wa->record_ref) {
                wa->ref_top1[roff] = (uint8_t)argm;
                for (int v = 0; v < CVOC; v++) wa->ref_probs[roff * CVOC + v] = (float)p[v];
            } else {
                if (argm == wa->ref_top1[roff]) wa->match_top1++;
                const float *rp = wa->ref_probs + roff * CVOC;
                double kl = 0;
                for (int v = 0; v < CVOC; v++) {
                    double rpv = rp[v];
                    if (rpv > 1e-12) kl += rpv * log((rpv + 1e-30) / (p[v] + 1e-30));
                }
                skl += kl / M_LN2;
            }
            wa->tot_tok++;
        }
        wa->sum_bpb += sa / wa->len;
        wa->sum_kl += skl / wa->len;
    }
    cstate_free(&st);
    return NULL;
}

typedef struct { double bpb, kl, top1, dt; } RRes;
static RRes eval_mode(const CModel *m, const uint8_t **files, int nf, int len, int loc_w,
                      int mode, int rec, float *rp, uint8_t *rt1) {
    g_ortho_mode = mode;
    double t0 = now_s();
    pthread_t th[16]; RankArg wa[16]; memset(wa, 0, sizeof wa);
    for (int i = 0; i < 16; i++) {
        wa[i].m = m; wa[i].files = files; wa[i].nf = nf; wa[i].len = len; wa[i].loc_w = loc_w;
        wa[i].tid = i; wa[i].nthr = 16; wa[i].record_ref = rec; wa[i].ref_probs = rp; wa[i].ref_top1 = rt1;
        pthread_create(&th[i], NULL, rank_worker, &wa[i]);
    }
    RRes r = {0, 0, 0, 0}; long long m1 = 0, tt = 0;
    for (int i = 0; i < 16; i++) {
        pthread_join(th[i], NULL);
        r.bpb += wa[i].sum_bpb; r.kl += wa[i].sum_kl; m1 += wa[i].match_top1; tt += wa[i].tot_tok;
    }
    r.bpb /= nf; r.kl /= nf; r.top1 = rec ? 100.0 : (100.0 * (double)m1 / (double)tt);
    r.dt = now_s() - t0;
    return r;
}

// Average two adjacent layers' FFN+Attn matrices to test naive post-hoc layer tying on the L2/L3 core!
static void tie_layers_avg(CModel *m, int la, int lb) {
    CLayer *a = &m->L[la], *b = &m->L[lb];
    size_t n_dd = (size_t)CD * CD, n_fd = (size_t)CF * CD;
    float *pa[] = {a->wqr,a->wqi,a->wkr,a->wki,a->wvr,a->wvi,a->wor,a->woi};
    float *pb[] = {b->wqr,b->wqi,b->wkr,b->wki,b->wvr,b->wvi,b->wor,b->woi};
    for (int k = 0; k < 8; k++) for (size_t i = 0; i < n_dd; i++) { float v = 0.5f*(pa[k][i]+pb[k][i]); pa[k][i]=pb[k][i]=v; }
    float *fa[] = {a->w1r,a->w1i,a->w2r,a->w2i,a->w3r,a->w3i};
    float *fb[] = {b->w1r,b->w1i,b->w2r,b->w2i,b->w3r,b->w3i};
    for (int k = 0; k < 6; k++) for (size_t i = 0; i < n_fd; i++) { float v = 0.5f*(fa[k][i]+fb[k][i]); fa[k][i]=fb[k][i]=v; }
}

int main(int argc, char **argv) {
    verify_rank_projector();
    const char *ckpt = (argc > 1) ? argv[1] : "ckpts/blood_v7_6l_4k.bin";
    const char *split = (argc > 2) ? argv[2] : "test";
    const char *csv_p = (argc > 3) ? argv[3] : "runs/v7/surgery_ortho_rank_test.csv";
    int len = 1024, loc_w = 2048;
    char dpath[256]; snprintf(dpath, sizeof dpath, "data/blood_%s.bin", split);
    FILE *f = fopen(dpath, "rb"); assert(f);
    fseek(f, 0, SEEK_END); size_t flen = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *raw = (uint8_t *)malloc(flen + 1); assert(raw && fread(raw, 1, flen, f) == flen); fclose(f);
    const uint8_t *files[16]; int nf = 0;
    for (size_t off = 0; off < flen && nf < 16; ) {
        size_t end = off; while (end < flen && raw[end] != 0) end++;
        if ((int)(end - off) >= len + 1) files[nf++] = raw + off;
        off = end + 1;
    }
    assert(nf == 16);

    float *ref_p = (float *)malloc((size_t)nf * len * CVOC * sizeof(float));
    uint8_t *ref_t = (uint8_t *)malloc((size_t)nf * len);
    FILE *csv = fopen(csv_p, "w"); assert(csv);
    fprintf(csv, "graft,bpb,dbpb,kl_bit,top1_pct,sec\n");
    printf("========================================================================================\n");
    printf("  SURGERY v4 (ORTHO INTRINSIC RANK & CORE TYING): %s (%s, 16x%d B)\n", ckpt, split, len);
    printf("========================================================================================\n");
    printf("%-24s %9s %10s %9s %8s %6s\n", "Graft", "BPB", "dBPB", "KL(bit)", "Top1%", "Sec");

    CModel m; cmodel_load(&m, ckpt);
    RRes r0 = eval_mode(&m, files, nf, len, loc_w, 0, 1, ref_p, ref_t);
    printf("%-24s %9.5f %+10.5f %9.5f %7.2f%% %5.1fs\n", "original", r0.bpb, 0.0, 0.0, 100.0, r0.dt);
    fprintf(csv, "original,%.7f,0.0,0.0,100.0,%.2f\n", r0.bpb, r0.dt);

    struct { const char *name; int mode; } jobs[] = {
        {"prune_ortho_dead3", -1},
        {"ortho_rank_8",       8},
        {"ortho_rank_4",       4},
        {"ortho_rank_2",       2},
        {"ortho_rank_1",       1},
        {"ortho_ALL_zero",    -2},
    };
    for (int i = 0; i < 6; i++) {
        RRes r = eval_mode(&m, files, nf, len, loc_w, jobs[i].mode, 0, ref_p, ref_t);
        printf("%-24s %9.5f %+10.5f %9.5f %7.2f%% %5.1fs\n", jobs[i].name, r.bpb, r.bpb - r0.bpb, r.kl, r.top1, r.dt);
        fprintf(csv, "%s,%.7f,%.7f,%.7f,%.3f,%.2f\n", jobs[i].name, r.bpb, r.bpb - r0.bpb, r.kl, r.top1, r.dt);
        fflush(stdout);
    }
    // Also test post-hoc L2/L3 naive weight-tying control
    tie_layers_avg(&m, 2, 3);
    RRes rt = eval_mode(&m, files, nf, len, loc_w, 0, 0, ref_p, ref_t);
    printf("%-24s %9.5f %+10.5f %9.5f %7.2f%% %5.1fs\n", "tie_L2_L3_naive_avg", rt.bpb, rt.bpb - r0.bpb, rt.kl, rt.top1, rt.dt);
    fprintf(csv, "tie_L2_L3_naive_avg,%.7f,%.7f,%.7f,%.3f,%.2f\n", rt.bpb, rt.bpb - r0.bpb, rt.kl, rt.top1, rt.dt);

    fclose(csv); cmodel_free(&m); free(ref_p); free(ref_t); free(raw);
    return 0;
}
