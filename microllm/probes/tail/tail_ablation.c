// Flat-attention tail estimators for far-history lookups (isolated CPU probe).
// Signed: DeepSeek, 26 December 2026.
//
// Exact proxy attention over all prior positions of a byte window is compared
// with two approximate tail treatments read from the two clue sheets:
//   1. deterministic block selection + binary-merge centroids (sheet 2),
//   2. exact block selection + importance-sampled tail rows (sheet 1).
// No model weights, GPU, or BPB protocol are touched by this program.
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    DIM = 32,
    BLK = 64,
    SUB = 8,
    SUBSZ = BLK / SUB,
    SINK = 64,
    WLOC = 8,
    KSEL = 2,
    KGRP = 2,
    KMAX = KSEL + KGRP,
    V = 256,
    MAXBLK = 256,
    MAXSUB = MAXBLK * SUB,
    MAXS = 256,
    CHECK_DRAWS = 20000
};

static const double EPS[3] = {0.05, 0.10, 0.20};
static float FEAT[4][256][DIM];

typedef struct {
    uint64_t s;
} Rng;

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double rng_u(Rng *r) {
    return (double)(splitmix64(&r->s) >> 11) * (1.0 / 9007199254740992.0);
}

static double uniform01(Rng *r) {
    double u = rng_u(r);
    return u >= 1.0 ? 0.9999999999999999 : u;
}

typedef struct {
    const char *corpus;
    const char *out;
    int docs, len, draws, samples;
    double beta, alpha;
} Cfg;

typedef struct {
    int start, len;
} Group;

typedef struct {
    double cnt, delta, delta2, absdelta, l2, l2sq, se, se2, se2_lit, bpb;
    double pass[3], miss[3];
    double yerr[V];
    double d2, vpred, tau;
    long d2_n;
} Stat;

typedef struct {
    int nblk;
    float *bsum, *bmean, *sdir;
    int *bhist;
} Blocks;

static void stat_init(Stat *s) {
    memset(s, 0, sizeof(*s));
}

static void stat_add_stat(Stat *dst, const Stat *src) {
    dst->cnt += src->cnt;
    dst->delta += src->delta;
    dst->delta2 += src->delta2;
    dst->absdelta += src->absdelta;
    dst->l2 += src->l2;
    dst->l2sq += src->l2sq;
    dst->se += src->se;
    dst->se2 += src->se2;
    dst->se2_lit += src->se2_lit;
    dst->bpb += src->bpb;
    for (int i = 0; i < 3; i++) {
        dst->pass[i] += src->pass[i];
        dst->miss[i] += src->miss[i];
    }
    for (int i = 0; i < V; i++)
        dst->yerr[i] += src->yerr[i];
    dst->d2 += src->d2;
    dst->vpred += src->vpred;
    dst->d2_n += src->d2_n;
    dst->tau += src->tau;
}

static void init_feat(void) {
    Rng r = {0x5eed1234abcd9876ULL};
    for (int p = 0; p < 4; p++)
        for (int b = 0; b < 256; b++)
            for (int d = 0; d < DIM; d++)
                FEAT[p][b][d] = (float)(2.0 * uniform01(&r) - 1.0);
}

static double dotf(const float *a, const float *b, int n) {
    double s = 0;
    for (int i = 0; i < n; i++)
        s += (double)a[i] * (double)b[i];
    return s;
}

static int popcount_int(unsigned x) {
    int c = 0;
    while (x) {
        c += (int)(x & 1u);
        x >>= 1;
    }
    return c;
}

// Canonical binary-counter cover of every maximal run of unselected blocks.
static int cover_unselected(int M, const uint8_t *sel, Group *out) {
    int ng = 0, cur = 0;
    while (cur < M) {
        if (sel[cur]) {
            cur++;
            continue;
        }
        int l = cur;
        while (cur < M && !sel[cur])
            cur++;
        int rem = cur - l, pos = l;
        while (rem > 0) {
            int p = 1;
            while ((p << 1) <= rem)
                p <<= 1;
            out[ng++] = (Group){pos, p};
            pos += p;
            rem -= p;
        }
    }
    return ng;
}

static float *build_keys(const uint8_t *doc, int len) {
    float *keys = calloc((size_t)len * DIM, sizeof(float));
    if (!keys) {
        perror("calloc keys");
        exit(1);
    }
    for (int j = 3; j < len; j++) {
        double v[DIM] = {0};
        for (int p = 0; p < 4; p++) {
            const float *f = FEAT[p][doc[j - 3 + p]];
            for (int d = 0; d < DIM; d++)
                v[d] += (double)f[d];
        }
        double norm = 0;
        for (int d = 0; d < DIM; d++)
            norm += v[d] * v[d];
        norm = sqrt(norm);
        if (norm < 1e-12)
            norm = 1.0;
        for (int d = 0; d < DIM; d++)
            keys[(size_t)j * DIM + d] = (float)(v[d] / norm);
    }
    return keys;
}

static Blocks build_blocks(const uint8_t *doc, int len, const float *keys) {
    Blocks B;
    memset(&B, 0, sizeof(B));
    int nmax = len - 5;
    int nblk = nmax > SINK ? (nmax - SINK) / BLK : 0;
    if (nblk > MAXBLK) {
        fprintf(stderr, "too many blocks: %d\n", nblk);
        exit(1);
    }
    B.nblk = nblk;
    B.bsum = calloc((size_t)(nblk > 0 ? nblk : 1) * DIM, sizeof(float));
    B.bmean = calloc((size_t)(nblk > 0 ? nblk : 1) * DIM, sizeof(float));
    B.sdir = calloc((size_t)(nblk > 0 ? nblk : 1) * SUB * DIM, sizeof(float));
    B.bhist = calloc((size_t)(nblk > 0 ? nblk : 1) * V, sizeof(int));
    if (!B.bsum || !B.bmean || !B.sdir || !B.bhist) {
        perror("calloc blocks");
        exit(1);
    }
    for (int h = 0; h < nblk; h++) {
        int r0 = SINK + h * BLK;
        for (int r = 0; r < BLK; r++) {
            int j = 3 + r0 + r;
            const float *k = &keys[(size_t)j * DIM];
            for (int d = 0; d < DIM; d++)
                B.bsum[(size_t)h * DIM + d] += k[d];
            B.bhist[(size_t)h * V + doc[j + 1]]++;
        }
        for (int d = 0; d < DIM; d++)
            B.bmean[(size_t)h * DIM + d] = B.bsum[(size_t)h * DIM + d] / (float)BLK;
        for (int s = 0; s < SUB; s++) {
            double tmp[DIM] = {0};
            for (int t = 0; t < SUBSZ; t++) {
                int j = 3 + r0 + s * SUBSZ + t;
                const float *k = &keys[(size_t)j * DIM];
                for (int d = 0; d < DIM; d++)
                    tmp[d] += (double)k[d];
            }
            for (int d = 0; d < DIM; d++)
                B.sdir[((size_t)h * SUB + s) * DIM + d] = (float)(tmp[d] / SUBSZ);
        }
    }
    return B;
}

// HT tail estimator with jackknife variance, for one query and one proposal.
// proposal 0: 90% block-centroid mass / 10% uniform rows;
// proposal 1: uniform rows;
// proposal 2: 90% sub-block-centroid mass / 10% uniform rows.
static void sample_query(const Cfg *cfg, const double *w, int s0, int M,
                         const uint8_t *sel, const double *mlog, const double *slog,
                         double ZI, const double *histI, double Z, double ZT,
                         const uint8_t *doc, int target, int proposal,
                         uint64_t seed_base, const double *yexact, Stat *st) {
    int tb[MAXBLK], MT = 0;
    for (int b = 0; b < M; b++)
        if (!sel[b])
            tb[MT++] = b;
    if (MT == 0)
        return;
    int NS = proposal == 2 ? MT * SUB : MT;
    double omega[MAXSUB], pirow[MAXSUB], cdf[MAXSUB + 1];
    int rowbase[MAXSUB], rowsize[MAXSUB];
    double maxv = -1e300;
    if (proposal == 2) {
        for (int i = 0; i < MT; i++) {
            int b = tb[i];
            for (int sb = 0; sb < SUB; sb++) {
                int idx = i * SUB + sb;
                rowbase[idx] = s0 + b * BLK + sb * SUBSZ;
                rowsize[idx] = SUBSZ;
                double v = slog[b * SUB + sb];
                omega[idx] = v;
                maxv = fmax(maxv, v);
            }
        }
    } else {
        for (int i = 0; i < MT; i++) {
            rowbase[i] = s0 + tb[i] * BLK;
            rowsize[i] = BLK;
            omega[i] = mlog[tb[i]];
            maxv = fmax(maxv, omega[i]);
        }
    }
    double sumo = 0;
    for (int i = 0; i < NS; i++) {
        omega[i] = exp(omega[i] - maxv);
        sumo += omega[i];
    }
    for (int i = 0; i < NS; i++)
        omega[i] /= sumo;
    cdf[0] = 0;
    for (int i = 0; i < NS; i++) {
        double wb;
        if (proposal == 1)
            wb = 1.0 / NS;
        else
            wb = 0.9 * omega[i] + 0.1 / NS;
        pirow[i] = wb / rowsize[i];
        cdf[i + 1] = cdf[i] + wb;
    }
    if (fabs(cdf[NS] - 1.0) > 1e-9) {
        fprintf(stderr, "proposal does not sum to one: %.17g\n", cdf[NS]);
        exit(1);
    }
    // Chi-square divergence of the exact tail weights from this proposal.
    double sump2 = 0;
    for (int i = 0; i < NS; i++) {
        double sw2 = 0;
        for (int r = rowbase[i]; r < rowbase[i] + rowsize[i]; r++)
            sw2 += w[r] * w[r];
        sump2 += sw2 / (ZT * ZT) / pirow[i];
    }
    st->d2 += log(sump2);
    st->d2_n += 1;
    int S = cfg->samples;
    double tau = ZT / Z;
    st->tau += tau;
    st->vpred += tau * tau * (sump2 - 1.0) / S;
    double alpha = cfg->alpha;
    uint64_t seedmix = seed_base ^ ((uint64_t)(proposal + 1) * 0xd1b54a32d192ed03ULL);
    if (S > MAXS) {
        fprintf(stderr, "samples must be <= %d\n", MAXS);
        exit(1);
    }
    for (int draw = 0; draw < cfg->draws; draw++) {
        Rng rng = {seedmix ^ ((uint64_t)(draw + 1) * 0x9e3779b97f4a7c15ULL)};
        double sumg = 0, sumgh[V] = {0};
        double ws[MAXS], pis[MAXS];
        uint8_t vals[MAXS];
        for (int s = 0; s < S; s++) {
            double u = uniform01(&rng);
            int lo = 0, hi = NS - 1;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (u < cdf[mid + 1])
                    hi = mid;
                else
                    lo = mid + 1;
            }
            int i = lo;
            int lb = (int)(uniform01(&rng) * rowsize[i]);
            if (lb >= rowsize[i])
                lb = rowsize[i] - 1;
            int r = rowbase[i] + lb;
            double wt = w[r];
            double g = (wt / ZT) / pirow[i];
            sumg += g;
            uint8_t v = doc[r + 4];
            sumgh[v] += g;
            ws[s] = wt;
            pis[s] = pirow[i];
            vals[s] = v;
        }
        double Ztilde = ZI + (ZT / S) * sumg;
        if (!(Ztilde > 0)) {
            fprintf(stderr, "nonpositive Ztilde\n");
            exit(1);
        }
        double factor = (ZT / S) / Ztilde;
        double yhat[V];
        double l2 = 0, normy = 0;
        for (int b = 0; b < V; b++) {
            yhat[b] = histI[b] / Ztilde + factor * sumgh[b];
            double d = yhat[b] - yexact[b];
            l2 += d * d;
            normy += yhat[b] * yhat[b];
            st->yerr[b] += d;
        }
        l2 = sqrt(l2);
        double ytar = yhat[target];
        double psm = (1.0 - alpha) * ytar + alpha / V;
        double bpb = -log2(psm);
        double delta = Ztilde / Z - 1.0;
        double aa[MAXS];
        double asum = 0, asum_y = 0, sumsq = 0;
        for (int s = 0; s < S; s++) {
            aa[s] = ws[s] / (pis[s] * S * Ztilde);
            double yv = yhat[vals[s]];
            asum += aa[s];
            asum_y += aa[s] * yv;
            sumsq += aa[s] * aa[s] * (1.0 - 2.0 * yv + normy);
        }
        double a_by_val[V] = {0};
        for (int s = 0; s < S; s++)
            a_by_val[vals[s]] += aa[s];
        double norm_hist = 0;
        for (int b = 0; b < V; b++)
            norm_hist += a_by_val[b] * a_by_val[b];
        double sumpsi2 = norm_hist - 2.0 * asum * asum_y + asum * asum * normy;
        double se2_lit = (sumsq - sumpsi2) / (S - 1);
        if (se2_lit < 0)
            se2_lit = 0;
        // Standard delete-one jackknife for the vector sum uses S on the first term.
        double se2 = (S * sumsq - sumpsi2) / (S - 1);
        if (se2 < 0)
            se2 = 0;
        double se = sqrt(se2);
        st->cnt += 1;
        st->delta += delta;
        st->delta2 += delta * delta;
        st->absdelta += fabs(delta);
        st->l2 += l2;
        st->l2sq += l2 * l2;
        st->se += se;
        st->se2 += se2;
        st->se2_lit += se2_lit;
        st->bpb += bpb;
        for (int q = 0; q < 3; q++) {
            if (se <= EPS[q]) {
                st->pass[q] += 1;
                if (l2 > EPS[q])
                    st->miss[q] += 1;
            }
        }
    }
}

static uint8_t *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        exit(1);
    }
    if (fseek(f, 0, SEEK_END) || ftell(f) < 0) {
        perror("seek");
        exit(1);
    }
    long n = ftell(f);
    rewind(f);
    uint8_t *data = malloc((size_t)n + 1);
    if (!data || fread(data, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "read failed: %s\n", path);
        exit(1);
    }
    fclose(f);
    data[n] = 0;
    *size = (size_t)n;
    return data;
}

static int run_check(void) {
    // 1. Binary-counter cover properties, including the scattered-block case.
    Rng r = {0xc0ffee123456789ULL};
    for (int M = 0; M <= 63; M++) {
        for (int trial = 0; trial < 200; trial++) {
            uint8_t sel[MAXBLK] = {0};
            int ns = 0;
            if (M > 0)
                for (int b = 0; b < M; b++) {
                    sel[b] = (uint8_t)(uniform01(&r) < 0.15);
                    ns += sel[b];
                }
            Group g[MAXBLK];
            int ng = cover_unselected(M, sel, g);
            int seen[MAXBLK] = {0};
            for (int i = 0; i < ng; i++) {
                assert(g[i].len >= 1 && (g[i].len & (g[i].len - 1)) == 0);
                assert(g[i].start >= 0 && g[i].start + g[i].len <= M);
                for (int k = 0; k < g[i].len; k++) {
                    int b = g[i].start + k;
                    assert(!sel[b] && !seen[b]);
                    seen[b] = 1;
                }
            }
            for (int b = 0; b < M; b++)
                assert(seen[b] == (!sel[b]));
            (void)ns;
        }
    }
    {
        uint8_t sel[48] = {0};
        int picks[4] = {2, 13, 25, 37};
        for (int i = 0; i < 4; i++)
            sel[picks[i]] = 1;
        Group g[48];
        int ng = cover_unselected(48, sel, g);
        printf("scattered example: M=48 selected=4 popcount(M)=%d groups=%d\n",
               popcount_int(48), ng);
        assert(popcount_int(48) == 2 && ng > popcount_int(48));
    }

    // 2. Merge Jensen, exact token-KL identity, and Pinsker bound.
    enum { BS = 8, CATS = 8, MAXNB = 20 };
    double worst_ratio = 0, worst_kl_err = 0;
    for (int trial = 0; trial < 3000; trial++) {
        int nb = 1 + (int)(uniform01(&r) * MAXNB);
        double logits[MAXNB][BS], w[MAXNB][BS], Z = 0;
        int cat[MAXNB][BS], hist[MAXNB][CATS] = {{0}};
        double mx = -1e300;
        for (int b = 0; b < nb; b++)
            for (int k = 0; k < BS; k++) {
                logits[b][k] = (uniform01(&r) - 0.5) * 6.0;
                mx = fmax(mx, logits[b][k]);
            }
        for (int b = 0; b < nb; b++)
            for (int k = 0; k < BS; k++) {
                w[b][k] = exp(logits[b][k] - mx);
                Z += w[b][k];
                cat[b][k] = (int)(uniform01(&r) * CATS) % CATS;
                hist[b][cat[b][k]]++;
            }
        double y[CATS] = {0};
        for (int b = 0; b < nb; b++)
            for (int k = 0; k < BS; k++)
                y[cat[b][k]] += w[b][k] / Z;
        int keep[MAXNB];
        for (int b = 0; b < nb; b++)
            keep[b] = uniform01(&r) < 0.35;  // exact block, else merged
        double Zhat = 0, yhat[CATS] = {0}, kl_token = 0;
        for (int b = 0; b < nb; b++) {
            if (keep[b]) {
                for (int k = 0; k < BS; k++) {
                    Zhat += w[b][k];
                    yhat[cat[b][k]] += w[b][k];
                }
            } else {
                double mean = 0;
                for (int k = 0; k < BS; k++)
                    mean += logits[b][k];
                mean /= BS;
                double ew = exp(mean - mx);
                Zhat += BS * ew;
                for (int c = 0; c < CATS; c++)
                    yhat[c] += ew * (double)hist[b][c];
            }
        }
        double kl = log(Z / Zhat);
        for (int b = 0; b < nb; b++) {
            if (keep[b]) {
                for (int k = 0; k < BS; k++)
                    kl_token += (w[b][k] / Zhat) * kl;
            } else {
                double mean = 0;
                for (int k = 0; k < BS; k++)
                    mean += logits[b][k];
                mean /= BS;
                double ew = exp(mean - mx);
                for (int k = 0; k < BS; k++)
                    kl_token += (ew / Zhat) * log((ew / Zhat) / (w[b][k] / Z));
            }
        }
        double l2 = 0;
        for (int c = 0; c < CATS; c++) {
            double d = yhat[c] / Zhat - y[c];
            l2 += d * d;
        }
        l2 = sqrt(l2);
        assert(Zhat <= Z * (1.0 + 1e-10));
        double bound = sqrt(2.0 * kl);
        assert(l2 <= bound + 1e-9);
        assert(fabs(kl_token - kl) < 1e-8);
        worst_kl_err = fmax(worst_kl_err, fabs(kl_token - kl));
        worst_ratio = fmax(worst_ratio, l2 / (bound > 1e-12 ? bound : 1.0));
    }
    printf("merge checks: 3000 random instances passed; max |yhat-y|_2 / sqrt(2 KL)=%.4f; "
           "max |KL_token - log(Z/Zhat)|=%.2e\n",
           worst_ratio, worst_kl_err);

    // 3. HT unbiasedness and jackknife calibration (one categorical tail).
    {
        enum { MROWS = 300, CATS = 8, SS = 32 };
        double w[MROWS], pi[MROWS], Z = 0;
        uint8_t v[MROWS];
        double y[CATS] = {0};
        for (int i = 0; i < MROWS; i++) {
            w[i] = exp((uniform01(&r) - 0.5) * 3.0);
            Z += w[i];
            v[i] = (uint8_t)((int)(uniform01(&r) * CATS) % CATS);
            y[v[i]] += w[i];
        }
        for (int c = 0; c < CATS; c++)
            y[c] /= Z;
        double sum_pi = 0;
        for (int i = 0; i < MROWS; i++) {
            pi[i] = 0.05 + 0.95 * uniform01(&r);
            sum_pi += pi[i];
        }
        for (int i = 0; i < MROWS; i++)
            pi[i] /= sum_pi;
        double mean_z = 0, mean_z2 = 0, mean_y[CATS] = {0}, mean_l2sq = 0, mean_se2 = 0, mean_se2_lit = 0;
        for (int d = 0; d < CHECK_DRAWS; d++) {
            double sumg = 0, sumgh[CATS] = {0}, ws[SS], pis[SS];
            uint8_t vals[SS];
            for (int s = 0; s < SS; s++) {
                double u = uniform01(&r), acc = 0;
                int pick = MROWS - 1;
                for (int i = 0; i < MROWS; i++) {
                    acc += pi[i];
                    if (u <= acc) {
                        pick = i;
                        break;
                    }
                }
                double g = (w[pick] / Z) / pi[pick];
                sumg += g;
                sumgh[v[pick]] += g;
                ws[s] = w[pick];
                pis[s] = pi[pick];
                vals[s] = v[pick];
            }
            double Zt = sumg / SS;
            mean_z += Zt;
            mean_z2 += Zt * Zt;
            double yh[CATS];
            for (int c = 0; c < CATS; c++) {
                yh[c] = (sumgh[c] / SS) / Zt;
                mean_y[c] += yh[c];
            }
            double l2sq = 0, normy = 0;
            for (int c = 0; c < CATS; c++) {
                double diff = yh[c] - y[c];
                l2sq += diff * diff;
                normy += yh[c] * yh[c];
            }
            mean_l2sq += l2sq;
            double aa[SS], asum = 0, asum_y = 0, sumsq = 0;
            for (int s = 0; s < SS; s++) {
                aa[s] = ws[s] / (pis[s] * SS * Z * Zt);
                asum += aa[s];
                asum_y += aa[s] * yh[vals[s]];
                sumsq += aa[s] * aa[s] * (1.0 - 2.0 * yh[vals[s]] + normy);
            }
            double norm_hist = 0;
            for (int a = 0; a < SS; a++)
                for (int b = 0; b < SS; b++)
                    if (vals[a] == vals[b])
                        norm_hist += aa[a] * aa[b];
            double sumpsi2 = norm_hist - 2.0 * asum * asum_y + asum * asum * normy;
            double se2_lit = (sumsq - sumpsi2) / (SS - 1);
            if (se2_lit < 0)
                se2_lit = 0;
            double se2 = (SS * sumsq - sumpsi2) / (SS - 1);
            if (se2 < 0)
                se2 = 0;
            mean_se2 += se2;
            mean_se2_lit += se2_lit;
        }
        mean_z /= CHECK_DRAWS;
        mean_z2 /= CHECK_DRAWS;
        mean_l2sq /= CHECK_DRAWS;
        mean_se2 /= CHECK_DRAWS;
        mean_se2_lit /= CHECK_DRAWS;
        double se_z = sqrt(fmax(0, mean_z2 - mean_z * mean_z) / CHECK_DRAWS);
        double max_bias = 0;
        printf("HT check: E[Ztilde/Z]=%.6f (SE %.6f, z=%.2f vs 1), "
               "E||yhat-y||^2=%.6f, E[corrected jackknife s^2]=%.6f (ratio=%.3f), "
               "E[literal sheet s^2]=%.6f (ratio=%.3f)\n",
               mean_z, se_z, se_z > 0 ? (mean_z - 1.0) / se_z : 0, mean_l2sq, mean_se2,
               mean_se2 / fmax(mean_l2sq, 1e-12), mean_se2_lit,
               mean_se2_lit / fmax(mean_l2sq, 1e-12));
        assert(fabs(mean_z - 1.0) < 4.0 * se_z + 1e-5);
        for (int c = 0; c < CATS; c++) {
            mean_y[c] /= CHECK_DRAWS;
            max_bias = fmax(max_bias, fabs(mean_y[c] - y[c]));
            assert(fabs(mean_y[c] - y[c]) < 0.12);
        }
        printf("HT check: max |E[yhat]-y| over 8 categories=%.4f\n", max_bias);
        assert(mean_se2 / fmax(mean_l2sq, 1e-12) > 0.5);
        assert(mean_se2 / fmax(mean_l2sq, 1e-12) < 1.5);
    }
    printf("check: PASS\n");
    return 0;
}


static void sampling_report(FILE *fs, const char *name, const Stat *st,
                            double exact_tail) {
    double cnt = st->cnt;
    double mean_delta = cnt ? st->delta / cnt : 0;
    double var_delta = cnt > 1 ? st->delta2 / cnt - mean_delta * mean_delta : 0;
    double se_delta = cnt > 1 ? sqrt(fmax(0, var_delta) / cnt) : 0;
    double l2sq = cnt ? st->l2sq / cnt : 0;
    double se2 = cnt ? st->se2 / cnt : 0;
    double se2_sheet = cnt ? st->se2_lit / cnt : 0;
    double bias2 = 0;
    for (int b = 0; b < V; b++) {
        double m = cnt ? st->yerr[b] / cnt : 0;
        bias2 += m * m;
    }
    fprintf(fs, "%s:\n", name);
    fprintf(fs, "  queries=%ld draws=%ld mean_tail_mass_tau=%.4f query_D2_mean=%.4f "
                "mean_delta=%.6f (SE %.6f, z=%.2f) mean_abs_delta=%.6f bias_l2=%.6f\n",
            st->d2_n, (long)cnt, st->d2_n ? st->tau / st->d2_n : 0,
            st->d2_n ? st->d2 / st->d2_n : 0, mean_delta, se_delta,
            se_delta > 0 ? mean_delta / se_delta : 0,
            cnt ? st->absdelta / cnt : 0, sqrt(bias2));
    fprintf(fs, "  mean_delta2=%.6f predicted_delta2=%.6f "
                "(tau^2(exp(D2)-1)/S)\n",
            cnt ? st->delta2 / cnt : 0, st->d2_n ? st->vpred / st->d2_n : 0);
    fprintf(fs, "  mean_l2=%.6f rms_l2=%.6f mean_deterministic_l2=%.6f "
                "mean_jackknife_se=%.6f\n",
            cnt ? st->l2 / cnt : 0, sqrt(l2sq), sqrt(bias2), cnt ? st->se / cnt : 0);
    fprintf(fs, "  mean_l2sq=%.6f mean_corrected_se2=%.6f ratio_corrected=%.3f "
                "mean_sheet_literal_se2=%.6f ratio_sheet_literal=%.3f\n",
            l2sq, se2, l2sq > 0 ? se2 / l2sq : 0, se2_sheet,
            l2sq > 0 ? se2_sheet / l2sq : 0);
    fprintf(fs, "  mean_bpb=%.6f delta_vs_exact=%.6f\n",
            cnt ? st->bpb / cnt : 0, cnt ? st->bpb / cnt - exact_tail : 0);
    for (int e = 0; e < 3; e++)
        fprintf(fs, "  se_gate_eps=%.2f: pass=%ld/%ld (%.2f%%) miss=%ld\n", EPS[e],
                (long)st->pass[e], (long)cnt,
                cnt ? 100.0 * st->pass[e] / cnt : 0, (long)st->miss[e]);
}

static void usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s [--check] [--corpus PATH] [--out DIR] [--docs N] [--len N]\n"
            "          [--draws N] [--samples N] [--beta X] [--alpha X]\n",
            argv0);
}

int main(int argc, char **argv) {
    Cfg cfg = {"data/blood_val.bin", "runs/tail", 16, 4096, 16, 16, 8.0, 0.01};
    int check = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--check"))
            check = 1;
        else if (!strcmp(argv[i], "--corpus") && i + 1 < argc)
            cfg.corpus = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc)
            cfg.out = argv[++i];
        else if (!strcmp(argv[i], "--docs") && i + 1 < argc)
            cfg.docs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--len") && i + 1 < argc)
            cfg.len = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--draws") && i + 1 < argc)
            cfg.draws = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--samples") && i + 1 < argc)
            cfg.samples = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--beta") && i + 1 < argc)
            cfg.beta = atof(argv[++i]);
        else if (!strcmp(argv[i], "--alpha") && i + 1 < argc)
            cfg.alpha = atof(argv[++i]);
        else {
            usage(argv[0]);
            return 2;
        }
    }
    if (cfg.docs < 1 || cfg.len < 600 || cfg.len > 20000 || cfg.draws < 1 ||
        cfg.samples < 2 || cfg.samples > MAXS || cfg.beta <= 0 || cfg.alpha <= 0 ||
        cfg.alpha >= 1) {
        usage(argv[0]);
        return 2;
    }
    init_feat();
    if (check)
        return run_check();

    size_t size;
    uint8_t *corpus = read_file(cfg.corpus, &size);
    const uint8_t *starts[512];
    int lens[512], doc_ids[512], nfound = 0;
    int start = 0, docno = 0;
    for (size_t i = 0; i <= size; i++) {
        if (i == size || corpus[i] == 0) {
            int dl = (int)(i - (size_t)start);
            if (dl >= cfg.len && nfound < cfg.docs && nfound < 512) {
                starts[nfound] = corpus + start;
                lens[nfound] = cfg.len;
                doc_ids[nfound] = docno;
                nfound++;
            }
            start = (int)i + 1;
            docno++;
        }
    }
    if (nfound < cfg.docs) {
        fprintf(stderr, "only %d eligible documents (need %d)\n", nfound, cfg.docs);
        return 1;
    }

    char path[1024];
    snprintf(path, sizeof(path), "%s/per_query.csv", cfg.out);
    FILE *fq = fopen(path, "w");
    snprintf(path, sizeof(path), "%s/per_doc.csv", cfg.out);
    FILE *fd = fopen(path, "w");
    if (!fq || !fd) {
        perror("open outputs");
        return 1;
    }
    fprintf(fq,
            "doc,t,n,M,H_rows,sel_blocks,groups,popcount_M,read_rows_exact,"
            "read_entries_merge,kl,l2_merge,bpb_exact,bpb_merge,"
            "gate05,gate10,gate20,miss05,miss10,miss20,"
            "sampB_mean_delta,sampB_mean_l2,sampB_mean_bpb,sampB_mean_se,"
            "sampU_mean_delta,sampU_mean_l2,sampU_mean_bpb,sampU_mean_se,"
            "sampS_mean_delta,sampS_mean_l2,sampS_mean_bpb,sampS_mean_se\n");
    fprintf(fd,
            "doc,queries,queries_M,queries_tail,exact_bpb_all,exact_bpb_M,"
            "merge_bpb_M,merge_l2_M,merge_kl_M,exact_bpb_tail,groups_mean_M,"
            "popcount_viol_M,read_rows_exact_M,total_rows_M,"
            "sampB_bpb,sampS_bpb,sampU_bpb,sampB_l2,sampS_l2,sampU_l2,"
            "sampB_se,sampS_se,sampU_se\n");

    long Q = 0, Qmid = 0, Qtail = 0;
    double exact_bpb_sum = 0, exact_mid_bpb_sum = 0, exact_tail_bpb_sum = 0;
    double merge_bpb_sum = 0, merge_l2_sum = 0, merge_kl_sum = 0;
    double merge_l2_max = 0, merge_kl_max = 0;
    double hrows_sum = 0, sel_sum = 0, groups_sum = 0, read_rows_sum = 0;
    int groups_max = 0;
    double read_entries_sum = 0, rows_total_sum = 0, M_sum = 0;
    long jensen_viol = 0, pinsker_viol = 0, popcount_viol = 0;
    long gate_pass[3] = {0}, gate_miss[3] = {0}, actual_le[3] = {0};
    long gate_pass_tail[3] = {0}, gate_miss_tail[3] = {0}, actual_le_tail[3] = {0};
    long zero_tail = 0;
    double merge_tail_bpb_sum = 0, merge_tail_l2_sum = 0, merge_tail_kl_sum = 0;
    double popcount_sum = 0;
    Stat sb, su, ss;
    stat_init(&sb);
    stat_init(&su);
    stat_init(&ss);
    double merge_bpb_exact_delta_max = 0;

    for (int di = 0; di < cfg.docs; di++) {
        const uint8_t *doc = starts[di];
        int L = lens[di];
        float *keys = build_keys(doc, L);
        Blocks B = build_blocks(doc, L, keys);
        int nmax = L - 5;
        double *w = malloc((size_t)nmax * sizeof(double));
        double *mlog = malloc((size_t)MAXBLK * sizeof(double));
        double *slog = malloc((size_t)MAXSUB * sizeof(double));
        double *yexact = malloc(V * sizeof(double));
        if (!w || !mlog || !slog || !yexact) {
            perror("malloc query arrays");
            return 1;
        }
        double doc_exact_bpb = 0, doc_exact_mid_bpb = 0, doc_exact_tail_bpb = 0;
        double doc_merge_bpb = 0;
        double doc_l2 = 0, doc_kl = 0;
        double doc_groups = 0, doc_read_rows = 0, doc_total_rows = 0;
        long doc_q = 0, doc_qtail = 0, doc_mid = 0, doc_popviol = 0;
        Stat db, du, ds;
        stat_init(&db);
        stat_init(&du);
        stat_init(&ds);

        for (int t = 4; t <= L - 2; t++) {
            int n = t - 3;
            const float *q = &keys[(size_t)t * DIM];
            double mx = -1e300;
            for (int r = 0; r < n; r++) {
                const float *k = &keys[(size_t)(3 + r) * DIM];
                double lg = cfg.beta * dotf(q, k, DIM);
                if (r == 0 || lg > mx)
                    mx = lg;
                w[r] = lg;  // temporarily store logits in w
            }
            double Z = 0;
            double hist[V] = {0};
            for (int r = 0; r < n; r++) {
                double lg = w[r];
                double wt = exp(lg - mx);
                w[r] = wt;
                Z += wt;
                hist[doc[r + 4]] += wt;
            }
            for (int b = 0; b < V; b++)
                yexact[b] = hist[b] / Z;
            int target = doc[t + 1];
            double psm = (1.0 - cfg.alpha) * yexact[target] + cfg.alpha / V;
            double bpb_exact = -log2(psm);
            exact_bpb_sum += bpb_exact;
            doc_exact_bpb += bpb_exact;
            Q++;
            doc_q++;

            int s0 = n < SINK ? n : SINK;
            int mid = n - s0;
            int M = (mid + BLK - 1) / BLK - WLOC;
            if (M < 0)
                M = 0;
            int a = s0 + M * BLK;
            int Hrows = s0 + (n - a);
            int nsel = 0, ng = 0, popc = popcount_int((unsigned)M);
            int read_rows = Hrows, read_ent = Hrows;
            double kl = 0, l2m = 0, bpb_merge = bpb_exact;
            int gpass[3] = {0}, gmiss[3] = {0};
            uint8_t sel[MAXBLK] = {0};
            Stat qb, qu, qs;
            stat_init(&qb);
            stat_init(&qu);
            stat_init(&qs);
            if (M > 0) {
                double score[MAXBLK];
                for (int b = 0; b < M; b++) {
                    double best = -1e300;
                    for (int s = 0; s < SUB; s++) {
                        double sc = dotf(q, &B.sdir[((size_t)b * SUB + s) * DIM], DIM);
                        if (sc > best)
                            best = sc;
                        slog[b * SUB + s] = cfg.beta * sc;
                    }
                    score[b] = best;
                    mlog[b] = cfg.beta * dotf(q, &B.bmean[(size_t)b * DIM], DIM);
                }
                nsel = M < KMAX ? M : KMAX;
                for (int k = 0; k < nsel; k++) {
                    int bestb = -1;
                    for (int b = 0; b < M; b++) {
                        if (sel[b])
                            continue;
                        if (bestb < 0 || score[b] > score[bestb] ||
                            (score[b] == score[bestb] && b < bestb))
                            bestb = b;
                    }
                    sel[bestb] = 1;
                }
                double ZT = 0, histT[V] = {0};
                for (int b = 0; b < M; b++) {
                    if (sel[b])
                        continue;
                    for (int rr = 0; rr < BLK; rr++) {
                        int r = s0 + b * BLK + rr;
                        ZT += w[r];
                        histT[doc[r + 4]] += w[r];
                    }
                }
                double ZI = Z - ZT;
                double histI[V];
                for (int b = 0; b < V; b++)
                    histI[b] = hist[b] - histT[b];
                Group grp[MAXBLK];
                ng = cover_unselected(M, sel, grp);
                double Zhat_tail = 0, mhist[V] = {0};
                int covered = 0;
                for (int gi = 0; gi < ng; gi++) {
                    int hs = grp[gi].start, hg = grp[gi].len;
                    covered += hg;
                    double sm = 0;
                    int hg_hist[V] = {0};
                    for (int h = hs; h < hs + hg; h++) {
                        sm += mlog[h];
                        for (int b = 0; b < V; b++)
                            hg_hist[b] += B.bhist[(size_t)h * V + b];
                    }
                    double ew = exp(sm / hg - mx);
                    Zhat_tail += (double)(hg * BLK) * ew;
                    for (int b = 0; b < V; b++)
                        mhist[b] += ew * (double)hg_hist[b];
                }
                if (covered != (M - nsel)) {
                    fprintf(stderr, "cover mismatch M=%d nsel=%d covered=%d\n", M, nsel,
                            covered);
                    return 1;
                }
                double Zhat = ZI + Zhat_tail;
                if (Zhat > Z * (1.0 + 1e-9))
                    jensen_viol++;
                if (Zhat > Z)
                    Zhat = Z;
                kl = log(Z / Zhat);
                double yhat[V];
                double l2sq = 0;
                for (int b = 0; b < V; b++) {
                    yhat[b] = (histI[b] + mhist[b]) / Zhat;
                    double d = yhat[b] - yexact[b];
                    l2sq += d * d;
                }
                l2m = sqrt(l2sq);
                double bound = sqrt(2.0 * kl);
                if (l2m > bound + 1e-6)
                    pinsker_viol++;
                psm = (1.0 - cfg.alpha) * yhat[target] + cfg.alpha / V;
                bpb_merge = -log2(psm);
                read_rows = Hrows + nsel * BLK;
                read_ent = read_rows + ng;

                int MT = M - nsel;
                if (MT > 0) {
                    uint64_t seed_base = ((uint64_t)(doc_ids[di] + 1) << 40) ^
                                         ((uint64_t)t << 8) ^ 0x7461696cULL;
                    sample_query(&cfg, w, s0, M, sel, mlog, slog, ZI, histI, Z, ZT,
                                 doc, target, 0, seed_base, yexact, &qb);
                    sample_query(&cfg, w, s0, M, sel, mlog, slog, ZI, histI, Z, ZT,
                                 doc, target, 1, seed_base, yexact, &qu);
                    sample_query(&cfg, w, s0, M, sel, mlog, slog, ZI, histI, Z, ZT,
                                 doc, target, 2, seed_base, yexact, &qs);
                } else {
                    zero_tail++;
                }
                // Merge metrics cover every query with M > 0 (MT == 0 is exact).
                Qmid++;
                doc_mid++;
                exact_mid_bpb_sum += bpb_exact;
                doc_exact_mid_bpb += bpb_exact;
                merge_bpb_sum += bpb_merge;
                merge_l2_sum += l2m;
                merge_kl_sum += kl;
                merge_l2_max = fmax(merge_l2_max, l2m);
                merge_kl_max = fmax(merge_kl_max, kl);
                double bdiff = fabs(bpb_merge - bpb_exact);
                merge_bpb_exact_delta_max = fmax(merge_bpb_exact_delta_max, bdiff);
                for (int e = 0; e < 3; e++) {
                    if (kl <= EPS[e] * EPS[e] / 2.0) {
                        gate_pass[e]++;
                        if (l2m > EPS[e]) {
                            gate_miss[e]++;
                            gmiss[e] = 1;
                        }
                    }
                    gpass[e] = kl <= EPS[e] * EPS[e] / 2.0;
                    if (l2m <= EPS[e])
                        actual_le[e]++;
                }
                hrows_sum += Hrows;
                sel_sum += nsel;
                groups_sum += ng;
                if (ng > groups_max)
                    groups_max = ng;
                read_rows_sum += read_rows;
                read_entries_sum += read_ent;
                rows_total_sum += n;
                M_sum += M;
                popcount_sum += popc;
                if (ng > popc)
                    popcount_viol++;
                doc_groups += ng;
                doc_read_rows += read_rows;
                doc_total_rows += n;
                doc_merge_bpb += bpb_merge;
                doc_l2 += l2m;
                doc_kl += kl;

                if (qb.cnt > 0 || qu.cnt > 0 || qs.cnt > 0) {
                    // Sampling arms cover queries with an unselected tail (MT > 0).
                    Qtail++;
                    doc_qtail++;
                    exact_tail_bpb_sum += bpb_exact;
                    doc_exact_tail_bpb += bpb_exact;
                    merge_tail_bpb_sum += bpb_merge;
                    merge_tail_l2_sum += l2m;
                    merge_tail_kl_sum += kl;
                    for (int e = 0; e < 3; e++) {
                        if (kl <= EPS[e] * EPS[e] / 2.0) {
                            gate_pass_tail[e]++;
                            if (l2m > EPS[e]) {
                                gate_miss_tail[e]++;
                                gmiss[e] = 1;
                            }
                        }
                        if (l2m <= EPS[e])
                            actual_le_tail[e]++;
                    }
                    stat_add_stat(&sb, &qb);
                    stat_add_stat(&su, &qu);
                    stat_add_stat(&ss, &qs);
                    stat_add_stat(&db, &qb);
                    stat_add_stat(&du, &qu);
                    stat_add_stat(&ds, &qs);
                }
            }
            doc_popviol += (M > 0 && ng > popc);
            fprintf(fq,
                    "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,"
                    "%d,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,"
                    "%.9g,%.9g,%.9g,%.9g\n",
                    di, t, n, M, Hrows, nsel, ng, popc, read_rows, read_ent, kl, l2m,
                    bpb_exact, bpb_merge, gpass[0], gpass[1], gpass[2], gmiss[0],
                    gmiss[1], gmiss[2],
                    qb.cnt > 0 ? qb.delta / qb.cnt : 0.0,
                    qb.cnt > 0 ? qb.l2 / qb.cnt : 0.0,
                    qb.cnt > 0 ? qb.bpb / qb.cnt : 0.0,
                    qb.cnt > 0 ? qb.se / qb.cnt : 0.0,
                    qu.cnt > 0 ? qu.delta / qu.cnt : 0.0,
                    qu.cnt > 0 ? qu.l2 / qu.cnt : 0.0,
                    qu.cnt > 0 ? qu.bpb / qu.cnt : 0.0,
                    qu.cnt > 0 ? qu.se / qu.cnt : 0.0,
                    qs.cnt > 0 ? qs.delta / qs.cnt : 0.0,
                    qs.cnt > 0 ? qs.l2 / qs.cnt : 0.0,
                    qs.cnt > 0 ? qs.bpb / qs.cnt : 0.0,
                    qs.cnt > 0 ? qs.se / qs.cnt : 0.0);
        }
        fprintf(fd, "%d,%ld,%ld,%ld,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%ld,"
                "%.1f,%.1f,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
                di, doc_q, doc_mid, doc_qtail, doc_exact_bpb / doc_q,
                doc_mid ? doc_exact_mid_bpb / doc_mid : 0.0,
                doc_mid ? doc_merge_bpb / doc_mid : 0.0,
                doc_mid ? doc_l2 / doc_mid : 0.0, doc_mid ? doc_kl / doc_mid : 0.0,
                doc_qtail ? doc_exact_tail_bpb / doc_qtail : 0.0,
                doc_mid ? doc_groups / doc_mid : 0.0, doc_popviol, doc_read_rows,
                doc_total_rows, db.cnt ? db.bpb / db.cnt : 0.0,
                ds.cnt ? ds.bpb / ds.cnt : 0.0, du.cnt ? du.bpb / du.cnt : 0.0,
                db.cnt ? db.l2 / db.cnt : 0.0, ds.cnt ? ds.l2 / ds.cnt : 0.0,
                du.cnt ? du.l2 / du.cnt : 0.0, db.cnt ? db.se / db.cnt : 0.0,
                ds.cnt ? ds.se / ds.cnt : 0.0, du.cnt ? du.se / du.cnt : 0.0);
        free(w);
        free(mlog);
        free(slog);
        free(yexact);
        free(B.bsum);
        free(B.bmean);
        free(B.sdir);
        free(B.bhist);
        free(keys);
    }
    fclose(fq);
    fclose(fd);

    snprintf(path, sizeof(path), "%s/summary.txt", cfg.out);
    FILE *fs = fopen(path, "w");
    snprintf(path, sizeof(path), "%s/metrics.csv", cfg.out);
    FILE *fm = fopen(path, "w");
    if (!fs || !fm) {
        perror("open summary");
        return 1;
    }
    double merge_mean_l2 = Qmid ? merge_l2_sum / Qmid : 0;
    double merge_mean_kl = Qmid ? merge_kl_sum / Qmid : 0;
    double exact_mid = Qmid ? exact_mid_bpb_sum / Qmid : 0;
    double exact_tail = Qtail ? exact_tail_bpb_sum / Qtail : 0;
    double sb_mean_delta = sb.cnt ? sb.delta / sb.cnt : 0;
    double sb_var_delta = sb.cnt > 1 ? sb.delta2 / sb.cnt - sb_mean_delta * sb_mean_delta : 0;
    double sb_se_delta = sb.cnt > 1 ? sqrt(fmax(0, sb_var_delta) / sb.cnt) : 0;
    double su_mean_delta = su.cnt ? su.delta / su.cnt : 0;
    double su_var_delta = su.cnt > 1 ? su.delta2 / su.cnt - su_mean_delta * su_mean_delta : 0;
    double su_se_delta = su.cnt > 1 ? sqrt(fmax(0, su_var_delta) / su.cnt) : 0;
    double ss_mean_delta = ss.cnt ? ss.delta / ss.cnt : 0;
    double ss_var_delta = ss.cnt > 1 ? ss.delta2 / ss.cnt - ss_mean_delta * ss_mean_delta : 0;
    double ss_se_delta = ss.cnt > 1 ? sqrt(fmax(0, ss_var_delta) / ss.cnt) : 0;

    fprintf(fs, "flat-attention tail ablation (signed: DeepSeek)\n");
    fprintf(fs, "corpus=%s docs=%d window_len=%d beta=%.3f alpha=%.4f\n", cfg.corpus,
            cfg.docs, cfg.len, cfg.beta, cfg.alpha);
    fprintf(fs, "config: D=%d B=%d sub=%d sink=%d W_local=%d k_s=%d k_g=%d draws=%d samples=%d\n",
            DIM, BLK, SUB, SINK, WLOC, KSEL, KGRP, cfg.draws, cfg.samples);
    fprintf(fs, "queries=%ld queries_with_M>0=%ld queries_with_unselected_tail=%ld\n",
            Q, Qmid, Qtail);
    fprintf(fs, "exact_bpb=%.6f (all queries) exact_mid_bpb=%.6f (M>0) "
                "exact_tail_bpb=%.6f (unselected tail exists)\n",
            exact_bpb_sum / Q, exact_mid, exact_tail);
    fprintf(fs, "merge_bpb=%.6f delta_vs_exact=%.6f (over %ld queries with M>0)\n",
            merge_bpb_sum / Qmid, merge_bpb_sum / Qmid - exact_mid, Qmid);
    fprintf(fs, "merge: mean_l2=%.6f max_l2=%.6f mean_kl_nats=%.6f max_kl_nats=%.6f\n",
            merge_mean_l2, merge_l2_max, merge_mean_kl, merge_kl_max);
    fprintf(fs, "merge_tail_only: bpb=%.6f delta_vs_exact_tail=%.6f mean_l2=%.6f "
                "mean_kl_nats=%.6f\n",
            Qtail ? merge_tail_bpb_sum / Qtail : 0,
            Qtail ? merge_tail_bpb_sum / Qtail - exact_tail : 0,
            Qtail ? merge_tail_l2_sum / Qtail : 0,
            Qtail ? merge_tail_kl_sum / Qtail : 0);
    fprintf(fs, "merge_checks: jensen_violations=%ld pinsker_violations=%ld\n", jensen_viol,
            pinsker_viol);
    fprintf(fs, "groups: mean=%.3f mean_popcount(M)=%.3f max=%d "
                "popcount_violations=%ld of %ld (%.2f%%)\n",
            Qmid ? groups_sum / Qmid : 0, Qmid ? popcount_sum / Qmid : 0, groups_max,
            popcount_viol, Qmid, Qmid ? 100.0 * popcount_viol / Qmid : 0);
    fprintf(fs, "reads: mean_exact_rows=%.1f of mean_rows=%.1f (%.2f%%); "
                "mean_read_entries_merge=%.2f; mean_M=%.2f; mean_H_rows=%.1f; mean_selected_blocks=%.2f\n",
            Qmid ? read_rows_sum / Qmid : 0,
            Qmid ? rows_total_sum / Qmid : 0,
            rows_total_sum ? 100.0 * read_rows_sum / rows_total_sum : 0,
            Qmid ? read_entries_sum / Qmid : 0, Qmid ? M_sum / Qmid : 0,
            Qmid ? hrows_sum / Qmid : 0, Qmid ? sel_sum / Qmid : 0);
    for (int e = 0; e < 3; e++)
        fprintf(fs, "merge_gate_all_M>0 eps=%.2f: pass=%ld/%ld (%.2f%%) actual_le=%ld (%.2f%%) miss=%ld\n",
                EPS[e], gate_pass[e], Qmid, Qmid ? 100.0 * gate_pass[e] / Qmid : 0,
                actual_le[e], Qmid ? 100.0 * actual_le[e] / Qmid : 0, gate_miss[e]);
    for (int e = 0; e < 3; e++)
        fprintf(fs, "merge_gate_tail_only eps=%.2f: pass=%ld/%ld (%.2f%%) actual_le=%ld (%.2f%%) miss=%ld\n",
                EPS[e], gate_pass_tail[e], Qtail, Qtail ? 100.0 * gate_pass_tail[e] / Qtail : 0,
                actual_le_tail[e], Qtail ? 100.0 * actual_le_tail[e] / Qtail : 0,
                gate_miss_tail[e]);
    sampling_report(fs, "block_sampling (90% block-centroid mass / 10% uniform rows)", &sb,
                    exact_tail);
    sampling_report(fs, "subblock_sampling (90% sub-block-centroid mass / 10% uniform rows)",
                    &ss, exact_tail);
    sampling_report(fs, "uniform_sampling", &su, exact_tail);
    fprintf(fs, "zero_tail_middle_queries=%ld\n", zero_tail);

    fprintf(fm, "metric,value\n");
    fprintf(fm, "docs,%d\nwindow_len,%d\nqueries,%ld\nqueries_with_M_gt_0,%ld\n"
                "queries_with_unselected_tail,%ld\nbeta,%.6f\nalpha,%.6f\n",
            cfg.docs, cfg.len, Q, Qmid, Qtail, cfg.beta, cfg.alpha);
    fprintf(fm, "exact_bpb,%.9g\nexact_mid_bpb,%.9g\nexact_tail_bpb,%.9g\n"
                "merge_bpb,%.9g\nmerge_mean_l2,%.9g\nmerge_mean_kl_nats,%.9g\n"
                "merge_tail_bpb,%.9g\nmerge_tail_mean_l2,%.9g\nmerge_tail_mean_kl_nats,%.9g\n",
            exact_bpb_sum / Q, exact_mid, exact_tail, merge_bpb_sum / Qmid, merge_mean_l2,
            merge_mean_kl, Qtail ? merge_tail_bpb_sum / Qtail : 0,
            Qtail ? merge_tail_l2_sum / Qtail : 0, Qtail ? merge_tail_kl_sum / Qtail : 0);
    fprintf(fm, "jensen_violations,%ld\npinsker_violations,%ld\npopcount_violations,%ld\n"
                "groups_mean,%.9g\npopcount_mean,%.9g\n",
            jensen_viol, pinsker_viol, popcount_viol, Qmid ? groups_sum / Qmid : 0,
            Qmid ? popcount_sum / Qmid : 0);
    fprintf(fm, "block_sampling_mean_delta,%.9g\nblock_sampling_se_delta,%.9g\n"
                "block_sampling_mean_l2,%.9g\nblock_sampling_mean_bpb,%.9g\n"
                "block_sampling_mean_se,%.9g\nblock_sampling_mean_l2sq,%.9g\n"
                "block_sampling_mean_se2,%.9g\nblock_sampling_mean_sheet_literal_se2,%.9g\n",
            sb_mean_delta, sb_se_delta, sb.cnt ? sb.l2 / sb.cnt : 0,
            sb.cnt ? sb.bpb / sb.cnt : 0, sb.cnt ? sb.se / sb.cnt : 0,
            sb.cnt ? sb.l2sq / sb.cnt : 0, sb.cnt ? sb.se2 / sb.cnt : 0,
            sb.cnt ? sb.se2_lit / sb.cnt : 0);
    fprintf(fm, "subblock_sampling_mean_delta,%.9g\nsubblock_sampling_se_delta,%.9g\n"
                "subblock_sampling_mean_l2,%.9g\nsubblock_sampling_mean_bpb,%.9g\n"
                "subblock_sampling_mean_se,%.9g\nsubblock_sampling_mean_l2sq,%.9g\n"
                "subblock_sampling_mean_se2,%.9g\nsubblock_sampling_mean_sheet_literal_se2,%.9g\n",
            ss_mean_delta, ss_se_delta, ss.cnt ? ss.l2 / ss.cnt : 0,
            ss.cnt ? ss.bpb / ss.cnt : 0, ss.cnt ? ss.se / ss.cnt : 0,
            ss.cnt ? ss.l2sq / ss.cnt : 0, ss.cnt ? ss.se2 / ss.cnt : 0,
            ss.cnt ? ss.se2_lit / ss.cnt : 0);
    fprintf(fm, "uniform_sampling_mean_delta,%.9g\nuniform_sampling_se_delta,%.9g\n"
                "uniform_sampling_mean_l2,%.9g\nuniform_sampling_mean_bpb,%.9g\n"
                "uniform_sampling_mean_se,%.9g\nuniform_sampling_mean_l2sq,%.9g\n"
                "uniform_sampling_mean_se2,%.9g\nuniform_sampling_mean_sheet_literal_se2,%.9g\n",
            su_mean_delta, su_se_delta, su.cnt ? su.l2 / su.cnt : 0,
            su.cnt ? su.bpb / su.cnt : 0, su.cnt ? su.se / su.cnt : 0,
            su.cnt ? su.l2sq / su.cnt : 0, su.cnt ? su.se2 / su.cnt : 0,
            su.cnt ? su.se2_lit / su.cnt : 0);
    fclose(fs);
    fclose(fm);
    printf("wrote %s/{summary.txt,metrics.csv,per_doc.csv,per_query.csv}\n", cfg.out);
    printf("exact_bpb=%.6f merge_bpb=%.6f merge_mean_l2=%.6f merge_mean_kl=%.6f "
           "block_samp_bpb=%.6f subblock_samp_bpb=%.6f uniform_samp_bpb=%.6f\n",
           exact_bpb_sum / Q, merge_bpb_sum / Qmid, merge_mean_l2, merge_mean_kl,
           sb.cnt ? sb.bpb / sb.cnt : 0, ss.cnt ? ss.bpb / ss.cnt : 0,
           su.cnt ? su.bpb / su.cnt : 0);
    free(corpus);
    return 0;
}
