// Empirical GPU evaluation of Exact Dual Woodbury .srls shard fusion:
//   Mode 'split': 64 files >= 4097 B; compile [0..1024) and [1024..2048)
//                 separately, merge algebraically on CPU (union & convex),
//                 score [2048..4096) vs ground-truth full [0..2048) shard.
//   Mode 'pkg':   Leave-one-out cross-file Blood package transfer across all
//                 multi-file packages (>= 2 files of length >= 2049 B).
//                 Compares mute, live, foreign_pkg_merged, same_pkg_1,
//                 same_pkg_merged, same_pkg_live, foreign_pkg_live.
#include "shared.h"
#include "../fast/v6_engine.h"
#include "../fast/v6_shard.h"
#include "woodbury_merge.h"

enum { SPAN = 2048, HALF = 1024, MAX_DOCS = 1024 };

static int pred6(const float *a) { int i = 0; for (int j = 1; j < 256; j++) if (a[j] > a[i]) i = j; return i; }
static double nll6(const float *a, int y, int *hit) {
    int j = pred6(a);
    *hit += (j == y);
    double m = a[j], s = 0;
    for (int k = 0; k < 256; k++) s += exp(a[k] - m);
    double l = (m - a[y] + log(s)) / LN2;
    assert(isfinite(l) && l >= 0);
    return l;
}
static double score_span(VEngine *e, const uint8_t *p, int len, double *first256, int *hit) {
    double bits = 0.0;
    *first256 = 0.0; *hit = 0;
    float v[VT * 256]; int tok[VT];
    for (int j = 0; j < len; j += VT) {
        int n = len - j < VT ? len - j : VT;
        for (int i = 0; i < n; i++) tok[i] = p[j + i];
        vrun(e, tok, n, v, NULL);
        for (int i = 0; i < n; i++) {
            double a = nll6(v + i * 256, p[j + i + 1], hit);
            bits += a;
            if (j + i < 256) *first256 += a;
        }
    }
    return bits;
}
static void install_mem(VEngine *e, const VMemory *mem, int live) {
    vreset(e, live ? 1 : 2);
    CU_CHK(FC.cuMemcpyHtoDAsync(VS_PTR(e, memory), mem, sizeof *mem, e->stream));
    CU_CHK(FC.cuStreamSynchronize(e->stream));
}

typedef struct {
    int id;
    const uint8_t *p;
    size_t len;
    char pkg[64];
} DocInfo;

static void extract_pkg(const uint8_t *p, size_t len, char out[64]) {
    size_t nl = 0;
    while (nl < len && p[nl] != '\n') nl++;
    const char *s = (const char *)p;
    size_t off = 0;
    if (nl > 9 && !memcmp(s, "// file: ", 9)) off = 9;
    int slashes = 0;
    size_t k = 0;
    for (size_t i = off; i < nl && k + 1 < 64; i++) {
        char c = s[i];
        if (c == '\r' || c == ' ') break;
        if (c == '/' && ++slashes == 2) break;
        out[k++] = c;
    }
    out[k] = 0;
}

static void bootstrap_delta(const double *delta, int n, double *mean, double *lo, double *hi, int *wins) {
    double s = 0; int w = 0;
    for (int i = 0; i < n; i++) { s += delta[i]; if (delta[i] > 0) w++; }
    *mean = s / n; *wins = w;
    double *boot = malloc(20000 * sizeof(double)); assert(boot);
    uint32_t st = 0x672b9980u;
    for (int b = 0; b < 20000; b++) {
        double g = 0;
        for (int i = 0; i < n; i++) {
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            int idx = (int)((uint64_t)st * (uint64_t)n / 4294967296ULL);
            g += delta[idx];
        }
        boot[b] = g / n;
    }
    // Simple qsort
    for (int gap = 10000; gap > 0; gap /= 2)
        for (int i = gap; i < 20000; i++) {
            double tmp = boot[i]; int j = i;
            for (; j >= gap && boot[j - gap] > tmp; j -= gap) boot[j] = boot[j - gap];
            boot[j] = tmp;
        }
    *lo = boot[499]; *hi = boot[19499];
    free(boot);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: pkg_shards split|pkg CHECKPOINT val|test OUT.csv [limit=64]\n");
        return 1;
    }
    int is_split = !strcmp(argv[1], "split"), is_pkg = !strcmp(argv[1], "pkg");
    if (!is_split && !is_pkg) { fprintf(stderr, "Mode must be split or pkg\n"); return 1; }
    int limit = argc > 5 ? atoi(argv[5]) : (is_split ? 64 : 256);

    Hash6 model_hash; filehash6(argv[2], model_hash);
    init_driver(); Model m; from_ckpt(&m, argv[2]);
    assert(m.cfg.use_ridge);
    float rl_host[VH];
    CU_CHK(G.cuMemcpyDtoH(rl_host, ptr_off(m.p, m.ridge_log_lam), sizeof rl_host));
    double lam[VH];
    for (int h = 0; h < VH; h++) lam[h] = 0.5 + (rl_host[h] > 20.0 ? rl_host[h] : log1p(exp((double)rl_host[h])));
    WbMat A0[VH];
    const WbMat *A0_opt = NULL;
    if (m.cfg.use_ridge == 2) {
        float a0r[VH * 1024], a0i[VH * 1024];
        CU_CHK(G.cuMemcpyDtoH(a0r, ptr_off(m.p, m.ridge_A0r), sizeof a0r));
        CU_CHK(G.cuMemcpyDtoH(a0i, ptr_off(m.p, m.ridge_A0i), sizeof a0i));
        for (int h = 0; h < VH; h++)
            for (int i = 0; i < 32; i++)
                for (int j = 0; j < 32; j++)
                    A0[h].a[i][j] = (WbC64){(double)a0r[h * 1024 + i * 32 + j], (double)a0i[h * 1024 + i * 32 + j]};
        A0_opt = A0;
    }
    VEngine e; vinit(&e, &m);
    ByteData d = open_split(argv[3]);
    FILE *f = fopen(argv[4], "wx"); if (!f) { perror(argv[4]); return 2; }
    double t0 = now_sec();

    if (is_split) {
        Window wins[MAX_DOCS];
        int q = choose_windows(d, SPAN + SPAN, 1, wins, MAX_DOCS);
        int n = limit < q ? limit : q;
        fprintf(f, "file,mode,n,bits,first256,hit\n");
        const char *modes[6] = {"mute", "half_A", "half_B", "wb_union", "wb_convex", "full_2048"};
        double sum[6] = {0}, sum256[6] = {0};
        double bpb_arr[6][MAX_DOCS];
        for (int i = 0; i < n; i++) {
            Window w = wins[i * q / n];
            VDaughter da, db, dfull;
            compile6(&e, w.p, HALF, &da, model_hash);
            compile6(&e, w.p + HALF, HALF, &db, model_hash);
            compile6(&e, w.p, SPAN, &dfull, model_hash);
            VMemory mu, mc;
            assert(wb_merge_memory_prior(&da.payload, &db.payload, 1.0, 1.0, lam, A0_opt, &mu));
            assert(wb_merge_memory_prior(&da.payload, &db.payload, 0.5, 0.5, lam, A0_opt, &mc));
            const VMemory *mems[6] = {NULL, &da.payload, &db.payload, &mu, &mc, &dfull.payload};
            for (int k = 0; k < 6; k++) {
                if (k == 0) vreset(&e, 0);
                else install_mem(&e, mems[k], 0);
                double f256; int hit;
                double bits = score_span(&e, w.p + SPAN, SPAN, &f256, &hit);
                sum[k] += bits; sum256[k] += f256;
                bpb_arr[k][i] = bits / SPAN;
                fprintf(f, "%d,%s,%d,%.10f,%.10f,%d\n", w.id, modes[k], SPAN, bits, f256, hit);
            }
        }
        printf("SPLIT-SPAN ALGEBRAIC MERGE (%s, %d files, %.2fs):\n", argv[3], n, now_sec() - t0);
        for (int k = 0; k < 6; k++)
            printf("  %-12s  bpb=%.7f  first256=%.7f\n", modes[k], sum[k] / (n * SPAN), sum256[k] / (n * 256));
        double d_u_full[MAX_DOCS], d_u_b[MAX_DOCS], d_u_a[MAX_DOCS];
        for (int i = 0; i < n; i++) {
            d_u_full[i] = bpb_arr[5][i] - bpb_arr[3][i]; // full - union (positive => union beats full!)
            d_u_b[i]    = bpb_arr[2][i] - bpb_arr[3][i]; // half_B - union
            d_u_a[i]    = bpb_arr[1][i] - bpb_arr[3][i]; // half_A - union
        }
        double mn, lo, hi; int w;
        bootstrap_delta(d_u_full, n, &mn, &lo, &hi, &w);
        printf("  wb_union vs full_2048: saved=%+.7f [%+.7f, %+.7f] wins=%d/%d\n", mn, lo, hi, w, n);
        bootstrap_delta(d_u_b, n, &mn, &lo, &hi, &w);
        printf("  wb_union vs half_B   : saved=%+.7f [%+.7f, %+.7f] wins=%d/%d\n", mn, lo, hi, w, n);
        bootstrap_delta(d_u_a, n, &mn, &lo, &hi, &w);
        printf("  wb_union vs half_A   : saved=%+.7f [%+.7f, %+.7f] wins=%d/%d\n", mn, lo, hi, w, n);
    } else {
        // Parse all eligible docs >= SPAN+1 and group by package prefix
        DocInfo docs[MAX_DOCS]; int ndocs = 0, id = 0;
        for (size_t off = 0; off < d.len; ) {
            size_t end = off;
            while (end < d.len && d.data[end] != 0) end++;
            if (end - off >= SPAN + 1 && ndocs < MAX_DOCS) {
                docs[ndocs].id = id;
                docs[ndocs].p = d.data + off;
                docs[ndocs].len = end - off;
                extract_pkg(docs[ndocs].p, docs[ndocs].len, docs[ndocs].pkg);
                ndocs++;
            }
            id++; off = end + 1;
        }
        // Precompile one 2048-B shard per eligible doc
        VDaughter *shards = calloc((size_t)ndocs, sizeof *shards); assert(shards);
        for (int i = 0; i < ndocs; i++) compile6(&e, docs[i].p, SPAN, &shards[i], model_hash);
        // Find all docs belonging to a multi-file package
        int targets[MAX_DOCS], nt = 0;
        for (int i = 0; i < ndocs; i++) {
            int sibs = 0;
            for (int j = 0; j < ndocs; j++) if (j != i && !strcmp(docs[i].pkg, docs[j].pkg)) sibs++;
            if (sibs >= 1) targets[nt++] = i;
        }
        if (nt > limit) nt = limit;
        fprintf(f, "file,pkg,nsib,mode,n,bits,first256,hit\n");
        const char *modes[7] = {"mute", "live", "foreign_merged", "same_pkg_1", "same_pkg_merged", "same_pkg_live", "foreign_live"};
        double sum[7] = {0}, sum256[7] = {0};
        double bpb_arr[7][MAX_DOCS];
        for (int ti = 0; ti < nt; ti++) {
            int i = targets[ti];
            // Collect up to 4 sibling files in the same package (excluding i!)
            int sib[4], nsib = 0;
            for (int j = 0; j < ndocs && nsib < 4; j++)
                if (j != i && !strcmp(docs[i].pkg, docs[j].pkg)) sib[nsib++] = j;
            // Collect exact same count nsib of foreign-package files (shifted by ndocs/2)
            int fgn[4], nfgn = 0;
            for (int k = 0; k < ndocs && nfgn < nsib; k++) {
                int j = (i + ndocs / 2 + k) % ndocs;
                if (strcmp(docs[i].pkg, docs[j].pkg) != 0) fgn[nfgn++] = j;
            }
            assert(nsib >= 1 && nfgn == nsib);
            VMemory m_same1 = shards[sib[0]].payload;
            VMemory m_same = shards[sib[0]].payload;
            for (int s = 1; s < nsib; s++) {
                VMemory tmp;
                assert(wb_merge_memory_prior(&m_same, &shards[sib[s]].payload, 1.0, 1.0, lam, A0_opt, &tmp));
                m_same = tmp;
            }
            VMemory m_fgn = shards[fgn[0]].payload;
            for (int s = 1; s < nfgn; s++) {
                VMemory tmp;
                assert(wb_merge_memory_prior(&m_fgn, &shards[fgn[s]].payload, 1.0, 1.0, lam, A0_opt, &tmp));
                m_fgn = tmp;
            }
            for (int k = 0; k < 7; k++) {
                if (k == 0) vreset(&e, 0);
                else if (k == 1) vreset(&e, 1);
                else if (k == 2) install_mem(&e, &m_fgn, 0);
                else if (k == 3) install_mem(&e, &m_same1, 0);
                else if (k == 4) install_mem(&e, &m_same, 0);
                else if (k == 5) install_mem(&e, &m_same, 1);
                else install_mem(&e, &m_fgn, 1);
                double f256; int hit;
                double bits = score_span(&e, docs[i].p, SPAN, &f256, &hit);
                sum[k] += bits; sum256[k] += f256;
                bpb_arr[k][ti] = bits / SPAN;
                fprintf(f, "%d,%s,%d,%s,%d,%.10f,%.10f,%d\n",
                        docs[i].id, docs[i].pkg, nsib, modes[k], SPAN, bits, f256, hit);
            }
        }
        printf("CROSS-FILE PACKAGE SHARD TRANSFER (%s, %d unseen target files, %.2fs):\n", argv[3], nt, now_sec() - t0);
        for (int k = 0; k < 7; k++)
            printf("  %-16s  bpb=%.7f  first256=%.7f\n", modes[k], sum[k] / (nt * SPAN), sum256[k] / (nt * 256));
        double d_sf[MAX_DOCS], d_m1[MAX_DOCS], d_sl[MAX_DOCS], d_sfl[MAX_DOCS];
        for (int i = 0; i < nt; i++) {
            d_sf[i]  = bpb_arr[2][i] - bpb_arr[4][i]; // foreign_merged - same_pkg_merged
            d_m1[i]  = bpb_arr[3][i] - bpb_arr[4][i]; // same_pkg_1 - same_pkg_merged
            d_sl[i]  = bpb_arr[1][i] - bpb_arr[5][i]; // live - same_pkg_live
            d_sfl[i] = bpb_arr[6][i] - bpb_arr[5][i]; // foreign_live - same_pkg_live
        }
        double mn, lo, hi; int w;
        bootstrap_delta(d_sf, nt, &mn, &lo, &hi, &w);
        printf("  same_pkg_merged vs foreign_merged : saved=%+.7f [%+.7f, %+.7f] wins=%d/%d\n", mn, lo, hi, w, nt);
        bootstrap_delta(d_m1, nt, &mn, &lo, &hi, &w);
        printf("  same_pkg_merged vs same_pkg_1     : saved=%+.7f [%+.7f, %+.7f] wins=%d/%d\n", mn, lo, hi, w, nt);
        bootstrap_delta(d_sl, nt, &mn, &lo, &hi, &w);
        printf("  same_pkg_live   vs fresh live     : saved=%+.7f [%+.7f, %+.7f] wins=%d/%d\n", mn, lo, hi, w, nt);
        bootstrap_delta(d_sfl, nt, &mn, &lo, &hi, &w);
        printf("  same_pkg_live   vs foreign_live   : saved=%+.7f [%+.7f, %+.7f] wins=%d/%d\n", mn, lo, hi, w, nt);
        free(shards);
    }
    fclose(f); model_free(&m); data_close(&d);
    return 0;
}
