// Real Blood Code (Spinor-V8.5 237K, Locked 264-File Test Set):
// Testing the Exact KL-Support Theorem for Proper Scoring Rules (BPB):
//   uniform_iid         : Standard uniform baseline (1,600 unique Blood windows)
//   zpd_truncated       : Quantile-truncated ZPD without cooldown (KL-shift control)
//   rho_zpd_nocooldown  : Irreducible-entropy-adjusted Reducible-Loss ZPD (no cooldown)
//   rho_zpd_cooldown    : Reducible-Loss ZPD (first 70%) + Full-Support Distribution Cooldown (final 30%)!
// Build: ftlc -O3 -pthread -Imicrollm/v10 -Imicrollm/v8 -Imicrollm/runs/v8/build -o microllm/runs/v11/blood_rho_cooldown microllm/v11/blood_rho_cooldown.c -lm
#define _POSIX_C_SOURCE 200809L
#define SPIN4_LIB
#include "spin4_blood.c"
#include <pthread.h>

enum {
    R_N_WINS    = 10,
    R_NEW_PER_W = 160,  // EXACT SAME 1,600 unique Blood windows (200 KiB, 10% of FIT!)
    R_MAX_POOL  = R_N_WINS * R_NEW_PER_W,
    R_STEPS_W   = 24,   // EXACT SAME 240 steps x BATCH 16
    R_CAND_N    = 480,
    R_N_CUR     = 4,
    R_N_SEEDS   = 3
};

enum { RC_IID = 0, RC_ZPD_TRUNC = 1, RC_RHO_NOCOOL = 2, RC_RHO_COOL = 3 };
static const char *RC_NAME[R_N_CUR] = {
    "uniform_iid", "zpd_truncated", "rho_zpd_nocool", "rho_zpd_cooldown"
};

static double window_H1(const uint8_t *x) {
    int cnt[256] = {0};
    for (int i = 0; i < LENGTH; i++) cnt[x[i]]++;
    double H = 0.0;
    for (int c = 0; c < 256; c++) if (cnt[c]) {
        double p = (double)cnt[c] / LENGTH;
        H -= p * log2(p);
    }
    return H;
}

typedef struct { int idx; double key; } KeyIdx;
static int cmp_asc(const void *a, const void *b) {
    double da = ((const KeyIdx *)a)->key, db = ((const KeyIdx *)b)->key;
    return (da > db) - (da < db);
}

typedef struct {
    SModel sm;
    const uint8_t *tr, *va, *te;
    int n_val, n_tst;
    const double *tr_H1;
    int cur, seed;
    double val_bpb, test_bpb, sec;
    double test_per_win[1025];
} RJob;

static void *run_rjob(void *arg) {
    RJob *jb = (RJob *)arg;
    double t0 = now_s();
    const SModel *m = &jb->sm;
    float *p = calloc(m->np, 4), *g = calloc(m->np, 4), *mom = calloc(m->np, 4), *sq = calloc(m->np, 4), *loc = calloc(m->np, 4);
    VScratch *ws = calloc(1, sizeof *ws);
    uint8_t *used = calloc(FIT, 1);
    int *pool = calloc(R_MAX_POOL, sizeof(int));
    assert(p && g && mom && sq && loc && ws && used && pool);

    init_smodel(m, p, (uint64_t)(42 + jb->seed * 95));
    Rng r = {900001ULL + (uint64_t)jb->seed * 1337ULL + (uint64_t)jb->cur * 31ULL};
    int n_pool = 0, global_step = 0;
    const int TOTAL_STEPS = R_N_WINS * R_STEPS_W;

    for (int w = 0; w < R_N_WINS; w++) {
        int win_start = n_pool;
        int is_cooldown = (jb->cur == RC_RHO_COOL && w >= 7);
        if (jb->cur == RC_IID || is_cooldown) {
            for (int k = 0; k < R_NEW_PER_W; k++) {
                int row;
                do { row = (int)(rng_u64(&r) % FIT); } while (used[row]);
                used[row] = 1; pool[n_pool++] = row;
            }
        } else {
            int cands[R_CAND_N];
            double closs[R_CAND_N];
            for (int i = 0; i < R_CAND_N; i++) {
                int row;
                do { row = (int)(rng_u64(&r) % FIT); } while (used[row]);
                used[row] = 2; cands[i] = row;
                closs[i] = eval_seq(m, p, NULL, ws, jb->tr + (size_t)row * STRIDE, NULL);
            }
            for (int i = 0; i < R_CAND_N; i++) used[cands[i]] = 0;

            KeyIdx ki[R_CAND_N];
            if (jb->cur == RC_ZPD_TRUNC) {
                for (int i = 0; i < R_CAND_N; i++) { ki[i].idx = cands[i]; ki[i].key = closs[i]; }
                qsort(ki, R_CAND_N, sizeof(KeyIdx), cmp_asc);
                double qc = 0.32 + 0.36 * ((double)w / (double)(R_N_WINS - 1));
                KeyIdx sc[R_CAND_N];
                for (int i = 0; i < R_CAND_N; i++) {
                    sc[i].idx = ki[i].idx;
                    sc[i].key = fabs((double)i / (R_CAND_N - 1) - qc);
                }
                qsort(sc, R_CAND_N, sizeof(KeyIdx), cmp_asc);
                for (int k = 0; k < R_NEW_PER_W; k++) { used[sc[k].idx] = 1; pool[n_pool++] = sc[k].idx; }
            } else {
                // Irreducible-entropy-adjusted Reducible-Loss score:
                //   R(x) = L(theta_w; x) - 0.70 * H_1(x)
                // High R(x) = model has HIGH excess loss over unigram entropy (learnable structural syntax!),
                // NOT incompressible high-entropy noise/literals and NOT already-mastered low-loss boilerplate!
                // Mix 75% top reducible-loss frontier + 25% uniform support anchor (never starves tail!)
                for (int i = 0; i < R_CAND_N; i++) {
                    ki[i].idx = cands[i];
                    ki[i].key = -(closs[i] - 0.70 * jb->tr_H1[cands[i]]); // descending R(x)
                }
                qsort(ki, R_CAND_N, sizeof(KeyIdx), cmp_asc);
                int n_rho = (R_NEW_PER_W * 3) / 4; // 120 frontier + 40 uniform support anchor
                for (int k = 0; k < n_rho; k++) { used[ki[k].idx] = 1; pool[n_pool++] = ki[k].idx; }
                for (int k = n_rho; k < R_NEW_PER_W; k++) {
                    int row;
                    do { row = (int)(rng_u64(&r) % FIT); } while (used[row]);
                    used[row] = 1; pool[n_pool++] = row;
                }
            }
        }

        for (int s = 0; s < R_STEPS_W; s++) {
            global_step++;
            memset(g, 0, m->np * 4);
            for (int b = 0; b < BATCH; b++) {
                int pi;
                if (is_cooldown) {
                    // During full-support cooldown, sample 80% fresh uniform cooldown windows + 20% pool
                    pi = ((rng_u64(&r) % 10) < 8)
                         ? win_start + (int)(rng_u64(&r) % R_NEW_PER_W)
                         : (int)(rng_u64(&r) % n_pool);
                } else {
                    pi = (w == 0 || (rng_u64(&r) % 20) < 13)
                         ? win_start + (int)(rng_u64(&r) % R_NEW_PER_W)
                         : (int)(rng_u64(&r) % n_pool);
                }
                eval_seq(m, p, loc, ws, jb->tr + (size_t)pool[pi] * STRIDE, NULL);
                for (size_t j = 0; j < m->np; j++) g[j] += loc[j] * (1.0f / BATCH);
            }
            float lr = 0.0035f;
            float prog = (float)global_step / (float)TOTAL_STEPS;
            lr = global_step <= 32 ? lr * (float)global_step / 32.0f
                                   : lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
            adamw(p, g, mom, sq, m->np, lr, global_step);
        }
    }

    double vsum = 0.0, tsum = 0.0;
    for (int i = 0; i < jb->n_val; i++) vsum += eval_seq(m, p, NULL, ws, jb->va + (size_t)i * STRIDE, NULL);
    for (int i = 0; i < jb->n_tst; i++) {
        double lv = eval_seq(m, p, NULL, ws, jb->te + (size_t)i * STRIDE, NULL);
        jb->test_per_win[i] = lv; tsum += lv;
    }
    jb->val_bpb = vsum / jb->n_val;
    jb->test_bpb = tsum / jb->n_tst;
    jb->sec = now_s() - t0;
    free(pool); free(used); free(ws); free(loc); free(sq); free(mom); free(g); free(p);
    return NULL;
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    int n_tr, n_val, n_tst;
    uint8_t *tr = load_spans("train", &n_tr); assert(n_tr == FIT + SPARE);
    uint8_t *va = load_spans("val", &n_val);
    uint8_t *te = load_spans("test", &n_tst);
    double *tr_H1 = malloc(FIT * sizeof(double)); assert(tr_H1);
    for (int i = 0; i < FIT; i++) tr_H1[i] = window_H1(tr + (size_t)i * STRIDE);

    SModel sm = make_smodel("r8bus_spin4_kr");
    double wall0 = now_s();
    enum { N_RUNS = R_N_CUR * R_N_SEEDS };
    RJob jobs[N_RUNS]; pthread_t th[N_RUNS];
    for (int c = 0; c < R_N_CUR; c++)
        for (int s = 0; s < R_N_SEEDS; s++) {
            int idx = c * R_N_SEEDS + s;
            memset(&jobs[idx], 0, sizeof jobs[idx]);
            jobs[idx].sm = sm; jobs[idx].tr = tr; jobs[idx].va = va; jobs[idx].te = te;
            jobs[idx].n_val = n_val; jobs[idx].n_tst = n_tst; jobs[idx].tr_H1 = tr_H1;
            jobs[idx].cur = c; jobs[idx].seed = s;
            assert(!pthread_create(&th[idx], NULL, run_rjob, &jobs[idx]));
        }
    for (int i = 0; i < N_RUNS; i++) assert(!pthread_join(th[i], NULL));

    FILE *csv = fopen("runs/v11/blood_rho_cooldown.csv", "w"); assert(csv);
    fputs("curriculum,seed,val_bpb,test_bpb\n", csv);
    printf("\n=== REAL BLOOD CODE KL-SUPPORT THEOREM TEST (1,600 windows, %d cur x %d seeds, wall=%.1fs) ===\n",
           R_N_CUR, R_N_SEEDS, now_s() - wall0);
    double iid_t = 0.0;
    for (int s = 0; s < R_N_SEEDS; s++) iid_t += jobs[RC_IID * R_N_SEEDS + s].test_bpb / R_N_SEEDS;
    for (int c = 0; c < R_N_CUR; c++) {
        double vm = 0, tm = 0; int wins = 0, tot = 0;
        for (int s = 0; s < R_N_SEEDS; s++) {
            RJob *jb = &jobs[c * R_N_SEEDS + s], *ji = &jobs[RC_IID * R_N_SEEDS + s];
            fprintf(csv, "%s,%d,%.6f,%.6f\n", RC_NAME[c], s, jb->val_bpb, jb->test_bpb);
            vm += jb->val_bpb / R_N_SEEDS; tm += jb->test_bpb / R_N_SEEDS;
            for (int i = 0; i < n_tst; i++) { if (jb->test_per_win[i] < ji->test_per_win[i]) wins++; tot++; }
        }
        printf("  %-18s | Val=%.6f | Test=%.6f | dTest=%+.6f | WinRate=%5.1f%%\n",
               RC_NAME[c], vm, tm, iid_t - tm, 100.0 * wins / tot);
    }
    assert(!fclose(csv));
    free(tr_H1); free(tr); free(va); free(te);
    return 0;
}
