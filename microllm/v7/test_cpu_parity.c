// Exact Parity & Speed Verification of 16-Thread CPU Spinor-V7 Engine vs Locked GPU CSVs!
#include "spinor_cpu.h"
#include <pthread.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct {
    const CModel *m;
    const uint8_t **files;
    int nf, len, loc_w, tid, nthr;
    double sum_all, sum_0_1k, sum_far;
    int n_files_done;
} WorkerArg;

static void *eval_worker(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    CState st;
    cstate_init(&st, wa->loc_w);
    float logits[CVOC];
    for (int fi = wa->tid; fi < wa->nf; fi += wa->nthr) {
        cstate_reset(&st, wa->m, 1);
        const uint8_t *buf = wa->files[fi];
        double sa = 0, s0 = 0, sf = 0;
        for (int t = 0; t < wa->len; t++) {
            c_step(wa->m, &st, buf[t], logits);
            float mx = logits[0];
            for (int v = 1; v < CVOC; v++) if (logits[v] > mx) mx = logits[v];
            double sm = 0;
            for (int v = 0; v < CVOC; v++) sm += exp((double)(logits[v] - mx));
            double b = ((double)(mx - logits[buf[t + 1]]) + log(sm)) / M_LN2;
            sa += b;
            if (t < 1024) s0 += b;
            else sf += b;
        }
        wa->sum_all += sa / wa->len;
        wa->sum_0_1k += s0 / 1024.0;
        wa->sum_far += (wa->len > 1024) ? (sf / (wa->len - 1024)) : 0.0;
        wa->n_files_done++;
    }
    cstate_free(&st);
    return NULL;
}

int main(void) {
    CModel m;
    cmodel_load(&m, "ckpts/blood_v7_6l_10k.bin");
    FILE *f = fopen("data/blood_val.bin", "rb");
    assert(f);
    fseek(f, 0, SEEK_END); size_t flen = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *bd = (uint8_t *)malloc(flen);
    assert(bd && fread(bd, 1, flen, f) == flen);
    fclose(f);

    // Exact same 16 files >= 8193 B as clue2_end2end.c (eval first 2048 B to verify speed + exact 0-1K = 1.03211, 1-2K = 0.87482!)
    const uint8_t *files[16];
    int nf = 0;
    for (size_t off = 0; off < flen && nf < 16; ) {
        size_t end = off;
        while (end < flen && bd[end] != 0) end++;
        if (end - off >= 8193) files[nf++] = bd + off;
        off = end + 1;
    }
    assert(nf == 16);

    int nthr = 16;
    pthread_t th[16];
    WorkerArg wa[16];
    double t0 = now_s();
    for (int i = 0; i < nthr; i++) {
        wa[i] = (WorkerArg){&m, files, nf, 2048, 1024, i, nthr, 0, 0, 0, 0};
        pthread_create(&th[i], NULL, eval_worker, &wa[i]);
    }
    double sa = 0, s0 = 0, sf = 0;
    for (int i = 0; i < nthr; i++) {
        pthread_join(th[i], NULL);
        sa += wa[i].sum_all; s0 += wa[i].sum_0_1k; sf += wa[i].sum_far;
    }
    double dt = now_s() - t0;
    double tot_b = (double)nf * 2048;
    printf("CPU 16-thr V7-10K parity (16 files x 2048 B, loc_w=1024): %.2fs (%.1f B/s)\n", dt, tot_b / dt);
    printf("  0-1K BPB: CPU=%.6f  vs Locked GPU=1.032107  (diff=%+.6f)\n", s0/nf, s0/nf - 1.032107);
    printf("  1-2K BPB: CPU=%.6f  vs Locked GPU=0.874821  (diff=%+.6f)\n", sf/nf, sf/nf - 0.874821);
    free(bd);
    cmodel_free(&m);
    return 0;
}
