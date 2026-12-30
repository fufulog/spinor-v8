// Spinor-V8.5: Train & checkpoint r8bus_spin4_kr (seeds 42, 137) + fit frozen reversible 64 KiB .read8 bridge.
// Reuses spin4_blood.c and bridge_fit.h verbatim for 100% apples-to-apples comparison with r8bus_read!
#define SPIN4_LIB
#include "spin4_blood.c"
#include "bridge_fit.h"

static Panel frozen_spin4(const SModel *a, const float *p, const char *split) {
    int rows;
    uint8_t *b = load_spans(split, &rows);
    if (!strcmp(split, "train")) {
        assert(rows == SPARE + FIT);
        rows = SPARE;
        memmove(b, b + (size_t)FIT * STRIDE, (size_t)SPARE * STRIDE);
    }
    float *z = malloc((size_t)rows * LENGTH * 256 * 4); assert(z);
    #pragma omp parallel
    {
        VScratch *ws = calloc(1, sizeof *ws); assert(ws);
        #pragma omp for schedule(dynamic, 1)
        for (int j = 0; j < rows; j++)
            eval_seq(a, p, NULL, ws, b + (size_t)j * STRIDE, z + (size_t)j * LENGTH * 256);
        free(ws);
    }
    return (Panel){LENGTH, rows, b, z};
}
static void release_panel(Panel a) { free((void *)a.x); free((void *)a.z); }

static inline double loss_logit(const double *z, int y) {
    double mx = z[0]; for (int i = 1; i < 256; i++) if (z[i] > mx) mx = z[i];
    double sum = 0; for (int i = 0; i < 256; i++) sum += exp(z[i] - mx);
    return mx - z[y] + log(sum);
}

enum { BASE, CAL, ORDER, COMPLETE, PACKED, SAFE, BAD, BADSAFE, NC };
typedef struct { double bits[NC], drift, quant_bound, identity; } BridgeResult;

static void assess(const Panel *b, const Lift *a, const Bridges *r, const Compiled *c, int j, BridgeResult *s) {
    const uint8_t *x = b->x + (size_t)j * (b->length + 1);
    uint64_t h = 0; double safe = 0, bad = 0;
    for (int t = 0; t < b->length; t++) {
        const float *z = b->z + ((size_t)j * b->length + t) * 256;
        int y = x[t + 1]; h = push8(h, x[t]); Sparse f; sparse_features(a, h, &f);
        float zp[256], zm[256], original[256] = {0}; Correction orig;
        double cal[256], row[256], tot[256], pr[256], loss[NC] = {0};
        pread8(a->p, h, &orig); papply(&orig, original, 1, 0);
        for (int i = 0; i < 256; i++) {
            cal[i] = z[i] * (1 + r->cal[0]) + a->logq0[i] * r->cal[1];
            row[i] = zp[i] = zm[i] = z[i];
            tot[i] = z[i] * (1 + r->both[0]) + a->logq0[i] * r->both[1];
        }
        assert(orig.n == f.n);
        for (int i = 0; i < f.n; i++) {
            int id = f.y[i];
            double exact = 0; for (int d = 0; d < 8; d++) exact += f.v[i][d];
            s->identity = fmax(s->identity, fabs(original[id] - exact));
            row[id] += transform(&f, i, r->rows);
            tot[id] += transform(&f, i, r->both);
        }
        readout(c, h, zp, 0); readout(c, h, zm, 0x5a);
        double lo = INFINITY, hi = -INFINITY;
        for (int i = 0; i < 256; i++) {
            lo = fmin(lo, zp[i] - tot[i]); hi = fmax(hi, zp[i] - tot[i]);
            s->drift = fmax(s->drift, fabs(zp[i] - tot[i]));
        }
        s->quant_bound = fmax(s->quant_bound, (hi - lo) / M_LN2);
        loss[BASE] = distribution(z, y, pr);
        loss[CAL] = loss_logit(cal, y);
        loss[ORDER] = loss_logit(row, y);
        loss[COMPLETE] = loss_logit(tot, y);
        loss[PACKED] = distribution(zp, y, pr);
        loss[BAD] = distribution(zm, y, pr);
        loss[SAFE] = loss[BASE] - update_mix(&safe, loss[BASE] - loss[PACKED]);
        loss[BADSAFE] = loss[BASE] - update_mix(&bad, loss[BASE] - loss[BAD]);
        assert(fabs(loss[COMPLETE] - loss[PACKED]) <= (hi - lo) + 1e-9);
        for (int k = 0; k < NC; k++) s->bits[k] += loss[k] / M_LN2;
    }
    assert(s->identity < 1e-5);
    assert(s->bits[SAFE] <= fmin(s->bits[PACKED], s->bits[BASE]) + 1.0000001);
    assert(s->bits[BADSAFE] <= fmin(s->bits[BAD], s->bits[BASE]) + 1.0000001);
    for (int i = 0; i < NC; i++) s->bits[i] /= b->length;
}

static void measure_split(const Panel *d, const Lift *a, const Bridges *r, const char *prefix, const char *split, int seed) {
    char path[512]; snprintf(path, sizeof path, "%s.read8", prefix);
    Compiled *c = load_compiled(path);
    BridgeResult *res = calloc(d->rows, sizeof *res); assert(res);
    #pragma omp parallel for schedule(dynamic, 2)
    for (int j = 0; j < d->rows; j++) assess(d, a, r, c, j, res + j);
    snprintf(path, sizeof path, "%s.%s.csv", prefix, split);
    FILE *out = fopen(path, "w"); assert(out);
    fputs("row,core,calibration,orders,continuous,compiled,mix,wrong,wrong_mix,drift,bound,identity\n", out);
    double avg[NC] = {0}, drift = 0;
    for (int j = 0; j < d->rows; j++) {
        fprintf(out, "%d", j);
        for (int k = 0; k < NC; k++) { double val = res[j].bits[k]; avg[k] += val / d->rows; fprintf(out, ",%.10f", val); }
        fprintf(out, ",%.8g,%.8g,%.8g\n", res[j].drift, res[j].quant_bound, res[j].identity);
        drift = fmax(drift, res[j].drift);
    }
    assert(!fclose(out)); free(res); free(c);
    printf("V8.5 seed=%d %-4s core=%.7f ctrl=%.7f orders=%.7f cont=%.7f packed=%.7f mix=%.7f wrong=%.7f wrong_mix=%.7f drift=%.5g\n",
           seed, split, avg[0], avg[1], avg[2], avg[3], avg[4], avg[5], avg[6], avg[7], drift);
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    int n_tr; uint8_t *tr = load_spans("train", &n_tr); assert(n_tr == FIT + SPARE);
    SModel m = make_smodel("r8bus_spin4_kr");
    verify_smodel(&m, tr);

    int *order = calloc(FIT, sizeof(int)); assert(order);
    for (int t = 0; t < FIT; t++) {
        int fold = t & 1;
        order[t] = t / 2 + fold * (FIT / 2);
    }
    Program *pm = pload("runs/v8/memory/f2.64.pm");
    Lift lift_a = lift(pm);

    int seeds[2] = {42, 137};
    for (int si = 0; si < 2; si++) {
        int seed = seeds[si];
        char f32p[256], f16p[256], pref[256];
        snprintf(f32p, sizeof f32p, "runs/v8/train/r8bus_spin4_kr_%d.f32", seed);
        snprintf(f16p, sizeof f16p, "runs/v8/train/r8bus_spin4_kr_%d.f16", seed);
        snprintf(pref, sizeof pref, "runs/v8/bridge/r8bus_spin4_kr_%d_0_0", seed);

        float *p = calloc(m.np, 4); assert(p);
        if (!access(f32p, R_OK)) {
            FILE *f = fopen(f32p, "rb");
            assert(f && fread(p, 4, m.np, f) == m.np && fgetc(f) == EOF && !fclose(f));
            printf("loaded existing %s\n", f32p);
        } else {
            float *g = calloc(m.np, 4), *mom = calloc(m.np, 4), *sq = calloc(m.np, 4);
            float *local[BATCH]; VScratch *w[BATCH];
            for (int i = 0; i < BATCH; i++) {
                local[i] = calloc(m.np, 4); w[i] = calloc(1, sizeof(VScratch));
                assert(local[i] && w[i]);
            }
            init_smodel(&m, p, seed);
            double t0 = now_s();
            for (int step = 1; step <= FIT / BATCH; step++) {
                #pragma omp parallel
                {
                    #pragma omp for schedule(dynamic, 1)
                    for (int i = 0; i < BATCH; i++) {
                        int row = order[(step - 1) * BATCH + i];
                        double b = eval_seq(&m, p, local[i], w[i], tr + (size_t)row * STRIDE, NULL);
                        assert(isfinite(b));
                    }
                    #pragma omp for schedule(static)
                    for (size_t j = 0; j < m.np; j++) {
                        float s = 0; for (int i = 0; i < BATCH; i++) s += local[i][j];
                        g[j] = s * (1.0f / BATCH);
                    }
                }
                float lr = 0.003f;
                lr = step <= 100 ? lr * (float)step / 100.0f : step <= 800 ? lr : lr * (0.1f + 0.9f * (float)(1000 - step) / 200.0f);
                adamw(p, g, mom, sq, m.np, lr, step);
            }
            printf("trained r8bus_spin4_kr seed=%d in %.1fs\n", seed, now_s() - t0);
            FILE *f32 = fopen(f32p, "wb");
            assert(f32 && fwrite(p, 4, m.np, f32) == m.np && !fclose(f32));
            FILE *f16 = fopen(f16p, "wb"); assert(f16);
            for (size_t i = 0; i < m.np; i++) { _Float16 h = (_Float16)p[i]; assert(fwrite(&h, 2, 1, f16) == 1); }
            assert(!fclose(f16));
            for (int i = 0; i < BATCH; i++) { free(w[i]); free(local[i]); }
            free(g); free(mom); free(sq);
        }

        // Remove prior bridge files if regenerating cleanly
        char rm1[300], rm2[300];
        snprintf(rm1, sizeof rm1, "%s.gates.csv", pref); remove(rm1);
        snprintf(rm2, sizeof rm2, "%s.read8", pref); remove(rm2);

        double tb0 = now_s();
        Panel cv = frozen_spin4(&m, p, "train");
        Bridges b = fit_bridges(cv, &lift_a);
        release_panel(cv);
        write_bridges(pref, &b, &lift_a);
        printf("seed=%d bridge calibration %.2fs\n", seed, now_s() - tb0);

        Panel va = frozen_spin4(&m, p, "val");
        measure_split(&va, &lift_a, &b, pref, "val", seed);
        release_panel(va);

        Panel te = frozen_spin4(&m, p, "test");
        measure_split(&te, &lift_a, &b, pref, "test", seed);
        release_panel(te);
        free(p);
    }
    free(lift_a.inc); free(pm); free(order); free(tr);
    return 0;
}
