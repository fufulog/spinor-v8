#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <unistd.h>
#include "daughter.c"
#include "history.h"
#include <sys/stat.h>

static void check_readout(void) {
    uint32_t seed = 33;
    float max_err = 0;
    for (int real = 0; real <= 1; real++) {
        for (int i = 0; i < 512; i++) {
            float z[4], w[3], u[3], dz[4], tmp[4];
            for (int j = 0; j < 4; j++)
                z[j] = random_weight(&seed);
            for (int j = 0; j < 3; j++)
                w[j] = random_weight(&seed);
            z[i % 4] += copysignf(.4f, z[i % 4]);
            float y = spin_read(z, w, u, dz, real);
            if (!real) {
                float a[4] = {-z[1], z[0], -z[3], z[2]};
                assert(fabsf(y - spin_read(a, w, u, tmp, 0)) < 1e-6f);
            }
            for (int j = 0; j < 4; j++) {
                float orig = z[j], h = .001f;
                z[j] = orig + h;
                float p = spin_read(z, w, u, tmp, real);
                z[j] = orig - h;
                float q = spin_read(z, w, u, tmp, real);
                z[j] = orig;
                max_err = fmaxf(max_err, fabsf((p - q) / (2 * h) - dz[j]));
            }
        }
    }
    printf("Pauli phase and gradient checks, max error %.6g\n", max_err);
    assert(max_err < .0006f);
}

static void check_files(Daughter *d) {
    char name[] = "/tmp/daughter-check.XXXXXX";
    int fd = mkstemp(name);
    assert(fd >= 0 && !close(fd) && !unlink(name));
    Daughter *temp = calloc(1, sizeof(*temp));
    assert(temp && !daughter_save(name, d));
    assert(daughter_save(name, d) == -1 && errno == EEXIST);
    assert(!daughter_load(name, temp) && !memcmp(d, temp, sizeof(*d)));
    FILE *f = fopen(name, "r+b");
    assert(f && !fseek(f, 1000, SEEK_SET));
    int ch = fgetc(f);
    assert(ch != EOF && !fseek(f, -1, SEEK_CUR));
    assert(fputc(ch ^ 1, f) != EOF && !fclose(f));
    assert(daughter_load(name, temp) == -1 && !memcmp(d, temp, sizeof(*d)));
    assert(!truncate(name, 12) && daughter_load(name, temp) == -1);
    assert(!unlink(name));
    free(temp);
}

static void check_history(Daughter *d, DaughterMemory *m) {
    char path[] = "/tmp/daughter-memory.XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0 && !close(fd) && !unlink(path));
    assert(!daughter_history_save(path, m));
    assert(daughter_history_save(path, m) == -1 && errno == EEXIST);
    struct stat st;
    assert(!stat(path, &st) && !(st.st_mode & 0077) && st.st_size == 1050640);
    DaughterMemory *dest = malloc(sizeof(*dest)), *other = malloc(sizeof(*other));
    assert(dest && other);
    memset(dest, 0xff, sizeof(*dest));
    assert(!daughter_history_load(path, dest));
    daughter_recall(other, m);
    assert(!memcmp(other, dest, sizeof(*dest)) && !dest->cache.pos && !dest->length);
    assert(m->counts[1] && dest->counts[1] == m->counts[1] &&
           !memcmp(dest->entry, m->entry, sizeof(m->entry)));
    assert(daughter_load(path, d) == -1);
    FILE *f = fopen(path, "r+b");
    assert(f && !fseek(f, 999, SEEK_SET));
    int ch = fgetc(f);
    assert(ch != EOF && !fseek(f, -1, SEEK_CUR) && fputc(ch ^ 1, f) != EOF && !fclose(f));
    assert(daughter_history_load(path, dest) == -1 && !memcmp(other, dest, sizeof(*dest)));
    assert(!unlink(path) && !daughter_save(path, d));
    assert(daughter_history_load(path, dest) == -1 && !memcmp(other, dest, sizeof(*dest)));
    assert(!unlink(path));
    other->counts[1]++;
    assert(daughter_history_save(path, other) == -1 && errno == EINVAL);
    free(dest);
    free(other);
}

static void check_probabilities(int architecture, int copy) {
    Daughter *d = malloc(sizeof(*d)), *before = malloc(sizeof(*d));
    DaughterMemory *m = malloc(sizeof(*m));
    assert(m && d && before);
    daughter_init(d, architecture, copy, 42);
    daughter_reset(m);
    float z[256], path[8];
    double all[256], prior[256], unigram[512];
    static uint8_t bytes[2 * COPY_RING + 83];
    uint32_t seed = 1383;
    for (unsigned i = 0; i < sizeof(bytes); i++) {
        seed = mix32(seed + i);
        bytes[i] = (i > 251 && seed % 13) ? bytes[i - 251] : (uint8_t)seed;
    }
    daughter_prime(m, bytes, sizeof(bytes));
    double error = 0;
    // Compare fast observed paths with the normalized, label-free decoder.
    // Cover every possible byte, repeated text, and before/after adaptation.
    for (int n = 0; n < 768; n++) {
        for (int i = 0; i < 256; i++)
            z[i] = random_weight(&seed) * 12.f;
        uint8_t y = n < 256 ? (uint8_t)n : n < 512 ? (uint8_t)n : (uint8_t)('a' + n % 8);
        masses(z, unigram);
        daughter_predict(d, m, z, all, prior);
        double sum = 0, cs = 0;
        for (int i = 0; i < 256; i++) {
            assert(all[i] > 0 && isfinite(all[i]));
            sum += all[i];
            cs += prior[i];
        }
        assert(fabs(sum - 1) < 1e-10 && fabs(cs - 1) < 1e-10);
        daughter_path(z, y, path);
        float rate = n < 16 || n > 751 ? 0 : .001f;
        if (!rate)
            memcpy(before, d, sizeof(*d));
        DScore s = daughter_learn(d, m, path, y, rate);
        if (!rate)
            assert(!memcmp(d, before, sizeof(*d)));
        error = fmax(error, fabs(s.parent + log(unigram[y + 256] / unigram[1])));
        error = fmax(error, fabs(s.copy + log(prior[y])));
        error = fmax(error, fabs(s.predicted + log(all[y])));
        if (n < 16)
            assert(fabs(s.predicted - (copy ? s.copy : s.parent)) < 1e-6);
    }
    printf("decoder vs replay, arch %d copy %d, max nats %.8g\n", architecture, copy, error);
    assert(error < 1e-5);
    assert(d->updates == 736);
    check_files(d);
    check_history(d, m);
    daughter_reset(m);
    const char *p = "abcdefghX/abcdefgh";
    daughter_prime(m, (const uint8_t *)p, strlen(p));
    assert(copy_predict(&m->cache).byte == 'X');
    uint32_t observations = m->counts[1];
    for (int j = 0; p[j]; j++)
        daughter_advance(m, (uint8_t)p[j]);
    assert(m->counts[1] == observations && copy_predict(&m->cache).source == 8);
    daughter_reset(m);
    assert(!m->length && !m->counts[1] && !copy_predict(&m->cache).len);
    free(before);
    free(d);
    free(m);
}

int main(void) {
    printf("%zu learned scalars, %zu model bytes, %zu file-state bytes\n",
           sizeof(DaughterWeights) / sizeof(float), sizeof(Daughter), sizeof(DaughterMemory));
    check_readout();
    check_probabilities(D_SPINOR, 1);
    check_probabilities(D_SPINOR, 0);
    check_probabilities(D_REAL, 1);
    check_probabilities(D_LINEAR, 1);
    puts("Daughter checks passed");
    return 0;
}
