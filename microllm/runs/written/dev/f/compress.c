#include "../daughter/replay.h"
#include "corpus.h"

int main(int argc, char **argv) {
    if (argc != 2)
        die("compress NEW_INDEX");
    Bytes train = read_bytes("data/blood_train.bin"),
          paths = read_bytes("runs/daughter/paths/m3.train.bin");
    Doc *doc;
    size_t count = schedule_files(train, paths, 1, &doc);
    size_t last = doc[count - 1].start;
    const uint8_t *nul = memchr(train.data + last, 0, train.size - last);
    if (!nul)
        die("missing training boundary");
    size_t start = (size_t)(nul - train.data) + 1;
    free(doc);
    munmap((void *)paths.data, paths.size);
    double t = omp_get_wtime();
    if (corpus_build(argv[1], train.data, train.size, start))
        die("cannot build corpus index");
    munmap((void *)train.data, train.size);
    Bytes idx = read_bytes(argv[1]);
    Corpus db;
    if (corpus_view(&db, idx.data, idx.size) || db.h->first != start)
        die("corrupt corpus index");
    fprintf(stderr, "train offset %zu, %u symbols, %zu bytes on disk, %.2fs\n", start, db.h->n, idx.size,
            omp_get_wtime() - t);
    munmap((void *)idx.data, idx.size);
    return 0;
}
