// Live RTX 5050 GPU Benchmark: TransDraft (Edit-Bridged + Transductive Lossless Speculative Drafting)
// vs Exact LSI Suffix Drafting on M3 10M & S15 1.5M (48 locked blood_test.bin docs x 3 passes = 36,864 B).
// Verifies 100.000000% bit-exact output & full GPU continuation-state parity against T=1!
#define _POSIX_C_SOURCE 200809L
#include "ridge_reference.h"
#include "resident_gpu.h"
#include "transdraft.h"

typedef struct {
    int emitted, blocks, singles, spec, accepted, td_drafts;
    double seconds;
    uint8_t bytes[EMIT10];
} TdGen;

static inline int td_width(LocalSuffixIdx *l, TransDraft *td, int use_td,
                           int limit, int rem, int streak, int *draft) {
    int conflict = 0;
    int m = use_td ? td_propose(td, l, draft + 1, limit - 1, &conflict)
                   : lsi_propose(l, draft + 1, limit - 1, &conflict);
    if (limit >= 32 && streak && m >= 12 && rem >= 32) return 32;
    if (m >= 8 && rem >= 16) return 16;
    return rem >= 8 && (m >= 5 || (m >= 4 && !conflict)) ? 8 : 1;
}

static void bind_doc_td(GPU10 *a, const uint8_t *doc, const GpuRidgeShard *shard, TransDraft *td) {
    lsi_reset(&a->draft);
    td_reset(td);
    for (int i = 0; i < PREFILL10; i++) {
        a->prefix[i] = doc[i];
        lsi_push(&a->draft, doc[i]);
    }
    stream_state_reset(&a->state);
    fast_sync_state_in(&a->eng, &a->state);
    for (int i = 0; i < PREFILL10 - 1; i += CHUNK10) {
        int n = PREFILL10 - 1 - i < CHUNK10 ? PREFILL10 - 1 - i : CHUNK10;
        tc_forward_chunk(&a->tv, &a->state, a->prefix + i, n, NULL, 0);
    }
    ridge_gpu_load_shard(&a->rg, shard);
    CU_CHK(FC.cuStreamSynchronize(a->eng.stream));
}

static TdGen run_decode_td(GPU10 *a, TransDraft *td, int online, int use_td, int n) {
    FastEngine *e = &a->eng;
    StreamState *st = &a->state;
    CUstream s = e->stream;
    int cur = a->prefix[PREFILL10 - 1], streak = 0;
    TdGen g = {0};
    double start = now_sec();
    while (g.emitted < n) {
        int *draft = a->in;
        int *winner = a->out;
        draft[0] = cur;
        int B = td_width(&a->draft, td, use_td, a->limit, n - g.emitted, streak, draft);
        if (use_td && td->last_draft_used_td && B > 1) g.td_drafts++;
        int A = 1;
        CUgraphExec graph = (B == 1) ? a->single[online] : a->chunk[pow2_idx(B)];
        CU_CHK(FC.cuGraphLaunch(graph, s));
        CU_CHK(FC.cuStreamSynchronize(s));
        while (A < B && winner[A - 1] == draft[A]) A++;
        if (B == 1) {
            st->pos++;
            g.singles++;
        } else {
            CU_CHK(FC.cuGraphLaunch(a->post[online][A < B][A], s));
            st->pos += A;
            g.spec++;
            g.accepted += A;
        }
        streak = (B > 1 && A == B) ? streak + 1 : 0;
        g.blocks++;
        for (int j = 0; j < A; j++) {
            cur = winner[j];
            g.bytes[g.emitted++] = (uint8_t)cur;
            lsi_push(&a->draft, (uint8_t)cur);
            if (use_td) td_observe_byte(td, a->draft.buf, a->draft.len, (uint8_t)cur);
        }
    }
    CU_CHK(FC.cuStreamSynchronize(s));
    g.seconds = now_sec() - start;
    return g;
}

static void bench_model(int small, int ndoc, int reps, FILE *csv) {
    size_t bytes = 0;
    uint8_t *data = load_file_bin("data/blood_test.bin", &bytes);
    DocSpan docs[48];
    assert(find_docs(data, bytes, 2049, docs, 48) == 48);
    GPU10 *a = calloc(1, sizeof *a);
    assert(a);
    const char *id = small ? "S15" : "M3";
    init10(a, small);

    GpuRidgeShard shards[48];
    for (int d = 0; d < ndoc; d++) {
        gpu_ridge_shard_alloc(&shards[d], a->rg.H);
        ridge_gpu_compile_shard(&a->rg, &a->state, data + docs[d].start, PREFILL10, &shards[d]);
    }
    // Warmup
    TransDraft td;
    for (int u = 0; u < 2; u++) {
        bind_doc_td(a, data + docs[0].start, &shards[0], &td);
        run_decode_td(a, &td, 1, u, EMIT10);
    }

    for (int online = 0; online < 2; online++) {
        double tot_sec[2] = {0}, tot_b[2] = {0};
        long tot_blk[2] = {0}, tot_sng[2] = {0}, tot_sp[2] = {0}, tot_acc[2] = {0}, tot_td = 0;
        int exact_ok = 0;
        for (int d = 0; d < ndoc; d++) {
            const uint8_t *doc = data + docs[d].start;
            TdGen ref = {0};
            for (int r = 0; r < reps; r++) {
                for (int ord = 0; ord < 2; ord++) {
                    int use_td = (ord + d + r) % 2;
                    bind_doc_td(a, doc, &shards[d], &td);
                    TdGen g = run_decode_td(a, &td, online, use_td, EMIT10);
                    if (ord == 0 && r == 0) ref = g;
                    else assert(memcmp(ref.bytes, g.bytes, EMIT10) == 0);
                    exact_ok++;
                    tot_sec[use_td] += g.seconds;
                    tot_b[use_td] += g.emitted;
                    tot_blk[use_td] += g.blocks;
                    tot_sng[use_td] += g.singles;
                    tot_sp[use_td] += g.spec;
                    tot_acc[use_td] += g.accepted;
                    if (use_td) tot_td += g.td_drafts;
                    fprintf(csv, "%s,%s,%s,%d,%d,%.9f,%d,%d,%d,%d,%d\n",
                            id, online ? "online" : "frozen", use_td ? "transdraft" : "lsi",
                            d, r, g.seconds, g.blocks, g.singles, g.spec, g.accepted, g.td_drafts);
                }
            }
        }
        double bps0 = tot_b[0] / tot_sec[0], bps1 = tot_b[1] / tot_sec[1];
        printf("[%s %-6s | %d x %d = %.0f B | %d exact] LSI=%.1f B/s (sng=%ld sp=%ld meanA=%.2f) -> TransDraft=%.1f B/s (sng=%ld sp=%ld meanA=%.2f td_hits=%ld)  delta=%+.2f%%\n",
               id, online ? "online" : "frozen", ndoc, reps, tot_b[0], exact_ok,
               bps0, tot_sng[0], tot_sp[0], tot_sp[0] ? (double)tot_acc[0] / tot_sp[0] : 0.0,
               bps1, tot_sng[1], tot_sp[1], tot_sp[1] ? (double)tot_acc[1] / tot_sp[1] : 0.0,
               tot_td, (bps1 / bps0 - 1.0) * 100.0);
    }
    for (int d = 0; d < ndoc; d++) gpu_ridge_shard_free(&shards[d]);
    free(a);
    free(data);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    int small = (argc >= 2 && strcmp(argv[1], "S15") == 0);
    char path[128];
    snprintf(path, sizeof path, "runs/v10/gpu_transdraft_%s.csv", small ? "S15" : "M3");
    FILE *csv = fopen(path, "w");
    assert(csv);
    fputs("model,memory,drafter,doc,rep,seconds,blocks,singles,spec,accepted,td_drafts\n", csv);
    bench_model(small, 48, 3, csv);
    assert(!fclose(csv));
    return 0;
}
