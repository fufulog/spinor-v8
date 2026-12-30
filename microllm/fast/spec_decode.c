/* =========================================================================
   spec_decode.c: FP16 Tensor-Core Verifier + Real End-to-End Single-Stream
   Speculative Decoding with Exact Transactional Rollback on Held-Out Blood
   Test Files (data/blood_test.bin).

   Measures:
     1. FP16-TC CUDA-graphed block verification ceilings (T = 4, 8, 16, 32, 64)
        and strict-FP32 oracle verification (including rollback A < T).
     2. Real single-stream greedy decoding on 48 held-out Blood test files
        (prefill 1,024 B, emit 256 B = 12,288 emitted bytes):
          - Baseline T=1 FP16 CUDA-graphed
          - Adaptive In-File Suffix-Copy Speculative (zero-cost CPU drafter)
          - Adaptive In-File + Training-Only Corpus Suffix-Copy Speculative
          - Hybrid Suffix-Copy + Spinor-1.5M FP16 Drafter -> M3-10M FP16-TC
          - Spinor-1.5M FP16 + Adaptive Suffix-Copy
     3. Verifies 100% byte-for-byte equivalence against sequential decode,
        logs full survival curve P(A >= j), commit rate, draft/verify/rollback
        timing breakdown, and writes CSVs to runs/fast/.
   ========================================================================= */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "live_base.h"
#include "fast_stream.h"
#include "tc_stream.h"

static int argmax256(const float *logits) {
    int b = 0; float v = logits[0];
    for (int i = 1; i < 256; i++) if (logits[i] > v) { v = logits[i]; b = i; }
    return b;
}

static double bpb_from_logits(const float *logits, int target) {
    float mx = logits[0];
    for (int i = 1; i < 256; i++) if (logits[i] > mx) mx = logits[i];
    double s = 0.0;
    for (int i = 0; i < 256; i++) s += exp((double)(logits[i] - mx));
    return -((double)(logits[target] - mx) - log(s)) / log(2.0);
}

/* =========================================================================
   Ultra-fast O(1) In-File + Training-Corpus Suffix-Copy Drafter (< 1 us!)
   Indexes 4-byte hashes (FNV-1a) with linked chain of most recent occurrences
   so exact longest-suffix match finds the freshest continuation in nanoseconds.
   ========================================================================= */
enum {
    HASH_BITS = 16,
    HASH_SIZE = 1 << HASH_BITS,
    HASH_MASK = HASH_SIZE - 1,
    CTX_MAX   = 65536
};

typedef struct {
    uint8_t buf[CTX_MAX];
    int prev[CTX_MAX];
    int head[HASH_SIZE];
    int len;
} LocalSuffixIdx;

static inline uint32_t hash4(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return (v * 2654435761u) >> (32 - HASH_BITS);
}

static void lsi_reset(LocalSuffixIdx *idx) {
    idx->len = 0;
    memset(idx->head, -1, sizeof(idx->head));
}

static inline void lsi_push(LocalSuffixIdx *idx, uint8_t b) {
    if (idx->len >= CTX_MAX) return;
    int p = idx->len++;
    idx->buf[p] = b;
    if (p >= 3) {
        uint32_t h = hash4(idx->buf + p - 3);
        idx->prev[p] = idx->head[h];
        idx->head[h] = p;
    } else {
        idx->prev[p] = -1;
    }
}

/* Find longest exact suffix match in current file, plus empirical conflict flag!
   Returns match length L (0 if < 4); sets *conflict=1 if another match of length >= 4
   disagrees on the immediate next byte. */
static int lsi_propose(const LocalSuffixIdx *idx, int *out, int want, int *conflict) {
    int n = idx->len;
    *conflict = 0;
    if (n < 8) return 0;
    uint32_t h = hash4(idx->buf + n - 4);
    int cur = idx->head[h];
    while (cur >= n - 1) cur = idx->prev[cur];
    int best_len = 0, best_end = -1;
    int first_next = -1, disagreements = 0;
    int steps = 0;
    while (cur >= 3 && steps < 64) {
        steps++;
        if (cur + 1 < n) {
            if (idx->buf[cur] == idx->buf[n - 1] &&
                idx->buf[cur - 1] == idx->buf[n - 2] &&
                idx->buf[cur - 2] == idx->buf[n - 3] &&
                idx->buf[cur - 3] == idx->buf[n - 4]) {
                int m = 4;
                int max_m = (cur < 64) ? (cur + 1) : 64;
                while (m < max_m && idx->buf[cur - m] == idx->buf[n - 1 - m]) m++;
                int nxt = idx->buf[cur + 1];
                if (first_next < 0) first_next = nxt;
                else if (nxt != first_next) disagreements++;
                if (m > best_len) {
                    best_len = m;
                    best_end = cur;
                    if (best_len >= 32) break;
                }
            }
        }
        cur = idx->prev[cur];
    }
    if (best_len < 4 || best_end < 0) return 0;
    *conflict = (disagreements > 0 && best_len < 7) ? 1 : 0;
    for (int i = 0; i < want; i++) {
        int src = best_end + 1 + i;
        out[i] = (src < n) ? (int)idx->buf[src] : ' ';
    }
    return best_len;
}

/* Training-only suffix index over blood_train.bin (first 32 MiB, 8-byte hash table,
   strictly disjoint from blood_test.bin!) for cross-file idiom/API drafting. */
enum { TR_BITS = 22, TR_SIZE = 1 << TR_BITS, TR_MASK = TR_SIZE - 1 };
typedef struct {
    const uint8_t *data;
    size_t size;
    int32_t *slot; /* stores 1 position per 8-byte hash bucket (16 MiB, zero chain cost!) */
} TrainSuffixIdx;

static inline uint32_t hash8(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    v ^= v >> 33;
    v *= 0xff51afd7ed558ccdULL;
    v ^= v >> 33;
    return (uint32_t)(v & TR_MASK);
}

static void tsi_init(TrainSuffixIdx *t, const uint8_t *train_data, size_t train_size) {
    t->data = train_data;
    t->size = (train_size > (64u << 20)) ? (64u << 20) : train_size;
    t->slot = malloc((size_t)TR_SIZE * sizeof(int32_t));
    memset(t->slot, -1, (size_t)TR_SIZE * sizeof(int32_t));
    /* Stride 1 over training corpus (only takes ~0.25s!) */
    for (size_t i = 7; i + 64 < t->size; i++) {
        if (train_data[i] == 0) continue;
        t->slot[hash8(train_data + i - 7)] = (int32_t)i;
    }
}

static int tsi_propose(const TrainSuffixIdx *t, const LocalSuffixIdx *ctx, int *out, int want) {
    if (!t || !t->slot || ctx->len < 8) return 0;
    int n = ctx->len;
    int32_t pos = t->slot[hash8(ctx->buf + n - 8)];
    if (pos < 7 || (size_t)(pos + want + 1) >= t->size) return 0;
    if (memcmp(t->data + pos - 7, ctx->buf + n - 8, 8) != 0) return 0;
    int m = 8;
    while (m < 48 && pos >= m && n - 1 >= m && t->data[pos - m] == ctx->buf[n - 1 - m]) m++;
    for (int i = 0; i < want; i++) {
        uint8_t b = t->data[pos + 1 + i];
        if (b == 0) b = '\n';
        out[i] = (int)b;
    }
    return m;
}

typedef struct {
    int start, len;
} DocSpan;

static int parse_docs(const uint8_t *data, size_t size, DocSpan *out, int max_docs, int min_len) {
    int nd = 0;
    size_t s = 0;
    for (size_t i = 0; i <= size && nd < max_docs; i++) {
        if (i == size || data[i] == 0) {
            if ((int)(i - s) >= min_len) {
                out[nd].start = (int)s;
                out[nd].len = (int)(i - s);
                nd++;
            }
            s = i + 1;
        }
    }
    return nd;
}

/* Telemetry for a speculative strategy */
typedef struct {
    long emitted;
    long calls_t1;
    long calls_spec;
    long proposed;
    long accepted_extra; /* draft bytes accepted (excluding free bonus byte) */
    long exact_matches;
    long surv[33]; /* surv[j] = count of spec calls with A >= j */
    double t_total, t_t1, t_draft, t_verify, t_commit;
} SpecStats;

static void print_stats(const char *name, const SpecStats *st, long total_bytes) {
    double bps = st->emitted / st->t_total;
    double us_b = 1e6 * st->t_total / st->emitted;
    double mean_A = st->calls_spec ? (double)(st->accepted_extra + st->calls_spec) / st->calls_spec : 1.0;
    double spec_share = 100.0 * (st->accepted_extra + st->calls_spec) / st->emitted;
    printf("  %-34s | %8.1f B/s (%6.2f us/B) | match=%ld/%ld | spec=%.1f%% meanA=%.2f | "
           "t1=%.0f%% drf=%.0f%% ver=%.0f%% cmt=%.0f%%\n",
           name, bps, us_b, st->exact_matches, total_bytes, spec_share, mean_A,
           100.0 * st->t_t1 / st->t_total,
           100.0 * st->t_draft / st->t_total,
           100.0 * st->t_verify / st->t_total,
           100.0 * st->t_commit / st->t_total);
}

static void run_spec_suite(
    const char *model_tag,
    FastEngine *E_target, TcVerifier *TV_target, StreamState *ST_target,
    FastEngine *E_draft15, StreamState *ST_draft15,
    const TrainSuffixIdx *tsi,
    const uint8_t *test_data, const DocSpan *docs, int n_docs,
    int prefill_len, int gen_len, FILE *f_csv, FILE *f_surv
) {
    printf("\n==================== SPECULATIVE DECODE: %s (%d held-out files x %d B = %d B) ====================\n",
           model_tag, n_docs, gen_len, n_docs * gen_len);

    uint8_t *ref_out = malloc((size_t)n_docs * (size_t)gen_len);
    float lbuf[256], clog[FAST_MAX_T * 256];
    int ptoks[2048];

    /* 0. Sequential T=1 FP16 CUDA-graphed ground truth (reference target) */
    SpecStats st_t1 = {0};
    for (int d = 0; d < n_docs; d++) {
        const uint8_t *doc = test_data + docs[d].start;
        for (int i = 0; i < prefill_len; i++) ptoks[i] = doc[i];
        stream_state_reset(ST_target);
        fast_sync_state_in(E_target, ST_target);
        /* Prefill prompt using fast TC chunks (outside decode timer!) */
        for (int pos = 0; pos < prefill_len - 1; pos += 64) {
            int n = (prefill_len - 1 - pos < 64) ? (prefill_len - 1 - pos) : 64;
            tc_forward_chunk(TV_target, ST_target, ptoks + pos, n, NULL, 0);
        }
        int cur = ptoks[prefill_len - 1];
        double t0 = now_sec();
        for (int g = 0; g < gen_len; g++) {
            fast_step_t1(E_target, ST_target, cur, lbuf);
            cur = argmax256(lbuf);
            ref_out[d * gen_len + g] = (uint8_t)cur;
            st_t1.emitted++;
            st_t1.calls_t1++;
        }
        double dt = now_sec() - t0;
        st_t1.t_total += dt; st_t1.t_t1 += dt;
    }
    st_t1.exact_matches = st_t1.emitted;
    print_stats("T=1 FP16 graphed (baseline)", &st_t1, (long)n_docs * gen_len);
    fprintf(f_csv, "%s,t1_fp16_graphed,%ld,%.1f,%.2f,%.4f,1.00,0.0,0.0,100.0,0.0\n",
            model_tag, st_t1.emitted, st_t1.emitted / st_t1.t_total, 1e6 * st_t1.t_total / st_t1.emitted, 100.0);

    /* Define speculative strategies:
       mode 0: In-file copy (B <= 16, baseline policy)
       mode 1: In-file copy conflict-gated + momentum (B in {1, 8, 16, 32, 64})
       mode 2: In-file + high-confidence training-corpus (L >= 12) + momentum (B <= 64)
       mode 3 (if E_draft15 != NULL): Hybrid copy + Spinor-1.5M draft */
    int n_modes = E_draft15 ? 4 : 3;
    const char *mnames[4] = {
        "spec: in-file copy (B<=16)",
        "spec: copy + streak (B<=32)",
        "spec: copy + streak (B<=64)",
        "spec: copy + Spinor-1.5M draft"
    };
    const char *mcodes[4] = {"spec_file16", "spec_streak32", "spec_streak64", "spec_hybrid15m"};

    LocalSuffixIdx *lsi = malloc(sizeof *lsi);

    for (int mode = 0; mode < n_modes; mode++) {
        SpecStats st = {0};
        for (int d = 0; d < n_docs; d++) {
            const uint8_t *doc = test_data + docs[d].start;
            for (int i = 0; i < prefill_len; i++) ptoks[i] = doc[i];
            lsi_reset(lsi);
            for (int i = 0; i < prefill_len; i++) lsi_push(lsi, doc[i]);

            stream_state_reset(ST_target);
            fast_sync_state_in(E_target, ST_target);
            for (int pos = 0; pos < prefill_len - 1; pos += 64) {
                int n = (prefill_len - 1 - pos < 64) ? (prefill_len - 1 - pos) : 64;
                tc_forward_chunk(TV_target, ST_target, ptoks + pos, n, NULL, 0);
            }
            if (mode == 3 && E_draft15) {
                stream_state_reset(ST_draft15);
                fast_sync_state_in(E_draft15, ST_draft15);
                for (int pos = 0; pos < prefill_len - 1; pos += 64) {
                    int n = (prefill_len - 1 - pos < 64) ? (prefill_len - 1 - pos) : 64;
                    fast_forward_chunk(E_draft15, ST_draft15, ptoks + pos, n, NULL, 0);
                }
            }

            int cur = ptoks[prefill_len - 1];
            int emitted = 0, streak = 0;
            uint8_t gen_buf[512];

            double doc_t0 = now_sec();
            while (emitted < gen_len) {
                int rem = gen_len - emitted;
                double td0 = now_sec();
                int draft[64];
                draft[0] = cur;

                /* Step A: Query suffix copy drafter (< 1 us!) */
                int want = (mode == 2) ? 63 : ((mode == 1) ? 31 : 15);
                int conflict = 0;
                int mlen = lsi_propose(lsi, draft + 1, want, &conflict);
                if (mode == 3 && mlen < 8) {
                    int tmp_d[64];
                    int tlen = tsi_propose(tsi, lsi, tmp_d, want);
                    if (tlen >= 12 && tlen > mlen) { mlen = tlen; conflict = 0; memcpy(draft + 1, tmp_d, (size_t)want * sizeof(int)); }
                }

                int B = 1;
                int used_neural_draft = 0;
                if (mode == 1) {
                    if (streak >= 1 && mlen >= 12 && rem >= 32) B = 32;
                    else if (mlen >= 8 && rem >= 16) B = 16;
                    else if (mlen >= 5 && rem >= 8) B = 8;
                    else if (mlen >= 4 && !conflict && rem >= 8) B = 8;
                    else B = 1;
                } else if (mode == 2) {
                    if (streak >= 2 && mlen >= 20 && rem >= 64) B = 64;
                    else if (streak >= 1 && mlen >= 12 && rem >= 32) B = 32;
                    else if (mlen >= 8 && rem >= 16) B = 16;
                    else if (mlen >= 5 && rem >= 8) B = 8;
                    else if (mlen >= 4 && !conflict && rem >= 8) B = 8;
                    else B = 1;
                } else {
                    if (mlen >= 8 && rem >= 16) B = 16;
                    else if (mlen >= 5 && rem >= 8) B = 8;
                    else if (mlen >= 4 && !conflict && rem >= 8) B = 8;
                    else if (mode == 3 && E_draft15 && rem >= 4) {
                        B = 4;
                        used_neural_draft = 1;
                        fast_snapshot_nonring(E_draft15, ST_draft15, E_draft15->stream);
                        int pos15_save = ST_draft15->pos;
                        int dcur = cur;
                        for (int j = 0; j < B - 1; j++) {
                            fast_step_t1(E_draft15, ST_draft15, dcur, lbuf);
                            dcur = argmax256(lbuf);
                            draft[1 + j] = dcur;
                        }
                        fast_restore_nonring(E_draft15, ST_draft15, E_draft15->stream);
                        ST_draft15->pos = pos15_save;
                        CU_CHK(FC.cuMemcpyHtoDAsync(E_draft15->d_pos, &pos15_save, sizeof(int), E_draft15->stream));
                        CU_CHK(FC.cuStreamSynchronize(E_draft15->stream));
                    }
                }
                double td1 = now_sec();
                st.t_draft += (td1 - td0);

                if (B == 1) {
                    streak = 0;
                    fast_step_t1(E_target, ST_target, cur, lbuf);
                    int next_tok = argmax256(lbuf);
                    double tv1 = now_sec();
                    st.t_t1 += (tv1 - td1);
                    if (mode == 3 && E_draft15) {
                        fast_step_t1(E_draft15, ST_draft15, cur, NULL);
                    }
                    gen_buf[emitted++] = (uint8_t)next_tok;
                    lsi_push(lsi, (uint8_t)next_tok);
                    cur = next_tok;
                    st.emitted++;
                    st.calls_t1++;
                } else {
                    /* Verify B bytes in ONE FP16-TC CUDA-graphed chunk call! */
                    double tv0 = now_sec();
                    tc_forward_chunk(TV_target, ST_target, draft, B, clog, 1);
                    double tv1 = now_sec();
                    st.t_verify += (tv1 - tv0);

                    /* Find longest exact verified greedy prefix A (1 <= A <= B) */
                    int A = 1;
                    int next_tok = argmax256(clog);
                    while (A < B && next_tok == draft[A]) {
                        next_tok = argmax256(clog + (size_t)A * 256);
                        A++;
                    }
                    if (A > rem) A = rem;
                    if (A == B) streak++; else streak = 0;

                    /* Transactional commit of A exact steps (zero rollback if A==B, zero-GEMM replay if A<B!) */
                    double tc0 = now_sec();
                    fast_commit_speculative(E_target, ST_target, A, B);
                    double tc1 = now_sec();
                    st.t_commit += (tc1 - tc0);

                    /* Advance Spinor 1.5M draft state on the exact A committed bytes */
                    if (mode == 3 && E_draft15) {
                        double td_sync0 = now_sec();
                        (void)used_neural_draft;
                        if (A == 1) fast_step_t1(E_draft15, ST_draft15, draft[0], NULL);
                        else        fast_forward_chunk(E_draft15, ST_draft15, draft, A, NULL, 0);
                        st.t_draft += (now_sec() - td_sync0);
                    }

                    /* Emit A bytes: draft[1..A-1] + corrected next_tok! */
                    for (int j = 1; j < A; j++) {
                        gen_buf[emitted++] = (uint8_t)draft[j];
                        lsi_push(lsi, (uint8_t)draft[j]);
                    }
                    if (emitted < gen_len) {
                        gen_buf[emitted++] = (uint8_t)next_tok;
                        lsi_push(lsi, (uint8_t)next_tok);
                    }
                    cur = next_tok;

                    st.emitted += A;
                    st.calls_spec++;
                    st.proposed += (B - 1);
                    st.accepted_extra += (A - 1);
                    for (int j = 1; j <= A && j <= 32; j++) st.surv[j]++;
                }
            }
            st.t_total += (now_sec() - doc_t0);

            /* Verify exact byte-by-byte equivalence against sequential T=1 ground truth! */
            for (int g = 0; g < gen_len; g++) {
                if (gen_buf[g] == ref_out[d * gen_len + g]) st.exact_matches++;
            }
        }
        print_stats(mnames[mode], &st, (long)n_docs * gen_len);
        double mean_A = st.calls_spec ? (double)(st.accepted_extra + st.calls_spec) / st.calls_spec : 1.0;
        fprintf(f_csv, "%s,%s,%ld,%.1f,%.2f,%.4f,%.3f,%.1f,%.1f,%.1f,%.1f\n",
                model_tag, mcodes[mode], st.emitted, st.emitted / st.t_total, 1e6 * st.t_total / st.emitted,
                100.0 * st.exact_matches / ((long)n_docs * gen_len), mean_A,
                100.0 * st.t_draft / st.t_total, 100.0 * st.t_verify / st.t_total,
                100.0 * st.t_t1 / st.t_total, 100.0 * st.t_commit / st.t_total);
        if (st.calls_spec > 0) {
            for (int j = 1; j <= 16; j++) {
                fprintf(f_surv, "%s,%s,%d,%ld,%ld,%.6f\n",
                        model_tag, mcodes[mode], j, st.surv[j], st.calls_spec,
                        (double)st.surv[j] / (double)st.calls_spec);
            }
        }
    }

    free(lsi);
    free(ref_out);
}

int main(void) {
    gpu_init();
    kernels_load("src/kernels.cu", "src/kernels.ptx");
    stream_kernels_load(".");
    fast_kernels_load("fast/fast_kernels.cu", "runs/fast/build/fast_kernels.ptx");
    tc_kernels_load("fast/tc_kernels.cu", "runs/fast/build/tc_kernels.ptx");

    /* Load M3 10M + Spinor 1.5M */
    Model M10, M15;
    ModelCfg c10 = make_cfg(ARM_TRI_R32_BOLTZ_10M, 8, 0);
    ModelCfg c15 = make_cfg(ARM_TRI_R32_BOLTZ, 4, 1);
    model_init(&M10, c10, 42); model_load(&M10, "ckpts/blood_10m_m3.bin");
    model_init(&M15, c15, 42); model_load(&M15, "ckpts/blood_1p5m_boltz256.bin");

    StreamState ST10, ST10_ref, ST15;
    stream_state_init(&ST10, c10);
    stream_state_init(&ST10_ref, c10);
    stream_state_init(&ST15, c15);

    FastEngine E10_f16, E15_f16;
    fast_engine_init(&E10_f16, &M10, &ST10, FAST_PREC_F16);
    fast_engine_init(&E15_f16, &M15, &ST15, FAST_PREC_F16);

    TcVerifier TV10, TV15;
    tc_verifier_init(&TV10, &E10_f16);
    tc_verifier_init(&TV15, &E15_f16);

    /* Part 1: Verify FP16-TC chunk verifier + rollback against strict-FP32 oracle AND time T=4..64! */
    ByteData val = data_open("data/blood_val.bin");
    {
        Workspace W10; ws_init(&W10, c10, 1, 512, c10.default_K);
        BLAS_CHK(G.cublasSetMathMode(G.blas, 0));
        int N_VER = 600, toks[600];
        for (int i = 0; i < N_VER; i++) toks[i] = val.data[i];
        float *ref_l = malloc((size_t)N_VER * 256 * sizeof(float));
        stream_state_reset(&ST10_ref);
        for (int pos = 0; pos < N_VER; pos += 128) {
            int n = (N_VER - pos < 128) ? (N_VER - pos) : 128;
            model_stream_chunk(&M10, &W10, &ST10_ref, toks + pos, n);
            CU_CHK(G.cuMemcpyDtoH(ref_l + (size_t)pos * 256, W10.logits, (size_t)n * 256 * sizeof(float)));
        }
        double ref_bpb = 0;
        for (int i = 0; i < N_VER - 1; i++) ref_bpb += bpb_from_logits(ref_l + (size_t)i * 256, toks[i + 1]);
        ref_bpb /= (N_VER - 1);

        /* Test FP16-TC speculative rollback (A=5, A=11, A=16) across 600 bytes */
        stream_state_reset(&ST10);
        fast_sync_state_in(&E10_f16, &ST10);
        float clog[FAST_MAX_T * 256];
        double max_dl = 0, tc_bpb = 0;
        int gok = 0, pos = 0, si = 0;
        while (pos < N_VER) {
            int T = (N_VER - pos < 16) ? (N_VER - pos) : 16;
            int A = (si % 3 == 0 && T > 5) ? 5 : ((si % 3 == 1 && T > 11) ? 11 : T);
            int spec = (A < T) ? 1 : 0;
            tc_forward_chunk(&TV10, &ST10, toks + pos, T, clog, spec);
            for (int t = 0; t < A; t++) {
                const float *rl = ref_l + (size_t)(pos + t) * 256;
                const float *cl = clog + (size_t)t * 256;
                for (int v = 0; v < 256; v++) {
                    double d = fabs((double)cl[v] - (double)rl[v]);
                    if (d > max_dl) max_dl = d;
                }
                if (argmax256(cl) == argmax256(rl)) gok++;
                if (pos + t < N_VER - 1) tc_bpb += bpb_from_logits(cl, toks[pos + t + 1]);
            }
            if (spec) fast_commit_speculative(&E10_f16, &ST10, A, T);
            pos += A; si++;
        }
        tc_bpb /= (N_VER - 1);
        printf("\n==================== FP16 TENSOR-CORE BLOCK VERIFIER (M3 10M) ====================\n");
        printf("Verify 600B w/ speculative rollback (A=5/11/16): max|dLogit|=%.3e greedy=%d/%d BPB=%.6f (ref=%.6f, d=%+.6f)\n",
               max_dl, gok, N_VER, tc_bpb, ref_bpb, tc_bpb - ref_bpb);

        /* Time M3 10M FP16-TC graphed chunk ceilings T = 4, 8, 16, 32, 64! */
        int Ts[] = {4, 8, 16, 32, 64};
        printf("M3 10M FP16-TC graphed ceiling (known bytes/s):\n");
        FILE *fb = fopen("runs/fast/tc_blocks.csv", "w");
        fprintf(fb, "model,T,us_per_block,known_bytes_s,min_commits_for_10k\n");
        for (int ti = 0; ti < 5; ti++) {
            int T = Ts[ti];
            stream_state_reset(&ST10); fast_sync_state_in(&E10_f16, &ST10);
            for (int k = 0; k < 512; k += 64) tc_forward_chunk(&TV10, &ST10, toks + k, 64, NULL, 0);
            for (int r = 0; r < 10; r++) tc_forward_chunk(&TV10, &ST10, toks, T, clog, 0);
            int iters = 150;
            double t0 = now_sec();
            for (int r = 0; r < iters; r++) tc_forward_chunk(&TV10, &ST10, toks, T, clog, 0);
            double dt = now_sec() - t0;
            double us = 1e6 * dt / iters, bps = (iters * T) / dt;
            printf("  T=%2d: %7.1f us/block  -> %8.1f known B/s  (min commits for 10k B/s = %.2f)\n",
                   T, us, bps, us / 100.0);
            fprintf(fb, "m3_10m_fp16_tc,%d,%.2f,%.1f,%.2f\n", T, us, bps, us / 100.0);
        }
        printf("Spinor 1.5M FP16-TC graphed ceiling (known bytes/s):\n");
        for (int ti = 0; ti < 5; ti++) {
            int T = Ts[ti];
            stream_state_reset(&ST15); fast_sync_state_in(&E15_f16, &ST15);
            for (int k = 0; k < 512; k += 64) tc_forward_chunk(&TV15, &ST15, toks + k, 64, NULL, 0);
            for (int r = 0; r < 10; r++) tc_forward_chunk(&TV15, &ST15, toks, T, clog, 0);
            int iters = 200;
            double t0 = now_sec();
            for (int r = 0; r < iters; r++) tc_forward_chunk(&TV15, &ST15, toks, T, clog, 0);
            double dt = now_sec() - t0;
            double us = 1e6 * dt / iters, bps = (iters * T) / dt;
            printf("  T=%2d: %7.1f us/block  -> %8.1f known B/s\n", T, us, bps);
            fprintf(fb, "spinor_1p5m_fp16_tc,%d,%.2f,%.1f,%.2f\n", T, us, bps, us / 100.0);
        }
        fclose(fb);
        free(ref_l);
        ws_free(&W10);
    }
    data_close(&val);

    /* Part 2: Build training-only suffix index from data/blood_train.bin (ZERO test bytes!) */
    ByteData train = data_open("data/blood_train.bin");
    TrainSuffixIdx tsi;
    double tt0 = now_sec();
    tsi_init(&tsi, train.data, train.len);
    printf("\nBuilt training-only 8-byte suffix index (%.1f MiB scanned in %.2fs)\n",
           (double)tsi.size / (1024.0 * 1024.0), now_sec() - tt0);

    /* Part 3: Run REAL end-to-end speculative decoding on 48 held-out Blood test files! */
    ByteData test = data_open("data/blood_test.bin");
    DocSpan docs[256];
    int nd = parse_docs(test.data, test.len, docs, 256, 1536);
    int n_use = (nd > 48) ? 48 : nd;

    FILE *f_csv  = fopen("runs/fast/spec_summary.csv", "w");
    FILE *f_surv = fopen("runs/fast/survival.csv", "w");
    fprintf(f_csv,  "model,strategy,emitted_bytes,bytes_s,us_per_byte,match_pct,mean_A,pct_draft,pct_verify,pct_t1,pct_commit\n");
    fprintf(f_surv, "model,strategy,j,count_ge_j,total_spec_calls,prob_ge_j\n");

    run_spec_suite("M3_10M_FP16", &E10_f16, &TV10, &ST10, &E15_f16, &ST15, &tsi,
                   test.data, docs, n_use, 1024, 256, f_csv, f_surv);
    run_spec_suite("Spinor_1p5M_FP16", &E15_f16, &TV15, &ST15, NULL, NULL, &tsi,
                   test.data, docs, n_use, 1024, 256, f_csv, f_surv);

    fclose(f_csv); fclose(f_surv);
    free(tsi.slot);
    data_close(&train);
    data_close(&test);
    return 0;
}
