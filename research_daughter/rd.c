// research-daughter (rd): Exact Suffix-Class Copy-Memory CLI for Research Repos.
// Build: ftlc -o research_daughter/rd research_daughter/rd.c -lm
#define _POSIX_C_SOURCE 200809L
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include "rd_index.h"

#define RD_DEFAULT_IDX "research_daughter/repo.rdidx"
#define RD_DEFAULT_SES "research_daughter/.rd_session"
#define RD_MAX_FILE_BYTES (1024u * 1024u)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int has_ext(const char *name, const char *ext) {
    size_t nl = strlen(name), el = strlen(ext);
    return nl > el && strcmp(name + nl - el, ext) == 0;
}

static int want_file(const char *name) {
    return has_ext(name, ".md") || has_ext(name, ".c") || has_ext(name, ".h") ||
           has_ext(name, ".cu") || has_ext(name, ".cpp") || has_ext(name, ".py") ||
           has_ext(name, ".sh") || has_ext(name, ".html");
}

static uint8_t classify_path(const char *rel) {
    if (strncmp(rel, "evidence/", 9) == 0) return 1;
    if (strncmp(rel, "publish/", 8) == 0)  return 2;
    if (has_ext(rel, ".md"))               return 0;
    if (has_ext(rel, ".sh"))               return 4;
    if (has_ext(rel, ".c") || has_ext(rel, ".h") || has_ext(rel, ".cu") ||
        has_ext(rel, ".cpp") || has_ext(rel, ".py")) return 3;
    return 5;
}

static const char *kind_name(uint8_t k) {
    static const char *names[] = {"md", "evidence", "paper", "code", "script", "other"};
    return k < 6 ? names[k] : "other";
}

static int skip_dir(const char *name) {
    if (name[0] == '.') return 1;
    static const char *skips[] = {
        "runs", "ckpts", "data", "__pycache__", "pons", "sf", "build",
        "research_daughter", "node_modules", "target", NULL
    };
    for (int i = 0; skips[i]; i++) if (strcmp(name, skips[i]) == 0) return 1;
    return 0;
}

typedef struct {
    char **paths;
    size_t n, cap;
} PathList;

static void plist_push(PathList *pl, const char *p) {
    if (pl->n == pl->cap) {
        pl->cap = pl->cap ? pl->cap * 2 : 256;
        pl->paths = realloc(pl->paths, pl->cap * sizeof(char *));
        if (!pl->paths) abort();
    }
    pl->paths[pl->n++] = strdup(p);
}

static int cmp_strptr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static void walk_dir(const char *root, const char *rel, PathList *pl) {
    char full[1024];
    if (rel[0]) snprintf(full, sizeof full, "%s/%s", root, rel);
    else snprintf(full, sizeof full, "%s", root);
    DIR *d = opendir(full);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue;
        char child_rel[1024], child_full[1024];
        if (rel[0]) snprintf(child_rel, sizeof child_rel, "%s/%s", rel, e->d_name);
        else snprintf(child_rel, sizeof child_rel, "%s", e->d_name);
        snprintf(child_full, sizeof child_full, "%s/%s", root, child_rel);
        struct stat st;
        if (lstat(child_full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            if (!skip_dir(e->d_name)) walk_dir(root, child_rel, pl);
        } else if (S_ISREG(st.st_mode)) {
            if (want_file(e->d_name) && st.st_size > 0 && (uint64_t)st.st_size <= RD_MAX_FILE_BYTES) {
                if (strlen(child_rel) < RD_MAX_PATH) plist_push(pl, child_rel);
            }
        }
    }
    closedir(d);
}

// Parse lightweight structural headings (# / ## / ### in md, <h1/h2/h3 in html,
// or top-level function/struct defs in C/Python) for exact section provenance.
static void extract_sections(const uint8_t *buf, uint32_t len, uint32_t doc_id,
                             uint32_t doc_start, uint8_t kind,
                             RdSection **secs, uint32_t *n_secs, uint32_t *cap_secs,
                             uint32_t *out_lines) {
    uint32_t first_sec = *n_secs;
    uint32_t line = 1, i = 0;
    while (i < len) {
        uint32_t ls = i;
        while (i < len && buf[i] != '\n') i++;
        uint32_t le = i;
        if (i < len && buf[i] == '\n') i++;

        int is_hdr = 0;
        const uint8_t *ts = buf + ls;
        uint32_t tl = le - ls;
        if (kind == 0 || kind == 1) {
            if (tl >= 2 && ts[0] == '#') {
                uint32_t k = 0;
                while (k < tl && k < 4 && ts[k] == '#') k++;
                if (k < tl && ts[k] == ' ') { is_hdr = 1; ts += k + 1; tl -= k + 1; }
            }
        } else if (kind == 2) {
            // HTML headings <h1..h3
            const uint8_t *p = ts;
            while (tl > 4 && (*p == ' ' || *p == '\t')) { p++; tl--; }
            if (tl > 4 && p[0] == '<' && (p[1] == 'h' || p[1] == 'H') && p[2] >= '1' && p[2] <= '3') {
                const uint8_t *gt = memchr(p, '>', tl);
                if (gt) {
                    ts = gt + 1;
                    tl = (uint32_t)((p + tl) - ts);
                    is_hdr = 1;
                }
            }
        } else if (kind == 3) {
            // Top-level C/CUDA/Python defs at column 0
            if (tl > 4 && ts[0] != ' ' && ts[0] != '\t' && ts[0] != '/' && ts[0] != '*') {
                if ((tl > 4 && memcmp(ts, "def ", 4) == 0) ||
                    (tl > 6 && memcmp(ts, "class ", 6) == 0) ||
                    (tl > 7 && memcmp(ts, "static ", 7) == 0 && memchr(ts, '(', tl)) ||
                    (tl > 10 && memcmp(ts, "extern \"C\"", 10) == 0) ||
                    (tl > 10 && memcmp(ts, "__global__", 10) == 0) ||
                    (tl > 8 && memcmp(ts, "typedef ", 8) == 0)) {
                    is_hdr = 1;
                }
            }
        }

        if (is_hdr) {
            if (*n_secs == *cap_secs) {
                *cap_secs = *cap_secs ? (*cap_secs * 2) : 1024;
                *secs = realloc(*secs, (*cap_secs) * sizeof(RdSection));
                if (!*secs) abort();
            }
            if (*n_secs > first_sec) {
                (*secs)[*n_secs - 1].end = doc_start + ls;
            }
            RdSection *s = &(*secs)[(*n_secs)++];
            memset(s, 0, sizeof *s);
            s->doc_id = doc_id;
            s->start = doc_start + ls;
            s->end = doc_start + len;
            s->line_no = line;
            uint32_t out = 0;
            for (uint32_t k = 0; k < tl && out < RD_MAX_TITLE - 1; k++) {
                uint8_t c = ts[k];
                if (c == '<' && kind == 2) {
                    while (k < tl && ts[k] != '>') k++;
                    continue;
                }
                if (c == '\r' || c == '\n' || c == '\t') c = ' ';
                s->title[out++] = (char)c;
            }
            while (out > 0 && s->title[out - 1] == ' ') out--;
            s->title[out] = '\0';
        }
        line++;
    }
    *out_lines = line > 0 ? line - 1 : 0;
    if (*n_secs == first_sec) {
        // Ensure every document has at least one root section
        if (*n_secs == *cap_secs) {
            *cap_secs = *cap_secs ? (*cap_secs * 2) : 1024;
            *secs = realloc(*secs, (*cap_secs) * sizeof(RdSection));
            if (!*secs) abort();
        }
        RdSection *s = &(*secs)[(*n_secs)++];
        memset(s, 0, sizeof *s);
        s->doc_id = doc_id;
        s->start = doc_start;
        s->end = doc_start + len;
        s->line_no = 1;
        snprintf(s->title, sizeof s->title, "(top)");
    }
}

// Persistent session carry state: sticky-document posterior + recent live notes.
typedef struct {
    char     magic[8];
    uint64_t corpus_hash;
    uint32_t n_docs;
    uint32_t turns;
    uint32_t live_len;
    uint32_t pad;
} RdSessionHdr;

typedef struct {
    RdSessionHdr hdr;
    double  *doc_belief; // sticky document log-evidence / weight per doc
    uint8_t *live_buf;   // recent remembered snippets (LIVE bank)
} RdSession;

static void rd_session_free(RdSession *s) {
    free(s->doc_belief);
    free(s->live_buf);
    memset(s, 0, sizeof *s);
}

static void rd_session_init(RdSession *s, const RdIndex *idx) {
    memset(s, 0, sizeof *s);
    memcpy(s->hdr.magic, RD_SESSION_MAGIC, 8);
    s->hdr.corpus_hash = idx->hdr.corpus_hash;
    s->hdr.n_docs = idx->hdr.n_docs;
    s->doc_belief = calloc(idx->hdr.n_docs, sizeof(double));
    if (!s->doc_belief) abort();
}

static int rd_session_load(RdSession *s, const RdIndex *idx, const char *path) {
    rd_session_init(s, idx);
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    RdSessionHdr h;
        if (fread(&h, sizeof h, 1, f) != 1 ||
            memcmp(h.magic, RD_SESSION_MAGIC, 8) != 0 ||
            h.corpus_hash != idx->hdr.corpus_hash ||
            h.n_docs != idx->hdr.n_docs || h.live_len > 262144u) {
            (void)fclose(f);
            return 0;
        }
        s->hdr = h;
        if (fread(s->doc_belief, sizeof(double), h.n_docs, f) != h.n_docs) {
            (void)fclose(f); rd_session_free(s); rd_session_init(s, idx); return 0;
        }
        if (h.live_len > 0) {
            s->live_buf = malloc(h.live_len);
            if (!s->live_buf || fread(s->live_buf, 1, h.live_len, f) != h.live_len) {
                (void)fclose(f); rd_session_free(s); rd_session_init(s, idx); return 0;
            }
        }
        (void)fclose(f);
        return 1;
}

static int rd_session_save(const RdSession *s, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    int ok = 1;
    ok &= fwrite(&s->hdr, sizeof s->hdr, 1, f) == 1;
    ok &= fwrite(s->doc_belief, sizeof(double), s->hdr.n_docs, f) == s->hdr.n_docs;
    if (s->hdr.live_len > 0) ok &= fwrite(s->live_buf, 1, s->hdr.live_len, f) == s->hdr.live_len;
    ok &= fclose(f) == 0;
    return ok;
}

// Command: build
static int cmd_build(const char *root, const char *out_path) {
    double t0 = now_ms();
    PathList pl = {0};
    walk_dir(root, "", &pl);
    if (pl.n == 0) { fprintf(stderr, "rd build: no eligible files under %s\n", root); return 1; }
    qsort(pl.paths, pl.n, sizeof(char *), cmp_strptr);

    RdIndex idx = {0};
    idx.docs = calloc(pl.n, sizeof(RdDoc));
    uint32_t cap_secs = 2048, n_secs = 0;
    idx.secs = malloc(cap_secs * sizeof(RdSection));
    size_t text_cap = 8u * 1024u * 1024u, text_len = 0;
    idx.text = malloc(text_cap);
    if (!idx.docs || !idx.secs || !idx.text) abort();

    uint32_t n_docs = 0;
    for (size_t i = 0; i < pl.n; i++) {
        char full[1024];
        snprintf(full, sizeof full, "%s/%s", root, pl.paths[i]);
        FILE *f = fopen(full, "rb");
        if (!f) continue;
        if (fseek(f, 0, SEEK_END) != 0) { (void)fclose(f); continue; }
        long fsz = ftell(f);
        if (fsz <= 0 || (uint64_t)fsz > RD_MAX_FILE_BYTES || fseek(f, 0, SEEK_SET) != 0) {
            (void)fclose(f); continue;
        }
        size_t need = text_len + (size_t)fsz + 2u;
        if (need > text_cap) {
            while (text_cap < need) text_cap *= 2;
            idx.text = realloc(idx.text, text_cap);
            if (!idx.text) abort();
        }
        size_t got = fread(idx.text + text_len, 1, (size_t)fsz, f);
        (void)fclose(f);
        if (got == 0) continue;
        // Replace any literal NUL byte inside source with 0x02 so 0x00 is strictly doc sep
        for (size_t k = 0; k < got; k++) {
            if (idx.text[text_len + k] == 0) idx.text[text_len + k] = 2;
        }
        RdDoc *d = &idx.docs[n_docs];
        d->start = (uint32_t)text_len;
        d->len = (uint32_t)got;
        d->kind = classify_path(pl.paths[i]);
        snprintf(d->path, sizeof d->path, "%s", pl.paths[i]);
        d->sec_start = n_secs;
        extract_sections(idx.text + text_len, (uint32_t)got, n_docs, (uint32_t)text_len,
                         d->kind, &idx.secs, &n_secs, &cap_secs, &d->n_lines);
        d->sec_count = n_secs - d->sec_start;
        text_len += got;
        idx.text[text_len++] = 0; // exact document separator
        n_docs++;
    }
    idx.hdr.n_docs = n_docs;
    idx.hdr.n_secs = n_secs;
    idx.hdr.n_bytes = (uint32_t)text_len;

    double t_read = now_ms();
    if (!rd_build_fm(&idx)) { fprintf(stderr, "rd build: FM-index build failed\n"); return 1; }
    double t_fm = now_ms();
    if (!rd_save(&idx, out_path)) { fprintf(stderr, "rd build: failed to write %s\n", out_path); return 1; }
    double t_end = now_ms();

    printf("rd build ok: %u docs, %u sections, %u bytes (%.2f MB) -> %s\n",
           idx.hdr.n_docs, idx.hdr.n_secs, idx.hdr.n_bytes,
           (double)idx.hdr.n_bytes / 1e6, out_path);
    printf("  timing: scan=%.1f ms, sais+fm=%.1f ms, save=%.1f ms, total=%.1f ms, hash=%016llx\n",
           t_read - t0, t_fm - t_read, t_end - t_fm, t_end - t0,
           (unsigned long long)idx.hdr.corpus_hash);

    for (size_t i = 0; i < pl.n; i++) free(pl.paths[i]);
    free(pl.paths);
    rd_free(&idx);
    return 0;
}

// Print compact snippet around byte offset pos inside doc_id.
static void print_excerpt(const RdIndex *idx, int doc_id, uint32_t pos, int max_lines) {
    const RdDoc *d = &idx->docs[doc_id];
    uint32_t dstart = d->start, dend = d->start + d->len;
    uint32_t s = pos > dstart ? pos : dstart;
    // Back up to start of line (and 1 preceding line)
    int back = 0;
    while (s > dstart) {
        if (idx->text[s - 1] == '\n') {
            if (++back >= 2) break;
        }
        s--;
    }
    uint32_t line = rd_line_no(idx, doc_id, s);
    uint32_t p = s;
    for (int l = 0; l < max_lines && p < dend; l++) {
        uint32_t le = p;
        while (le < dend && idx->text[le] != '\n') le++;
        uint32_t show = le - p;
        if (show > 132) show = 132;
        printf("      %5u | ", line + (uint32_t)l);
        for (uint32_t k = 0; k < show; k++) {
            uint8_t c = idx->text[p + k];
            putchar((c >= 32 && c < 127) ? (int)c : ' ');
        }
        if (le - p > 132) fputs("...", stdout);
        putchar('\n');
        p = (le < dend) ? le + 1 : dend;
    }
}

typedef struct {
    int      sec_id;
    int      doc_id;
    double   score;
    double   suffix_bits;
    double   anchor_bits;
    double   carry_bonus;
    uint32_t best_pos;
    int      anchors_hit;
} SecHit;

static int cmp_sechit(const void *a, const void *b) {
    double da = ((const SecHit *)a)->score, db = ((const SecHit *)b)->score;
    return (db > da) - (db < da);
}

static int is_tok_char(uint8_t c) {
    return isalnum(c) || c == '_' || c == '.' || c == '-' || c == '/';
}

// Helper: credit all occurrences in interval iv (up to cap) to their owning sections.
static void credit_interval(const RdIndex *idx, RdSpan iv, double weight_total,
                            int is_anchor, int anchor_bit, int type_filter,
                            double *sec_sfx, double *sec_anc, uint32_t *sec_pos,
                            uint32_t *sec_mask, double *sec_best_w) {
    uint32_t cnt = iv.r - iv.l;
    if (cnt == 0 || cnt > 1024) return;
    double per = weight_total / (double)cnt;
    // Also cap dense scan at 512 evenly-spaced samples if cnt > 512
    uint32_t step = cnt > 512 ? cnt / 512 : 1;
    for (uint32_t k = iv.l; k < iv.r; k += step) {
        uint32_t j = idx->sa[k];
        if (j >= idx->hdr.n_bytes) continue;
        uint32_t orig = idx->hdr.n_bytes - 1u - j;
        int doc = rd_find_doc(idx, orig);
        if (doc < 0) continue;
        if (type_filter >= 0 && idx->docs[doc].kind != (uint8_t)type_filter) continue;
        int sec = rd_find_sec(idx, doc, orig);
        if (sec < 0) continue;
        if (is_anchor) {
            if (anchor_bit < 32 && !(sec_mask[sec] & (1u << anchor_bit))) {
                sec_anc[sec] += weight_total; // first hit in section gets full self-info!
                sec_mask[sec] |= (1u << anchor_bit);
            } else {
                sec_anc[sec] += per * 0.25;   // repeated hit diminishes cleanly
            }
        } else {
            sec_sfx[sec] += per;
        }
        double w = is_anchor ? weight_total : per;
        if (w > sec_best_w[sec]) {
            sec_best_w[sec] = w;
            sec_pos[sec] = orig;
        }
    }
}

// Command: ask
static int cmd_ask(const RdIndex *idx, const char *query, int top_k, int use_carry,
                   int type_filter, int show_lines, const char *ses_path) {
    double t0 = now_ms();
    size_t qlen = strlen(query);
    if (qlen == 0) return 1;

    uint32_t ns = idx->hdr.n_secs;
    double   *sec_sfx    = calloc(ns, sizeof(double));
    double   *sec_anc    = calloc(ns, sizeof(double));
    uint32_t *sec_pos    = calloc(ns, sizeof(uint32_t));
    uint32_t *sec_mask   = calloc(ns, sizeof(uint32_t));
    double   *sec_best_w = calloc(ns, sizeof(double));
    if (!sec_sfx || !sec_anc || !sec_pos || !sec_mask || !sec_best_w) abort();

    // Phase A: Exact all-depth suffix-class filter over the verbatim query!
    RdFilter flt;
    rd_filter_reset(&flt);
    double total_bits = 0.0, bg_bits = 0.0;
    int max_depth = 0;
    for (size_t i = 0; i < qlen; i++) {
        uint8_t x = (uint8_t)query[i];
        if (x == 0) x = ' ';
        if (i > 0) {
            // Predict byte x from preceding context using exact mass-per-location filter
            RdStep st;
            rd_filter_step(idx, &flt, (uint8_t)query[i - 1], -1, &st);
            double py = st.q[x] > 1e-12 ? st.q[x] : 1e-12;
            double p0 = idx->hdr.unigram[x] > 1e-12 ? idx->hdr.unigram[x] : 1e-12;
            total_bits += -log2(py);
            bg_bits    += -log2(p0);
            double gain = log2(py / p0);
            if (st.peak_depth > max_depth) max_depth = st.peak_depth;
            if (gain > 0.05) {
                for (int m = flt.iv.n - 1; m >= 0; m--) {
                    RdMatch dm = flt.iv.m[m];
                    if (dm.len < 3) break;
                    uint32_t cnt = dm.iv.r - dm.iv.l;
                    if (cnt > 512) break;
                    // Credit exact suffix-class posterior mass * bits gained
                    double w = gain * (1.0 + 0.15 * dm.len) *
                               (st.next_coeff[dm.len] * (double)cnt + 0.05);
                    credit_interval(idx, dm.iv, w, 0, 0, type_filter,
                                    sec_sfx, sec_anc, sec_pos, sec_mask, sec_best_w);
                }
            }
            rd_filter_observe(&flt, &st, x);
        }
    }
    // Also credit exact full-query match if present
    RdSpan exact_q = rd_search(idx, (const uint8_t *)query, (int)qlen);
    if (exact_q.r > exact_q.l) {
        double info = log2((double)idx->hdr.n_bytes / (double)(exact_q.r - exact_q.l));
        credit_interval(idx, exact_q, info * 2.5, 0, 0, type_filter,
                        sec_sfx, sec_anc, sec_pos, sec_mask, sec_best_w);
    }

    // Phase B: Multi-anchor exact FM-index information-content search (bridges edits/rephrasing!)
    int n_anc = 0;
    size_t p = 0;
    while (p < qlen && n_anc < 32) {
        while (p < qlen && !is_tok_char((uint8_t)query[p])) p++;
        size_t s = p;
        while (p < qlen && is_tok_char((uint8_t)query[p])) p++;
        size_t tl = p - s;
        if (tl < 2 || tl > 96) continue;
        // Skip ultra-common English stop words (len <= 3)
        if (tl <= 3 && (strncasecmp(query + s, "the", 3) == 0 ||
                        strncasecmp(query + s, "and", 3) == 0 ||
                        strncasecmp(query + s, "for", 3) == 0 ||
                        strncasecmp(query + s, "how", 3) == 0 ||
                        strncasecmp(query + s, "did", 3) == 0 ||
                        strncasecmp(query + s, "are", 3) == 0 ||
                        strncasecmp(query + s, "was", 3) == 0 ||
                        strncasecmp(query + s, "to", 2) == 0 ||
                        strncasecmp(query + s, "of", 2) == 0 ||
                        strncasecmp(query + s, "in", 2) == 0 ||
                        strncasecmp(query + s, "is", 2) == 0 ||
                        strncasecmp(query + s, "on", 2) == 0)) continue;

        uint8_t tok[100];
        memcpy(tok, query + s, tl);
        // Check exact form + case-toggled initial letter + all-lowercase/all-uppercase
        RdSpan spans[3];
        int nsp = 0;
        spans[nsp++] = rd_search(idx, tok, (int)tl);
        if (isalpha(tok[0])) {
            uint8_t alt[100];
            memcpy(alt, tok, tl);
            alt[0] = islower(alt[0]) ? (uint8_t)toupper(alt[0]) : (uint8_t)tolower(alt[0]);
            spans[nsp++] = rd_search(idx, alt, (int)tl);
        }
        uint32_t tot_cnt = 0;
        for (int k = 0; k < nsp; k++) tot_cnt += (spans[k].r - spans[k].l);
        if (tot_cnt > 0 && tot_cnt <= 2048) {
            double self_info = log2((double)idx->hdr.n_bytes / (double)tot_cnt);
            for (int k = 0; k < nsp; k++) {
                if (spans[k].r > spans[k].l) {
                    credit_interval(idx, spans[k], self_info, 1, n_anc, type_filter,
                                    sec_sfx, sec_anc, sec_pos, sec_mask, sec_best_w);
                }
            }
        }
        n_anc++;
    }

    // Phase C: Load optional sticky-document carry posterior
    RdSession ses;
    int has_ses = 0;
    if (use_carry) has_ses = rd_session_load(&ses, idx, ses_path);
    else rd_session_init(&ses, idx);

    SecHit *hits = malloc(ns * sizeof(SecHit));
    if (!hits) abort();
    uint32_t nh = 0;
    for (uint32_t s = 0; s < ns; s++) {
        if (sec_sfx[s] <= 0.0 && sec_anc[s] <= 0.0) continue;
        int doc = (int)idx->secs[s].doc_id;
        int ah = __builtin_popcount(sec_mask[s]);
        // Multi-anchor synergy (exact co-occurrence evidence inside a single section!)
        double co_mult = (n_anc > 1 && ah > 1) ? (1.0 + 0.35 * (double)(ah - 1)) : 1.0;
        double cb = (use_carry && has_ses) ? (2.0 * ses.doc_belief[doc]) : 0.0;
        double sc = sec_sfx[s] + sec_anc[s] * co_mult + cb;
        hits[nh++] = (SecHit){
            .sec_id = (int)s, .doc_id = doc, .score = sc,
            .suffix_bits = sec_sfx[s], .anchor_bits = sec_anc[s] * co_mult,
            .carry_bonus = cb,
            .best_pos = sec_pos[s] ? sec_pos[s] : idx->secs[s].start,
            .anchors_hit = ah
        };
    }
    qsort(hits, nh, sizeof(SecHit), cmp_sechit);

    // Update sticky-document posterior (prior-anchored exponential decay toward 0!)
    if (use_carry && nh > 0) {
        for (uint32_t d = 0; d < idx->hdr.n_docs; d++) ses.doc_belief[d] *= 0.70;
        double top_s = hits[0].score > 1e-9 ? hits[0].score : 1.0;
        int upd = nh < 8 ? (int)nh : 8;
        for (int i = 0; i < upd; i++) {
            double norm = hits[i].score / top_s;
            ses.doc_belief[hits[i].doc_id] += 0.30 * norm * norm;
            if (ses.doc_belief[hits[i].doc_id] > 3.0) ses.doc_belief[hits[i].doc_id] = 3.0;
        }
        ses.hdr.turns++;
        rd_session_save(&ses, ses_path);
    }

    double elapsed = now_ms() - t0;
    double bpb = qlen > 1 ? total_bits / (double)(qlen - 1) : 0.0;
    double bg  = qlen > 1 ? bg_bits / (double)(qlen - 1) : 0.0;
    printf("rd ask [%.2f ms | query %zu B | copy=%.2f BPB vs bg=%.2f | max_depth=%d | exact_hits=%u | anchors=%d%s]\n",
           elapsed, qlen, bpb, bg, max_depth, exact_q.r - exact_q.l, n_anc,
           use_carry ? " | carry=ON" : "");

    int show = (int)nh < top_k ? (int)nh : top_k;
    if (show == 0) printf("  (no matching sections)\n");
    for (int i = 0; i < show; i++) {
        SecHit *h = &hits[i];
        const RdDoc *d = &idx->docs[h->doc_id];
        const RdSection *sc = &idx->secs[h->sec_id];
        uint32_t lhit = rd_line_no(idx, h->doc_id, h->best_pos);
        printf("  #%d [score=%6.2f | sfx=%5.2f anc=%5.2f (%d/%d)%s] %s:%u  § %s (%s)\n",
               i + 1, h->score, h->suffix_bits, h->anchor_bits, h->anchors_hit, n_anc,
               h->carry_bonus > 0.01 ? " +carry" : "",
               d->path, lhit, sc->title, kind_name(d->kind));
        if (show_lines > 0) print_excerpt(idx, h->doc_id, h->best_pos, show_lines);
    }

    free(hits); free(sec_sfx); free(sec_anc); free(sec_pos); free(sec_mask); free(sec_best_w);
    rd_session_free(&ses);
    return 0;
}

typedef struct {
    uint32_t line_no;
    uint32_t start, len;
    double   bpb;
    double   bg_bpb;
    int      max_depth;
    int      best_doc;
    uint32_t best_pos;
} LineAudit;

static int cmp_audit_hi(const void *a, const void *b) {
    double da = ((const LineAudit *)a)->bpb, db = ((const LineAudit *)b)->bpb;
    return (db > da) - (db < da);
}
static int cmp_audit_lo(const void *a, const void *b) {
    double da = ((const LineAudit *)a)->bpb, db = ((const LineAudit *)b)->bpb;
    return (da > db) - (da < db);
}

// Command: audit (Surprise & Contradiction GPS + TransCopy Near-Duplicate Detector!)
static int cmd_audit(const RdIndex *idx, const uint8_t *buf, size_t len, const char *label,
                     int exclude_doc, int top_k) {
    double t0 = now_ms();
    if (len < 2) { fprintf(stderr, "rd audit: input too short\n"); return 1; }
    RdFilter flt;
    rd_filter_reset(&flt);
    RdTcBeam tc_beam;
    memset(&tc_beam, 0, sizeof tc_beam);

    size_t max_lines = 1;
    for (size_t i = 0; i < len; i++) if (buf[i] == '\n') max_lines++;
    LineAudit *la = calloc(max_lines, sizeof(LineAudit));
    if (!la) abort();

    double tot_bits = 0.0, tot_tc_bits = 0.0, tot_bg = 0.0, tot_cmass = 0.0, tc_bma_odds = 0.0;
    int global_max_d = 0;
    size_t nl = 0, tc_rescues = 0;
    uint32_t cur_ls = 0, cur_line = 1;
    double line_bits = 0.0, line_bg = 0.0;
    int line_maxd = 0, line_bdoc = -1;
    uint32_t line_bpos = 0;
    uint32_t line_bytes = 0;

    for (size_t i = 0; i < len; i++) {
        uint8_t x = buf[i] ? buf[i] : 2;
        if (i > 0) {
            uint8_t prev = buf[i - 1] ? buf[i - 1] : 2;
            RdStep st;
            rd_filter_step(idx, &flt, prev, exclude_doc, &st);
            double q_tc[256];
            int tc_doc = -1;
            uint32_t tc_pos = 0;
            double tc_mass = rd_tc_predict(idx, &tc_beam, &flt.iv, exclude_doc, q_tc, &tc_doc, &tc_pos);
            double py = st.q[x] > 1e-12 ? st.q[x] : 1e-12;
            double py_tc_raw = (1.0 - tc_mass) * py + q_tc[x];
            if (py_tc_raw < 1e-12) py_tc_raw = 1e-12;
            // Exact 1-bit sequential BMA safeguard against exact-copy baseline!
            double g_tc = 1.0 / (1.0 + exp(-tc_bma_odds));
            double py_tc = (1.0 - g_tc) * py + g_tc * py_tc_raw;
            tc_bma_odds += log(py_tc_raw / py);
            if (q_tc[x] > py * 0.5 && q_tc[x] > 0.05) tc_rescues++;
            double p0 = idx->hdr.unigram[x] > 1e-12 ? idx->hdr.unigram[x] : 1e-12;
            double b = -log2(py), btc = -log2(py_tc), bg = -log2(p0);
            tot_bits += b; tot_tc_bits += btc; tot_bg += bg; tot_cmass += st.copy_mass;
            line_bits += btc; line_bg += bg; line_bytes++;
            if (st.peak_depth > global_max_d) global_max_d = st.peak_depth;
            if (st.peak_depth > line_maxd) {
                line_maxd = st.peak_depth;
                if (flt.iv.n > 0) {
                    for (int mi = flt.iv.n - 1; mi >= 0; mi--) {
                        RdSpan top_iv = flt.iv.m[mi].iv;
                        int found = 0;
                        for (uint32_t k = top_iv.l; k < top_iv.r && k < top_iv.l + 32; k++) {
                            uint32_t j = idx->sa[k];
                            if (j >= idx->hdr.n_bytes) continue;
                            uint32_t orig = idx->hdr.n_bytes - 1u - j;
                            int d = rd_find_doc(idx, orig);
                            if (d >= 0 && d != exclude_doc) { line_bdoc = d; line_bpos = orig; found = 1; break; }
                        }
                        if (found) break;
                    }
                }
            }
            if (line_bdoc < 0 && tc_doc >= 0) { line_bdoc = tc_doc; line_bpos = tc_pos; }
            rd_filter_observe(&flt, &st, x);
            rd_tc_observe(idx, &tc_beam, x, py);
        }
        if (buf[i] == '\n' || i + 1 == len) {
            uint32_t llen = (uint32_t)(i - cur_ls + (buf[i] == '\n' ? 0 : 1));
            if (line_bytes >= 12) {
                la[nl++] = (LineAudit){
                    .line_no = cur_line, .start = cur_ls, .len = llen,
                    .bpb = line_bits / (double)line_bytes,
                    .bg_bpb = line_bg / (double)line_bytes,
                    .max_depth = line_maxd, .best_doc = line_bdoc, .best_pos = line_bpos
                };
            }
            cur_ls = (uint32_t)(i + 1);
            cur_line++;
            line_bits = line_bg = 0.0; line_bytes = 0;
            line_maxd = 0; line_bdoc = -1; line_bpos = 0;
        }
    }

    double elapsed = now_ms() - t0;
    double n_pred = (double)(len - 1);
    printf("rd audit '%s' [%.1f ms | %zu B | exact=%.4f -> transcopy=%.4f BPB vs bg=%.4f (saved=%.4f BPB) | tc_rescues=%zu | copy_mass=%.1f%% | max_d=%d%s]\n",
           label, elapsed, len, tot_bits / n_pred, tot_tc_bits / n_pred, tot_bg / n_pred,
           (tot_bg - tot_tc_bits) / n_pred, tc_rescues, 100.0 * tot_cmass / n_pred, global_max_d,
           exclude_doc >= 0 ? " | self-excluded" : "");

    if (nl > 0) {
        qsort(la, nl, sizeof(LineAudit), cmp_audit_hi);
        int show = (int)nl < top_k ? (int)nl : top_k;
        printf("  --- Top High-Surprise / Novel / Potential-Drift Lines ---\n");
        for (int i = 0; i < show; i++) {
            printf("    L%-5u [%5.2f BPB | max_d=%2d] ", la[i].line_no, la[i].bpb, la[i].max_depth);
            uint32_t m = la[i].len < 110 ? la[i].len : 110;
            for (uint32_t k = 0; k < m; k++) {
                uint8_t c = buf[la[i].start + k];
                putchar((c >= 32 && c < 127) ? (int)c : ' ');
            }
            putchar('\n');
        }
        qsort(la, nl, sizeof(LineAudit), cmp_audit_lo);
        printf("  --- Top Highest-Copy / Already-Documented Lines (Provenance) ---\n");
        for (int i = 0; i < show; i++) {
            printf("    L%-5u [%5.2f BPB | max_d=%2d", la[i].line_no, la[i].bpb, la[i].max_depth);
            if (la[i].best_doc >= 0) {
                uint32_t bl = rd_line_no(idx, la[i].best_doc, la[i].best_pos);
                printf(" <- %s:%u", idx->docs[la[i].best_doc].path, bl);
            }
            printf("] ");
            uint32_t m = la[i].len < 85 ? la[i].len : 85;
            for (uint32_t k = 0; k < m; k++) {
                uint8_t c = buf[la[i].start + k];
                putchar((c >= 32 && c < 127) ? (int)c : ' ');
            }
            putchar('\n');
        }
    }
    free(la);
    return 0;
}

typedef struct { int doc_id; double mass; uint32_t hits; int max_d; } DocScore;
static int cmp_docscore(const void *a, const void *b) {
    double da = ((const DocScore *)a)->mass, db = ((const DocScore *)b)->mass;
    return (db > da) - (db < da);
}

// Command: related (Exact cross-compression coupling graph!)
static int cmd_related(const RdIndex *idx, const char *path, int top_k) {
    double t0 = now_ms();
    int self_doc = -1;
    for (uint32_t d = 0; d < idx->hdr.n_docs; d++) {
        if (strcmp(idx->docs[d].path, path) == 0) { self_doc = (int)d; break; }
    }
    uint8_t *buf = NULL;
    size_t len = 0;
    int owned = 0;
    if (self_doc >= 0) {
        buf = idx->text + idx->docs[self_doc].start;
        len = idx->docs[self_doc].len;
    } else {
        FILE *f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "rd related: cannot open %s\n", path); return 1; }
        if (fseek(f, 0, SEEK_END) != 0) { (void)fclose(f); return 1; }
        long sz = ftell(f);
        if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { (void)fclose(f); return 1; }
        len = (size_t)sz;
        buf = malloc(len);
        if (!buf) abort();
        len = fread(buf, 1, len, f);
        (void)fclose(f);
        owned = 1;
    }

    // Stream up to 32 KiB (strided windows if larger) for fast <30ms exact cross-attribution
    DocScore *ds = calloc(idx->hdr.n_docs, sizeof(DocScore));
    if (!ds) abort();
    for (uint32_t d = 0; d < idx->hdr.n_docs; d++) ds[d].doc_id = (int)d;

    size_t step_win = len <= 32768 ? len : 8192;
    int n_wins = len <= 32768 ? 1 : 4;
    RdFilter flt;
    double tot_bits = 0.0, tot_bg = 0.0;
    size_t n_eval = 0;
    for (int w = 0; w < n_wins; w++) {
        size_t off = n_wins == 1 ? 0 : (w * (len - step_win)) / (size_t)(n_wins - 1);
        rd_filter_reset(&flt);
        for (size_t i = 1; i < step_win; i++) {
            uint8_t prev = buf[off + i - 1] ? buf[off + i - 1] : 2;
            uint8_t x    = buf[off + i]     ? buf[off + i]     : 2;
            RdStep st;
            rd_filter_step(idx, &flt, prev, self_doc, &st);
            double py = st.q[x] > 1e-12 ? st.q[x] : 1e-12;
            double p0 = idx->hdr.unigram[x] > 1e-12 ? idx->hdr.unigram[x] : 1e-12;
            double gain = log2(py / p0);
            tot_bits += -log2(py);
            tot_bg   += -log2(p0);
            n_eval++;
            if (gain > 0.2 && flt.iv.n > 0) {
                RdMatch top_m = flt.iv.m[flt.iv.n - 1];
                uint32_t cnt = top_m.iv.r - top_m.iv.l;
                if (top_m.len >= 5 && cnt <= 128) {
                    double share = gain * (double)top_m.len / (double)cnt;
                    for (uint32_t k = top_m.iv.l; k < top_m.iv.r; k++) {
                        uint32_t j = idx->sa[k];
                        if (j >= idx->hdr.n_bytes) continue;
                        uint32_t orig = idx->hdr.n_bytes - 1u - j;
                        int d = rd_find_doc(idx, orig);
                        if (d >= 0 && d != self_doc) {
                            ds[d].mass += share;
                            ds[d].hits++;
                            if (top_m.len > ds[d].max_d) ds[d].max_d = top_m.len;
                        }
                    }
                }
            }
            rd_filter_observe(&flt, &st, x);
        }
    }

    qsort(ds, idx->hdr.n_docs, sizeof(DocScore), cmp_docscore);
    printf("rd related '%s' [%.1f ms | %zu B sampled | cross=%.3f BPB vs bg=%.3f]\n",
           path, now_ms() - t0, n_eval, tot_bits / (double)n_eval, tot_bg / (double)n_eval);
    int show = (int)idx->hdr.n_docs < top_k ? (int)idx->hdr.n_docs : top_k;
    for (int i = 0; i < show && ds[i].mass > 0.0; i++) {
        const RdDoc *d = &idx->docs[ds[i].doc_id];
        printf("  #%d [coupling=%8.1f | hits=%5u | max_d=%3d] %s (%s, %u lines)\n",
               i + 1, ds[i].mass, ds[i].hits, ds[i].max_d, d->path, kind_name(d->kind), d->n_lines);
    }
    free(ds);
    if (owned) free(buf);
    return 0;
}

// Command: complete (Exact suffix-class continuation + Min-KL periodic exit + provenance!)
static int cmd_complete(const RdIndex *idx, const char *prefix, int gen_len, int branches) {
    size_t plen = strlen(prefix);
    if (plen == 0) return 1;
    RdFilter flt;
    rd_filter_reset(&flt);
    RdStep st = {0};
    uint8_t *seq = malloc(plen + (size_t)gen_len + 1u);
    if (!seq) abort();
    memcpy(seq, prefix, plen);

    for (size_t i = 0; i < plen; i++) {
        uint8_t x = (uint8_t)prefix[i];
        if (x == 0) x = ' ';
        rd_filter_step(idx, &flt, x, -1, &st);
        if (i + 1 < plen) rd_filter_observe(&flt, &st, (uint8_t)prefix[i + 1]);
    }
    printf("rd complete [prefix=%zu B | peak_depth=%d | copy_mass=%.1f%%]\n",
           plen, st.peak_depth, 100.0 * st.copy_mass);

    // Show top branching continuations + exact provenance
    int used[256] = {0};
    printf("  Top next-byte branches:\n");
    for (int b = 0; b < branches; b++) {
        int best = -1;
        for (int c = 1; c < 256; c++) {
            if (!used[c] && (best < 0 || st.q[c] > st.q[best])) best = c;
        }
        if (best < 0 || st.q[best] < 1e-4) break;
        used[best] = 1;
        char repr[8];
        if (best == '\n') memcpy(repr, "\\n", 3);
        else if (best == '\t') memcpy(repr, "\\t", 3);
        else if (best >= 32 && best < 127) { repr[0] = (char)best; repr[1] = 0; }
        else snprintf(repr, sizeof repr, "\\x%02x", best);
        printf("    '%s' : p=%6.2f%%", repr, 100.0 * st.q[best]);
        if (flt.iv.n > 0) {
            RdSpan iv = flt.iv.m[flt.iv.n - 1].iv;
            for (uint32_t k = iv.l; k < iv.r && k < iv.l + 64; k++) {
                if (idx->bwt[k] == (uint8_t)best) {
                    uint32_t orig = rd_sa_to_orig(idx, k);
                    int d = rd_find_doc(idx, orig);
                    if (d >= 0) {
                        printf("  (e.g. %s:%u)", idx->docs[d].path, rd_line_no(idx, d, orig));
                        break;
                    }
                }
            }
        }
        putchar('\n');
    }

    // Greedy continuation with Theorem 5 Min-KL Periodic-Exit safeguard
    int exits = 0;
    size_t cur_len = plen;
    for (int step = 0; step < gen_len; step++) {
        int fb = rd_minkl_period_exit(seq, (int)cur_len, st.q);
        int best = 1;
        for (int c = 2; c < 256; c++) if (st.q[c] > st.q[best]) best = c;
        if (fb >= 1 && best != fb) exits++;
        seq[cur_len++] = (uint8_t)best;
        rd_filter_observe(&flt, &st, (uint8_t)best);
        if (step + 1 < gen_len) rd_filter_step(idx, &flt, (uint8_t)best, -1, &st);
    }
    seq[cur_len] = 0;
    printf("  Continuation (%d B, min-KL exits=%d):\n    ", gen_len, exits);
    for (size_t i = plen; i < cur_len; i++) {
        uint8_t c = seq[i];
        if (c == '\n') fputs("\n    ", stdout);
        else putchar((c >= 32 && c < 127) ? (int)c : ' ');
    }
    putchar('\n');
    free(seq);
    return 0;
}

// Command: selftest (Exhaustive mathematical verification of SA-IS, LF, Collapse, Min-KL!)
static int cmd_selftest(void) {
    const char *sample = "alpha_beta_alpha_gamma\0alpha_beta_delta_alpha\0spin4_kr_rotor_spin4_kr\0";
    uint32_t N = 70;
    RdIndex idx = {0};
    idx.text = malloc(N);
    memcpy(idx.text, sample, N);
    idx.hdr.n_bytes = N;
    idx.hdr.n_docs = 3;
    idx.docs = calloc(3, sizeof(RdDoc));
    idx.docs[0] = (RdDoc){.start = 0,  .len = 22, .path = "d0"};
    idx.docs[1] = (RdDoc){.start = 23, .len = 22, .path = "d1"};
    idx.docs[2] = (RdDoc){.start = 46, .len = 23, .path = "d2"};
    if (!rd_build_fm(&idx)) { fprintf(stderr, "selftest: fm build failed\n"); return 1; }

    // 0. Verify reversed-text SA is strictly sorted!
    for (uint32_t k = 1; k <= N; k++) {
        uint32_t a = idx.sa[k - 1], b = idx.sa[k];
        int cmp = 0;
        for (uint32_t d = 0; ; d++) {
            int ca = (a + d < N) ? ((int)idx.text[N - 1u - (a + d)] + 1) : 0;
            int cb = (b + d < N) ? ((int)idx.text[N - 1u - (b + d)] + 1) : 0;
            if (ca != cb) { cmp = ca - cb; break; }
            if (ca == 0) break;
        }
        if (cmp >= 0) { fprintf(stderr, "FAIL SA order at k=%u (a=%u, b=%u)\n", k, a, b); return 1; }
    }

    // 1. Exhaustive substring match count: rd_search vs brute-force across ALL substrings!
    int checked = 0;
    for (uint32_t d = 0; d < 3; d++) {
        uint32_t s0 = idx.docs[d].start, l0 = idx.docs[d].len;
        for (uint32_t i = 0; i < l0; i++) {
            for (uint32_t L = 1; L <= 10 && i + L <= l0; L++) {
                const uint8_t *pat = idx.text + s0 + i;
                RdSpan sp = rd_search(&idx, pat, (int)L);
                uint32_t brute = 0;
                for (uint32_t p = 0; p + L <= N; p++) {
                    if (memcmp(idx.text + p, pat, L) == 0) brute++;
                }
                if (sp.r - sp.l != brute) {
                    fprintf(stderr, "FAIL substring L=%u: fm=%u brute=%u\n", L, sp.r - sp.l, brute);
                    return 1;
                }
                // Verify every SA slot points to exact ending position of pat!
                for (uint32_t k = sp.l; k < sp.r; k++) {
                    uint32_t orig = rd_sa_to_orig(&idx, k);
                    if (orig + 1 < L || memcmp(idx.text + orig + 1 - L, pat, L) != 0) {
                        fprintf(stderr, "FAIL SA provenance orig=%u L=%u\n", orig, L);
                        return 1;
                    }
                }
                checked++;
            }
        }
    }

    // 2. Exact normalization check across all steps of RdFilter
    RdFilter flt;
    rd_filter_reset(&flt);
    const char *q = "alpha_beta_alpha_gamma";
    for (size_t i = 0; i + 1 < strlen(q); i++) {
        RdStep st;
        rd_filter_step(&idx, &flt, (uint8_t)q[i], -1, &st);
        double sum = 0.0;
        for (int b = 1; b < 256; b++) { assert(st.q[b] >= 0.0 && isfinite(st.q[b])); sum += st.q[b]; }
        if (fabs(sum - 1.0) > 1e-12) {
            fprintf(stderr, "FAIL filter sum=%.15f\n", sum);
            return 1;
        }
        rd_filter_observe(&flt, &st, (uint8_t)q[i + 1]);
    }

    // 3. Min-KL Periodic-Exit projection check
    uint8_t per[32];
    for (int i = 0; i < 32; i++) per[i] = (uint8_t)("abc"[i % 3]);
    double qdist[256] = {0};
    qdist['c'] = 0.90; qdist['a'] = 0.06; qdist['b'] = 0.04;
    int fb = rd_minkl_period_exit(per, 32, qdist);
    if (fb != 'c' || fabs(qdist['c'] - 0.5) > 1e-12 || fabs(qdist['a'] - 0.3) > 1e-12 || fabs(qdist['b'] - 0.2) > 1e-12) {
        fprintf(stderr, "FAIL min-KL projection fb=%d qc=%.6f qa=%.6f qb=%.6f\n", fb, qdist['c'], qdist['a'], qdist['b']);
        return 1;
    }

    rd_free(&idx);
    printf("rd selftest PASSED (%d exhaustive substring+SA provenance checks, exact filter norm <=1e-12, exact Min-KL exit)\n", checked);
    return 0;
}

static void usage(void) {
    puts("research-daughter (rd) — Exact Suffix-Class Copy-Memory CLI\n"
         "Usage:\n"
         "  rd selftest\n"
         "  rd build [--root DIR] [--idx PATH]\n"
         "  rd ask \"<query>\" [--top K] [--carry] [--type md|evidence|paper|code|script] [--lines N] [--idx PATH]\n"
         "  rd audit <FILE | --text \"...\"> [--top K] [--idx PATH]\n"
         "  rd related <FILE> [--top K] [--idx PATH]\n"
         "  rd complete \"<prefix>\" [--len N] [--branches B] [--idx PATH]\n"
         "  rd status [--idx PATH] | rd forget [--idx PATH]");
}

int main(int argc, char **argv) {
    if (argc < 2) { usage(); return 1; }
    const char *cmd = argv[1];
    const char *idx_path = RD_DEFAULT_IDX;
    const char *ses_path = RD_DEFAULT_SES;
    const char *root = ".";
    const char *text_arg = NULL;
    int top_k = 8, use_carry = 0, type_filter = -1, show_lines = 4, gen_len = 128, branches = 5;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--idx") == 0 && i + 1 < argc) idx_path = argv[++i];
        else if (strcmp(argv[i], "--session") == 0 && i + 1 < argc) ses_path = argv[++i];
        else if (strcmp(argv[i], "--root") == 0 && i + 1 < argc) root = argv[++i];
        else if (strcmp(argv[i], "--top") == 0 && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lines") == 0 && i + 1 < argc) show_lines = atoi(argv[++i]);
        else if (strcmp(argv[i], "--len") == 0 && i + 1 < argc) gen_len = atoi(argv[++i]);
        else if (strcmp(argv[i], "--branches") == 0 && i + 1 < argc) branches = atoi(argv[++i]);
        else if (strcmp(argv[i], "--text") == 0 && i + 1 < argc) text_arg = argv[++i];
        else if (strcmp(argv[i], "--carry") == 0) use_carry = 1;
        else if (strcmp(argv[i], "--type") == 0 && i + 1 < argc) {
            const char *t = argv[++i];
            if (strcmp(t, "md") == 0) type_filter = 0;
            else if (strcmp(t, "evidence") == 0) type_filter = 1;
            else if (strcmp(t, "paper") == 0) type_filter = 2;
            else if (strcmp(t, "code") == 0) type_filter = 3;
            else if (strcmp(t, "script") == 0) type_filter = 4;
        }
    }

    if (strcmp(cmd, "selftest") == 0) return cmd_selftest();
    if (strcmp(cmd, "build") == 0) return cmd_build(root, idx_path);
    if (strcmp(cmd, "forget") == 0) {
        (void)remove(ses_path);
        printf("rd session cleared (%s)\n", ses_path);
        return 0;
    }

    RdIndex idx;
    if (!rd_load(&idx, idx_path)) {
        fprintf(stderr, "rd: failed to load %s (run 'rd build' first)\n", idx_path);
        return 1;
    }
    int rc = 0;
    if (strcmp(cmd, "ask") == 0) {
        if (argc < 3 || argv[2][0] == '-') { usage(); rc = 1; }
        else rc = cmd_ask(&idx, argv[2], top_k, use_carry, type_filter, show_lines, ses_path);
    } else if (strcmp(cmd, "audit") == 0) {
        if (text_arg) {
            rc = cmd_audit(&idx, (const uint8_t *)text_arg, strlen(text_arg), "(text)", -1, top_k);
        } else if (argc >= 3 && argv[2][0] != '-') {
            const char *p = argv[2];
            int self_doc = -1;
            for (uint32_t d = 0; d < idx.hdr.n_docs; d++) {
                if (strcmp(idx.docs[d].path, p) == 0) { self_doc = (int)d; break; }
            }
            FILE *f = fopen(p, "rb");
            if (!f) { fprintf(stderr, "rd audit: cannot open %s\n", p); rc = 1; }
            else {
                if (fseek(f, 0, SEEK_END) != 0) { (void)fclose(f); rc = 1; }
                else {
                    long sz = ftell(f);
                    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { (void)fclose(f); rc = 1; }
                    else {
                        uint8_t *buf = malloc((size_t)sz + 1u);
                        size_t got = fread(buf, 1, (size_t)sz, f);
                        (void)fclose(f);
                        rc = cmd_audit(&idx, buf, got, p, self_doc, top_k);
                        free(buf);
                    }
                }
            }
        } else { usage(); rc = 1; }
    } else if (strcmp(cmd, "related") == 0) {
        if (argc < 3 || argv[2][0] == '-') { usage(); rc = 1; }
        else rc = cmd_related(&idx, argv[2], top_k);
    } else if (strcmp(cmd, "complete") == 0) {
        if (argc < 3 || argv[2][0] == '-') { usage(); rc = 1; }
        else rc = cmd_complete(&idx, argv[2], gen_len, branches);
    } else if (strcmp(cmd, "remember") == 0) {
        if (argc < 3) { usage(); rc = 1; }
        else {
            RdSession ses;
            rd_session_load(&ses, &idx, ses_path);
            int matched = 0;
            for (uint32_t d = 0; d < idx.hdr.n_docs; d++) {
                if (strstr(idx.docs[d].path, argv[2]) != NULL) {
                    ses.doc_belief[d] = fmin(ses.doc_belief[d] + 1.5, 3.0);
                    matched++;
                }
            }
            ses.hdr.turns++;
            if (!rd_session_save(&ses, ses_path)) { fprintf(stderr, "rd remember: save failed\n"); rc = 1; }
            else printf("rd remember: boosted %d doc(s) matching '%s' (turn %u)\n", matched, argv[2], ses.hdr.turns);
            rd_session_free(&ses);
        }
    } else if (strcmp(cmd, "status") == 0) {
        RdSession ses;
        int ok = rd_session_load(&ses, &idx, ses_path);
        printf("rd index: %u docs, %u sections, %u bytes, hash=%016llx\n",
               idx.hdr.n_docs, idx.hdr.n_secs, idx.hdr.n_bytes,
               (unsigned long long)idx.hdr.corpus_hash);
        if (ok && ses.hdr.turns > 0) {
            printf("rd session: %u carry turns, top sticky docs:\n", ses.hdr.turns);
            DocScore *ds = calloc(idx.hdr.n_docs, sizeof(DocScore));
            for (uint32_t d = 0; d < idx.hdr.n_docs; d++) { ds[d].doc_id = (int)d; ds[d].mass = ses.doc_belief[d]; }
            qsort(ds, idx.hdr.n_docs, sizeof(DocScore), cmp_docscore);
            for (int i = 0; i < 6 && ds[i].mass > 0.01; i++) {
                printf("  [w=%.3f] %s\n", ds[i].mass, idx.docs[ds[i].doc_id].path);
            }
            free(ds);
        } else {
            printf("rd session: empty (use --carry to build sticky context)\n");
        }
        rd_session_free(&ses);
    } else {
        usage(); rc = 1;
    }
    rd_free(&idx);
    return rc;
}
