// TransCopy v2: Exact Edit-Bridging, Identifier & Structural Delimiter Realignment,
// Online Case-Aware Token/Delta Transduction, and Sticky-Lag Direct Re-Entry.
// Strictly causal invariant: every history read asserts (0 <= idx && idx <= cur_t).
#pragma once
#include <assert.h>
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "history.h"

enum {
    TC_MAX_CURSORS   = 32,
    TC_MAX_RULES     = 14,
    TC_MAX_TOK       = 28,
    TC_MAX_TEMPLATES = 10,
    TC_SUB_MAX_GAP   = 3,
    TC_INS_MAX_GAP   = 2,
    TC_TOK_MAX_LEN   = 28,
    TC_SYNC_MAX_SKIP = 36,
    TC_LOCK          = 0,
    TC_SUB           = 1,
    TC_INS           = 2,
    TC_TOK           = 3,
    TC_TRANS         = 4,
    TC_SYNC          = 5
};

// Ablation flags so every architectural mechanism can be independently toggled.
enum {
    TC_F_EDIT   = 1 << 0, // SUB + INS + DEL edit-bridged re-locking
    TC_F_TOK    = 1 << 1, // Identifier-length-invariant token realignment (TC_TOK)
    TC_F_SYNC   = 1 << 2, // Structural delimiter-sync realignment (TC_SYNC: , ; ) ] } " \n)
    TC_F_TRANS  = 1 << 3, // Online learned token/sub-token/case-aware transduction rules
    TC_F_DELTA  = 1 << 4, // Online arithmetic integer delta transduction (e.g. 0->1, 1->2)
    TC_F_STICKY = 1 << 5, // Sticky template-lag memory, direct 2B re-entry & rule inheritance
    TC_F_ALL    = TC_F_EDIT | TC_F_TOK | TC_F_SYNC | TC_F_TRANS | TC_F_DELTA | TC_F_STICKY
};

typedef struct {
    uint8_t src[TC_MAX_TOK];
    uint8_t tgt[TC_MAX_TOK];
    uint8_t slen, tlen;
    uint8_t is_suffix; // 1 if shared-prefix suffix rule (e.g. _x -> _y)
    uint8_t hits;      // confirmation count
} TcRule;

typedef struct {
    TcRule rules[TC_MAX_RULES];
    int n_rules;
    int has_delta;
    int delta;
    int delta_hits;
} TcTable;

typedef struct {
    int lag;
    int last_t;
    double strength;
    TcTable tab;
} TcTemplate;

typedef struct {
    int j;              // aligned source index in combined history (predicts from j+1)
    int lag;            // t - j
    uint8_t mode;       // TC_LOCK, TC_SUB, TC_INS, TC_TOK, TC_TRANS, TC_SYNC
    uint8_t gap;        // consecutive edit steps in SUB/INS/SYNC
    uint8_t edits;      // total edits survived along this bridged trajectory
    uint8_t from_edit;  // 1 if this cursor has survived >=1 edit/bridge and re-locked
    float edit_ema;     // decaying edit density (allows sustained long-block edits!)
    int match_run;      // current consecutive matched bytes
    int total_match;    // cumulative matched bytes across bridged trajectory
    double log_w;       // causal log-Bayes-factor weight (relative to base neural model)
    // Token / Delimiter realignment (TC_TOK / TC_SYNC) state:
    int tok_src_end;    // source index of closing delimiter (strictly <= t)
    uint8_t tok_delim;  // expected closing delimiter byte
    uint8_t tok_src[TC_MAX_TOK];
    uint8_t tok_tgt[TC_MAX_TOK];
    uint8_t tok_slen, tok_tlen;
    uint8_t sync_depth; // nested paren/bracket depth for balanced TC_SYNC
    uint8_t sync_open;  // opening delimiter if balanced ('(' or '[' or '"')
    // Active transduction emission (TC_TRANS) state:
    uint8_t tr_tgt[TC_MAX_TOK];
    uint8_t tr_len, tr_pos;
    int tr_src_end;     // source index of last byte of src token
    uint8_t tr_kind;    // 1=exact rule, 2=suffix rule, 3=integer delta
    uint8_t tr_conf;    // hits/confidence of firing rule
    // Learned online transduction table for this cursor:
    TcTable tab;
} TcCursor;

typedef struct {
    TcCursor cur[TC_MAX_CURSORS];
    int n_cur;
    TcTemplate tpl[TC_MAX_TEMPLATES];
    int n_tpl;
    TcTable doc_tab;    // file-scope confirmed transduction rules (hits >= 2)
    int flags;
    int cur_t;          // causal guard: never read combined index > cur_t
} TcState;

// Strictly causal per-byte summary emitted BEFORE observing y = x[t+1].
typedef struct {
    double c_bridge[256]; // re-locked post-edit locked cursor mass (bridged copy)
    double c_gap[256];    // active 1-edit (SUB/INS/DEL) lookahead mass
    double c_tok[256];    // token/delimiter realignment closing-byte mass
    double c_trans[256];  // online transduction (token/sub-token rule) mass
    double c_trans_hi[256]; // mid-token or multi-confirmed transduction mass!
    double c_delta[256];  // online arithmetic integer delta transduction mass
    double c_sticky[256]; // sticky-lag proximity-weighted exact mass
    double c_stale[256];  // stale verbatim byte overridden by an active transduction rule
    double total_mass[256];
    double max_bridge_depth[256];
    double max_logw[256];
    double min_edits[256];
    int    any_far[256];
    int    active_mask[256];
    double sum_bridge, sum_gap, sum_tok, sum_trans, sum_delta, sum_sticky;
    int    n_active_cursors;
    int    n_bridged_cursors;
    int    n_rules_max;
} TcPred;

static inline int tc_is_ident(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}
static inline int tc_is_digit(uint8_t c) { return c >= '0' && c <= '9'; }
static inline int tc_is_sync_delim(uint8_t c) {
    return c == ',' || c == ';' || c == ')' || c == ']' || c == '}' ||
           c == '\n' || c == '"' || c == ':';
}

static inline uint8_t tc_byte(const Bank64 *a, const Working *b, int idx, int max_t) {
    assert(idx >= 0 && idx <= max_t);
    return both_byte(a, b, idx);
}

static void tc_reset(TcState *s, int flags) {
    memset(s, 0, sizeof *s);
    s->flags = flags;
    s->cur_t = -1;
}

static int tc_parse_uint(const uint8_t *buf, int len, int *val) {
    if (len <= 0 || len > 7) return 0;
    int v = 0;
    for (int i = 0; i < len; i++) {
        if (!tc_is_digit(buf[i])) return 0;
        v = v * 10 + (buf[i] - '0');
    }
    *val = v;
    return 1;
}

static int tc_format_uint(int v, uint8_t out[TC_MAX_TOK]) {
    if (v < 0 || v > 9999999) return 0;
    char tmp[16];
    int n = snprintf(tmp, sizeof tmp, "%d", v);
    if (n <= 0 || n >= TC_MAX_TOK) return 0;
    memcpy(out, tmp, (size_t)n);
    return n;
}

static int tc_table_add(TcTable *tab, const uint8_t *src, int slen,
                        const uint8_t *tgt, int tlen, int is_suffix) {
    if (slen <= 0 || tlen <= 0 || slen > TC_MAX_TOK || tlen > TC_MAX_TOK) return 0;
    if (slen == tlen && memcmp(src, tgt, (size_t)slen) == 0) return 0;
    for (int i = 0; i < tab->n_rules; i++) {
        TcRule *r = &tab->rules[i];
        if (r->slen == slen && r->is_suffix == (uint8_t)is_suffix &&
            memcmp(r->src, src, (size_t)slen) == 0) {
            if (r->tlen == tlen && memcmp(r->tgt, tgt, (size_t)tlen) == 0) {
                if (r->hits < 250) r->hits++;
                return r->hits;
            } else {
                memcpy(r->tgt, tgt, (size_t)tlen);
                r->tlen = (uint8_t)tlen;
                r->hits = 1;
                return 1;
            }
        }
    }
    int slot = tab->n_rules < TC_MAX_RULES ? tab->n_rules++ : 0;
    if (tab->n_rules == TC_MAX_RULES) {
        int worst = 0;
        for (int i = 1; i < TC_MAX_RULES; i++) {
            if (tab->rules[i].hits < tab->rules[worst].hits) worst = i;
        }
        slot = worst;
    }
    TcRule *r = &tab->rules[slot];
    memcpy(r->src, src, (size_t)slen);
    memcpy(r->tgt, tgt, (size_t)tlen);
    r->slen = (uint8_t)slen;
    r->tlen = (uint8_t)tlen;
    r->is_suffix = (uint8_t)is_suffix;
    r->hits = 1;
    return 1;
}

static void tc_learn_pair(TcTable *tab, TcTable *doc_tab, const uint8_t *src, int slen,
                          const uint8_t *tgt, int tlen, int flags) {
    if (!(flags & (TC_F_TRANS | TC_F_DELTA))) return;
    if (slen <= 0 || tlen <= 0 || slen > TC_MAX_TOK || tlen > TC_MAX_TOK) return;
    if (slen == tlen && memcmp(src, tgt, (size_t)slen) == 0) return;

    if (flags & TC_F_TRANS) {
        int h = tc_table_add(tab, src, slen, tgt, tlen, 0);
        if (doc_tab && h >= 2) tc_table_add(doc_tab, src, slen, tgt, tlen, 0);

        // Case-preserving propagation: Foo->Bar also teaches foo->bar & FOO->BAR
        if (slen >= 3 && tlen >= 3 && isalpha(src[0]) && isalpha(tgt[0])) {
            int s_up = isupper(src[0]), t_up = isupper(tgt[0]);
            if (s_up == t_up) {
                uint8_t sl[TC_MAX_TOK], tl[TC_MAX_TOK];
                for (int k = 0; k < slen; k++) sl[k] = (uint8_t)tolower(src[k]);
                for (int k = 0; k < tlen; k++) tl[k] = (uint8_t)tolower(tgt[k]);
                if (memcmp(sl, src, (size_t)slen) != 0) tc_table_add(tab, sl, slen, tl, tlen, 0);
                uint8_t su[TC_MAX_TOK], tu[TC_MAX_TOK];
                for (int k = 0; k < slen; k++) su[k] = (uint8_t)toupper(src[k]);
                for (int k = 0; k < tlen; k++) tu[k] = (uint8_t)toupper(tgt[k]);
                if (memcmp(su, src, (size_t)slen) != 0) tc_table_add(tab, su, slen, tu, tlen, 0);
            }
        }

        // Shared-prefix suffix rule (e.g. sum_x -> sum_y teaches _x -> _y)
        int p = 0;
        while (p < slen && p < tlen && src[p] == tgt[p]) p++;
        if (p >= 2 && slen - p >= 1 && tlen - p >= 1 && slen - p <= 8 && tlen - p <= 8) {
            int s0 = (p >= 1 && (src[p - 1] == '_' || isalpha(src[p - 1]))) ? p - 1 : p;
            if (slen - s0 >= 2 && tlen - s0 >= 2) {
                int hs = tc_table_add(tab, src + s0, slen - s0, tgt + s0, tlen - s0, 1);
                if (doc_tab && hs >= 2) tc_table_add(doc_tab, src + s0, slen - s0, tgt + s0, tlen - s0, 1);
            }
        }
        // Shared-suffix prefix rule (e.g. alpha_ptr -> beta_ptr teaches alpha_ -> beta_)
        int sf = 0;
        while (sf < slen && sf < tlen && src[slen - 1 - sf] == tgt[tlen - 1 - sf]) sf++;
        if (sf >= 2 && slen - sf >= 2 && tlen - sf >= 2 && slen - sf <= 12 && tlen - sf <= 12) {
            int e_add = (src[slen - sf] == '_') ? 1 : 0;
            int hp = tc_table_add(tab, src, slen - sf + e_add, tgt, tlen - sf + e_add, 0);
            if (doc_tab && hp >= 2) tc_table_add(doc_tab, src, slen - sf + e_add, tgt, tlen - sf + e_add, 0);
        }
    }

    if (flags & TC_F_DELTA) {
        int vs = 0, vt = 0;
        if (tc_parse_uint(src, slen, &vs) && tc_parse_uint(tgt, tlen, &vt)) {
            int d = vt - vs;
            if (d != 0 && d >= -8 && d <= 8) {
                if (tab->has_delta && tab->delta == d) { if (tab->delta_hits < 250) tab->delta_hits++; }
                else { tab->has_delta = 1; tab->delta = d; tab->delta_hits = 1; }
            }
        } else {
            int ds = slen, dt = tlen;
            while (ds > 0 && tc_is_digit(src[ds - 1])) ds--;
            while (dt > 0 && tc_is_digit(tgt[dt - 1])) dt--;
            if (ds > 0 && ds == dt && ds < slen && dt < tlen &&
                memcmp(src, tgt, (size_t)ds) == 0 &&
                tc_parse_uint(src + ds, slen - ds, &vs) &&
                tc_parse_uint(tgt + dt, tlen - dt, &vt)) {
                int d = vt - vs;
                if (d != 0 && d >= -8 && d <= 8) {
                    if (tab->has_delta && tab->delta == d) { if (tab->delta_hits < 250) tab->delta_hits++; }
                    else { tab->has_delta = 1; tab->delta = d; tab->delta_hits = 1; }
                }
            }
        }
    }
}

static void tc_record_template(TcState *s, int lag, int t, double strength, const TcTable *tab) {
    if (!(s->flags & TC_F_STICKY) || lag <= 0) return;
    for (int i = 0; i < s->n_tpl; i++) {
        if (abs(s->tpl[i].lag - lag) <= 32) {
            s->tpl[i].lag = lag;
            s->tpl[i].last_t = t;
            s->tpl[i].strength = fmax(s->tpl[i].strength * 0.8 + strength, strength);
            if (tab && (tab->n_rules > s->tpl[i].tab.n_rules || tab->has_delta)) {
                s->tpl[i].tab = *tab;
            }
            return;
        }
    }
    int slot = s->n_tpl < TC_MAX_TEMPLATES ? s->n_tpl++ : 0;
    if (s->n_tpl == TC_MAX_TEMPLATES) {
        for (int i = 1; i < TC_MAX_TEMPLATES; i++) {
            if (s->tpl[i].last_t < s->tpl[slot].last_t) slot = i;
        }
    }
    s->tpl[slot] = (TcTemplate){.lag = lag, .last_t = t, .strength = strength};
    if (tab) s->tpl[slot].tab = *tab;
}

static int tc_find_sticky_tpl(const TcState *s, int lag, int t) {
    if (!(s->flags & TC_F_STICKY)) return -1;
    int best = -1;
    double bscore = 0.0;
    for (int i = 0; i < s->n_tpl; i++) {
        int age = t - s->tpl[i].last_t;
        if (age > 640) continue;
        int dl = abs(s->tpl[i].lag - lag);
        if (dl <= 72) {
            double sc = s->tpl[i].strength * exp(-(double)age / 160.0) / (1.0 + 0.08 * dl);
            if (sc > bscore) { bscore = sc; best = i; }
        }
    }
    return best;
}

static int tc_match_table_at(const TcTable *tab, int j, const Bank64 *a, const Working *b, int t,
                             uint8_t out_tgt[TC_MAX_TOK], int *out_tlen, int *out_src_end,
                             int *out_kind, int *out_conf, int flags) {
    int p0 = j + 1;
    if (p0 > t) return 0;
    uint8_t b0 = tc_byte(a, b, p0, t);
    int at_tok_start = (p0 == 0) || !tc_is_ident(tc_byte(a, b, p0 - 1, t));

    if ((flags & TC_F_TRANS) && tab->n_rules > 0) {
        int best_i = -1, best_len = 0;
        for (int i = 0; i < tab->n_rules; i++) {
            const TcRule *r = &tab->rules[i];
            if (!r->is_suffix && !at_tok_start) continue;
            if (r->src[0] != b0) continue;
            if (p0 + r->slen - 1 > t) continue;
            int ok = 1;
            for (int k = 1; k < r->slen; k++) {
                if (tc_byte(a, b, p0 + k, t) != r->src[k]) { ok = 0; break; }
            }
            if (!ok) continue;
            if (tc_is_ident(r->src[r->slen - 1]) && p0 + r->slen <= t) {
                if (tc_is_ident(tc_byte(a, b, p0 + r->slen, t))) continue;
            }
            if (r->slen > best_len || (r->slen == best_len && best_i >= 0 && r->hits > tab->rules[best_i].hits)) {
                best_len = r->slen;
                best_i = i;
            }
        }
        if (best_i >= 0) {
            const TcRule *r = &tab->rules[best_i];
            memcpy(out_tgt, r->tgt, r->tlen);
            *out_tlen = r->tlen;
            *out_src_end = p0 + r->slen - 1;
            *out_kind = r->is_suffix ? 2 : 1;
            *out_conf = r->hits;
            return 1;
        }
    }

    if ((flags & TC_F_DELTA) && tab->has_delta && tc_is_digit(b0)) {
        if (p0 == 0 || !tc_is_digit(tc_byte(a, b, p0 - 1, t))) {
            int pe = p0;
            uint8_t dbuf[TC_MAX_TOK];
            int dlen = 0;
            while (pe <= t && dlen < 7 && tc_is_digit(tc_byte(a, b, pe, t))) {
                dbuf[dlen++] = tc_byte(a, b, pe, t);
                pe++;
            }
            if (pe <= t && dlen > 0) {
                int val = 0;
                if (tc_parse_uint(dbuf, dlen, &val)) {
                    int nval = val + tab->delta;
                    int nlen = tc_format_uint(nval, out_tgt);
                    if (nlen > 0 && !(nlen == dlen && memcmp(out_tgt, dbuf, (size_t)dlen) == 0)) {
                        *out_tlen = nlen;
                        *out_src_end = pe - 1;
                        *out_kind = 3;
                        *out_conf = tab->delta_hits;
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}

static int tc_match_trans_at(const TcState *s, const TcCursor *c, const Bank64 *a, const Working *b, int t,
                             uint8_t out_tgt[TC_MAX_TOK], int *out_tlen, int *out_src_end,
                             int *out_kind, int *out_conf) {
    return tc_match_table_at(&c->tab, c->j, a, b, t, out_tgt, out_tlen, out_src_end, out_kind, out_conf, s->flags);
}

static void tc_prune_beam(TcState *s) {
    for (int i = 0; i < s->n_cur; i++) {
        for (int k = i + 1; k < s->n_cur; ) {
            if (s->cur[i].j == s->cur[k].j && s->cur[i].mode == s->cur[k].mode &&
                s->cur[i].tok_src_end == s->cur[k].tok_src_end &&
                s->cur[i].tr_pos == s->cur[k].tr_pos) {
                if (s->cur[k].log_w > s->cur[i].log_w) s->cur[i] = s->cur[k];
                s->cur[k] = s->cur[--s->n_cur];
            } else {
                k++;
            }
        }
    }
    for (int i = 1; i < s->n_cur; i++) {
        TcCursor tmp = s->cur[i];
        double sc = tmp.log_w + 0.12 * fmin((double)tmp.total_match, 48.0);
        int k = i - 1;
        while (k >= 0 && (s->cur[k].log_w + 0.12 * fmin((double)s->cur[k].total_match, 48.0)) < sc) {
            s->cur[k + 1] = s->cur[k];
            k--;
        }
        s->cur[k + 1] = tmp;
    }
    if (s->n_cur > TC_MAX_CURSORS) s->n_cur = TC_MAX_CURSORS;
}

static void tc_add_cursor(TcState *s, const TcCursor *c) {
    if (s->n_cur < TC_MAX_CURSORS) {
        s->cur[s->n_cur++] = *c;
        return;
    }
    int worst = 0;
    double wsc = s->cur[0].log_w + 0.12 * fmin((double)s->cur[0].total_match, 48.0);
    for (int i = 1; i < s->n_cur; i++) {
        double sc = s->cur[i].log_w + 0.12 * fmin((double)s->cur[i].total_match, 48.0);
        if (sc < wsc) { wsc = sc; worst = i; }
    }
    if (c->log_w + 0.12 * fmin((double)c->total_match, 48.0) > wsc) s->cur[worst] = *c;
}

// Step 1 (CAUSAL PREDICTION): Compute strictly causal TcPred from history 0..t + find7 origins.
static void tc_predict(TcState *s, const Bank64 *a, const Working *b,
                       const Present7 *orig, const double parent_p[256], TcPred *out) {
    int t = (int)a->used + (int)b->used - 1;
    s->cur_t = t;
    memset(out, 0, sizeof *out);
    for (int y = 0; y < 256; y++) out->min_edits[y] = 99.0;

    // 1. Seed new LOCKED cursors from deep find7 matches
    int seeded = 0;
    for (int i = 0; i < orig->n && seeded < 14; i++) {
        int lag = (int)orig->rows[i].lag;
        int j = t - lag;
        if (j < 0 || j + 1 > t) continue;
        int exists = 0;
        for (int k = 0; k < s->n_cur; k++) {
            if (s->cur[k].j == j && s->cur[k].mode == TC_LOCK) {
                if ((int)orig->rows[i].depth > s->cur[k].match_run)
                    s->cur[k].match_run = (int)orig->rows[i].depth;
                if ((int)orig->rows[i].depth > s->cur[k].total_match)
                    s->cur[k].total_match = (int)orig->rows[i].depth;
                exists = 1;
                break;
            }
        }
        if (!exists && orig->rows[i].depth >= 4) {
            TcCursor nc = {0};
            nc.j = j;
            nc.lag = lag;
            nc.mode = TC_LOCK;
            nc.match_run = (int)orig->rows[i].depth;
            nc.total_match = (int)orig->rows[i].depth;
            nc.log_w = 0.35 * fmin((double)orig->rows[i].depth, 24.0);
            int ti = tc_find_sticky_tpl(s, lag, t);
            if (ti >= 0) {
                nc.tab = s->tpl[ti].tab;
                nc.log_w += 0.7;
            }
            tc_add_cursor(s, &nc);
            seeded++;
        }
    }

    // 1b. Sticky-Lag Direct 2-Byte Re-Entry! (Recovers right after multi-token edits in O(1)!)
    if ((s->flags & TC_F_STICKY) && t >= 2) {
        uint8_t b0 = tc_byte(a, b, t, t);
        uint8_t b1 = tc_byte(a, b, t - 1, t);
        for (int ti = 0; ti < s->n_tpl; ti++) {
            int age = t - s->tpl[ti].last_t;
            if (age > 256 || age < 2) continue;
            int base_lag = s->tpl[ti].lag;
            // Scan ±24-byte neighborhood around sticky template lag (d>=2 for |dl|<=8, d>=3 for |dl|>8)
            for (int dl = -24; dl <= 24; dl++) {
                int lag = base_lag + dl;
                int j = t - lag;
                if (lag < 4 || j < 2 || j + 1 > t) continue;
                if (tc_byte(a, b, j, t) == b0 && tc_byte(a, b, j - 1, t) == b1) {
                    int d = 2;
                    if (tc_byte(a, b, j - 2, t) == tc_byte(a, b, t - 2, t)) d = 3;
                    if (abs(dl) > 8 && d < 3) continue;
                    int exists = 0;
                    for (int k = 0; k < s->n_cur; k++) {
                        if (s->cur[k].j == j && s->cur[k].mode == TC_LOCK) { exists = 1; break; }
                    }
                    if (!exists) {
                        TcCursor nc = {0};
                        nc.j = j;
                        nc.lag = lag;
                        nc.mode = TC_LOCK;
                        nc.from_edit = 1;
                        nc.edits = 1;
                        nc.edit_ema = 0.8f;
                        nc.match_run = d;
                        nc.total_match = d + 6;
                        nc.log_w = 0.8 + 0.5 * d - 0.06 * abs(dl) - 0.004 * age;
                        nc.tab = s->tpl[ti].tab;
                        tc_add_cursor(s, &nc);
                        break;
                    }
                }
            }
        }
    }
    tc_prune_beam(s);

    // 2. Sticky-lag proximity on ALL find7 origins
    if (s->flags & TC_F_STICKY) {
        for (int i = 0; i < orig->n; i++) {
            int lag = (int)orig->rows[i].lag;
            int ti = tc_find_sticky_tpl(s, lag, t);
            if (ti >= 0) {
                int y = orig->rows[i].label;
                double w = (1.0 + 0.25 * log1p((double)orig->rows[i].depth)) *
                           exp(-(double)(t - s->tpl[ti].last_t) / 160.0);
                out->c_sticky[y] += w;
                out->sum_sticky += w;
                out->active_mask[y] |= TC_F_STICKY;
                if (lag > T7) out->any_far[y] = 1;
            }
        }
    }

    if (s->n_cur == 0) return;

    // 3. Softmax posterior over active beam cursors
    double max_lw = -1e30;
    for (int i = 0; i < s->n_cur; i++) {
        if (s->cur[i].log_w > max_lw) max_lw = s->cur[i].log_w;
    }
    double cw[TC_MAX_CURSORS];
    double sum_cw = 0.0;
    for (int i = 0; i < s->n_cur; i++) {
        double z = s->cur[i].log_w - max_lw;
        cw[i] = z > -30.0 ? exp(z) : 0.0;
        sum_cw += cw[i];
    }
    if (sum_cw <= 0.0) return;
    double inv_cw = 1.0 / sum_cw;
    double beam_conf = 1.0 / (1.0 + exp(-(max_lw - 1.4)));
    out->n_active_cursors = s->n_cur;

    for (int i = 0; i < s->n_cur; i++) {
        TcCursor *c = &s->cur[i];
        double w = cw[i] * inv_cw * beam_conf;
        if (w < 1e-7) continue;
        if (c->tab.n_rules > out->n_rules_max) out->n_rules_max = c->tab.n_rules;

        if (c->mode == TC_LOCK) {
            if (c->j + 1 > t) continue;
            uint8_t y = tc_byte(a, b, c->j + 1, t);
            if (c->from_edit) {
                out->n_bridged_cursors++;
                out->c_bridge[y] += w;
                out->sum_bridge += w;
                out->active_mask[y] |= TC_F_EDIT;
                if ((double)c->total_match > out->max_bridge_depth[y])
                    out->max_bridge_depth[y] = (double)c->total_match;
                if (c->log_w > out->max_logw[y]) out->max_logw[y] = c->log_w;
                if ((double)c->edit_ema < out->min_edits[y]) out->min_edits[y] = (double)c->edit_ema;
                if (c->lag > T7) out->any_far[y] = 1;
            }
            // Lookahead 1-byte DEL candidate: x[j+2]
            if ((s->flags & TC_F_EDIT) && c->total_match >= 6 && c->j + 2 <= t) {
                uint8_t yd = tc_byte(a, b, c->j + 2, t);
                if (yd != y) {
                    double wd = w * 0.06;
                    out->c_gap[yd] += wd;
                    out->sum_gap += wd;
                    out->active_mask[yd] |= TC_F_EDIT;
                    if (c->lag > T7) out->any_far[yd] = 1;
                }
            }
            // Online transduction trigger at j+1
            if ((s->flags & (TC_F_TRANS | TC_F_DELTA)) &&
                (c->tab.n_rules > 0 || c->tab.has_delta)) {
                uint8_t tt[TC_MAX_TOK];
                int tlen = 0, send = 0, tkind = 0, tconf = 0;
                if (tc_match_trans_at(s, c, a, b, t, tt, &tlen, &send, &tkind, &tconf)) {
                    uint8_t yt = tt[0];
                    if (yt != y) {
                        double wt = w * (tkind == 3 ? 0.55 : 0.78);
                        if (tkind == 3) {
                            out->c_delta[yt] += wt;
                            out->sum_delta += wt;
                            out->active_mask[yt] |= TC_F_DELTA;
                        } else {
                            out->c_trans[yt] += wt;
                            out->sum_trans += wt;
                            out->active_mask[yt] |= TC_F_TRANS;
                        }
                        if ((double)c->total_match > out->max_bridge_depth[yt])
                            out->max_bridge_depth[yt] = (double)c->total_match;
                        if (c->log_w > out->max_logw[yt]) out->max_logw[yt] = c->log_w;
                        if (c->lag > T7) out->any_far[yt] = 1;
                        out->c_stale[y] += wt;
                        out->active_mask[y] |= (tkind == 3 ? TC_F_DELTA : TC_F_TRANS);
                    }
                }
            }
        } else if (c->mode == TC_SUB || c->mode == TC_INS) {
            if (c->j + 1 > t) continue;
            uint8_t y = tc_byte(a, b, c->j + 1, t);
            double wg = w * (c->gap == 1 ? 0.85 : 0.50);
            out->c_gap[y] += wg;
            out->sum_gap += wg;
            out->active_mask[y] |= TC_F_EDIT;
            if ((double)c->total_match > out->max_bridge_depth[y])
                out->max_bridge_depth[y] = (double)c->total_match;
            if (c->log_w > out->max_logw[y]) out->max_logw[y] = c->log_w;
            if ((double)c->edit_ema < out->min_edits[y]) out->min_edits[y] = (double)c->edit_ema;
            if (c->lag > T7) out->any_far[y] = 1;
        } else if (c->mode == TC_TOK || c->mode == TC_SYNC) {
            uint8_t yd = c->tok_delim;
            double wt = (c->mode == TC_TOK)
                ? w * (0.25 + 0.55 * exp(-0.5 * ((double)(c->tok_tlen + 1) / (double)(c->tok_slen + 1) - 1.0) *
                                                ((double)(c->tok_tlen + 1) / (double)(c->tok_slen + 1) - 1.0)))
                : w * 0.25;
            out->c_tok[yd] += wt;
            out->sum_tok += wt;
            out->active_mask[yd] |= (c->mode == TC_TOK ? TC_F_TOK : TC_F_SYNC);
            if ((double)c->total_match > out->max_bridge_depth[yd])
                out->max_bridge_depth[yd] = (double)c->total_match;
            if (c->log_w > out->max_logw[yd]) out->max_logw[yd] = c->log_w;
            if (c->lag > T7) out->any_far[yd] = 1;
        } else if (c->mode == TC_TRANS) {
            if (c->tr_pos < c->tr_len) {
                uint8_t yt = c->tr_tgt[c->tr_pos];
                if (c->tr_kind == 3) {
                    out->c_delta[yt] += w;
                    out->sum_delta += w;
                    out->active_mask[yt] |= TC_F_DELTA;
                } else {
                    out->c_trans[yt] += w;
                    out->c_trans_hi[yt] += w; // mid-token transduced byte!
                    out->sum_trans += w;
                    out->active_mask[yt] |= TC_F_TRANS;
                }
                if ((double)c->total_match > out->max_bridge_depth[yt])
                    out->max_bridge_depth[yt] = (double)c->total_match;
                if (c->log_w > out->max_logw[yt]) out->max_logw[yt] = c->log_w;
                if (c->lag > T7) out->any_far[yt] = 1;
            }
        }
    }

    if (out->sum_sticky > 1.0) {
        double inv = 1.0 / out->sum_sticky;
        for (int y = 0; y < 256; y++) out->c_sticky[y] *= inv;
        out->sum_sticky = 1.0;
    }

    for (int y = 0; y < 256; y++) {
        out->total_mass[y] = out->c_bridge[y] + out->c_gap[y] + out->c_tok[y] +
                             out->c_trans[y] + out->c_delta[y];
        if (out->min_edits[y] > 50.0) out->min_edits[y] = 0.0;
    }
    (void)parent_p;
}

// Step 2 (OBSERVATION UPDATE): Advance all cursors strictly AFTER observing true byte y = x[t+1].
static void tc_observe(TcState *s, const Bank64 *a, const Working *b,
                       int y, double parent_py) {
    int t = s->cur_t;
    double log_py = log(fmax(parent_py, 1e-9));
    TcState nxt;
    tc_reset(&nxt, s->flags);
    nxt.n_tpl = s->n_tpl;
    memcpy(nxt.tpl, s->tpl, (size_t)s->n_tpl * sizeof(TcTemplate));
    nxt.doc_tab = s->doc_tab;

    for (int i = 0; i < s->n_cur; i++) {
        TcCursor c = s->cur[i];

        if (c.mode == TC_LOCK) {
            if (c.j + 1 > t) continue;
            uint8_t expect = tc_byte(a, b, c.j + 1, t);

            // Check online transduction firing on y
            if ((s->flags & (TC_F_TRANS | TC_F_DELTA)) &&
                (c.tab.n_rules > 0 || c.tab.has_delta)) {
                uint8_t tt[TC_MAX_TOK];
                int tlen = 0, send = 0, tkind = 0, tconf = 0;
                if (tc_match_trans_at(s, &c, a, b, t, tt, &tlen, &send, &tkind, &tconf) &&
                    tt[0] == (uint8_t)y && tt[0] != expect) {
                    TcCursor tr = c;
                    tr.from_edit = 1;
                    tr.match_run++;
                    tr.total_match++;
                    tr.edit_ema *= 0.90f;
                    tr.log_w = fmin(tr.log_w + fmin(log(0.80) - log_py, 3.2) - 0.1, 14.0);
                    if (tlen == 1) {
                        tr.j = send;
                        tr.lag = (t + 1) - tr.j;
                        tr.mode = TC_LOCK;
                    } else {
                        tr.mode = TC_TRANS;
                        memcpy(tr.tr_tgt, tt, (size_t)tlen);
                        tr.tr_len = (uint8_t)tlen;
                        tr.tr_pos = 1;
                        tr.tr_src_end = send;
                        tr.tr_kind = (uint8_t)tkind;
                        tr.tr_conf = (uint8_t)(tconf > 250 ? 250 : tconf);
                    }
                    tc_add_cursor(&nxt, &tr);
                }
            }

            if ((int)expect == y) {
                c.j++;
                c.lag = (t + 1) - c.j;
                c.match_run++;
                c.total_match++;
                c.edit_ema *= 0.85f;
                c.log_w = fmin(c.log_w + fmin(log(0.88) - log_py, 3.5), 14.0);
                if (c.total_match >= 10) {
                    tc_record_template(&nxt, c.lag, t + 1, c.log_w, &c.tab);
                }
                tc_add_cursor(&nxt, &c);
            } else if ((s->flags & TC_F_EDIT) && c.total_match >= 5 &&
                       c.edits < 32 && c.edit_ema < 3.5f && c.log_w > 0.5) {
                // (a) 1-byte DEL (skip source byte j+1 if j+2 == y!)
                if (c.j + 2 <= t && (int)tc_byte(a, b, c.j + 2, t) == y) {
                    TcCursor del = c;
                    del.j += 2;
                    del.lag = (t + 1) - del.j;
                    del.mode = TC_LOCK;
                    del.edits++;
                    del.edit_ema += 1.0f;
                    del.from_edit = 1;
                    del.match_run = 1;
                    del.total_match++;
                    del.log_w = c.log_w - 2.1 + fmin(log(0.80) - log_py, 2.5);
                    if (del.log_w > -1.0) tc_add_cursor(&nxt, &del);
                }
                // (b) 1-byte aligned SUB
                {
                    TcCursor sub = c;
                    sub.j++;
                    sub.lag = (t + 1) - sub.j;
                    sub.mode = TC_SUB;
                    sub.gap = 1;
                    sub.edits++;
                    sub.edit_ema += 1.0f;
                    sub.from_edit = 1;
                    sub.match_run = 0;
                    sub.log_w = c.log_w - 1.9;
                    sub.tok_src[0] = expect; sub.tok_slen = 1;
                    sub.tok_tgt[0] = (uint8_t)y; sub.tok_tlen = 1;
                    if (sub.log_w > -1.5) tc_add_cursor(&nxt, &sub);
                }
                // (c) 1-byte INS
                {
                    TcCursor ins = c;
                    ins.lag = (t + 1) - ins.j;
                    ins.mode = TC_INS;
                    ins.gap = 1;
                    ins.edits++;
                    ins.edit_ema += 1.0f;
                    ins.from_edit = 1;
                    ins.match_run = 0;
                    ins.log_w = c.log_w - 2.3;
                    if (ins.log_w > -1.5) tc_add_cursor(&nxt, &ins);
                }
                // (d) Identifier-length-invariant token realignment (TC_TOK)
                if ((s->flags & TC_F_TOK) && tc_is_ident(expect) && tc_is_ident((uint8_t)y)) {
                    int pref = 0;
                    while (pref < c.match_run && pref < 16 && c.j - pref >= 0 &&
                           tc_is_ident(tc_byte(a, b, c.j - pref, t))) {
                        pref++;
                    }
                    int s_start = c.j + 1 - pref;
                    int s_end = c.j + 1;
                    while (s_end <= t && (s_end - s_start) < TC_MAX_TOK &&
                           tc_is_ident(tc_byte(a, b, s_end, t))) {
                        s_end++;
                    }
                    if (s_end <= t && (s_end - s_start) >= 1 && (s_end - s_start) < TC_MAX_TOK &&
                        !tc_is_ident(tc_byte(a, b, s_end, t))) {
                        TcCursor tok = c;
                        tok.mode = TC_TOK;
                        tok.edits++;
                        tok.edit_ema += 0.9f;
                        tok.from_edit = 1;
                        tok.match_run = 0;
                        tok.tok_src_end = s_end;
                        tok.tok_delim = tc_byte(a, b, s_end, t);
                        tok.tok_slen = (uint8_t)(s_end - s_start);
                        for (int k = 0; k < tok.tok_slen; k++)
                            tok.tok_src[k] = tc_byte(a, b, s_start + k, t);
                        tok.tok_tlen = 0;
                        for (int k = 0; k < pref && tok.tok_tlen < TC_MAX_TOK - 1; k++)
                            tok.tok_tgt[tok.tok_tlen++] = tok.tok_src[k];
                        tok.tok_tgt[tok.tok_tlen++] = (uint8_t)y;
                        tok.log_w = c.log_w - 1.5;
                        if (tok.log_w > -1.5) tc_add_cursor(&nxt, &tok);
                    }
                }
                // (e) Structural delimiter-sync realignment (TC_SYNC) for expressions/literals!
                if ((s->flags & TC_F_SYNC) && c.total_match >= 8) {
                    int s_end = c.j + 1;
                    int bal = 0;
                    while (s_end <= t && (s_end - (c.j + 1)) < TC_SYNC_MAX_SKIP) {
                        uint8_t sb = tc_byte(a, b, s_end, t);
                        if (sb == '(' || sb == '[') bal++;
                        else if ((sb == ')' || sb == ']') && bal > 0) bal--;
                        else if (bal == 0 && tc_is_sync_delim(sb)) break;
                        s_end++;
                    }
                    if (s_end <= t && s_end > c.j + 1 && (s_end - (c.j + 1)) < TC_SYNC_MAX_SKIP &&
                        tc_is_sync_delim(tc_byte(a, b, s_end, t))) {
                        uint8_t dl = tc_byte(a, b, s_end, t);
                        if ((int)dl != y) {
                            TcCursor sy = c;
                            sy.mode = TC_SYNC;
                            sy.gap = 1;
                            sy.edits++;
                            sy.edit_ema += 1.0f;
                            sy.from_edit = 1;
                            sy.match_run = 0;
                            sy.tok_src_end = s_end;
                            sy.tok_delim = dl;
                            sy.sync_depth = (y == '(' || y == '[') ? 1 : 0;
                            sy.log_w = c.log_w - 2.1;
                            if (sy.log_w > -2.0) tc_add_cursor(&nxt, &sy);
                        }
                    }
                }
            }
        } else if (c.mode == TC_SUB) {
            if (c.j + 1 > t) continue;
            uint8_t expect = tc_byte(a, b, c.j + 1, t);
            if ((int)expect == y) {
                if (c.tok_slen > 0 && c.tok_tlen > 0 && !tc_is_ident((uint8_t)y)) {
                    tc_learn_pair(&c.tab, &nxt.doc_tab, c.tok_src, c.tok_slen, c.tok_tgt, c.tok_tlen, s->flags);
                }
                c.j++;
                c.lag = (t + 1) - c.j;
                c.mode = TC_LOCK;
                c.gap = 0;
                c.match_run = 1;
                c.total_match++;
                c.log_w = fmin(c.log_w + fmin(log(0.85) - log_py, 3.0), 12.0);
                tc_add_cursor(&nxt, &c);
            } else if (c.gap < TC_SUB_MAX_GAP) {
                c.j++;
                c.lag = (t + 1) - c.j;
                c.gap++;
                c.log_w -= 1.4;
                if (c.tok_slen < TC_MAX_TOK) c.tok_src[c.tok_slen++] = expect;
                if (c.tok_tlen < TC_MAX_TOK) c.tok_tgt[c.tok_tlen++] = (uint8_t)y;
                if (c.log_w > -2.0) tc_add_cursor(&nxt, &c);
            }
        } else if (c.mode == TC_INS) {
            if (c.j + 1 > t) continue;
            uint8_t expect = tc_byte(a, b, c.j + 1, t);
            if ((int)expect == y) {
                c.j++;
                c.lag = (t + 1) - c.j;
                c.mode = TC_LOCK;
                c.gap = 0;
                c.match_run = 1;
                c.total_match++;
                c.log_w = fmin(c.log_w + fmin(log(0.85) - log_py, 3.0), 12.0);
                tc_add_cursor(&nxt, &c);
            } else if (c.gap < TC_INS_MAX_GAP) {
                c.lag = (t + 1) - c.j;
                c.gap++;
                c.log_w -= 1.6;
                if (c.log_w > -2.0) tc_add_cursor(&nxt, &c);
            }
        } else if (c.mode == TC_TOK) {
            if ((int)c.tok_delim == y) {
                tc_learn_pair(&c.tab, &nxt.doc_tab, c.tok_src, c.tok_slen, c.tok_tgt, c.tok_tlen, s->flags);
                c.j = c.tok_src_end;
                c.lag = (t + 1) - c.j;
                c.mode = TC_LOCK;
                c.gap = 0;
                c.match_run = 1;
                c.total_match++;
                c.log_w = fmin(c.log_w + fmin(log(0.82) - log_py, 3.0), 12.0);
                tc_record_template(&nxt, c.lag, t + 1, c.log_w, &c.tab);
                tc_add_cursor(&nxt, &c);
            } else if (tc_is_ident((uint8_t)y) && c.tok_tlen < TC_TOK_MAX_LEN) {
                c.tok_tgt[c.tok_tlen++] = (uint8_t)y;
                c.log_w -= 0.10;
                if (c.log_w > -2.5) tc_add_cursor(&nxt, &c);
            }
        } else if (c.mode == TC_SYNC) {
            if (c.sync_depth == 0 && (int)c.tok_delim == y) {
                c.j = c.tok_src_end;
                c.lag = (t + 1) - c.j;
                c.mode = TC_LOCK;
                c.gap = 0;
                c.match_run = 1;
                c.total_match++;
                c.log_w = fmin(c.log_w + fmin(log(0.75) - log_py, 2.8), 11.0);
                tc_record_template(&nxt, c.lag, t + 1, c.log_w, &c.tab);
                tc_add_cursor(&nxt, &c);
            } else if (c.gap < TC_SYNC_MAX_SKIP && y != '\n') {
                if (y == '(' || y == '[') c.sync_depth++;
                else if ((y == ')' || y == ']') && c.sync_depth > 0) c.sync_depth--;
                c.gap++;
                c.log_w -= 0.14;
                if (c.log_w > -3.0) tc_add_cursor(&nxt, &c);
            }
        } else if (c.mode == TC_TRANS) {
            if (c.tr_pos < c.tr_len && (int)c.tr_tgt[c.tr_pos] == y) {
                c.tr_pos++;
                c.match_run++;
                c.total_match++;
                c.edit_ema *= 0.85f;
                c.log_w = fmin(c.log_w + fmin(log(0.88) - log_py, 3.5), 14.0);
                if (c.tr_pos == c.tr_len) {
                    c.j = c.tr_src_end;
                    c.lag = (t + 1) - c.j;
                    c.mode = TC_LOCK;
                    tc_record_template(&nxt, c.lag, t + 1, c.log_w, &c.tab);
                }
                tc_add_cursor(&nxt, &c);
            }
        }
    }

    tc_prune_beam(&nxt);
    *s = nxt;
}
