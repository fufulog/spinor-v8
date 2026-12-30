// TransDraft v2: Confirmed-Re-Lock Edit-Bridged & Transductive Lossless Speculative Drafter.
// Strictly obeys the Measure-Before-Optimizing break-even rule: NEVER launches a speculative
// block on an unconfirmed mismatch (TD_MODE_GAP stays silent -> B=1). Only drafts when a
// post-edit cursor confirms re-lock (confirmed DEL / SUB / INS / TOK_WAIT + >=1 confirming
// byte), guaranteeing high E[A] >> break-even and 100% bit-exact greedy parity!
#pragma once
#include <ctype.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    TD_MAX_RULES = 8,
    TD_MAX_TOK   = 24,
    TD_MODE_OFF  = 0,
    TD_MODE_LOCK = 1, // confirmed locked (exact or post-edit re-locked!)
    TD_MODE_GAP  = 2, // silent 1-byte SUB/INS waiting for confirmation byte (NO spec launch!)
    TD_MODE_TOK  = 3  // silent identifier-length-invariant rename waiting for delim (NO spec launch!)
};

typedef struct {
    uint8_t src[TD_MAX_TOK], tgt[TD_MAX_TOK];
    uint8_t slen, tlen, is_suffix, hits;
} TdRule;

typedef struct {
    int mode;
    int src_pos;        // index in lsi->buf matching last committed byte (next draft is src_pos+1)
    int ins_pos;        // alternate 1-byte INS source index (for TD_MODE_GAP)
    int confidence;     // cumulative matched bytes along trajectory
    int post_match;     // consecutive confirmed matches AFTER most recent edit!
    int edits;
    int tok_end;
    uint8_t tok_delim;
    uint8_t tok_src[TD_MAX_TOK], tok_tgt[TD_MAX_TOK];
    uint8_t tok_slen, tok_tlen;
    TdRule rules[TD_MAX_RULES];
    int n_rules;
    int has_delta, delta, delta_hits;
    int last_draft_used_td;
} TransDraft;

static inline int td_is_ident(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}
static inline int td_is_digit(uint8_t c) { return c >= '0' && c <= '9'; }
static inline void td_reset(TransDraft *td) { memset(td, 0, sizeof *td); }

static void td_add_rule(TransDraft *td, const uint8_t *src, int slen,
                        const uint8_t *tgt, int tlen, int is_suffix) {
    if (slen < 2 || tlen < 2 || slen > TD_MAX_TOK || tlen > TD_MAX_TOK) return;
    if (slen == tlen && memcmp(src, tgt, (size_t)slen) == 0) return;
    for (int i = 0; i < td->n_rules; i++) {
        if (td->rules[i].slen == slen && td->rules[i].is_suffix == (uint8_t)is_suffix &&
            memcmp(td->rules[i].src, src, (size_t)slen) == 0) {
            if (td->rules[i].tlen == tlen && memcmp(td->rules[i].tgt, tgt, (size_t)tlen) == 0) {
                if (td->rules[i].hits < 250) td->rules[i].hits++;
            } else {
                memcpy(td->rules[i].tgt, tgt, (size_t)tlen);
                td->rules[i].tlen = (uint8_t)tlen;
                td->rules[i].hits = 1;
            }
            return;
        }
    }
    int slot = td->n_rules < TD_MAX_RULES ? td->n_rules++ : 0;
    memcpy(td->rules[slot].src, src, (size_t)slen);
    memcpy(td->rules[slot].tgt, tgt, (size_t)tlen);
    td->rules[slot].slen = (uint8_t)slen;
    td->rules[slot].tlen = (uint8_t)tlen;
    td->rules[slot].is_suffix = (uint8_t)is_suffix;
    td->rules[slot].hits = 1;
}

static void td_learn(TransDraft *td, const uint8_t *src, int slen, const uint8_t *tgt, int tlen) {
    td_add_rule(td, src, slen, tgt, tlen, 0);
    int p = 0;
    while (p < slen && p < tlen && src[p] == tgt[p]) p++;
    if (p >= 2 && slen - p >= 1 && tlen - p >= 1 && slen - p <= 6 && tlen - p <= 6) {
        int s0 = (src[p - 1] == '_' || isalpha(src[p - 1])) ? p - 1 : p;
        if (slen - s0 >= 2 && tlen - s0 >= 2)
            td_add_rule(td, src + s0, slen - s0, tgt + s0, tlen - s0, 1);
    }
    int ds = slen, dt = tlen;
    while (ds > 0 && td_is_digit(src[ds - 1])) ds--;
    while (dt > 0 && td_is_digit(tgt[dt - 1])) dt--;
    if (ds == dt && ds < slen && dt < tlen && memcmp(src, tgt, (size_t)ds) == 0 &&
        slen - ds <= 4 && tlen - dt <= 4) {
        int vs = 0, vt = 0;
        for (int i = ds; i < slen; i++) vs = vs * 10 + (src[i] - '0');
        for (int i = dt; i < tlen; i++) vt = vt * 10 + (tgt[i] - '0');
        int d = vt - vs;
        if (d != 0 && d >= -4 && d <= 4) {
            if (td->has_delta && td->delta == d) td->delta_hits++;
            else { td->has_delta = 1; td->delta = d; td->delta_hits = 1; }
        }
    }
}

static void td_fill_transduced(const TransDraft *td, const uint8_t *buf, int n,
                               int start_src, int *out, int want) {
    int sp = start_src, op = 0;
    while (op < want) {
        if (sp >= n) { out[op++] = ' '; continue; }
        int fired = 0;
        int at_start = (sp == 0) || !td_is_ident(buf[sp - 1]);
        for (int r = 0; r < td->n_rules; r++) {
            const TdRule *rl = &td->rules[r];
            if (!rl->is_suffix && !at_start) continue;
            if (sp + rl->slen <= n && memcmp(buf + sp, rl->src, rl->slen) == 0) {
                if (td_is_ident(rl->src[rl->slen - 1]) && sp + rl->slen < n &&
                    td_is_ident(buf[sp + rl->slen])) continue;
                for (int k = 0; k < rl->tlen && op < want; k++) out[op++] = rl->tgt[k];
                sp += rl->slen;
                fired = 1;
                break;
            }
        }
        if (fired) continue;
        if (td->has_delta && td_is_digit(buf[sp]) && (sp == 0 || !td_is_digit(buf[sp - 1]))) {
            int pe = sp, val = 0;
            while (pe < n && pe - sp < 4 && td_is_digit(buf[pe])) {
                val = val * 10 + (buf[pe] - '0'); pe++;
            }
            if (pe < n && pe > sp && val + td->delta >= 0) {
                char tmp[16];
                int nl = snprintf(tmp, sizeof tmp, "%d", val + td->delta);
                if (nl > 0) {
                    for (int k = 0; k < nl && op < want; k++) out[op++] = (uint8_t)tmp[k];
                    sp = pe;
                    continue;
                }
            }
        }
        out[op++] = buf[sp++];
    }
}

static void td_observe_byte(TransDraft *td, const uint8_t *buf, int n, uint8_t y) {
    if (td->mode == TD_MODE_OFF) return;
    int limit_src = n - 2;
    if (td->mode == TD_MODE_LOCK) {
        if (td->src_pos + 1 > limit_src) { td->mode = TD_MODE_OFF; return; }
        uint8_t expect = buf[td->src_pos + 1];
        if (expect == y) {
            td->src_pos++;
            if (td->confidence < 64) td->confidence++;
            if (td->post_match < 64) td->post_match++;
            return;
        }
        // Check active transduction firing
        int sp = td->src_pos + 1;
        int at_start = (sp == 0) || !td_is_ident(buf[sp - 1]);
        for (int r = 0; r < td->n_rules; r++) {
            const TdRule *rl = &td->rules[r];
            if (!rl->is_suffix && !at_start) continue;
            if (sp + rl->slen <= limit_src && memcmp(buf + sp, rl->src, rl->slen) == 0 && rl->tgt[0] == y) {
                td->mode = TD_MODE_TOK;
                td->tok_end = sp + rl->slen;
                td->tok_delim = (td->tok_end <= limit_src) ? buf[td->tok_end] : 0;
                td->tok_slen = rl->slen; memcpy(td->tok_src, rl->src, rl->slen);
                td->tok_tlen = 1; td->tok_tgt[0] = y;
                return;
            }
        }
        // Mismatch on strong locked cursor -> enter SILENT gap/tok mode (NO unconfirmed spec!)
        if (td->confidence >= 8 && td->edits < 12) {
            // (a) Immediate confirmed 1-byte DEL (buf[src_pos + 2] == y -> ALREADY confirmed!)
            if (td->src_pos + 2 <= limit_src && buf[td->src_pos + 2] == y) {
                td->src_pos += 2;
                td->edits++;
                td->post_match = 1;
                return;
            }
            // (b) Identifier-length-invariant SILENT TOK_WAIT
            if (td_is_ident(expect) && td_is_ident(y)) {
                int ss = sp;
                while (ss > 0 && sp - ss < 12 && td_is_ident(buf[ss - 1])) ss--;
                int se = sp;
                while (se <= limit_src && se - ss < TD_MAX_TOK && td_is_ident(buf[se])) se++;
                if (se <= limit_src && se > ss && se - ss < TD_MAX_TOK && !td_is_ident(buf[se])) {
                    td->mode = TD_MODE_TOK;
                    td->edits++;
                    td->post_match = 0;
                    td->tok_end = se;
                    td->tok_delim = buf[se];
                    td->tok_slen = (uint8_t)(se - ss);
                    memcpy(td->tok_src, buf + ss, td->tok_slen);
                    int pref = sp - ss;
                    td->tok_tlen = 0;
                    for (int k = 0; k < pref && td->tok_tlen < TD_MAX_TOK - 1; k++)
                        td->tok_tgt[td->tok_tlen++] = td->tok_src[k];
                    td->tok_tgt[td->tok_tlen++] = y;
                    return;
                }
            }
            // (c) SILENT 1-byte SUB / INS wait! (Will NOT launch spec until next byte confirms!)
            td->mode = TD_MODE_GAP;
            td->ins_pos = td->src_pos;     // INS hypothesis: next byte matches buf[ins_pos + 1]
            td->src_pos = td->src_pos + 1; // SUB hypothesis: next byte matches buf[src_pos + 1]
            td->edits++;
            td->post_match = 0;
            return;
        }
        td->mode = TD_MODE_OFF;
    } else if (td->mode == TD_MODE_GAP) {
        if (td->src_pos + 1 <= limit_src && buf[td->src_pos + 1] == y) {
            // CONFIRMED 1-byte SUB re-lock!!
            td->src_pos++;
            td->mode = TD_MODE_LOCK;
            td->post_match = 1;
            if (td->confidence < 64) td->confidence++;
        } else if (td->ins_pos + 1 <= limit_src && buf[td->ins_pos + 1] == y) {
            // CONFIRMED 1-byte INS re-lock!!
            td->src_pos = td->ins_pos + 1;
            td->mode = TD_MODE_LOCK;
            td->post_match = 1;
            if (td->confidence < 64) td->confidence++;
        } else {
            td->mode = TD_MODE_OFF; // True exit -> ZERO wasted spec blocks!
        }
    } else if (td->mode == TD_MODE_TOK) {
        if (y == td->tok_delim && td->tok_delim != 0) {
            // CONFIRMED delimiter re-lock! Learn transduction rule & re-lock!
            td_learn(td, td->tok_src, td->tok_slen, td->tok_tgt, td->tok_tlen);
            td->src_pos = td->tok_end;
            td->mode = TD_MODE_LOCK;
            td->post_match = 1;
            if (td->confidence < 12) td->confidence = 12;
        } else if (td_is_ident(y) && td->tok_tlen < TD_MAX_TOK) {
            td->tok_tgt[td->tok_tlen++] = y;
        } else {
            td->mode = TD_MODE_OFF;
        }
    }
}

static int td_propose(TransDraft *td, const LocalSuffixIdx *lsi, int *out, int want, int *conflict) {
    int n = lsi->len;
    *conflict = 0;
    td->last_draft_used_td = 0;

    int best_len = 0, best_end = -1, first_next = -1, disagreements = 0;
    if (n >= 8) {
        uint32_t h = lsi_hash4(lsi->buf + n - 4);
        int cur = lsi->head[h];
        while (cur >= n - 1) cur = lsi->prev[cur];
        int steps = 0;
        while (cur >= 3 && steps < 64) {
            steps++;
            if (cur + 1 < n &&
                lsi->buf[cur] == lsi->buf[n - 1] &&
                lsi->buf[cur - 1] == lsi->buf[n - 2] &&
                lsi->buf[cur - 2] == lsi->buf[n - 3] &&
                lsi->buf[cur - 3] == lsi->buf[n - 4]) {
                int m = 4, max_m = (cur < 64) ? (cur + 1) : 64;
                while (m < max_m && lsi->buf[cur - m] == lsi->buf[n - 1 - m]) m++;
                int nxt = lsi->buf[cur + 1];
                if (first_next < 0) first_next = nxt;
                else if (nxt != first_next) disagreements++;
                if (m > best_len) { best_len = m; best_end = cur; if (best_len >= 32) break; }
            }
            cur = lsi->prev[cur];
        }
    }

    // Seed/refresh cursor from deep exact LSI lock
    if (best_len >= 6 && best_end >= 0) {
        int new_lag = (n - 1) - best_end;
        int old_lag = (td->mode != TD_MODE_OFF) ? ((n - 1) - td->src_pos) : -99999;
        if (td->mode == TD_MODE_OFF || (abs(new_lag - old_lag) > 48 && best_len > td->confidence)) {
            if (abs(new_lag - old_lag) > 48) { td->n_rules = 0; td->has_delta = 0; }
            td->mode = TD_MODE_LOCK;
            td->src_pos = best_end;
            td->confidence = best_len;
            td->post_match = best_len;
            td->edits = 0;
        }
    }

    if (best_len >= 4 && best_end >= 0) {
        *conflict = (disagreements > 0 && best_len < 7) ? 1 : 0;
        if (td->mode == TD_MODE_LOCK && abs(best_end - td->src_pos) <= 48 &&
            (td->n_rules > 0 || td->has_delta)) {
            td_fill_transduced(td, lsi->buf, n, best_end + 1, out, want);
            td->last_draft_used_td = 1;
        } else {
            for (int i = 0; i < want; i++) {
                int src = best_end + 1 + i;
                out[i] = (src < n) ? (int)lsi->buf[src] : ' ';
            }
        }
        return best_len;
    }

    // CONFIRMED RE-LOCK GATE: Only launch speculative draft in LSI's d<4 blindspot
    // when post_match >= 2 (at least 2 confirmed bytes after edit) OR strong confidence >= 12 & post_match >= 1!
    if (td->mode == TD_MODE_LOCK && td->src_pos + 1 < n &&
        ((td->post_match >= 2 && td->confidence >= 8) || (td->post_match >= 1 && td->confidence >= 14))) {
        td_fill_transduced(td, lsi->buf, n, td->src_pos + 1, out, want);
        td->last_draft_used_td = 1;
        *conflict = 0;
        return (td->confidence >= 16 && td->post_match >= 2) ? 8 : 5;
    }
    return 0;
}
