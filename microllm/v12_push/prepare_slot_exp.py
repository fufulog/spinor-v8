"""Prepare Experiment 5.2: isolated counterfactual decision-byte trainer and data packs.

Builds:
  - runs/v12_push/slot_pairs_A.bin : exact 768 (idx, idx^1) counterfactual pairs from V12 train.json
  - runs/v12_push/slot_pairs_B.bin : 6,144 counterfactual pairs on V12 TRAIN families with fresh
                                     random 3-letter nonce tags (strictly disjoint from dev & final)
  - runs/v12_push/engine_v2_slot   : isolated copy of src/engine_v2.c supporting magic 'SLOT' packs
"""
import itertools
import json
import random
import struct
import subprocess
import sys
from pathlib import Path

MICRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MICRO / "v12"))

from cases import SETS, TRAIN, VARS, NAMES, PAIRS, HEADER, SEED, function, instructions

OUT = MICRO / "runs/v12_push"
OUT.mkdir(parents=True, exist_ok=True)
MAGIC = 0x534C4F54  # "SLOT"


def encode_ep(prompt, body, pos, target):
    raw = (prompt + body).encode("utf-8")
    split = len(prompt.encode("utf-8"))
    slot_t = split - 1 + pos
    assert raw[split - 2:split] == b"{\n", raw[split - 4:split + 4]
    assert chr(raw[slot_t + 1]) == target, (chr(raw[slot_t + 1]), target)
    assert len(raw) <= 1024
    return raw, split, slot_t


def write_pairs_bin(path, pairs):
    buf = bytearray(struct.pack("<II", MAGIC, len(pairs)))
    for ep0, ep1 in pairs:
        for raw, split, slot_t in (ep0, ep1):
            buf.extend(struct.pack("<III", len(raw), split, slot_t))
            buf.extend(raw)
    path.write_bytes(buf)
    print(f"Wrote {path.relative_to(MICRO)}: {len(pairs)} pairs ({len(buf):,} bytes)")


def build_arm_a():
    rows = json.loads((SETS / "train.json").read_text())
    by_k = {r["key"]: r for r in rows}
    pairs = []
    for r in rows:
        block, idx_s = r["key"].rsplit(".", 1)
        idx = int(idx_s)
        if (idx & 1) == 0:
            mate = by_k[f"{block}.{idx ^ 1}"]
            assert r["example"] == mate["example"] and r["source"] == mate["source"]
            assert r["changed"] != mate["changed"]
            rc, rs = (r, mate) if r["changed"] else (mate, r)
            e_stay = encode_ep(rs["prompt"], rs["body"], rs["position"], rs["target"])
            e_chg = encode_ep(rc["prompt"], rc["body"], rc["position"], rc["target"])
            pairs.append((e_stay, e_chg))
    assert len(pairs) == 768
    write_pairs_bin(OUT / "slot_pairs_A.bin", pairs)


def build_arm_b():
    # Strictly exclude ALL dev & final tag words and all train/dev/final families/prompts leakage
    forbidden_tags = set()
    for sp in ("dev", "final"):
        for pair in PAIRS[sp]:
            forbidden_tags.update(pair.split())
    dev_rows = json.loads((SETS / "dev.json").read_text())
    fin_rows = json.loads((SETS / "final.json").read_text())
    forbidden_prompts = {r["prompt"] for r in dev_rows + fin_rows}
    forbidden_bodies = {r["body"] for r in dev_rows + fin_rows}

    rng = random.Random(SEED + 999)
    # Build pool of fresh 3-letter lowercase tags disjoint from forbidden_tags
    all_tags = []
    while len(all_tags) < 4000:
        t = "".join(chr(97 + rng.randrange(26)) for _ in range(3))
        if t not in forbidden_tags:
            all_tags.append(t)
    all_tags = list(dict.fromkeys(all_tags))

    pairs = []
    # 8 rounds x 768 = 6,144 counterfactual pairs (50% binding with fresh random tag pairs, 50% description)
    for rnd in range(8):
        for i, shape in enumerate(TRAIN):
            for j in range(8):
                vs = VARS["train"][(i + j) % len(VARS["train"])].split()
                first, second = NAMES["train"][(i + 3 * j) % len(NAMES["train"])]
                demo_sig, body = function(shape, vs, first)
                sig, _ = function(shape, vs, second)
                style = (i + j + rnd) % 2
                for channel in ("binding", "description"):
                    # Fresh random distinct 3-letter tags for every variant/round!
                    t0, t1 = rng.sample(all_tags, 2)
                    tags = [t0, t1]
                    for order, mode in itertools.product(range(2), repeat=2):
                        eps = {}
                        for req in (0, 1):
                            if channel == "binding":
                                ops = shape[2] if (i + j) % 2 == 0 else shape[2][::-1]
                                src = ops[order]
                                target = ops[order ^ mode ^ req]
                                want = tags[req]
                            else:
                                ops = shape[2] if (i + j + order) % 2 == 0 else shape[2][::-1]
                                src = ops[mode]
                                target = ops[req]
                                want = target
                            ex, query = instructions(channel, tags, ops, tags[mode], want, style)
                            s = body.replace("?", src)
                            t = body.replace("?", target)
                            full = HEADER + ex + demo_sig + s + "\n" + query + sig
                            assert full not in forbidden_prompts and t not in forbidden_bodies
                            eps[src != target] = encode_ep(full, t, body.index("?"), target)
                        pairs.append((eps[False], eps[True]))
    assert len(pairs) == 6144
    write_pairs_bin(OUT / "slot_pairs_B.bin", pairs)


def build_engine_slot():
    src = (MICRO / "src/engine_v2.c").read_text()

    # 1. Inject SlotPair structs and loader right after PrimIndex definition
    marker_struct = "static int sample_prim_masked_batch(const PrimIndex *pi, int B, int T, Rng *rng, int *hx, int *hy) {"
    assert src.count(marker_struct) == 1

    inject_code = r"""
typedef struct {
    size_t off;
    uint32_t len, split, slot_t;
} SlotEp;

typedef struct {
    const uint8_t *data;
    size_t n_pairs;
    SlotEp *ep0;
    SlotEp *ep1;
} SlotPairIndex;

static SlotPairIndex g_slot_idx = {0};

static int try_load_slot_pairs(const ByteData *bd) {
    if (bd->len < 8) return 0;
    uint32_t magic = 0, np = 0;
    memcpy(&magic, bd->data, 4);
    memcpy(&np, bd->data + 4, 4);
    if (magic != 0x534C4F54u || np == 0) return 0;
    SlotEp *e0 = (SlotEp *)malloc((size_t)np * sizeof(SlotEp));
    SlotEp *e1 = (SlotEp *)malloc((size_t)np * sizeof(SlotEp));
    size_t off = 8;
    for (uint32_t i = 0; i < np; i++) {
        for (int k = 0; k < 2; k++) {
            if (off + 12 > bd->len) { fprintf(stderr, "Truncated SLOT file\n"); exit(1); }
            uint32_t len, split, slot_t;
            memcpy(&len, bd->data + off, 4);
            memcpy(&split, bd->data + off + 4, 4);
            memcpy(&slot_t, bd->data + off + 8, 4);
            off += 12;
            if (off + len > bd->len || slot_t + 1 >= len) { fprintf(stderr, "Bad SLOT record\n"); exit(1); }
            SlotEp se = {off, len, split, slot_t};
            if (k == 0) e0[i] = se; else e1[i] = se;
            off += len;
        }
    }
    if (off != bd->len) { fprintf(stderr, "Trailing bytes in SLOT file\n"); exit(1); }
    g_slot_idx = (SlotPairIndex){bd->data, (size_t)np, e0, e1};
    printf("    [SLOT] loaded %u paired counterfactual episodes (exact stay/change balance)\n", np);
    return 1;
}

static int sample_slot_paired_batch(const SlotPairIndex *si, int B, int T, Rng *rng, int *hx, int *hy, int slot_only) {
    int valid = 0;
    for (int b = 0; b < B; b += 2) {
        size_t pi = (size_t)(rng_u64(rng) % (uint64_t)si->n_pairs);
        for (int k = 0; k < 2 && b + k < B; k++) {
            SlotEp e = (k == 0) ? si->ep0[pi] : si->ep1[pi];
            int *rx = hx + (size_t)(b + k) * (size_t)T;
            int *ry = hy + (size_t)(b + k) * (size_t)T;
            for (int t = 0; t < T; t++) { rx[t] = '\n'; ry[t] = -1; }
            const uint8_t *raw = si->data + e.off;
            size_t tot = (e.len <= (size_t)T) ? (size_t)e.len : (size_t)T;
            for (size_t t = 0; t < tot; t++) rx[t] = (int)raw[t];
            if (slot_only) {
                if ((int)e.slot_t < T && e.slot_t + 1 < tot) {
                    ry[e.slot_t] = (int)raw[e.slot_t + 1];
                    valid++;
                }
            } else {
                for (size_t t = e.split - 1; t + 1 < tot && (int)t < T; t++) {
                    ry[t] = (int)raw[t + 1];
                    valid++;
                }
            }
        }
    }
    return valid;
}

""" + marker_struct
    src = src.replace(marker_struct, inject_code, 1)

    # 2. Hook prim_index_build call to detect SLOT magic first
    marker_build = "        prim_tr_idx = prim_index_build(&tr);"
    assert src.count(marker_build) == 1
    repl_build = """        if (try_load_slot_pairs(&tr)) {
            prim_tr_idx.n_eps = g_slot_idx.n_pairs * 2;
        } else {
            prim_tr_idx = prim_index_build(&tr);
        }"""
    src = src.replace(marker_build, repl_build, 1)

    # 3. Hook microbatch sampling loop: when g_slot_idx.n_pairs > 0:
    #    12.5% (1 in 8 microbatches) blood_v5 replay
    #    25.0% (2 in 8 microbatches) full-body counterfactual paired study
    #    62.5% (5 in 8 microbatches) decision-byte-only counterfactual paired study (valid_tok = B)
    marker_loop = """                if (use_prim_mix && (step % 2 == 0) && ga == grad_accum - 1) {
                    sample_batch(&replay_v5_bd, B, T, &rng, hx, hy);
                    valid_tok = B * T;
                } else {
                    valid_tok = sample_prim_masked_batch(&prim_tr_idx, B, T, &rng, hx, hy);
                }"""
    assert src.count(marker_loop) == 1
    repl_loop = """                if (g_slot_idx.n_pairs > 0) {
                    int mstep = (step - 1) * grad_accum + ga;
                    int slot_phase = mstep % 8;
                    if (use_prim_mix && slot_phase == 7) {
                        sample_batch(&replay_v5_bd, B, T, &rng, hx, hy);
                        valid_tok = B * T;
                    } else if (slot_phase == 3 || slot_phase == 6) {
                        valid_tok = sample_slot_paired_batch(&g_slot_idx, B, T, &rng, hx, hy, 0);
                    } else {
                        valid_tok = sample_slot_paired_batch(&g_slot_idx, B, T, &rng, hx, hy, 1);
                    }
                } else if (use_prim_mix && (step % 2 == 0) && ga == grad_accum - 1) {
                    sample_batch(&replay_v5_bd, B, T, &rng, hx, hy);
                    valid_tok = B * T;
                } else {
                    valid_tok = sample_prim_masked_batch(&prim_tr_idx, B, T, &rng, hx, hy);
                }"""
    src = src.replace(marker_loop, repl_loop, 1)

    # 4. Also free g_slot_idx cleanly if needed (safe at exit) & log slot_only loss clearly
    c_path = OUT / "engine_v2_slot.c"
    bin_path = OUT / "engine_v2_slot"
    c_path.write_text(src)
    cmd = ["clang", "-O3", "-march=native", "-Isrc", "-Wall", "-Wextra",
           "-Wno-unused-parameter", "-Wno-unused-function", "-std=c11",
           str(c_path.relative_to(MICRO)), "-o", str(bin_path.relative_to(MICRO)), "-ldl", "-lm"]
    print("Compiling:", " ".join(cmd))
    subprocess.run(cmd, cwd=MICRO, check=True)
    print(f"Built {bin_path.relative_to(MICRO)} OK")


if __name__ == "__main__":
    build_arm_a()
    build_arm_b()
    build_engine_slot()
