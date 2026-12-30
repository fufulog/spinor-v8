"""Paired-block statistical summary and error decomposition for frozen V12."""
from collections import Counter, defaultdict
import json
import math
import random
from pathlib import Path

from cases import OUT, SETS
from runner import memory

MODELS = ["v11", "balanced_s17", "balanced_s29", "balanced_s41", "copy_s17", "copy_s29", "copy_s41"]


def load_json(path):
    return json.loads(path.read_text())


def pair_key(r):
    # Hold target request, family, variant, channel, and source/target set fixed while flipping orientation.
    # For each block (8 rows = 2x2x2), pair rows that share (block, request_doc_line) and opposite changed.
    req = [l for l in r["prompt"].splitlines() if l.startswith("/// ")][-1]
    return (r["block"], req, r["source"], r["target"])


def opposite_pairs(rows):
    # Within each block (8 rows), match exact counterfactual pairs:
    # binding: same header & query tag & demo tag, opposite demo operator (order 0 vs 1) -> opposite target
    # Actually simplest exact counterfactual: group by (block, req_line, choices) -> 4 pairs per block:
    # Each block has 8 rows indexed 0..7 = (order, mode, req).
    # Holding (mode, req) fixed and flipping order (idx ^ 4) flips the binding (and target) in binding channel!
    # Holding (order, req) fixed and flipping mode (idx ^ 2) flips changed (stay vs change) with fixed target!
    by_key = {r["key"]: r for r in rows}
    stay_change = []
    flip_binding = []
    for r in rows:
        block, idx_s = r["key"].rsplit(".", 1)
        idx = int(idx_s)
        # Flipping mode (bit 1 -> ^2) flips stay vs change with same target in description,
        # and flips stay vs change with opposite target in binding (holding header+demo_op+req fixed? wait).
        # Let's check exact keys:
        if (idx & 2) == 0:
            mate = by_key[f"{block}.{idx ^ 2}"]
            assert r["changed"] != mate["changed"]
            stay_change.append((r, mate))
        if r["channel"] == "binding" and (idx & 4) == 0:
            mate = by_key[f"{block}.{idx ^ 4}"]
            assert r["target"] != mate["target"] and r["without"] == mate["without"]
            flip_binding.append((r, mate))
    return stay_change, flip_binding


def bootstrap_ci(vals, n_boot=10000, seed=42):
    rng = random.Random(seed)
    n = len(vals)
    mean = sum(vals) / n
    boots = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def sign_test_two_sided(vals):
    pos = sum(v > 0 for v in vals)
    neg = sum(v < 0 for v in vals)
    n = pos + neg
    if n == 0:
        return 1.0, pos, neg
    k = min(pos, neg)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, p), pos, neg


def classify_body(r, text):
    body = r["body"].rstrip("\n")
    if text == body:
        return "exact_gold"
    p = r["position"]
    other = body[:p] + next(op for op in r["choices"] if op != r["target"]) + body[p + 1:]
    if text == other:
        return "exact_opp_op"
    # Check if only the operator slot differs (some 3rd operator)
    if len(text) == len(body) and text[:p] == body[:p] and text[p + 1:] == body[p + 1:]:
        return "other_single_op"
    return "structural_drift"


def summarize_split(split):
    rows = load_json(SETS / f"{split}.json")
    families = sorted({r["family"] for r in rows})
    router = load_json(OUT / "eval" / f"{split}-router.json")
    stay_change, flip_binding = opposite_pairs(rows)

    print(f"\n==================== {split.upper()} ({len(rows)} prompts, {len(families)} families) ====================")
    print("\n--- 1. Unassisted Parents (greedy + absent + slot) ---")
    hdr = f"{'model':<14} {'pass':>7} {'b_stay':>6} {'b_chg':>5} {'d_stay':>6} {'d_chg':>5} {'pair_sc':>8} {'pair_fb':>8} {'nocomp':>6} {'trap':>4} | {'gold':>4} {'opp':>4} {'drift':>5} | {'slot_b':>7} {'slot_d':>7} {'bits_b':>6} {'bits_d':>6} {'abs':>4}"
    print(hdr)
    raw_by_model = {}
    lbl_by_model = {}
    for m in MODELS:
        raw = load_json(OUT / "eval" / f"{split}-{m}.json")["answers"]
        lbl = load_json(OUT / "eval" / f"{split}-{m}-labels.json")
        raw_by_model[m] = raw
        lbl_by_model[m] = lbl
        g = lbl["greedy"]
        a = lbl["absent"]
        cnt = Counter(g.values())
        cls = Counter(classify_body(r, raw[r["key"]]["greedy"]) for r in rows)
        bs = sum(g[r["key"]] == "PASS" for r in rows if r["channel"] == "binding" and not r["changed"])
        bc = sum(g[r["key"]] == "PASS" for r in rows if r["channel"] == "binding" and r["changed"])
        ds = sum(g[r["key"]] == "PASS" for r in rows if r["channel"] == "description" and not r["changed"])
        dc = sum(g[r["key"]] == "PASS" for r in rows if r["channel"] == "description" and r["changed"])
        psc = sum(g[x["key"]] == "PASS" and g[y["key"]] == "PASS" for x, y in stay_change)
        pfb = sum(g[x["key"]] == "PASS" and g[y["key"]] == "PASS" for x, y in flip_binding)
        sb = sum(router[f"{m}.parent_slot"][r["key"]] == "PASS" for r in rows if r["channel"] == "binding")
        sd = sum(router[f"{m}.parent_slot"][r["key"]] == "PASS" for r in rows if r["channel"] == "description")
        bits_b = sum(-raw[r["key"]]["log_edit" if r["changed"] else "log_copy"] / math.log(2)
                     for r in rows if r["channel"] == "binding") / (len(rows) // 2)
        bits_d = sum(-raw[r["key"]]["log_edit" if r["changed"] else "log_copy"] / math.log(2)
                     for r in rows if r["channel"] == "description") / (len(rows) // 2)
        ap = sum(v == "PASS" for v in a.values())
        print(f"{m:<14} {cnt['PASS']:3d}/{len(rows):<3d} {bs:6d} {bc:5d} {ds:6d} {dc:5d} "
              f"{psc:4d}/{len(stay_change):<3d} {pfb:4d}/{len(flip_binding):<3d} {cnt['nocompile']:6d} {cnt['trap']:4d} | "
              f"{cls['exact_gold']:4d} {cls['exact_opp_op']:4d} {cls['structural_drift']:5d} | "
              f"{sb:3d}/{len(rows)//2:<3d} {sd:3d}/{len(rows)//2:<3d} {bits_b:6.3f} {bits_d:6.3f} {ap:4d}")

    print("\n--- 2. Daughter & Router Ablations ---")
    arms = ["copy", "edit", "rule", "relations", "lexical", "learned", "lookup_rule",
            "v11.parent_slot", "v11.parent_plus", "v11.abstain_greedy", "v11.abstain_slot",
            "balanced_s17.parent_slot", "balanced_s29.parent_slot", "balanced_s41.parent_slot",
            "balanced_s17.parent_plus", "balanced_s29.parent_plus", "balanced_s41.parent_plus",
            "balanced_s17.abstain_greedy", "balanced_s29.abstain_greedy", "balanced_s41.abstain_greedy",
            "balanced_s17.abstain_slot", "balanced_s29.abstain_slot", "balanced_s41.abstain_slot",
            "copy_s17.abstain_slot", "copy_s29.abstain_slot", "copy_s41.abstain_slot"]
    print(f"{'arm':<28} {'pass':>7} {'b_stay':>6} {'b_chg':>5} {'d_stay':>6} {'d_chg':>5} {'pair_sc':>8} {'pair_fb':>8}")
    for arm in arms:
        g = router[arm]
        p = sum(v == "PASS" for v in g.values())
        bs = sum(g[r["key"]] == "PASS" for r in rows if r["channel"] == "binding" and not r["changed"])
        bc = sum(g[r["key"]] == "PASS" for r in rows if r["channel"] == "binding" and r["changed"])
        ds = sum(g[r["key"]] == "PASS" for r in rows if r["channel"] == "description" and not r["changed"])
        dc = sum(g[r["key"]] == "PASS" for r in rows if r["channel"] == "description" and r["changed"])
        psc = sum(g[x["key"]] == "PASS" and g[y["key"]] == "PASS" for x, y in stay_change)
        pfb = sum(g[x["key"]] == "PASS" and g[y["key"]] == "PASS" for x, y in flip_binding)
        print(f"{arm:<28} {p:3d}/{len(rows):<3d} {bs:6d} {bc:5d} {ds:6d} {dc:5d} "
              f"{psc:4d}/{len(stay_change):<3d} {pfb:4d}/{len(flip_binding):<3d}")

    print(f"\n--- 3. Paired Family-Block Comparisons ({len(families)} independent families) ---")
    def fam_scores(fn):
        by_f = defaultdict(list)
        for r in rows:
            by_f[r["family"]].append(fn(r))
        return [sum(by_f[f]) / len(by_f[f]) for f in families]

    # 3-seed means per family
    bal_seeds = ["balanced_s17", "balanced_s29", "balanced_s41"]
    cop_seeds = ["copy_s17", "copy_s29", "copy_s41"]
    comps = [
        ("greedy PASS: balanced(3s) - copy(3s)",
         lambda r: (sum(lbl_by_model[m]["greedy"][r["key"]] == "PASS" for m in bal_seeds) -
                    sum(lbl_by_model[m]["greedy"][r["key"]] == "PASS" for m in cop_seeds)) / 3.0),
        ("greedy PASS: balanced(3s) - v11",
         lambda r: (sum(lbl_by_model[m]["greedy"][r["key"]] == "PASS" for m in bal_seeds) / 3.0) -
                   (lbl_by_model["v11"]["greedy"][r["key"]] == "PASS")),
        ("greedy nocompile: balanced(3s) - copy(3s)",
         lambda r: (sum(lbl_by_model[m]["greedy"][r["key"]] == "nocompile" for m in bal_seeds) -
                    sum(lbl_by_model[m]["greedy"][r["key"]] == "nocompile" for m in cop_seeds)) / 3.0),
        ("slot PASS (all): balanced(3s) - copy(3s)",
         lambda r: (sum(router[f"{m}.parent_slot"][r["key"]] == "PASS" for m in bal_seeds) -
                    sum(router[f"{m}.parent_slot"][r["key"]] == "PASS" for m in cop_seeds)) / 3.0),
        ("slot PASS (binding): balanced(3s) - copy(3s)",
         lambda r: ((sum(router[f"{m}.parent_slot"][r["key"]] == "PASS" for m in bal_seeds) -
                     sum(router[f"{m}.parent_slot"][r["key"]] == "PASS" for m in cop_seeds)) / 3.0)
                   if r["channel"] == "binding" else None),
        ("slot PASS (desc): balanced(3s) - copy(3s)",
         lambda r: ((sum(router[f"{m}.parent_slot"][r["key"]] == "PASS" for m in bal_seeds) -
                     sum(router[f"{m}.parent_slot"][r["key"]] == "PASS" for m in cop_seeds)) / 3.0)
                   if r["channel"] == "description" else None),
        ("slot bits (all): balanced(3s) - copy(3s)",
         lambda r: (sum(-raw_by_model[m][r["key"]]["log_edit" if r["changed"] else "log_copy"] / math.log(2) for m in bal_seeds) -
                    sum(-raw_by_model[m][r["key"]]["log_edit" if r["changed"] else "log_copy"] / math.log(2) for m in cop_seeds)) / 3.0),
        ("daughter PASS: learned - copy",
         lambda r: (router["learned"][r["key"]] == "PASS") - (router["copy"][r["key"]] == "PASS")),
        ("daughter PASS: learned - lookup_rule",
         lambda r: (router["learned"][r["key"]] == "PASS") - (router["lookup_rule"][r["key"]] == "PASS")),
        ("daughter PASS: balanced(3s).abstain_slot - lookup_rule",
         lambda r: (sum(router[f"{m}.abstain_slot"][r["key"]] == "PASS" for m in bal_seeds) / 3.0) -
                   (router["lookup_rule"][r["key"]] == "PASS")),
        ("daughter PASS: v11.abstain_slot - learned",
         lambda r: (router["v11.abstain_slot"][r["key"]] == "PASS") - (router["learned"][r["key"]] == "PASS")),
    ]
    for label, fn in comps:
        by_f = defaultdict(list)
        for r in rows:
            v = fn(r)
            if v is not None:
                by_f[r["family"]].append(v)
        vals = [sum(by_f[f]) / len(by_f[f]) for f in families]
        mean, lo, hi = bootstrap_ci(vals)
        p, pos, neg = sign_test_two_sided(vals)
        print(f"  {label:<54} diff={mean:+.4f}  95%CI=[{lo:+.4f}, {hi:+.4f}]  fam+/-/0={pos}/{neg}/{len(vals)-pos-neg}  sign_p={p:.4f}")

    # Check exact non-zero change in copy_s41 if any
    if split == "final":
        print("\n--- 4. Inspection of copy_s41 unexpected binding change ---")
        for r in rows:
            if r["channel"] == "binding" and r["changed"] and lbl_by_model["copy_s41"]["greedy"][r["key"]] == "PASS":
                print("  copy_s41 PASS on changed:", r["key"], repr(raw_by_model["copy_s41"]["greedy"] if False else raw_by_model["copy_s41"][r["key"]]["greedy"]))
        print("\n--- 5. Inspection of balanced_s17/29/41 vs v11 wins on unseen style=2 via abstain_slot ---")
        for m in ("v11", "balanced_s17", "balanced_s29", "balanced_s41"):
            gained = [r["key"] for r in rows if router[f"{m}.abstain_slot"][r["key"]] == "PASS" and router["lookup_rule"][r["key"]] != "PASS"]
            lost = [r["key"] for r in rows if router[f"{m}.abstain_slot"][r["key"]] != "PASS" and router["lookup_rule"][r["key"]] == "PASS"]
            print(f"  {m}.abstain_slot vs lookup_rule: +{len(gained)} -{len(lost)}  gained={gained}  lost={lost}")


def summarize_training():
    print("\n==================== TRAINING MANIFESTS ====================")
    for m in MODELS[1:]:
        man = load_json(OUT / "train" / m / "manifest.json")
        met = load_json(OUT / "train" / m / "metrics.jsonl")
        print(f"  {m:<14} val={man['val_bpb']:.5f}  prim_val={met.get('prim_val_bpb', float('nan')):.5f}  "
              f"2T={met.get('tail_2T', float('nan')):.5f}  4T={met.get('tail_4T', float('nan')):.5f}  "
              f"t={man['train_sec']:.1f}s  sha={man['model_sha'][:12]}")


if __name__ == "__main__":
    summarize_training()
    summarize_split("dev")
    summarize_split("final")
