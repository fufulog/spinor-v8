"""Evaluate V12.5 Generalized Token-Level Daughter across V12 + 4-Tier Unconstrained Challenge Suite.

All new Blood test tasks are verified via real native `blood test` (zero fake pass claims).
Zero leakage: compositional weights are fit strictly on V12 train.json only.
"""
import gzip
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

MICRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MICRO / "v12"))
sys.path.insert(0, str(MICRO / "v12_push"))

from cases import SETS, HEADER
from daughter import observe as v12_observe
from execution import grade_arms, graded
from general_daughter import fit_v2, predict_general, Decline

OUT = MICRO / "runs/v12_push"
OUT.mkdir(parents=True, exist_ok=True)


def build_tier1_multibyte_renamed():
    """64 executable Blood tasks: multi-byte ops (<<,>>,<=,>=,==,!=,&&,||) + renamed params + unseen nonce tags."""
    families = [
        ("shift_mix", "u64", "u64", ("<<", ">>"), ("word", "k"), ("bits", "sh"),
         "(P0 OP (P1 & 3u64)) ^ 0x5au64", ("kestrel", "falcon"),
         [(0x1234, 1), (0x1234, 2), (0x8000, 3), (0xf0f0, 1), (0x00ff, 2), (0x5555, 3)]),
        ("cmp_bound", "i64", "bool", ("<=", ">="), ("x", "lim"), ("val", "cap"),
         "(P0 + 1i64) OP (P1 * 2i64)", ("amber", "jade"),
         [(0, 0), (1, 1), (5, 3), (5, 2), (-4, -1), (10, 5), (3, 2)]),
        ("eq_mask", "u64", "bool", ("==", "!="), ("a", "b"), ("lhs", "rhs"),
         "(P0 & 0xffu64) OP (P1 & 0xffu64)", ("north", "south"),
         [(0, 0), (1, 0), (0x105, 0x205), (0x105, 0x206), (0xff, 0xff), (0xfe, 0xff)]),
        ("logic_gate", "bool", "bool", ("&&", "||"), ("p", "q"), ("left_ok", "right_ok"),
         "(!P0) OP P1", ("peak", "vale"),
         [(False, False), (False, True), (True, False), (True, True)]),
    ]

    def eval_py(fam, op, p0, p1):
        if fam == "shift_mix":
            k = p1 & 3
            v = ((p0 << k) & ((1 << 64) - 1)) if op == "<<" else (p0 >> k)
            return v ^ 0x5a
        if fam == "cmp_bound":
            return (p0 + 1) <= (p1 * 2) if op == "<=" else (p0 + 1) >= (p1 * 2)
        if fam == "eq_mask":
            return (p0 & 0xff) == (p1 & 0xff) if op == "==" else (p0 & 0xff) != (p1 & 0xff)
        if fam == "logic_gate":
            return ((not p0) and p1) if op == "&&" else ((not p0) or p1)
        raise ValueError(fam)

    def fmt_val(typ, v):
        if typ == "u64": return f"{v}u64"
        if typ == "i64": return f"{v}i64"
        if typ == "bool": return "true" if v else "false"
        raise ValueError(typ)

    rows = []
    for fi, (fam, ityp, rtyp, ops, p_ex, p_tg, tmpl, tags, pts) in enumerate(families):
        # Verify opposite operators are distinguishable on witness points
        outs = {op: tuple(eval_py(fam, op, a, b) for a, b in pts) for op in ops}
        assert len(set(outs.values())) == 2, fam
        for idx, (order, mode, req) in enumerate(itertools.product(range(2), repeat=2) if False else itertools.product(range(2), repeat=3)):
            # Both binding (8) and order-reversed (2x -> 16 per family = 64 total)
            for swap_hdr in (0, 1):
                h_ops = ops if swap_hdr == 0 else ops[::-1]
                src = h_ops[order]
                target = h_ops[order ^ mode ^ req]
                ex_body = "    " + tmpl.replace("P0", p_ex[0]).replace("P1", p_ex[1]).replace("OP", src) + "\n}\n"
                tg_body = "    " + tmpl.replace("P0", p_tg[0]).replace("P1", p_tg[1]).replace("OP", target) + "\n}\n"
                hdr = f"/// Modes {tags[0]} and {tags[1]} use {h_ops[0]} and {h_ops[1]} in some order.\n"
                ex_doc = f"/// Apply {tags[mode]}.\n"
                tg_doc = f"/// Repeat using {tags[req]}.\n"
                ex_sig = f"pub fn demo_{fam}({p_ex[0]}: {ityp}, {p_ex[1]}: {ityp}) -> {rtyp} {{\n"
                tg_sig = f"pub fn run_{fam}({p_tg[0]}: {ityp}, {p_tg[1]}: {ityp}) -> {rtyp} {{\n"
                prompt = HEADER + hdr + ex_doc + ex_sig + ex_body + "\n" + tg_doc + tg_sig
                tlines = ['test "witness" {']
                for a, b in pts:
                    y = eval_py(fam, target, a, b)
                    tlines.append(f"    assert(run_{fam}({fmt_val(ityp, a)}, {fmt_val(ityp, b)}) == {fmt_val(rtyp, y)})")
                tlines.extend(["}", ""])
                rows.append(dict(
                    key=f"t1.{fam}.{swap_hdr}.{idx}", family=fam, channel="binding",
                    changed=(src != target), prompt=prompt, without=prompt,
                    body=tg_body, tests="\n".join(tlines),
                ))
    assert len(rows) == 64
    return rows


def build_tier3_spinor_kernels():
    """12 executable Spinor / Hyperbolic Cayley worked-sibling Blood kernels with renamed params & multi-op specs."""
    cases = [
        (
            "split_norm_flipped",
            "namespace sandbox\n\n"
            "/// Returns a * a + b * b + c * c + d * d.\n"
            "pub fn euclid_norm_sq(a: f32, b: f32, c: f32, d: f32) -> f32 {\n"
            "    a * a + b * b + c * c + d * d\n}\n\n"
            "/// Returns u * u + v * v - w * w - z * z.\n"
            "pub fn split_norm_sq(u: f32, v: f32, w: f32, z: f32) -> f32 {\n",
            "    u * u + v * v - w * w - z * z\n}\n",
            'test "witness" {\n'
            '    let y = split_norm_sq(3.0f32, 4.0f32, 2.0f32, 1.0f32)\n'
            '    assert(y > 19.999f32 && y < 20.001f32)\n'
            '    let z = split_norm_sq(1.0f32, 2.0f32, 3.0f32, 4.0f32)\n'
            '    assert(z > -20.001f32 && z < -19.999f32)\n}\n',
        ),
        (
            "cayley_cos_to_cosh",
            "namespace sandbox\n\n"
            "/// Returns (1.0f32 - t * t) / (1.0f32 + t * t).\n"
            "pub fn cayley_cos(t: f32) -> f32 {\n"
            "    (1.0f32 - t * t) / (1.0f32 + t * t)\n}\n\n"
            "/// Returns (1.0f32 + r * r) / (1.0f32 - r * r).\n"
            "pub fn cayley_cosh(r: f32) -> f32 {\n",
            "    (1.0f32 + r * r) / (1.0f32 - r * r)\n}\n",
            'test "witness" {\n'
            '    let y = cayley_cosh(0.5f32)\n'
            '    assert(y > 1.666f32 && y < 1.667f32)\n'
            '    let z = cayley_cosh(0.0f32)\n'
            '    assert(z > 0.999f32 && z < 1.001f32)\n}\n',
        ),
        (
            "cayley_sin_to_sinh",
            "namespace sandbox\n\n"
            "/// Returns (2.0f32 * t) / (1.0f32 + t * t).\n"
            "pub fn cayley_sin(t: f32) -> f32 {\n"
            "    (2.0f32 * t) / (1.0f32 + t * t)\n}\n\n"
            "/// Returns (2.0f32 * r) / (1.0f32 - r * r).\n"
            "pub fn cayley_sinh(r: f32) -> f32 {\n",
            "    (2.0f32 * r) / (1.0f32 - r * r)\n}\n",
            'test "witness" {\n'
            '    let y = cayley_sinh(0.5f32)\n'
            '    assert(y > 1.333f32 && y < 1.334f32)\n}\n',
        ),
        (
            "lorentz_boost_sign",
            "namespace sandbox\n\n"
            "/// Returns g * x + b * t.\n"
            "pub fn boost_plus(g: f32, b: f32, x: f32, t: f32) -> f32 {\n"
            "    g * x + b * t\n}\n\n"
            "/// Returns ch * pos - sh * tau.\n"
            "pub fn boost_minus(ch: f32, sh: f32, pos: f32, tau: f32) -> f32 {\n",
            "    ch * pos - sh * tau\n}\n",
            'test "witness" {\n'
            '    let y = boost_minus(1.25f32, 0.75f32, 4.0f32, 2.0f32)\n'
            '    assert(y > 3.499f32 && y < 3.501f32)\n}\n',
        ),
        (
            "quat_conj_mul_re",
            "namespace sandbox\n\n"
            "/// Returns ar * br + ai * bi + aj * bj + ak * bk.\n"
            "pub fn quat_dot(ar: f32, ai: f32, aj: f32, ak: f32, br: f32, bi: f32, bj: f32, bk: f32) -> f32 {\n"
            "    ar * br + ai * bi + aj * bj + ak * bk\n}\n\n"
            "/// Returns p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3.\n"
            "pub fn quat_mul_re(p0: f32, p1: f32, p2: f32, p3: f32, q0: f32, q1: f32, q2: f32, q3: f32) -> f32 {\n",
            "    p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3\n}\n",
            'test "witness" {\n'
            '    let y = quat_mul_re(2.0f32, 1.0f32, 3.0f32, 4.0f32, 5.0f32, 1.0f32, 1.0f32, 1.0f32)\n'
            '    assert(y > 1.999f32 && y < 2.001f32)\n}\n',
        ),
        (
            "lerp_to_extrap",
            "namespace sandbox\n\n"
            "/// Returns a + (b - a) * t.\n"
            "pub fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {\n"
            "    a + (b - a) * t\n}\n\n"
            "/// Returns lo - (hi - lo) * alpha.\n"
            "pub fn extrap_f32(lo: f32, hi: f32, alpha: f32) -> f32 {\n",
            "    lo - (hi - lo) * alpha\n}\n",
            'test "witness" {\n'
            '    let y = extrap_f32(2.0f32, 6.0f32, 0.25f32)\n'
            '    assert(y > 0.999f32 && y < 1.001f32)\n}\n',
        ),
    ]
    rows = []
    for name, prompt, body, tests in cases:
        rows.append(dict(key=f"t3.{name}", family=name, channel="spec_diff", changed=True,
                         prompt=prompt, without=prompt, body=body, tests=tests))
    return rows


def main():
    # 1. Fit compositional model strictly on V12 train.json ONLY
    train_rows = json.loads((SETS / "train.json").read_text())
    t0 = perf_counter()
    state = fit_v2([(r["prompt"], r["body"]) for r in train_rows])
    fit_ms = (perf_counter() - t0) * 1000.0
    (OUT / "daughter_v2.json").write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    print(f"Fit V12.5 compositional daughter on {len(train_rows)} train examples in {fit_ms:.1f} ms "
          f"({len(state['weights'])} weights, {len(state['vocab'])} vocab tokens, "
          f"{(OUT / 'daughter_v2.json').stat().st_size} bytes)")

    # 2. Evaluate on V12 dev & final (comparing raw, oov_guard, and confident precision!)
    for split in ("dev", "final"):
        rows = json.loads((SETS / f"{split}.json").read_text())
        for guard in (False, True):
            ok = conf = conf_ok = oov_mod = 0
            for r in rows:
                res = predict_general(r["prompt"], state, oov_guard=guard)
                hit = (res["body"] == r["body"].rstrip("\n"))
                ok += hit
                if not res["abstained"]:
                    conf += 1
                    conf_ok += hit
                if res.get("oov_modified"):
                    oov_mod += 1
            print(f"  V12 {split:<5} (oov_guard={str(guard):<5}): pass={ok:3d}/{len(rows)}  "
                  f"confident={conf:3d}/{len(rows)}  conf_pass={conf_ok:3d}/{conf} "
                  f"(conf_err={conf-conf_ok})  oov_mod={oov_mod}")

    # 3. Tier 1: 64 multi-byte op + renamed param + unseen nonce binding tasks (real blood test!)
    t1_rows = build_tier1_multibyte_renamed()
    v12_t1_acc = 0
    t1_preds = {}
    for r in t1_rows:
        try:
            v12_observe(r["prompt"])
            v12_t1_acc += 1
        except ValueError:
            pass
        t1_preds[r["key"]] = predict_general(r["prompt"], state)["body"]
    t1_grades = grade_arms(t1_rows, {"general_v2": t1_preds}, workers=6)["general_v2"]
    print(f"\n  Tier 1 (64 multi-byte op + renamed params + unseen nonce binding): "
          f"frozen_V12_accepted={v12_t1_acc}/64 | general_v2 Blood PASS={sum(v=='PASS' for v in t1_grades.values())}/64 "
          f"{dict(Counter(t1_grades.values()))}")

    # 4. Tier 2: 54 archived V11 operators_transfer.json (Rule 150 -> Rule 30 multi-occurrence bitwise grid)
    t2_raw = json.loads((MICRO / "runs/v11/grounding/operators_transfer.json").read_text())
    v12_t2_acc = 0
    t2_jobs = []
    t2_keys = []
    t2_dec = 0
    for idx, r in enumerate(t2_raw):
        try:
            v12_observe(r["prompt"])
            v12_t2_acc += 1
        except ValueError:
            pass
        try:
            pred = predict_general(r["prompt"], state)["body"]
            t2_jobs.append((r["prompt"] + pred + "\n", r["tests"]))
            t2_keys.append(idx)
        except Decline:
            t2_dec += 1
    t2_res = graded(t2_jobs, workers=6)
    t2_pass = sum(t2_res[j][0] == "PASS" for j in t2_jobs)
    t2_v11_greedy = sum(r["greedy_v"] == "PASS" for r in t2_raw)
    t2_v11_contrast = sum(r["operators_v"] == "PASS" for r in t2_raw)
    print(f"  Tier 2 (54 V11 Rule150->Rule30 multi-occurrence bitwise grid): "
          f"frozen_V12_accepted={v12_t2_acc}/54 | v11_greedy={t2_v11_greedy}/54 | v11_contrast={t2_v11_contrast}/54 | "
          f"general_v2 Blood PASS={t2_pass}/54 (declined={t2_dec})")

    # 5. Tier 3: 6 novel Spinor / Hyperbolic Cayley worked-sibling multi-slot kernels with renamed params
    t3_rows = build_tier3_spinor_kernels()
    v12_t3_acc = 0
    t3_preds = {}
    for r in t3_rows:
        try:
            v12_observe(r["prompt"])
            v12_t3_acc += 1
        except ValueError:
            pass
        t3_preds[r["key"]] = predict_general(r["prompt"], state)["body"]
    t3_grades = grade_arms(t3_rows, {"general_v2": t3_preds}, workers=6)["general_v2"]
    print(f"  Tier 3 (6 Hyperbolic Cayley / Lorentz / Spinor renamed multi-op kernels): "
          f"frozen_V12_accepted={v12_t3_acc}/6 | general_v2 Blood PASS={sum(v=='PASS' for v in t3_grades.values())}/6 "
          f"{dict(Counter(t3_grades.values()))}")

    # 6. Tier 4: Fail-closed audit on all 5,682 ordinary Blood prompts (must stay 0% false triggers!)
    fc_sets = []
    for sp in ("val", "tr"):
        raw = (MICRO / f"data/blood_prim_sft_{sp}.bin").read_bytes().split(b"\0")[:-1]
        fc_sets.append((f"blood_prim_sft_{sp}", [ep.decode("utf-8", "replace").split("{\n", 1)[0] + "{\n" for ep in raw if b"{\n" in ep]))
    fc_sets.append(("bench_18_tasks", [b.decode("utf-8", "replace") for b in (MICRO / "runs/daughter/test/prompts.bin").read_bytes().split(b"\0")[:-1]]))
    eve = json.loads(gzip.decompress((MICRO.parent / "evidence/v11/eve/draws.json.gz").read_bytes()))
    fc_sets.append(("eve_31_prompts", [v["prompt"] for v in eve.values() if isinstance(v, dict) and "prompt" in v]))
    print("\n  Tier 4 (Ordinary Blood fail-closed audit):")
    for name, plist in fc_sets:
        acc = 0
        acc_names = []
        for idx, p in enumerate(plist):
            try:
                res = predict_general(p, state)
                acc += 1
                acc_names.append((idx, res["channel"]))
            except Decline:
                pass
        print(f"    {name:<22} total={len(plist):5d}  accepted={acc:3d}  declined={len(plist)-acc:5d} {acc_names[:5]}")


if __name__ == "__main__":
    main()
