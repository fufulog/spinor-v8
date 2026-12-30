"""V16 Multi-AST / Multi-Style Contrastive Blood 0.0.26 SFT Pack Generator.

Directly applies Finding 1 & 3 of Karouzos et al. (arXiv:2604.16027, 'Where does output
diversity collapse in post-training?'):
  Single-style SFT collapses correct-answer AST diversity (Vendi ~1.5 modes), capping pass@16.
  Here, EVERY prompt has 3 GENUINELY DISTINCT, Blood 0.0.26 VM-verified AST implementations:
    - Style A: idiomatic `for i in 0..n` / `for x in xs` / `??` / `if/else`
    - Style B: `while idx < n` / inverted guard clauses / `std.num.min`/`max` / alternate bindings
    - Style C: Blood functional `loop (k: u64 = 0, ...) { ... continue(...) }` / `match` / `if ... is .Some(v)` / `Vec<u8>` + `std.text.from_utf8`

MLE cross-entropy on p*(y|x) = 1/3 AST_A + 1/3 AST_B + 1/3 AST_C CANNOT collapse to a single
mode, lifting AST Jaccard diversity directly in the SFT weights BEFORE KL-free RLVR!

Strictly ZERO leakage against ALL held-out suites:
  - R1 + R2 16-task suite, all 31 Eve R1 tasks, all 16 Eve R2 hard tasks + aliases,
    all 12 UNSEEN_RICH_12 tasks (incl. base4 & pack_556), V11 OOD, and 18-task bench!
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

MICRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MICRO / "v15"))
import build_v15_2_grok as b152

HDR = "namespace sandbox\n\n"
MAX_EP_BYTES = 960
SEED = 2026122960
FORBIDDEN = set(b152.FORBIDDEN)


def mk_multi(fam, name, pre, doc, sig, bodies, test_body):
    """Create 3 distinct AST episodes sharing the EXACT SAME prompt (`pre + doc + sig`)."""
    prompt = f"{HDR}{pre}/// {doc}\n{sig}\n"
    eps = []
    for si, body in enumerate(bodies):
        full = f"{prompt}{body}\n}}\n"
        eps.append({
            "fam": fam, "name": f"{name}_st{si}", "base_name": name, "style": si,
            "pre": pre, "doc": doc, "sig": sig,
            "prompt": prompt, "body": body + "\n}", "full": full, "tests": test_body,
        })
    return eps


def gen_m1_structs():
    """Multi-AST struct episodes (3 distinct ASTs per prompt!)."""
    out = []
    # A. 1D intervals: 6 struct domains x 4 colliding ops x 3 ASTs = 72 eps
    specs = [
        ("SegM", "lo", "hi"), ("BandM", "start", "end"), ("ExtentM", "a", "b"),
        ("TrackM", "l", "r"), ("ChordM", "p0", "p1"), ("SlotM", "beg", "fin"),
    ]
    for idx, (st, f0, f1) in enumerate(specs):
        pre = f"pub struct {st} {{\n    pub {f0}: i64\n    pub {f1}: i64\n}}\n\n"
        # 1. Overlap length (3 distinct ASTs: ternary if, std.num.min/max, early-return guard)
        fn = f"m1_ov_{idx}"
        out += mk_multi("m1_struct", fn, pre,
            f"Return intersection length of `{st}` `a` and `b`, or 0 if disjoint.",
            f"pub fn {fn}(a: {st}, b: {st}) -> u64 {{",
            [
                f"    let lo = if a.{f0} > b.{f0} {{ a.{f0} }} else {{ b.{f0} }}\n    let hi = if a.{f1} < b.{f1} {{ a.{f1} }} else {{ b.{f1} }}\n    if hi > lo {{ (hi - lo).to_u64() }} else {{ 0 }}",
                f"    let start = std.num.max(a.{f0}, b.{f0})\n    let stop = std.num.min(a.{f1}, b.{f1})\n    if stop <= start {{ return 0 }}\n    (stop - start).to_u64()",
                f"    let lo = std.num.max(a.{f0}, b.{f0})\n    let hi = std.num.min(a.{f1}, b.{f1})\n    if hi > lo {{ (hi - lo).to_u64() }} else {{ 0u64 }}",
            ],
            f"assert({fn}({st} {{ {f0}: 0, {f1}: 6 }}, {st} {{ {f0}: 4, {f1}: 9 }}) == 2u64)\nassert({fn}({st} {{ {f0}: 0, {f1}: 2 }}, {st} {{ {f0}: 5, {f1}: 8 }}) == 0u64)")
        # 2. Disjoint gap (SAME signature `(a: S, b: S) -> u64`, 3 ASTs!)
        fn2 = f"m1_gap_{idx}"
        out += mk_multi("m1_struct", fn2, pre,
            f"Return distance separating disjoint `{st}` `a` and `b`, or 0 if touching or overlapping.",
            f"pub fn {fn2}(a: {st}, b: {st}) -> u64 {{",
            [
                f"    if a.{f1} < b.{f0} {{ (b.{f0} - a.{f1}).to_u64() }}\n    else if b.{f1} < a.{f0} {{ (a.{f0} - b.{f1}).to_u64() }}\n    else {{ 0 }}",
                f"    let lo = std.num.max(a.{f0}, b.{f0})\n    let hi = std.num.min(a.{f1}, b.{f1})\n    if lo > hi {{ (lo - hi).to_u64() }} else {{ 0 }}",
                f"    if a.{f1} >= b.{f0} && b.{f1} >= a.{f0} {{ return 0 }}\n    let d = if a.{f1} < b.{f0} {{ b.{f0} - a.{f1} }} else {{ a.{f0} - b.{f1} }}\n    d.to_u64()",
            ],
            f"assert({fn2}({st} {{ {f0}: 0, {f1}: 3 }}, {st} {{ {f0}: 7, {f1}: 10 }}) == 4u64)\nassert({fn2}({st} {{ {f0}: 8, {f1}: 10 }}, {st} {{ {f0}: 1, {f1}: 3 }}) == 5u64)\nassert({fn2}({st} {{ {f0}: 0, {f1}: 4 }}, {st} {{ {f0}: 4, {f1}: 9 }}) == 0u64)")
        # 3. Slice total width (3 ASTs: for, while, functional loop!)
        fn3 = f"m1_sum_{idx}"
        out += mk_multi("m1_struct", fn3, pre,
            f"Sum positive widths `{f1} - {f0}` of all `{st}` elements in `xs`.",
            f"pub fn {fn3}(xs: [{st}]) -> u64 {{",
            [
                f"    let acc: u64 = 0\n    for i in 0..xs.len() {{\n        if xs[i].{f1} > xs[i].{f0} {{ acc += (xs[i].{f1} - xs[i].{f0}).to_u64() }}\n    }}\n    acc",
                f"    let idx: u64 = 0\n    let total: u64 = 0\n    while idx < xs.len() {{\n        let s = xs[idx]\n        if s.{f1} > s.{f0} {{ total += (s.{f1} - s.{f0}).to_u64() }}\n        idx += 1\n    }}\n    total",
                f"    loop (k: u64 = 0, res: u64 = 0) {{\n        if k >= xs.len() {{ break res }}\n        let add: u64 = if xs[k].{f1} > xs[k].{f0} {{ (xs[k].{f1} - xs[k].{f0}).to_u64() }} else {{ 0 }}\n        continue(k + 1, res + add)\n    }}",
            ],
            f"assert({fn3}([{st} {{ {f0}: 0, {f1}: 4 }}, {st} {{ {f0}: 5, {f1}: 2 }}, {st} {{ {f0}: 1, {f1}: 3 }}]) == 6u64)")

    # B. 2D boxes (4 structs x 3 ASTs = 12 eps)
    b2 = [("RectM", "x0", "y0", "x1", "y1"), ("PaneM", "l", "t", "r", "b"),
          ("TileM", "x", "y", "w", "h"), ("FrameM", "px", "py", "dx", "dy")]
    for idx, (st, a, b, c, d) in enumerate(b2):
        pre = f"pub struct {st} {{\n    pub {a}: i64\n    pub {b}: i64\n    pub {c}: i64\n    pub {d}: i64\n}}\n\n"
        fn = f"m1_bov_{idx}"
        if idx < 2:
            out += mk_multi("m1_struct", fn, pre,
                f"Return overlapping area of corner-defined `{st}` `u` and `v`, or 0 if disjoint.",
                f"pub fn {fn}(u: {st}, v: {st}) -> u64 {{",
                [
                    f"    let lx = if u.{a} > v.{a} {{ u.{a} }} else {{ v.{a} }}\n    let hx = if u.{c} < v.{c} {{ u.{c} }} else {{ v.{c} }}\n    let ly = if u.{b} > v.{b} {{ u.{b} }} else {{ v.{b} }}\n    let hy = if u.{d} < v.{d} {{ u.{d} }} else {{ v.{d} }}\n    if hx <= lx || hy <= ly {{ return 0 }}\n    (hx - lx).to_u64() * (hy - ly).to_u64()",
                    f"    let x0 = std.num.max(u.{a}, v.{a})\n    let x1 = std.num.min(u.{c}, v.{c})\n    let y0 = std.num.max(u.{b}, v.{b})\n    let y1 = std.num.min(u.{d}, v.{d})\n    if x1 > x0 && y1 > y0 {{ (x1 - x0).to_u64() * (y1 - y0).to_u64() }} else {{ 0 }}",
                    f"    let dx = std.num.min(u.{c}, v.{c}) - std.num.max(u.{a}, v.{a})\n    let dy = std.num.min(u.{d}, v.{d}) - std.num.max(u.{b}, v.{b})\n    if dx <= 0 || dy <= 0 {{ return 0 }}\n    dx.to_u64() * dy.to_u64()",
                ],
                f"assert({fn}({st} {{ {a}: 0, {b}: 0, {c}: 4, {d}: 4 }}, {st} {{ {a}: 2, {b}: 1, {c}: 6, {d}: 3 }}) == 4u64)")
        else:
            out += mk_multi("m1_struct", fn, pre,
                f"Return overlapping area of `{st}` `u` and `v` defined by `({a},{b},{c},{d})`, or 0 if disjoint.",
                f"pub fn {fn}(u: {st}, v: {st}) -> u64 {{",
                [
                    f"    let lx = std.num.max(u.{a}, v.{a})\n    let hx = std.num.min(u.{a} + u.{c}, v.{a} + v.{c})\n    let ly = std.num.max(u.{b}, v.{b})\n    let hy = std.num.min(u.{b} + u.{d}, v.{b} + v.{d})\n    if hx <= lx || hy <= ly {{ return 0 }}\n    (hx - lx).to_u64() * (hy - ly).to_u64()",
                    f"    let ux1 = u.{a} + u.{c}\n    let uy1 = u.{b} + u.{d}\n    let vx1 = v.{a} + v.{c}\n    let vy1 = v.{b} + v.{d}\n    let dx = (if ux1 < vx1 {{ ux1 }} else {{ vx1 }}) - (if u.{a} > v.{a} {{ u.{a} }} else {{ v.{a} }})\n    let dy = (if uy1 < vy1 {{ uy1 }} else {{ vy1 }}) - (if u.{b} > v.{b} {{ u.{b} }} else {{ v.{b} }})\n    if dx > 0 && dy > 0 {{ dx.to_u64() * dy.to_u64() }} else {{ 0 }}",
                    f"    let x0 = if u.{a} > v.{a} {{ u.{a} }} else {{ v.{a} }}\n    let x1 = if u.{a} + u.{c} < v.{a} + v.{c} {{ u.{a} + u.{c} }} else {{ v.{a} + v.{c} }}\n    if x1 <= x0 {{ return 0 }}\n    let y0 = if u.{b} > v.{b} {{ u.{b} }} else {{ v.{b} }}\n    let y1 = if u.{b} + u.{d} < v.{b} + v.{d} {{ u.{b} + u.{d} }} else {{ v.{b} + v.{d} }}\n    if y1 <= y0 {{ return 0 }}\n    (x1 - x0).to_u64() * (y1 - y0).to_u64()",
                ],
                f"assert({fn}({st} {{ {a}: 0, {b}: 0, {c}: 5, {d}: 4 }}, {st} {{ {a}: 3, {b}: 2, {c}: 4, {d}: 5 }}) == 4u64)")
    return out


def gen_m2_enums_fsms():
    """Multi-AST enum folds & FSMs (for vs while vs functional loop!)."""
    out = []
    # A. Enum slice folds (5 domains x 3 ASTs = 15 eps)
    especs = [
        ("GeoM", "Empty", "Square(u64)", "Rect { w: u64, h: u64 }", "s", "s * s", "w * h"),
        ("PackM", "Nil", "Flat(u64)", "Box { a: u64, b: u64 }", "x", "x", "a * b"),
        ("WorkM", "Idle", "Solo(u64)", "Team { n: u64, hrs: u64 }", "h", "h", "n * hrs"),
        ("BillM", "Zero", "Fixed(u64)", "Row { qty: u64, rate: u64 }", "f", "f", "qty * rate"),
        ("LoadM", "Off", "Base(u64)", "Span { len: u64, wt: u64 }", "b", "b * 2", "len * wt"),
    ]
    for idx, (en, v0, v1, v2, p1, e1, e2) in enumerate(especs):
        v1n = v1.split("(")[0]
        v2n = v2.split(" ")[0]
        f0, f1 = [x.split(":")[0].strip() for x in v2.split("{")[1].split("}")[0].split(",")]
        pre = f"pub enum {en} {{\n    {v0}\n    {v1}\n    {v2}\n}}\n\n"
        fn = f"m2_sum_{idx}"
        out += mk_multi("m2_enum", fn, pre,
            f"Sum evaluated `{en}` values across `xs`: `.{v0}=>0`, `.{v1n}({p1})=>{e1}`, `.{v2n}{{{f0},{f1}}}=>{e2}`.",
            f"pub fn {fn}(xs: [{en}]) -> u64 {{",
            [
                f"    let acc: u64 = 0\n    for i in 0..xs.len() {{\n        acc += match xs[i] {{\n            .{v0} => 0\n            .{v1n}({p1}) => {e1}\n            .{v2n} {{ {f0}, {f1} }} => {e2}\n        }}\n    }}\n    acc",
                f"    let k: u64 = 0\n    let total: u64 = 0\n    while k < xs.len() {{\n        match xs[k] {{\n            .{v0} => {{}}\n            .{v1n}({p1}) => {{ total += {e1} }}\n            .{v2n} {{ {f0}, {f1} }} => {{ total += {e2} }}\n        }}\n        k += 1\n    }}\n    total",
                f"    loop (i: u64 = 0, s: u64 = 0) {{\n        if i >= xs.len() {{ break s }}\n        let v: u64 = match xs[i] {{\n            .{v0} => 0\n            .{v1n}({p1}) => {e1}\n            .{v2n} {{ {f0}, {f1} }} => {e2}\n        }}\n        continue(i + 1, s + v)\n    }}",
            ],
            f"assert({fn}([.{v0}, .{v1n}(3), .{v2n} {{ {f0}: 2, {f1}: 5 }}]) > 0u64)")

    # B. Signed enum folds (3 domains x 3 ASTs = 9 eps)
    sspecs = [
        ("MoveM", "Plus(u64)", "Minus(u64)", "Cost { a: u64, b: u64 }"),
        ("FlowM", "Add(u64)", "Sub(u64)", "Cut { x: u64, y: u64 }"),
        ("DeltaM", "Up(u64)", "Down(u64)", "Loss { p: u64, q: u64 }"),
    ]
    for idx, (en, va, vb, vc) in enumerate(sspecs):
        na, nb, nc = va.split("(")[0], vb.split("(")[0], vc.split(" ")[0]
        f0, f1 = [x.split(":")[0].strip() for x in vc.split("{")[1].split("}")[0].split(",")]
        pre = f"pub enum {en} {{\n    {va}\n    {vb}\n    {vc}\n}}\n\n"
        fn = f"m2_net_{idx}"
        out += mk_multi("m2_enum", fn, pre,
            f"Compute signed `i64` net sum: `.{na}(n)` adds `n`, `.{nb}(n)` subtracts `n`, `.{nc}` subtracts `{f0} + {f1}`.",
            f"pub fn {fn}(xs: [{en}]) -> i64 {{",
            [
                f"    let acc: i64 = 0\n    for i in 0..xs.len() {{\n        match xs[i] {{\n            .{na}(n) => {{ acc += n.to_i64() }}\n            .{nb}(n) => {{ acc -= n.to_i64() }}\n            .{nc} {{ {f0}, {f1} }} => {{ acc -= ({f0} + {f1}).to_i64() }}\n        }}\n    }}\n    acc",
                f"    let idx: u64 = 0\n    let bal: i64 = 0\n    while idx < xs.len() {{\n        let d: i64 = match xs[idx] {{\n            .{na}(n) => n.to_i64()\n            .{nb}(n) => -n.to_i64()\n            .{nc} {{ {f0}, {f1} }} => -({f0} + {f1}).to_i64()\n        }}\n        bal += d\n        idx += 1\n    }}\n    bal",
                f"    loop (k: u64 = 0, cur: i64 = 0) {{\n        if k >= xs.len() {{ break cur }}\n        let step: i64 = match xs[k] {{\n            .{na}(n) => n.to_i64()\n            .{nb}(n) => -n.to_i64()\n            .{nc} {{ {f0}, {f1} }} => -({f0} + {f1}).to_i64()\n        }}\n        continue(k + 1, cur + step)\n    }}",
            ],
            f"assert({fn}([.{na}(40), .{nb}(15), .{nc} {{ {f0}: 2, {f1}: 3 }}]) == 20)")

    # C. 2-state & 3-state FSMs (4 domains x 3 ASTs = 12 eps)
    fsms = [
        ("LockM", "Shut", "Ready", "LockEv", "Badge", "Cross"),
        ("PumpM", "Dry", "Wet", "PumpEv", "Prime", "Run"),
    ]
    for idx, (st_t, s0, s1, ev_t, e0, e1) in enumerate(fsms):
        pre = f"pub enum {st_t} {{\n    {s0}\n    {s1}\n}}\n\npub enum {ev_t} {{\n    {e0}\n    {e1}\n}}\n\n"
        fn = f"m2_fsm_{idx}"
        out += mk_multi("m2_fsm", fn, pre,
            f"Start `.{s0}`: `.{e0}` moves to `.{s1}`; `.{e1}` while `.{s1}` increments count and returns to `.{s0}`.",
            f"pub fn {fn}(evs: [{ev_t}]) -> u64 {{",
            [
                f"    let st: {st_t} = .{s0}\n    let n: u64 = 0\n    for i in 0..evs.len() {{\n        match st {{\n            .{s0} => match evs[i] {{ .{e0} => {{ st = .{s1} }}, .{e1} => {{}} }}\n            .{s1} => match evs[i] {{ .{e1} => {{ n += 1\n                st = .{s0} }}, .{e0} => {{}} }}\n        }}\n    }}\n    n",
                f"    let ready = false\n    let cnt: u64 = 0\n    let idx: u64 = 0\n    while idx < evs.len() {{\n        match evs[idx] {{\n            .{e0} => {{ ready = true }}\n            .{e1} => {{ if ready {{ cnt += 1\n                ready = false }} }}\n        }}\n        idx += 1\n    }}\n    cnt",
                f"    loop (k: u64 = 0, armed: bool = false, hits: u64 = 0) {{\n        if k >= evs.len() {{ break hits }}\n        match evs[k] {{\n            .{e0} => continue(k + 1, true, hits)\n            .{e1} => if armed {{ continue(k + 1, false, hits + 1) }} else {{ continue(k + 1, false, hits) }}\n        }}\n    }}",
            ],
            f"assert({fn}([.{e1}, .{e0}, .{e0}, .{e1}, .{e1}, .{e0}, .{e1}]) == 2u64)")
    return out


def gen_m3_maps_sets():
    """Multi-AST Map & Set episodes (3 genuinely distinct implementations per prompt!)."""
    out = []
    # 1. Count exact-k occurrences (k=1, 2, 3) x 3 ASTs (for+keys_view vs while+keys_view vs Map+Set!)
    for k in (1, 2, 3):
        fn = f"m3_exact_{k}"
        out += mk_multi("m3_mapset", fn, "",
            f"Count how many distinct values in `xs` appear exactly {k} times using `Map<u64, u64>`.",
            f"pub fn {fn}(xs: [u64]) -> u64 {{",
            [
                f"    let m: Map<u64, u64> = Map.new()\n    for x in xs {{ m.insert(x, (m.lookup(x) ?? 0) + 1) }}\n    let n: u64 = 0\n    for key in m.keys_view() {{\n        if (m.lookup(key) ?? 0) == {k} {{ n += 1 }}\n    }}\n    n",
                f"    let freq: Map<u64, u64> = Map.new()\n    let i: u64 = 0\n    while i < xs.len() {{\n        let c = freq.lookup(xs[i]) ?? 0\n        freq.insert(xs[i], c + 1)\n        i += 1\n    }}\n    let total: u64 = 0\n    for key in freq.keys_view() {{\n        if freq.lookup(key) is .Some(v) {{\n            if v == {k} {{ total += 1 }}\n        }}\n    }}\n    total",
                f"    let counts: Map<u64, u64> = Map.new()\n    for i in 0..xs.len() {{\n        let v = xs[i]\n        let prev = if counts.lookup(v) is .Some(c) {{ c }} else {{ 0u64 }}\n        counts.insert(v, prev + 1)\n    }}\n    let ks = counts.keys_view()\n    loop (j: u64 = 0, ans: u64 = 0) {{\n        if j >= ks.len() {{ break ans }}\n        let hit: u64 = if (counts.lookup(ks[j]) ?? 0) == {k} {{ 1 }} else {{ 0 }}\n        continue(j + 1, ans + hit)\n    }}",
            ],
            f"assert({fn}([1u64, 2u64, 2u64, 3u64, 3u64, 3u64]) == 1u64)")

    # 2. First duplicate Option<u64> (3 ASTs: Set.insert return bool, Set.contains+insert, Map freq==2!)
    out += mk_multi("m3_mapset", "m3_first_dup", "",
        "Return `.Some(x)` for the first element in `xs` that appears a second time, or `.None`.",
        "pub fn m3_first_dup(xs: [u64]) -> Option<u64> {",
        [
            "    let seen: Set<u64> = Set.new()\n    for x in xs {\n        if !seen.insert(x) { return .Some(x) }\n    }\n    .None",
            "    let bag: Set<u64> = Set.new()\n    let i: u64 = 0\n    while i < xs.len() {\n        let v = xs[i]\n        if bag.contains(v) { return .Some(v) }\n        let _ = bag.insert(v)\n        i += 1\n    }\n    .None",
            "    let m: Map<u64, u64> = Map.new()\n    for i in 0..xs.len() {\n        let x = xs[i]\n        let c = (m.lookup(x) ?? 0) + 1\n        if c == 2 { return .Some(x) }\n        m.insert(x, c)\n    }\n    .None",
        ],
        'assert((m3_first_dup([4u64, 7u64, 2u64, 7u64, 4u64]) ?? 0u64) == 7u64)\nassert(m3_first_dup([1u64, 2u64]).is_none())')

    # 3. First unique Option<u64> (3 ASTs: for+Map, while+is .Some, indexed for+loop!)
    out += mk_multi("m3_mapset", "m3_first_solo", "",
        "Return `.Some(x)` for the first element of `xs` appearing exactly once, or `.None`.",
        "pub fn m3_first_solo(xs: [u64]) -> Option<u64> {",
        [
            "    let m: Map<u64, u64> = Map.new()\n    for x in xs { m.insert(x, (m.lookup(x) ?? 0) + 1) }\n    for x in xs { if (m.lookup(x) ?? 0) == 1 { return .Some(x) } }\n    .None",
            "    let freq: Map<u64, u64> = Map.new()\n    let i: u64 = 0\n    while i < xs.len() {\n        let v = xs[i]\n        freq.insert(v, (freq.lookup(v) ?? 0) + 1)\n        i += 1\n    }\n    let j: u64 = 0\n    while j < xs.len() {\n        if freq.lookup(xs[j]) is .Some(c) {\n            if c == 1 { return .Some(xs[j]) }\n        }\n        j += 1\n    }\n    .None",
            "    let tbl: Map<u64, u64> = Map.new()\n    for i in 0..xs.len() {\n        let cur = tbl.lookup(xs[i]) ?? 0\n        tbl.insert(xs[i], cur + 1)\n    }\n    loop (k: u64 = 0) {\n        if k >= xs.len() { break .None }\n        if (tbl.lookup(xs[k]) ?? 0) == 1 { break .Some(xs[k]) }\n        continue(k + 1)\n    }",
        ],
        'assert((m3_first_solo([9u64, 4u64, 9u64, 5u64, 4u64]) ?? 0u64) == 5u64)\nassert(m3_first_solo([2u64, 2u64]).is_none())')

    # 4. Disjoint check (3 ASTs: Set from a check b, Set from b check a, Map lookup!)
    out += mk_multi("m3_mapset", "m3_disjoint", "",
        "Return true iff slices `a` and `b` have no element in common.",
        "pub fn m3_disjoint(a: [u64], b: [u64]) -> bool {",
        [
            "    let s: Set<u64> = Set.new()\n    for x in a { let _ = s.insert(x) }\n    for y in b { if s.contains(y) { return false } }\n    true",
            "    let sb: Set<u64> = Set.new()\n    let i: u64 = 0\n    while i < b.len() { let _ = sb.insert(b[i])\n        i += 1 }\n    let j: u64 = 0\n    while j < a.len() {\n        if sb.contains(a[j]) { return false }\n        j += 1\n    }\n    true",
            "    let m: Map<u64, bool> = Map.new()\n    for x in a { m.insert(x, true) }\n    for y in b { if m.contains(y) { return false } }\n    true",
        ],
        'assert(m3_disjoint([1u64, 2u64], [3u64, 4u64]))\nassert(!m3_disjoint([1u64, 3u64], [3u64, 4u64]))')

    # 5. Map sum values (3 ASTs: keys_view for, keys_view while, keys_view loop)
    out += mk_multi("m3_mapset", "m3_map_sum", "",
        "Return the sum of all values stored in `m: Map<str, u64>`.",
        "pub fn m3_map_sum(m: Map<str, u64>) -> u64 {",
        [
            "    let acc: u64 = 0\n    for k in m.keys_view() { acc += m.lookup(k) ?? 0 }\n    acc",
            "    let ks = m.keys_view()\n    let i: u64 = 0\n    let total: u64 = 0\n    while i < ks.len() {\n        if m.lookup(ks[i]) is .Some(v) { total += v }\n        i += 1\n    }\n    total",
            "    let ks = m.keys_view()\n    loop (i: u64 = 0, s: u64 = 0) {\n        if i >= ks.len() { break s }\n        continue(i + 1, s + (m.lookup(ks[i]) ?? 0))\n    }",
        ],
        'let m: Map<str, u64> = Map.new()\nm.insert("a", 5)\nm.insert("b", 12)\nassert(m3_map_sum(m) == 17u64)')
    return out


def gen_m4_bytes_parsers_bits():
    """Multi-AST Bytes builders, stacks, bit-packing, and helper composition (3 ASTs each!)."""
    out = []
    # A. Radix formatting for bases 2, 5, 8, 16 (3 ASTs: tbl.byte + Bytes, Vec<u8> + from_utf8, while + push_byte!)
    for base, alph, tag in [(2, "01", "b2"), (5, "01234", "b5"), (8, "01234567", "b8"), (16, "0123456789abcdef", "b16")]:
        fn = f"m4_rad_{tag}"
        def ref_b(val, b=base, al=alph):
            if val == 0: return "0"
            s = ""
            while val > 0:
                s = al[val % b] + s
                val //= b
            return s
        e42 = ref_b(42)
        out += mk_multi("m4_bytes", fn, "",
            f"Format `x: u64` in base {base} using digits `\"{alph}\"` (0 formats as `\"0\"`).",
            f"pub fn {fn}(x: u64) -> str {{",
            [
                f"    if x == 0 {{ return \"0\" }}\n    let tbl = \"{alph}\"\n    let rev: Vec<u8> = []\n    let v = x\n    while v > 0 {{\n        rev.push(tbl.byte(v % {base}))\n        v = v / {base}\n    }}\n    let out = std.bytes.Bytes.new()\n    let i = rev.len()\n    while i > 0 {{\n        i -= 1\n        out.push_byte(rev[i])\n    }}\n    out.to_str() catch {{ _ => \"\" }}",
                f"    if x == 0 {{ return \"0\" }}\n    let digits = \"{alph}\"\n    let tmp: Vec<u8> = []\n    let cur = x\n    while cur != 0 {{\n        tmp.push(digits.byte(cur % {base}))\n        cur /= {base}\n    }}\n    let ordered: Vec<u8> = []\n    for k in 0..tmp.len() {{\n        ordered.push(tmp[tmp.len() - 1 - k])\n    }}\n    std.text.from_utf8(ordered) catch {{ _ => \"\" }}",
                f"    if x == 0 {{ return \"0\" }}\n    let tbl = \"{alph}\"\n    let st: Vec<u8> = []\n    let n = x\n    while n > 0 {{\n        st.push(tbl.byte(n % {base}))\n        n = n / {base}\n    }}\n    let buf = std.bytes.Bytes.new()\n    while !st.is_empty() {{\n        buf.push_byte(st.pop() catch {{ _ => 0u8 }})\n    }}\n    buf.to_str() catch {{ _ => \"\" }}",
            ],
            f"assert({fn}(0u64) == \"0\")\nassert({fn}(42u64) == \"{e42}\")")

    # B. Multi-field byte formatters (dotted / colon / dash, 3 ASTs: Bytes, str+push_u64, interpolation!)
    for idx, (sep, tag) in enumerate([(".", "dot"), (":", "col"), ("-", "dsh")]):
        fn = f"m4_join4_{tag}"
        out += mk_multi("m4_bytes", fn, "",
            f"Format 4 unsigned bytes `(a, b, c, d)` separated by `'{sep}'` (e.g. `\"1{sep}2{sep}3{sep}4\"`).",
            f"pub fn {fn}(a: u8, b: u8, c: u8, d: u8) -> str {{",
            [
                f"    let out = std.bytes.Bytes.new()\n    out.push_u64(a.to_u64())\n    out.push_byte('{sep}')\n    out.push_u64(b.to_u64())\n    out.push_byte('{sep}')\n    out.push_u64(c.to_u64())\n    out.push_byte('{sep}')\n    out.push_u64(d.to_u64())\n    out.to_str() catch {{ _ => \"\" }}",
                f"    let s = \"\"\n    std.text.push_u64(mut s, a.to_u64())\n    s.push(\"{sep}\")\n    std.text.push_u64(mut s, b.to_u64())\n    s.push(\"{sep}\")\n    std.text.push_u64(mut s, c.to_u64())\n    s.push(\"{sep}\")\n    std.text.push_u64(mut s, d.to_u64())\n    s",
                f"    \"${{a.to_u64()}}{sep}${{b.to_u64()}}{sep}${{c.to_u64()}}{sep}${{d.to_u64()}}\"",
            ],
            f"assert({fn}(10u8, 0u8, 2u8, 255u8) == \"10{sep}0{sep}2{sep}255\")")

    # C. ASCII case flip & shift (3 ASTs: Bytes+for, Vec<u8>+from_utf8, while+Bytes!)
    out += mk_multi("m4_bytes", "m4_toggle_case", "",
        "Toggle ASCII letter case in `s` (`a-z` <-> `A-Z`), leaving non-letters unchanged.",
        "pub fn m4_toggle_case(s: str) -> str {",
        [
            "    let out = std.bytes.Bytes.new()\n    for i in 0..s.len() {\n        let b = s.byte(i)\n        if b >= 'a' && b <= 'z' { out.push_byte(b - 32) }\n        else if b >= 'A' && b <= 'Z' { out.push_byte(b + 32) }\n        else { out.push_byte(b) }\n    }\n    out.to_str() catch { _ => \"\" }",
            "    let buf: Vec<u8> = []\n    let idx: u64 = 0\n    while idx < s.len() {\n        let ch = s.byte(idx)\n        let mapped = if ch >= 'a' && ch <= 'z' { ch - 32 } else if ch >= 'A' && ch <= 'Z' { ch + 32 } else { ch }\n        buf.push(mapped)\n        idx += 1\n    }\n    std.text.from_utf8(buf) catch { _ => \"\" }",
            "    let out = std.bytes.Bytes.new()\n    for i in 0..s.len() {\n        let b = s.byte(i)\n        if b >= 'A' && b <= 'Z' {\n            out.push_byte(b + 32)\n        } else if b >= 'a' && b <= 'z' {\n            out.push_byte(b - 32)\n        } else {\n            out.push_byte(b)\n        }\n    }\n    out.to_str() catch { _ => \"\" }",
        ],
        'assert(m4_toggle_case("aB-9z") == "Ab-9Z")')

    # D. Stack depth & multi-delimiter matching (3 ASTs each!)
    out += mk_multi("m4_parse", "m4_delim_ok", "",
        "Return true iff `()`, `[]`, `{}` delimiters in `s` are balanced using a `Vec<u8>` stack.",
        "pub fn m4_delim_ok(s: str) -> bool {",
        [
            "    let st: Vec<u8> = []\n    for i in 0..s.len() {\n        let b = s.byte(i)\n        if b == '(' { st.push(')') }\n        else if b == '[' { st.push(']') }\n        else if b == '{' { st.push('}') }\n        else if b == ')' || b == ']' || b == '}' {\n            if (st.pop() catch { _ => 0u8 }) != b { return false }\n        }\n    }\n    st.is_empty()",
            "    let stack: Vec<u8> = []\n    let idx: u64 = 0\n    while idx < s.len() {\n        let c = s.byte(idx)\n        match c {\n            '(' => { stack.push(')') }\n            '[' => { stack.push(']') }\n            '{' => { stack.push('}') }\n            ')' => { if (stack.pop() catch { _ => 0u8 }) != ')' { return false } }\n            ']' => { if (stack.pop() catch { _ => 0u8 }) != ']' { return false } }\n            '}' => { if (stack.pop() catch { _ => 0u8 }) != '}' { return false } }\n            _ => {}\n        }\n        idx += 1\n    }\n    stack.len() == 0",
            "    let opens: Vec<u8> = []\n    for i in 0..s.len() {\n        let b = s.byte(i)\n        if b == '(' || b == '[' || b == '{' {\n            opens.push(b)\n        } else if b == ')' || b == ']' || b == '}' {\n            let top = opens.pop() catch { _ => 0u8 }\n            let ok = (top == '(' && b == ')') || (top == '[' && b == ']') || (top == '{' && b == '}')\n            if !ok { return false }\n        }\n    }\n    opens.is_empty()",
        ],
        'assert(m4_delim_ok("([{}])()"))\nassert(!m4_delim_ok("([)]"))')

    # E. Parametric bit packing (3 splits x 3 ASTs: temps vs inline expression vs shift-mask!)
    for w1, w2, w3 in [(5, 6, 5), (4, 6, 6), (6, 5, 5), (3, 5, 8)]:
        s1, s2, s3 = 8 - w1, 8 - w2, 8 - w3
        sh1, sh2 = w2 + w3, w3
        m1, m2, m3 = (1 << w1) - 1, (1 << w2) - 1, (1 << w3) - 1
        fn = f"m4_bp_{w1}_{w2}_{w3}"
        out += mk_multi("m4_bit", fn, "",
            f"Pack top {w1} bits of `a`, top {w2} bits of `b`, and top {w3} bits of `c` into a `u16`: `(a{w1} << {sh1}) | (b{w2} << {sh2}) | c{w3}`.",
            f"pub fn {fn}(a: u8, b: u8, c: u8) -> u16 {{",
            [
                f"    let f1 = (a >> {s1}).to_u16()\n    let f2 = (b >> {s2}).to_u16()\n    let f3 = (c >> {s3}).to_u16()\n    (f1 << {sh1}) | (f2 << {sh2}) | f3",
                f"    ((a >> {s1}).to_u16() << {sh1}) | ((b >> {s2}).to_u16() << {sh2}) | (c >> {s3}).to_u16()",
                f"    let p1 = ((a.to_u16() >> {s1}) & {m1}) << {sh1}\n    let p2 = ((b.to_u16() >> {s2}) & {m2}) << {sh2}\n    let p3 = (c.to_u16() >> {s3}) & {m3}\n    p1 | p2 | p3",
            ],
            f"assert({fn}(255u8, 255u8, 255u8) == 0xffffu16)\nassert({fn}(255u8, 0u8, 0u8) == {(m1 << sh1)}u16)\nassert({fn}(0u8, 255u8, 0u8) == {(m2 << sh2)}u16)\nassert({fn}(0u8, 0u8, 255u8) == {m3}u16)")

    # F. Helper composition (3 domains x 3 ASTs: for, while, functional loop!)
    ch = [
        ("ItemM", "qty", "cost", "flag", "item_net", "let s = p.qty * p.cost\n    if p.flag { s + (s / 10) } else { s }"),
        ("RowM", "n", "unit", "vip", "row_amt", "let s = p.n * p.unit\n    if p.vip { s + 15 } else { s }"),
        ("JobM", "hrs", "rate", "ot", "job_pay", "let s = p.hrs * p.rate\n    if p.ot { s * 2 } else { s }"),
    ]
    for idx, (st, f1, f2, fb, hfn, hbody) in enumerate(ch):
        pre = (
            f"pub struct {st} {{\n    pub {f1}: u64\n    pub {f2}: u64\n    pub {fb}: bool\n}}\n\n"
            f"pub fn {hfn}(p: {st}) -> u64 {{\n    {hbody}\n}}\n\n"
        )
        fn = f"m4_comp_{idx}"
        out += mk_multi("m4_comp", fn, pre,
            f"Return the total of `{hfn}(x)` across all elements of `xs` using `{hfn}`.",
            f"pub fn {fn}(xs: [{st}]) -> u64 {{",
            [
                f"    let acc: u64 = 0\n    for i in 0..xs.len() {{ acc += {hfn}(xs[i]) }}\n    acc",
                f"    let idx: u64 = 0\n    let sum: u64 = 0\n    while idx < xs.len() {{\n        sum += {hfn}(xs[idx])\n        idx += 1\n    }}\n    sum",
                f"    loop (k: u64 = 0, total: u64 = 0) {{\n        if k >= xs.len() {{ break total }}\n        continue(k + 1, total + {hfn}(xs[k]))\n    }}",
            ],
            f"assert({fn}([{st} {{ {f1}: 2, {f2}: 50, {fb}: true }}, {st} {{ {f1}: 1, {f2}: 10, {fb}: false }}]) > 100u64)")
    return out


def verify_all_styles(eps):
    """Verify all 3 AST styles compile & pass `blood test --engine vm` (batched by style index!)."""
    # Group by (pre, style) so function names don't collide inside one Blood file
    groups = {}
    for e in eps:
        groups.setdefault((e["pre"], e["style"]), []).append(e)

    def check_grp(item):
        (pre, st), grp = item
        parts = [HDR, pre]
        for idx, e in enumerate(grp):
            parts.append(f"/// {e['doc']}\n{e['sig']}\n{e['body']}\n\n")
            tlines = "\n".join("    " + l for l in e["tests"].splitlines())
            parts.append(f'test "t_{idx}_{e["name"]}" {{\n{tlines}\n}}\n\n')
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / "package.blood").write_text('Package {\n    name: "sandbox"\n    version: "0.1.0"\n}\n')
            (tdp / "lib.blood").write_text("".join(parts))
            r = subprocess.run(["blood", "test", "--engine", "vm", "--timeout", "4", "--format=compact"],
                               cwd=tdp, capture_output=True, text=True)
            if r.returncode == 0:
                return (grp, [])
            ok_g, fail_g = [], []
            for e in grp:
                tlines = "\n".join("    " + l for l in e["tests"].splitlines())
                (tdp / "lib.blood").write_text(e["full"] + f'\ntest "t_{e["name"]}" {{\n{tlines}\n}}\n')
                r2 = subprocess.run(["blood", "test", "--engine", "vm", "--timeout", "3", "--format=compact"],
                                    cwd=tdp, capture_output=True, text=True)
                if r2.returncode == 0:
                    ok_g.append(e)
                else:
                    fail_g.append((e["name"], (r2.stdout + r2.stderr).strip()[:240]))
            return (ok_g, fail_g)

    ok_all, fail_all = [], []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for ok_g, fail_g in ex.map(check_grp, list(groups.items())):
            ok_all.extend(ok_g)
            fail_all.extend(fail_g)
    return ok_all, fail_all


def main():
    rng = random.Random(SEED)
    eps = gen_m1_structs() + gen_m2_enums_fsms() + gen_m3_maps_sets() + gen_m4_bytes_parsers_bits()
    for e in eps:
        blen = len(e["full"].encode())
        if blen > MAX_EP_BYTES:
            raise RuntimeError(f"EP TOO LONG ({blen} > {MAX_EP_BYTES}): {e['name']}")
        for fn in FORBIDDEN:
            if re.search(rf"\b{re.escape(fn)}\b", e["full"]):
                raise RuntimeError(f"LEAK DETECTED: {fn!r} in {e['name']}")

    prompts = len(set(e["prompt"] for e in eps))
    print(f"Generated {len(eps)} Multi-AST episodes ({prompts} unique prompts x 3 AST styles). Verifying with blood test --engine vm...")
    ok_eps, fails = verify_all_styles(eps)
    print(f"Multi-AST verification: {len(ok_eps)}/{len(eps)} PASSED!")
    for nm, msg in fails[:12]:
        print(f"  FAIL {nm}: {msg}")
    if fails:
        sys.exit(1)

    out_dir = MICRO / "runs/v16"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "v16_multi_ast_eps.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ok_eps))
    pure_p = MICRO / "data/blood_v16_multi_ast_pure.bin"
    pure_p.write_bytes(b"".join(e["full"].encode() + b"\0" for e in ok_eps))

    # Build V16 Multi-AST SFT mix (combines 3-AST multi-style + V15.2 parametric + V15 repairs + V11-V14 + Coder-v3)
    def load_bin(p):
        return [x for x in p.read_bytes().split(b"\0") if x]

    v16_ma = load_bin(pure_p)
    v15_2 = load_bin(MICRO / "data/blood_v15_2_param_pure.bin")
    v15_1 = [b for b in load_bin(MICRO / "data/blood_v15_rich_pure.bin")
             if not any(re.search(rf"\b{re.escape(fn)}\b", b.decode("utf-8", "ignore")) for fn in FORBIDDEN)]
    v15_rep = [b for b in load_bin(MICRO / "data/blood_v15_repairs.bin")
               if not any(re.search(rf"\b{re.escape(fn)}\b", b.decode("utf-8", "ignore")) for fn in FORBIDDEN)]
    v14_p = load_bin(MICRO / "data/blood_v14_pure.bin")
    v132_p = load_bin(MICRO / "data/blood_v13_2_grok_pure.bin")
    v11_f = load_bin(MICRO / "data/blood_spec_ground_v11.bin")
    coder_v3 = load_bin(MICRO / "data/blood_coder_v3_tr.bin")
    rng.shuffle(v15_rep)
    rng.shuffle(coder_v3)

    mix = (
        v16_ma * 10         # ~1,650 multi-AST 3-implementation-per-prompt episodes!
        + v15_2 * 4         # 1,688 V15.2 parametric episodes
        + v15_1 * 2         # ~450 V15.1 rich-Blood episodes
        + v15_rep[:1600]    # 1,600 unique KV repair trajectories
        + v14_p * 5         # ~990 V14 anchors
        + v132_p * 2        # ~1,264 V13.2 anchors
        + v11_f * 2         # 624 V11 formula anchors
        + coder_v3[:2200]   # 2,200 Coder-v3 anchors
    )
    rng.shuffle(mix)
    blob = b"".join(x + b"\0" for x in mix)
    mix_p = MICRO / "data/blood_v16_multi_ast_mix.bin"
    mix_p.write_bytes(blob)
    sha = hashlib.sha256(blob).hexdigest()[:12]
    print(f"Wrote {mix_p.relative_to(MICRO)}: {len(mix)} eps ({len(set(mix))} unique), "
          f"{len(blob):,} bytes, sha={sha}")


if __name__ == "__main__":
    main()
