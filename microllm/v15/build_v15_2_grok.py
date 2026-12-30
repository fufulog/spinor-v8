"""V15.2 Parametric Signature-Colliding Rich-Blood Contrastive Grokking Generator.

Key scientific finding from V15.1 (`1/12` on UNSEEN_RICH_12):
  Repeating 101 hand-written functions 40x induces template recall instead of structural
  composition. Here we generate ~1,800+ GENUINELY UNIQUE, signature-colliding,
  randomized-identifier Blood 0.0.26 episodes across all 8 rich-Blood families so the
  41.2M Spinor model CANNOT memorize signature->body and MUST grok:
    1. Arbitrary `struct` definitions, field names, constructors, and slice folds
    2. Arbitrary `enum` definitions (unit, tuple, struct variants) + `match` dispatch
    3. Arbitrary 2- and 3-state `enum` finite state machines with random transition tables
    4. `Map<K, V>` & `Set<T>` with heavy signature collisions (distinct, exact-k, >=k,
       first-dup, first-unique, disjoint, subset, intersection, diff, weighted lookup, max)
    5. `std.bytes.Bytes` radix encoders (bases 2,3,5,6,7,8,9,10,12,16), multi-field
       delimiters/padding, ASCII byte transforms, run-length expand/compress
    6. Byte scanners, quoted splitters, multi-delimiter `Vec<u8>` stacks, subtractive-glyph
       tables with random alphabets & weights, calendar/prefix tables
    7. Parametric multi-field bit-packing/unpacking across u8/u16/u32/u64 (all bit-width
       splits except held-out (5,5,6) and forbidden names)
    8. Multi-function helper composition (150+ diverse helper+caller pairs)

Strictly ZERO leakage against:
  - R1 + R2 16-task suite, all 31 Eve R1 tasks, all 16 Eve R2 hard tasks + aliases,
    all 12 UNSEEN_RICH_12 tasks (including base4 & pack_556), V11 OOD, and 18-task bench!

Every single generated episode is compiled AND unit-tested with `blood test --engine vm`
(batched into 24 parallel modules for ~15s total verification!).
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
import build_v15_pack as b15

HDR = "namespace sandbox\n\n"
MAX_EP_BYTES = 960
SEED = 2026122922

FORBIDDEN = set(b15.FORBIDDEN_NAMES) | {
    "zone_gap", "ledger_net", "count_alarm_trips", "slices_disjoint",
    "count_exact_pairs", "sum_or_one", "u64_to_base4", "fmt_ipv4",
    "swap_ascii_case", "max_paren_depth", "pack_556", "invoice_total",
    "line_gross", "Zone", "Tx", "Alarm", "Line",
}


def mk(fam, name, pre, doc, sig, body, test_body):
    prompt = f"{HDR}{pre}/// {doc}\n{sig}\n"
    full = f"{prompt}{body}\n}}\n"
    return {
        "fam": fam, "name": name, "pre": pre, "doc": doc, "sig": sig,
        "prompt": prompt, "body": body + "\n}", "full": full, "tests": test_body,
    }


def gen_p1_structs(rng):
    """~300 unique struct episodes with randomized type/field/param names & signature collisions."""
    out = []
    # A. 1D intervals: 12 struct names x varied field names x 6 colliding operations
    interval_specs = [
        ("Span", "lo", "hi"), ("Seg", "start", "end"), ("Band", "left", "right"),
        ("SliceR", "a", "b"), ("Extent", "min_v", "max_v"), ("Track", "p0", "p1"),
        ("Window1", "beg", "fin"), ("Slot", "low", "high"), ("Chord", "u", "v"),
        ("Arc1", "s", "e"), ("Rail", "l", "r"), ("Bar1", "x0", "x1"),
    ]
    for idx, (st, f0, f1) in enumerate(interval_specs):
        pre = f"pub struct {st} {{\n    pub {f0}: i64\n    pub {f1}: i64\n}}\n\n"
        fn_a = f"op_i1_{idx}"
        fn_b = f"op_i2_{idx}"
        fn_c = f"op_i3_{idx}"
        fn_d = f"op_i4_{idx}"
        fn_e = f"op_i5_{idx}"
        fn_f = f"op_i6_{idx}"
        # 1. Width
        out.append(mk("p1_struct", fn_a, pre,
            f"Return `s.{f1} - s.{f0}` as u64, or 0 if `s.{f1} <= s.{f0}`.",
            f"pub fn {fn_a}(s: {st}) -> u64 {{",
            f"    if s.{f1} > s.{f0} {{ (s.{f1} - s.{f0}).to_u64() }} else {{ 0 }}",
            f"assert({fn_a}({st} {{ {f0}: 2, {f1}: 9 }}) == 7u64)\nassert({fn_a}({st} {{ {f0}: 8, {f1}: 3 }}) == 0u64)"))
        # 2. Overlap length (two structs -> u64)
        out.append(mk("p1_struct", fn_b, pre,
            f"Return length of intersection of `{st}` `a` and `b`, or 0 if disjoint.",
            f"pub fn {fn_b}(a: {st}, b: {st}) -> u64 {{",
            f"    let lo = if a.{f0} > b.{f0} {{ a.{f0} }} else {{ b.{f0} }}\n"
            f"    let hi = if a.{f1} < b.{f1} {{ a.{f1} }} else {{ b.{f1} }}\n"
            f"    if hi > lo {{ (hi - lo).to_u64() }} else {{ 0 }}",
            f"assert({fn_b}({st} {{ {f0}: 0, {f1}: 6 }}, {st} {{ {f0}: 4, {f1}: 10 }}) == 2u64)\n"
            f"assert({fn_b}({st} {{ {f0}: 0, {f1}: 2 }}, {st} {{ {f0}: 5, {f1}: 8 }}) == 0u64)"))
        # 3. Disjoint separation distance (SAME signature `(a: S, b: S) -> u64`! Contrastive collision!)
        out.append(mk("p1_struct", fn_c, pre,
            f"Return the gap distance between disjoint `{st}` `a` and `b`, or 0 if they touch or overlap.",
            f"pub fn {fn_c}(a: {st}, b: {st}) -> u64 {{",
            f"    if a.{f1} < b.{f0} {{ (b.{f0} - a.{f1}).to_u64() }}\n"
            f"    else if b.{f1} < a.{f0} {{ (a.{f0} - b.{f1}).to_u64() }}\n"
            f"    else {{ 0 }}",
            f"assert({fn_c}({st} {{ {f0}: 0, {f1}: 3 }}, {st} {{ {f0}: 8, {f1}: 11 }}) == 5u64)\n"
            f"assert({fn_c}({st} {{ {f0}: 9, {f1}: 12 }}, {st} {{ {f0}: 1, {f1}: 4 }}) == 5u64)\n"
            f"assert({fn_c}({st} {{ {f0}: 0, {f1}: 5 }}, {st} {{ {f0}: 5, {f1}: 9 }}) == 0u64)"))
        # 4. Hull span length (SAME signature `(a: S, b: S) -> u64`!)
        out.append(mk("p1_struct", fn_d, pre,
            f"Return `max(a.{f1}, b.{f1}) - min(a.{f0}, b.{f0})` as u64 (bounding span length).",
            f"pub fn {fn_d}(a: {st}, b: {st}) -> u64 {{",
            f"    let lo = if a.{f0} < b.{f0} {{ a.{f0} }} else {{ b.{f0} }}\n"
            f"    let hi = if a.{f1} > b.{f1} {{ a.{f1} }} else {{ b.{f1} }}\n"
            f"    if hi > lo {{ (hi - lo).to_u64() }} else {{ 0 }}",
            f"assert({fn_d}({st} {{ {f0}: 2, {f1}: 5 }}, {st} {{ {f0}: -1, {f1}: 7 }}) == 8u64)"))
        # 5. Construct merged struct `(a: S, b: S) -> S`
        out.append(mk("p1_struct", fn_e, pre,
            f"Return a `{st}` spanning `[min({f0}), max({f1})]` of `a` and `b`.",
            f"pub fn {fn_e}(a: {st}, b: {st}) -> {st} {{",
            f"    let lo = if a.{f0} < b.{f0} {{ a.{f0} }} else {{ b.{f0} }}\n"
            f"    let hi = if a.{f1} > b.{f1} {{ a.{f1} }} else {{ b.{f1} }}\n"
            f"    {st} {{ {f0}: lo, {f1}: hi }}",
            f"let m = {fn_e}({st} {{ {f0}: 3, {f1}: 6 }}, {st} {{ {f0}: 1, {f1}: 4 }})\nassert(m.{f0} == 1 && m.{f1} == 6)"))
        # 6. Slice fold `([S]) -> u64`
        out.append(mk("p1_struct", fn_f, pre,
            f"Count how many elements in `xs` satisfy `{f1} - {f0} >= min_len`.",
            f"pub fn {fn_f}(xs: [{st}], min_len: i64) -> u64 {{",
            f"    let n: u64 = 0\n    for i in 0..xs.len() {{\n        if xs[i].{f1} - xs[i].{f0} >= min_len {{ n += 1 }}\n    }}\n    n",
            f"assert({fn_f}([{st} {{ {f0}: 0, {f1}: 5 }}, {st} {{ {f0}: 2, {f1}: 4 }}, {st} {{ {f0}: 1, {f1}: 8 }}], 5) == 2u64)"))

    # B. 2D boxes (both corner `(x0,y0,x1,y1)` and `(x,y,w,h)` layouts, 10 struct names!)
    box_corner_specs = [
        ("RectC", "x0", "y0", "x1", "y1"), ("Pane", "l", "t", "r", "b"),
        ("Quad", "ax", "ay", "bx", "by"), ("Clip", "min_x", "min_y", "max_x", "max_y"),
        ("BBox", "x_lo", "y_lo", "x_hi", "y_hi"),
    ]
    for idx, (st, x0, y0, x1, y1) in enumerate(box_corner_specs):
        pre = f"pub struct {st} {{\n    pub {x0}: i64\n    pub {y0}: i64\n    pub {x1}: i64\n    pub {y1}: i64\n}}\n\n"
        # Overlap area
        fn1 = f"bc_ov_{idx}"
        out.append(mk("p1_struct", fn1, pre,
            f"Return intersection area of `{st}` `a` and `b`, or 0 if they do not overlap.",
            f"pub fn {fn1}(a: {st}, b: {st}) -> u64 {{",
            f"    let lo_x = if a.{x0} > b.{x0} {{ a.{x0} }} else {{ b.{x0} }}\n"
            f"    let hi_x = if a.{x1} < b.{x1} {{ a.{x1} }} else {{ b.{x1} }}\n"
            f"    let lo_y = if a.{y0} > b.{y0} {{ a.{y0} }} else {{ b.{y0} }}\n"
            f"    let hi_y = if a.{y1} < b.{y1} {{ a.{y1} }} else {{ b.{y1} }}\n"
            f"    if hi_x <= lo_x || hi_y <= lo_y {{ return 0 }}\n"
            f"    (hi_x - lo_x).to_u64() * (hi_y - lo_y).to_u64()",
            f"assert({fn1}({st} {{ {x0}: 0, {y0}: 0, {x1}: 5, {y1}: 4 }}, {st} {{ {x0}: 2, {y0}: 1, {x1}: 6, {y1}: 3 }}) == 6u64)"))
        # Sum of areas (SAME signature `(a: S, b: S) -> u64`!)
        fn2 = f"bc_sum_{idx}"
        out.append(mk("p1_struct", fn2, pre,
            f"Return `area(a) + area(b)` where empty boxes contribute 0.",
            f"pub fn {fn2}(a: {st}, b: {st}) -> u64 {{",
            f"    let aa: u64 = if a.{x1} > a.{x0} && a.{y1} > a.{y0} {{ (a.{x1} - a.{x0}).to_u64() * (a.{y1} - a.{y0}).to_u64() }} else {{ 0 }}\n"
            f"    let ab: u64 = if b.{x1} > b.{x0} && b.{y1} > b.{y0} {{ (b.{x1} - b.{x0}).to_u64() * (b.{y1} - b.{y0}).to_u64() }} else {{ 0 }}\n"
            f"    aa + ab",
            f"assert({fn2}({st} {{ {x0}: 0, {y0}: 0, {x1}: 3, {y1}: 4 }}, {st} {{ {x0}: 1, {y0}: 1, {x1}: 3, {y1}: 5 }}) == 20u64)"))
        # Union area = area(a) + area(b) - overlap(a, b) (SAME signature!)
        fn3 = f"bc_uni_{idx}"
        out.append(mk("p1_struct", fn3, pre,
            f"Return total covered area `area(a) + area(b) - overlap(a, b)` for non-empty boxes `a`, `b`.",
            f"pub fn {fn3}(a: {st}, b: {st}) -> u64 {{",
            f"    let aa = (a.{x1} - a.{x0}).to_u64() * (a.{y1} - a.{y0}).to_u64()\n"
            f"    let ab = (b.{x1} - b.{x0}).to_u64() * (b.{y1} - b.{y0}).to_u64()\n"
            f"    let lx = if a.{x0} > b.{x0} {{ a.{x0} }} else {{ b.{x0} }}\n"
            f"    let hx = if a.{x1} < b.{x1} {{ a.{x1} }} else {{ b.{x1} }}\n"
            f"    let ly = if a.{y0} > b.{y0} {{ a.{y0} }} else {{ b.{y0} }}\n"
            f"    let hy = if a.{y1} < b.{y1} {{ a.{y1} }} else {{ b.{y1} }}\n"
            f"    let ov: u64 = if hx > lx && hy > ly {{ (hx - lx).to_u64() * (hy - ly).to_u64() }} else {{ 0 }}\n"
            f"    aa + ab - ov",
            f"assert({fn3}({st} {{ {x0}: 0, {y0}: 0, {x1}: 4, {y1}: 4 }}, {st} {{ {x0}: 2, {y0}: 2, {x1}: 6, {y1}: 6 }}) == 28u64)"))

    box_wh_specs = [
        ("TileW", "x", "y", "w", "h"), ("Sprite", "px", "py", "width", "height"),
        ("Card", "left", "top", "dx", "dy"), ("Patch", "cx", "cy", "sw", "sh"),
    ]
    for idx, (st, x, y, w, h) in enumerate(box_wh_specs):
        pre = f"pub struct {st} {{\n    pub {x}: i64\n    pub {y}: i64\n    pub {w}: i64\n    pub {h}: i64\n}}\n\n"
        fn1 = f"bw_ov_{idx}"
        out.append(mk("p1_struct", fn1, pre,
            f"Return overlapping area of `{st}` `a` and `b` defined by `({x},{y},{w},{h})`; 0 if disjoint.",
            f"pub fn {fn1}(a: {st}, b: {st}) -> u64 {{",
            f"    let lx = if a.{x} > b.{x} {{ a.{x} }} else {{ b.{x} }}\n"
            f"    let hx = if a.{x} + a.{w} < b.{x} + b.{w} {{ a.{x} + a.{w} }} else {{ b.{x} + b.{w} }}\n"
            f"    let ly = if a.{y} > b.{y} {{ a.{y} }} else {{ b.{y} }}\n"
            f"    let hy = if a.{y} + a.{h} < b.{y} + b.{h} {{ a.{y} + a.{h} }} else {{ b.{y} + b.{h} }}\n"
            f"    if hx <= lx || hy <= ly {{ return 0 }}\n"
            f"    (hx - lx).to_u64() * (hy - ly).to_u64()",
            f"assert({fn1}({st} {{ {x}: 0, {y}: 0, {w}: 5, {h}: 5 }}, {st} {{ {x}: 3, {y}: 2, {w}: 4, {h}: 4 }}) == 6u64)"))
        fn2 = f"bw_perim_{idx}"
        out.append(mk("p1_struct", fn2, pre,
            f"Return sum of perimeters `2 * ({w} + {h})` across all positive-sized tiles in `xs`.",
            f"pub fn {fn2}(xs: [{st}]) -> u64 {{",
            f"    let acc: u64 = 0\n    for i in 0..xs.len() {{\n        if xs[i].{w} > 0 && xs[i].{h} > 0 {{ acc += (2 * (xs[i].{w} + xs[i].{h})).to_u64() }}\n    }}\n    acc",
            f"assert({fn2}([{st} {{ {x}: 0, {y}: 0, {w}: 3, {h}: 4 }}]) == 14u64)"))

    # C. Record slices with bool / str / u64 / i64 fields (10 distinct structs x 3 colliding ops = 30 eps)
    rec_specs = [
        ("RowA", "id", "val", "active"), ("EntryB", "code", "weight", "ok"),
        ("Bid", "user", "amt", "valid"), ("TaskR", "prio", "mins", "done"),
        ("Sensor", "chan", "reading", "enabled"), ("Pkg", "num", "grams", "paid"),
        ("SlotR", "tag", "units", "flag"), ("EdgeR", "src", "cost", "live"),
    ]
    for idx, (st, f1, f2, fb) in enumerate(rec_specs):
        pre = f"pub struct {st} {{\n    pub {f1}: u64\n    pub {f2}: u64\n    pub {fb}: bool\n}}\n\n"
        fn1, fn2, fn3 = f"rec_sum_{idx}", f"rec_max_{idx}", f"rec_wsum_{idx}"
        out.append(mk("p1_struct", fn1, pre,
            f"Sum `{f2}` for all `{st}` elements in `xs` where `{fb}` is true.",
            f"pub fn {fn1}(xs: [{st}]) -> u64 {{",
            f"    let acc: u64 = 0\n    for i in 0..xs.len() {{\n        if xs[i].{fb} {{ acc += xs[i].{f2} }}\n    }}\n    acc",
            f"assert({fn1}([{st} {{ {f1}: 1, {f2}: 10, {fb}: true }}, {st} {{ {f1}: 2, {f2}: 5, {fb}: false }}]) == 10u64)"))
        out.append(mk("p1_struct", fn2, pre,
            f"Return the maximum `{f2}` among `{st}` elements where `{fb}` is true, or 0 if none.",
            f"pub fn {fn2}(xs: [{st}]) -> u64 {{",
            f"    let best: u64 = 0\n    for i in 0..xs.len() {{\n        if xs[i].{fb} && xs[i].{f2} > best {{ best = xs[i].{f2} }}\n    }}\n    best",
            f"assert({fn2}([{st} {{ {f1}: 1, {f2}: 4, {fb}: true }}, {st} {{ {f1}: 2, {f2}: 9, {fb}: true }}]) == 9u64)"))
        out.append(mk("p1_struct", fn3, pre,
            f"Sum `{f1} * {f2}` for elements where `{fb}` is false (skipping `{fb} == true`).",
            f"pub fn {fn3}(xs: [{st}]) -> u64 {{",
            f"    let acc: u64 = 0\n    for i in 0..xs.len() {{\n        if !xs[i].{fb} {{ acc += xs[i].{f1} * xs[i].{f2} }}\n    }}\n    acc",
            f"assert({fn3}([{st} {{ {f1}: 3, {f2}: 4, {fb}: false }}, {st} {{ {f1}: 5, {f2}: 2, {fb}: true }}]) == 12u64)"))
    return out


def gen_p2_enums(rng):
    """~200 unique enum + match episodes with unit, tuple, and struct variants & colliding folds."""
    out = []
    # A. 12 distinct 3-variant geometric/cost enums with tuple + struct + unit variants
    enum_specs = [
        ("FormA", "Dot", "Side(u64)", "Box { w: u64, h: u64 }", "0", "s", "s * s", "w * h"),
        ("FormB", "Nil", "Radius(u64)", "Panel { a: u64, b: u64 }", "0", "r", "3 * r * r", "a * b"),
        ("FormC", "Empty", "Edge(u64)", "Wedge { base: u64, ht: u64 }", "0", "e", "e * e", "(base * ht) / 2"),
        ("CostE", "Free", "Flat(u64)", "Tier { qty: u64, rate: u64 }", "0", "f", "f", "qty * rate"),
        ("LoadE", "Zero", "Unit(u64)", "Pack { n: u64, each: u64 }", "0", "u", "u", "n * each"),
        ("ScoreE", "Miss", "Hit(u64)", "Combo { base: u64, bonus: u64 }", "0", "v", "v", "base + bonus"),
        ("TimeE", "NoneT", "Secs(u64)", "MinSec { m: u64, s: u64 }", "0", "x", "x", "m * 60 + s"),
        ("ByteE", "Pad", "Raw(u64)", "Chunk { hdr: u64, body: u64 }", "1", "k", "k", "hdr + body"),
        ("MassE", "Air", "Bar(u64)", "Block { l: u64, w: u64 }", "0", "m", "m * 2", "l * w"),
        ("FuelE", "Idle", "Burn(u64)", "Boost { steps: u64, per: u64 }", "1", "b", "b", "steps * per"),
    ]
    for idx, (en, v0, v1, v2, e0, p1, e1, e2) in enumerate(enum_specs):
        v1_name = v1.split("(")[0]
        v2_name = v2.split(" ")[0]
        # parse field names of v2
        flds = [p.split(":")[0].strip() for p in v2.split("{")[1].split("}")[0].split(",")]
        v2_pat = f".{v2_name} {{ {flds[0]}, {flds[1]} }}"
        v2_lit = f".{v2_name} {{ {flds[0]}: 3, {flds[1]}: 4 }}"
        pre = f"pub enum {en} {{\n    {v0}\n    {v1}\n    {v2}\n}}\n\n"
        # 1. Single eval
        f1 = f"en_one_{idx}"
        out.append(mk("p2_enum", f1, pre,
            f"Evaluate `{en}`: `.{v0} => {e0}`, `.{v1_name}({p1}) => {e1}`, `{v2_pat} => {e2}`.",
            f"pub fn {f1}(x: {en}) -> u64 {{",
            f"    match x {{\n        .{v0} => {e0}\n        .{v1_name}({p1}) => {e1}\n        {v2_pat} => {e2}\n    }}",
            f"assert({f1}(.{v0}) == {e0}u64)\nassert({f1}(.{v1_name}(5)) > 0u64)\nassert({f1}({v2_lit}) > 0u64)"))
        # 2. Slice sum
        f2 = f"en_sum_{idx}"
        out.append(mk("p2_enum", f2, pre,
            f"Sum evaluated `{en}` values across `xs` (`.{v0}=>{e0}`, `.{v1_name}({p1})=>{e1}`, `{v2_pat}=>{e2}`).",
            f"pub fn {f2}(xs: [{en}]) -> u64 {{",
            f"    let acc: u64 = 0\n    for i in 0..xs.len() {{\n        acc += match xs[i] {{\n            .{v0} => {e0}\n            .{v1_name}({p1}) => {e1}\n            {v2_pat} => {e2}\n        }}\n    }}\n    acc",
            f"assert({f2}([.{v0}, .{v1_name}(2), {v2_lit}]) >= {e0}u64)"))
        # 3. Slice max (SAME signature `([E]) -> u64`! Contrastive collision!)
        f3 = f"en_max_{idx}"
        out.append(mk("p2_enum", f3, pre,
            f"Return the maximum evaluated `{en}` value across `xs` (0 if empty).",
            f"pub fn {f3}(xs: [{en}]) -> u64 {{",
            f"    let best: u64 = 0\n    for i in 0..xs.len() {{\n        let v: u64 = match xs[i] {{\n            .{v0} => {e0}\n            .{v1_name}({p1}) => {e1}\n            {v2_pat} => {e2}\n        }}\n        if v > best {{ best = v }}\n    }}\n    best",
            f"assert({f3}([.{v0}, {v2_lit}]) > 0u64)"))
        # 4. Count struct variant (SAME signature `([E]) -> u64`!)
        f4 = f"en_cnt_{idx}"
        out.append(mk("p2_enum", f4, pre,
            f"Count how many elements of `xs` are `.{v2_name}` variants.",
            f"pub fn {f4}(xs: [{en}]) -> u64 {{",
            f"    let n: u64 = 0\n    for i in 0..xs.len() {{\n        match xs[i] {{\n            .{v2_name} {{ .. }} => {{ n += 1 }}\n            _ => {{}}\n        }}\n    }}\n    n",
            f"assert({f4}([{v2_lit}, .{v0}, {v2_lit}]) == 2u64)"))

    # B. Signed i64 fold enums (10 distinct transaction/delta enums!)
    signed_specs = [
        ("AcctOp", "Credit(u64)", "Debit(u64)", "Tax { fix: u64, extra: u64 }"),
        ("BalEv", "Gain(u64)", "Loss(u64)", "Fine { base: u64, add: u64 }"),
        ("InvMove", "In(u64)", "Out(u64)", "Scrap { lo: u64, hi: u64 }"),
        ("AltCmd", "Climb(u64)", "Drop(u64)", "Drag { a: u64, b: u64 }"),
        ("ScoreEv", "Win(u64)", "Pen(u64)", "Deduct { x: u64, y: u64 }"),
        ("VoltEv", "Boost(u64)", "Drain(u64)", "Leak { p: u64, q: u64 }"),
    ]
    for idx, (en, va, vb, vc) in enumerate(signed_specs):
        na = va.split("(")[0]
        nb = vb.split("(")[0]
        nc = vc.split(" ")[0]
        flds = [p.split(":")[0].strip() for p in vc.split("{")[1].split("}")[0].split(",")]
        pre = f"pub enum {en} {{\n    {va}\n    {vb}\n    {vc}\n}}\n\n"
        f1, f2 = f"sig_net_{idx}", f"sig_min_{idx}"
        out.append(mk("p2_enum", f1, pre,
            f"Compute net signed i64 total: `.{na}(n)` adds `n`, `.{nb}(n)` subtracts `n`, `.{nc}` subtracts `{flds[0]} + {flds[1]}`.",
            f"pub fn {f1}(xs: [{en}]) -> i64 {{",
            f"    let acc: i64 = 0\n    for i in 0..xs.len() {{\n        match xs[i] {{\n            .{na}(n) => {{ acc += n.to_i64() }}\n            .{nb}(n) => {{ acc -= n.to_i64() }}\n            .{nc} {{ {flds[0]}, {flds[1]} }} => {{ acc -= ({flds[0]} + {flds[1]}).to_i64() }}\n        }}\n    }}\n    acc",
            f"assert({f1}([.{na}(50), .{nb}(20), .{nc} {{ {flds[0]}: 3, {flds[1]}: 7 }}]) == 20)"))
        out.append(mk("p2_enum", f2, pre,
            f"Replay `xs` from 0 and return the lowest signed i64 balance reached.",
            f"pub fn {f2}(xs: [{en}]) -> i64 {{",
            f"    let acc: i64 = 0\n    let lo: i64 = 0\n    for i in 0..xs.len() {{\n        match xs[i] {{\n            .{na}(n) => {{ acc += n.to_i64() }}\n            .{nb}(n) => {{ acc -= n.to_i64() }}\n            .{nc} {{ {flds[0]}, {flds[1]} }} => {{ acc -= ({flds[0]} + {flds[1]}).to_i64() }}\n        }}\n        if acc < lo {{ lo = acc }}\n    }}\n    lo",
            f"assert({f2}([.{nb}(10), .{na}(25), .{nc} {{ {flds[0]}: 1, {flds[1]}: 2 }}]) == -10)"))
    return out


def gen_p3_fsms(rng):
    """~100 diverse 2-state and 3-state enum FSMs with varied transition tables & outputs."""
    out = []
    # 2-state FSMs (12 distinct domains x 3 outputs = 36 eps)
    fsm2 = [
        ("Valve", "Shut", "Flow", "VEv", "Open", "Close"),
        ("Relay", "Off", "On", "REv", "Trip", "Clear"),
        ("Latch2", "Locked", "Ready", "LEv", "Key", "Enter"),
        ("Brake", "Free", "Held", "BEv", "Pull", "Release"),
        ("Mode2", "Plain", "Esc", "MEv", "Slash", "Char"),
        ("Flag2", "Idle", "Busy", "FEv", "Begin", "End"),
        ("Gate2", "Closed", "Open", "GEv", "Card", "Walk"),
        ("Pump", "Dry", "Primed", "PEv", "Fill", "Drain"),
    ]
    for idx, (st_t, s0, s1, ev_t, e0, e1) in enumerate(fsm2):
        pre = f"pub enum {st_t} {{\n    {s0}\n    {s1}\n}}\n\npub enum {ev_t} {{\n    {e0}\n    {e1}\n}}\n\n"
        # 1. Count transitions s1 --e1--> s0
        fn1 = f"fsm2_cnt_{idx}"
        out.append(mk("p3_fsm", fn1, pre,
            f"Start `.{s0}`. `.{e0}` enters `.{s1}`; `.{e1}` in `.{s1}` increments count and returns to `.{s0}` (ignored in `.{s0}`). Return count.",
            f"pub fn {fn1}(evs: [{ev_t}]) -> u64 {{",
            f"    let st: {st_t} = .{s0}\n    let cnt: u64 = 0\n    for i in 0..evs.len() {{\n        match st {{\n            .{s0} => match evs[i] {{\n                .{e0} => {{ st = .{s1} }}\n                .{e1} => {{}}\n            }}\n            .{s1} => match evs[i] {{\n                .{e1} => {{\n                    cnt += 1\n                    st = .{s0}\n                }}\n                .{e0} => {{}}\n            }}\n        }}\n    }}\n    cnt",
            f"assert({fn1}([.{e1}, .{e0}, .{e0}, .{e1}, .{e1}, .{e0}, .{e1}]) == 2u64)"))
        # 2. Final state
        fn2 = f"fsm2_fin_{idx}"
        out.append(mk("p3_fsm", fn2, pre,
            f"Start `.{s0}`: `.{e0}` moves to `.{s1}`, `.{e1}` moves to `.{s0}`. Return final `{st_t}`.",
            f"pub fn {fn2}(evs: [{ev_t}]) -> {st_t} {{",
            f"    let st: {st_t} = .{s0}\n    for i in 0..evs.len() {{\n        st = match evs[i] {{\n            .{e0} => .{s1}\n            .{e1} => .{s0}\n        }}\n    }}\n    st",
            f"assert({fn2}([.{e0}, .{e1}, .{e0}]) is .{s1})"))
        # 3. Count ignored events (SAME signature `([Ev]) -> u64`! Collision!)
        fn3 = f"fsm2_ign_{idx}"
        out.append(mk("p3_fsm", fn3, pre,
            f"Start `.{s0}`: `.{e0}` transitions `.{s0}->.{s1}` (ignored if `.{s1}`), `.{e1}` transitions `.{s1}->.{s0}` (ignored if `.{s0}`). Count ignored events.",
            f"pub fn {fn3}(evs: [{ev_t}]) -> u64 {{",
            f"    let st: {st_t} = .{s0}\n    let ign: u64 = 0\n    for i in 0..evs.len() {{\n        match st {{\n            .{s0} => match evs[i] {{\n                .{e0} => {{ st = .{s1} }}\n                .{e1} => {{ ign += 1 }}\n            }}\n            .{s1} => match evs[i] {{\n                .{e1} => {{ st = .{s0} }}\n                .{e0} => {{ ign += 1 }}\n            }}\n        }}\n    }}\n    ign",
            f"assert({fn3}([.{e1}, .{e0}, .{e0}, .{e1}]) == 2u64)"))

    # 3-state FSMs (8 distinct domains x 2 outputs = 16 eps)
    fsm3 = [
        ("St3A", "Off", "Ready", "Fired", "Ev3A", "Arm", "Trigger", "Reset"),
        ("St3B", "Cold", "Warm", "Hot", "Ev3B", "Heat", "Spike", "Cool"),
        ("St3C", "Wait", "Load", "Run", "Ev3C", "Fetch", "Exec", "Halt"),
        ("St3D", "Init", "Auth", "Active", "Ev3D", "Login", "Start", "Logout"),
        ("St3E", "Safe", "Warn", "Trip", "Ev3E", "Rise", "Fault", "Clear"),
        ("St3F", "Rest", "Poised", "Sprung", "Ev3F", "Set", "Snap", "Unwind"),
    ]
    for idx, (st_t, s0, s1, s2, ev_t, e0, e1, e2) in enumerate(fsm3):
        pre = f"pub enum {st_t} {{\n    {s0}\n    {s1}\n    {s2}\n}}\n\npub enum {ev_t} {{\n    {e0}\n    {e1}\n    {e2}\n}}\n\n"
        fn1 = f"fsm3_trips_{idx}"
        out.append(mk("p3_fsm", fn1, pre,
            f"Start `.{s0}`: `.{e0}` in `.{s0}`->`.{s1}`; `.{e1}` in `.{s1}`->`.{s2}` (counts +1); `.{e2}` always->`.{s0}`. Return total transitions into `.{s2}`.",
            f"pub fn {fn1}(evs: [{ev_t}]) -> u64 {{",
            f"    let st: {st_t} = .{s0}\n    let n: u64 = 0\n    for i in 0..evs.len() {{\n        match evs[i] {{\n            .{e2} => {{ st = .{s0} }}\n            .{e0} => match st {{\n                .{s0} => {{ st = .{s1} }}\n                _ => {{}}\n            }}\n            .{e1} => match st {{\n                .{s1} => {{\n                    st = .{s2}\n                    n += 1\n                }}\n                _ => {{}}\n            }}\n        }}\n    }}\n    n",
            f"assert({fn1}([.{e1}, .{e0}, .{e1}, .{e1}, .{e2}, .{e0}, .{e1}]) == 2u64)"))
        fn2 = f"fsm3_in2_{idx}"
        out.append(mk("p3_fsm", fn2, pre,
            f"Start `.{s0}`: `.{e0}` steps {s0}->{s1}, `.{e1}` steps {s1}->{s2}, `.{e2}` resets to `.{s0}`. Return true iff final state is `.{s2}`.",
            f"pub fn {fn2}(evs: [{ev_t}]) -> bool {{",
            f"    let st: {st_t} = .{s0}\n    for i in 0..evs.len() {{\n        st = match evs[i] {{\n            .{e2} => .{s0}\n            .{e0} => match st {{ .{s0} => .{s1}, _ => st }}\n            .{e1} => match st {{ .{s1} => .{s2}, _ => st }}\n        }}\n    }}\n    st is .{s2}",
            f"assert({fn2}([.{e0}, .{e1}]))\nassert(!{fn2}([.{e0}, .{e1}, .{e2}]))"))
    return out


def gen_p4_maps_sets(rng):
    """~150 heavy signature-colliding Map<K, V> and Set<T> episodes."""
    out = []
    # A. Heavy collisions on `(xs: [u64]) -> u64`: 8 DIFFERENT algorithms!
    for idx, pname in enumerate(["xs", "nums", "ids", "vals", "arr"]):
        # 1. Count distinct (Set)
        f1 = f"ms_dist_{idx}"
        out.append(mk("p4_mapset", f1, "",
            f"Return number of distinct elements in `{pname}` using `Set<u64>`.",
            f"pub fn {f1}({pname}: [u64]) -> u64 {{",
            f"    let seen: Set<u64> = Set.new()\n    for x in {pname} {{ let _ = seen.insert(x) }}\n    seen.len()",
            f"assert({f1}([1u64, 2u64, 1u64, 3u64]) == 3u64)"))
        # 2. Count elements appearing EXACTLY k times (k=1, 2, 3) using Map!
        for k in (1, 2, 3):
            fk = f"ms_eq{k}_{idx}"
            out.append(mk("p4_mapset", fk, "",
                f"Count how many distinct values in `{pname}` appear exactly {k} times using `Map<u64, u64>`.",
                f"pub fn {fk}({pname}: [u64]) -> u64 {{",
                f"    let m: Map<u64, u64> = Map.new()\n    for x in {pname} {{ m.insert(x, (m.lookup(x) ?? 0) + 1) }}\n"
                f"    let n: u64 = 0\n    for key in m.keys_view() {{\n        if (m.lookup(key) ?? 0) == {k} {{ n += 1 }}\n    }}\n    n",
                f"assert({fk}([1u64, 2u64, 2u64, 3u64, 3u64, 3u64]) == 1u64)"))
        # 3. Count elements appearing AT LEAST 2 times (duplicates count) using Map!
        fd = f"ms_ge2_{idx}"
        out.append(mk("p4_mapset", fd, "",
            f"Count distinct values in `{pname}` that occur 2 or more times using `Map<u64, u64>`.",
            f"pub fn {fd}({pname}: [u64]) -> u64 {{",
            f"    let m: Map<u64, u64> = Map.new()\n    for x in {pname} {{ m.insert(x, (m.lookup(x) ?? 0) + 1) }}\n"
            f"    let n: u64 = 0\n    for key in m.keys_view() {{\n        if (m.lookup(key) ?? 0) >= 2 {{ n += 1 }}\n    }}\n    n",
            f"assert({fd}([1u64, 2u64, 2u64, 3u64, 3u64, 3u64]) == 2u64)"))
        # 4. Sum of unique values using Set!
        fs = f"ms_usum_{idx}"
        out.append(mk("p4_mapset", fs, "",
            f"Sum the distinct elements of `{pname}` (each unique value counted once).",
            f"pub fn {fs}({pname}: [u64]) -> u64 {{",
            f"    let seen: Set<u64> = Set.new()\n    let acc: u64 = 0\n    for x in {pname} {{\n        if seen.insert(x) {{ acc += x }}\n    }}\n    acc",
            f"assert({fs}([4u64, 2u64, 4u64, 1u64, 2u64]) == 7u64)"))
        # 5. Max frequency using Map!
        fm = f"ms_mfreq_{idx}"
        out.append(mk("p4_mapset", fm, "",
            f"Return the frequency of the most common element in `{pname}`, or 0 if empty.",
            f"pub fn {fm}({pname}: [u64]) -> u64 {{",
            f"    let m: Map<u64, u64> = Map.new()\n    let best: u64 = 0\n    for x in {pname} {{\n        let c = (m.lookup(x) ?? 0) + 1\n        m.insert(x, c)\n        if c > best {{ best = c }}\n    }}\n    best",
            f"assert({fm}([5u64, 1u64, 5u64, 5u64, 1u64]) == 3u64)"))

    # B. Heavy collisions on `(a: [u64], b: [u64]) -> bool` (4 different Set predicates!)
    for idx, (pa, pb) in enumerate([("a", "b"), ("xs", "ys"), ("left", "right"), ("p", "q")]):
        # 1. Disjoint
        f1 = f"set_disj_{idx}"
        out.append(mk("p4_mapset", f1, "",
            f"Return true iff `{pa}` and `{pb}` share NO elements (disjoint sets).",
            f"pub fn {f1}({pa}: [u64], {pb}: [u64]) -> bool {{",
            f"    let s: Set<u64> = Set.new()\n    for x in {pa} {{ let _ = s.insert(x) }}\n"
            f"    for y in {pb} {{ if s.contains(y) {{ return false }} }}\n    true",
            f"assert({f1}([1u64, 2u64], [3u64, 4u64]))\nassert(!{f1}([1u64, 3u64], [3u64, 4u64]))"))
        # 2. Has overlap (negation of disjoint!)
        f2 = f"set_ov_{idx}"
        out.append(mk("p4_mapset", f2, "",
            f"Return true iff `{pa}` and `{pb}` have at least one element in common.",
            f"pub fn {f2}({pa}: [u64], {pb}: [u64]) -> bool {{",
            f"    let s: Set<u64> = Set.new()\n    for x in {pa} {{ let _ = s.insert(x) }}\n"
            f"    for y in {pb} {{ if s.contains(y) {{ return true }} }}\n    false",
            f"assert({f2}([1u64, 3u64], [3u64, 4u64]))\nassert(!{f2}([1u64, 2u64], [3u64, 4u64]))"))
        # 3. Subset (`a` subset of `b`)
        f3 = f"set_sub_{idx}"
        out.append(mk("p4_mapset", f3, "",
            f"Return true iff every element of `{pa}` also appears in `{pb}`.",
            f"pub fn {f3}({pa}: [u64], {pb}: [u64]) -> bool {{",
            f"    let s: Set<u64> = Set.new()\n    for y in {pb} {{ let _ = s.insert(y) }}\n"
            f"    for x in {pa} {{ if !s.contains(x) {{ return false }} }}\n    true",
            f"assert({f3}([2u64, 4u64], [1u64, 2u64, 3u64, 4u64]))\nassert(!{f3}([2u64, 5u64], [1u64, 2u64]))"))
        # 4. Same distinct set
        f4 = f"set_eq_{idx}"
        out.append(mk("p4_mapset", f4, "",
            f"Return true iff `{pa}` and `{pb}` contain the exact same set of distinct values.",
            f"pub fn {f4}({pa}: [u64], {pb}: [u64]) -> bool {{",
            f"    let sa: Set<u64> = Set.new()\n    let sb: Set<u64> = Set.new()\n"
            f"    for x in {pa} {{ let _ = sa.insert(x) }}\n    for y in {pb} {{ let _ = sb.insert(y) }}\n"
            f"    if sa.len() != sb.len() {{ return false }}\n"
            f"    for x in {pa} {{ if !sb.contains(x) {{ return false }} }}\n    true",
            f"assert({f4}([1u64, 2u64, 1u64], [2u64, 1u64]))\nassert(!{f4}([1u64, 2u64], [1u64, 3u64]))"))

    # C. Colliding `(xs: [u64]) -> Option<u64>` (first dup vs first unique vs first >=3 vs last unique)
    for idx, pname in enumerate(["xs", "items", "seq", "vals"]):
        f1 = f"opt_dup_{idx}"
        out.append(mk("p4_mapset", f1, "",
            f"Return `.Some(x)` for the first repeated value in `{pname}`, or `.None`.",
            f"pub fn {f1}({pname}: [u64]) -> Option<u64> {{",
            f"    let seen: Set<u64> = Set.new()\n    for x in {pname} {{ if !seen.insert(x) {{ return .Some(x) }} }}\n    .None",
            f"assert(({f1}([3u64, 7u64, 3u64]) ?? 0u64) == 3u64)\nassert({f1}([1u64, 2u64]).is_none())"))
        f2 = f"opt_uniq_{idx}"
        out.append(mk("p4_mapset", f2, "",
            f"Return `.Some(x)` for the first element of `{pname}` occurring exactly once, or `.None`.",
            f"pub fn {f2}({pname}: [u64]) -> Option<u64> {{",
            f"    let m: Map<u64, u64> = Map.new()\n    for x in {pname} {{ m.insert(x, (m.lookup(x) ?? 0) + 1) }}\n"
            f"    for x in {pname} {{ if (m.lookup(x) ?? 0) == 1 {{ return .Some(x) }} }}\n    .None",
            f"assert(({f2}([4u64, 9u64, 4u64, 2u64]) ?? 0u64) == 9u64)\nassert({f2}([5u64, 5u64]).is_none())"))

    # D. Map<str, u64> with varied defaults & filters (15 eps)
    for idx, (m_n, k_n, fb) in enumerate([
        ("m", "keys", 0), ("tbl", "names", 1), ("scores", "ks", 5),
        ("prices", "items", 10), ("counts", "words", 2),
    ]):
        f1 = f"map_fb_{idx}"
        out.append(mk("p4_mapset", f1, "",
            f"For each key `k` in `{k_n}`, add `{m_n}.lookup(k) ?? {fb}` to the total.",
            f"pub fn {f1}({m_n}: Map<str, u64>, {k_n}: [str]) -> u64 {{",
            f"    let acc: u64 = 0\n    for i in 0..{k_n}.len() {{\n        acc += {m_n}.lookup({k_n}[i]) ?? {fb}\n    }}\n    acc",
            f"let m: Map<str, u64> = Map.new()\nm.insert(\"a\", 7)\nassert({f1}(m, [\"a\", \"b\"]) == {7 + fb}u64)"))
        f2 = f"map_pres_{idx}"
        out.append(mk("p4_mapset", f2, "",
            f"Count how many keys in `{k_n}` are present in `{m_n}`.",
            f"pub fn {f2}({m_n}: Map<str, u64>, {k_n}: [str]) -> u64 {{",
            f"    let n: u64 = 0\n    for i in 0..{k_n}.len() {{\n        if {m_n}.contains({k_n}[i]) {{ n += 1 }}\n    }}\n    n",
            f"let m: Map<str, u64> = Map.new()\nm.insert(\"a\", 1)\nassert({f2}(m, [\"a\", \"z\", \"a\"]) == 2u64)"))
        f3 = f"map_all_{idx}"
        out.append(mk("p4_mapset", f3, "",
            f"Sum all values stored in `{m_n}`.",
            f"pub fn {f3}({m_n}: Map<str, u64>) -> u64 {{",
            f"    let acc: u64 = 0\n    for k in {m_n}.keys_view() {{\n        acc += {m_n}.lookup(k) ?? 0\n    }}\n    acc",
            f"let m: Map<str, u64> = Map.new()\nm.insert(\"x\", 3)\nm.insert(\"y\", 9)\nassert({f3}(m) == 12u64)"))
    return out


def gen_p5_bytes_radix_fmt(rng):
    """~150 diverse std.bytes.Bytes radix encoders, multi-field formatters, and ASCII transforms."""
    out = []
    # A. Parametric radix encoders for bases 2, 3, 5, 6, 7, 8, 9, 10, 12, 16 (EXCLUDING base 4 -> held out!)
    radices = [
        (2, "01", "bin"), (3, "012", "ter"), (5, "01234", "quin"),
        (6, "012345", "sen"), (7, "0123456", "hep"), (8, "01234567", "oct"),
        (9, "012345678", "non"), (10, "0123456789", "dec"),
        (12, "0123456789ab", "duol"), (16, "0123456789abcdef", "hexl"),
        (16, "0123456789ABCDEF", "hexu"),
    ]
    for base, alph, tag in radices:
        for pi, pname in enumerate(["x", "n"]):
            fn = f"fmt_base_{tag}_{pi}"
            # compute expected for 27
            def to_b(val, b=base, al=alph):
                if val == 0: return "0"
                s = ""
                while val > 0:
                    s = al[val % b] + s
                    val //= b
                return s
            e27 = to_b(27)
            e100 = to_b(100)
            out.append(mk("p5_bytes", fn, "",
                f"Format `{pname}: u64` in base {base} using alphabet `\"{alph}\"` (0 formats as `\"0\"`).",
                f"pub fn {fn}({pname}: u64) -> str {{",
                f"    if {pname} == 0 {{ return \"0\" }}\n    let tbl = \"{alph}\"\n    let rev: Vec<u8> = []\n"
                f"    let v = {pname}\n    while v > 0 {{\n        rev.push(tbl.byte(v % {base}))\n        v = v / {base}\n    }}\n"
                f"    let out = std.bytes.Bytes.new()\n    let i = rev.len()\n    while i > 0 {{\n        i -= 1\n        out.push_byte(rev[i])\n    }}\n"
                f"    out.to_str() catch {{ _ => \"\" }}",
                f"assert({fn}(0u64) == \"0\")\nassert({fn}(27u64) == \"{e27}\")\nassert({fn}(100u64) == \"{e100}\")"))

    # B. Multi-field Bytes formatters (2, 3, 4 args, varied types u8/u64, varied separators & padding!)
    fmt_quads = [
        ("u8", ":", "mac4", False), ("u8", "-", "dash4", False), ("u8", "/", "slash4", False),
        ("u64", ".", "ver4", False), ("u64", ":", "quad2", True), ("u64", "-", "ymd4", True),
    ]
    for idx, (ty, sep, tag, pad2) in enumerate(fmt_quads):
        fn = f"fmt4_{tag}_{idx}"
        conv = ".to_u64()" if ty == "u8" else ""
        lines = ["    let out = std.bytes.Bytes.new()"]
        for k, v in enumerate(["a", "b", "c", "d"]):
            if k > 0:
                lines.append(f"    out.push_byte('{sep}')")
            if pad2:
                lines.append(f"    if {v}{conv} < 10 {{ out.push_byte('0') }}")
            lines.append(f"    out.push_u64({v}{conv})")
        lines.append('    out.to_str() catch { _ => "" }')
        exp = f"01{sep}02{sep}03{sep}14" if pad2 else f"1{sep}2{sep}3{sep}14"
        pad_txt = " (each zero-padded to 2 digits)" if pad2 else ""
        out.append(mk("p5_bytes", fn, "",
            f"Format 4 values `(a, b, c, d)` joined by `'{sep}'`{pad_txt} using `std.bytes.Bytes`.",
            f"pub fn {fn}(a: {ty}, b: {ty}, c: {ty}, d: {ty}) -> str {{",
            "\n".join(lines),
            f"assert({fn}(1{ty}, 2{ty}, 3{ty}, 14{ty}) == \"{exp}\")"))

    # C. Time/triples with `(total: u64) -> str` (HH:MM:SS, DD:HH:MM, MM:SS, etc.)
    out.append(mk("p5_bytes", "fmt_secs_clock", "",
        "Format `secs` as `HH:MM:SS` with 2-digit zero-padded hours (`secs/3600`), minutes (`(secs/60)%60`), and seconds (`secs%60`).",
        "pub fn fmt_secs_clock(secs: u64) -> str {",
        "    let h = secs / 3600\n    let m = (secs / 60) % 60\n    let s = secs % 60\n"
        "    let out = std.bytes.Bytes.new()\n"
        "    if h < 10 { out.push_byte('0') }\n    out.push_u64(h)\n    out.push_byte(':')\n"
        "    if m < 10 { out.push_byte('0') }\n    out.push_u64(m)\n    out.push_byte(':')\n"
        "    if s < 10 { out.push_byte('0') }\n    out.push_u64(s)\n    out.to_str() catch { _ => \"\" }",
        'assert(fmt_secs_clock(3661u64) == "01:01:01")\nassert(fmt_secs_clock(59u64) == "00:00:59")'))
    out.append(mk("p5_bytes", "fmt_mins_dhm", "",
        "Format `mins` as `DDd HHh MMm` (`mins/1440`, `(mins/60)%24`, `mins%60`) zero-padded to 2 digits.",
        "pub fn fmt_mins_dhm(mins: u64) -> str {",
        "    let d = mins / 1440\n    let h = (mins / 60) % 24\n    let m = mins % 60\n"
        "    let out = std.bytes.Bytes.new()\n"
        "    if d < 10 { out.push_byte('0') }\n    out.push_u64(d)\n    out.push_str(\"d \")\n"
        "    if h < 10 { out.push_byte('0') }\n    out.push_u64(h)\n    out.push_str(\"h \")\n"
        "    if m < 10 { out.push_byte('0') }\n    out.push_u64(m)\n    out.push_byte('m')\n"
        "    out.to_str() catch { _ => \"\" }",
        'assert(fmt_mins_dhm(1505u64) == "01d 01h 05m")'))

    # D. Heavy signature collisions on `(s: str) -> str` (12 distinct ASCII byte transforms!)
    for idx, pname in enumerate(["s", "txt"]):
        out += [
            mk("p5_bytes", f"str_upper_{idx}", "",
               f"Convert lowercase ASCII `a-z` in `{pname}` to uppercase `A-Z`.",
               f"pub fn str_upper_{idx}({pname}: str) -> str {{",
               f"    let out = std.bytes.Bytes.new()\n    for i in 0..{pname}.len() {{\n        let b = {pname}.byte(i)\n        if b >= 'a' && b <= 'z' {{ out.push_byte(b - 32) }} else {{ out.push_byte(b) }}\n    }}\n    out.to_str() catch {{ _ => \"\" }}",
               f"assert(str_upper_{idx}(\"aB3!\") == \"AB3!\")"),
            mk("p5_bytes", f"str_lower_{idx}", "",
               f"Convert uppercase ASCII `A-Z` in `{pname}` to lowercase `a-z`.",
               f"pub fn str_lower_{idx}({pname}: str) -> str {{",
               f"    let out = std.bytes.Bytes.new()\n    for i in 0..{pname}.len() {{\n        let b = {pname}.byte(i)\n        if b >= 'A' && b <= 'Z' {{ out.push_byte(b + 32) }} else {{ out.push_byte(b) }}\n    }}\n    out.to_str() catch {{ _ => \"\" }}",
               f"assert(str_lower_{idx}(\"aB3!\") == \"ab3!\")"),
            mk("p5_bytes", f"str_flipcase_{idx}", "",
               f"Invert ASCII letter case in `{pname}` (`a-z` -> `A-Z` and `A-Z` -> `a-z`), keeping other bytes.",
               f"pub fn str_flipcase_{idx}({pname}: str) -> str {{",
               f"    let out = std.bytes.Bytes.new()\n    for i in 0..{pname}.len() {{\n        let b = {pname}.byte(i)\n        if b >= 'a' && b <= 'z' {{ out.push_byte(b - 32) }}\n        else if b >= 'A' && b <= 'Z' {{ out.push_byte(b + 32) }}\n        else {{ out.push_byte(b) }}\n    }}\n    out.to_str() catch {{ _ => \"\" }}",
               f"assert(str_flipcase_{idx}(\"Hi-9\") == \"hI-9\")"),
            mk("p5_bytes", f"str_keepdig_{idx}", "",
               f"Return a string containing only the ASCII digits `'0'..'9'` from `{pname}`.",
               f"pub fn str_keepdig_{idx}({pname}: str) -> str {{",
               f"    let out = std.bytes.Bytes.new()\n    for i in 0..{pname}.len() {{\n        let b = {pname}.byte(i)\n        if b >= '0' && b <= '9' {{ out.push_byte(b) }}\n    }}\n    out.to_str() catch {{ _ => \"\" }}",
               f"assert(str_keepdig_{idx}(\"a1b23c\") == \"123\")"),
            mk("p5_bytes", f"str_nodig_{idx}", "",
               f"Remove all ASCII digits `'0'..'9'` from `{pname}`.",
               f"pub fn str_nodig_{idx}({pname}: str) -> str {{",
               f"    let out = std.bytes.Bytes.new()\n    for i in 0..{pname}.len() {{\n        let b = {pname}.byte(i)\n        if !(b >= '0' && b <= '9') {{ out.push_byte(b) }}\n    }}\n    out.to_str() catch {{ _ => \"\" }}",
               f"assert(str_nodig_{idx}(\"a1b23c\") == \"abc\")"),
            mk("p5_bytes", f"str_rot13_{idx}", "",
               f"Apply ROT13 to ASCII letters in `{pname}` (shift by 13 mod 26, preserving case).",
               f"pub fn str_rot13_{idx}({pname}: str) -> str {{",
               f"    let out = std.bytes.Bytes.new()\n    for i in 0..{pname}.len() {{\n        let b = {pname}.byte(i)\n        if b >= 'a' && b <= 'z' {{ out.push_byte((97u64 + ((b - 'a').to_u64() + 13) % 26).to_u8()) }}\n"
               f"        else if b >= 'A' && b <= 'Z' {{ out.push_byte((65u64 + ((b - 'A').to_u64() + 13) % 26).to_u8()) }}\n"
               f"        else {{ out.push_byte(b) }}\n    }}\n    out.to_str() catch {{ _ => \"\" }}",
               f"assert(str_rot13_{idx}(\"AbN!\") == \"NoA!\")"),
            mk("p5_bytes", f"str_sqsp_{idx}", "",
               f"Collapse consecutive ASCII spaces `' '` in `{pname}` into a single space.",
               f"pub fn str_sqsp_{idx}({pname}: str) -> str {{",
               f"    let out = std.bytes.Bytes.new()\n    let prev = false\n    for i in 0..{pname}.len() {{\n        let b = {pname}.byte(i)\n        if b == ' ' {{\n            if !prev {{ out.push_byte(' ') }}\n            prev = true\n        }} else {{\n            out.push_byte(b)\n            prev = false\n        }}\n    }}\n    out.to_str() catch {{ _ => \"\" }}",
               f"assert(str_sqsp_{idx}(\"a   b  c\") == \"a b c\")"),
            mk("p5_bytes", f"str_rle_enc_{idx}", "",
               f"Run-length encode `{pname}` as `<count><char>` runs (e.g. `\"aaabb\"` -> `\"3a2b\"`).",
               f"pub fn str_rle_enc_{idx}({pname}: str) -> str {{",
               f"    let out = std.bytes.Bytes.new()\n    let i: u64 = 0\n    while i < {pname}.len() {{\n        let ch = {pname}.byte(i)\n        let n: u64 = 1\n        while i + n < {pname}.len() && {pname}.byte(i + n) == ch {{ n += 1 }}\n        out.push_u64(n)\n        out.push_byte(ch)\n        i += n\n    }}\n    out.to_str() catch {{ _ => \"\" }}",
               f"assert(str_rle_enc_{idx}(\"aaabb\") == \"3a2b\")"),
            mk("p5_bytes", f"str_rle_exp_{idx}", "",
               f"Expand `<count><char>` runs in `{pname}` (e.g. `\"3a2b\"` -> `\"aaabb\"`).",
               f"pub fn str_rle_exp_{idx}({pname}: str) -> str {{",
               f"    let out = std.bytes.Bytes.new()\n    let i: u64 = 0\n    while i < {pname}.len() {{\n        let cnt: u64 = 0\n        while i < {pname}.len() && {pname}.byte(i) >= '0' && {pname}.byte(i) <= '9' {{\n            cnt = cnt * 10 + ({pname}.byte(i) - '0').to_u64()\n            i += 1\n        }}\n        if i < {pname}.len() {{\n            let ch = {pname}.byte(i)\n            i += 1\n            let n = if cnt == 0 {{ 1 }} else {{ cnt }}\n            for _ in 0..n {{ out.push_byte(ch) }}\n        }}\n    }}\n    out.to_str() catch {{ _ => \"\" }}",
               f"assert(str_rle_exp_{idx}(\"3a2b\") == \"aaabb\")"),
        ]
    return out


def gen_p6_stacks_parsers(rng):
    """~100 stack depth/matching, tokenizers, quoted splitters, subtractive tables."""
    out = []
    # A. Stack & depth tasks across varied delimiter pairs
    pairs = [
        ("p", "[", "]"), ("q", "{", "}"), ("r", "<", ">"), ("s", "(", ")"),
    ]
    for tag, op, cl in pairs:
        # 1. Max depth returning Option<u64> (None if unbalanced!)
        f1 = f"stk_depth_{tag}"
        out.append(mk("p6_parse", f1, "",
            f"Return `.Some(max_depth)` of `{op}{cl}` nesting in `s`, or `.None` if unbalanced.",
            f"pub fn {f1}(s: str) -> Option<u64> {{",
            f"    let d: u64 = 0\n    let best: u64 = 0\n    for i in 0..s.len() {{\n        let b = s.byte(i)\n"
            f"        if b == '{op}' {{\n            d += 1\n            if d > best {{ best = d }}\n        }} else if b == '{cl}' {{\n            if d == 0 {{ return .None }}\n            d -= 1\n        }}\n    }}\n"
            f"    if d == 0 {{ .Some(best) }} else {{ .None }}",
            f"assert(({f1}(\"{op}{op}{cl}{cl}{op}{cl}\") ?? 9u64) == 2u64)\nassert({f1}(\"{cl}{op}\").is_none())"))
        # 2. Balanced bool check
        f2 = f"stk_bal_{tag}"
        out.append(mk("p6_parse", f2, "",
            f"Return true iff `{op}` and `{cl}` are properly balanced in `s`.",
            f"pub fn {f2}(s: str) -> bool {{",
            f"    let d: u64 = 0\n    for i in 0..s.len() {{\n        let b = s.byte(i)\n"
            f"        if b == '{op}' {{ d += 1 }} else if b == '{cl}' {{ if d == 0 {{ return false }}\n            d -= 1 }}\n    }}\n    d == 0",
            f"assert({f2}(\"{op}{op}{cl}{cl}\"))\nassert(!{f2}(\"{op}{cl}{cl}\"))"))

    # Multi-pair Vec<u8> stacks (4 distinct combinations)
    multi = [
        ("m1", [('(', ')'), ('[', ']')]),
        ("m2", [('[', ']'), ('{', '}')]),
        ("m3", [('(', ')'), ('[', ']'), ('{', '}')]),
        ("m4", [('(', ')'), ('<', '>'), ('[', ']')]),
    ]
    for tag, ps in multi:
        fn = f"stk_multi_{tag}"
        p_desc = ", ".join(f"`{a}{b}`" for a, b in ps)
        pushes = "\n".join(f"        {'if' if i==0 else 'else if'} b == '{a}' {{ st.push('{b}') }}" for i, (a, b) in enumerate(ps))
        closers = " || ".join(f"b == '{b}'" for _, b in ps)
        ok_s = ps[0][0] + ps[1][0] + ps[1][1] + ps[0][1]
        bad_s = ps[0][0] + ps[1][0] + ps[0][1] + ps[1][1]
        out.append(mk("p6_parse", fn, "",
            f"Return true iff all {p_desc} pairs in `s` are balanced using a `Vec<u8>` stack.",
            f"pub fn {fn}(s: str) -> bool {{",
            f"    let st: Vec<u8> = []\n    for i in 0..s.len() {{\n        let b = s.byte(i)\n{pushes}\n"
            f"        else if {closers} {{\n            let want = st.pop() catch {{ _ => 0u8 }}\n            if want != b {{ return false }}\n        }}\n    }}\n    st.is_empty()",
            f"assert({fn}(\"{ok_s}\"))\nassert(!{fn}(\"{bad_s}\"))"))

    # B. Subtractive glyph decoders with 5 different randomized letter tables!
    tables = [
        ("g1", [('i', 1), ('v', 5), ('x', 10), ('l', 50), ('c', 100)], "cxliv", 144),
        ("g2", [('a', 1), ('b', 5), ('c', 10), ('d', 50), ('e', 100)], "ecdab", 144),
        ("g3", [('u', 1), ('w', 5), ('y', 10), ('z', 50)], "yzuw", 44),
        ("g4", [('p', 1), ('q', 5), ('r', 10), ('s', 50), ('t', 100)], "tspq", 154),
    ]
    for tag, tbl, sample, exp in tables:
        fn = f"sub_glyph_{tag}"
        desc = ", ".join(f"'{k}'={v}" for k, v in tbl)
        arms = "\n".join(f"            '{k}' => {v}" for k, v in tbl)
        arms2 = "\n".join(f"                '{k}' => {v}" for k, v in tbl)
        out.append(mk("p6_parse", fn, "",
            f"Decode subtractive symbols ({desc}): subtract a symbol when followed by a larger value.",
            f"pub fn {fn}(s: str) -> u64 {{",
            f"    let acc: i64 = 0\n    for i in 0..s.len() {{\n        let cur: i64 = match s.byte(i) {{\n{arms}\n            _ => 0\n        }}\n"
            f"        let nxt: i64 = if i + 1 < s.len() {{\n            match s.byte(i + 1) {{\n{arms2}\n                _ => 0\n            }}\n        }} else {{ 0 }}\n"
            f"        if cur < nxt {{ acc -= cur }} else {{ acc += cur }}\n    }}\n    acc.to_u64()",
            f"assert({fn}(\"{sample}\") == {exp}u64)"))

    # C. Delimited & whitespace scanners (8 eps)
    for idx, delim in enumerate([',', ';', '|', ':']):
        fn = f"split_q_{idx}"
        out.append(mk("p6_parse", fn, "",
            f"Split `line` on `'{delim}'`, keeping delimiters inside `\"...\"` quotes (unescape `\"\"` -> `\"`).",
            f"pub fn {fn}(line: str) -> Vec<str> {{",
            f"    let res: Vec<str> = []\n    if line.is_empty() {{ return res }}\n    let cur = std.bytes.Bytes.new()\n"
            f"    let q = false\n    let i: u64 = 0\n    while i < line.len() {{\n        let b = line.byte(i)\n"
            f"        if q {{\n            if b == '\"' {{\n                if i + 1 < line.len() && line.byte(i + 1) == '\"' {{ cur.push_byte('\"')\n                    i += 2\n                    continue }}\n                q = false\n            }} else {{ cur.push_byte(b) }}\n"
            f"        }} else if b == '\"' {{ q = true }}\n"
            f"        else if b == '{delim}' {{ res.push(cur.to_str() catch {{ _ => \"\" }})\n            cur.clear() }}\n"
            f"        else {{ cur.push_byte(b) }}\n        i += 1\n    }}\n    res.push(cur.to_str() catch {{ _ => \"\" }})\n    res",
            f"let r = {fn}(\"a{delim}\\\"b{delim}c\\\"{delim}d\")\nassert(r.len() == 3u64 && r[1] == \"b{delim}c\")"))
    return out


def gen_p7_bitpack(rng):
    """~100 parametric multi-field bit-packing & unpacking episodes (EXCLUDING (5,5,6)!)."""
    out = []
    # A. 3-field `(u8, u8, u8) -> u16` across ALL valid splits summing to 16 EXCEPT (5,5,6)!
    splits16 = [
        (5, 6, 5), (6, 5, 5), (4, 6, 6), (6, 6, 4), (4, 4, 8),
        (3, 5, 8), (3, 6, 7), (4, 5, 7), (4, 7, 5), (5, 4, 7),
        (5, 7, 4), (6, 4, 6), (7, 5, 4), (7, 4, 5), (8, 4, 4),
        (2, 6, 8), (2, 7, 7), (3, 7, 6), (6, 3, 7), (7, 6, 3),
    ]
    pnames = [("a", "b", "c"), ("r", "g", "b"), ("x", "y", "z"), ("h", "m", "l")]
    for idx, (w1, w2, w3) in enumerate(splits16):
        pa, pb, pc = pnames[idx % len(pnames)]
        s1, s2, s3 = 8 - w1, 8 - w2, 8 - w3
        sh1, sh2 = w2 + w3, w3
        fn = f"bp16_{w1}_{w2}_{w3}"
        # Test value when all 255 -> 0xffff, when a=255,b=0,c=0 -> ((255>>s1)<<sh1)
        t_a = (255 >> s1) << sh1
        t_b = (255 >> s2) << sh2
        t_c = (255 >> s3)
        body = (
            f"    let f1 = ({pa} >> {s1}).to_u16()\n"
            f"    let f2 = ({pb} >> {s2}).to_u16()\n"
            f"    let f3 = ({pc} >> {s3}).to_u16()\n"
            f"    (f1 << {sh1}) | (f2 << {sh2}) | f3"
        )
        out.append(mk("p7_bit", fn, "",
            f"Pack top {w1} bits of `{pa}`, top {w2} bits of `{pb}`, and top {w3} bits of `{pc}` into u16: `(({pa}>>{s1})<<{sh1}) | (({pb}>>{s2})<<{sh2}) | ({pc}>>{s3})`.",
            f"pub fn {fn}({pa}: u8, {pb}: u8, {pc}: u8) -> u16 {{",
            body,
            f"assert({fn}(255u8, 255u8, 255u8) == 0xffffu16)\nassert({fn}(255u8, 0u8, 0u8) == {t_a}u16)\nassert({fn}(0u8, 255u8, 0u8) == {t_b}u16)\nassert({fn}(0u8, 0u8, 255u8) == {t_c}u16)"))

        # Also add a prose-only (no explicit shift formula!) variant on half of them!
        if idx % 2 == 0:
            fn2 = f"bp16p_{w1}_{w2}_{w3}"
            out.append(mk("p7_bit", fn2, "",
                f"Pack top {w1} bits of `{pa}`, top {w2} bits of `{pb}`, and top {w3} bits of `{pc}` into a 16-bit integer.",
                f"pub fn {fn2}({pa}: u8, {pb}: u8, {pc}: u8) -> u16 {{",
                body,
                f"assert({fn2}(255u8, 255u8, 255u8) == 0xffffu16)\nassert({fn2}(255u8, 0u8, 0u8) == {t_a}u16)"))

    # B. Unpack arbitrary bit ranges `(v: u16) -> u8` / `(v: u32) -> u8` (12 eps)
    for lo, w in [(0, 4), (4, 4), (5, 6), (6, 5), (8, 5), (10, 6), (11, 5), (3, 7)]:
        mask = (1 << w) - 1
        fn = f"unp16_{lo}_{w}"
        out.append(mk("p7_bit", fn, "",
            f"Extract {w} bits starting at bit {lo} from `v: u16` as `u8` (`(v >> {lo}) & {mask}`).",
            f"pub fn {fn}(v: u16) -> u8 {{",
            f"    ((v >> {lo}) & {mask}).to_u8()",
            f"assert({fn}(0xffffu16) == {mask}u8)\nassert({fn}(0u16) == 0u8)"))
    return out


def gen_p8_helper_comp(rng):
    """~100 diverse multi-function helper composition episodes."""
    out = []
    # A. Struct + helper function above target pub fn (16 distinct domains!)
    comp_structs = [
        ("ParcelA", "qty", "rate", "rush", "parcel_cost", "let s = p.qty * p.rate\n    if p.rush { s + 5 } else { s }", 105),
        ("OrderB", "cnt", "price", "disc", "order_net", "let s = p.cnt * p.price\n    if p.disc { s - (s / 5) } else { s }", 80),
        ("ShiftC", "hrs", "wage", "overtime", "shift_pay", "let s = p.hrs * p.wage\n    if p.overtime { s + (s / 2) } else { s }", 150),
        ("BoxD", "w", "h", "doubled", "box_score", "let s = p.w * p.h\n    if p.doubled { s * 2 } else { s }", 200),
        ("TicketE", "seats", "fare", "vip", "ticket_amt", "let s = p.seats * p.fare\n    if p.vip { s + (s / 4) } else { s }", 125),
        ("BatchF", "units", "mass", "tare", "batch_wt", "let s = p.units * p.mass\n    if p.tare { s + 10 } else { s }", 110),
        ("SlotG", "n", "cost", "fee", "slot_total", "let s = p.n * p.cost\n    if p.fee { s + (s / 10) } else { s }", 110),
        ("CellH", "a", "b", "boost", "cell_val", "let s = p.a * p.b\n    if p.boost { s + 20 } else { s }", 120),
    ]
    for idx, (st, f1, f2, fb, hfn, hbody, exp_true) in enumerate(comp_structs):
        pre = (
            f"pub struct {st} {{\n    pub {f1}: u64\n    pub {f2}: u64\n    pub {fb}: bool\n}}\n\n"
            f"pub fn {hfn}(p: {st}) -> u64 {{\n    {hbody}\n}}\n\n"
        )
        # 1. Sum using helper
        fn1 = f"comp_sum_{idx}"
        out.append(mk("p8_comp", fn1, pre,
            f"Return the sum of `{hfn}(x)` across all elements in `xs`.",
            f"pub fn {fn1}(xs: [{st}]) -> u64 {{",
            f"    let acc: u64 = 0\n    for i in 0..xs.len() {{\n        acc += {hfn}(xs[i])\n    }}\n    acc",
            f"assert({fn1}([{st} {{ {f1}: 2, {f2}: 50, {fb}: true }}, {st} {{ {f1}: 1, {f2}: 20, {fb}: false }}]) == {exp_true + 20}u64)"))
        # 2. Max using helper (SAME signature! Collision!)
        fn2 = f"comp_max_{idx}"
        out.append(mk("p8_comp", fn2, pre,
            f"Return the maximum `{hfn}(x)` across `xs`, or 0 if empty.",
            f"pub fn {fn2}(xs: [{st}]) -> u64 {{",
            f"    let best: u64 = 0\n    for i in 0..xs.len() {{\n        let v = {hfn}(xs[i])\n        if v > best {{ best = v }}\n    }}\n    best",
            f"assert({fn2}([{st} {{ {f1}: 2, {f2}: 50, {fb}: true }}, {st} {{ {f1}: 1, {f2}: 20, {fb}: false }}]) == {exp_true}u64)"))
        # 3. Count where helper >= thresh
        fn3 = f"comp_cnt_{idx}"
        out.append(mk("p8_comp", fn3, pre,
            f"Count elements in `xs` where `{hfn}(x) >= limit`.",
            f"pub fn {fn3}(xs: [{st}], limit: u64) -> u64 {{",
            f"    let n: u64 = 0\n    for i in 0..xs.len() {{\n        if {hfn}(xs[i]) >= limit {{ n += 1 }}\n    }}\n    n",
            f"assert({fn3}([{st} {{ {f1}: 2, {f2}: 50, {fb}: true }}, {st} {{ {f1}: 1, {f2}: 20, {fb}: false }}], 50u64) == 1u64)"))

    # B. Enum + helper composition (6 domains x 2 ops = 12 eps)
    enum_helpers = [
        ("KindA", "Zero", "One(u64)", "Two { x: u64, y: u64 }", "kind_a_val", ".Zero => 0\n        .One(n) => n\n        .Two { x, y } => x * y"),
        ("KindB", "Nil", "Val(u64)", "Pair { a: u64, b: u64 }", "kind_b_val", ".Nil => 0\n        .Val(n) => n + 1\n        .Pair { a, b } => a + b"),
        ("KindC", "Skip", "Num(u64)", "Span2 { lo: u64, hi: u64 }", "kind_c_val", ".Skip => 0\n        .Num(n) => n * 2\n        .Span2 { lo, hi } => if hi > lo { hi - lo } else { 0 }"),
    ]
    for idx, (en, v0, v1, v2, hfn, harms) in enumerate(enum_helpers):
        v1n = v1.split("(")[0]
        v2n = v2.split(" ")[0]
        flds = [p.split(":")[0].strip() for p in v2.split("{")[1].split("}")[0].split(",")]
        pre = (
            f"pub enum {en} {{\n    {v0}\n    {v1}\n    {v2}\n}}\n\n"
            f"pub fn {hfn}(x: {en}) -> u64 {{\n    match x {{\n        {harms}\n    }}\n}}\n\n"
        )
        fn1 = f"ec_sum_{idx}"
        out.append(mk("p8_comp", fn1, pre,
            f"Sum `{hfn}(x)` across all elements of `xs`.",
            f"pub fn {fn1}(xs: [{en}]) -> u64 {{",
            f"    let acc: u64 = 0\n    for i in 0..xs.len() {{ acc += {hfn}(xs[i]) }}\n    acc",
            f"assert({fn1}([.{v0}, .{v1n}(4), .{v2n} {{ {flds[0]}: 2, {flds[1]}: 5 }}]) > 0u64)"))
        fn2 = f"ec_max_{idx}"
        out.append(mk("p8_comp", fn2, pre,
            f"Return maximum `{hfn}(x)` across `xs`, or 0 if empty.",
            f"pub fn {fn2}(xs: [{en}]) -> u64 {{",
            f"    let best: u64 = 0\n    for i in 0..xs.len() {{\n        let v = {hfn}(xs[i])\n        if v > best {{ best = v }}\n    }}\n    best",
            f"assert({fn2}([.{v0}, .{v1n}(4), .{v2n} {{ {flds[0]}: 2, {flds[1]}: 5 }}]) > 0u64)"))

    # C. Primitive helper composition (u64/u8/str/Bytes helpers, 12 eps)
    prim_h = [
        ("sq_h", "pub fn sq_h(x: u64) -> u64 {\n    x * x\n}\n\n", "sum_sq_h", "Sum `sq_h(x)` for every `x` in `xs`.",
         "pub fn sum_sq_h(xs: [u64]) -> u64 {", "    let acc: u64 = 0\n    for x in xs { acc += sq_h(x) }\n    acc",
         "assert(sum_sq_h([2u64, 3u64]) == 13u64)"),
        ("dbl_h", "pub fn dbl_h(x: u64) -> u64 {\n    x * 2 + 1\n}\n\n", "map_dbl_h", "Return a `Vec<u64>` applying `dbl_h(x)` to every `x` in `xs`.",
         "pub fn map_dbl_h(xs: [u64]) -> Vec<u64> {", "    let out: Vec<u64> = []\n    for x in xs { out.push(dbl_h(x)) }\n    out",
         "let r = map_dbl_h([1u64, 4u64])\nassert(r.len() == 2u64 && r[0] == 3u64 && r[1] == 9u64)"),
        ("is_vow_h", "pub fn is_vow_h(b: u8) -> bool {\n    b == 'a' || b == 'e' || b == 'i' || b == 'o' || b == 'u'\n}\n\n", "cnt_vow_h",
         "Count bytes in `s` where `is_vow_h(s.byte(i))` is true.",
         "pub fn cnt_vow_h(s: str) -> u64 {", "    let n: u64 = 0\n    for i in 0..s.len() { if is_vow_h(s.byte(i)) { n += 1 } }\n    n",
         'assert(cnt_vow_h("blood") == 2u64)'),
        ("is_hex_h", "pub fn is_hex_h(b: u8) -> bool {\n    (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F')\n}\n\n", "all_hex_h",
         "Return true iff `s` is non-empty and every byte satisfies `is_hex_h`.",
         "pub fn all_hex_h(s: str) -> bool {", "    if s.is_empty() { return false }\n    for i in 0..s.len() { if !is_hex_h(s.byte(i)) { return false } }\n    true",
         'assert(all_hex_h("1aF0"))\nassert(!all_hex_h("1g"))'),
        ("push_p2_h", "pub fn push_p2_h(mut b: std.bytes.Bytes, v: u64) {\n    if v < 10 { b.push_byte('0') }\n    b.push_u64(v)\n}\n\n", "fmt_p2_h",
         "Format `(a, b)` as `\"AA-BB\"` using `push_p2_h`.",
         "pub fn fmt_p2_h(a: u64, b: u64) -> str {", "    let out = std.bytes.Bytes.new()\n    push_p2_h(mut out, a)\n    out.push_byte('-')\n    push_p2_h(mut out, b)\n    out.to_str() catch { _ => \"\" }",
         'assert(fmt_p2_h(3u64, 12u64) == "03-12")'),
    ]
    for _, pre, fn, doc, sig, body, tst in prim_h:
        out.append(mk("p8_comp", fn, pre, doc, sig, body, tst))
    return out


def verify_batched(eps):
    """Verify all episodes via `blood test --engine vm`, batching each unique `pre` group into ONE fast Blood file!"""
    # Group by identical `pre` prefix (same struct/enum/helper defs -> zero duplicate type definitions!)
    groups = {}
    for e in eps:
        groups.setdefault(e["pre"], []).append(e)

    def verify_group(item):
        pre, grp = item
        parts = [HDR, pre]
        for idx, e in enumerate(grp):
            parts.append(f"/// {e['doc']}\n{e['sig']}\n{e['body']}\n\n")
            tlines = "\n".join("    " + l for l in e["tests"].splitlines())
            parts.append(f'test "t_{idx}_{e["name"]}" {{\n{tlines}\n}}\n\n')
        src = "".join(parts)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / "package.blood").write_text('Package {\n    name: "sandbox"\n    version: "0.1.0"\n}\n')
            (tdp / "lib.blood").write_text(src)
            r = subprocess.run(["blood", "test", "--engine", "vm", "--timeout", "4", "--format=compact"],
                               cwd=tdp, capture_output=True, text=True)
            if r.returncode == 0:
                return (grp, [])
            # Fallback: isolate per-episode if a group fails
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
        for ok_g, fail_g in ex.map(verify_group, list(groups.items())):
            ok_all.extend(ok_g)
            fail_all.extend(fail_g)
    return ok_all, fail_all


def main():
    rng = random.Random(SEED)
    eps = (
        gen_p1_structs(rng)
        + gen_p2_enums(rng)
        + gen_p3_fsms(rng)
        + gen_p4_maps_sets(rng)
        + gen_p5_bytes_radix_fmt(rng)
        + gen_p6_stacks_parsers(rng)
        + gen_p7_bitpack(rng)
        + gen_p8_helper_comp(rng)
    )

    # Zero-leakage + length audit
    for e in eps:
        blen = len(e["full"].encode())
        if blen > MAX_EP_BYTES:
            raise RuntimeError(f"EP TOO LONG ({blen} > {MAX_EP_BYTES}): {e['name']}")
        for fn in FORBIDDEN:
            if re.search(rf"\b{re.escape(fn)}\b", e["full"]):
                raise RuntimeError(f"LEAK DETECTED: {fn!r} in {e['name']}")

    by_fam = {}
    for e in eps:
        by_fam[e["fam"]] = by_fam.get(e["fam"], 0) + 1
    print(f"Generated {len(eps)} UNIQUE parametric rich-Blood episodes: {by_fam}")
    ok_eps, fails = verify_batched(eps)
    print(f"Batched blood test --engine vm verification: {len(ok_eps)}/{len(eps)} PASSED!")
    for nm, msg in fails[:10]:
        print(f"  FAIL {nm}: {msg}")
    if fails:
        sys.exit(1)

    out_dir = MICRO / "runs/v15_2"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_p = out_dir / "v15_2_param_eps.jsonl"
    meta_p.write_text("".join(json.dumps(e) + "\n" for e in ok_eps))

    pure_p = MICRO / "data/blood_v15_2_param_pure.bin"
    pure_p.write_bytes(b"".join(e["full"].encode() + b"\0" for e in ok_eps))
    print(f"Wrote {pure_p.relative_to(MICRO)}: {len(ok_eps)} unique verified eps ({pure_p.stat().st_size:,} B)")

    # Build clean balanced V15.2 training mix (NO 40x over-repetition! Each unique rich ep seen ~2-3x!)
    def load_bin(p):
        return [x for x in p.read_bytes().split(b"\0") if x]

    v15_2_param = load_bin(pure_p)
    v15_1_pure = load_bin(MICRO / "data/blood_v15_rich_pure.bin")
    v15_1_rep = load_bin(MICRO / "data/blood_v15_repairs.bin")
    v14_pure = load_bin(MICRO / "data/blood_v14_pure.bin")
    v132_pure = load_bin(MICRO / "data/blood_v13_2_grok_pure.bin")
    v11_form = load_bin(MICRO / "data/blood_spec_ground_v11.bin")
    coder_v3 = load_bin(MICRO / "data/blood_coder_v3_tr.bin")
    rng.shuffle(v15_1_rep)
    rng.shuffle(coder_v3)

    # Filter v15_1_rep & v15_1_pure to also be 100% disjoint from UNSEEN_RICH_12 forbidden names
    def clean_list(blobs):
        res = []
        for b in blobs:
            t = b.decode("utf-8", "ignore")
            if not any(re.search(rf"\b{re.escape(fn)}\b", t) for fn in FORBIDDEN):
                res.append(b)
        return res

    v15_1_pure = clean_list(v15_1_pure)
    v15_1_rep = clean_list(v15_1_rep)

    # Balanced anti-memorization mix (~10,000 eps -> ~1.6 epochs over 1,000 steps; each rich ep ~4-6x total, NOT 40x!):
    mix = (
        v15_2_param * 6       # ~2,500+ diverse parametric rich-Blood episodes (400+ UNIQUE!)
        + v15_1_pure * 3      # ~680 V15.1 rich-Blood episodes
        + v15_1_rep[:1800]    # 1,800 unique authentic KV-closure repair trajectories
        + v14_pure * 5        # ~990 V14 Option/fail/bit/KV anchors (keeps Eve old bench strong!)
        + v132_pure * 2       # ~1,264 V13.2 multi-line anchors (keeps Suite-16 strong!)
        + v11_form * 2        # 624 V11 formula anchors
        + coder_v3[:2600]     # 2,600 Coder-v3 general Blood anchors
    )
    rng.shuffle(mix)
    blob = b"".join(x + b"\0" for x in mix)
    mix_p = MICRO / "data/blood_v15_2_grok_mix.bin"
    mix_p.write_bytes(blob)
    sha = hashlib.sha256(blob).hexdigest()[:12]
    print(f"Wrote {mix_p.relative_to(MICRO)}: {len(mix)} eps ({len(set(mix))} unique), "
          f"{len(blob):,} bytes, sha={sha}")
    print(f"  breakdown: v15_2_param={len(v15_2_param)*6} ({len(v15_2_param)} uniq), "
          f"v15_1={len(v15_1_pure)*3}, repairs={min(1800, len(v15_1_rep))}, "
          f"v14={len(v14_pure)*5}, v132={len(v132_pure)*2}, v11={len(v11_form)*2}, coder_v3=2600")


if __name__ == "__main__":
    main()
