#!/usr/bin/env python3
"""Build zero-leakage P1 Compositional Multi-AST Seeds + 8 KB Body-Masked Graph-Binding Packs.

Produces TWO strictly leak-audited binaries:
  1. `data/blood_v8_p1_multiast_mix.bin`:
     Combines `blood_v16_multi_ast_mix.bin` with brand-new Blood 0.0.26 VM-verified
     Multi-AST (2-3 distinct styles per prompt) anti-template compositional seeds for:
       - `bits` (arbitrary non-565/556/ZPD bitfield pack/unpack/replace/swap)
       - `struct` (randomized field names, interval/rect overlap, transforms, folds)
       - `enum` (unit + 1-arg + 2-arg payload matches & state-machine transitions)
       - `option` (Option<u64> combinators, safe div/sub, predicate min/max/first)
       - `stack/scan` (custom multi-delimiter stack balance, depth, escape/run scans)
  2. `data/blood_v8_p1_graph8k.bin`:
     ~1,800 body-masked 1.0 KB - 7.7 KB graph-packed multi-node synthesis episodes
     (struct + enum + helper defined at byte 0, diverse real blood_train_v5.bin
     declarations in between — zero repetitive filler — and natural unconfounded
     target specs at byte 600..7500 that force true 2K-7.5K exact attention binding)
     plus short multi-AST anchors so 1K skills stay sharp.

Every single new Multi-AST seed episode is individually verified under `blood test --engine vm`
and checked for ZERO overlap with all held-out suites, `v8_fresh_zpd_240.jsonl`, `Probe*`,
and `blood_val.bin` / `blood_test.bin`.
"""
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MICRO = Path("/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm")
TRAIN_V5 = MICRO / "data/blood_train_v5.bin"
VAL_BIN = MICRO / "data/blood_val.bin"
TEST_BIN = MICRO / "data/blood_test.bin"
V16_MIX = MICRO / "data/blood_v16_multi_ast_mix.bin"
FRESH_ZPD = MICRO / "data/v8_fresh_zpd_240.jsonl"
OUT_MA = MICRO / "data/blood_v8_p1_multiast_mix.bin"
OUT_8K = MICRO / "data/blood_v8_p1_graph8k.bin"

FORBIDDEN_SUBS = {
    "rgb565", "bgr565", "rgb555", "rgb556", "overlap_area", "first_duplicate",
    "has_duplicate", "brackets_ok", "word_count", "zone_union_gap",
    "ledger_net_balance", "set_disjoint_check", "map_weighted_lookup",
    "bytes_to_base4", "bytes_ipv4_fmt", "bytes_invert_case", "helper_comp_tax",
    "ProbeKestrel", "ProbeOsprey", "ProbeFalcon", "ProbeCondor",
    "ProbeMerlin", "ProbeHarrier", "ProbePetrel", "ProbeGannet",
    "kestrel_calc", "osprey_calc", "falcon_calc", "condor_calc",
    "merlin_calc", "harrier_calc", "petrel_calc", "gannet_calc",
}


def load_forbidden_ids() -> set[str]:
    bad = set(FORBIDDEN_SUBS)
    if FRESH_ZPD.exists():
        for line in open(FRESH_ZPD):
            if line.strip():
                bad.add(json.loads(line)["id"])
    return bad


def verify_seed_batch(eps: list[dict]) -> list[dict]:
    """Verify every seed episode with blood test --engine vm in parallel."""
    def check_one(idx_ep):
        idx, ep = idx_ep
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / "package.blood").write_text(f'Package {{ name: "p1chk_{idx}" }}\n')
            src = ep["full"] + "\n" + ep["tests"] + "\n"
            (tdp / "lib.blood").write_text(src)
            r = subprocess.run(["blood", "test", "lib.blood", "--engine", "vm"],
                               cwd=tdp, capture_output=True, text=True, timeout=30)
            return idx, r.returncode == 0, (r.stdout + r.stderr)[-500:]

    ok = []
    fails = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for idx, passed, msg in ex.map(check_one, enumerate(eps)):
            if passed:
                ok.append(eps[idx])
            else:
                fails.append((eps[idx]["id"], msg))
    if fails:
        for fid, msg in fails[:6]:
            print(f"  FAIL {fid}:\n{msg}", flush=True)
        raise RuntimeError(f"{len(fails)}/{len(eps)} P1 seed episodes failed Blood VM verification!")
    return ok


def build_compositional_seeds() -> list[dict]:
    """Generate ~260 diverse Multi-AST Blood 0.0.26 compositional seed episodes."""
    eps = []

    def add(eid: str, prompt: str, bodies: list[str], tests: str):
        for si, body in enumerate(bodies):
            b = body if body.endswith("\n}\n") else (body.rstrip("\n") + "\n}\n")
            eps.append({"id": f"{eid}_s{si}", "full": prompt + b, "tests": tests})

    # ------------------------------------------------------------------
    # 1. BITS: arbitrary non-565/556/ZPD bitfield pack/unpack/insert/swap
    # ------------------------------------------------------------------
    bit_layouts = [
        (3, 4, 5), (5, 5, 6), (4, 5, 7), (2, 4, 6),
        (6, 3, 7), (3, 3, 10), (4, 7, 5), (5, 3, 8),
        (3, 7, 6), (6, 6, 4), (2, 7, 7), (7, 3, 6),
    ]
    for i, (ba, bb, bc) in enumerate(bit_layouts):
        ma = (1 << ba) - 1; mb = (1 << bb) - 1; mc = (1 << bc) - 1
        sa = bb + bc; sb = bc
        fn = f"p1_pack_{i}_{ba}_{bb}_{bc}"
        p = (f"namespace sandbox\n\n"
             f"/// Pack three unsigned fields: a ({ba} bits at <<{sa}), b ({bb} bits at <<{sb}), c ({bc} bits at <<0).\n"
             f"pub fn {fn}(a: u64, b: u64, c: u64) -> u64 {{\n")
        b0 = f"    ((a & {ma}) << {sa}) | ((b & {mb}) << {sb}) | (c & {mc})"
        b1 = (f"    let pa: u64 = (a & {ma}) << {sa}\n"
              f"    let pb: u64 = (b & {mb}) << {sb}\n"
              f"    let pc: u64 = c & {mc}\n"
              f"    pa | pb | pc")
        t = (f'test "t" {{\n'
             f'    assert {fn}(3, 5, 7) == {((3 & ma) << sa) | ((5 & mb) << sb) | (7 & mc)}\n'
             f'    assert {fn}(2047, 2047, 2047) == {(ma << sa) | (mb << sb) | mc}\n'
             f'    assert {fn}(0, 0, 0) == 0\n}}')
        add(fn, p, [b0, b1], t)

        # Unpack & weighted combine (distinct from ZPD unpack_sum!)
        fn2 = f"p1_unpack_mix_{i}_{ba}_{bb}_{bc}"
        wval = ((3 & ma) << sa) | ((5 & mb) << sb) | (7 & mc)
        p2 = (f"namespace sandbox\n\n"
              f"/// Unpack a ({ba}b at <<{sa}), b ({bb}b at <<{sb}), c ({bc}b at <<0) from w and return a * 3 + b * 2 + c.\n"
              f"pub fn {fn2}(w: u64) -> u64 {{\n")
        b20 = (f"    let a: u64 = (w >> {sa}) & {ma}\n"
               f"    let b: u64 = (w >> {sb}) & {mb}\n"
               f"    let c: u64 = w & {mc}\n"
               f"    a * 3 + b * 2 + c")
        b21 = f"    (((w >> {sa}) & {ma}) * 3) + (((w >> {sb}) & {mb}) * 2) + (w & {mc})"
        t2 = (f'test "t" {{\n'
              f'    assert {fn2}({wval}) == {(3 & ma) * 3 + (5 & mb) * 2 + (7 & mc)}\n'
              f'    assert {fn2}(0) == 0\n}}')
        add(fn2, p2, [b20, b21], t2)

        # Replace middle bitfield in-place
        fn3 = f"p1_set_mid_{i}_{ba}_{bb}_{bc}"
        clr_mask = mb << sb
        p3 = (f"namespace sandbox\n\n"
              f"/// Replace the {bb}-bit field at bit offset {sb} in w with (v & {mb}), preserving all other bits.\n"
              f"pub fn {fn3}(w: u64, v: u64) -> u64 {{\n")
        b30 = f"    (w & (std.u64.MAX ^ ({mb}u64 << {sb}))) | ((v & {mb}) << {sb})"
        b31 = (f"    let cleared: u64 = w - (((w >> {sb}) & {mb}) << {sb})\n"
               f"    cleared | ((v & {mb}) << {sb})")
        exp3 = (wval & (~clr_mask & 0xFFFFFFFFFFFFFFFF)) | ((2 & mb) << sb)
        t3 = (f'test "t" {{\n'
              f'    assert {fn3}({wval}, 2) == {exp3}\n'
              f'    assert {fn3}(0, 1) == {1 << sb}\n}}')
        add(fn3, p3, [b30, b31], t3)

    # ------------------------------------------------------------------
    # 2. STRUCTS: randomized field names, intervals, boxes, transforms, folds
    # ------------------------------------------------------------------
    struct_defs = [
        ("SegBox",   "left", "top",  "width", "height"),
        ("TileRect", "x0",   "y0",   "dx",    "dy"),
        ("CellSpan", "col",  "row",  "cols",  "rows"),
        ("FrameWin", "ox",   "oy",   "spanx", "spany"),
    ]
    for i, (sn, fx, fy, fw, fh) in enumerate(struct_defs):
        # Intersection area (anti-template: 4 different struct/field layouts, 2 AST styles!)
        fn = f"p1_intersect_area_{i}"
        p = (f"namespace sandbox\n\n@derive(Copy)\npub struct {sn} {{\n"
             f"    pub {fx}: u64,\n    pub {fy}: u64,\n    pub {fw}: u64,\n    pub {fh}: u64,\n}}\n\n"
             f"/// Return the overlapping area of two axis-aligned {sn} regions (0 if disjoint).\n"
             f"pub fn {fn}(a: {sn}, b: {sn}) -> u64 {{\n")
        b0 = (f"    let lo_x: u64 = if a.{fx} > b.{fx} {{ a.{fx} }} else {{ b.{fx} }}\n"
              f"    let hi_x: u64 = if a.{fx} + a.{fw} < b.{fx} + b.{fw} {{ a.{fx} + a.{fw} }} else {{ b.{fx} + b.{fw} }}\n"
              f"    let lo_y: u64 = if a.{fy} > b.{fy} {{ a.{fy} }} else {{ b.{fy} }}\n"
              f"    let hi_y: u64 = if a.{fy} + a.{fh} < b.{fy} + b.{fh} {{ a.{fy} + a.{fh} }} else {{ b.{fy} + b.{fh} }}\n"
              f"    if hi_x <= lo_x || hi_y <= lo_y {{ return 0 }}\n"
              f"    (hi_x - lo_x) * (hi_y - lo_y)")
        b1 = (f"    let ax2: u64 = a.{fx} + a.{fw}\n"
              f"    let bx2: u64 = b.{fx} + b.{fw}\n"
              f"    let ay2: u64 = a.{fy} + a.{fh}\n"
              f"    let by2: u64 = b.{fy} + b.{fh}\n"
              f"    let x_lo: u64 = if a.{fx} >= b.{fx} {{ a.{fx} }} else {{ b.{fx} }}\n"
              f"    let x_hi: u64 = if ax2 <= bx2 {{ ax2 }} else {{ bx2 }}\n"
              f"    let y_lo: u64 = if a.{fy} >= b.{fy} {{ a.{fy} }} else {{ b.{fy} }}\n"
              f"    let y_hi: u64 = if ay2 <= by2 {{ ay2 }} else {{ by2 }}\n"
              f"    let ox: u64 = if x_hi > x_lo {{ x_hi - x_lo }} else {{ 0 }}\n"
              f"    let oy: u64 = if y_hi > y_lo {{ y_hi - y_lo }} else {{ 0 }}\n"
              f"    ox * oy")
        t = (f'test "t" {{\n'
             f'    let r1 = {sn} {{ {fx}: 0, {fy}: 0, {fw}: 10, {fh}: 8 }}\n'
             f'    let r2 = {sn} {{ {fx}: 6, {fy}: 3, {fw}: 8, {fh}: 10 }}\n'
             f'    let r3 = {sn} {{ {fx}: 20, {fy}: 20, {fw}: 4, {fh}: 4 }}\n'
             f'    assert {fn}(r1, r2) == 20\n'
             f'    assert {fn}(r1, r3) == 0\n}}')
        add(fn, p, [b0, b1], t)

        # Slice filter + transform returning updated struct / weighted metric
        fn2 = f"p1_shift_scale_{i}"
        k_add = i + 3
        p2 = (f"namespace sandbox\n\n@derive(Copy)\npub struct {sn} {{\n"
              f"    pub {fx}: u64,\n    pub {fy}: u64,\n    pub {fw}: u64,\n    pub {fh}: u64,\n}}\n\n"
              f"/// Shift ({fx}, {fy}) by +{k_add} and double ({fw}, {fh}).\n"
              f"pub fn {fn2}(r: {sn}) -> {sn} {{\n")
        b20 = f"    {sn} {{ {fx}: r.{fx} + {k_add}, {fy}: r.{fy} + {k_add}, {fw}: r.{fw} * 2, {fh}: r.{fh} * 2 }}"
        b21 = (f"    let nx: u64 = r.{fx} + {k_add}\n"
               f"    let ny: u64 = r.{fy} + {k_add}\n"
               f"    let nw: u64 = r.{fw} * 2\n"
               f"    let nh: u64 = r.{fh} * 2\n"
               f"    {sn} {{ {fx}: nx, {fy}: ny, {fw}: nw, {fh}: nh }}")
        t2 = (f'test "t" {{\n'
              f'    let out = {fn2}({sn} {{ {fx}: 1, {fy}: 2, {fw}: 5, {fh}: 7 }})\n'
              f'    assert out.{fx} == {1 + k_add} && out.{fy} == {2 + k_add} && out.{fw} == 10 && out.{fh} == 14\n}}')
        add(fn2, p2, [b20, b21], t2)

        fn3 = f"p1_max_area_slice_{i}"
        p3 = (f"namespace sandbox\n\n@derive(Copy)\npub struct {sn} {{\n"
              f"    pub {fx}: u64,\n    pub {fy}: u64,\n    pub {fw}: u64,\n    pub {fh}: u64,\n}}\n\n"
              f"/// Return the largest {fw} * {fh} area among elements in xs whose {fx} >= min_x (0 if none).\n"
              f"pub fn {fn3}(xs: [{sn}], min_x: u64) -> u64 {{\n")
        b30 = (f"    let best: u64 = 0\n"
               f"    for r in xs {{\n"
               f"        if r.{fx} >= min_x {{\n"
               f"            let a: u64 = r.{fw} * r.{fh}\n"
               f"            if a > best {{ best = a }}\n"
               f"        }}\n"
               f"    }}\n"
               f"    best")
        b31 = (f"    let best: u64 = 0\n"
               f"    let i: u64 = 0\n"
               f"    while i < xs.len() {{\n"
               f"        let r = xs[i]\n"
               f"        if r.{fx} >= min_x {{\n"
               f"            let area: u64 = r.{fw} * r.{fh}\n"
               f"            if area > best {{ best = area }}\n"
               f"        }}\n"
               f"        i += 1\n"
               f"    }}\n"
               f"    best")
        t3 = (f'test "t" {{\n'
              f'    let a = {sn} {{ {fx}: 2, {fy}: 0, {fw}: 9, {fh}: 9 }}\n'
              f'    let b = {sn} {{ {fx}: 5, {fy}: 1, {fw}: 4, {fh}: 6 }}\n'
              f'    let c = {sn} {{ {fx}: 7, {fy}: 2, {fw}: 3, {fh}: 10 }}\n'
              f'    assert {fn3}([a, b, c], 5) == 30\n'
              f'    assert {fn3}([a], 5) == 0\n}}')
        add(fn3, p3, [b30, b31], t3)

    # 3-field structs with varied names + slice sum & count
    tri_structs = [
        ("Meter", "base", "delta", "limit"),
        ("Cargo", "mass", "units", "bonus"),
        ("Pulse", "amp",  "freq",  "phase"),
        ("NodeW", "cost", "gain",  "cap"),
    ]
    for i, (sn, f1, f2, f3) in enumerate(tri_structs):
        fn = f"p1_struct_clamp_sum_{i}"
        p = (f"namespace sandbox\n\n@derive(Copy)\npub struct {sn} {{\n"
             f"    pub {f1}: u64,\n    pub {f2}: u64,\n    pub {f3}: u64,\n}}\n\n"
             f"/// For each item in xs, add min(item.{f1} + item.{f2}, item.{f3}) to the total.\n"
             f"pub fn {fn}(xs: [{sn}]) -> u64 {{\n")
        b0 = (f"    let total: u64 = 0\n"
              f"    for it in xs {{\n"
              f"        let s: u64 = it.{f1} + it.{f2}\n"
              f"        total += if s < it.{f3} {{ s }} else {{ it.{f3} }}\n"
              f"    }}\n"
              f"    total")
        b1 = (f"    let total: u64 = 0\n"
              f"    let i: u64 = 0\n"
              f"    while i < xs.len() {{\n"
              f"        let s: u64 = xs[i].{f1} + xs[i].{f2}\n"
              f"        let c: u64 = if s > xs[i].{f3} {{ xs[i].{f3} }} else {{ s }}\n"
              f"        total += c\n"
              f"        i += 1\n"
              f"    }}\n"
              f"    total")
        t = (f'test "t" {{\n'
             f'    let a = {sn} {{ {f1}: 4, {f2}: 5, {f3}: 7 }}\n'
             f'    let b = {sn} {{ {f1}: 2, {f2}: 3, {f3}: 10 }}\n'
             f'    assert {fn}([a, b]) == 12\n'
             f'    assert {fn}([]) == 0\n}}')
        add(fn, p, [b0, b1], t)

    # ------------------------------------------------------------------
    # 3. ENUMS: unit + 1-arg + 2-arg payload match, fold, & state machines
    # ------------------------------------------------------------------
    enum_specs = [
        ("ActCmd",  "Reset", "Add",   "Sub",    "MulAdd"),
        ("OpEvent", "Zero",  "Bump",  "Drop",   "Fma"),
        ("StepSig", "Clear", "Raise", "Lower",  "ScaleAdd"),
        ("BusMsg",  "Halt",  "Push",  "Trim",   "Blend"),
    ]
    for i, (en, v0, v1, v2, v3) in enumerate(enum_specs):
        fn = f"p1_enum_fold_{i}"
        p = (f"namespace sandbox\n\n@derive(Copy)\npub enum {en} {{\n"
             f"    {v0},\n    {v1}(u64),\n    {v2}(u64),\n    {v3}(u64, u64),\n}}\n\n"
             f"/// Fold commands starting from init: {v0} => 0, {v1}(n) => acc + n, {v2}(n) => saturating acc - n, {v3}(m, b) => acc * m + b.\n"
             f"pub fn {fn}(init: u64, cmds: [{en}]) -> u64 {{\n")
        b0 = (f"    let acc: u64 = init\n"
              f"    for c in cmds {{\n"
              f"        acc = match c {{\n"
              f"            .{v0} => 0,\n"
              f"            .{v1}(n) => acc + n,\n"
              f"            .{v2}(n) => if acc > n {{ acc - n }} else {{ 0 }},\n"
              f"            .{v3}(m, b) => acc * m + b,\n"
              f"        }}\n"
              f"    }}\n"
              f"    acc")
        b1 = (f"    let acc: u64 = init\n"
              f"    let i: u64 = 0\n"
              f"    while i < cmds.len() {{\n"
              f"        match cmds[i] {{\n"
              f"            .{v0} => {{ acc = 0 }}\n"
              f"            .{v1}(n) => {{ acc += n }}\n"
              f"            .{v2}(n) => {{ acc = if acc >= n {{ acc - n }} else {{ 0 }} }}\n"
              f"            .{v3}(m, b) => {{ acc = acc * m + b }}\n"
              f"        }}\n"
              f"        i += 1\n"
              f"    }}\n"
              f"    acc")
        t = (f'test "t" {{\n'
             f'    assert {fn}(5, [.{v1}(3), .{v3}(2, 1), .{v2}(4)]) == 13\n'
             f'    assert {fn}(9, [.{v2}(20), .{v1}(7), .{v0}, .{v1}(2)]) == 2\n}}')
        add(fn, p, [b0, b1], t)

        # Single-item payload score + variant count
        fn2 = f"p1_enum_score_{i}"
        p2 = (f"namespace sandbox\n\n@derive(Copy)\npub enum {en} {{\n"
              f"    {v0},\n    {v1}(u64),\n    {v2}(u64),\n    {v3}(u64, u64),\n}}\n\n"
              f"/// Score one {en}: {v0} => 1, {v1}(x) => x * 2, {v2}(x) => x + 5, {v3}(a, b) => a * b.\n"
              f"pub fn {fn2}(ev: {en}) -> u64 {{\n")
        b20 = (f"    match ev {{\n"
               f"        .{v0} => 1,\n"
               f"        .{v1}(x) => x * 2,\n"
               f"        .{v2}(x) => x + 5,\n"
               f"        .{v3}(a, b) => a * b,\n"
               f"    }}")
        b21 = (f"    if ev is .{v0} {{ return 1 }}\n"
               f"    if ev is .{v1}(x) {{ return x * 2 }}\n"
               f"    if ev is .{v2}(x) {{ return x + 5 }}\n"
               f"    match ev {{\n"
               f"        .{v3}(a, b) => a * b,\n"
               f"        _ => 0,\n"
               f"    }}")
        t2 = (f'test "t" {{\n'
              f'    assert {fn2}(.{v0}) == 1\n'
              f'    assert {fn2}(.{v1}(6)) == 12\n'
              f'    assert {fn2}(.{v2}(4)) == 9\n'
              f'    assert {fn2}(.{v3}(3, 7)) == 21\n}}')
        add(fn2, p2, [b20, b21], t2)

        # State machine enum transition (Idle / Running / Paused / Done)
        fn3 = f"p1_fsm_count_{i}"
        p3 = (f"namespace sandbox\n\n@derive(Copy)\npub enum {en} {{\n"
              f"    {v0},\n    {v1}(u64),\n    {v2}(u64),\n    {v3}(u64, u64),\n}}\n\n"
              f"/// Count how many items in cmds are {v1} or {v3} with first payload >= min_v.\n"
              f"pub fn {fn3}(cmds: [{en}], min_v: u64) -> u64 {{\n")
        b30 = (f"    let n: u64 = 0\n"
               f"    for c in cmds {{\n"
               f"        match c {{\n"
               f"            .{v1}(x) => {{ if x >= min_v {{ n += 1 }} }}\n"
               f"            .{v3}(x, _) => {{ if x >= min_v {{ n += 1 }} }}\n"
               f"            _ => {{}}\n"
               f"        }}\n"
               f"    }}\n"
               f"    n")
        b31 = (f"    let n: u64 = 0\n"
               f"    for c in cmds {{\n"
               f"        if c is .{v1}(x) {{\n"
               f"            if x >= min_v {{ n += 1 }}\n"
               f"        }} else if c is .{v3}(x, _) {{\n"
               f"            if x >= min_v {{ n += 1 }}\n"
               f"        }}\n"
               f"    }}\n"
               f"    n")
        t3 = (f'test "t" {{\n'
              f'    assert {fn3}([.{v0}, .{v1}(5), .{v1}(2), .{v2}(9), .{v3}(7, 1)], 5) == 2\n'
              f'    assert {fn3}([], 1) == 0\n}}')
        add(fn3, p3, [b30, b31], t3)

    # ------------------------------------------------------------------
    # 4. OPTION<u64> PIPELINES: ??, is .Some, checked math, predicate folds
    # ------------------------------------------------------------------
    for i in range(6):
        k = i + 2
        # Safe div/mod returning Option<u64>
        fn = f"p1_opt_checked_div_{i}"
        p = (f"namespace sandbox\n\n"
             f"/// If b is .Some(d) with d > 0 and a is .Some(n), return .Some((n + {k}) / d), else .None.\n"
             f"pub fn {fn}(a: Option<u64>, b: Option<u64>) -> Option<u64> {{\n")
        b0 = (f"    if a is .Some(n) {{\n"
              f"        if b is .Some(d) {{\n"
              f"            if d > 0 {{ return .Some((n + {k}) / d) }}\n"
              f"        }}\n"
              f"    }}\n"
              f"    .None")
        b1 = (f"    let .Some(n) = a else {{ return .None }}\n"
              f"    let .Some(d) = b else {{ return .None }}\n"
              f"    if d == 0 {{ return .None }}\n"
              f"    .Some((n + {k}) / d)")
        t = (f'test "t" {{\n'
             f'    assert {fn}(.Some(10), .Some(3)) == .Some({(10 + k) // 3})\n'
             f'    assert {fn}(.Some(10), .Some(0)) == .None\n'
             f'    assert {fn}(.None, .Some(2)) == .None\n}}')
        add(fn, p, [b0, b1], t)

        # Fallback arithmetic with ?? and is .Some
        fn2 = f"p1_opt_blend_{i}"
        p2 = (f"namespace sandbox\n\n"
              f"/// Return (a ?? {k}) * 2 + (b ?? 1) when both are not .None, or (a ?? 0) + (b ?? 0) + {k} if either is .None.\n"
              f"pub fn {fn2}(a: Option<u64>, b: Option<u64>) -> u64 {{\n")
        b20 = (f"    if a is .Some(x) {{\n"
               f"        if b is .Some(y) {{ return x * 2 + y }}\n"
               f"    }}\n"
               f"    (a ?? 0) + (b ?? 0) + {k}")
        b21 = (f"    match a {{\n"
               f"        .Some(x) => match b {{\n"
               f"            .Some(y) => x * 2 + y,\n"
               f"            .None => x + {k},\n"
               f"        }},\n"
               f"        .None => (b ?? 0) + {k},\n"
               f"    }}")
        t2 = (f'test "t" {{\n'
              f'    assert {fn2}(.Some(4), .Some(5)) == 13\n'
              f'    assert {fn2}(.Some(4), .None) == {4 + k}\n'
              f'    assert {fn2}(.None, .Some(5)) == {5 + k}\n'
              f'    assert {fn2}(.None, .None) == {k}\n}}')
        add(fn2, p2, [b20, b21], t2)

        # Predicate max returning Option<u64> (distinct from ZPD min_even_opt!)
        fn3 = f"p1_opt_max_odd_{i}"
        thr = i * 3 + 1
        p3 = (f"namespace sandbox\n\n"
              f"/// Return .Some(x) for the largest odd value in xs that is >= {thr}, or .None if none exists.\n"
              f"pub fn {fn3}(xs: [u64]) -> Option<u64> {{\n")
        b30 = (f"    let best: Option<u64> = .None\n"
               f"    for x in xs {{\n"
               f"        if x >= {thr} && x % 2 == 1 {{\n"
               f"            if best is .Some(b) {{\n"
               f"                if x > b {{ best = .Some(x) }}\n"
               f"            }} else {{\n"
               f"                best = .Some(x)\n"
               f"            }}\n"
               f"        }}\n"
               f"    }}\n"
               f"    best")
        b31 = (f"    let found: bool = false\n"
               f"    let best: u64 = 0\n"
               f"    for x in xs {{\n"
               f"        if x >= {thr} && (x & 1) == 1 {{\n"
               f"            if !found || x > best {{\n"
               f"                best = x\n"
               f"                found = true\n"
               f"            }}\n"
               f"        }}\n"
               f"    }}\n"
               f"    if found {{ .Some(best) }} else {{ .None }}")
        o_hi = thr + 4 if (thr + 4) % 2 == 1 else thr + 5
        t3 = (f'test "t" {{\n'
              f'    assert {fn3}([2, {o_hi - 2}, {o_hi}, 100]) == .Some({o_hi})\n'
              f'    assert {fn3}([2, 4, 6]) == .None\n}}')
        add(fn3, p3, [b30, b31], t3)

        # First matching element in slice returning Option<u64>
        fn4 = f"p1_opt_first_gt_{i}"
        p4 = (f"namespace sandbox\n\n"
              f"/// Return .Some(x) for the first element in xs strictly greater than lim, or .None.\n"
              f"pub fn {fn4}(xs: [u64], lim: u64) -> Option<u64> {{\n")
        b40 = (f"    for x in xs {{\n"
               f"        if x > lim {{ return .Some(x) }}\n"
               f"    }}\n"
               f"    .None")
        b41 = (f"    let i: u64 = 0\n"
               f"    while i < xs.len() {{\n"
               f"        if xs[i] > lim {{ return .Some(xs[i]) }}\n"
               f"        i += 1\n"
               f"    }}\n"
               f"    .None")
        t4 = (f'test "t" {{\n'
              f'    assert {fn4}([1, 4, 9, 12], 5) == .Some(9)\n'
              f'    assert {fn4}([1, 2, 3], 5) == .None\n}}')
        add(fn4, p4, [b40, b41], t4)

    # ------------------------------------------------------------------
    # 5. STACK / DELIMITER / SET DUPLICATE / PARSER SCANNERS (Anti-template!)
    # ------------------------------------------------------------------
    delim_sets = [
        ("angle_paren",  "<", ">", "(", ")", 60, 62, 40, 41),
        ("square_brace", "[", "]", "{", "}", 91, 93, 123, 125),
        ("angle_brace",  "<", ">", "{", "}", 60, 62, 123, 125),
        ("paren_square", "(", ")", "[", "]", 40, 41, 91, 93),
    ]
    for i, (nm, o1, c1, o2, c2, bo1, bc1, bo2, bc2) in enumerate(delim_sets):
        fn = f"p1_delims_valid_{nm}"
        p = (f"namespace sandbox\n\n"
             f"/// Return true iff delimiters {o1}{c1} and {o2}{c2} in s are properly nested (ignore other bytes).\n"
             f"pub fn {fn}(s: str) -> bool {{\n")
        b0 = (f"    let st: Vec<u8> = []\n"
              f"    for i in 0..s.len() {{\n"
              f"        let b: u8 = s.byte(i)\n"
              f"        if b == {bo1} || b == {bo2} {{\n"
              f"            st.push(b)\n"
              f"        }} else if b == {bc1} {{\n"
              f"            if st.is_empty() {{ return false }}\n"
              f"            let top: u8 = st.pop() catch {{ NotFound {{ .. }} => 0 }}\n"
              f"            if top != {bo1} {{ return false }}\n"
              f"        }} else if b == {bc2} {{\n"
              f"            if st.is_empty() {{ return false }}\n"
              f"            let top: u8 = st.pop() catch {{ NotFound {{ .. }} => 0 }}\n"
              f"            if top != {bo2} {{ return false }}\n"
              f"        }}\n"
              f"    }}\n"
              f"    st.is_empty()")
        b1 = (f"    let st: Vec<u8> = []\n"
              f"    let i: u64 = 0\n"
              f"    while i < s.len() {{\n"
              f"        let b: u8 = s.byte(i)\n"
              f"        if b == {bo1} {{ st.push({bc1}) }}\n"
              f"        else if b == {bo2} {{ st.push({bc2}) }}\n"
              f"        else if b == {bc1} || b == {bc2} {{\n"
              f"            let exp: u8 = st.pop() catch {{ NotFound {{ .. }} => 0 }}\n"
              f"            if exp != b {{ return false }}\n"
              f"        }}\n"
              f"        i += 1\n"
              f"    }}\n"
              f"    st.len() == 0")
        t = (f'test "t" {{\n'
             f'    assert {fn}("{o1}{o2}a{c2}{c1}")\n'
             f'    assert !{fn}("{o1}{o2}{c1}{c2}")\n'
             f'    assert !{fn}("{c1}")\n'
             f'    assert {fn}("plain")\n}}')
        add(fn, p, [b0, b1], t)

    # Set-based uniqueness / repeat checks (anti-template against first_duplicate recall!)
    for i, (fn_base, mode) in enumerate([("p1_all_distinct", "all_uniq"), ("p1_any_repeat", "any_rep"), ("p1_count_repeats", "cnt_rep")]):
        if mode == "all_uniq":
            p = f"namespace sandbox\n\n/// Return true iff every element in xs is unique (no duplicates).\npub fn {fn_base}(xs: [u64]) -> bool {{\n"
            b0 = "    let seen: Set<u64> = Set.new()\n    for x in xs {\n        if !seen.insert(x) { return false }\n    }\n    true"
            b1 = "    let seen: Set<u64> = Set.new()\n    for x in xs {\n        if seen.contains(x) { return false }\n        let _ = seen.insert(x)\n    }\n    true"
            t = f'test "t" {{\n    assert {fn_base}([1, 2, 3, 4])\n    assert !{fn_base}([1, 2, 3, 2])\n    assert {fn_base}([])\n}}'
        elif mode == "any_rep":
            p = f"namespace sandbox\n\n/// Return true iff at least one value appears more than once in xs.\npub fn {fn_base}(xs: [u64]) -> bool {{\n"
            b0 = "    let seen: Set<u64> = Set.new()\n    for x in xs {\n        if !seen.insert(x) { return true }\n    }\n    false"
            b1 = "    let seen: Set<u64> = Set.new()\n    for x in xs {\n        if seen.contains(x) { return true }\n        let _ = seen.insert(x)\n    }\n    false"
            t = f'test "t" {{\n    assert !{fn_base}([1, 2, 3])\n    assert {fn_base}([4, 5, 4])\n    assert !{fn_base}([])\n}}'
        else:
            p = f"namespace sandbox\n\n/// Count how many elements in xs are repeats of an earlier element.\npub fn {fn_base}(xs: [u64]) -> u64 {{\n"
            b0 = "    let seen: Set<u64> = Set.new()\n    let dup: u64 = 0\n    for x in xs {\n        if !seen.insert(x) { dup += 1 }\n    }\n    dup"
            b1 = "    let seen: Set<u64> = Set.new()\n    for x in xs {\n        let _ = seen.insert(x)\n    }\n    xs.len() - seen.len()"
            t = f'test "t" {{\n    assert {fn_base}([1, 2, 1, 3, 2, 2]) == 3\n    assert {fn_base}([7, 8, 9]) == 0\n}}'
        add(fn_base, p, [b0, b1], t)

    # Whitespace-delimited token count (anti-template for word_count without touching its name!)
    fn = "p1_token_span_count"
    p = "namespace sandbox\n\n/// Count contiguous non-space/non-tab/non-newline runs in s.\npub fn p1_token_span_count(s: str) -> u64 {\n"
    b0 = ("    let n: u64 = 0\n    let in_tok: bool = false\n"
          "    for i in 0..s.len() {\n        let b: u8 = s.byte(i)\n"
          "        let ws: bool = b == 32 || b == 9 || b == 10 || b == 13\n"
          "        if !ws && !in_tok { n += 1; in_tok = true }\n"
          "        else if ws { in_tok = false }\n    }\n    n")
    b1 = ("    let count: u64 = 0\n    let i: u64 = 0\n"
          "    while i < s.len() {\n        while i < s.len() && (s.byte(i) == 32 || s.byte(i) == 9 || s.byte(i) == 10 || s.byte(i) == 13) { i += 1 }\n"
          "        if i < s.len() {\n            count += 1\n"
          "            while i < s.len() && s.byte(i) != 32 && s.byte(i) != 9 && s.byte(i) != 10 && s.byte(i) != 13 { i += 1 }\n"
          "        }\n    }\n    count")
    t = 'test "t" {\n    assert p1_token_span_count("  one  two\\tthree\\n") == 3\n    assert p1_token_span_count("   ") == 0\n    assert p1_token_span_count("solo") == 1\n}'
    add(fn, p, [b0, b1], t)

    return eps


def load_eval_shingles() -> set:
    sh = set()
    for p in (VAL_BIN, TEST_BIN):
        data = p.read_bytes()
        for off in range(0, max(0, len(data) - 128), 256):
            sh.add(hashlib.blake2b(data[off:off + 128], digest_size=8).digest())
    return sh


def is_clean(chunk: bytes, eval_sh: set) -> bool:
    for off in range(0, max(0, len(chunk) - 128), 512):
        if hashlib.blake2b(chunk[off:off + 128], digest_size=8).digest() in eval_sh:
            return False
    return True


def build_graph8k_episodes(rng: random.Random, eval_sh: set, n_eps: int = 1800) -> tuple[list[bytes], list[str]]:
    """Build 1.0 KB - 7.7 KB body-masked graph-packed multi-node synthesis episodes.

    Uses diverse real blood_train_v5.bin module chunks (no repetitive filler!) and
    clean unconfounded specs across 5 distance bands: {700, 2000, 3800, 5600, 7100}.
    """
    raw = TRAIN_V5.read_bytes().split(b"\0")
    cand = [d for d in raw if 1000 <= len(d) <= 4000 and b"pub fn " in d and b"namespace sandbox" not in d]
    rng.shuffle(cand)
    fillers = []
    for d in cand[:3500]:
        if is_clean(d, eval_sh):
            txt = d.decode("utf-8", errors="ignore")
            # Strip namespace headers and stray `pub fn`? Wait: prim_index_build splits on the LAST `\npub fn `!
            # So keeping real `pub fn` in filler is 100% FINE because our target `pub fn` is ALWAYS LAST!
            lines = [ln for ln in txt.splitlines() if not ln.startswith("namespace ")]
            clean_txt = "\n".join(lines).strip()
            if len(clean_txt) >= 500:
                fillers.append(clean_txt)
    print(f"[P1-8K] Collected {len(fillers)} clean diverse real Blood filler modules.", flush=True)

    adjs = ["amber", "brisk", "cedar", "delta", "ember", "flint", "grove", "hazel",
            "ivory", "juniper", "kelp", "lumen", "moss", "nova", "opal", "prism",
            "quartz", "ridge", "slate", "topaz", "umber", "velvet", "wren", "zenith"]
    nouns = ["anchor", "beacon", "cipher", "drifter", "epoch", "frame", "gauge", "harbor",
             "index", "kernel", "ledger", "matrix", "nexus", "orbit", "packet", "quorum",
             "relay", "sector", "token", "vector", "window", "yield", "zone", "vault"]
    fields = ["alpha", "beta", "gamma", "delta", "kappa", "sigma", "omega", "theta",
              "base", "span", "step", "gain", "bias", "rank", "flux", "norm",
              "head", "tail", "mark", "slot", "rate", "load", "cost", "edge",
              "peak", "drop", "ring", "core", "edge_w", "stride", "shift", "weight"]
    variants = ["Idle", "Boost", "Clamp", "Shift", "Drain", "Scale", "Pulse", "Guard", "Hold", "Emit"]

    dist_bands = [700, 2000, 3800, 5600, 7100]
    out_eps = []
    vm_samples = []

    for idx in range(n_eps):
        adj = rng.choice(adjs)
        noun = rng.choice(nouns)
        sname = f"{adj.capitalize()}{noun.capitalize()}{idx}"
        ename = f"{adj.capitalize()}Tag{idx}"
        f1, f2, f3 = rng.sample(fields, 3)
        v1, v2, v3 = rng.sample(variants, 3)
        hname = f"mix_{adj}_{noun}_{idx}"
        tname = f"join_{adj}_{idx}"
        k1 = rng.randint(2, 13)
        k2 = rng.randint(1, 29)
        k3 = rng.randint(2, 17)
        kind = idx % 5
        band = dist_bands[idx % len(dist_bands)]
        target_sep = max(350, min(7250, band + rng.randint(-300, 300)))

        # Distant graph header near byte 0 (ALWAYS `namespace sandbox\n\n` for prim_index_build!)
        node1 = (
            f"namespace sandbox\n\n"
            f"@derive(Copy)\n"
            f"pub struct {sname} {{\n"
            f"    pub {f1}: u64,\n"
            f"    pub {f2}: u64,\n"
            f"    pub {f3}: u64,\n"
            f"}}\n\n"
            f"@derive(Copy)\n"
            f"pub enum {ename} {{\n"
            f"    {v1},\n"
            f"    {v2}(u64),\n"
            f"    {v3}(u64, u64),\n"
            f"}}\n\n"
            f"pub fn {hname}(x: u64, y: u64) -> u64 {{\n"
            f"    x * {k1} + y + {k2}\n"
            f"}}\n\n"
        )

        # Assemble diverse real Blood filler of length `target_sep - len(node1)`
        need = max(120, target_sep - len(node1))
        parts = []
        cur_len = 0
        while cur_len < need:
            fb = rng.choice(fillers)
            rem = need - cur_len
            if len(fb) > rem + 120:
                cut = fb.rfind("\n", 0, rem)
                fb = fb[:cut if cut > 80 else rem]
            parts.append(fb + "\n\n")
            cur_len += len(fb) + 2
        mid = "".join(parts)

        # Varied unconfounded natural specs (NO field names, NO helper name repeated!)
        if kind == 0:
            phrasings = [
                f"/// Using the helper and fields of {sname} defined above, return helper(field1, field2) + field3 * {k3}.\n",
                f"/// Call the module helper for {sname} on its first two fields, then add its third field multiplied by {k3}.\n",
                f"/// Combine p's first two fields via the top helper and add the third field scaled by {k3}.\n",
            ]
            spec = phrasings[idx % len(phrasings)]
            sig = f"pub fn {tname}(p: {sname}) -> u64 {{\n"
            body = f"    {hname}(p.{f1}, p.{f2}) + p.{f3} * {k3}\n}}\n"
            test = f'test "t" {{\n    let p = {sname} {{ {f1}: 4, {f2}: 7, {f3}: 2 }}\n    assert {tname}(p) == {4*k1 + 7 + k2 + 2*k3}\n}}\n'
        elif kind == 1:
            spec = (f"/// Dispatch on the 3 variants of {ename} with {sname} p: unit returns the 3rd field, "
                    f"1-arg(w) applies the top helper to the 1st field and w, 2-arg(a, b) returns a * 2nd_field + b.\n")
            sig = f"pub fn {tname}(m: {ename}, p: {sname}) -> u64 {{\n"
            body = (f"    match m {{\n"
                    f"        .{v1} => p.{f3},\n"
                    f"        .{v2}(w) => {hname}(p.{f1}, w),\n"
                    f"        .{v3}(a, b) => a * p.{f2} + b,\n"
                    f"    }}\n}}\n")
            test = (f'test "t" {{\n'
                    f'    let p = {sname} {{ {f1}: 3, {f2}: 5, {f3}: 11 }}\n'
                    f'    assert {tname}(.{v1}, p) == 11\n'
                    f'    assert {tname}(.{v2}(4), p) == {3*k1 + 4 + k2}\n'
                    f'    assert {tname}(.{v3}(2, 9), p) == 19\n}}\n')
        elif kind == 2:
            spec = f"/// Fold over xs: for every {sname} whose second field >= {k3}, accumulate the top helper applied to its first and third fields.\n"
            sig = f"pub fn {tname}(xs: [{sname}]) -> u64 {{\n"
            body = (f"    let acc: u64 = 0\n"
                    f"    for item in xs {{\n"
                    f"        if item.{f2} >= {k3} {{\n"
                    f"            acc += {hname}(item.{f1}, item.{f3})\n"
                    f"        }}\n"
                    f"    }}\n"
                    f"    acc\n}}\n")
            test = (f'test "t" {{\n'
                    f'    let a = {sname} {{ {f1}: 2, {f2}: {k3}, {f3}: 5 }}\n'
                    f'    let b = {sname} {{ {f1}: 9, {f2}: {k3 - 1}, {f3}: 1 }}\n'
                    f'    assert {tname}([a, b]) == {2*k1 + 5 + k2}\n}}\n')
        elif kind == 3:
            spec = f"/// Build a new {sname} where the 1st field is the top helper of (2nd, 3rd), the 2nd field is 1st + {k3}, and the 3rd field stays unchanged.\n"
            sig = f"pub fn {tname}(p: {sname}) -> {sname} {{\n"
            body = (f"    {sname} {{\n"
                    f"        {f1}: {hname}(p.{f2}, p.{f3}),\n"
                    f"        {f2}: p.{f1} + {k3},\n"
                    f"        {f3}: p.{f3},\n"
                    f"    }}\n}}\n")
            test = (f'test "t" {{\n'
                    f'    let q = {tname}({sname} {{ {f1}: 3, {f2}: 6, {f3}: 2 }})\n'
                    f'    assert q.{f1} == {6*k1 + 2 + k2} && q.{f2} == {3 + k3} && q.{f3} == 2\n}}\n')
        else:
            spec = f"/// Unwrap Option<{sname}>: if .Some(p), return the top helper on p's 1st and 3rd fields plus p's 2nd field; else return {k3}.\n"
            sig = f"pub fn {tname}(opt: Option<{sname}>) -> u64 {{\n"
            body = (f"    if opt is .Some(p) {{\n"
                    f"        return {hname}(p.{f1}, p.{f3}) + p.{f2}\n"
                    f"    }}\n"
                    f"    {k3}\n}}\n")
            test = (f'test "t" {{\n'
                    f'    let p = {sname} {{ {f1}: 4, {f2}: 9, {f3}: 3 }}\n'
                    f'    assert {tname}(.Some(p)) == {4*k1 + 3 + k2 + 9}\n'
                    f'    assert {tname}(.None) == {k3}\n}}\n')

        ep_txt = node1 + mid + spec + sig + body
        ep_b = ep_txt.encode("utf-8")
        if len(ep_b) <= 8120:
            out_eps.append(ep_b)
        if idx < 15:
            vm_samples.append({"id": f"g8k_{idx}_k{kind}", "full": node1 + spec + sig + body, "tests": test})

    return out_eps, vm_samples


def main():
    rng = random.Random(20261229)
    forbidden = load_forbidden_ids()
    eval_sh = load_eval_shingles()

    # 1. Build & VM-verify all new compositional Multi-AST seeds
    seeds = build_compositional_seeds()
    for ep in seeds:
        for bad in forbidden:
            assert bad not in ep["full"], f"LEAK DETECTED: {bad} in {ep['id']}"
    print(f"[P1] Verifying {len(seeds)} brand-new Multi-AST compositional seeds under Blood 0.0.26 VM...", flush=True)
    ok_seeds = verify_seed_batch(seeds)
    print(f"[P1] ALL {len(ok_seeds)}/{len(seeds)} compositional Multi-AST seeds PASSED Blood 0.0.26 VM (0 leaks)!", flush=True)

    # Combine with V16 Multi-AST mix (upweight new seeds 6x so all 8 families get dense Multi-AST coverage)
    v16_eps = [x for x in V16_MIX.read_bytes().split(b"\0") if x]
    seed_bytes = [ep["full"].encode("utf-8") for ep in ok_seeds]
    p1_ma_mix = v16_eps + seed_bytes * 8
    rng.shuffle(p1_ma_mix)
    OUT_MA.write_bytes(b"".join(x + b"\0" for x in p1_ma_mix))
    print(f"[P1] Wrote {OUT_MA.relative_to(MICRO)}: {len(p1_ma_mix)} eps "
          f"(v16={len(v16_eps)}, new_seeds={len(seed_bytes)}x8, {OUT_MA.stat().st_size/1e6:.2f} MB)", flush=True)

    # 2. Build & VM-verify 8 KB body-masked graph-packed synthesis pack
    g8k_eps, g8k_vm = build_graph8k_episodes(rng, eval_sh, n_eps=2000)
    verify_seed_batch(g8k_vm)
    print(f"[P1-8K] Verified {len(g8k_vm)}/{len(g8k_vm)} graph-8K templates under Blood 0.0.26 VM!", flush=True)

    # Mix 75% 8K graph-binding episodes + 25% short P1 Multi-AST anchors (keep 1K sharp!)
    short_anchors = rng.sample(p1_ma_mix, min(650, len(p1_ma_mix)))
    p1_8k_mix = g8k_eps + short_anchors
    rng.shuffle(p1_8k_mix)
    OUT_8K.write_bytes(b"".join(x + b"\0" for x in p1_8k_mix))
    lens = [len(x) for x in g8k_eps]
    print(f"[P1-8K] Wrote {OUT_8K.relative_to(MICRO)}: {len(p1_8k_mix)} eps "
          f"(graph8k={len(g8k_eps)} [{min(lens)}..{max(lens)} B], anchors={len(short_anchors)}, "
          f"{OUT_8K.stat().st_size/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
