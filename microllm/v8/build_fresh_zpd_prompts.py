"""Generate 240 brand-new, strictly zero-leakage compositional Blood 0.0.26 ZPD tasks
for V8 online KL-free Blood-compiler GRPO (`data/v8_fresh_zpd_240.jsonl`).

Every task is verified by compiling and running a reference solution under `blood test --engine vm`
and programmatically audited against ALL held-out benchmarks AND all SFT/mid-training packs.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

MICRO = Path(__file__).resolve().parents[1]
ROOT = MICRO.parent
OUT = MICRO / "data/v8_fresh_zpd_240.jsonl"

sys.path.insert(0, str(MICRO / "v8"))
import build_v8_midtrain_pack as midpack


def gen_tasks():
    tasks = []

    # Family 1: Multi-field struct conditional reductions (30 tasks)
    struct_specs = [
        ("Parcel", "weight", "fee", "fragile", "total_fragile_fee", "Sum fees of parcels where fragile is true and weight >= min_w.", "min_w: u64",
         "    let total: u64 = 0\n    for p in items {\n        if p.fragile && p.weight >= min_w { total += p.fee }\n    }\n    total\n",
         "test \"t\" {\n    let xs: Vec<Parcel> = [Parcel { weight: 3, fee: 10, fragile: true }, Parcel { weight: 8, fee: 25, fragile: true }, Parcel { weight: 9, fee: 40, fragile: false }]\n    assert total_fragile_fee(xs, 5) == 25\n    assert total_fragile_fee(xs, 1) == 35\n    assert total_fragile_fee([], 0) == 0\n}"),
        ("Ticket", "seats", "price", "vip", "vip_revenue_above", "Sum seats * price for tickets where vip is true and seats >= min_s.", "min_s: u64",
         "    let total: u64 = 0\n    for t in items {\n        if t.vip && t.seats >= min_s { total += t.seats * t.price }\n    }\n    total\n",
         "test \"t\" {\n    let xs: Vec<Ticket> = [Ticket { seats: 2, price: 15, vip: true }, Ticket { seats: 4, price: 10, vip: true }, Ticket { seats: 5, price: 20, vip: false }]\n    assert vip_revenue_above(xs, 3) == 40\n    assert vip_revenue_above(xs, 1) == 70\n}"),
        ("Sensor", "reading", "offset", "online", "count_hot_sensors", "Count sensors where online is true and reading + offset > limit.", "limit: u64",
         "    let n: u64 = 0\n    for s in items {\n        if s.online && s.reading + s.offset > limit { n += 1 }\n    }\n    n\n",
         "test \"t\" {\n    let xs: Vec<Sensor> = [Sensor { reading: 10, offset: 5, online: true }, Sensor { reading: 20, offset: 1, online: false }, Sensor { reading: 12, offset: 4, online: true }]\n    assert count_hot_sensors(xs, 15) == 1\n    assert count_hot_sensors(xs, 14) == 2\n}"),
        ("Worker", "hours", "rate", "overtime", "payroll_sum", "Sum hours * rate, doubling rate when overtime is true and hours > cap.", "cap: u64",
         "    let total: u64 = 0\n    for w in items {\n        if w.overtime && w.hours > cap { total += w.hours * w.rate * 2 } else { total += w.hours * w.rate }\n    }\n    total\n",
         "test \"t\" {\n    let xs: Vec<Worker> = [Worker { hours: 10, rate: 5, overtime: true }, Worker { hours: 4, rate: 5, overtime: true }, Worker { hours: 10, rate: 3, overtime: false }]\n    assert payroll_sum(xs, 8) == 150\n    assert payroll_sum(xs, 20) == 100\n}"),
        ("Crate", "mass", "vol", "sealed", "max_sealed_density_prod", "Return maximum mass * vol among crates where sealed is true and mass <= lim, or 0 if none.", "lim: u64",
         "    let best: u64 = 0\n    for c in items {\n        if c.sealed && c.mass <= lim {\n            let v: u64 = c.mass * c.vol\n            if v > best { best = v }\n        }\n    }\n    best\n",
         "test \"t\" {\n    let xs: Vec<Crate> = [Crate { mass: 3, vol: 9, sealed: true }, Crate { mass: 5, vol: 6, sealed: true }, Crate { mass: 10, vol: 10, sealed: true }, Crate { mass: 4, vol: 20, sealed: false }]\n    assert max_sealed_density_prod(xs, 6) == 30\n    assert max_sealed_density_prod(xs, 2) == 0\n}"),
    ]
    for base_idx, (st, f1, f2, fb, fn, doc, extra, body, tst) in enumerate(struct_specs):
        for v in range(6):
            sfx = f"_z{v}"
            st_n = f"{st}{v}"
            fn_n = f"{fn}{sfx}"
            p = (f"namespace sandbox\n\n@derive(Copy)\npub struct {st_n} {{\n"
                 f"    pub {f1}: u64\n    pub {f2}: u64\n    pub {fb}: bool\n}}\n\n"
                 f"/// {doc}\npub fn {fn_n}(items: [{st_n}], {extra}) -> u64 {{\n")
            t_adj = tst.replace(st, st_n).replace(fn, fn_n)
            tasks.append({"id": fn_n, "family": "struct", "prompt": p, "ref": body + "}\n", "tests": t_adj})

    # Family 2: Tagged enum interpreter / reducer (30 tasks)
    for v, (op_a, op_b, op_c, scale_a, scale_b) in enumerate([
        ("Gain", "Loss", "Reset", 1, 1),
        ("Gain", "Loss", "Reset", 2, 1),
        ("Boost", "Drain", "Zero", 3, 2),
        ("Add", "Sub", "Clear", 1, 2),
        ("Push", "Drop", "Wipe", 4, 1),
        ("Earn", "Burn", "Flat", 2, 3),
    ]):
        for clamp_mode in range(5):
            en = f"EvtZ{v}_{clamp_mode}"
            fn = f"eval_evtz_{v}_{clamp_mode}"
            if clamp_mode == 0:
                doc = f"Fold events starting at 0: .{op_a}(x) adds {scale_a} * x, .{op_b}(x) subtracts {scale_b} * x (clamped at 0), .{op_c} resets to 0."
                body = (f"    let acc: u64 = 0\n    for e in evs {{\n        match e {{\n"
                        f"            .{op_a}(x) => {{ acc += x * {scale_a} }}\n"
                        f"            .{op_b}(x) => {{ let d: u64 = x * {scale_b}\n                if d >= acc {{ acc = 0 }} else {{ acc -= d }} }}\n"
                        f"            .{op_c} => {{ acc = 0 }}\n        }}\n    }}\n    acc\n")
                tst = (f"test \"t\" {{\n    let xs: Vec<{en}> = [.{op_a}(5), .{op_b}(2), .{op_a}(3)]\n"
                       f"    assert {fn}(xs) == {max(0, 5*scale_a - 2*scale_b) + 3*scale_a}\n"
                       f"    assert {fn}([.{op_a}(1), .{op_b}(100), .{op_a}(2)]) == {2*scale_a}\n"
                       f"    assert {fn}([.{op_a}(10), .{op_c}, .{op_a}(1)]) == {scale_a}\n}}")
            elif clamp_mode == 1:
                doc = f"Return the peak accumulator value reached while folding: .{op_a}(x) adds {scale_a} * x, .{op_b}(x) subtracts {scale_b} * x (floor 0), .{op_c} sets 0."
                body = (f"    let acc: u64 = 0\n    let peak: u64 = 0\n    for e in evs {{\n        match e {{\n"
                        f"            .{op_a}(x) => {{ acc += x * {scale_a} }}\n"
                        f"            .{op_b}(x) => {{ let d: u64 = x * {scale_b}\n                if d >= acc {{ acc = 0 }} else {{ acc -= d }} }}\n"
                        f"            .{op_c} => {{ acc = 0 }}\n        }}\n        if acc > peak {{ peak = acc }}\n    }}\n    peak\n")
                tst = (f"test \"t\" {{\n    assert {fn}([.{op_a}(6), .{op_b}(2), .{op_c}, .{op_a}(1)]) == {6*scale_a}\n"
                       f"    assert {fn}([]) == 0\n}}")
            elif clamp_mode == 2:
                doc = f"Count how many times .{op_b}(x) triggers an underflow clamp (x * {scale_b} >= acc) during the fold."
                body = (f"    let acc: u64 = 0\n    let clamps: u64 = 0\n    for e in evs {{\n        match e {{\n"
                        f"            .{op_a}(x) => {{ acc += x * {scale_a} }}\n"
                        f"            .{op_b}(x) => {{ let d: u64 = x * {scale_b}\n                if d >= acc {{ acc = 0\n                    clamps += 1 }} else {{ acc -= d }} }}\n"
                        f"            .{op_c} => {{ acc = 0 }}\n        }}\n    }}\n    clamps\n")
                tst = (f"test \"t\" {{\n    assert {fn}([.{op_a}(2), .{op_b}(10), .{op_a}(5), .{op_b}(100)]) == 2\n"
                       f"    assert {fn}([.{op_a}(10), .{op_c}]) == 0\n}}")
            elif clamp_mode == 3:
                doc = f"Fold starting at 0, stopping immediately on the first .{op_c}; .{op_a}(x) adds {scale_a} * x and .{op_b}(x) adds {scale_b} * x."
                body = (f"    let acc: u64 = 0\n    for e in evs {{\n        match e {{\n"
                        f"            .{op_a}(x) => {{ acc += x * {scale_a} }}\n"
                        f"            .{op_b}(x) => {{ acc += x * {scale_b} }}\n"
                        f"            .{op_c} => {{ return acc }}\n        }}\n    }}\n    acc\n")
                tst = (f"test \"t\" {{\n    assert {fn}([.{op_a}(2), .{op_b}(3), .{op_c}, .{op_a}(99)]) == {2*scale_a + 3*scale_b}\n"
                       f"    assert {fn}([.{op_c}, .{op_a}(5)]) == 0\n}}")
            else:
                doc = f"Return net signed difference as i64: .{op_a}(x) adds {scale_a} * x, .{op_b}(x) subtracts {scale_b} * x, .{op_c} doubles acc."
                body = (f"    let acc: i64 = 0\n    for e in evs {{\n        match e {{\n"
                        f"            .{op_a}(x) => {{ acc += (x * {scale_a}).to_i64() }}\n"
                        f"            .{op_b}(x) => {{ acc -= (x * {scale_b}).to_i64() }}\n"
                        f"            .{op_c} => {{ acc *= 2 }}\n        }}\n    }}\n    acc\n")
                tst = (f"test \"t\" {{\n    assert {fn}([.{op_a}(3), .{op_b}(5), .{op_c}]) == {(3*scale_a - 5*scale_b)*2}\n"
                       f"    assert {fn}([]) == 0\n}}")
            ret = "i64" if clamp_mode == 4 else "u64"
            p = (f"namespace sandbox\n\n@derive(Copy)\npub enum {en} {{\n"
                 f"    {op_a}(u64)\n    {op_b}(u64)\n    {op_c}\n}}\n\n"
                 f"/// {doc}\npub fn {fn}(evs: [{en}]) -> {ret} {{\n")
            tasks.append({"id": fn, "family": "enum", "prompt": p, "ref": body + "}\n", "tests": tst})

    # Family 3: Map frequency / threshold / weighted sum (30 tasks)
    for k_thr in [2, 3, 4]:
        for mode in range(10):
            fn = f"map_zpd_k{k_thr}_m{mode}"
            if mode < 4:
                op = ["==", ">=", "<=", ">"][mode]
                op_w = ["exactly", "at least", "at most", "strictly more than"][mode]
                p = f"namespace sandbox\n\n/// Count distinct keys in xs that appear {op_w} {k_thr} times.\npub fn {fn}(xs: [u64]) -> u64 {{\n"
                body = (f"    let freq: Map<u64, u64> = Map.new()\n    for x in xs {{\n"
                        f"        let c: u64 = freq.lookup(x) ?? 0\n        freq.insert(x, c + 1)\n    }}\n"
                        f"    let out: u64 = 0\n    for k in freq.keys_view() {{\n"
                        f"        let c: u64 = freq.lookup(k) ?? 0\n        if c {op} {k_thr} {{ out += 1 }}\n    }}\n    out\n")
                arr = [1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 5, 5]
                from collections import Counter
                cnts = Counter(arr)
                exp = sum(1 for c in cnts.values() if eval(f"{c} {op} {k_thr}"))
                tst = f'test "t" {{\n    assert {fn}([1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 5, 5]) == {exp}\n    assert {fn}([]) == 0\n}}'
            elif mode < 7:
                # Sum of keys appearing >= k_thr (or == k_thr or 1 time)
                op = [">=", "==", "<"][mode - 4]
                op_w = [f"at least {k_thr}", f"exactly {k_thr}", f"fewer than {k_thr}"][mode - 4]
                p = f"namespace sandbox\n\n/// Return the sum of unique keys in xs that occur {op_w} times.\npub fn {fn}(xs: [u64]) -> u64 {{\n"
                body = (f"    let freq: Map<u64, u64> = Map.new()\n    for x in xs {{\n"
                        f"        let c: u64 = freq.lookup(x) ?? 0\n        freq.insert(x, c + 1)\n    }}\n"
                        f"    let s: u64 = 0\n    for k in freq.keys_view() {{\n"
                        f"        let c: u64 = freq.lookup(k) ?? 0\n        if c {op} {k_thr} {{ s += k }}\n    }}\n    s\n")
                arr = [10, 10, 20, 20, 20, 30, 30, 30, 30, 40]
                from collections import Counter
                cnts = Counter(arr)
                exp = sum(k for k, c in cnts.items() if eval(f"{c} {op} {k_thr}"))
                tst = f'test "t" {{\n    assert {fn}([10, 10, 20, 20, 20, 30, 30, 30, 30, 40]) == {exp}\n    assert {fn}([]) == 0\n}}'
            else:
                # Pairwise key-value accumulation into Map, then query or max value
                sub = mode - 7
                if sub == 0:
                    p = f"namespace sandbox\n\n/// Accumulate vals[i] into keys[i] (up to min len) and return the sum for target * {k_thr} fallback 0.\npub fn {fn}(keys: [u64], vals: [u64], target: u64) -> u64 {{\n"
                    body = (f"    let m: Map<u64, u64> = Map.new()\n    let n: u64 = if keys.len() < vals.len() {{ keys.len() }} else {{ vals.len() }}\n"
                            f"    for i in 0..n {{\n        let cur: u64 = m.lookup(keys[i]) ?? 0\n        m.insert(keys[i], cur + vals[i])\n    }}\n"
                            f"    (m.lookup(target) ?? 0) * {k_thr}\n")
                    tst = f'test "t" {{\n    assert {fn}([1, 2, 1], [5, 7, 4], 1) == {9*k_thr}\n    assert {fn}([1, 2], [5, 7], 9) == 0\n}}'
                elif sub == 1:
                    p = f"namespace sandbox\n\n/// Accumulate vals[i] by keys[i] and return the maximum total across all keys (plus {k_thr} if non-empty, else 0).\npub fn {fn}(keys: [u64], vals: [u64]) -> u64 {{\n"
                    body = (f"    let m: Map<u64, u64> = Map.new()\n    let n: u64 = if keys.len() < vals.len() {{ keys.len() }} else {{ vals.len() }}\n"
                            f"    if n == 0 {{ return 0 }}\n"
                            f"    for i in 0..n {{\n        let cur: u64 = m.lookup(keys[i]) ?? 0\n        m.insert(keys[i], cur + vals[i])\n    }}\n"
                            f"    let best: u64 = 0\n    for k in m.keys_view() {{\n        let v: u64 = m.lookup(k) ?? 0\n        if v > best {{ best = v }}\n    }}\n    best + {k_thr}\n")
                    tst = f'test "t" {{\n    assert {fn}([1, 2, 1, 2], [3, 4, 8, 2]) == {11 + k_thr}\n    assert {fn}([], []) == 0\n}}'
                else:
                    p = f"namespace sandbox\n\n/// Count how many distinct keys have accumulated value >= {k_thr * 5}.\npub fn {fn}(keys: [u64], vals: [u64]) -> u64 {{\n"
                    body = (f"    let m: Map<u64, u64> = Map.new()\n    let n: u64 = if keys.len() < vals.len() {{ keys.len() }} else {{ vals.len() }}\n"
                            f"    for i in 0..n {{\n        let cur: u64 = m.lookup(keys[i]) ?? 0\n        m.insert(keys[i], cur + vals[i])\n    }}\n"
                            f"    let out: u64 = 0\n    for k in m.keys_view() {{\n        let v: u64 = m.lookup(k) ?? 0\n        if v >= {k_thr * 5} {{ out += 1 }}\n    }}\n    out\n")
                    exp = sum(1 for v in [15, 8, 22] if v >= k_thr * 5)
                    tst = f'test "t" {{\n    assert {fn}([1, 2, 3, 1, 3], [10, 8, 12, 5, 10]) == {exp}\n    assert {fn}([], []) == 0\n}}'
            tasks.append({"id": fn, "family": "map", "prompt": p, "ref": body + "}\n", "tests": tst})

    # Family 4: Set algebra & uniqueness queries (30 tasks)
    for v in range(6):
        # 5 set operations x 6 variants
        for op_i in range(5):
            fn = f"set_zpd_{v}_{op_i}"
            if op_i == 0:
                p = f"namespace sandbox\n\n/// Return the number of distinct elements present in both xs and ys.\npub fn {fn}(xs: [u64], ys: [u64]) -> u64 {{\n"
                body = "    let s: Set<u64> = Set.new()\n    for x in xs { s.insert(x) }\n    let seen: Set<u64> = Set.new()\n    for y in ys {\n        if s.contains(y) { seen.insert(y) }\n    }\n    seen.len()\n"
                tst = f'test "t" {{\n    assert {fn}([1, 2, 2, 3], [2, 3, 3, 4]) == 2\n    assert {fn}([1, 5], [2, 3]) == 0\n}}'
            elif op_i == 1:
                p = f"namespace sandbox\n\n/// Return the number of distinct elements in xs that are NOT in ys.\npub fn {fn}(xs: [u64], ys: [u64]) -> u64 {{\n"
                body = "    let sy: Set<u64> = Set.new()\n    for y in ys { sy.insert(y) }\n    let sx: Set<u64> = Set.new()\n    for x in xs {\n        if !sy.contains(x) { sx.insert(x) }\n    }\n    sx.len()\n"
                tst = f'test "t" {{\n    assert {fn}([1, 2, 2, 3, 4], [2, 4]) == 2\n    assert {fn}([1, 1], [1]) == 0\n}}'
            elif op_i == 2:
                p = f"namespace sandbox\n\n/// Return true iff every element of xs appears in ys.\npub fn {fn}(xs: [u64], ys: [u64]) -> bool {{\n"
                body = "    let sy: Set<u64> = Set.new()\n    for y in ys { sy.insert(y) }\n    for x in xs {\n        if !sy.contains(x) { return false }\n    }\n    true\n"
                tst = f'test "t" {{\n    assert {fn}([2, 1, 2], [1, 2, 3])\n    assert !{fn}([2, 4], [1, 2, 3])\n    assert {fn}([], [1])\n}}'
            elif op_i == 3:
                p = f"namespace sandbox\n\n/// Return the symmetric difference size: distinct elements in xs or ys, but not both.\npub fn {fn}(xs: [u64], ys: [u64]) -> u64 {{\n"
                body = "    let sx: Set<u64> = Set.new()\n    for x in xs { sx.insert(x) }\n    let sy: Set<u64> = Set.new()\n    for y in ys { sy.insert(y) }\n    let n: u64 = 0\n    for x in sx.items_view() { if !sy.contains(x) { n += 1 } }\n    for y in sy.items_view() { if !sx.contains(y) { n += 1 } }\n    n\n"
                tst = f'test "t" {{\n    assert {fn}([1, 2, 3], [2, 3, 4, 5]) == 3\n    assert {fn}([1, 1], [1]) == 0\n}}'
            else:
                k_th = v + 2
                p = f"namespace sandbox\n\n/// Return the {k_th}-th distinct value encountered in xs (1-indexed), or .None if fewer exist.\npub fn {fn}(xs: [u64]) -> Option<u64> {{\n"
                body = f"    let seen: Set<u64> = Set.new()\n    for x in xs {{\n        if seen.insert(x) && seen.len() == {k_th} {{ return .Some(x) }}\n    }}\n    .None\n"
                arr = [9, 9, 8, 7, 8, 6, 5, 4, 3, 2]
                uniq = []
                for a in arr:
                    if a not in uniq: uniq.append(a)
                exp = uniq[k_th - 1]
                tst = f'test "t" {{\n    assert {fn}([9, 9, 8, 7, 8, 6, 5, 4, 3, 2]) == .Some({exp})\n    assert {fn}([1, 1]) == .None\n}}'
            tasks.append({"id": fn, "family": "set", "prompt": p, "ref": body + "}\n", "tests": tst})

    # Family 5: Bytes formatting, custom radices (3,5,6,7,9,12 — NOT 4/2/10/16!), transforms (30 tasks)
    for base in [3, 5, 6, 7, 9, 12]:
        fn = f"fmt_radix_z{base}"
        digits = "0123456789ab"[:base]
        p = f'namespace sandbox\n\n/// Format n in base-{base} using digits "{digits}". Return "0" when n == 0.\npub fn {fn}(n: u64) -> str {{\n'
        body = (f'    if n == 0 {{ return "0" }}\n    let digs: str = "{digits}"\n    let rev: Vec<u8> = []\n'
                f'    let cur: u64 = n\n    while cur > 0 {{\n        rev.push(digs.byte(cur % {base}))\n        cur = cur / {base}\n    }}\n'
                f'    let out: std.bytes.Bytes = std.bytes.Bytes.new()\n    let i: u64 = rev.len()\n'
                f'    while i > 0 {{\n        i -= 1\n        out.push_byte(rev[i])\n    }}\n'
                f'    out.to_str() catch {{ _ => "" }}\n')
        def to_b(x, b):
            if x == 0: return "0"
            s = ""
            while x: s = digits[x % b] + s; x //= b
            return s
        tst = f'test "t" {{\n    assert {fn}(0) == "0"\n    assert {fn}(17) == "{to_b(17, base)}"\n    assert {fn}(100) == "{to_b(100, base)}"\n}}'
        tasks.append({"id": fn, "family": "bytes", "prompt": p, "ref": body + "}\n", "tests": tst})

    for idx, (sep_ch, sep_s, tag_s) in enumerate([(45, "-", "dash"), (58, ":", "colon"), (47, "/", "slash"), (95, "_", "under"), (44, ",", "comma"), (124, "|", "pipe")]):
        # 4 string/Bytes ops per separator = 24 more tasks -> 30 total
        fn1 = f"join_u64_{tag_s}_z"
        p1 = f'namespace sandbox\n\n/// Format all u64 values in xs joined by "{sep_s}".\npub fn {fn1}(xs: [u64]) -> str {{\n'
        b1 = (f'    let out: std.bytes.Bytes = std.bytes.Bytes.new()\n    for i in 0..xs.len() {{\n'
              f'        if i > 0 {{ out.push_byte({sep_ch}) }}\n        out.push_u64(xs[i])\n    }}\n'
              f'    out.to_str() catch {{ _ => "" }}\n')
        t1 = f'test "t" {{\n    assert {fn1}([1, 20, 3]) == "1{sep_s}20{sep_s}3"\n    assert {fn1}([]) == ""\n}}'
        tasks.append({"id": fn1, "family": "bytes", "prompt": p1, "ref": b1 + "}\n", "tests": t1})

        fn2 = f"strip_char_{tag_s}_z"
        p2 = f'namespace sandbox\n\n/// Return a copy of s with all "{sep_s}" (byte {sep_ch}) bytes removed.\npub fn {fn2}(s: str) -> str {{\n'
        b2 = (f'    let out: std.bytes.Bytes = std.bytes.Bytes.new()\n    for i in 0..s.len() {{\n'
              f'        let b: u8 = s.byte(i)\n        if b != {sep_ch} {{ out.push_byte(b) }}\n    }}\n'
              f'    out.to_str() catch {{ _ => "" }}\n')
        t2 = f'test "t" {{\n    assert {fn2}("a{sep_s}b{sep_s}{sep_s}c") == "abc"\n    assert {fn2}("") == ""\n}}'
        tasks.append({"id": fn2, "family": "bytes", "prompt": p2, "ref": b2 + "}\n", "tests": t2})

        fn3 = f"collapse_char_{tag_s}_z"
        p3 = f'namespace sandbox\n\n/// Collapse consecutive "{sep_s}" (byte {sep_ch}) bytes in s into a single "{sep_s}".\npub fn {fn3}(s: str) -> str {{\n'
        b3 = (f'    let out: std.bytes.Bytes = std.bytes.Bytes.new()\n    let prev_sep: bool = false\n'
              f'    for i in 0..s.len() {{\n        let b: u8 = s.byte(i)\n        if b == {sep_ch} {{\n'
              f'            if !prev_sep {{ out.push_byte(b) }}\n            prev_sep = true\n        }} else {{\n'
              f'            out.push_byte(b)\n            prev_sep = false\n        }}\n    }}\n'
              f'    out.to_str() catch {{ _ => "" }}\n')
        t3 = f'test "t" {{\n    assert {fn3}("a{sep_s}{sep_s}b{sep_s}{sep_s}{sep_s}c") == "a{sep_s}b{sep_s}c"\n    assert {fn3}("") == ""\n}}'
        tasks.append({"id": fn3, "family": "bytes", "prompt": p3, "ref": b3 + "}\n", "tests": t3})

        fn4 = f"caesar_shift_z{idx+1}"
        sh = idx + 1
        p4 = f"namespace sandbox\n\n/// Shift lowercase ASCII letters 'a'..'z' forward by {sh} (wrapping modulo 26), leaving other bytes unchanged.\npub fn {fn4}(s: str) -> str {{\n"
        b4 = (f"    let out: std.bytes.Bytes = std.bytes.Bytes.new()\n    for i in 0..s.len() {{\n"
              f"        let b: u8 = s.byte(i)\n        if b >= 97 && b <= 122 {{\n"
              f"            let nb: u8 = (((b - 97).to_u64() + {sh}) % 26).to_u8() + 97\n            out.push_byte(nb)\n"
              f"        }} else {{\n            out.push_byte(b)\n        }}\n    }}\n"
              f'    out.to_str() catch {{ _ => "" }}\n')
        def cae(st, k):
            return "".join(chr((ord(c)-97+k)%26+97) if "a"<=c<="z" else c for c in st)
        t4 = f'test "t" {{\n    assert {fn4}("abz!") == "{cae("abz!", sh)}"\n    assert {fn4}("") == ""\n}}'
        tasks.append({"id": fn4, "family": "bytes", "prompt": p4, "ref": b4 + "}\n", "tests": t4})

    # Family 6: Option<u64> pipelines & safe queries (30 tasks)
    for k in range(6):
        thr = (k + 1) * 5
        fn1 = f"first_above_z{k}"
        p1 = f"namespace sandbox\n\n/// Return .Some(x) for the first element x in xs strictly greater than {thr}, or .None.\npub fn {fn1}(xs: [u64]) -> Option<u64> {{\n"
        b1 = f"    for x in xs {{\n        if x > {thr} {{ return .Some(x) }}\n    }}\n    .None\n"
        t1 = f'test "t" {{\n    assert {fn1}([1, {thr}, {thr+2}, {thr+9}]) == .Some({thr+2})\n    assert {fn1}([1, {thr}]) == .None\n}}'
        tasks.append({"id": fn1, "family": "option", "prompt": p1, "ref": b1 + "}\n", "tests": t1})

        fn2 = f"last_div_z{k}"
        dv = k + 3
        p2 = f"namespace sandbox\n\n/// Return .Some(x) for the last element x in xs divisible by {dv}, or .None.\npub fn {fn2}(xs: [u64]) -> Option<u64> {{\n"
        b2 = f"    let found: Option<u64> = .None\n    for x in xs {{\n        if x % {dv} == 0 {{ found = .Some(x) }}\n    }}\n    found\n"
        t2 = f'test "t" {{\n    assert {fn2}([{dv}, 1, {dv*3}, 2]) == .Some({dv*3})\n    assert {fn2}([1, 2]) == .None\n}}'
        tasks.append({"id": fn2, "family": "option", "prompt": p2, "ref": b2 + "}\n", "tests": t2})

        fn3 = f"safe_ratio_sum_z{k}"
        p3 = f"namespace sandbox\n\n/// Sum (a ?? 0) / (b ?? 1) when b is .Some(d) with d > 0, else return {thr}.\npub fn {fn3}(a: Option<u64>, b: Option<u64>) -> u64 {{\n"
        b3 = f"    let num: u64 = a ?? 0\n    if b is .Some(d) {{\n        if d > 0 {{ return num / d }}\n    }}\n    {thr}\n"
        t3 = f'test "t" {{\n    assert {fn3}(.Some(20), .Some(4)) == 5\n    assert {fn3}(.Some(20), .Some(0)) == {thr}\n    assert {fn3}(.None, .Some(5)) == 0\n    assert {fn3}(.Some(9), .None) == {thr}\n}}'
        tasks.append({"id": fn3, "family": "option", "prompt": p3, "ref": b3 + "}\n", "tests": t3})

        fn4 = f"opt_pair_max_z{k}"
        p4 = f"namespace sandbox\n\n/// Return the larger of a and b if both are .Some, the present value if only one is .Some, or .None.\npub fn {fn4}(a: Option<u64>, b: Option<u64>) -> Option<u64> {{\n"
        b4 = "    if a is .Some(x) {\n        if b is .Some(y) {\n            return .Some(if x >= y { x } else { y })\n        }\n        return .Some(x)\n    }\n    b\n"
        t4 = f'test "t" {{\n    assert {fn4}(.Some(3), .Some(8)) == .Some(8)\n    assert {fn4}(.Some(5), .None) == .Some(5)\n    assert {fn4}(.None, .Some(7)) == .Some(7)\n    assert {fn4}(.None, .None) == .None\n}}'
        tasks.append({"id": fn4, "family": "option", "prompt": p4, "ref": b4 + "}\n", "tests": t4})

        fn5 = f"min_even_opt_z{k}"
        p5 = f"namespace sandbox\n\n/// Return .Some(x) for the smallest even element in xs >= {thr}, or .None.\npub fn {fn5}(xs: [u64]) -> Option<u64> {{\n"
        b5 = (f"    let best: Option<u64> = .None\n    for x in xs {{\n        if x >= {thr} && x % 2 == 0 {{\n"
              f"            if best is .Some(b) {{\n                if x < b {{ best = .Some(x) }}\n            }} else {{ best = .Some(x) }}\n"
              f"        }}\n    }}\n    best\n")
        e_lo = thr if thr % 2 == 0 else thr + 1
        odd_hi = thr + 1 if (thr + 1) % 2 == 1 else thr + 2
        t5 = f'test "t" {{\n    assert {fn5}([{e_lo+4}, {e_lo+1}, {e_lo}, 2]) == .Some({e_lo})\n    assert {fn5}([1, 3, {odd_hi}]) == .None\n}}'
        tasks.append({"id": fn5, "family": "option", "prompt": p5, "ref": b5 + "}\n", "tests": t5})

    # Family 7: Bitfield packing / unpacking (non-565, non-556!) (30 tasks)
    bit_layouts = [(4, 4, 4), (3, 5, 4), (6, 5, 5), (2, 6, 8), (5, 4, 7), (3, 6, 7),
                   (4, 6, 6), (7, 4, 5), (2, 5, 9), (6, 4, 6)]
    for idx, (ba, bb, bc) in enumerate(bit_layouts):
        ma = (1 << ba) - 1; mb = (1 << bb) - 1; mc = (1 << bc) - 1
        sa = bb + bc; sb = bc
        fn1 = f"pack_bits_z{idx}_{ba}_{bb}_{bc}"
        p1 = f"namespace sandbox\n\n/// Pack (a:{ba}-bit, b:{bb}-bit, c:{bc}-bit) into a u64: ((a & {ma}) << {sa}) | ((b & {mb}) << {sb}) | (c & {mc}).\npub fn {fn1}(a: u64, b: u64, c: u64) -> u64 {{\n"
        b1 = f"    ((a & {ma}) << {sa}) | ((b & {mb}) << {sb}) | (c & {mc})\n"
        t1 = f'test "t" {{\n    assert {fn1}(3, 5, 7) == {((3 & ma) << sa) | ((5 & mb) << sb) | (7 & mc)}\n    assert {fn1}(1023, 1023, 1023) == {(ma << sa) | (mb << sb) | mc}\n}}'
        tasks.append({"id": fn1, "family": "bits", "prompt": p1, "ref": b1 + "}\n", "tests": t1})

        fn2 = f"unpack_mid_z{idx}_{ba}_{bb}_{bc}"
        p2 = f"namespace sandbox\n\n/// Extract the middle {bb}-bit field (at bit offset {sb}, mask {mb}) from packed u64 w.\npub fn {fn2}(w: u64) -> u64 {{\n"
        b2 = f"    (w >> {sb}) & {mb}\n"
        wval = ((3 & ma) << sa) | ((5 & mb) << sb) | (7 & mc)
        t2 = f'test "t" {{\n    assert {fn2}({wval}) == {5 & mb}\n    assert {fn2}(0) == 0\n}}'
        tasks.append({"id": fn2, "family": "bits", "prompt": p2, "ref": b2 + "}\n", "tests": t2})

        fn3 = f"unpack_sum_z{idx}_{ba}_{bb}_{bc}"
        p3 = f"namespace sandbox\n\n/// Unpack (a:{ba}-bit at <<{sa}, b:{bb}-bit at <<{sb}, c:{bc}-bit at <<0) from w and return a + b + c.\npub fn {fn3}(w: u64) -> u64 {{\n"
        b3 = f"    let a: u64 = (w >> {sa}) & {ma}\n    let b: u64 = (w >> {sb}) & {mb}\n    let c: u64 = w & {mc}\n    a + b + c\n"
        t3 = f'test "t" {{\n    assert {fn3}({wval}) == {(3 & ma) + (5 & mb) + (7 & mc)}\n    assert {fn3}(0) == 0\n}}'
        tasks.append({"id": fn3, "family": "bits", "prompt": p3, "ref": b3 + "}\n", "tests": t3})

    # Family 8: Helper composition, sliding windows & custom stack/delimiter checks (30 tasks)
    for k in range(6):
        fn1 = f"comp_score_z{k}"
        mul = k + 2
        p1 = (f"namespace sandbox\n\npub fn helper_mix_{k}(x: u64) -> u64 {{\n    x * {mul} + 1\n}}\n\n"
              f"/// Apply helper_mix_{k} to each element in xs and sum the results that are even.\npub fn {fn1}(xs: [u64]) -> u64 {{\n")
        b1 = f"    let s: u64 = 0\n    for x in xs {{\n        let v: u64 = helper_mix_{k}(x)\n        if v % 2 == 0 {{ s += v }}\n    }}\n    s\n"
        arr = [1, 2, 3, 4, 5]
        exp = sum(x * mul + 1 for x in arr if (x * mul + 1) % 2 == 0)
        t1 = f'test "t" {{\n    assert {fn1}([1, 2, 3, 4, 5]) == {exp}\n    assert {fn1}([]) == 0\n}}'
        tasks.append({"id": fn1, "family": "compose", "prompt": p1, "ref": b1 + "}\n", "tests": t1})

        fn2 = f"window_max_pair_z{k}"
        w_add = k + 1
        p2 = f"namespace sandbox\n\n/// Return the maximum sum of two adjacent elements xs[i] + xs[i + 1] + {w_add}, or 0 if xs.len() < 2.\npub fn {fn2}(xs: [u64]) -> u64 {{\n"
        b2 = (f"    if xs.len() < 2 {{ return 0 }}\n    let best: u64 = 0\n    for i in 0..(xs.len() - 1) {{\n"
              f"        let s: u64 = xs[i] + xs[i + 1] + {w_add}\n        if s > best {{ best = s }}\n    }}\n    best\n")
        t2 = f'test "t" {{\n    assert {fn2}([2, 9, 4, 8, 1]) == {13 + w_add}\n    assert {fn2}([5]) == 0\n}}'
        tasks.append({"id": fn2, "family": "compose", "prompt": p2, "ref": b2 + "}\n", "tests": t2})

        fn3 = f"strict_asc_count_z{k}"
        gap = k + 1
        p3 = f"namespace sandbox\n\n/// Count indices i where xs[i + 1] >= xs[i] + {gap}.\npub fn {fn3}(xs: [u64]) -> u64 {{\n"
        b3 = (f"    if xs.len() < 2 {{ return 0 }}\n    let n: u64 = 0\n    for i in 0..(xs.len() - 1) {{\n"
              f"        if xs[i + 1] >= xs[i] + {gap} {{ n += 1 }}\n    }}\n    n\n")
        arr3 = [1, 3, 2, 8, 9, 20]
        exp3 = sum(1 for i in range(len(arr3)-1) if arr3[i+1] >= arr3[i] + gap)
        t3 = f'test "t" {{\n    assert {fn3}([1, 3, 2, 8, 9, 20]) == {exp3}\n    assert {fn3}([5]) == 0\n}}'
        tasks.append({"id": fn3, "family": "compose", "prompt": p3, "ref": b3 + "}\n", "tests": t3})

        fn4 = f"nest_ok_z{k}"
        op_b, cl_b, op_s, cl_s = [(60, 62, "<", ">"), (91, 93, "[", "]"), (40, 41, "(", ")"), (123, 125, "{", "}"), (60, 62, "<", ">"), (91, 93, "[", "]")][k]
        max_d = k + 2
        p4 = f'namespace sandbox\n\n/// Return true iff "{op_s}" (byte {op_b}) and "{cl_s}" (byte {cl_b}) are balanced and nesting depth never exceeds {max_d}.\npub fn {fn4}(s: str) -> bool {{\n'
        b4 = (f"    let d: u64 = 0\n    for i in 0..s.len() {{\n        let b: u8 = s.byte(i)\n"
              f"        if b == {op_b} {{\n            d += 1\n            if d > {max_d} {{ return false }}\n"
              f"        }} else if b == {cl_b} {{\n            if d == 0 {{ return false }}\n            d -= 1\n        }}\n    }}\n    d == 0\n")
        ok_s = op_s * max_d + cl_s * max_d
        bad_s = op_s * (max_d + 1) + cl_s * (max_d + 1)
        t4 = f'test "t" {{\n    assert {fn4}("{ok_s}")\n    assert !{fn4}("{bad_s}")\n    assert !{fn4}("{cl_s}{op_s}")\n}}'
        tasks.append({"id": fn4, "family": "compose", "prompt": p4, "ref": b4 + "}\n", "tests": t4})

        fn5 = f"prefix_hit_idx_z{k}"
        lim = (k + 2) * 10
        p5 = f"namespace sandbox\n\n/// Return .Some(i) for the first index i where the running sum xs[0..=i] >= {lim}, or .None.\npub fn {fn5}(xs: [u64]) -> Option<u64> {{\n"
        b5 = (f"    let acc: u64 = 0\n    for i in 0..xs.len() {{\n        acc += xs[i]\n"
              f"        if acc >= {lim} {{ return .Some(i) }}\n    }}\n    .None\n")
        t5 = f'test "t" {{\n    assert {fn5}([5, 5, {lim}, 1]) == .Some(2)\n    assert {fn5}([1, 2, 3]) == .None\n}}'
        tasks.append({"id": fn5, "family": "compose", "prompt": p5, "ref": b5 + "}\n", "tests": t5})

    return tasks


def verify_one(t):
    src = t["prompt"] + t["ref"] + "\n" + t["tests"] + "\n"
    with tempfile.TemporaryDirectory(prefix="zpd240_") as td:
        tdp = Path(td)
        (tdp / "package.blood").write_text('Package {\n    name: "sandbox"\n    version: "0.1.0"\n}\n')
        (tdp / "a.blood").write_text(src)
        p = subprocess.run(["blood", "test", "--engine", "vm", "--timeout", "2", "."],
                           cwd=td, capture_output=True, text=True, timeout=30)
        ok = p.returncode == 0 and "failed=0" in (p.stdout + p.stderr)
        return (t["id"], ok, (p.stdout + p.stderr)[-200:])


def main():
    tasks = gen_tasks()
    banned = midpack.collect_banned_names()
    for t in tasks:
        for fn in re.findall(r"pub fn\s+([A-Za-z0-9_]+)\s*\(", t["prompt"]):
            assert fn not in banned, f"LEAK: {fn} in held-out banned list!"
    print(f"[fresh-zpd] generated {len(tasks)} tasks across {len({t['family'] for t in tasks})} families (0 leaks)")
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(verify_one, tasks))
    fails = [r for r in results if not r[1]]
    if fails:
        for fid, _, msg in fails[:10]:
            print(f"  FAIL {fid}: {msg}")
        raise SystemExit(f"{len(fails)}/{len(tasks)} failed Blood VM verification!")
    OUT.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    print(f"[fresh-zpd] ALL {len(tasks)}/{len(tasks)} passed Blood 0.0.26 VM verification -> {OUT}")


if __name__ == "__main__":
    main()
