#!/usr/bin/env python3
"""Build P1-v4 Joint 8K Pack (`data/blood_v8_p1v4_joint8k.bin`):
  - 50% (3,000 eps) Distance-Balanced 8K Graph-Binding (400B..7,400B, 78% > 1.2KB
      so cold-TMU 2K..7.2K exact field/helper binding gets dense gradient coverage,
      with randomized struct/field/helper/enum names + zero eval leakage)
  - 30% (1,800 eps) Zero-Padding Packed Multi-Function v16 + 8-Family Multi-AST
      modules (4.2KB..7.5KB)
  - 20% (1,200 eps) Short Standalone 1K v16 + 8-Family Multi-AST episodes
      (prevents short-prompt catastrophic forgetting on Old-88 / Eve-31 / Rich-12)
"""
import random
import re
import sys
from pathlib import Path

MICRO = Path("/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm")
DATA = MICRO / "data"
V16_MIX = DATA / "blood_v16_multi_ast_mix.bin"
OUT_8K = DATA / "blood_v8_p1v4_joint8k.bin"

sys.path.insert(0, str(MICRO / "v8"))
import build_v8_p1_packs as p1_old
import build_v8_p1v2_packs as p1v2

DIST_BUCKETS = [450, 1200, 2100, 3100, 4100, 5100, 6100, 7000, 7350]


def strip_ns(ep: str) -> str:
    s = ep.lstrip()
    if s.startswith("namespace "):
        nl = s.find("\n")
        if nl >= 0:
            s = s[nl + 1:].lstrip("\n")
    return s.strip()


def rename_decl_prefix(body: str, suffix: str) -> str:
    return re.sub(r"\bpub fn ([a-z_][a-z0-9_]*)\(", rf"pub fn \1_{suffix}(", body)


def make_8k_episode_dist(rng: random.Random, pool: list[str], eid: int, dist: int) -> bytes:
    """Reuse p1v2.make_8k_episode archetypes with explicit target distance up to 7,350 B."""
    filler = p1v2.make_filler_of_len(rng, pool, dist)
    arch = rng.randint(0, 4)

    sname = rng.choice(p1v2.STRUCTS) + f"{rng.randint(1, 9)}"
    f1, f2, f3 = rng.sample(p1v2.FIELDS, 3)
    hname = f"{rng.choice(p1v2.HELPER_VERBS)}_{sname.lower()}"
    fname = f"{rng.choice(p1v2.FN_PREFIXES)}_{sname.lower()}_{eid % 97}"
    m1, m2, c1, c2 = rng.randint(2, 9), rng.randint(2, 9), rng.randint(3, 19), rng.randint(2, 11)

    if arch == 0:
        variant = rng.randint(0, 2)
        defs = (
            f"@derive(Copy)\npub struct {sname} {{\n"
            f"    pub {f1}: u64,\n    pub {f2}: u64,\n    pub {f3}: u64,\n}}\n\n"
            f"pub fn {hname}(x: u64, y: u64) -> u64 {{\n    x * {m1} + y + {c1}\n}}"
        )
        if variant == 0:
            doc = f"/// Call the module helper for {sname} on its first two fields, then add its third field multiplied by {c2}."
            body = f"    {hname}(p.{f1}, p.{f2}) + p.{f3} * {c2}\n}}\n"
        elif variant == 1:
            doc = f"/// Call the module helper for {sname} on its second and third fields, then add its first field multiplied by {c2}."
            body = f"    {hname}(p.{f2}, p.{f3}) + p.{f1} * {c2}\n}}\n"
        else:
            doc = f"/// Multiply the first field of {sname} by {c2} and add the module helper applied to its last two fields."
            body = f"    p.{f1} * {c2} + {hname}(p.{f2}, p.{f3})\n}}\n"
        sig = f"pub fn {fname}(p: {sname}) -> u64 {{\n"
    elif arch == 1:
        defs = (
            f"@derive(Copy)\npub struct {sname} {{\n"
            f"    pub {f1}: u64,\n    pub {f2}: u64,\n    pub {f3}: u64,\n}}"
        )
        doc = f"/// Compute (a's first field + b's first field) * {m1} + (a's third field + b's second field)."
        sig = f"pub fn {fname}(a: {sname}, b: {sname}) -> u64 {{\n"
        body = f"    (a.{f1} + b.{f1}) * {m1} + (a.{f3} + b.{f2})\n}}\n"
    elif arch == 2:
        ename_base, (v0, v1, v2) = rng.choice(p1v2.ENUMS)
        ename = f"{ename_base}{rng.randint(1, 9)}"
        defs = f"@derive(Copy)\npub enum {ename} {{\n    {v0},\n    {v1}(u64),\n    {v2}(u64),\n}}"
        init_v = rng.randint(10, 90)
        doc = f"/// Start at {init_v}; apply each {ename}: first variant leaves acc unchanged, second adds n, third saturating-subtracts n."
        sig = f"pub fn {fname}(ev: [{ename}]) -> u64 {{\n"
        body = (
            f"    let acc: u64 = {init_v}\n"
            f"    for x in ev {{\n"
            f"        acc = match x {{\n"
            f"            .{v0} => acc,\n"
            f"            .{v1}(n) => acc + n,\n"
            f"            .{v2}(n) => if acc > n {{ acc - n }} else {{ 0 }},\n"
            f"        }}\n"
            f"    }}\n"
            f"    acc\n}}\n"
        )
    elif arch == 3:
        thr = rng.randint(5, 25)
        defs = (
            f"@derive(Copy)\npub struct {sname} {{\n"
            f"    pub {f1}: u64,\n    pub {f2}: u64,\n    pub {f3}: u64,\n}}\n\n"
            f"pub fn {hname}(a: u64, b: u64) -> u64 {{\n    a * {m1} + b * {m2}\n}}"
        )
        doc = f"/// Sum the {sname} helper over first and third fields for all items in xs whose second field is at least {thr}."
        sig = f"pub fn {fname}(xs: [{sname}]) -> u64 {{\n"
        body = (
            f"    let acc: u64 = 0\n"
            f"    for it in xs {{\n"
            f"        if it.{f2} >= {thr} {{\n"
            f"            acc += {hname}(it.{f1}, it.{f3})\n"
            f"        }}\n"
            f"    }}\n"
            f"    acc\n}}\n"
        )
    else:
        thr = rng.randint(5, 30)
        defs = (
            f"@derive(Copy)\npub struct {sname} {{\n"
            f"    pub {f1}: u64,\n    pub {f2}: u64,\n}}\n\n"
            f"pub fn {hname}(a: u64, b: u64) -> u64 {{\n    a + b * {m1}\n}}"
        )
        doc = f"/// If p's first field is at least {thr}, return .Some of the {sname} helper on its two fields, else .None."
        sig = f"pub fn {fname}(p: {sname}) -> Option<u64> {{\n"
        body = f"    if p.{f1} < {thr} {{ return .None }}\n    .Some({hname}(p.{f1}, p.{f2}))\n}}\n"

    return f"namespace sandbox\n\n{defs}\n\n{filler}\n\n{doc}\n{sig}{body}".encode("utf-8")


def main():
    rng = random.Random(20261231)
    v16_raw = [e.decode("utf-8", errors="ignore") for e in V16_MIX.read_bytes().split(b"\0") if len(e) > 40]
    seeds = [s["full"] for s in p1_old.build_compositional_seeds()]
    pool = p1v2.load_real_filler_chunks(900, seed=99)

    # 1. 3,000 distance-balanced 8K graph-binding episodes (450B..7,350B, biased to cold range!)
    graph_eps = []
    i = 0
    while len(graph_eps) < 3000:
        dist = DIST_BUCKETS[i % len(DIST_BUCKETS)]
        eb = make_8k_episode_dist(rng, pool, i, dist)
        i += 1
        if len(eb) <= 8080 and b"\npub fn " in eb:
            graph_eps.append(eb)

    # 2. 1,800 packed multi-function v16 + 8-family Multi-AST modules (4.2KB..7.5KB)
    v16_clean = [strip_ns(e) for e in v16_raw if "\npub fn " in e and len(e) <= 950]
    seed_clean = [strip_ns(e) for e in seeds if "\npub fn " in e and len(e) <= 950]
    packed_eps = []
    for k_ep in range(1800):
        tgt_len = rng.randint(4200, 7400)
        target = rng.choice(seed_clean) if (k_ep % 4 == 0) else rng.choice(v16_clean)
        parts = []
        cur = len("namespace sandbox\n\n") + len(target) + 2
        k = 0
        while cur < tgt_len and k < 24:
            cand = rng.choice(v16_clean)
            if cand == target:
                continue
            cand_u = rename_decl_prefix(cand, f"p{k}")
            if cur + len(cand_u) + 2 > 7950:
                break
            parts.append(cand_u)
            cur += len(cand_u) + 2
            k += 1
        eb = ("namespace sandbox\n\n" + "\n\n".join(parts + [target])).encode("utf-8")
        if len(eb) <= 8080 and b"\npub fn " in eb:
            packed_eps.append(eb)

    # 3. 1,200 short standalone 1K v16 + 8-family Multi-AST episodes (prevents short-prompt forgetting!)
    short_eps = []
    for k_ep in range(1200):
        src = rng.choice(seeds) if (k_ep % 4 == 0) else rng.choice(v16_raw)
        eb = src.encode("utf-8")
        if len(eb) <= 1000 and b"\npub fn " in eb:
            short_eps.append(eb)

    leaks = sum(1 for e in graph_eps if any(fb.encode() in e for fb in p1v2.FORBIDDEN))
    assert leaks == 0, f"Found {leaks} eval leaks!"

    all_eps = graph_eps + packed_eps + short_eps
    rng.shuffle(all_eps)
    with open(OUT_8K, "wb") as f:
        for e in all_eps:
            f.write(e + b"\0")
    lens = sorted(len(e) for e in all_eps)
    gt4k = sum(1 for l in lens if l >= 4096)
    gt6k = sum(1 for l in lens if l >= 6144)
    print(f"[PACK P1v4] {OUT_8K} ({OUT_8K.stat().st_size / 1e6:.2f} MB): total={len(all_eps)} "
          f"(graph8k={len(graph_eps)}, packed={len(packed_eps)}, short1k={len(short_eps)} | "
          f"min={lens[0]}B p50={lens[len(lens)//2]}B max={lens[-1]}B | >=4K:{gt4k} >=6K:{gt6k}) | leaks=0")


if __name__ == "__main__":
    main()
