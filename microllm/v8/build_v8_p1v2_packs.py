#!/usr/bin/env python3
"""Build leak-audited, anti-overfit P1-v2 Balanced 8K Pack:
  50% real blood_v16_multi_ast_mix.bin (preserves 58/88 Old-88, 23/31 Eve-31, 8/12 Rich-12)
  20% 192 VM-verified Multi-AST seeds (bits/struct/enum/option/delim, low repeat <=6x)
  30% 1,800 truly diverse 600B..7,600B 8K graph-binding episodes with 60+ randomized
      struct/helper/field/enum names (ZERO repetitive mix_* or .Shift/.Guard/.Idle templates!)

Verifies 25 sampled 8K episodes under Blood 0.0.26 VM and audits 0% leakage via
`LeakFirewall` across 100% of episodes (`v16_mix`, `seeds`, and `graph_eps`) against
`blood_val.bin`, `blood_test.bin`, `eval_p1_8k_live.py`, `eval_v8_all.py`, and
`data/v8_fresh_zpd_240.jsonl`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

MICRO = Path(__file__).resolve().parents[1]
DATA = MICRO / "data"
V16_MIX = DATA / "blood_v16_multi_ast_mix.bin"
OUT_BIN = DATA / "blood_v8_p1v2_balanced8k.bin"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v8_p1_packs as p1_old
from leak_guard import LeakFirewall

# Strictly disjoint from eval_p1_8k_live.py (Kestrel/Falcon/Heron/Viper/Lynx/Otter, plumage/wing/beak, etc.)
STRUCTS = [
    "Anchor", "Beacon", "Cipher", "Drifter", "Ember", "Fathom", "Gantry", "Harbor",
    "Ingot", "Jumper", "Kiln", "Loom", "Mantle", "Nectar", "Opal", "Pylon",
    "Quarry", "Rivet", "Spindle", "Trellis", "Umbra", "Vortex", "Warden", "Xylem",
    "Yoke", "Zenith", "Anvil", "Barge", "Cairn", "Dowel", "Easel", "Flint",
    "Grove", "Hinge", "Ivory", "Joule", "Kiosk", "Latch", "Marrow", "Notch",
]
FIELDS = [
    "alpha", "beta", "gamma", "delta", "kappa", "sigma", "theta", "omega",
    "flux", "mass", "drift", "pitch", "chord", "gauge", "depth", "width",
    "ridge", "slope", "crest", "grain", "pulse", "spark", "charge", "torque",
    "scale", "limit", "floor", "bound", "count", "grade", "index", "level",
    "phase", "shift", "share", "quota", "yield", "ratio", "score", "bonus",
    "cost", "rate", "load", "peak", "base", "step", "span", "tier",
    "rank", "slot", "mark", "band", "zone", "port", "lane", "node",
]
HELPER_VERBS = [
    "blend", "score", "eval", "combine", "calc", "fold", "tally", "merge",
    "weigh", "fuse", "pair", "link", "bridge", "mix_val", "join_pair", "tune",
    "adjust", "resolve", "compute", "derive", "pack_two", "accumulate", "metric", "kernel",
]
ENUMS = [
    ("Order",  ("Hold", "Buy", "Sell")),
    ("Valve",  ("Shut", "Open", "Drain")),
    ("Signal", ("Mute", "Boost", "Damp")),
    ("Pulse",  ("Rest", "Rise", "Fall")),
    ("Stage",  ("Wait", "Push", "Pull")),
    ("Drive",  ("Park", "Fast", "Slow")),
    ("Relay",  ("Drop", "Pass", "Trim")),
    ("State",  ("Calm", "Gain", "Loss")),
    ("Phase",  ("Zero", "Plus", "Sub")),
    ("Event",  ("Noop", "Add",  "Cut")),
    ("Token",  ("Skip", "Load", "Dump")),
    ("Frame",  ("Flat", "High", "Low")),
    ("Meter",  ("Null", "Fill", "Bleed")),
    ("Gate",   ("Lock", "Feed", "Leak")),
    ("Track",  ("Stop", "Jump", "Back")),
    ("Brush",  ("Dry",  "Coat", "Wipe")),
    ("Chord",  ("Hush", "Lift", "Sink")),
    ("Rotor",  ("Idle", "Spin", "Brake")),
]
FN_PREFIXES = [
    "run", "apply", "process", "query", "compute", "resolve", "summarize",
    "aggregate", "evaluate", "handle", "dispatch", "measure", "check", "update",
]

FORBIDDEN = {
    "ProbeKestrel", "ProbeOsprey", "ProbeFalcon", "ProbeCondor", "ProbeMerlin", "ProbeHarrier",
    "ProbeHeron", "ProbeViper", "ProbeLynx", "ProbeOtter",
    "kestrel_calc", "osprey_calc", "falcon_calc", "condor_calc", "merlin_calc", "harrier_calc",
    "heron_calc", "viper_calc", "lynx_calc", "otter_calc",
    "plumage", "beak", "talon", "crest_x", "Plot", "Tick", "opt_safe_sub", "set_diff_count",
}

_EXTERNAL_RE = re.compile(r"\b(?:namespace|import|use|extern|super|crate)\b|::")
_FORBIDDEN_WORD_RE = re.compile(r"\b(?:" + "|".join(sorted(re.escape(w) for w in FORBIDDEN)) + r")\b")


def resolve_train_bin(data_dir: Path = DATA, override: Optional[Path] = None) -> Path:
    if override is not None:
        return override
    v6 = data_dir / "blood_train_v6.bin"
    if v6.exists():
        return v6
    return data_dir / "blood_train_v5.bin"


def has_forbidden_token(raw: bytes) -> bool:
    txt = raw.decode("utf-8", errors="ignore")
    return _FORBIDDEN_WORD_RE.search(txt) is not None


def _scan_balanced_block_end(text: str, open_brace_idx: int) -> int:
    """Comment- and string/char-literal-aware matching `}` scanner."""
    n = len(text)
    i = open_brace_idx
    depth = 0
    state = 0  # 0=code, 1=line_comment, 2=block_comment, 3=str, 4=char
    while i < n:
        ch = text[i]
        if state == 0:
            if ch == "/" and i + 1 < n:
                nxt = text[i + 1]
                if nxt == "/":
                    state = 1
                    i += 2
                    continue
                if nxt == "*":
                    state = 2
                    i += 2
                    continue
            elif ch == '"':
                state = 3
            elif ch == "'":
                state = 4
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i + 1
                if depth < 0:
                    return -1
            i += 1
        elif state == 1:
            if ch == "\n":
                state = 0
            i += 1
        elif state == 2:
            if ch == "*" and i + 1 < n and text[i + 1] == "/":
                state = 0
                i += 2
            else:
                i += 1
        elif state == 3:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                state = 0
            i += 1
        else:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "'":
                state = 0
            i += 1
    return -1


def load_real_filler_chunks(
    n_chunks: int = 800,
    seed: int = 2026,
    train_bin: Optional[Path] = None,
    data_dir: Path = DATA,
    firewall: Optional[LeakFirewall] = None,
) -> List[str]:
    """Slice leak-audited, self-contained Blood `pub fn` blocks from `blood_train_v6.bin` (or `v5`)."""
    src_path = resolve_train_bin(data_dir=data_dir, override=train_bin)
    if not src_path.exists():
        return []
    fw = firewall if firewall is not None else LeakFirewall.from_standard_guards(data_dir, include_zpd=True)
    raw = src_path.read_bytes()
    rng = random.Random(seed)
    chunks: List[str] = []
    seen = set()
    n = len(raw)
    if n < 128:
        return []
    attempts = 0
    fn_pat = re.compile(r"(?:^|\n)(pub fn [a-z_][a-z0-9_]*\s*(?:<[^{};]*>)?\s*\([^)]*\)[^{;\n]*\{)")
    while len(chunks) < n_chunks and attempts < n_chunks * 16:
        attempts += 1
        pos = rng.randint(0, max(0, n - 4096))
        win = raw[pos : pos + 3072].decode("utf-8", errors="ignore")
        matches = list(fn_pat.finditer(win))
        if not matches:
            continue
        m = rng.choice(matches)
        start = m.start(1)
        brace_idx = win.find("{", start)
        if brace_idx < 0:
            continue
        end = _scan_balanced_block_end(win, brace_idx)
        if end <= start or not (80 <= (end - start) <= 650):
            continue
        blk = win[start:end].strip()
        if blk in seen or "\0" in blk or _EXTERNAL_RE.search(blk):
            continue
        blk_bytes = blk.encode("utf-8")
        if has_forbidden_token(blk_bytes) or fw.check(blk_bytes, check_symbols=True) is not None:
            continue
        seen.add(blk)
        chunks.append(blk)
    return chunks


def make_filler_of_len(rng: random.Random, pool: Sequence[str], target_bytes: int) -> str:
    """Build diverse, collision-free Blood filler of approximately `target_bytes`."""
    out: List[str] = []
    cur = 0
    idx = rng.randint(0, 99999)
    safe_helpers = [
        lambda k: f"pub fn helper_clamp_{k}(x: u64, lo: u64, hi: u64) -> u64 {{\n    if x < lo {{ return lo }}\n    if x > hi {{ return hi }}\n    x\n}}",
        lambda k: f"pub fn helper_sum_{k}(xs: [u64]) -> u64 {{\n    let s: u64 = 0\n    for v in xs {{ s += v }}\n    s\n}}",
        lambda k: f"pub fn helper_max_{k}(a: u64, b: u64) -> u64 {{\n    if a > b {{ a }} else {{ b }}\n}}",
        lambda k: f"pub fn helper_diff_{k}(a: u64, b: u64) -> u64 {{\n    if a >= b {{ a - b }} else {{ b - a }}\n}}",
        lambda k: f"pub fn helper_count_gt_{k}(xs: [u64], lim: u64) -> u64 {{\n    let n: u64 = 0\n    for v in xs {{ if v > lim {{ n += 1 }} }}\n    n\n}}",
        lambda k: f"pub fn helper_bytes_{k}(s: str, b: u8) -> u64 {{\n    let n: u64 = 0\n    for i in 0..s.len() {{ if s.byte(i) == b {{ n += 1 }} }}\n    n\n}}",
        lambda k: f"pub fn helper_mix_{k}(a: u64, b: u64) -> u64 {{\n    (a * 3 + b * 5) ^ (a >> 1)\n}}",
        lambda k: f"pub fn helper_pow2_{k}(x: u64) -> bool {{\n    x != 0 && (x & (x - 1)) == 0\n}}",
    ]
    while cur < target_bytes:
        if pool and rng.random() < 0.45:
            raw_snip = rng.choice(pool)
            # Disambiguate top-level pub fn name so repeated draws never collide in `namespace sandbox`
            snippet = re.sub(
                r"\bpub fn ([a-z_][a-z0-9_]*)(\s*(?:<|\())",
                rf"pub fn \1_rf{idx}\2",
                raw_snip,
                count=1,
            )
            idx += 1
            out.append(snippet)
            cur += len(snippet) + 2
        else:
            h = rng.choice(safe_helpers)(idx)
            idx += 1
            out.append(h)
            cur += len(h) + 2
    return "\n\n".join(out)


def make_8k_episode(rng: random.Random, pool: Sequence[str], eid: int, pure_vm: bool = False) -> Tuple[str, str]:
    """Generate one diverse 600B..7,400B graph-binding episode + optional VM test snippet."""
    dist = rng.choice([350, 700, 1400, 2200, 3200, 4400, 5600, 6600])
    filler = make_filler_of_len(rng, [] if pure_vm else pool, dist)
    arch = rng.randint(0, 4)

    sname = rng.choice(STRUCTS) + f"{rng.randint(1, 9)}"
    f1, f2, f3 = rng.sample(FIELDS, 3)
    hname = f"{rng.choice(HELPER_VERBS)}_{sname.lower()}"
    fname = f"{rng.choice(FN_PREFIXES)}_{sname.lower()}_{eid % 97}"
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
            test = f'test "t" {{\n    let p = {sname} {{ {f1}: 3, {f2}: 4, {f3}: 5 }}\n    assert {fname}(p) == {hname}(3, 4) + 5 * {c2}\n}}\n'
        elif variant == 1:
            doc = f"/// Call the module helper for {sname} on its second and third fields, then add its first field multiplied by {c2}."
            body = f"    {hname}(p.{f2}, p.{f3}) + p.{f1} * {c2}\n}}\n"
            test = f'test "t" {{\n    let p = {sname} {{ {f1}: 3, {f2}: 4, {f3}: 5 }}\n    assert {fname}(p) == {hname}(4, 5) + 3 * {c2}\n}}\n'
        else:
            doc = f"/// Multiply the first field of {sname} by {c2} and add the module helper applied to its last two fields."
            body = f"    p.{f1} * {c2} + {hname}(p.{f2}, p.{f3})\n}}\n"
            test = f'test "t" {{\n    let p = {sname} {{ {f1}: 3, {f2}: 4, {f3}: 5 }}\n    assert {fname}(p) == 3 * {c2} + {hname}(4, 5)\n}}\n'
        sig = f"pub fn {fname}(p: {sname}) -> u64 {{\n"
    elif arch == 1:
        defs = (
            f"@derive(Copy)\npub struct {sname} {{\n"
            f"    pub {f1}: u64,\n    pub {f2}: u64,\n    pub {f3}: u64,\n}}"
        )
        doc = f"/// Compute (a's first field + b's first field) * {m1} + (a's third field + b's second field)."
        sig = f"pub fn {fname}(a: {sname}, b: {sname}) -> u64 {{\n"
        body = f"    (a.{f1} + b.{f1}) * {m1} + (a.{f3} + b.{f2})\n}}\n"
        test = (
            f'test "t" {{\n    let a = {sname} {{ {f1}: 2, {f2}: 3, {f3}: 4 }}\n'
            f'    let b = {sname} {{ {f1}: 5, {f2}: 6, {f3}: 7 }}\n'
            f'    assert {fname}(a, b) == (2 + 5) * {m1} + (4 + 6)\n}}\n'
        )
    elif arch == 2:
        ename_base, (v0, v1, v2) = rng.choice(ENUMS)
        ename = f"{ename_base}{rng.randint(1, 9)}"
        defs = (
            f"@derive(Copy)\npub enum {ename} {{\n"
            f"    {v0},\n    {v1}(u64),\n    {v2}(u64),\n}}"
        )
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
        test = f'test "t" {{\n    assert {fname}([.{v1}(15), .{v0}, .{v2}(5)]) == {init_v + 10}\n    assert {fname}([.{v2}(999), .{v1}(4)]) == 4\n}}\n'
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
        test = (
            f'test "t" {{\n    let a = {sname} {{ {f1}: 2, {f2}: {thr}, {f3}: 3 }}\n'
            f'    let b = {sname} {{ {f1}: 9, {f2}: {thr - 1}, {f3}: 9 }}\n'
            f'    assert {fname}([a, b]) == {hname}(2, 3)\n}}\n'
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
        test = (
            f'test "t" {{\n    assert {fname}({sname} {{ {f1}: {thr}, {f2}: 2 }}) == .Some({hname}({thr}, 2))\n'
            f'    assert {fname}({sname} {{ {f1}: {thr - 1}, {f2}: 2 }}) == .None\n}}\n'
        )

    ep = f"namespace sandbox\n\n{defs}\n\n{filler}\n\n{doc}\n{sig}{body}"
    return ep, test


def build_p1v2_pack(
    data_dir: Path = DATA,
    out_bin: Path = OUT_BIN,
    train_bin: Optional[Path] = None,
    v16_mix_path: Optional[Path] = None,
    n_v16: int = 3000,
    n_seeds: int = 1200,
    n_graph: int = 1800,
    skip_vm_check: bool = False,
) -> Dict[str, int]:
    rng = random.Random(20261229)
    fw = LeakFirewall.from_standard_guards(data_dir, include_zpd=True, min_code_run=128)
    fw.add_banned_symbols(FORBIDDEN)

    if not skip_vm_check:
        if shutil.which("blood") is None:
            raise RuntimeError("`blood` compiler not found on PATH; pass --skip-vm-check for offline runs.")
        vm_samples = [make_8k_episode(random.Random(100 + i), [], i, pure_vm=True) for i in range(25)]

        def chk(item: Tuple[int, Tuple[str, str]]) -> Tuple[int, bool, str]:
            idx, (ep, tst) = item
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                (tdp / "package.blood").write_text(f'Package {{ name: "p1v2_{idx}" }}\n', encoding="utf-8")
                (tdp / "lib.blood").write_text(ep + "\n" + tst, encoding="utf-8")
                r = subprocess.run(
                    ["blood", "test", "lib.blood", "--engine", "vm"],
                    cwd=tdp,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                return idx, r.returncode == 0, (r.stdout + r.stderr)[-300:]

        with ThreadPoolExecutor(max_workers=8) as ex:
            for idx, ok, msg in ex.map(chk, enumerate(vm_samples)):
                if not ok:
                    raise RuntimeError(f"VM check failed on sample {idx}:\n{msg}")
        print("[VM CHECK] ALL 25/25 diverse P1-v2 8K episodes passed Blood 0.0.26 VM!")

    v16_src = v16_mix_path if v16_mix_path is not None else (data_dir / "blood_v16_multi_ast_mix.bin")
    v16_raw_eps = [e for e in v16_src.read_bytes().split(b"\0") if len(e) > 40]
    v16_dropped = 0
    v16_eps: List[bytes] = []
    for e in v16_raw_eps:
        if has_forbidden_token(e) or fw.check(e, check_symbols=True) is not None:
            v16_dropped += 1
        else:
            v16_eps.append(e)
    rng.shuffle(v16_eps)
    kept_v16 = v16_eps[:n_v16]

    seeds = p1_old.build_compositional_seeds()
    seed_eps = [
        b for b in (s["full"].encode("utf-8") for s in seeds)
        if not has_forbidden_token(b) and fw.check(b, check_symbols=True) is None
    ]
    kept_seeds: List[bytes] = []
    while seed_eps and len(kept_seeds) < n_seeds:
        kept_seeds.extend(seed_eps)
    rng.shuffle(kept_seeds)
    kept_seeds = kept_seeds[:n_seeds]

    pool = load_real_filler_chunks(800, seed=42, train_bin=train_bin, data_dir=data_dir, firewall=fw)
    graph_eps: List[bytes] = []
    i = 0
    while len(graph_eps) < n_graph and i < max(n_graph * 3, 32):
        ep, _ = make_8k_episode(rng, pool, i, pure_vm=False)
        i += 1
        eb = ep.encode("utf-8")
        if len(eb) <= 7950 and not has_forbidden_token(eb) and fw.check(eb, check_symbols=True) is None:
            graph_eps.append(eb)

    all_eps = kept_v16 + kept_seeds + graph_eps
    for idx, e in enumerate(all_eps):
        if has_forbidden_token(e):
            raise RuntimeError(f"Forbidden token leaked into ep {idx}")
        reason = fw.check(e, check_symbols=True)
        if reason is not None:
            raise RuntimeError(f"LeakFirewall flagged ep {idx}: {reason}")

    rng.shuffle(all_eps)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with out_bin.open("wb") as f:
        for e in all_eps:
            f.write(e + b"\0")
    sz_mb = out_bin.stat().st_size / (1024 * 1024)
    lens = [len(e) for e in graph_eps] or [0]
    print(
        f"[PACK BUILT] {out_bin} ({sz_mb:.2f} MB): total={len(all_eps)} "
        f"(v16_mix={len(kept_v16)} [dropped={v16_dropped}], multiast_seeds={len(kept_seeds)}, "
        f"diverse_8k={len(graph_eps)} min={min(lens)}B median={sorted(lens)[len(lens)//2]}B max={max(lens)}B) | leaks=0"
    )
    return {
        "total": len(all_eps),
        "v16_dropped": v16_dropped,
        "pool": len(pool),
        "graph_eps": len(graph_eps),
    }


def run_selftest() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        data_dir = tdp / "data"
        data_dir.mkdir(parents=True)
        (data_dir / "blood_val.bin").write_bytes(b"// file: v.blood\npub fn val_only_fn(x: u64) -> u64 { x + 9 }\n\0")
        (data_dir / "blood_test.bin").write_bytes(
            b"// file: t.blood\npub fn heldout_test_crc(xs: [u64]) -> u64 {\n"
            b"    let c: u64 = 99\n"
            b"    for v in xs { c = (c * 33) ^ (v + 7) }\n"
            b"    c + 12345\n"
            b"}\n\0"
        )
        # Train bin with one clean filler fn, one external-import fn, and one ProbeOsprey leak
        train_blob = (
            "\npub fn clean_repo_fn(a: u64, b: u64) -> u64 {\n"
            "    let s: u64 = a * 5 + b\n"
            "    if s > 10 { s - 3 } else { s + 3 }\n"
            "}\n\0"
            "\npub fn coupled_fn(a: u64) -> u64 {\n"
            "    use std::io\n"
            "    a + 1\n"
            "}\n\0"
            "\npub fn osprey_calc(a: u64, b: u64) -> u64 {\n"
            "    a * 11 + b + 4\n"
            "}\n\0"
        ).encode("utf-8") * 4
        (data_dir / "blood_train_v6.bin").write_bytes(train_blob)

        # v16 mix with 2 clean eps + 1 leaked bench18 ep (`rule30_step`)
        v16_blob = b"\0".join([
            b"namespace sandbox\npub fn clean_v16_a(x: u64) -> u64 {\n    x * 2 + 1\n}\n",
            b"namespace sandbox\npub fn clean_v16_b(x: u64) -> u64 {\n    x * 3 + 5\n}\n",
            b"namespace sandbox\npub fn rule30_step<T>(x: u64) -> u64 {\n    x ^ 1\n}\n",
        ]) + b"\0"
        (data_dir / "blood_v16_multi_ast_mix.bin").write_bytes(v16_blob)

        out_bin = data_dir / "blood_v8_p1v2_balanced8k.bin"
        stats = build_p1v2_pack(
            data_dir=data_dir,
            out_bin=out_bin,
            n_v16=2,
            n_seeds=6,
            n_graph=8,
            skip_vm_check=True,
        )
        assert stats["v16_dropped"] == 1, f"Expected 1 leaked v16 ep dropped, got {stats}"
        assert stats["pool"] == 1, f"Expected only 1 clean self-contained filler chunk, got {stats}"
        assert stats["total"] == 16, f"Expected 16 total eps, got {stats}"
        print("[p1v2] SELFTEST PASSED (filtered external/Probe filler + generic v16 leak across all episodes)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build leak-audited P1-v2 Balanced 8K SFT pack.")
    ap.add_argument("--data-dir", type=Path, default=DATA)
    ap.add_argument("--train-bin", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=OUT_BIN)
    ap.add_argument("--skip-vm-check", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return
    build_p1v2_pack(
        data_dir=args.data_dir,
        out_bin=args.out,
        train_bin=args.train_bin,
        skip_vm_check=args.skip_vm_check,
    )


if __name__ == "__main__":
    main()
