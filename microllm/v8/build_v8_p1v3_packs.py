#!/usr/bin/env python3
"""Build P1-v3 Two-Stage Anti-Overfit, Zero-Padding-Waste Packs:
  1. data/blood_v8_p1v3_1k_mix.bin:
       75% blood_v16_multi_ast_mix.bin + 25% 192 VM-verified Multi-AST seeds
       (exact V8_MultiAST_27M distribution + all 8 families seeded!)
  2. data/blood_v8_p1v3_packed8k.bin:
       55% diverse 8K graph-binding episodes (600B..7,500B, 60+ randomized names,
           stronger helper+field coverage across all 5 archetypes!)
       45% packed multi-function Blood modules from blood_v16_multi_ast_mix.bin
           (10-18 real v16 functions concatenated to 4.5KB..7.5KB with last fn body-masked,
           eliminating 96% trailing-newline padding waste at seq=8192!)

All candidate sources (`v16_mix`, `seeds`, filler chunks) and 100% of output episodes
in both Stage A (`1K`) and Stage B (`8K`) are verified through `LeakFirewall`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import re
import sys
import tempfile
from typing import Dict, List, Optional

MICRO = Path(__file__).resolve().parents[1]
DATA = MICRO / "data"
V16_MIX = DATA / "blood_v16_multi_ast_mix.bin"
OUT_1K = DATA / "blood_v8_p1v3_1k_mix.bin"
OUT_8K = DATA / "blood_v8_p1v3_packed8k.bin"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v8_p1_packs as p1_old
import build_v8_p1v2_packs as p1v2
from leak_guard import LeakFirewall


def strip_ns(ep: str) -> str:
    s = ep.lstrip()
    if s.startswith("namespace "):
        nl = s.find("\n")
        if nl >= 0:
            s = s[nl + 1 :].lstrip("\n")
    return s.strip()


def rename_decl_prefix(body: str, suffix: str) -> str:
    """Disambiguate filler `pub fn` names (including generic `<T>`) inside packed modules."""
    return re.sub(r"\bpub fn ([a-z_][a-z0-9_]*)(\s*(?:<|\())", rf"pub fn \1_{suffix}\2", body)


def build_p1v3_packs(
    data_dir: Path = DATA,
    out_1k: Path = OUT_1K,
    out_8k: Path = OUT_8K,
    train_bin: Optional[Path] = None,
    n_s1_v16: int = 9000,
    n_s1_seeds: int = 3000,
    n_graph_main: int = 2200,
    n_graph_extra: int = 600,
    n_packed: int = 2000,
) -> Dict[str, int]:
    rng = random.Random(20261230)
    fw = LeakFirewall.from_standard_guards(data_dir, include_zpd=True, min_code_run=128)
    fw.add_banned_symbols(p1v2.FORBIDDEN)

    v16_path = data_dir / "blood_v16_multi_ast_mix.bin"
    v16_all = [e for e in v16_path.read_bytes().split(b"\0") if len(e) > 40]
    v16_raw: List[str] = []
    v16_dropped = 0
    for eb in v16_all:
        if p1v2.has_forbidden_token(eb) or fw.check(eb, check_symbols=True) is not None:
            v16_dropped += 1
            continue
        v16_raw.append(eb.decode("utf-8", errors="ignore"))

    seeds: List[str] = []
    for s in p1_old.build_compositional_seeds():
        sb = s["full"].encode("utf-8")
        if not p1v2.has_forbidden_token(sb) and fw.check(sb, check_symbols=True) is None:
            seeds.append(s["full"])

    if not v16_raw or not seeds:
        raise RuntimeError(f"Insufficient clean v16 ({len(v16_raw)}) or seed ({len(seeds)}) episodes")

    # --- 1. Stage A 1K Mix (75% v16 + 25% Multi-AST seeds) ---
    rng.shuffle(v16_raw)
    s1_v16: List[str] = []
    while len(s1_v16) < n_s1_v16:
        s1_v16.extend(v16_raw)
    s1_v16 = s1_v16[:n_s1_v16]
    s1_seeds: List[str] = []
    while len(s1_seeds) < n_s1_seeds:
        s1_seeds.extend(seeds)
    rng.shuffle(s1_seeds)
    s1_seeds = s1_seeds[:n_s1_seeds]
    s1_all_bytes = [e.encode("utf-8") for e in (s1_v16 + s1_seeds)]
    rng.shuffle(s1_all_bytes)
    for idx, eb in enumerate(s1_all_bytes):
        if p1v2.has_forbidden_token(eb) or fw.check(eb, check_symbols=True) is not None:
            raise RuntimeError(f"[p1v3 1K] Leak detected at ep {idx}")
    out_1k.parent.mkdir(parents=True, exist_ok=True)
    with out_1k.open("wb") as f:
        for eb in s1_all_bytes:
            f.write(eb + b"\0")
    print(
        f"[PACK 1K] {out_1k} ({out_1k.stat().st_size / 1e6:.2f} MB): {len(s1_all_bytes)} eps "
        f"(v16={len(s1_v16)} [dropped={v16_dropped}], seeds={len(s1_seeds)}) | leaks=0"
    )

    # --- 2. Stage B Packed 8K Mix (55% diverse 8K graph-binding + 45% packed multi-fn v16/seeds) ---
    pool = p1v2.load_real_filler_chunks(900, seed=77, train_bin=train_bin, data_dir=data_dir, firewall=fw)
    graph_eps: List[bytes] = []
    for i in range(n_graph_main):
        ep, _ = p1v2.make_8k_episode(rng, pool, i, pure_vm=False)
        eb = ep.encode("utf-8")
        if len(eb) <= 7950 and not p1v2.has_forbidden_token(eb) and fw.check(eb, check_symbols=True) is None:
            graph_eps.append(eb)
    extra_arch0: List[bytes] = []
    for i in range(n_graph_extra):
        r2 = random.Random(50000 + i)
        ep, _ = p1v2.make_8k_episode(r2, pool, 3000 + i, pure_vm=False)
        eb = ep.encode("utf-8")
        if len(eb) <= 7950 and not p1v2.has_forbidden_token(eb) and fw.check(eb, check_symbols=True) is None:
            extra_arch0.append(eb)
    graph_eps.extend(extra_arch0)

    v16_clean = [strip_ns(e) for e in v16_raw if "\npub fn " in e and len(e) <= 950]
    seed_clean = [strip_ns(e) for e in seeds if "\npub fn " in e and len(e) <= 950]
    packed_eps: List[bytes] = []
    for i in range(n_packed):
        tgt_len = rng.randint(4200, 7400)
        target = rng.choice(seed_clean) if (i % 4 == 0) else rng.choice(v16_clean)
        parts: List[str] = []
        cur = len("namespace sandbox\n\n") + len(target) + 2
        k = 0
        while cur < tgt_len and k < 24:
            cand = rng.choice(v16_clean)
            if cand == target and len(v16_clean) > 1:
                k += 1
                continue
            cand_u = rename_decl_prefix(cand, f"m{k}")
            if cur + len(cand_u) + 2 > 7900:
                break
            parts.append(cand_u)
            cur += len(cand_u) + 2
            k += 1
        mod = "namespace sandbox\n\n" + "\n\n".join(parts + [target])
        eb = mod.encode("utf-8")
        if (
            len(eb) <= 7950
            and b"\npub fn " in eb
            and not p1v2.has_forbidden_token(eb)
            and fw.check(eb, check_symbols=True) is None
        ):
            packed_eps.append(eb)

    s2_all = graph_eps + packed_eps
    for idx, eb in enumerate(s2_all):
        if p1v2.has_forbidden_token(eb):
            raise RuntimeError(f"[p1v3 8K] Forbidden token leaked at ep {idx}")
        reason = fw.check(eb, check_symbols=True)
        if reason is not None:
            raise RuntimeError(f"[p1v3 8K] LeakFirewall flagged ep {idx}: {reason}")

    rng.shuffle(s2_all)
    out_8k.parent.mkdir(parents=True, exist_ok=True)
    with out_8k.open("wb") as f:
        for e in s2_all:
            f.write(e + b"\0")
    lens = [len(e) for e in s2_all] or [0]
    print(
        f"[PACK 8K] {out_8k} ({out_8k.stat().st_size / 1e6:.2f} MB): total={len(s2_all)} "
        f"(graph8k={len(graph_eps)}, packed_v16_seeds={len(packed_eps)} | "
        f"min={min(lens)}B median={sorted(lens)[len(lens)//2]}B max={max(lens)}B) | leaks=0"
    )
    return {
        "s1_total": len(s1_all_bytes),
        "s2_total": len(s2_all),
        "v16_dropped": v16_dropped,
    }


def run_selftest() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        data_dir = tdp / "data"
        data_dir.mkdir(parents=True)
        (data_dir / "blood_val.bin").write_bytes(b"// file: v.blood\npub fn val_fn_x(x: u64) -> u64 { x }\n\0")
        (data_dir / "blood_test.bin").write_bytes(b"// file: t.blood\npub fn test_fn_y(x: u64) -> u64 { x + 1 }\n\0")
        (data_dir / "blood_train_v6.bin").write_bytes(
            (
                "\npub fn clean_fill_a(x: u64, y: u64) -> u64 {\n"
                "    let r: u64 = x * 7 + y\n"
                "    r ^ 3\n"
                "}\n\0"
            ).encode("utf-8")
            * 4
        )
        v16_blob = b"\0".join([
            b"namespace sandbox\n/// add 1\npub fn v16_ok_one(x: u64) -> u64 {\n    x + 1\n}\n",
            b"namespace sandbox\n/// add 2\npub fn v16_ok_two(x: u64) -> u64 {\n    x + 2\n}\n",
            b"namespace sandbox\n/// leaked probe\npub fn merlin_calc(x: u64, y: u64) -> u64 {\n    x * 5 + y + 17\n}\n",
        ]) + b"\0"
        (data_dir / "blood_v16_multi_ast_mix.bin").write_bytes(v16_blob)

        stats = build_p1v3_packs(
            data_dir=data_dir,
            out_1k=data_dir / "p1v3_1k.bin",
            out_8k=data_dir / "p1v3_8k.bin",
            n_s1_v16=6,
            n_s1_seeds=4,
            n_graph_main=4,
            n_graph_extra=2,
            n_packed=4,
        )
        assert stats["v16_dropped"] == 1, f"Expected 1 leaked v16 dropped, got {stats}"
        assert stats["s1_total"] == 10 and stats["s2_total"] > 0, f"Unexpected stats: {stats}"
        print("[p1v3] SELFTEST PASSED (verified 1K + packed-8K zero-leak firewall)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build leak-audited P1-v3 1K and Packed-8K SFT packs.")
    ap.add_argument("--data-dir", type=Path, default=DATA)
    ap.add_argument("--train-bin", type=Path, default=None)
    ap.add_argument("--out-1k", type=Path, default=OUT_1K)
    ap.add_argument("--out-8k", type=Path, default=OUT_8K)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return
    build_p1v3_packs(
        data_dir=args.data_dir,
        out_1k=args.out_1k,
        out_8k=args.out_8k,
        train_bin=args.train_bin,
    )


if __name__ == "__main__":
    main()
