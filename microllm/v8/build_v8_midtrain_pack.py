#!/usr/bin/env python3
"""Build clean, zero-import, zero-leakage algorithmic Blood mid-training corpus
`microllm/data/blood_v8_midtrain_algo.bin` for Stage 2 (4K context + algorithmic mid-training WSD cooldown).

Sources (all previously verified under Blood check/test with zero external repo APIs):
  - data/blood_prim_bal_tr.bin        (balanced float/slice/int/str verified pure primitives)
  - data/blood_coder_v3_tr.bin        (pure primitives + verified semantic/check repairs)
  - data/blood_v14_pure.bin           (149 verified rich Blood primitives)
  - data/blood_v15_2_param_pure.bin   (422 verified parametric signature-colliding structs/enums/Map/Set/Bytes)
  - runs/v16/v16_multi_ast_eps.jsonl  (165 verified 3-AST multi-style implementations)
  - data/blood_v15_repairs.bin        (2,205 verified GPU KV-closure compiler repair trajectories)

Strict zero-leakage audit via `LeakFirewall` (`leak_guard.py`) against:
  - `blood_val.bin` and `blood_test.bin` (exact/compact/comment-stripped SHA-256, stride-1
    pigeonhole-exact `>= 128 B` comment-free code runs, and `(k=24, w=16)` winnowing containment)
  - All 10 evaluation suites (`UNSEEN_RICH_12`, `Suite-16`, `Eve-31`, `Eve-Old88`, `Eve-Hard32`,
    `8K-Live Probes`, `Contrastive-10`, `V11-6fn`, `18-Task`, and `Fresh-ZPD-240`), including
    generics-aware `fn`/`struct`/`enum`/`trait` symbol definitions.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
from typing import Dict, List, Sequence, Tuple

MICRO = Path(__file__).resolve().parents[1]
DEFAULT_DATA = MICRO / "data"
DEFAULT_OUT = DEFAULT_DATA / "blood_v8_midtrain_algo.bin"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from leak_guard import LeakFirewall


def load_nul_eps(path: Path) -> List[bytes]:
    if not path.exists():
        return []
    raw = path.read_bytes().split(b"\0")
    return [x for x in raw if len(x.strip()) >= 24]


def dedup_clean(eps: Sequence[bytes], label: str, fw: LeakFirewall) -> Tuple[List[bytes], Counter]:
    seen = set()
    kept: List[bytes] = []
    reasons: Counter = Counter()
    for e in eps:
        h = hashlib.sha256(e).digest()
        if h in seen:
            continue
        seen.add(h)
        reason = fw.check(e, check_symbols=True)
        if reason is None:
            kept.append(e)
        else:
            reasons[reason.split(":", 1)[0]] += 1
    dropped = sum(reasons.values())
    detail = f" ({dict(reasons)})" if dropped else ""
    print(f"  {label:24s}: raw={len(eps):5d}  unique_clean={len(kept):5d}  dropped_leak={dropped:4d}{detail}")
    return kept, reasons


def build_midtrain_pack(
    data_dir: Path,
    out_path: Path,
    runs_dir: Path | None = None,
    min_code_run: int = 128,
) -> Dict[str, int]:
    runs_root = runs_dir if runs_dir is not None else (MICRO / "runs")
    fw = LeakFirewall.from_standard_guards(
        data_dir,
        include_zpd=True,
        min_code_run=min_code_run,
        auto_export_eval=True,
    )
    print(
        f"[midtrain pack] LeakFirewall active: {fw.num_protected_docs} protected docs, "
        f"{len(fw.banned_symbols)} protected symbols, min_code_run={fw.min_code_run}B (stride-1)"
    )

    tot_reasons: Counter = Counter()

    def run_src(eps: Sequence[bytes], label: str) -> List[bytes]:
        kept, r = dedup_clean(eps, label, fw)
        tot_reasons.update(r)
        return kept

    prim_bal = run_src(load_nul_eps(data_dir / "blood_prim_bal_tr.bin"), "blood_prim_bal_tr")
    coder_v3 = run_src(load_nul_eps(data_dir / "blood_coder_v3_tr.bin"), "blood_coder_v3_tr")
    v14_pure = run_src(load_nul_eps(data_dir / "blood_v14_pure.bin"), "blood_v14_pure")
    v15_param = run_src(load_nul_eps(data_dir / "blood_v15_2_param_pure.bin"), "blood_v15_2_param")
    v15_rep = run_src(load_nul_eps(data_dir / "blood_v15_repairs.bin"), "blood_v15_repairs")

    v16_ma_raw: List[bytes] = []
    p16 = runs_root / "v16/v16_multi_ast_eps.jsonl"
    if p16.exists():
        with p16.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    txt = (r["prompt"] + r["body"]).encode("utf-8")
                    v16_ma_raw.append(txt)
    v16_ma = run_src(v16_ma_raw, "v16_multi_ast")

    # Deduplicate across prim_bal + coder_v3 so pure primitives aren't double-counted
    base_seen = set()
    base_pool: List[bytes] = []
    for e in prim_bal + coder_v3:
        h = hashlib.sha256(e).digest()
        if h not in base_seen:
            base_seen.add(h)
            base_pool.append(e)

    # Balanced composition (modest repeat <= 4x on high-diversity Multi-AST & parametric rich Blood;
    # zero over-repetition so we avoid V15.1-style template collapse!)
    final_eps: List[bytes] = []
    final_eps.extend(base_pool)           # ~10k unique pure Blood primitives + repairs (1x)
    final_eps.extend(v15_rep)             # ~2k unique GPU KV-closure compiler repairs (1x)
    final_eps.extend(v14_pure * 2)        # 149 rich primitives (2x)
    final_eps.extend(v15_param * 3)       # 422 parametric rich Blood structs/enums/Map/Set/Bytes (3x)
    final_eps.extend(v16_ma * 4)          # 165 3-AST multi-style Blood implementations (4x)

    rng = random.Random(8080)
    rng.shuffle(final_eps)

    # Final post-composition verification gate
    for idx, ep in enumerate(final_eps):
        chk = fw.check(ep, check_symbols=True)
        if chk is not None:
            raise RuntimeError(f"[midtrain pack] post-filter leak at ep {idx}: {chk}")

    buf = bytearray()
    for e in final_eps:
        buf.extend(e.rstrip(b"\n\0"))
        buf.extend(b"\n\0")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    sha = hashlib.sha256(buf).hexdigest()[:12]
    dropped_total = sum(tot_reasons.values())
    print(
        f"\n[midtrain pack] WROTE {out_path} ({len(buf)/1e6:.2f} MB, {len(final_eps)} eps, "
        f"dropped={dropped_total}, sha={sha}, 0 leaks)"
    )
    return {
        "final_eps": len(final_eps),
        "bytes": len(buf),
        "dropped": dropped_total,
    }


def run_selftest() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        data_dir = tdp / "data"
        runs_dir = tdp / "runs"
        data_dir.mkdir(parents=True)
        (runs_dir / "v16").mkdir(parents=True)

        heldout_fn = (
            "pub fn secret_lattice_fold(xs: [u64], k: u64) -> u64 {\n"
            "    let acc: u64 = 17\n"
            "    for v in xs {\n"
            "        let step: u64 = (v * 13 + k) ^ (acc >> 3)\n"
            "        acc = acc + step + (v & 255)\n"
            "    }\n"
            "    acc ^ (k * 31)\n"
            "}\n"
        )
        # Pad heldout doc so old step=64 indexing lands at fixed phase
        val_doc = ("// file: eval/val_mod.blood\n" + ("// pad_line_0123456789\n" * 4) + heldout_fn).encode("utf-8")
        (data_dir / "blood_val.bin").write_bytes(val_doc + b"\0")
        (data_dir / "blood_test.bin").write_bytes(b"// file: eval/test_mod.blood\npub fn t_only(x: u64) -> u64 { x + 1 }\n\0")

        clean_1 = (
            "pub fn clean_prefix_sum(xs: [u64]) -> u64 {\n"
            "    let total: u64 = 0\n"
            "    for x in xs { total += x }\n"
            "    total\n"
            "}\n"
        ).encode("utf-8")
        clean_2 = (
            "pub fn clean_ clamp_pair(a: u64, hi: u64) -> u64 {\n"
            "    if a > hi { hi } else { a }\n"
            "}\n".replace("clean_ clamp_pair", "clean_clamp_pair")
        ).encode("utf-8")

        # Attack 1: 17-byte phase shift + renamed fn (slipped past old step=64 vs step=32 check)
        shifted_leak = (
            "// 17B phase pad!\n"
            + heldout_fn.replace("secret_lattice_fold", "renamed_helper_17")
        ).encode("utf-8")

        # Attack 2: Comment-injected disguise of < 260B heldout function
        comment_leak = (
            "pub fn disguised_fold(xs: [u64], k: u64) -> u64 {\n"
            "    /* injected block comment */ let acc: u64 = 17 // inline\n"
            "    for v in xs {\n"
            "        // another comment\n"
            "        let step: u64 = (v * 13 + k) ^ (acc >> 3)\n"
            "        acc = acc + step + (v & 255)\n"
            "    }\n"
            "    acc ^ (k * 31)\n"
            "}\n"
        ).encode("utf-8")

        # Attack 3: Generic benchmark function signature `pub fn binary_search<T>(` (missed by old regex)
        generic_sym_leak = (
            "pub fn binary_search<T>(xs: [T], target: u64) -> i64 {\n"
            "    if xs.len() == 0 { return -1 }\n"
            "    0\n"
            "}\n"
        ).encode("utf-8")

        (data_dir / "blood_prim_bal_tr.bin").write_bytes(
            b"\0".join([clean_1, shifted_leak, comment_leak, generic_sym_leak, clean_2]) + b"\0"
        )
        out_bin = data_dir / "blood_v8_midtrain_algo.bin"
        stats = build_midtrain_pack(data_dir=data_dir, out_path=out_bin, runs_dir=runs_dir)
        assert stats["final_eps"] == 2, f"Expected 2 clean eps, got {stats}"
        assert stats["dropped"] == 3, f"Expected 3 dropped leaks, got {stats}"
        print("[midtrain pack] SELFTEST PASSED (caught phase-shifted, comment-injected, and generic-fn leaks)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build leak-audited V8 algorithmic mid-training pack.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--min-code-run", type=int, default=128)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return
    build_midtrain_pack(data_dir=args.data_dir, out_path=args.out, min_code_run=args.min_code_run)


if __name__ == "__main__":
    main()
