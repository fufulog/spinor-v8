#!/usr/bin/env python3
"""Build zero-leakage 8 KB long-dependency & graph-packed synthesis training pack.

Produces `microllm/data/blood_v8_long8k.bin` (~40 MB):
  - 70% genuine long (>= 8,192 B) Blood source modules sampled from `blood_train_v6.bin`
    (or `blood_train_v5.bin` fallback) with strict multi-layer `LeakFirewall` verification
    against `blood_val.bin`, `blood_test.bin`, and all 10 Blood evaluation suites.
  - 30% synthetic 4 KB - 7.8 KB graph-packed multi-node exact-binding episodes:
    Places randomized `struct` + `enum` + helper `fn` nodes near byte 0..1200,
    leak-audited Blood module filler in the middle (2..6 KB), and a target function
    at byte 4,000..7,600 that must join exact field names, enum variants, constants,
    and helper calls from those distant nodes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Sequence, Tuple

MICRO = Path(__file__).resolve().parents[1]
DEFAULT_DATA = MICRO / "data"
DEFAULT_OUT = DEFAULT_DATA / "blood_v8_long8k.bin"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from leak_guard import LeakFirewall

ADJS = ["amber", "brisk", "cedar", "delta", "ember", "flint", "grove", "hazel",
        "ivory", "juniper", "kelp", "lumen", "moss", "nova", "opal", "prism",
        "quartz", "ridge", "slate", "topaz", "umber", "velvet", "wren", "zenith"]
NOUNS = ["anchor", "beacon", "cipher", "drifter", "epoch", "frame", "gauge", "harbor",
         "index", "kernel", "ledger", "matrix", "nexus", "orbit", "packet", "quorum",
         "relay", "sector", "token", "vector", "window", "yield", "zone", "vault"]
FIELDS = ["alpha", "beta", "gamma", "delta", "kappa", "sigma", "omega", "theta",
          "base", "span", "step", "gain", "bias", "rank", "flux", "norm",
          "head", "tail", "mark", "slot", "rate", "load", "cost", "edge"]


def resolve_base_bin(data_dir: Path, override: Path | None = None) -> Path:
    if override is not None:
        return override
    v6 = data_dir / "blood_train_v6.bin"
    if v6.exists():
        return v6
    return data_dir / "blood_train_v5.bin"


def sample_long_real_docs(
    rng: random.Random,
    base_bin: Path,
    fw: LeakFirewall,
    target_bytes: int,
) -> Tuple[List[bytes], List[bytes], int]:
    """Extract clean >= 8,400 B documents and 1.2K-3.5K filler blocks from `base_bin`."""
    raw = base_bin.read_bytes()
    docs = raw.split(b"\0")
    long_docs = [d for d in docs if 8400 <= len(d) <= 40000 and b"pub fn " in d]
    rng.shuffle(long_docs)
    kept: List[bytes] = []
    dropped = 0
    tot = 0
    for d in long_docs:
        if fw.check(d, check_symbols=True) is not None:
            dropped += 1
            continue
        kept.append(d)
        tot += len(d) + 1
        if tot >= target_bytes:
            break

    fillers = [d for d in docs if 1200 <= len(d) <= 3500 and b"pub fn " in d]
    rng.shuffle(fillers)
    clean_fillers: List[bytes] = []
    for d in fillers[:2500]:
        if fw.check(d, check_symbols=True) is None:
            clean_fillers.append(d)
        else:
            dropped += 1
    return kept, clean_fillers, dropped


def make_graph_episode(rng: random.Random, idx: int, fillers: Sequence[bytes]) -> Tuple[str, str]:
    """Generate one 4.5K-7.7K Blood graph-packed multi-node synthesis episode.

    Returns (full_episode_text, optional_vm_check_source_without_filler).
    """
    adj = rng.choice(ADJS)
    noun = rng.choice(NOUNS)
    tag = f"{adj}_{noun}_{idx}"
    sname = f"{adj.capitalize()}{noun.capitalize()}{idx}"
    ename = f"{adj.capitalize()}Mode{idx}"
    f1, f2, f3 = rng.sample(FIELDS, 3)
    v1, v2, v3 = rng.sample(["Idle", "Boost", "Clamp", "Shift", "Drain", "Scale", "Pulse", "Guard"], 3)
    hname = f"h_{tag}"
    tname = f"synth_{tag}"
    k1 = rng.randint(2, 13)
    k2 = rng.randint(1, 29)
    k3 = rng.randint(3, 19)
    kind = idx % 4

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

    target_sep = rng.randint(2800, 6200)
    mid_parts = ["// --- unrelated module declarations in working window ---\n"]
    mid_len = len(mid_parts[0])
    while mid_len < target_sep:
        if fillers:
            fb = rng.choice(fillers).decode("utf-8", errors="ignore")
            lines = [
                ln for ln in fb.splitlines()
                if not ln.startswith("namespace ")
                and not ln.startswith("// file: ")
                and not ln.startswith("// repo: ")
            ]
            chunk = "\n".join(lines) + "\n\n"
        else:
            chunk = f"pub fn aux_pad_{idx}_{mid_len}(x: u64) -> u64 {{\n    x + 1\n}}\n\n"
        if mid_len + len(chunk) > target_sep + 700:
            chunk = chunk[:max(200, target_sep - mid_len)] + "\n// --- end context ---\n\n"
        mid_parts.append(chunk)
        mid_len += len(chunk)
    mid = "".join(mid_parts)

    if kind == 0:
        spec = f"/// Using the helper and fields of {sname} defined above, return helper(field1, field2) + field3 * {k3}.\n"
        sig = f"pub fn {tname}(p: {sname}) -> u64 {{\n"
        body = f"    {hname}(p.{f1}, p.{f2}) + p.{f3} * {k3}\n}}\n"
        test = (f'test "t" {{\n'
                f'    let p = {sname} {{ {f1}: 4, {f2}: 7, {f3}: 2 }}\n'
                f'    assert {tname}(p) == {4 * k1 + 7 + k2 + 2 * k3}\n}}\n')
    elif kind == 1:
        spec = (f"/// Match the 3 variants of {ename} with {sname} p: unit => field3, "
                f"1-arg(w) => helper(field1, w), 2-arg(a, b) => a * field2 + b.\n")
        sig = f"pub fn {tname}(m: {ename}, p: {sname}) -> u64 {{\n"
        body = (f"    match m {{\n"
                f"        .{v1} => p.{f3},\n"
                f"        .{v2}(w) => {hname}(p.{f1}, w),\n"
                f"        .{v3}(a, b) => a * p.{f2} + b,\n"
                f"    }}\n}}\n")
        test = (f'test "t" {{\n'
                f'    let p = {sname} {{ {f1}: 3, {f2}: 5, {f3}: 11 }}\n'
                f'    assert {tname}(.{v1}, p) == 11\n'
                f'    assert {tname}(.{v2}(4), p) == {3 * k1 + 4 + k2}\n'
                f'    assert {tname}(.{v3}(2, 9), p) == {2 * 5 + 9}\n}}\n')
    elif kind == 2:
        spec = f"/// Sum helper(field1, field3) over all items in xs where field2 >= {k3}.\n"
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
                f'    assert {tname}([a, b]) == {2 * k1 + 5 + k2}\n}}\n')
    else:
        spec = f"/// Return updated {sname} with field1 = helper(field2, field3), field2 = field1 + {k3}, field3 unchanged.\n"
        sig = f"pub fn {tname}(p: {sname}) -> {sname} {{\n"
        body = (f"    {sname} {{\n"
                f"        {f1}: {hname}(p.{f2}, p.{f3}),\n"
                f"        {f2}: p.{f1} + {k3},\n"
                f"        {f3}: p.{f3},\n"
                f"    }}\n}}\n")
        test = (f'test "t" {{\n'
                f'    let p = {sname} {{ {f1}: 3, {f2}: 6, {f3}: 2 }}\n'
                f'    let q = {tname}(p)\n'
                f'    assert q.{f1} == {6 * k1 + 2 + k2}\n'
                f'    assert q.{f2} == {3 + k3}\n'
                f'    assert q.{f3} == 2\n}}\n')

    full_ep = node1 + mid + spec + sig + body
    vm_src = node1 + spec + sig + body + "\n" + test
    return full_ep, vm_src


def verify_vm_samples(samples: Sequence[str], skip_vm_check: bool = False) -> None:
    if skip_vm_check:
        print(f"[long8k] Skipped Blood VM check on {len(samples)} synthetic samples (--skip-vm-check).")
        return
    if shutil.which("blood") is None:
        raise RuntimeError(
            "`blood` compiler not found on PATH; install Blood 0.0.26+ or pass --skip-vm-check for offline dry-runs."
        )
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "package.blood").write_text('Package { name: "gpack_chk" }\n', encoding="utf-8")
        for i, src in enumerate(samples):
            p = tdp / "check.blood"
            p.write_text(src, encoding="utf-8")
            r = subprocess.run(
                ["blood", "test", str(p), "--engine", "vm"],
                cwd=tdp,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if r.returncode != 0:
                raise RuntimeError(f"VM check failed on sample {i}:\n{r.stdout}\n{r.stderr}")
    print(f"[long8k] Verified {len(samples)}/{len(samples)} synthetic graph-episode templates under Blood 0.0.26 VM!")


def build_long8k_pack(
    data_dir: Path,
    out_bin: Path,
    base_bin: Path | None = None,
    target_real_bytes: int = 28_000_000,
    n_synth: int = 2000,
    skip_vm_check: bool = False,
) -> Dict[str, int]:
    rng = random.Random(8080)
    src_bin = resolve_base_bin(data_dir, base_bin)
    if not src_bin.exists():
        raise FileNotFoundError(f"Base training corpus not found: {src_bin}")

    fw = LeakFirewall.from_standard_guards(data_dir, include_zpd=True, min_code_run=128)
    print(
        f"[long8k] Source={src_bin.name} | LeakFirewall={fw.num_protected_docs} protected docs, "
        f"{len(fw.banned_symbols)} banned symbols (stride-1 exact >=128B code runs)"
    )

    real_docs, fillers, dropped_real = sample_long_real_docs(
        rng, src_bin, fw, target_bytes=target_real_bytes
    )
    print(
        f"[long8k] Sampled {len(real_docs)} clean long (>=8.4KB) real Blood modules "
        f"({sum(len(d) for d in real_docs)/1e6:.2f} MB) + {len(fillers)} fillers (dropped_leaks={dropped_real})."
    )

    synth_eps: List[bytes] = []
    vm_samples: List[str] = []
    idx = 0
    attempts = 0
    while len(synth_eps) < n_synth and attempts < max(n_synth * 3, 16):
        attempts += 1
        ep, vm_src = make_graph_episode(rng, idx, fillers)
        idx += 1
        eb = ep.encode("utf-8")
        if fw.check(eb, check_symbols=True) is not None:
            continue
        synth_eps.append(eb)
        if len(vm_samples) < 16:
            vm_samples.append(vm_src)
    verify_vm_samples(vm_samples, skip_vm_check=skip_vm_check)

    all_eps = real_docs + synth_eps
    for ep_i, ep_b in enumerate(all_eps):
        chk = fw.check(ep_b, check_symbols=True)
        if chk is not None:
            raise RuntimeError(f"[long8k] post-build leak at ep {ep_i}: {chk}")

    rng.shuffle(all_eps)
    blob = b"\0".join(all_eps) + b"\0"
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_bin.write_bytes(blob)
    real_mb = sum(len(d) for d in real_docs) / 1e6
    syn_mb = sum(len(d) for d in synth_eps) / 1e6
    mean_len = (len(blob) / len(all_eps)) if all_eps else 0.0
    print(
        f"[long8k] Wrote {out_bin}: {len(all_eps)} eps "
        f"(real={len(real_docs)} / {real_mb:.2f} MB, synth={len(synth_eps)} / {syn_mb:.2f} MB, "
        f"total={len(blob)/1e6:.2f} MB, mean_len={mean_len:.0f} B, 0 leaks)"
    )
    return {
        "real_docs": len(real_docs),
        "fillers": len(fillers),
        "dropped_real": dropped_real,
        "synth_eps": len(synth_eps),
    }


def run_selftest() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        data_dir = tdp / "data"
        data_dir.mkdir(parents=True)

        # Build a 10 KB protected test module
        test_lines = ["// file: eval/long_heldout.blood\n"]
        for k in range(145):
            test_lines.append(
                f"pub fn heldout_stage_{k}(a: u64, b: u64) -> u64 {{\n"
                f"    ((a * {k + 3}) ^ (b + {k * 7 + 11})) + {k + 19}\n"
                f"}}\n"
            )
        test_mod = "".join(test_lines).encode("utf-8")
        assert len(test_mod) >= 9500
        (data_dir / "blood_val.bin").write_bytes(b"// file: eval/v.blood\npub fn v_fn(x: u64) -> u64 { x }\n\0")
        (data_dir / "blood_test.bin").write_bytes(test_mod + b"\0")

        # Clean >= 8.5 KB training module
        clean_long = "".join(
            f"pub fn clean_mod_fn_{k}(x: u64, y: u64) -> u64 {{\n    x * {k + 5} + y + {k * 3 + 1}\n}}\n"
            for k in range(165)
        ).encode("utf-8")
        assert len(clean_long) >= 8500

        # Clean 1.8 KB filler module
        clean_filler = "".join(
            f"pub fn filler_fn_{k}(z: u64) -> u64 {{\n    (z + {k + 2}) * 3\n}}\n"
            for k in range(32)
        ).encode("utf-8")
        assert 1200 <= len(clean_filler) <= 3500

        # Adversarial +7-byte shifted verbatim copy of test_mod (missed 255/256 times by old step=256/512!)
        shifted_test_copy = b"// +7B\n" + test_mod

        (data_dir / "blood_train_v6.bin").write_bytes(
            b"\0".join([clean_long, shifted_test_copy, clean_filler]) + b"\0"
        )
        out_bin = data_dir / "blood_v8_long8k.bin"
        stats = build_long8k_pack(
            data_dir=data_dir,
            out_bin=out_bin,
            target_real_bytes=50_000,
            n_synth=8,
            skip_vm_check=True,
        )
        assert stats["real_docs"] == 1, f"Expected 1 clean long doc, got {stats}"
        assert stats["dropped_real"] == 1, f"Expected 1 shifted 10KB leak dropped, got {stats}"
        assert stats["synth_eps"] == 8, f"Expected 8 synth eps, got {stats}"
        print("[long8k] SELFTEST PASSED (caught +7B phase-shifted 10KB test module & verified synth pack)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build zero-leakage V8 8KB long-dependency training pack.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--base-bin", type=Path, default=None, help="Override base train .bin (defaults to v6 then v5)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--target-real-bytes", type=int, default=28_000_000)
    ap.add_argument("--n-synth", type=int, default=2000)
    ap.add_argument("--skip-vm-check", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return
    build_long8k_pack(
        data_dir=args.data_dir,
        out_bin=args.out,
        base_bin=args.base_bin,
        target_real_bytes=args.target_real_bytes,
        n_synth=args.n_synth,
        skip_vm_check=args.skip_vm_check,
    )


if __name__ == "__main__":
    main()
