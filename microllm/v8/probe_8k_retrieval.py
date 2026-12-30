#!/usr/bin/env python3
"""Unconfounded distance-stratified 8 KB exact working-memory retrieval & 2-node join probe.

Places completely held-out `Probe*` struct + helper definitions at byte 0,
followed by realistic Blood distractor code of exact distance D in
{512, 2048, 4096, 6144, 7200} bytes, followed by a target function whose `///`
comment NEVER repeats the field names or helper name — forcing true exact
attention across D bytes to retrieve `hname(p.f1, p.f2) + p.f3 * k3`.

Scores exact target-body BPB via `engine_v8 score-prim --grad-ckpt --seq 8192`.
"""
import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

MICRO = Path("/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm")
ENGINE = MICRO / "runs/v8/build/engine_v8"
VAL_BIN = MICRO / "data/blood_val.bin"

DISTANCES = [512, 2048, 4096, 6144, 7200]

# Strictly held-out names never used in build_v8_long8k_pack.py
PROBE_CASES = [
    ("ProbeKestrel", "kestrel_calc", "plumage", "wing", "beak",  7, 13, 5),
    ("ProbeOsprey",  "osprey_calc",  "talon",   "crest","glide", 11, 4, 9),
    ("ProbeFalcon",  "falcon_calc",  "stoop",   "ridge","plume", 3, 19, 6),
    ("ProbeCondor",  "condor_calc",  "soar",    "span", "loft",  9,  8, 12),
    ("ProbeMerlin",  "merlin_calc",  "dart",    "sweep","quill", 5, 17, 4),
    ("ProbeHarrier", "harrier_calc", "hover",   "bank", "draft", 6, 11, 8),
    ("ProbePetrel",  "petrel_calc",  "shear",   "gust", "keel",  8, 15, 7),
    ("ProbeGannet",  "gannet_calc",  "plunge",  "tide", "foam",  4, 21, 3),
]


def load_filler_blob() -> str:
    raw = VAL_BIN.read_bytes().split(b"\0")
    chunks = []
    for d in raw:
        if 1500 <= len(d) <= 4500 and b"pub fn " in d:
            txt = d.decode("utf-8", errors="ignore")
            lines = [ln for ln in txt.splitlines() if not ln.startswith("namespace ")]
            chunks.append("\n".join(lines) + "\n\n")
        if len(chunks) >= 30:
            break
    return "".join(chunks)


def build_probe_episodes(filler: str):
    """Return list of (dist, ep_bytes) where each starts with `namespace sandbox\\n\\n`."""
    eps = []
    for dist in DISTANCES:
        for ci, (sname, hname, f1, f2, f3, k1, k2, k3) in enumerate(PROBE_CASES):
            header = (
                f"namespace sandbox\n\n"
                f"@derive(Copy)\n"
                f"pub struct {sname} {{\n"
                f"    pub {f1}: u64,\n"
                f"    pub {f2}: u64,\n"
                f"    pub {f3}: u64,\n"
                f"}}\n\n"
                f"pub fn {hname}(x: u64, y: u64) -> u64 {{\n"
                f"    x * {k1} + y + {k2}\n"
                f"}}\n\n"
            )
            rot = (ci * 1733 + dist) % max(1, len(filler) - 8200)
            fslice = filler[rot:] + filler[:rot]
            # Unconfounded spec: does NOT repeat f1, f2, f3, or hname!
            spec = f"/// Using the helper and fields of {sname} defined above, return helper(field1, field2) + field3 * {k3}.\n"
            sig = f"pub fn probe8k_join_{ci}(p: {sname}) -> u64 {{\n"
            body = f"    {hname}(p.{f1}, p.{f2}) + p.{f3} * {k3}\n}}\n"
            pad_len = max(64, dist - len(header))
            pad = fslice[:pad_len]
            nl = pad.rfind("\n")
            if nl > pad_len - 160:
                pad = pad[:nl + 1]
            # Ensure filler never splits mid-line before target pub fn
            ep = (header + "// --- intervening module declarations ---\n" + pad + "\n" + spec + sig + body).encode("utf-8")
            assert len(ep) <= 8160, f"Episode len {len(ep)} > 8160"
            eps.append((dist, ep))
    return eps


def run_probe(ckpt: Path, loc_w: int, arm: str = "v8_12l_d256_f896_ng65k"):
    filler = load_filler_blob()
    eps = build_probe_episodes(filler)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        bin_p = tdp / "probe8k.bin"
        csv_p = tdp / "probe8k.csv"
        bin_p.write_bytes(b"".join(ep + b"\0" for _, ep in eps))
        cmd = [
            str(ENGINE), "score-prim",
            "--arm", arm, "--seq", "8192", "--loc-w", str(loc_w),
            "--batch", "1", "--fp16", "--grad-ckpt",
            "--load", str(ckpt), "--train-bin", str(bin_p), "--out", str(csv_p),
        ]
        r = subprocess.run(cmd, cwd=str(MICRO), capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout)
            print(r.stderr, file=sys.stderr)
            sys.exit(r.returncode)
        rows = list(csv.DictReader(open(csv_p)))
        assert len(rows) == len(eps), f"Expected {len(eps)} scored rows, got {len(rows)}"
        by_d = {d: [] for d in DISTANCES}
        for (dist, _), row in zip(eps, rows):
            by_d[dist].append(float(row["body_bpb"]))
        parts = []
        for d in DISTANCES:
            mean_bpb = sum(by_d[d]) / len(by_d[d])
            parts.append(f"{d}B:{mean_bpb:.3f}")
        overall = sum(sum(v) for v in by_d.values()) / len(eps)
        far_mean = sum(sum(by_d[d]) for d in (4096, 6144, 7200)) / (3 * len(PROBE_CASES))
        print(f"[PROBE-8K] {ckpt.name} (loc_w={loc_w:4d}) | " + "  ".join(parts) +
              f" | all={overall:.3f}  far(4K-7.2K)={far_mean:.3f}", flush=True)
        return {d: round(sum(by_d[d]) / len(by_d[d]), 4) for d in DISTANCES}, round(far_mean, 4)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--loc-w", type=int, nargs="+", default=[1024, 8192])
    args = ap.parse_args()
    for lw in args.loc_w:
        run_probe(Path(args.ckpt), lw)
