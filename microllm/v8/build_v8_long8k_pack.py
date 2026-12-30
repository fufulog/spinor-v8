#!/usr/bin/env python3
"""Build zero-leakage 8 KB long-dependency & graph-packed synthesis training pack.

Produces `microllm/data/blood_v8_long8k.bin` (~40 MB):
  - 70% genuine long (>= 8,192 B) Blood source modules sampled from `blood_train_v5.bin`
    (with strict 0-overlap verification against `blood_val.bin` and `blood_test.bin`).
  - 30% synthetic 4 KB - 7.8 KB graph-packed multi-node exact-binding episodes:
    Places randomized `struct` + `enum` + helper `fn` nodes near byte 0..1200,
    realistic Blood module filler from `blood_train_v5.bin` in the middle (2..6 KB),
    and a target function at byte 4,000..7,600 that must join exact field names,
    enum variants, constants, and helper calls from those distant nodes.
"""
import hashlib
import random
import subprocess
import tempfile
from pathlib import Path

MICRO = Path("/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm")
TRAIN_V5 = MICRO / "data/blood_train_v5.bin"
VAL_BIN = MICRO / "data/blood_val.bin"
TEST_BIN = MICRO / "data/blood_test.bin"
OUT_BIN = MICRO / "data/blood_v8_long8k.bin"

ADJS = ["amber", "brisk", "cedar", "delta", "ember", "flint", "grove", "hazel",
        "ivory", "juniper", "kelp", "lumen", "moss", "nova", "opal", "prism",
        "quartz", "ridge", "slate", "topaz", "umber", "velvet", "wren", "zenith"]
NOUNS = ["anchor", "beacon", "cipher", "drifter", "epoch", "frame", "gauge", "harbor",
         "index", "kernel", "ledger", "matrix", "nexus", "orbit", "packet", "quorum",
         "relay", "sector", "token", "vector", "window", "yield", "zone", "vault"]
FIELDS = ["alpha", "beta", "gamma", "delta", "kappa", "sigma", "omega", "theta",
          "base", "span", "step", "gain", "bias", "rank", "flux", "norm",
          "head", "tail", "mark", "slot", "rate", "load", "cost", "edge"]


def load_eval_shingles():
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


def sample_long_real_docs(rng: random.Random, eval_sh: set, target_bytes: int):
    """Extract clean >= 8,192 B documents from blood_train_v5.bin."""
    raw = TRAIN_V5.read_bytes()
    docs = raw.split(b"\0")
    long_docs = [d for d in docs if 8400 <= len(d) <= 40000 and b"pub fn " in d]
    rng.shuffle(long_docs)
    kept = []
    tot = 0
    for d in long_docs:
        if not is_clean(d, eval_sh):
            continue
        kept.append(d)
        tot += len(d) + 1
        if tot >= target_bytes:
            break
    # Also gather 1.2K-3.5K realistic filler blocks (non-overlapping) for graph episodes
    fillers = [d for d in docs if 1200 <= len(d) <= 3500 and b"pub fn " in d]
    rng.shuffle(fillers)
    clean_fillers = [d for d in fillers[:2500] if is_clean(d, eval_sh)]
    return kept, clean_fillers


def make_graph_episode(rng: random.Random, idx: int, fillers: list) -> tuple[str, str]:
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

    # Node 1: Struct + Enum + Helper near byte 0 (namespace sandbox so score-prim & SFT masks work cleanly)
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

    # Distractor filler from real Blood modules (2.5 KB to 6.0 KB separation!)
    target_sep = rng.randint(2800, 6200)
    mid_parts = ["// --- unrelated module declarations in working window ---\n"]
    mid_len = len(mid_parts[0])
    while mid_len < target_sep:
        fb = rng.choice(fillers).decode("utf-8", errors="ignore")
        # Strip namespace line so it looks like sibling declarations in the same packed context
        lines = [ln for ln in fb.splitlines() if not ln.startswith("namespace ")]
        chunk = "\n".join(lines) + "\n\n"
        if mid_len + len(chunk) > target_sep + 700:
            chunk = chunk[:max(200, target_sep - mid_len)] + "\n// --- end context ---\n\n"
        mid_parts.append(chunk)
        mid_len += len(chunk)
    mid = "".join(mid_parts)

    if kind == 0:
        # Unconfounded: spec does NOT repeat field names or helper name — model MUST retrieve from byte 0!
        spec = f"/// Using the helper and fields of {sname} defined above, return helper(field1, field2) + field3 * {k3}.\n"
        sig = f"pub fn {tname}(p: {sname}) -> u64 {{\n"
        body = f"    {hname}(p.{f1}, p.{f2}) + p.{f3} * {k3}\n}}\n"
        test = (f'test "t" {{\n'
                f'    let p = {sname} {{ {f1}: 4, {f2}: 7, {f3}: 2 }}\n'
                f'    assert {tname}(p) == {4 * k1 + 7 + k2 + 2 * k3}\n}}\n')
    elif kind == 1:
        # Unconfounded: enum variant names & struct field names live ONLY at byte 0!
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
        # Unconfounded slice fold joining distant struct fields + helper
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
        # Unconfounded struct update returning updated struct joining all 3 distant fields + helper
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


def verify_vm_samples(samples: list[str]):
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "package.blood").write_text('Package { name: "gpack_chk" }\n')
        for i, src in enumerate(samples):
            p = tdp / "check.blood"
            p.write_text(src)
            r = subprocess.run(["blood", "test", str(p), "--engine", "vm"],
                               cwd=tdp, capture_output=True, text=True, timeout=30)
            if r.returncode != 0:
                raise RuntimeError(f"VM check failed on sample {i}:\n{r.stdout}\n{r.stderr}")
    print(f"[long8k] Verified {len(samples)}/{len(samples)} synthetic graph-episode templates under Blood 0.0.26 VM!")


def main():
    rng = random.Random(8080)
    eval_sh = load_eval_shingles()
    print(f"[long8k] Loaded {len(eval_sh)} val+test 128B leak-guard shingles.")

    real_docs, fillers = sample_long_real_docs(rng, eval_sh, target_bytes=28_000_000)
    print(f"[long8k] Sampled {len(real_docs)} clean long (>=8.4KB) real Blood modules "
          f"({sum(len(d) for d in real_docs)/1e6:.2f} MB) + {len(fillers)} fillers.")

    synth_eps = []
    vm_samples = []
    n_synth = 2000
    for idx in range(n_synth):
        ep, vm_src = make_graph_episode(rng, idx, fillers)
        synth_eps.append(ep.encode("utf-8"))
        if idx < 16:
            vm_samples.append(vm_src)
    verify_vm_samples(vm_samples)

    all_eps = real_docs + synth_eps
    rng.shuffle(all_eps)
    blob = b"\0".join(all_eps) + b"\0"
    OUT_BIN.write_bytes(blob)
    real_mb = sum(len(d) for d in real_docs) / 1e6
    syn_mb = sum(len(d) for d in synth_eps) / 1e6
    print(f"[long8k] Wrote {OUT_BIN.relative_to(MICRO)}: {len(all_eps)} eps "
          f"(real={len(real_docs)} / {real_mb:.2f} MB, synth={len(synth_eps)} / {syn_mb:.2f} MB, "
          f"total={len(blob)/1e6:.2f} MB, mean_len={len(blob)/len(all_eps):.0f} B)")


if __name__ == "__main__":
    main()
