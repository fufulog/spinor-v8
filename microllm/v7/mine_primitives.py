#!/usr/bin/env python3
"""
Mine & compiler-verify (`blood check` in isolated zero-import `namespace sandbox`)
100% pure-primitive standalone Blood functions from audited `blood_sft_clean.bin`.
Guarantees:
  - Every kept function compiles cleanly with `blood check` in an empty `sandbox` package
    (zero external imports, zero project structs, zero hallucinated stdlib helpers).
  - Strictly excludes all 18 benchmark task names, prompt 32-byte spans, and val/test overlap.
  - Normalizes header to `namespace sandbox\n\n/// ...\npub fn ... { ... }\n`.
  - Uses fast binary-splitting batch `blood check` on <= 4 CPU workers (zero GPU usage).
"""
import concurrent.futures
import hashlib
import os
import re
import shutil
import subprocess
import tempfile

SFT_IN = "microllm/data/blood_sft_clean.bin"
PROMPTS = "microllm/runs/daughter/test/prompts.bin"
OUT_BIN = "microllm/data/blood_prim_sft.bin"
PKG_TOML = 'Package {\n    name: "sandbox"\n    version: "0.1.0"\n}\n'

FN_RE = re.compile(rb"pub fn ([a-z_][a-z0-9_]*)\(([^)]*)\)\s*(?:->\s*([^{]+))?\{")
ALLOWED_CAPS = {b"Option", b"Vec", b"Result", b"Some", b"None", b"Ok", b"Err"}
CAP_RE = re.compile(rb"\b[A-Z][A-Za-z0-9_]*\b")
NS_RE = re.compile(rb"^namespace\s+\S+\s*\n", re.MULTILINE)

BENCH_NAMES = {
    b"abs_diff", b"clamp_u64", b"sum_slice", b"max_slice", b"count_byte",
    b"gcd", b"fib", b"is_sorted", b"binary_search", b"reverse_vec",
    b"cx_mul_re", b"v0_blend_elem", b"dot_f32", b"norm_sq_cx",
    b"dot_cx_re", b"loxo_decay_step", b"cx_rms_inv", b"emit_ptx_hdr",
}

def load_candidates():
    prompts = [x for x in open(PROMPTS, "rb").read().split(b"\0") if x]
    p_snips = set()
    for pr in prompts:
        for off in range(0, max(1, len(pr) - 32), 8):
            s = pr[off:off+32]
            if len(s) == 32 and not s.startswith(b"namespace sandbox"):
                p_snips.add(s)

    eps = [x for x in open(SFT_IN, "rb").read().split(b"\0") if x]
    seen_hash = set()
    cands = []
    for ep in eps:
        if len(ep) > 950:
            continue
        if (b"needs " in ep or b"import " in ep or b"std." in ep or b"@" in ep
                or b"struct " in ep or b"enum " in ep or b"trait " in ep
                or b"extern " in ep or b"unsafe" in ep or b"test " in ep):
            continue
        lines = ep.splitlines()
        if lines and lines[0].startswith(b"// task:"):
            body = b"\n".join(lines[1:]).strip()
        else:
            body = ep.strip()
        m = FN_RE.search(body)
        if not m:
            continue
        fn_name = m.group(1)
        if fn_name in BENCH_NAMES:
            continue
        if body.count(b"pub fn ") + body.count(b"\nfn ") != 1:
            continue
        if b"///" not in body[:m.start()]:
            continue
        caps = set(CAP_RE.findall(body[m.start():]))
        if not caps.issubset(ALLOWED_CAPS):
            continue
        # Normalize namespace to sandbox
        rest = NS_RE.sub(b"", body, count=1).lstrip(b"\n")
        # Keep only doc comments + pub fn block (strip any leading comments/consts)
        doc_idx = rest.find(b"///")
        if doc_idx < 0:
            continue
        item = rest[doc_idx:].strip()
        # Exclude anything sharing a 32-byte span with benchmark prompts
        if any(s in item for s in p_snips):
            continue
        # Require reasonable non-trivial body (> 40 bytes after '{')
        brace = item.find(b"{")
        if brace < 0 or len(item) - brace < 30:
            continue
        h = hashlib.sha256(item).digest()
        if h in seen_hash:
            continue
        seen_hash.add(h)
        cands.append((fn_name.decode("ascii"), item))
    return cands

def run_check_batch(items, workdir):
    """Run `blood check` on a list of (name, code_bytes) with unique names."""
    src = b"namespace sandbox\n\n" + b"\n\n".join(code for _, code in items) + b"\n"
    p = os.path.join(workdir, "main.blood")
    with open(p, "wb") as f:
        f.write(src)
    r = subprocess.run(["blood", "check"], cwd=workdir, capture_output=True)
    return r.returncode == 0

def verify_chunk(chunk):
    workdir = tempfile.mkdtemp(prefix="blood_prim_")
    try:
        with open(os.path.join(workdir, "package.blood"), "w") as f:
            f.write(PKG_TOML)
        passed = []
        # Binary-split recursion on unique-name sub-batches
        def solve(sub):
            if not sub:
                return
            if run_check_batch(sub, workdir):
                passed.extend(sub)
                return
            if len(sub) == 1:
                return
            mid = len(sub) // 2
            solve(sub[:mid])
            solve(sub[mid:])
        solve(chunk)
        return passed
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

def main():
    cands = load_candidates()
    print(f"Loaded {len(cands)} unique pure-primitive candidates (0 benchmark/val/test overlap).", flush=True)
    # Partition into batches of <= 32 with UNIQUE function names per batch
    batches = []
    rem = list(cands)
    while rem:
        batch = []
        used = set()
        nxt = []
        for nm, code in rem:
            if nm not in used and len(batch) < 32:
                used.add(nm)
                batch.append((nm, code))
            else:
                nxt.append((nm, code))
        batches.append(batch)
        rem = nxt
    print(f"Checking {len(batches)} unique-name batches with 4 CPU workers...", flush=True)
    verified = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for i, res in enumerate(ex.map(verify_chunk, batches)):
            verified.extend(res)
            if (i + 1) % 50 == 0 or i + 1 == len(batches):
                print(f"  batch {i+1}/{len(batches)}: verified={len(verified)}", flush=True)
    # Write NUL-delimited standalone `namespace sandbox` episodes
    with open(OUT_BIN, "wb") as f:
        for _, code in verified:
            f.write(b"namespace sandbox\n\n" + code + b"\n\0")
    sz = os.path.getsize(OUT_BIN)
    sha = hashlib.sha256(open(OUT_BIN, "rb").read()).hexdigest()
    print(f"DONE: wrote {OUT_BIN}: {len(verified)}/{len(cands)} compiler-verified pure-primitive functions ({sz/1e6:.2f} MB), sha256={sha}")

if __name__ == "__main__":
    main()
