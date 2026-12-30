#!/usr/bin/env python3
"""
Expand the compiler-verified pure-primitive standalone Blood SFT corpus by
extracting standalone documented pure-primitive functions from audited
`data/blood_train_v5.bin` (which already has zero val/test leakage) and
verifying every function via `blood check` in an isolated zero-import
`namespace sandbox` package.

Strict rules:
  - NEVER prints raw source code from blood_train_v5.bin (aggregate counts only!).
  - Excludes all 18 benchmark task names, 32-byte prompt spans, and exact
    duplicates of existing `data/blood_prim_sft.bin`.
  - Runs on <= 4 CPU workers with zero GPU contention.
"""
import concurrent.futures
import hashlib
import os
import re
import shutil
import subprocess
import tempfile

BASE_PRIM = "microllm/data/blood_prim_sft.bin"
TRAIN_V5 = "microllm/data/blood_train_v5.bin"
PROMPTS = "microllm/runs/daughter/test/prompts.bin"
OUT_BIN = "microllm/data/blood_prim_sft_v2.bin"
PKG_TOML = 'Package {\n    name: "sandbox"\n    version: "0.1.0"\n}\n'

ALLOWED_CAPS = {b"Option", b"Vec", b"Result", b"Some", b"None", b"Ok", b"Err"}
CAP_RE = re.compile(rb"\b[A-Z][A-Za-z0-9_]*\b")
FN_HDR_RE = re.compile(rb"(?m)^((?:[ \t]*///[^\n]*\n)+)pub fn ([a-z_][a-z0-9_]*)\(([^)\n]*)\)\s*(?:->\s*([^{\n]+))?\{")
BANNED_TOK = (b"needs ", b"import ", b"std.", b"@", b"struct ", b"enum ", b"trait ", b"extern ", b"unsafe", b"test ")

BENCH_NAMES = {
    b"abs_diff", b"clamp_u64", b"sum_slice", b"max_slice", b"count_byte",
    b"gcd", b"fib", b"is_sorted", b"binary_search", b"reverse_vec",
    b"cx_mul_re", b"v0_blend_elem", b"dot_f32", b"norm_sq_cx",
    b"dot_cx_re", b"loxo_decay_step", b"cx_rms_inv", b"emit_ptx_hdr",
}

def extract_brace_block(buf, open_idx, max_len=760):
    depth = 0
    in_str = False
    esc = False
    end = min(len(buf), open_idx + max_len)
    for i in range(open_idx, end):
        c = buf[i]
        if in_str:
            if esc:
                esc = False
            elif c == 92:  # '\\'
                esc = True
            elif c == 34:  # '"'
                in_str = False
        else:
            if c == 34:
                in_str = True
            elif c == 123:  # '{'
                depth += 1
            elif c == 125:  # '}'
                depth -= 1
                if depth == 0:
                    return i + 1
    return -1

def load_existing_and_prompts():
    prompts = [x for x in open(PROMPTS, "rb").read().split(b"\0") if x]
    p_snips = set()
    for pr in prompts:
        for off in range(0, max(1, len(pr) - 32), 8):
            s = pr[off:off + 32]
            if len(s) == 32 and not s.startswith(b"namespace sandbox"):
                p_snips.add(s)

    base_eps = [x for x in open(BASE_PRIM, "rb").read().split(b"\0") if x]
    seen_hash = set()
    base_items = []
    for ep in base_eps:
        doc_idx = ep.find(b"///")
        if doc_idx >= 0:
            item = ep[doc_idx:].strip()
            seen_hash.add(hashlib.sha256(item).digest())
            base_items.append(item)
    return base_items, seen_hash, p_snips

def scan_v5(seen_hash, p_snips, cap_new=12000):
    raw = open(TRAIN_V5, "rb").read()
    docs = raw.split(b"\0")
    cands = []
    for doc in docs:
        if len(cands) >= cap_new:
            break
        if b"///" not in doc or b"pub fn " not in doc:
            continue
        for m in FN_HDR_RE.finditer(doc):
            if len(cands) >= cap_new:
                break
            fn_name = m.group(2)
            if fn_name in BENCH_NAMES:
                continue
            open_idx = m.end() - 1
            end_idx = extract_brace_block(doc, open_idx, max_len=760)
            if end_idx < 0 or end_idx - open_idx < 30:
                continue
            item = doc[m.start():end_idx].strip()
            if len(item) > 900:
                continue
            if any(tok in item for tok in BANNED_TOK):
                continue
            fn_start = m.start(2) - m.start()
            caps = set(CAP_RE.findall(item[fn_start:]))
            if not caps.issubset(ALLOWED_CAPS):
                continue
            if any(s in item for s in p_snips):
                continue
            h = hashlib.sha256(item).digest()
            if h in seen_hash:
                continue
            seen_hash.add(h)
            cands.append((fn_name.decode("ascii"), item))
    return cands

def run_check_batch(items, workdir):
    src = b"namespace sandbox\n\n" + b"\n\n".join(code for _, code in items) + b"\n"
    with open(os.path.join(workdir, "main.blood"), "wb") as f:
        f.write(src)
    r = subprocess.run(["blood", "check"], cwd=workdir, capture_output=True)
    return r.returncode == 0

def verify_chunk(chunk):
    workdir = tempfile.mkdtemp(prefix="blood_v5prim_")
    try:
        with open(os.path.join(workdir, "package.blood"), "w") as f:
            f.write(PKG_TOML)
        passed = []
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
    base_items, seen_hash, p_snips = load_existing_and_prompts()
    print(f"Loaded {len(base_items)} existing verified primitives from {BASE_PRIM}.", flush=True)
    cands = scan_v5(seen_hash, p_snips, cap_new=12000)
    print(f"Extracted {len(cands)} additional unique pure-primitive candidates from audited blood_train_v5.bin.", flush=True)
    batches = []
    rem = list(cands)
    while rem:
        batch, used, nxt = [], set(), []
        for nm, code in rem:
            if nm not in used and len(batch) < 32:
                used.add(nm)
                batch.append((nm, code))
            else:
                nxt.append((nm, code))
        batches.append(batch)
        rem = nxt
    print(f"Verifying {len(batches)} unique-name batches on 4 CPU workers...", flush=True)
    added = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for i, res in enumerate(ex.map(verify_chunk, batches)):
            added.extend(code for _, code in res)
            if (i + 1) % 50 == 0 or i + 1 == len(batches):
                print(f"  batch {i+1}/{len(batches)}: new_verified={len(added)}", flush=True)

    all_items = base_items + added
    with open(OUT_BIN, "wb") as f:
        for code in all_items:
            f.write(b"namespace sandbox\n\n" + code + b"\n\0")
    sz = os.path.getsize(OUT_BIN)
    sha = hashlib.sha256(open(OUT_BIN, "rb").read()).hexdigest()
    has_loop = sum((b"for " in e or b"while " in e) for e in all_items)
    has_num = sum((b"u64" in e or b"f32" in e or b"f64" in e or b"i64" in e or b"u8" in e) for e in all_items)
    has_slice = sum((b"[" in e or b"Vec<" in e) for e in all_items)
    print(f"DONE: wrote {OUT_BIN}: {len(all_items)} total verified primitives (+{len(added)} from v5), "
          f"{sz/1e6:.2f} MB, loops={has_loop} ({100*has_loop/len(all_items):.1f}%), "
          f"numeric={has_num} ({100*has_num/len(all_items):.1f}%), slice/Vec={has_slice} ({100*has_slice/len(all_items):.1f}%), sha256={sha}")

if __name__ == "__main__":
    main()
