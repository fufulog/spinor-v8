#!/usr/bin/env python3
"""
Build Execution-Verified, Bucket-Balanced, Anchor-Preserving Frontier Pack
(`data/blood_coder_v3_exec_zpd.bin`) for 41.2M Spinor-V7-6L on RTX 5050 GPU:
  - Preserves exact 4-way type balance across float / slice / int / str
  - Preserves clean short low-BPB anchors (p0..p88) so terminating syntax never regresses
  - Concentrates 50% of the pack on execution-verified on-policy repairs (30% semantic_repair
    + 20% check_repair, trimming only unlearnable top-12% BPB outliers > p88)
Never prints raw source code (aggregate counts and SHA-256 only).
"""
import csv, hashlib, os, random, sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "v7"))
from diff_test_blood import bucket_of

def kind_of(ep: bytes) -> str:
    if b"Previous attempt failed: type-checked cleanly" in ep:
        return "semantic_repair"
    if b"Previous attempt failed:" in ep:
        return "check_repair"
    return "normal"

raw = open("data/blood_coder_v3_tr.bin", "rb").read()
rows = list(csv.DictReader(open("runs/v11/coder_v3_scores_v2.csv")))

# Deduplicate first to measure exact unique pool per (kind, bucket), then trim ONLY top-12% BPB outliers!
uniq = defaultdict(dict)
for r in rows:
    off, ln, bpb = int(r["off"]), int(r["len"]), float(r["body_bpb"])
    ep = raw[off:off + ln]
    h = hashlib.blake2b(ep, digest_size=16).digest()
    k = kind_of(ep)
    pfn = ep.rfind(b"\npub fn ")
    sig_span = ep[pfn:] if pfn >= 0 else ep
    b = bucket_of(sig_span)
    if h not in uniq[(k, b)]:
        uniq[(k, b)][h] = (bpb, ep)

rng = random.Random(20261228)
selected = []
# Target: 12,000 total episodes, 100% bucket-balanced across 4 buckets (3,000 each):
#   - 1,500 clean normal anchors (50% of bucket) from [p0..p88] (keeps clean short functions!)
#   -   900 semantic_repair (30% of bucket — execution ZPD frontier!) from [p0..p88]
#   -   600 check_repair    (20% of bucket — syntax/type ZPD frontier!) from [p0..p88]
QUOTAS = {"normal": 1500, "semantic_repair": 900, "check_repair": 600}
BUCKETS = ("float", "slice", "int", "str")

print("Execution-Verified Bucket-Balanced Anchor-Preserving Frontier Pack ([p0..p88], 50% anchor / 30% sem_rep / 20% chk_rep):")
for k in ("normal", "semantic_repair", "check_repair"):
    for b in BUCKETS:
        arr = sorted(uniq[(k, b)].values(), key=lambda x: x[0])
        if not arr:
            continue
        hi = max(1, int(0.88 * len(arr)))
        kept = [ep for _, ep in arr[:hi]]
        q = QUOTAS[k]
        # Deterministic balanced fill preserving exact bucket weight
        reps = (q + len(kept) - 1) // len(kept)
        pool = (kept * reps)
        rng.shuffle(pool)
        chosen = pool[:q]
        selected.extend(chosen)
        print(f"  {k+':'+b:26s} | uniq={len(arr):4d} -> kept_p88={len(kept):4d} -> quota={len(chosen):4d} (max_bpb={arr[hi-1][0]:.3f})")

rng.shuffle(selected)
out = b"\x00".join(selected) + b"\x00"
open("data/blood_coder_v3_exec_zpd.bin", "wb").write(out)
print(f"Wrote {len(selected)} episodes ({len(out):,} B, sha256={hashlib.sha256(out).hexdigest()[:16]}...) -> data/blood_coder_v3_exec_zpd.bin")
