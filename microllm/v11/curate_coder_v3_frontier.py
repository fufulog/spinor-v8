#!/usr/bin/env python3
"""
State-Relative Frontier Curriculum Curator for 41.2M Spinor-V7-6L (Coder-v3).
Reads live RTX 5050 GPU per-episode body BPB scores from `engine_v2 score-prim`,
clusters all 15,789 Blood episodes into 3 repair-kinds x 4 type-buckets = 12 clusters,
filters out trivial (bottom quantile) and unlearnable outlier (top quantile) episodes,
and writes a state-relative ZPD Frontier training pack for equal-step GPU comparison.
Never prints raw source code (aggregate stats and SHA-256 only).
"""
import argparse, csv, hashlib, os, random, sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "v7"))
from diff_test_blood import bucket_of, parse_fn_sig


def kind_of(ep: bytes) -> str:
    if b"Previous attempt failed: type-checked cleanly" in ep:
        return "semantic_repair"
    if b"Previous attempt failed:" in ep:
        return "check_repair"
    return "normal"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-bin", default="data/blood_coder_v3_tr.bin")
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out-bin", required=True)
    ap.add_argument("--q-lo", type=float, default=0.25)
    ap.add_argument("--q-hi", type=float, default=0.82)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dedup", action="store_true")
    args = ap.parse_args()

    raw = open(args.in_bin, "rb").read()
    rows = list(csv.DictReader(open(args.scores)))
    clusters = defaultdict(list)
    seen_hash = set()
    n_dedup_skip = 0

    for r in rows:
        off, ln = int(r["off"]), int(r["len"])
        bpb = float(r["body_bpb"])
        ep = raw[off:off + ln]
        if args.dedup:
            h = hashlib.blake2b(ep, digest_size=16).digest()
            if h in seen_hash:
                n_dedup_skip += 1
                continue
            seen_hash.add(h)
        k = kind_of(ep)
        b = bucket_of(ep)
        clusters[(k, b)].append((bpb, ep))

    rng = random.Random(args.seed)
    selected = []
    print(f"Frontier Curation [{args.q_lo:.2f} .. {args.q_hi:.2f}] (dedup={args.dedup}, skipped_dup={n_dedup_skip}):")
    print(f"  {'Cluster':26s} | {'N':5s} | {'p10':6s} {'p25':6s} {'p50':6s} {'p75':6s} {'p90':6s} | {'Kept':5s} {'KeptMean':8s}")
    print("  " + "-" * 86)

    for key in sorted(clusters.keys()):
        arr = sorted(clusters[key], key=lambda x: x[0])
        n = len(arr)
        q = lambda p: arr[min(n - 1, max(0, int(p * (n - 1))))][0]
        i0 = int(args.q_lo * n)
        i1 = max(i0 + 1, int(args.q_hi * n))
        kept = arr[i0:i1]
        kmean = sum(x[0] for x in kept) / len(kept)
        print(f"  {key[0]+':'+key[1]:26s} | {n:5d} | {q(0.10):6.3f} {q(0.25):6.3f} {q(0.50):6.3f} {q(0.75):6.3f} {q(0.90):6.3f} | {len(kept):5d} {kmean:8.4f}")
        for _, ep in kept:
            selected.append(ep)

    rng.shuffle(selected)
    out_bytes = b"\x00".join(selected) + b"\x00"
    open(args.out_bin, "wb").write(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()[:16]
    print(f"Wrote {len(selected)} frontier episodes ({len(out_bytes):,} B, sha256={sha}...) -> {args.out_bin}")


if __name__ == "__main__":
    main()
