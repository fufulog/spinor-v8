#!/usr/bin/env python3
"""Recompute aggregate checks and bucket the per-query tail ablation by M.

Usage: python3 probes/tail/analyze.py runs/tail
Reads per_query.csv and metrics.csv; writes by_M.csv and analysis.txt.
"""
import csv
import math
import os
import sys

EPS = (0.05, 0.10, 0.20)
BUCKETS = ((1, 4), (5, 8), (9, 16), (17, 32), (33, 64))


def f(row, name):
    return float(row[name])


def mean(xs):
    return math.fsum(xs) / len(xs) if xs else 0.0


def main(outdir):
    rows = []
    with open(os.path.join(outdir, "per_query.csv"), newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    metrics = {}
    with open(os.path.join(outdir, "metrics.csv"), newline="") as fh:
        for row in csv.DictReader(fh):
            metrics[row["metric"]] = float(row["value"])

    mid = [r for r in rows if int(r["M"]) > 0]
    tail = [r for r in mid if int(r["M"]) > int(r["sel_blocks"])]
    assert int(metrics["queries"]) == len(rows)
    assert int(metrics["queries_with_M_gt_0"]) == len(mid)
    assert int(metrics["queries_with_unselected_tail"]) == len(tail)

    def summarize(group):
        midg = [r for r in group if int(r["M"]) > 0]
        tailg = [r for r in midg if int(r["M"]) > int(r["sel_blocks"])]
        out = {
            "n_mid": len(midg),
            "n_tail": len(tailg),
            "exact_bpb_mid": mean([f(r, "bpb_exact") for r in midg]),
            "merge_bpb_mid": mean([f(r, "bpb_merge") for r in midg]),
            "merge_l2_mid": mean([f(r, "l2_merge") for r in midg]),
            "merge_kl_mid": mean([f(r, "kl") for r in midg]),
            "groups_mid": mean([f(r, "groups") for r in midg]),
            "popcount_mid": mean([f(r, "popcount_M") for r in midg]),
            "popviol": sum(1 for r in midg if int(r["groups"]) > int(r["popcount_M"])),
            "exact_bpb_tail": mean([f(r, "bpb_exact") for r in tailg]),
            "merge_bpb_tail": mean([f(r, "bpb_merge") for r in tailg]),
            "merge_l2_tail": mean([f(r, "l2_merge") for r in tailg]),
            "merge_kl_tail": mean([f(r, "kl") for r in tailg]),
            "sampB_bpb": mean([f(r, "sampB_mean_bpb") for r in tailg]),
            "sampS_bpb": mean([f(r, "sampS_mean_bpb") for r in tailg]),
            "sampU_bpb": mean([f(r, "sampU_mean_bpb") for r in tailg]),
            "sampB_l2": mean([f(r, "sampB_mean_l2") for r in tailg]),
            "sampS_l2": mean([f(r, "sampS_mean_l2") for r in tailg]),
            "sampU_l2": mean([f(r, "sampU_mean_l2") for r in tailg]),
        }
        for e, tag in zip(EPS, ("05", "10", "20")):
            out["gate_mid_" + tag] = (
                mean([float(int(r["gate" + tag])) for r in midg]) * 100.0
            )
            out["le_mid_" + tag] = (
                mean([1.0 if f(r, "l2_merge") <= e else 0.0 for r in midg]) * 100.0
            )
            out["gate_tail_" + tag] = (
                mean([float(int(r["gate" + tag])) for r in tailg]) * 100.0
            )
            out["le_tail_" + tag] = (
                mean([1.0 if f(r, "l2_merge") <= e else 0.0 for r in tailg]) * 100.0
            )
        return out

    overall = summarize(rows)
    checks = {
        "exact_bpb": mean([f(r, "bpb_exact") for r in rows]),
        "exact_mid_bpb": overall["exact_bpb_mid"],
        "exact_tail_bpb": overall["exact_bpb_tail"],
        "merge_bpb": overall["merge_bpb_mid"],
        "merge_mean_l2": overall["merge_l2_mid"],
        "merge_mean_kl_nats": overall["merge_kl_mid"],
        "merge_tail_bpb": overall["merge_bpb_tail"],
        "merge_tail_mean_l2": overall["merge_l2_tail"],
        "merge_tail_mean_kl_nats": overall["merge_kl_tail"],
        "block_sampling_mean_bpb": overall["sampB_bpb"],
        "block_sampling_mean_l2": overall["sampB_l2"],
        "subblock_sampling_mean_bpb": overall["sampS_bpb"],
        "subblock_sampling_mean_l2": overall["sampS_l2"],
        "uniform_sampling_mean_bpb": overall["sampU_bpb"],
        "uniform_sampling_mean_l2": overall["sampU_l2"],
    }
    maxdiff = 0.0
    for key, val in checks.items():
        diff = abs(val - metrics[key])
        maxdiff = max(maxdiff, diff)
        assert diff < 2e-6, (key, val, metrics[key], diff)
    assert overall["popviol"] == int(metrics["popcount_violations"])

    fields = list(overall.keys())
    with open(os.path.join(outdir, "by_M.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["M_bucket"] + fields)
        for lo, hi in BUCKETS:
            group = [r for r in rows if lo <= int(r["M"]) <= hi]
            s = summarize(group)
            writer.writerow([f"{lo}-{hi}"] + [f"{s[k]:.9g}" for k in fields])
        writer.writerow(["all"] + [f"{overall[k]:.9g}" for k in fields])

    lines = []
    lines.append("Reproduced from per_query.csv; max |per-query aggregate - metrics.csv| = "
                 f"{maxdiff:.2e}")
    lines.append("")
    lines.append("M>0 (merge applies; M<=4 has no unselected tail and is exact):")
    lines.append("| M bucket | queries | merge KL | merge L2 | merge dBPB | gate@.05 | gate@.10 | gate@.20 | actual L2<=.10 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lo, hi in BUCKETS:
        s = summarize([r for r in rows if lo <= int(r["M"]) <= hi])
        lines.append(
            f"| {lo}-{hi} | {s['n_mid']} | {s['merge_kl_mid']:.4f} | "
            f"{s['merge_l2_mid']:.4f} | {s['merge_bpb_mid'] - s['exact_bpb_mid']:+.4f} | "
            f"{s['gate_mid_05']:.2f}% | {s['gate_mid_10']:.2f}% | "
            f"{s['gate_mid_20']:.2f}% | {s['le_mid_10']:.2f}% |"
        )
    lines.append(
        f"| all | {overall['n_mid']} | {overall['merge_kl_mid']:.4f} | "
        f"{overall['merge_l2_mid']:.4f} | "
        f"{overall['merge_bpb_mid'] - overall['exact_bpb_mid']:+.4f} | "
        f"{overall['gate_mid_05']:.2f}% | {overall['gate_mid_10']:.2f}% | "
        f"{overall['gate_mid_20']:.2f}% | {overall['le_mid_10']:.2f}% |"
    )
    lines.append("")
    lines.append("Tail exists (M > min(M,4)); all four arms on the same queries:")
    lines.append("| M bucket | queries | exact BPB | merge dBPB | B dBPB | S dBPB | U dBPB | merge L2 | B L2 | S L2 | U L2 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lo, hi in BUCKETS:
        s = summarize([r for r in rows if lo <= int(r["M"]) <= hi])
        if s["n_tail"] == 0:
            continue
        lines.append(
            f"| {lo}-{hi} | {s['n_tail']} | {s['exact_bpb_tail']:.4f} | "
            f"{s['merge_bpb_tail'] - s['exact_bpb_tail']:+.4f} | "
            f"{s['sampB_bpb'] - s['exact_bpb_tail']:+.4f} | "
            f"{s['sampS_bpb'] - s['exact_bpb_tail']:+.4f} | "
            f"{s['sampU_bpb'] - s['exact_bpb_tail']:+.4f} | "
            f"{s['merge_l2_tail']:.4f} | {s['sampB_l2']:.4f} | "
            f"{s['sampS_l2']:.4f} | {s['sampU_l2']:.4f} |"
        )
    lines.append(
        f"| all | {overall['n_tail']} | {overall['exact_bpb_tail']:.4f} | "
        f"{overall['merge_bpb_tail'] - overall['exact_bpb_tail']:+.4f} | "
        f"{overall['sampB_bpb'] - overall['exact_bpb_tail']:+.4f} | "
        f"{overall['sampS_bpb'] - overall['exact_bpb_tail']:+.4f} | "
        f"{overall['sampU_bpb'] - overall['exact_bpb_tail']:+.4f} | "
        f"{overall['merge_l2_tail']:.4f} | {overall['sampB_l2']:.4f} | "
        f"{overall['sampS_l2']:.4f} | {overall['sampU_l2']:.4f} |"
    )
    lines.append("")
    lines.append("B = 90/10 block-centroid/uniform proposal; S = 90/10 sub-block-centroid/uniform; "
                 "U = uniform rows. dBPB is bits/byte above exact proxy log loss on the same queries.")
    with open(os.path.join(outdir, "analysis.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/tail")
