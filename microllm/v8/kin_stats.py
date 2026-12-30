"""Whole-file paired bootstrap analysis for Track B (Spin(4) on V8 r8bus) and Track C (Guided Expansion)."""
import numpy as np
from pathlib import Path
from summarize import WORK, read, write, resample

MET = WORK / "metrics"

def load_windows(split):
    rows = read(WORK / "data" / f"{split}.csv")
    return np.array([int(r["file"]) for r in rows])

def load_vec(path, col="bpb"):
    rows = read(path)
    return np.array([float(r[col]) for r in rows])

def paired_compare(split, name, base_paths, alt_paths, base_col="bpb", alt_col="bpb"):
    win_files = load_windows(split)
    fidx, inv = np.unique(win_files, return_inverse=True)
    exp = np.bincount(inv)
    hist, denom = resample(fidx, exp)
    flags = set(
        int(r["file"])
        for r in read("runs/v6/corpus/flags_1500_0.csv")
        if r["split"] == split and int(r["flagged"])
    )
    keep = ~np.isin(win_files, list(flags))

    a = np.stack([load_vec(p, base_col) for p in base_paths])
    b = np.stack([load_vec(p, alt_col) for p in alt_paths])
    diff = (a - b).mean(axis=0)
    ftot = np.bincount(inv, weights=diff)
    boot = (hist @ ftot) / denom
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        split=split,
        comparison=name,
        base=float(a.mean()),
        alt=float(b.mean()),
        gain=float(diff.mean()),
        ci_lo=float(lo),
        ci_hi=float(hi),
        files=len(fidx),
        wins=int((ftot > 0).sum()),
        clean_gain=float(diff[keep].mean()),
        s42_gain=float((a[0] - b[0]).mean()),
        s137_gain=float((a[1] - b[1]).mean()),
    )

def run():
    rows = []
    # Track B: Spin(4) vs Abelian U(1) vs r8bus baseline
    if (MET / "r8bus_spin4_kr_137.test.csv").exists():
        for sp in ("val", "test"):
            r8 = [MET / f"r8bus_{s}_0_0.{sp}.csv" for s in (42, 137)]
            ab = [MET / f"r8bus_ab_u1_{s}.{sp}.csv" for s in (42, 137)]
            ab24 = [MET / f"r8bus_ab_u1_24_{s}.{sp}.csv" for s in (42, 137)]
            sp4 = [MET / f"r8bus_spin4_pure_{s}.{sp}.csv" for s in (42, 137)]
            kr = [MET / f"r8bus_spin4_kr_{s}.{sp}.csv" for s in (42, 137)]
            rows.append(paired_compare(sp, "r8bus_to_ab_u1", r8, ab, "core", "bpb"))
            if ab24[1].exists():
                rows.append(paired_compare(sp, "r8bus_to_ab_u1_24", r8, ab24, "core", "bpb"))
                rows.append(paired_compare(sp, "ab_u1_24_to_spin4_kr", ab24, kr, "bpb", "bpb"))
            rows.append(paired_compare(sp, "r8bus_to_spin4_pure", r8, sp4, "core", "bpb"))
            rows.append(paired_compare(sp, "r8bus_to_spin4_kr", r8, kr, "core", "bpb"))
            rows.append(paired_compare(sp, "ab_u1_to_spin4_pure", ab, sp4, "bpb", "bpb"))
            rows.append(paired_compare(sp, "ab_u1_to_spin4_kr", ab, kr, "bpb", "bpb"))
            rows.append(paired_compare(sp, "spin4_pure_to_kr", sp4, kr, "bpb", "bpb"))

    # Track C: Guided Capacity Expansion
    if (MET / "ge_expand_difflr_eqtime_137.test.csv").exists():
        for sp in ("val", "test"):
            sc = [MET / f"ge_scratch_D48_{s}.{sp}.csv" for s in (42, 137)]
            t1 = [MET / f"ge_expand_freeze_trap1_{s}.{sp}.csv" for s in (42, 137)]
            t5 = [MET / f"ge_expand_global_cos_trap5_{s}.{sp}.csv" for s in (42, 137)]
            es = [MET / f"ge_expand_difflr_eqsteps_{s}.{sp}.csv" for s in (42, 137)]
            et = [MET / f"ge_expand_difflr_eqtime_{s}.{sp}.csv" for s in (42, 137)]
            rows.append(paired_compare(sp, "scratch_to_trap1_freeze", sc, t1))
            rows.append(paired_compare(sp, "scratch_to_trap5_cos", sc, t5))
            rows.append(paired_compare(sp, "scratch_to_difflr_eqsteps", sc, es))
            rows.append(paired_compare(sp, "scratch_to_difflr_eqtime", sc, et))
            rows.append(paired_compare(sp, "trap1_to_trap5", t1, t5))
            rows.append(paired_compare(sp, "trap5_to_difflr_eqsteps", t5, es))
            rows.append(paired_compare(sp, "trap5_to_difflr_eqtime", t5, et))

    write(WORK / "kin_paired.csv", rows)
    for r in rows:
        print(
            f"{r['split']:4s} {r['comparison']:28s} {r['base']:.5f}->{r['alt']:.5f} "
            f"gain={r['gain']:+.5f} [{r['ci_lo']:+.5f},{r['ci_hi']:+.5f}] "
            f"w={r['wins']}/{r['files']} (s42={r['s42_gain']:+.5f}, s137={r['s137_gain']:+.5f})"
        )

if __name__ == "__main__":
    run()
