"""Paired whole-file bootstrap analysis for repo_memory.md."""
import numpy as np
from summarize import WORK, read, write, resample

root = WORK / "working"

def load_rm(split, w):
    rows = read(root / f"repo_mem_{split}.{w}.csv")
    assert len(rows) % 3 == 0
    keys = list(rows[0])[6:]
    n = len(rows) // 3
    d = {k: np.array([float(r[k]) for r in rows]).reshape(n, 3) for k in keys}
    d["id"] = np.array([int(r["file"]) for r in rows[::3]])
    d["has_dir"] = np.array([int(r["has_dir"]) for r in rows[::3]])
    d["has_pkg"] = np.array([int(r["has_pkg"]) for r in rows[::3]])
    d["label"] = np.array([int(r["n"]) for r in rows]).reshape(n, 3)
    return d

def band_vals(d, key, h):
    if h == 3:
        return (d[key] * d["label"]).sum(axis=1) / 4096.0
    return d[key][:, h]

def analyze(split):
    rows = []
    flags = set(
        int(i["file"])
        for i in read("runs/v6/corpus/flags_1500_0.csv")
        if i["split"] == split and int(i["flagged"])
    )
    for w in (1024, 4096):
        p = root / f"repo_mem_{split}.{w}.csv"
        if not p.exists():
            continue
        d = load_rm(split, w)
        subsets = [
            ("all", np.ones(len(d["id"]), dtype=bool)),
            ("same_dir", d["has_dir"] == 1),
            ("same_pkg", d["has_pkg"] == 1),
        ]
        for sname, mask in subsets:
            n = int(mask.sum())
            hist, _ = resample(d["id"][mask], np.ones(n))
            keep = np.array([f not in flags for f in d["id"][mask]])
            comps = [
                ("orig_to_sib_over", "original", "sib_over"),
                ("live_to_sib_over", "live", "sib_over"),
                ("sib_bad_to_sib_over", "sib_bad_over", "sib_over"),
                ("orig_to_file_over", "original", "file_over"),
                ("orig_to_uni_over", "original", "uni_over"),
                ("orig_to_dual_over_file", "original", "dual_over_file"),
                ("file_to_uni_over", "file_over", "uni_over"),
                ("file_to_dual_over_file", "file_over", "dual_over_file"),
                ("file_to_dual_bad_over", "file_over", "dual_bad_over_file"),
                ("dual_bad_to_dual_over", "dual_bad_over_file", "dual_over_file"),
            ]
            for h in (3, 0, 1, 2):
                for name, a, b in comps:
                    x = band_vals(d, a, h)[mask]
                    y = band_vals(d, b, h)[mask]
                    gain = x - y
                    lo, hi = np.quantile(hist @ gain / n, [0.025, 0.975])
                    blen = 4096 if h == 3 else (2048 if h == 2 else 1024)
                    rows.append(dict(
                        split=split, window=w, subset=sname,
                        band=["0-1k", "1-2k", "2-4k", "all"][h],
                        comparison=name, base=float(x.mean()), result=float(y.mean()),
                        gain=float(gain.mean()), ci_lo=float(lo), ci_hi=float(hi),
                        files=n, wins=int((gain > 0).sum()),
                        sensitivity=float(gain[keep].mean()), retained=int(keep.sum()),
                        max_regret_bits=float(np.max(-gain) * blen),
                    ))
    return rows

if __name__ == "__main__":
    results = analyze("val") + analyze("test")
    write(WORK / "repo_memory_paired.csv", results)
    focus = {
        "orig_to_sib_over",
        "sib_bad_to_sib_over",
        "orig_to_file_over",
        "orig_to_uni_over",
        "orig_to_dual_over_file",
        "file_to_uni_over",
        "file_to_dual_over_file",
        "file_to_dual_bad_over",
    }
    for r in results:
        if r["band"] == "all" and r["subset"] in ("all", "same_dir") and r["comparison"] in focus:
            print(
                f"{r['split']:4s} W{r['window']:4d} {r['subset']:8s} {r['comparison']:24s} "
                f"{r['base']:.5f}->{r['result']:.5f} gain={r['gain']:+.5f} "
                f"[{r['ci_lo']:+.5f},{r['ci_hi']:+.5f}] w={r['wins']}/{r['files']}"
            )
