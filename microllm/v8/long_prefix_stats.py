"""Paired whole-file bootstrap analysis for long_prefix.md."""
import numpy as np
from summarize import WORK, read, write, resample

root = WORK / "working"

def load_lp(split, w):
    rows = read(root / f"long_prefix_{split}.{w}.csv")
    assert len(rows) % 3 == 0
    keys = list(rows[0])[5:]
    n = len(rows) // 3
    d = {k: np.array([float(r[k]) for r in rows]).reshape(n, 3) for k in keys}
    d["id"] = np.array([int(r["file"]) for r in rows[::3]])
    d["pre_len"] = np.array([int(r["pre_len"]) for r in rows[::3]])
    d["label"] = np.array([int(r["n"]) for r in rows]).reshape(n, 3)
    assert (d["label"].sum(axis=1) == 4096).all()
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
        p = root / f"long_prefix_{split}.{w}.csv"
        if not p.exists():
            continue
        d = load_lp(split, w)
        subsets = [
            ("all", np.ones(len(d["id"]), dtype=bool)),
            ("ge8k", d["pre_len"] >= 8192),
            ("ge16k", d["pre_len"] >= 16384),
        ]
        for sub_name, mask in subsets:
            n = int(mask.sum())
            if n < 5:
                continue
            hist, _ = resample(d["id"][mask], np.ones(n))
            keep = np.array([f not in flags for f in d["id"][mask]])

            def add(name, h, a, b):
                x = band_vals(d, a, h)[mask]
                y = band_vals(d, b, h)[mask]
                gain = x - y
                lo, hi = np.quantile(hist @ gain / n, [0.025, 0.975])
                band_len = 4096 if h == 3 else (2048 if h == 2 else 1024)
                rows.append(
                    dict(
                        split=split,
                        window=w,
                        subset=sub_name,
                        band=["0-1k", "1-2k", "2-4k", "all"][h],
                        comparison=name,
                        base=float(x.mean()),
                        result=float(y.mean()),
                        gain=float(gain.mean()),
                        ci_lo=float(lo),
                        ci_hi=float(hi),
                        files=n,
                        wins=int((gain > 0).sum()),
                        sensitivity=float(gain[keep].mean()),
                        retained=int(keep.sum()),
                        max_regret_bits=float(np.max(-gain) * band_len),
                    )
                )

            comps = [
                ("orig_to_b4_over", "original", "b4_over"),
                ("orig_to_b16_xfer_over", "original", "b16_xfer_over"),
                ("orig_to_b16_fit_over", "original", "b16_fit_over"),
                ("orig_to_b64_xfer_over", "original", "b64_xfer_over"),
                ("orig_to_b64_fit_over", "original", "b64_fit_over"),
                ("orig_to_far_fit_over", "original", "far_fit_over"),
                ("b4_to_b16_xfer", "b4_over", "b16_xfer_over"),
                ("b4_to_b16_fit", "b4_over", "b16_fit_over"),
                ("b4_to_b64_xfer", "b4_over", "b64_xfer_over"),
                ("b4_to_b64_fit", "b4_over", "b64_fit_over"),
                ("b16_to_b64_fit", "b16_fit_over", "b64_fit_over"),
                ("live_to_far_fit_over", "live", "far_fit_over"),
                ("live_to_b16_bad_over", "live", "b16_bad_over"),
                ("live_to_b64_bad_over", "live", "b64_bad_over"),
                ("live_to_far_bad_over", "live", "far_bad_over"),
            ]
            for h in (3, 0, 1, 2):
                for name, a, b in comps:
                    add(name, h, a, b)
    return rows

if __name__ == "__main__":
    results = analyze("val") + analyze("test")
    write(WORK / "long_prefix_paired.csv", results)
    focus = {
        "orig_to_b4_over",
        "orig_to_b16_fit_over",
        "orig_to_b64_xfer_over",
        "orig_to_b64_fit_over",
        "orig_to_far_fit_over",
        "b4_to_b16_fit",
        "b4_to_b64_fit",
        "b16_to_b64_fit",
        "live_to_far_fit_over",
        "live_to_b64_bad_over",
    }
    for r in results:
        if r["band"] == "all" and r["subset"] in ("all", "ge16k") and r["comparison"] in focus:
            print(
                f"{r['split']:4s} W{r['window']:4d} {r['subset']:5s} {r['comparison']:22s} "
                f"base={r['base']:.6f} res={r['result']:.6f} gain={r['gain']:+.6f} "
                f"[{r['ci_lo']:+.6f},{r['ci_hi']:+.6f}] w={r['wins']}/{r['files']}"
            )
