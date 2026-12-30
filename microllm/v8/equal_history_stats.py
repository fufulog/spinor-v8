"""Paired whole-file bootstrap analysis for equal_history.md (cold vs warm prefill)."""
import numpy as np
from summarize import WORK, read, write, resample
from working_stats import data

root = WORK / "working"

def align(cold, warm):
    ext = cold["use"]
    cid = cold["id"][ext]
    assert np.array_equal(cid, warm["id"]), "eligible file ID mismatch between cold and warm"
    assert warm["use"].all(), "all warm rows must be eligible external files"
    assert np.array_equal(cold["label"][ext], warm["label"]), "label counts mismatch"
    c = {k: (v[ext] if isinstance(v, np.ndarray) else v) for k, v in cold.items()}
    return c, warm

def band_vals(d, key, h):
    if h == 3:
        return (d[key] * d["label"]).sum(axis=1) / 4096.0
    return d[key][:, h]

def analyze_split(split):
    rows = []
    flags = set(
        int(i["file"])
        for i in read("runs/v6/corpus/flags_1500_0.csv")
        if i["split"] == split and int(i["flagged"])
    )
    cold = {}
    warm = {}
    for w in (1024, 4096):
        cf = root / f"{split}.{w}.csv"
        wf = root / f"warm{split}.{w}.csv"
        if cf.exists() and wf.exists():
            c, wm = align(data(split, w), data(f"warm{split}", w))
            cold[w] = c
            warm[w] = wm
    if not cold:
        return rows

    ref_ids = next(iter(cold.values()))["id"]
    n = len(ref_ids)
    hist, _ = resample(ref_ids, np.ones(n))
    keep = np.array([f not in flags for f in ref_ids])

    def add(window_label, name, h, base_d, base_k, alt_d, alt_k):
        x = band_vals(base_d, base_k, h)
        y = band_vals(alt_d, alt_k, h)
        gain = x - y
        assert np.isfinite(gain).all()
        lo, hi = np.quantile(hist @ gain / n, [0.025, 0.975])
        band_len = 4096 if h == 3 else (2048 if h == 2 else 1024)
        rows.append(
            dict(
                split=split,
                window=window_label,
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

    for w in sorted(cold):
        c, wm = cold[w], warm[w]
        for h in (3, 0, 1, 2):
            # Core equal-history comparisons (equal_history.md items 1 & 2)
            add(str(w), "cold_to_warm", h, c, "original", wm, "original")
            add(str(w), "warm_to_cold_external", h, wm, "original", c, "external")
            add(str(w), "warm_to_cold_pair", h, wm, "original", c, "pair")
            add(str(w), "warm_to_cold_over_live", h, wm, "original", c, "over_live")
            add(str(w), "cold_live_to_warm", h, c, "live", wm, "original")
            add(str(w), "cold_pair_to_warm_pair", h, c, "pair", wm, "pair")
            # Transfer test: cold-fit coefficients attached after warm prefill (item 3)
            add(str(w), "warm_to_warm_live", h, wm, "original", wm, "live")
            add(str(w), "warm_to_warm_live_mix", h, wm, "original", wm, "live_mix")
            add(str(w), "warm_to_warm_external", h, wm, "original", wm, "external")
            add(str(w), "warm_to_warm_external_mix", h, wm, "original", wm, "external_mix")
            add(str(w), "warm_to_warm_pair", h, wm, "original", wm, "pair")
            add(str(w), "warm_to_warm_pair_mix", h, wm, "original", wm, "pair_mix")
            add(str(w), "warm_to_warm_over_live", h, wm, "original", wm, "over_live")
            add(str(w), "warm_to_warm_wrong", h, wm, "original", wm, "wrong")
            add(str(w), "warm_to_warm_wrong_mix", h, wm, "original", wm, "wrong_mix")
            add(str(w), "warm_live_to_warm_pair", h, wm, "live", wm, "pair")
            add(str(w), "warm_live_to_warm_over_live", h, wm, "live", wm, "over_live")
            add(str(w), "warm_live_to_warm_bad_over_live", h, wm, "live", wm, "bad_over_live")
            add(str(w), "warm_wrong_to_warm_external", h, wm, "wrong", wm, "external")

    if 1024 in cold and 4096 in warm:
        c1, w1 = cold[1024], warm[1024]
        c4, w4 = cold[4096], warm[4096]
        for h in (3, 0, 1, 2):
            # Explicitly requested cross-window equal-history contrasts
            add("1k_vs_4k", "warm4k_to_cold1k_external", h, w4, "original", c1, "external")
            add("1k_vs_4k", "warm4k_to_cold1k_pair", h, w4, "original", c1, "pair")
            add("1k_vs_4k", "warm4k_to_cold1k_over_live", h, w4, "original", c1, "over_live")
            add("1k_vs_4k", "warm4k_to_warm1k_pair", h, w4, "original", w1, "pair")
            add("1k_vs_4k", "warm4k_to_warm1k_over_live", h, w4, "original", w1, "over_live")
            add("1k_vs_4k", "cold4k_to_warm1k", h, c4, "original", w1, "original")
            add("1k_vs_4k", "warm1k_to_warm4k", h, w1, "original", w4, "original")

    return rows

if __name__ == "__main__":
    results = analyze_split("val") + analyze_split("test")
    write(WORK / "equal_history_paired.csv", results)
    focus = {
        "cold_to_warm",
        "warm_to_cold_external",
        "warm_to_cold_pair",
        "warm_to_warm_live",
        "warm_to_warm_external",
        "warm_to_warm_pair",
        "warm_to_warm_over_live",
        "warm_wrong_to_warm_external",
        "warm4k_to_cold1k_pair",
        "warm4k_to_cold1k_over_live",
        "warm4k_to_warm1k_pair",
        "warm1k_to_warm4k",
    }
    for r in results:
        if r["band"] == "all" and r["comparison"] in focus:
            print(
                f"{r['split']:4s} {r['window']:8s} {r['comparison']:28s} "
                f"base={r['base']:.6f} res={r['result']:.6f} gain={r['gain']:+.6f} "
                f"[{r['ci_lo']:+.6f},{r['ci_hi']:+.6f}] wins={r['wins']}/{r['files']}"
            )
