"""Paired whole-file bootstrap analysis for warm_calibration.md."""
import numpy as np
from summarize import WORK, read, write, resample
from working_stats import data

root = WORK / "working"

def read_warmcal(split, w):
    rows = read(root / f"warmcal_{split}.{w}.csv")
    assert len(rows) % 3 == 0
    keys = list(rows[0])[4:]
    n = len(rows) // 3
    assert all(int(r["segment"]) == j % 3 and r["file"] == rows[j // 3 * 3]["file"] for j, r in enumerate(rows))
    d = {k: np.array([float(r[k]) for r in rows]).reshape(n, 3) for k in keys}
    d["id"] = np.array([int(r["file"]) for r in rows[::3]])
    d["label"] = np.array([int(r["n"]) for r in rows]).reshape(n, 3)
    assert (d["label"].sum(axis=1) == 4096).all()
    return d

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
    for w in (1024, 4096):
        wf = root / f"warmcal_{split}.{w}.csv"
        tf = root / f"warm{split}.{w}.csv"
        if not (wf.exists() and tf.exists()):
            continue
        wc = read_warmcal(split, w)
        tr = data(f"warm{split}", w)
        assert np.array_equal(wc["id"], tr["id"])
        assert np.array_equal(wc["label"], tr["label"])
        assert np.allclose(wc["original"], tr["original"], atol=1e-9)
        n = len(wc["id"])
        hist, _ = resample(wc["id"], np.ones(n))
        keep = np.array([f not in flags for f in wc["id"]])

        def add(name, h, base_d, base_k, alt_d, alt_k):
            x = band_vals(base_d, base_k, h)
            y = band_vals(alt_d, alt_k, h)
            gain = x - y
            assert np.isfinite(gain).all()
            lo, hi = np.quantile(hist @ gain / n, [0.025, 0.975])
            band_len = 4096 if h == 3 else (2048 if h == 2 else 1024)
            rows.append(
                dict(
                    split=split,
                    window=w,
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

        for h in (3, 0, 1, 2):
            # vs unmodified warm baseline
            for k in (
                "live", "live_mix",
                "ext12", "ext12_mix", "wrong12", "wrong12_mix", "pair24", "pair24_mix", "over24", "bad_over24",
                "ext14", "ext14_mix", "wrong14", "wrong14_mix", "pair26", "pair26_mix", "over26", "bad_over26",
            ):
                add(f"orig_to_{k}", h, wc, "original", wc, k)
            # warm_same vs cold-fit transfer
            add("cold_ext_to_warm_ext12", h, tr, "external", wc, "ext12")
            add("cold_pair_to_warm_pair24", h, tr, "pair", wc, "pair24")
            add("cold_over_to_warm_over24", h, tr, "over_live", wc, "over24")
            # warm_evict vs cold-fit transfer and vs warm_same
            add("cold_ext_to_warm_ext14", h, tr, "external", wc, "ext14")
            add("cold_pair_to_warm_pair26", h, tr, "pair", wc, "pair26")
            add("cold_over_to_warm_over26", h, tr, "over_live", wc, "over26")
            add("warm_ext12_to_ext14", h, wc, "ext12", wc, "ext14")
            add("warm_pair24_to_pair26", h, wc, "pair24", wc, "pair26")
            add("warm_over24_to_over26", h, wc, "over24", wc, "over26")
            # safety vs warm_live
            add("live_to_over24", h, wc, "live", wc, "over24")
            add("live_to_bad_over24", h, wc, "live", wc, "bad_over24")
            add("live_to_over26", h, wc, "live", wc, "over26")
            add("live_to_bad_over26", h, wc, "live", wc, "bad_over26")
            add("wrong12_to_ext12", h, wc, "wrong12", wc, "ext12")
            add("wrong14_to_ext14", h, wc, "wrong14", wc, "ext14")

    return rows

if __name__ == "__main__":
    results = analyze_split("val") + analyze_split("test")
    write(WORK / "warm_calibration_paired.csv", results)
    focus = {
        "orig_to_live",
        "orig_to_ext12",
        "orig_to_ext14",
        "orig_to_pair24",
        "orig_to_pair26",
        "orig_to_over24",
        "orig_to_over26",
        "cold_pair_to_warm_pair24",
        "cold_over_to_warm_over26",
        "warm_ext12_to_ext14",
        "warm_pair24_to_pair26",
        "live_to_bad_over26",
    }
    for r in results:
        if r["band"] == "all" and r["comparison"] in focus:
            print(
                f"{r['split']:4s} W{r['window']:4d} {r['comparison']:26s} "
                f"base={r['base']:.6f} res={r['result']:.6f} gain={r['gain']:+.6f} "
                f"[{r['ci_lo']:+.6f},{r['ci_hi']:+.6f}] wins={r['wins']}/{r['files']}"
            )
