"""Evaluate a v12_push checkpoint on train-subset, dev, and final (greedy, slot, idx^1, Blood PASS)."""
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

MICRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MICRO / "v12"))

from cases import SETS
from runner import memory, run, logprobs
from execution import grade_arms

OUT = MICRO / "runs/v12_push"


def eval_split(ckpt, name, split, workers=8, limit_rows=None, do_blood=True):
    rows = json.loads((SETS / f"{split}.json").read_text())
    if limit_rows is not None:
        # Stratified subset: first 6 families, variant 0, both channels (96 prompts)
        fams = sorted({r["family"] for r in rows})[:6]
        rows = [r for r in rows if r["family"] in fams and r["key"].split(".")[2] == "0"]
    jobs = []
    for r in rows:
        p = r["prompt"]
        demo, pos, _, _ = memory(p)
        jobs.extend([(p, 0), (p + demo[:pos], 1)])
    res, stats = run(ckpt, jobs, workers=workers, limit=160)

    answers = {}
    for r in rows:
        p = r["prompt"]
        demo, pos, copied, other = memory(p)
        z = res[p + demo[:pos], 1]
        lp = logprobs(z)
        a, b = ord(copied), ord(other)
        answers[r["key"]] = dict(
            greedy=res[p, 0],
            log_copy=lp[a],
            log_edit=lp[b],
            winner=max(range(1, 256), key=z.__getitem__),
        )

    blood = None
    if do_blood:
        streams = {
            "greedy": {r["key"]: answers[r["key"]]["greedy"] for r in rows},
            "slot": {
                r["key"]: (lambda d, pos, c, o, a: d[:pos] + (o if a["log_edit"] > a["log_copy"] else c) + d[pos + 1:])(
                    *memory(r["prompt"]), answers[r["key"]]
                )
                for r in rows
            },
        }
        blood = grade_arms(rows, streams, workers=6)

    by_k = {r["key"]: r for r in rows}
    print(f"\n=== {name} | {split.upper()} (n={len(rows)}, {stats['seconds']}s) ===", flush=True)
    summary = {}
    for ch in ("binding", "description"):
        sub = [r for r in rows if r["channel"] == ch]
        exact = sum(answers[r["key"]]["greedy"] == r["body"].rstrip("\n") for r in sub)
        e_stay = sum(answers[r["key"]]["greedy"] == r["body"].rstrip("\n") for r in sub if not r["changed"])
        e_chg = sum(answers[r["key"]]["greedy"] == r["body"].rstrip("\n") for r in sub if r["changed"])
        slot_ok = sum((answers[r["key"]]["log_edit"] > answers[r["key"]]["log_copy"]) == r["changed"] for r in sub)
        s_stay = sum((answers[r["key"]]["log_edit"] > answers[r["key"]]["log_copy"]) == r["changed"] for r in sub if not r["changed"])
        s_chg = sum((answers[r["key"]]["log_edit"] > answers[r["key"]]["log_copy"]) == r["changed"] for r in sub if r["changed"])
        bits = statistics.mean(-answers[r["key"]]["log_edit" if r["changed"] else "log_copy"] / math.log(2) for r in sub)
        # Fixed-demo idx^1 counterfactual
        cf_w = cf_n = 0
        cf_d = []
        s0_slot = s2_slot = s0_n = s2_n = 0
        for r in sub:
            if split == "final" and ch == "description":
                ok = (answers[r["key"]]["log_edit"] > answers[r["key"]]["log_copy"]) == r["changed"]
                if r["style"] == 0: s0_slot += ok; s0_n += 1
                if r["style"] == 2: s2_slot += ok; s2_n += 1
            b, idx_s = r["key"].rsplit(".", 1)
            idx = int(idx_s)
            if (idx & 1) == 0 and f"{b}.{idx ^ 1}" in by_k:
                mate = by_k[f"{b}.{idx ^ 1}"]
                rc, rs = (r, mate) if r["changed"] else (mate, r)
                dc = answers[rc["key"]]["log_edit"] - answers[rc["key"]]["log_copy"]
                ds = answers[rs["key"]]["log_edit"] - answers[rs["key"]]["log_copy"]
                cf_d.append(dc - ds)
                cf_w += (dc > ds)
                cf_n += 1
        b_pass_s = ""
        if blood is not None:
            gp = sum(blood["greedy"][r["key"]] == "PASS" for r in sub)
            sp = sum(blood["slot"][r["key"]] == "PASS" for r in sub)
            b_pass_s = f" | Blood greedy={gp}/{len(sub)} slot={sp}/{len(sub)}"
        st_s = f" [s0={s0_slot}/{s0_n} s2={s2_slot}/{s2_n}]" if s0_n else ""
        print(
            f"  {ch:<11} greedy_exact={exact:3d}/{len(sub)} (s={e_stay},c={e_chg}) | "
            f"slot={slot_ok:3d}/{len(sub)} (s={s_stay},c={s_chg}){st_s} bits={bits:.3f} | "
            f"cf={cf_w}/{cf_n} (d={statistics.mean(cf_d):+.2f}){b_pass_s}",
            flush=True,
        )
        summary[ch] = dict(
            n=len(sub), exact=exact, e_stay=e_stay, e_chg=e_chg,
            slot_ok=slot_ok, s_stay=s_stay, s_chg=s_chg, bits=round(bits, 4),
            cf_wins=cf_w, cf_n=cf_n, cf_diff=round(statistics.mean(cf_d), 4),
            s0_slot=s0_slot, s0_n=s0_n, s2_slot=s2_slot, s2_n=s2_n,
        )
    if blood is not None:
        print("  Blood greedy counts:", dict(Counter(blood["greedy"].values())), flush=True)
    out_p = OUT / f"eval_{name}_{split}.json"
    out_p.write_text(json.dumps(dict(name=name, split=split, stats=stats, summary=summary, answers=answers, blood=blood)) + "\n")


if __name__ == "__main__":
    name = sys.argv[1]
    ckpt = Path(sys.argv[2])
    eval_split(ckpt, name, "train", workers=8, limit_rows=96, do_blood=False)
    eval_split(ckpt, name, "dev", workers=8, do_blood=True)
    eval_split(ckpt, name, "final", workers=8, do_blood=True)
