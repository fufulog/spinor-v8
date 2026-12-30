"""Experiment 5.1: Zero-parameter Bayesian copy-bias cancellation (Delta_Bayes & Delta_sem).

Tests whether subtracting the neutral no-query copy baseline unmasks hidden neural
instruction semantics in frozen V12 parents and earlier Blood checkpoints — with
ZERO extra training, ZERO daughter weights, and ZERO target labels at inference.
"""
import json
import math
import statistics
import sys
from pathlib import Path

MICRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MICRO / "v12"))

from cases import OUT as V12_OUT, SETS
from runner import memory, run, logprobs, model_path

OUT = MICRO / "runs/v12_push"
OUT.mkdir(parents=True, exist_ok=True)


def strip_last_doc(prompt):
    """Remove ONLY the final `/// ...` line (target query), keeping header, demo, and target sig intact."""
    lines = prompt.splitlines(keepends=True)
    doc_idxs = [i for i, l in enumerate(lines) if l.startswith("/// ")]
    assert len(doc_idxs) >= 2, prompt
    i = doc_idxs[-1]
    return "".join(lines[:i] + lines[i + 1:])


def strip_demo_and_query(prompt, without):
    """Remove the final `/// ...` line from `without` (no demo, no query: pure operator base-rate baseline)."""
    return strip_last_doc(without)


def eval_model(name, ckpt, split, workers=8):
    rows = json.loads((SETS / f"{split}.json").read_text())
    jobs = []
    meta = {}
    for r in rows:
        p = r["prompt"]
        w = r["without"]
        body, pos, copied, other = memory(p)
        pfx = body[:pos]
        p_full = p + pfx
        p_noq = strip_last_doc(p) + pfx
        w_full = w + pfx
        w_noq = strip_demo_and_query(p, w) + pfx
        jobs.extend([(p_full, 1), (p_noq, 1), (w_full, 1), (w_noq, 1)])
        meta[r["key"]] = (p_full, p_noq, w_full, w_noq, ord(copied), ord(other))

    res, stats = run(ckpt, jobs, workers=workers, limit=160)

    def d_logit(key_str, a, b):
        lp = logprobs(res[key_str, 1])
        return lp[b] - lp[a]

    scores = {}
    for r in rows:
        k = r["key"]
        pf, p0, wf, w0, a, b = meta[k]
        d_raw = d_logit(pf, a, b)
        d_null = d_logit(p0, a, b)
        d_bayes = d_raw - d_null
        d_nodemo = d_logit(wf, a, b)
        d_base = d_logit(w0, a, b)
        d_sem = d_nodemo - d_base
        scores[k] = dict(
            raw=d_raw, null=d_null, bayes=d_bayes,
            nodemo=d_nodemo, base=d_base, sem=d_sem,
            bayes_plus_sem=d_bayes + d_sem,
        )

    print(f"\n[{name} | {split} | {stats['seconds']}s]", flush=True)
    for ch in ("binding", "description"):
        sub = [r for r in rows if r["channel"] == ch]
        line = f"  {ch:<11} (n={len(sub):3d}):"
        for mode in ("raw", "bayes", "nodemo", "sem"):
            acc = sum((scores[r["key"]][mode] > 0) == r["changed"] for r in sub)
            line += f"  {mode}={acc:3d}/{len(sub)}"
        if split == "final" and ch == "description":
            for st in (0, 2):
                ss = [r for r in sub if r["style"] == st]
                ab = sum((scores[r["key"]]["bayes"] > 0) == r["changed"] for r in ss)
                as_ = sum((scores[r["key"]]["sem"] > 0) == r["changed"] for r in ss)
                line += f" | s{st}:B={ab}/{len(ss)},S={as_}/{len(ss)}"
        print(line, flush=True)
    return scores


def main():
    ckpts = [
        ("v11", model_path("v11")),
        ("balanced_s17", model_path("balanced_s17")),
        ("balanced_s29", model_path("balanced_s29")),
        ("balanced_s41", model_path("balanced_s41")),
        ("copy_s17", model_path("copy_s17")),
        ("coder_v3", MICRO / "ckpts/blood_v7_6l_coder_v3_gpu_iid.bin"),
        ("base_4k", MICRO / "ckpts/blood_v7_6l_4k.bin"),
    ]
    all_out = {}
    for split in ("dev", "final"):
        all_out[split] = {}
        for name, ckpt in ckpts:
            if not ckpt.exists():
                print(f"SKIP missing {ckpt}")
                continue
            all_out[split][name] = eval_model(name, ckpt, split, workers=8)
    (OUT / "bayes_decopy.json").write_text(json.dumps(all_out) + "\n")
    print("\nSaved runs/v12_push/bayes_decopy.json")


if __name__ == "__main__":
    main()
