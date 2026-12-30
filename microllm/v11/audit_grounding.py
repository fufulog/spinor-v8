"""Isolate the effect of the given specification on V11 conditional BPB."""
import csv
import json
import math
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from probe_spec_channels import CASES, score_one

MICRO = Path(__file__).resolve().parents[1]
OUT = MICRO / "runs/v11/grounding"
MODELS = {
    "Coder-v3": "coder_v3_gpu_iid",
    "Suffix-737K": "spec_ground_v11",
    "SpecGnd-41M": "spec_ground_gpu",
}
TARGETS = [c for c in CASES if c["group"] == "OOD"]
HEADER = "namespace sandbox\n\n"
CHANNELS = {
    "anonymous": ("sig_anon", None),
    "anon_english": ("sig_anon", "eng"),
    "anon_formula": ("sig_anon", "form"),
    "named": ("sig_named", None),
    "named_english": ("sig_named", "eng"),
    "named_formula": ("sig_named", "form"),
}
ARCHIVED = {"Coder-v3": 0.467, "Suffix-737K": 0.220, "SpecGnd-41M": 0.080}


def checkpoint(model):
    return MICRO / "ckpts" / f"blood_v7_6l_{MODELS[model]}.bin"


def score(job):
    model, case, variant = job
    sig, doc = CHANNELS[variant]
    prompt = HEADER + (case[doc] if doc else "") + case[sig]
    bpb, n = score_one((checkpoint(model), prompt, case["body"]))
    assert n == len(case["body"].encode()) and math.isfinite(bpb) and bpb >= 0
    return dict(model=model, task=case["name"], prompt=variant, n=n, bpb=bpb,
                bits=n*bpb, probability=2**(-bpb))


def episodes(path):
    raw = (MICRO / "data" / path).read_bytes()
    rows = raw.split(b"\0")
    assert rows.pop() == b"" and all(rows)
    return raw, rows


def pack():
    special, a = episodes("blood_spec_ground_v11.bin")
    mix, m = episodes("blood_spec_ground_gpu_mix.bin")
    _, b = episodes("blood_coder_v3_tr.bin")
    unique_a, unique_b = set(a), set(b)
    assert not unique_a & unique_b
    counts = Counter(r for r in m if r in unique_a)
    assert len(counts) == len(a) and set(counts.values()) == {4}
    assert all(r in unique_a or r in unique_b for r in m)
    return dict(pack_bytes=len(special), special_rows=len(a), mix_bytes=len(mix), mix_rows=len(m),
                mix_unique=len(set(m)), special_repeated=sum(counts.values()),
                previous_rows=sum(r in unique_b for r in m),
                exact_bodies_in_mix=[c["name"] for c in TARGETS if c["body"].encode() in mix],
                exact_docs_in_mix=[c["name"] for c in TARGETS if c["form"].encode() in mix])


def general(model):
    tag = {"Coder-v3":"coder_v3_gpu_iid", "Suffix-737K":"spec_ground_cpu_737k",
           "SpecGnd-41M":"spec_ground_gpu_41m"}[model]
    directory = MICRO / "runs/v11/coder_eval" / tag
    rows = []
    for seed in (42,43,44):
        with (directory / f"s{seed}.csv").open() as f:
            sub = list(csv.DictReader(f))
        assert len({(r["task"],r["draw"]) for r in sub}) == len(sub) == 144
        rows.extend(sub)
    assert len({r["task"] for r in rows}) == 18 and not any(int(r["oom"]) for r in rows)
    return dict(n=len(rows), checked=sum(int(r["checked"]) for r in rows),
                passed=sum(int(r["passed"]) for r in rows),
                by_task=dict(Counter(r["task"] for r in rows if int(r["passed"]))))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    summary = {"training":pack(), "regression":{m:general(m) for m in MODELS}, "scores":{}}
    print(summary["training"], flush=True)
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(score, [(m,c,v) for m in MODELS for c in TARGETS for v in CHANNELS]))
    with (OUT/"scores.csv").open("w", newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for model in MODELS:
        table=summary["scores"][model]={}
        for v in CHANNELS:
            sub=[r for r in rows if r["model"]==model and r["prompt"]==v]
            n=sum(r["n"] for r in sub)
            macro=statistics.mean(r["bpb"] for r in sub)
            micro=sum(r["bits"] for r in sub)/n
            table[v]=dict(function_mean=macro,byte_mean=micro,bytes=n,
                          function_geom=2**-macro,byte_geom=2**-micro)
            print(model,v,n,f"{macro:.6f} {micro:.6f}")
        assert round(table["named_formula"]["function_mean"],3)==ARCHIVED[model]
    (OUT/"scores.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()
