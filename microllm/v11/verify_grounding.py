"""Check the published V11 comparisons against raw artifacts and replay two decoder fixtures."""
import csv
import json
import math
import statistics
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from audit_grounding import MICRO, OUT, checkpoint, general, pack
from eve_replay import EVIDENCE, ORIGINAL, MODELS, generate, read_draws
from test_comment_contrast import without_doc

ROOT = MICRO.parent / 'evidence/v11/grounding'


def read_csv(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def blob(name):
    return json.loads((OUT/name).read_text())


def verify_scores():
    raw = read_csv("scores.csv")
    summary = blob("scores.json")
    assert len(raw)==108
    assert pack()==summary["training"]
    for model, variants in summary["scores"].items():
        assert general(model)==summary["regression"][model]
        for k,report in variants.items():
            sub=[r for r in raw if r["model"]==model and r["prompt"]==k]
            assert len({r["task"] for r in sub})==len(sub)==6
            assert sum(int(r["n"]) for r in sub)==report["bytes"]==407
            macro=statistics.mean(float(r["bpb"]) for r in sub)
            micro=sum(int(r["n"])*float(r["bpb"]) for r in sub)/407
            assert math.isclose(report["function_mean"],macro) and math.isclose(report["byte_mean"],micro)
    q=summary["scores"]["SpecGnd-41M"]
    assert round(q["named_formula"]["function_mean"],6)==0.080027
    assert round(q["named_formula"]["byte_mean"],6)==0.126497
    assert round(q["named_english"]["function_mean"],6)==0.777266
    print("108 per-prompt scores and full comparison counts verified")


def verify_eve():
    data=read_draws(EVIDENCE/"draws.json.gz")
    replay=read_draws(OUT/"eve_generated.json.gz")
    assert len(data)==len(replay)==31
    for task in data:
        assert [r["out"] for r in data[task]["rows"]]==replay[task]["frames"]["Coder-v3"]
    assert generate("Coder-v3",data["max"]["prompt"])==replay["max"]["frames"]["Coder-v3"]
    v=read_csv('eve_verdicts.csv')
    assert len({(r['task'],r['model'],r['i']) for r in v})==len(v)==1550
    assert all((r["verdict"]=="PASS")== (r["archived"]=="PASS") for r in v if r["archived"])
    strong=blob("eve_stronger.json")
    assert len(strong)==sum(r["verdict"]=="PASS" for r in v)==118
    assert all(r["verdict"]=="PASS" for r in strong if r["group"]=="original")
    assert sum(r["verdict"]!="PASS" for r in strong)==3
    for m,passed,casts in zip(MODELS,[35,33],[44,53]):
        sub=[x for x in v if x["task"] in ORIGINAL and x["model"]==m]
        assert len(sub)==375 and sum(r['verdict']=="PASS" for r in sub)==passed
        assert sum(int(r['recast']) for r in sub)==casts
        assert [r['task'] for r in sub if r['i']=="0" and r['verdict']=="PASS"]==["max","pow2"]
        assert sum(r['model']==m and r['task'] in ORIGINAL and r['verdict']=="PASS"
                   for r in read_csv("penalty.csv"))==33
    repairs=read_draws(OUT/"repair.json.gz")
    assert sum(r["verdict"]!="nocompile" for r in repairs.values())==56
    assert not any(r["verdict"]=="PASS" for r in repairs.values())
    print("Eve archive, 1,550 graded records, penalty sweep, extended cases and cast probe verified")


def verify_decoding():
    selected = None
    for split,n,counts in [("development",84,[39,39,42,40]),("transfer",54,[43,46,45,45])]:
        rows=blob("operators_"+split+".json")
        assert len(rows)==n
        assert [sum(r[a+"_v"]=="PASS" for r in rows)
                for a in ("greedy","contrast","operators","mentioned")]==counts
        if split=="development":
            selected=next(r for r in rows if r["group"]=="rule" and r["name"]=="helpers_code_1_0")
            assert sum(r['group']=="worked" and r["greedy_v"]=="PASS" for r in rows)==6
        else:
            assert all(r["literal_v"]=="PASS" for r in rows)
    assert selected["operators_v"]=="PASS" and selected["greedy_v"]=="wrong"
    p=selected['prompt']
    assert (ROOT/"rule30/lib.blood").read_text().startswith(p+selected["operators"]+"\n")
    output=subprocess.check_output([OUT/"comment_contrast",checkpoint("SpecGnd-41M"),p,without_doc(p),"all"],
                                   timeout=60).decode().split("\0")
    assert output==[selected[k] for k in ("greedy","contrast","operators","mentioned")]+[""]
    print("Paired decoder counts and Rule 30 regeneration verified")


if __name__=='__main__':
    if not __debug__:
        raise SystemExit("Enable Python assertions for this audit.")
    with ThreadPoolExecutor(3) as pool:
        jobs=[pool.submit(f) for f in (verify_scores,verify_eve,verify_decoding)]
        for job in jobs:
            job.result()
