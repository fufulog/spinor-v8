"""Ablations of the binary memory intervention on the predefined paired corpora."""
import argparse
import json
import math
from collections import defaultdict, Counter
from assess import load, write
from cases import OUT, SETS,digest
from daughter import observe, margin
from execution import grade_arms
from execute_raw import report


def count_rule():
    # A strong symbolic control. Only unambiguous words in the training
    # answers enter this table. Novel labels are compared in the prompt.
    words=defaultdict(set)
    for r in load("train"):
        x=observe(r["prompt"])
        for term in x.query:
            words[term].add(r["body"][x.position])
    return {t:next(iter(v)) for t,v in words.items() if len(v)==1}


def decide(prompt,w,raw=None,lexicon=None):
    x=observe(prompt)
    z=margin(x,w)
    pred={"copy":x.draft,"edit":x.choose(True)}
    for mode in ["rule","relations","lexical","learned"]:
        pred[mode]=x.choose(margin(x,w,mode)>0)
    if lexicon is not None:
        direct=next((lexicon[t] for t in reversed(x.query) if t in lexicon and lexicon[t] in (x.old,x.other)),None)
        pred["lookup_rule"]=x.choose(x.relation<0 if x.relation else direct==x.other)
    if raw is not None:
        delta=raw["log_edit"]-raw["log_copy"]
        pred["parent_slot"]=x.choose(delta>0)
        pred["parent_plus"]=x.choose(delta+z>0)
        pred["abstain_greedy"]=x.choose(z>0) if abs(z)>=math.log(4.) else raw["greedy"]
        pred["abstain_slot"]=x.choose(z>0 if abs(z)>=math.log(4.) else delta>0)
    return pred,z


def main():
    api=argparse.ArgumentParser()
    api.add_argument("split",choices=["dev","final"])
    api.add_argument("names",nargs="*")
    api.add_argument("-j",type=int,default=5)
    cfg=api.parse_args()
    state=json.loads((OUT/"daughter.json").read_text())
    assert state["train"]==digest(SETS/"train.json")
    rows=load(cfg.split)
    streams=defaultdict(dict)
    deltas={}
    lexicon=count_rule()
    for r in rows:
        pred,z=decide(r["prompt"],state["weights"],lexicon=lexicon)
        for k,v in pred.items():
            streams[k][r["key"]]=v
        deltas[r["key"]]=z
    for name in cfg.names:
        raw=json.loads((OUT/"eval"/f"{cfg.split}-{name}.json").read_text())["answers"]
        for r in rows:
            paired,_=decide(r["prompt"],state["weights"],raw[r["key"]])
            for k in ("parent_slot","parent_plus","abstain_greedy","abstain_slot"):
                streams[name+"."+k][r["key"]]=paired[k]
    results=grade_arms(rows,streams,cfg.j)
    for arm,labels in results.items():
        for r in rows:
            if arm.endswith("abstain_greedy"):
                continue
            exact=streams[arm][r["key"]]==r["body"].rstrip("\n")
            assert exact==(labels[r["key"]]=="PASS"),(arm,r["key"])
    report(rows,results)
    path=OUT/"eval"/f"{cfg.split}-router.json"
    saved=json.loads(path.read_text()) if path.exists() else {}
    for k,r in results.items():
        if k in saved:
            assert saved[k]==r
        saved[k]=r
    write(path,saved)
    write(OUT/"eval"/f"{cfg.split}-margin.json",deltas)
    high=[k for k,z in deltas.items() if abs(z)>=math.log(4)]
    print("confident",len(high),"passed",sum(results["learned"][k]=="PASS" for k in high),flush=True)


if __name__=='__main__':
    main()
