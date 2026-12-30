"""Collect blind generations and operator probabilities under a fixed, observed prefix."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import math
import os

from cases import OUT, SETS, digest, HEADER
from runner import PREFIX, memory, run, model_path, logprobs


def write(path,data):
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data,sort_keys=True)+"\n")
    tmp.replace(path)


def load(split):
    return json.loads((SETS/f"{split}.json").read_text())


def inference(split, name, workers=5, missing=True):
    path=OUT/"eval"/f"{split}-{name}.json"
    ckpt=model_path(name)
    identity=dict(model=digest(ckpt),prefix=digest(PREFIX),suite=digest(SETS/f"{split}.json"),missing=missing,
                  runner=digest(Path(__file__).with_name("runner.py")),limit=160)
    if path.exists():
        cached=json.loads(path.read_text())
        if cached["identity"]==identity:
            return cached["answers"]
        raise RuntimeError(f"Stale result {path}")
    # Construct only raw prefix queries. No targets or tests in the interface.
    keys=[(r["key"],r["prompt"],r["without"]) for r in load(split)]
    jobs=[]
    for key,p,null in keys:
        demo,pos,_,_=memory(p)
        jobs.extend([(p,0),(p+demo[:pos],1)])
        if missing:
            jobs.append((null,0))
    result,stats=run(ckpt,jobs,workers,identity["limit"])
    answers={}
    for key,p,null in keys:
        body,pos,copied,other=memory(p)
        z=result[p+body[:pos],1]
        lp=logprobs(z)
        a,b=ord(copied),ord(other)
        answers[key]=dict(greedy=result[p,0],absent=result.get((null,0)),
                          log_copy=lp[a],log_edit=lp[b],winner=max(range(1,256),key=z.__getitem__),
                          top=sorted(range(1,256),key=z.__getitem__,reverse=True)[:5])
    write(path,dict(identity=identity,stats=stats,answers=answers))
    print(name,split,stats,flush=True)
    return answers


def diagnostic(rows, answers):
    for channel in ["binding","description"]:
        sub=[r for r in rows if r["channel"]==channel]
        matched=[(r,answers[r["key"]]) for r in sub]
        exact=[]; copy=[]; switched=[]; bits=[]; configured=[]; forced=[]; nodemo=[]
        for r,a in matched:
            yes=a["greedy"]==r["body"].rstrip("\n")
            exact.append(yes)
            (switched if r["changed"] else copy).append(yes)
            configured.append((a["log_edit"]>a["log_copy"])==r["changed"])
            forced.append(a["winner"]==ord(r["target"]))
            bits.append(-a["log_edit" if r["changed"] else "log_copy"]/math.log(2))
            if a["absent"] is not None:
                nodemo.append(a["absent"]==r["body"].rstrip("\n"))
        print(f"{channel:<12} n={len(exact):4} exact={sum(exact)} stay={sum(copy)} change={sum(switched)}"
              f" example-prefix top1={sum(forced)} binary={sum(configured)} bits={sum(bits)/len(bits):.4f}"
              f" stripped={sum(nodemo) if nodemo else '-'}",flush=True)


if __name__=='__main__':
    api=argparse.ArgumentParser()
    api.add_argument("split",choices=["dev","final"])
    api.add_argument("names",nargs="+")
    api.add_argument("-j",type=int,default=5)
    args=api.parse_args()
    for name in args.names:
        print(name,flush=True)
        diagnostic(load(args.split),inference(args.split,name,args.j))
