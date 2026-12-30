"""Check every distinct executable reference and its opposite on discriminating inputs."""
from collections import Counter
from pathlib import Path
import json
import re
import sys

from cases import HEADER, MICRO, OUT, SETS
sys.path.insert(0,str(MICRO/"v11"))
from grounding_grade import run_unique


def programs(row):
    gold=row["body"]
    p=row["position"]
    other=gold[:p]+next(op for op in row["choices"] if op!=row["target"])+gold[p+1:]
    assert gold[p]==row["target"] and row["example"] in (gold,other)
    assert row["prompt"].count("pub fn ")==2 and row["prompt"].endswith(row["sig"])
    full=row["prompt"].split("pub fn ",1)[1].split("(",1)
    assert re.fullmatch(r"[a-z][a-z_0-9]*",full[0]) and full[0]!=row["sig"].split("(")[0].split()[-1]
    assert full[1].startswith(row["sig"].split("(",1)[1]+row["example"])
    return [(HEADER+row["sig"]+body,row["tests"]) for body in (gold,other)]


def main():
    jobs={}
    for name in ("train","dev","final"):
        for r in json.loads((SETS/f"{name}.json").read_text()):
            jobs[r["key"]]=programs(r)
    verdicts=run_unique((j for pair in jobs.values() for j in pair),workers=8)
    bad=[]
    for k,(x,y) in jobs.items():
        if verdicts[x][0]!="PASS" or verdicts[y][0]!="wrong":
            bad.append([k,x[0],verdicts[x],verdicts[y]])
    print(f"{len(jobs)} prompts, {len(verdicts)} unique source/test pairs",
          dict(Counter(v[0] for v in verdicts.values())),f"{len(bad)} bad")
    (OUT/"reference_audit.json").write_text(json.dumps(dict(jobs=len(jobs),unique=len(verdicts),
        counts=Counter(v[0] for v in verdicts.values()),failures=bad),indent=2)+"\n")
    if bad:
        raise ValueError(bad[0])


if __name__=="__main__":
    main()
