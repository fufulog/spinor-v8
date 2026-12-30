"""Exploratory paired test of a fixed logit correction, limited to V11 SpecGnd."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import operator
import re
import subprocess

from audit_grounding import HEADER, OUT, checkpoint
from eve_replay import ORIGINAL, EVIDENCE, read_draws
from ground_controls import witnesses
from grounding_grade import run_unique
from play_round4 import TASKS
from rule30_transfer import tests as cell_tests

MODEL="SpecGnd-41M"
OPS={"&":operator.and_, "|":operator.or_, "^":operator.xor}
ARMS=("greedy","contrast")


def grid():
    for a,b,demo in product(OPS,repeat=3):
        example=f"l {a} (c {demo} r)"
        target=f"l {a} (c {b} r)"
        sig="(l: u64, c: u64, r: u64) -> u64 {\n"
        p=(HEADER+f"/// Returns {example}.\npub fn first"+sig+f"    {example}\n}}\n\n"
           f"/// Returns {target}.\npub fn second"+sig)
        check=['test "grid" {']
        for l,c,r in product([0,1],repeat=3):
            v=OPS[a](l,OPS[b](c,r))
            check.append(f"    assert(second({l}u64,{c}u64,{r}u64)=={v}u64)")
        t="\n".join(check+["}",""])
        yield "copy" if demo==b else "switch",a+b+demo,p,t,None


def specs():
    old=read_draws(EVIDENCE/"draws.json.gz")
    p1=read_draws(OUT/"penalty_generated.json.gz")
    for k in ORIGINAL:
        yield "eve",k,old[k]["prompt"],old[k]["tests"],p1[k][MODEL][0]
    for t in TASKS:
        yield "worked",t["name"],t["prompt"],t["test"],None
    for r in json.loads((OUT/"controls.json").read_text()):
        if r["model"]==MODEL and r["variant"] in ("formula","edited"):
            yield r["variant"],r["task"],r["prompt"],witnesses(r["task"],r["variant"]=="edited"),r["out"]
    for r in json.loads((OUT/"rule30_transfer.json").read_text()):
        if r["model"]==MODEL:
            name=f"{r['shape']}_{r['style']}_{int(r['demo'])}_{int(r['edit'])}"
            yield "rule",name,r["prompt"],cell_tests(r["shape"],r["edit"]),r["out"]
    yield from grid()


def without_doc(p):
    stripped,n=re.subn(r'(?m)(?:^///[^\n]*\n)+(?=pub fn [^\n]+\n\Z)',"",p)
    if n!=1 or p.splitlines()[-1]!=stripped.splitlines()[-1]:
        raise ValueError(p)
    return stripped


def decode(job):
    group,name,p,t,old=job
    null=without_doc(p)
    q=subprocess.run([OUT/"comment_contrast",checkpoint(MODEL),p,null],
                     check=True,capture_output=True,timeout=60)
    frames=q.stdout.decode("utf-8","replace").split("\0")
    assert frames.pop()=="" and len(frames)==2
    if old is not None:
        assert frames[0]==old,(group,name,frames[0],old)
    return dict(group=group,name=name,prompt=p,tests=t,greedy=frames[0],contrast=frames[1])


def main():
    jobs=list(specs())
    assert len(jobs)==84
    with ThreadPoolExecutor(8) as pool:
        rows=list(pool.map(decode,jobs))
    def key(r,arm):
        return r["prompt"]+r[arm],r["tests"]
    print(f"{len(rows)} pairs decoded, {sum(z[-1] is not None for z in jobs)} baselines matched",flush=True)
    grades=run_unique(key(r,arm) for r in rows for arm in ARMS)
    for r in rows:
        for arm in ARMS:
            r[arm+"_v"],r[arm+"_log"]=grades[key(r,arm)]
            assert r[arm+"_v"]!="limit"
    (OUT/"contrast.json").write_text(json.dumps(rows,indent=2)+"\n")
    for g in sorted({r["group"] for r in rows}):
        sub=[r for r in rows if r["group"]==g]
        print(g,len(sub),*[sum(r[a+"_v"]=="PASS" for r in sub) for a in ARMS],
              "gains",[r["name"] for r in sub if r["greedy_v"]!="PASS" and r["contrast_v"]=="PASS"],
              "losses",[r["name"] for r in sub if r["greedy_v"]=="PASS" and r["contrast_v"]!="PASS"])


if __name__=="__main__":
    main()
