import json, subprocess, time
from concurrent.futures import ThreadPoolExecutor as P
from r3lib import *
exec(compile(open("v14_run.py").read().split("def run(c):")[0].split("from r2lib import *")[1],"d","exec"))
rec=[json.loads(l) for l in open("v15_traces.jsonl")]
prompts={(c["bench"],c["task"],c["style"]):c for c in old_cases()}
with open("v15c/verify.in.jsonl","w") as f:
    for i,r in enumerate(rec):
        c=prompts[(r["bench"],r["task"],r["style"])]
        f.write(json.dumps(dict(id=str(i),prompt=c["prompt"],tests=c["dev"]))+"\n")
t=time.time(); out,err,rc=play(["--batch-jsonl","v15c/verify.in.jsonl","--out-jsonl","v15c/verify.out.jsonl","--branches","8","--rounds","2"])
print("play.sh batch: rc=%d %.0fs  %s"%(rc,time.time()-t,err[-200:]))
got={g["id"]:g for g in map(json.loads,open("v15c/verify.out.jsonl"))}
same=sum(got[str(i)]["best_draft"].strip()==r["think_8x2"]["completion"].strip() for i,r in enumerate(rec))
print("identical to the recorded one-per-process 8x2 drafts: %d/%d; helper-routed: %d"%(same,len(rec),sum(g["status"]=="HELPER" for g in got.values())))
# Round 1 temp-0 outputs, matched by prompt, regraded with today's held-out tests
r1=[json.loads(l) for l in open("traces.jsonl")]
def first(p,mode): return next((o for o in r1 if o["prompt"]==p and o["mode"]==mode and o["temp"]==0.0),None)
def grade(r,mode):
    c=prompts[(r["bench"],r["task"],r["style"])]; o=first(c["prompt"],mode)
    if not o: return None
    d=check(c["prompt"],o["completion"],c["dev"])[0]
    return (r, d=="pass", d=="pass" and check(c["prompt"],o["completion"],c["strong"])[0]=="pass")
for mode in ("auto","neural"):
    with P(8) as ex: g=[x for x in ex.map(lambda r:grade(r,mode),rec) if x]
    s=lambda k:(sum(x[0][k]["dev"]=="pass" for x in g), sum(x[0][k]["dev"]=="pass" and x[0][k]["strong"]=="pass" for x in g))
    print("Round1",mode,"matched",len(g),"dev/held-out %d/%d"%(sum(x[1] for x in g),sum(x[2] for x in g)),"| R3 same prompts auto %d/%d, think8x2 %d/%d"%(s("auto")+s("think_8x2")))
