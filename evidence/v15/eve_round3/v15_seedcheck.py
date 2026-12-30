import json, runpy, os, sys
from concurrent.futures import ThreadPoolExecutor as P
from r3lib import *
exec(compile(open("v14_run.py").read().split("def run(c):")[0].split("from r2lib import *")[1],"d","exec"))
prompts={(c["bench"],c["task"],c["style"]):c["prompt"] for c in old_cases()}
jobs=[]
for r in map(json.loads,open("v15_traces.jsonl")):
    t=r["resample"]
    if t[-1]["dev"]=="pass" and len(t)>1: jobs.append(((r["bench"],r["task"],r["style"]),len(t)-1,t[-1]["completion"]))
def f(j):
    k,i,c=j
    return one_shot(prompts[k],0.6,i)[0].strip()==c.strip()
with P(4) as p: res=list(p.map(f,jobs))
print("winning resample tries that reproduce today:",sum(res),"of",len(res))
