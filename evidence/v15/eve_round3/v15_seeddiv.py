import json
from concurrent.futures import ThreadPoolExecutor as P
from r3lib import *
exec(compile(open("v14_run.py").read().split("def run(c):")[0].split("from r2lib import *")[1],"d","exec"))
cs=old_cases()[::7]+new_cases()[::5]
def f(j):
    i,s=j; return (i,s,one_shot(cs[i]["prompt"],0.6,s)[0].strip())
ranges={"1..15":range(1,16),"1001..1015":range(1001,1016),"spread":[7919*k*k+104729*k for k in range(1,16)]}
with P(4) as p:
    for name,r in ranges.items():
        res=list(p.map(f,[(i,s) for i in range(len(cs)) for s in r]))
        d=[len({c for i,_,c in res if i==k}) for k in range(len(cs))]
        print("seeds %-11s prompts=%d mean distinct drafts out of 15: %.1f"%(name,len(cs),sum(d)/len(d)))
