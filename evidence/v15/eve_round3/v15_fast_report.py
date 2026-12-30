import json, collections as C
L=lambda f:[json.loads(l) for l in open(f)]
F=L("v15_fast.jsonl"); old=L("v15_traces.jsonl"); new=L("v15_new_tasks.jsonl"); rep=L("v15_replicates.jsonl")
K=lambda r:(r["bench"],r["task"],r["style"])
P=lambda x:(x["dev"]=="pass", x["dev"]=="pass" and x["strong"]=="pass")
# 1. side by side
b={K(r):r for r in F if r["kind"]=="think" and r["mode"]=="8x2" and r["seed"]==42}
same=sum(r["think_8x2"]["completion"].strip()==b[K(r)]["completion"].strip() for r in new if K(r) in b)
ver=sum(P(r["think_8x2"])==P(b[K(r)]) for r in new if K(r) in b)
print("side-by-side new tasks: identical drafts %d, same pass verdicts %d, of %d"%(same,ver,sum(K(r) in b for r in new)))
# 2. per seed counts: greedy-solved prompts are the same every seed, so add them back from the main run
R=old+new
greedy={K(r):P(r["auto"]) for r in R if r["auto"]["dev"]=="pass"}
allrows={(x["bench"],x["task"],x["style"],x["kind"],x["mode"],x["seed"]):x for x in rep+F}
def count(kind,mode,seed,grp):
    pool=[r for r in grp]
    d=s=miss=0
    for r in pool:
        k=K(r)
        if k in greedy: a=greedy[k]
        else:
            x=allrows.get(k+(kind,mode,seed))
            if not x: miss+=1; continue
            a=P(x)
        d+=a[0]; s+=a[1]
    return "%d/%d"%(d,s)+(" (missing %d)"%miss if miss else "")
def main(mode,grp):
    key="think_"+mode if mode!="resample" else "resample"
    return "%d/%d"%(sum(r[key]["dev"]=="pass" for r in grp), sum(P(r[key])[1] for r in grp)) if mode!="resample" else None
for name,grp in (("OLD 88",old),("NEW 32",new)):
    print("==",name,"(dev/held-out)")
    for mode in ("8x2","4x4","16x1"):
        print("  think",mode,"seed42",main(mode,grp),"| seed1000",count("think",mode,1000,grp))
    print("  paren asserts 8x2: seed42",count("paren","8x2",42,grp),"| seed1000",count("paren","8x2",1000,grp))
    print("  resample16 seed1000",count("resample","16",1000,grp))
var=sorted({(x["task"]) for x in F if x["bench"]=="variant"})
print("== variants",len(var),"tasks (dev/held-out passes)")
V={}
for x in rep+F:
    if x["bench"]=="variant": V.setdefault((x["kind"],x["mode"],x["seed"]),{})[x["task"]]=P(x)
for k in sorted(V,key=str):
    v=V[k]; print("  ",k,"n=%d"%len(v),"%d/%d"%(sum(a[0] for a in v.values()),sum(a[1] for a in v.values())), [t for t in v if v[t][1]])
# 3. does the assert line help
ln=C.Counter(); 
def walk(o):
    if isinstance(o,dict):
        for v in o.values(): walk(v)
    elif isinstance(o,list):
        for v in o: walk(v)
    elif isinstance(o,str) and o.startswith("assertion_failed"):
        ln["with line" if "| assert" in o else "bare"]+=1
for x in F:
    if x["kind"]=="paren": walk(x["trace"])
print("paren-run assertion diagnostics:",dict(ln))
