"""Every reported contrast uses one bootstrap draw per file and paired models."""
import sys
import numpy as np
from pathlib import Path
from stats import OUT,S,V8,table,scores,pair,emit
def run(split):
    ids=np.array([int(r['file']) for r in table(V8/"v7"/f"warm{split}.4096.csv")])
    prev=scores(S/f"long_4096_stack.{split}.csv")["guard"]
    combined=scores(S/f"history_united_stack.{split}.csv")["guard"]
    out=[]
    all_heads={}
    for name,parent in [("united","raw"),("united","stack"),("united","file"),("far","raw"),("near","raw"),("older","raw")]:
        ref=scores(S/f"history_{name}_{parent}.{split}.csv")
        head={}
        for mode in ("carry","restart"):
            key=f"{name}_{mode}_{parent}"
            h=head[mode]=scores(S/f"tangent7_{key}.{split}.csv")
            np.testing.assert_allclose(h["parent"],ref["parent"],atol=1e-9,rtol=0)
            np.testing.assert_allclose(h["internal"],ref["restart" if mode=="restart" else "persist"],atol=1.e-9,rtol=0)
            if mode=="carry":np.testing.assert_allclose(h["guard"],ref["guard"],atol=1e-9,rtol=0)
            for order in (1,6,14,24):
                out.append(pair(f"{key} guard to g{order}",ids,h["guard"],h[f"g{order}"]))
            for base,score in (("parent",h["parent"]),("scalar",prev),("stack",combined)):
                out.append(pair(f"{key} {base} to g24",ids,score,h["g24"]))
            for u,v in (("g1","g6"),("g6","g14"),("g14","g24"),("t24","g24")):
                out.append(pair(f"{key} {u} to {v}",ids,h[u],h[v]))
            all_heads[key]=h
        for g in ("internal","t1","g6","g14","t24","g24"):
            out.append(pair(f"{name}_{parent} restart to carry {g}",ids,head["restart"][g],head["carry"][g]))
    for name,obj in all_heads.items():
        if name!="united_carry_raw":
            out.append(pair(f"{name} vs united_carry_raw g24",ids,obj["g24"],all_heads["united_carry_raw"]["g24"]))
    emit(OUT/f"tan7_{split}_paired.csv",out)
    if split=="val":print("observed minimum",min((obj["g24"].mean(),k) for k,obj in all_heads.items()))
if __name__=="__main__":run(sys.argv[1])
