"""Long-window, whole-file bootstrap. Retain every prespecified contrast."""
import sys
import numpy as np
from stats import table, scores, pair, emit, OUT, S, V8

KEYS=("far","near","united","max","recent","older")
BASES=("raw","file","stack")
def aggregate(split):
    f=np.array([int(r['file']) for r in table(V8/"v7"/f"warm{split}.4096.csv")])
    assert len(set(f))==len(f)
    old=scores(S/f"long_4096_stack.{split}.csv")
    simple=scores(S/f"long_4096_file.{split}.csv")
    ref=dict(raw=simple["parent"],file=old["parent"],stack=old["guard"])
    arms={}
    rows=[]
    for name in KEYS:
        for b in BASES:
            x=scores(S/f"history_{name}_{b}.{split}.csv")
            np.testing.assert_allclose(x["parent"],ref[b],rtol=0,atol=1e-9)
            np.testing.assert_array_equal(x["window"],np.arange(len(f)))
            arms[name,b]=x
            for a,c in (("parent","guard"),("restart","persist"),("cut","persist"),
                        ("parent","wrong_guard"),("parent","persist")):
                rows.append(pair(f"{name} {b} {a} vs {c}",f,x[a],x[c]))
            if b!="stack":
                rows.append(pair(f"previous vs {name} {b}",f,ref["stack"],x["guard"]))
    for b in BASES:
        for other in KEYS[1:]:
            rows.append(pair(f"{other} vs far {b}",f,arms[other,b]["guard"],arms["far",b]["guard"]))
    rows.append(pair("one cursor vs far raw",f,simple["guard"],arms["far","raw"]["guard"]))
    emit(OUT/f"history_{split}_paired.csv",rows)
    best=min(arms,key=lambda k:arms[k]["guard"].mean())
    print("observed min",*best,arms[best]["guard"].mean())
if __name__=="__main__":aggregate(sys.argv[1])
