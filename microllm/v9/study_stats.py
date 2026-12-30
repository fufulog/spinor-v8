"""Matched differences on the old validation and regression panels only."""
import numpy as np
from stats import ids, scores, pair, emit, OUT, S
import sys

def series(pattern, seeds=(42,137)):
    xx=[scores(pattern.format(seed=s)) for s in seeds]
    for a in xx:
        if 'window' in a: np.testing.assert_array_equal(a["window"],np.arange(len(a["window"])))
    return {k: np.array([a[k] for a in xx]) for k in xx[0]}

def external(split):
    assert split in ("val","test")
    x=ids(split)
    rows=[]
    for n in (498,16000,128000):
        d={k:series(str(S/f"ext_{n}_{k}_{{seed}}.{split}.csv")) for k in ("bare","pack","live")}
        pack,live=d["pack"],d["live"]
        for u,v in (("parent","fixed"),("parent","restart"),("parent","persist"),
                    ("parent","guard"),("parent","wrong"),("parent","wrong_guard"),
                    ("restart","persist"),("cut","persist")):
            rows.append(pair(f"{n} live {u} vs {v}",x,live[u],live[v]))
        rows.append(pair(f"{n} FM vs FM+live",x,pack["guard"],live["guard"]))
        rows.append(pair(f"{n} pack vs live+FM",x,pack["parent"],live["guard"]))
        rows.append(pair(f"{n} bare vs bare+FM",x,d["bare"]["parent"],d["bare"]["guard"]))
        rows.append(pair(f"{n} pack vs bare+FM",x,pack["parent"],d["bare"]["guard"]))
    emit(OUT/f"external_{split}_paired.csv",rows)

def joint():
    x=ids("val");rows=[]
    for read in ("ordinary","fixed","pilot"):
        ref=series(str(OUT/f"joint/ordinary_{{seed}}.{read}.val.csv"))["bpb"]
        for obj in ("fixed","detached","pilot"):
            cur=series(str(OUT/f"joint/{obj}_{{seed}}.{read}.val.csv"))["bpb"]
            rows.append(pair(f"train {obj} read {read}",x,ref,cur))
        fix=series(str(OUT/f"joint/fixed_{{seed}}.{read}.val.csv"))["bpb"]
        det=series(str(OUT/f"joint/detached_{{seed}}.{read}.val.csv"))["bpb"]
        rows.append(pair(f"detached vs fixed read {read}",x,det,fix))
    emit(OUT/"joint_paired.csv",rows)

def scale():
    seeds=(31337,44321)
    x=ids("val")
    norm=series(str(OUT/"scale/norm_{seed}.val.csv"),seeds)["bpb"]
    mean=series(str(OUT/"scale/mean_{seed}.val.csv"),seeds)["bpb"]
    emit(OUT/"scale_paired.csv",[pair("norm vs mean",x,norm,mean)])

if __name__=="__main__":
    for t in sys.argv[1:]:
        if t=="external":
            external("val");external("test")
        elif t=="joint":joint()
        elif t=="scale":scale()
        else:raise ValueError(t)
