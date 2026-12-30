"""Paired whole-document inference. Positive deltas save bits."""
import csv
from pathlib import Path
import sys
import numpy as np

OUT = Path("runs/v9")
S = OUT/"scores"
V8 = Path("runs/v8")
REPS = 10_000


def table(path):
    with Path(path).open() as inp:
        return list(csv.DictReader(inp))


def write(path, rows):
    with Path(path).open("w") as out:
        w = csv.DictWriter(out, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ids(split):
    path = V8/"data"/f"{split}.csv" if split in ("val","test") else OUT/f"{split}.csv"
    return np.array([int(r["file"]) for r in table(path)])


def scores(path):
    rows=table(path)
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def pair(name, files, old, new, weight=None):
    a,b=np.atleast_2d(old),np.atleast_2d(new)
    assert a.shape==b.shape and a.shape[-1]==len(files)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    if weight is None: weight=np.ones(len(files))
    w=np.asarray(weight,float)
    diff=a-b
    _,ind=np.unique(files,return_inverse=True)
    num=np.bincount(ind,diff.mean(0)*w)
    den=np.bincount(ind,w)
    rng=np.random.default_rng(20261228)
    def draw(n):
        j=rng.integers(0,len(num),(n,len(num)))
        return num[j].sum(1)/den[j].sum(1)
    boot=np.concatenate([draw(min(128,REPS-i)) for i in range(0,REPS,128)])
    lo,hi=np.quantile(boot,[.025,.975])
    by_seed=diff@w/w.sum()
    return dict(comparison=name,files=len(den),rows=len(files),seeds=len(diff),
             reference=(a.mean(0)@w)/w.sum(),candidate=(b.mean(0)@w)/w.sum(),
             gain=by_seed.mean(),lo=lo,hi=hi,file_wins=int((num>1e-12).sum()),
             seed_wins=int((by_seed>0).sum()),delta_by_seed=" ".join(f"{v:.8f}" for v in by_seed))


def emit(path, rows):
    write(path,rows)
    for r in rows:
        print(f"{r['comparison']:<34} {r['reference']:.6f} -> {r['candidate']:.6f} "
              f"{r['gain']:+.6f} [{r['lo']:+.6f},{r['hi']:+.6f}] "
              f"{r['file_wins']}/{r['files']} seeds {r['seed_wins']}/{r['seeds']}")


def rotation():
    files=ids("val")
    seeds=[42,137,509,911,1337,2718]
    def load(law, ss):return np.array([scores(OUT/"model"/f"{law}_{s}.val.csv")["bpb"] for s in ss])
    rows=[]
    for law,ss in (("boost",seeds[:2]),("mean",seeds[:2]),("mean",seeds[2:]),("mean",seeds)):
        name=f"{law} {len(ss)} seeds"
        rows.append(pair(name,files,load("norm",ss),load(law,ss)))
    emit(OUT/"rot_paired.csv",rows)


def local(split):
    files=ids(split)
    rows=[]
    for parent in ("pack","bare"):
        res={}
        for mode in ("all","inv","last"):
            xx=[scores(S/f"local_{parent}_{mode}_{s}.{split}.csv") for s in (42,137)]
            for a in xx:np.testing.assert_array_equal(a["window"],np.arange(len(files)))
            for k in xx[0]:res[mode,k]=np.array([a[k] for a in xx])
        for key in ("fixed","restart","persist","guard","wrong","wrong_guard","cut"):
            rows.append(pair(f"{parent} vs {key}",files,res["all","parent"],res["all",key]))
        for key in ("restart","cut"):
            rows.append(pair(f"{parent} {key} vs persist",files,res["all",key],res["all","persist"]))
        for mode in ("inv","last"):
            rows.append(pair(f"{parent} {mode} vs all",files,res[mode,"persist"],res["all","persist"]))
    emit(OUT/f"local_{split}_paired.csv",rows)


if __name__=="__main__":
    if sys.argv[1]=="rot":rotation()
    elif sys.argv[1]=="local":local(sys.argv[2])
    else:raise SystemExit("stats.py rot | local val")
