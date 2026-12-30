"""Keep gains and unplugged costs on the same file draws and both model seeds."""
from stats import pair,emit,OUT,S,ids,scores
import sys,numpy as np

def analyze(split,arms):
    groups=ids(split)
    def gather(pre,key):
        return np.stack([scores(S/f"graph_all_128000_bare_{pre}norm_{s}.{split}.csv")[key] for s in (31337,44321)])
    rows=[]
    for arm in arms:
        pre=f"run_{arm}_"
        for k in ("parent","restart","persist","guard","wrong_guard"):
            rows.append(pair(f"ordinary vs {arm} {k}",groups,gather("",k),gather(pre,k)))
        for a,b in (("parent","guard"),("restart","persist"),("cut","persist")):
            rows.append(pair(f"{arm} {a} vs {b}",groups,gather(pre,a),gather(pre,b)))
    emit(OUT/f"cross_{split}_paired.csv",rows)
if __name__=="__main__":analyze(sys.argv[1],sys.argv[2:])
