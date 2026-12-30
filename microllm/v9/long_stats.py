import sys
import numpy as np
from stats import V8,OUT,S,table,scores,pair,emit

def summarize9(split,w=4096):
    meta = table(V8/"v7"/f"warm{split}.{w}.csv")
    files = np.array([int(list(r.values())[0]) for r in meta])
    prev = table(V8/"working"/f"repo_mem_{split}.{w}.csv")
    assert len(prev)==len(files)*3
    assert all(int(r["file"])==files[i//3] for i,r in enumerate(prev))
    def old(col):
        return np.array([float(r[col])*float(r["n"]) for r in prev]).reshape(-1,3).sum(1)/4096
    x={mode:scores(S/f"long_{w}_{mode}.{split}.csv") for mode in ("live","warm","file","stack")}
    np.testing.assert_allclose(old("original"),x["file"]["parent"],atol=1e-9,rtol=0)
    np.testing.assert_allclose(old("file_over"),x["stack"]["parent"],atol=1e-8,rtol=0)
    rows=[]
    for mode,a in x.items():
        for k in ("fixed","restart","persist","guard","wrong","wrong_guard"):
            rows.append(pair(f"{mode} parent vs {k}",files,a["parent"],a[k]))
        rows.append(pair(f"{mode} restart vs persist",files,a["restart"],a["persist"]))
    for m in ("file","stack"):
        for base in ("file_over","dual_over_file","original"):
            rows.append(pair(f"{base} vs {m} guard",files,old(base),x[m]["guard"]))
    emit(OUT/f"long_{w}_{split}_paired.csv",rows)
if __name__=="__main__":
    summarize9(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 4096)
