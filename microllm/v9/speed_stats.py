"""Batch-one latency. Pairs share prefixes and sampling seeds; repeats share hardware."""
from pathlib import Path
from statistics import median
import csv
from stats import OUT, table, write

def analyze():
    keys=("case","mode","round")
    data={}
    for order in ("AB","BA"):
        tables={k:table(OUT/"latency"/(order+k+".csv")) for k in order}
        for a,b in zip(tables["A"],tables["B"],strict=True):
            for j in keys+("hash","distinct","longest_run","n"): assert a[j]==b[j]
            key=(a["case"],a["mode"])
            data.setdefault(key,[]).append((a,b))
    out=[]
    for (case,mode),rows in data.items():
        runs=[int(a["longest_run"]) for a,b in rows]
        old=[float(a["bps"]) for a,b in rows]
        new=[float(b["bps"]) for a,b in rows]
        ratio=[n/o for n,o in zip(new,old,strict=True)]
        n=int(rows[0][0]["n"])
        rec=dict(model=case,policy=mode,n=n,runs=len(runs),prefixes=len(set(a["round"] for a,b in rows)),
             baseline=median(old),current=median(new),paired_median_speedup=median(ratio),
             worst=min(new),best=max(new),max_run=max(runs),over_128=sum(j>128 for j in runs))
        for k in ("storage","resident","state","scratch"): rec[k]=int(rows[0][1][k])
        out.append(rec)
        print(case,mode,"p50",round(rec["baseline"]),round(rec["current"]),"min",round(min(new)),
              "ratio",round(median(ratio),3),"max_run",max(runs),"over128",rec["over_128"])
    write(OUT/"latency"/"summary.csv",out)

if __name__=="__main__":analyze()
