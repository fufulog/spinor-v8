"""From microllm, run python3 runs/v9/budget_20261228/check.py [DATA] > summary.json."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from subprocess import run

base = Path("runs/v9")
data = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data"
orders = {31337: ["raw","ring","ring","raw"], 44321: ["ring","raw","raw","ring"]}
target_us, assumed_cost = 100, 51

def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))

def require(cond, message):
    if not cond:
        raise ValueError(message)

def describe(sample):
    return dict(n=len(sample), median_us=median(sample), worst_us=max(sample),
                under_100_us=sum(v < target_us for v in sample),
                under_100_with_one_51_us=sum(v+assumed_cost < target_us for v in sample),
                under_100_with_two_51_us=sum(v+2*assumed_cost < target_us for v in sample))

for name in ("inputs","outputs"):
    run(["sha256sum","--quiet","--check",data/f"{name}.sha256"],check=True)
records = defaultdict(list)
control = {}
verified = 0
for seed, order in orders.items():
    old = {(r["mode"],int(r["width"]),int(r["prompt"])):r
           for r in rows(base/f"orbits_norm_{seed}.csv")}
    for block, policy in enumerate(order):
        path = data/f"{seed}_{block}_{policy}.csv"
        keys = set()
        for r in rows(path):
            case, mode, j = r["case"],r["mode"],int(r["round"])
            key = (case,mode,j)
            require(case in ("parent","memory") and mode in ("categorical","greedy")
                    and 0 <= j < 32 and key not in keys, (path,key))
            keys.add(key)
            n = int(r["n"])
            dt = float(r["seconds"])
            require(n == 8192 and math.isfinite(dt) and dt > 0 and
                    abs(n/dt-float(r["bps"])) < 0.001, (path,key,dt))
            fp = (r["hash"],r["n"],r["distinct"],r["longest_run"])
            if case == "memory":
                ref = old["cat" if mode=="categorical" else mode,128 if policy=="ring" else 0,j]
                require(fp == (ref["hash"],ref["n"],ref["distinct"],ref["longest"]),
                        ("orbit mismatch",path,key))
                verified += 1
            else:
                require(control.setdefault((seed,key),fp)==fp,("parent mismatch",path,key))
            records[seed,j,case,mode,policy].append((dt*1e6/n,fp))
        require(len(keys)==128,("incomplete block",path))

out = {"checked_memory_runs": verified, "checked_parent_runs": len(control)*4}
for case in ("memory","parent"):
    for mode in ("categorical","greedy"):
        points, differences = [], defaultdict(list)
        for seed in orders:
            for j in range(32):
                entry = {"seed":seed, "prompt":j}
                hashes = []
                for policy in ("raw","ring"):
                    pair = records[seed,j,case,mode,policy]
                    require(len(pair)==2 and pair[0][1]==pair[1][1], (seed,j,case,mode,policy))
                    entry[policy] = mean(item[0] for item in pair)
                    hashes.append(pair[0][1])
                entry["same_output"] = hashes[0]==hashes[1]
                differences["same" if entry["same_output"] else "changed"].append(entry["ring"]-entry["raw"])
                points.append(entry)
        stats = {policy:describe([p[policy] for p in points]) for policy in ("raw","ring")}
        stats["ring_minus_raw_us"] = {k:dict(n=len(v),median=median(v)) for k,v in differences.items()}
        if (case,mode)==("memory","categorical"):
            out["trajectory_us_per_byte"] = points
        out[case+"_"+mode] = stats
print(json.dumps(out,indent=2,allow_nan=False))
