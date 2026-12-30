"""Compare in-memory stress-test traces with a real stdin/stdout run without printing bytes."""
from pathlib import Path
import os, csv, subprocess, sys
D=Path("runs/v9")
s=sys.argv[1] if len(sys.argv)>1 else "31337"
id_="norm_"+s
exe=sys.argv[2] if len(sys.argv)>2 else D/"build/stream"
data=Path("runs/v8/data/val.bin").read_bytes()
env=dict(os.environ,OMP_NUM_THREADS="1",OMP_WAIT_POLICY="PASSIVE")
def fingerprint(x):
    h=14695981039346656037
    for v in x:
        h=(h^v)*1099511628211&((1<<64)-1)
    return f"{h:016x}"
def check(j,mode,w,h,n):
    off=(37+97*j)%(len(data)//129)*129
    policy={0:"-raw",128:"",2048:"-square",-32:"-diverse"}[w]
    cmd=[exe,"sample",id_,"bare","all",D/"model/128000.fm",D/f"model/all_128000_bare_{id_}.ctl",mode+policy,str(n),str(1337+j)]
    buf=subprocess.check_output(cmd,input=data[off:off+128],env=env)
    assert len(buf)==n and fingerprint(buf)==h,(j,mode,w,fingerprint(buf),h)
tested=0
for arm in ("orbits","cycles"):
    with (D/f"{arm}_{id_}.csv").open() as f:
        for row in csv.DictReader(f):
            j,mode,w=int(row["prompt"]),row["mode"],int(row["width"])
            if mode=="median" or w in (32,64) or j not in (0,4):continue
            check(j,mode,w,row["hash"],int(row["n"]))
            tested+=1
assert tested==16
print(id_,tested,"CLI rollouts match reference traces")
