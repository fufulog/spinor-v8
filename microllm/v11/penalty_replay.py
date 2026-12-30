"""Paired sensitivity of Eve's first sweep and two Rule 30 prefills to repetition penalty."""
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from time import monotonic

from eve_replay import OUT, EVIDENCE, ORIGINAL, read_draws, write_draws, MODELS, generate, GRID
from grounding_grade import run_unique


def main():
    start=monotonic()
    ref=read_draws(EVIDENCE/"draws.json.gz")
    prev=read_draws(OUT/"eve_generated.json.gz")
    tasks=ORIGINAL+["prefill_r30","prefill_r30b"]
    sampled=OUT/"penalty_generated.json.gz"

    def decode(job):
        name,m=job
        return generate(m,ref[name]["prompt"],penalty=1.,tail=name.startswith("prefill_"))
    with ThreadPoolExecutor(8) as pool:
        keys=list(product(tasks,MODELS))
        alt={k:{} for k in tasks}
        for (k,m),frames in zip(keys,pool.map(decode,keys)):
            alt[k][m]=frames
    write_draws(sampled,alt)
    previous={(r["task"],r["model"],int(r["i"])):r["verdict"] for r in csv.DictReader((OUT/"eve_verdicts.csv").open())}
    cached={}
    for (k,m,i),v in previous.items():
        if k in tasks:
            job=ref[k]["prompt"]+prev[k]["frames"][m][i],ref[k]["tests"]
            if job in cached:
                assert (cached[job]=="PASS")== (v=="PASS")
            cached[job]=v
    requests={(k,m,i):(ref[k]["prompt"]+alt[k][m][i],ref[k]["tests"]) for k,m in keys for i in range(25)}
    remaining=list(dict.fromkeys(j for j in requests.values() if j not in cached))
    print(f"Generated in {monotonic()-start:.2f}s, {len(requests)} draws, {len(remaining)} new distinct jobs",flush=True)
    fresh=run_unique(remaining)
    write_draws(OUT/"penalty_logs.json.gz",
                {f"{k}/{m}/{i}":fresh[j] for (k,m,i),j in requests.items() if j in fresh})
    rows=[]
    for (k,m,i),j in requests.items():
        v=cached[j] if j in cached else fresh[j][0]
        assert v!="limit"
        rows.append(dict(task=k,model=m,i=i,temp=GRID[i][0],seed=GRID[i][1],verdict=v,
                         penalty118=previous[k,m,i],same=alt[k][m][i]==prev[k]["frames"][m][i]))
    with (OUT/"penalty.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for m in MODELS:
        rs=[x for x in rows if x["model"]==m]
        core=[x for x in rs if x["task"] in ORIGINAL]
        print(m,"core",dict(Counter(r["verdict"] for r in core)),sum(r['same'] for r in core),"unchanged")
        print("pass by task incl. prefills",dict(Counter(r["task"] for r in rs if r["verdict"]=="PASS")))
        print("greedy core",[r["task"] for r in core if r["i"]==0 and r["verdict"]=="PASS"])
        print("core pass gained",sum(r["penalty118"]!="PASS" and r["verdict"]=="PASS" for r in core),
              "lost",sum(r["penalty118"]=="PASS" and r["verdict"]!="PASS" for r in core))
    print(f"elapsed {monotonic()-start:.2f}s")


if __name__=="__main__":
    main()
