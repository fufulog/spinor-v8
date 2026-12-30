"""Regrade the original and transferred draws with the same test inputs."""
from collections import Counter
import csv
from time import monotonic

from audit_grounding import HEADER, OUT
from eve_replay import EVIDENCE, ORIGINAL, MODELS, GRID, read_draws, write_draws
from grounding_grade import run_unique


def graded_prompt(task, prompt):
    return HEADER+prompt.split("// Fixed version:\n\n")[1] if task.startswith("fb_") else prompt


def main():
    reference=read_draws(EVIDENCE/"draws.json.gz")
    generated=read_draws(OUT/"eve_generated.json.gz")
    assert reference.keys()==generated.keys()
    results=[]
    for group, tasks in (("original",ORIGINAL),("followup",sorted(set(reference)-set(ORIGINAL)))):
        started=monotonic()
        inputs={}
        for k in tasks:
            doc=reference[k]
            prompt=graded_prompt(k,doc["prompt"])
            frames=generated[k]["frames"]
            assert frames[MODELS[0]]==[r["out"] for r in doc["rows"]]
            for model in MODELS:
                for i,out in enumerate(frames[model]):
                    inputs[k,model,i]=(prompt+out,doc["tests"])
        print(group,len(inputs),"draws",len(set(inputs.values())),"unique jobs",flush=True)
        grades=run_unique(inputs.values())
        write_draws(OUT/f"eve_logs_{group}.json.gz",
                    {f"{k}/{m}/{i}":grades[job] for (k,m,i),job in inputs.items()})
        assert all(r[0]!="limit" for r in grades.values())
        for task in tasks:
            for model in MODELS:
                for i,(t,s) in enumerate(GRID):
                    label,log=grades[inputs[task,model,i]]
                    saved=reference[task]["rows"][i]["v"] if model==MODELS[0] else ""
                    results.append(dict(group=group,task=task,model=model,i=i,temp=t,seed=s,
                                        verdict=label,archived=saved,
                                        recast=int("no method `.to_u64` on `u64`" in log)))
        with (OUT/"eve_verdicts.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=results[0])
            w.writeheader()
            w.writerows(results)
        print(f"elapsed {monotonic()-started:.2f}s")
        for model in MODELS:
            r=[x for x in results if x["group"]==group and x["model"]==model]
            print(group,model,dict(Counter(x["verdict"] for x in r)),sum(x["recast"] for x in r),"bad casts")
            print("passes",dict(Counter(x["task"] for x in r if x["verdict"]=="PASS")))
            print("greedy",[x["task"] for x in r if x["i"]==0 and x["verdict"]=="PASS"])
            print("changed",dict(Counter((x["archived"],x["verdict"]) for x in r if x["archived"] and x["verdict"]!=x["archived"])),flush=True)


if __name__=='__main__':
    main()
