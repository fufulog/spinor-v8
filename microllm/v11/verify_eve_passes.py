"""Challenge each claimed pass with additive edge cases that weren't part of the prompt."""
from collections import Counter
import csv
import json
from itertools import product

from eve_replay import OUT,EVIDENCE,MODELS,read_draws
from grade_eve import graded_prompt
from grounding_grade import run_unique

TOP=(1<<64)-1


def strengthened(task):
    cmds=['test "additional_cases" {']
    if task in ("sum","sum_example","fb_sum","count_big","count_big2"):
        is_sum=task.startswith("sum") or task=="fb_sum"
        fn="sum" if is_sum else "count_big"
        for i,xs in enumerate(([1,2,3],[128,129,128,129],[0],[3,0,256,255,256,2,0],[TOP-1,1],[127,128,191,192,254,255])):
            val=sum(xs) if is_sum else sum(x>128 for x in xs)
            args=", ".join(f"{v}u64" for v in xs)
            cmds.append(f"    let v{i}: Vec<u64> = [{args}]")
            cmds.append(f"    assert({fn}(v{i}.view_of()) == {val}u64)")
    elif task=="pow2":
        for x in (0,1,2,3,4,8,9,13,15,16,17,127,128,129,2**32,2**63-1,2**63,TOP):
            expected="true" if x>0 and (x & (x-1))==0 else "false"
            cmds.append(f"    assert(is_power_of_two({x}u64) == {expected})")
    elif task in ("max","code_absdiff","absdiff"):
        fn="max_u64" if task=="max" else "abs_diff"
        for a,b in product((0,1,4,2**32,TOP),repeat=2):
            expected=max(a,b) if task=="max" else abs(a-b)
            cmds.append(f"    assert({fn}({a}u64, {b}u64) == {expected}u64)")
    elif task=="clamp":
        for a,b in [(0,TOP),(0,0),(1,1),(4,256),(2**32,TOP),(2**63,TOP-1)]:
            for x in (0,1,4,256,2**32,2**63,TOP):
                cmds.append(f"    assert(clamp({x}u64, {a}u64, {b}u64) == {min(max(x,a),b)}u64)")
    else:
        raise ValueError(f"Missing extended validation for {task}")
    return "\n".join(cmds+["}",""])


def main():
    raw=read_draws(EVIDENCE/"draws.json.gz")
    streams=read_draws(OUT/"eve_generated.json.gz")
    jobs={}
    for r in csv.DictReader((OUT/"eve_verdicts.csv").open()):
        if r["verdict"]!="PASS":
            continue
        task,model,i=r["task"],r["model"],int(r["i"])
        doc=raw[task]
        source=graded_prompt(task,doc["prompt"])+streams[task]["frames"][model][i]
        jobs[r["group"],model,task,i]=source,doc["tests"]+"\n"+strengthened(task)
    verdicts=run_unique(jobs.values())
    rows=[dict(group=g,model=m,task=k,i=i,verdict=verdicts[j][0],log=verdicts[j][1])
          for (g,m,k,i),j in jobs.items()]
    (OUT/"eve_stronger.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(len(rows),"claimed successes,",len(verdicts),"distinct sources and tests")
    for g,m in product(("original","followup"),MODELS):
        sub=[r for r in rows if r["group"]==g and r["model"]==m]
        print(g,m,dict(Counter(r["verdict"] for r in sub)),
              [(r["task"],r["i"]) for r in sub if r["verdict"]!="PASS"])


if __name__=='__main__':
    main()
