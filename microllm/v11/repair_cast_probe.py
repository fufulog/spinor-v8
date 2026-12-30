"""Measure the upper reach of a small, diagnostic-directed edit on the first sweep."""
from collections import Counter
import re
from eve_replay import OUT, EVIDENCE, read_draws, write_draws, MODELS
from grounding_grade import run_unique

BAD=re.compile(r"no method `\.to_u64` on `u64` .*? at lib.blood:(\d+):(\d+)")
IDENT=re.compile(r"([a-zA-Z_]\w*)\.to_u64\(\)")


def repair(source,log,prefix):
    m=BAD.search(log)
    if not m:
        return source
    lines=source.splitlines(keepends=True)
    line,col=int(m[1])-1,int(m[2])-1
    if line>=len(lines) or not lines[line].isascii():
        return source
    match=IDENT.match(lines[line],col)
    if not match:
        return source
    lines[line]=lines[line][:match.end(1)]+lines[line][match.end():]
    result="".join(lines)
    return result if result.startswith(prefix) else source


def main():
    logs=read_draws(OUT/"eve_logs_original.json.gz")
    gen=read_draws(OUT/"eve_generated.json.gz")
    d=read_draws(EVIDENCE/"draws.json.gz")
    rows={}
    for key,(v,log) in logs.items():
        if v!="nocompile" or not BAD.search(log):
            continue
        task,m,i=key.split("/")
        rows[key]=dict(task=task,model=m,source=d[task]["prompt"]+gen[task]["frames"][m][int(i)],
                       edits=0,verdict=v,log=log)
    for _ in range(8):
        jobs={}
        for k,r in rows.items():
            doc=d[r['task']]
            new=repair(r["source"],r["log"],doc["prompt"])
            if new!=r["source"]:
                jobs[k]=new,doc["tests"]
        if not jobs:
            break
        results=run_unique(jobs.values())
        for k,job in jobs.items():
            label,log=results[job]
            assert label!="limit"
            r=rows[k]
            r.update(source=job[0],verdict=label,log=log,edits=r["edits"]+1)
    write_draws(OUT/"repair.json.gz",rows)
    for m in MODELS:
        sub=[r for r in rows.values() if r["model"]==m]
        print(m,len(sub),"flagged",sum(r['edits']>0 for r in sub),"edited",
              sum(r['edits'] for r in sub),"edits",dict(Counter(r["verdict"] for r in sub)))
        for r in sub:
            if r["verdict"]=="PASS":
                print(r['task'],r['source'][-135:])


if __name__=='__main__':
    main()
