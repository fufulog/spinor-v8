"""Frozen prompt and seed replay. The initial prompts and feedback probes stay separate."""
import gzip
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from time import monotonic

from audit_grounding import MICRO, OUT, checkpoint

EVIDENCE = MICRO.parent / "evidence/v11/eve"
ORIGINAL = "max absdiff clamp pow2 popcount gcd fact rotl sum sum_example r30cell life_cell fnv r30_cold r30_helpers".split()
MODELS = ("Coder-v3", "SpecGnd-41M")
GRID = [(0.,42)] + [(t,s) for t in (.25,.55,.85) for s in range(1,9)]
BINARY = OUT / "replay_draws"


def read_draws(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def write_draws(path, data):
    tmp = path.with_suffix(f".tmp-{os.getpid()}")
    tmp.write_bytes(gzip.compress(json.dumps(data, sort_keys=True).encode(),mtime=0))
    tmp.replace(path)


def generate(model, prompt, draws=25, penalty=1.18, tail=False):
    p = subprocess.run([BINARY,checkpoint(model),str(draws),str(penalty),str(int(tail))],
                       input=prompt.encode(),capture_output=True,timeout=240,check=True)
    frames=p.stdout.split(b'\0')
    assert frames.pop()==b'' and len(frames)==draws
    return [s.decode('utf-8','replace') for s in frames]


def replay():
    data = read_draws(EVIDENCE/"draws.json.gz")
    assert len(data)==31 and all([(r["t"],r["s"]) for r in x["rows"]]==GRID for x in data.values())
    ordered = ORIGINAL + sorted(set(data)-set(ORIGINAL))
    todo = list(dict.fromkeys((model,data[k]["prompt"],k.startswith(("fb_", "prefill_")))
                             for keys in (ORIGINAL, ordered[len(ORIGINAL):])
                             for k in keys for model in MODELS))
    start=monotonic()
    results = {}
    with ThreadPoolExecutor(8) as pool:
        jobs = {key:pool.submit(generate,key[0],key[1],tail=key[2]) for key in todo}
        for i, task in enumerate(ordered,1):
            p = data[task]["prompt"]
            tail = task.startswith(("fb_", "prefill_"))
            frames = {m:jobs[m,p,tail].result() for m in MODELS}
            orig = [r["out"] for r in data[task]["rows"]]
            diff = [i for i,r in enumerate(orig) if r != frames[MODELS[0]][i]]
            results[task] = dict(frames=frames,changed=diff,original=task in ORIGINAL)
            print(f"{monotonic()-start:6.2f}s {task:17} matched {25-len(diff)}/25",flush=True)
            if i==len(ORIGINAL):
                write_draws(OUT/"eve_first.json.gz", results)
    write_draws(OUT/"eve_generated.json.gz", results)
    changed=[(k,r["changed"]) for k,r in results.items() if r["changed"]]
    print(f"{len(todo)} prefills, {25*len(todo)} decodes, discrepancies {changed}")
    if changed:
        raise RuntimeError("Investigate generation mismatches before scoring.")


if __name__=='__main__':
    replay()
