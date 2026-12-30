import json, runpy, sys, time, os
from concurrent.futures import ThreadPoolExecutor, as_completed
from r3lib import *
base = open("v14_run.py").read()
defs = base[base.index("OLD_S ="):base.index("def run(c):")]
exec(defs)  # same prompts, dev tests, held-out tests and grading as Round 2
MODES = [("think_default", True, ()), ("think_8x2", True, ("--branches", "8", "--rounds", "2")),
         ("think_4x4", True, ("--branches", "4", "--rounds", "4")), ("think_16x1", True, ("--branches", "16", "--rounds", "1")),
         ("think_notests", False, ())]
def run(c):
    r = dict(c)
    t0 = time.time()
    out, err, rc = one_shot(c["prompt"], 0.0, 0)
    r["auto"] = dict(grade(c, out), route=err, rc=rc)
    for key, with_tests, extra in MODES:
        t = time.time()
        out, err, rc, j = think(c["prompt"], c["dev"] if with_tests else None, extra)
        r[key] = dict(grade(c, out), route=err, rc=rc, trace=j, wall=time.time() - t)
    tries = []
    for i in range(16):
        if i == 0: g = r["auto"]
        else:
            out, err, rc = one_shot(c["prompt"], 0.6, i)
            g = grade(c, out)
        tries.append(dict(completion=g["completion"], dev=g["dev"], strong=g["strong"]))
        if g["dev"] == "pass": break
    r["resample"] = tries
    r["secs"] = time.time() - t0
    return r
if __name__ == "__main__":
    which = sys.argv[1]
    cases, path = (old_cases(), "v15_traces.jsonl") if which == "old" else (new_cases(), "v15_new_tasks.jsonl")
    if len(sys.argv) > 2: cases, path = cases[:int(sys.argv[2])], "v15_smoke.jsonl"
    have = set()
    if os.path.exists(path): have = {(r["bench"], r["task"], r["style"]) for r in map(json.loads, open(path))}
    cases = [c for c in cases if (c["bench"], c["task"], c["style"]) not in have]
    with open(path, "a") as f, ThreadPoolExecutor(8) as ex:
        for done in as_completed([ex.submit(run, c) for c in cases]):
            r = done.result()
            f.write(json.dumps(r) + "\n"); f.flush()
    print(which, len(cases), "done")
