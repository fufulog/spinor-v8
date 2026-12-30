import json, runpy, re, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from r3lib import *
exec(compile(open("v14_run.py").read().split("def run(c):")[0].split("from r2lib import *")[1], "defs", "exec"))
V = runpy.run_path("v15_variants.py")["V"]
def grade(c, comp):  # held-out tests only for drafts that pass dev: a dev failure never passed them in any earlier row
    v = check(c["prompt"], comp, c["dev"])[0]
    return dict(completion=comp, dev=v, strong=check(c["prompt"], comp, c["strong"])[0] if v == "pass" else "fail")
def vprompt(n): return f"namespace sandbox\n\n/// {V[n]['doc']}\n{V[n]['sig']} {{\n"
CFG = {"8x2": ("--branches","8","--rounds","2"), "4x4": ("--branches","4","--rounds","4"), "16x1": ("--branches","16","--rounds","1")}
def paren(dev): return re.sub(r"^(\s*)assert (.*)$", r"\1assert(\2)", dev, flags=re.M)
def one(job):
    c, kind, mode, seed = job
    rec = dict(bench=c["bench"], task=c["task"], style=c["style"], kind=kind, mode=mode, seed=seed)
    if kind in ("think", "paren", "repro"):
        dev = paren(c["dev"]) if kind == "paren" else c["dev"]
        o, e, rc, j = think(c["prompt"], dev, CFG[mode] + ("--seed", str(seed)))
        rec.update(grade(c, o), trace=j, route=e[:200] if not j else "")
    elif kind == "auto":
        o, e, rc = one_shot(c["prompt"], 0.0, 0)
        rec.update(grade(c, o))
    else:
        for i in range(16):
            o, e, rc = one_shot(c["prompt"], 0.0 if i == 0 else 0.6, 0 if i == 0 else seed + i)
            g = grade(c, o)
            if g["dev"] == "pass": break
        rec.update(g, attempts=i + 1)
    return rec
R = [json.loads(l) for f in ("v15_traces.jsonl", "v15_new_tasks.jsonl") for l in open(f)]
solved_greedy = {(r["bench"], r["task"], r["style"]) for r in R if r["auto"]["dev"] == "pass"}
cases = [c for c in old_cases() + new_cases() if (c["bench"], c["task"], c["style"]) not in solved_greedy]
var = [dict(bench="variant", task=n, style="doc", prompt=vprompt(n), dev=V[n]["dev"], strong=V[n]["strong"]) for n in V]
if sys.argv[1:] == ["validate"]:
    for c in var:
        a = check(c["prompt"], V[c["task"]]["ref"], c["dev"]); b = check(c["prompt"], V[c["task"]]["ref"], c["strong"])
        p = check(c["prompt"], V[c["task"]]["ref"], paren(c["dev"]))
        if "pass" != a[0] or b[0] != "pass" or p[0] != "pass": print("BAD", c["task"], a[0], a[1][:300], b[0], b[1][:300], p[0])
    bad = [c["task"] for c in cases if check(c["prompt"], "    panic(\"x\")\n}\n", paren(c["dev"]))[0] == "compile" and check(c["prompt"], "    panic(\"x\")\n}\n", c["dev"])[0] != "compile"]
    print(len(var), "variants;", len(cases), "prompts to replicate; paren rewrites that stop compiling:", bad); sys.exit()
jobs = []
jobs += [(c, k, m, 1000) for c in cases for k, m in (("think","8x2"), ("think","4x4"), ("think","16x1"), ("resample","16"))]
for s in (0, 1000):
    jobs += [(c, "paren", "8x2", s) for c in cases]
    jobs += [(c, k, m, s) for c in var for k, m in (("think","8x2"), ("think","16x1"), ("resample","16"), ("paren","8x2"))]
jobs += [(c, "auto", "auto", 0) for c in var]
jobs += [(c, "repro", "8x2", 0) for c in new_cases()]
import os
key = lambda b, t, st, k, m, s: (b, t, st, k, m, s)
have = {key(*(r[x] for x in ("bench","task","style","kind","mode","seed"))) for r in map(json.loads, open("v15_replicates.jsonl"))}
jobs = [j for j in jobs if key(j[0]["bench"], j[0]["task"], j[0]["style"], j[1], j[2], j[3]) not in have
        and not (j[1:3] == ("think", "4x4") and j[0]["bench"] != "variant")]
print(len(jobs), "jobs", flush=True)
with open("v15_replicates.jsonl", "a") as f, ThreadPoolExecutor(8) as ex:
    for d in as_completed([ex.submit(one, j) for j in jobs]):
        f.write(json.dumps(d.result()) + "\n"); f.flush()
print("done")
