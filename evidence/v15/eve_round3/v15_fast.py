"""Batched eval: one model load per config (kv_blood_gpu --batch-jsonl) instead of one process per prompt.
Grades with `blood test --timeout=2` (r3lib); held-out tests run only for drafts that pass the dev test."""
import json, os, re, runpy, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from r3lib import *
exec(compile(open("v14_run.py").read().split("def run(c):")[0].split("from r2lib import *")[1], "defs", "exec"))
MICRO = "/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm"
BIN, CKPT = MICRO + "/runs/v15/build/kv_blood_gpu", MICRO + "/runs/v15_2/v15_2_grokrich_41m/model.bin"
V = runpy.run_path("v15_variants.py")["V"]
var = [dict(bench="variant", task=n, style="doc", prompt=f"namespace sandbox\n\n/// {V[n]['doc']}\n{V[n]['sig']} {{\n",
            dev=V[n]["dev"], strong=V[n]["strong"]) for n in V]
R = [json.loads(l) for f in ("v15_traces.jsonl", "v15_new_tasks.jsonl") for l in open(f)]
greedy = {(r["bench"], r["task"], r["style"]) for r in R if r["auto"]["dev"] == "pass"}
new = new_cases()
cases = [c for c in old_cases() + new if (c["bench"], c["task"], c["style"]) not in greedy]
def paren(dev): return re.sub(r"^(\s*)assert (.*)$", r"\1assert(\2)", dev, flags=re.M)
SIZE = {"8x2": (8, 2), "4x4": (4, 4), "16x1": (16, 1)}
def batch(name, kind, mode, seed, cs):
    inp, out = f"v15c/batch_{name}.in.jsonl", f"v15c/batch_{name}.out.jsonl"
    with open(inp, "w") as f:
        for i, c in enumerate(cs):
            f.write(json.dumps(dict(id=str(i), prompt=c["prompt"], tests=paren(c["dev"]) if kind == "paren" else c["dev"])) + "\n")
    t = time.time()
    br, rd = SIZE[mode]
    p = subprocess.run([BIN, "--load", CKPT, "--batch-jsonl", os.path.abspath(inp), "--out-jsonl", os.path.abspath(out),
        "--rounds", str(rd), "--branches", str(br), "--temp", "0.0", "--top-p", "0.92", "--seed", str(seed), "--max-tokens", "800"],
        capture_output=True, text=True, timeout=1800)
    assert p.returncode == 0, p.stderr[-800:]
    res = [json.loads(l) for l in open(out)]
    assert len(res) == len(cs), (name, len(res), len(cs), p.stderr[-800:])
    print(name, len(cs), "prompts in %.0fs" % (time.time() - t), flush=True)
    by = {r.get("id"): r for r in res}
    return [dict(bench=c["bench"], task=c["task"], style=c["style"], kind=kind, mode=mode, seed=seed, batch=True, c=c, trace=by[str(i)])
            for i, c in enumerate(cs)]
def grade(rec):
    c = rec.pop("c"); comp = rec["trace"]["best_draft"] + "\n"
    v = check(c["prompt"], comp, c["dev"])[0]
    rec.update(completion=comp, dev=v, strong=check(c["prompt"], comp, c["strong"])[0] if v == "pass" else "fail")
    return rec
def cli(job):
    c, kind, seed = job
    rec = dict(bench=c["bench"], task=c["task"], style=c["style"], kind=kind, mode="16" if kind == "resample" else "auto", seed=seed)
    for i in range(16 if kind == "resample" else 1):
        o = one_shot(c["prompt"], 0.0 if i == 0 else 0.6, 0 if i == 0 else seed + i)[0]
        v = check(c["prompt"], o, c["dev"])[0]
        if v == "pass": break
    rec.update(completion=o, dev=v, strong=check(c["prompt"], o, c["strong"])[0] if v == "pass" else "fail", attempts=i + 1)
    return rec
if __name__ == "__main__":
    t0 = time.time()
    done_ = [json.loads(l) for l in open("v15_replicates.jsonl")]
    have = {(r["bench"], r["task"], r["style"], r["kind"], r["seed"]) for r in done_ if r["kind"] in ("resample", "auto")}
    jobs = [(c, "resample", 1000) for c in cases] + [(c, "resample", s) for s in (42, 1000) for c in var] + [(c, "auto", 0) for c in var]
    jobs = [j for j in jobs if (j[0]["bench"], j[0]["task"], j[0]["style"], j[1], j[2]) not in have]
    plan = [("8x2_s1000", "think", "8x2", 1000, cases + var), ("4x4_s1000", "think", "4x4", 1000, cases),
            ("16x1_s1000", "think", "16x1", 1000, cases + var), ("paren_s42", "paren", "8x2", 42, cases + var),
            ("paren_s1000", "paren", "8x2", 1000, cases + var), ("8x2_s42", "think", "8x2", 42, new + var),
            ("16x1_s42_var", "think", "16x1", 42, var)]
    with open("v15_fast.jsonl", "w") as f, ThreadPoolExecutor(8) as gex, ThreadPoolExecutor(5) as bex, ThreadPoolExecutor(3) as cex:
        def emit(r): f.write(json.dumps(r) + "\n"); f.flush()
        bf = [bex.submit(batch, *p) for p in plan]
        cf = [cex.submit(cli, j) for j in jobs]
        for b in as_completed(bf):
            for r in gex.map(grade, b.result()): emit(r)
        for x in as_completed(cf): emit(x.result())
    print("done in %.0fs" % (time.time() - t0))
