import json, collections, re, sys
def L(f): return [json.loads(l) for l in open(f)]
R3 = {"old": L("v15_traces.jsonl"), "new": L("v15_new_tasks.jsonl")}
R2 = {"old": L("v14_traces.jsonl"), "new": L("v14_new_tasks.jsonl")}
key = lambda r: (r["bench"], r["task"], r["style"])
MODES = ["auto", "think_notests", "think_default", "think_8x2", "think_4x4", "think_16x1"]
TH = MODES[2:]
def pick(r, b): return next((t for t in r["resample"][:b] if t["dev"] == "pass"), None)
def n(rs, k, f): return sum(r[k][f] == "pass" for r in rs)
for name, rs in R3.items():
    print(f"\n######## {name} n={len(rs)}")
    for k in MODES:
        c = collections.Counter(r[k]["dev"] for r in rs)
        r2 = k if k in ("auto", "think_default", "think_notests") else {"think_4x4": "think_max"}.get(k)
        old = f"R2 {n(R2[name], r2, 'dev')}/{n(R2[name], r2, 'strong')}" if r2 else ""
        print(f"{k:14} dev={n(rs,k,'dev'):2} strong={n(rs,k,'strong'):2} | testfail={c['testfail']:2} compile={c['compile']:2} other={len(rs)-c['pass']-c['testfail']-c['compile']} | {old}")
    for b in (1, 2, 4, 8, 16):
        s = [pick(r, b) for r in rs]; s2 = [pick(r, b) for r in R2[name]]
        print(f"resample{b:<6} dev={sum(x is not None for x in s):2} strong={sum(x is not None and x['strong']=='pass' for x in s):2} | R2 {sum(x is not None for x in s2)}")
    allk = lambda r: [r[k] for k in MODES] + r["resample"]
    print("union over every mode+sample: dev", sum(any(x["dev"]=="pass" for x in allk(r)) for r in rs), "strong", sum(any(x["strong"]=="pass" for x in allk(r)) for r in rs))
    attempts = [x for r in rs for x in r["resample"]]
    print("resample attempts:", dict(collections.Counter(x["dev"] for x in attempts)))
    for b in sorted({r["bench"] for r in rs}):
        sub = [r for r in rs if r["bench"] == b]
        print(f"  {b}: n={len(sub)} " + " ".join(f"{k.replace('think_','')}={n(sub,k,'strong')}" for k in MODES) + f" rs16={sum(pick(r,16) is not None for r in sub)}")

print("\n######## loop internals (old+new pooled)")
allrs = R3["old"] + R3["new"]
for k in TH:
    c = collections.Counter(); uniq = []
    for r in allrs:
        j = r[k]["trace"]
        if not j: c["no_trace"] += 1; continue
        seen = set(); prev = None
        for t in j["turns"]:
            ok = bool(t["check_ok"] and t["test_ok"])
            kind = "greedy0" if t["branch"] == 0 and t["round"] == 0 else "fresh" if t["round"] == 0 else "feedback"
            c[kind, "n"] += 1; c[kind, "ok"] += ok; c[kind, "check"] += bool(t["check_ok"])
            if t["draft"] in seen:
                c["dup"] += 1
                c["dup_prev"] += (prev is not None and prev["branch"] == t["branch"] and prev["draft"] == t["draft"])
            c["turns"] += 1; c["unclosed"] += not t["closed"]
            seen.add(t["draft"]); prev = t
        if len(j["turns"]) and j["status"] != "FAIL": uniq.append(None)
    print(f"{k}: turns={c['turns']} dup_draft={c['dup']} ({100*c['dup']/c['turns']:.0f}%) same_as_parent={c['dup_prev']} unclosed={c['unclosed']}")
    print("   " + "  ".join(f"{g}: pass {c[g,'ok']}/{c[g,'n']} check_ok {c[g,'check']}" for g in ("greedy0", "fresh", "feedback")))
    res = [(r, r[k]["trace"]) for r in allrs if r[k]["trace"]]
    print("   solved by (round>0):", [(r["task"], r["style"], j["solved_branch"], j["solved_round"]) for r, j in res if j["status"] != "FAIL" and j["solved_round"] > 0])
    print("   status", dict(collections.Counter(j["status"] for r, j in res)), "median total_ms", sorted(j["total_ms"] for r, j in res)[len(res)//2], "median wall s", round(sorted(r[k]["wall"] for r, j in res)[len(res)//2], 2))

def cat(d):
    if not d: return "none"
    if "step_budget" in d or "timeout" in d.lower() or "infinite" in d.lower(): return "timeout/step_budget"
    if "assert" in d: return "assert-line"
    m = re.match(r"(\w+):", d)
    return m[1] if m else d[:30]
c = collections.Counter(); ex = {}
for r in allrs:
    for k in TH:
        j = r[k]["trace"]
        if not j: continue
        T = {(t["branch"], t["round"]): t for t in j["turns"]}
        for (b, rd), t in T.items():
            if t["check_ok"] and t["test_ok"]: continue
            g = cat(t["diag"]); c[g, "seen"] += 1; ex.setdefault(g, t["diag"])
            nx = T.get((b, rd + 1))
            if not nx: continue
            c[g, "followed"] += 1
            c[g, "same"] += nx["draft"] == t["draft"]
            c[g, "newdiag"] += cat(nx["diag"]) != g
            c[g, "fixed"] += bool(nx["check_ok"] and nx["test_ok"])
            c[g, "nowchecks"] += bool(nx["check_ok"] and not t["check_ok"])
print("\ndiagnostic -> next round in same branch")
for g in sorted({g for g, _ in c}, key=lambda g: -c[g, "seen"]):
    print(f"  {g:22} seen={c[g,'seen']:4} followed={c[g,'followed']:4} identical={c[g,'same']:4} changed_diag={c[g,'newdiag']:4} now_typechecks={c[g,'nowchecks']:3} fixed={c[g,'fixed']:3}  e.g. {ex[g][:110]!r}")
eng = collections.Counter(m for r in allrs for k in TH for m in re.findall(r"\[(kv_\w+)\]", r[k]["route"]))
print("engine tags", dict(eng))
print("helper routes:", collections.Counter(r["think_default"]["route"].split("\n")[0][:90] for r in allrs))
print("think status vs external grade mismatch:", sum(1 for r in allrs for k in TH if r[k]["trace"] and (r[k]["trace"]["status"] == "PASS") != (r[k]["dev"] == "pass")))

print("\n######## per prompt: A auto, n notests, D default, E 8x2, M 4x4, S 16x1, R resample16 | P=strong w=dev-only x=testfail c=compile")
def code(g): return "P" if g["strong"] == "pass" else "w" if g["dev"] == "pass" else "c" if g["dev"] == "compile" else "x" if g["dev"] == "testfail" else "t"
r2m = {key(r): r for v in R2.values() for r in v}
for r in allrs:
    o = r2m[key(r)]
    r2best = any(o[k]["dev"] == "pass" for k in ("auto", "think_default", "think_max", "think_notests")) or any(x["dev"] == "pass" for x in o["resample"])
    best3 = any(r[k]["dev"] == "pass" for k in MODES) or pick(r, 16) is not None
    print(f"{r['bench']:6} {r['task']:18} {r['style']:6}", " ".join(code(r[k]) for k in MODES), code(r["resample"][-1]), f"R@{len(r['resample'])}", "| R2any", "Y" if r2best else "-", "R3any", "Y" if best3 else "-")
