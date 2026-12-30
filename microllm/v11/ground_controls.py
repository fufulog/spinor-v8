"""Pair original and changed specifications, with executable, discriminating witnesses."""
from concurrent.futures import ThreadPoolExecutor
import json
from itertools import product
from audit_grounding import HEADER, TARGETS, OUT
from eve_replay import generate, MODELS
from grounding_grade import run_unique

# Each edit changes one character of the original formula.
EDIT = {
    "lerp_f32": (" + t * b"," - t * b"),
    "cayley_cos": (") / (",") * ("),
    "cayley_sinh": (" - t2"," + t2"),
    "spinor_energy": ("xs[i] * xs[i]","xs[i] + xs[i]"),
    "split_norm_sq": (" - c * c"," + c * c"),
    "rule30_step": ("cells | right","cells & right")
}
MATH = {
    "lerp_f32": "y = (1 - t)a + tb",
    "cayley_cos": "y = (1 - t^2) / (1 + t^2)",
    "cayley_sinh": "y = 2t / (1 - t^2)",
    "spinor_energy": "y = sum_i (xs[i])^2",
    "split_norm_sq": "y = a^2 + b^2 - c^2 - d^2",
    "rule30_step": "y = ROTL64(cells, 1) XOR (cells OR ROTR64(cells, 1))"
}
VARIANTS = ("named","english","math","formula","edited")


def change(name, text):
    before,after=EDIT[name]
    assert text.count(before)==1 and sum(a!=b for a,b in zip(before,after))==1
    return text.replace(before,after)


def recipe(case, variant):
    name=case['name']
    docs={"named":"","english":case["eng"],"math":"/// Returns "+MATH[name]+".\n",
          "formula":case["form"],"edited":change(name,case["form"])}
    return HEADER+docs[variant]+case['sig_named']


def rule_value(x, changed):
    # Per-cell reference is independent of the word rotations in the prompt.
    acc=0
    for i in range(64):
        l,c,r=[(x>>((i+k)%64))&1 for k in (-1,0,1)]
        acc|=(l ^ ((c & r) if changed else (c | r))) << i
    return acc


def f32(x):
    return f"{float(x):.8f}f32"


def witnesses(task, changed=False):
    """Choose input points that distinguish each pair, with no poles or large cancellation."""
    code=['test "witnesses" {']
    if task=="rule30_step":
        for x in (0,1,2,3,1<<63,(1<<64)-1,0x5555555555555555,0xd01abadd9c15e1fe):
            code.append(f"    assert(rule30_step({x}u64) == {rule_value(x,changed)}u64)")
        return "\n".join(code+["}",""])
    if task=="lerp_f32":
        rows=[((a,b,t), (1-t)*a+(-1 if changed else 1)*t*b)
              for a,b,t in ((2,10,0),(2,10,.25),(-5,2,1),(-1,-4,.5),(3,4,1.25))]
    elif task=="cayley_cos":
        rows=[((t,), (1-t*t)*(1+t*t) if changed else (1-t*t)/(1+t*t)) for t in (0,-.25,.5,.75,-1.5)]
    elif task=="cayley_sinh":
        rows=[((t,), 2*t/(1+t*t) if changed else 2*t/(1-t*t)) for t in (0,-.25,.5,.75,-.875)]
    elif task=="spinor_energy":
        rows=[(xs, sum((x+x if changed else x*x) for x in xs)) for xs in ([],[3,4],[-1,.5,1.5],[.25],[-3,-2])]
    elif task=="split_norm_sq":
        rows=[((a,b,c,d), a*a+b*b+(1 if changed else -1)*c*c-d*d)
              for a,b,c,d in ((3,4,2,1),(1,0,1,0),(-1,-2,-3,4),(.5,-.25,1,2),(1,3,-.5,0))]
    else:
        raise ValueError(task)
    for i,(xs,y) in enumerate(rows):
        args=", ".join(map(f32,xs))
        if task=="spinor_energy":
            val=f"[{args}]" if xs else "Vec.with_capacity(1u64)"
            code.append(f"    let xs{i}: Vec<f32> = {val}")
            args=f"xs{i}.view_of()"
        code.append(f"    let y{i} = {task}({args})")
        code.append(f"    assert(y{i} > {f32(y-.0001)} && y{i} < {f32(y+.0001)})")
    return "\n".join(code+["}",""])


def verify_witnesses():
    jobs={}
    for c,edit,target in product(TARGETS,(False,True),(False,True)):
        name=c["name"]
        src=HEADER+c["sig_named"]+(change(name,c["body"]) if edit else c["body"])
        jobs[name,edit,target]=src,witnesses(name,target)
    grades=run_unique(jobs.values())
    for (name,edit,target),job in jobs.items():
        label,log=grades[job]
        if label!=("PASS" if edit==target else "wrong"):
            raise RuntimeError((name,edit,target,label,log))
    print("All 24 positive and cross-negative controls behaved as expected.",flush=True)


def main():
    verify_witnesses()
    def one(job):
        model,c,variant=job
        name=c["name"]
        p=recipe(c,variant)
        out=generate(model,p,1,1.0)[0]
        gold=change(name,c['body']) if variant=="edited" else c['body']
        return dict(model=model,task=name,variant=variant,prompt=p,out=out,verbatim=out==gold.rstrip('\n'))
    with ThreadPoolExecutor(8) as pool:
        rows=list(pool.map(one,product(MODELS,TARGETS,VARIANTS)))
    def key(r,target):
        return r["prompt"]+r["out"],witnesses(r['task'],target)
    grades=run_unique(key(r,t) for r in rows for t in (False,True))
    for r in rows:
        for t,label in [(False,"standard"),(True,"alternate")]:
            r[label],r[label+"_log"]=grades[key(r,t)]
        assert not (r["standard"]=="PASS" and r["alternate"]=="PASS")
        r["passed"]=r["alternate" if r["variant"]=="edited" else "standard"]=="PASS"
    (OUT/"controls.json").write_text(json.dumps(rows,indent=2)+"\n")
    for model,v in product(MODELS,VARIANTS):
        sub=[r for r in rows if r['variant']==v and r['model']==model]
        print(model,v,sum(r['verbatim'] for r in sub),"exact",sum(r["passed"] for r in sub),
              "pass, failing",[r["task"] for r in sub if not r["passed"]])


if __name__=="__main__":
    main()
