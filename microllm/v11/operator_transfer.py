"""Restrict contrast to operator decisions. Run a locked, renamed pair of operator grids."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import subprocess
from time import monotonic

from test_comment_contrast import MODEL,OPS,without_doc,HEADER,OUT,checkpoint
from rule30_transfer import PRE
from grounding_grade import run_unique

ARMS=("greedy","contrast","operators","mentioned")
RING_EX=PRE.replace("rotl1","back").replace("rotr1","ahead")
WORDS=[0,1,2,3,1<<63,(1<<63)+1,2**64-1,0x5555555555555555,0x1717171717171717,
       0xf0f0f0f0f0f0f0f0,0x3820a460bd512743,0xf8ae05a334c9e217]


def ring(x,a,b):
    return sum(OPS[a]((x>>((i-1)%64))&1,OPS[b]((x>>i)&1,(x>>((i+1)%64))&1))<<i for i in range(64))


def fresh():
    for shape,a,b,d in product(["cell","ring"],OPS,OPS,OPS):
        t=['test "values" {']
        if shape=="cell":
            pre=HEADER
            sig="(x: u64, y: u64, z: u64) -> u64 {\n"
            expr=f"x {a} (y @ z)"
            for x,y,z in product([0,1],repeat=3):
                expected=OPS[a](x,OPS[b](y,z))
                t.append(f"    assert(apply_op({x}u64,{y}u64,{z}u64) == {expected}u64)")
        else:
            pre=RING_EX
            sig="(word: u64) -> u64 {\n"
            expr=f"back(word) {a} (word @ ahead(word))"
            for x in WORDS:
                t.append(f"    assert(apply_op({x}u64) == {ring(x,a,b)}u64)")
        example,target=expr.replace("@",d),expr.replace("@",b)
        p=(pre+f"/// Returns {example}.\npub fn example"+sig+f"    {example}\n}}\n\n"
           f"/// Returns {target}.\npub fn apply_op"+sig)
        yield dict(group=f"{shape}_"+("copy" if b==d else "switch"),name=a+b+d,prompt=p,
                   tests="\n".join(t+["}",""]),literal=f"    {target}\n}}")


def generate(r):
    p=r["prompt"]
    suffix="all" if "literal" in r else "operators"
    q=subprocess.run([OUT/"comment_contrast",checkpoint(MODEL),p,without_doc(p),suffix],
                     capture_output=True,check=True,timeout=90)
    frames=q.stdout.decode("utf-8","replace").split("\0")
    assert frames.pop()=="" and len(frames)==(4 if suffix=="all" else 2)
    r.update(zip(ARMS[-len(frames):],frames))
    return r


def main():
    start=monotonic()
    dev=json.loads((OUT/"contrast.json").read_text())
    transfer=list(fresh())
    new_prompts={r["prompt"] for r in transfer}
    assert len(new_prompts)==len(transfer)==54 and new_prompts.isdisjoint(r["prompt"] for r in dev)
    for name,suite in [("transfer",transfer),("development",dev)]:
        with ThreadPoolExecutor(8) as pool:
            rows=list(pool.map(generate,suite))
        print(f"{name} decoded in {monotonic()-start:.1f}s",flush=True)
        arms=ARMS+("literal",) if name=="transfer" else ARMS
        def key(r,arm):
            return r["prompt"]+r[arm],r["tests"]
        grades=run_unique(key(r,a) for r in rows for a in arms)
        for r in rows:
            for a in arms:
                label,log=grades[key(r,a)]
                assert label!="limit"
                if a+"_v" in r:
                    assert (label=="PASS")== (r[a+"_v"]=="PASS")
                r[a+"_v"],r[a+"_log"]=label,log
            if name=="transfer":
                assert r["literal_v"]=="PASS",r["literal_log"]
        (OUT/f"operators_{name}.json").write_text(json.dumps(rows,indent=2)+"\n")
        print(name,*arms,len(grades),"grades")
        for g in sorted({r["group"] for r in rows}):
            sub=[r for r in rows if r["group"]==g]
            print(g,len(sub),*[sum(r[a+"_v"]=="PASS" for r in sub) for a in arms],
                  "gained",[r["name"] for r in sub if r["greedy_v"]!="PASS" and r["operators_v"]=="PASS"],
                  "lost",[r["name"] for r in sub if r["greedy_v"]=="PASS" and r["operators_v"]!="PASS"],flush=True)


if __name__=="__main__":
    main()
