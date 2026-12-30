"""Separate the effects of a related example and literal code notation on Rule 30."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from collections import Counter
import json

from audit_grounding import HEADER, OUT, TARGETS
from eve_replay import generate, MODELS, read_draws, EVIDENCE
from ground_controls import rule_value, change
from grounding_grade import run_unique

DATA=read_draws(EVIDENCE/"draws.json.gz")
CORE=next(c for c in TARGETS if c["name"]=="rule30_step")
REF=DATA["r30_helpers"]["prompt"]
PRE=REF[:REF.rindex("///")]
CELL=DATA["r30cell"]["prompt"].splitlines(keepends=True)[-1]
RING=CORE["sig_named"]
SHAPES=("cell","helpers","inline")
STYLES=("words","code")


def prompt(shape,style,demo,edit):
    op="&" if edit else "|"
    token="and" if edit else "or"
    if shape=="cell":
        pre,sig=HEADER,CELL
        literal=f"l ^ (c {op} r)"
        words=f"l xor (c {token} r)"
        body="    l ^ (c ^ r)\n}\n"
        template="l ^ (c ^ r)"
    elif shape=="helpers":
        pre,sig=PRE,RING
        literal=f"rotl1(cells) ^ (cells {op} rotr1(cells))"
        words=f"rotl1(cells) xor (cells {token} rotr1(cells))"
        template="rotl1(cells) ^ (cells ^ rotr1(cells))"
        body="    "+template+"\n}\n"
    else:
        pre,sig=HEADER,RING
        literal=CORE['form'].removeprefix("/// Computes ").removesuffix(".\n").replace("cells | right",f"cells {op} right")
        words=f"left = rotate left by one bit; right = rotate right by one bit; left xor (cells {token} right)"
        template=literal.replace(f"cells {op} right","cells ^ right")
        body=CORE["body"].replace("cells | right","cells ^ right")
    verb="Computes" if shape=="inline" else "Returns"
    if demo:
        pre+=f"/// {verb} {template}.\n"+sig.replace("rule30_", "rule150_")+body+"\n"
    return pre+f"/// {verb} {literal if style=='code' else words}.\n"+sig


def tests(shape,edit):
    checks=['test "all_cases" {']
    if shape=="cell":
        for l,c,r in product([0,1],repeat=3):
            y=l^((c&r) if edit else (c|r))
            checks.append(f"    assert(rule30_cell({l}u64,{c}u64,{r}u64)=={y}u64)")
    else:
        # All ones, all zeros, wraparound, adjacent ones, alternating and mixed patterns.
        xs=[0,(1<<64)-1,1,2,3,1<<63,(1<<63)+1,0x5555555555555555,
            0xf0f0f0f0f0f0f0f0,0x1717171717171717,0x3820a460bd512743,0xf8ae05a334c9e217]
        for x in xs:
            checks.append(f"    assert(rule30_step({x}u64)=={rule_value(x,edit)}u64)")
    return "\n".join(checks+["}",""])


def main():
    gold=[]
    for shape,alt in product(SHAPES,[False,True]):
        src=prompt(shape,"code",True,alt)
        if shape=="inline":
            src+=change("rule30_step",CORE["body"]) if alt else CORE["body"]
        else:
            src+="    "+src.splitlines()[-2].removeprefix("/// Returns ").removesuffix(".")+"\n}"
        gold.append(((src,tests(shape,alt)),(src,tests(shape,not alt))))
    checks=run_unique(j for pair in gold for j in pair)
    assert all(checks[a][0]=="PASS" and checks[b][0]=="wrong" for a,b in gold),checks
    def predict(job):
        m,shape,style,demo,edit=job
        p=prompt(shape,style,demo,edit)
        return dict(model=m,shape=shape,style=style,demo=demo,edit=edit,prompt=p,
                    out=generate(m,p,draws=1,penalty=1.)[0])
    with ThreadPoolExecutor(8) as pool:
        rows=list(pool.map(predict,product(MODELS,SHAPES,STYLES,[False,True],[False,True])))
    def key(r):
        return r["prompt"]+r["out"],tests(r["shape"],r["edit"])
    verdicts=run_unique(key(r) for r in rows)
    for r in rows:
        r["verdict"],r["log"]=verdicts[key(r)]
        assert r["verdict"]!="limit"
    (OUT/"rule30_transfer.json").write_text(json.dumps(rows,indent=2)+"\n")
    for m in MODELS:
        sub=[r for r in rows if r["model"]==m]
        print(m,dict(Counter(r['verdict'] for r in sub)))
        for r in sub:
            if r['verdict']=="PASS":
                print(r['shape'],r['style'],'sibling' if r['demo'] else 'solo',
                      'alternate' if r['edit'] else 'Rule 30',repr(r['out']))


if __name__=='__main__':
    main()
