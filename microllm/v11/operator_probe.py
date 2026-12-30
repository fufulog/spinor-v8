"""Measure the conditional probability of the first differing operator, with a fixed prefix."""
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product

from audit_grounding import score_one, checkpoint, OUT
from rule30_transfer import prompt, MODELS

OPS="|&^"


def score(job):
    model,shape,worked,requested,candidate=job
    p=prompt(shape,"code",worked,False)
    head,doc,sig=p.rsplit("\n",3)[:3]
    assert doc.startswith("/// Returns ") and doc.count("|")==1
    left=doc.removeprefix("/// Returns ").split("|")[0]
    context=head+"\n"+doc.replace("|",requested)+"\n"+sig+"\n    "+left
    bpb,n=score_one((checkpoint(model),context,candidate))
    assert n==1
    return dict(model=model,shape=shape,sibling=int(worked),requested=requested,
                candidate=candidate,bits=bpb,probability=2**-bpb)


def main():
    keys=list(product(MODELS,["cell","helpers"],[False,True],OPS,OPS))
    with ThreadPoolExecutor(8) as pool:
        rows=list(pool.map(score,keys))
    with (OUT/"operator.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print("model shape sibling requested  p(|)    p(&)    p(^)")
    for i in range(0,len(rows),3):
        r=rows[i]
        probs=[x["probability"] for x in rows[i:i+3]]
        assert sum(probs)<=1.000001
        print(r["model"],r["shape"],r["sibling"],r["requested"],*(f"{v:.5f}" for v in probs))


if __name__=='__main__':
    main()
