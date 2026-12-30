"""A small, data-fitted copy/edit decision for single-slot Blood examples.

No expected body, precomputed edit position, tags or test metadata at prediction
time. The explicit parser is narrow by design. The gate can decline a prompt.
"""
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

from runner import memory

TOKEN=re.compile(r"[a-zA-Z0-9_]+")


def terms(line):
    return TOKEN.findall(line.lower())


@dataclass(frozen=True)
class Observation:
    draft: str
    position: int
    old: str
    other: str
    relation: int
    query: tuple

    def features(self):
        # Orthogonal local binding and signed global word evidence. No label
        # is assigned to a novel alias. The identity of the last shared
        # heading term is compared within the current prompt only.
        f={}
        if self.relation:
            f["relation"]=float(self.relation)
        for word in self.query:
            f[self.other+word]=1.
            f[self.old+word]=-1.
        return f

    def choose(self,edit):
        j=self.position
        if not edit:
            return self.draft
        return self.draft[:j]+self.other+self.draft[j+1:]


def observe(prompt):
    docs=[s[4:] for s in prompt.splitlines() if s.startswith("/// ")]
    if len(docs)!=3 or not prompt.startswith("namespace sandbox\n\n/// "):
        raise ValueError("expected a heading and two local instructions")
    if not prompt.endswith("{\n") or len(prompt)>1024:
        raise ValueError("not a bounded function-completion prompt")
    declarations=re.findall(r"(?m)^pub fn [a-zA-Z_]\w*(\([^\n]*\) -> \w+ \{)$",prompt)
    if len(declarations)!=2 or declarations[0]!=declarations[1]:
        raise ValueError("the functions must share the same typed arguments and return type")
    draft,position,old,other=memory(prompt)
    heading=set(terms(docs[0]))
    demo=terms(docs[1])
    query=terms(docs[2])
    def shared(words):
        return next((s for s in reversed(words) if s in heading),None)
    d,q=shared(demo),shared(query)
    rel=(1 if d==q else -1) if d and q else 0
    return Observation(draft,position,old,other,rel,tuple(dict.fromkeys(query)))


def sigmoid(z):
    if z>=0:
        return 1./(1.+math.exp(-z))
    e=math.exp(z)
    return e/(1.+e)


def fit(examples, l1=.5, l2=.25):
    """Cyclic coordinate minimization of regularized binary log loss.

    A target may supply the unchanged body or replace the one legal operator.
    Model columns are indexed by the exact training tokens, without hashing.
    """
    cols=defaultdict(list)
    y=[]
    for prompt,body in examples:
        obs=observe(prompt)
        gold=body.rstrip("\n")
        kind=int(gold!=obs.draft)
        if gold!=obs.choose(kind):
            raise ValueError("training answer lies outside the exposed support")
        for k,v in obs.features().items():
            cols[k].append((len(y),v))
        y.append(kind)
    if not y or min(y)==max(y):
        raise ValueError("fit requires both positive and negative edits")
    logits=[0.]*len(y)
    weights={k:0. for k in cols}
    # Minimize each coordinate with a safeguarded Newton update. Convex
    # 1-D subproblems allow the absolute penalty to give exact zeros.
    for epoch in range(256):
        largest=0.
        for k,xy in cols.items():
            prev=weights[k]
            target=sum(x*y[i] for i,x in xy)
            grad0=sum(x*sigmoid(logits[i]-x*prev) for i,x in xy)-target
            if abs(grad0)<=l1:
                new=0.
            else:
                direction=1. if grad0<0 else -1.
                new=0.
                for _ in range(30):
                    g=l2*new-target+direction*l1
                    h=l2
                    for i,x in xy:
                        p=sigmoid(logits[i]+x*(new-prev))
                        g+=x*p
                        h+=x*x*p*(1-p)
                    if abs(g)<1e-9:
                        break
                    new-=g/h
            diff=new-prev
            if diff:
                weights[k]=new
                for i,x in xy:
                    logits[i]+=x*diff
                largest=max(largest,abs(diff))
        if largest<1e-7:
            break
    else:
        raise RuntimeError("sparse logistic fit failed to converge")
    return {k:round(v,7) for k,v in sorted(weights.items()) if abs(v)>1e-6}


def margin(obs,model,mode="learned"):
    if mode=="relations":
        return obs.relation*model.get("relation",0.)
    if mode=="lexical":
        return sum(model.get(obs.other+t,0.)-model.get(obs.old+t,0.) for t in obs.query)
    if mode=="rule":
        return 1. if obs.relation<0 else -1.
    if mode=="learned":
        return margin(obs,model,"relations")+margin(obs,model,"lexical")
    raise ValueError(mode)


def prediction(prompt,model,mode="learned",parent_delta=0.):
    obs=observe(prompt)
    z=margin(obs,model,mode)+parent_delta
    return obs.choose(z>0.),z
