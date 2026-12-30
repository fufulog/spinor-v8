from argparse import ArgumentParser
from collections import Counter
import json
from assess import load, write
from cases import OUT
from execution import grade_arms


def report(rows,results):
    for name,labels in results.items():
        fields=[]
        for channel in ("binding","description"):
            items=[r for r in rows if r["channel"]==channel]
            for changed in (False,True):
                fields.append(sum(labels[r["key"]]=="PASS" for r in items if r["changed"]==changed))
        print(name,"binding and description stay/change",*fields,dict(Counter(labels.values())),flush=True)


def main():
    args=ArgumentParser()
    args.add_argument("split")
    args.add_argument("names",nargs="+")
    args.add_argument("-j",type=int,default=5)
    cfg=args.parse_args()
    rows=load(cfg.split)
    for name in cfg.names:
        outputs=json.loads((OUT/"eval"/f"{cfg.split}-{name}.json").read_text())["answers"]
        streams={a:{k:v[a] for k,v in outputs.items()} for a in ("greedy","absent")}
        results=grade_arms(rows,streams,cfg.j)
        print(name,flush=True)
        report(rows,results)
        write(OUT/"eval"/f"{cfg.split}-{name}-labels.json",results)


if __name__=="__main__":
    main()
