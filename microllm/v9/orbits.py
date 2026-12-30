from stats import OUT, table, write
from statistics import mean
from collections import defaultdict
import sys
root=sys.argv[1] if len(sys.argv)>1 else 'orbits'
arms=defaultdict(list)
for s in (31337,44321):
    xs=table(OUT/f"{root}_norm_{s}.csv")
    assert len(xs)==32*(4 if root=='cycles' else 9)
    hist=table(OUT/"latency/ABB.csv") if s==31337 else []
    for a in xs:
        mode=a["mode"];w=int(a["width"]);j=int(a["prompt"])
        if j<9 and mode!="median" and w==0 and hist and root=='orbits':
            key="categorical" if mode=="cat" else mode
            assert [a["hash"]]==[b["hash"] for b in hist if b["case"]=="memory" and b["mode"]==key and int(b["round"])==j]
        arms[mode,w].append(a)
def record(mode,w,subset,xx):
    q={k:[float(a[k]) for a in xx] for k in ("n","distinct","longest","maxcycle","periodic","stays","changes","repeat16")}
    return dict(mode=mode,width=w,subset=subset,trajectories=len(xx),constant128=sum(v>128 for v in q["longest"]),
          cycle128=sum(v>=128 for v in q["maxcycle"]),peak_run=int(max(q["longest"])),
          peak_cycle=int(max(q["maxcycle"])),periodic_share=sum(q["periodic"])/sum(q["n"]),
          stay_steps=int(sum(q["stays"])),changed=int(sum(q["changes"])),repeat16=mean(q["repeat16"]),
          alphabet=mean(q["distinct"]))
out=[]
for (mode,w),arm in sorted(arms.items()):
    for sub,f in (("all",lambda v:True),("extension",lambda v:int(v["prompt"])>=9)):
        r=record(mode,w,sub,[a for a in arm if f(a)])
        out.append(r)
        if sub=="all":
            print(mode,w,"constant>128",r['constant128'],"cycle>=128",r['cycle128'],"peak",r["peak_run"],r["peak_cycle"],
                  "exposure",round(r['periodic_share'],4),"repeat16",round(r["repeat16"],4))
write(OUT/f"{root}_rolls.csv",out)
