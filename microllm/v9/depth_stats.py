"""Validation or regression only. Ordered paired contrasts from the saved score tables."""
from stats import np, ids, pair, OUT, scores, emit, S
from study_stats import series
import sys

def vals(split,name,group='v85',pack='pack',n=16000):
    if name in ('local','live'):n=0
    seeds=(42,137) if group=='v85' or group.startswith('short') else (31337,44321)
    return series(str(S/f"graph_{name}_{n}_{pack}_{group}_{{seed}}.{split}.csv"),seeds)

def stats(split):
    assert split in ("val","test")
    x=ids(split);rows=[]
    get=lambda k:vals(split,k)
    main=get('all')
    def compare(a,base,other):rows.append(pair(a,x,base,other))
    for k in ('persist','guard','restart','wrong','wrong_guard'):
        compare(f"V85 pack to {k}",main["parent"],main[k])
    for k in ('cut','restart'):
        compare(f"V85 {k} to persist",main[k],main['persist'])
    for name in ('live','external','joint','both','swap','reverse'):
        compare(f"V85 {name} to all",get(name)["guard"],main["guard"])
    nested=series(str(S/f"ext_16000_live_{{seed}}.{split}.csv"))
    compare("V85 nested to all",nested["guard"],main["guard"])
    compare("V85 full to bare",main["guard"],vals(split,'all',pack='bare')['guard'])
    for obj in ('fixed','pilot','detached'):
        xx=vals(split,'all',f"short_{obj}")
        compare(f"joint {obj} to ordinary bare loss",xx['parent'],main['parent'])
        compare(f"ordinary to joint {obj}",main['guard'],xx['guard'])
    for law in ('norm','mean'):
        getter=lambda design,pack='bare':vals(split,design,law,pack,128000)
        graph=getter('all')
        for k in ('restart','persist','guard','wrong','wrong_guard'):
            compare(f"{law} to {k}",graph['parent'],graph[k])
        compare(f"{law} restart to persistent",graph['restart'],graph['persist'])
        for design in ('joint','live','external'):
            compare(f"{law} {design} to all",getter(design)['guard'],graph['guard'])
        compare(f"{law} pack to bare",getter("all","pack")["guard"],graph['guard'])
    emit(OUT/f"depth_{split}_paired.csv",rows)

if __name__=="__main__":stats(sys.argv[1])
