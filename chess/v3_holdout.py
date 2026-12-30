"""Repeat fixed-depth comparisons on 50 newly generated paired openings."""
import random,json,sys,time,pathlib,concurrent.futures,statistics
import chess,chess.engine
from v3_play import play,openings,match,SF
def main(folder,out,workers):
    out.mkdir(exist_ok=False)
    rng=random.Random(314159)
    seen=set(openings())
    pairs=['field3:astra3','field3:local3','field3:quiet3']
    t=time.perf_counter()
    fens=[]
    with chess.engine.SimpleEngine.popen_uci(SF) as eng, (out/'openings.txt').open('x') as log:
        eng.configure({'Threads':1,'Hash':64})
        while len(fens)<50:
            fen=match.opening(rng,eng)
            if fen not in seen:
                fens.append(fen);seen.add(fen)
                print(fen,file=log,flush=True)
        eng.quit()
    print('selected',len(fens),'in',time.perf_counter()-t,flush=True)
    with (out/'games.jsonl').open('x') as log, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results={k:[] for k in pairs}
        jobs=[(folder,pair,ix,fen,w) for ix,fen in enumerate(fens) for pair in pairs for w in (True,False)]
        for i,(r,g) in enumerate(pool.map(play,jobs),1):
            key=r['candidate']+':'+r['opponent']
            results[key].append(r['score'])
            with (out/(key.replace(':','_vs_')+'.pgn')).open('a') as pgn:print(g+'\n',file=pgn)
            print(json.dumps(r),file=log,flush=True)
            if i%30==0:print(round(time.perf_counter()-t,2),i,[(p,len(v),sum(v)) for p,v in results.items()],flush=True)
    for p,v in results.items():print(p,[v.count(x) for x in (1.,.5,0.)],sum(v))
if __name__=='__main__':main(pathlib.Path(sys.argv[1]).resolve(),pathlib.Path(sys.argv[2]),int(sys.argv[3]))
