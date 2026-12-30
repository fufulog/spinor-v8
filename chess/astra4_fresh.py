"""Independent game IDs and depth-9 targets. In each stream keep whole games.
Use 100 new games per noise condition. No labels from this file enter training."""
import random,sys,pathlib,json,concurrent.futures,itertools
import chess,chess.engine
H=pathlib.Path(__file__).resolve().parent
E=H/'astra4_evidence'
def worker(k):
    rows=[]
    with chess.engine.SimpleEngine.popen_uci(['taskset','-c',str(10+k),str(H/'sf/src/stockfish')]) as engine:
        engine.configure({'Threads':1,'Hash':16})
        for g in range(50):
            seed=892000+100*k+g
            noise=0.15 if g%2 else 0.
            rng=random.Random(seed)
            b=chess.Board();game=object()
            for _ in range(rng.randint(2,8)):
                opts=list(b.legal_moves)
                if not opts:break
                b.push(rng.choice(opts))
            while not b.is_game_over() and b.ply()<160:
                result=engine.analyse(b,chess.engine.Limit(depth=9),game=game)
                score=result['score'].pov(b.turn).score(mate_score=3000)
                best=result['pv'][0]
                if b.ply()>=8 and rng.random()<.5:
                    rows.append((seed,noise,b.fen(),max(-3000,min(3000,score)),best.uci()))
                b.push(best if rng.random()>noise else rng.choice(list(b.legal_moves)))
            if g%10==9:print(k,g+1,len(rows),flush=True)
        engine.quit()
    return rows
if __name__=='__main__':
    target=E/'fresh.tsv'
    if target.exists():raise FileExistsError(target)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        rows=list(itertools.chain.from_iterable(pool.map(worker,range(4))))
    with target.open('x') as f:
        for r in rows:print(*r,sep='\t',file=f)
    print(len(rows),'rows from',len(set(r[0] for r in rows)),'games')
