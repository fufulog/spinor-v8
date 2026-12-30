"""Find the first sustained drop in each archived PGN. All cp from our player's side."""
import argparse, concurrent.futures, json, pathlib, statistics, time
import chess, chess.pgn, chess.engine

HERE = pathlib.Path(__file__).resolve().parent
SF = str(HERE/'sf/src/stockfish')

def open_games(path):
    with open(path) as file:
        for game in iter(lambda:chess.pgn.read_game(file),None):
            assert not game.errors
            yield game

def read_score(eng, b, depth, forced=None):
    out = eng.analyse(b,chess.engine.Limit(depth=depth),root_moves=[forced] if forced else None)
    sc=out['score'].pov(b.turn)
    pv=out.get('pv',[])
    return dict(cp=sc.score(mate_score=10000),mate=sc.mate(),line=b.variation_san(pv[:12]),moves=[m.uci() for m in pv[:16]],nodes=out['nodes'])

def measure(eng,b,m,depth):
    main=read_score(eng,b,depth)
    actual=main if main['moves'][0]==m.uci() else read_score(eng,b,depth,m)
    return dict(depth=depth,best=main,actual=actual,loss=main['cp']-actual['cp'])

def task(args):
    file,ix,g,deep=args
    b=g.board()
    us=g.headers['White']!='Stockfish'
    label=g.headers['White' if us else 'Black']
    r=dict(file=file,game=ix,white=us,player=label,opening=b.fen(),survival=len(list(g.mainline_moves())),turns=[])
    eng=chess.engine.SimpleEngine.popen_uci(SF)
    try:
        eng.configure({'Threads':1,'Hash':64})
        for j,m in enumerate(g.mainline_moves()):
            if b.turn==us:
                t=dict(fen=b.fen(),ply=j+1,san=b.fullmove_number.__str__()+('.' if us else '...')+b.san(m),move=m.uci())
                t.update(measure(eng,b,m,12))
                r['turns'].append(t)
            b.push(m)
        r['mate']=b.is_checkmate()
        ts=r['turns']
        idx=next((i for i,t in enumerate(ts) if t['actual']['cp']<=-150 and all(x['actual']['cp']<=-100 for x in ts[i+1:i+3])),len(ts)-1)
        r['event']=idx
        if deep:
            for i in range(max(0,idx-1),min(idx+2,len(ts))):
                t=ts[i]
                eng.configure({'Clear Hash':None})
                t['deep']=measure(eng,chess.Board(t['fen']),chess.Move.from_uci(t['move']),deep)
    finally: eng.quit()
    return r

def main():
    p=argparse.ArgumentParser()
    p.add_argument('output',type=pathlib.Path)
    p.add_argument('files',nargs='+')
    p.add_argument('--workers',default=12,type=int)
    p.add_argument('--deep',default=16,type=int)
    args=p.parse_args()
    jobs=[]
    for file in args.files:
        for i,g in enumerate(open_games(file),1): jobs.append((file,i,g,args.deep))
    start=time.perf_counter()
    with open(args.output,'x') as dest, concurrent.futures.ThreadPoolExecutor(max_workers=min(14,args.workers)) as pool:
        for r in pool.map(task,jobs):
            print(json.dumps(r),file=dest,flush=True)
            t=r['turns'][r['event']]
            v=t.get('deep',t)
            print(r['player'],r['game'],t['san'],v['best']['cp'],v['actual']['cp'],v['best']['line'][:40],' / ',v['actual']['line'][:60],flush=True)
    print(f"{len(jobs)} games in {time.perf_counter()-start:.1f}s")
if __name__=='__main__':main()
