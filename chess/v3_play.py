"""Paired games on the exact archived openings. Each player is independent."""
import argparse,concurrent.futures,contextlib,os,pathlib,statistics,subprocess,time,random,json
import chess,chess.pgn,chess.engine
from v3_analyze import open_games,SF,HERE
import match

FIXED={'mat3':0,'astra3':1,'field3':2,'local3':3,'quiet3':4}
SEARCH={'material-search':0,'astra-search':1,'field-search':2,'local-search':3,'quiet-search':4}

def openings():
    # Recover the original order associated with match.py's random seeds.
    remaining={g.headers['FEN'] for g in open_games(HERE/'games/astra3.pgn')}
    assert len(remaining)==10
    rng=random.Random(42)
    result=[]
    for _ in range(10000):
        b=chess.Board()
        for __ in range(rng.randint(6,10)):b.push(rng.choice(list(b.legal_moves)))
        if b.fen() in remaining:
            result.append(b.fen());remaining.remove(b.fen())
            if not remaining:return result
    raise ValueError('opening seed mismatch')
class Depth:
    def __init__(self,folder):
        self.p=subprocess.Popen([str(folder/'v3_depth')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def close(self):
        self.p.stdin.close()
        assert self.p.wait()==0
    def query(self,b,mode,depth):
        self.p.stdin.write(f"{mode} {depth} {b.root().fen()};{' '.join(m.uci() for m in b.move_stack)}\n")
        self.p.stdin.flush()
        t=self.p.stdout.readline().split()
        if not t:raise RuntimeError('no field result')
        return list(map(float,t[:7])),dict(zip(t[7::2],map(float,t[8::2])))
    def choose(self,b,label,rng):
        base,scores=self.query(b,FIXED[label],3)
        legal=match.ordered(b)
        assert {m.uci() for m in legal}==scores.keys()
        return max((round(scores[m.uci()],11),rng.random(),m) for m in legal)[2]

def boot(stack,label,folder):
    if label in FIXED:return stack.enter_context(contextlib.closing(Depth(folder)))
    if label=='Stockfish':
        e=stack.enter_context(chess.engine.SimpleEngine.popen_uci(SF))
    else:
        e=stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(folder/'v3_search'),env=dict(os.environ,ASTRA_FIELD=str(SEARCH[label]))))
    e.configure({'Threads':1,'Hash':64,'Skill Level':20,'UCI_LimitStrength':False})
    return e
def play(job):
    folder,pair,ix,fen,white=job
    candidate,opponent=pair.split(':')
    labels={white:candidate,not white:opponent}
    rng={c:random.Random(2*ix+c) for c in (True,False)}
    b=chess.Board(fen);start=b.ply(); trace=[]
    with contextlib.ExitStack() as stack:
        players={c:boot(stack,name,folder) for c,name in labels.items()}
        while not b.is_game_over(claim_draw=True) and b.ply()<200:
            e=players[b.turn];label=labels[b.turn];now=time.perf_counter()
            if label in FIXED:
                move=e.choose(b,label,rng[b.turn])
                stats={}
            else:
                result=e.play(b,chess.engine.Limit(time=1.0),info=chess.engine.INFO_ALL)
                move=result.move
                stats={k:result.info.get(k) for k in ('depth','nodes','nps','time')}
            assert move in b.legal_moves
            trace.append(dict(move=move.uci(),player=label,elapsed=time.perf_counter()-now,**stats))
            b.push(move)
        outcome=b.outcome(claim_draw=True);cp=None
        if outcome:
            winner=outcome.winner;how=outcome.termination.name
        else:
            eng=players[not white] if opponent=='Stockfish' else boot(stack,'Stockfish',folder)
            cp=eng.analyse(b,chess.engine.Limit(depth=14))['score'].white().score(mate_score=10000)
            winner=None if abs(cp)<300 else (cp>0);how='ADJUDICATED'
        for e in players.values():
            if not isinstance(e,Depth):e.quit()
        if cp is not None and opponent!='Stockfish':eng.quit()
    res=.5 if winner is None else float(winner==white)
    g=chess.pgn.Game.from_board(b)
    g.headers.update(Event='Astra v3 paired games',Round=str(ix+1),White=labels[True],Black=labels[False],Result='1/2-1/2' if winner is None else '1-0' if winner else '0-1',FEN=fen,SetUp='1',Termination=how)
    row=dict(candidate=candidate,opponent=opponent,opening=ix+1,fen=fen,white=white,score=res,plies=b.ply()-start,termination=how,adjudication_cp=cp,trace=trace)
    return row,str(g)
def validate(folder):
    starts=openings()
    with contextlib.closing(Depth(folder)) as player:
        for label in ('mat3','astra3'):
            n=ok=top=0
            for g in open_games(HERE/'games'/f'{label}.pgn'):
                b=g.board();ix=starts.index(b.fen());us=g.headers['White']==label
                rng=random.Random(2*ix+us)
                for move in g.mainline_moves():
                    if b.turn==us:
                        _,scores=player.query(b,FIXED[label],3)
                        pred=max((round(scores[m.uci()],11),rng.random(),m) for m in match.ordered(b))[2]
                        n+=1;ok+=move==pred;top+=max(scores.values())-scores[move.uci()]<1.e-9
                    b.push(move)
            print('archived',label,n,'moves, exact',ok,'in optimal set',top,flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=pathlib.Path)
    p.add_argument('out',type=pathlib.Path,nargs='?')
    p.add_argument('pairs',nargs='*')
    p.add_argument('--workers',type=int,default=12)
    args=p.parse_args()
    if not args.pairs:return validate(args.folder.resolve())
    args.out.mkdir(parents=True,exist_ok=False)
    fens=openings()
    jobs=[(args.folder.resolve(),pair,i,fen,w) for i,fen in enumerate(fens) for w in (True,False) for pair in args.pairs]
    results={k:[] for k in args.pairs}
    start=time.perf_counter()
    with contextlib.ExitStack() as stack:
        log=stack.enter_context((args.out/'games.jsonl').open('x'))
        pgn={k:stack.enter_context((args.out/(k.replace(':','_vs_')+'.pgn')).open('x')) for k in args.pairs}
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers,14)) as pool:
            fs=[pool.submit(play,j) for j in jobs]
            for f in concurrent.futures.as_completed(fs):
                row,g=f.result()
                key=row['candidate']+':'+row['opponent']
                print(json.dumps(row),file=log,flush=True)
                print(g+'\n',file=pgn[key],flush=True)
                results[key].append(row)
                print(f"{time.perf_counter()-start:.1f}s",key,row['opening'],'W' if row['white'] else 'B',row['score'],row['plies'],row['termination'],flush=True)
    for k,rr in results.items():
        wdl=[sum(r['score']==s for r in rr) for s in (1,.5,0)]
        print(k,wdl,sum(r['score'] for r in rr),statistics.median(r['plies'] for r in rr),max(r['plies'] for r in rr))
if __name__=='__main__':main()
