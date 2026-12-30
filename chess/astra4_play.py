"""Paired games. Uses match.py openings, helium_match.py depth/tie and search settings.
Configs and traces are local. Both engines within each game share a CPU."""
import sys,os,random,math,statistics,json,subprocess,contextlib,time,argparse,threading,queue
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import chess,chess.engine,chess.pgn
import match,helium_match as hm,v3_play,v3_review
from astra4_build import D,H
E=H/'astra4_evidence'
MODES={'resp':31,'mid':32,'quiet':33,'bare':35,'merge':30,'one':47,'third':45,'fourth':46,'frozen':48,'live':40,'latent':41}
MODES.update({'energy':52,'emean':53,'octant':54,'omean':55})
FIXED=dict(hm.FIXED,**{m+'3':v for m,v in MODES.items()})
SEARCH={m+'-search':v for m,v in MODES.items()}
SEEDS=(11,23,37,43,59,67,79,97)
TRAINED={'tied3':(1,3),'tied4':(1,4),'dual3':(2,3),'dual4':(2,4)}
TRAINED.update({'dual5':(2,5),'dual6':(2,6),'dual32':(2,32),'tied32':(1,32)})
def has_weights(label):return label.removesuffix('-search') in TRAINED
FIXED.update({label:x[1] for label,x in TRAINED.items()})
cpus=queue.Queue()
class Depth:
    def __init__(self,cpu,label,ix):
        self.label=label
        binary=hm.HELIUM_DEPTH if label in hm.FIXED else D/'astra4_depth'
        if FIXED[label]>=50:binary=D/'astra4_power_depth'
        command=[str(binary)]
        if label in TRAINED:
            r,_=TRAINED[label];seed=SEEDS[ix%len(SEEDS)]
            command=[str(D/'astra4_weighted'),str(r),str(D/f'role{r}_s{seed}.dat')]
        self.p=subprocess.Popen(['taskset','-c',str(cpu),*command],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def close(self):
        self.p.stdin.close()
        assert self.p.wait(timeout=10)==0
    def choose(self,b,rng):
        self.p.stdin.write(f"{FIXED[self.label]} 3 {b.root().fen()};{' '.join(m.uci() for m in b.move_stack)}\n")
        self.p.stdin.flush()
        row=self.p.stdout.readline().split()
        if not row:raise ValueError('depth engine exited')
        sc=dict(zip(row[1::2],map(float,row[2::2])))
        legal=match.ordered(b)
        assert {m.uci() for m in legal}==sc.keys()
        return max((round(sc[m.uci()],11),rng.random(),m) for m in legal)[2]
def boot(stack,cpu,label,ix=0):
    if label in FIXED:return stack.enter_context(contextlib.closing(Depth(cpu,label,ix)))
    env=os.environ.copy()
    if label=='Stockfish':binary=hm.SF
    elif has_weights(label):
        binary=D/'astra4_weighted_bridge'
        r,n=TRAINED[label.removesuffix('-search')]
        env['ASTRA4_TABLES']=str(r)
        env['ASTRA4_REPLIES']=str(n)
        env['ASTRA4_WEIGHTS']=str(D/f'role{r}_s{SEEDS[ix%len(SEEDS)]}.dat')
    elif label in SEARCH:
        binary=D/('astra4_power_bridge' if SEARCH[label]>=50 else 'astra4_bridge')
        env['ASTRA4_MODE']=str(SEARCH[label])
    elif label in hm.SEARCH:binary=hm.HELIUM_SEARCH;env['HELIUM_MODE']=str(hm.SEARCH[label])
    else:raise ValueError(label)
    e=stack.enter_context(chess.engine.SimpleEngine.popen_uci(['taskset','-c',str(cpu),str(binary)],env=env))
    e.configure({'Threads':1,'Hash':64,'Skill Level':20,'UCI_LimitStrength':False})
    return e
def play(cpu,pair,ix,fen,white,seconds,nodes):
    a,b=pair.split(':');labels={white:a,not white:b}
    rng={c:random.Random(2*ix+c) for c in (True,False)}
    board=chess.Board(fen);start=board.ply();trace=[]
    with contextlib.ExitStack() as stack:
        engines={c:boot(stack,cpu,label,ix) for c,label in labels.items()}
        while not board.is_game_over(claim_draw=True) and board.ply()<200:
            p=engines[board.turn];label=labels[board.turn]
            now=time.perf_counter();stat={}
            if label in FIXED:mv=p.choose(board,rng[board.turn])
            else:
                limit=chess.engine.Limit(nodes=nodes) if nodes and label!='Stockfish' else chess.engine.Limit(time=seconds)
                result=p.play(board,limit,info=chess.engine.INFO_ALL)
                mv=result.move;stat={k:result.info.get(k) for k in ('depth','nodes','nps','time')}
            assert mv in board.legal_moves
            trace.append(dict(player=label,move=mv.uci(),elapsed=time.perf_counter()-now,**stat))
            board.push(mv)
        outcome=board.outcome(claim_draw=True);cp=None
        if outcome:
            winner=outcome.winner;how=outcome.termination.name
        else:
            judge=engines[not white] if b=='Stockfish' else boot(stack,cpu,'Stockfish')
            cp=judge.analyse(board,chess.engine.Limit(depth=14))['score'].white().score(mate_score=10000)
            if b!='Stockfish':judge.quit()
            winner=None if abs(cp)<300 else cp>0;how='ADJUDICATED'
        for e in engines.values():
            if not isinstance(e,Depth):e.quit()
    g=chess.pgn.Game.from_board(board)
    g.headers.update(Event='Astra V4 response',Round=str(ix+1),White=labels[True],Black=labels[False],
        Result='1/2-1/2' if winner is None else '1-0' if winner else '0-1',FEN=fen,SetUp='1',Termination=how)
    row=dict(candidate=a,opponent=b,opening=ix+1,fen=fen,white=white,cpu=cpu,model_seed=SEEDS[ix%8] if has_weights(a) or has_weights(b) else None,
        score=.5 if winner is None else float(winner==white),plies=board.ply()-start,
        termination=how,adjudication_cp=cp,trace=trace)
    return row,str(g)
def paired(job):
    pair,ix,fen,secs,nodes,out=job;cpu=cpus.get()
    try:
        games=[]
        for white in (True,False):
            path=out/f"{pair.replace(':','-')}_{ix:03d}_{int(white)}.json"
            if path.exists():
                row,game=json.loads(path.read_text())
                assert row['fen']==fen and row['white']==white
                if row.get('model_seed') is not None:assert row['model_seed']==SEEDS[ix%len(SEEDS)]
            else:
                row,game=play(cpu,pair,ix,fen,white,secs,nodes)
                tmp=path.with_suffix('.tmp')
                tmp.write_text(json.dumps((row,game)));tmp.replace(path)
            games.append((row,game))
        return games
    finally:cpus.put(cpu)
def play_all(a):
    out=E/a.out
    out.mkdir(parents=True,exist_ok=True)
    pars=dict(time=a.time,nodes=a.nodes,pairs=a.pairs,openings=a.openings,threads=1,hash=64,skill=20,limit=False)
    if any(has_weights(label) for pair in a.pairs for label in pair.split(':')):pars['seeds']=list(SEEDS)
    config=out/'params.json'
    if config.exists():
        prior=json.loads(config.read_text())
        if 'seeds' in pars and 'seeds' not in prior:
            prior['seeds']=list((101,113,127,137,149,163,173,193) if a.out=='replication' else (11,23,37,43,59,67,79,97))
        assert prior==pars
    else:config.write_text(json.dumps(pars,indent=2)+'\n')
    if a.openings=='legacy':starts=v3_play.openings()
    elif a.openings=='fresh':starts=(H/'v3_evidence'/'holdout'/'openings.txt').read_text().splitlines()
    else:starts=Path(a.openings).read_text().splitlines()
    assert all('Stockfish' not in p or (a.time==1.0 and a.nodes==0)for p in a.pairs)
    (out/'openings.txt').write_text('\n'.join(starts)+'\n')
    cache=D/('games_'+a.out);cache.mkdir(parents=True,exist_ok=True)
    ids=[int(x) for x in a.cpus.split(',')]
    assert len(set(ids))==len(ids) and set(ids)<=os.sched_getaffinity(0)
    for cpu in ids:cpus.put(cpu)
    jobs=[(p,i,f,a.time,a.nodes,cache) for i,f in enumerate(starts) for p in a.pairs]
    t=time.perf_counter()
    with ThreadPoolExecutor(len(ids)) as pool,contextlib.ExitStack() as stack:
        log=stack.enter_context((out/'games.jsonl').open('w'))
        pg={p:stack.enter_context((out/(p.replace(':','_vs_')+'.pgn')).open('w')) for p in a.pairs}
        todo=[pool.submit(paired,j)for j in jobs]
        for task in as_completed(todo):
            for row,g in task.result():
                p=row['candidate']+':'+row['opponent']
                print(json.dumps(row),file=log,flush=True)
                print(g+'\n',file=pg[p],flush=True)
                print(round(time.perf_counter()-t,2),p,row['opening'],row['white'],row['score'],row['plies'],row['termination'],flush=True)
    res=v3_review.summarize(out)
    (out/'summary.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out');parser.add_argument('pairs',nargs='+')
    parser.add_argument('--openings',default='legacy')
    parser.add_argument('--time',type=float,default=1.)
    parser.add_argument('--nodes',type=int,default=0)
    parser.add_argument('--cpus',default='0,1,2,3,4,5,6,7,8,9')
    play_all(parser.parse_args())
