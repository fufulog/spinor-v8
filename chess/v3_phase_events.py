"""Counterfactual replays with an independent depth-18 search over each new candidate."""
import sys,random,concurrent.futures,contextlib,pathlib,statistics,collections,json
import v3_phase, chess
from v3_play import Depth,boot,openings,open_games
from v3_analyze import read_score,HERE
def work(item):
    folder,ix,c,r=item
    game=list(open_games(c['file']))[c['game']-1]
    t=c['turns'][c['event']]
    b=game.board()
    rng=random.Random(2*ix+int(c['white']))
    for m in list(game.mainline_moves())[:t['ply']-1]:
        if b.turn==c['white']:
            for _ in b.legal_moves:rng.random()
        b.push(m)
    assert b.fen()==r['fen']==t['fen']
    with contextlib.ExitStack() as stack:
        player=stack.enter_context(contextlib.closing(Depth(folder)))
        s=rng.getstate()
        assert player.choose(b,'astra3',rng).uci()==t['move']
        rng.setstate(s)
        m=player.choose(b,'phase3',rng)
        eng=boot(stack,'Stockfish',folder)
        result=read_score(eng,b,18,m)
        eng.quit()
    old=r['moves'][t['move']]['cp']
    return dict(game=c['game'],fen=b.fen(),actual=t['san'],cp=old,alternative=b.san(m),result=result,delta=result['cp']-old)
if __name__=='__main__':
    f=pathlib.Path(sys.argv[1])
    ev=HERE/'v3_evidence'
    data=[r for r in map(json.loads,open(ev/'archive.jsonl')) if r['player']=='astra3']
    prev={r['game']:r for r in map(json.loads,open(ev/'replay.jsonl')) if r['event']}
    starts=openings()
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(work,[(f,starts.index(c['opening']),c,prev[c['game']]) for c in data]))
    print('n, median CP change, W/D/L on CP, at or below -150',len(rows),statistics.median(r['delta'] for r in rows),
          collections.Counter((r['delta']>0)-(r['delta']<0) for r in rows),sum(r['result']['cp']<=-150 for r in rows))
    print([(r['game'],r['actual'],r['alternative'],r['cp'],r['result']['cp']) for r in rows])
    with open(sys.argv[2],'x') as out:
        for row in rows:print(json.dumps(row),file=out)
