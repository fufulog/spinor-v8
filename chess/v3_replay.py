"""Counterfactual test at previously identified v2 errors. No play uses these labels."""
from v3_play import Depth,boot,openings,open_games
from v3_analyze import read_score
import chess, pathlib, contextlib, random, json, argparse, sys
def run(folder,out):
    cases=[json.loads(l) for l in open('v3_evidence/archive.jsonl') if l.strip()]
    starts=openings()
    with contextlib.ExitStack() as stack, out.open('x') as log:
        player=stack.enter_context(contextlib.closing(Depth(folder)))
        sf=boot(stack,'Stockfish',folder)
        for g in cases:
            if g['player']!='astra3':continue
            ix=starts.index(g['opening'])
            game=list(open_games(g['file']))[g['game']-1]
            ts=g['turns']
            first=g['event']
            # Also look at the worst later drop while the initial score exceeded -350cp.
            last=max((j for j,t in enumerate(ts) if t['best']['cp']>-350),key=lambda j:ts[j]['loss'])
            for j in sorted(set((first,last))):
                b=game.board()
                rng=random.Random(2*ix+int(g['white']))
                for m in list(game.mainline_moves())[:ts[j]['ply']-1]:
                    if b.turn==g['white']:
                        for _ in b.legal_moves:rng.random()
                    b.push(m)
                assert b.fen()==ts[j]['fen']
                pred={}
                scores={}
                for label in ('astra3','field3','local3'):
                    r=random.Random()
                    r.setstate(rng.getstate())
                    mv=player.choose(b,label,r)
                    pred[label]=mv.uci()
                    if mv.uci() not in scores:
                        sf.configure({'Clear Hash':None})
                        scores[mv.uci()]=read_score(sf,b,18,mv)
                assert pred['astra3']==ts[j]['move']
                sf.configure({'Clear Hash':None})
                best=read_score(sf,b,18)
                row=dict(game=g['game'],event=j==first,worst=j==last,fen=b.fen(),ply=ts[j]['ply'],san=ts[j]['san'],pred=pred,moves=scores,best=best)
                print(json.dumps(row),file=log,flush=True)
                print(g['game'],ts[j]['san'],pred,{k:v['cp'] for k,v in scores.items()},best['cp'],flush=True)
        sf.quit()
if __name__=='__main__':run(pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]))
