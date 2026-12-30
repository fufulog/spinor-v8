"""Verify saved games against their move logs, report paired scores and archive events."""
import chess, chess.pgn
import sys,json,csv,random,math,statistics as s,collections as c,pathlib,contextlib
from v3_play import HERE,open_games,openings,Depth
E=HERE/'v3_evidence'

def summarize(folder):
    records=c.defaultdict(list)
    with open(folder/'games.jsonl') as source:
        for l in source:
            g=json.loads(l);records[g['candidate']+'_vs_'+g['opponent']].append(g)
    result={}
    starts=(folder/'openings.txt').read_text().splitlines() if (folder/'openings.txt').exists() else openings()
    assert len(starts)==len(set(starts))
    for key,rows in records.items():
        pairs=c.defaultdict(list)
        timings=c.defaultdict(list)
        castles=c.Counter();kings=c.Counter()
        games=list(open_games(folder/(key+'.pgn')))
        assert len(games)==len(rows)==2*len(starts)
        for r,g in zip(rows,games):
            h=g.headers
            assert r['fen']==g.board().fen()==starts[r['opening']-1]
            assert h['White']==r['candidate' if r['white'] else 'opponent']
            assert h['Black']==r['opponent' if r['white'] else 'candidate']
            moves=list(g.mainline_moves())
            assert [m.uci() for m in moves]==[t['move'] for t in r['trace']]
            assert len(moves)==r['plies'] and int(h['Round'])==r['opening']
            b=g.board()
            seen=set()
            for j,(m,t) in enumerate(zip(moves,r['trace'])):
                assert m in b.legal_moves
                role=h['White' if b.turn else 'Black']
                assert t['player']==role
                if b.is_castling(m):castles[role]+=1
                elif j<20 and b.piece_type_at(m.from_square)==chess.KING:seen.add(role)
                if 'time' in t:timings[role].append(t)
                b.push(m)
            kings.update(seen)
            end=b.outcome(claim_draw=True)
            if end:
                assert end.termination.name==r['termination'] and r['adjudication_cp'] is None
                winner=end.winner
            else:
                assert b.ply()==200 and r['termination']=='ADJUDICATED'
                cp=r['adjudication_cp'];winner=None if abs(cp)<300 else cp>0
            assert r['score']==(.5 if winner is None else float(winner==r['white']))
            assert h['Result']==('1/2-1/2' if winner is None else '1-0' if winner else '0-1')
            pairs[r['opening']].append((r['white'],r['score']))
        assert all(sorted(z[0] for z in pair)==[False,True] for pair in pairs.values())
        block=[sum(x[1] for x in p)/2 for p in pairs.values()]
        scores=[r['score'] for r in rows];plies=[r['plies'] for r in rows]
        d=dict(n=len(scores),wdl=[scores.count(t) for t in [1.,.5,0.]],points=sum(scores),
               median=s.median(plies),max=max(plies),endings=dict(c.Counter(r['termination'] for r in rows)),
               castles=dict(castles),king_early=dict(kings),pair_points=[v*2 for v in block],
               clock={p:{k:s.median(t[k] for t in a if t[k] is not None) for k in ('time','depth','nps','elapsed')} for p,a in timings.items()})
        # Resample opening pairs, not individual colors. Degenerate samples are descriptive only.
        rng=random.Random(1701)
        boot=sorted(sum(rng.choices(block,k=len(block)))/len(block) for _ in range(10000))
        d['pair_interval']=[boot[249],boot[9749]]
        print(folder.name,key,d['wdl'],d['points'],d['median'],d['max'],d['endings'],d['pair_interval'],d['castles'])
        result[key]=d
    return result

def static(folder):
    with contextlib.closing(Depth(folder)) as player:
        out={}
        for mode in (0,1,2,3,4):
            n=sign=hit=eligible=0
            rng=random.Random(0)
            for line in open(HERE/'fens.txt'):
                fen,cp,truth=line.strip().split(';')
                b=chess.Board(fen);mv=list(b.legal_moves)
                terms,v=player.query(b,mode,1)
                if abs(int(cp))>50:
                    sign+=(round(terms[0],10)>0)==(int(cp)>0);eligible+=1
                assert set(v)=={m.uci() for m in mv}
                choice=max((round(v[m.uci()],10),rng.random(),m.uci()) for m in mv)[2]
                rng.choice(mv);hit+=choice==truth;n+=1
            out[mode]=[sign,eligible,hit,n]
            print('static',mode,out[mode])
        return out

def export_cases(path):
    coded={(r['engine'],int(r['game'])):r for r in csv.DictReader(open(E/'motifs.tsv'),delimiter='\t')}
    replay={g['game']:g for g in map(json.loads,open(E/'replay.jsonl')) if g['event']}
    with path.open('x') as f:
        w=csv.writer(f)
        w.writerow(['engine','game','color','ply_from_opening','played','before12','after12','before16','after16','alternative16','played_line16','primary','observation','field3','actual18','field18','local3','local18','FEN'])
        for g in map(json.loads,open(E/'archive.jsonl')):
            t=g['turns'][g['event']];d=t['deep']; b=chess.Board(t['fen'])
            code=coded.get((g['player'],g['game']),{})
            alt=[]
            if g['player']=='astra3':
                r=replay[g['game']]
                assert t['move']==r['pred']['astra3'] and b.fen()==r['fen']
                def san(label):return b.san(chess.Move.from_uci(r['pred'][label]))
                def cp(label):return r['moves'][r['pred'][label]]['cp']
                alt=[san('field3'),cp('astra3'),cp('field3'),san('local3'),cp('local3')]
            w.writerow([g['player'],g['game'],'white' if g['white'] else 'black',t['ply'],t['san'],t['best']['cp'],t['actual']['cp'],d['best']['cp'],d['actual']['cp'],d['best']['line'],d['actual']['line'],code.get('primary',''),code.get('observation',''),*(alt or ['']*5),b.fen()])
if __name__=='__main__':
    folder=pathlib.Path(sys.argv[1]).resolve()
    dest=pathlib.Path(sys.argv[2]);dest.mkdir(exist_ok=False)
    out={'static':static(folder)}
    export_cases(dest/'decisions.csv')
    for key in ('paired','holdout'):
        out[key]=summarize(E/key)
    with open(dest/'results.json','x') as f:json.dump(out,f,indent=2)
