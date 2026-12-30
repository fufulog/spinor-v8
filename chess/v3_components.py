"""Which terms change the decision? All subset scores are in bits."""
import chess,itertools,sys,subprocess,random,pathlib,json
from v3_build import H,BASE,FLAGS
from v3_play import openings,open_games,match

def main(folder,out):
    exe=folder/'v3_components'
    subprocess.run(['g++',*FLAGS,'-Wl,--gc-sections',str(H/'v3_components.cpp'),*[str(folder/(x+'.o')) for x in BASE],'-o',str(exe)],check=True)
    games=list(open_games(H/'games/astra3.pgn'))
    starts=openings()
    with out.open('x') as target,subprocess.Popen([str(exe)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
        for row in map(json.loads,open(H/'v3_evidence/replay.jsonl')):
            g=games[row['game']-1]
            b=g.board()
            us=g.headers['White']=='astra3'
            rng=random.Random(2*starts.index(b.fen())+us)
            for m in list(g.mainline_moves())[:row['ply']-1]:
                if b.turn==us:
                    for _ in b.legal_moves:rng.random()
                b.push(m)
            assert b.fen()==row['fen'] and b.halfmove_clock<97 and b.occupied.bit_count()>8
            ties={m.uci():rng.random() for m in match.ordered(b)}
            print(b.fen(),file=proc.stdin,flush=True)
            scores={}
            while (line:=proc.stdout.readline().strip())!='done':
                mv,*values=line.split()
                scores[mv]=list(map(float,values))
            pred=[max(scores,key=lambda m:(round(scores[m][k]/1.75,11),ties[m])) for k in range(16)]
            assert pred[15]==row['pred']['field3'],(row['game'],pred[15],row['pred'])
            data=dict(game=row['game'],event=row['event'],worst=row['worst'],fen=b.fen(),actual=row['pred']['astra3'],choices=pred,scores=scores)
            print(json.dumps(data),file=target,flush=True)
            if row['event']:
                print(row['game'],row['san'],pred[15],*[name for mask,name in [(1,'space'),(2,'coord'),(4,'king'),(8,'pawn')] if pred[15-mask]!=pred[15]],flush=True)
        proc.stdin.close()
if __name__=='__main__':main(pathlib.Path(sys.argv[1]).resolve(),pathlib.Path(sys.argv[2]))
