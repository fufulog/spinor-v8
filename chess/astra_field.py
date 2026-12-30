import chess, numpy as np, random
from pathlib import Path
def scores(b):
    if b.is_checkmate(): return np.full(3,-1e9)
    out=np.zeros(3)
    for c in (b.turn,not b.turn):
        squares=list(chess.scan_forward(b.occupied_co[c]))
        A=np.zeros((len(squares),64))
        for i,s in enumerate(squares):
            A[i,list(chess.scan_forward(b.attacks_mask(s)&~b.occupied_co[c]))]=1
        d=A.sum(0)
        out+=(1 if c==b.turn else -1)*np.array([sum((0,1,3,3,5,9,0)[b.piece_type_at(s)] for s in squares),sum(d/(1+d)),np.linalg.slogdet(np.eye(len(A))+A@A.T)[1]])
    return out
if __name__=='__main__':
    rng=random.Random(0)
    hit=np.zeros(3); sign=np.zeros(3); n=0
    for k,line in enumerate(Path(__file__).with_name('fens.txt').read_text().splitlines(),1):
        fen,cp,best=line.split(';'); b=chess.Board(fen)
        if abs(int(cp))>50:
            sign+=scores(b)*int(cp)>0; n+=1
        moves=list(b.legal_moves); rows=[]
        for m in moves:
            b.push(m); rows.append(-scores(b)); b.pop()
        tie=np.array([rng.random() for m in moves])
        rng.choice(moves)
        hit+=[moves[np.lexsort((tie,x))[-1]].uci()==best for x in np.array(rows).T]
        if k%1000==0: print(k,n,sign,sign/n,hit,hit/k,flush=True)
