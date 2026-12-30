"""Static move-option fields. No board pushes inside the leaf. Requires python-chess.
Run from chess/ with .venv/bin/python -B astra_vacancy.py
"""
import argparse
import collections
import functools
import math
from pathlib import Path
import random
import chess

HOME = Path(__file__).resolve().parent
MAT = (0,1,3,3,5,9,0)
KINDS = ('material','capacity','vacancies','contacts','both','hard','hard+vacancies','fixed+both')
def degrees(n):
    # A ray reaches distance d iff its d-1 intermediate squares are empty.
    q = [math.comb(64-n,k) / math.comb(63,k) for k in range(7)]
    r = sum(4*(8-d)/8*q[d-1] for d in range(1,8))
    b = sum(4*((8-d)/8)**2*q[d-1] for d in range(1,8))
    return (0,7/4,21/4,b,r,r+b,math.inf)

C = {n:degrees(n) for n in range(2,33)}

@functools.lru_cache(maxsize=65536)
def current(n, us, them):
    """Return sum and max of reciprocal replies, conditioned on an empty target.
    us/them are sorted tuples of type numbers. Removing a token prevents reuse.
    sum uses an idle channel (1), max is the same contest at zero temperature.
    """
    if not us: return (0.,0.)
    if not them: return (len(us),1.)
    z, best = 0.,0.
    for j,t in enumerate(us):
        if t == chess.KING: continue  # defended target
        u,v = current(n,them,us[:j]+us[j+1:])
        k = POW[n][t]
        z += 1/(1+k*u)
        best = max(best,1/max(1,k*v))
    return z,best
POW = {n:tuple(2**x for x in a) for n,a in C.items()}
# Control with conventional prices in the same unit, one pawn = 1.75 bits.
C[0] = tuple(7/4*x for x in MAT[:-1])+(math.inf,)
POW[0] = tuple(2**x for x in C[0])

def features(board):
    a, b = board.turn, not board.turn
    tiles = [0]*64
    attacks = [[[] for _ in range(64)] for _ in range(2)]
    n = board.occupied.bit_count()
    mat, capacity = 0,0.
    for side in (a,b):
        sign = 1 if side == a else -1
        for t in chess.PIECE_TYPES:
            for sq in chess.scan_forward(board.pieces_mask(t,side)):
                tiles[sq] = sign*t
                if t != chess.KING:
                    mat += sign*MAT[t]
                    capacity += sign*C[n][t]
                for x in chess.scan_forward(board.attacks_mask(sq)):
                    attacks[side][x].append(t)
    targets = [(tile,tuple(p),tuple(q)) for tile,p,q in zip(tiles,attacks[a],attacks[b])
               if (not tile and (p or q)) or (-chess.KING < tile < 0 and p)]
    return n,mat,capacity,targets

def static(board):
    n,mat,h,targets = features(board)
    def field(m):
        free = other = win = hard = 1.
        for tile,us,them in targets:
            j,k = current(m,us,them)
            if tile == 0:
                free += j
                other += current(m,them,us)[0]
            else:
                powv = POW[m][-tile]
                win += powv*j
                hard = max(hard,powv*k)
        return math.log2(free/other), math.log2(win), math.log2(hard)
    quiet,contact,hard = field(n)
    qm,cm,_ = field(0)
    return (mat,h,h+quiet,h+contact,h+contact+quiet,h+hard,h+hard+quiet,7/4*mat+qm+cm)

def report(lines, offset=0, filename=None):
    rng=random.Random(0)
    sign,strict,hit,exp,quiet_hit = [[0]*len(KINDS) for _ in range(5)]
    denom=nonforced=0
    paired=collections.Counter()
    output = open(filename,'x') if filename else None
    if output:
        print('index,cp,best,legal,score_or_move,'+','.join(KINDS),file=output)
    for num,line in enumerate(lines,offset+1):
        fen,txt,best = line.strip().split(';')
        cp=int(txt)
        board=chess.Board(fen)
        moves=list(board.legal_moves)
        raw=static(board)
        if abs(cp)>50:
            denom+=1
            for i,s in enumerate(raw):
                sign[i]+= (round(s,10)>0)==(cp>0)
                strict[i]+=round(s,10)*cp>0
        rows=[]
        for m in moves:
            board.push(m)
            if board.is_checkmate():
                rows.append((math.inf,)*len(KINDS))
            else:
                rows.append(tuple(-round(s,10) for s in static(board)))
            board.pop()
        tie=[rng.random() for _ in moves]
        rng.choice(moves)  # baseline.py includes a random-control draw
        actual=[m.uci() for m in moves].index(best)
        if len(moves)>1 and not any(row[0]==math.inf for row in rows): nonforced+=1
        chosen=[]
        for i,col in enumerate(zip(*rows)):
            j=max(range(len(moves)),key=lambda j:(col[j],tie[j]))
            chosen.append(moves[j].uci())
            hit[i]+=j==actual
            exp[i]+=(col[actual]==col[j])/col.count(col[j])
            if len(moves)>1 and col[j]!=math.inf: quiet_hit[i]+=j==actual
        if output:
            prefix=f'{num},{cp},{best},{len(moves)}'
            print(prefix+',score,'+','.join(map(str,raw)),file=output)
            print(prefix+',move,'+','.join(chosen),file=output)
        paired[(chosen[0]==best,chosen[4]==best)]+=1
        if (num-offset) % 1000 == 0 or num-offset==len(lines):
            print('N',num-offset,'nontrivial',nonforced,'|cp|>50',denom)
            print('model             sign   strict    hits    mean tie hits   nontrivial hits')
            for i,name in enumerate(KINDS):
                print(f'{name:16s} {sign[i]:5d} {strict[i]:7d} {hit[i]:7d} {exp[i]:13.2f} {quiet_hit[i]:14d}')
            print('material vs both',paired,flush=True)
    if output: output.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file',type=Path,default=HOME/'fens.txt')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--count',type=int,default=2000)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    from itertools import islice
    with a.file.open() as f: report(list(islice(f,a.offset,a.offset+a.count)),a.offset,a.output)
