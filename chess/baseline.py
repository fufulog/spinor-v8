import chess, random
V={1:1,2:3,3:3,4:5,5:9,6:0}
fens=[l.strip().split(";") for l in open("fens.txt")][:1000]; random.seed(0)
def mat(b):  # material from side-to-move view
    return sum(V[p.piece_type]*(1 if p.color==b.turn else -1) for p in b.piece_map().values())
hm=hr=0
for fen,_,best in fens:
    b=chess.Board(fen); ms=list(b.legal_moves); sc=[]
    for mv in ms:
        b.push(mv); sc.append(1e9 if b.is_checkmate() else -mat(b)+random.random()*1e-3); b.pop()
    hm += ms[max(range(len(ms)),key=lambda i:sc[i])].uci()==best; hr += random.choice(ms).uci()==best
print("material 1-ply",hm/len(fens),"random",hr/len(fens))
