"""Exhaustive mate proof for a pair sharing the same chess attack tensor."""
import chess,sys,itertools,json
from v3_phase_check import direct
def verify(b):
    if not b.is_valid() or b.is_check():return
    move=chess.Move.from_uci('f5g6')
    if not b.is_legal(move) or not b.is_en_passant(move):return
    b.push(move)
    won=b.is_checkmate()
    b.pop()
    if not won:return
    prev=[]
    for rank in ('7','6'):
        parent=b.copy(stack=False)
        parent.ep_square=None
        parent.turn=chess.BLACK
        parent.remove_piece_at(chess.G5)
        parent.set_piece_at(chess.parse_square('g'+rank),chess.Piece(chess.PAWN,chess.BLACK))
        m=chess.Move.from_uci('g'+rank+'g5')
        if not parent.is_valid() or not parent.is_legal(m):return
        prev.append(parent.fen())
    other=b.copy(stack=False)
    other.ep_square=None
    if not other.is_valid() or other.is_game_over():return
    proof={}
    for m in other.legal_moves:
        san=other.san(m)
        other.push(m)
        reply=next((other.san(k) for k in other.legal_moves if other.gives_check(k) and other.san(k).endswith('#')),None)
        other.pop()
        if not reply:return
        proof[san]=reply
    assert (direct(b)==direct(other)).all()
    return dict(before=prev,won=b.fen(),lost=other.fen(),win=b.san(move),proof=proof)
def generate():
    b=chess.Board('8/8/7p/R4Ppk/6pp/8/2B5/8 w - g6 0 60')
    for king in [chess.H1,chess.A1,chess.E1,chess.G1]:
        for other in (chess.ROOK,chess.KNIGHT,chess.QUEEN,chess.BISHOP):
            for u,v in itertools.permutations(range(32),2):
                if len({u,v,king})<3 or {u,v}&set(b.piece_map()):continue
                s=b.copy(stack=False)
                s.set_piece_at(king,chess.Piece(chess.KING,chess.WHITE))
                s.set_piece_at(u,chess.Piece(chess.QUEEN,chess.BLACK))
                s.set_piece_at(v,chess.Piece(other,chess.BLACK))
                ans=verify(s)
                if ans:return ans
if __name__=='__main__':
    result=generate()
    assert result
    print(result)
    with open(sys.argv[1],'x') as dest:json.dump(result,dest,indent=2)
