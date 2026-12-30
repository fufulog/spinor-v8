"""Search for an input collision with two explicit legal predecessor moves."""
from v3_collision import verify, chess, json, sys
import random
def sample():
    rng=random.Random(1379)
    for count in (2,3):
        for trial in range(60000):
            b=chess.Board(rng.choice(['8/8/7p/R4Ppk/6pp/8/2B5/8','8/4N3/7p/R4Ppk/6pp/8/8/8','8/8/7p/R4Ppk/6pp/8/8/1B6','8/8/7p/R4Ppk/4N1pp/8/8/8','8/8/7p/R4Ppk/5Npp/8/8/8'])+' w - g6 0 60')
            king=rng.choice([chess.A1,chess.H1,chess.E1,chess.G1,chess.B1,chess.C1,chess.E2,chess.A2])
            if b.piece_at(king):continue
            b.set_piece_at(king,chess.Piece(chess.KING,chess.WHITE))
            places=rng.sample([p for p in range(32) if not b.piece_at(p)],count)
            for i,x in enumerate(places):
                piece=chess.QUEEN if i==0 else rng.choice([chess.QUEEN,chess.ROOK,chess.KNIGHT,chess.BISHOP])
                b.set_piece_at(x,chess.Piece(piece,chess.BLACK))
            r=verify(b)
            if r:return r
if __name__=='__main__':
    result=sample()
    print(result)
    assert result
    with open(sys.argv[1],'x') as out:json.dump(result,out,indent=2)
