import chess, numpy as np
from multiprocessing import Pool
from loopnet2 import encode2
def f(line): return encode2(chess.Board(line.split(";")[0])).astype(np.uint8)
if __name__ == "__main__":
    lines = [l for l in open("data.txt") if l.strip()]
    with Pool(16) as p: X = np.stack(p.map(f, lines, chunksize=2000))
    np.save("X2.npy", X); print(X.shape, X[..., 12:].max())
