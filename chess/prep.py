import chess, numpy as np, sys
from multiprocessing import Pool
from loopnet import encode
def f(line):
    fen, cp, best = line.strip().split(";"); b = chess.Board(fen)
    return encode(b).astype(np.uint8), int(cp)
if __name__ == "__main__":
    lines = [l for l in open("data.txt") if l.strip()]
    with Pool(16) as p: r = p.map(f, lines, chunksize=2000)
    X = np.stack([a for a, _ in r]); y = np.array([c for _, c in r], np.int16)
    np.savez("data.npz", X=X, y=y); open("fens.txt","w").writelines(lines[:2000])  # first 2000 = test set
    print(X.shape, y.shape)
