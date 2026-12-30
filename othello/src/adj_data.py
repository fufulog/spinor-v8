"""Positions from our engine's own shallow games, each labelled by our engine's deeper search. No outside engine."""
import sys, time, numpy as np, arena, engine as E
from arena import START_P, START_O, mobility, children, apply, popcount, PASS, ROOT
E.set_constants(np.load(ROOT + "/runs/engine/b.npy")); E.select(1.0, np.load(ROOT + "/runs/engine/a_law.npy"))

def games(n, seed, budget=600, eps=0.12):
    rng = np.random.default_rng(seed); P, O = np.full(n, START_P), np.full(n, START_O)
    opening = rng.integers(4, 13, n); out = []; live = np.arange(n); ply = 0
    mv = np.empty(n, np.int8); sc = np.empty(n, np.float32); reached = np.empty(n, np.int32)
    while len(live):
        p, o = P[live], O[live]; mine = mobility(p, o) != 0; over = ~mine & (mobility(o, p) == 0)
        live, p, o, mine = live[~over], p[~over], o[~over], mine[~over]
        if not len(live): break
        out.append((p[mine], o[mine]))
        m = np.full(len(live), PASS, np.int8); rand = (ply < opening[live]) | (rng.random(len(live)) < eps)
        r = np.flatnonzero(mine & rand); g = np.flatnonzero(mine & ~rand)
        if len(r):
            off, _, _, c = children(p[r], o[r]); m[r] = c[off[:-1] + (rng.random(len(r)) * np.diff(off)).astype(int)]
        if len(g):
            a, b = p[g].copy(), o[g].copy()
            E.L.eg_moves(len(g), a.ctypes.data, b.ctypes.data, budget, 8, E.THREADS, mv.ctypes.data, sc.ctypes.data, reached.ctypes.data); m[g] = mv[:len(g)]
        P[live], O[live] = apply(p, o, m); ply += 1
    return np.concatenate([a for a, _ in out]), np.concatenate([b for _, b in out])

def label(P, O, depth=6, exact=12): return E.values(P, O, depth, exact)[0]

if __name__ == "__main__":
    total = int(sys.argv[1]); t = time.time(); Ps, Os = [], []; have = 0; seed = 100
    while have < total:
        p, o = games(4000, seed); Ps.append(p); Os.append(o); have += len(p); seed += 1
    P, O = np.concatenate(Ps), np.concatenate(Os)
    _, i = np.unique(np.stack([P, O], 1), axis=0, return_index=True)
    i = np.random.default_rng(0).permutation(i)[:total]; P, O = P[i], O[i]
    print(f"games {time.time()-t:.0f}s, {len(P)} unique positions", flush=True); t = time.time()
    V = label(P, O, 8, 14); print(f"labels {time.time()-t:.0f}s", flush=True)
    np.savez(ROOT + f"/runs/adjoint/{sys.argv[2]}.npz", P=P, O=O, V=V)
    if sys.argv[2] == "train":   # held-out games from other seeds, labelled deeper
        p, o = games(1500, 9000); i = np.random.default_rng(1).permutation(len(p))[:20000]; p, o = p[i], o[i]
        seen = set(zip(P.tolist(), O.tolist())); k = np.array([x not in seen for x in zip(p.tolist(), o.tolist())]); p, o = p[k], o[k]
        np.savez(ROOT + "/runs/adjoint/test.npz", P=p, O=o, V=label(p, o, 10, 16)); print("test", len(p))
