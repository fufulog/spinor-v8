"""b = the same 133 constants re-solved against depth-8 values from the engine's own games. Then fresh-opening matches."""
import time; from arena import *; import engine as E; from edax_player import Edax; from azg import AZGNet
D = os.path.join(ROOT, "runs/engine"); a, law = np.load(D + "/a.npy"), np.load(D + "/a_law.npy"); z = np.load(D + "/explore.npz"); P, O, y = z["P"], z["O"], z["y"]
E.set_constants(a); F = E.features(P, O).astype(float); x = np.clip((64 - popcount(P | O) - 4) / 8, 0, E.NK - 1); i = np.minimum(x.astype(int), E.NK - 2); t = x - i; A = np.zeros((len(P), E.NK * E.NF)); r = np.arange(len(P))
for f in range(E.NF): A[r, i * E.NF + f] += (1 - t) * F[:, f]; A[r, (i + 1) * E.NF + f] += t * F[:, f]
w = 1 / (1 + (y / 16) ** 2); b = np.linalg.solve((A * w[:, None]).T @ A + .1 * np.eye(A.shape[1]), (A * w[:, None]).T @ y).reshape(E.NK, E.NF).astype(np.float32); np.save(D + "/b.npy", b); np.save(D + "/b_law.npy", law)
print("error against depth-8 values: a %.2f, b %.2f discs" % tuple(np.sqrt(np.average((A @ k.ravel() - y) ** 2, weights=w)) for k in (a, b)), flush=True)
mk = lambda k, n, m: E.Engine(k, m * 1e6, 20, f"{n}, {m:g}M nodes", 1.0, law); t0 = time.time()
s = {n: match(mk(k, n, 2), Edax(8), 100, seed=9401)[0] for n, k in (("a", a), ("b", b))}; n = max(s, key=s.get); k = dict(a=a, b=b)[n]
net = AZGNet(); match(mk(k, n, 2), PolicyPlayer(net, "64MB net, raw policy"), 25, seed=9402); match(mk(k, n, 2), MCTSPlayer(net, 50, "64MB net + 50-sim MCTS"), 25, seed=9402)
me = mk(k, n, 10); match(me, Edax(8), 50, seed=9403); print("mean depth %.1f, %.1fM nodes per move, %.0f s in all" % (np.mean(me.depth), me.nodes / me.count / 1e6, time.time() - t0))
