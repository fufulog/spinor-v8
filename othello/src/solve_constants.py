"""Solves for the constants of the leaf formula from the rules alone.
The true value obeys V(s) = max_a -V(s.a) with the final disc count as boundary. Write V as the formula, demand that the
formula agree with a depth-d application of that equation (exact inside the last few plies), and take the least-squares
solution; repeat until it stops moving. No game records, no other engine, no network."""
import sys, time; from arena import *; import engine as E
name, rounds, N, depth, exact = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
rng = np.random.default_rng(11); k = np.zeros((E.NK, E.NF), np.float32); t0 = time.time()
def positions(n, noise):
    """Positions from the formula's own games: random opening, then its own one-ply choice with noise."""
    G = n // 40; P, O = random_positions(G, 1, int(rng.integers(1 << 30))); outP, outO = [], []; randomly = rng.integers(2, 16, G)
    for ply in range(1, 60):
        pas = (mobility(P, O) == 0) & (mobility(O, P) != 0); P[pas], O[pas] = O[pas].copy(), P[pas].copy()
        live = mobility(P, O) != 0; P, O, randomly = P[live], O[live], randomly[live]
        if len(P) == 0: break
        e = 64 - popcount(P | O); keep = (e >= 5) & (ply >= 3); outP.append(P[keep]); outO.append(O[keep])
        off, cP, cO, mv = children(P, O); v = -E.static(cP, cO); u = rng.gumbel(size=len(v)); r = np.repeat(ply < randomly, np.diff(off)); s = np.where(r, u, v / noise + u)
        pick = np.array([a + int(np.argmax(s[a:b])) for a, b in zip(off[:-1], off[1:])]); P, O = cP[pick].copy(), cO[pick].copy()
    P, O = np.concatenate(outP), np.concatenate(outO); q = rng.permutation(len(P))[:n]; return P[q], O[q]
def design(P, O):
    F = E.features(P, O).astype(np.float64); x = np.clip((64 - popcount(P | O) - 4) / 8, 0, E.NK - 1); i = np.minimum(x.astype(int), E.NK - 2); t = x - i
    A = np.zeros((len(P), E.NK * E.NF)); r = np.arange(len(P))
    for f in range(E.NF): A[r, i * E.NF + f] += (1 - t) * F[:, f]; A[r, (i + 1) * E.NF + f] += t * F[:, f]
    return A
for it in range(rounds):
    E.set_constants(k); P, O = positions(N, 2.0); y, nodes = E.values(P, O, depth, exact); y = np.clip(y, -40, 40)
    A = design(P, O); w = 1 / (1 + (y / 16) ** 2); old = E.static(P, O); before = np.sqrt(np.average((old - y) ** 2, weights=w))
    H = (A * w[:, None]).T @ A + 1e-3 * len(P) * 1e-3 * np.eye(A.shape[1]); new = np.linalg.solve(H, (A * w[:, None]).T @ y).reshape(E.NK, E.NF)
    res = np.sqrt(np.average((A @ new.ravel() - y) ** 2, weights=w)); print(f"round {it:2d}  {len(P)} positions  equation error before {before:.2f}  after {res:.2f} discs  change {np.abs(new - k).max():.2f}  {time.time()-t0:.0f} s", flush=True)
    k = new.astype(np.float32); np.save(os.path.join(ROOT, "runs/engine", name + ".npy"), k)
np.set_printoptions(precision=2, suppress=True, linewidth=200); print("constants:", k.size, "=", k.size * 4, "bytes as float32"); print("rows = 4, 12, ..., 52 empties"); print(k)
