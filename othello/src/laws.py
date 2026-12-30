"""Replace the 133 numbers by laws. Held-out error in discs against the same depth-8 values."""
from arena import *; import engine as E, itertools
D = os.path.join(ROOT, "runs/engine"); b = np.load(D + "/b.npy"); E.set_constants(b); z = np.load(D + "/explore.npz"); P, O, g, y = z["P"], z["O"], z["g"], z["y"].astype(float)
F = E.features(P, O).astype(float); e = (64 - popcount(P | O)).astype(float); n = 64 - e; w = 1 / (1 + (y / 16) ** 2); te = g % 5 == 0; tr = ~te
rms = lambda p, m=te: np.sqrt(np.average((p - y)[m] ** 2, weights=w[m]))
def fit(A, tgt=None): t = y if tgt is None else tgt; H = (A[tr] * w[tr, None]).T @ A[tr] + 1e-6 * tr.sum() * np.eye(A.shape[1]) * 1e-3; return np.linalg.solve(H, (A[tr] * w[tr, None]).T @ t[tr])
disc = F[:, 4:13].sum(1) + (popcount(P & np.uint64(0x0000001818000000)) - popcount(O & np.uint64(0x0000001818000000)))
T = dict(mob=F[:, 0] - F[:, 1], tempo=F[:, 0] + F[:, 1], fr=F[:, 2] - F[:, 3], corner=F[:, 4], anchor=F[:, 15], Xo=F[:, 13], Co=F[:, 14], acc=F[:, 16] - F[:, 17], accs=F[:, 16] + F[:, 17], parity=F[:, 18], disc=disc, edge=F[:, 5] + F[:, 6] + F[:, 7])
def show(names, basis, label):
    A = np.concatenate([np.stack([T[k] * q for q in basis], 1) for k in names], 1); c = fit(A); print("%-46s %3d numbers  %.3f" % (label, A.shape[1], rms(A @ c))); return c.reshape(len(names), -1)
allk = list(T); one = np.ones_like(e)
if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    show(allk, [one, e], "mirrored terms, 1 and e"); show(allk, [n, n * e], "mirrored terms, n and n*e"); c = show(allk, [n / 4, n * e / 4, ], "  same, unit n/4 discs"); 
    for k, r in zip(allk, c): print("   %-7s %7.3f %+7.4f e   (zero at e = %.1f)" % (k, *r, -r[0] / r[1]))
    show(allk, [n], "mirrored terms, n only"); show(allk, [one], "constant"); show(allk, [n, n * e, n * e * e], "n, ne, ne2")
    print("which mirrored terms matter (basis n, n*e):"); base = 0
    for k in allk: show([j for j in allk if j != k], [n, n * e], "  without " + k)
    core = ["mob", "fr", "corner", "anchor", "Xo", "Co", "parity", "disc"]; c = show(core, [n / 4, n * e / 4], "eight terms");
    for k, r in zip(core, c): print("   %-7s %7.3f %+7.4f e   (zero at e = %.1f)" % (k, *r, -r[0] / r[1]))
