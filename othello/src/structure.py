"""Structure of the 133 constants: how many independent modes, which symmetries hold, what each term is worth."""
from arena import *; import engine as E
np.set_printoptions(precision=2, suppress=True, linewidth=220)
N = ["mobP","mobO","frO","frP","corner","C","A","B","X","c2","d2","c3","d3","X|open","C|open","anchor","acP","acO","parity"]
D = os.path.join(ROOT, "runs/engine"); b = np.load(D + "/b.npy"); E.set_constants(b); z = np.load(D + "/explore.npz"); P, O, g, y = z["P"], z["O"], z["g"], z["y"].astype(float)
F = E.features(P, O).astype(float); e = 64 - popcount(P | O); w = 1 / (1 + (y / 16) ** 2); te = g % 5 == 0; tr = ~te
print("empties " + " ".join("%6d" % (4 + 8 * i) for i in range(7)))
for f in range(E.NF): print("%-7s " % N[f] + " ".join("%6.2f" % v for v in b[:, f]) + "   spread of the term %.2f" % F[:, f].std())
x = np.clip((e - 4) / 8, 0, 6); i = np.minimum(x.astype(int), 5); t = x - i
def interp(col): return (1 - t) * col[i] + t * col[i + 1]
rms = lambda p, m=te: np.sqrt(np.average((p - y)[m] ** 2, weights=w[m]))
full = sum(interp(b[:, f]) * F[:, f] for f in range(E.NF)); print("held-out error: zero %.3f, b %.3f" % (rms(0 * y), rms(full)))
print("\ndrop one term (rest refitted):")
def design(cols, basis): return np.concatenate([F[:, [c]] * basis for c in cols], 1)
hat = np.stack([interp(np.eye(7)[j]) for j in range(7)], 1)
def fit(A, pen=.1): H = (A[tr] * w[tr, None]).T @ A[tr] + pen * np.eye(A.shape[1]); return np.linalg.solve(H, (A[tr] * w[tr, None]).T @ y[tr])
def err(A): return rms(A @ fit(A))
base = err(design(range(19), hat)); print("all, refit on 4/5 of the games: %.3f" % base)
for f in range(19): print("  -%-7s %+.3f" % (N[f], err(design([c for c in range(19) if c != f], hat)) - base), end="" if f % 5 != 4 else "\n")
print("\ntime dependence shared by all terms:")
u = e / 60.0
for nm, B in {"constant": np.stack([u * 0 + 1], 1), "linear in empties": np.stack([1 + 0 * u, u], 1), "quadratic": np.stack([1 + 0 * u, u, u * u], 1), "cubic": np.stack([1 + 0 * u, u, u * u, u ** 3], 1)}.items(): print("  %-18s %3d numbers  %.3f" % (nm, 19 * B.shape[1], err(design(range(19), B))))
print("\nseparable modes (feature vector x time profile), alternating fit:")
for r in (1, 2, 3):
    rng = np.random.default_rng(0); T = np.stack([np.linspace(1, 1, 7), np.linspace(1, 0, 7), np.linspace(0, 1, 7) ** 2][:r], 1)
    for _ in range(12):
        A = np.concatenate([F * interp2[:, None] for interp2 in (hat @ T).T], 1); V = fit(A).reshape(r, 19).T
        A = np.concatenate([(F @ V[:, [q]]) * hat for q in range(r)], 1); T = fit(A).reshape(r, 7).T
    print("  rank %d: %3d numbers  %.3f" % (r, r * 26 - r * r, rms(sum((F @ V[:, q]) * (hat @ T[:, q]) for q in range(r)))))
    if r == 1: s = T[3, 0]; print("   time profile", T[:, 0] / s); print("   " + "  ".join("%s %.2f" % (N[f], V[f, 0] * s) for f in range(19)))
