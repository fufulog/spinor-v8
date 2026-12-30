"""How far a shallow search is from a deep one, fitted as (a + b*empties) * (deep - shallow)^c. Three constants."""
import sys; from arena import *; import engine as E
name = sys.argv[1]; k = np.load(os.path.join(ROOT, "runs/engine", name + ".npy")); E.set_constants(k); E.select(0); rows = []
for e in (14, 20, 26, 32, 38, 44, 50):
    P, O = random_positions(6000, 60 - e, 100 + e); keep = np.abs(E.values(P, O, 2, 0)[0]) < 20; P, O = P[keep][:1500], O[keep][:1500]
    v = {d: E.values(P, O, d, 0)[0] for d in range(1, 9)}
    for d in range(4, 9): s = ((d // 2) & ~1) | (d & 1); rows.append((d, s, e, np.sqrt(np.mean((v[d] - v[s]) ** 2))))
r = np.array(rows); best = None
for c in np.arange(0, 1.01, .05): A = np.stack([np.ones(len(r)), r[:, 2]], 1) * ((r[:, 0] - r[:, 1]) ** c)[:, None]; x, *_ = np.linalg.lstsq(A, r[:, 3], rcond=None); err = np.sqrt(np.mean((A @ x - r[:, 3]) ** 2)); best = min(best or (9e9,), (err, x[0], x[1], c))
print("error law: (%.2f + %.4f * empties) * (deep - shallow)^%.2f discs, misfit %.2f" % (best[1], best[2], best[3], best[0])); np.save(os.path.join(ROOT, "runs/engine", name + "_law.npy"), best[1:])
for d in range(4, 9): print(d, " ".join("%.2f" % x for x in r[r[:, 0] == d][:, 3]))
