"""Do the formula's fractions follow from X = sum 1/X' itself? Solve X by sampling its own paths (no search values), then read off the nine numbers."""
import sys, time; sys.argv = [""]
from one_formula import *; import theory_project as tp; from xsolve import XSolve; from closed import free_energy8
rng = np.random.default_rng(3); ok = np.flatnonzero((tp.e >= 14) & (tp.e <= 52) & (mobility(tp.P, tp.O) != 0)); q = rng.permutation(ok)[:60000]; P, O, F, e_, g = tp.P[q].copy(), tp.O[q].copy(), tp.F[q], tp.e[q], tp.g[q]
def read(v, label, weight=None):
    u = e_ / 60; Df = F[:, 2] - F[:, 3]; X = np.stack([F[:, 0] * (1 - u), -F[:, 1] * (1 - u), Df * u, F[:, 4] * u, -F[:, 13] * u, -F[:, 14] * u, (F[:, 16] - F[:, 17]) * u, -F[:, 4:13].sum(1) * u, F[:, 15]], 1); w = 1 / (1 + (v / v.std()) ** 2)
    Xc, yc = X.copy(), v.copy()
    for k in np.unique(e_): s = e_ == k; Xc[s] -= np.average(X[s], axis=0, weights=w[s]); yc[s] -= np.average(v[s], weights=w[s])
    H = lambda s: np.linalg.lstsq(Xc[s] * np.sqrt(w[s])[:, None], yc[s] * np.sqrt(w[s]), rcond=None)[0]
    c = H(np.ones(len(v), bool)); B = np.array([(lambda z: z / z[0])(H(np.isin(g, rng.choice(12000, 12000)))) for _ in range(20)]).std(0)
    print("%-34s" % label + " ".join("%6.2f±%.2f" % p for p in zip(c / c[0], B)), flush=True); return c
print(" " * 34 + " ".join("%11s" % s for s in ("moves", "opp moves", "frontier", "corner", "X", "C", "access", "discs", "anchored")))
print("%-34s" % "one-line formula" + " ".join("%6.2f     " % s for s in (1, 5/8, 1, 1, 5/8, 3/8, 1/4, 1/32, 1/16)))
read(tp.y[q].astype(float), "deep-search values"); read(np.clip(free_energy8(P, O, 1), -8, 8), "closed form, no play at all")
t = time.time(); s = XSolve(3000); s.moves(P, O, None); lx = np.clip(s.logx, -6, 6); c = read(lx, "equation solved, its own paths"); print("solved in %.0f s; correlation of log X with deep-search values %.3f" % (time.time() - t, np.corrcoef(lx, tp.y[q])[0, 1]))
r = c / c[0]; K = 16; k = formula(K, r[1], K * r[3] / 60, K * r[4] / 60, K * r[5] / 60, K * r[6] / 60, K * r[7] / 60, K * r[8]); k[:, 2] *= r[2]; k[:, 3] *= r[2]; np.save(D + "/formula_equation.npy", k)
play({"nine numbers from the equation": k, "one line, clean fractions": np.load(D + "/formula_clean.npy")}, 200, 9901, 2)
