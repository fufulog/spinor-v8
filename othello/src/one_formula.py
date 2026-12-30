"""The whole evaluation as one formula. u = e/60 empties left, v = 1 - u."""
from corner_laws import *
import sys
def formula(K, rho, corner, xo, co, acc, disc, anch=1.0):
    k = np.zeros((65, 19), np.float32); u = np.clip(e / 60, 0, 1); v = 1 - u
    k[:, 0] = K * v; k[:, 1] = -K * v * rho; k[:, 2] = K * u; k[:, 3] = -K * u
    k[:, 4] = corner * e - disc * e; k[:, 15] = anch; k[:, 13] = -xo * e; k[:, 14] = -co * e; k[:, 16] = acc * e; k[:, 17] = -acc * e; k[:, 4:13] += (-disc * e)[:, None] * 1; k[:, 4] += disc * e
    return k
if __name__ == "__main__":
    # least-squares guide for the few numbers, then round numbers
    sys.argv = [""]; import theory_project as tp
    M0, M1, R, y, w, te, tr, mid_ = tp.F[:, 0], tp.F[:, 1], tp.T["fr"], tp.y, tp.w, tp.te, tp.tr, tp.mid_; u = tp.e / 60; E_ = tp.e
    cols = dict(mP=M0 * (1 - u), mO=-M1 * (1 - u), fr=R * u, corner=tp.T["corner"] * E_, anch=tp.T["anchor"], Xo=-tp.T["Xo"] * E_, Co=-tp.T["Co"] * E_, acc=tp.T["acc"] * E_, disc=-tp.F[:, 4:13].sum(1) * E_)
    X = np.stack(list(cols.values()), 1); Xc, yc = X.copy(), y.copy(); m = tr & mid_
    for q in range(14, 53):
        k = tp.e == q; s = k & m; Xc[k] -= np.average(X[s], axis=0, weights=w[s]); yc[k] -= np.average(y[s], weights=w[s])
    c, *_ = np.linalg.lstsq(Xc[m] * np.sqrt(w[m])[:, None], yc[m] * np.sqrt(w[m]), rcond=None); print("least squares: " + "  ".join("%s %.4f" % q for q in zip(cols, c)), " error %.3f (133 numbers: 3.690)" % tp.gauge(X @ c))
    F_ = tp.F; full = lambda k: (k[tp.e.astype(int)] * F_).sum(1)
    S = {"133 solved constants": b, "formula, least-squares": formula(c[0], c[1] / c[0], c[3], c[5], c[6], c[7], c[8], c[4]),
         "formula, round numbers": formula(12, 3 / 4, 1 / 4, 3 / 16, 1 / 8, 1 / 16, 1 / 64), "theory + corner quarter law": law(e / 4 + 1, one, 3 * e / 16, e / 8, e / 16)}
    for nm, k in S.items(): print("   %-30s error %.3f" % (nm, tp.gauge(full(k))))
    np.save(D + "/formula_round.npy", S["formula, round numbers"]); np.save(D + "/formula_lsq.npy", S["formula, least-squares"]); np.save(D + "/theory_quarter.npy", S["theory + corner quarter law"])
    play(S, seed=9701)
