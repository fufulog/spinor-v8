"""Constants from theory alone: project the closed-form log X (mean-field solution, no search, no strong play) on the 19 terms."""
from laws import *; from closed import free_energy8, logX; import time
np.set_printoptions(precision=2, suppress=True, linewidth=220)
x = np.clip((e - 4) / 8, 0, 6); i = np.minimum(x.astype(int), 5); t = x - i; hat = np.stack([(i == j) * (1 - t) + (i + 1 == j) * t for j in range(7)], 1)
A = np.concatenate([F[:, [f]] * hat for f in range(19)], 1); mid_ = (e >= 14) & (e <= 54)
def gauge(p, m=te & mid_):
    """Error once each ply gets its own scale and offset: neither can change a fixed-depth search."""
    num = den = 0
    for q in range(14, 55):
        k = m & (e == q); B = np.stack([p[k], np.ones(k.sum())], 1); s = np.sqrt(w[k]); c, *_ = np.linalg.lstsq(B * s[:, None], y[k] * s, rcond=None); r = B @ c - y[k]; num += (w[k] * r * r).sum(); den += w[k].sum()
    return np.sqrt(num / den)
N = ["mobP","mobO","frO","frP","corner","C","A","B","X","c2","d2","c3","d3","X|open","C|open","anchor","acP","acO","parity"]
if __name__ == "__main__":
    print("gauge-free error, 14-54 empties: nothing %.3f | b %.3f" % (gauge(np.zeros_like(y) + 1e-9 * F[:, 0]), gauge(A @ np.repeat(0, 133) + sum((hat @ b[:, f]) * F[:, f] for f in range(19)))))
    sub = np.random.default_rng(1).permutation(len(P))[:120000]
    for nm, fn in (("closed form", lambda: free_energy8(P, O, 0)), ("closed form, 1 sweep", lambda: free_energy8(P, O, 1)), ("X over closed form, 1 ply", lambda: logX(P, O, 1, lambda p, o: free_energy8(p, o, 1)))):
        t0 = time.time(); v = np.clip(fn(), -8, 8); ok = np.isfinite(v); v = np.where(ok, v, 0); H = (A * w[:, None]).T @ A + np.eye(133) * .1; c = np.linalg.solve(H, (A * w[:, None]).T @ v).reshape(19, 7).T
        p = A @ c.T.ravel(); print(f"{nm:28s} itself {gauge(v):.3f}   its 133-number projection {gauge(p):.3f}   ({time.time()-t0:.0f} s)", flush=True); np.save(D + "/theory_%s.npy" % nm.split()[0 if 'X' in nm else -1].replace("form", "0").replace("sweep", "1"), c)
    print("last projection, each column divided by its mobP:"); print("empties " + " ".join("%6d" % (4 + 8 * i) for i in range(7)))
    for f in range(19): print("%-7s " % N[f] + " ".join("%6.2f" % u for u in c[:, f] / c[:, 0]) + "    solved: " + " ".join("%6.2f" % u for u in b[:, f] / b[:, 0]))
