"""Natural units: is there one total option value that moves from the frontier to the move count as the game goes on?"""
from theory_project import *
o = lambda f, g_: (b[:, f] - b[:, g_]) / 2
mob, fr = o(0, 1), o(2, 3); print("empties          ", 4 + 8 * np.arange(7)); print("mobility         ", mob); print("frontier         ", fr); print("sum              ", mob + fr); print("share of mobility", mob / (mob + fr))
print("corner, total    ", b[:, 4] + b[:, 15]); print("X beside open    ", b[:, 8] + b[:, 13]); print("C beside open    ", b[:, 5] + b[:, 14])
S = {k: T[k] for k in T}; S["cor"] = T["corner"] + T["anchor"]; full = sum((hat @ b[:, f]) * F[:, f] for f in range(19))
m = tr & mid_; W = np.sqrt(w)
def lsq(cols, nm, names=None):
    # offset per ply is free; everything else must be the stated law
    X = np.stack(cols, 1); Xc, yc = X.copy(), y.copy()
    for q in range(14, 53): k = (e == q); a_ = np.average(X[k & m], axis=0, weights=w[k & m]); Xc[k] -= a_; yc[k] -= np.average(y[k & m], weights=w[k & m])
    c, *_ = np.linalg.lstsq(Xc[m] * W[m, None], yc[m] * W[m], rcond=None); p = X @ c; print("%-52s %2d numbers  gauge-free error %.3f" % (nm, len(c), gauge(p)), "" if names is None else "  ".join("%s %.3f" % q for q in zip(names, c))); return c, p
M, R, u = S["mob"], S["fr"], n / 60
print(); print("b: %.3f" % gauge(full))
lsq([M], "mobility only"); lsq([M * u, R * (1 - u)], "mobility*n + frontier*(1-n)", ["M", "R"]); lsq([M * u, R, R * u], "M*n + R + R*n", ["Mn", "R", "Rn"])
v = e / 60; C0 = [M * u, R, R * u]
lsq(C0 + [S["cor"] * v], "  + corner*e", ["Mn", "R", "Rn", "cor"]); lsq(C0 + [S["cor"] * v, S["Xo"] * v, S["Co"] * v], "  + corner*e, Xopen*e, Copen*e", ["Mn", "R", "Rn", "cor", "Xo", "Co"])
lsq(C0 + [S["cor"] * v, S["Xo"] * v, S["Co"] * v, S["acc"]], "    + corner access", ["Mn", "R", "Rn", "cor", "Xo", "Co", "acc"])
c, p = lsq(C0 + [S["corner"] * v, S["anchor"], S["Xo"] * v, S["Co"] * v, S["acc"], S["disc"], S["disc"] * v], "    corner and anchored apart, + discs", ["Mn", "R", "Rn", "corner", "anch", "Xo", "Co", "acc", "disc", "disc*e"])
