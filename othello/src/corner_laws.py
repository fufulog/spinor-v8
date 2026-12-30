"""Closed forms for the eight corner columns, on top of the theory's mobility, frontier and plain squares."""
from duel_consts import *; import sys
b = table(np.load(D + "/b.npy")); th = table(np.load(D + "/theory_X.npy")) * ((64 - em) / 4)[:, None]; e = em.astype(float)
own = [4, 5, 8, 13, 14, 15, 16, 17]
def law(corner, anchored, x, c, access):
    k = th.copy(); k[:, own] = 0; k[:, 18] = 0
    k[:, 4] = corner - anchored; k[:, 15] = anchored; k[:, 13] = -x; k[:, 14] = -c; k[:, 16] = access; k[:, 17] = -access; return k.astype(np.float32)
mix = th.copy(); mix[:, own] = b[:, own]; mix[:, 18] = 0; one = np.ones(65)
S = {"solved corner part": mix, "corner e/3, X=C=-e/3": law(e / 3, one, e / 3, e / 3, 0 * e), "corner e/3, X=C=-e/4": law(e / 3, one, e / 4, e / 4, 0 * e),
     "corner e/3, X -e/4, C -e/6": law(e / 3, one, e / 4, e / 6, 0 * e), "same + corner access e/12": law(e / 3, one, e / 4, e / 6, e / 12)}
if __name__ == "__main__": play(S, seed=9601)
