from core import *; from arena import *
for ply in (6, 20, 35, 50, 56):
    P, O = random_positions(20000, ply, 77 + ply); a, s = features(P, O); print(ply, "finite:", bool(np.isfinite(a).all() and np.isfinite(s).all()), "largest |square| %.1f  |scalar| %.1f" % (np.abs(a).max(), np.abs(s).max()))
