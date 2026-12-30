import time
from referee import *; from analytic import *
R = Referee(); t = time.time(); k = -kinetic(R.cP, R.cO); tk = (time.time() - t) / len(k)
for g in (100, 1000, 4000):
    t = time.time(); d, w = playouts(R.cP, R.cO, g); tt = (time.time() - t) / len(d)
    R.line(f"random playouts x{g}, mean discs", R.values(-d), f"{1e6*tt:.0f} us/pos (16 threads)"); R.line(f"random playouts x{g}, win rate", R.values(-w))
R.line("kinetic equation (mean field), 1 ply", R.values(k), f"{1e6*tk:.1f} us/pos (16 threads)")
print("kinetic vs true random-play expectation: correlation %.4f" % np.corrcoef(k, -d)[0, 1])
m1, m2 = popcount(mobility(R.cP, R.cO)), popcount(mobility(R.cO, R.cP))
R.line("mobility difference, 1 ply", R.values((m2 - m1).astype(float)))
R.line("log mobility ratio, 1 ply", R.values(np.log((m2 + 1) / (m1 + 1))))
