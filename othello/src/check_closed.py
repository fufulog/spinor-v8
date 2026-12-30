import time; from referee import *; from closed import *; from scf_py import scf_X
R = Referee(); k = int(R.start[400]); P, O = R.cP[:k], R.cO[:k]
for d in (0, 1): a, b = logX(P, O, d, lambda p, o: free_energy8(p, o, 1)), scf_X(P, O, d, 1); ok = np.abs(b) < 80; print("depth", d + 1, "batch vs scalar solver: correlation %.6f, largest gap %.4f" % (np.corrcoef(a[ok], b[ok])[0, 1], np.abs(a - b)[ok].max()))
P, O = random_positions(40000, 20, 3)
for s in (0, 1): t = time.time(); free_energy8(P, O, s); print("sweeps", s, "%.0fK positions/s" % (len(P) / (time.time() - t) / 1e3))
