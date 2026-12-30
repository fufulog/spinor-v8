"""Fresh openings, more games: the 133 constants against the one-line formula (exact fractions)."""
from one_formula import *
clean = formula(16, 5 / 8, 16 / 60, 10 / 60, 6 / 60, 4 / 60, .5 / 60, 1); np.save(D + "/formula_clean.npy", clean); lsq = np.load(D + "/formula_lsq.npy")
def diff(r, a, b_):
    d = (r[a] - r[b_]).reshape(-1, 2).mean(1); print("   %s minus %s: %+.1f ± %.1f points" % (a, b_, 100 * d.mean(), 196 * d.std(ddof=1) / len(d) ** .5), flush=True)
r = play({"133 solved constants": b, "one line, clean fractions": clean, "one line, least-squares": lsq}, 200, 9801, 2); diff(r, "one line, clean fractions", "133 solved constants"); diff(r, "one line, least-squares", "133 solved constants")
r = play({"133 solved constants": b, "one line, clean fractions": clean}, 100, 9802, 10); diff(r, "one line, clean fractions", "133 solved constants")
a, h, _ = match(E.Engine(clean, 2e6, 20, "one line, clean", 1.0, LAW), E.Engine(b, 2e6, 20, "133 constants", 1.0, LAW), 200, seed=9803)
