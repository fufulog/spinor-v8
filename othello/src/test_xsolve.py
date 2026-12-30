import time; from referee import *; from xsolve import *
R = Referee()
for sims in (300, 3000, 12000):
    for sweeps in (-1, 1): t = time.time(); l = R.player(XSolve(sims, sweeps)); R.line(XSolve(sims, sweeps).name, l, "%.0fs" % (time.time() - t))
