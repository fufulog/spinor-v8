import time; from referee import *; from scf_py import *
R = Referee()
for depth in (1, 2, 3):
    for sweeps, damp in ((0, 1.0), (1, 1.0), (2, 0.5)):
        t = time.time(); v = scf_X(R.cP, R.cO, depth - 1, sweeps, damp); t = time.time() - t; R.line(f"closed form, X depth {depth}, {sweeps} sweeps damp {damp}", R.values(-v), "%.0fs" % t)
