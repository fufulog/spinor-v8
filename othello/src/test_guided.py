import time; from referee import *; from scf_py import *
R = Referee(); G = 300
for sweeps, damp in ((0, 1.0), (1, 0.5), (1, 1.0), (2, 0.5), (4, 0.5)):
    t = time.time(); a, w = guided(R.cP, R.cO, sweeps, damp, G); t = time.time() - t
    R.line(f"guide {sweeps} sweeps damp {damp}: action x{G}", R.values(-a)); R.line("      log-odds only", R.values(-odds(w, G))); R.line("      action + log-odds", R.values(-a - odds(w, G)), "%.0fs" % t)
