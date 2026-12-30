import time; from referee import *; from scf_py import *; from analytic import free_energy
R = Referee(); print(len(R.cP), "children")
R.line("uniform flow, first version", R.values(-free_energy(R.cP, R.cO)))
for damp in (1.0, 0.5, 0.25):
    t = time.time(); v = scf(R.cP, R.cO, 6, damp)
    for k in range(7):
        if k == 0 and damp < 1: continue
        R.line(f"self-consistent, damping {damp}, sweep {k}", R.values(-v[:, k]))
    print("%.0fs, all 7 sweeps" % (time.time() - t), flush=True)
