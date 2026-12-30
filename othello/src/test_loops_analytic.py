"""One loop of the bulk = one ply of the equation. How good is the move after n loops? (dev positions, no parameters)"""
from referee import *; from scf_py import *; from closed import logX
from analytic import free_energy
R = Referee()
print("action only, truncated after n loops, then the same with the boundary term (log-odds of the count at the horizon)")
for n in list(range(1, 11)) + [12, 16, 24, 40, 130]:
    a = free_energy(R.cP, R.cO, n, 0); R.line(f"n={n:3d}  action", R.values(-a)); b = free_energy(R.cP, R.cO, n, 2); R.line(f"n={n:3d}  action + boundary", R.values(-b))
