import ctypes, os
import numpy as np
from arena import HERE, u64p, f64p, ValuePlayer
sl = ctypes.CDLL(os.path.join(HERE, "libscf.so")); sl.scf_density.restype = ctypes.c_double
def scf(P, O, sweeps=1, damp=1.0, plies=130, end=1, policy=False, lam=False):
    n = len(P); v = np.empty((n, sweeps + 1)); g = np.empty((n, 64)) if policy else None; l = np.empty((n, 128)) if lam else None
    sl.scf_values(n, u64p(P), u64p(O), sweeps, ctypes.c_double(damp), plies, end, f64p(v), f64p(g) if policy else None, f64p(l) if lam else None)
    return (v,) + ((g,) if policy else ()) + ((l,) if lam else ()) if policy or lam else v
class SCF(ValuePlayer):
    def __init__(self, sweeps, damp=1.0): super().__init__(lambda P, O: scf(P, O, sweeps, damp)[:, -1], f"self-consistent field, {sweeps} sweeps")
def guided(P, O, sweeps=2, damp=0.5, games=200, seed=1):
    a, w = np.empty(len(P)), np.empty(len(P))
    sl.guided_values(len(P), u64p(P), u64p(O), sweeps, ctypes.c_double(damp), games, ctypes.c_uint64(seed), f64p(a), f64p(w)); return a, w
def odds(w, games): return np.log((1 + w + 1 / games) / (1 - w + 1 / games))   # add-half-a-game smoothing
class Guided(ValuePlayer):
    def __init__(self, games, sweeps=2, damp=0.5):
        def f(P, O): a, w = guided(P, O, sweeps, damp, games); return a + odds(w, games)
        super().__init__(f, f"guided paths x{games}, {sweeps} sweeps")
def scf_X(P, O, depth, sweeps=1, damp=1.0):
    v = np.empty(len(P)); sl.scf_recursion(len(P), u64p(P), u64p(O), depth, sweeps, ctypes.c_double(damp), f64p(v))
    with np.errstate(divide="ignore"): return np.nan_to_num(np.log(v), posinf=90, neginf=-90)
class ClosedForm(ValuePlayer):
    """No sampling anywhere: X = sum 1/X' for `depth` plies, self-consistent free energy at the horizon."""
    def __init__(self, depth, sweeps=1, damp=1.0): super().__init__(lambda P, O: scf_X(P, O, depth - 1, sweeps, damp), f"closed form d{depth}, {sweeps} sweeps")
def guided_seen(P, O, sweeps=2, damp=1.0, games=200, seed=1):
    a, w = np.empty(len(P)), np.empty(len(P)); sl.guided_seen(len(P), u64p(P), u64p(O), sweeps, ctypes.c_double(damp), games, ctypes.c_uint64(seed), f64p(a), f64p(w)); return a, w
