"""X = sum 1/X' to a fixed depth over whole batches, with any value (log-odds for the side to move) at the horizon."""
import ctypes, os
import numpy as np
import arena
from arena import children, mobility, popcount, u64p, f32p, ValuePlayer
s8 = ctypes.CDLL(os.path.join(arena.HERE, "libscf8.so")); INF = 200.0
def free_energy8(P, O, sweeps=0):
    v = np.empty(len(P), np.float32); s8.scf8_values(len(P), u64p(P), u64p(O), sweeps, f32p(v)); return v.astype(float)
def logX(P, O, depth, leaf, chunk=3_000_000):
    """log X(s). Finished games are +-INF or 0; a forced pass is a node with one child."""
    P, O = np.ascontiguousarray(P), np.ascontiguousarray(O); m, r = mobility(P, O), mobility(O, P); v = np.empty(len(P)); over = (m == 0) & (r == 0)
    v[over] = INF * np.sign(popcount(P[over]) - popcount(O[over])); ps = np.flatnonzero((m == 0) & ~over)
    if len(ps): v[ps] = -logX(O[ps], P[ps], depth, leaf, chunk)
    go = np.flatnonzero(m != 0)
    if not len(go): return v
    if depth == 0:
        for i in range(0, len(go), chunk): j = go[i:i+chunk]; v[j] = np.clip(leaf(P[j], O[j]), -INF / 2, INF / 2)
        return v
    for i in range(0, len(go), max(1, chunk // 10 ** min(depth, 6) * 10)):
        j = go[i:i + max(1, chunk // 10 ** min(depth, 6) * 10)]; off, cP, cO, _ = children(P[j], O[j]); w = -logX(cP, cO, depth - 1, leaf, chunk); top = np.maximum.reduceat(w, off[:-1])
        v[j] = np.clip(top + np.log(np.add.reduceat(np.exp(w - np.repeat(top, np.diff(off))), off[:-1])), -INF, INF)
        v[j[top >= INF]] = INF; v[j[top <= -INF]] = -INF
    return v
class XPlayer(ValuePlayer):
    def __init__(self, depth, leaf, name): super().__init__(lambda P, O: logX(P, O, depth - 1, leaf), name)
def closed(depth, sweeps=0): return XPlayer(depth, lambda P, O: free_energy8(P, O, sweeps), f"closed form, depth {depth}" + (", self-consistent" if sweeps else ""))
