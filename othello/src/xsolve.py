import ctypes, os
import numpy as np
import arena
from arena import u64p, i8p, f64p, Player
xl = ctypes.CDLL(os.path.join(arena.HERE, "libxsolve.so"))
class XSolve(Player):
    """X = sum 1/X' solved adaptively. sweeps=1: guided by the backward field; sweeps=-1: no guide."""
    def __init__(self, sims, sweeps=1): self.sims, self.sweeps, self.seed, self.name = sims, sweeps, 1, f"equation solved, {sims} games" + ("" if sweeps > 0 else ", unguided")
    def moves(self, P, O, game):
        mv, lx = np.empty(len(P), np.int8), np.empty(len(P)); self.seed += 1; xl.xs_moves(len(P), u64p(P), u64p(O), self.sims, self.sweeps, ctypes.c_uint64(self.seed), i8p(mv), f64p(lx)); self.logx = lx; return mv
