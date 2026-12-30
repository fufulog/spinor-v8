"""Wrapper for engine.cpp."""
import ctypes, os, numpy as np, arena
from arena import u64p, i8p, f32p, i32p, Player
L = ctypes.CDLL(os.path.join(arena.HERE, "libengine.so")); L.eg_moves.restype = L.eg_values.restype = ctypes.c_long
L.eg_moves.argtypes = [ctypes.c_int, *[ctypes.c_void_p]*2, ctypes.c_long, ctypes.c_int, ctypes.c_int, *[ctypes.c_void_p]*3]
_a, _b = ctypes.c_int(), ctypes.c_int(); L.eg_sizes(ctypes.byref(_a), ctypes.byref(_b)); NF, NK = _a.value, _b.value
THREADS = 14
def set_constants(k):
    """7 x 19 knots, or 65 x 19 with one row per number of empty squares."""
    k = np.ascontiguousarray(k, np.float32); (L.eg_table if k.shape == (65, NF) else L.eg_set)(f32p(k))
def features(P, O): out = np.empty((len(P), NF), np.float32); L.eg_features(len(P), u64p(P), u64p(O), f32p(out)); return out
def static(P, O): out = np.empty(len(P), np.float32); L.eg_eval(len(P), u64p(P), u64p(O), f32p(out)); return out
def values(P, O, depth, exact_at): out = np.empty(len(P), np.float32); n = L.eg_values(len(P), u64p(P), u64p(O), depth, exact_at, THREADS, f32p(out)); return out, n
L.eg_select.argtypes = [ctypes.c_float] * 4
def select(cut, law=(0, 0, 0)): L.eg_select(cut, *map(float, law))
class Engine(Player):
    def __init__(self, constants, budget, solve_at=20, name=None, cut=0, law=(0, 0, 0)): self.cut, self.law = cut, law; self.k, self.budget, self.solve_at = np.asarray(constants), int(budget), solve_at; self.name = name or f"our engine, {budget/1e6:g}M nodes"; self.nodes = self.count = 0; self.depth = []
    def moves(self, P, O, game):
        set_constants(self.k); select(self.cut, self.law); mv, sc, r = np.empty(len(P), np.int8), np.empty(len(P), np.float32), np.empty(len(P), np.int32)
        self.nodes += L.eg_moves(len(P), P.ctypes.data, O.ctypes.data, self.budget, self.solve_at, THREADS, mv.ctypes.data, sc.ctypes.data, r.ctypes.data); self.count += len(P); self.depth += r[r < 100].tolist(); return mv
