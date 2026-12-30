"""Othello arena: players that choose moves for whole batches of positions, and paired matches.

Every match uses pairs: the same random opening is played twice with colours swapped, and the pair
is the unit for confidence intervals. Positions are (P, O) bitboards with P to move."""
import ctypes, os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
lib = ctypes.CDLL(os.path.join(HERE, "liboth.so"))
PASS = 64
START_P, START_O = np.uint64((1 << 28) | (1 << 35)), np.uint64((1 << 27) | (1 << 36))

def _ptr(a, t): return a.ctypes.data_as(ctypes.POINTER(t))
u64p = lambda a: _ptr(a, ctypes.c_uint64)
i8p = lambda a: _ptr(a, ctypes.c_int8)
u8p = lambda a: _ptr(a, ctypes.c_uint8)
i32p = lambda a: _ptr(a, ctypes.c_int32)
f64p = lambda a: _ptr(a, ctypes.c_double)
f32p = lambda a: _ptr(a, ctypes.c_float)
lib.mcts_new.restype = ctypes.c_void_p
lib.mcts_new.argtypes = [ctypes.c_int, ctypes.c_double]
lib.mcts_free.argtypes = [ctypes.c_void_p]
for f in ("oth_conductance_moves", "oth_negamax_moves"): getattr(lib, f).restype = ctypes.c_uint64

def u64(a): return np.ascontiguousarray(a, dtype=np.uint64)
def popcount(a): return np.bitwise_count(a).astype(np.int64)

def mobility(P, O):
    out = np.empty(len(P), np.uint64)
    lib.oth_mobility(len(P), u64p(P), u64p(O), u64p(out))
    return out

def apply(P, O, mv):
    nP, nO = np.empty_like(P), np.empty_like(O)
    lib.oth_apply(len(P), u64p(P), u64p(O), i8p(mv), u64p(nP), u64p(nO))
    return nP, nO

def children(P, O):
    cap = len(P) * 34 + 64
    off = np.empty(len(P) + 1, np.int32)
    cP, cO, mv = np.empty(cap, np.uint64), np.empty(cap, np.uint64), np.empty(cap, np.int8)
    k = lib.oth_children(len(P), u64p(P), u64p(O), i32p(off), u64p(cP), u64p(cO), i8p(mv), cap)
    assert k >= 0
    return off, cP[:k].copy(), cO[:k].copy(), mv[:k].copy()

def random_positions(n, plies, seed):
    P, O = np.empty(n, np.uint64), np.empty(n, np.uint64)
    lib.oth_random_positions(n, plies, ctypes.c_uint64(seed), u64p(P), u64p(O))
    return P, O

def planes(P, O):
    """n x 64 floats, +1 for the side to move, -1 for the other side."""
    un = lambda b: np.unpackbits(b.view(np.uint8).reshape(-1, 8), axis=1, bitorder="little").astype(np.float32)
    return un(P) - un(O)

class Player:
    name = "?"
    def reset(self, games): pass
    def moves(self, P, O, game): raise NotImplementedError

class RandomPlayer(Player):
    name = "random"
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed)
    def moves(self, P, O, game):
        off, _, _, mv = children(P, O)
        pick = off[:-1] + (self.rng.random(len(P)) * np.diff(off)).astype(int)
        return mv[pick]

class Conductance(Player):
    """The zero-parameter equation: X(s) = sum 1/X(s.a), read out as argmax_a 1/X(s.a)."""
    def __init__(self, depth, seed=1): self.depth, self.seed, self.name = depth, seed, f"X-recursion d{depth}"; self.nodes = 0
    def moves(self, P, O, game):
        best, score = np.empty(len(P), np.int8), np.empty(len(P))
        self.seed += 1
        self.nodes += lib.oth_conductance_moves(len(P), u64p(P), u64p(O), self.depth, ctypes.c_uint64(self.seed), i8p(best), f64p(score))
        return best

LEAF = {"zero": 0, "mobility": 1, "discs": 2, "squares": 3}
class Negamax(Player):
    """Ordinary hard minimax with a hand-made leaf, the control for the recursion above."""
    def __init__(self, depth, leaf, seed=1): self.depth, self.leaf, self.seed, self.name = depth, LEAF[leaf], seed, f"minimax d{depth} {leaf}"
    def moves(self, P, O, game):
        best, score = np.empty(len(P), np.int8), np.empty(len(P))
        self.seed += 1
        lib.oth_negamax_moves(len(P), u64p(P), u64p(O), self.depth, self.leaf, ctypes.c_uint64(self.seed), i8p(best), f64p(score))
        return best

class ValuePlayer(Player):
    """Greedy one-ply player: value_fn(P, O) is the value for the side to move."""
    def __init__(self, value_fn, name): self.value_fn, self.name = value_fn, name
    def moves(self, P, O, game):
        off, cP, cO, mv = children(P, O)
        v = -self.value_fn(cP, cO)
        dead = (mobility(cP, cO) == 0) & (mobility(cO, cP) == 0)
        v[dead] = 100.0 * np.sign(popcount(cO[dead]) - popcount(cP[dead]))
        return mv[np.array([a + int(np.argmax(v[a:b])) for a, b in zip(off[:-1], off[1:])])]

class PolicyPlayer(Player):
    """Highest-probability legal move, no search."""
    def __init__(self, net, name): self.net, self.name = net, name
    def moves(self, P, O, game):
        pi, _ = self.net.predict(P, O)
        m = mobility(P, O)
        legal = np.unpackbits(m.view(np.uint8).reshape(-1, 8), axis=1, bitorder="little").astype(bool)
        best = np.where(legal, pi[:, :64], -1).argmax(1).astype(np.int8)
        best[m == 0] = PASS
        return best

class MCTSPlayer(Player):
    """alpha-zero-general's search (cpuct 1, tree kept for the whole game), one batch per simulation."""
    def __init__(self, net, sims, name, cpuct=1.0, seed=3): self.net, self.sims, self.cpuct, self.name, self.h, self.seed = net, sims, cpuct, name, None, seed
    def reset(self, games):
        if self.h: lib.mcts_free(self.h)
        self.h = lib.mcts_new(games, self.cpuct)
    def moves(self, P, O, game):
        n = len(P); game = np.ascontiguousarray(game, np.int32)
        lP, lO, need = np.empty(n, np.uint64), np.empty(n, np.uint64), np.empty(n, np.uint8)
        for _ in range(self.sims):
            lib.mcts_select(ctypes.c_void_p(self.h), n, i32p(game), u64p(P), u64p(O), u64p(lP), u64p(lO), u8p(need))
            idx = np.flatnonzero(need)
            if len(idx) == 0: continue
            pi, v = self.net.predict(lP[idx].copy(), lO[idx].copy())
            g = game[idx].copy()
            lib.mcts_expand(ctypes.c_void_p(self.h), len(idx), i32p(g), f32p(np.ascontiguousarray(pi, np.float32)), f32p(np.ascontiguousarray(v, np.float32)))
        best = np.empty(n, np.int8); self.seed += 1
        lib.mcts_best(ctypes.c_void_p(self.h), n, i32p(game), u64p(P), u64p(O), ctypes.c_uint64(self.seed), i8p(best))
        return best

def match(A, B, pairs=200, plies=8, seed=7, openings=None, verbose=True):
    """A against B. Returns (score of A in [0,1], 95% half-width, details)."""
    P0, O0 = openings if openings is not None else random_positions(pairs, plies, seed)
    pairs = len(P0)
    # Games 2k and 2k+1 share opening k; A is to move first in even games.
    P, O = np.repeat(P0, 2), np.repeat(O0, 2)
    a_to_move = np.tile([True, False], pairs)
    result = np.full(2 * pairs, np.nan); live = np.arange(2 * pairs)
    A.reset(2 * pairs); B.reset(2 * pairs)
    spent = {0: 0.0, 1: 0.0}; count = {0: 0, 1: 0}
    while len(live):
        for who, pl in ((0, A), (1, B)):
            idx = live[a_to_move[live] == (who == 0)]
            if len(idx) == 0: continue
            p, o = P[idx].copy(), O[idx].copy()
            mine = mobility(p, o) != 0
            over = ~mine & (mobility(o, p) == 0)
            if over.any():
                d = np.sign(popcount(p[over]) - popcount(o[over])) * (1 if who == 0 else -1)
                result[idx[over]] = (d + 1) / 2
            mv = np.full(len(idx), PASS, np.int8)
            if mine.any():
                t = time.time()
                mv[mine] = pl.moves(p[mine], o[mine], idx[mine])
                spent[who] += time.time() - t; count[who] += int(mine.sum())
            go = ~over
            P[idx[go]], O[idx[go]] = apply(p[go], o[go], mv[go].copy())
            a_to_move[idx[go]] = who != 0
        live = np.flatnonzero(np.isnan(result))
    pair = result.reshape(-1, 2).mean(1)
    s, h = pair.mean(), 1.96 * pair.std(ddof=1) / np.sqrt(pairs)
    info = dict(win=float((result == 1).mean()), draw=float((result == .5).mean()), loss=float((result == 0).mean()),
                games=2 * pairs, ms_a=1e3 * spent[0] / max(1, count[0]), ms_b=1e3 * spent[1] / max(1, count[1]), result=result)
    if verbose:
        print(f"{A.name:28s} vs {B.name:24s} {100*s:5.1f}% ±{100*h:4.1f}  (W {100*info['win']:.1f} D {100*info['draw']:.1f} L {100*info['loss']:.1f}, {2*pairs} games)  {info['ms_a']:.2f} / {info['ms_b']:.2f} ms/move", flush=True)
    return s, h, info
