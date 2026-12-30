"""Fresh openings (seeds never used before), 95% intervals over opening pairs. Usage: final_exam.py <pairs> <part>"""
import sys
from arena import *; from azg import AZGNet; from closed import *; from scf_py import Guided; from xsolve import XSolve; import core
net = AZGNet(); n, part = int(sys.argv[1]), sys.argv[2]; raw = PolicyPlayer(net, "64MB net, raw policy"); mc = lambda s: MCTSPlayer(net, s, f"64MB net + {s}-sim MCTS")
def core_player(name, depth=1):
    f = core.load(os.path.join(ROOT, "runs/core", name + ".pt")); v = core.CoreValue(f); w = f.weights()
    if depth == 1: return ValuePlayer(v, f"{name} ({w} outer), 1 ply")
    return XPlayer(depth, lambda P, O: 2 * np.arctanh(np.clip(np.concatenate([v(P[i:i+200000], O[i:i+200000]) for i in range(0, len(P), 200000)]).astype(float), -1 + 1e-7, 1 - 1e-7)), f"{name} under X, depth {depth}")
if part == "core":
    for c in ("field_s0", "board_s0"):
        me = core_player(c); match(me, raw, n, seed=9001); match(me, mc(50), n, seed=9002)
if part == "coreX":
    me = core_player("field_s0", 2); match(me, raw, n, seed=9011); match(me, mc(50), n, seed=9012); match(me, mc(200), n, seed=9013); match(me, mc(800), n // 2, seed=9014)
if part == "coreX3":
    me = core_player("field_s0", 3); match(me, mc(50), n, seed=9021); match(me, mc(200), n, seed=9022); match(me, mc(800), n // 2, seed=9023)
if part == "closed":
    for d in (1, 2, 3, 4):
        me = closed(d); k = n if d < 4 else max(100, n // 2); match(me, raw, k, seed=9031); match(me, mc(50), k, seed=9032)
if part == "paths":
    me = Guided(2000, 1, 1.0); match(me, raw, n, seed=9041); match(me, mc(50), n, seed=9042); match(me, mc(200), n, seed=9043)
if part == "solved":
    me = XSolve(12000); match(me, raw, n, seed=9051); match(me, mc(50), n, seed=9052); match(me, mc(200), n, seed=9053); match(me, mc(800), n // 2, seed=9054)
