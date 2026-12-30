"""Our players against Edax. Usage: play_edax.py <pairs> <level> <player> ..."""
import sys, time
from arena import *; from edax_player import Edax; from xsolve import XSolve; from scf_py import Guided; from closed import closed
from azg import AZGNet
n, level = int(sys.argv[1]), int(sys.argv[2])
def make(s):
    if s == "giant": return MCTSPlayer(AZGNet(), 50, "64MB net + 50-sim MCTS")
    k, v = s.split(":"); v = int(v)
    if k == "solved": return XSolve(v)
    if k == "paths": return Guided(v, 1, 1.0)
    if k == "closed": return closed(v)
    if k == "edax": return Edax(v)
for s in sys.argv[3:]: t = time.time(); match(make(s), Edax(level), n, seed=9301); print("   %.0f s" % (time.time() - t), flush=True)
