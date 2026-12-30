import sys
from arena import *; from xsolve import *; from azg import AZGNet
net = AZGNet(); n = int(sys.argv[1]); me = XSolve(int(sys.argv[2])); match(me, PolicyPlayer(net, "64MB net, raw policy"), n, seed=51)
for sims in (50, 200, 800): match(me, MCTSPlayer(net, sims, f"64MB net + {sims}-sim MCTS"), n if sims < 800 else n // 2, seed=52 + sims)
