import sys
from arena import *; from scf_py import *; from azg import AZGNet
net = AZGNet(); n = int(sys.argv[1]); raw = PolicyPlayer(net, "64MB net, raw policy"); me = Guided(2000, 1, 1.0)
match(me, raw, n, seed=41)
for sims in (50, 200, 800): match(me, MCTSPlayer(net, sims, f"64MB net + {sims}-sim MCTS"), n if sims < 800 else n // 2, seed=42 + sims)
