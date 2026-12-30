import sys
from arena import *; from scf_py import *; from azg import AZGNet
net = AZGNet(); n = int(sys.argv[1]); raw = PolicyPlayer(net, "64MB net, raw policy"); mc = MCTSPlayer(net, 50, "64MB net + 50-sim MCTS")
for me in (Guided(300, 1, 1.0), Guided(300, 0, 1.0)): match(me, raw, n, seed=31); match(me, mc, n, seed=32)
