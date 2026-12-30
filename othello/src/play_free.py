import sys
from arena import *; from analytic import *; from azg import AZGNet
net = AZGNet(); n = int(sys.argv[1])
me = FreeEnergy()
match(me, PolicyPlayer(net, "64MB net, raw policy"), n)
match(me, ValuePlayer(net.value, "64MB net, 1-ply value"), n)
for leaf, d in (("squares", 3), ("mobility", 2), ("mobility", 4)): match(me, Negamax(d, leaf), n)
match(me, Conductance(6), n)
match(me, MCTSPlayer(net, 50, "64MB net + 50-sim MCTS"), n)
