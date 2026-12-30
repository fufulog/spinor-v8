import sys, time
from arena import *; from azg import AZGNet
net = AZGNet()
giant = MCTSPlayer(net, 50, "64MB net + 50-sim MCTS")
policy = PolicyPlayer(net, "64MB net, raw policy")
one = ValuePlayer(net.value, "64MB net, 1-ply value")
print("== how strong is the giant? =="); 
for opp in (RandomPlayer(), Negamax(1, "discs"), Negamax(1, "squares"), Negamax(3, "squares")): match(giant, opp, 200)
match(giant, policy, 200); match(giant, one, 200)
print("== zero-parameter recursion vs the giant ==")
for d in range(2, 8): match(Conductance(d), giant, 200)
print("== controls: hard minimax, same depth ==")
for d in (2, 4, 6):
    for leaf in ("zero", "mobility", "discs", "squares"): match(Negamax(d, leaf), giant, 200)
