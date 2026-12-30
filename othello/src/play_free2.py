import sys
from arena import *; from analytic import *; from azg import AZGNet
net = AZGNet(); n = int(sys.argv[1]); raw = PolicyPlayer(net, "64MB net, raw policy"); mc = MCTSPlayer(net, 50, "64MB net + 50-sim MCTS")
for d in (1, 2):
    me = FreeEnergy(d); match(me, raw, n, seed=21); match(me, mc, n, seed=22)
class PathAction(ValuePlayer):
    """The exact functional, averaged over random games instead of the mean flow."""
    def __init__(self, games):
        def f(P, O):
            a, _ = action_playouts(P, O, games); d, w = playouts(P, O, games); return a + np.log((1 + w + 1e-3) / (1 - w + 1e-3))
        super().__init__(f, f"path action, {games} games")
match(PathAction(1000), raw, n, seed=21); match(PathAction(1000), mc, n, seed=22)
