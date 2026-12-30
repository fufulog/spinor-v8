from referee import *; from analytic import *; from azg import AZGNet
R = Referee(); net = AZGNet()
R.line("64MB net, raw policy", R.player(PolicyPlayer(net, ""))); R.line("64MB net, 1-ply value", R.player(ValuePlayer(net.value, ""))); R.line("64MB net + 50-sim MCTS", R.player(MCTSPlayer(net, 50, "")))
for d in (2, 4, 6): R.line(f"minimax d{d} mobility", R.player(Negamax(d, "mobility")))
R.line("X recursion d7", R.player(Conductance(7)))
fe = -free_energy(R.cP, R.cO, 130, 0); R.line("kinetic action", R.values(fe)); full = -free_energy(R.cP, R.cO); R.line("kinetic action + end", R.values(full))
for g in (100, 1000, 4000):
    a, b = action_playouts(R.cP, R.cO, g); R.line(f"true-game action x{g}, mean of log", R.values(-a)); R.line(f"true-game action x{g}, log of mean", R.values(-b))
d, w = playouts(R.cP, R.cO, 1000); odds = np.log((1 + w + 1e-3) / (1 - w + 1e-3))
R.line("true-game action x4000 + true-game log-odds", R.values(-(b + odds))); print("closure correlation", np.corrcoef(fe, -b)[0, 1])
for k in (1, 2, 3): R.line(f"X d{k+1} on top of the free energy", R.values(np.nan_to_num(-np.log(conductance_free(R.cP, R.cO, k) + 1e-300), posinf=90, neginf=-90)))
