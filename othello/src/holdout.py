"""One look at the held-out half of both position sets. Settings were chosen on the other half."""
from referee import *; from scf_py import *; from xsolve import XSolve; from azg import AZGNet; from closed import closed; import core
net = AZGNet(); cv = core.CoreValue(core.load(os.path.join(ROOT, "runs/core/field_s0.pt"))); bv = core.CoreValue(core.load(os.path.join(ROOT, "runs/core/board_s0.pt")))
for title, file in (("match-like positions", MATCH), ("messy positions", FILE)):
    R = Referee("holdout", file); print(f"HOLDOUT, {title}: {len(R.P)} positions, {len(R.cP)} moves")
    R.line("random move", R.values(np.zeros(len(R.s))))
    R.line("64MB net, raw policy", R.player(PolicyPlayer(net, ""))); R.line("64MB net + 50-sim MCTS", R.player(MCTSPlayer(net, 50, "")))
    R.line("equation, closed form, no sampling, 1 ply", R.values(-scf(R.cP, R.cO, 1)[:, -1]))
    a, w = guided(R.cP, R.cO, 0, 1.0, 1000); R.line("equation, 1000 unguided paths per move", R.values(-a - odds(w, 1000))); R.line("  win rate only, same games", R.values(-w))
    a, w = guided(R.cP, R.cO, 1, 1.0, 1000); R.line("equation, 1000 paths per move, guided", R.values(-a - odds(w, 1000)))
    R.line("equation solved, 12000 games per position", R.player(XSolve(12000)))
    R.line("board core, 2864 weights, no bulk, 1 ply", R.player(ValuePlayer(bv, ""))); R.line("field core, 3224 outer + 0 bulk, 1 ply", R.player(ValuePlayer(cv, "")))
