"""One move for one game: the 3,224-weight core with its readout on the CPU or on the GPU, against the giant."""
import time, torch; from arena import *; from azg import AZGNet; import core
P, O = random_positions(300, 24, 4); f = core.load(os.path.join(ROOT, "runs/core/field_s0.pt")); net = AZGNet(); torch.set_num_threads(1)
def t(pl, k=200):
    pl.reset(1)
    for i in range(20): pl.moves(P[i:i+1].copy(), O[i:i+1].copy(), np.array([0]))
    x = []
    for i in range(k): pl.reset(1); a = time.time(); pl.moves(P[i:i+1].copy(), O[i:i+1].copy(), np.array([0])); x.append(time.time() - a)
    return 1e3 * np.median(x)
print("giant raw policy, GPU       %.2f ms/move" % t(PolicyPlayer(net, ""))); print("giant + 50-sim MCTS, GPU    %.2f ms/move" % t(MCTSPlayer(net, 50, ""), 60))
print("core, readout on the GPU    %.2f ms/move" % t(ValuePlayer(core.CoreValue(f), ""))); core.DEV = "cpu"; print("core, CPU only              %.2f ms/move" % t(ValuePlayer(core.CoreValue(f.to("cpu")), "")))
