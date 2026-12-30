"""Checks my port of alpha-zero-general (rules, network, MCTS) against the repository's own files."""
import sys, os, types, time, numpy as np, torch
from arena import *; from azg import AZGNet, AZG
ref = os.path.join(ROOT, "opponents/azg")
src = lambda f: open(os.path.join(ref, f)).read()
logic = types.ModuleType("OthelloLogic"); exec(src("othello_OthelloLogic.py"), logic.__dict__)
game = types.ModuleType("OthelloGame")
code = src("othello_OthelloGame.py").replace("from __future__ import print_function", "").replace("sys.path.append('..')", "").replace("from Game import Game", "class Game: \n    def __init__(self): pass").replace("from .OthelloLogic import Board", "").replace("tostring", "tobytes")
game.__dict__["Board"] = logic.Board; exec(code, game.__dict__)
mm = types.ModuleType("MCTS"); exec(src("MCTS.py"), mm.__dict__)
G = game.OthelloGame(8)
net = AZGNet(half=False)
print("weights", sum(p.numel() for p in net.m.parameters()), "bytes", 4 * sum(p.numel() for p in net.m.parameters()))
class W:
    def predict(self, b):
        pi, v = net.m(torch.from_numpy(np.array(b, dtype=np.float32)).cuda()[None])
        return pi[0].detach().cpu().numpy(), v[0].item()
class A(dict): __getattr__ = dict.get
bits = lambda b, s: np.array([sum(1 << (8 * x + y) for x in range(8) for y in range(8) if b[x][y] == s)], np.uint64)
rng = np.random.default_rng(0); same = total = rules = 0
for g in range(6):
    b, pl = G.getInitBoard(), 1
    mc = mm.MCTS(G, W(), A(numMCTSSims=50, cpuct=1.0)); mine = MCTSPlayer(net, 50, "port"); mine.reset(1)
    for ply in range(70):
        if G.getGameEnded(b, pl) != 0: break
        c = G.getCanonicalForm(np.array(b), pl); P, O = bits(c, 1), bits(c, -1)
        va = G.getValidMoves(c, 1); m = int(mobility(P, O)[0])
        rules += all(bool(va[i]) == bool(m >> i & 1) for i in range(64))
        mc_best = mc.getActionProb(c, temp=0); s = G.stringRepresentation(c)
        cnt = np.array([mc.Nsa.get((s, a), 0) for a in range(65)])
        mv = int(mine.moves(P, O, np.array([0]))[0]) if m else PASS
        same += cnt[mv] == cnt.max(); total += 1
        a = int(rng.choice(np.flatnonzero(va))) if ply < 8 else int(np.argmax(mc_best))
        b, pl = G.getNextState(b, pl, a)
print(f"legal moves agree in {rules}/{total} positions; my MCTS picks a most-visited reference move in {same}/{total}")
P, O = random_positions(20000, 20, 5)
h = AZGNet(half=True); a, b = h.predict(P, O), net.predict(P, O)
print("half vs full precision: max |dv| %.4f, same best policy %.4f" % (np.abs(a[1]-b[1]).max(), (a[0].argmax(1) == b[0].argmax(1)).mean()))
for bs in (512, 1024, 2048, 4096):
    h.batch = bs; t = time.time(); h.predict(P, O); print("batch", bs, "positions/s %.0f" % (len(P)/(time.time()-t)))
