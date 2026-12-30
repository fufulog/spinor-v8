import time; from core import *; from arena import *; from scf_py import scf
P, O = random_positions(20000, 20, 5); t = time.time(); sq, sc = features(P, O); t = time.time() - t; print("features: %.0fK positions/s" % (len(P) / t / 1e3))
v = scf(P[:500], O[:500], 1, 1.0); print("F agrees with solver:", np.abs(sc[:500, 0] - v[:, 0]).max(), np.abs(sc[:500, 1] - v[:, 1]).max())
for use in ("field", "board"):
    net = Core(24, use).to(DEV); torch.nn.init.normal_(net.read); print(use, net.weights(), "weights")
    rot = lambda b: np.packbits(np.rot90(np.unpackbits(b.view(np.uint8).reshape(-1, 8), axis=1, bitorder="little").reshape(-1, 8, 8), axes=(1, 2)).reshape(-1, 64).copy(), axis=1, bitorder="little").view(np.uint64).reshape(-1).copy()
    a, b = CoreValue(net)(P[:200], O[:200]), CoreValue(net)(rot(P[:200]), rot(O[:200])); print("  rotated board gives the same value: max difference %.1e" % np.abs(a - b).max())
