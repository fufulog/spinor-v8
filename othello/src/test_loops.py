"""Nets trained at 3 loops, played at 1..8 loops: move quality (dev positions) and games against the 64 MB raw policy."""
import sys; from referee import *; from selfplay import load, NetValue; from azg import AZGNet
R = Referee(); raw = PolicyPlayer(AZGNet(), "64MB net, raw policy")
for name in sys.argv[2:]:
    net = load(os.path.join(ROOT, "runs/loops", name + ".pt")); print(name, net.params(), "weights, trained at 3 loops")
    for n in (1, 2, 3, 4, 5, 6, 8):
        me = ValuePlayer(NetValue(net, n), f"{name} at {n} loops"); R.line(f"  {n} loops", R.player(me)); match(me, raw, int(sys.argv[1]), seed=9101)
    # Direct duel: the same weights, 4 loops against 3.
    match(ValuePlayer(NetValue(net, 4), "same weights, 4 loops"), ValuePlayer(NetValue(net, 3), "3 loops"), 2 * int(sys.argv[1]), seed=9102)
