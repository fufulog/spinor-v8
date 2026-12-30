"""Direct games between trained arms, seed against seed: spin vs line mixing, vs spin without rotation, vs the control."""
import json, os
import adjoint as A
from arena import match
from adj_match import player

log = os.path.join(A.OUT, "h2h.jsonl")
for other in ("rays", "spin0", "plain"):
    for seed in range(4):
        me, you = (player(os.path.join(A.OUT, f"{k}_{seed}.pt")) for k in ("spin", other))
        s, h, _ = match(me, you, 200, seed=5200 + seed)
        with open(log, "a") as f: f.write(json.dumps(dict(a=me.name, b=you.name, score=round(100 * s, 1), ci=round(100 * h, 1))) + "\n")
