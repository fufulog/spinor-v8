"""Fit once from paired corrections, without reading development or evaluation data."""
import json
import time

from cases import OUT, SETS, digest, frozen_write
from daughter import fit, prediction


def main():
    rows=json.loads((SETS/"train.json").read_text())
    train=[(r["prompt"],r["body"]) for r in rows]
    start=time.perf_counter()
    weights=fit(train)
    elapsed=time.perf_counter()-start
    state=dict(algorithm="pair_edit_1",train=digest(SETS/"train.json"),weights=weights)
    raw=(json.dumps(state,sort_keys=True,separators=(",",":"))+"\n").encode()
    frozen_write(OUT/"daughter.json",raw)
    print(f"examples={len(train)} elapsed={elapsed:.3f}s weights={len(weights)} bytes={len(raw)}")
    print("training only",sum(prediction(p,weights)[0]==y.rstrip("\n") for p,y in train))
    print(weights)


if __name__=="__main__":
    main()
