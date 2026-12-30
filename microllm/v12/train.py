"""Run fixed-budget V12 continuation arms without touching prior weights."""
import argparse
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from cases import BASE, MICRO, OUT, SETS, digest

STEPS=200

def train(arm,seed):
    directory=OUT/"train"/f"{arm}_s{seed}"
    directory.mkdir(parents=True,exist_ok=True)
    save=directory/"model.bin"
    manifest=directory/"manifest.json"
    source=SETS/f"{arm}.bin"
    args=["src/engine_v2","bench","--arm","v7_6l_base_8m","--batch","8","--seq","1024",
          "--loc-w","1024","--K-train","6","--grad-accum","2","--steps",str(STEPS),
          "--dataset","blood_coder_v3","--train-bin",str(source.relative_to(MICRO)),
          "--seed",str(seed),"--lr","0.0001","--opt","muon","--muon-lr","0.001",
          "--sched","wsd","--fp16","--load",str(BASE.relative_to(MICRO)),
          "--save",str(save.relative_to(MICRO)),"--samples",str((directory/"sample.txt").relative_to(MICRO)),
          "--out",str((directory/"metrics.jsonl").relative_to(MICRO))]
    spec=dict(argv=args,start_sha=digest(BASE),corpus_sha=digest(source),engine_sha=digest(MICRO/args[0]),
              ptx_sha=digest(MICRO/"src/kernels_v2.ptx"))
    if manifest.exists():
        old=json.loads(manifest.read_text())
        if old.get("spec")==spec and old.get("model_sha")==digest(save):
            print("Verified existing",directory,flush=True)
            return
        raise RuntimeError(f"Different saved training run in {directory}")
    if save.exists() or (directory/"metrics.jsonl").exists():
        raise RuntimeError(f"Unclaimed outputs in {directory}")
    begun=datetime.now(timezone.utc).isoformat()
    print(begun," ".join(args),flush=True)
    with (directory/"train.log").open("w") as f:
        with subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,cwd=MICRO,
                              errors="replace") as p:
            for line in p.stdout:
                f.write(line)
                f.flush()
                if "step " in line or "val=" in line or "error" in line.lower() or "GEMM=" in line:
                    print(line.rstrip()[:220],flush=True)
    if p.returncode:
        raise RuntimeError(f"Training failed ({p.returncode}) in {directory}")
    log=(directory/"train.log").read_text()
    metrics=json.loads((directory/"metrics.jsonl").read_text())
    assert metrics["steps"]==STEPS and metrics["precision"]=="fp16" and metrics["seed"]==seed
    assert metrics["tokens"]==STEPS*16384 and math.isfinite(metrics["val_bpb"])
    assert save.stat().st_size==BASE.stat().st_size and "NaN/Inf" not in log
    assert f"prim_tr={source.read_bytes().count(bytes([0]))} " in log
    report=dict(spec=spec,start=begun,end=datetime.now(timezone.utc).isoformat(),model_sha=digest(save),
                val_bpb=metrics["val_bpb"],train_sec=metrics["train_sec"])
    manifest.write_text(json.dumps(report,indent=2)+"\n")
    print(f"{arm} seed {seed} val={metrics['val_bpb']} t={metrics['train_sec']}s",flush=True)


if __name__=="__main__":
    api=argparse.ArgumentParser()
    api.add_argument("seeds",nargs="+",type=int)
    api.add_argument("--arms",nargs="+",default=["balanced","copy"])
    cfg=api.parse_args()
    subprocess.run(["sha256sum","--quiet","-c","runs/v12/sets/inputs.sha256"],cwd=MICRO,check=True)
    assert not json.loads((OUT/"reference_audit.json").read_text())["failures"]
    for i,s in enumerate(cfg.seeds):
        for arm in cfg.arms[::(-1 if i%2 else 1)]:
            train(arm,s)
