"""Fixed, resumable experiment manifest. Run from microllm via v8/Makefile."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

WORK = Path("runs/v8")
TRAIN = WORK / "train"
MODEL = {"small": "a", "wide": "a", "mid": "a"}
ARMS = {
    "small": [0, 100, 50],
    "wide": [0, 100, 50],
    "full": [0],
    "r8": [0],
    "r8bus": [0, 100, 50],
    "r4bus": [0],
}
SEEDS = [42, 137]

def variants():
    for family, attachments in ARMS.items():
        for seed in SEEDS:
            for use in attachments:
                yield family, seed, 64 if use else 0, use

def basename(family, seed, size, pct):
    return f"{family}_{seed}_{size}_{pct}"

def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def file_hashes(paths):
    return {str(f): digest(f) for f in paths}

def validate(record, deps):
    if not record.is_file():
        return False
    old = json.loads(record.read_text())
    if old["inputs"] != deps or old["outputs"] != file_hashes(old["outputs"]):
        raise RuntimeError(f"input or output has changed for {record}, archive this variant before repeating")
    return True

def submit(args, out, tool, inputs, suffixes):
    family, seed, size, pct = args
    key = basename(*args)
    exe = WORK / "build" / f"{tool}_{MODEL.get(family, 'v')}"
    out.mkdir(parents=True, exist_ok=True)
    done = out / f"{key}.json"
    fingerprint = file_hashes([exe, WORK / "data.sha256", WORK / "memory.sha256", *inputs])
    if validate(done, fingerprint):
        return
    print(f"start {tool} {key}", flush=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        dest = Path(tmp) / key
        cmd = [str(exe), *map(str, args), str(dest)]
        if tool != "fit":
            cmd += [str(TRAIN / key)]
        with open(f"{dest}.log", "w") as log:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True) as proc:
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    if line.startswith(("done ", "result ", "failure ", "error ")):
                        print(line.rstrip(), flush=True)
                code = proc.wait()
        if code:
            msg = Path(f"{dest}.log").read_text()
            (out / f"{key}.failed").write_text(msg)
            raise RuntimeError(f"{tool} exited {code}\n{msg[-1000:]}")
        outputs = []
        for ext in [*suffixes, ".log"]:
            dst = out / f"{key}{ext}"
            if dst.exists():
                raise RuntimeError(f"untracked output {dst}, archive first")
            os.rename(str(dest) + ext, dst)
            outputs.append(dst)
        artifact = {"inputs": fingerprint, "outputs": file_hashes(outputs), "args": args,
                    "threads": os.environ.get("OMP_NUM_THREADS")}
        (Path(tmp) / "record").write_text(json.dumps(artifact, indent=2) + "\n")
        (Path(tmp) / "record").rename(done)

def available():
    for args in variants():
        if (TRAIN / (basename(*args)+'.json')).exists():
            yield args

def score(args):
    stem = basename(*args)
    deps = [TRAIN / (stem + ext) for ext in (".f16", ".f32")]
    submit(args, WORK / "metrics", "score", deps,
           [".val.csv", ".test.csv", ".params.csv"])

def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("fit", "score", "study"):
        raise SystemExit("usage: study.py fit|score|study")
    mode = sys.argv[1]
    for args in variants():
        if mode != "score":
            submit(args, TRAIN, "fit", [], [".f16", ".f32"])
        if mode != "fit":
            if (TRAIN / (basename(*args)+'.json')).exists():
                score(args)
            else:
                print("pending", basename(*args), flush=True)

if __name__ == "__main__":
    main()
