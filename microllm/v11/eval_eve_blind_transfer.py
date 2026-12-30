#!/usr/bin/env python3
"""Secondary 14-prompt mixture at 16 draws, with Eve's archived prompts.

This includes follow-up hints. Use eve_replay.py for the matched 15-prompt
comparison. The old 14-prompt protocol retains its own decoding settings.
"""
from pathlib import Path
import subprocess
import tempfile

from audit_grounding import MICRO, checkpoint
from eve_replay import EVIDENCE, read_draws
from grounding_grade import run_unique

CODE_BIN = MICRO / "runs/v8/build/code_v8_mem"

EVE_TASKS = [
    "max", "absdiff", "code_absdiff", "clamp", "pow2", "rotl",
    "r30cell", "r30_cold", "r30_helpers",
    "sum", "sum_example", "xor_after_sum", "prod_after_sum", "count_big2",
]

CKPTS = [
    ("Coder-v3",checkpoint("Coder-v3")),
    ("SpecGnd-CPU-737K",checkpoint("Suffix-737K")),
    ("SpecGnd-GPU-41M",checkpoint("SpecGnd-41M")),
]


def main():
    archive=read_draws(EVIDENCE/"draws.json.gz")
    items=[(k,archive[k]["prompt"],archive[k]["tests"]) for k in EVE_TASKS]
    prompts=[p for _,p,_ in items]
    draws=16
    results={}
    jobs={}
    for cname,cpath in CKPTS:
        with tempfile.TemporaryDirectory(prefix="eve_tr_") as td:
            pbin,obin=Path(td)/"p.bin",Path(td)/"o.bin"
            pbin.write_bytes(b"\x00".join(p.encode() for p in prompts)+b"\x00")
            subprocess.run(
                [CODE_BIN,cpath,pbin,obin,"--mem-mode","0","--penalty","1.00",
                 "--policy","1","--draws",str(draws),"--seed","77","--threads","12"],
                cwd=MICRO,check=True,capture_output=True,
            )
            frames=obin.read_bytes().split(b"\0")
            assert frames.pop()==b"" and len(frames)==len(items)*draws
            jobs[cname]=[(pr+frames[ti*draws+d].decode("utf-8","replace").rstrip(),tst)
                         for ti,(_,pr,tst) in enumerate(items) for d in range(draws)]

    grades=run_unique(job for batch in jobs.values() for job in batch)
    print(f"{len(grades)} distinct programs with tests for {sum(map(len,jobs.values()))} draws")
    for cname,batch in jobs.items():
        verdicts=[grades[j][0] for j in batch]
        assert "limit" not in verdicts
        per_task = {}
        for ti, (nm, _, _) in enumerate(items):
            sub = verdicts[ti * draws : (ti + 1) * draws]
            nc = sum(1 for v in sub if v in ("PASS","wrong","trap","timeout"))
            np = sum(1 for v in sub if v == "PASS")
            gp = 1 if sub[0] == "PASS" else 0
            per_task[nm] = (nc, np, gp)
        results[cname] = per_task

    cnames = list(results.keys())
    print(f"\n{'='*96}\nSECONDARY MIX OF 14 EVE PROMPTS INCLUDING FOLLOW-UPS (16 draws/task, bare, pen=1.00)\n{'='*96}")
    hdr = f"{'Task':16s}" + "".join(f" | {c:>22s}" for c in cnames)
    print(hdr)
    print("-" * len(hdr))
    tots = {c: [0, 0, 0, 0] for c in cnames}
    for nm in EVE_TASKS:
        row = f"{nm:16s}"
        for c in cnames:
            nc, np, gp = results[c][nm]
            tots[c][0] += nc; tots[c][1] += np; tots[c][2] += gp; tots[c][3] += (1 if np > 0 else 0)
            gmark = "*" if gp else " "
            row += f" | cmp={nc:2d} PASS={np:2d}/16{gmark}  "
        print(row)
    print("-" * len(hdr))
    tot_row = f"{'TOTAL (224 dr)':16s}"
    for c in cnames:
        nc, np, gp, slv = tots[c]
        tot_row += f" | c={nc:3d} P={np:3d} g={gp:2d} ({slv:2d}/14)"
    print(tot_row)


if __name__ == "__main__":
    main()
