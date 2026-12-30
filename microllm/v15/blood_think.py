#!/usr/bin/env python3
"""Blood 0.0.26 code generation CLI with V15 GPU Live KV-Closure Compiler Loop + Helper.

Modes:
  - think    : (default) helper if confident, else live KV-closure Blood compiler thinking loop
               (`kv_blood_gpu` on RTX 5050 CUDA graphs with automatic CPU fallback `kv_blood_loop_v2`:
               800 B body cap, rich Blood 0.0.26 assertion-line & timeout diagnostics, draft verdict
               cache, shared-KV prompt-snapshot branching, and adaptive repeat escape).
  - auto     : 1-shot helper if confident else 1-shot neural (backward-compatible with play.sh).
  - neural   : 1-shot pure neural generation only.
  - daughter : helper only (exits 2 cleanly on decline).
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

MICRO = Path(__file__).resolve().parents[1]
KV_GPU = MICRO / "runs/v15/build/kv_blood_gpu"
KV_CPU = MICRO / "runs/v15/build/kv_blood_loop_v2"
GEN_CPU = MICRO / "v11/gen_cpu"
DEFAULT_CKPT = MICRO / "runs/v15_2/v15_2_grokrich_41m/model.bin"
DAUGHTER_STATE = MICRO / "runs/v12_push/daughter_v2.json"

sys.path.insert(0, str(MICRO / "v12_push"))
from general_daughter import predict_general, Decline


def run_batch(args):
    """Same routing and settings as single think mode: helper if confident, else the GPU KV loop."""
    rows = [json.loads(ln) for ln in open(args.batch_jsonl) if ln.strip()]
    if len({str(r["id"]) for r in rows}) != len(rows):
        sys.exit("batch ids must be unique")
    state = json.loads(DAUGHTER_STATE.read_text())
    done, todo = {}, []
    for r in rows:
        try:
            res = predict_general(r["prompt"], state, oov_guard=True)
            if not res["abstained"]:
                done[str(r["id"])] = {"id": str(r["id"]), "status": "HELPER", "best_draft": res["body"]}
                continue
        except Decline:
            pass
        todo.append({"id": str(r["id"]), "prompt": r["prompt"], "tests": r.get("tests", "")})
    with tempfile.TemporaryDirectory() as d:
        procs = []
        for i in range(min(max(args.shards, 1), len(todo))):
            inp, out = Path(d) / f"{i}.in", Path(d) / f"{i}.out"
            part = todo[i::max(args.shards, 1)]
            inp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part))
            cmd = [str(KV_GPU), "--load", str(args.ckpt), "--micro-dir", str(MICRO),
                   "--batch-jsonl", str(inp), "--out-jsonl", str(out),
                   "--rounds", str(args.rounds), "--branches", str(args.branches),
                   "--temp", str(args.temp), "--top-p", str(args.top_p),
                   "--seed", str(args.seed), "--max-tokens", str(args.max_tokens)]
            log = open(Path(d) / f"{i}.log", "w+")
            procs.append((subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log), out, log, part))
        for proc, out, log, part in procs:
            rc = proc.wait()
            got = [json.loads(ln) for ln in open(out)] if out.exists() else []
            if rc != 0 or len(got) != len(part):
                log.seek(0)
                print(f"batch shard failed rc={rc} ({len(got)}/{len(part)}): {log.read()[-600:]}", file=sys.stderr)
            done.update({g["id"]: g for g in got})
    with open(args.out_jsonl, "w") as f:
        f.writelines(json.dumps(done[str(r["id"])]) + "\n" for r in rows if str(r["id"]) in done)
    print(f"[batch] {len(done)}/{len(rows)} prompts -> {args.out_jsonl}", file=sys.stderr)
    return 0 if len(done) == len(rows) else 1


def main():
    p = argparse.ArgumentParser(description="41M local Blood model with V15 GPU live KV-closure compiler loop + helper")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", help="Prompt text ending at start of function body")
    src.add_argument("--file", help="Path to .blood prompt file")
    src.add_argument("--batch-jsonl", help="Many prompts at once: lines of {id, prompt, tests}. Use this for evals: "
                     "the model loads once per shard instead of once per prompt (think mode, GPU)")
    p.add_argument("--out-jsonl", help="Batch results, one JSON trace per prompt, body in best_draft")
    p.add_argument("--shards", type=int, default=5, help="Parallel batch processes (about 900 MiB VRAM each)")
    p.add_argument("--tests-file", help="Optional .blood test file for live VM test feedback inside KV loop")
    p.add_argument("--mode", choices=["think", "auto", "neural", "daughter"], default="think",
                   help="think (GPU live KV compiler loop, default), auto (1-shot), neural, or daughter")
    p.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="Checkpoint path")
    p.add_argument("--rounds", type=int, default=2, help="Max live KV compiler-feedback rounds (think mode)")
    p.add_argument("--branches", type=int, default=2, help="KV-forked branches from single prompt prefill (think mode)")
    p.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0.0 = greedy)")
    p.add_argument("--top-p", type=float, default=0.92, help="Nucleus top-p")
    p.add_argument("--rep-pen", type=float, default=1.0, help="4-byte repetition penalty (auto/neural modes)")
    p.add_argument("--seed", type=int, default=42, help="RNG seed")
    p.add_argument("--max-tokens", type=int, default=800, help="Max bytes per turn (default 800)")
    p.add_argument("--no-stop-brace", action="store_true", help="Do not stop at closing '}' (auto/neural)")
    p.add_argument("--cpu", action="store_true", help="Force zero-VRAM CPU KV-closure engine")
    p.add_argument("--json-out", help="Write full KV-loop JSON trace to this path (think mode)")
    p.add_argument("-v", "--verbose", action="store_true", help="Print live routing & KV-loop diagnostics to stderr")
    args = p.parse_args()

    if args.batch_jsonl:
        if not args.out_jsonl or args.mode != "think" or args.cpu:
            p.error("--batch-jsonl needs --out-jsonl, think mode and the GPU")
        sys.exit(run_batch(args))

    prompt = args.prompt if args.prompt is not None else Path(args.file).read_text()

    # Helper fast-path (when confident)
    if args.mode in ("think", "auto", "daughter"):
        state = json.loads(DAUGHTER_STATE.read_text())
        try:
            res = predict_general(prompt, state, oov_guard=True)
            if not res["abstained"] or args.mode == "daughter":
                body = res["body"]
                if not body.endswith("\n"):
                    body += "\n"
                if args.verbose:
                    print(f"[helper:{res['channel']} margin={res['margin']:.2f}]", file=sys.stderr)
                sys.stdout.write(body)
                return
        except Decline as e:
            if args.mode == "daughter":
                print(f"helper declined: {e}", file=sys.stderr)
                sys.exit(2)
            if args.verbose:
                print(f"[helper declined ({e}) -> {args.mode}]", file=sys.stderr)

    if args.mode == "think":
        with tempfile.NamedTemporaryFile("w", suffix=".blood", delete=False) as tf:
            tf.write(prompt)
            p_path = Path(tf.name)
        try:
            def build_cmd(bin_path):
                cmd = [
                    str(bin_path),
                    "--load", str(args.ckpt),
                    "--prompt-file", str(p_path),
                    "--rounds", str(args.rounds),
                    "--branches", str(args.branches),
                    "--temp", str(args.temp),
                    "--top-p", str(args.top_p),
                    "--seed", str(args.seed),
                    "--max-tokens", str(args.max_tokens),
                ]
                if bin_path == KV_GPU:
                    cmd.extend(["--micro-dir", str(MICRO)])
                if args.tests_file:
                    cmd.extend(["--tests-file", str(args.tests_file)])
                if args.json_out:
                    cmd.extend(["--json-out", str(args.json_out)])
                if args.verbose:
                    cmd.append("-v")
                return cmd

            if not args.cpu and KV_GPU.exists():
                proc = subprocess.run(build_cmd(KV_GPU), timeout=180, stderr=subprocess.PIPE, text=True)
                if args.verbose and proc.stderr:
                    for ln in proc.stderr.splitlines():
                        if not ln.startswith("[ckpt]"):
                            print(ln, file=sys.stderr)
                if proc.returncode == 0:
                    sys.exit(0)
                if args.verbose:
                    print(f"[kv_gpu rc={proc.returncode}, falling back to cpu]", file=sys.stderr)
            proc = subprocess.run(build_cmd(KV_CPU), timeout=180)
            sys.exit(proc.returncode)
        finally:
            p_path.unlink(missing_ok=True)
    else:
        cmd = [
            str(GEN_CPU),
            "--load", str(args.ckpt),
            "--prompt", prompt,
            "--temp", str(args.temp),
            "--top-p", str(args.top_p),
            "--rep-pen", str(args.rep_pen),
            "--seed", str(args.seed),
            "--max-tokens", str(args.max_tokens),
        ]
        if not args.no_stop_brace:
            cmd.append("--stop-brace")
        out = subprocess.check_output(cmd, timeout=90).decode("utf-8", "replace")
        sys.stdout.write(out)
        if not out.endswith("\n"):
            sys.stdout.write("\n")


if __name__ == "__main__":
    main()
