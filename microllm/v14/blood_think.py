#!/usr/bin/env python3
"""Blood 0.0.25 code generation CLI with Live KV-Closure Compiler Thinking Loop + Daughter.

Modes:
  - think    : (default) helper if confident+verified, else live KV-closure Blood compiler
               thinking loop (`kv_blood_loop`: triggers `blood check` + optional VM `blood test`
               the exact byte `}` closes depth 0, streaming diagnostics back into the live KV
               state with zero re-prefill).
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
KV_LOOP = MICRO / "runs/v14/build/kv_blood_loop"
GEN_CPU = MICRO / "v11/gen_cpu"
DEFAULT_CKPT = MICRO / "runs/v14/v14_kvloop_41m/model.bin"
DAUGHTER_STATE = MICRO / "runs/v12_push/daughter_v2.json"

sys.path.insert(0, str(MICRO / "v12_push"))
from general_daughter import predict_general, Decline


def main():
    p = argparse.ArgumentParser(description="41M local Blood model with live KV-closure compiler loop + helper")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", help="Prompt text ending at start of function body")
    src.add_argument("--file", help="Path to .blood prompt file")
    p.add_argument("--tests-file", help="Optional .blood test file for live VM test feedback inside KV loop")
    p.add_argument("--mode", choices=["think", "auto", "neural", "daughter"], default="think",
                   help="think (live KV compiler loop, default), auto (1-shot), neural, or daughter")
    p.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="Checkpoint path")
    p.add_argument("--rounds", type=int, default=3, help="Max live KV compiler-feedback rounds (think mode)")
    p.add_argument("--branches", type=int, default=1, help="KV-forked branches from single prompt prefill (think mode)")
    p.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0.0 = greedy)")
    p.add_argument("--top-p", type=float, default=0.92, help="Nucleus top-p")
    p.add_argument("--rep-pen", type=float, default=1.0, help="4-byte repetition penalty (auto/neural modes)")
    p.add_argument("--seed", type=int, default=42, help="RNG seed")
    p.add_argument("--max-tokens", type=int, default=240, help="Max bytes per turn")
    p.add_argument("--no-stop-brace", action="store_true", help="Do not stop at closing '}' (auto/neural)")
    p.add_argument("--json-out", help="Write full KV-loop JSON trace to this path (think mode)")
    p.add_argument("-v", "--verbose", action="store_true", help="Print live routing & KV-loop diagnostics to stderr")
    args = p.parse_args()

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
            cmd = [
                str(KV_LOOP),
                "--load", str(args.ckpt),
                "--prompt-file", str(p_path),
                "--rounds", str(args.rounds),
                "--branches", str(args.branches),
                "--temp", str(args.temp),
                "--top-p", str(args.top_p),
                "--seed", str(args.seed),
                "--max-tokens", str(args.max_tokens),
            ]
            if args.tests_file:
                cmd.extend(["--tests-file", str(args.tests_file)])
            if args.json_out:
                cmd.extend(["--json-out", str(args.json_out)])
            if args.verbose:
                cmd.append("-v")
            proc = subprocess.run(cmd, timeout=180)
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
        out = subprocess.check_output(cmd, timeout=60).decode("utf-8", "replace")
        sys.stdout.write(out)
        if not out.endswith("\n"):
            sys.stdout.write("\n")


if __name__ == "__main__":
    main()
