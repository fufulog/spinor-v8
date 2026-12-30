#!/usr/bin/env python3
"""Interactive Blood code generation CLI: 41.2M Spinor-V7 + V12.5 Token-Level Daughter.

Runs completely on CPU (zero GPU VRAM needed) via `v11/gen_cpu` + `v12_push/general_daughter`.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

MICRO = Path(__file__).resolve().parents[1]
GEN_CPU = MICRO / "v11/gen_cpu"
DEFAULT_CKPT = MICRO / "runs/v12/train/balanced_s17/model.bin"
DAUGHTER_STATE = MICRO / "runs/v12_push/daughter_v2.json"

sys.path.insert(0, str(MICRO / "v12_push"))
from general_daughter import predict_general, Decline


def generate(prompt, ckpt=DEFAULT_CKPT, mode="auto", temp=0.0, top_p=0.92,
             rep_pen=1.0, seed=42, max_tokens=256, stop_brace=True, verbose=False):
    if mode in ("auto", "daughter"):
        state = json.loads(DAUGHTER_STATE.read_text())
        try:
            res = predict_general(prompt, state, oov_guard=True)
            if not res["abstained"] or mode == "daughter":
                if verbose:
                    print(
                        f"[daughter:{res['channel']} margin={res['margin']:.2f} abstained={res['abstained']}]",
                        file=sys.stderr,
                    )
                return res["body"], f"daughter:{res['channel']}"
            elif verbose:
                print(
                    f"[daughter abstained (margin={res['margin']:.2f}, oov_mod={res.get('oov_modified')}) -> neural fallback]",
                    file=sys.stderr,
                )
        except Decline as e:
            if mode == "daughter":
                raise
            if verbose:
                print(f"[daughter declined ({e}) -> neural]", file=sys.stderr)

    cmd = [
        str(GEN_CPU),
        "--load", str(ckpt),
        "--prompt", prompt,
        "--temp", str(temp),
        "--top-p", str(top_p),
        "--rep-pen", str(rep_pen),
        "--seed", str(seed),
        "--max-tokens", str(max_tokens),
    ]
    if stop_brace:
        cmd.append("--stop-brace")
    out = subprocess.check_output(cmd, timeout=60).decode("utf-8", "replace")
    return out, "neural"


def main():
    p = argparse.ArgumentParser(description="Generate Blood code with a 41M local model (+ optional lightweight local helper)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", help="Prompt text ending at the start of the function body")
    src.add_argument("--file", help="Path to a .blood prompt file")
    p.add_argument("--mode", choices=["auto", "neural", "daughter"], default="auto",
                   help="auto (helper when confident else neural), neural only, or helper only")
    p.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="Checkpoint path")
    p.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0.0 = greedy)")
    p.add_argument("--top-p", type=float, default=0.92, help="Nucleus top-p")
    p.add_argument("--rep-pen", type=float, default=1.0, help="4-byte repetition penalty (1.0 = off)")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for temp > 0")
    p.add_argument("--max-tokens", type=int, default=256, help="Max bytes to generate")
    p.add_argument("--no-stop-brace", action="store_true", help="Do not stop at closing '}'")
    p.add_argument("-v", "--verbose", action="store_true", help="Print routing decision to stderr")
    args = p.parse_args()

    prompt = args.prompt if args.prompt is not None else Path(args.file).read_text()
    try:
        out, route = generate(
            prompt,
            ckpt=Path(args.ckpt),
            mode=args.mode,
            temp=args.temp,
            top_p=args.top_p,
            rep_pen=args.rep_pen,
            seed=args.seed,
            max_tokens=args.max_tokens,
            stop_brace=not args.no_stop_brace,
            verbose=args.verbose,
        )
    except Decline as e:
        print(f"helper declined: {e}", file=sys.stderr)
        sys.exit(2)
    sys.stdout.write(out)
    if not out.endswith("\n"):
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
