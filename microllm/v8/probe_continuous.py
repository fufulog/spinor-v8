"""Exercise successive questions against one 256 KiB resident session."""
import argparse
import json
import random
import re
import time
from pathlib import Path

from kv_session import Session
from probe_256k import build_stream, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7349)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    capacity = 262144
    stream, entries = build_stream(capacity, args.seed)
    # Reserve space for every query and answer while retaining 256 KiB capacity.
    stream = stream[:253000]
    entries = [entry for entry in entries if entry[3] < len(stream) - 1024]
    random.Random(args.seed).shuffle(entries)
    report = {"seed": args.seed, "baseline": args.baseline, "checkpoint_sha256": digest(args.checkpoint.read_bytes()),
              "prefix_sha256": digest(stream), "cases": []}
    with Session(args.checkpoint, capacity, fp16=args.fp16) as session:
        report["session"] = session.info
        start = time.monotonic()
        for offset in range(0, len(stream), 8192):
            session.append(stream[offset:offset + 8192])
        report["prefill_seconds"] = time.monotonic() - start
        positions = [0, 65535, 65536, 131071, 131072, 196607, 196608]
        before = {pos: digest(session.row(pos)) for pos in positions}
        for name, field, begin, end in entries:
            query = f"\n/// Return the only field of p.\npub fn read_value(p: {name}) -> u64 {{\n    p."
            selected = None if args.baseline else session.turn(query)["focus"]
            if args.baseline:
                session.append(query)
            answer = session.generate(12)
            match = re.match(rb"[a-zA-Z_][a-zA-Z0-9_]*", answer)
            actual = match[0].decode("ascii") if match else ""
            case = {"name": name, "field": field, "actual": actual,
                    "correct": actual == field, "start": begin,
                    "selected": selected[0].decode() if selected else None,
                    "position": session.pos}
            report["cases"].append(case)
            print(json.dumps(case), flush=True)
        report["unchanged_rows"] = {str(pos): digest(session.row(pos)) == value
                                    for pos, value in before.items()}
        report["final_position"] = session.pos
    report["correct"] = sum(case["correct"] for case in report["cases"])
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"correct {report['correct']}/{len(report['cases'])}, rows {report['unchanged_rows']}", flush=True)


if __name__ == "__main__":
    main()
