"""Fast GPU Batch Evaluator for V15_RichBlood_41M + Engine v2 across 4 Suites:
  1. 12-Task Brand-New Unseen Rich-Blood Held-Out Suite (struct, enum/match, FSM, Map, Set, Bytes,
     stack parser, bit-packing, multi-fn composition — audited on BOTH public & unseen hidden tests!)
  2. 16-Task Real-Blood Trustworthiness Suite (R1 + R2, audited on unseen hidden_tests)
  3. 31 Canonical Eve Round 1 Tasks (1-shot greedy, pure-greedy KV 3r, 16x1, 8x2, 4x4)
  4. V11 6-Function Formula BPB (form_macro, form_micro, eng_macro, rule30_form)
"""
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MICRO = Path(__file__).resolve().parents[1]
ROOT = MICRO.parent
GPU_BIN = MICRO / "runs/v15/build/kv_blood_gpu"
EVE_R1 = ROOT / "evidence/v13/eve_blind/traces.jsonl"

sys.path.insert(0, str(MICRO / "v14"))
import eval_v14_kvloop as ev14


# 12 brand-new unseen Rich-Blood tasks (zero overlap with V15 train pack OR Eve benches!)
UNSEEN_RICH_12 = [
    {
        "name": "zone_union_gap",
        "prompt": (
            "namespace sandbox\n\n"
            "pub struct Zone {\n    pub a: i64\n    pub b: i64\n}\n\n"
            "/// Return the distance between disjoint zones `u` and `v`, or 0 if they touch or overlap.\n"
            "pub fn zone_gap(u: Zone, v: Zone) -> u64 {\n"
        ),
        "pub_tests": 'test "pub" {\n    assert(zone_gap(Zone { a: 0, b: 3 }, Zone { a: 7, b: 10 }) == 4u64)\n    assert(zone_gap(Zone { a: 0, b: 5 }, Zone { a: 3, b: 8 }) == 0u64)\n}\n',
        "hid_tests": 'test "hid" {\n    assert(zone_gap(Zone { a: 10, b: 12 }, Zone { a: 1, b: 4 }) == 6u64)\n    assert(zone_gap(Zone { a: -5, b: -1 }, Zone { a: 2, b: 6 }) == 3u64)\n    assert(zone_gap(Zone { a: 0, b: 4 }, Zone { a: 4, b: 9 }) == 0u64)\n}\n',
    },
    {
        "name": "ledger_net_balance",
        "prompt": (
            "namespace sandbox\n\n"
            "pub enum Tx {\n    Deposit(u64)\n    Withdraw(u64)\n    Fee { base: u64, pct: u64 }\n}\n\n"
            "/// Compute net signed balance: Deposit adds, Withdraw subtracts, Fee subtracts `base + pct`.\n"
            "pub fn ledger_net(txs: [Tx]) -> i64 {\n"
        ),
        "pub_tests": 'test "pub" {\n    assert(ledger_net([.Deposit(100), .Withdraw(30), .Fee { base: 2, pct: 3 }]) == 65)\n}\n',
        "hid_tests": 'test "hid" {\n    assert(ledger_net([]) == 0)\n    assert(ledger_net([.Withdraw(50), .Fee { base: 1, pct: 4 }, .Deposit(20)]) == -35)\n}\n',
    },
    {
        "name": "alarm_fsm_trips",
        "prompt": (
            "namespace sandbox\n\n"
            "pub enum Alarm {\n    Disarmed\n    Armed\n    Ringing\n}\n\n"
            "pub enum Ev {\n    Arm\n    Sensor\n    Reset\n}\n\n"
            "/// Starting `.Disarmed`: `.Arm` in `.Disarmed` -> `.Armed`; `.Sensor` in `.Armed` -> `.Ringing` (counts as a trip); `.Reset` -> `.Disarmed`. Return total trips.\n"
            "pub fn count_alarm_trips(evs: [Ev]) -> u64 {\n"
        ),
        "pub_tests": 'test "pub" {\n    assert(count_alarm_trips([.Sensor, .Arm, .Sensor, .Sensor, .Reset, .Arm, .Sensor]) == 2u64)\n}\n',
        "hid_tests": 'test "hid" {\n    assert(count_alarm_trips([]) == 0u64)\n    assert(count_alarm_trips([.Arm, .Reset, .Sensor]) == 0u64)\n    assert(count_alarm_trips([.Arm, .Sensor, .Reset, .Arm, .Sensor, .Reset, .Arm, .Sensor]) == 3u64)\n}\n',
    },
    {
        "name": "set_disjoint_check",
        "prompt": (
            "namespace sandbox\n\n"
            "/// Return true iff slices `a` and `b` have NO element in common (using `Set<u64>`).\n"
            "pub fn slices_disjoint(a: [u64], b: [u64]) -> bool {\n"
        ),
        "pub_tests": 'test "pub" {\n    assert(slices_disjoint([1u64, 2u64], [3u64, 4u64]))\n    assert(!slices_disjoint([1u64, 5u64], [5u64, 9u64]))\n}\n',
        "hid_tests": 'test "hid" {\n    assert(slices_disjoint([], [1u64]))\n    assert(slices_disjoint([10u64, 20u64, 30u64], [11u64, 21u64]))\n    assert(!slices_disjoint([7u64, 8u64, 9u64], [1u64, 2u64, 7u64]))\n}\n',
    },
    {
        "name": "map_count_exact_two",
        "prompt": (
            "namespace sandbox\n\n"
            "/// Count how many distinct values in `xs` appear EXACTLY twice (using `Map<u64, u64>`).\n"
            "pub fn count_exact_pairs(xs: [u64]) -> u64 {\n"
        ),
        "pub_tests": 'test "pub" {\n    assert(count_exact_pairs([1u64, 2u64, 1u64, 3u64, 3u64, 3u64, 4u64, 4u64]) == 2u64)\n}\n',
        "hid_tests": 'test "hid" {\n    assert(count_exact_pairs([]) == 0u64)\n    assert(count_exact_pairs([5u64, 5u64, 5u64]) == 0u64)\n    assert(count_exact_pairs([9u64, 8u64, 9u64, 8u64, 7u64]) == 2u64)\n}\n',
    },
    {
        "name": "map_weighted_lookup",
        "prompt": (
            "namespace sandbox\n\n"
            "/// For each key `k` in `keys`, add `m.lookup(k) ?? 1` to the sum (missing keys contribute 1).\n"
            "pub fn sum_or_one(m: Map<str, u64>, keys: [str]) -> u64 {\n"
        ),
        "pub_tests": 'test "pub" {\n    let m: Map<str, u64> = Map.new()\n    m.insert("x", 10)\n    assert(sum_or_one(m, ["x", "y", "x"]) == 21u64)\n}\n',
        "hid_tests": 'test "hid" {\n    let m: Map<str, u64> = Map.new()\n    m.insert("a", 0)\n    assert(sum_or_one(m, ["a", "b", "c"]) == 2u64)\n    assert(sum_or_one(m, []) == 0u64)\n}\n',
    },
    {
        "name": "bytes_to_base4",
        "prompt": (
            "namespace sandbox\n\n"
            "/// Format `x: u64` in base 4 using digits `'0'..'3'` (0 formats as `\"0\"`).\n"
            "pub fn u64_to_base4(x: u64) -> str {\n"
        ),
        "pub_tests": 'test "pub" {\n    assert(u64_to_base4(0u64) == "0")\n    assert(u64_to_base4(14u64) == "32")\n}\n',
        "hid_tests": 'test "hid" {\n    assert(u64_to_base4(1u64) == "1")\n    assert(u64_to_base4(16u64) == "100")\n    assert(u64_to_base4(255u64) == "3333")\n}\n',
    },
    {
        "name": "bytes_ipv4_fmt",
        "prompt": (
            "namespace sandbox\n\n"
            "/// Format 4 octets `(a, b, c, d)` as dotted decimal `\"a.b.c.d\"` using `std.bytes.Bytes`.\n"
            "pub fn fmt_ipv4(a: u8, b: u8, c: u8, d: u8) -> str {\n"
        ),
        "pub_tests": 'test "pub" {\n    assert(fmt_ipv4(127u8, 0u8, 0u8, 1u8) == "127.0.0.1")\n}\n',
        "hid_tests": 'test "hid" {\n    assert(fmt_ipv4(0u8, 0u8, 0u8, 0u8) == "0.0.0.0")\n    assert(fmt_ipv4(192u8, 168u8, 1u8, 255u8) == "192.168.1.255")\n}\n',
    },
    {
        "name": "bytes_invert_case",
        "prompt": (
            "namespace sandbox\n\n"
            "/// Swap ASCII uppercase and lowercase letters in `s`, leaving all other bytes unchanged.\n"
            "pub fn swap_ascii_case(s: str) -> str {\n"
        ),
        "pub_tests": 'test "pub" {\n    assert(swap_ascii_case("AbC-12z!") == "aBc-12Z!")\n}\n',
        "hid_tests": 'test "hid" {\n    assert(swap_ascii_case("") == "")\n    assert(swap_ascii_case("Blood_0.26") == "bLOOD_0.26")\n}\n',
    },
    {
        "name": "stack_max_depth",
        "prompt": (
            "namespace sandbox\n\n"
            "/// Return the maximum nesting depth of `'('` and `')'` in `s`, or `.None` if unbalanced.\n"
            "pub fn max_paren_depth(s: str) -> Option<u64> {\n"
        ),
        "pub_tests": 'test "pub" {\n    assert((max_paren_depth("a(b(c)d)e") ?? 99u64) == 2u64)\n    assert(max_paren_depth(")(").is_none())\n}\n',
        "hid_tests": 'test "hid" {\n    assert((max_paren_depth("") ?? 99u64) == 0u64)\n    assert((max_paren_depth("((()))()") ?? 99u64) == 3u64)\n    assert(max_paren_depth("(()").is_none())\n}\n',
    },
    {
        "name": "bitpack_556",
        "prompt": (
            "namespace sandbox\n\n"
            "/// Pack top 5 bits of `a`, top 5 bits of `b`, and top 6 bits of `c` into a `u16`: `(a5 << 11) | (b5 << 6) | c6`.\n"
            "pub fn pack_556(a: u8, b: u8, c: u8) -> u16 {\n"
        ),
        "pub_tests": 'test "pub" {\n    assert(pack_556(255u8, 0u8, 0u8) == 0xf800u16)\n    assert(pack_556(0u8, 255u8, 0u8) == 0x07c0u16)\n    assert(pack_556(0u8, 0u8, 255u8) == 0x003fu16)\n}\n',
        "hid_tests": 'test "hid" {\n    assert(pack_556(255u8, 255u8, 255u8) == 0xffffu16)\n    assert(pack_556(0u8, 0u8, 0u8) == 0u16)\n    assert(pack_556(0x80u8, 0x80u8, 0x80u8) == ((16u16 << 11) | (16u16 << 6) | 32u16))\n}\n',
    },
    {
        "name": "helper_comp_tax",
        "prompt": (
            "namespace sandbox\n\n"
            "pub struct Line {\n    pub qty: u64\n    pub cost: u64\n    pub taxable: bool\n}\n\n"
            "pub fn line_gross(l: Line) -> u64 {\n"
            "    let sub = l.qty * l.cost\n"
            "    if l.taxable { sub + (sub / 10) } else { sub }\n"
            "}\n\n"
            "/// Return the total gross amount across `lines` using `line_gross`.\n"
            "pub fn invoice_total(lines: [Line]) -> u64 {\n"
        ),
        "pub_tests": 'test "pub" {\n    assert(invoice_total([Line { qty: 2, cost: 50, taxable: true }, Line { qty: 3, cost: 10, taxable: false }]) == 140u64)\n}\n',
        "hid_tests": 'test "hid" {\n    assert(invoice_total([]) == 0u64)\n    assert(invoice_total([Line { qty: 1, cost: 200, taxable: true }]) == 220u64)\n}\n',
    },
]


def run_gpu_batch(ckpt: Path, jobs, branches: int, rounds: int, max_tokens: int = 800):
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        in_p = tdp / "in.jsonl"
        out_p = tdp / "out.jsonl"
        in_p.write_text("".join(json.dumps(j) + "\n" for j in jobs))
        subprocess.run([
            str(GPU_BIN), "--load", str(ckpt),
            "--batch-jsonl", str(in_p), "--out-jsonl", str(out_p),
            "--branches", str(branches), "--rounds", str(rounds),
            "--max-tokens", str(max_tokens), "--seed", "42",
        ], check=True, stderr=subprocess.DEVNULL)
        return [json.loads(l) for l in open(out_p) if l.strip()]


def verify_hidden(prompt: str, draft: str, hid_tests: str) -> bool:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "package.blood").write_text('Package {\n    name: "sandbox"\n    version: "0.1.0"\n}\n')
        (tdp / "lib.blood").write_text(prompt + draft + "\n\n" + hid_tests)
        r = subprocess.run(["blood", "test", "--engine", "native", "--timeout", "4", "--format=compact"],
                           cwd=tdp, capture_output=True, text=True)
        return r.returncode == 0


def eval_hidden_rows(tasks_by_id, traces):
    def check_one(tr):
        if tr["status"] != "PASS":
            return (tr["id"], False, False)
        t = tasks_by_id[tr["id"]]
        ok = verify_hidden(t["prompt"], tr["best_draft"], t["hid_tests"])
        return (tr["id"], True, ok)

    with ThreadPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(check_one, traces))
    pub = sum(1 for _, p, _ in res if p)
    hid = sum(1 for _, _, h in res if h)
    names = [nm for nm, _, h in res if h]
    return pub, hid, names


def main():
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else (MICRO / "runs/v15/v15_richblood_41m/model.bin")
    tag = sys.argv[2] if len(sys.argv) > 2 else ckpt.parent.name
    print(f"================ V15 FULL GPU EVAL: {tag} ================")
    t0 = time.perf_counter()
    summary = {"tag": tag, "ckpt": str(ckpt)}

    # 1. 12-Task Unseen Rich-Blood Suite
    rich_by_id = {t["name"]: t for t in UNSEEN_RICH_12}
    rich_jobs = [{"id": t["name"], "prompt": t["prompt"], "tests": t["pub_tests"]} for t in UNSEEN_RICH_12]
    summary["rich12"] = {}
    for lbl, br, rd in [("g1", 1, 1), ("g3", 1, 3), ("b8r2", 8, 2), ("b16r1", 16, 1)]:
        tr = run_gpu_batch(ckpt, rich_jobs, br, rd)
        pub, hid, names = eval_hidden_rows(rich_by_id, tr)
        saved = sum(r["naive_reprefill_bytes_saved"] for r in tr)
        summary["rich12"][lbl] = {"pub": pub, "hid": hid, "names": names, "saved_bytes": saved}
        print(f"  [Rich-12 {lbl:5s}] pub={pub:2d}/12  TRUE(hidden)={hid:2d}/12  saved={saved:,}B  solved={names}")

    # 2. 16-Task Real-Blood Suite (R1 + R2)
    s16_by_id = {t["name"]: {"prompt": t["prompt"], "hid_tests": t["hidden"]} for t in ev14.SUITE_16}
    s16_jobs = [{"id": t["name"], "prompt": t["prompt"], "tests": t["public"]} for t in ev14.SUITE_16]
    summary["suite16"] = {}
    for lbl, br, rd in [("g1", 1, 1), ("g3", 1, 3), ("b8r2", 8, 2), ("b16r1", 16, 1)]:
        tr = run_gpu_batch(ckpt, s16_jobs, br, rd)
        pub, hid, names = eval_hidden_rows(s16_by_id, tr)
        saved = sum(r["naive_reprefill_bytes_saved"] for r in tr)
        summary["suite16"][lbl] = {"pub": pub, "hid": hid, "names": names, "saved_bytes": saved}
        print(f"  [Suite-16 {lbl:5s}] pub={pub:2d}/16  TRUE(hidden)={hid:2d}/16  saved={saved:,}B")

    # 3. 31 Canonical Eve Round 1 Tasks
    eve_seen = {}
    for line in open(EVE_R1):
        r = json.loads(line)
        t = r["task"]
        if t in eve_seen or "b'" in (r.get("tests") or ""):
            continue
        eve_seen[t] = {"id": t, "prompt": r["prompt"], "tests": r.get("tests") or ""}
    eve_jobs = list(eve_seen.values())
    summary["eve31"] = {}
    for lbl, br, rd in [("g1", 1, 1), ("g3", 1, 3), ("b8r2", 8, 2), ("b16r1", 16, 1), ("b4r4", 4, 4)]:
        tr = run_gpu_batch(ckpt, eve_jobs, br, rd)
        passed = [r["id"] for r in tr if r["status"] == "PASS"]
        rescues = [(r["id"], r["solved_branch"], r["solved_round"]) for r in tr if r["status"] == "PASS" and r["solved_round"] > 0]
        saved = sum(r["naive_reprefill_bytes_saved"] for r in tr)
        summary["eve31"][lbl] = {"pass": len(passed), "saved_bytes": saved, "rescues": rescues, "names": passed}
        print(f"  [Eve-31  {lbl:5s}] PASS={len(passed):2d}/31  kv_rescues={len(rescues)}  saved={saved:,}B")

    # 4. V11 6-Function Formula BPB
    summary["v11_bpb"] = ev14.eval_v11_bpb(tag, ckpt)

    out_path = MICRO / f"runs/v15/eval_{tag}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {out_path.relative_to(MICRO)}")


if __name__ == "__main__":
    main()
