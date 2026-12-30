"""V13 Real-Blood Play Lab — Round 1: Observe how 41.2M Spinor + Daughter thinks, dreams, and fails on real Blood 0.0.25."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

MICRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MICRO / "v11"))
sys.path.insert(0, str(MICRO / "v12_push"))

from grounding_grade import grade
from general_daughter import predict_general, Decline

GEN_CPU = MICRO / "v11/gen_cpu"
OUT = MICRO / "runs/v13_play"
OUT.mkdir(parents=True, exist_ok=True)
DAUGHTER_STATE = json.loads((MICRO / "runs/v12_push/daughter_v2.json").read_text())

HDR = "namespace sandbox\n\n"

TASKS = [
    dict(
        name="max_run_byte",
        sig="pub fn max_run_byte(xs: [u8], target: u8) -> u64 {\n",
        prose="/// Return the length of the longest contiguous run of `target` bytes in `xs`.\n",
        std_hint="/// Track cur: u64 = 0 and best: u64 = 0; loop `for b in xs`, if b == target increment cur and update best, else cur = 0.\n",
        sibling=(
            "/// Count occurrences of `target` in `xs`.\n"
            "pub fn count_byte(xs: [u8], target: u8) -> u64 {\n"
            "    let n: u64 = 0\n"
            "    for b in xs {\n"
            "        if b == target {\n"
            "            n += 1\n"
            "        }\n"
            "    }\n"
            "    n\n}\n\n"
            "/// Return the length of the longest contiguous run of `target` bytes in `xs`.\n"
        ),
        ref=(
            "    let cur: u64 = 0\n"
            "    let best: u64 = 0\n"
            "    for b in xs {\n"
            "        if b == target {\n"
            "            cur += 1\n"
            "            if cur > best {\n"
            "                best = cur\n"
            "            }\n"
            "        } else {\n"
            "            cur = 0\n"
            "        }\n"
            "    }\n"
            "    best\n}\n"
        ),
        tests=(
            'test "max_run" {\n'
            '    assert(max_run_byte([], 1u8) == 0u64)\n'
            '    assert(max_run_byte([1u8, 1u8, 2u8, 1u8, 1u8, 1u8], 1u8) == 3u64)\n'
            '    assert(max_run_byte([2u8, 3u8, 4u8], 1u8) == 0u64)\n'
            '    assert(max_run_byte([5u8, 5u8, 5u8, 5u8], 5u8) == 4u64)\n'
            '    assert(max_run_byte([1u8, 2u8, 1u8, 2u8, 1u8], 1u8) == 1u64)\n'
            '}\n'
        ),
    ),
    dict(
        name="count_leading_spaces",
        sig="pub fn count_leading_spaces(s: str) -> u64 {\n",
        prose="/// Count the number of leading ASCII space (' ', 32u8) bytes at the start of `s`.\n",
        std_hint="/// Use s.len() and s.byte(i) == 32u8 in a `while i < s.len() && s.byte(i) == 32u8` loop, returning i.\n",
        sibling=(
            "/// Count total ASCII spaces in `s`.\n"
            "pub fn count_spaces(s: str) -> u64 {\n"
            "    let n: u64 = 0\n"
            "    for i in 0..s.len() {\n"
            "        if s.byte(i) == 32u8 {\n"
            "            n += 1\n"
            "        }\n"
            "    }\n"
            "    n\n}\n\n"
            "/// Count only leading ASCII spaces at the start of `s`.\n"
        ),
        ref=(
            "    let i: u64 = 0\n"
            "    while i < s.len() && s.byte(i) == 32u8 {\n"
            "        i += 1\n"
            "    }\n"
            "    i\n}\n"
        ),
        tests=(
            'test "leading_spaces" {\n'
            '    assert(count_leading_spaces("") == 0u64)\n'
            '    assert(count_leading_spaces("abc") == 0u64)\n'
            '    assert(count_leading_spaces("   abc  ") == 3u64)\n'
            '    assert(count_leading_spaces("    ") == 4u64)\n'
            '    assert(count_leading_spaces(" a") == 1u64)\n'
            '}\n'
        ),
    ),
    dict(
        name="strip_prefix_or_same",
        sig="pub fn strip_prefix_or_same(s: str, prefix: str) -> str {\n",
        prose="/// If `s` starts with `prefix`, return `s` without that leading prefix; otherwise return a clone of `s`.\n",
        std_hint="/// If s.starts_with(prefix) { s[prefix.len()..s.len()].clone() } else { s.clone() }.\n",
        sibling=(
            "/// If `s` ends with `suffix`, return `s` without that trailing suffix; otherwise return a clone of `s`.\n"
            "pub fn strip_suffix_or_same(s: str, suffix: str) -> str {\n"
            "    if s.ends_with(suffix) {\n"
            "        s[0..s.len() - suffix.len()].clone()\n"
            "    } else {\n"
            "        s.clone()\n"
            "    }\n}\n\n"
            "/// If `s` starts with `prefix`, return `s` without that leading prefix; otherwise return a clone of `s`.\n"
        ),
        ref=(
            "    if s.starts_with(prefix) {\n"
            "        s[prefix.len()..s.len()].clone()\n"
            "    } else {\n"
            "        s.clone()\n"
            "    }\n}\n"
        ),
        tests=(
            'test "strip_prefix" {\n'
            '    assert(strip_prefix_or_same("blood_lang", "blood_") == "lang")\n'
            '    assert(strip_prefix_or_same("hello", "world") == "hello")\n'
            '    assert(strip_prefix_or_same("abc", "") == "abc")\n'
            '    assert(strip_prefix_or_same("ab", "abc") == "ab")\n'
            '    assert(strip_prefix_or_same("same", "same") == "")\n'
            '}\n'
        ),
    ),
    dict(
        name="filter_gt",
        sig="pub fn filter_gt(xs: [u64], thresh: u64) -> Vec<u64> {\n",
        prose="/// Return a new Vec containing all elements of `xs` strictly greater than `thresh`, in order.\n",
        std_hint="/// let out: Vec<u64> = []; for x in xs { if x > thresh { out.push(x) } }; out.\n",
        sibling=(
            "/// Return a new Vec containing all nonzero elements of `xs`, in order.\n"
            "pub fn filter_nonzero(xs: [u64]) -> Vec<u64> {\n"
            "    let out: Vec<u64> = []\n"
            "    for x in xs {\n"
            "        if x != 0 {\n"
            "            out.push(x)\n"
            "        }\n"
            "    }\n"
            "    out\n}\n\n"
            "/// Return a new Vec containing all elements of `xs` strictly greater than `thresh`, in order.\n"
        ),
        ref=(
            "    let out: Vec<u64> = []\n"
            "    for x in xs {\n"
            "        if x > thresh {\n"
            "            out.push(x)\n"
            "        }\n"
            "    }\n"
            "    out\n}\n"
        ),
        tests=(
            'test "t_filter_gt" {\n'
            '    let r0 = filter_gt([], 5u64)\n'
            '    assert(r0.len() == 0u64)\n'
            '    let r1 = filter_gt([1u64, 5u64, 6u64, 3u64, 9u64], 5u64)\n'
            '    assert(r1.len() == 2u64 && r1[0] == 6u64 && r1[1] == 9u64)\n'
            '    let r2 = filter_gt([2u64, 3u64], 10u64)\n'
            '    assert(r2.len() == 0u64)\n'
            '}\n'
        ),
    ),
    dict(
        name="find_first_eq",
        sig="pub fn find_first_eq(xs: [u64], want: u64) -> Option<u64> {\n",
        prose="/// Return .Some(index) of the first element in `xs` equal to `want`, or .None if absent.\n",
        std_hint="/// Loop `for i in 0..xs.len()`, if xs[i] == want { return .Some(i) }, finally return .None.\n",
        sibling=(
            "/// Return .Some(index) of the last element in `xs` equal to `want`, or .None if absent.\n"
            "pub fn find_last_eq(xs: [u64], want: u64) -> Option<u64> {\n"
            "    let found: Option<u64> = .None\n"
            "    for i in 0..xs.len() {\n"
            "        if xs[i] == want {\n"
            "            found = .Some(i)\n"
            "        }\n"
            "    }\n"
            "    found\n}\n\n"
            "/// Return .Some(index) of the first element in `xs` equal to `want`, or .None if absent.\n"
        ),
        ref=(
            "    for i in 0..xs.len() {\n"
            "        if xs[i] == want {\n"
            "            return .Some(i)\n"
            "        }\n"
            "    }\n"
            "    .None\n}\n"
        ),
        tests=(
            'test "find_first" {\n'
            '    assert(find_first_eq([], 7u64).is_none())\n'
            '    let a = find_first_eq([3u64, 7u64, 9u64, 7u64], 7u64)\n'
            '    assert(a.is_some() && (a ?? 99u64) == 1u64)\n'
            '    assert(find_first_eq([1u64, 2u64, 3u64], 8u64).is_none())\n'
            '}\n'
        ),
    ),
    dict(
        name="parse_u64_or",
        sig="pub fn parse_u64_or(s: str, fallback: u64) -> u64 {\n",
        prose="/// Parse `s` as a base-10 u64 using std.num.parse_u64; return `fallback` on Malformed or Overflow.\n",
        std_hint="/// Use `std.num.parse_u64(s) catch { std.Malformed { .. } => fallback, std.Overflow { .. } => fallback }`.\n",
        sibling=(
            "/// Parse `s` as a base-10 i64; return `fallback` on Malformed or Overflow.\n"
            "pub fn parse_i64_or(s: str, fallback: i64) -> i64 {\n"
            "    std.num.parse_i64(s) catch {\n"
            "        std.Malformed { .. } => fallback\n"
            "        std.Overflow { .. } => fallback\n"
            "    }\n}\n\n"
            "/// Parse `s` as a base-10 u64; return `fallback` on Malformed or Overflow.\n"
        ),
        ref=(
            "    std.num.parse_u64(s) catch {\n"
            "        std.Malformed { .. } => fallback\n"
            "        std.Overflow { .. } => fallback\n"
            "    }\n}\n"
        ),
        tests=(
            'test "t_parse_u64_or" {\n'
            '    assert(parse_u64_or("42", 0u64) == 42u64)\n'
            '    assert(parse_u64_or("nope", 99u64) == 99u64)\n'
            '    assert(parse_u64_or("", 7u64) == 7u64)\n'
            '    assert(parse_u64_or("99999999999999999999999999", 5u64) == 5u64)\n'
            '}\n'
        ),
    ),
    dict(
        name="fnv1a_byte",
        sig="@overflow(wrap)\npub fn fnv1a_byte(hash: u64, byte: u8) -> u64 {\n",
        prose="/// One FNV-1a 64-bit step: XOR `hash` with `byte.to_u64()`, then wrapping-multiply by 0x100000001b3u64.\n",
        std_hint="/// Returns (hash ^ byte.to_u64()) * 0x100000001b3u64.\n",
        sibling=(
            "/// Mix two 64-bit values with wrapping multiplication.\n"
            "@overflow(wrap)\n"
            "pub fn mix64(a: u64, b: u64) -> u64 {\n"
            "    (a ^ b) * 0x9e3779b97f4a7c15u64\n}\n\n"
            "/// One FNV-1a 64-bit step: XOR `hash` with `byte.to_u64()`, then multiply by 0x100000001b3u64.\n"
        ),
        ref="    (hash ^ byte.to_u64()) * 0x100000001b3u64\n}\n",
        tests=(
            'test "fnv1a" {\n'
            '    let h0 = 0xcbf29ce484222325u64\n'
            '    let h1 = fnv1a_byte(h0, 97u8)\n'
            '    assert(h1 == 0xaf63dc4c8601ec8cu64)\n'
            '    let h2 = fnv1a_byte(h1, 98u8)\n'
            '    assert(h2 == 0x089c4407b545986au64)\n'
            '}\n'
        ),
    ),
    dict(
        name="hamming_u64",
        sig="pub fn hamming_u64(a: u64, b: u64) -> u64 {\n",
        prose=(
            "/// Count set bits in `x`.\n"
            "pub fn popcount_u64(x: u64) -> u64 {\n"
            "    let v: u64 = x\n"
            "    let n: u64 = 0\n"
            "    while v != 0 {\n"
            "        v = v & (v - 1)\n"
            "        n += 1\n"
            "    }\n"
            "    n\n}\n\n"
            "/// Return the Hamming distance (differing bit count) between `a` and `b` using `popcount_u64`.\n"
        ),
        std_hint=(
            "/// Count set bits in `x`.\n"
            "pub fn popcount_u64(x: u64) -> u64 {\n"
            "    let v: u64 = x\n"
            "    let n: u64 = 0\n"
            "    while v != 0 {\n"
            "        v = v & (v - 1)\n"
            "        n += 1\n"
            "    }\n"
            "    n\n}\n\n"
            "/// Returns popcount_u64(a ^ b).\n"
        ),
        sibling=(
            "/// Count set bits in `x`.\n"
            "pub fn popcount_u64(x: u64) -> u64 {\n"
            "    let v: u64 = x\n"
            "    let n: u64 = 0\n"
            "    while v != 0 {\n"
            "        v = v & (v - 1)\n"
            "        n += 1\n"
            "    }\n"
            "    n\n}\n\n"
            "/// Count common set bits in `a` and `b`.\n"
            "pub fn common_bits_u64(a: u64, b: u64) -> u64 {\n"
            "    popcount_u64(a & b)\n}\n\n"
            "/// Count differing bits (Hamming distance) between `a` and `b`.\n"
        ),
        ref="    popcount_u64(a ^ b)\n}\n",
        tests=(
            'test "hamming" {\n'
            '    assert(hamming_u64(0u64, 0u64) == 0u64)\n'
            '    assert(hamming_u64(0xffu64, 0x0fu64) == 4u64)\n'
            '    assert(hamming_u64(0xf0f0u64, 0x0f0fu64) == 16u64)\n'
            '    assert(hamming_u64(12345u64, 12345u64) == 0u64)\n'
            '}\n'
        ),
    ),
]


def make_prompt(task, style):
    if style == "prose":
        return HDR + task["prose"] + task["sig"]
    if style == "tdd_tests":
        # Put executable Blood tests ABOVE the function signature!
        return HDR + task["tests"] + "\n" + task["prose"] + task["sig"]
    if style == "std_hint":
        return HDR + task["std_hint"] + task["sig"]
    if style == "sibling_adapt":
        return HDR + task["sibling"] + task["sig"]
    raise ValueError(style)


def run_gen(ckpt, prompt, temp=0.0, seed=42, max_tokens=240):
    # Check daughter first
    route = "neural"
    try:
        res = predict_general(prompt, DAUGHTER_STATE, oov_guard=True)
        if not res["abstained"]:
            return res["body"] + "\n", f"daughter:{res['channel']}"
    except Decline:
        pass
    cmd = [
        str(GEN_CPU), "--load", str(ckpt), "--prompt", prompt,
        "--temp", str(temp), "--top-p", "0.92", "--rep-pen", "1.0",
        "--seed", str(seed), "--max-tokens", str(max_tokens), "--stop-brace",
    ]
    out = subprocess.check_output(cmd, timeout=60).decode("utf-8", "replace")
    return out + ("\n" if not out.endswith("\n") else ""), route


def verify_refs():
    print("=== 0. Verifying all 8 hand-written Blood 0.0.25 reference tasks ===")
    for t in TASKS:
        src = make_prompt(t, "prose") + t["ref"]
        lbl, log = grade((src, t["tests"]))
        if lbl != "PASS":
            print(f"REF FAIL {t['name']}: {lbl}\n{log}")
            sys.exit(1)
        print(f"  REF PASS: {t['name']}")


def main():
    verify_refs()
    ckpts = [
        ("V12_bal_s17", MICRO / "runs/v12/train/balanced_s17/model.bin"),
        ("Coder_v3", MICRO / "ckpts/blood_v7_6l_coder_v3_gpu_iid.bin"),
    ]
    styles = ["prose", "tdd_tests", "std_hint", "sibling_adapt"]
    # For each (model, task, style): 1 greedy + 4 sampled draws (T=0.45) = 5 draws
    # 2 models x 8 tasks x 4 styles x 5 draws = 320 fast CPU generations (~40s on 8 threads!)
    jobs = []
    for mname, ckpt in ckpts:
        for t in TASKS:
            for st in styles:
                p = make_prompt(t, st)
                jobs.append((mname, ckpt, t, st, p, 0.0, 42))
                for s in (101, 102, 103, 104):
                    jobs.append((mname, ckpt, t, st, p, 0.45, s))

    print(f"\n=== 1. Running {len(jobs)} live play generations (8 threads CPU) ===", flush=True)
    t0 = perf_counter()

    def do_one(j):
        mname, ckpt, t, st, p, temp, seed = j
        body, route = run_gen(ckpt, p, temp=temp, seed=seed)
        # Note: for tdd_tests style, prompt already contains tests, so strip duplicate tests when grading
        src = (HDR + t["prose"] + t["sig"] if st == "tdd_tests" else p) + body
        lbl, log = grade((src, t["tests"]))
        err_line = ""
        if lbl != "PASS":
            for ln in log.splitlines():
                if any(k in ln.lower() for k in ("error", "fail", "assert", "trap", "expected", "unknown", "mismatch")):
                    err_line = ln.strip()[:140]
                    break
            if not err_line and log.strip():
                err_line = log.strip().splitlines()[0][:140]
        return dict(
            model=mname, task=t["name"], style=st, temp=temp, seed=seed,
            route=route, label=lbl, err=err_line, body=body,
        )

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(do_one, jobs))
    dt = perf_counter() - t0
    print(f"Completed {len(results)} play runs + native Blood grades in {dt:.1f}s\n")

    # Summary matrix: model x style -> greedy pass, any@5 pass, compile rate
    for mname, _ in ckpts:
        print(f"=== MODEL: {mname} ===")
        print(f"  {'task':<22} | {'prose':<13} | {'tdd_tests':<13} | {'std_hint':<13} | {'sibling_adapt':<13}")
        totals = {st: [0, 0, 0, 0] for st in styles}  # g_pass, any5_pass, tot_pass, tot_comp
        for t in TASKS:
            cells = []
            for st in styles:
                sub = [r for r in results if r["model"] == mname and r["task"] == t["name"] and r["style"] == st]
                g = next(r for r in sub if r["temp"] == 0.0)
                gp = 1 if g["label"] == "PASS" else 0
                np = sum(r["label"] == "PASS" for r in sub)
                nc = sum(r["label"] in ("PASS", "wrong", "trap") for r in sub)
                totals[st][0] += gp
                totals[st][1] += (1 if np > 0 else 0)
                totals[st][2] += np
                totals[st][3] += nc
                mark = "G!" if gp else ("  ")
                cells.append(f"{mark}{np}/5 c{nc}")
            print(f"  {t['name']:<22} | " + " | ".join(f"{c:<13}" for c in cells))
        print("  " + "-" * 84)
        print(f"  {'TOTAL (greedy/any5/p)':<22} | " + " | ".join(
            f"g{totals[st][0]} a{totals[st][1]} {totals[st][2]:2d}/40" for st in styles
        ))
        print()

    # Print concrete dreams & compiler error taxonomy
    print("=== 2. Failure Mode & Dream Taxonomy (greedy failures across both models) ===")
    err_cats = Counter()
    for r in results:
        if r["label"] == "PASS":
            continue
        e = r["err"]
        if r["label"] == "wrong":
            cat = "compiles_wrong_semantics"
        elif r["label"] == "trap":
            cat = "runtime_trap"
        elif "to_u64" in e or "no method" in e or "unknown field" in e or "method" in e:
            cat = "wrong_method_or_api"
        elif "expected" in e or "parse" in e or "syntax" in e:
            cat = "syntax_error"
        elif "type" in e or "mismatch" in e:
            cat = "type_mismatch"
        elif "unknown" in e or "unresolved" in e or "not found" in e:
            cat = "undefined_ident_or_call"
        else:
            cat = f"other:{r['label']}"
        err_cats[cat] += 1
    for cat, cnt in err_cats.most_common():
        print(f"  {cat:<28}: {cnt:3d}")

    print("\n=== 3. Sample Dreams (V12_bal_s17 greedy on prose vs sibling_adapt) ===")
    for t in TASKS:
        for st in ("prose", "sibling_adapt"):
            r = next(x for x in results if x["model"] == "V12_bal_s17" and x["task"] == t["name"] and x["style"] == st and x["temp"] == 0.0)
            body_one = r["body"].strip().replace("\n", " \\n ")[:130]
            print(f"  [{t['name']:<20} {st:<13}] {r['label']:<9} | {body_one}")
            if r["err"] and r["label"] != "PASS":
                print(f"      err: {r['err']}")

    (OUT / "round1_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {OUT / 'round1_results.json'}")


if __name__ == "__main__":
    main()
