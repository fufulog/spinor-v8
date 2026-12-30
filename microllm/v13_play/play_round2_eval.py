"""V13 Real-Blood Trustworthiness Evaluation (16 tasks: 8 Round 1 + 8 unseen Round 2).

Every task has separate `public_tests` (visible to the Verifier Daughter during TDD search)
and `hidden_tests` (strictly held-out edge-case audit; never exposed to model or daughter).
Compares Coder-v3, V12_bal_s17, and V13_Grok_41M under bare greedy prose vs Spinor+Blood Daughter.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

MICRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MICRO / "v11"))
sys.path.insert(0, str(MICRO / "v13_play"))

from grounding_grade import grade
from blood_daughter import solve_with_daughter, GEN_CPU

HDR = "namespace sandbox\n\n"
OUT = MICRO / "runs/v13_play"

SUITE_16 = [
    # --- ROUND 1 (8 tasks, strengthened with hidden edge-case tests!) ---
    dict(
        split="R1", name="max_run_byte",
        prompt=HDR + "/// Return the length of the longest contiguous run of `target` bytes in `xs`.\npub fn max_run_byte(xs: [u8], target: u8) -> u64 {\n",
        ref="    let cur: u64 = 0\n    let best: u64 = 0\n    for b in xs {\n        if b == target {\n            cur += 1\n            if cur > best { best = cur }\n        } else {\n            cur = 0\n        }\n    }\n    best\n}\n",
        public='test "pub_max_run" {\n    assert(max_run_byte([], 1u8) == 0u64)\n    assert(max_run_byte([1u8, 1u8, 2u8, 1u8, 1u8, 1u8], 1u8) == 3u64)\n    assert(max_run_byte([2u8, 3u8], 1u8) == 0u64)\n}\n',
        hidden='test "hid_max_run" {\n    assert(max_run_byte([5u8, 5u8, 5u8, 5u8], 5u8) == 4u64)\n    assert(max_run_byte([1u8, 2u8, 1u8, 2u8, 1u8], 1u8) == 1u64)\n    assert(max_run_byte([9u8, 9u8, 9u8, 0u8, 9u8, 9u8], 9u8) == 3u64)\n    assert(max_run_byte([0u8, 7u8, 7u8], 7u8) == 2u64)\n}\n',
    ),
    dict(
        split="R1", name="count_leading_spaces",
        prompt=HDR + "/// Count the number of leading ASCII space (' ', 32u8) bytes at the start of `s`.\npub fn count_leading_spaces(s: str) -> u64 {\n",
        ref="    let i: u64 = 0\n    while i < s.len() && s.byte(i) == 32u8 {\n        i += 1\n    }\n    i\n}\n",
        public='test "pub_lead_sp" {\n    assert(count_leading_spaces("") == 0u64)\n    assert(count_leading_spaces("   abc  ") == 3u64)\n    assert(count_leading_spaces("abc") == 0u64)\n}\n',
        hidden='test "hid_lead_sp" {\n    assert(count_leading_spaces("    ") == 4u64)\n    assert(count_leading_spaces(" a ") == 1u64)\n    assert(count_leading_spaces("\\t  x") == 0u64)\n    assert(count_leading_spaces("  \\n  ") == 2u64)\n}\n',
    ),
    dict(
        split="R1", name="strip_prefix_or_same",
        prompt=HDR + "/// If `s` starts with `prefix`, return `s` without that leading prefix; otherwise return a clone of `s`.\npub fn strip_prefix_or_same(s: str, prefix: str) -> str {\n",
        ref="    if s.starts_with(prefix) {\n        s[prefix.len()..s.len()].clone()\n    } else {\n        s.clone()\n    }\n}\n",
        public='test "pub_strip_pre" {\n    assert(strip_prefix_or_same("blood_lang", "blood_") == "lang")\n    assert(strip_prefix_or_same("hello", "world") == "hello")\n}\n',
        hidden='test "hid_strip_pre" {\n    assert(strip_prefix_or_same("abc", "") == "abc")\n    assert(strip_prefix_or_same("ab", "abc") == "ab")\n    assert(strip_prefix_or_same("same", "same") == "")\n    assert(strip_prefix_or_same("abab", "ab") == "ab")\n}\n',
    ),
    dict(
        split="R1", name="filter_gt",
        prompt=HDR + "/// Return a new Vec containing all elements of `xs` strictly greater than `thresh`, in order.\npub fn filter_gt(xs: [u64], thresh: u64) -> Vec<u64> {\n",
        ref="    let out: Vec<u64> = []\n    for x in xs {\n        if x > thresh {\n            out.push(x)\n        }\n    }\n    out\n}\n",
        public='test "pub_fgt" {\n    let r1 = filter_gt([1u64, 5u64, 6u64, 3u64, 9u64], 5u64)\n    assert(r1.len() == 2u64 && r1[0] == 6u64 && r1[1] == 9u64)\n    assert(filter_gt([], 5u64).len() == 0u64)\n}\n',
        hidden='test "hid_fgt" {\n    assert(filter_gt([2u64, 3u64], 10u64).len() == 0u64)\n    let r = filter_gt([10u64, 10u64, 11u64, 12u64], 10u64)\n    assert(r.len() == 2u64 && r[0] == 11u64 && r[1] == 12u64)\n    let r2 = filter_gt([99u64], 0u64)\n    assert(r2.len() == 1u64 && r2[0] == 99u64)\n}\n',
    ),
    dict(
        split="R1", name="find_first_eq",
        prompt=HDR + "/// Return `.Some(index)` of the first element in `xs` equal to `want`, or `.None` if absent.\npub fn find_first_eq(xs: [u64], want: u64) -> Option<u64> {\n",
        ref="    for i in 0..xs.len() {\n        if xs[i] == want {\n            return .Some(i)\n        }\n    }\n    .None\n}\n",
        public='test "pub_ffe" {\n    assert(find_first_eq([], 7u64).is_none())\n    assert((find_first_eq([3u64, 7u64, 9u64, 7u64], 7u64) ?? 99u64) == 1u64)\n    assert(find_first_eq([1u64, 2u64, 3u64], 8u64).is_none())\n}\n',
        hidden='test "hid_ffe" {\n    assert((find_first_eq([1u64, 2u64, 9u64], 9u64) ?? 99u64) == 2u64)\n    assert((find_first_eq([42u64], 42u64) ?? 99u64) == 0u64)\n    assert(find_first_eq([42u64], 41u64).is_none())\n}\n',
    ),
    dict(
        split="R1", name="parse_u64_or",
        prompt=HDR + "/// Parse `s` as a base-10 u64 using `std.num.parse_u64`; return `fallback` on `std.Malformed` or `std.Overflow`.\npub fn parse_u64_or(s: str, fallback: u64) -> u64 {\n",
        ref="    std.num.parse_u64(s) catch {\n        std.Malformed { .. } => fallback\n        std.Overflow { .. } => fallback\n    }\n}\n",
        public='test "pub_pu64" {\n    assert(parse_u64_or("42", 0u64) == 42u64)\n    assert(parse_u64_or("nope", 99u64) == 99u64)\n}\n',
        hidden='test "hid_pu64" {\n    assert(parse_u64_or("", 7u64) == 7u64)\n    assert(parse_u64_or("0", 5u64) == 0u64)\n    assert(parse_u64_or("99999999999999999999999999", 5u64) == 5u64)\n    assert(parse_u64_or("-1", 3u64) == 3u64)\n}\n',
    ),
    dict(
        split="R1", name="fnv1a_byte",
        prompt=HDR + "/// One FNV-1a 64-bit step: XOR `hash` with `byte.to_u64()`, then wrapping-multiply by 0x100000001b3u64.\n@overflow(wrap)\npub fn fnv1a_byte(hash: u64, byte: u8) -> u64 {\n",
        ref="    (hash ^ byte.to_u64()) * 0x100000001b3u64\n}\n",
        public='test "pub_fnv" {\n    assert(fnv1a_byte(0xcbf29ce484222325u64, 97u8) == 0xaf63dc4c8601ec8cu64)\n}\n',
        hidden='test "hid_fnv" {\n    assert(fnv1a_byte(0xaf63dc4c8601ec8cu64, 98u8) == 0x089c4407b545986au64)\n    assert(fnv1a_byte(0u64, 1u8) == 0x100000001b3u64)\n}\n',
    ),
    dict(
        split="R1", name="hamming_u64",
        prompt=(
            HDR + "/// Count set bits in `x`.\npub fn popcount_u64(x: u64) -> u64 {\n"
            "    let v: u64 = x\n    let n: u64 = 0\n    while v != 0 {\n        v = v & (v - 1)\n        n += 1\n    }\n    n\n}\n\n"
            "/// Return the Hamming distance (differing bit count) between `a` and `b` by applying `popcount_u64` to `a ^ b`.\n"
            "pub fn hamming_u64(a: u64, b: u64) -> u64 {\n"
        ),
        ref="    popcount_u64(a ^ b)\n}\n",
        public='test "pub_ham" {\n    assert(hamming_u64(0xffu64, 0x0fu64) == 4u64)\n    assert(hamming_u64(12345u64, 12345u64) == 0u64)\n}\n',
        hidden='test "hid_ham" {\n    assert(hamming_u64(0u64, 0u64) == 0u64)\n    assert(hamming_u64(0xf0f0u64, 0x0f0fu64) == 16u64)\n    assert(hamming_u64(0u64, 0xffffffffffffffffu64) == 64u64)\n}\n',
    ),

    # --- ROUND 2 (8 BRAND-NEW UNSEEN REAL BLOOD TASKS!) ---
    dict(
        split="R2", name="count_trailing_zeros_byte",
        prompt=HDR + "/// Count the number of trailing zero bytes (0u8) at the end of `xs`.\npub fn count_trailing_zeros_byte(xs: [u8]) -> u64 {\n",
        ref="    let end: u64 = xs.len()\n    while end > 0 && xs[end - 1] == 0u8 {\n        end -= 1\n    }\n    xs.len() - end\n}\n",
        public='test "pub_ctz" {\n    assert(count_trailing_zeros_byte([]) == 0u64)\n    assert(count_trailing_zeros_byte([1u8, 0u8, 0u8]) == 2u64)\n    assert(count_trailing_zeros_byte([0u8, 1u8]) == 0u64)\n}\n',
        hidden='test "hid_ctz" {\n    assert(count_trailing_zeros_byte([0u8, 0u8, 0u8]) == 3u64)\n    assert(count_trailing_zeros_byte([0u8, 2u8, 0u8, 0u8, 0u8, 0u8]) == 4u64)\n    assert(count_trailing_zeros_byte([7u8]) == 0u64)\n}\n',
    ),
    dict(
        split="R2", name="after_colon_or_empty",
        prompt=HDR + "/// Return the substring of `s` after the first \":\" using `.find(\":\")`, or \"\" if \":\" is not found.\npub fn after_colon_or_empty(s: str) -> str {\n",
        ref="    let pos = s.find(\":\") catch {\n        NotFound { .. } => return \"\"\n    }\n    s[pos + 1..s.len()].clone()\n}\n",
        public='test "pub_ac" {\n    assert(after_colon_or_empty("key:val") == "val")\n    assert(after_colon_or_empty("nocolon") == "")\n}\n',
        hidden='test "hid_ac" {\n    assert(after_colon_or_empty("a:b:c") == "b:c")\n    assert(after_colon_or_empty("end:") == "")\n    assert(after_colon_or_empty(":start") == "start")\n    assert(after_colon_or_empty("") == "")\n}\n',
    ),
    dict(
        split="R2", name="dedup_sorted_u64",
        prompt=HDR + "/// Return a new Vec containing the elements of `xs` with consecutive duplicates removed.\npub fn dedup_sorted_u64(xs: [u64]) -> Vec<u64> {\n",
        ref="    let out: Vec<u64> = []\n    for x in xs {\n        if out.is_empty() || out[out.len() - 1] != x {\n            out.push(x)\n        }\n    }\n    out\n}\n",
        public='test "pub_dedup" {\n    assert(dedup_sorted_u64([]).len() == 0u64)\n    let r = dedup_sorted_u64([1u64, 1u64, 2u64, 3u64, 3u64, 3u64])\n    assert(r.len() == 3u64 && r[0] == 1u64 && r[1] == 2u64 && r[2] == 3u64)\n}\n',
        hidden='test "hid_dedup" {\n    let r1 = dedup_sorted_u64([5u64, 5u64, 5u64])\n    assert(r1.len() == 1u64 && r1[0] == 5u64)\n    let r2 = dedup_sorted_u64([1u64, 2u64, 1u64])\n    assert(r2.len() == 3u64 && r2[2] == 1u64)\n}\n',
    ),
    dict(
        split="R2", name="find_last_lt",
        prompt=HDR + "/// Return `.Some(index)` of the last element in `xs` strictly less than `lim`, or `.None` if none exist.\npub fn find_last_lt(xs: [u64], lim: u64) -> Option<u64> {\n",
        ref="    let found: Option<u64> = .None\n    for i in 0..xs.len() {\n        if xs[i] < lim {\n            found = .Some(i)\n        }\n    }\n    found\n}\n",
        public='test "pub_fll" {\n    assert(find_last_lt([], 5u64).is_none())\n    assert((find_last_lt([1u64, 8u64, 3u64, 9u64], 5u64) ?? 99u64) == 2u64)\n}\n',
        hidden='test "hid_fll" {\n    assert(find_last_lt([5u64, 6u64, 7u64], 5u64).is_none())\n    assert((find_last_lt([10u64, 2u64, 4u64], 5u64) ?? 99u64) == 2u64)\n    assert((find_last_lt([0u64], 1u64) ?? 99u64) == 0u64)\n}\n',
    ),
    dict(
        split="R2", name="parse_i64_or",
        prompt=HDR + "/// Parse `s` as a signed base-10 i64 using `std.num.parse_i64`; return `fallback` on `std.Malformed` or `std.Overflow`.\npub fn parse_i64_or(s: str, fallback: i64) -> i64 {\n",
        ref="    std.num.parse_i64(s) catch {\n        std.Malformed { .. } => fallback\n        std.Overflow { .. } => fallback\n    }\n}\n",
        public='test "pub_pi64" {\n    assert(parse_i64_or("-17", 0i64) == -17i64)\n    assert(parse_i64_or("bad", -1i64) == -1i64)\n}\n',
        hidden='test "hid_pi64" {\n    assert(parse_i64_or("12345", 0i64) == 12345i64)\n    assert(parse_i64_or("", 9i64) == 9i64)\n    assert(parse_i64_or("99999999999999999999999", -5i64) == -5i64)\n}\n',
    ),
    dict(
        split="R2", name="djb2_step",
        prompt=HDR + "/// One DJB2 step: compute `(hash << 5u64) + hash + byte.to_u64()` with wrapping arithmetic.\n@overflow(wrap)\npub fn djb2_step(hash: u64, byte: u8) -> u64 {\n",
        ref="    (hash << 5u64) + hash + byte.to_u64()\n}\n",
        public='test "pub_djb2" {\n    assert(djb2_step(5381u64, 97u8) == 177670u64)\n}\n',
        hidden='test "hid_djb2" {\n    assert(djb2_step(177670u64, 98u8) == 5863208u64)\n    assert(djb2_step(0u64, 42u8) == 42u64)\n}\n',
    ),
    dict(
        split="R2", name="map_add_scaled",
        prompt=HDR + "/// Return a new Vec where each element `x` of `xs` becomes `x * 2u64 + bias`.\npub fn map_add_scaled(xs: [u64], bias: u64) -> Vec<u64> {\n",
        ref="    let out: Vec<u64> = []\n    for x in xs {\n        out.push(x * 2u64 + bias)\n    }\n    out\n}\n",
        public='test "pub_mas" {\n    let r = map_add_scaled([1u64, 3u64, 5u64], 10u64)\n    assert(r.len() == 3u64 && r[0] == 12u64 && r[1] == 16u64 && r[2] == 20u64)\n}\n',
        hidden='test "hid_mas" {\n    assert(map_add_scaled([], 7u64).len() == 0u64)\n    let r = map_add_scaled([0u64, 4u64], 1u64)\n    assert(r.len() == 2u64 && r[0] == 1u64 && r[1] == 9u64)\n}\n',
    ),
    dict(
        split="R2", name="sum_between_sentinels",
        prompt=HDR + "/// Sum elements of `xs` strictly after the first occurrence of `stop` and before the second occurrence of `stop` (or end of slice).\npub fn sum_between_sentinels(xs: [u64], stop: u64) -> u64 {\n",
        ref=(
            "    let inside: bool = false\n"
            "    let acc: u64 = 0\n"
            "    for x in xs {\n"
            "        if x == stop {\n"
            "            if inside {\n"
            "                break\n"
            "            }\n"
            "            inside = true\n"
            "        } else if inside {\n"
            "            acc += x\n"
            "        }\n"
            "    }\n"
            "    acc\n}\n"
        ),
        public='test "pub_sbs" {\n    assert(sum_between_sentinels([1u64, 9u64, 2u64, 3u64, 9u64, 5u64], 9u64) == 5u64)\n    assert(sum_between_sentinels([1u64, 2u64, 3u64], 9u64) == 0u64)\n}\n',
        hidden='test "hid_sbs" {\n    assert(sum_between_sentinels([], 9u64) == 0u64)\n    assert(sum_between_sentinels([9u64, 4u64, 6u64], 9u64) == 10u64)\n    assert(sum_between_sentinels([9u64, 9u64, 7u64], 9u64) == 0u64)\n    assert(sum_between_sentinels([5u64, 9u64, 1u64, 9u64, 2u64, 9u64], 9u64) == 1u64)\n}\n',
    ),
]


def verify_refs():
    print("=== 0. Verifying all 16 reference tasks (public + hidden Blood 0.0.25 tests) ===")
    for t in SUITE_16:
        for kind in ("public", "hidden"):
            lbl, log = grade((t["prompt"] + t["ref"], t[kind]))
            if lbl != "PASS":
                print(f"REF FAIL {t['name']} ({kind}): {lbl}\n{log}")
                sys.exit(1)
    print(f"ALL 16/16 references passed BOTH public and hidden native `blood test` suites!\n")


def eval_greedy(ckpt, task):
    cmd = [
        str(GEN_CPU), "--load", str(ckpt), "--prompt", task["prompt"],
        "--temp", "0.0", "--top-p", "0.92", "--rep-pen", "1.0",
        "--seed", "42", "--max-tokens", "240", "--stop-brace",
    ]
    body = subprocess.check_output(cmd, timeout=60).decode("utf-8", "replace")
    if not body.endswith("\n"):
        body += "\n"
    lp, _ = grade((task["prompt"] + body, task["public"]))
    lh = "SKIP"
    if lp == "PASS":
        lh, _ = grade((task["prompt"] + body, task["hidden"]))
    return dict(pub=lp, hid=lh, body=body)


def eval_model(name, ckpt):
    t0 = perf_counter()
    print(f"\n==================== {name} ====================", flush=True)
    rows = []
    # 1. Bare greedy (parallel across 8 threads)
    with ThreadPoolExecutor(8) as pool:
        g_res = list(pool.map(lambda t: eval_greedy(ckpt, t), SUITE_16))
    # 2. Spinor + Blood Verifier/Repair Daughter (12 samples, public_tests only -> audited on hidden_tests!)
    d_res = []
    for t in SUITE_16:
        r = solve_with_daughter(ckpt, t["prompt"], t["public"], n_samples=12, workers=6)
        hid_lbl = "SKIP"
        if r["passed_public"]:
            hid_lbl, _ = grade((t["prompt"] + r["body"], t["hidden"]))
        r["hid"] = hid_lbl
        d_res.append(r)

    g_r1_true = g_r2_true = d_r1_true = d_r2_true = d_pub = d_overfit = 0
    print(f"  {'sp':<3} {'task':<26} | {'greedy(pub/hid)':<18} | {'daughter(pub/hid)':<18} | route (calls)")
    for t, gr, dr in zip(SUITE_16, g_res, d_res):
        g_ok = (gr["pub"] == "PASS" and gr["hid"] == "PASS")
        d_ok = (dr["passed_public"] and dr["hid"] == "PASS")
        if t["split"] == "R1":
            g_r1_true += g_ok
            d_r1_true += d_ok
        else:
            g_r2_true += g_ok
            d_r2_true += d_ok
        if dr["passed_public"]:
            d_pub += 1
            if dr["hid"] != "PASS":
                d_overfit += 1
        g_str = f"{gr['pub']}/{gr['hid']}"
        d_str = f"{'PASS' if dr['passed_public'] else 'FAIL'}/{dr['hid']}"
        print(f"  {t['split']:<3} {t['name']:<26} | {g_str:<18} | {d_str:<18} | {dr['route']} ({dr['blood_calls']})")
        rows.append(dict(split=t["split"], task=t["name"], greedy=gr, daughter=dr))

    dt = perf_counter() - t0
    print(f"\n  SUMMARY [{name}] ({dt:.1f}s):")
    print(f"    Bare Greedy (TRUE PASS pub+hid)     : R1={g_r1_true}/8  R2={g_r2_true}/8  TOTAL={g_r1_true+g_r2_true}/16")
    print(f"    Spinor+Daughter (TRUE PASS pub+hid) : R1={d_r1_true}/8  R2={d_r2_true}/8  TOTAL={d_r1_true+d_r2_true}/16  (pub_pass={d_pub}/16, hidden_overfit={d_overfit})")
    return dict(name=name, seconds=round(dt, 1), g_r1=g_r1_true, g_r2=g_r2_true,
                d_r1=d_r1_true, d_r2=d_r2_true, d_pub=d_pub, d_overfit=d_overfit, rows=rows)


def main():
    verify_refs()
    models = [
        ("Coder_v3", MICRO / "ckpts/blood_v7_6l_coder_v3_gpu_iid.bin"),
        ("V12_bal_s17", MICRO / "runs/v12/train/balanced_s17/model.bin"),
        ("V13_Grok_41M", MICRO / "runs/v13_play/v13_grok_41m/model.bin"),
    ]
    out = []
    for name, ckpt in models:
        if not ckpt.exists():
            print(f"MISSING {ckpt}")
            continue
        out.append(eval_model(name, ckpt))
    (OUT / "round2_16task_eval.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {OUT / 'round2_16task_eval.json'}")


if __name__ == "__main__":
    main()
