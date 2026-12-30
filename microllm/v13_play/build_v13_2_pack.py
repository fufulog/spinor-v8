"""Build V13.2 Expanded Multi-Line Contrastive Blood Grokking Pack (`data/blood_v13_2_grok_mix.bin`).

Fixes all 5 structural gaps identified from Round 2 play on V13_Grok_41M:
  1. 1-arg `(s: str) -> str` collisions (before/after delimiter, strip char, trim, etc., excluding ':')
  2. 1-arg `(xs: [u64]) -> Vec<u64>` collisions (dedup_adj, reverse, running_sum, filter_even/nonzero, diff_adj)
  3. Composite arithmetic maps in `([u64], u64) -> Vec<u64>` (`x * 3 + k`, `x * 4 + k`, `(x + k) / 2`, etc., excluding `* 2`)
  4. 2-state boolean-flag slice automata (`sum_after_first`, `sum_between_markers`, `count_between_markers`)
  5. 24 distinct local helper names in `f8_helper_compose` (smashes 3-name memorization!)
  6. Balanced `==` vs inequality weight in `f5_option_search`, plus 4,500 `Coder-v3` anchors (preserving 18-task breadth!).

Zero leakage of Round 1 (8), Round 2 (8), V11 OOD (6), and 18-task benchmarks.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import random
import sys
from pathlib import Path

MICRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MICRO / "v11"))
sys.path.insert(0, str(MICRO / "v13_play"))

from grounding_grade import grade
import build_v13_grok_pack as b13

HDR = b13.HDR
SEED = 2026122914


def gen_extra_1arg_str():
    """Colliding 1-arg `(s: str) -> str` algorithms (delimiters: '=', '/', '|', ',', ';' — never ':')."""
    eps = []
    sigs = [("pub fn cut_str(s: str) -> str {", "s"), ("pub fn clean_text(text: str) -> str {", "text")]
    seps = [("=", "equals '='"), ("/", "slash '/'"), ("|", "pipe '|'"), (",", "comma ','"), (";", "semicolon ';'")]
    for sig, s in sigs:
        for ch, desc in seps:
            eps.append(b13.make_ep(
                [f'Return the substring of `{s}` after the first "{ch}" using `.find("{ch}")`, or "" if "{ch}" is not found.'],
                sig,
                f'    let pos = {s}.find("{ch}") catch {{\n        NotFound {{ .. }} => return ""\n    }}\n    {s}[pos + 1..{s}.len()].clone()',
            ))
            eps.append(b13.make_ep(
                [f'Return the substring of `{s}` before the first "{ch}" using `.find("{ch}")`, or `{s}.clone()` if not found.'],
                sig,
                f'    let pos = {s}.find("{ch}") catch {{\n        NotFound {{ .. }} => return {s}.clone()\n    }}\n    {s}[0..pos].clone()',
            ))
        eps.append(b13.make_ep([f"Trim leading and trailing ASCII whitespace from `{s}`."], sig, f"    {s}.trim()"))
        eps.append(b13.make_ep(
            [f"Strip all leading '-' (45u8) bytes from `{s}`."], sig,
            f"    let i: u64 = 0\n    while i < {s}.len() && {s}.byte(i) == 45u8 {{\n        i += 1\n    }}\n    {s}[i..{s}.len()].clone()"
        ))
        eps.append(b13.make_ep(
            [f"Strip all trailing '/' (47u8) bytes from `{s}`."], sig,
            f"    let end: u64 = {s}.len()\n    while end > 0 && {s}.byte(end - 1) == 47u8 {{\n        end -= 1\n    }}\n    {s}[0..end].clone()"
        ))
        eps.append(b13.make_ep(
            [f"Return `{s}` concatenated with itself."], sig,
            f"    let out = {s}.clone()\n    out.push({s})\n    out"
        ))
    return eps


def gen_extra_1arg_vec():
    """Colliding 1-arg `([u64]) -> Vec<u64>` algorithms (dedup, reverse, running sum, filter even/nonzero, prefix max)."""
    eps = []
    sigs = [("pub fn xform_vec(xs: [u64]) -> Vec<u64> {", "xs"), ("pub fn pack_nums(arr: [u64]) -> Vec<u64> {", "arr")]
    for sig, xs in sigs:
        algos = [
            ([f"Return a new Vec containing the elements of `{xs}` with consecutive duplicates removed."],
             f"    let out: Vec<u64> = []\n    for x in {xs} {{\n        if out.is_empty() || out[out.len() - 1] != x {{\n            out.push(x)\n        }}\n    }}\n    out"),
            ([f"Collapse adjacent equal values in `{xs}` into a single occurrence, preserving order."],
             f"    let out: Vec<u64> = []\n    for x in {xs} {{\n        if out.is_empty() || out[out.len() - 1] != x {{\n            out.push(x)\n        }}\n    }}\n    out"),
            ([f"Return a new Vec with the elements of `{xs}` in reverse order."],
             f"    let out: Vec<u64> = []\n    let i: u64 = {xs}.len()\n    while i > 0 {{\n        i -= 1\n        out.push({xs}[i])\n    }}\n    out"),
            ([f"Return a new Vec containing all nonzero elements of `{xs}` in order."],
             f"    let out: Vec<u64> = []\n    for x in {xs} {{\n        if x != 0 {{\n            out.push(x)\n        }}\n    }}\n    out"),
            ([f"Return a new Vec containing all even elements (`x % 2 == 0`) of `{xs}` in order."],
             f"    let out: Vec<u64> = []\n    for x in {xs} {{\n        if x % 2u64 == 0u64 {{\n            out.push(x)\n        }}\n    }}\n    out"),
            ([f"Return a new Vec containing all odd elements (`x % 2 == 1`) of `{xs}` in order."],
             f"    let out: Vec<u64> = []\n    for x in {xs} {{\n        if x % 2u64 == 1u64 {{\n            out.push(x)\n        }}\n    }}\n    out"),
            ([f"Return a new Vec of running cumulative sums of `{xs}`."],
             f"    let acc: u64 = 0\n    let out: Vec<u64> = []\n    for x in {xs} {{\n        acc += x\n        out.push(acc)\n    }}\n    out"),
            ([f"Return a new Vec of running prefix maxima of `{xs}`."],
             f"    let best: u64 = 0\n    let out: Vec<u64> = []\n    for x in {xs} {{\n        if x > best {{\n            best = x\n        }}\n        out.push(best)\n    }}\n    out"),
            ([f"Return a new Vec where each element `x` of `{xs}` is squared (`x * x`)."],
             f"    let out: Vec<u64> = []\n    for x in {xs} {{\n        out.push(x * x)\n    }}\n    out"),
            ([f"Return a new Vec containing only elements strictly greater than the immediately preceding element."],
             f"    let out: Vec<u64> = []\n    for i in 1..{xs}.len() {{\n        if {xs}[i] > {xs}[i - 1] {{\n            out.push({xs}[i])\n        }}\n    }}\n    out"),
        ]
        for docs, body in algos:
            eps.append(b13.make_ep(docs, sig, body))
    return eps


def gen_extra_composite_maps():
    """Composite arithmetic maps in `([u64], u64) -> Vec<u64>` (uses factors 3, 4, 5, 10 — never 2!)."""
    eps = []
    sigs = [("pub fn build_vec(xs: [u64], lim: u64) -> Vec<u64> {", "xs", "lim"),
            ("pub fn scale_vec(arr: [u64], off: u64) -> Vec<u64> {", "arr", "off")]
    for sig, xs, k in sigs:
        for mul in ("3u64", "4u64", "5u64", "10u64"):
            eps.append(b13.make_ep(
                [f"Return a new Vec where each element `x` of `{xs}` becomes `x * {mul} + {k}`."],
                sig, f"    let out: Vec<u64> = []\n    for x in {xs} {{\n        out.push(x * {mul} + {k})\n    }}\n    out"
            ))
            eps.append(b13.make_ep(
                [f"Return a new Vec where each element `x` of `{xs}` becomes `(x + {k}) * {mul}`."],
                sig, f"    let out: Vec<u64> = []\n    for x in {xs} {{\n        out.push((x + {k}) * {mul})\n    }}\n    out"
            ))
        eps.append(b13.make_ep(
            [f"Return a new Vec where each element `x` of `{xs}` becomes `x * {k} + 1u64`."],
            sig, f"    let out: Vec<u64> = []\n    for x in {xs} {{\n        out.push(x * {k} + 1u64)\n    }}\n    out"
        ))
        eps.append(b13.make_ep(
            [f"Return a new Vec where each element `x` of `{xs}` becomes `(x ^ {k}) + 1u64`."],
            sig, f"    let out: Vec<u64> = []\n    for x in {xs} {{\n        out.push((x ^ {k}) + 1u64)\n    }}\n    out"
        ))
    return eps


def gen_extra_two_state_automata():
    """2-state boolean-flag slice automata (`inside` toggle, after-first, between-markers)."""
    eps = []
    sigs = [
        ("u64", "pub fn fold_nums(arr: [u64], lim: u64) -> u64 {", "arr", "lim"),
        ("u64", "pub fn scan_vals(vals: [u64], mark: u64) -> u64 {", "vals", "mark"),
        ("u8", "pub fn fold_bytes(buf: [u8], key: u8) -> u64 {", "buf", "key"),
    ]
    for typ, sig, xs, k in sigs:
        cast = ".to_u64()" if typ == "u8" else ""
        # 1. Sum strictly between first and second occurrence of k (or end)
        eps.append(b13.make_ep(
            [f"Sum elements of `{xs}` strictly after the first occurrence of `{k}` and before the second occurrence of `{k}` (or end of slice)."],
            sig,
            f"    let inside: bool = false\n    let acc: u64 = 0\n    for x in {xs} {{\n"
            f"        if x == {k} {{\n            if inside {{\n                break\n            }}\n            inside = true\n"
            f"        }} else if inside {{\n            acc += x{cast}\n        }}\n    }}\n    acc",
        ))
        # 2. Count elements strictly between first and second occurrence of k
        eps.append(b13.make_ep(
            [f"Count elements of `{xs}` strictly between the first occurrence of `{k}` and the second occurrence of `{k}` (or end)."],
            sig,
            f"    let inside: bool = false\n    let n: u64 = 0\n    for x in {xs} {{\n"
            f"        if x == {k} {{\n            if inside {{\n                break\n            }}\n            inside = true\n"
            f"        }} else if inside {{\n            n += 1\n        }}\n    }}\n    n",
        ))
        # 3. Sum all elements strictly after the first occurrence of k
        eps.append(b13.make_ep(
            [f"Sum all elements of `{xs}` appearing strictly after the first occurrence of `{k}`."],
            sig,
            f"    let seen: bool = false\n    let acc: u64 = 0\n    for x in {xs} {{\n"
            f"        if seen {{\n            acc += x{cast}\n        }} else if x == {k} {{\n            seen = true\n        }}\n    }}\n    acc",
        ))
        # 4. Sum elements inside toggled regions delimited by k (odd-numbered spans)
        eps.append(b13.make_ep(
            [f"Toggle active state on every `{k}` in `{xs}` (starting inactive) and sum all elements seen while active."],
            sig,
            f"    let active: bool = false\n    let acc: u64 = 0\n    for x in {xs} {{\n"
            f"        if x == {k} {{\n            active = !active\n        }} else if active {{\n            acc += x{cast}\n        }}\n    }}\n    acc",
        ))
    return eps


def gen_extra_diverse_helpers():
    """24 distinct local helper names so Spinor groks calling arbitrary in-file helpers!"""
    eps = []
    helper_names = [
        "bit_tally", "ones_count", "bit_weight", "mask_score", "word_norm", "mix_bits",
        "fold_word", "hash_core", "rank_u64", "eval_word", "reduce_bits", "digest_u64",
        "pack_score", "count_ones", "bit_metric", "sig_hash", "lane_sum", "byte_weight",
        "code_weight", "tag_score", "key_fold", "spin_bits", "cell_count", "word_weight",
    ]
    bodies = [
        "    let v: u64 = x\n    let n: u64 = 0\n    while v != 0 {\n        v = v & (v - 1)\n        n += 1\n    }\n    n",
        "    (x & 0xffffffffu64) ^ (x >> 32u64)",
        "    ((x >> 16u64) ^ x) & 0xffffu64",
    ]
    ops = [("^", "bitwise XOR", "differing bit count"), ("&", "bitwise AND", "common bits"), ("|", "bitwise OR", "union bits")]
    for i, hname in enumerate(helper_names):
        hb = bodies[i % len(bodies)]
        hcode = f"/// Helper metric on `x`.\npub fn {hname}(x: u64) -> u64 {{\n{hb}\n}}\n\n"
        sig = f"pub fn combine_{i}(a: u64, b: u64) -> u64 {{"
        op, opname, desc = ops[i % len(ops)]
        eps.append(b13.make_ep(
            [f"Return the {desc} between `a` and `b` by applying `{hname}` to `a {op} b`."],
            sig, f"    {hname}(a {op} b)", prefix_code=hcode
        ))
        # Also paired contrast with another operator!
        op2, _, desc2 = ops[(i + 1) % len(ops)]
        eps.append(b13.make_ep(
            [f"Apply `{hname}` to `a {op2} b` ({desc2})."],
            sig, f"    {hname}(a {op2} b)", prefix_code=hcode
        ))
        # Also sum of helper calls
        if i % 3 == 0:
            eps.append(b13.make_ep(
                [f"Return `{hname}(a) + {hname}(b)`."],
                sig, f"    {hname}(a) + {hname}(b)", prefix_code=hcode
            ))
    return eps


def gen_extra_eq_option():
    """Extra exact `==` option search examples to balance `==` against `>`/`<`."""
    eps = []
    for sig, xs, k in [
        ("pub fn locate_val(xs: [u64], want: u64) -> Option<u64> {", "xs", "want"),
        ("pub fn index_of_u64(arr: [u64], key: u64) -> Option<u64> {", "arr", "key"),
        ("pub fn search_eq(vals: [u64], target: u64) -> Option<u64> {", "vals", "target"),
    ]:
        eps.append(b13.make_ep(
            [f"Return `.Some(index)` of the first element in `{xs}` equal to `{k}`, or `.None` if absent."],
            sig,
            f"    for i in 0..{xs}.len() {{\n        if {xs}[i] == {k} {{\n            return .Some(i)\n        }}\n    }}\n    .None",
        ))
        eps.append(b13.make_ep(
            [f"Return `.Some(index)` of the last element in `{xs}` equal to `{k}`, or `.None` if absent."],
            sig,
            f"    let found: Option<u64> = .None\n    for i in 0..{xs}.len() {{\n        if {xs}[i] == {k} {{\n            found = .Some(i)\n        }}\n    }}\n    found",
        ))
    return eps


def main():
    base_eps = (
        b13.gen_family1_str_scan()
        + b13.gen_family2_slice_stateful()
        + b13.gen_family3_str_transform()
        + b13.gen_family4_vec_builders()
        + b13.gen_family5_option_search()
        + b13.gen_family6_error_handling()
        + b13.gen_family7_wrap_bits()
        + b13.gen_family8_helper_compose()
        + b13.gen_compiler_repair_traces()
    )
    extra_fams = [
        ("ex_1arg_str", gen_extra_1arg_str()),
        ("ex_1arg_vec", gen_extra_1arg_vec()),
        ("ex_comp_maps", gen_extra_composite_maps()),
        ("ex_2state_auto", gen_extra_two_state_automata()),
        ("ex_24_helpers", gen_extra_diverse_helpers()),
        ("ex_eq_option", gen_extra_eq_option()),
    ]
    extra_eps = []
    for name, items in extra_fams:
        print(f"  {name:<18}: {len(items):3d} episodes")
        extra_eps.extend(items)

    unique_extra = list(dict.fromkeys(extra_eps))
    # Leakage audit on all new episodes
    for ep in unique_extra:
        for fn in b13.FORBIDDEN_NAMES:
            assert f"fn {fn}(" not in ep and f" {fn}(" not in ep, f"Leakage {fn} in:\n{ep}"
        for lit in b13.FORBIDDEN_LITS:
            assert lit not in ep, f"Leakage {lit} in:\n{ep}"
        assert len(ep.encode()) <= 980, f"Too long ({len(ep)} B)"

    # Compile-verify all new episodes via native blood test!
    print(f"\nVerifying {len(unique_extra)} new episodes with native `blood test`...", flush=True)
    dummy = 'test "ok" {\n    assert(true)\n}\n'
    with ThreadPoolExecutor(8) as pool:
        verdicts = list(pool.map(lambda ep: grade((ep, dummy)), unique_extra))
    bad = [(i, unique_extra[i], verdicts[i]) for i in range(len(unique_extra)) if verdicts[i][0] != "PASS"]
    if bad:
        print(f"FAILED {len(bad)} episodes! First 3:")
        for i, ep, v in bad[:3]:
            print(f"--- #{i} {v[0]} ---\n{ep}\nERR: {v[1][:400]}")
        sys.exit(1)
    print(f"ALL {len(unique_extra)}/{len(unique_extra)} new episodes compiled cleanly under Blood 0.0.25!")

    full_v13 = list(dict.fromkeys(base_eps + unique_extra))
    pure_bytes = b"".join(ep.encode("utf-8") + b"\0" for ep in full_v13)
    pure_path = MICRO / "data/blood_v13_2_grok_pure.bin"
    pure_path.write_bytes(pure_bytes)
    print(f"Wrote {pure_path.relative_to(MICRO)}: {len(full_v13)} eps, {len(pure_bytes):,} bytes, sha={hashlib.sha256(pure_bytes).hexdigest()[:12]}")

    # Balanced mix: 2x V13.2 (~1,280 eps) + 2x V11 formula (624 eps) + 4,500 Coder-v3 anchors (preserves 18-task breadth!)
    v11_eps = (MICRO / "data/blood_spec_ground_v11.bin").read_bytes().split(b"\0")[:-1]
    c3_eps = (MICRO / "data/blood_coder_v3_tr.bin").read_bytes().split(b"\0")[:-1]
    rng = random.Random(SEED)
    rng.shuffle(c3_eps)

    mix = [ep.encode("utf-8") for ep in full_v13] * 2 + list(v11_eps) * 2 + list(c3_eps[:4500])
    rng.shuffle(mix)
    mix_bytes = b"".join(ep + b"\0" for ep in mix)
    mix_path = MICRO / "data/blood_v13_2_grok_mix.bin"
    mix_path.write_bytes(mix_bytes)
    print(f"Wrote {mix_path.relative_to(MICRO)}: {len(mix)} eps ({len(set(mix))} unique), {len(mix_bytes):,} bytes, sha={hashlib.sha256(mix_bytes).hexdigest()[:12]}")


if __name__ == "__main__":
    main()
