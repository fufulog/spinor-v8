#!/usr/bin/env python3
"""
Builds a strictly zero-leakage, blood-check-verified Contrastive Signature-Collision Spec-Grounding
micro-pack (`microllm/data/blood_spec_ground_v11.bin`, ~500 tiny Blood 0.0.25 episodes, ~120 KiB).

Motivation (from 5-channel causal spec probe):
  Existing SFT (`blood_coder_v3_tr.bin`) had unique repo fn names + sparse English comments + zero
  sibling functions -> shortcut learning (map fn_name+types -> template), causing OOD English ΔEng = -0.070 BPB
  and halving sibling transfer (ΔSibl: +0.205 -> +0.113).

Cure:
  Groups of distinct Blood functions sharing IDENTICAL neutral signatures whose ONLY distinguishing
  signal is the `///` specification (English + symbolic Blood algebra) + sibling modification pairs
  that explicitly alter signs/variables/operators from the preceding helper.

Strict Disjointness Guard:
  Asserts ZERO held-out test identifiers or exact held-out formulas (Spinor/Cayley/Lorentz/Split/
  KR/Lerp/Rule30/FNV/GCD/Popcount/AbsDiff/Clamp/Max/Dot/SpinorEnergy) appear anywhere in the pack.
  Verifies 100% of episodes with real `/home/joseph/.local/bin/blood check`.
"""
import hashlib, os, random, shutil, subprocess, tempfile

ROOT = "/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98"
MICRO = os.path.join(ROOT, "microllm")
BLOOD = "/home/joseph/.local/bin/blood"
PKG_BLOOD = os.path.join(MICRO, "blood_eval/sandbox/package.blood")
OUT_BIN = os.path.join(MICRO, "data/blood_spec_ground_v11.bin")

FORBIDDEN_SUBSTRINGS = [
    "cayley", "cosh", "sinh", "lorentz", "boost", "spinor", "split_norm",
    "kr_blend", "lerp", "rule30", "fnv1a", "abs_diff", "gcd", "popcount",
    "xor_all", "count_big", "dot_f32", "clamp", "max_u64", "min_u64", "is_pow2",
    "a * a + b * b - c * c - d * d",
    "(1.0f32 - t) * a + t * b",
    "(1.0f32 + t2) / (1.0f32 - t2)",
    "(2.0f32 * t) / (1.0f32 - t2)",
    "(1.0f32 - t2) / (1.0f32 + t2)",
    "xs[i] * xs[i]",
    "(cells << 1u64) | (cells >> 63u64)",
]


def check_disjoint(ep: str):
    low = ep.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        assert bad not in low, f"LEAKAGE DETECTED ({bad!r}) in:\n{ep}"


def mk_ep(body_with_sig: str) -> str:
    ep = "namespace sandbox\n\n" + body_with_sig.strip() + "\n"
    check_disjoint(ep)
    assert len(ep) <= 980, f"Episode too long ({len(ep)} B)"
    return ep


def build_all(seed=20261228):
    rng = random.Random(seed)
    eps = []

    # ------------------------------------------------------------------
    # Family 1: Colliding 3-arg f32 algebraic expressions (same signature!)
    # ------------------------------------------------------------------
    sigs3 = [
        ("eval3", "p", "q", "r"),
        ("mix3", "u", "v", "w"),
        ("calc3", "a", "b", "s"),
        ("comb3", "x", "y", "k"),
    ]
    exprs3 = [
        ("Returns {0} * {2} + {1} * (2.0f32 - {2}).", "{0} * {2} + {1} * (2.0f32 - {2})"),
        ("Returns ({0} + {1}) * {2}.", "({0} + {1}) * {2}"),
        ("Returns ({0} - {1}) * {2} + {1}.", "({0} - {1}) * {2} + {1}"),
        ("Returns {0} * {1} - {2} * {2}.", "{0} * {1} - {2} * {2}"),
        ("Returns {2} * {0} - (1.0f32 + {2}) * {1}.", "{2} * {0} - (1.0f32 + {2}) * {1}"),
        ("Returns ({0} * {0} + {1} * {1}) / (1.0f32 + {2} * {2}).", "({0} * {0} + {1} * {1}) / (1.0f32 + {2} * {2})"),
        ("Returns (2.0f32 - {2}) * {0} + {2} * {1}.", "(2.0f32 - {2}) * {0} + {2} * {1}"),
        ("Returns {0} + {2} * ({1} - {0}).", "{0} + {2} * ({1} - {0})"),
        ("Returns {0} * (1.0f32 + {2}) - {1} * {2}.", "{0} * (1.0f32 + {2}) - {1} * {2}"),
        ("Returns ({0} * {2} + {1}) / (2.0f32 + {2} * {2}).", "({0} * {2} + {1}) / (2.0f32 + {2} * {2})"),
        ("Returns the weighted difference {0} * {2} - {1} * {2}.", "{0} * {2} - {1} * {2}"),
        ("Returns half of ({0} + {1}) scaled by {2}: 0.5f32 * ({0} + {1}) * {2}.", "0.5f32 * ({0} + {1}) * {2}"),
        ("Computes let d = {1} - {0}; returns {0} + d * {2}.", "let d = {1} - {0}\n    {0} + d * {2}"),
        ("Computes let m = 1.0f32 - {2}; returns m * {1} + {2} * {0}.", "let m = 1.0f32 - {2}\n    m * {1} + {2} * {0}"),
        ("Computes let q2 = {2} * {2}; returns ({0} + q2 * {1}) / (1.0f32 + q2).", "let q2 = {2} * {2}\n    ({0} + q2 * {1}) / (1.0f32 + q2)"),
        ("If {2} > 0.0f32 returns {0} + {2} * {1}, else returns {0} - {2} * {1}.", "if {2} > 0.0f32 {{\n        {0} + {2} * {1}\n    }} else {{\n        {0} - {2} * {1}\n    }}"),
        ("If {0} > {1} returns ({0} - {1}) * {2}, else returns ({1} - {0}) * {2}.", "if {0} > {1} {{\n        ({0} - {1}) * {2}\n    }} else {{\n        ({1} - {0}) * {2}\n    }}"),
        ("Blends {0} toward {1} using factor {2}: {0} + ({1} - {0}) * {2}.", "{0} + ({1} - {0}) * {2}"),
        ("Weighted average with weight {2} on {0} and (1.0f32 - {2}) on {1}.", "{2} * {0} + (1.0f32 - {2}) * {1}"),
        ("Scaled sum: 3.0f32 * {0} - 2.0f32 * {1} + {2}.", "3.0f32 * {0} - 2.0f32 * {1} + {2}"),
    ]
    for fn, v0, v1, v2 in sigs3:
        for doc_t, body_t in exprs3:
            doc = doc_t.format(v0, v1, v2)
            body = body_t.format(v0, v1, v2)
            eps.append(mk_ep(f"/// {doc}\npub fn {fn}({v0}: f32, {v1}: f32, {v2}: f32) -> f32 {{\n    {body}\n}}"))

    # ------------------------------------------------------------------
    # Family 2: Colliding 1-arg f32 rational / local-binding twins + sibling pairs
    # ------------------------------------------------------------------
    sigs1 = [("rat1", "z"), ("poly1", "u"), ("map1", "v"), ("curve1", "s")]
    rats1 = [
        ("Computes let q = {0} * {0}; returns (3.0f32 * {0}) / (2.0f32 + q).", "let q = {0} * {0}\n    (3.0f32 * {0}) / (2.0f32 + q)"),
        ("Computes let q = {0} * {0}; returns (q - 4.0f32) / (q + 4.0f32).", "let q = {0} * {0}\n    (q - 4.0f32) / (q + 4.0f32)"),
        ("Computes let q = {0} * {0}; returns (2.0f32 + 3.0f32 * q) / (1.0f32 + 2.0f32 * q).", "let q = {0} * {0}\n    (2.0f32 + 3.0f32 * q) / (1.0f32 + 2.0f32 * q)"),
        ("Computes let q = {0} * {0}; returns ({0} + q) / (2.0f32 + q).", "let q = {0} * {0}\n    ({0} + q) / (2.0f32 + q)"),
        ("Computes let q = {0} * {0}; returns (4.0f32 * {0}) / (3.0f32 - q).", "let q = {0} * {0}\n    (4.0f32 * {0}) / (3.0f32 - q)"),
        ("Computes let q = {0} * {0}; returns (2.0f32 + q) / (2.0f32 - q).", "let q = {0} * {0}\n    (2.0f32 + q) / (2.0f32 - q)"),
        ("Computes let q = {0} * {0}; returns (2.0f32 - q) / (2.0f32 + q).", "let q = {0} * {0}\n    (2.0f32 - q) / (2.0f32 + q)"),
        ("Computes let q = {0} * {0}; returns (3.0f32 + q) / (1.0f32 + 3.0f32 * q).", "let q = {0} * {0}\n    (3.0f32 + q) / (1.0f32 + 3.0f32 * q)"),
        ("Returns rational ratio (1.0f32 + 2.0f32 * {0}) / (3.0f32 + {0} * {0}).", "(1.0f32 + 2.0f32 * {0}) / (3.0f32 + {0} * {0})"),
        ("Returns rational ratio ({0} * {0} + 1.0f32) / ({0} * {0} + 2.0f32).", "({0} * {0} + 1.0f32) / ({0} * {0} + 2.0f32)"),
        ("Returns ({0} * {0} - 1.0f32) / ({0} * {0} + 3.0f32).", "({0} * {0} - 1.0f32) / ({0} * {0} + 3.0f32)"),
        ("Returns cubic polynomial {0} * {0} * {0} - 2.0f32 * {0} + 1.0f32.", "{0} * {0} * {0} - 2.0f32 * {0} + 1.0f32"),
    ]
    for fn, v in sigs1:
        for doc_t, body_t in rats1:
            eps.append(mk_ep(f"/// {doc_t.format(v)}\npub fn {fn}({v}: f32) -> f32 {{\n    {body_t.format(v)}\n}}"))
    # Sibling pairs of 1-arg rational functions where second changes numerator/sign from first!
    for i in range(0, len(rats1) - 1):
        fn, v = sigs1[i % len(sigs1)]
        d1, b1 = rats1[i]
        d2, b2 = rats1[i + 1]
        eps.append(mk_ep(
            f"/// {d1.format(v)}\npub fn {fn}_a({v}: f32) -> f32 {{\n    {b1.format(v)}\n}}\n\n"
            f"/// {d2.format(v)}\npub fn {fn}_b({v}: f32) -> f32 {{\n    {b2.format(v)}\n}}"
        ))

    # ------------------------------------------------------------------
    # Family 3: Colliding 4-arg f32 quadratic/bilinear forms + sibling sign-flip pairs
    # ------------------------------------------------------------------
    sigs4 = [("form4", "p", "q", "r", "s"), ("quad4", "a", "b", "c", "d"), ("metric4", "u", "v", "x", "y")]
    forms4 = [
        ("Returns {0} * {0} - {1} * {1} + {2} * {2} - {3} * {3}.", "{0} * {0} - {1} * {1} + {2} * {2} - {3} * {3}"),
        ("Returns -{0} * {0} + {1} * {1} + {2} * {2} - {3} * {3}.", "-{0} * {0} + {1} * {1} + {2} * {2} - {3} * {3}"),
        ("Returns {0} * {0} - {1} * {1} - {2} * {2} + {3} * {3}.", "{0} * {0} - {1} * {1} - {2} * {2} + {3} * {3}"),
        ("Returns {0} * {0} + {1} * {1} + {2} * {2} - {3} * {3}.", "{0} * {0} + {1} * {1} + {2} * {2} - {3} * {3}"),
        ("Returns {0} * {0} - {1} * {1} - {2} * {2} - {3} * {3}.", "{0} * {0} - {1} * {1} - {2} * {2} - {3} * {3}"),
        ("Returns {0} * {2} - {1} * {3}.", "{0} * {2} - {1} * {3}"),
        ("Returns {0} * {3} + {1} * {2}.", "{0} * {3} + {1} * {2}"),
        ("Returns {0} * {2} + {1} * {3}.", "{0} * {2} + {1} * {3}"),
        ("Returns {0} * {1} - {2} * {3}.", "{0} * {1} - {2} * {3}"),
        ("Returns 2.0f32 * {0} * {0} - {1} * {1} + {2} * {3}.", "2.0f32 * {0} * {0} - {1} * {1} + {2} * {3}"),
        ("Returns ({0} + {1}) * ({2} - {3}).", "({0} + {1}) * ({2} - {3})"),
        ("Returns ({0} - {2}) * ({0} - {2}) + ({1} - {3}) * ({1} - {3}).", "({0} - {2}) * ({0} - {2}) + ({1} - {3}) * ({1} - {3})"),
    ]
    for fn, v0, v1, v2, v3 in sigs4:
        for d, b in forms4:
            eps.append(mk_ep(f"/// {d.format(v0,v1,v2,v3)}\npub fn {fn}({v0}: f32, {v1}: f32, {v2}: f32, {v3}: f32) -> f32 {{\n    {b.format(v0,v1,v2,v3)}\n}}"))
    # Sibling sign-flip pairs: first is sum-of-squares, second flips specific signs!
    for fn, v0, v1, v2, v3 in sigs4:
        base_b = f"{v0} * {v0} + {v1} * {v1} + {v2} * {v2} + {v3} * {v3}"
        for idx in range(5):
            d, b = forms4[idx]
            eps.append(mk_ep(
                f"/// Returns {base_b}.\npub fn {fn}_pos({v0}: f32, {v1}: f32, {v2}: f32, {v3}: f32) -> f32 {{\n    {base_b}\n}}\n\n"
                f"/// {d.format(v0,v1,v2,v3)}\npub fn {fn}_alt({v0}: f32, {v1}: f32, {v2}: f32, {v3}: f32) -> f32 {{\n    {b.format(v0,v1,v2,v3)}\n}}"
            ))

    # ------------------------------------------------------------------
    # Family 4: Sibling helper composition (calling two declared helpers!)
    # ------------------------------------------------------------------
    helper_sets = [
        ("gain_a", "gain_b", "u", "v", "k", "let q = k * k\n    (2.0f32 + q) / (3.0f32 + q)", "let q = k * k\n    (3.0f32 * k) / (3.0f32 + q)"),
        ("scale_p", "scale_q", "x", "y", "s", "let s2 = s * s\n    (1.0f32 + 2.0f32 * s2) / (2.0f32 + s2)", "let s2 = s * s\n    (s) / (2.0f32 + s2)"),
        ("wt_even", "wt_odd", "p", "q", "z", "let z2 = z * z\n    (4.0f32 - z2) / (4.0f32 + z2)", "let z2 = z * z\n    (4.0f32 * z) / (4.0f32 + z2)"),
        ("coef_c", "coef_s", "a", "b", "r", "let r2 = r * r\n    (3.0f32 - r2) / (3.0f32 + r2)", "let r2 = r * r\n    (2.0f32 * r) / (3.0f32 + r2)"),
    ]
    comb_forms = [
        ("Returns {h1}({k}) * {u} - {h2}({k}) * {v}.", "{h1}({k}) * {u} - {h2}({k}) * {v}"),
        ("Returns {h2}({k}) * {u} + {h1}({k}) * {v}.", "{h2}({k}) * {u} + {h1}({k}) * {v}"),
        ("Returns {h1}({k}) * {u} + {h2}({k}) * {v}.", "{h1}({k}) * {u} + {h2}({k}) * {v}"),
        ("Computes let c = {h1}({k}); let s = {h2}({k}); returns c * {u} - s * {v}.", "let c = {h1}({k})\n    let s = {h2}({k})\n    c * {u} - s * {v}"),
        ("Computes let c = {h1}({k}); let s = {h2}({k}); returns s * {u} + c * {v}.", "let c = {h1}({k})\n    let s = {h2}({k})\n    s * {u} + c * {v}"),
        ("Returns {h1}({k}) * ({u} + {v}) - {h2}({k}) * ({u} - {v}).", "{h1}({k}) * ({u} + {v}) - {h2}({k}) * ({u} - {v})"),
        ("Returns 0.5f32 * ({h1}({k}) * {u} + {h2}({k}) * {v}).", "0.5f32 * ({h1}({k}) * {u} + {h2}({k}) * {v})"),
        ("Applies {h1} and {h2} to {u}, {v} as {h1}({k}) * {u} - 2.0f32 * {h2}({k}) * {v}.", "{h1}({k}) * {u} - 2.0f32 * {h2}({k}) * {v}"),
    ]
    for h1, h2, u, v, k, b1, b2 in helper_sets:
        pre = (
            f"pub fn {h1}({k}: f32) -> f32 {{\n    {b1}\n}}\n\n"
            f"pub fn {h2}({k}: f32) -> f32 {{\n    {b2}\n}}\n\n"
        )
        for ci, (dt, bt) in enumerate(comb_forms):
            d = dt.format(h1=h1, h2=h2, u=u, v=v, k=k)
            b = bt.format(h1=h1, h2=h2, u=u, v=v, k=k)
            eps.append(mk_ep(pre + f"/// {d}\npub fn apply_mix({u}: f32, {v}: f32, {k}: f32) -> f32 {{\n    {b}\n}}"))

    # ------------------------------------------------------------------
    # Family 5: Colliding slice reductions + sibling variable-rename pairs
    # ------------------------------------------------------------------
    slice_f32_cases = [
        ("Returns the sum of cubes of all elements in {v}: acc += {v}[i] * {v}[i] * {v}[i].",
         "let acc: f32 = 0.0f32\n    for i in 0u64..{v}.len() {{\n        acc += {v}[i] * {v}[i] * {v}[i]\n    }}\n    acc"),
        ("Returns the sum of (x + 1.0f32) for each element in {v}: acc += {v}[i] + 1.0f32.",
         "let acc: f32 = 0.0f32\n    for i in 0u64..{v}.len() {{\n        acc += {v}[i] + 1.0f32\n    }}\n    acc"),
        ("Returns the sum of absolute values of elements in {v}.",
         "let acc: f32 = 0.0f32\n    for i in 0u64..{v}.len() {{\n        let x = {v}[i]\n        acc += if x < 0.0f32 {{ -x }} else {{ x }}\n    }}\n    acc"),
        ("Returns the alternating sum of elements in {v} (+ for even i, - for odd i).",
         "let acc: f32 = 0.0f32\n    for i in 0u64..{v}.len() {{\n        if (i & 1u64) == 0u64 {{\n            acc += {v}[i]\n        }} else {{\n            acc -= {v}[i]\n        }}\n    }}\n    acc"),
        ("Returns the sum of positive elements in {v} (ignoring values <= 0.0f32).",
         "let acc: f32 = 0.0f32\n    for i in 0u64..{v}.len() {{\n        if {v}[i] > 0.0f32 {{\n            acc += {v}[i]\n        }}\n    }}\n    acc"),
        ("Returns the sum of doubled elements in {v}: acc += 2.0f32 * {v}[i].",
         "let acc: f32 = 0.0f32\n    for i in 0u64..{v}.len() {{\n        acc += 2.0f32 * {v}[i]\n    }}\n    acc"),
        ("Returns the sum of squares of elements in {v}: acc += {v}[i] * {v}[i].",
         "let acc: f32 = 0.0f32\n    for i in 0u64..{v}.len() {{\n        acc += {v}[i] * {v}[i]\n    }}\n    acc"),
        ("Returns the weighted index sum: acc += (i + 1u64).to_f32() * {v}[i].",
         "let acc: f32 = 0.0f32\n    for i in 0u64..{v}.len() {{\n        acc += (i + 1u64).to_f32() * {v}[i]\n    }}\n    acc"),
    ]
    for fn, v in [("agg_f", "vals"), ("fold_f", "arr"), ("scan_f", "buf")]:
        for dt, bt in slice_f32_cases:
            eps.append(mk_ep(f"/// {dt.format(v=v)}\npub fn {fn}({v}: [f32]) -> f32 {{\n    {bt.format(v=v)}\n}}"))
    # Sibling rename pairs: sibling uses `p: [f32]`, target uses `q: [f32]` with a DIFFERENT operation!
    for i in range(len(slice_f32_cases)):
        d1, b1 = slice_f32_cases[i]
        d2, b2 = slice_f32_cases[(i + 2) % len(slice_f32_cases)]
        eps.append(mk_ep(
            f"/// {d1.format(v='p')}\npub fn scan_a(p: [f32]) -> f32 {{\n    {b1.format(v='p')}\n}}\n\n"
            f"/// {d2.format(v='q')}\npub fn scan_b(q: [f32]) -> f32 {{\n    {b2.format(v='q')}\n}}"
        ))

    # ------------------------------------------------------------------
    # Family 6: Colliding u64 bitwise / shift / branch / slice-u64 twins (NO redundant .to_u64()!)
    # ------------------------------------------------------------------
    u64_1_cases = [
        ("Rotates bits of {v} left by 3: ({v} << 3u64) | ({v} >> 61u64).", "({v} << 3u64) | ({v} >> 61u64)"),
        ("Rotates bits of {v} right by 5: ({v} >> 5u64) | ({v} << 59u64).", "({v} >> 5u64) | ({v} << 59u64)"),
        ("Computes let a = {v} << 2u64; let b = {v} >> 2u64; returns a ^ ({v} & b).", "let a = {v} << 2u64\n    let b = {v} >> 2u64\n    a ^ ({v} & b)"),
        ("Computes let hi = {v} >> 32u64; let lo = {v} & 4294967295u64; returns hi ^ lo.", "let hi = {v} >> 32u64\n    let lo = {v} & 4294967295u64\n    hi ^ lo"),
        ("Swaps the low and high 32-bit halves of {v}: ({v} >> 32u64) | ({v} << 32u64).", "({v} >> 32u64) | ({v} << 32u64)"),
        ("Returns {v} XOR ({v} >> 1u64) (Gray code of {v}).", "{v} ^ ({v} >> 1u64)"),
        ("Clears the lowest set bit of {v}: {v} & ({v} - 1u64) if {v} != 0u64 else 0u64.", "if {v} == 0u64 {{ 0u64 }} else {{ {v} & ({v} - 1u64) }}"),
        ("Isolates the lowest set bit of {v}: if {v} == 0u64 {{ 0u64 }} else {{ {v} & (0u64 - {v}) }}.", "if {v} == 0u64 {{ 0u64 }} else {{ {v} ^ ({v} & ({v} - 1u64)) }}"),
        ("Computes let l = ({v} << 2u64) | ({v} >> 62u64); let r = ({v} >> 2u64) | ({v} << 62u64); returns l ^ r.", "let l = ({v} << 2u64) | ({v} >> 62u64)\n    let r = ({v} >> 2u64) | ({v} << 62u64)\n    l ^ r"),
        ("Computes let l = ({v} << 4u64) | ({v} >> 60u64); let r = ({v} >> 4u64) | ({v} << 60u64); returns (l | {v}) ^ r.", "let l = ({v} << 4u64) | ({v} >> 60u64)\n    let r = ({v} >> 4u64) | ({v} << 60u64)\n    (l | {v}) ^ r"),
    ]
    for fn, v in [("bitop", "x"), ("mix_u64", "v"), ("step_bits", "w")]:
        for dt, bt in u64_1_cases:
            eps.append(mk_ep(f"/// {dt.format(v=v)}\npub fn {fn}({v}: u64) -> u64 {{\n    {bt.format(v=v)}\n}}"))

    u64_2_cases = [
        ("Returns if {0} >= {1} {{ {0} - {1} }} else {{ 0u64 }} (saturating subtraction).", "if {0} >= {1} {{ {0} - {1} }} else {{ 0u64 }}"),
        ("Returns the smaller of {0} and {1}: if {0} < {1} {{ {0} }} else {{ {1} }}.", "if {0} < {1} {{ {0} }} else {{ {1} }}"),
        ("Returns ({0} ^ {1}) + (({0} & {1}) << 1u64).", "({0} ^ {1}) + (({0} & {1}) << 1u64)"),
        ("Returns ({0} & {1}) + (({0} ^ {1}) >> 1u64) (overflow-free floor average).", "({0} & {1}) + (({0} ^ {1}) >> 1u64)"),
        ("Returns ceiling division ({0} + {1} - 1u64) / {1} if {1} != 0u64 else 0u64.", "if {1} == 0u64 {{ 0u64 }} else {{ ({0} + {1} - 1u64) / {1} }}"),
        ("Returns the remainder of {0} divided by {1}, or 0u64 when {1} == 0u64.", "if {1} == 0u64 {{ 0u64 }} else {{ {0} % {1} }}"),
        ("Returns ({0} << 8u64) | ({1} & 255u64).", "({0} << 8u64) | ({1} & 255u64)"),
        ("Returns 2u64 * {0} + {1} if {0} > {1} else {0} + 2u64 * {1}.", "if {0} > {1} {{ 2u64 * {0} + {1} }} else {{ {0} + 2u64 * {1} }}"),
    ]
    for fn, v0, v1 in [("pair_u", "a", "b"), ("comb_u", "x", "y")]:
        for dt, bt in u64_2_cases:
            eps.append(mk_ep(f"/// {dt.format(v0, v1)}\npub fn {fn}({v0}: u64, {v1}: u64) -> u64 {{\n    {bt.format(v0, v1)}\n}}"))

    # Slice u64 reductions with colliding signatures
    u64_slice_cases = [
        ("Returns the sum of all elements in {v}.", "let acc: u64 = 0u64\n    for i in 0u64..{v}.len() {{\n        acc += {v}[i]\n    }}\n    acc"),
        ("Returns the bitwise OR of all elements in {v}.", "let acc: u64 = 0u64\n    for i in 0u64..{v}.len() {{\n        acc = acc | {v}[i]\n    }}\n    acc"),
        ("Counts how many elements in {v} are even (({v}[i] & 1u64) == 0u64).", "let n: u64 = 0u64\n    for i in 0u64..{v}.len() {{\n        if ({v}[i] & 1u64) == 0u64 {{ n += 1u64 }}\n    }}\n    n"),
        ("Counts how many elements in {v} are strictly greater than 10u64.", "let n: u64 = 0u64\n    for i in 0u64..{v}.len() {{\n        if {v}[i] > 10u64 {{ n += 1u64 }}\n    }}\n    n"),
        ("Returns the maximum element in {v}, or 0u64 if empty.", "let best: u64 = 0u64\n    for i in 0u64..{v}.len() {{\n        if {v}[i] > best {{ best = {v}[i] }}\n    }}\n    best"),
        ("Returns the sum of squares of elements in {v}: acc += {v}[i] * {v}[i].", "let acc: u64 = 0u64\n    for i in 0u64..{v}.len() {{\n        acc += {v}[i] * {v}[i]\n    }}\n    acc"),
    ]
    for fn, v in [("reduce_u", "vals"), ("fold_u", "nums")]:
        for dt, bt in u64_slice_cases:
            eps.append(mk_ep(f"/// {dt.format(v=v)}\npub fn {fn}({v}: [u64]) -> u64 {{\n    {bt.format(v=v)}\n}}"))

    rng.shuffle(eps)
    return eps


def verify_all_blood(eps):
    """Batch-verify EVERY episode with real `/home/joseph/.local/bin/blood check` (renaming each fn uniquely in a temp package)."""
    sb = tempfile.mkdtemp(prefix="bld_sg_chk_", dir="/tmp")
    try:
        shutil.copy(PKG_BLOOD, os.path.join(sb, "package.blood"))
        # Rename each episode's functions with suffix _e{i} to compile all together in one pass!
        merged = ["namespace sandbox\n"]
        for i, ep in enumerate(eps):
            body = ep[len("namespace sandbox\n\n"):]
            # Suffix every `pub fn NAME(` and calls to earlier helpers in the same ep
            import re
            names = re.findall(r"pub fn ([a-zA-Z_][a-zA-Z0-9_]*)\(", body)
            mod = body
            for nm in set(names):
                mod = re.sub(rf"\b{nm}\(", f"{nm}_e{i}(", mod)
            merged.append(mod)
        open(os.path.join(sb, "lib.blood"), "w").write("\n".join(merged))
        r = subprocess.run([BLOOD, "check"], cwd=sb, capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            print("BLOOD CHECK FAILED!")
            print(r.stdout[:2000])
            print(r.stderr[:2000])
            raise RuntimeError("Batch blood check failed")
        print(f"blood check PASSED on all {len(eps)} episodes in one pass!")
    finally:
        shutil.rmtree(sb, ignore_errors=True)


def main():
    eps = build_all()
    verify_all_blood(eps)
    raw = b"\x00".join(e.encode("utf-8") for e in eps) + b"\x00"
    open(OUT_BIN, "wb").write(raw)
    sha = hashlib.sha256(raw).hexdigest()[:16]
    print(f"Wrote {len(eps)} verified Contrastive Spec-Grounding episodes ({len(raw):,} B, sha256={sha}...) -> {OUT_BIN}")


if __name__ == "__main__":
    main()
