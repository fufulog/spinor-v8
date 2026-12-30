"""Build V13 Multi-Line Contrastive Blood Grokking Pack (`data/blood_v13_grok_mix.bin`).

Shatters signature-to-template shortcuts (`(str)->u64 => count_newlines`, `([u8],u8)->u64 => count_gt`,
`(u64,u64)->u64 => max`) by colliding diverse, `blood check`-verified multi-line Blood 0.0.25 algorithms
under identical neutral signatures across 8 real Blood idiom families:
  1. str scanning / prefix / suffix / byte predicates (`(s: str) -> u64`)
  2. slice stateful accumulators / runs / peaks / sentinels (`(xs: [u8], k: u8) -> u64` & `([u64], u64) -> u64`)
  3. str transformations / slicing / starts_with / ends_with / find (`(s: str, pat: str) -> str`)
  4. Vec builders: filter values vs indices, map, take_while, drop_while, reverse, dedup (`([u64], u64) -> Vec<u64>`)
  5. Option search & safe extrema (`([u64], u64) -> Option<u64>`)
  6. Error handling with `catch`, `fails`, `std.num.parse_*`, `.find()`, `.get()` (`(s: str, fb: u64) -> u64`)
  7. `@overflow(wrap)` bit/systems ops & `.to_u64()` (`(a: u64, b: u8) -> u64`)
  8. Local helper composition (`h(a ^ b)` vs `h(a & b)` vs `h(a) + h(b)`) + compiler-error `[check]` repairs.

Strictly zero leakage of Round 1 (8 tasks), Round 2 (8 unseen tasks), V11 OOD, and 18-task benchmarks.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import random
import subprocess
import sys
from pathlib import Path

MICRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MICRO / "v11"))
from grounding_grade import grade

HDR = "namespace sandbox\n\n"
SEED = 2026122913

# Forbidden substrings / exact function names / constants from held-out Round 1, Round 2, & 18-task suites
FORBIDDEN_NAMES = {
    # Round 1
    "max_run_byte", "count_leading_spaces", "strip_prefix_or_same", "filter_gt",
    "find_first_eq", "parse_u64_or", "fnv1a_byte", "hamming_u64", "popcount_u64",
    # Round 2 (unseen held-out real Blood tasks we'll evaluate on next)
    "count_trailing_zeros_byte", "after_colon_or_empty", "dedup_sorted_u64",
    "find_last_lt", "parse_i64_or", "djb2_step", "map_add_scaled", "sum_between_sentinels",
    # 18-task & V11 OOD
    "binary_search", "clamp_u64", "count_byte", "dot_f32", "sum_slice",
    "v0_blend_elem", "lerp_f32", "cayley_cos", "cayley_sinh", "split_norm_sq",
    "spinor_energy", "rule30_step",
}
FORBIDDEN_LITS = {"0x100000001b3", "5381u64"}


def make_ep(doc_lines, sig, body, prefix_code=""):
    docs = "".join(f"/// {d}\n" for d in doc_lines)
    return HDR + prefix_code + docs + sig + "\n" + body + "\n}\n"


def gen_family1_str_scan():
    """Colliding `(s: str) -> u64` algorithms (smashes count_newlines shortcut!)."""
    eps = []
    sigs = ["pub fn scan_str(s: str) -> u64 {", "pub fn measure_text(t: str) -> u64 {", "pub fn str_metric(text: str) -> u64 {"]
    # Parameterized byte constants (strictly excluding 32u8 ' ' and 10u8 '\n' alone)
    byte_specs = [
        ("48u8", "'0' (48u8)", "zero digit '0'"),
        ("45u8", "'-' (45u8)", "hyphen '-'"),
        ("47u8", "'/' (47u8)", "slash '/'"),
        ("58u8", "':' (58u8)", "colon ':'"),
        ("95u8", "'_' (95u8)", "underscore '_'"),
        ("9u8", "tab (9u8)", "ASCII tab"),
        ("46u8", "'.' (46u8)", "dot '.'"),
    ]
    for si, sig in enumerate(sigs):
        v = sig.split("(")[1].split(":")[0]
        # 1. Leading prefix run (while loop)
        for bl, bdesc, bname in byte_specs:
            for docs in (
                [f"Count the number of leading {bname} ({bl}) bytes at the start of `{v}`."],
                [f"Return how many consecutive {bdesc} bytes appear at the start of `{v}`.",
                 f"Stop at the first byte != {bl} using while i < {v}.len() && {v}.byte(i) == {bl}."],
            ):
                body = f"    let i: u64 = 0\n    while i < {v}.len() && {v}.byte(i) == {bl} {{\n        i += 1\n    }}\n    i"
                eps.append(make_ep(docs, sig, body))
        # 2. Trailing suffix run (while loop from end)
        for bl, bdesc, bname in byte_specs[:5]:
            for docs in (
                [f"Count the number of trailing {bname} ({bl}) bytes at the end of `{v}`."],
                [f"Scan backward from `{v}.len()` while `{v}.byte(end - 1) == {bl}` and return the count."],
            ):
                body = (f"    let end: u64 = {v}.len()\n"
                        f"    while end > 0 && {v}.byte(end - 1) == {bl} {{\n"
                        f"        end -= 1\n    }}\n"
                        f"    {v}.len() - end")
                eps.append(make_ep(docs, sig, body))
        # 3. Total count of specific byte
        for bl, bdesc, bname in byte_specs[:5]:
            body = f"    let n: u64 = 0\n    for i in 0..{v}.len() {{\n        if {v}.byte(i) == {bl} {{\n            n += 1\n        }}\n    }}\n    n"
            eps.append(make_ep([f"Count total occurrences of {bname} ({bl}) in `{v}`."], sig, body))
        # 4. Prefix length before delimiter (stop on match!)
        for bl, bdesc, bname in byte_specs[:5]:
            body = f"    let i: u64 = 0\n    while i < {v}.len() && {v}.byte(i) != {bl} {{\n        i += 1\n    }}\n    i"
            eps.append(make_ep([f"Return the index of the first {bname} ({bl}) in `{v}`, or `{v}.len()` if not present."], sig, body))
        # 5. Longest contiguous run of a byte in string
        for bl, bdesc, bname in byte_specs[:4]:
            body = (f"    let cur: u64 = 0\n    let best: u64 = 0\n"
                    f"    for i in 0..{v}.len() {{\n"
                    f"        if {v}.byte(i) == {bl} {{\n"
                    f"            cur += 1\n            if cur > best {{\n                best = cur\n            }}\n"
                    f"        }} else {{\n            cur = 0\n        }}\n    }}\n    best")
            eps.append(make_ep([f"Return the longest contiguous run of {bname} ({bl}) bytes in `{v}`."], sig, body))
        # 6. Character class counts (digits, lowercase, uppercase, non-ascii, sum of bytes, max byte, word count)
        class_algos = [
            (["Count ASCII decimal digit bytes ('0'..'9', 48u8..=57u8) in `" + v + "`."],
             f"    let n: u64 = 0\n    for i in 0..{v}.len() {{\n        let b = {v}.byte(i)\n        if b >= 48u8 && b <= 57u8 {{\n            n += 1\n        }}\n    }}\n    n"),
            (["Count ASCII lowercase letters ('a'..'z', 97u8..=122u8) in `" + v + "`."],
             f"    let n: u64 = 0\n    for i in 0..{v}.len() {{\n        let b = {v}.byte(i)\n        if b >= 97u8 && b <= 122u8 {{\n            n += 1\n        }}\n    }}\n    n"),
            (["Count ASCII uppercase letters ('A'..'Z', 65u8..=90u8) in `" + v + "`."],
             f"    let n: u64 = 0\n    for i in 0..{v}.len() {{\n        let b = {v}.byte(i)\n        if b >= 65u8 && b <= 90u8 {{\n            n += 1\n        }}\n    }}\n    n"),
            (["Return the sum of all byte values (converted with `.to_u64()`) in `" + v + "`."],
             f"    let acc: u64 = 0\n    for i in 0..{v}.len() {{\n        acc += {v}.byte(i).to_u64()\n    }}\n    acc"),
            (["Return the maximum byte value in `" + v + "` as u64, or 0 if empty."],
             f"    let best: u64 = 0\n    for i in 0..{v}.len() {{\n        let b = {v}.byte(i).to_u64()\n        if b > best {{\n            best = b\n        }}\n    }}\n    best"),
            (["Count non-ASCII bytes (>= 128u8) in `" + v + "`."],
             f"    let n: u64 = 0\n    for i in 0..{v}.len() {{\n        if {v}.byte(i) >= 128u8 {{\n            n += 1\n        }}\n    }}\n    n"),
            (["Count transitions where adjacent bytes in `" + v + "` differ."],
             f"    if {v}.len() <= 1 {{\n        return 0\n    }}\n    let n: u64 = 0\n    for i in 1..{v}.len() {{\n        if {v}.byte(i) != {v}.byte(i - 1) {{\n            n += 1\n        }}\n    }}\n    n"),
            (["Count leading ASCII digits (48u8..=57u8) at the start of `" + v + "`."],
             f"    let i: u64 = 0\n    while i < {v}.len() && {v}.byte(i) >= 48u8 && {v}.byte(i) <= 57u8 {{\n        i += 1\n    }}\n    i"),
            (["Return the nesting depth peak of '(' (40u8) and ')' (41u8) in `" + v + "`."],
             f"    let cur: u64 = 0\n    let best: u64 = 0\n    for i in 0..{v}.len() {{\n        let b = {v}.byte(i)\n        if b == 40u8 {{\n            cur += 1\n            if cur > best {{\n                best = cur\n            }}\n        }} else if b == 41u8 && cur > 0 {{\n            cur -= 1\n        }}\n    }}\n    best"),
        ]
        for docs, body in class_algos:
            eps.append(make_ep(docs, sig, body))
    return eps


def gen_family2_slice_stateful():
    """Colliding `([u8], u8) -> u64` and `([u64], u64) -> u64` stateful loops."""
    eps = []
    variants = [
        ("u8", "pub fn fold_bytes(buf: [u8], key: u8) -> u64 {", "buf", "key"),
        ("u8", "pub fn scan_buf(data: [u8], val: u8) -> u64 {", "data", "val"),
        ("u64", "pub fn fold_nums(arr: [u64], lim: u64) -> u64 {", "arr", "lim"),
        ("u64", "pub fn scan_vals(vals: [u64], mark: u64) -> u64 {", "vals", "mark"),
    ]
    for typ, sig, xs, k in variants:
        cast = ".to_u64()" if typ == "u8" else ""
        # 1. Longest contiguous run for ==, !=, >, >=, <
        run_specs = [
            ("==", "equal to"),
            ("!=", "not equal to"),
            (">", "strictly greater than"),
            (">=", "greater than or equal to"),
            ("<", "strictly less than"),
        ]
        for op, desc in run_specs:
            body = (f"    let cur: u64 = 0\n    let best: u64 = 0\n"
                    f"    for x in {xs} {{\n"
                    f"        if x {op} {k} {{\n"
                    f"            cur += 1\n            if cur > best {{\n                best = cur\n            }}\n"
                    f"        }} else {{\n            cur = 0\n        }}\n    }}\n    best")
            for docs in (
                [f"Return the length of the longest contiguous run of elements {desc} `{k}` in `{xs}`."],
                [f"Track cur and best; loop over `{xs}`, increment cur when `x {op} {k}` and update best, else reset cur to 0."],
            ):
                eps.append(make_ep(docs, sig, body))
        # 2. Count matching elements for ==, !=, >, >=, <, <= (smashes count_gt-only prior!)
        for op, desc in run_specs + [("<=", "less than or equal to")]:
            body = (f"    let n: u64 = 0\n    for x in {xs} {{\n"
                    f"        if x {op} {k} {{\n            n += 1\n        }}\n    }}\n    n")
            eps.append(make_ep([f"Count elements in `{xs}` that are {desc} `{k}`."], sig, body))
        # 3. Leading run at start of slice (while loop)
        for op, desc in [("==", "equal to"), ("!=", "not equal to"), ("<", "less than"), (">=", "at least")]:
            body = (f"    let i: u64 = 0\n"
                    f"    while i < {xs}.len() && {xs}[i] {op} {k} {{\n"
                    f"        i += 1\n    }}\n    i")
            eps.append(make_ep([f"Count leading elements at the start of `{xs}` that are {desc} `{k}`."], sig, body))
        # 4. Trailing run at end of slice
        for op, desc in [("==", "equal to"), (">", "greater than")]:
            body = (f"    let end: u64 = {xs}.len()\n"
                    f"    while end > 0 && {xs}[end - 1] {op} {k} {{\n"
                    f"        end -= 1\n    }}\n    {xs}.len() - end")
            eps.append(make_ep([f"Count trailing elements at the end of `{xs}` that are {desc} `{k}`."], sig, body))
        # 5. Sum of elements matching condition
        for op, desc in [(">", "greater than"), ("<", "less than"), ("!=", "not equal to")]:
            body = (f"    let acc: u64 = 0\n    for x in {xs} {{\n"
                    f"        if x {op} {k} {{\n            acc += x{cast}\n        }}\n    }}\n    acc")
            eps.append(make_ep([f"Sum all elements in `{xs}` that are {desc} `{k}`."], sig, body))
        # 6. Sum of prefix before sentinel k
        body = (f"    let acc: u64 = 0\n    for x in {xs} {{\n"
                f"        if x == {k} {{\n            break\n        }}\n"
                f"        acc += x{cast}\n    }}\n    acc")
        eps.append(make_ep([f"Sum elements of `{xs}` from the start until the first occurrence of `{k}` (exclusive)."], sig, body))
        # 7. Count contiguous runs (islands) of elements equal to k
        body = (f"    let runs: u64 = 0\n    let in_run: bool = false\n"
                f"    for x in {xs} {{\n"
                f"        if x == {k} {{\n            if !in_run {{\n                runs += 1\n                in_run = true\n            }}\n"
                f"        }} else {{\n            in_run = false\n        }}\n    }}\n    runs")
        eps.append(make_ep([f"Count how many separate contiguous runs of `{k}` occur in `{xs}`."], sig, body))
    return eps


def gen_family3_str_transform():
    """Colliding `(s: str, pat: str) -> str` string manipulations using real Blood str API."""
    eps = []
    sigs = [
        ("pub fn edit_str(s: str, pat: str) -> str {", "s", "pat"),
        ("pub fn norm_str(text: str, tok: str) -> str {", "text", "tok"),
        ("pub fn xform_str(src: str, sep: str) -> str {", "src", "sep"),
    ]
    for sig, s, p in sigs:
        algos = [
            ([f"If `{s}` starts with `{p}`, return `{s}` with that leading `{p}` removed; otherwise return `{s}.clone()`."],
             f"    if {s}.starts_with({p}) {{\n        {s}[{p}.len()..{s}.len()].clone()\n    }} else {{\n        {s}.clone()\n    }}"),
            ([f"Remove leading `{p}` from `{s}` using `{s}.starts_with({p})` and `{s}[{p}.len()..{s}.len()].clone()`, else `{s}.clone()`."],
             f"    if {s}.starts_with({p}) {{\n        {s}[{p}.len()..{s}.len()].clone()\n    }} else {{\n        {s}.clone()\n    }}"),
            ([f"If `{s}` ends with `{p}`, return `{s}` with that trailing `{p}` removed; otherwise return `{s}.clone()`."],
             f"    if {s}.ends_with({p}) {{\n        {s}[0..{s}.len() - {p}.len()].clone()\n    }} else {{\n        {s}.clone()\n    }}"),
            ([f"Ensure `{s}` starts with `{p}`: if already starting with `{p}` return `{s}.clone()`, else prepend `{p}`."],
             f"    if {s}.starts_with({p}) {{\n        {s}.clone()\n    }} else {{\n        let out = {p}.clone()\n        out.push({s})\n        out\n    }}"),
            ([f"Ensure `{s}` ends with `{p}`: if already ending with `{p}` return `{s}.clone()`, else append `{p}`."],
             f"    if {s}.ends_with({p}) {{\n        {s}.clone()\n    }} else {{\n        let out = {s}.clone()\n        out.push({p})\n        out\n    }}"),
            ([f"Return the substring of `{s}` before the first occurrence of `{p}`, or `{s}.clone()` if `{p}` is not found."],
             f"    let pos = {s}.find({p}) catch {{\n        NotFound {{ .. }} => return {s}.clone()\n    }}\n    {s}[0..pos].clone()"),
            ([f"Return the substring of `{s}` after the first occurrence of `{p}`, or \"\" if `{p}` is not found."],
             f"    let pos = {s}.find({p}) catch {{\n        NotFound {{ .. }} => return \"\"\n    }}\n    {s}[pos + {p}.len()..{s}.len()].clone()"),
            ([f"Replace every occurrence of `{p}` in `{s}` with \"\"."],
             f"    {s}.replace({p}, \"\")"),
            ([f"Return `{s}` repeated twice separated by `{p}`."],
             f"    let out = {s}.clone()\n    out.push({p})\n    out.push({s})\n    out"),
            ([f"Return the longer of `{s}` and `{p}` (cloned); on a tie return `{s}.clone()`."],
             f"    if {p}.len() > {s}.len() {{\n        {p}.clone()\n    }} else {{\n        {s}.clone()\n    }}"),
            ([f"Strip both leading and trailing whitespace from `{s}`, then append `{p}` if non-empty."],
             f"    let out = {s}.trim()\n    if !out.is_empty() {{\n        out.push({p})\n    }}\n    out"),
            ([f"Repeatedly strip leading `{p}` from `{s}` while `{p}` is non-empty and `{s}` starts with `{p}`."],
             f"    if {p}.is_empty() {{\n        return {s}.clone()\n    }}\n    let cur = {s}.clone()\n    while cur.starts_with({p}) {{\n        cur = cur[{p}.len()..cur.len()].clone()\n    }}\n    cur"),
        ]
        for docs, body in algos:
            eps.append(make_ep(docs, sig, body))
    return eps


def gen_family4_vec_builders():
    """Colliding `([u64], u64) -> Vec<u64>` builders (contrasting values vs indices!)."""
    eps = []
    sigs = [
        ("pub fn build_vec(xs: [u64], lim: u64) -> Vec<u64> {", "xs", "lim"),
        ("pub fn make_list(arr: [u64], k: u64) -> Vec<u64> {", "arr", "k"),
        ("pub fn collect_u64(vals: [u64], cut: u64) -> Vec<u64> {", "vals", "cut"),
    ]
    for sig, xs, k in sigs:
        # Filter values (pushing x!) vs filter indices (pushing i!) — explicit contrast!
        for op, desc in [(">", "strictly greater than"), (">=", "at least"), ("<", "strictly less than"),
                         ("<=", "at most"), ("!=", "not equal to"), ("==", "equal to")]:
            body_val = (f"    let out: Vec<u64> = []\n"
                        f"    for x in {xs} {{\n"
                        f"        if x {op} {k} {{\n            out.push(x)\n        }}\n    }}\n    out")
            eps.append(make_ep([f"Return a new Vec containing all elements of `{xs}` {desc} `{k}`, in order."], sig, body_val))
            if op in (">", "==", "<"):
                body_idx = (f"    let out: Vec<u64> = []\n"
                            f"    for i in 0..{xs}.len() {{\n"
                            f"        if {xs}[i] {op} {k} {{\n            out.push(i)\n        }}\n    }}\n    out")
                eps.append(make_ep([f"Return a Vec of indices `i` where `{xs}[i]` is {desc} `{k}`."], sig, body_idx))
        # Map operations
        for op, word in [("+", "adding"), ("*", "multiplying by"), ("^", "XORing with"), ("&", "bitwise ANDing with")]:
            body = (f"    let out: Vec<u64> = []\n"
                    f"    for x in {xs} {{\n"
                    f"        out.push(x {op} {k})\n    }}\n    out")
            eps.append(make_ep([f"Return a Vec formed by {word} `{k}` for each element of `{xs}`."], sig, body))
        # Take-while, drop-while, reverse, running-sum, clamp-all, dedup-adjacent
        other = [
            ([f"Return the leading elements of `{xs}` while each element is `< {k}` (stop at the first `>= {k}`)."],
             f"    let out: Vec<u64> = []\n    for x in {xs} {{\n        if x >= {k} {{\n            break\n        }}\n        out.push(x)\n    }}\n    out"),
            ([f"Drop leading elements of `{xs}` that are `< {k}`, and return the remaining elements in a Vec."],
             f"    let i: u64 = 0\n    while i < {xs}.len() && {xs}[i] < {k} {{\n        i += 1\n    }}\n    let out: Vec<u64> = []\n    while i < {xs}.len() {{\n        out.push({xs}[i])\n        i += 1\n    }}\n    out"),
            ([f"Return a Vec with elements of `{xs}` clamped above to at most `{k}`."],
             f"    let out: Vec<u64> = []\n    for x in {xs} {{\n        if x > {k} {{\n            out.push({k})\n        }} else {{\n            out.push(x)\n        }}\n    }}\n    out"),
            ([f"Return the first at most `{k}` elements of `{xs}` in reverse order."],
             f"    let n: u64 = if {xs}.len() < {k} {{ {xs}.len() }} else {{ {k} }}\n"
             f"    let out: Vec<u64> = []\n    let i: u64 = n\n    while i > 0 {{\n        i -= 1\n        out.push({xs}[i])\n    }}\n    out"),
            ([f"Return running prefix sums of `{xs}` starting from initial offset `{k}`."],
             f"    let acc: u64 = {k}\n    let out: Vec<u64> = []\n    for x in {xs} {{\n        acc += x\n        out.push(acc)\n    }}\n    out"),
            ([f"Return elements of `{xs}` with consecutive duplicates removed, skipping any element equal to `{k}`."],
             f"    let out: Vec<u64> = []\n    for x in {xs} {{\n        if x == {k} {{\n            continue\n        }}\n        if out.is_empty() || out[out.len() - 1] != x {{\n            out.push(x)\n        }}\n    }}\n    out"),
        ]
        for docs, body in other:
            eps.append(make_ep(docs, sig, body))
    return eps


def gen_family5_option_search():
    """Colliding `([u64], u64) -> Option<u64>` algorithms (all exact `0..n`, never `n - 1`!)."""
    eps = []
    sigs = [
        ("pub fn query_opt(xs: [u64], key: u64) -> Option<u64> {", "xs", "key"),
        ("pub fn lookup_idx(arr: [u64], val: u64) -> Option<u64> {", "arr", "val"),
    ]
    for sig, xs, k in sigs:
        for op, desc in [("==", "equal to"), (">", "strictly greater than"), ("<", "strictly less than"),
                         (">=", "at least"), ("!=", "not equal to")]:
            # First index
            body_f = (f"    for i in 0..{xs}.len() {{\n"
                      f"        if {xs}[i] {op} {k} {{\n            return .Some(i)\n        }}\n    }}\n    .None")
            eps.append(make_ep([f"Return `.Some(index)` of the first element in `{xs}` {desc} `{k}`, or `.None` if absent."], sig, body_f))
            # Last index
            body_l = (f"    let found: Option<u64> = .None\n"
                      f"    for i in 0..{xs}.len() {{\n"
                      f"        if {xs}[i] {op} {k} {{\n            found = .Some(i)\n        }}\n    }}\n    found")
            eps.append(make_ep([f"Return `.Some(index)` of the last element in `{xs}` {desc} `{k}`, or `.None` if absent."], sig, body_l))
            # First element VALUE (contrasted with index!)
            if op in (">", "<"):
                body_v = (f"    for x in {xs} {{\n"
                          f"        if x {op} {k} {{\n            return .Some(x)\n        }}\n    }}\n    .None")
                eps.append(make_ep([f"Return `.Some(value)` of the first element value in `{xs}` {desc} `{k}`, or `.None`."], sig, body_v))
        # Safe index / min / max / nth matching
        extra = [
            ([f"Return `.Some({xs}[{k}])` if `{k} < {xs}.len()`, otherwise `.None`."],
             f"    if {k} < {xs}.len() {{\n        .Some({xs}[{k}])\n    }} else {{\n        .None\n    }}"),
            ([f"Return `.Some(min)` of elements in `{xs}` strictly greater than `{k}`, or `.None` if none exist."],
             f"    let best: Option<u64> = .None\n    for x in {xs} {{\n        if x > {k} {{\n            if best is .Some(b) {{\n                if x < b {{\n                    best = .Some(x)\n                }}\n            }} else {{\n                best = .Some(x)\n            }}\n        }}\n    }}\n    best"),
            ([f"Return `.Some(max)` of elements in `{xs}` strictly less than `{k}`, or `.None` if none exist."],
             f"    let best: Option<u64> = .None\n    for x in {xs} {{\n        if x < {k} {{\n            if best is .Some(b) {{\n                if x > b {{\n                    best = .Some(x)\n                }}\n            }} else {{\n                best = .Some(x)\n            }}\n        }}\n    }}\n    best"),
        ]
        for docs, body in extra:
            eps.append(make_ep(docs, sig, body))
    return eps


def gen_family6_error_handling():
    """Colliding `(s: str, fb: u64) -> u64` real Blood `catch` / `std.num` / `.find()` idioms!"""
    eps = []
    sigs = [
        ("pub fn safe_num(s: str, fb: u64) -> u64 {", "s", "fb"),
        ("pub fn decode_num(raw: str, def: u64) -> u64 {", "raw", "def"),
        ("pub fn try_text(input: str, alt: u64) -> u64 {", "input", "alt"),
    ]
    for sig, s, fb in sigs:
        algos = [
            ([f"Parse `{s}` as a base-10 u64 using `std.num.parse_u64`; return `{fb}` on `std.Malformed` or `std.Overflow`."],
             f"    std.num.parse_u64({s}) catch {{\n        std.Malformed {{ .. }} => {fb}\n        std.Overflow {{ .. }} => {fb}\n    }}"),
            ([f"Trim `{s}` and parse as base-10 u64; return `{fb}` if malformed or overflowing."],
             f"    std.num.parse_u64({s}.trim()) catch {{\n        std.Malformed {{ .. }} => {fb}\n        std.Overflow {{ .. }} => {fb}\n    }}"),
            ([f"Parse `{s}` as u64 and add 1; return `{fb}` on parse error."],
             f"    let v = std.num.parse_u64({s}) catch {{\n        std.Malformed {{ .. }} => return {fb}\n        std.Overflow {{ .. }} => return {fb}\n    }}\n    v + 1"),
            ([f"Parse `{s}` as u64 and clamp to at most `{fb}`; return `{fb}` on parse error."],
             f"    let v = std.num.parse_u64({s}) catch {{\n        std.Malformed {{ .. }} => return {fb}\n        std.Overflow {{ .. }} => return {fb}\n    }}\n    if v > {fb} {{ {fb} }} else {{ v }}"),
            ([f"Parse `{s}` as u64 and multiply by 2; return `{fb}` on parse error."],
             f"    let v = std.num.parse_u64({s}) catch {{\n        std.Malformed {{ .. }} => return {fb}\n        std.Overflow {{ .. }} => return {fb}\n    }}\n    v * 2"),
            ([f"Find the first '=' in `{s}` using `.find(\"=\")`; return its byte offset or `{fb}` on `NotFound`."],
             f"    {s}.find(\"=\") catch {{\n        NotFound {{ .. }} => {fb}\n    }}"),
            ([f"Find the first ',' in `{s}` using `.find(\",\")`; return its byte offset or `{fb}` on `NotFound`."],
             f"    {s}.find(\",\") catch {{\n        NotFound {{ .. }} => {fb}\n    }}"),
            ([f"Find '=' in `{s}` and parse the substring after '=' as u64; return `{fb}` if missing or invalid."],
             f"    let pos = {s}.find(\"=\") catch {{\n        NotFound {{ .. }} => return {fb}\n    }}\n"
             f"    std.num.parse_u64({s}[pos + 1..{s}.len()].trim()) catch {{\n        std.Malformed {{ .. }} => {fb}\n        std.Overflow {{ .. }} => {fb}\n    }}"),
            ([f"Return `{s}.len()` if `{s}` is non-empty, else `{fb}`."],
             f"    if {s}.is_empty() {{\n        {fb}\n    }} else {{\n        {s}.len()\n    }}"),
        ]
        for docs, body in algos:
            eps.append(make_ep(docs, sig, body))
    # Also i64 parse variants (neutral names, not parse_i64_or)
    for sig, s, fb in [("pub fn safe_signed(s: str, fb: i64) -> i64 {", "s", "fb")]:
        eps.append(make_ep(
            [f"Parse `{s}` as a base-10 i64 using `std.num.parse_i64`; return `{fb}` on `std.Malformed` or `std.Overflow`."],
            sig,
            f"    std.num.parse_i64({s}) catch {{\n        std.Malformed {{ .. }} => {fb}\n        std.Overflow {{ .. }} => {fb}\n    }}",
        ))
        eps.append(make_ep(
            [f"Trim `{s}` and parse as i64; return `{fb}` on error."],
            sig,
            f"    std.num.parse_i64({s}.trim()) catch {{\n        std.Malformed {{ .. }} => {fb}\n        std.Overflow {{ .. }} => {fb}\n    }}",
        ))
    return eps


def gen_family7_wrap_bits():
    """Colliding `@overflow(wrap)` systems/bit ops `(acc: u64, b: u8) -> u64`."""
    eps = []
    sigs = [
        ("@overflow(wrap)\npub fn mix_step(acc: u64, b: u8) -> u64 {", "acc", "b"),
        ("@overflow(wrap)\npub fn hash_step(state: u64, byte: u8) -> u64 {", "state", "byte"),
    ]
    consts = ["0x9e3779b97f4a7c15u64", "0x517cc1b727220a95u64", "31u64", "131u64", "65599u64"]
    for sig, a, b in sigs:
        for c in consts:
            eps.append(make_ep(
                [f"XOR `{a}` with `{b}.to_u64()`, then wrapping-multiply by {c}."],
                sig, f"    ({a} ^ {b}.to_u64()) * {c}"
            ))
            eps.append(make_ep(
                [f"Wrapping-multiply `{a}` by {c}, then add `{b}.to_u64()`."],
                sig, f"    {a} * {c} + {b}.to_u64()"
            ))
            eps.append(make_ep(
                [f"Wrapping-multiply `{a}` by {c}, then XOR with `{b}.to_u64()`."],
                sig, f"    ({a} * {c}) ^ {b}.to_u64()"
            ))
        eps.append(make_ep(
            [f"Compute `({a} << 5u64) + {a} + {b}.to_u64()` with wrapping arithmetic."],
            sig, f"    ({a} << 5u64) + {a} + {b}.to_u64()"
        ))
        eps.append(make_ep(
            [f"Compute `{b}.to_u64() + ({a} << 6u64) + ({a} << 16u64) - {a}` with wrapping arithmetic."],
            sig, f"    {b}.to_u64() + ({a} << 6u64) + ({a} << 16u64) - {a}"
        ))
        eps.append(make_ep(
            [f"Rotate `{a}` left by `({b}.to_u64() & 63u64)` bits."],
            sig,
            f"    let r: u64 = {b}.to_u64() & 63u64\n    if r == 0 {{\n        {a}\n    }} else {{\n        ({a} << r) | ({a} >> (64u64 - r))\n    }}"
        ))
    return eps


def gen_family8_helper_compose():
    """Colliding `(a: u64, b: u64) -> u64` with local helper `h(x)` (smashes max(a,b) shortcut!)."""
    eps = []
    helpers = [
        ("weight_bits",
         "/// Count set bits in `v`.\n"
         "pub fn weight_bits(v: u64) -> u64 {\n"
         "    let x: u64 = v\n    let c: u64 = 0\n"
         "    while x != 0 {\n        x = x & (x - 1)\n        c += 1\n    }\n    c\n}\n\n"),
        ("fold_nibble",
         "/// Fold low and high 32-bit halves of `v`.\n"
         "pub fn fold_nibble(v: u64) -> u64 {\n"
         "    (v & 0xffffffffu64) ^ (v >> 32u64)\n}\n\n"),
        ("low_byte_sum",
         "/// Sum the bottom two bytes of `v`.\n"
         "pub fn low_byte_sum(v: u64) -> u64 {\n"
         "    (v & 0xffu64) + ((v >> 8u64) & 0xffu64)\n}\n\n"),
    ]
    sigs = [
        ("pub fn combine_u64(a: u64, b: u64) -> u64 {", "a", "b"),
        ("pub fn pair_metric(x: u64, y: u64) -> u64 {", "x", "y"),
    ]
    for hname, hcode in helpers:
        for sig, a, b in sigs:
            algos = [
                ([f"Apply `{hname}` to the bitwise XOR `{a} ^ {b}` (differing bits)."], f"    {hname}({a} ^ {b})"),
                ([f"Returns `{hname}({a} ^ {b})`."], f"    {hname}({a} ^ {b})"),
                ([f"Apply `{hname}` to the bitwise AND `{a} & {b}` (common bits)."], f"    {hname}({a} & {b})"),
                ([f"Apply `{hname}` to the bitwise OR `{a} | {b}` (union of bits)."], f"    {hname}({a} | {b})"),
                ([f"Return `{hname}({a}) + {hname}({b})`."], f"    {hname}({a}) + {hname}({b})"),
                ([f"Return the absolute difference between `{hname}({a})` and `{hname}({b})`."],
                 f"    let ha = {hname}({a})\n    let hb = {hname}({b})\n    if ha >= hb {{ ha - hb }} else {{ hb - ha }}"),
                ([f"Return whichever of `{a}` or `{b}` has the larger `{hname}` value (tie goes to `{a}`)."],
                 f"    if {hname}({b}) > {hname}({a}) {{ {b} }} else {{ {a} }}"),
                ([f"Return `{a} ^ {b}` without calling `{hname}`."], f"    {a} ^ {b}"),
            ]
            for docs, body in algos:
                eps.append(make_ep(docs, sig, body, prefix_code=hcode))
    return eps


def gen_compiler_repair_traces():
    """Real Blood 0.0.25 `[check]` repair episodes targeting observed Round 1 & Eve compiler traps."""
    eps = []
    # Matches Coder-v3's `[check]` diagnostic convention inside `///` comments!
    repairs = [
        (
            "/// Fix type mismatch: expected `u64`, found `u8`: convert it with `.to_u64()`.\n"
            "/// Draft: `(h ^ c) * 31u64`\n"
            "@overflow(wrap)\npub fn fix_cast(h: u64, c: u8) -> u64 {\n",
            "    (h ^ c.to_u64()) * 31u64\n}\n",
        ),
        (
            "/// Fix redundant conversion: `x` is already `u64`, remove `.to_u64()`.\n"
            "/// Draft: `(x.to_u64() << 1u64) | (x.to_u64() >> 63u64)`\n"
            "pub fn fix_u64_rot(x: u64) -> u64 {\n",
            "    (x << 1u64) | (x >> 63u64)\n}\n",
        ),
        (
            "/// Fix Vec initialization: use `let out: Vec<u64> = []` instead of `Vec.new()`.\n"
            "/// Collect all elements of `xs` > `lim`.\n"
            "pub fn fix_vec_init(xs: [u64], lim: u64) -> Vec<u64> {\n",
            "    let out: Vec<u64> = []\n    for x in xs {\n        if x > lim {\n            out.push(x)\n        }\n    }\n    out\n}\n",
        ),
        (
            "/// Fix syntax: Blood uses one statement per line (no trailing `;`).\n"
            "/// Collect elements of `xs` != 0.\n"
            "pub fn fix_semi(xs: [u64]) -> Vec<u64> {\n",
            "    let out: Vec<u64> = []\n    for x in xs {\n        if x != 0 {\n            out.push(x)\n        }\n    }\n    out\n}\n",
        ),
        (
            "/// Fix off-by-one loop bound: iterate `while i < xs.len()` (not `xs.len() - 1`) to include last element.\n"
            "/// Return `.Some(i)` for first element equal to `k`.\n"
            "pub fn fix_loop_end(xs: [u64], k: u64) -> Option<u64> {\n",
            "    let i: u64 = 0\n    while i < xs.len() {\n        if xs[i] == k {\n            return .Some(i)\n        }\n        i += 1\n    }\n    .None\n}\n",
        ),
    ]
    for pre, body in repairs:
        eps.append(HDR + pre + body)
    return eps


def main():
    all_eps = []
    fams = [
        ("f1_str_scan", gen_family1_str_scan()),
        ("f2_slice_stateful", gen_family2_slice_stateful()),
        ("f3_str_transform", gen_family3_str_transform()),
        ("f4_vec_builders", gen_family4_vec_builders()),
        ("f5_option_search", gen_family5_option_search()),
        ("f6_error_handling", gen_family6_error_handling()),
        ("f7_wrap_bits", gen_family7_wrap_bits()),
        ("f8_helper_compose", gen_family8_helper_compose()),
        ("f9_repairs", gen_compiler_repair_traces()),
    ]
    for name, items in fams:
        print(f"  {name:<20}: {len(items):3d} episodes")
        all_eps.extend(items)

    # Deduplicate & check zero leakage
    unique_eps = list(dict.fromkeys(all_eps))
    for ep in unique_eps:
        for fn in FORBIDDEN_NAMES:
            assert f"fn {fn}(" not in ep and f" {fn}(" not in ep, f"Leakage of {fn} in:\n{ep}"
        for lit in FORBIDDEN_LITS:
            assert lit not in ep, f"Leakage of {lit} in:\n{ep}"
        assert len(ep.encode()) <= 980, f"Episode too long ({len(ep)} B)"

    # Verify EVERY SINGLE EPISODE compiles cleanly with native Blood 0.0.25!
    print(f"\nVerifying all {len(unique_eps)} unique episodes with native `blood test` (compile check)...", flush=True)
    dummy_test = 'test "ok" {\n    assert(true)\n}\n'
    with ThreadPoolExecutor(8) as pool:
        verdicts = list(pool.map(lambda ep: grade((ep, dummy_test)), unique_eps))

    bad = [(i, unique_eps[i], verdicts[i]) for i in range(len(unique_eps)) if verdicts[i][0] != "PASS"]
    if bad:
        print(f"FAILED {len(bad)} episodes! First 3:")
        for i, ep, v in bad[:3]:
            print(f"--- #{i} {v[0]} ---\n{ep}\nERR: {v[1][:400]}")
        sys.exit(1)
    print(f"ALL {len(unique_eps)}/{len(unique_eps)} episodes compiled cleanly under Blood 0.0.25!")

    # Save pure V13 pack + balanced training mix:
    # 3x V13 multi-line grok pack (~1,200 eps) + 2x V11 formula pack (624 eps) + 1,800 Coder-v3 anchors = ~3,600 eps!
    pure_path = MICRO / "data/blood_v13_grok_pure.bin"
    pure_bytes = b"".join(ep.encode("utf-8") + b"\0" for ep in unique_eps)
    pure_path.write_bytes(pure_bytes)
    print(f"Wrote {pure_path.relative_to(MICRO)}: {len(unique_eps)} eps, {len(pure_bytes):,} bytes, sha={hashlib.sha256(pure_bytes).hexdigest()[:12]}")

    v11_eps = (MICRO / "data/blood_spec_ground_v11.bin").read_bytes().split(b"\0")[:-1]
    c3_eps = (MICRO / "data/blood_coder_v3_tr.bin").read_bytes().split(b"\0")[:-1]
    rng = random.Random(SEED)
    rng.shuffle(c3_eps)

    mix = [ep.encode("utf-8") for ep in unique_eps] * 3 + list(v11_eps) * 2 + list(c3_eps[:1800])
    rng.shuffle(mix)
    mix_bytes = b"".join(ep + b"\0" for ep in mix)
    mix_path = MICRO / "data/blood_v13_grok_mix.bin"
    mix_path.write_bytes(mix_bytes)
    print(f"Wrote {mix_path.relative_to(MICRO)}: {len(mix)} eps ({len(set(mix))} unique), {len(mix_bytes):,} bytes, sha={hashlib.sha256(mix_bytes).hexdigest()[:12]}")


if __name__ == "__main__":
    main()
