#!/usr/bin/env python3
"""
Differential unit-test engine for pure-primitive Blood functions in `blood_prim_sft_tr.bin`.
Verifies that:
  1. Gold functions execute cleanly & deterministically on concrete boundary + structured inputs
     via `blood test` (filtering out any precondition-panicking inputs before ever testing drafts).
  2. Compiled on-policy drafts that disagree with gold on any verified input (wrong output,
     runtime panic, or timeout) are cleanly flagged as REAL semantic wrong-answer bugs!

Strict rules:
  - NEVER prints raw source code from training corpora (aggregate counts & stats only).
"""
import concurrent.futures
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

TR_IN = "data/blood_prim_sft_tr.bin"
PKG_TOML = 'Package {\n    name: "sandbox"\n    version: "0.1.0"\n}\n'

SIG_RE = re.compile(
    r"\npub fn ([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*->\s*([^{\n]+?)\s*\{"
)

INT_TYPES = {"u8", "i8", "u16", "i16", "u32", "i32", "u64", "i64", "usize", "isize"}
FLT_TYPES = {"f32", "f64"}
SCALAR_TYPES = INT_TYPES | FLT_TYPES | {"bool", "str"}

SUPPORTED_PARAM = (
    SCALAR_TYPES
    | {"view str"}
    | {f"[{t}]" for t in ("u8", "i32", "u32", "i64", "u64", "f32", "f64", "bool")}
    | {f"Vec<{t}>" for t in ("u8", "i32", "u32", "i64", "u64", "f32", "f64", "str")}
)

SUPPORTED_RET = (
    SCALAR_TYPES
    | {f"Vec<{t}>" for t in ("u8", "i32", "u32", "i64", "u64", "str")}
    | {f"Option<{t}>" for t in ("u8", "i32", "u32", "i64", "u64", "str")}
)


def bucket_of(ep: bytes) -> str:
    has_str = b"str" in ep
    has_float = (b"f32" in ep) or (b"f64" in ep)
    has_slice = (b": [" in ep) or (b"Vec<" in ep)
    has_int = any(t in ep for t in (b"u64", b"i64", b"u8", b"i32", b"u32"))
    if has_float:
        return "float"
    if has_slice and not has_str:
        return "slice"
    if has_int and not has_str:
        return "int"
    return "str"


def parse_fn_sig(ep_bytes: bytes):
    s = ep_bytes.decode("utf-8", "replace")
    # Require single pub fn (no helper dependencies)
    if s.count("\npub fn ") != 1:
        return None
    m = SIG_RE.search(s)
    if not m:
        return None
    name = m.group(1)
    raw_params = m.group(2).strip()
    ret = m.group(3).strip()
    if ret not in SUPPORTED_RET:
        return None
    if not raw_params:
        return None
    params = []
    for p in raw_params.split(","):
        p = p.strip()
        if not p or ":" not in p or p.startswith("mut "):
            return None
        pn, pt = p.split(":", 1)
        pn = pn.strip()
        pt = pt.strip()
        if pt not in SUPPORTED_PARAM:
            return None
        params.append((pn, pt))
    if not (1 <= len(params) <= 5):
        return None
    return name, params, ret


def val_expr_lines(var_name: str, typ: str, case_idx: int):
    """Return (setup_lines, expr_str) constructing a concrete deterministic test value."""
    # 6 diverse cases: 0=small/nonzero-safe, 1=zero/empty, 2=single/edge, 3=sorted/mixed, 4=neg/alt, 5=repeated/larger
    if typ == "bool":
        v = ("true", "false", "true", "false", "true", "false")[case_idx % 6]
        return [], v
    if typ == "u8":
        vals = (97, 0, 1, 65, 255, 48)
        return [], f"{vals[case_idx % 6]}u8"
    if typ == "i8":
        vals = (5, 0, 1, -3, 12, -1)
        return [], f"{vals[case_idx % 6]}i8"
    if typ == "u16":
        vals = (7, 0, 1, 42, 256, 13)
        return [], f"{vals[case_idx % 6]}u16"
    if typ == "i16":
        vals = (7, 0, 1, -5, 42, -1)
        return [], f"{vals[case_idx % 6]}i16"
    if typ == "u32":
        vals = (5, 0, 1, 17, 100, 3)
        return [], f"{vals[case_idx % 6]}u32"
    if typ == "i32":
        vals = (5, 0, 1, -7, 23, -1)
        return [], f"{vals[case_idx % 6]}i32"
    if typ == "u64":
        vals = (5, 0, 1, 13, 64, 3)
        return [], f"{vals[case_idx % 6]}u64"
    if typ == "i64":
        vals = (5, 0, 1, -7, 42, -2)
        return [], f"{vals[case_idx % 6]}i64"
    if typ == "usize":
        vals = (4, 0, 1, 9, 16, 2)
        return [], f"{vals[case_idx % 6]}usize"
    if typ == "isize":
        vals = (4, 0, 1, -3, 12, -1)
        return [], f"{vals[case_idx % 6]}isize"
    if typ == "f32":
        vals = ("1.5f32", "0.0f32", "1.0f32", "-2.25f32", "0.5f32", "3.75f32")
        return [], vals[case_idx % 6]
    if typ == "f64":
        vals = ("1.5f64", "0.0f64", "1.0f64", "-2.25f64", "0.5f64", "3.75f64")
        return [], vals[case_idx % 6]
    if typ in ("str", "view str"):
        vals = (
            '"hello_world"',
            '""',
            '"a"',
            '"foo,bar,baz"',
            '"  42  "',
            '"aaabbc123"',
        )
        return [], vals[case_idx % 6]
    if typ.startswith("[") and typ.endswith("]"):
        elem = typ[1:-1]
        if elem == "u8":
            seqs = (
                ["97u8", "98u8", "97u8", "99u8"],
                [],
                ["48u8"],
                ["1u8", "2u8", "3u8", "4u8", "5u8"],
                ["10u8", "20u8", "10u8"],
                ["0u8", "255u8", "127u8"],
            )
        elif elem in ("u32", "u64"):
            sfx = elem
            seqs = (
                [f"1{sfx}", f"3{sfx}", f"5{sfx}", f"7{sfx}"],
                [],
                [f"5{sfx}"],
                [f"9{sfx}", f"2{sfx}", f"5{sfx}", f"1{sfx}", f"8{sfx}"],
                [f"2{sfx}", f"2{sfx}", f"2{sfx}"],
                [f"0{sfx}", f"4{sfx}", f"13{sfx}", f"20{sfx}"],
            )
        elif elem in ("i32", "i64"):
            sfx = elem
            seqs = (
                [f"-2{sfx}", f"1{sfx}", f"4{sfx}", f"7{sfx}"],
                [],
                [f"-3{sfx}"],
                [f"5{sfx}", f"-1{sfx}", f"0{sfx}", f"9{sfx}"],
                [f"3{sfx}", f"3{sfx}", f"-3{sfx}"],
                [f"-10{sfx}", f"-5{sfx}", f"0{sfx}", f"5{sfx}"],
            )
        elif elem in ("f32", "f64"):
            sfx = elem
            seqs = (
                [f"1.0{sfx}", f"2.5{sfx}", f"-1.5{sfx}"],
                [],
                [f"2.0{sfx}"],
                [f"0.5{sfx}", f"1.5{sfx}", f"2.5{sfx}", f"3.5{sfx}"],
                [f"-2.0{sfx}", f"0.0{sfx}", f"2.0{sfx}"],
                [f"0.25{sfx}", f"0.75{sfx}", f"1.25{sfx}"],
            )
        elif elem == "bool":
            seqs = (
                ["true", "false", "true"],
                [],
                ["false"],
                ["true", "true", "true"],
                ["false", "false"],
                ["false", "true", "false", "true"],
            )
        else:
            raise ValueError(f"Unsupported slice elem: {elem}")
        arr = ", ".join(seqs[case_idx % 6])
        return [f"    let {var_name}: {typ} = [{arr}]"], var_name
    if typ.startswith("Vec<") and typ.endswith(">"):
        elem = typ[4:-1]
        if elem == "str":
            seqs = (['"a"', '"b"', '"c"'], [], ['"x"'], ['"foo"', '"bar"'], ['"1"', '"1"'], ['""', '"hi"'])
            items = seqs[case_idx % 6]
        else:
            # reuse slice generator
            sub_lines, _ = val_expr_lines("_tmp", f"[{elem}]", case_idx)
            # parse bracket contents
            inner = sub_lines[0].split("= [", 1)[1][:-1].strip()
            items = [x.strip() for x in inner.split(",") if x.strip()] if inner else []
        lines = [f"    let {var_name}: {typ} = Vec.new()"]
        for it in items:
            lines.append(f"    {var_name}.push({it})")
        return lines, var_name
    raise ValueError(f"Unsupported type: {typ}")


def eq_assert_lines(ret_typ: str, g_var: str, c_var: str):
    if ret_typ in FLT_TYPES:
        sfx = ret_typ
        return [
            f"    let __gn: bool = ({g_var} != {g_var})",
            f"    let __cn: bool = ({c_var} != {c_var})",
            f"    if __gn || __cn {{",
            f"        assert __gn && __cn",
            f"    }} else {{",
            f"        let __diff: {sfx} = {g_var} - {c_var}",
            f"        assert (__diff >= -0.001{sfx} && __diff <= 0.001{sfx})",
            f"    }}",
        ]
    if ret_typ in SCALAR_TYPES:
        return [f"    assert {g_var} == {c_var}"]
    if ret_typ.startswith("Vec<") and ret_typ.endswith(">"):
        return [
            f"    assert {g_var}.len() == {c_var}.len()",
            f"    for __i in 0u64..{g_var}.len() {{",
            f"        assert {g_var}[__i] == {c_var}[__i]",
            f"    }}",
        ]
    if ret_typ.startswith("Option<") and ret_typ.endswith(">"):
        return [
            f"    let __ok: bool = match {g_var} {{",
            f"        .Some(__x) => match {c_var} {{ .Some(__y) => __x == __y, .None => false }},",
            f"        .None => match {c_var} {{ .Some(_) => false, .None => true }},",
            f"    }}",
            f"    assert __ok",
        ]
    raise ValueError(f"Unsupported ret type: {ret_typ}")


def rename_fn(src: str, old_name: str, new_name: str) -> str:
    # Strip namespace line if present, rename pub fn -> fn, and rename whole-word calls
    body = src
    if body.startswith("namespace sandbox"):
        body = body[len("namespace sandbox"):].lstrip("\n")
    body = re.sub(r"\bpub fn\s+" + re.escape(old_name) + r"\b", f"fn {new_name}", body, count=1)
    body = re.sub(r"\b" + re.escape(old_name) + r"\b", new_name, body)
    return body


def build_diff_module(gold_ep: str, cand_ep: str, name: str, params, ret: str, case_ids):
    """Build a self-contained Blood test module comparing gold_ep vs cand_ep across case_ids."""
    g_src = rename_fn(gold_ep, name, "__gold")
    c_src = rename_fn(cand_ep, name, "__cand") if cand_ep is not None else None
    parts = ["namespace sandbox\n", g_src]
    if c_src is not None:
        parts.append("\n" + c_src)
    for ci in case_ids:
        lines = [f'\ntest "c_{ci}" {{']
        arg_exprs_g = []
        arg_exprs_c = []
        for pi, (_, pt) in enumerate(params):
            # Construct fresh arguments for gold and cand separately (avoids move/borrow conflicts on Vec/str!)
            sl_g, ex_g = val_expr_lines(f"__ag_{pi}", pt, (ci + pi) % 6)
            lines.extend(sl_g)
            arg_exprs_g.append(ex_g)
            if c_src is not None:
                sl_c, ex_c = val_expr_lines(f"__ac_{pi}", pt, (ci + pi) % 6)
                lines.extend(sl_c)
                arg_exprs_c.append(ex_c)
        lines.append(f"    let __gv: {ret} = __gold({', '.join(arg_exprs_g)})")
        if c_src is not None:
            lines.append(f"    let __cv: {ret} = __cand({', '.join(arg_exprs_c)})")
            lines.extend(eq_assert_lines(ret, "__gv", "__cv"))
        else:
            # Self-consistency & non-panic check: run gold twice and compare!
            arg_exprs_g2 = []
            for pi, (_, pt) in enumerate(params):
                sl_g2, ex_g2 = val_expr_lines(f"__ag2_{pi}", pt, (ci + pi) % 6)
                lines.extend(sl_g2)
                arg_exprs_g2.append(ex_g2)
            lines.append(f"    let __gv2: {ret} = __gold({', '.join(arg_exprs_g2)})")
            lines.extend(eq_assert_lines(ret, "__gv", "__gv2"))
        lines.append("}")
        parts.append("\n".join(lines))
    return "\n".join(parts) + "\n"


def parse_blood_test_results(stderr_text: str, case_ids):
    """Parse per-case pass/fail from `blood test` stderr output."""
    passed = set()
    failed = set()
    for ln in stderr_text.splitlines():
        s = ln.strip()
        # Look for `sandbox.c_<k>` blocks or summary
        for ci in case_ids:
            tag = f"sandbox.c_{ci} "
            if s.startswith(tag):
                if "unprepared" in s:
                    failed.add(ci)
    # Better: split by `sandbox.c_` markers
    cur = None
    for ln in stderr_text.splitlines():
        m = re.match(r"^sandbox\.c_(\d+)\s+", ln.strip())
        if m:
            cur = int(m.group(1))
            if "unprepared" in ln:
                failed.add(cur)
                cur = None
            continue
        if cur is not None:
            st = ln.strip()
            if st.startswith("pass ") or st == "pass":
                passed.add(cur)
                cur = None
            elif st.startswith("fail") or st.startswith("refused"):
                failed.add(cur)
                cur = None
    # If summary reports all passed and zero failed/refused, mark all case_ids passed
    m_sum = re.search(r"passed=(\d+)\s+failed=(\d+)\s+skipped=(\d+)\s+refused=(\d+)", stderr_text)
    if m_sum:
        np, nf, ns, nr = map(int, m_sum.groups())
        if np == len(case_ids) and nf == 0 and nr == 0:
            return list(case_ids), []
    return sorted(passed), sorted(failed)


def run_sandboxed_blood(subcmd, cwd: str, timeout_s: float = 4.0, mem_mb: int = 512):
    """Run `blood <subcmd>` inside an isolated user cgroup (hard RSS cap, zero swap, hard runtime kill).
    Prevents runaway generated candidates (infinite loops / infinite Vec allocations) from
    orphaning child test binaries or triggering systemd-oomd against the host session."""
    cmd = [
        "systemd-run", "--user", "--scope", "--collect", "--quiet",
        "-p", f"MemoryMax={mem_mb}M",
        "-p", "MemorySwapMax=0",
        "-p", f"RuntimeMaxSec={int(timeout_s)}",
        "-p", "TimeoutStopSec=1",
        "blood", *subcmd,
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout_s + 3.0)
        return proc.returncode, out, err, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        try:
            proc.communicate(timeout=2)
        except Exception:
            pass
        return -9, "", "", True


def run_gold_screen_worker(items):
    """Screen gold functions in an isolated temp dir; return list of (idx, bucket, passing_cases)."""
    wd = tempfile.mkdtemp(prefix="bdiff_gold_")
    out = []
    try:
        open(os.path.join(wd, "package.blood"), "w").write(PKG_TOML)
        lpath = os.path.join(wd, "lib.blood")
        all_cases = [0, 1, 2, 3, 4, 5]
        for idx, bucket, ep_str, name, params, ret in items:
            mod = build_diff_module(ep_str, None, name, params, ret, all_cases)
            open(lpath, "w").write(mod)
            _, so, se, timed_out = run_sandboxed_blood(["test"], wd, timeout_s=6.0, mem_mb=512)
            if not timed_out:
                p_cases, _ = parse_blood_test_results(se + "\n" + so, all_cases)
                if len(p_cases) >= 2:
                    out.append((idx, bucket, p_cases))
    finally:
        shutil.rmtree(wd, ignore_errors=True)
    return out


def eval_cand_diff_worker(items):
    """
    Evaluate compiled candidates against gold on their pre-verified case_ids.
    Each item: (idx, ep_str, cand_ep_str, name, params, ret, case_ids).
    Returns list of (idx, status, detail) where status in {'check_fail', 'semantic_fail', 'pass', 'timeout', 'harness_err'}.
    """
    wd = tempfile.mkdtemp(prefix="bdiff_cand_")
    out = []
    try:
        open(os.path.join(wd, "package.blood"), "w").write(PKG_TOML)
        lpath = os.path.join(wd, "lib.blood")
        for idx, ep_str, cand_ep_str, name, params, ret, case_ids in items:
            # First verify candidate compiles cleanly on its own (get exact [check] diag if not)
            open(lpath, "w").write(cand_ep_str + "\n")
            rc_code, rc_out, rc_err, timed_out = run_sandboxed_blood(["check"], wd, timeout_s=4.0, mem_mb=512)
            if timed_out:
                out.append((idx, "timeout", "blood check timed out"))
                continue
            if rc_code != 0:
                lines = [ln.strip() for ln in (rc_err + "\n" + rc_out).splitlines() if ln.strip()]
                diag = (lines[0] if lines else "compile error")[:130]
                out.append((idx, "check_fail", diag))
                continue

            # Compiled! Now run differential `blood test` against verified gold on `case_ids`
            mod = build_diff_module(ep_str, cand_ep_str, name, params, ret, case_ids)
            open(lpath, "w").write(mod)
            rt_code, rt_out, rt_err, timed_out = run_sandboxed_blood(["test"], wd, timeout_s=4.0, mem_mb=512)
            if timed_out:
                out.append((idx, "semantic_fail", "type-checked cleanly, but timed out / looped on unit tests"))
                continue
            if rt_code in (-9, -15, 137, 143):
                out.append((idx, "semantic_fail", "type-checked cleanly, but exceeded memory or runtime limit on unit tests"))
                continue
            txt = rt_err + "\n" + rt_out
            m_sum = re.search(r"passed=(\d+)\s+failed=(\d+)\s+skipped=(\d+)\s+refused=(\d+)", txt)
            if m_sum:
                np, nf, _, nr = map(int, m_sum.groups())
                if nr > 0:
                    out.append((idx, "harness_err", "refused"))
                elif nf > 0 or np < len(case_ids):
                    out.append((idx, "semantic_fail", "type-checked cleanly, but returned wrong value on unit tests"))
                else:
                    out.append((idx, "pass", "ok"))
            else:
                if rt_code == 0:
                    out.append((idx, "pass", "ok"))
                else:
                    out.append((idx, "semantic_fail", "type-checked cleanly, but returned wrong value on unit tests"))
    finally:
        shutil.rmtree(wd, ignore_errors=True)
    return out


def make_synthetic_mutant(ep_str: str):
    """Apply a single small semantic operator mutation inside the function body for harness self-test."""
    p = ep_str.find("\npub fn ")
    ob = ep_str.find("{", p)
    if ob < 0:
        return None
    head, body = ep_str[:ob + 1], ep_str[ob + 1:]
    for a, b in [(" + ", " - "), (" - ", " + "), (" >= ", " > "), (" <= ", " < "), (" > ", " >= "), (" < ", " <= "), (" == ", " != "), (" != ", " == "), ("true", "false")]:
        if a in body:
            return head + body.replace(a, b, 1)
    return None


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    eps = [x for x in open(TR_IN, "rb").read().split(b"\0") if x]
    parsed = []
    by_bucket = {"float": [], "slice": [], "int": [], "str": []}
    for i, ep in enumerate(eps):
        sig = parse_fn_sig(ep)
        if sig is None:
            continue
        b = bucket_of(ep)
        by_bucket[b].append((i, b, ep.decode("utf-8", "replace"), sig[0], sig[1], sig[2]))
    print("Parseable testable functions by bucket:", {k: len(v) for k, v in by_bucket.items()}, flush=True)

    if mode == "pilot":
        # Test 24 functions (6 per bucket): gold self-pass + synthetic mutant kill rate
        sample = []
        for k in ("float", "slice", "int", "str"):
            sample.extend(by_bucket[k][:6])
        t0 = time.time()
        chunks = [sample[i::4] for i in range(4)]
        verified = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for res in ex.map(run_gold_screen_worker, chunks):
                verified.extend(res)
        dt = time.time() - t0
        print(f"Pilot gold-screen: {len(verified)}/{len(sample)} functions passed >=2 cases cleanly in {dt:.1f}s", flush=True)
        # Verify 0% false positive on gold==gold, and check mutant kill rate
        by_idx = {x[0]: x for x in sample}
        gold_check_items = []
        mut_items = []
        for idx, b, cases in verified:
            _, _, ep_str, name, params, ret = by_idx[idx]
            gold_check_items.append((idx, ep_str, ep_str, name, params, ret, cases))
            mut = make_synthetic_mutant(ep_str)
            if mut:
                mut_items.append((idx, ep_str, mut, name, params, ret, cases))
        g_res = eval_cand_diff_worker(gold_check_items)
        m_res = eval_cand_diff_worker(mut_items)
        g_pass = sum(1 for _, st, _ in g_res if st == "pass")
        m_kill = sum(1 for _, st, _ in m_res if st == "semantic_fail")
        m_chkf = sum(1 for _, st, _ in m_res if st == "check_fail")
        m_surv = sum(1 for _, st, _ in m_res if st == "pass")
        print(f"Pilot self-test: gold==gold pass={g_pass}/{len(g_res)} (false-pos={len(g_res)-g_pass}); "
              f"mutants: semantic_kill={m_kill}/{len(m_res)}, chk_fail={m_chkf}, survived={m_surv}", flush=True)
    elif mode == "build_bank":
        # Screen stratified pool across all 4 buckets (up to 650 per bucket -> ~2,200 functions!)
        out_path = sys.argv[2] if len(sys.argv) > 2 else "runs/v7/coder_v3_testbank.json"
        import random
        rng = random.Random(2026122703)
        pool = []
        for k in ("float", "slice", "int", "str"):
            arr = list(by_bucket[k])
            rng.shuffle(arr)
            pool.extend(arr[:650])
        print(f"Screening {len(pool)} stratified pure-primitive functions across 8 CPU workers...", flush=True)
        t0 = time.time()
        chunks = [pool[i::8] for i in range(8)]
        verified = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for res in ex.map(run_gold_screen_worker, chunks):
                verified.extend(res)
        dt = time.time() - t0
        cnt = {"float": 0, "slice": 0, "int": 0, "str": 0}
        for _, b, _ in verified:
            cnt[b] += 1
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump({"verified": verified, "counts": cnt, "screened": len(pool)}, f)
        print(f"DONE gold testbank in {dt:.1f}s: {len(verified)}/{len(pool)} verified -> {cnt} saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
