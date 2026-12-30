#!/usr/bin/env python3
"""Export a unified, zero-dependency evaluation guard bundle across all Spinor-V8 suites.

Consolidates protected prompts, reference solutions, public/dev tests, and hidden/strong
tests across every Blood coding & retrieval benchmark in the repository into:
  1. `microllm/data/blood_eval_guard.bin`    (NUL-delimited protected documents)
  2. `microllm/data/blood_eval_symbols.txt`  (canonical protected fn/struct/enum names)
  3. `microllm/data/blood_eval_manifest.json` (per-suite counts and SHA-256 digests)

Suites covered:
  - `rich12`          : 12 unseen rich-Blood tasks (`v15/eval_v15_all.py`)
  - `suite16`         : 16 trustworthiness tasks (`v13_play/play_round2_eval.py`)
  - `eve31`           : 31 blind Eve Round 1 tasks + strong tests (`evidence/v13/eve_blind/`)
  - `eve_old88`       : 88 archived Eve Round 3 tasks + strong tests (`evidence/v15/eve_round3/`)
  - `eve_hard32`      : 32 hard Eve Round 2/3 tasks + strong tests (`evidence/v15/eve_round3/`)
  - `live8k_probes`   : 8 held-out `Probe*` 8K struct+helper join targets (`v8/eval_p1_8k_live.py`,
                        `v8/probe_8k_retrieval.py`) — without generic filler templates
  - `contrastive10`   : 10 anti-template contrastive tasks (`v8/eval_p1_8k_live.py`)
  - `v11_spec_ground` : V11 OOD Cayley/Spinor/Rule30 tasks (`v11/probe_spec_channels.py`,
                        `v11/play_round4.py`, `evidence/v11/grounding/rule30/lib.blood`)
  - `bench18`         : 14 canonical + 4 research-kernel tasks (`blood_spinor/.../eval_blood.blood`)
  - `fresh_zpd_240`   : 240 compositional RLVR tasks (`v8/build_fresh_zpd_prompts.py`, optional)
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

MICRO = Path(__file__).resolve().parents[1]
ROOT = MICRO.parent

# Generics- and visibility-aware Blood declaration patterns.
DECL_FN_RE = re.compile(
    r"(?m)^[ \t]*(?:@[A-Za-z_][A-Za-z0-9_(), \t]*\n[ \t]*)*"
    r"(?:pub[ \t]+|priv[ \t]+)?fn[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*(?:<[^>\n]*>)?[ \t]*\("
)
DECL_TYPE_RE = re.compile(
    r"(?m)^[ \t]*(?:@[A-Za-z_][A-Za-z0-9_(), \t]*\n[ \t]*)*"
    r"(?:pub[ \t]+|priv[ \t]+)?(?:struct|enum|trait|type)[ \t]+([A-Za-z_][A-Za-z0-9_]*)\b"
)

# Common stdlib or dummy single-token identifiers that must never be globally banned by name alone.
GENERIC_IGNORE_SYMBOLS: Set[str] = {
    "f", "g", "h", "main", "new", "test", "init", "step", "run", "eval",
    "Option", "Result", "Some", "None", "Ok", "Err", "Vec", "Map", "Set", "Bytes",
}

# Canonical 18-task locked benchmark names (14 core/spinor + 4 research kernel probes).
CANONICAL_BENCH18_NAMES: Set[str] = {
    "abs_diff", "clamp_u64", "sum_slice", "max_slice", "count_byte",
    "gcd", "fib", "is_sorted", "binary_search", "reverse_vec",
    "cx_mul_re", "v0_blend_elem", "dot_f32", "norm_sq_cx",
    "dot_cx_re", "kernel_dot_cx_re", "loxo_decay_step", "cx_rms_inv",
    "emit_ptx_hdr", "kernel_ptx_line",
}


def extract_blood_symbols(text: str) -> Set[str]:
    syms: Set[str] = set()
    for m in DECL_FN_RE.finditer(text):
        name = m.group(1)
        if len(name) >= 4 and name not in GENERIC_IGNORE_SYMBOLS:
            syms.add(name)
    for m in DECL_TYPE_RE.finditer(text):
        name = m.group(1)
        if len(name) >= 4 and name not in GENERIC_IGNORE_SYMBOLS:
            syms.add(name)
    return syms


def _make_doc(suite: str, doc_id: str, parts: Iterable[str]) -> Optional[bytes]:
    chunks = [p.strip() for p in parts if p and p.strip()]
    if not chunks:
        return None
    body = "\n\n".join(chunks)
    full = f"// repo: spinor-v8/eval/{suite}\n// file: {doc_id}.blood\n{body}\n"
    return full.encode("utf-8")


def _extract_py_assignment_literal(py_path: Path, var_name: str):
    """Safely parse a top-level Python literal/dict-call assignment via AST without executing imports."""
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(py_path))
    env: Dict[str, object] = {}

    def eval_node(node: ast.AST):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(f"Unresolved name {node.id} in {py_path}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return eval_node(node.left) + eval_node(node.right)
        if isinstance(node, (ast.List, ast.Tuple)):
            items = [eval_node(elt) for elt in node.elts]
            return items if isinstance(node, ast.List) else tuple(items)
        if isinstance(node, ast.Dict):
            return {eval_node(k): eval_node(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
            out = {}
            for kw in node.keywords:
                if kw.arg is not None:
                    out[kw.arg] = eval_node(kw.value)
            return out
        raise ValueError(f"Unsupported AST node {type(node).__name__} in {py_path}")

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            tname = stmt.targets[0].id
            if tname in ("HDR", "WRONG_DOC", var_name):
                try:
                    env[tname] = eval_node(stmt.value)
                except ValueError:
                    if tname == var_name:
                        raise
            if tname == var_name and var_name in env:
                return env[var_name]
    raise KeyError(f"Variable {var_name} not found in {py_path}")


def collect_rich12() -> Tuple[List[bytes], Set[str]]:
    p = MICRO / "v15/eval_v15_all.py"
    items = _extract_py_assignment_literal(p, "UNSEEN_RICH_12")
    docs: List[bytes] = []
    syms: Set[str] = set()
    for t in items:
        syms.add(t["name"])
        prompt = t["prompt"]
        pub_t = t.get("pub_tests", "")
        hid_t = t.get("hid_tests", "")
        syms.update(extract_blood_symbols(prompt))
        doc = _make_doc("rich12", t["name"], [prompt, pub_t, hid_t])
        if doc:
            docs.append(doc)
    return docs, syms


def collect_suite16() -> Tuple[List[bytes], Set[str]]:
    p = MICRO / "v13_play/play_round2_eval.py"
    items = _extract_py_assignment_literal(p, "SUITE_16")
    docs: List[bytes] = []
    syms: Set[str] = set()
    for t in items:
        syms.add(t["name"])
        full_fn = t["prompt"] + t.get("ref", "")
        syms.update(extract_blood_symbols(full_fn))
        doc = _make_doc("suite16", t["name"], [full_fn, t.get("public", ""), t.get("hidden", "")])
        if doc:
            docs.append(doc)
    return docs, syms


def collect_jsonl_suite(suite: str, paths: Iterable[Path]) -> Tuple[List[bytes], Set[str]]:
    docs: List[bytes] = []
    syms: Set[str] = set()
    seen_blobs: Set[bytes] = set()
    idx = 0
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            task = r.get("task") or r.get("id") or f"item_{idx}"
            style = r.get("style", "")
            prompt = r.get("prompt", "")
            tests = r.get("tests", "")
            dev = r.get("dev", "")
            strong = r.get("strong", "")
            syms.update(extract_blood_symbols(prompt))
            if isinstance(task, str) and len(task) >= 4 and task not in GENERIC_IGNORE_SYMBOLS:
                syms.add(task)
            body_key = hashlib.sha256("\n\n".join(p.strip() for p in (prompt, tests, dev, strong) if p and p.strip()).encode("utf-8")).digest()
            if body_key in seen_blobs:
                idx += 1
                continue
            doc_id = f"{task}_{style}_{len(docs)}" if style else f"{task}_{len(docs)}"
            doc = _make_doc(suite, doc_id, [prompt, tests, dev, strong])
            if doc:
                seen_blobs.add(body_key)
                docs.append(doc)
            idx += 1
    return docs, syms


def collect_live8k_and_contrastive10() -> Tuple[List[bytes], Set[str], List[bytes], Set[str]]:
    """Collect 8K Probe* targets (without generic padding filler) and Contrastive-10."""
    p_live = MICRO / "v8/eval_p1_8k_live.py"
    p_probe = MICRO / "v8/probe_8k_retrieval.py"
    cases_a = _extract_py_assignment_literal(p_live, "PROBE_CASES")
    cases_b = _extract_py_assignment_literal(p_probe, "PROBE_CASES")

    seen_structs: Set[str] = set()
    probe_docs: List[bytes] = []
    probe_syms: Set[str] = set()
    all_cases = list(cases_a) + list(cases_b)
    for ci, (sname, hname, f1, f2, f3, k1, k2, k3) in enumerate(all_cases):
        if sname in seen_structs:
            continue
        seen_structs.add(sname)
        probe_syms.update([sname, hname, f"probe8k_join_{ci}"])
        header = (
            f"namespace sandbox\n\n"
            f"@derive(Copy)\n"
            f"pub struct {sname} {{\n"
            f"    pub {f1}: u64,\n"
            f"    pub {f2}: u64,\n"
            f"    pub {f3}: u64,\n"
            f"}}\n\n"
            f"pub fn {hname}(x: u64, y: u64) -> u64 {{\n"
            f"    x * {k1} + y + {k2}\n"
            f"}}\n"
        )
        target = (
            f"/// Call the module helper for {sname} on its first two fields, then add its third field multiplied by {k3}.\n"
            f"pub fn probe8k_join_{ci}(p: {sname}) -> u64 {{\n"
            f"    {hname}(p.{f1}, p.{f2}) + p.{f3} * {k3}\n"
            f"}}\n"
        )
        doc = _make_doc("live8k_probes", sname, [header, target])
        if doc:
            probe_docs.append(doc)

    # Execute build_contrastive_10() safely by parsing its return list literal from AST.
    src = p_live.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(p_live))
    c10_items = []
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "build_contrastive_10":
            for sub in stmt.body:
                if isinstance(sub, ast.Return):
                    c10_items = ast.literal_eval(sub.value)
    c10_docs: List[bytes] = []
    c10_syms: Set[str] = set()
    for j in c10_items:
        full_fn = j["prompt"] + j["ref"]
        c10_syms.add(j["id"])
        c10_syms.update(extract_blood_symbols(full_fn))
        doc = _make_doc("contrastive10", j["id"], [full_fn, j.get("tests", "")])
        if doc:
            c10_docs.append(doc)

    return probe_docs, probe_syms, c10_docs, c10_syms


def collect_v11_spec_ground() -> Tuple[List[bytes], Set[str]]:
    docs: List[bytes] = []
    syms: Set[str] = set()
    p_ch = MICRO / "v11/probe_spec_channels.py"
    if p_ch.exists():
        cases = _extract_py_assignment_literal(p_ch, "CASES")
        for c in cases:
            if c.get("group") != "OOD" and c["name"] == "max_u64":
                continue
            syms.add(c["name"])
            full = c.get("sibling", "") + c.get("eng", "") + c.get("form", "") + c["sig_named"] + c["body"]
            syms.update(extract_blood_symbols(full))
            doc = _make_doc("v11_spec_ground", c["name"], [full])
            if doc:
                docs.append(doc)

    p_r4 = MICRO / "v11/play_round4.py"
    if p_r4.exists():
        tasks = _extract_py_assignment_literal(p_r4, "TASKS")
        for t in tasks:
            syms.update(extract_blood_symbols(t["prompt"]))
            doc = _make_doc("v11_spec_ground", t["name"], [t["prompt"], t.get("test", "")])
            if doc:
                docs.append(doc)

    p_r30 = ROOT / "evidence/v11/grounding/rule30/lib.blood"
    if p_r30.exists():
        r30_txt = p_r30.read_text(encoding="utf-8")
        syms.update(extract_blood_symbols(r30_txt))
        doc = _make_doc("v11_spec_ground", "rule30_lib", [r30_txt])
        if doc:
            docs.append(doc)
    return docs, syms


def collect_bench18() -> Tuple[List[bytes], Set[str]]:
    """Extract all BloodTask blocks from `blood_spinor/spinor_train/eval_blood.blood`."""
    p = MICRO / "blood_spinor/spinor_train/eval_blood.blood"
    syms: Set[str] = set(CANONICAL_BENCH18_NAMES)
    docs: List[bytes] = []
    if not p.exists():
        return docs, syms
    txt = p.read_text(encoding="utf-8")
    # Match BloodTask struct literals: id: "...", prompt: "...", ref_body: "...", tests: "..."
    block_re = re.compile(
        r'BloodTask\s*\{\s*'
        r'id:\s*"((?:[^"\\]|\\.)*)"\s*,\s*'
        r'prompt:\s*"((?:[^"\\]|\\.)*)"\s*,\s*'
        r'ref_body:\s*"((?:[^"\\]|\\.)*)"\s*,\s*'
        r'tests:\s*"((?:[^"\\]|\\.)*)"\s*,?\s*\}',
        re.DOTALL,
    )

    def unescape_blood_str(s: str) -> str:
        return (
            s.replace(r"\n", "\n")
            .replace(r"\t", "\t")
            .replace(r"\r", "\r")
            .replace(r'\"', '"')
            .replace(r"\\", "\\")
        )

    for m in block_re.finditer(txt):
        tid = unescape_blood_str(m.group(1))
        prompt = unescape_blood_str(m.group(2))
        ref_body = unescape_blood_str(m.group(3))
        tests = unescape_blood_str(m.group(4))
        full_fn = prompt + ref_body
        syms.add(tid)
        syms.update(extract_blood_symbols(full_fn))
        doc = _make_doc("bench18", tid, [full_fn, tests])
        if doc:
            docs.append(doc)
    return docs, syms


def collect_fresh_zpd_240() -> Tuple[List[bytes], Set[str]]:
    sys.path.insert(0, str(MICRO / "v8"))
    p = MICRO / "v8/build_fresh_zpd_prompts.py"
    docs: List[bytes] = []
    syms: Set[str] = set()
    if not p.exists():
        return docs, syms
    # Execute gen_tasks() in an isolated namespace without running main() or importing midpack.
    src = p.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(p))
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "gen_tasks"]
    if not fn_nodes:
        return docs, syms
    mod = ast.Module(body=fn_nodes, type_ignores=[])
    code = compile(mod, filename=str(p), mode="exec")
    ns: Dict[str, object] = {}
    exec(code, ns)
    tasks = ns["gen_tasks"]()  # type: ignore[operator]
    for t in tasks:
        full_fn = t["prompt"] + t["ref"]
        syms.add(t["id"])
        syms.update(extract_blood_symbols(full_fn))
        doc = _make_doc("fresh_zpd_240", t["id"], [full_fn, t.get("tests", "")])
        if doc:
            docs.append(doc)
    return docs, syms


def export_guards(
    out_dir: Path,
    include_zpd: bool = True,
    quiet: bool = False,
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    suites: List[Tuple[str, List[bytes], Set[str]]] = []

    d_r12, s_r12 = collect_rich12()
    suites.append(("rich12", d_r12, s_r12))

    d_s16, s_s16 = collect_suite16()
    suites.append(("suite16", d_s16, s_s16))

    d_e31, s_e31 = collect_jsonl_suite(
        "eve31",
        [ROOT / "evidence/v13/eve_blind/traces.jsonl", ROOT / "evidence/v13/eve_blind/strong.jsonl"],
    )
    suites.append(("eve31", d_e31, s_e31))

    d_e88, s_e88 = collect_jsonl_suite(
        "eve_old88",
        [ROOT / "evidence/v15/eve_round3/v15_traces.jsonl"],
    )
    suites.append(("eve_old88", d_e88, s_e88))

    d_h32, s_h32 = collect_jsonl_suite(
        "eve_hard32",
        [
            ROOT / "evidence/v15/eve_round3/v15_new_tasks.jsonl",
            ROOT / "evidence/v14/eve_round2/v14_new_tasks.jsonl",
        ],
    )
    suites.append(("eve_hard32", d_h32, s_h32))

    d_p8k, s_p8k, d_c10, s_c10 = collect_live8k_and_contrastive10()
    suites.append(("live8k_probes", d_p8k, s_p8k))
    suites.append(("contrastive10", d_c10, s_c10))

    d_v11, s_v11 = collect_v11_spec_ground()
    suites.append(("v11_spec_ground", d_v11, s_v11))

    d_b18, s_b18 = collect_bench18()
    suites.append(("bench18", d_b18, s_b18))

    if include_zpd:
        d_zpd, s_zpd = collect_fresh_zpd_240()
        suites.append(("fresh_zpd_240", d_zpd, s_zpd))

    all_docs: List[bytes] = []
    all_syms: Set[str] = set()
    suite_meta: Dict[str, Dict[str, object]] = {}

    for name, docs, syms in suites:
        clean_syms = sorted(s for s in syms if len(s) >= 4 and s not in GENERIC_IGNORE_SYMBOLS)
        all_docs.extend(docs)
        all_syms.update(clean_syms)
        suite_bytes = sum(len(d) for d in docs)
        suite_meta[name] = {
            "docs": len(docs),
            "bytes": suite_bytes,
            "symbols": len(clean_syms),
        }

    bin_blob = b"\0".join(all_docs) + (b"\0" if all_docs else b"")
    sym_lines = "\n".join(sorted(all_syms)) + "\n"

    bin_path = out_dir / "blood_eval_guard.bin"
    sym_path = out_dir / "blood_eval_symbols.txt"
    man_path = out_dir / "blood_eval_manifest.json"

    bin_path.write_bytes(bin_blob)
    sym_path.write_text(sym_lines, encoding="utf-8")

    bin_sha = hashlib.sha256(bin_blob).hexdigest()
    sym_sha = hashlib.sha256(sym_lines.encode("utf-8")).hexdigest()

    manifest: Dict[str, object] = {
        "include_zpd": include_zpd,
        "total_docs": len(all_docs),
        "total_bytes": len(bin_blob),
        "total_symbols": len(all_syms),
        "guard_bin": str(bin_path),
        "guard_bin_sha256": bin_sha,
        "symbols_txt": str(sym_path),
        "symbols_txt_sha256": sym_sha,
        "suites": suite_meta,
    }
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if not quiet:
        print(
            f"[eval-guards] Exported {len(all_docs)} protected docs ({len(bin_blob)/1e3:.1f} KB) "
            f"& {len(all_syms)} protected symbols across {len(suites)} suites:"
        )
        for name, st in suite_meta.items():
            print(f"  {name:16s}: docs={st['docs']:4d}  bytes={st['bytes']:7d}  symbols={st['symbols']:3d}")
        print(f"  guard_bin_sha256  = {bin_sha}")
        print(f"  symbols_txt_sha256 = {sym_sha}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Export unified Spinor-V8 evaluation leak-guard files.")
    ap.add_argument("--out-dir", type=Path, default=MICRO / "data", help="Output directory (default: microllm/data)")
    ap.add_argument("--no-zpd", action="store_true", help="Exclude Fresh-ZPD-240 RLVR tasks (use only when building ZPD itself)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    export_guards(args.out_dir, include_zpd=not args.no_zpd, quiet=args.quiet)


if __name__ == "__main__":
    main()
