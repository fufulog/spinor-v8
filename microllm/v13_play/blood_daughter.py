"""V13.2 Real-Blood Verifier & AST-Repair Daughter (`blood_daughter.py`).

Strict Occam / low-temperature candidate ordering to prevent test overfitting:
  1. Structural sibling transfer (`general_v2`, 36 us, 100% fail-closed).
  2. Greedy neural -> compiler micro-repairs on greedy -> 1-edit semantic mutations on greedy.
  3. Temperature-ordered diverse samples (`T=0.30`, `T=0.45`, `T=0.65`) -> compiler repairs -> 1-edit mutations.
  4. Optional TDD second wave: prepend `public_tests` into context for 4 extra samples if prose wave fails.
All candidates are strictly verified on `public_tests` only and independently audited on unseen `hidden_tests`.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import subprocess
import sys
from pathlib import Path

MICRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MICRO / "v11"))
sys.path.insert(0, str(MICRO / "v12_push"))

from grounding_grade import grade
from general_daughter import predict_general, Decline, lex_blood

GEN_CPU = MICRO / "v11/gen_cpu"
DAUGHTER_STATE = json.loads((MICRO / "runs/v12_push/daughter_v2.json").read_text())


def _compiler_micro_repairs(body, err_log, prompt):
    fixes = []
    if "Vec.new" in body:
        fixes.append(("vec_new", re.sub(r"Vec\.new(?:<[^>]+>)?\(\)", "[]", body)))
    if ";" in body and ("syntax_error" in err_log or "expected a newline" in err_log):
        fixed = re.sub(r";\s*", "\n    ", body)
        fixed = re.sub(r"\.\s*\n", "\n", fixed)
        if fixed != body:
            fixes.append(("semi_to_nl", fixed))
    if ".to_u64()" in body and ("no method" in err_log or "to_u64" in err_log or "redundant" in err_log):
        fixes.append(("drop_redundant_to_u64", body.replace(".to_u64()", "")))
    if "found `u8`" in err_log and ".to_u64()" in err_log:
        u8_params = re.findall(r"([A-Za-z_]\w*)\s*:\s*u8\b", prompt.splitlines()[-1])
        for p in u8_params:
            patched = re.sub(rf"\b{re.escape(p)}\b(?!\.to_u64\(\))", f"{p}.to_u64()", body)
            if patched != body:
                fixes.append((f"add_to_u64_{p}", patched))
    if re.search(r"\.\s*\n\}", body):
        fixes.append(("drop_dot", re.sub(r"\.\s*\n\}", "\n}", body)))
    return fixes


def _semantic_1edit_mutations(body, prompt):
    muts = []
    sig = prompt.splitlines()[-1]
    slice_params = re.findall(r"([A-Za-z_]\w*)\s*:\s*\[", sig)

    for sp in slice_params:
        m = re.sub(r"\.push\(\s*i\s*\)", f".push({sp}[i])", body)
        if m != body:
            muts.append((f"push_elem_{sp}", m))

    if "n - 1" in body:
        muts.append(("fix_off_by_one_n", body.replace("n - 1", "n")))
    if ".len() - 1" in body and "while i <" in body:
        muts.append(("fix_off_by_one_len", body.replace(".len() - 1", ".len()")))

    # Prioritize exact equality/inequality swaps (`==`/`!=`) before loose (`>=`/`<=`) to avoid boundary overfit!
    cmp_ops = ["==", "!=", "<", ">", "<=", ">="]
    bit_ops = ["^", "&", "|"]
    toks = lex_blood(body)
    op_toks = [t for t in toks if t.kind == "op" and (t.text in cmp_ops or t.text in bit_ops)]
    for idx, t in enumerate(op_toks[:4]):
        alts = [o for o in cmp_ops if o != t.text] if t.text in cmp_ops else [o for o in bit_ops if o != t.text]
        for alt in alts:
            cand = body[:t.start] + alt + body[t.end:]
            muts.append((f"op_{idx}_{t.text}_to_{alt}", cand))
    return muts[:20]


def _gen_batch(ckpt, prompt, schedule, max_tokens, workers):
    def gen_one(ts):
        temp, seed = ts
        cmd = [
            str(GEN_CPU), "--load", str(ckpt), "--prompt", prompt,
            "--temp", str(temp), "--top-p", "0.92", "--rep-pen", "1.0",
            "--seed", str(seed), "--max-tokens", str(max_tokens), "--stop-brace",
        ]
        out = subprocess.check_output(cmd, timeout=60).decode("utf-8", "replace")
        return (temp, seed, out + ("\n" if not out.endswith("\n") else ""))

    with ThreadPoolExecutor(min(workers, len(schedule))) as pool:
        return list(pool.map(gen_one, schedule))


def solve_with_daughter(ckpt, prompt, public_tests, n_samples=12, max_tokens=240, workers=6, use_tdd_wave=True):
    blood_calls = 0

    # Stage 1: Exact structural sibling transfer (`general_v2`, 36 us)
    try:
        res = predict_general(prompt, DAUGHTER_STATE, oov_guard=True)
        if not res["abstained"]:
            body = res["body"] + "\n"
            lbl, _ = grade((prompt + body, public_tests))
            blood_calls += 1
            if lbl == "PASS":
                return dict(passed_public=True, body=body, route=f"daughter:{res['channel']}",
                            attempts=1, blood_calls=blood_calls)
    except Decline:
        pass

    # Stage 2: Strict temperature-ordered schedule (greedy first, then low->high T)
    schedule = [(0.0, 42)]
    temps = [0.30, 0.30, 0.30, 0.45, 0.45, 0.45, 0.45, 0.65, 0.65, 0.65, 0.65]
    for i in range(1, n_samples):
        schedule.append((temps[(i - 1) % len(temps)], 100 + i))

    raw_cands = _gen_batch(ckpt, prompt, schedule, max_tokens, workers)
    attempts = len(raw_cands)

    seen = set()
    uniq = []
    for temp, seed, body in raw_cands:
        if body not in seen:
            seen.add(body)
            uniq.append((temp, seed, body))

    with ThreadPoolExecutor(min(workers, max(1, len(uniq)))) as pool:
        verdicts = list(pool.map(lambda c: grade((prompt + c[2], public_tests)), uniq))
    blood_calls += len(uniq)

    # 2a. Neural PASSES in strict temperature order (greedy -> T=0.30 -> T=0.45 -> T=0.65)!
    for idx, ((temp, seed, body), (lbl, _)) in enumerate(zip(uniq, verdicts)):
        if lbl == "PASS":
            route = "neural:greedy" if idx == 0 else f"neural:sample_T{temp}"
            return dict(passed_public=True, body=body, route=route,
                        attempts=attempts, blood_calls=blood_calls)

    # 3a. Compiler diagnostic micro-repairs on nocompile drafts (greedy first, then low->high T)
    repair_cands = []
    for (temp, seed, body), (lbl, log) in zip(uniq, verdicts):
        if lbl == "nocompile":
            for tag, fixed in _compiler_micro_repairs(body, log, prompt):
                if fixed not in seen:
                    seen.add(fixed)
                    repair_cands.append((f"repair:{tag}", fixed))
    if repair_cands:
        with ThreadPoolExecutor(min(workers, len(repair_cands))) as pool:
            rv = list(pool.map(lambda c: grade((prompt + c[1], public_tests)), repair_cands))
        blood_calls += len(repair_cands)
        for (tag, fixed), (lbl, _) in zip(repair_cands, rv):
            if lbl == "PASS":
                return dict(passed_public=True, body=fixed, route=tag,
                            attempts=attempts, blood_calls=blood_calls)

    # 3b. 1-edit semantic mutations on up to 2 compiling drafts (ONLY after all neural & syntax repairs fail!)
    compiling_wrong = [body for (_, _, body), (lbl, _) in zip(uniq, verdicts) if lbl == "wrong"][:2]
    mut_cands = []
    for body in compiling_wrong:
        for tag, cand in _semantic_1edit_mutations(body, prompt):
            if cand not in seen:
                seen.add(cand)
                mut_cands.append((f"mutate:{tag}", cand))
    if mut_cands:
        with ThreadPoolExecutor(min(workers, len(mut_cands))) as pool:
            mv = list(pool.map(lambda c: grade((prompt + c[1], public_tests)), mut_cands))
        blood_calls += len(mut_cands)
        for (tag, cand), (lbl, _) in zip(mut_cands, mv):
            if lbl == "PASS":
                return dict(passed_public=True, body=cand, route=tag,
                            attempts=attempts, blood_calls=blood_calls)

    # Stage 4: Optional TDD wave (prepend public_tests right after namespace header!)
    if use_tdd_wave and prompt.startswith("namespace sandbox\n\n"):
        tdd_prompt = "namespace sandbox\n\n" + public_tests + "\n" + prompt[len("namespace sandbox\n\n"):]
        tdd_sched = [(0.0, 42), (0.35, 201), (0.50, 202), (0.65, 203)]
        tdd_raw = _gen_batch(ckpt, tdd_prompt, tdd_sched, max_tokens, workers)
        attempts += len(tdd_raw)
        tdd_uniq = []
        for temp, seed, body in tdd_raw:
            if body not in seen:
                seen.add(body)
                tdd_uniq.append((temp, seed, body))
        if tdd_uniq:
            with ThreadPoolExecutor(min(workers, len(tdd_uniq))) as pool:
                tv = list(pool.map(lambda c: grade((prompt + c[2], public_tests)), tdd_uniq))
            blood_calls += len(tdd_uniq)
            for (temp, seed, body), (lbl, _) in zip(tdd_uniq, tv):
                if lbl == "PASS":
                    return dict(passed_public=True, body=body, route=f"tdd:T{temp}",
                                attempts=attempts, blood_calls=blood_calls)

    g_body = uniq[0][2]
    g_lbl = verdicts[0][0]
    best_body = g_body if g_lbl == "wrong" else (compiling_wrong[0] if compiling_wrong else g_body)
    return dict(passed_public=False, body=best_body, route="failed",
                attempts=attempts, blood_calls=blood_calls)
