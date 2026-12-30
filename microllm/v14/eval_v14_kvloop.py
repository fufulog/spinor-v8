"""Evaluate V14_KVLoop_41M inside the Live KV-Closure Blood Compiler Thinking Loop.

Benchmarks:
  1. 16-Task Real-Blood Trustworthiness Suite (`public_tests` inside KV loop -> audited on unseen `hidden_tests`):
     - Greedy 1-shot (`rounds=1, branches=1`)
     - Pure Greedy Live KV-Closure Self-Repair (`rounds=3, branches=1, temp=0.0`!)
     - Multi-Branch Live KV-Closure Thinking Loop (`rounds=3, branches=4`, single prompt prefill!)
  2. Eve's 31 Blind-Invented Tasks (fixing her early invalid `b'a'` test on `count_byte`, audited on `strong.jsonl`):
     - Greedy 1-shot vs Pure Greedy Live KV-Closure (3 rounds) vs Multi-Branch Live KV-Closure (4x3)!
  3. V11 6-Function Formula BPB check.
"""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

MICRO = Path(__file__).resolve().parents[1]
REPO = MICRO.parent
OUT = MICRO / "runs/v14"
KV_LOOP = OUT / "build/kv_blood_loop"

sys.path.insert(0, str(MICRO / "v11"))
sys.path.insert(0, str(MICRO / "v13_play"))
sys.path.insert(0, str(MICRO / "v12_push"))

from grounding_grade import grade
from play_round2_eval import SUITE_16
from probe_spec_channels import CASES, score_one
from general_daughter import predict_general, Decline

DAUGHTER_STATE = json.loads((MICRO / "runs/v12_push/daughter_v2.json").read_text())


def run_kv_task(ckpt, prompt, tests, rounds=3, branches=1, temp=0.0, use_helper=True):
    # Check helper fast-path first (verified on tests)
    if use_helper:
        try:
            res = predict_general(prompt, DAUGHTER_STATE, oov_guard=True)
            if not res["abstained"]:
                body = res["body"] + ("\n" if not res["body"].endswith("\n") else "")
                lbl, _ = grade((prompt + body, tests))
                if lbl == "PASS":
                    return dict(status="PASS", solved_branch=0, solved_round=0,
                                best_draft=body, route=f"helper:{res['channel']}",
                                kv_prefill_bytes=0, kv_injected_bytes=0, kv_decode_bytes=0,
                                naive_reprefill_bytes_saved=0, blood_ms=0.0, total_ms=1.0, turns=[])
        except Decline:
            pass

    with tempfile.TemporaryDirectory(prefix="eval_kv_") as td:
        td = Path(td)
        pf = td / "p.blood"
        tf = td / "t.blood"
        jf = td / "trace.json"
        pf.write_text(prompt)
        tf.write_text(tests)
        subprocess.run(
            [str(KV_LOOP), "--load", str(ckpt), "--prompt-file", str(pf), "--tests-file", str(tf),
             "--rounds", str(rounds), "--branches", str(branches), "--temp", str(temp),
             "--seed", "42", "--max-tokens", "240", "--json-out", str(jf)],
            capture_output=True, timeout=120, check=True,
        )
        tr = json.loads(jf.read_text())
        tr["route"] = f"kv_br{tr['solved_branch']}_rd{tr['solved_round']}" if tr["status"] == "PASS" else tr["status"]
        return tr


def eval_suite16(name, ckpt):
    print(f"\n==================== 16-TASK REAL-BLOOD LIVE KV-LOOP: {name} ====================", flush=True)
    t0 = perf_counter()

    def run_all(rounds, branches):
        with ThreadPoolExecutor(6) as pool:
            res = list(pool.map(lambda t: run_kv_task(ckpt, t["prompt"], t["public"], rounds=rounds, branches=branches), SUITE_16))
        # Audit every public PASS on unseen hidden_tests (native blood test!)
        for t, r in zip(SUITE_16, res):
            if r["status"] == "PASS":
                body = r["best_draft"] + ("\n" if not r["best_draft"].endswith("\n") else "")
                r["hid"], _ = grade((t["prompt"] + body, t["hidden"]))
            else:
                r["hid"] = "SKIP"
        return res

    r_g1 = run_all(rounds=1, branches=1)
    r_g3 = run_all(rounds=3, branches=1)
    r_b4 = run_all(rounds=3, branches=4)

    print(f"  {'sp':<3} {'task':<26} | {'1-shot':<10} | {'KV-greedy(3r)':<15} | {'KV-4x3':<16} | saved_B")
    cnt = {k: [0, 0, 0] for k in ("g1", "g3", "b4")}  # r1, r2, pub_overfit
    tot_saved = tot_bld_ms = 0.0
    self_repairs = []
    for t, a, b, c in zip(SUITE_16, r_g1, r_g3, r_b4):
        for tag, r in (("g1", a), ("g3", b), ("b4", c)):
            ok = (r["status"] == "PASS" and r["hid"] == "PASS")
            if ok:
                cnt[tag][0 if t["split"] == "R1" else 1] += 1
            elif r["status"] == "PASS":
                cnt[tag][2] += 1
        tot_saved += c["naive_reprefill_bytes_saved"]
        tot_bld_ms += c["blood_ms"]
        if b["status"] == "PASS" and b["hid"] == "PASS" and b["solved_round"] > 0:
            self_repairs.append((t["name"], b["solved_round"], b["turns"]))
        s_a = "TRUE" if (a["status"] == "PASS" and a["hid"] == "PASS") else ("OVF" if a["status"] == "PASS" else "-")
        s_b = f"TRUE(r{b['solved_round']})" if (b["status"] == "PASS" and b["hid"] == "PASS") else ("OVF" if b["status"] == "PASS" else "-")
        s_c = f"TRUE({c['route']})" if (c["status"] == "PASS" and c["hid"] == "PASS") else ("OVF" if c["status"] == "PASS" else "-")
        print(f"  {t['split']:<3} {t['name']:<26} | {s_a:<10} | {s_b:<15} | {s_c:<16} | {c['naive_reprefill_bytes_saved']:5d}")

    dt = perf_counter() - t0
    print(f"\n  SUMMARY [{name}] ({dt:.1f}s | KV saved={int(tot_saved):,} B | blood_ms={tot_bld_ms:.0f} ms):")
    for tag, lbl in (("g1", "Greedy 1-shot"), ("g3", "Live KV Greedy (3 rounds)"), ("b4", "Live KV 4-branch x 3-round")):
        r1, r2, ovf = cnt[tag]
        print(f"    {lbl:<28}: R1={r1}/8  R2={r2}/8  TRUE_PASS={r1+r2}/16  (hidden_overfit={ovf})")
    if self_repairs:
        print(f"  PURE GREEDY LIVE KV SELF-REPAIRS (solved on round > 0 from [blood] diagnostic!): {[x[0] for x in self_repairs]}")
        for nm, rd, turns in self_repairs:
            print(f"    [{nm}] rd0 diag={turns[0]['diag']} -> FIXED on rd{rd}!")
    return dict(name=name, cnt=cnt, g1=r_g1, g3=r_g3, b4=r_b4, saved_bytes=int(tot_saved))


def extract_eve_31_clean():
    eve_dir = REPO / "evidence/v13/eve_blind"
    traces = [json.loads(l) for l in (eve_dir / "traces.jsonl").read_text().splitlines() if l.strip()]
    strong = {r["task"]: r["tests"] for r in [json.loads(l) for l in (eve_dir / "strong.jsonl").read_text().splitlines() if l.strip()]}
    by_t = defaultdict(list)
    for r in traces:
        by_t[r["task"]].append(r)
    pref = ["bare", "spec", "sib", "two", "dictate", "skel"]
    tasks = []
    for t in sorted(by_t):
        sub = by_t[t]
        chosen = None
        for st in pref:
            cands = [r for r in sub if r["style"] == st and "b'" not in r["tests"]]
            if cands:
                chosen = cands[0]
                break
        if chosen is None:
            # fallback: take prompt from pref style, and valid test (no b'...') from any row of task!
            p_row = next((r for st in pref for r in sub if r["style"] == st), sub[0])
            t_row = next((r for r in sub if "b'" not in r["tests"]), p_row)
            chosen = dict(p_row, tests=t_row["tests"])
        tasks.append(dict(task=t, style=chosen["style"], prompt=chosen["prompt"],
                          tests=chosen["tests"], strong_tests=strong.get(t)))
    return tasks


def eval_eve31(name, ckpt, tasks):
    print(f"\n==================== BLIND EVE 31-TASK LIVE KV-LOOP: {name} ====================", flush=True)
    t0 = perf_counter()

    def run_mode(rounds, branches):
        with ThreadPoolExecutor(6) as pool:
            res = list(pool.map(lambda t: run_kv_task(ckpt, t["prompt"], t["tests"], rounds=rounds, branches=branches), tasks))
        for t, r in zip(tasks, res):
            if r["status"] == "PASS" and t["strong_tests"]:
                body = r["best_draft"] + ("\n" if not r["best_draft"].endswith("\n") else "")
                r["strong"], _ = grade((t["prompt"] + body, t["strong_tests"]))
            else:
                r["strong"] = "-"
        return res

    r_g1 = run_mode(1, 1)
    r_g3 = run_mode(3, 1)
    r_b4 = run_mode(3, 4)

    g1_p = g3_p = b4_p = b4_strong = 0
    kv_rescues = []
    for t, a, b, c in zip(tasks, r_g1, r_g3, r_b4):
        pa = (a["status"] == "PASS")
        pb = (b["status"] == "PASS")
        pc = (c["status"] == "PASS")
        g1_p += pa; g3_p += pb; b4_p += pc
        if pc and c["strong"] == "PASS": b4_strong += 1
        if pb and not pa: kv_rescues.append((t["task"], b["solved_round"], b["turns"][0]["diag"] if b["turns"] else ""))
        if pa or pb or pc:
            print(f"  PASS {t['task']:<16} [{t['style']:<5}] | 1-shot={'PASS' if pa else '-':<4} | KV-g3={('r'+str(b['solved_round'])) if pb else '-':<4} | KV-4x3={c['route']:<14} | strong={c['strong']}")
    dt = perf_counter() - t0
    saved = sum(c["naive_reprefill_bytes_saved"] for c in r_b4)
    print(f"\n  SUMMARY [{name}] ({dt:.1f}s | KV saved={saved:,} B):")
    print(f"    1-shot greedy={g1_p}/31 | Live KV Greedy (3r)={g3_p}/31 | Live KV 4x3={b4_p}/31 (strong_verified={b4_strong}/6)")
    if kv_rescues:
        print(f"  PURE GREEDY KV SELF-REPAIRS ON BLIND EVE TASKS: {kv_rescues}")
    return dict(name=name, g1=g1_p, g3=g3_p, b4=b4_p, b4_strong=b4_strong, kv_rescues=kv_rescues, rows_b4=r_b4)


def eval_v11_bpb(name, ckpt):
    OOD = [c for c in CASES if c["group"] == "OOD"]
    HDR = "namespace sandbox\n\n"
    jobs = [(c["name"], ch, ckpt, HDR + c[ch] + c["sig_named"], c["body"]) for c in OOD for ch in ("form", "eng")]
    with ThreadPoolExecutor(8) as pool:
        out = list(pool.map(lambda j: (j[0], j[1], *score_one((j[2], j[3], j[4]))), jobs))
    fsub = [r for r in out if r[1] == "form"]
    esub = [r for r in out if r[1] == "eng"]
    fm = statistics.mean(r[2] for r in fsub)
    fmi = sum(r[2]*r[3] for r in fsub)/sum(r[3] for r in fsub)
    em = statistics.mean(r[2] for r in esub)
    r30 = next(r[2] for r in fsub if r[0] == "rule30_step")
    print(f"\n  V11 BPB [{name}]: form_macro={fm:.6f}  form_micro={fmi:.6f}  eng_macro={em:.6f}  rule30_form={r30:.6f}")
    return dict(form_macro=fm, form_micro=fmi, eng_macro=em, rule30_form=r30)


def main():
    v14_ckpt = OUT / "v14_kvloop_41m/model.bin"
    eve_tasks = extract_eve_31_clean()
    s16 = eval_suite16("V14_KVLoop_41M", v14_ckpt)
    e31 = eval_eve31("V14_KVLoop_41M", v14_ckpt, eve_tasks)
    bpb = eval_v11_bpb("V14_KVLoop_41M", v14_ckpt)
    (OUT / "eval_v14_kvloop.json").write_text(json.dumps(dict(suite16=s16, eve31=e31, v11_bpb=bpb), indent=2) + "\n")
    print(f"\nSaved {OUT / 'eval_v14_kvloop.json'}")


if __name__ == "__main__":
    main()
