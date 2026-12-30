"""Ordinary-Blood fail-closed check, V11 grounding regression check, and daughter latency accounting."""
import gzip
import json
import math
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from cases import MICRO, OUT, SETS
from daughter import observe, margin
from runner import model_path

sys.path.insert(0, str(MICRO / "v11"))
from probe_spec_channels import CASES, score_one
from grounding_grade import grade

OOD_CASES = [c for c in CASES if c["group"] == "OOD"]
HEADER = "namespace sandbox\n\n"


def check_ordinary_blood():
    print("=== 1. Ordinary Blood & Out-of-Grammar Fail-Closed Audit ===")
    prompts = []
    # (a) Real Blood primitive validation & train suites
    for split in ("val", "tr"):
        raw = (MICRO / f"data/blood_prim_sft_{split}.bin").read_bytes().split(b"\0")[:-1]
        sub = []
        for ep in raw:
            txt = ep.decode("utf-8", "replace")
            if "{\n" in txt:
                sub.append(txt.split("{\n", 1)[0] + "{\n")
        prompts.append((f"blood_prim_sft_{split}", sub))

    # (b) 18-task benchmark prompts
    bench = (MICRO / "runs/daughter/test/prompts.bin").read_bytes().split(b"\0")[:-1]
    prompts.append(("bench_18_tasks", [b.decode("utf-8", "replace") for b in bench]))

    # (c) Eve's 31 archived prompts
    eve_path = MICRO.parent / "evidence/v11/eve/draws.json.gz"
    eve_rows = json.loads(gzip.decompress(eve_path.read_bytes()))
    eve_prompts = sorted({r["prompt"] for r in eve_rows if "prompt" in r})
    prompts.append(("eve_31_prompts", eve_prompts))

    # (d) V11 6 OOD formula + english prompts
    v11_prompts = [HEADER + c[ch] + c["sig_named"] for c in OOD_CASES for ch in ("eng", "form")]
    prompts.append(("v11_ood_12_prompts", v11_prompts))

    # (e) Adversarial near-grammar probes (3 docs, 2 fns, but out-of-grammar: 2 ops in body, mismatched sig, >1024 B, 3 ops in header)
    near = [
        # Two operators in body
        "namespace sandbox\n\n/// Choose between + and -.\n/// Example.\npub fn f(a: f32, b: f32, c: f32) -> f32 {\n    a + b - c\n}\n\n/// Same using subtraction.\npub fn g(a: f32, b: f32, c: f32) -> f32 {\n    ",
        # Mismatched signatures
        "namespace sandbox\n\n/// Choose between + and -.\n/// Example.\npub fn f(a: f32, b: f32) -> f32 {\n    a + b\n}\n\n/// Same using subtraction.\npub fn g(a: i64, b: i64) -> i64 {\n",
        # Three choices in header
        "namespace sandbox\n\n/// Choose between +, - and *.\n/// Example.\npub fn f(a: f32, b: f32) -> f32 {\n    a + b\n}\n\n/// Same using subtraction.\npub fn g(a: f32, b: f32) -> f32 {\n",
        # Unrelated prose with no operators in heading
        "namespace sandbox\n\n/// Helper math routines.\n/// Adds two floats.\npub fn f(a: f32, b: f32) -> f32 {\n    a + b\n}\n\n/// Subtracts two floats.\npub fn g(a: f32, b: f32) -> f32 {\n",
        # Real paired Blood functions with multi-statement differing structure (2 + ops)
        "namespace sandbox\n\n/// Choose between + and -.\n/// Example.\npub fn f(a: u64, b: u64) -> u64 {\n    let x = a + b\n    x + 1u64\n}\n\n/// Same using subtraction.\npub fn g(a: u64, b: u64) -> u64 {\n",
    ]
    prompts.append(("adversarial_near_grammar", near))

    summary = {}
    for name, items in prompts:
        accepted = 0
        reasons = {}
        for p in items:
            try:
                observe(p)
                accepted += 1
            except ValueError as e:
                k = str(e)
                reasons[k] = reasons.get(k, 0) + 1
        summary[name] = dict(total=len(items), accepted=accepted, declined=len(items) - accepted, reasons=reasons)
        print(f"  {name:<26} total={len(items):5d}  accepted={accepted:3d}  declined={len(items)-accepted:5d}")
    return summary


def check_latency():
    print("\n=== 2. Daughter Latency, Footprint, and Amortized Cost Accounting ===")
    state_path = OUT / "daughter.json"
    state_bytes = state_path.stat().st_size
    weights = json.loads(state_path.read_text())["weights"]
    rows = json.loads((SETS / "final.json").read_text())
    prompts = [r["prompt"] for r in rows]

    # Warmup + 50 passes over all 384 prompts
    for p in prompts:
        obs = observe(p)
        _ = margin(obs, weights)
    reps = 50
    t0 = perf_counter()
    confident = 0
    for _ in range(reps):
        for p in prompts:
            obs = observe(p)
            z = margin(obs, weights)
            if abs(z) >= math.log(4.0):
                confident += 1
    dt = perf_counter() - t0
    us_per_prompt = (dt / (reps * len(prompts))) * 1e6
    conf_count = confident // reps
    abstain_count = len(prompts) - conf_count
    abstain_rate = abstain_count / len(prompts)

    # Compare against recorded CPU neural parent cost on final (single-thread CPU sec / query)
    v11_stats = json.loads((OUT / "eval/final-v11.json").read_text())["stats"]
    bal_stats = json.loads((OUT / "eval/final-balanced_s17.json").read_text())["stats"]
    # v11_stats ran 912 queries (384 greedy + 384 slot + 144 absent) with prefix sharing
    ms_per_neural_query_cpu = (bal_stats["cpu"] / bal_stats["queries"]) * 1000.0
    # Unshared single-prompt prefill+decode ~ (tokens/queries) * (cpu / (prefill+decode))
    ms_per_byte_cpu = (bal_stats["cpu"] / (bal_stats["prefill"] + bal_stats["decode"])) * 1000.0
    mean_prompt_bytes = statistics.mean(len(p.encode()) for p in prompts)
    mean_slot_prefix_bytes = statistics.mean(len(p.encode()) + r["position"] for r, p in zip(rows, prompts))
    mean_body_bytes = statistics.mean(len(r["body"].encode()) for r in rows)
    unshared_greedy_ms = (mean_prompt_bytes + mean_body_bytes) * ms_per_byte_cpu
    unshared_slot_ms = mean_slot_prefix_bytes * ms_per_byte_cpu
    amortized_abstain_slot_ms = (us_per_prompt / 1000.0) + abstain_rate * unshared_slot_ms

    print(f"  daughter.json footprint   : {state_bytes} bytes ({len(weights)} non-zero float weights)")
    print(f"  daughter.py latency       : {us_per_prompt:.2f} us/prompt ({dt:.3f}s for {reps*len(prompts)} prompts)")
    print(f"  confident / abstained     : {conf_count}/{len(prompts)} confident ({100*(1-abstain_rate):.1f}%), {abstain_count}/{len(prompts)} abstained ({100*abstain_rate:.1f}%)")
    print(f"  CPU Spinor-V7 per byte    : {ms_per_byte_cpu:.3f} ms/byte ({1000.0/ms_per_byte_cpu:.1f} B/s, 1-core)")
    print(f"  parent unshared greedy    : ~{unshared_greedy_ms:.1f} ms/prompt ({mean_prompt_bytes:.0f}B prompt + {mean_body_bytes:.0f}B body)")
    print(f"  parent unshared slot      : ~{unshared_slot_ms:.1f} ms/prompt ({mean_slot_prefix_bytes:.0f}B prefix, 0 decode bytes)")
    print(f"  abstain_slot amortized    : ~{amortized_abstain_slot_ms:.1f} ms/prompt ({unshared_greedy_ms/amortized_abstain_slot_ms:.2f}x faster than greedy; {unshared_greedy_ms/(us_per_prompt/1000.0):.0f}x faster when confident)")
    return dict(
        state_bytes=state_bytes,
        n_weights=len(weights),
        us_per_prompt=round(us_per_prompt, 3),
        confident=conf_count,
        abstained=abstain_count,
        abstain_rate=round(abstain_rate, 4),
        ms_per_byte_cpu=round(ms_per_byte_cpu, 4),
        unshared_greedy_ms=round(unshared_greedy_ms, 2),
        unshared_slot_ms=round(unshared_slot_ms, 2),
        amortized_abstain_slot_ms=round(amortized_abstain_slot_ms, 2),
    )


def check_v11_regression():
    print("\n=== 3. V11 6-Function Formula/English BPB Regression Check ===")
    models = ["v11", "balanced_s17", "balanced_s29", "balanced_s41", "copy_s17", "copy_s29", "copy_s41"]
    jobs = []
    for m in models:
        ckpt = model_path(m)
        for c in OOD_CASES:
            for ch in ("eng", "form"):
                jobs.append((m, c["name"], ch, ckpt, HEADER + c[ch] + c["sig_named"], c["body"]))

    def run_job(j):
        m, name, ch, ckpt, prompt, body = j
        bpb, n = score_one((ckpt, prompt, body))
        return m, name, ch, bpb, n

    with ThreadPoolExecutor(8) as pool:
        res = list(pool.map(run_job, jobs))

    out = {}
    print(f"  {'model':<14} {'form_macro':>10} {'form_micro':>10} {'eng_macro':>10} {'rule30_form':>11}")
    for m in models:
        out[m] = {}
        for ch in ("form", "eng"):
            sub = [r for r in res if r[0] == m and r[2] == ch]
            macro = statistics.mean(r[3] for r in sub)
            micro = sum(r[3] * r[4] for r in sub) / sum(r[4] for r in sub)
            out[m][ch] = dict(macro=round(macro, 6), micro=round(micro, 6),
                              per_fn={r[1]: round(r[3], 6) for r in sub})
        r30 = out[m]["form"]["per_fn"]["rule30_step"]
        print(f"  {m:<14} {out[m]['form']['macro']:10.6f} {out[m]['form']['micro']:10.6f} "
              f"{out[m]['eng']['macro']:10.6f} {r30:11.6f}")
    return out


if __name__ == "__main__":
    report = dict(
        ordinary_blood=check_ordinary_blood(),
        latency=check_latency(),
        v11_bpb=check_v11_regression(),
    )
    (OUT / "eval/regress_and_cost.json").write_text(json.dumps(report, indent=2) + "\n")
