"""Harvest 2,000+ authentic on-policy live KV-closure Blood 0.0.26 repair trajectories
on RTX 5050 via `kv_blood_gpu --batch-jsonl`, then build the balanced V15 training mix.

For every failed draft `d` produced by V14_KVLoop_41M with real Blood diagnostic `diag`,
constructs the exact byte-identical KV-closure injection format that `kv_blood_gpu` and
`kv_blood_loop_v2` stream into the live state at `}` closure:
    <prompt><d>
    // [blood check|test] <diag>
    <target_sig><verified_gold_body>

`engine_v2.c` automatically locates the LAST `\npub fn ` and masks cross-entropy loss
exclusively onto `<verified_gold_body>`. All episodes are verified <= 1016 bytes
(zero truncation at seq=1024) and programmatically audited against FORBIDDEN_NAMES.
"""
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

MICRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MICRO / "v15"))
import build_v15_pack as b15

GPU_BIN = MICRO / "runs/v15/build/kv_blood_gpu"
V14_CKPT = MICRO / "runs/v14/v14_kvloop_41m/model.bin"
SEED = 2026122916
MAX_TRAIN_BYTES = 1016


def extract_target_sig(prompt: str) -> str:
    idx = prompt.rfind("\npub fn ")
    if idx != -1:
        start = idx + 1
    elif prompt.startswith("pub fn "):
        start = 0
    else:
        return ""
    # Include preceding @overflow(...) line if present
    if start > 1:
        prev_nl = prompt.rfind("\n", 0, start - 1)
        line = prompt[(prev_nl + 1 if prev_nl != -1 else 0):start]
        if line.startswith("@overflow("):
            start = prev_nl + 1 if prev_nl != -1 else 0
    return prompt[start:]


def split_prompt_body(ep_text: str):
    """Split a Blood episode ending in `}\n` into (prompt_ending_at_open_brace_nl, body_ending_at_close_brace)."""
    idx = ep_text.rfind("\npub fn ")
    if idx == -1:
        return None, None
    brace = ep_text.find("{\n", idx)
    if brace == -1:
        return None, None
    prompt = ep_text[:brace + 2]
    body = ep_text[brace + 2:].rstrip("\n")
    if not body.endswith("}"):
        return None, None
    return prompt, body


def load_bin_eps(path: Path):
    return [x for x in path.read_bytes().split(b"\0") if x]


from concurrent.futures import ThreadPoolExecutor

def _run_shard(args):
    shard_jobs, branches, rounds, max_tokens, seed = args
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        in_p = tdp / "in.jsonl"
        out_p = tdp / "out.jsonl"
        with open(in_p, "w") as f:
            for j in shard_jobs:
                f.write(json.dumps({"id": j["id"], "prompt": j["prompt"], "tests": j["tests"]}) + "\n")
        cmd = [
            str(GPU_BIN),
            "--load", str(V14_CKPT),
            "--batch-jsonl", str(in_p),
            "--out-jsonl", str(out_p),
            "--branches", str(branches),
            "--rounds", str(rounds),
            "--max-tokens", str(max_tokens),
            "--seed", str(seed),
        ]
        subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
        return [json.loads(line) for line in open(out_p) if line.strip()]


def run_gpu_harvest(jobs, branches=8, rounds=1, max_tokens=560, n_workers=4):
    """Run kv_blood_gpu --batch-jsonl sharded across parallel GPU+Blood workers."""
    shards = [jobs[i::n_workers] for i in range(n_workers)]
    shards = [s for s in shards if s]
    tasks = [(s, branches, rounds, max_tokens, 101 + idx * 17) for idx, s in enumerate(shards)]
    out = []
    with ThreadPoolExecutor(max_workers=len(tasks)) as ex:
        for chunk in ex.map(_run_shard, tasks):
            out.extend(chunk)
    return out


def build_repair_episodes(jobs_by_id, traces, max_per_task=10):
    """Convert real failed turns into verified 1-turn and 2-turn KV-closure repair episodes."""
    repairs = []
    seen_keys = set()
    n_check = n_test = n_unclosed = n_two_turn = 0

    for tr in traces:
        jid = tr.get("id", "")
        job = jobs_by_id.get(jid)
        if not job:
            continue
        prompt = job["prompt"]
        gold_body = job["body"]
        target_sig = extract_target_sig(prompt)
        if not target_sig:
            continue

        # Collect distinct failed turns for this task
        failed_turns = []
        for t in tr.get("turns", []):
            if t.get("check_ok") and t.get("test_ok"):
                continue
            draft = t.get("draft", "")
            diag = (t.get("diag") or "").strip()
            if not draft or not diag:
                continue
            # Keep draft crisp so repair episode fits in seq=1024
            closed = bool(t.get("closed"))
            if not closed and len(draft) > 260:
                draft = draft[:260]
            phase = "check" if not t.get("check_ok") else "test"
            key = (jid, draft, diag)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            failed_turns.append((draft, diag, closed, phase))

        added = 0
        # Prefer diverse failure types (mix of check, test, unclosed)
        for draft, diag, closed, phase in failed_turns:
            if added >= max_per_task:
                break
            sep = "\n}\n" if not closed else "\n"
            ep_txt = f"{prompt}{draft}{sep}// [blood {phase}] {diag}\n{target_sig}{gold_body}\n"
            if len(ep_txt.encode()) <= MAX_TRAIN_BYTES:
                repairs.append(ep_txt)
                added += 1
                if not closed:
                    n_unclosed += 1
                elif phase == "check":
                    n_check += 1
                else:
                    n_test += 1

        # Also construct 1 authentic 2-turn repair trajectory when two compact failed drafts exist
        if len(failed_turns) >= 2:
            d1, g1, c1, p1 = failed_turns[0]
            d2, g2, c2, p2 = failed_turns[1]
            s1 = "\n}\n" if not c1 else "\n"
            s2 = "\n}\n" if not c2 else "\n"
            ep2 = (f"{prompt}{d1}{s1}// [blood {p1}] {g1}\n{target_sig}"
                   f"{d2}{s2}// [blood {p2}] {g2}\n{target_sig}{gold_body}\n")
            if len(ep2.encode()) <= MAX_TRAIN_BYTES:
                repairs.append(ep2)
                n_two_turn += 1

    print(f"Built {len(repairs)} unique KV-closure repair trajectories "
          f"(check={n_check}, test={n_test}, unclosed={n_unclosed}, two_turn={n_two_turn})")
    return repairs


def main():
    rng = random.Random(SEED)
    # 1. Load V15 rich-Blood verified episodes (with real unit tests!)
    v15_meta = MICRO / "runs/v15/v15_rich_eps.jsonl"
    v15_eps = [json.loads(l) for l in open(v15_meta) if l.strip()]
    rich_jobs = {}
    for e in v15_eps:
        tblock = f'test "t_{e["name"]}" {{\n' + "\n".join("    " + l for l in e["tests"].splitlines()) + "\n}\n"
        jid = "rich_" + e["name"]
        rich_jobs[jid] = {
            "id": jid,
            "prompt": e["prompt"],
            "body": e["body"],
            "tests": tblock,
        }

    # Cache raw GPU traces to disk so post-processing never re-runs GPU harvest
    cache_path = MICRO / "runs/v15/harvest_rich_traces.jsonl"
    if cache_path.exists() and cache_path.stat().st_size > 10000:
        traces_rich = [json.loads(l) for l in open(cache_path) if l.strip()]
        print(f"Loaded {len(traces_rich)} cached rich-Blood GPU traces from {cache_path.relative_to(MICRO)}")
    else:
        print(f"Harvesting on-policy KV repairs on RTX 5050: {len(rich_jobs)} rich-Blood (check+VM test, 8x2, 4 GPU shards)...")
        traces_rich = run_gpu_harvest(list(rich_jobs.values()), branches=8, rounds=2, max_tokens=560, n_workers=4)
        cache_path.write_text("".join(json.dumps(r) + "\n" for r in traces_rich))
        print(f"Cached {len(traces_rich)} traces -> {cache_path.relative_to(MICRO)}")

    rep_rich = build_repair_episodes(rich_jobs, traces_rich, max_per_task=12)

    # Zero-leakage + length audit: prompts/gold are already forbidden-free; drop any hallucinated draft mentioning a forbidden token
    clean_repairs = []
    dropped_leak = 0
    for ep_txt in rep_rich:
        if len(ep_txt.encode()) > MAX_TRAIN_BYTES:
            continue
        if any(re.search(rf"\b{re.escape(fn)}\b", ep_txt) for fn in b15.FORBIDDEN_NAMES):
            dropped_leak += 1
            continue
        clean_repairs.append(ep_txt)
    print(f"Leak-filter audit: kept {len(clean_repairs)}/{len(rep_rich)} repairs (dropped {dropped_leak} with hallucinated forbidden tokens)")
    all_repairs = clean_repairs
    rep_rich = clean_repairs
    rep_prim = []

    rep_path = MICRO / "data/blood_v15_repairs.bin"
    rep_bytes = [s.encode() for s in all_repairs]
    rep_path.write_bytes(b"".join(b + b"\0" for b in rep_bytes))
    print(f"Wrote {rep_path.relative_to(MICRO)}: {len(rep_bytes)} unique repair trajectories ({rep_path.stat().st_size:,} B)")

    # Build final balanced V15 training mix (~11,500 eps -> ~2.0 epochs over 1,000 FP16 steps!)
    v15_pure = load_bin_eps(MICRO / "data/blood_v15_rich_pure.bin")
    v14_pure = load_bin_eps(MICRO / "data/blood_v14_pure.bin")
    v132_pure = load_bin_eps(MICRO / "data/blood_v13_2_grok_pure.bin")
    v11_form = load_bin_eps(MICRO / "data/blood_spec_ground_v11.bin")
    coder_v3 = load_bin_eps(MICRO / "data/blood_coder_v3_tr.bin")
    rng.shuffle(coder_v3)
    anchors = coder_v3[:3400]

    # Cap repairs at 2,800 (preferring rich-Blood check+test repairs) so clean vs repair stays balanced
    rng.shuffle(rep_rich)
    rng.shuffle(rep_prim)
    rep_sel = [s.encode() for s in (rep_rich[:2100] + rep_prim[:700])]
    # If fewer than 2,200 unique repairs were harvested, upweight to ~2,400
    if len(rep_sel) < 2200 and len(rep_sel) > 0:
        mult = max(1, 2400 // len(rep_sel))
        rep_sel = (rep_sel * mult)[:2500]

    mix = (
        v15_pure * 9           # ~2,600 rich-Blood struct/enum/Map/Set/Bytes/FSM/parser/comp eps
        + rep_sel              # ~2,400–2,800 authentic on-policy KV-closure repair trajectories
        + v14_pure * 4         # ~792 V14 Option/fail/bit/int/KV eps
        + v132_pure * 2        # ~1,264 V13.2 multi-line contrastive eps
        + v11_form * 2         # 624 V11 formula grounding anchors
        + anchors              # 3,400 Coder-v3 general Blood anchors
    )
    rng.shuffle(mix)
    mix_blob = b"".join(x + b"\0" for x in mix)
    mix_path = MICRO / "data/blood_v15_rich_mix.bin"
    mix_path.write_bytes(mix_blob)
    sha = hashlib.sha256(mix_blob).hexdigest()[:12]
    print(f"Wrote {mix_path.relative_to(MICRO)}: {len(mix)} eps ({len(set(mix))} unique), "
          f"{len(mix_blob):,} bytes, sha={sha}")
    print(f"  breakdown: v15_rich={len(v15_pure)*9} ({len(v15_pure)} uniq), "
          f"repairs={len(rep_sel)} ({len(set(rep_sel))} uniq), "
          f"v14={len(v14_pure)*4}, v132={len(v132_pure)*2}, v11={len(v11_form)*2}, coder_v3={len(anchors)}")


if __name__ == "__main__":
    main()
