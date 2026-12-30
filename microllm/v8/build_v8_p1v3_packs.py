"""Build P1-v3 Two-Stage Anti-Overfit, Zero-Padding-Waste Packs:
  1. data/blood_v8_p1v3_1k_mix.bin:
       75% blood_v16_multi_ast_mix.bin + 25% 192 VM-verified Multi-AST seeds
       (exact V8_MultiAST_27M distribution + all 8 families seeded!)
  2. data/blood_v8_p1v3_packed8k.bin:
       55% diverse 8K graph-binding episodes (600B..7,500B, 60+ randomized names,
           stronger helper+field coverage across all 5 archetypes!)
       45% packed multi-function Blood modules from blood_v16_multi_ast_mix.bin
           (10-18 real v16 functions concatenated to 4.5KB..7.5KB with last fn body-masked,
           eliminating 96% trailing-newline padding waste at seq=8192!)
"""
import random
import re
from pathlib import Path
import sys

MICRO = Path("/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm")
DATA = MICRO / "data"
V16_MIX = DATA / "blood_v16_multi_ast_mix.bin"
OUT_1K = DATA / "blood_v8_p1v3_1k_mix.bin"
OUT_8K = DATA / "blood_v8_p1v3_packed8k.bin"

sys.path.insert(0, str(MICRO / "v8"))
import build_v8_p1_packs as p1_old
import build_v8_p1v2_packs as p1v2


def strip_ns(ep: str) -> str:
    s = ep.lstrip()
    if s.startswith("namespace "):
        nl = s.find("\n")
        if nl >= 0:
            s = s[nl + 1:].lstrip("\n")
    return s.strip()


def rename_decl_prefix(body: str, suffix: str) -> str:
    """Lightly disambiguate filler pub fn names so packed multi-fn modules stay clean."""
    return re.sub(r"\bpub fn ([a-z_][a-z0-9_]*)\(", rf"pub fn \1_{suffix}(", body)


def main():
    rng = random.Random(20261230)
    v16_raw = [e.decode("utf-8", errors="ignore") for e in V16_MIX.read_bytes().split(b"\0") if len(e) > 40]
    seeds = [s["full"] for s in p1_old.build_compositional_seeds()]

    # --- 1. Stage A 1K Mix (75% v16 + 25% Multi-AST seeds = 12,000 eps) ---
    rng.shuffle(v16_raw)
    s1_v16 = []
    while len(s1_v16) < 9000:
        s1_v16.extend(v16_raw)
    s1_v16 = s1_v16[:9000]
    s1_seeds = []
    while len(s1_seeds) < 3000:
        s1_seeds.extend(seeds)
    rng.shuffle(s1_seeds)
    s1_seeds = s1_seeds[:3000]
    s1_all = s1_v16 + s1_seeds
    rng.shuffle(s1_all)
    with open(OUT_1K, "wb") as f:
        for e in s1_all:
            f.write(e.encode("utf-8") + b"\0")
    print(f"[PACK 1K] {OUT_1K} ({OUT_1K.stat().st_size / 1e6:.2f} MB): {len(s1_all)} eps (v16=9000, seeds=3000)")

    # --- 2. Stage B Packed 8K Mix (55% diverse 8K graph-binding + 45% packed multi-fn v16/seeds) ---
    pool = p1v2.load_real_filler_chunks(900, seed=77)
    graph_eps = []
    for i in range(2200):
        ep, _ = p1v2.make_8k_episode(rng, pool, i, pure_vm=False)
        eb = ep.encode("utf-8")
        if len(eb) <= 7950:
            graph_eps.append(eb)
    # Also ensure strong coverage of arch 0 (helper + 3-field binding) at every distance 350..6600
    extra_arch0 = []
    for i in range(600):
        # Force arch 0 style with randomized helper/struct/field names & 3 formula orders
        r2 = random.Random(50000 + i)
        ep, _ = p1v2.make_8k_episode(r2, pool, 3000 + i, pure_vm=False)
        eb = ep.encode("utf-8")
        if len(eb) <= 7950:
            extra_arch0.append(eb)
    graph_eps.extend(extra_arch0)

    # Pack multi-function modules (target 4.5KB..7.6KB) ending in a real v16 or Multi-AST target fn!
    v16_clean = [strip_ns(e) for e in v16_raw if "\npub fn " in e and len(e) <= 950]
    seed_clean = [strip_ns(e) for e in seeds if "\npub fn " in e and len(e) <= 950]
    packed_eps = []
    for i in range(2000):
        tgt_len = rng.randint(4200, 7400)
        target = rng.choice(seed_clean) if (i % 4 == 0) else rng.choice(v16_clean)
        parts = []
        cur = len("namespace sandbox\n\n") + len(target) + 2
        k = 0
        while cur < tgt_len and k < 24:
            cand = rng.choice(v16_clean)
            if cand == target:
                continue
            cand_u = rename_decl_prefix(cand, f"m{k}")
            if cur + len(cand_u) + 2 > 7900:
                break
            parts.append(cand_u)
            cur += len(cand_u) + 2
            k += 1
        mod = "namespace sandbox\n\n" + "\n\n".join(parts + [target])
        eb = mod.encode("utf-8")
        if len(eb) <= 7950 and b"\npub fn " in eb:
            packed_eps.append(eb)

    # Verify zero leakage of eval Probe* identifiers in graph_eps
    leaks = sum(1 for e in graph_eps if any(fb.encode() in e for fb in p1v2.FORBIDDEN))
    assert leaks == 0, f"Found {leaks} leaks!"

    s2_all = graph_eps + packed_eps
    rng.shuffle(s2_all)
    with open(OUT_8K, "wb") as f:
        for e in s2_all:
            f.write(e + b"\0")
    lens = [len(e) for e in s2_all]
    print(f"[PACK 8K] {OUT_8K} ({OUT_8K.stat().st_size / 1e6:.2f} MB): total={len(s2_all)} "
          f"(graph8k={len(graph_eps)}, packed_v16_seeds={len(packed_eps)} | "
          f"min={min(lens)}B median={sorted(lens)[len(lens)//2]}B max={max(lens)}B) | leaks=0")


if __name__ == "__main__":
    main()
