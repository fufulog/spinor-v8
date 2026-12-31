#!/usr/bin/env python3
"""End-to-end reproducible `blood_train_v6.bin` corpus harvester & builder for Spinor-V8.2.

Rebuilds a fresh, leak-audited Blood 0.0.26+ pretraining corpus (`data/blood_train_v6.bin`),
addressing `missing.md` ("One thing: a new V8 pretrain... build a fresh corpus for it"):

  1. Syncs official `anomalyco/blood` (compiler, std, pkg, apps, examples) and optionally
     captures live `blood guide <topic>` cards when `blood` CLI is installed.
  2. Discovers and clones public Blood repositories via `gh` CLI (or scans an existing local
     directory of cloned repositories), enforcing:
       - Hard repository denylist against `*spinor-v8*` and any repo mirroring `anomalyco/blood`
         (preventing GitHub forks of `spinor-v8` from leaking evaluation suites back into train!).
       - Minimum Blood purity filter (`bytes(.blood) / bytes(all_code) >= min_purity`, default 0.60).
  3. Preserves locked `data/blood_val.bin` & `data/blood_test.bin` (verifying `v0.1` SHA-256
     digests when present for apples-to-apples BPB comparison), OR deterministically bootstraps
     stem-grouped leak-free `blood_val.bin` / `blood_test.bin` splits on a fresh machine with
     `--bootstrap-splits`.
  4. Exports all 9 coding/retrieval benchmark suites via `export_eval_guards.py`, compiles
     `v8/corpus_v6.cpp` (zero external library dependencies), builds `data/blood_train_v6.bin`
     with `--generated drop` (blocking auto-generated SDK boilerplate floods), and runs a
     post-build `corpus_v6 audit` zero-leak verification pass.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple

MICRO = Path(__file__).resolve().parents[1]
ROOT = MICRO.parent

LOCKED_VAL_SHA256 = "a923b800cdcb05fb49143329967dd62403902d6667583220a2372832eb4074c8"
LOCKED_TEST_SHA256 = "663eacea4d575619947d531f601482f9ddc73524b5f42270018a160134cbe6e4"

CODE_EXTS: Set[str] = {
    ".blood", ".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".go", ".py",
    ".js", ".ts", ".tsx", ".java", ".kt", ".zig", ".swift", ".cs",
}

# Never ingest spinor-v8 itself, its forks, or direct mirrors of official anomalyco/blood as OSS repos.
REPO_NAME_DENY_SUBSTRINGS: Tuple[str, ...] = (
    "spinor-v8",
    "spinor_v8",
    "microllm",
)

sys.path.insert(0, str(MICRO / "v8"))
import export_eval_guards as eg
import leak_guard as lg


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def ensure_corpus_v6_binary(build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    bin_path = build_dir / "corpus_v6"
    src_path = MICRO / "v8/corpus_v6.cpp"
    if not bin_path.exists() or bin_path.stat().st_mtime < src_path.stat().st_mtime:
        cxx = os.environ.get("CXX") or ("clang++" if shutil.which("clang++") and sys.platform == "darwin" else "g++")
        cmd = [cxx, "-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror", str(src_path), "-o", str(bin_path)]
        print(f"[harvest-v6] Compiling {src_path.name} with {cxx} ...")
        subprocess.run(cmd, check=True)
        subprocess.run([str(bin_path), "--selftest"], check=True)
    return bin_path


def sync_official_blood_repo(dest: Path, repo_slug: str = "anomalyco/blood", commit: str = "") -> Optional[str]:
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://github.com/{repo_slug}.git"
        print(f"[harvest-v6] Cloning official Blood repository {url} -> {dest} ...")
        subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)
    elif not commit:
        print(f"[harvest-v6] Pulling latest {repo_slug} in {dest} ...")
        subprocess.run(["git", "-C", str(dest), "pull", "--ff-only"], check=False)
    if commit:
        subprocess.run(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", commit], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", commit], check=True)
    r = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else None


def discover_public_blood_repos_via_gh(max_repos: int = 500) -> List[str]:
    """Discover public GitHub repositories containing `.blood` packages/files using `gh api`."""
    if not shutil.which("gh"):
        raise RuntimeError("`gh` CLI not found; install GitHub CLI or supply `--oss-dir` with local repos.")
    discovered: Set[str] = set()
    queries = [
        "filename:package.blood",
        "extension:blood namespace",
        "extension:blood pub+fn",
    ]
    for q in queries:
        for page in range(1, 11):
            if len(discovered) >= max_repos:
                break
            cmd = [
                "gh", "api", "-X", "GET", "search/code",
                "-f", f"q={q}", "-f", "per_page=100", "-f", f"page={page}",
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if r.returncode != 0:
                break
            try:
                payload = json.loads(r.stdout)
            except json.JSONDecodeError:
                break
            items = payload.get("items") or []
            if not items:
                break
            for it in items:
                repo = (it.get("repository") or {})
                full_name = repo.get("full_name", "")
                if not full_name or repo.get("fork") or repo.get("private"):
                    continue
                low = full_name.lower()
                if low == "anomalyco/blood" or any(bad in low for bad in REPO_NAME_DENY_SUBSTRINGS):
                    continue
                discovered.add(full_name)
    return sorted(discovered)[:max_repos]


def compute_repo_purity(repo_dir: Path) -> Tuple[float, int, int]:
    """Return `(blood_byte_share, blood_files, blood_bytes)` across code files in `repo_dir`."""
    blood_bytes = 0
    code_bytes = 0
    blood_files = 0
    for root, dirs, files in os.walk(repo_dir, followlinks=False):
        dirs[:] = [d for d in dirs if d not in (".git", ".blood", "node_modules", "target", "vendor", "dist", "build")]
        for fn in files:
            p = Path(root) / fn
            if p.is_symlink():
                continue
            ext = p.suffix.lower()
            if ext not in CODE_EXTS:
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if sz <= 0:
                continue
            code_bytes += sz
            if ext == ".blood":
                blood_bytes += sz
                blood_files += 1
    purity = (blood_bytes / code_bytes) if code_bytes > 0 else 0.0
    return purity, blood_files, blood_bytes


def filter_oss_repositories(
    oss_root: Path,
    official_dir: Optional[Path],
    min_purity: float = 0.60,
) -> Tuple[List[Tuple[str, Path, float, int, int]], List[Tuple[str, str]]]:
    """Filter candidate OSS repo directories for Blood purity and disguise-mirror exclusion."""
    official_hashes: Set[bytes] = set()
    if official_dir and official_dir.exists():
        for fp in official_dir.rglob("*.blood"):
            if fp.is_file() and not fp.is_symlink():
                body = lg.strip_headers_and_trim(fp.read_bytes())
                if body:
                    official_hashes.add(hashlib.sha256(lg.code_skeleton(body)).digest())

    kept: List[Tuple[str, Path, float, int, int]] = []
    dropped: List[Tuple[str, str]] = []
    if not oss_root.exists():
        return kept, dropped

    # Support either `oss_root/<owner>__<repo>` or `oss_root/<owner>/<repo>` layouts.
    candidates: List[Tuple[str, Path]] = []
    for child in sorted(oss_root.iterdir()):
        if not child.is_dir() or child.is_symlink() or child.name.startswith("."):
            continue
        if (child / "package.blood").exists() or any(child.glob("*.blood")) or (child / ".git").exists():
            candidates.append((child.name, child))
        else:
            for sub in sorted(child.iterdir()):
                if sub.is_dir() and not sub.is_symlink() and not sub.name.startswith("."):
                    candidates.append((f"{child.name}/{sub.name}", sub))

    for slug, rdir in candidates:
        low = slug.lower()
        if any(bad in low for bad in REPO_NAME_DENY_SUBSTRINGS):
            dropped.append((slug, "denied_spinor_repo"))
            continue
        purity, b_files, b_bytes = compute_repo_purity(rdir)
        if b_files == 0 or b_bytes < 256:
            dropped.append((slug, "no_blood_files"))
            continue
        if purity < min_purity:
            dropped.append((slug, f"low_purity:{purity:.2f}"))
            continue
        if official_hashes:
            overlap = 0
            total = 0
            for fp in rdir.rglob("*.blood"):
                if fp.is_file() and not fp.is_symlink():
                    body = lg.strip_headers_and_trim(fp.read_bytes())
                    if body:
                        total += 1
                        if hashlib.sha256(lg.code_skeleton(body)).digest() in official_hashes:
                            overlap += 1
            if total >= 4 and overlap * 2 >= total:
                dropped.append((slug, f"official_mirror:{overlap}/{total}"))
                continue
        kept.append((slug, rdir, purity, b_files, b_bytes))
    return kept, dropped


def capture_blood_guides(out_dir: Path) -> Optional[Path]:
    """Export official `blood guide <topic>` cards as `.blood` comment files if `blood` CLI exists."""
    if not shutil.which("blood"):
        return None
    topics = ["overview", "std", "language", "ownership", "effects", "bytes", "perf", "ffi", "style", "traps"]
    gdir = out_dir / "guides"
    gdir.mkdir(parents=True, exist_ok=True)
    wrote = 0
    for topic in topics:
        r = subprocess.run(["blood", "guide", topic], capture_output=True, text=True, timeout=15, check=False)
        if r.returncode == 0 and len(r.stdout.strip()) > 100:
            lines = [f"// {ln}" if ln.strip() else "//" for ln in r.stdout.splitlines()]
            content = "namespace blood_guide\n\n" + "\n".join(lines) + f"\n\npub fn guide_anchor_{topic}() -> u64 {{ 0 }}\n"
            (gdir / f"guide_{topic}.blood").write_text(content, encoding="utf-8")
            wrote += 1
    return gdir if wrote > 0 else None


def bootstrap_stem_grouped_splits(
    official_dir: Path,
    val_out: Path,
    test_out: Path,
    train_official_dir: Path,
    seed: int = 20261230,
    val_frac: float = 0.045,
    test_frac: float = 0.045,
) -> Tuple[int, int, int]:
    """Create deterministic stem-grouped leak-free `blood_val.bin` / `blood_test.bin` + train staging tree."""
    require_empty = not val_out.exists() and not test_out.exists()
    if not require_empty:
        raise RuntimeError("Refusing to overwrite existing blood_val.bin / blood_test.bin during bootstrap.")

    by_stem: Dict[str, List[Path]] = defaultdict(list)
    for fp in sorted(official_dir.rglob("*.blood")):
        if not fp.is_file() or fp.is_symlink() or ".git" in fp.parts:
            continue
        raw = fp.read_bytes()
        try:
            txt = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        body = txt.strip()
        if len(body) < 128:
            continue
        # Group `foo.blood`, `foo_test.blood`, `foo_tests.blood` under the same stem so tests never split from impl!
        stem = fp.stem
        for sfx in ("_tests", "_test", "_bench"):
            if stem.endswith(sfx) and len(stem) > len(sfx):
                stem = stem[: -len(sfx)]
                break
        group_key = f"{fp.parent.relative_to(official_dir).as_posix()}/{stem}"
        by_stem[group_key].append(fp)

    keys = sorted(by_stem.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    total_bytes = sum(fp.stat().st_size for k in keys for fp in by_stem[k])
    val_target = max(1, int(total_bytes * val_frac))
    test_target = max(1, int(total_bytes * test_frac))

    val_docs: List[bytes] = []
    test_docs: List[bytes] = []
    tr_count = 0
    val_b = 0
    test_b = 0

    if train_official_dir.exists():
        shutil.rmtree(train_official_dir)
    train_official_dir.mkdir(parents=True, exist_ok=True)

    for k in keys:
        grp = by_stem[k]
        g_bytes = sum(fp.stat().st_size for fp in grp)
        # Never put giant numeric tables into val/test.
        has_gen = any(
            b"do not edit" in fp.read_bytes()[:1024].lower() or b"@generated" in fp.read_bytes()[:1024].lower()
            for fp in grp
        )
        if not has_gen and val_b < val_target:
            for fp in grp:
                rel = fp.relative_to(official_dir).as_posix()
                payload = f"// repo: anomalyco/blood\n// file: {rel}\n".encode("utf-8") + fp.read_bytes()
                if not payload.endswith(b"\n"):
                    payload += b"\n"
                val_docs.append(payload)
            val_b += g_bytes
        elif not has_gen and test_b < test_target:
            for fp in grp:
                rel = fp.relative_to(official_dir).as_posix()
                payload = f"// repo: anomalyco/blood\n// file: {rel}\n".encode("utf-8") + fp.read_bytes()
                if not payload.endswith(b"\n"):
                    payload += b"\n"
                test_docs.append(payload)
            test_b += g_bytes
        else:
            for fp in grp:
                rel = fp.relative_to(official_dir)
                dst = train_official_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(fp, dst)
                tr_count += 1

    val_out.parent.mkdir(parents=True, exist_ok=True)
    val_out.write_bytes(b"\0".join(val_docs) + b"\0")
    test_out.write_bytes(b"\0".join(test_docs) + b"\0")
    return len(val_docs), len(test_docs), tr_count


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest & build leak-certified `blood_train_v6.bin` for Spinor-V8.2.")
    ap.add_argument("--data-dir", type=Path, default=MICRO / "data")
    ap.add_argument("--out-dir", type=Path, default=MICRO / "runs/v8/corpus_v6")
    ap.add_argument("--dest", type=Path, default=None, help="Output `.bin` (default: <data-dir>/blood_train_v6.bin)")
    ap.add_argument("--official-dir", type=Path, default=None, help="Local `anomalyco/blood` checkout")
    ap.add_argument("--clone-official", action="store_true", help="Clone/pull `anomalyco/blood` if missing")
    ap.add_argument("--official-commit", default="", help="Optional git commit SHA for `anomalyco/blood`")
    ap.add_argument("--oss-dir", type=Path, default=None, help="Directory containing cloned OSS Blood repositories")
    ap.add_argument("--discover-gh", action="store_true", help="Discover & clone public Blood repos via `gh` CLI")
    ap.add_argument("--max-gh-repos", type=int, default=400)
    ap.add_argument("--min-purity", type=float, default=0.60, help="Minimum `.blood` byte fraction per OSS repo")
    ap.add_argument("--spinor-dir", type=Path, default=MICRO / "blood_spinor", help="Verified local `blood_spinor` dir")
    ap.add_argument("--official-reps", type=int, default=2)
    ap.add_argument("--spinor-reps", type=int, default=40)
    ap.add_argument("--guide-reps", type=int, default=20)
    ap.add_argument("--generated", choices=["drop", "cap", "keep"], default="drop")
    ap.add_argument("--generated-cap-pct", type=float, default=2.0)
    ap.add_argument("--min-run", type=int, default=128)
    ap.add_argument("--seed", type=int, default=8206)
    ap.add_argument("--bootstrap-splits", action="store_true",
                    help="Create stem-grouped `blood_val.bin`/`blood_test.bin` if locked splits are absent")
    ap.add_argument("--small-table", action="store_true", help="Use compact 256K anchor table (for tests/laptops)")
    ap.add_argument("--selftest", action="store_true", help="Run end-to-end synthetic harvest+build+audit test")
    args = ap.parse_args()

    if args.selftest:
        run_end_to_end_selftest()
        return

    data_dir = args.data_dir
    dest_bin = args.dest or (data_dir / "blood_train_v6.bin")
    official_dir = args.official_dir or (data_dir / "blood_repo")
    oss_dir = args.oss_dir or (data_dir / "blood_oss_v6/repos")

    corpus_bin = ensure_corpus_v6_binary(MICRO / "runs/v8/build")

    if args.clone_official or (not official_dir.exists() and args.discover_gh):
        sync_official_blood_repo(official_dir, commit=args.official_commit)

    if args.discover_gh:
        oss_dir.mkdir(parents=True, exist_ok=True)
        slugs = discover_public_blood_repos_via_gh(max_repos=args.max_gh_repos)
        print(f"[harvest-v6] Discovered {len(slugs)} candidate public Blood repos on GitHub.")
        for slug in slugs:
            target = oss_dir / slug.replace("/", "__")
            if not target.exists():
                subprocess.run(
                    ["git", "clone", "--depth", "1", f"https://github.com/{slug}.git", str(target)],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

    val_bin = data_dir / "blood_val.bin"
    test_bin = data_dir / "blood_test.bin"
    official_train_dir = official_dir

    if val_bin.exists() and test_bin.exists():
        v_sha = sha256_file(val_bin)
        t_sha = sha256_file(test_bin)
        locked_match = (v_sha == LOCKED_VAL_SHA256 and t_sha == LOCKED_TEST_SHA256)
        print(f"[harvest-v6] Using existing val/test splits (locked_v0.1_match={locked_match})")
    elif args.bootstrap_splits:
        if not official_dir.exists():
            raise RuntimeError("--bootstrap-splits requires --official-dir (or --clone-official)")
        staged_off = args.out_dir.parent / "bootstrap_official_train"
        nv, nt, ntr = bootstrap_stem_grouped_splits(official_dir, val_bin, test_bin, staged_off)
        official_train_dir = staged_off
        print(f"[harvest-v6] Bootstrapped stem-grouped splits: val={nv} docs, test={nt} docs, official_train={ntr} files")
    else:
        raise RuntimeError(
            f"Missing {val_bin} / {test_bin}. Place the locked v0.1 eval splits in {data_dir} "
            "or pass `--bootstrap-splits` to generate fresh stem-grouped splits."
        )

    # Export all 9 repo evaluation suites into `blood_eval_guard.bin` + `blood_eval_symbols.txt`.
    eg.export_guards(data_dir, include_zpd=True, quiet=False)
    eval_guard_bin = data_dir / "blood_eval_guard.bin"
    eval_sym_txt = data_dir / "blood_eval_symbols.txt"

    cmd: List[str] = [
        str(corpus_bin), "build",
        "--out-dir", str(args.out_dir),
        "--dest", str(dest_bin),
        "--guard", str(val_bin),
        "--guard", str(test_bin),
        "--guard", str(eval_guard_bin),
        "--symbols", str(eval_sym_txt),
        "--generated", args.generated,
        "--generated-cap-pct", str(args.generated_cap_pct),
        "--min-run", str(args.min_run),
        "--seed", str(args.seed),
    ]
    if args.small_table:
        cmd.append("--small-table")

    src_added = 0
    if official_train_dir.exists():
        cmd += ["--src-dir", f"anomalyco/blood={official_train_dir}", "--repeat", f"anomalyco/blood={args.official_reps}"]
        src_added += 1

    if args.spinor_dir and args.spinor_dir.exists():
        cmd += ["--src-dir", f"local/blood_spinor={args.spinor_dir}", "--repeat", f"local/blood_spinor={args.spinor_reps}"]
        src_added += 1

    guide_dir = capture_blood_guides(args.out_dir.parent / "captured_guides")
    if guide_dir is not None:
        cmd += ["--src-dir", f"blood/guides={guide_dir}", "--repeat", f"blood/guides={args.guide_reps}"]
        src_added += 1

    kept_oss, dropped_oss = filter_oss_repositories(
        oss_dir,
        official_dir if official_dir.exists() else None,
        min_purity=args.min_purity,
    )
    if oss_dir.exists():
        print(f"[harvest-v6] OSS repo purity filter: kept={len(kept_oss)}  dropped={len(dropped_oss)}")
    for slug, rdir, _pur, _bf, _bb in kept_oss:
        label = f"oss/{slug}"
        cmd += ["--src-dir", f"{label}={rdir}"]
        src_added += 1

    if src_added == 0:
        raise RuntimeError("No input Blood source directories found (`--official-dir`, `--oss-dir`, or `--spinor-dir`).")

    subprocess.run(cmd, check=True)

    # Independent post-build zero-leak audit pass.
    audit_cmd = [
        str(corpus_bin), "audit",
        "--guard", str(val_bin),
        "--guard", str(test_bin),
        "--guard", str(eval_guard_bin),
        "--symbols", str(eval_sym_txt),
        "--min-run", str(args.min_run),
        "--target", str(dest_bin),
    ]
    subprocess.run(audit_cmd, check=True)

    summary = {
        "dest_bin": str(dest_bin),
        "dest_bytes": dest_bin.stat().st_size,
        "dest_sha256": sha256_file(dest_bin),
        "val_sha256": sha256_file(val_bin),
        "test_sha256": sha256_file(test_bin),
        "eval_guard_sha256": sha256_file(eval_guard_bin),
        "generated_policy": args.generated,
        "min_code_run": args.min_run,
        "oss_kept": len(kept_oss),
        "oss_dropped": len(dropped_oss),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[harvest-v6] CERTIFIED ZERO-LEAK CORPUS READY: {dest_bin} ({summary['dest_bytes']/1e6:.2f} MB)")


def run_end_to_end_selftest() -> None:
    import tempfile

    corpus_bin = ensure_corpus_v6_binary(MICRO / "runs/v8/build")
    with tempfile.TemporaryDirectory(prefix="blood_v6_e2e_") as td:
        tdp = Path(td)
        data_dir = tdp / "data"
        off_dir = tdp / "official"
        oss_dir = tdp / "oss"
        off_dir.mkdir(parents=True)
        oss_dir.mkdir(parents=True)

        # Create 30 distinct synthetic official Blood modules for stem-grouped split bootstrap.
        for idx in range(30):
            mod = off_dir / f"pkg_{idx // 5}" / f"mod_{idx}.blood"
            mod.parent.mkdir(parents=True, exist_ok=True)
            code = (
                f"namespace official.mod_{idx}\n\n"
                + "\n".join(
                    f"pub fn off_fn_{idx}_{k}(x: u64) -> u64 {{ return (x + {idx * 37 + k * 13 + 5}) ^ {idx * 101 + k} }}"
                    for k in range(8)
                )
                + "\n"
            )
            mod.write_text(code, encoding="utf-8")

        # 1) Clean high-purity OSS repo (SHOULD KEEP)
        r_clean = oss_dir / "alice__clean_math"
        r_clean.mkdir(parents=True)
        (r_clean / "linalg.blood").write_text(
            "namespace clean_math\n\n"
            "pub fn vec_scale_add(a: u64, b: u64, s: u64) -> u64 {\n"
            "    let prod: u64 = a * s\n"
            "    return prod + b + 17\n"
            "}\n",
            encoding="utf-8",
        )

        # 2) Disguised spinor-v8 fork on GitHub (SHOULD DROP at repo level!)
        r_fork = oss_dir / "someone__spinor-v8-fork"
        r_fork.mkdir(parents=True)
        (r_fork / "leak.blood").write_text("namespace fork\npub fn harmless(x: u64) -> u64 { x + 1 }\n", encoding="utf-8")

        # 3) Low-purity C++/Rust repo with 1 tiny `.blood` file (SHOULD DROP by purity!)
        r_impure = oss_dir / "bob__mostly_cpp"
        r_impure.mkdir(parents=True)
        (r_impure / "tiny.blood").write_text("namespace tiny\npub fn f1(x: u64) -> u64 { x + 2 }\n", encoding="utf-8")
        (r_impure / "huge.cpp").write_text("int x = 0;\n" * 400, encoding="utf-8")

        # 4) Auto-generated SDK boilerplate file inside an otherwise clean repo (SHOULD DROP via --generated drop!)
        (r_clean / "aws_sdk_gen.blood").write_text(
            "// Code generated by alchemy-run/distilled. DO NOT EDIT.\n"
            "namespace aws.s3\n"
            "pub fn put_bucket_cors_gen(x: u64) -> u64 { return x + 999 }\n",
            encoding="utf-8",
        )

        # 5) Benchmark-leaking file defining an UNSEEN_RICH_12 function (`zone_gap` with generic `<T>`) (SHOULD DROP!)
        (r_clean / "rich12_leak.blood").write_text(
            "namespace sneaky\n"
            "pub fn zone_gap<T>(a: u64, b: u64) -> u64 { if a > b { a - b } else { 0 } }\n",
            encoding="utf-8",
        )

        # Bootstrap splits first so we can plant a sub-512B comment-disguised function from `blood_test.bin`!
        val_bin = data_dir / "blood_val.bin"
        test_bin = data_dir / "blood_test.bin"
        staged_off = tdp / "staged_off"
        bootstrap_stem_grouped_splits(off_dir, val_bin, test_bin, staged_off)
        first_test_doc = [d for d in test_bin.read_bytes().split(b"\0") if d][0].decode("utf-8")
        test_body = lg.strip_headers_and_trim(first_test_doc.encode("utf-8")).decode("utf-8")
        # Take just 2 functions (~160 non-space bytes < 512B!) and inject comments inside a large 8 KB OSS file!
        leaked_two_fns = "\n".join(test_body.splitlines()[2:5])
        leaked_disguised = leaked_two_fns.replace("{", "{ /* sneaky comment */ ")
        big_wrapper = (
            "namespace clean_math.big\n\n"
            + "\n".join(f"pub fn uniq_wrap_{j}(v: u64) -> u64 {{ (v * {j * 29 + 3}) ^ {j * 71 + 11} }}" for j in range(110))
            + "\n" + leaked_disguised + "\n"
        )
        (r_clean / "sneaky_sub512_test_leak.blood").write_text(big_wrapper, encoding="utf-8")

        # Run the full pipeline subprocess against the synthetic workspace!
        out_run = tdp / "run_out"
        dest_bin = data_dir / "blood_train_v6.bin"
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--data-dir", str(data_dir),
            "--out-dir", str(out_run),
            "--dest", str(dest_bin),
            "--official-dir", str(staged_off),
            "--oss-dir", str(oss_dir),
            "--spinor-dir", str(tdp / "nonexistent_spinor"),
            "--official-reps", "1",
            "--small-table",
        ]
        subprocess.run(cmd, check=True)

        packed_raw = dest_bin.read_bytes()
        audit_tsv = (out_run / "audit.tsv").read_text(encoding="utf-8")
        assert b"vec_scale_add" in packed_raw, "Clean OSS module was not packed"
        assert b"put_bucket_cors_gen" not in packed_raw and "generated_drop" in audit_tsv, "Generated boilerplate leaked"
        assert b"zone_gap" not in packed_raw and "eval_symbol" in audit_tsv, "Generic eval symbol leaked"
        assert b"uniq_wrap_0" not in packed_raw and "eval_code_run128" in audit_tsv, "Sub-512B comment-disguised test fn leaked"
        assert b"spinor-v8-fork" not in packed_raw and b"harmless" not in packed_raw, "spinor-v8 fork leaked"
        assert b"tiny" not in packed_raw, "Impure repo leaked"

        # Verify audit command passes with exit code 0 on the final corpus
        subprocess.run([
            str(corpus_bin), "audit",
            "--guard", str(val_bin), "--guard", str(test_bin),
            "--guard", str(data_dir / "blood_eval_guard.bin"),
            "--symbols", str(data_dir / "blood_eval_symbols.txt"),
            "--target", str(dest_bin),
        ], check=True)
    print("[harvest-v6] end-to-end selftest ok (splits, purity, fork-block, generated-drop, sub-512B run128, generics symbol guard)")


if __name__ == "__main__":
    main()
