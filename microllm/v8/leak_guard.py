#!/usr/bin/env python3
"""Multi-resolution, shift-invariant leak firewall for Spinor-V8 training & SFT packs.

Fixes five concrete leak-detection blind spots in earlier pack scripts:
  1. Stride phase-alignment blindness (`step=256 vs 512` in `long8k` missed 255/256 = 99.61%
     of verbatim 12 KB copies; `step=64 vs 32` in `midtrain` missed 31/32 = 96.88% of 900 B fns).
     -> Replaced by pigeonhole-exact seed indexing (`seed = min_run // 2` at stride `seed` + tail
        seed on protected docs, probed at **stride 1** over comment-stripped `code_skeleton`).
  2. Sub-512-byte function blindness inside larger modules (`v6/corpus.cpp` required >= 512
     non-space bytes OR >= 50% whole-file overlap).
     -> Default `min_run = 128` comment-free code bytes catches standalone 4-6 line functions
        embedded inside arbitrarily large files with 0% false negatives across all alignments.
  3. Comment-injection evasion (`compact()` left `//` and `/* */` comments intact).
     -> String/char-escape-aware `code_skeleton()` strips `//` and `/* */` comments + whitespace
        while preserving string literals (e.g. `"https://..."`).
  4. Edited/paraphrased snippet containment blindness in large files.
     -> Shift-invariant `(k=24, w=16)` rolling-hash winnowing checks protected-doc containment
        (`shared / len(protected_fingerprints) >= containment_thresh`).
  5. Incomplete symbol lists & generics-blind regex (`r"pub fn\\s+([A-Za-z0-9_]+)\\s*\\("`).
     -> Loads all 9 benchmark suites via `export_eval_guards.py` and lexes `pub`/`priv`/bare
        `fn name<T>(`, `struct Name<T>`, `enum Name<T>`, and `trait Name<T>`.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_eval_guards as eg


def strip_headers_and_trim(raw: bytes) -> bytes:
    """Strip any number/order of leading `// file: ` and `// repo: ` lines and trim ASCII ws."""
    s = raw
    while True:
        s = s.lstrip(b" \t\r\n")
        if s.startswith(b"// file: ") or s.startswith(b"// repo: "):
            nl = s.find(b"\n")
            if nl < 0:
                return b""
            s = s[nl + 1 :]
        else:
            break
    return s.rstrip(b" \t\r\n")


def compact_ws(body: bytes) -> bytes:
    """Remove ASCII whitespace (` `, `\\t`, `\\r`, `\\n`)."""
    return body.translate(None, b" \t\r\n")


def code_skeleton(body: bytes) -> bytes:
    """Strip Blood `//` and `/* */` comments (preserving string/char literals) and ASCII ws."""
    out = bytearray()
    n = len(body)
    i = 0
    # 0=code, 1=line_comment, 2=block_comment, 3=double_quote_str, 4=single_quote_char
    state = 0
    while i < n:
        b = body[i]
        if state == 0:
            if b == 47 and i + 1 < n:  # '/'
                nxt = body[i + 1]
                if nxt == 47:  # '//'
                    state = 1
                    i += 2
                    continue
                if nxt == 42:  # '/*'
                    state = 2
                    i += 2
                    continue
            if b == 34:  # '"'
                state = 3
                out.append(b)
                i += 1
                continue
            if b == 39:  # '\''
                state = 4
                out.append(b)
                i += 1
                continue
            if b not in (32, 9, 10, 13):
                out.append(b)
            i += 1
        elif state == 1:
            if b == 10:  # '\n'
                state = 0
            i += 1
        elif state == 2:
            if b == 42 and i + 1 < n and body[i + 1] == 47:  # '*/'
                state = 0
                i += 2
            else:
                i += 1
        elif state == 3:
            if b == 92 and i + 1 < n:  # '\\'
                if b not in (32, 9, 10, 13):
                    out.append(b)
                nxt = body[i + 1]
                if nxt not in (32, 9, 10, 13):
                    out.append(nxt)
                i += 2
                continue
            if b == 34:
                state = 0
            if b not in (32, 9, 10, 13):
                out.append(b)
            i += 1
        else:  # state == 4
            if b == 92 and i + 1 < n:
                if b not in (32, 9, 10, 13):
                    out.append(b)
                nxt = body[i + 1]
                if nxt not in (32, 9, 10, 13):
                    out.append(nxt)
                i += 2
                continue
            if b == 39:
                state = 0
            if b not in (32, 9, 10, 13):
                out.append(b)
            i += 1
    return bytes(out)


_MASK64 = (1 << 64) - 1
_BASE64 = 0x9E3779B185EBCA87


def winnow_fingerprints(skel: bytes, k: int = 24, w: int = 16) -> Set[int]:
    """Schleimer-Wilkerson-Aiken shift-invariant winnowing fingerprints over `skel`."""
    n = len(skel)
    if n < k:
        return set()
    pow_k = pow(_BASE64, k, 1 << 64)
    h = 0
    for idx in range(k):
        h = (h * _BASE64 + skel[idx]) & _MASK64

    # Mix polynomial hash with SplitMix finalizer so lexicographic runs don't bias minima.
    def mix(x: int) -> int:
        z = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & _MASK64
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB & _MASK64
        return z ^ (z >> 31)

    hashes: List[int] = [mix(h)]
    for idx in range(k, n):
        h = (h * _BASE64 + skel[idx] - (pow_k * skel[idx - k])) & _MASK64
        hashes.append(mix(h))

    if len(hashes) <= w:
        return {min(hashes)}

    selected: Set[int] = set()
    dq: deque = deque()  # (pos, hash), monotonic non-decreasing; rightmost tie wins
    last_picked_pos = -1
    for pos, val in enumerate(hashes):
        while dq and dq[-1][1] >= val:
            dq.pop()
        dq.append((pos, val))
        win_start = pos - w + 1
        while dq and dq[0][0] < win_start:
            dq.popleft()
        if win_start >= 0 and dq[0][0] != last_picked_pos:
            last_picked_pos = dq[0][0]
            selected.add(dq[0][1])
    return selected


class LeakFirewall:
    """Deterministic multi-layer leak guard for Blood documents and training episodes."""

    def __init__(
        self,
        min_code_run: int = 128,
        containment_thresh: float = 0.50,
        min_winnow_hits: int = 6,
    ) -> None:
        if min_code_run < 32 or (min_code_run % 2) != 0:
            raise ValueError("min_code_run must be an even integer >= 32")
        self.min_code_run = min_code_run
        self.seed_k = min_code_run // 2
        self.containment_thresh = containment_thresh
        self.min_winnow_hits = min_winnow_hits

        self.exact_sha: Set[bytes] = set()
        self.compact_sha: Set[bytes] = set()
        self.code_sha: Set[bytes] = set()
        self.banned_symbols: Set[str] = set()

        self._prot_skels: List[bytes] = []
        self._prot_labels: List[str] = []
        self._seed_index: Dict[bytes, List[Tuple[int, int]]] = {}
        self._winnow_inv: Dict[int, List[int]] = {}
        self._winnow_den: List[int] = []

    @property
    def num_protected_docs(self) -> int:
        return len(self._prot_skels)

    def add_banned_symbols(self, symbols: Iterable[str]) -> None:
        for s in symbols:
            t = s.strip()
            if len(t) >= 4 and t not in eg.GENERIC_IGNORE_SYMBOLS:
                self.banned_symbols.add(t)

    def load_symbols_file(self, path: Path) -> int:
        if not path.exists():
            return 0
        before = len(self.banned_symbols)
        self.add_banned_symbols(path.read_text(encoding="utf-8").splitlines())
        return len(self.banned_symbols) - before

    def index_document(self, raw: bytes, label: str = "") -> bool:
        body = strip_headers_and_trim(raw)
        if not body:
            return False
        comp = compact_ws(body)
        skel = code_skeleton(body)
        self.exact_sha.add(hashlib.sha256(body).digest())
        if comp:
            self.compact_sha.add(hashlib.sha256(comp).digest())
        if skel:
            self.code_sha.add(hashlib.sha256(skel).digest())

        doc_id = len(self._prot_skels)
        self._prot_skels.append(skel)
        self._prot_labels.append(label or f"doc_{doc_id}")

        # Layer 2: Non-overlapping K-byte seeds + tail seed guarantee pigeonhole coverage
        # for every shared code run >= 2*K (and exact match for short targets K <= len < 2*K).
        k = self.seed_k
        if len(skel) >= k:
            offsets = list(range(0, len(skel) - k + 1, k))
            tail_off = len(skel) - k
            if not offsets or offsets[-1] != tail_off:
                offsets.append(tail_off)
            for off in offsets:
                seed = skel[off : off + k]
                self._seed_index.setdefault(seed, []).append((doc_id, off))

        # Layer 3: Shift-invariant winnowing fingerprints for containment detection.
        fps = winnow_fingerprints(skel)
        self._winnow_den.append(len(fps))
        for fp in fps:
            self._winnow_inv.setdefault(fp, []).append(doc_id)
        return True

    def index_nul_bin(self, path: Path, prefix_label: str = "") -> int:
        if not path.exists():
            return 0
        raw = path.read_bytes()
        count = 0
        tag = prefix_label or path.name
        for idx, chunk in enumerate(raw.split(b"\0")):
            if chunk and self.index_document(chunk, f"{tag}#{idx}"):
                count += 1
        return count

    @classmethod
    def from_standard_guards(
        cls,
        data_dir: Path,
        include_zpd: bool = True,
        min_code_run: int = 128,
        auto_export_eval: bool = True,
    ) -> "LeakFirewall":
        fw = cls(min_code_run=min_code_run)
        eval_bin = data_dir / "blood_eval_guard.bin"
        eval_sym = data_dir / "blood_eval_symbols.txt"
        if auto_export_eval and (not eval_bin.exists() or not eval_sym.exists()):
            eg.export_guards(data_dir, include_zpd=include_zpd, quiet=True)
        for name in ("blood_val.bin", "blood_test.bin"):
            p = data_dir / name
            if p.exists():
                fw.index_nul_bin(p, name)
        if eval_bin.exists():
            fw.index_nul_bin(eval_bin, "eval_guard")
        if eval_sym.exists():
            fw.load_symbols_file(eval_sym)
        else:
            fw.add_banned_symbols(eg.CANONICAL_BENCH18_NAMES)
        return fw

    def check(self, raw: bytes, check_symbols: bool = True) -> Optional[str]:
        """Return empty/None if clean, or a non-empty leak reason string (`eval_*`)."""
        body = strip_headers_and_trim(raw)
        if not body:
            return "empty"
        try:
            txt = body.decode("utf-8")
        except UnicodeDecodeError:
            return "invalid_utf8"

        if check_symbols and self.banned_symbols:
            for sym in eg.extract_blood_symbols(txt):
                if sym in self.banned_symbols:
                    return f"eval_symbol:{sym}"

        if hashlib.sha256(body).digest() in self.exact_sha:
            return "eval_sha"
        comp = compact_ws(body)
        if comp and hashlib.sha256(comp).digest() in self.compact_sha:
            return "eval_compact_sha"
        skel = code_skeleton(body)
        if skel and hashlib.sha256(skel).digest() in self.code_sha:
            return "eval_code_sha"

        # Layer 2: Stride-1 scan over candidate `code_skeleton` against K-byte seeds.
        k = self.seed_k
        n = len(skel)
        if n >= k and self._seed_index:
            idx_map = self._seed_index
            prot_skels = self._prot_skels
            min_run = self.min_code_run
            for i in range(n - k + 1):
                hits = idx_map.get(skel[i : i + k])
                if hits is None:
                    continue
                for doc_id, p_off in hits:
                    r = prot_skels[doc_id]
                    r_len = len(r)
                    # Required match: min_run, or full protected skeleton if 64 <= r_len < min_run.
                    req = min_run if r_len >= min_run else r_len
                    a = 0
                    max_left = min(req - k, i, p_off)
                    while a < max_left and skel[i - 1 - a] == r[p_off - 1 - a]:
                        a += 1
                    b = k
                    max_right = min(req - a, n - i, r_len - p_off)
                    while b < max_right and skel[i + b] == r[p_off + b]:
                        b += 1
                    if a + b >= req:
                        return f"eval_code_run{min_run}:{self._prot_labels[doc_id]}"

        # Layer 3: Winnowing containment check (protected-side denominator catches small eval tasks
        # embedded & slightly edited inside large candidate files).
        if n >= 24 and self._winnow_inv:
            fps = winnow_fingerprints(skel)
            counts: Dict[int, int] = {}
            inv = self._winnow_inv
            for fp in fps:
                plist = inv.get(fp)
                if plist is None or len(plist) > 64:
                    continue
                for doc_id in plist:
                    counts[doc_id] = counts.get(doc_id, 0) + 1
            for doc_id, c in counts.items():
                den = self._winnow_den[doc_id]
                if den >= self.min_winnow_hits and c >= self.min_winnow_hits:
                    if c >= den * self.containment_thresh:
                        return f"eval_containment:{self._prot_labels[doc_id]}"

        return None

    def is_clean(self, raw: bytes, check_symbols: bool = True) -> bool:
        return self.check(raw, check_symbols=check_symbols) is None


def run_selftest() -> None:
    # 1. Comment stripping preserves URLs/strings and strips // and /* */
    s1 = b'// repo: a\n// file: b\npub fn u() -> str { /* cmt */ "https://a//b/*c*/" // end\n}\n'
    b1 = strip_headers_and_trim(s1)
    sk1 = code_skeleton(b1)
    assert b"https://a//b/*c*/" in sk1 and b"cmt" not in sk1 and b"end" not in sk1, sk1

    # 2. Prove 100% (256/256) catch across every phase alignment (where old long8k missed 255/256!)
    prot_doc = "\n".join(
        f"pub fn holdout_fn_{i}(x: u64) -> u64 {{ return x * {i * 7 + 3} + {i * 13 + 1} }}"
        for i in range(60)
    ).encode("utf-8")
    for prefix_len in range(256):
        fw = LeakFirewall(min_code_run=128)
        fw.index_document(b"P" * prefix_len + b"\n" + prot_doc, "test_doc")
        reason = fw.check(prot_doc, check_symbols=False)
        assert reason is not None, f"Missed verbatim copy at alignment {prefix_len}"

    # 3. Prove 100% catch of a small ~240-byte raw (~145-byte code_skeleton, <512B!) function
    #    embedded inside a 16 KB unrelated file, even after renaming + injecting inline comments!
    small_eval_fn = (
        b"pub fn secret_logic(xs: [u64], lim: u64, scale: u64) -> u64 {\n"
        b"    let acc: u64 = 0\n"
        b"    let bonus: u64 = lim * 3 + 11\n"
        b"    let mask: u64 = (scale << 2) | 0x55\n"
        b"    for v in xs {\n"
        b"        if v > lim && (v & 3) == 1 {\n"
        b"            acc += (v * scale + bonus) ^ mask\n"
        b"        }\n"
        b"    }\n"
        b"    acc\n"
        b"}\n"
    )
    fw2 = LeakFirewall(min_code_run=128)
    fw2.index_document(
        b"\n".join(
            f"pub fn filler_prot_{k}(a: u64) -> u64 {{ a + {k * 19 + 7} }}".encode()
            for k in range(120)
        )
        + b"\n"
        + small_eval_fn,
        "test_big_file",
    )
    fw2.add_banned_symbols(["banned_generic_fn", "BannedStruct"])

    disguised_fn = (
        b"pub fn renamed_copy(xs: [u64], lim: u64, scale: u64) -> u64 {\n"
        b"    // injected comment 1\n"
        b"    let   acc : u64 = 0\n"
        b"    let bonus: u64 = lim * 3 + 11\n"
        b"    let mask: u64 = (scale << 2) | 0x55\n"
        b"    /* injected block comment */ for v in xs {\n"
        b"        if v > lim && (v & 3) == 1 {\n"
        b"            // injected comment 2\n"
        b"            acc += (v * scale + bonus) ^ mask\n"
        b"        }\n"
        b"    }\n"
        b"    acc\n"
        b"}\n"
    )
    big_unrelated_prefix = b"\n".join(
        f"pub fn clean_mod_{k}(z: u64) -> u64 {{ (z ^ {k * 31 + 11}) + {k} }}".encode()
        for k in range(250)
    )
    embedded_cand = big_unrelated_prefix + b"\n" + disguised_fn
    assert len(embedded_cand) > 14000
    r_emb = fw2.check(embedded_cand, check_symbols=False)
    assert r_emb is not None and r_emb.startswith("eval_code_run128"), f"Expected run128 catch, got {r_emb}"

    # 4. Generics-aware and private-fn symbol guard
    assert fw2.check(b"namespace s\npub fn banned_generic_fn<T>(xs: [T]) -> u64 { 0 }\n") == "eval_symbol:banned_generic_fn"
    assert fw2.check(b"namespace s\nfn banned_generic_fn(x: u64) -> u64 { x }\n") == "eval_symbol:banned_generic_fn"
    assert fw2.check(b"namespace s\npub struct BannedStruct<T> { pub a: T }\n") == "eval_symbol:BannedStruct"

    # 5. Clean unrelated module passes with zero false positives
    assert fw2.is_clean(b"namespace clean\n" + big_unrelated_prefix)
    print("[leak_guard] selftest ok (256/256 phase alignments, sub-512B comment-disguised fn in 16KB file, generics symbol guard, 0 false positives)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit NUL-delimited Blood `.bin` files for evaluation leakage.")
    ap.add_argument("--selftest", action="store_true", help="Run deterministic unit tests and exit")
    ap.add_argument("--data-dir", type=Path, default=eg.MICRO / "data")
    ap.add_argument("--min-run", type=int, default=128)
    ap.add_argument("--no-zpd", action="store_true")
    ap.add_argument("targets", nargs="*", type=Path, help="NUL-delimited `.bin` files to audit")
    args = ap.parse_args()

    if args.selftest or not args.targets:
        run_selftest()
        if not args.targets:
            return

    fw = LeakFirewall.from_standard_guards(
        args.data_dir,
        include_zpd=not args.no_zpd,
        min_code_run=args.min_run,
        auto_export_eval=True,
    )
    print(
        f"[leak_guard] Indexed {fw.num_protected_docs} protected docs "
        f"& {len(fw.banned_symbols)} protected symbols (min_code_run={fw.min_code_run}B)"
    )
    total_leaks = 0
    for t in args.targets:
        raw = t.read_bytes()
        docs = [d for d in raw.split(b"\0") if d]
        reasons: Dict[str, int] = {}
        for d in docs:
            r = fw.check(d)
            if r is not None:
                key = r.split(":", 1)[0]
                reasons[key] = reasons.get(key, 0) + 1
                total_leaks += 1
        print(f"  {str(t):40s}: docs={len(docs):7d}  leaks={sum(reasons.values()):5d}  breakdown={reasons}")
    if total_leaks > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
