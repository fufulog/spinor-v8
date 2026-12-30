# Blood `v6` Corpus Harvester & Multi-Layer Leak Firewall (`GuardV6`)

`corpus_v6` and `leak_guard.py` replace the single-resolution `v5` corpus filter and ad-hoc pack-builder shingle checks with a deterministic, shift-invariant, 10-suite leak firewall for fresh `blood 0.0.26+` pretraining, mid-training, and `8K` SFT packs.

> **Historical reproducibility preserved:** `v6/corpus.cpp`, `v8/build_v8_p1_packs.py`, and `v8/probe_8k_retrieval.py` are intentionally left untouched so every SHA-256 manifest in `runs/v6/corpus.sha256`, `runs/v8/inputs.sha256`, and `paper/tmu_spinor_kv/data/inputs.sha256` continues to verify bit-for-bit.

---

## 1. Five Audited Leak & Hygiene Defects Fixed by `v6`

| # | Upstream Component | Verified Defect | `v6` Fix |
|---|---|---|---|
| **1** | `v8/build_v8_long8k_pack.py`, `v8/build_v8_midtrain_pack.py` | **Stride phase-alignment blindness:** `long8k` indexed 128 B slices of `val`/`test` at `step=256` and probed candidates at `step=512`, missing **255/256 (`99.61%`)** byte offsets of a verbatim 12 KB copy. `midtrain` used `step=64` vs `step=32` ($\gcd=32$), missing **31/32 (`96.88%`)** offsets of a 900 B function. | Pigeonhole-exact non-overlapping `K=64` seeds (+ tail seed) over comment-stripped `code_skeleton`, probed at **stride 1** (`0/256` alignment misses). |
| **2** | `v6/corpus.cpp` (`Guard::long_run`, `compact`) | **Sub-512 B function & comment blindness:** `long_run` required `>= 512` non-whitespace bytes (or `>= 50%` whole-file overlap) and left `//` / `/* */` comments intact—allowing `14` leaked 128 B `blood_test.bin` blocks into `blood_train_v5.bin` (`paper/tmu_spinor_kv/data/overlap.csv`). | String/char-escape-aware comment stripper (`code_skeleton`) + `min_code_run = 128` (`K=64`) + `(k=24, w=16)` shift-invariant winnowing containment (`>= 0.50`). |
| **3** | `v6/corpus.cpp` (`runs/v6/corpus.log`) | **Unfiltered `898 MB` auto-generated boilerplate flood:** `v6/corpus.cpp` detected `"generated" \| "generator" \| "do not edit"` on `10,892 / 11,067` files (`956.6 / 957.4 MB`, `99.91%`) of `alchemy-run/distilled#4025`, incremented a log counter, and still packed `897.8 MB` (`28.9%` of `blood_train_v5.bin`). | Enforced `--generated drop\|cap\|keep` gate (default `drop`), plus density gates for repetitive numeric tables and large C-FFI binding dumps (`--max-ffi-bytes`). |
| **4** | `v6/corpus.cpp`, `midtrain`, `p1v2/v3/v4` | **Unindexed eval suites & generics-blind SFT checks:** `corpus.cpp` indexed `val`/`test` only (0 coding benchmarks); `midtrain` missed generic `pub fn foo<T>(` and half of the 18-task names; `p1v3`/`p1v4` checked only a 20-word `FORBIDDEN` list on `graph_eps` while skipping `packed_eps` and `short_eps`. | `export_eval_guards.py` exports **548 unique protected docs (`332.1 KB`) & 505 symbols** across all **10 benchmark suites**; generics/visibility-aware lexer checks 100% of episodes across every pack. |
| **5** | `v8/engine_v8.c` | **Hardcoded `/home/joseph/...` & `v5` replay crash:** `base_dir` crashed before parsing `argv` on other machines, lacked `--dataset blood_v6`, and hardcoded `blood_train_v5.bin` when `use_prim_mix` (`blood_coder_v3`) ran. | Portable `--micro-dir` / `SPINOR_MICRO_DIR` / CWD resolution, `--dataset blood_v6` (with `fw_val.bin` -> `blood_val.bin` fallback), and `--replay-bin` (preferring `v6` over `v5`). |

---

## 2. Guard Architecture (`corpus_v6.cpp` & `leak_guard.py`)

Both the zero-dependency C++17 `mmap` engine (`v8/corpus_v6.cpp`, embedded RFC 6234 SHA-256, no OpenSSL `-lcrypto` required) and the stdlib Python 3.9+ pack firewall (`v8/leak_guard.py`) implement the same 4-layer rejection cascade:

1. **Multi-View Whole-Body SHA-256 (`eval_sha`, `eval_compact_sha`, `eval_code_sha`):** Strips any leading `// file:` / `// repo:` headers and hashes raw trimmed UTF-8, whitespace-compacted bytes, and string-literal-preserving comment-stripped `code_skeleton` bytes.
2. **Pigeonhole-Exact Stride-1 Code Substring (`eval_code_run128`):** Indexes non-overlapping `64`-byte seeds plus the tail `64`-byte seed of every protected `code_skeleton` and scans candidate skeletons at **stride 1**, guaranteeing 100% detection of any `>= 128`-byte comment-free code match regardless of byte offset, surrounding module size, whitespace reformatting, or injected comments.
3. **Shift-Invariant Winnowing Containment (`eval_containment`):** Computes Schleimer-Wilkerson-Aiken `(k=24, w=16)` rolling-hash minima over `code_skeleton` and rejects any candidate covering `>= 50%` (minimum 6 hits) of a protected benchmark item's fingerprints, even when interleaved or lightly refactored inside a 40 KB file.
4. **10-Suite Generics-Aware Declaration Lexer (`eval_symbol`):** Extracts top-level and `pub`/`priv` `fn name<T>(`, `struct Name<T>`, `enum Name<T>`, and `trait Name<T>` declarations and blocks all **505** protected identifiers exported from `Rich-12`, `Suite-16`, `Eve-31`, `Eve-Old88`, `Eve-Hard32`, `8K-Live Probes` (stripped of generic filler helpers), `Contrastive-10`, `V11-SpecGround`, `18-Task`, and `Fresh-ZPD-240`.

In addition, `harvest_blood_v6.py` enforces a fork self-contamination denylist (`*spinor-v8*` and benchmark sentinel file scan), a `>= 60%` Blood byte-purity filter, and `corpus_v6`'s 90% 64-byte winnowed near-dedup across training documents.

---

## 3. Quickstart & Reproduction Commands

All commands below run from `microllm/`:

### A. Run All 8 Offline Adversarial Selftests (< 5s, zero external deps)
```bash
cd microllm
make -f v8/Makefile check-corpus-v6
```

### B. Export 10-Suite Benchmark Guards & Audit Existing `v5` or `v6` Corpus
```bash
python3 v8/export_eval_guards.py
./runs/v8/build/corpus_v6 audit \
  --val data/blood_val.bin \
  --test data/blood_test.bin \
  --eval-guard data/blood_eval_guard.bin \
  --eval-symbols data/blood_eval_symbols.txt \
  --corpus data/blood_train_v5.bin \
  --report runs/v8/audit_v5.csv
```

### C. Harvest Fresh `blood 0.0.26+` Pretraining Corpus (`data/blood_train_v6.bin`)
- **With locked `v0.1` `blood_val.bin` & `blood_test.bin` present (apples-to-apples BPB against `v5`/V8):**
  ```bash
  python3 v8/harvest_blood_v6.py --include-zpd
  ```
- **Clean contributor clone without pre-existing `data/blood_val.bin` / `blood_test.bin`:**
  ```bash
  python3 v8/harvest_blood_v6.py --bootstrap-splits --include-zpd
  ```

### D. Rebuild Leak-Audited V8 Mid-Training, `long8k`, and `P1` SFT Packs
```bash
python3 v8/build_v8_midtrain_pack.py
python3 v8/build_v8_long8k_pack.py
python3 v8/build_v8_p1v2_packs.py
python3 v8/build_v8_p1v3_packs.py
python3 v8/build_v8_p1v4_packs.py
```

### E. Pretrain & SFT-Replay in `engine_v8`
```bash
# Stage 1 / Stage 2 pretraining on blood_train_v6.bin:
./runs/v8/build/engine_v8 bench --arm v8_12l --big --fp16 \
  --dataset blood_v6 --seq 4096 --batch 4 --grad-accum 8 --opt muon --sched wsd

# Stage 3 SFT / replay (auto-prefers data/blood_train_v6.bin, or override explicitly):
./runs/v8/build/engine_v8 bench --arm v8_12l --big --fp16 \
  --dataset blood_coder_v3 --train-bin data/blood_v8_p1v4_joint8k.bin \
  --replay-bin data/blood_train_v6.bin
```
