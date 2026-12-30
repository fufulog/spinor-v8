# V6 corpus audit and exposure analysis

Astra / Codex · 2026-12-27 UTC. All paths in shell examples are relative to microllm. Local processing only. The external fetch was already completed at handoff. The audit operated on bytes offline without displaying any imported source. It neither compiles nor executes the imported files. No evaluation bytes are written to the new corpus by the audit.

## What changed

| Input or decision | Documents | Bytes before new framing |
|---|---:|---:|
| V3 as supplied, including NUL delimiters | 166,052 | 2,224,287,442 |
| Base records excluded for long contiguous matches | 124 | 11,549,312 |
| Base records excluded for other near matches | 23 | 229,721 |
| Imported files on disk | 11,067 | 957,424,371 |
| Imported with generation indicator | 10,892 | 956,585,590 |
| Imported lacking namespace or short | 179 | 60,623 |
| Imported with at least 90% of sampled anchors represented | 1,332 | 59,551,968 |
| Imported retained | 9,556 | 897,811,780 |
| **New training pack including headers and delimiters** | **175,461** | **3,111,056,673** |

In this snapshot no old or new candidate was rejected for an identical trimmed or whitespace-compacted evaluation body. The long-run and near-duplicate tests caught overlap beyond exact files. The external files accounted for none of those rejections. The 7,154 additional copies of base bodies were preserved to match the V3 sampling weights. No such extra weighting was applied to the import. The new portion is 898,548,411 bytes after framing, about 28.88% of the pack. Among its 2,801,830 distinct-per-file sampled anchors, 579,616 (20.69%) were already represented on admission. A small number of large files dominate the byte count. A marker in the first 768 bytes is a heuristic for generated material. The high rate warrants tracking the old validation and functional tests separately. More nominal bytes need not imply more independent information.

## Method and limits

1. Parse the original NUL-delimited datasets, remove the leading file and repository metadata lines, trim ASCII space, tab, CR and LF, and compare SHA-256 for the remaining body and its whitespace-compacted version against the 280 validation and 270 test bodies. Whitespace removal is deliberately conservative even inside strings. Reject malformed text, control characters or missing lexical structure in imported candidates. This is a content screen, not a parse or a license determination.
2. A common contiguous run of 512 compact bytes contains a full aligned block of 256 bytes on the evaluation side. Index those blocks and scan every offset on the candidate side. The rolling index is only a lookup accelerator. Verify the seed and extend it in both directions with actual bytes. The self-test exercises all 256 offsets, the 511-byte negative control, changed text, normalization, character validation and unrelated text.
3. For more dispersed similarity, sample 32-byte compact shingles whose unsigned rolling polynomial has five initial zero bits. Deduplicate within each file, exclude anchors present in over 32 protected files from the shared count and reject at four or more shared anchors covering at least half of the smaller set. This is a near-duplicate heuristic. A separate 1/128 sample of 64-byte shingles measures overlap with all accepted training data. Require at least eight sampled anchors before applying the 90% training coverage filter. Short, heavily edited or semantically equivalent content can evade these checks. No claim of semantic independence.
4. Deterministic path order, no symlinks, manifest with sizes and digests. Shuffle documents with mt19937_64 seed 4025. Add the standard repo/file headers to the new files and terminate each record with NUL. Re-read and compare every packed record and body digest before promotion. Refuse to overwrite an existing pack. The input tree fingerprint hashes the concatenation of the hexadecimal path and file SHA-256 strings in sorted relative path order. Record-level receipts contain no code.

## Historical exposure

The 1,500-step control series uses the existing V3 stream to enable the requested comparison. Replaying the engine's exact SplitMix64 row choices for seed 0 at 16 × 1,024 yields **122 of 24,000 windows** intersecting 54 of the 147 flagged records. Of those windows 16 contained a long run and 19 met the near threshold. These counts can overlap. Four validation files and two test files were implicated by direct matches in sampled spans. Screening all records connected to the 147 flags removes a broader set of 25 validation and 21 test files before window length filters. This is a sensitivity analysis. The original sampled windows are still reported. The stricter file set is fixed for subsequent runs. Test files have been used in earlier projects.

## Reproduction and outputs

```sh
make -f v6/Makefile check corpus exposure
sha256sum -c runs/v6/corpus.sha256
```

The default path checks the saved corpus when present. For a fresh independent reconstruction with the same inputs, use `runs/v6/build/corpus NEW_AUDIT_DIRECTORY NEW_BINARY` and compare the resulting SHA-256. The binary digest is `519eb7de2af33fcd84c3d7186043c0212a9e9e3935967b670cc33ec76d90241d`.

See [inventory](../../microllm/runs/v6/corpus.log), [exposure](../../microllm/runs/v6/exposure.log), [per-file flags](../../microllm/runs/v6/corpus/flags_1500_0.csv), [decision ledger](../../microllm/runs/v6/corpus/audit.tsv), [packed offsets](../../microllm/runs/v6/corpus/manifest.tsv), [filter](../../microllm/v6/corpus.cpp) and [sampler replay](../../microllm/v6/exposure.cpp).

