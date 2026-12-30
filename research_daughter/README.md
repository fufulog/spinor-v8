# `research-daughter` (`rd`) — Exact Suffix-Class & TransCopy Memory CLI

Pure C11 static CLI compiled with `ftlc` (`ftlc -O3 -o research_daughter/rd research_daughter/rd.c -lm`), applying our exact reversed-text FM-index suffix-class collapse (`Paper I`) and 1-bit BMA `TransCopy` edit-bridging/transduction (`Paper II`) to this entire research repository (`617+` files, `4,172+` sections, `6.31 MB`, built in `<0.6 s`).

## Quick Commands (run from repo root)
- `./research_daughter/rd build` — rebuild `research_daughter/repo.rdidx` (~590 ms).
- `./research_daughter/rd ask "<query>" [--top 8] [--carry] [--type md|evidence|paper|code|script] [--lines 4]` — sub-2 ms exact suffix-class + Shannon self-information retrieval with file:line + section provenance (`--carry` carries sticky-document posterior across agent turns).
- `./research_daughter/rd audit <FILE | --text "..."> [--top 8]` — self-excluded byte-level surprise & duplication GPS (`exact` vs 1-bit BMA `transcopy` BPB, highlighting novel/drift lines and verbatim provenance).
- `./research_daughter/rd related <FILE> [--top 8]` — exact self-excluded cross-compression coupling graph.
- `./research_daughter/rd complete "<prefix>" [--len 128] [--branches 5]` — exact suffix-class continuation with Theorem 5 Min-KL periodic-exit safeguard and provenance.
- `./research_daughter/rd remember <substring>` / `rd status` / `rd forget` — inspect or update persistent sticky-document session carry (`research_daughter/.rd_session`).
- `./research_daughter/rd selftest` — exhaustive SA-IS + LF provenance + filter normalization + Min-KL projection verification.
