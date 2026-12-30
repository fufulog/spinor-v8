#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../build"
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
exe="$PWD/codec_original"
(cd ../../../microllm && "$exe") >../data/raw/codec_original.log
./codec >../data/raw/codec.log
./overlap >../data/raw/overlap.csv
python3 -B ../scripts/identifier_audit.py
python3 -B ../scripts/layout.py
