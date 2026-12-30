#!/usr/bin/env bash
# Recreate private copies of kernels and input batches. This script never launches CUDA.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build data/raw
export TMPDIR="$PWD/build" PYTHONDONTWRITEBYTECODE=1
manifest="$PWD/data"
(cd ../.. && sha256sum --check --quiet "$manifest/inputs.sha256" "$manifest/alternate.sha256")
python3 -B scripts/prepare.py
python3 -B scripts/targets.py
python3 -B scripts/variants.py
python3 -B scripts/vector_live.py
python3 -B scripts/make_micro.py
sha256sum --check --quiet data/generated.sha256
m="$PWD/../../microllm"
kr=/media/joseph/LinuxD/Projects/Repos/krampus/on.cpp
for tool in codec overlap layout; do
    ftlc -O3 -I"$m/v8" "experiments/$tool.c" -o "build/$tool" -lm
    ftlc-plugins -O3 -I"$m/v8" "experiments/$tool.c" "$kr" -o "build/$tool.krampus" -lm >"data/raw/$tool.krampus.log" 2>&1
done
ftlc -O3 "$m/v8/test_bc5_spinor_codec.c" -o build/codec_original -lm
bash scripts/compile.sh inference full micro >data/raw/compile.log 2>&1
printf 'Generated kernel and input hashes match. Hosts built. Check data/raw/*krampus.log for diagnostics.\n'
