#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export TMPDIR="$PWD/build"
m="$PWD/../../microllm"
kr=/media/joseph/LinuxD/Projects/Repos/krampus/on.cpp
args=(-O3 -Ibuild -Iexperiments -I"$m/src" -I"$m/v8" -I"$m/runs/v6/build")
# These hosts resolve CUDA .so entry points with dlopen. FTLC builds only static binaries.
for name in "$@"; do
  file=$name
  extra=()
  if [[ $name = full ]]; then file=inference; extra=(-DV8_CTX8K); fi
  ftlc-plugins "${args[@]}" "${extra[@]}" "experiments/$file.c" "$kr" -o "build/$name.krampus" >"data/raw/$name.krampus.log" 2>&1 || { head -n 12 "data/raw/$name.krampus.log"; exit 1; }
  gcc -std=gnu11 "${args[@]}" "${extra[@]}" -Wall -Wno-unused-function -Wno-unused-variable -march=native "experiments/$file.c" -o "build/$name.new" -ldl -lm -lpthread
  mv "build/$name.new" "build/$name"
done
