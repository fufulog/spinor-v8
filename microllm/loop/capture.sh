#!/usr/bin/env bash
# Extract frozen phase keys only on cache misses. No training.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
out=runs/loop
mkdir -p "$out"/{cache,logs}
exec 7>"$out/capture.lock"
flock 7
tmp=$(mktemp -d "$out/cache/.spin.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
sha256sum --check --quiet daughter/inputs.sha256
for a in ${PARENTS:-m3 v5};do
    [[ $a == m3 || $a == v5 ]]
    bin=$out/build/phase_$a
    make -f loop/Makefile "$bin"
    kernel=src/kernels.ptx
    if [[ $a == v5 ]];then kernel=src/kernels_v2.ptx;fi
    for s in "$@";do
        case "$s" in train|val|test) ;; *) exit 2;; esac
        path=runs/daughter/paths/$a.$s.bin
        grep -F "  $path" daughter/paths.sha256 | sha256sum --check --quiet
        f=$out/cache/phase.$a.$s
        sign() { sha256sum "$bin" "$kernel" daughter/inputs.sha256 "$path" "$f.bin"; }
        if [[ -s $f.sha256 && -s $f.bin ]] && sign >"$tmp/check" && cmp -s "$tmp/check" "$f.sha256"; then
            echo "verified $f"
            continue
        fi
        "$bin" "$s" "$tmp/phase" 2>&1 | tee "$tmp/log"
        mv "$tmp/phase" "$f.bin"
        mv "$tmp/log" "$out/logs/$a.phase.$s"
        sign >"$tmp/sign"
        mv "$tmp/sign" "$f.sha256"
    done
done
