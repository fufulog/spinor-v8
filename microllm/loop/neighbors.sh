#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
: "${OMP_NUM_THREADS:=6}"
export OMP_NUM_THREADS
out=runs/loop
mkdir -p "$out"/{cache,logs}
exec 8>"$out/neighbors.lock"
flock 8
tmp=$(mktemp -d "$out/cache/.neighbors.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
bin=$out/build/field_cache
make -f loop/Makefile "$bin"
for a in ${PARENTS:-m3 v5};do
    [[ $a == m3 || $a == v5 ]]
    for s in "$@";do
        case "$s" in train|val|test) ;; *) exit 2;; esac
        stamp=$out/cache/phase.$a.$s.sha256
        sha256sum -c --quiet "$stamp"
        f=$out/cache/field.$a.$s
        sign() { sha256sum "$bin" "$stamp" "data/blood_$s.bin" "$f.bin"; }
        if [[ -s $f.sha256 && -s $f.bin ]] && sign >"$tmp/check" && cmp -s "$tmp/check" "$f.sha256";then
            echo "verified $f"
            continue
        fi
        "$bin" "$a" "$s" "$tmp/query" 2>&1 |tee "$tmp/log"
        mv "$tmp/query" "$f.bin"
        mv "$tmp/log" "$out/logs/$a.field.$s"
        sign >"$tmp/sign"
        mv "$tmp/sign" "$f.sha256"
    done
done
