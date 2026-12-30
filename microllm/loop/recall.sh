#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
: "${OMP_NUM_THREADS:=6}"
export OMP_NUM_THREADS
out=runs/loop
mkdir -p "$out/cache"
exec 8>"$out/recall.lock"
flock 8
tmp=$(mktemp -d "$out/cache/.query.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
bin=$out/build/recall
make -f loop/Makefile "$bin"
for s in "$@";do
    case "$s" in train|val|test) ;; *) exit 2;; esac
    for steps in ${STEPS:-24};do
        [[ $steps =~ ^[0-9]{1,2}$ ]]
        f=$out/cache/query.$s.$steps
        sign() {
            printf 'steps %s\n' "$steps"
            b2sum -l 256 "$bin" "data/blood_$s.bin" "runs/daughter/paths/m3.$s.bin" "$f.bin"
        }
        if [[ -s $f.b2 && -s $f.bin ]] && sign >"$tmp/check" && cmp -s "$tmp/check" "$f.b2";then
            echo "verified $f"
            continue
        fi
        "$bin" "$s" "$steps" "$tmp/query"
        mv "$tmp/query" "$f.bin"
        sign >"$tmp/sign"
        mv "$tmp/sign" "$f.b2"
    done
done
