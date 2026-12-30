#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
out=runs/written
bin=$out/build/trace
mkdir -p "$out/trace"
exec 8>"$out/trace.lock"
flock 8
tmp=$(mktemp -d "$out/trace/.tmp.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
sha256sum --check --quiet daughter/inputs.sha256
for split in "$@"; do
    case "$split" in train|val|test) ;; *) exit 2;; esac
    for parent in m3 v5; do
        path="runs/daughter/paths/$parent.$split.bin"
        grep -F "  $path" daughter/paths.sha256 | sha256sum --check --quiet
        for seed in ${SEEDS:-42 43 44};do
            [[ "$seed" =~ ^4[234]$ ]]
            f=$out/trace/$parent.$split.$seed
            inputs=("$bin" "$path" "runs/daughter/models/$parent.spinor.$seed.bin" "data/blood_$split.bin")
            if [[ $split != train ]]; then inputs+=("runs/daughter/$split/$parent.spinor.$seed.csv");fi
            signature() { sha256sum "${inputs[@]}" "$f.bin"; }
            if [[ -s $f.sha256 && -s $f.bin ]] && signature > "$tmp/hash" && cmp -s "$tmp/hash" "$f.sha256"; then
                echo "$f verified"
                continue
            fi
            "$bin" "$parent" "$split" "$seed" "$tmp/paths"
            mv "$tmp/paths" "$f.bin"
            signature > "$tmp/hash"
            mv "$tmp/hash" "$f.sha256"
        done
    done
done
