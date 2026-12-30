#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
: "${OMP_NUM_THREADS:=6}"
export OMP_NUM_THREADS
out=runs/loop
mkdir -p "$out/cache" "$out/checks"
exec 9>"$out/prior.lock"
flock 9
tmp=$(mktemp -d "$out/cache/.prior.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
bin=$out/build/prior
make -f loop/Makefile "$bin"
sha256sum --check --quiet daughter/inputs.sha256
# The later live client added one build rule. Confirm the previous snapshot
# without changing any old manifests or suppressing failed measurements.
awk '!/  written\/Makefile$/' runs/written/final.sha256 | sha256sum --check --quiet
sed '/^$(build)\/live_written:/,/^\.PHONY: check/{ /^\.PHONY: check/!d; }' written/Makefile >"$tmp/oldmake"
awk -v file="$tmp/oldmake" '$2=="written/Makefile"{print $1"  "file}' runs/written/final.sha256 |sha256sum --check --quiet
for s in "$@";do
    case "$s" in train|val|test) ;; *) exit 2;; esac
    for a in ${PARENTS:-m3 v5};do
        [[ $a == m3 || $a == v5 ]]
        for k in ${SEEDS:-42 43 44};do
            [[ $k =~ ^4[234]$ ]]
            stamp="runs/written/trace/$a.$s.$k.sha256"
            sha256sum --check --quiet "$stamp"
            f=$out/cache/$a.$s.$k
            sign() {
                sha256sum "$bin" "$stamp" "runs/written/models/$a.$k.full.bin" written/index.sha256 "$f.bin"
                if [[ $s != train ]]; then sha256sum "runs/written/$s/$a.$k.full.csv";fi
            }
            if [[ -s $f.sha256 && -s $f.bin ]] && sign >"$tmp/check" && cmp -s "$tmp/check" "$f.sha256";then
                echo "verified $f"
                continue
            fi
            "$bin" "$a" "$s" "$k" "$tmp/path.bin"
            mv "$tmp/path.bin" "$f.bin"
            sign >"$tmp/check"
            mv "$tmp/check" "$f.sha256"
        done
    done
done
