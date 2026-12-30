#!/usr/bin/env bash
# Benchmark on an otherwise idle GPU. Reuse generation when input digests match.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
d=runs/loop/live
mkdir -p "$d"
exec 7>runs/loop/capture.lock
flock 7
b=runs/loop/build/live
make -f loop/Makefile "$b"
sha256sum -c --quiet daughter/inputs.sha256 daughter/observations.sha256
head -1 written/index.sha256|sha256sum --check --quiet
tmp=$(mktemp -d "$d/.live.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
run() {
    local mode=$1 k=$2 f=$d/$3
    local -a args=()
    if [[ $mode == swap ]];then args=("$tmp");fi
    sign() {
        sha256sum "$b" loop/local.cu src/kernels.ptx src/stream_kernels.ptx daughter/inputs.sha256 \
            "runs/loop/models/joint.m3.$k.bin" "runs/written/models/m3.$k.full.bin" \
            "runs/daughter/models/m3.spinor.$k.bin" runs/daughter/test/prompts.bin \
            written/index.sha256 "$f"
    }
    if [[ $mode != bench && -s $f && -s $f.sha256 ]] && sign >"$tmp/check" && cmp -s "$tmp/check" "$f.sha256";then
        echo "verified $f"; return
    fi
    "$b" "$mode" "$k" "${args[@]}" >"$tmp/result" 2>"$f.log"
    mv "$tmp/result" "$f"
    sign >"$tmp/sign";mv "$tmp/sign" "$f.sha256"
    tail -1 "$f.log"
}
case ${1:-all} in
bench) run bench 42 fast.csv;;
generate) run swap 42 swap.csv; for k in 42 43 44;do run suite "$k" "joint.$k.bin";done;run complete 42 completion.csv;;
all) run bench 42 fast.csv;run swap 42 swap.csv;for k in 42 43 44;do run suite "$k" "joint.$k.bin";done;run complete 42 completion.csv;;
*) exit 2;;
esac
