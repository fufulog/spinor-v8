#!/usr/bin/env bash
# Reuse the exact archived models, score function and immutable fit cutoff.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-5}
out=runs/loop/experts
mkdir -p "$out"
exec 8>"$out/.lock"
flock 8
tmp=$(mktemp -d "$out/.tmp.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
b=runs/loop/build/domains
score=runs/written/build/score
make -f loop/Makefile "$b"
make -f written/Makefile "$score"
sha256sum -c --quiet daughter/inputs.sha256 daughter/paths.sha256
head -1 written/index.sha256 |sha256sum -c --quiet
if [[ ! -s $out/domain.sha256 ]] || ! sha256sum -c --quiet "$out/domain.sha256";then
    "$b" build "$tmp"
    mv "$tmp"/*.bin "$out/"
    sha256sum "$b" "$out"/{compiler,pkg,std,other}.bin >"$out/domain.sha256"
fi
hints() {
    local a=$1 s=$2 file=$out/$1.$2
    if [[ ! -s $file.sha256 ]] || ! sha256sum -c --quiet "$file.sha256";then
        "$b" "$a" "$out" "$s" "$tmp/hints"
        mv "$tmp/hints" "$file.bin"
        sha256sum "$out/domain.sha256" "$file.bin" >"$file.sha256"
    fi
}
run() {
    local s=$1 arm=$2 a=$3 w=$4 rate=.002 dst=$4 csv=$out/$2.$3.$1.csv
    local cache=$out/$a.$s
    if [[ $s == train ]];then dst=$tmp/readout;rate=.003;fi
    sha256sum -c --quiet "runs/written/trace/m3.$s.42.sha256"
    sign() { sha256sum "$score" "$cache.sha256" "runs/written/trace/m3.$s.42.sha256" "$w" "$csv"; }
    if [[ -s $csv.sha256 && -s $csv && -s $w ]] && sign >"$tmp/check" && cmp -s "$tmp/check" "$csv.sha256";then
        echo "verified $csv";return
    fi
    "$score" m3 "$s" 42 255 "$rate" "$dst" "$tmp/file.csv" "$cache.bin"
    if [[ $s == train ]];then mv "$dst" "$w";fi
    mv "$tmp/file.csv" "$csv"
    sign >"$tmp/sign";mv "$tmp/sign" "$csv.sha256"
}
hints routed train
run train fitted routed "$out/routed.m3.42.bin"
for s in val test;do
    for a in routed wrong;do
        hints "$a" "$s"
        run "$s" shared "$a" runs/written/models/m3.42.full.bin
        run "$s" fitted "$a" "$out/routed.m3.42.bin"
    done
done
