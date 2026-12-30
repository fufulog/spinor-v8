#!/usr/bin/env bash
# The same model, frozen inputs and schedule are reused across matching trials.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-5}
out=runs/loop
mkdir -p "$out"/{results,models,logs}
exec 8>"$out/score.lock"
flock 8
tmp=$(mktemp -d "$out/.trial.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
bin=$out/build/score
make -f loop/Makefile "$bin"
unset LOOP_PATH_OUT
sha256sum -c --quiet "$out/lock.sha256"
# Raw cache digests are checked by the producers before calling this script.
trial() {
    local a=$1 s=$2 k=$3 tag=$4 dep=$5 mask=$6 rep=$7
    local lr=${8:-.0005} fixed=${9:-0} model=${10:-$tag} trained=${11:-$dep}
    local csv=$out/results/$tag.$a.$s.$k.csv w=$out/models/$model.$a.$k.bin
    local epoch=0
    local -a deps=("$bin" "$out/cache/$a.$s.$k.sha256" "$out/cache/query.$s.$dep.b2" "$out/lock.sha256")
    if ((mask>4095)); then deps+=("$out/cache/field.$a.$s.sha256");fi
    if [[ $s == train ]];then lr=.00075;epoch=3;fi
    if [[ $model == fixed ]];then w=-;else deps+=("$w");fi
    sign() {
        printf '%s\n' "$a $s $k $dep $mask $rep $lr $epoch $fixed $trained"
        sha256sum "${deps[@]}" "$csv"
    }
    local work=$tmp/$tag.$a.$s.$k
    if [[ -s $csv.sha256 && -s $csv && ( $w == - || -s $w ) ]] &&
        sign >"$work.sig" && cmp -s "$work.sig" "$csv.sha256";then
        echo "verified $csv";return
    fi
    local -a tail=()
    if [[ $dep != "$trained" ]];then tail=("$trained" "$rep");fi
    local dst=$w
    if [[ $s == train ]];then dst=$work.bin;fi
    "$bin" "$a" "$s" "$k" "$dep" "$mask" "$lr" "$epoch" "$fixed" "$dst" "$work.csv" "$rep" "${tail[@]}"
    if [[ $s == train ]];then mv "$work.bin" "$w";fi
    mv "$work.csv" "$csv"
    sign >"$work.sig";mv "$work.sig" "$csv.sha256"
}
batch() {
    local failed=0 id
    for id in "$@";do wait "$id" || failed=1;done
    if ((failed));then echo 'trials failed' >&2;exit 1;fi
}
fit() {
    local a k
    for a in m3 v5;do
        pids=()
        for k in 42 43 44;do trial "$a" train "$k" joint 32 16383 2 & pids+=("$!");done
        batch "${pids[@]}"
    done
}
main_eval() {
    local s a k
    for s in "$@";do
        for a in m3 v5;do
            for k in 42 43 44;do trial "$a" "$s" "$k" joint 32 16383 2;done
        done
    done
}
controls() {
    local tag dep mask rep
    local -a list=('calibration 32 0 0' 'lookup 0 4095 0' 'text 32 4095 0'
        'info 32 12287 0' 'phase 32 12288 2' 'unsharp 32 16383 0'
        'no_transfer 32 15359 2' 'short 3 4095 0')
    if [[ $1 == train ]];then
        pids=()
        for row in "${list[@]}";do
            read -r tag dep mask rep <<<"$row"
            trial m3 train 42 "$tag" "$dep" "$mask" "$rep" & pids+=("$!")
            if ((${#pids[@]}==3)); then batch "${pids[@]}";pids=();fi
        done
        batch "${pids[@]}"
    else
        for row in "${list[@]}";do
            read -r tag dep mask rep <<<"$row"
            if [[ $tag != short ]];then trial m3 "$1" 42 "$tag" "$dep" "$mask" "$rep";fi
        done
        for dep in 3 4 8 32;do trial m3 "$1" 42 "frozen$dep" "$dep" 4095 0 0 0 short 3;done
        trial m3 "$1" 42 fixed 32 4095 0 0 .025 fixed
    fi
}
case ${1:-all} in
    fit) fit; controls train ;;
    val) main_eval val ;;
    test) main_eval test; controls test ;;
    all) fit; controls train; main_eval val test; controls test ;;
    *) exit 2;;
esac
