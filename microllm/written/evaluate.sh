#!/usr/bin/env bash
# Locked held-out evaluation for the written components. Settings were
# chosen on validation seed 42 before any test score was computed:
#   full  = written state + local exact memory + training-source index (flags 255)
#   local = same without the training-source index                     (flags 191)
#   readout fit rate 0.003 over 3 passes (last pass averaged), online rate 0.002.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
out=runs/written
idx=$out/index
bin=$out/build
mkdir -p "$out"/{models,train,val,test,logs}
exec 9>"$out/evaluate.lock"
flock 9
scratch=$(mktemp -d "$out/.trial.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

sha256sum --check --quiet daughter/inputs.sha256
make -f written/Makefile check "$bin/score" "$bin/hints" "$bin/compress" "$bin/trace" > "$out/logs/evaluate-build.log" 2>&1
bash written/traces.sh train val test > "$out/logs/evaluate-traces.log" 2>&1

for name in corpus.bin corpus.train.bin corpus.val.bin corpus.test.bin; do
    if [[ ! -s $idx/$name ]]; then
        case "$name" in
            corpus.bin)
                rm -f "$idx"/corpus.{train,val,test}.bin
                "$bin/compress" "$idx/$name" >> "$out/logs/evaluate.log" 2>&1
                ;;
            corpus.train.bin) "$bin/hints" train "$idx/corpus.bin" "$idx/$name" >> "$out/logs/evaluate.log" 2>&1 ;;
            corpus.val.bin) "$bin/hints" val "$idx/corpus.bin" "$idx/$name" >> "$out/logs/evaluate.log" 2>&1 ;;
            corpus.test.bin) "$bin/hints" test "$idx/corpus.bin" "$idx/$name" >> "$out/logs/evaluate.log" 2>&1 ;;
        esac
    fi
done
sha256sum --check --quiet written/index.sha256

fit_trial() {
    local parent=$1 seed=$2 tag=$3 flags=$4
    local model=$out/models/$parent.$seed.$tag.bin
    local train=$out/train/$parent.$seed.$tag.csv
    local signature=$model.sha256
    fit_signature() {
        printf 'fit %s %s %s %s rate=0.003\n' "$parent" "$seed" "$tag" "$flags"
        sha256sum written/machine.c written/machine.h written/score.c written/corpus.c written/corpus.h \
            "$bin/score" "$idx/corpus.bin" "$idx/corpus.train.bin" "$out/trace/$parent.train.$seed.bin"
    }
    if [[ -s $model && -s $train && -s $signature ]] && fit_signature > "$scratch/sig" &&
        cmp -s "$scratch/sig" "$signature"; then
        return
    fi
    rm -f "$scratch/model" "$scratch/train"
    "$bin/score" "$parent" train "$seed" "$flags" 0.003 "$scratch/model" "$scratch/train" \
        "$idx/corpus.train.bin" >> "$out/logs/evaluate.log" 2>&1
    mv -f "$scratch/model" "$model"
    mv -f "$scratch/train" "$train"
    fit_signature > "$signature"
}

eval_trial() {
    local split=$1 parent=$2 seed=$3 tag=$4 flags=$5
    local model=$out/models/$parent.$seed.$tag.bin
    local csv=$out/$split/$parent.$seed.$tag.csv
    local signature=$csv.sha256
    eval_signature() {
        printf 'eval %s %s %s %s %s rate=0.002\n' "$split" "$parent" "$seed" "$tag" "$flags"
        sha256sum written/machine.c written/machine.h written/score.c written/corpus.c written/corpus.h \
            "$bin/score" "$model" "$idx/corpus.bin" "$idx/corpus.$split.bin" "$out/trace/$parent.$split.$seed.bin"
    }
    if [[ -s $csv && -s $signature ]] && eval_signature > "$scratch/sig" &&
        cmp -s "$scratch/sig" "$signature"; then
        return
    fi
    rm -f "$scratch/out.csv"
    if [[ $tag == full ]]; then
        "$bin/score" "$parent" "$split" "$seed" "$flags" 0.002 "$model" "$scratch/out.csv" \
            "$idx/corpus.$split.bin" >> "$out/logs/evaluate.log" 2>&1
    else
        "$bin/score" "$parent" "$split" "$seed" "$flags" 0.002 "$model" "$scratch/out.csv" \
            >> "$out/logs/evaluate.log" 2>&1
    fi
    mv -f "$scratch/out.csv" "$csv"
    eval_signature > "$signature"
}

for parent in m3 v5; do
    for seed in 42 43 44; do
        fit_trial "$parent" "$seed" full 255
        fit_trial "$parent" "$seed" local 191
        for split in val test; do
            eval_trial "$split" "$parent" "$seed" full 255
            eval_trial "$split" "$parent" "$seed" local 191
        done
    done
done
echo "all held-out written-component outputs verified"
