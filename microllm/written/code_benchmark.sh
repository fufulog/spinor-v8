#!/usr/bin/env bash
# Run from microllm: separate spec-to-code benchmark for written components.
# Protocol: evidence/written/code_benchmark_protocol.md. No BPB outputs change.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
phase=${1:-all}
seed=${2:-42}
if [[ "$seed" == 42 ]]; then
    out=runs/written/code
else
    out=runs/written/code/seed$seed
fi
dst=runs/written
bin=runs/daughter/build
mkdir -p "$out"
scratch=$(mktemp -d "$out/trial.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

generate() {
    local tag flags extra
    if [[ "$seed" != 42 ]]; then
        "$dst/build/live_written" suite runs/daughter/test/prompts.bin \
            --mode daughter --adapter "runs/daughter/models/m3.spinor.$seed.bin" \
            --draws 8 --rate 0.004 \
            > "$scratch/daughter.responses.bin" 2> "$scratch/daughter.gen.log"
        mv "$scratch/daughter.responses.bin" "$out/m3.$seed.daughter.responses.bin"
        mv "$scratch/daughter.gen.log" "$out/m3.$seed.daughter.gen.log"
        echo "generated $out/m3.$seed.daughter.responses.bin"
    fi
    for tag in local full; do
        flags=$tag
        extra=()
        if [[ "$tag" == full ]]; then
            extra=(--index runs/written/index/corpus.bin)
        fi
        "$dst/build/live_written" suite runs/daughter/test/prompts.bin \
            --mode written --weights "$dst/models/m3.$seed.$tag.bin" \
            --flags "$flags" "${extra[@]}" --adapter "runs/daughter/models/m3.spinor.$seed.bin" \
            --draws 8 --rate 0.004 \
            > "$scratch/$tag.responses.bin" 2> "$scratch/$tag.gen.log"
        mv "$scratch/$tag.responses.bin" "$out/m3.$seed.$tag.responses.bin"
        mv "$scratch/$tag.gen.log" "$out/m3.$seed.$tag.gen.log"
        echo "generated $out/m3.$seed.$tag.responses.bin"
    done
}

assemble() {
    local extra=()
    if [[ "$seed" != 42 ]]; then
        extra=("$out/m3.$seed.daughter.responses.bin")
    fi
    python3 written/code_benchmark.py assemble \
        runs/daughter/test/prompts.bin runs/daughter/test/responses.bin \
        "$out/m3.$seed.local.responses.bin" "$out/m3.$seed.full.responses.bin" \
        "$out" "${extra[@]}"
    echo "assembled triads for seed $seed"
}

grade() {
    local tag
    for tag in local full; do
        rm -rf "$scratch/box_$tag"
        mkdir -p "$scratch/box_$tag"
        cp blood_eval/sandbox/package.blood "$scratch/box_$tag/"
        "$bin/spinor_train" daughter-grade "$scratch/box_$tag" "$out/$tag.triad.bin" 8 \
            > "$scratch/$tag.csv" 2> "$scratch/$tag.grade.log"
        mv "$scratch/$tag.csv" "$out/$tag.csv"
        mv "$scratch/$tag.grade.log" "$out/$tag.grade.log"
        echo "graded $out/$tag.csv"
    done
}

structure() {
    local tag
    for tag in local full; do
        "$bin/cases" "$out/$tag.triad.bin" 8 "$out/$tag.prefixes.tsv" \
            > "$scratch/$tag.structure.csv"
        mv "$scratch/$tag.structure.csv" "$out/$tag.structure.csv"
        echo "structured $out/$tag.structure.csv"
    done
}

summary() {
    local old=runs/daughter/test/compiled.csv
    if [[ "$seed" != 42 ]]; then
        old=-
    fi
    python3 written/code_benchmark.py summarize \
        "$old" "$out/local.csv" "$out/full.csv" \
        "$out/local.structure.csv" "$out/full.structure.csv" "$out" \
        > "$scratch/summary.stdout"
    mv "$scratch/summary.stdout" "$out/summary.stdout"
    cat "$out/summary.stdout"
}

manifest() {
    local files=(
        runs/written/build/live_written
        runs/written/models/m3.$seed.full.bin
        runs/written/models/m3.$seed.local.bin
        runs/written/index/corpus.bin
        runs/daughter/models/m3.spinor.42.bin
        runs/daughter/test/prompts.bin
        runs/daughter/test/responses.bin
        "$out/m3.$seed.local.responses.bin"
        "$out/m3.$seed.full.responses.bin"
        "$out/local.triad.bin"
        "$out/full.triad.bin"
        "$out/local.csv"
        "$out/full.csv"
        "$out/local.structure.csv"
        "$out/full.structure.csv"
        "$out/candidates.csv"
        "$out/summary.csv"
    )
    if [[ "$seed" != 42 ]]; then
        files+=("runs/daughter/models/m3.spinor.$seed.bin"
                "$out/m3.$seed.daughter.responses.bin")
    fi
    sha256sum ../evidence/written/code_benchmark_protocol.md \
        written/live_written.c written/code_benchmark.sh written/code_benchmark.py \
        "${files[@]}" > "$scratch/final.sha256"
    mv "$scratch/final.sha256" "$out/final.sha256"
    echo "wrote $out/final.sha256"
}

case "$phase" in
    all)
        generate
        assemble
        grade
        structure
        summary
        manifest
        ;;
    generate|assemble|grade|structure|summary|manifest)
        "$phase"
        ;;
    *) echo "usage: written/code_benchmark.sh [all|generate|assemble|grade|structure|summary|manifest] [seed]" >&2; exit 2;;
esac
