#!/usr/bin/env bash
# Reuse verified trials. A changed input or damaged output invalidates that trial.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
split=${1:-val}
case "$split" in
    val|test) parts=("$split");;
    both) parts=(val test);;
    *) echo 'usage: experiment.sh val|test|both' >&2; exit 2;;
esac
out=runs/daughter
bench=$out/build/bench
mkdir -p "$out"/{models,train,val,test}
scratch=$(mktemp -d "$out"/trial.XXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
exec 9>"$out"/experiment.lock
flock 9
for part in train "${parts[@]}"; do
    for model in m3 v5; do
        stamp="$out/paths/$model.$part.sha256"
        grep -F "  $out/paths/$model.$part.bin" daughter/paths.sha256 | cmp - "$stamp"
        sha256sum --check "$stamp"
    done
done
cmp daughter/inputs.sha256 "$out/inputs.sha256"
sha256sum --check "$out/inputs.sha256"
# The content digest covers the actual executable, fixed training settings,
# corpus and path manifest, weights when applicable, and resulting CSV.
trial() {
    local mode=$1 arm=$2 arch=$3 seed=$4 model=$5 rate=$6 prefix=$7
    local part=$split
    if [[ "$mode" == train ]]; then part=train; fi
    signature() {
        echo "$mode $arm $arch $seed $model $rate $part"
        sha256sum "$bench" "$out/paths/$arm.$part.sha256" "$out/inputs.sha256" "$prefix.csv"
        if [[ "$model" != @cold ]]; then sha256sum "$model"; fi
    }
    if [[ -s "$prefix.sha256" && -s "$prefix.csv" && ( "$model" == @cold || -s "$model" ) ]] &&
        signature > "$scratch/hash" && cmp -s "$scratch/hash" "$prefix.sha256"; then
        echo "$prefix (verified cache)"
        return
    fi
    if [[ "$mode" == train ]]; then
        "$bench" train "$arm" "$arch" "$scratch/weights" "$rate" "$seed" > "$scratch/results"
        mv "$scratch/weights" "$model"
    else
        "$bench" eval "$arm" "$split" "$model" "$rate" > "$scratch/results"
    fi
    mv "$scratch/results" "$prefix.csv"
    signature > "$scratch/hash"
    mv "$scratch/hash" "$prefix.sha256"
}
for arm in m3 v5; do
    for arch in spinor real linear nocopy; do
        seeds=(42)
        if [[ "$arch" == spinor || "$arch" == real ]]; then seeds+=(43 44); fi
        for seed in "${seeds[@]}"; do
            name="$arm.$arch.$seed"
            model="$out/models/$name.bin"
            trial train "$arm" "$arch" "$seed" "$model" 0.002 "$out/train/$name"
            for split in "${parts[@]}"; do
                trial eval "$arm" "$arch" "$seed" "$model" 0.004 "$out/$split/$name"
            done
        done
    done
    for split in "${parts[@]}"; do
        trial eval "$arm" frozen 42 "$out/models/$arm.spinor.42.bin" 0 "$out/$split/$arm.frozen.42"
        trial eval "$arm" cold 42 @cold 0.004 "$out/$split/$arm.cold.42"
    done
done
