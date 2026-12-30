#!/usr/bin/env bash
# Restore or verify the saved measurements. Publish only byte-identical
# replacements. A changed experiment belongs under a distinct output root.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
out=runs/daughter
bin=$out/build
dst=$out/test
mkdir -p "$out"/{paths,test}
exec 9>"$out/experiment.lock"
flock 9
scratch=$(mktemp -d "$out"/collect.XXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
sha256sum --check daughter/inputs.sha256
cp daughter/inputs.sha256 "$out/inputs.sha256"
# Use the recorded digest for the exact filename, including generated data.
restore() {
    local manifest=$1 dest=$2
    shift 2
    local hash
    hash=$(awk -v file="$dest" '$2==file{print $1}' "$manifest")
    [[ "$hash" =~ ^[0-9a-f]{64}$ ]]
    if [[ -s "$dest" ]] && echo "$hash  $dest" | sha256sum --check --status; then
        echo "$dest (verified cache)"
        return
    fi
    echo "Recreating $dest" >&2
    "$@"
    echo "$hash  $scratch/result" | sha256sum --check
    mv "$scratch/result" "$dest"
}
run_path() { "$bin/$1" --paths "$2" "$scratch/result"; }
capture() { "$@" > "$scratch/result"; }
grade() {
    mkdir "$scratch/box"
    cp blood_eval/sandbox/package.blood "$scratch/box"
    prlimit --cpu=6:7 -- "$bin/spinor_train" daughter-grade "$scratch/box" "$dst/responses.bin" 8 > "$scratch/result"
}
case "$1" in
paths)
    for part in train val test; do
        for arm in m3 v5; do
            dest="$out/paths/$arm.$part.bin"
            restore daughter/paths.sha256 "$dest" run_path "$arm" "$part"
            grep -F "  $dest" daughter/paths.sha256 > "$scratch/stamp"
            mv "$scratch/stamp" "$out/paths/$arm.$part.sha256"
        done
    done
    ;;
samples)
    grep '  runs/daughter/models/m3.spinor.42.bin' daughter/observations.sha256 | sha256sum --check
    restore daughter/observations.sha256 "$dst/completions.csv" capture "$bin/daughter_m3" complete data/blood_test.bin
    restore daughter/observations.sha256 "$dst/prompts.bin" capture "$bin/spinor_train" daughter-prompts
    restore daughter/observations.sha256 "$dst/responses.bin" capture "$bin/daughter_m3" suite "$dst/prompts.bin" --draws 8
    restore daughter/observations.sha256 "$dst/compiled.csv" grade
    ;;
regrade)
    # Explicit reproducibility check even if the canonical CSV exists.
    sha256sum --check daughter/observations.sha256
    "$bin/spinor_train" daughter-prompts > "$scratch/prompts"
    cmp "$scratch/prompts" "$dst/prompts.bin"
    grade
    cmp "$scratch/result" "$dst/compiled.csv"
    echo "All reference tests and candidate verdicts reproduced."
    ;;
*) echo "usage: rebuild.sh paths|samples|regrade" >&2; exit 2;;
esac
