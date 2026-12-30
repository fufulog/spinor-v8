#!/usr/bin/env bash
# Only the separately requested "paper" analysis needs the upstream weights.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
out=runs/daughter
dst=$out/test
work=$out/written
bin=$out/build
mkdir -p "$work"
scratch=$(mktemp -d "$out"/analysis.XXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
exec 9>"$out/experiment.lock"
flock 9
sha256sum --check daughter/observations.sha256
mkdir -p "$out/retention"
retention_hash() {
    sha256sum "$bin/retention" "$out/inputs.sha256" "$out/paths/$family.test.sha256" \
        "$out/models/$family.$arch."4{2,3,4}.bin "$rec.csv"
}
for family in m3 v5; do
    for arch in spinor real; do
        rec="$out/retention/$family.$arch"
        if [[ -s "$rec.sha256" ]] && retention_hash > "$scratch/hash" 2>/dev/null &&
            cmp -s "$scratch/hash" "$rec.sha256"; then
            echo "$rec (verified cache)"
        else
            "$bin/retention" "$family" "$arch" > "$scratch/csv"
            mv "$scratch/csv" "$rec.csv"
            retention_hash > "$scratch/hash"
            mv "$scratch/hash" "$rec.sha256"
        fi
    done
done
inputs=("$out"/retention/{m3,v5}.{spinor,real}.csv)
summary_hash() { sha256sum daughter/retention.awk "${inputs[@]}" "$out/retention.csv"; }
if [[ -s "$out/retention.sha256" ]] && summary_hash > "$scratch/hash" 2>/dev/null &&
    cmp -s "$scratch/hash" "$out/retention.sha256"; then
    echo "Retention intervals (verified cache)"
else
    gawk -F, -f daughter/retention.awk "${inputs[@]}" > "$scratch/retention"
    mv "$scratch/retention" "$out/retention.csv"
    summary_hash > "$scratch/hash"
    mv "$scratch/hash" "$out/retention.sha256"
fi
"$bin/report" > "$scratch/summary"
gawk -F, -f daughter/completions.awk "$dst/completions.csv" > "$scratch/free"
gawk -f daughter/audit.awk data/blood_{train,val,test}.bin "$dst"/{m3,v5}.spinor.4{2,3,4}.csv > "$scratch/audit"
"$bin/cases" "$dst/responses.bin" 8 "$scratch/all" > "$scratch/structure"
sort -u "$scratch/all" > "$scratch/prefixes"
gawk -F, -f probes/written/summary.awk "$scratch/structure" "$dst/compiled.csv" > "$scratch/coding"
mv "$scratch/structure" "$work/structure.csv"
mv "$scratch/prefixes" "$work/prefixes.tsv"
mv "$scratch/audit" "$out/audit.txt"
mv "$scratch/summary" "$out/summary.csv"
mv "$scratch/free" "$out/continuations.csv"
mv "$scratch/coding" "$out/coding.csv"
cat "$out"/{summary,continuations,coding,retention}.csv "$out/audit.txt"
if [[ "$1" == paper ]]; then
    # Read numerical arrays only. No downloaded programs are executed.
    mkdir -p "$out/assets"
    asset=$out/assets/dyck.npz
    sha=a98f128127e5c8cca968774f58d5781ac82ce11eb2d9d8b02bfff497736bb571
    if ! echo "$sha  $asset" | sha256sum --check --status 2>/dev/null; then
        curl --proto '=https' --proto-redir '=https' --max-time 30 --retry 2 -fsSL \
            https://raw.githubusercontent.com/mbzuai-oryx/LoopedWSP/faa5fa4f7fc5c0d82a7a47895ad7521d9cbc40dd/weights/networks/dyck_languages.npz \
            -o "$scratch/weights"
        echo "$sha  $scratch/weights" | sha256sum --check
        mv "$scratch/weights" "$asset"
    fi
    fingerprint() {
        sha256sum "$asset" "$bin/dyck" "$work/prefixes.tsv" "$work/released.csv" "$work/stress.csv"
    }
    if [[ -s "$work/verified.sha256" ]] && fingerprint > "$scratch/hash" 2>/dev/null &&
        cmp -s "$scratch/hash" "$work/verified.sha256"; then
        echo "Dyck sweep (verified cache)"
    else
        "$bin/dyck" "$asset" "$work/prefixes.tsv" > "$scratch/released"
        "$bin/dyck" "$asset" --stress > "$scratch/stress"
        mv "$scratch/released" "$work/released.csv"
        mv "$scratch/stress" "$work/stress.csv"
        fingerprint > "$scratch/hash"
        mv "$scratch/hash" "$work/verified.sha256"
    fi
    cat "$work"/{released,stress}.csv
fi
