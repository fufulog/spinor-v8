#!/bin/bash
# run_queue.sh <parallel> <outdir>  : reads "name args..." lines from stdin and trains them
cd "$(dirname "$0")/.."; mkdir -p "$2"
xargs -P "$1" -I{} bash -c 'set -- {}; n=$1; shift; .venv/bin/python src/selfplay.py $n --out '"$2"' "$@" > '"$2"'/$n.log 2>&1'
