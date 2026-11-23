#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <msa.fasta> <out.nwk> [threads]" >&2
    exit 1
fi
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MSA="$1"
OUT="$2"
THREADS="${3:-1}"
BIN="$DIR/bin/sylvaml"
if [ ! -x "$BIN" ]; then
    "$DIR/build.sh"
fi
mkdir -p "$(dirname "$OUT")"
export OMP_NUM_THREADS="$THREADS"
export OMP_DYNAMIC=false
export OMP_PROC_BIND=false
exec "$BIN" "$MSA" "$OUT" "$THREADS"
