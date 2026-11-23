#!/usr/bin/env bash
# Submit a prediction CSV to Kaggle and log it.
#   scripts/submit.sh path/to/pred.csv "short message (model, val score)"
# Keeps a copy in submissions/ and appends a line to submissions/LOG.md.
# The competition closed 2026-09-20: submissions are late submissions (scored, not ranked).
set -euo pipefail
cd "$(dirname "$0")/.."
csv=$1; msg=$2
rows=$(($(wc -l < "$csv") - 1))
[ "$rows" -eq 30644 ] || { echo "expected 30644 rows, got $rows" >&2; exit 1; }
head -1 "$csv" | grep -qx 'window_id,vx,vy,vz' || { echo "header must be window_id,vx,vy,vz" >&2; exit 1; }
stamp=$(date -u +%Y%m%dT%H%M%SZ)
dest="submissions/${stamp}_$(basename "$csv")"
cp "$csv" "$dest"
KAGGLE_DISABLE_VERSION_CHECK=1 kaggle competitions submit tartan-imu-challenge-iros2026 -f "$dest" -m "$msg"
echo "| $stamp | \`$(basename "$dest")\` | $msg | (fill in LB) |" >> submissions/LOG.md
echo "logged to submissions/LOG.md; check score: kaggle competitions submissions tartan-imu-challenge-iros2026"
