#!/usr/bin/env bash
# Package src/, scripts/ and the encoder init checkpoint as the private Kaggle dataset matjkopeck/tartan-imu-code.
#   kaggle_gpu/build_code_dataset.sh create      # first time
#   kaggle_gpu/build_code_dataset.sh version     # later updates
set -euo pipefail
cd "$(dirname "$0")/.."
B=build/kaggle-code
rm -rf "$B" && mkdir -p "$B/stage/experiments/window_cnn_aux"
cp -r src scripts "$B/stage/"
cp experiments/window_cnn_aux/best.pt experiments/window_cnn_aux/norm.npz "$B/stage/experiments/window_cnn_aux/"
find "$B/stage" -name __pycache__ -prune -exec rm -rf {} +
tar -cf "$B/code.tar" -C "$B/stage" .
rm -rf "$B/stage"
cat > "$B/dataset-metadata.json" <<JSON
{"title": "tartan-imu-code", "id": "matjkopeck/tartan-imu-code", "licenses": [{"name": "other"}]}
JSON
export KAGGLE_DISABLE_VERSION_CHECK=1
if [ "${1:-version}" = create ]; then
  kaggle datasets create -p "$B" -q
else
  kaggle datasets version -p "$B" -m "update $(date -u +%FT%TZ)" -q
fi
