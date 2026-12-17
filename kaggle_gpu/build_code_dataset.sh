#!/usr/bin/env bash
# Package src/, scripts/ and the encoder init checkpoints as the private Kaggle dataset matjkopeck/tartan-imu-code.
#   kaggle_gpu/build_code_dataset.sh create      # first time
#   kaggle_gpu/build_code_dataset.sh version     # later updates
set -euo pipefail
cd "$(dirname "$0")/.."
B=build/kaggle-code
rm -rf "$B" && mkdir -p "$B/stage"
cp -r src scripts "$B/stage/"
for init in window_cnn_aux dil_win_aux; do  # encoder inits: weights, input normalisation, layout (config.json)
  mkdir -p "$B/stage/experiments/$init"
  for f in best.pt norm.npz config.json; do
    [ -f "experiments/$init/$f" ] && cp "experiments/$init/$f" "$B/stage/experiments/$init/"
  done
done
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
