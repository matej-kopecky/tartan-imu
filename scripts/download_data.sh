#!/usr/bin/env bash
# Download and unpack the competition data into data/raw (~1.4 GB).
# Requires the competition rules to be accepted on kaggle.com first (otherwise 403).
set -euo pipefail
cd "$(dirname "$0")/.."
COMP=tartan-imu-challenge-iros2026
mkdir -p data/raw
export KAGGLE_DISABLE_VERSION_CHECK=1
kaggle competitions download "$COMP" -p data/raw -q
unzip -q -o "data/raw/$COMP.zip" -d data/raw
rm "data/raw/$COMP.zip"
echo "train: $(find data/raw/train -name '*.npz' | wc -l)  val: $(find data/raw/val -name '*.npz' | wc -l)  test: $(find data/raw/test -name '*.npz' | wc -l)  (expect 395 / 80 / 89)"
