#!/usr/bin/env bash
# Re-create external/ (gitignored): organizers' baseline code, scoring Space, released model card.
# Model weights are LFS (4 x ~59 MB); fetch with: git -C external/hf-model lfs pull
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p external && cd external
[ -d TartanIMU ] || git clone --depth 1 https://github.com/superxslam/TartanIMU.git
[ -d scoring-space ] || GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://huggingface.co/spaces/Tartan-IMU/imu_odometry_challenge_scoring scoring-space
[ -d hf-model ] || GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://huggingface.co/Tartan-IMU/TartanIMU hf-model
