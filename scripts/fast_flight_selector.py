"""Measure the existing raw-IMU selector on eight held-out fast-flight pairs."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "external/winners/06-thisray/vendor/scripts"))
from replay_frozen_body_v4b_20260912 import family_statistics

from timu.augment import classify_frame
from timu.data import iter_trajs


def rows(split):
    for tid, platform, _, data in iter_trajs(split):
        imu = data["imu"]
        body_drone = platform == "drone" and classify_frame(imu, data["quat"]) == "body"
        features = family_statistics(imu)
        yield tid, body_drone, np.array(list(features.values()))


def matrix(values):
    # The two positive ratios vary by orders of magnitude.
    values = np.array(values)
    values[:, :2] = np.log(np.maximum(values[:, :2], 1e-6))
    return np.nan_to_num(values, nan=0.0, posinf=10.0, neginf=-10.0)


manifest = json.loads((root / "build/fast_flight_holdout.json").read_text())
pairs = manifest["flight_recordings"]
held_out = {tid for pair in pairs for tid in pair}
assert len(held_out) == 2 * len(pairs)
training, held = [], []
for row in rows(manifest["split"]):
    (held if row[0] in held_out else training).append(row)
assert {row[0] for row in held} == held_out

_, y_train, feature_train = zip(*training, strict=True)
traj_val, y_val, feature_val = zip(*held, strict=True)
y_train, y_val = np.array(y_train), np.array(y_val)
feature_train, feature_val = matrix(feature_train), matrix(feature_val)
center, scale = feature_train.mean(0), feature_train.std(0)
train = np.column_stack([np.ones(len(y_train)), (feature_train - center) / scale])
val = np.column_stack([np.ones(len(y_val)), (feature_val - center) / scale])


def objective(coef):
    logits = train @ coef
    loss = np.mean(np.logaddexp(0.0, logits) - logits * y_train) + 0.001 * (coef[1:] @ coef[1:])
    grad = (expit(logits) - y_train) @ train / len(train)
    grad[1:] += 0.002 * coef[1:]
    return loss, grad


fit = minimize(objective, np.zeros(train.shape[1]), jac=True, method="BFGS")
assert fit.success, fit.message
p = expit(val @ fit.x)

flag = p >= 0.5
print(f"Fitted on {len(y_train)} recordings with {sum(y_train)} body-frame drone recordings.")
print(
    f"Holdout: {len(pairs)} paired groups, {len(y_val)} recordings, {sum(y_val)} body frame under the existing diagnostic."
)
print(
    f"Fixed cutoff flagged {flag.sum()}: {sum(flag & y_val)} body-frame and {sum(flag & ~y_val)} world-frame recordings."
)
print(f"Body-frame recordings missed: {sum(~flag & y_val)}.")
for tid, body, probability in zip(traj_val, y_val, p, strict=True):
    print(tid, "body " if body else "world", f"{probability:.3f}")
