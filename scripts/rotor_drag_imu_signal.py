"""Train-only check for raw-IMU features that could inform the shared readout."""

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


_, y_train, feature_train = zip(*rows("train"), strict=True)
traj_val, y_val, feature_val = zip(*rows("val"), strict=True)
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
print(
    f"Body-frame drone recordings: {np.sum(y_train)}/{len(y_train)} train, {np.sum(y_val)}/{len(y_val)} val"
)
print(f"Held-out at 0.5: {np.sum(flag & y_val)} true positives, {np.sum(flag & ~y_val)} false positives")
print(f"Held-out ROC AUC: {np.mean(p[y_val, None] > p[~y_val][None, :]):.4f}")
for tid, true, prob in zip(traj_val, y_val, p, strict=True):
    if true or prob >= 0.5:
        print(tid, "body drone" if true else "other", f"{prob:.3f}")

np.savez(root / "build/rotor_drag_imu_signal.npz", trajectories=np.array(traj_val), probability=p)

if "--test" in sys.argv:
    test_rows = [
        (tid, list(family_statistics(data["imu"]).values())) for tid, _, _, data in iter_trajs("test")
    ]
    test_ids, raw_features = zip(*test_rows, strict=True)
    features = (matrix(raw_features) - center) / scale
    test_probability = expit(fit.x[0] + features @ fit.x[1:])
    np.savez(
        root / "build/rotor_drag_test_imu_signal.npz",
        trajectories=np.array(test_ids),
        probability=test_probability,
    )
    print(
        f"Test raw-IMU cutoff 0.5 flagged {(test_probability >= 0.5).sum()} of {len(test_probability)} recordings."
    )
