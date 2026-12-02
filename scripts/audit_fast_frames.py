"""Train/val-only audit of frame labels and the existing raw-IMU switch."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import butter, savgol_filter, sosfiltfilt
from scipy.spatial.transform import Rotation
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/winners/06-thisray/vendor/scripts"))
from replay_frozen_body_v4b_20260912 import family_statistics

from timu.augment import classify_frame
from timu.data import iter_trajs

LOWPASS = butter(3, 3, fs=200, output="sos")
MIRROR = np.array([1.0, -1.0, -1.0])


def min_rmse(raw, predicted, margin):
    n = len(raw)
    return min(
        np.sqrt(
            np.mean(
                np.sum((raw[margin : n - margin] - predicted[margin + lag : n - margin + lag]) ** 2, axis=1)
            )
        )
        for lag in range(-20, 21, 2)
    )


def frame_motion(data, original):
    imu = data["imu"]
    orientation = Rotation.from_quat(data["quat"])
    dt = np.diff(data["ts"])
    body_rate = (orientation[:-1].inv() * orientation[1:]).as_rotvec() / dt[:, None]
    gyro = imu[:-1, 3:]
    gyro_body = min_rmse(gyro, body_rate, 20)
    gyro_world = min_rmse(gyro, orientation[:-1].apply(body_rate) * MIRROR, 20)

    velocity = orientation.apply(data["vel_body"])
    world_force = savgol_filter(velocity, 41, 2, deriv=1, delta=0.005, axis=0) + [0.0, 0.0, 9.81]
    body_force = orientation.inv().apply(world_force)
    accel = sosfiltfilt(LOWPASS, imu[:, :3], axis=0)
    accel_body = min_rmse(accel, sosfiltfilt(LOWPASS, body_force, axis=0), 60)
    accel_world = min_rmse(accel, sosfiltfilt(LOWPASS, world_force, axis=0), 60)
    if gyro_body < gyro_world and accel_body < accel_world:
        return "body"
    if gyro_world < gyro_body and accel_world < accel_body:
        return "world"
    return original


def features(frame):
    values = frame[["gait", "rot_ratio", "corr_body", "mean_tilt_deg"]].to_numpy(copy=True)
    values[:, :2] = np.log(np.maximum(values[:, :2], 1e-6))
    return np.nan_to_num(values, nan=0.0, posinf=10.0, neginf=-10.0)


def predictions(training, held, label):
    values = features(training)
    center, scale = values.mean(0), values.std(0)
    x = np.column_stack([np.ones(len(training)), (values - center) / scale])
    target = training[label].to_numpy()

    def loss(coef):
        logits = x @ coef
        objective = np.mean(np.logaddexp(0.0, logits) - logits * target) + 0.001 * (coef[1:] @ coef[1:])
        grad = (expit(logits) - target) @ x / len(x)
        grad[1:] += 0.002 * coef[1:]
        return objective, grad

    result = minimize(loss, np.zeros(x.shape[1]), jac=True, method="BFGS")
    assert result.success, result.message
    return expit(result.x[0] + (features(held) - center) / scale @ result.x[1:])


def main():
    manifest = json.loads((ROOT / "build/fast_flight_holdout.json").read_text())
    pairs = manifest["flight_recordings"]
    held_ids = {name for pair in pairs for name in pair}
    all_rows = []
    for split in ("train", "val"):
        for tid, platform, _, data in iter_trajs(split):
            old, new = "other", "other"
            if platform == "drone":
                old = classify_frame(data["imu"], data["quat"])
                new = frame_motion(data, old)
            all_rows.append(dict(split=split, tid=tid, old=old, new=new, **family_statistics(data["imu"])))
        print(f"Computed raw and motion-aware features for {split}.", flush=True)
    frame = pd.DataFrame(all_rows)
    train = frame[frame["split"].eq("train") & ~frame["tid"].isin(held_ids)].copy()
    fast = frame[frame["tid"].isin(held_ids)].copy()
    val = frame[frame["split"].eq("val")].copy()
    for data in (train, fast, val):
        data["old_body"] = data["old"].eq("body")
        data["new_body"] = data["new"].eq("body")
    print(frame.groupby(["split", "old", "new"]).size().to_string(), flush=True)
    for name, held in (("fast holdout", fast), ("official validation", val)):
        true = held["new_body"].to_numpy()
        for label in ("old_body", "new_body"):
            flagged = predictions(train, held, label) >= 0.5
            print(
                f"{name}, {label}: {sum(flagged & true)}/{sum(true)} body recordings selected, "
                f"{sum(flagged & ~true)}/{sum(~true)} other recordings selected"
            )
    frame.to_csv(ROOT / "build/fast_flight_frame_audit.csv", index=False)


if __name__ == "__main__":
    main()
