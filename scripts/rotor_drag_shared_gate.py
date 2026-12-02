"""Compare drag and no-drag proposals in the existing shared gate, on val only."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "external/winners/06-thisray/vendor/scripts"))

from physics_readout import fit_gate, proposals, rec_features, window_weights
from replay_frozen_body_v4b_20260912 import CFG_HYB, MAX_SPEED, Smoother

from timu.data import load_traj
from timu.metric import load_solution, score_detailed

AXES = ["vx", "vy", "vz"]


def fit_rotor_pair(job):
    traj, wins, prior = job
    data = load_traj("val", traj)
    smoother = Smoother(data["imu"], data["ts"], wins, prior)
    results = []
    valid = []
    for use_drag in (False, True):
        proposal = smoother.solve(dict(CFG_HYB, drag=use_drag))
        usable = np.isfinite(proposal).all() and np.linalg.norm(proposal, axis=1).max() <= MAX_SPEED
        results.append(proposal if usable else prior)
        valid.append(usable)
    return traj, results, valid


def rotor_candidates(idx, prior, cutoff):
    signal = np.load(ROOT / "build/rotor_drag_imu_signal.npz")
    probability = (
        idx["traj_id"].map(dict(zip(signal["trajectories"], signal["probability"], strict=True))).to_numpy()
    )
    assert np.isfinite(probability).all()

    groups = idx.groupby("traj_id", sort=False).indices
    jobs = [
        (traj, idx.iloc[pos]["win_idx"].to_numpy(), prior[pos])
        for traj, pos in groups.items()
        if probability[pos[0]] >= cutoff
    ]
    pair = np.stack((prior, prior), axis=1)
    available = np.zeros((len(idx), 2), dtype=bool)
    with ProcessPoolExecutor(max_workers=5) as pool:
        for traj, (no_drag, drag), valid in pool.map(fit_rotor_pair, jobs):
            pos = groups[traj]
            pair[pos] = np.stack((no_drag, drag), axis=1)
            available[pos] = valid
            print(f"{traj}: no-drag valid={valid[0]}, drag valid={valid[1]}", flush=True)
    return probability, pair, available


def main(run, cutoff, fixed_only):
    print(f"Run: {run}, raw IMU cutoff: {cutoff:g}", flush=True)
    idx, pred, body, r_body, world, r_world, noise = proposals("val", ROOT / run / "val_pred.csv")
    probability, pair, available = rotor_candidates(idx, pred, cutoff)
    original_features = rec_features(idx, pred, body, r_body, world, r_world, noise)
    truth = idx[AXES].to_numpy()
    weights = window_weights(idx)
    val = load_solution("val")
    trajectories = idx["traj_id"].unique()
    fold_of = dict(
        zip(trajectories, np.random.default_rng(0).permutation(len(trajectories)) % 3, strict=True)
    )
    fold = idx["traj_id"].map(fold_of).to_numpy()
    base_proposals = np.stack((pred, world), axis=1)
    supported = available.any(axis=1)

    def score(name, out):
        submission = pd.DataFrame(out, columns=AXES).assign(window_id=idx["window_id"])
        result = score_detailed(submission, val)
        print(
            f"{name:35s} {result['score']:.5f}  drone {result['per_platform'].loc['drone', 'score']:.5f}",
            flush=True,
        )

    def crossfit(features, candidates):
        output = np.zeros_like(pred)
        mix = np.zeros(candidates.shape[:2])
        for k in range(3):
            train, held = fold != k, fold == k
            gate = fit_gate(features[train], candidates[train], truth[train], weights[train])
            output[held], mix[held] = gate(features[held], candidates[held])
        return output, mix

    baseline, _ = crossfit(original_features, base_proposals)
    score("current shared readout", baseline)
    for i, label in enumerate(("no drag", "drag")):
        fixed = baseline.copy()
        fixed[available[:, i]] = pair[available[:, i], i]
        score(f"fixed raw-IMU cutoff, {label}", fixed)

    if fixed_only:
        return

    moves = pair - pred[:, None, :]
    magnitude = np.linalg.norm(moves, axis=2)
    by_traj = pd.DataFrame(magnitude).groupby(idx["traj_id"]).transform("median").to_numpy()
    for label, columns in (("no drag", [0]), ("drag", [1]), ("drag and no drag", [0, 1])):
        selected = pair[:, columns, :]
        features = np.column_stack(
            [
                original_features,
                probability,
                available[:, columns],
                moves[:, columns, :].reshape(len(idx), -1),
                magnitude[:, columns],
                by_traj[:, columns],
            ]
        ).astype(np.float32)
        out, mix = crossfit(features, np.concatenate((base_proposals, selected), axis=1))
        score(f"shared gate, {label}", out)
        active = available[:, columns].any(axis=1)
        out[~active] = baseline[~active]
        score(f"same baseline outside cutoff, {label}", out)
        if len(columns) == 2:
            report = pd.DataFrame(mix[supported], columns=["net", "world", "no_drag", "drag"])
            report["trajectory"] = idx.loc[supported, "traj_id"].to_numpy()
            print(report.groupby("trajectory").mean().round(3).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cutoff", nargs="?", type=float, default=0.5)
    parser.add_argument("--run", type=Path, default=Path("experiments/c_ft_e400"))
    parser.add_argument("--fixed-only", action="store_true")
    args = parser.parse_args()
    main(args.run, args.cutoff, args.fixed_only)
