"""Score the standard OOF readout and diagnostic oracle replacements on val."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
from physics_readout import fit_gate, proposals, rec_features, window_weights

from timu.metric import load_solution, score_detailed

axes = ["vx", "vy", "vz"]
idx, pred, p_body, r_body, p_world, r_world, noise = proposals(
    "val", root / "experiments/c_ft_e400/val_pred.csv"
)
truth = idx[axes].to_numpy()
solution = load_solution("val")
weights = window_weights(idx)
features = rec_features(idx, pred, p_body, r_body, p_world, r_world, noise)
candidates = np.stack((pred, p_world), axis=1)
trajectories = idx["traj_id"].unique()
fold_of = dict(zip(trajectories, np.random.default_rng(0).permutation(len(trajectories)) % 3, strict=True))
fold = idx["traj_id"].map(fold_of).to_numpy()
oof = pred.copy()
for k in range(3):
    train, holdout = fold != k, fold == k
    gate = fit_gate(features[train], candidates[train], truth[train], weights[train])
    oof[holdout], _ = gate(features[holdout], candidates[holdout])


def score(label, v, body_trajectories):
    submission = pd.DataFrame(v, columns=axes).assign(window_id=idx["window_id"])
    result = score_detailed(submission, solution)
    by_traj = pd.DataFrame({"traj": idx["traj_id"], "error": np.linalg.norm(v - truth, axis=1)})
    body_ave = by_traj.loc[by_traj["traj"].isin(body_trajectories)].groupby("traj")["error"].mean().mean()
    print(
        f"{label:40s} {result['score']:.5f}  drone {result['per_platform'].loc['drone', 'score']:.5f}  body drone AVE {body_ave:.4f}"
    )


with (
    np.load(root / "build/rotor_drag_val_hybrid.npz") as hybrid,
    np.load(root / "build/rotor_drag_val_full.npz") as full,
):
    score("network", pred, hybrid.files)
    score("current OOF readout", oof, hybrid.files)
    for label, proposal in [("drag fit", hybrid), ("full replay", full)]:
        drag = oof.copy()
        for tid in proposal.files:
            positions = idx["traj_id"].eq(tid).to_numpy()
            drag[positions] = proposal[tid]
        score(f"OOF + {label} on known body drones", drag, hybrid.files)
        score(f"OOF + 50% {label} on known body drones", 0.5 * (oof + drag), hybrid.files)

# Use probabilities from train only and the fixed default classification cutoff.
from replay_setup import raw_only_variant

raw_only_variant(idx, pred, oof, score)
