# ruff: noqa: I001  -- import order matters: rotor_drag_probe puts 6th place's vendored code on sys.path
import numpy as np
from rotor_drag_probe import root
from replay_frozen_body_v4b_20260912 import CFG_HYB, Smoother
from timu.data import load_traj


def raw_only_variant(idx, pred, oof, score):
    signal = np.load(root / "build/rotor_drag_imu_signal.npz")
    probabilities = dict(zip(signal["trajectories"], signal["probability"], strict=True))
    raw_only = oof.copy()
    soft = oof.copy()
    with np.load(root / "build/rotor_drag_val_hybrid.npz") as known:
        body_trajectories = known.files
        for tid, p in probabilities.items():
            if p < 0.5:
                continue
            pos = idx["traj_id"].eq(tid).to_numpy()
            # A fixed physics operator is fitted even for the false positive.
            if tid in known:
                prop = known[tid]
            else:
                data = load_traj("val", tid)
                wins = idx.loc[pos, "win_idx"].to_numpy()
                prop = Smoother(data["imu"], data["ts"], wins, pred[pos]).solve(CFG_HYB)
            if np.isfinite(prop).all() and np.linalg.norm(prop, axis=1).max() <= 30:
                raw_only[pos] = prop
                soft[pos] = (1 - p) * oof[pos] + p * prop
        score("raw only, 0.5 cutoff", raw_only, body_trajectories)
        score("raw only, probability blend", soft, body_trajectories)
