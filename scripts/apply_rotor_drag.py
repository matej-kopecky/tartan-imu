"""Apply the fixed, train-only rotor-drag switch to one test submission.

The recordings whose raw-IMU switch probability (build/rotor_drag_test_imu_signal.npz, from
scripts/rotor_drag_imu_signal.py; train-only logistic model, fixed 0.5 cutoff) reaches 0.5 are re-solved by the
6th-place smoother (thisray, CC BY-NC 4.0, vendored under external/winners/; see rotor_drag_shared_gate.py) with
the network's test predictions as the prior; every other row keeps the readout submission.

    uv run python scripts/apply_rotor_drag.py --base build/dilA_tv_readout_submission.csv \
        --network experiments/dilA_tv/test_submission.csv --out build/dilA_tv_rotor_drag_submission.csv
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from rotor_drag_shared_gate import AXES, CFG_HYB, MAX_SPEED, ROOT, Smoother

from timu.data import DATA_DIR, load_index, load_traj


def hybrid(job):
    traj, wins, prior, drag = job
    data = load_traj("test", traj)
    proposal = Smoother(data["imu"], data["ts"], wins, prior).solve(dict(CFG_HYB, drag=drag))
    ok = proposal.shape == (len(wins), 3) and np.isfinite(proposal).all()
    if ok and np.linalg.norm(proposal, axis=1).max() <= MAX_SPEED:
        return traj, proposal
    return traj, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base", required=True, help="readout submission CSV: rows not re-solved are kept from it"
    )
    ap.add_argument(
        "--network", required=True, help="test_submission.csv of the network: the smoother's prior"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--signal", default="build/rotor_drag_test_imu_signal.npz")
    ap.add_argument("--no-drag", action="store_true", help="control: the same smoother with drag disabled")
    a = ap.parse_args()
    drag = not a.no_drag

    base = pd.read_csv(ROOT / a.base)
    network = pd.read_csv(ROOT / a.network).set_index("window_id")
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    idx = load_index("test")
    signal = np.load(ROOT / a.signal)
    assert set(signal["trajectories"]) == set(idx["traj_id"])
    assert np.isfinite(signal["probability"]).all()
    chosen = set(signal["trajectories"][signal["probability"] >= 0.5])
    jobs, window_ids = [], {}
    for traj, rows in idx.groupby("traj_id", sort=False):
        if traj in chosen:
            assert (np.diff(rows["win_idx"].to_numpy()) > 0).all(), f"{traj}: windows out of order"
            ids = rows["window_id"].to_numpy()
            jobs.append((traj, rows["win_idx"].to_numpy(), network.loc[ids, AXES].to_numpy(), drag))
            window_ids[traj] = ids
    print(f"Fitting {len(jobs)} trajectories selected by the fixed 0.5 cutoff, drag={drag}.", flush=True)
    output = base.set_index("window_id")
    changed = 0
    with ProcessPoolExecutor(max_workers=6) as pool:
        for traj, proposal in pool.map(hybrid, jobs):
            if proposal is None:
                print(f"{traj}: kept existing readout", flush=True)
            else:
                output.loc[window_ids[traj], AXES] = proposal
                changed += len(proposal)
                print(f"{traj}: {len(proposal)} windows updated", flush=True)
    output = output.reset_index()
    assert output.columns.equals(sample.columns)
    assert output["window_id"].equals(sample["window_id"]) and output["window_id"].is_unique
    assert np.isfinite(output[AXES].to_numpy()).all()
    output.to_csv(ROOT / a.out, index=False, float_format="%.5f")
    print(
        f"Wrote {len(output)} validated rows, including {changed} with the smoother, to {a.out}.", flush=True
    )


if __name__ == "__main__":
    main()
