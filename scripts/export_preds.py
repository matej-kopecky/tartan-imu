"""Export a saved run's predictions for the physics estimator: 1 Hz window velocity, the 10 Hz dense head, and the
window reads at every test-time-augmentation offset (their spread is a free uncertainty proxy). CPU.

    uv run python scripts/export_preds.py c128_lr4 [--split val]
    -> data/processed/preds_<run>_<split>.npz: window_id (n,), v (n,3), dense (n,10,3), offsets (K,), voff (n,K,3)
       (NaN where an offset read does not exist: first/last window)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_context as tc

from timu.data import PROCESSED_DIR, REPO, WIN, holdout_ids, load_windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--split", default="val")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument(
        "--only", default=None, help="predict only these trajectories (a HOLDOUTS name or id list)"
    )
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    run = REPO / "experiments" / a.run
    cfg = json.loads((run / "config.json").read_text())
    args = tc.parse(["--name", cfg["name"]])
    for k, v in cfg.items():  # older runs lack newer flags: those keep their defaults
        setattr(args, k, v)
    feat = tc.Feat(args)
    model = tc.build_model(args, feat)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    norm = np.load(run / "norm.npz")
    mean, std = norm["mean"].reshape(1, 6), norm["std"].reshape(1, 6)
    L = args.infer_L or args.L

    X, idx = load_windows(a.split)
    if a.only:
        keep = idx["traj_id"].isin(holdout_ids(a.only)).to_numpy()
        X, idx = X[keep], idx[keep].reset_index(drop=True)
    n_all, offs = len(idx), np.array(tc.TTA_OFFSETS)
    v = np.zeros((n_all, 3), np.float32)
    dense = np.zeros((n_all, tc.N_SUB, 3), np.float32)
    voff = np.full((n_all, len(offs), 3), np.nan, np.float32)
    with torch.no_grad():
        for pos in idx.groupby("traj_id", sort=False).indices.values():
            d, n = tc.prep_traj(X[pos].reshape(-1, 6), feat), len(pos)
            v[pos], dense[pos] = tc.predict_traj(model, d, n, L, mean, std, with_dense="full")
            for j, delta in enumerate(offs):
                if delta == 0:
                    voff[pos, j] = v[pos]
                elif n > 1:
                    start, k0 = (delta, 0) if delta > 0 else (WIN + delta, 1)
                    voff[pos[k0 : k0 + n - 1], j] = tc.predict_traj(
                        model, d, n - 1, L, mean, std, start=start
                    )
    out = PROCESSED_DIR / f"preds_{a.run}_{a.split}{'_' + a.only if a.only else ''}.npz"
    np.savez(out, window_id=idx["window_id"].to_numpy(), v=v, dense=dense, offsets=offs, voff=voff)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
