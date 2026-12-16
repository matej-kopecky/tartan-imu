"""Physics readout after the network (after 6th place, thisray): body- and world-law chunk fits mixed per window.

For every trajectory (no platform routing) two IMU-consistent proposals are fitted to the network's predictions
over overlapping 16-s chunks: body law (V0, gravity, accel bias) and world law (V0, drift, start attitude). A
readout mixes {network, body proposal, world proposal} per window with softmax weights driven by how far each
proposal moves the prediction and by its fit residual (5 parameters); optionally a tiny MLP corrects the mix.
Both are fitted on the val predictions of a TRAIN-ONLY model and evaluated with 3-fold cross-validation over
val trajectories (out-of-fold official val score). With --apply-test, the readout fitted on all val is applied to
the test predictions of the matching train+val model.

    uv run python scripts/physics_readout.py --val-run experiments/c_ft_e400 \
        [--apply-test experiments/c_ft_e400_tv/test_submission.csv --out <csv>]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from timu.data import PROCESSED_DIR, load_windows
from timu.metric import load_solution, score_detailed
from timu.physics import body_fit, chunked, world_fit

PLATFORMS = ("car", "dog", "drone", "human")


def proposals(split, pred_csv, L=16, stride=8):
    """Network predictions + body/world proposals and residuals per window, cached per (prediction file, split)."""
    X, idx = load_windows(split)
    pred = pd.read_csv(pred_csv).set_index("window_id").loc[idx["window_id"]][["vx", "vy", "vz"]].to_numpy()
    tag = Path(pred_csv).resolve().parent.name + "_" + Path(pred_csv).stem
    cache = PROCESSED_DIR / f"readout_{tag}_{split}_L{L}s{stride}.npz"
    if cache.exists():
        z = np.load(cache)
        return idx, pred, z["pB"], z["rB"], z["pW"], z["rW"], z["noise"]
    pB, pW = np.zeros_like(pred), np.zeros_like(pred)
    rB, rW, noise = np.zeros(len(pred)), np.zeros(len(pred)), np.zeros(len(pred))
    for pos in idx.groupby("traj_id", sort=False).indices.values():
        raw = X[pos].reshape(-1, 6).astype(np.float64)
        pB[pos], rB[pos] = chunked(body_fit, raw, pred[pos], L, stride)
        pW[pos], rW[pos] = chunked(world_fit, raw, pred[pos], L, stride)
        noise[pos] = np.log10(np.median(np.linalg.norm(np.diff(raw[:, 3:], axis=0), axis=1)) + 1e-6)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, pB=pB, rB=rB, pW=pW, rW=rW, noise=noise)
    return idx, pred, pB, rB, pW, rW, noise


def mix(params, pred, pB, rB, pW, rW):
    aB, aW, b, cB, cW = params
    dB, dW = pB - pred, pW - pred
    rB, rW = np.nan_to_num(rB, posinf=99.0), np.nan_to_num(rW, posinf=99.0)
    z = np.stack(
        [np.zeros(len(pred)), aB - b * (dB**2).sum(1) - cB * rB**2, aW - b * (dW**2).sum(1) - cW * rW**2], 1
    )
    w = np.exp(z - z.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    return pred + w[:, 1:2] * dB + w[:, 2:3] * dW


def window_weights(idx):
    """Weights mimicking the metric's averaging: each platform 1/4, split equally over its trajectories."""
    n_traj = idx.groupby("platform")["traj_id"].nunique()
    per_traj = idx.groupby("traj_id")["traj_id"].transform("size")
    return (1.0 / (4 * idx["platform"].map(n_traj) * per_traj)).to_numpy()


def fit_mix(pred, pB, rB, pW, rW, true, wts):
    def loss(p):
        p = np.concatenate([p[:2], np.abs(p[2:])])
        return float((np.linalg.norm(mix(p, pred, pB, rB, pW, rW) - true, axis=1) * wts).sum())

    x0 = np.array([-2.0, -2.0, 1.0, 1.0, 1.0])
    r = minimize(loss, x0, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-9})
    return np.concatenate([r.x[:2], np.abs(r.x[2:])])


def features(pred, pB, rB, pW, rW, noise):
    return np.column_stack(
        [
            pred,
            pB - pred,
            pW - pred,
            np.minimum(rB, 10),
            np.minimum(rW, 10),
            noise,
            np.linalg.norm(pred, axis=1),
        ]
    ).astype(np.float32)


def fit_mlp(Fx, base, true, wts, seed=0, epochs=400):
    torch.manual_seed(seed)
    mu, sd = Fx.mean(0), Fx.std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(Fx.shape[1], 16), torch.nn.SiLU(), torch.nn.Linear(16, 3))
    torch.nn.init.zeros_(net[2].weight)
    torch.nn.init.zeros_(net[2].bias)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
    X = torch.from_numpy((Fx - mu) / sd)
    y = torch.from_numpy((true - base).astype(np.float32))
    w = torch.from_numpy((wts / wts.sum()).astype(np.float32))
    for _ in range(epochs):
        opt.zero_grad()
        loss = (torch.sqrt(((net(X) - y) ** 2).sum(1) + 1e-6) * w).sum()
        loss.backward()
        opt.step()
    return lambda F: base_free_apply(net, F, mu, sd)


def base_free_apply(net, F, mu, sd):
    with torch.no_grad():
        return net(torch.from_numpy((F - mu) / sd)).numpy()


def rec_features(idx, pred, pB, rB, pW, rW, noise):
    """Window features + recording-level medians (body/world residual, predicted speed), so the gate decides
    consistently per recording. Uses no platform label."""
    tid = idx["traj_id"].to_numpy()

    def med(x):
        return pd.Series(np.minimum(x, 10)).groupby(tid).transform("median").to_numpy()

    Fw = features(pred, pB, rB, pW, rW, noise)
    return np.column_stack([Fw, med(rB), med(rW), med(np.linalg.norm(pred, axis=1))]).astype(np.float32)


def fit_gate(Fx, P, true, wts, seed=0, epochs=600, hidden=16):
    """Learned gate: features -> softmax weights over the K proposals P (n, K, 3); starts on the network (P[:, 0])."""
    torch.manual_seed(seed)
    mu, sd = Fx.mean(0), Fx.std(0) + 1e-6
    net = torch.nn.Sequential(
        torch.nn.Linear(Fx.shape[1], hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, P.shape[1])
    )
    torch.nn.init.zeros_(net[2].weight)
    with torch.no_grad():
        net[2].bias.copy_(torch.tensor([4.0] + [0.0] * (P.shape[1] - 1)))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
    X, Pt = torch.from_numpy((Fx - mu) / sd), torch.from_numpy(P.astype(np.float32))
    y = torch.from_numpy(true.astype(np.float32))
    w = torch.from_numpy((wts / wts.sum()).astype(np.float32))
    for _ in range(epochs):
        opt.zero_grad()
        out = (torch.softmax(net(X), 1)[..., None] * Pt).sum(1)
        loss = (torch.sqrt(((out - y) ** 2).sum(1) + 1e-6) * w).sum()
        loss.backward()
        opt.step()

    def apply(F, Pn):
        with torch.no_grad():
            wgt = torch.softmax(net(torch.from_numpy((F - mu) / sd)), 1).numpy()
        return (wgt[..., None] * Pn).sum(1), wgt

    return apply


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-run", required=True, help="train-only run dir with val_pred.csv")
    ap.add_argument("--apply-test", default=None, help="test_submission.csv of the matching train+val model")
    ap.add_argument("--out", default=None)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument(
        "--L", type=int, default=16, help="fit horizon in windows (seconds); 0 = the whole recording"
    )
    ap.add_argument("--stride", type=int, default=0, help="chunk stride (default L/2)")
    ap.add_argument(
        "--save-oof", default=None, help="write the chosen gate's OOF val predictions to this CSV"
    )
    a = ap.parse_args()
    L = a.L or 10**6
    stride = a.stride or max(1, L // 2)

    idx, pred, pB, rB, pW, rW, noise = proposals("val", f"{a.val_run}/val_pred.csv", L, stride)
    true = idx[["vx", "vy", "vz"]].to_numpy()
    wts = window_weights(idx)
    sol = load_solution("val")

    def score(v):
        sub = pd.DataFrame(
            {"window_id": idx["window_id"].to_numpy(), "vx": v[:, 0], "vy": v[:, 1], "vz": v[:, 2]}
        )
        d = score_detailed(sub, sol)
        return d["score"], d["per_platform"]["score"].round(4).to_dict()

    rows = [
        ("network", *score(pred)),
        ("body proposal only", *score(pB)),
        ("world proposal only", *score(pW)),
    ]
    trajs = idx["traj_id"].unique()
    rng = np.random.default_rng(0)
    fold_of = dict(zip(trajs, rng.permutation(len(trajs)) % a.folds, strict=True))
    fold = idx["traj_id"].map(fold_of).to_numpy()
    oof_mix, oof_mlp, oof_gate = pred.copy(), pred.copy(), pred.copy()
    Fall = features(pred, pB, rB, pW, rW, noise)
    Pall = np.stack([pred, pB, pW], 1)
    gate_w = np.zeros((len(pred), 3))
    for k in range(a.folds):
        tr, te = fold != k, fold == k
        p = fit_mix(pred[tr], pB[tr], rB[tr], pW[tr], rW[tr], true[tr], wts[tr])
        oof_mix[te] = mix(p, pred[te], pB[te], rB[te], pW[te], rW[te])
        base_tr = mix(p, pred[tr], pB[tr], rB[tr], pW[tr], rW[tr])
        corr = fit_mlp(
            features(pred[tr], pB[tr], rB[tr], pW[tr], rW[tr], noise[tr]), base_tr, true[tr], wts[tr]
        )
        oof_mlp[te] = oof_mix[te] + corr(features(pred[te], pB[te], rB[te], pW[te], rW[te], noise[te]))
        gate = fit_gate(Fall[tr], Pall[tr], true[tr], wts[tr])
        oof_gate[te], gate_w[te] = gate(Fall[te], Pall[te])
    rows += [
        ("mix (3-fold OOF)", *score(oof_mix)),
        ("mix + MLP (3-fold OOF)", *score(oof_mlp)),
        ("learned gate (3-fold OOF)", *score(oof_gate)),
    ]
    gw = pd.DataFrame(gate_w, columns=["w_net", "w_body", "w_world"]).assign(
        platform=idx["platform"].to_numpy()
    )
    print(
        "mean gate weights per platform (OOF):",
        gw.groupby("platform").mean().round(3).to_dict(orient="index"),
    )
    print(
        f"val predictions of {a.val_run}, fit horizon {'whole recording' if not a.L else f'{L} s'}, stride {stride}"
    )
    for name, s, pp in rows:
        print(f"  {name:26s} {s:.4f}  {pp}")

    # chosen variant: gate over {network, world proposal} with recording-level features
    Frec = rec_features(idx, pred, pB, rB, pW, rW, noise)
    oof = pred.copy()
    for k in range(a.folds):
        tr, te = fold != k, fold == k
        g = fit_gate(Frec[tr], np.stack([pred, pW], 1)[tr], true[tr], wts[tr])
        oof[te] = g(Frec[te], np.stack([pred, pW], 1)[te])[0]
    print(f"  {'gate {net, world} + recording features (OOF)':26s} {score(oof)[0]:.4f}  {score(oof)[1]}")
    if a.save_oof:
        pd.DataFrame(
            {"window_id": idx["window_id"].to_numpy(), "vx": oof[:, 0], "vy": oof[:, 1], "vz": oof[:, 2]}
        ).to_csv(a.save_oof, index=False, float_format="%.5f")

    if a.apply_test:
        gate = fit_gate(Frec, np.stack([pred, pW], 1), true, wts)
        tidx, tpred, tB, trB, tW, trW, tnoise = proposals("test", a.apply_test, L, stride)
        Ft = rec_features(tidx, tpred, tB, trB, tW, trW, tnoise)
        out, tw = gate(Ft, np.stack([tpred, tW], 1))
        print(
            f"test: mean world weight {tw[:, 1].mean():.3f}, windows with world weight > 0.5: {(tw[:, 1] > 0.5).mean():.3f}"
        )
        sample = pd.read_csv(Path(a.apply_test))  # keeps the submission row order
        o = pd.DataFrame(
            {"window_id": tidx["window_id"].to_numpy(), "vx": out[:, 0], "vy": out[:, 1], "vz": out[:, 2]}
        )
        o = o.set_index("window_id").loc[sample["window_id"]].reset_index()
        assert len(o) == len(sample) and np.isfinite(o[["vx", "vy", "vz"]].to_numpy()).all()
        o.to_csv(a.out, index=False, float_format="%.5f")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
