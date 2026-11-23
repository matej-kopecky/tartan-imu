"""Baseline 0: classical strapdown integration, no learning.

Variants scored on val (official scorer, per-platform breakdown):
  pure         static alignment + gyro attitude + single integration to velocity, v0 = 0
  leaky(tau)   same with a velocity leak; one tau for all platforms, chosen on train
  oracle-att   DIAGNOSTIC, not deployable: GT orientation + GT initial velocity, pure integration.
               Shows the drift from the accelerometer alone, with attitude solved perfectly.
Also prints the tilt (gravity-direction) error of the gyro-integrated attitude vs GT.

Writes experiments/integration/{val_report.txt, test_submission.csv} (best deployable variant).

    uv run python scripts/baseline_integration.py
"""

import numpy as np
import pandas as pd

from timu.data import FS, REPO, iter_trajs, load_index
from timu.integration import gyro_orientation, quat_to_R, strapdown_velocity, window_means
from timu.metric import build_solution, format_report, score_detailed

TAUS = (None, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0)
OUT = REPO / "experiments" / "integration"


def tau_name(t):
    return "pure" if t is None else f"leaky_tau{t:g}"


def run_split(split: str, oracle: bool):
    preds = {tau_name(t): [] for t in TAUS}
    if oracle:
        preds["oracle_att"] = []
    tilt = []
    for traj_id, platform, rows, z in iter_trajs(split):
        imu, wid, k = z["imu"].astype(np.float64), rows["window_id"].to_numpy(), rows["win_idx"].to_numpy()
        R = gyro_orientation(imu)
        for t, v in zip(TAUS, strapdown_velocity(imu, R, TAUS)):
            preds[tau_name(t)].append(np.column_stack([wid, window_means(v, k)]))
        if oracle:
            Rg = quat_to_R(z["quat"].astype(np.float64))
            f_w = np.einsum("nij,nj->ni", Rg, imu[:, :3])
            g_w = f_w.mean(0)  # world gravity reaction, estimated over the trajectory (diagnostic only)
            v_w = Rg[0] @ z["vel_body"][0] + np.cumsum((f_w - g_w) / FS, axis=0)
            preds["oracle_att"].append(
                np.column_stack([wid, window_means(np.einsum("nji,nj->ni", Rg, v_w), k)])
            )
            # "up" (direction of the gravity reaction) in the body frame: ours is world +z, GT's is g_w
            up_est = R[:, 2, :]
            up_gt = np.einsum("nji,j->ni", Rg, g_w / np.linalg.norm(g_w))
            ang = np.degrees(np.arccos(np.clip((up_est * up_gt).sum(1), -1, 1)))
            tilt.append(
                {"platform": platform, "tilt_10s": ang[min(len(ang) - 1, 10 * int(FS))], "tilt_end": ang[-1]}
            )
    subs = {
        name: pd.DataFrame(np.concatenate(p), columns=["window_id", "vx", "vy", "vz"]).astype(
            {"window_id": int}
        )
        for name, p in preds.items()
    }
    return subs, pd.DataFrame(tilt)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    print("== train: choose tau ==")
    train_subs, _ = run_split("train", oracle=False)
    sol_tr = build_solution("train")
    tr_scores = {name: score_detailed(s, sol_tr)["score"] for name, s in train_subs.items()}
    for name, s in tr_scores.items():
        print(f"  {name:16s} train score {s:10.4f}")
    best = min((n for n in tr_scores if n != "pure"), key=tr_scores.get)
    print(f"  best leaky on train: {best}")

    print("\n== val ==")
    val_subs, tilt = run_split("val", oracle=True)
    sol = build_solution("val")
    zero = val_subs["pure"].assign(vx=0.0, vy=0.0, vz=0.0)
    report = []
    table = []
    for name, s in [("all_zeros", zero)] + list(val_subs.items()):
        d = score_detailed(s, sol)
        pp = d["per_platform"]
        table.append(
            {
                "variant": name,
                "val_score": d["score"],
                "AVE": d["AVE"],
                "ATE20": d["ATE20"],
                **{f"AVE_{p}": pp.loc[p, "AVE"] for p in pp.index},
            }
        )
        report.append(f"--- {name}\n{format_report(d)}\n")
    table = pd.DataFrame(table)
    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))
    print("\nTilt error of gyro-integrated attitude vs GT (degrees, median per platform)")
    print(tilt.groupby("platform")[["tilt_10s", "tilt_end"]].median().round(1).to_string())

    (OUT / "val_report.txt").write_text(
        table.round(5).to_string(index=False)
        + "\n\n"
        + "\n".join(report)
        + "\ntilt (deg, median):\n"
        + tilt.groupby("platform")[["tilt_10s", "tilt_end"]].median().round(2).to_string()
        + "\n"
    )

    test_subs, _ = run_split("test", oracle=False)
    sub = test_subs[best]
    assert len(sub) == len(load_index("test"))
    sub.to_csv(OUT / f"test_submission_{best}.csv", index=False)
    print(f"\nwrote {OUT / f'test_submission_{best}.csv'}")


if __name__ == "__main__":
    main()
