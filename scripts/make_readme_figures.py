"""Figures for the README, each in a light and a dark variant (GitHub picks one by colour scheme).

    uv run python scripts/make_readme_figures.py            # all figures -> docs/img/
    uv run python scripts/make_readme_figures.py hero       # one figure

hero          the longest validation recording of each platform, integrated from the network's velocity
              (experiments/dilA_s0, trained on train only) with ground-truth orientation, as the metric does
architecture  the model along the time axis of one recording
ladder        private-leaderboard score after each idea (submissions/LOG.md)
social        1280x640 social preview PNG for the GitHub repository settings (from the hero data)
"""

import os
import re
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
RUN = "dilA_s0"  # the current network (dilated encoder), trained on train only, so validation is held out

THEMES = {
    "light": {
        "bg": "#ffffff",
        "ink": "#1f2328",
        "muted": "#59636e",
        "faint": "#d1d9e0",
        "panel": "#f6f8fa",
        "gt": "#9aa3ad",
        "accent": "#6a4ce2",
        "accent_soft": "#e7e2fb",
    },
    "dark": {
        "bg": "#0d1117",
        "ink": "#e6edf3",
        "muted": "#9198a1",
        "faint": "#30363d",
        "panel": "#151b23",
        "gt": "#5b636d",
        "accent": "#9887ef",
        "accent_soft": "#2a2546",
    },
}

mpl.rcParams.update(
    {
        "font.family": "IBM Plex Sans",
        "svg.fonttype": "path",
        "svg.hashsalt": "tartan-imu",  # stable ids, so unchanged figures give unchanged files
        "axes.unicode_minus": True,
    }
)


def save(fig, name: str, theme: str):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}-{theme}.svg"
    fig.savefig(path, facecolor=THEMES[theme]["bg"], metadata={"Date": None})
    if preview := os.environ.get("FIG_PREVIEW"):  # PNG copies to look at while editing
        fig.savefig(Path(preview) / f"{name}-{theme}.png", facecolor=THEMES[theme]["bg"], dpi=110)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------------------------- hero


def hero_data():
    from timu.metric import load_solution
    from timu.official_metric import _quat_to_R, _umeyama_align

    sol = load_solution("val")
    pred = pd.read_csv(ROOT / "experiments" / RUN / "val_pred.csv")
    pred = pred.rename(columns={"vx": "vx_pred", "vy": "vy_pred", "vz": "vz_pred"})
    df = sol.merge(pred, on="window_id", validate="1:1").sort_values(["traj_id", "win_idx"])
    out = {}
    for platform, gp in df.groupby("platform"):
        lengths = {
            tid: np.linalg.norm(np.diff(g[["gx", "gy", "gz"]].to_numpy(float), axis=0), axis=1).sum()
            for tid, g in gp.groupby("traj_id")
        }
        tid = max(lengths, key=lengths.get)  # the longest recording: a fixed rule, not a pick
        g = gp[gp.traj_id == tid]
        Q = g[["gx", "gy", "gz"]].to_numpy(float)
        R = _quat_to_R(g[["qx", "qy", "qz", "qw"]].to_numpy(float))
        v = g[["vx_pred", "vy_pred", "vz_pred"]].to_numpy(float)
        P = np.cumsum(np.einsum("mij,mj->mi", R, v) * g["dt"].to_numpy(float)[:, None], axis=0)
        Rr, t = _umeyama_align(P, Q)
        P = P @ Rr.T + t
        rms = float(np.sqrt(np.mean(np.sum((P - Q) ** 2, axis=1))))
        out[platform] = {
            "traj": tid,
            "Q": Q,
            "P": P,
            "length": lengths[tid],
            "rms": rms,
            "minutes": float(g["dt"].sum() / 60),
        }
    return out


def scale_bar_length(extent: float) -> float:
    for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500):
        if s >= extent / 6:
            return s
    return 1000


def hero(theme: str, data: dict):
    t = THEMES[theme]
    names = {"car": "Car", "dog": "Robot dog", "drone": "Drone", "human": "Person walking"}
    fig, axes = plt.subplots(1, 4, figsize=(9.2, 3.35), gridspec_kw={"wspace": 0.1})
    fig.patch.set_facecolor(t["bg"])
    for ax, platform in zip(axes, ("car", "dog", "drone", "human"), strict=True):
        d = data[platform]
        Q, P = d["Q"][:, :2], d["P"][:, :2]
        both = np.vstack([Q, P])
        c = (both.min(0) + both.max(0)) / 2  # centre of the bounding box
        Q, P = Q - c, P - c
        both = both - c
        half = 0.53 * np.ptp(both, axis=0).max()
        ax.set_facecolor(t["bg"])
        ax.plot(
            Q[:, 0], Q[:, 1], color=t["gt"], lw=2.8, solid_capstyle="round", solid_joinstyle="round", zorder=1
        )
        ax.plot(
            P[:, 0],
            P[:, 1],
            color=t["accent"],
            lw=1.1,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=2,
        )
        ax.scatter(*Q[0], s=34, color=t["ink"], zorder=3, linewidths=0)
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_aspect("equal")
        ax.axis("off")
        # scale bar under the panel, right-aligned (x in metres, y in axes units), so it never covers the path
        s = scale_bar_length(2 * half)
        tr = mpl.transforms.blended_transform_factory(ax.transData, ax.transAxes)
        ax.plot(
            [half - s, half],
            [-0.075, -0.075],
            color=t["muted"],
            lw=1.4,
            solid_capstyle="butt",
            transform=tr,
            clip_on=False,
        )
        ax.text(
            half - s / 2, -0.1, f"{s:g} m", color=t["muted"], fontsize=8, ha="center", va="top", transform=tr
        )
        ax.set_title(names[platform], color=t["ink"], fontsize=11.5, fontweight="bold", loc="left", pad=6)
        pct = 100 * d["rms"] / d["length"]
        ax.text(
            0,
            -0.04,
            f"{d['length']:,.0f} m in {d['minutes']:.0f} min\nerror {d['rms']:.1f} m RMS ({pct:.1f} %)",
            transform=ax.transAxes,
            color=t["muted"],
            fontsize=8.6,
            va="top",
            ha="left",
            linespacing=1.45,
        )
    # legend, drawn by hand so it sits on one line under the panels
    ly, x = 0.045, 0.02
    fig.lines.append(plt.Line2D([x, x + 0.025], [ly, ly], color=t["gt"], lw=2.8, transform=fig.transFigure))
    fig.text(x + 0.032, ly, "ground truth", color=t["muted"], fontsize=8.6, va="center")
    x = 0.15
    fig.lines.append(
        plt.Line2D([x, x + 0.025], [ly, ly], color=t["accent"], lw=1.4, transform=fig.transFigure)
    )
    fig.text(
        x + 0.032,
        ly,
        "path integrated from the predicted velocity",
        color=t["muted"],
        fontsize=8.6,
        va="center",
    )
    x = 0.48
    fig.lines.append(
        plt.Line2D(
            [x + 0.006], [ly], marker="o", markersize=5.5, color=t["ink"], lw=0, transform=fig.transFigure
        )
    )
    fig.text(x + 0.018, ly, "start", color=t["muted"], fontsize=8.6, va="center")
    fig.subplots_adjust(left=0.02, right=0.985, top=0.9, bottom=0.2)
    save(fig, "hero", theme)


def social(data: dict):
    """1280x640 PNG for the repository's social preview (uploaded by hand in the GitHub repo settings)."""
    t = THEMES["dark"]
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    fig.patch.set_facecolor(t["bg"])
    fig.text(
        0.045, 0.86, "One network, four bodies", color=t["ink"], fontsize=36, fontweight="bold", va="center"
    )
    fig.text(
        0.045,
        0.765,
        "Velocity from a raw IMU for a car, a robot dog, a drone and a walking person, with one set of weights",
        color=t["muted"],
        fontsize=15.5,
        va="center",
    )
    fig.text(
        0.045,
        0.70,
        "Kaggle TartanIMU Challenge, IROS 2026: late private score 0.155, would place 4th of 132",
        color=t["ink"],
        fontsize=15.5,
        va="center",
    )
    names = {"car": "Car", "dog": "Robot dog", "drone": "Drone", "human": "Person walking"}
    for i, platform in enumerate(("car", "dog", "drone", "human")):
        ax = fig.add_axes((0.045 + i * 0.235, 0.12, 0.205, 0.44))
        Q, P = data[platform]["Q"][:, :2], data[platform]["P"][:, :2]
        both = np.vstack([Q, P])
        c = (both.min(0) + both.max(0)) / 2
        Q, P, half = Q - c, P - c, 0.53 * np.ptp(both, axis=0).max()
        ax.set_facecolor(t["bg"])
        ax.plot(Q[:, 0], Q[:, 1], color=t["gt"], lw=3.4, solid_capstyle="round", solid_joinstyle="round")
        ax.plot(P[:, 0], P[:, 1], color=t["accent"], lw=1.4, solid_capstyle="round", solid_joinstyle="round")
        ax.scatter(*Q[0], s=46, color=t["ink"], zorder=3, linewidths=0)
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(names[platform], color=t["ink"], fontsize=15, fontweight="bold", loc="left", pad=8)
    ly = 0.06
    fig.lines.append(plt.Line2D([0.045, 0.07], [ly, ly], color=t["gt"], lw=3.4, transform=fig.transFigure))
    fig.text(0.077, ly, "ground truth", color=t["muted"], fontsize=12.5, va="center")
    fig.lines.append(
        plt.Line2D([0.18, 0.205], [ly, ly], color=t["accent"], lw=1.8, transform=fig.transFigure)
    )
    fig.text(
        0.212, ly, "path integrated from the predicted velocity", color=t["muted"], fontsize=12.5, va="center"
    )
    fig.text(
        0.955,
        ly,
        "github.com/silverhardliner/tartan-imu",
        color=t["muted"],
        fontsize=12.5,
        va="center",
        ha="right",
    )
    path = OUT / "social-preview.png"
    fig.savefig(path, facecolor=t["bg"], dpi=100, metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


# --------------------------------------------------------------------------------------------- ladder

STEPS = [  # (LOG.md row, label); each row's private score is read from the log
    (1, "Per-window 1D CNN"),
    (2, "Bidirectional GRU over 64 s of the recording"),
    (3, "Longer training on a GPU"),
    (4, "Strap-down integrals as inputs, 10 Hz head"),
    (5, "Sample recordings the way the metric weights them"),
    (6, "Train on train + validation"),
    (7, "World-frame features, gravity, drone time warp"),
    (8, "FiLM conditioning, 4 tokens per second"),
    (9, "Physics readout: world-law fits, learned gate"),
    (11, "600 epochs, 6th place's drone smoother"),
    (14, "Wider dilated encoder, 1.9 M parameters"),
]
REFS = [(0.456, "organizers' baseline"), (0.171, "10th place"), (0.1234, "1st place")]


def log_scores() -> list[float]:
    rows = [
        line for line in (ROOT / "submissions/LOG.md").read_text().splitlines() if line.startswith("| 2026")
    ]
    return [float(re.search(r"\d\.\d+ / (\d\.\d+)", r).group(1)) for r in rows]


def ladder(theme: str):
    t = THEMES[theme]
    scores = log_scores()
    ys = [scores[i - 1] for i, _ in STEPS]
    n = len(STEPS)
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["bg"])
    lo, hi = 0.10, 0.48
    for x, label in REFS:
        ax.plot([x, x], [-0.75, n - 0.45], color=t["faint"], lw=1.1, zorder=0)
        ax.text(
            x,
            -0.85,
            label,
            color=t["muted"],
            fontsize=8.5,
            va="bottom",
            ha="right" if x == max(r[0] for r in REFS) else "center",
        )
    for k, ((_, label), y) in enumerate(zip(STEPS, ys, strict=True)):
        ax.text(lo - 0.006, k, label, color=t["ink"], fontsize=9.6, va="center", ha="right")
        if k == 0:
            ax.scatter([y], [k], s=46, color=t["accent"], zorder=3, linewidths=0)
            continue
        prev = ys[k - 1]
        ax.barh(k, prev - y, left=y, height=0.56, color=t["accent"], linewidth=0, zorder=2)
        ax.plot(
            [prev, prev], [k - 1 + (0.28 if k > 1 else 0.1), k - 0.28], color=t["muted"], lw=0.8, zorder=1
        )
        ax.text(
            prev + 0.004,
            k,
            f"\u2212{prev - y:.3f}",
            color=t["muted"],
            fontsize=8.5,
            va="center",
            ha="left",
            bbox={"facecolor": t["bg"], "edgecolor": "none", "pad": 1},
        )
    ax.text(
        ys[-1] - 0.005,
        n - 1,
        f"{ys[-1]:.3f}",
        color=t["ink"],
        fontsize=9.6,
        fontweight="bold",
        va="center",
        ha="right",
    )
    ax.text(
        ys[0] + 0.007,
        0,
        f"{ys[0]:.3f}",
        color=t["ink"],
        fontsize=9.6,
        fontweight="bold",
        va="center",
        ha="left",
    )
    ax.set_xlim(lo, hi)
    ax.set_ylim(n - 0.4, -1.05)
    ax.set_yticks([])
    ax.set_xticks([0.1, 0.2, 0.3, 0.4])
    ax.tick_params(colors=t["muted"], labelsize=8.5, length=0)
    ax.set_xlabel("private-leaderboard score (lower is better)", color=t["muted"], fontsize=9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.subplots_adjust(left=0.43, right=0.98, top=0.96, bottom=0.12)
    save(fig, "ladder", theme)


# --------------------------------------------------------------------------------------- architecture


DIAGRAM_TRAJ, DIAGRAM_T0, DIAGRAM_W = "dog_val_0012", 300, 7  # a gait that stops and restarts


def diagram_data():
    """A real stretch of robot-dog IMU and the network's predicted velocity for the same windows."""
    from timu.data import load_index, load_traj

    imu = load_traj("val", DIAGRAM_TRAJ)["imu"][DIAGRAM_T0 * 200 : (DIAGRAM_T0 + DIAGRAM_W) * 200]
    idx = load_index("val")
    rows = idx[(idx.traj_id == DIAGRAM_TRAJ) & idx.win_idx.between(DIAGRAM_T0, DIAGRAM_T0 + DIAGRAM_W - 1)]
    pred = pd.read_csv(ROOT / "experiments" / RUN / "val_pred.csv").set_index("window_id")
    v = pred.loc[rows["window_id"], ["vx", "vy"]].to_numpy(float)
    return imu, v


def architecture(theme: str, imu: np.ndarray, v: np.ndarray):
    t = THEMES[theme]
    W = DIAGRAM_W
    k_hi = 5  # the window whose path through the model is highlighted
    fig, ax = plt.subplots(figsize=(9.4, 4.25))
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["bg"])
    ax.set_xlim(-3.15, W + 0.1)
    ax.set_ylim(-5.0, 1.0)
    ax.axis("off")

    def label(y, title, sub):
        ax.text(-3.1, y + 0.06, title, color=t["ink"], fontsize=10, fontweight="bold", va="bottom", ha="left")
        ax.text(-3.1, y, sub, color=t["muted"], fontsize=9, va="top", ha="left", linespacing=1.4)

    def down(x, y_from, y_to):
        ax.add_patch(
            FancyArrowPatch(
                (x, y_from),
                (x, y_to),
                arrowstyle="-|>",
                mutation_scale=7,
                color=t["muted"],
                lw=0.8,
                shrinkA=0,
                shrinkB=0,
            )
        )

    # raw IMU in 1 s windows
    y0 = 0.45
    label(y0 + 0.12, "Raw IMU, 200 Hz", "accelerometer and gyroscope,\ncut into 1 s windows")
    ax.add_patch(Rectangle((k_hi, y0 - 0.5), 1, 1.0, facecolor=t["accent_soft"], edgecolor="none", zorder=0))
    tt = np.linspace(0, W, len(imu))
    for ch, off in ((0, 0.27), (2, 0.0), (4, -0.27)):
        x = imu[:, ch] - imu[:, ch].mean()
        x = np.clip(x / (3 * x.std() + 1e-9), -1, 1) * 0.13
        ax.plot(tt, y0 + off + x, color=t["ink"], lw=0.5, alpha=0.85 if ch < 3 else 0.6)
    for k in range(W + 1):
        ax.plot([k, k], [y0 - 0.5, y0 + 0.5], color=t["faint"], lw=1)

    # window encoder: 4 tokens per window
    y1 = -0.95
    label(
        y1 + 0.26, "Window encoder", "gravity and strap-down features,\ndilated 1D CNN, 4 tokens per second"
    )
    for k in range(W):
        down(k + 0.5, y0 - 0.52, y1 + 0.45)
        for j in range(4):
            hi = k == k_hi
            ax.add_patch(
                FancyBboxPatch(
                    (k + 0.1 + j * 0.205, y1),
                    0.16,
                    0.4,
                    boxstyle="round,pad=0,rounding_size=0.035",
                    facecolor=t["accent"] if hi else t["panel"],
                    edgecolor=t["accent"] if hi else t["faint"],
                    lw=0.9,
                )
            )

    # bidirectional GRU band
    y2 = -2.35
    label(
        y2 + 0.36,
        "Bidirectional GRU",
        "reads 32 to 64 s of the same\nrecording in both directions,\nFiLM conditioning",
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.02, y2 - 0.33),
            W - 0.04,
            0.9,
            boxstyle="round,pad=0,rounding_size=0.1",
            facecolor=t["panel"],
            edgecolor=t["faint"],
            lw=0.9,
            zorder=0,
        )
    )
    for k in range(W):
        down(k + 0.5, y1 - 0.03, y2 + 0.57)
    for yy, (a, b), txt in (
        (y2 + 0.3, (0.25, W - 0.25), "past to future"),
        (y2 - 0.06, (W - 0.25, 0.25), "future to past"),
    ):
        ax.add_patch(
            FancyArrowPatch(
                (a, yy),
                (b, yy),
                arrowstyle="-|>",
                mutation_scale=11,
                color=t["ink"],
                lw=1.2,
                shrinkA=0,
                shrinkB=0,
            )
        )
        ax.text(
            W / 2,
            yy + 0.05,
            txt,
            color=t["muted"],
            fontsize=8.6,
            ha="center",
            va="bottom",
            bbox={"facecolor": t["panel"], "edgecolor": "none", "pad": 1.5},
        )

    # velocity per window: the network's real predictions for these windows (body frame, top view)
    y3 = -3.55
    label(y3 + 0.32, "Velocity heads", "mean body-frame velocity of\neach window, plus a 10 Hz head")
    vmax = np.abs(v).max()
    for k in range(W):
        down(k + 0.5, y2 - 0.35, y3 + 0.52)
        hi = k == k_hi
        c = t["accent"] if hi else t["ink"]
        dx, dy = v[k] / vmax * 0.36
        cx, cy = k + 0.5, y3 + 0.18
        if np.hypot(dx, dy) < 0.05:
            ax.scatter([cx], [cy], s=14, color=c, linewidths=0)
        else:
            ax.add_patch(
                FancyArrowPatch(
                    (cx - dx / 2, cy - dy / 2),
                    (cx + dx / 2, cy + dy / 2),
                    arrowstyle="-|>",
                    mutation_scale=10,
                    lw=1.6,
                    color=c,
                    shrinkA=0,
                    shrinkB=0,
                )
            )
        ax.text(
            cx,
            y3 - 0.1,
            f"{np.hypot(*v[k]):.1f} m/s",
            color=t["accent"] if hi else t["muted"],
            fontsize=8.6,
            ha="center",
            va="top",
        )

    # physics after the network
    y4 = -4.92
    label(y4 + 0.52, "Physics post-processing", "learned gate, rotor-drag model")
    ax.add_patch(
        FancyBboxPatch(
            (0.02, y4),
            W - 0.04,
            0.5,
            boxstyle="round,pad=0,rounding_size=0.08",
            facecolor=t["panel"],
            edgecolor=t["faint"],
            lw=0.9,
        )
    )
    ax.text(
        W / 2,
        y4 + 0.25,
        "a learned gate mixes the network with rigid world-frame motion fits over 16 s",
        color=t["ink"],
        fontsize=9.4,
        ha="center",
        va="center",
    )
    for k in range(W):
        down(k + 0.5, y3 - 0.4, y4 + 0.53)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    save(fig, "architecture", theme)


# ----------------------------------------------------------------------------------------------- main


def main(which: list[str]):
    which = which or ["hero", "ladder", "architecture", "social"]
    if "hero" in which or "social" in which:
        data = hero_data()
        for k, d in data.items():
            print(f"  {k}: {d['traj']} {d['length']:.0f} m {d['minutes']:.1f} min rms {d['rms']:.2f} m")
    if "hero" in which:
        for theme in THEMES:
            hero(theme, data)
    if "social" in which:
        social(data)
    if "ladder" in which:
        for theme in THEMES:
            ladder(theme)
    if "architecture" in which:
        imu, v = diagram_data()
        for theme in THEMES:
            architecture(theme, imu, v)


if __name__ == "__main__":
    main(sys.argv[1:])
