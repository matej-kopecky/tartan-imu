"""Score-progression chart for the README: private-leaderboard score of every late submission
(submissions/LOG.md), with the organizers' baseline, the 10th-place and the 1st-place scores for reference.
Writes docs/img/progress-light.png and docs/img/progress-dark.png (GitHub picks one by colour scheme).

    uv run python scripts/make_progress_chart.py
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
THEMES = {  # validated series colour per surface (dataviz reference palette, slot 1)
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e6e6e6",
        "series": "#257de0",
    },
    "dark": {
        "surface": "#0d1117",
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#2a2f36",
        "series": "#338ced",
    },
}
# short milestone labels for selected submissions (1-based order in LOG.md)
MILESTONES = {  # submission -> (label, text position)
    1: ("per-window CNN", (1.3, 0.405)),
    2: ("+ BiGRU over 64 s of context", (2.3, 0.345)),
    7: ("+ physics features,\n   drone time warp", (3.2, 0.185)),
    8: ("+ FiLM, 4 tokens/s, 400 epochs", (7.7, 0.268)),
    9: ("+ physics readout (world-law fits)", (8.3, 0.238)),
    11: ("+ rotor-drag smoother: 0.1580\n   (would rank 7th of 132)", (9.0, 0.197)),
}
REFS = [(0.456, "organizers' baseline 0.456"), (0.171, "10th place 0.171"), (0.1234, "1st place 0.123")]


def scores():
    rows = [
        line for line in (ROOT / "submissions/LOG.md").read_text().splitlines() if line.startswith("| 2026")
    ]
    return [float(re.search(r"\d\.\d+ / (\d\.\d+)", r).group(1)) for r in rows]


def draw(theme: str, ys: list[float]):
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=160)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    xs = list(range(1, len(ys) + 1))
    for y, label in REFS:
        ax.axhline(y, color=t["muted"], lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(len(ys) + 0.35, y, label, color=t["muted"], fontsize=8.5, va="center", ha="left")
    ax.plot(xs, ys, color=t["series"], lw=2, zorder=3)
    ax.scatter(xs, ys, s=42, color=t["series"], edgecolors=t["surface"], linewidths=2, zorder=4)
    for i, (label, pos) in MILESTONES.items():
        ax.annotate(
            label,
            (i, ys[i - 1]),
            xytext=pos,
            color=t["text"],
            fontsize=8.5,
            va="bottom",
            ha="left",
            arrowprops={"arrowstyle": "-", "color": t["muted"], "lw": 0.8, "shrinkA": 2, "shrinkB": 5},
        )
    ax.set_xlim(0.5, len(ys) + 0.3)
    ax.set_ylim(0.10, 0.47)
    ax.set_xticks(xs)
    ax.set_xlabel("late submission (in order)", color=t["muted"], fontsize=9)
    ax.set_ylabel("private leaderboard score (lower is better)", color=t["muted"], fontsize=9)
    ax.tick_params(colors=t["muted"], labelsize=8.5, length=0)
    ax.grid(axis="y", color=t["grid"], lw=0.8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(
        "TartanIMU: private-leaderboard score of each late submission",
        color=t["text"],
        fontsize=11,
        loc="left",
        pad=12,
    )
    fig.tight_layout()
    fig.subplots_adjust(right=0.80)
    out = ROOT / f"docs/img/progress-{theme}.png"
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    ys = scores()
    for theme in THEMES:
        draw(theme, ys)
