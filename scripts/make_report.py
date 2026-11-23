"""Build reports/overview.html: data, model diagnostics and experiment tracking in one offline page.

Self-contained (plotly.js and all data inlined), light/dark aware. Re-run after new experiments:

    uv run python scripts/make_report.py && xdg-open reports/overview.html

Runs are every experiments/<name>/ with a log.csv; colours follow the run (chronological slot order).
Model comparison (section 2) uses the best finished window-* run vs the best finished ctx-* run on val.
"""

import datetime as dt
import html
import json
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from timu import official_metric as official
from timu.data import FS, PLATFORMS, REPO, WIN, load_index, load_traj
from timu.metric import load_solution, score_detailed

OUT = REPO / "reports" / "overview.html"
EXP = REPO / "experiments"

# Palette: dataviz reference instance (validated: slots 1-4 adjacent, both modes; slots 1-3 all-pairs).
PAL = {
    "light": {
        "surface": "#fcfcfb",
        "page": "#f9f9f7",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
        "s": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"],
    },
    "dark": {
        "surface": "#1a1a19",
        "page": "#0d0d0d",
        "ink": "#f0efec",
        "ink2": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#383835",
        "s": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"],
    },
}
L = PAL["light"]
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
PLAT_LABEL = {"car": "Car", "dog": "Dog (legged)", "drone": "Drone", "human": "Human"}


def color(role: str, mode: str = "light") -> str:
    P = PAL[mode]
    if role.startswith("s"):
        return P["s"][int(role[1:]) - 1]
    return P[role]


def tr(trace, role):
    """Attach a colour role (resolved per theme in the page) and the light colour."""
    c = color(role)
    trace.meta = {"role": role}
    if isinstance(trace, go.Bar):
        trace.marker.color = c
    else:
        trace.line.color = c
        trace.marker.color = c
    return trace


def style(fig, height, hovermode="x unified", legend=True):
    fig.update_layout(
        template="none",
        height=height,
        autosize=True,
        hovermode=hovermode,
        margin={"l": 56, "r": 16, "t": 72 if legend else 32, "b": 40},
        paper_bgcolor=L["surface"],
        plot_bgcolor=L["surface"],
        font={"family": FONT, "size": 12, "color": L["ink2"]},
        hoverlabel={
            "bgcolor": L["surface"],
            "bordercolor": L["axis"],
            "font": {"family": FONT, "color": L["ink"]},
        },
        legend={
            "orientation": "h",
            "x": 0,
            "y": 1,
            "yref": "container",
            "yanchor": "top",
            "font": {"color": L["ink2"]},
        },
        showlegend=legend,
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=L["grid"],
        gridwidth=1,
        zeroline=False,
        showline=True,
        linecolor=L["axis"],
        ticks="",
        tickfont={"color": L["muted"]},
        showspikes=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=L["grid"],
        gridwidth=1,
        zeroline=False,
        showline=False,
        ticks="",
        tickfont={"color": L["muted"]},
    )
    for a in fig.layout.annotations:
        a.font = {"family": FONT, "size": 12, "color": L["ink2"]}
    return fig


def line(x, y, name, role, group=None, show=True, width=2, mode="lines", hover=None):
    t = go.Scatter(
        x=x,
        y=y,
        name=name,
        mode=mode,
        legendgroup=group or name,
        showlegend=show,
        line={"width": width, "shape": "linear"},
        marker={"size": 8},
        hovertemplate=hover or "%{y:.3f}",
    )
    return tr(t, role)


# ----------------------------------------------------------------------------- data section


def fig_raw_imu():
    val = load_index("val")
    speed = np.linalg.norm(val[["vx", "vy", "vz"]].to_numpy(), axis=1)
    fig = make_subplots(
        rows=2,
        cols=4,
        shared_xaxes=True,
        vertical_spacing=0.08,
        horizontal_spacing=0.05,
        subplot_titles=[PLAT_LABEL[p] for p in PLATFORMS] + [""] * 4,
    )
    picks = {}
    for c, p in enumerate(PLATFORMS, 1):
        m = (val["platform"] == p).to_numpy()
        med = np.quantile(speed[m], 0.75)  # a typical moving speed (the median second is often standing)
        cand = val[m & (val["win_idx"] >= 5)].copy()
        cand["d"] = np.abs(speed[cand.index] - med)
        row = cand.sort_values("d").iloc[0]
        z = load_traj("val", row["traj_id"], p)
        a = int(row["win_idx"]) * WIN
        seg = z["imu"][a : a + 3 * WIN]
        t = np.arange(len(seg)) / FS
        picks[p] = (row["traj_id"], int(row["win_idx"]), float(speed[row.name]))
        for i, ax in enumerate("xyz"):
            fig.add_trace(
                line(
                    t,
                    seg[:, i],
                    f"{ax} axis",
                    f"s{i + 1}",
                    group=ax,
                    show=c == 1,
                    width=1.5,
                    hover=f"{ax}: %{{y:.2f}} m/s²",
                ),
                row=1,
                col=c,
            )
            fig.add_trace(
                line(
                    t,
                    seg[:, 3 + i],
                    f"{ax} axis",
                    f"s{i + 1}",
                    group=ax,
                    show=False,
                    width=1.5,
                    hover=f"{ax}: %{{y:.2f}} rad/s",
                ),
                row=2,
                col=c,
            )
    style(fig, 520)
    fig.update_yaxes(title_text="accelerometer (m/s²)", row=1, col=1)
    fig.update_yaxes(title_text="gyroscope (rad/s)", row=2, col=1)
    fig.update_xaxes(title_text="seconds", row=2)
    note = "; ".join(
        f"{PLAT_LABEL[p]}: {t} at {k} s, true speed {s:.2f} m/s" for p, (t, k, s) in picks.items()
    )
    return fig, note


def fig_speed_dist():
    tr_, va = load_index("train"), load_index("val")
    fig = make_subplots(
        rows=1, cols=4, subplot_titles=[PLAT_LABEL[p] for p in PLATFORMS], horizontal_spacing=0.05
    )
    rows = []
    for c, p in enumerate(PLATFORMS, 1):
        s_tr = np.linalg.norm(tr_.loc[tr_.platform == p, ["vx", "vy", "vz"]].to_numpy(), axis=1)
        s_va = np.linalg.norm(va.loc[va.platform == p, ["vx", "vy", "vz"]].to_numpy(), axis=1)
        hi = np.quantile(np.concatenate([s_tr, s_va]), 0.995)
        bins = np.linspace(0, hi, 41)
        for s, name, role in [(s_tr, "train", "s1"), (s_va, "val", "s2")]:
            h, _ = np.histogram(s, bins=bins, density=True)
            fig.add_trace(
                go.Scatter(
                    x=bins,
                    y=np.append(h, h[-1]),
                    name=name,
                    legendgroup=name,
                    showlegend=c == 1,
                    mode="lines",
                    line={"width": 2, "shape": "hv"},
                    hovertemplate=f"{name}: %{{y:.3f}}",
                ),
                row=1,
                col=c,
            )
            tr(fig.data[-1], role)
        for split, s, idx in [("train", s_tr, tr_), ("val", s_va, va)]:
            sub = idx[idx.platform == p]
            rows.append(
                {
                    "platform": PLAT_LABEL[p],
                    "split": split,
                    "recordings": sub.traj_id.nunique(),
                    "hours": len(sub) / 3600,
                    "median speed": np.median(s),
                    "95th pct speed": np.quantile(s, 0.95),
                    "max speed": s.max(),
                }
            )
    style(fig, 300)
    fig.update_xaxes(title_text="speed (m/s)")
    fig.update_yaxes(title_text="density", col=1)
    return fig, pd.DataFrame(rows)


def fig_paths():
    va = load_index("val")
    fig = make_subplots(
        rows=2,
        cols=4,
        horizontal_spacing=0.06,
        vertical_spacing=0.12,
        subplot_titles=[f"panel {i}" for i in range(8)],
    )  # placeholders, replaced below
    titles = []
    for c, p in enumerate(PLATFORMS, 1):
        lens = va[va.platform == p].groupby("traj_id").size().sort_values()
        picks = [lens.index[len(lens) // 2], lens.index[-1]]
        for r, tid in enumerate(picks, 1):
            z = load_traj("val", tid, p)
            pos = z["pos"][::100]
            dist = np.linalg.norm(np.diff(z["pos"][::20], axis=0), axis=1).sum()
            fig.add_trace(
                line(pos[:, 0], pos[:, 1], "path", "s1", show=False, hover="x %{x:.1f} m, y %{y:.1f} m"),
                row=r,
                col=c,
            )
            fig.add_trace(
                line(pos[:1, 0], pos[:1, 1], "start", "s1", show=False, mode="markers", hover="start"),
                row=r,
                col=c,
            )
            titles.append(
                (r, c, f"{PLAT_LABEL[p]} · {tid} · {len(z['ts']) / FS / 60:.1f} min · {dist:.0f} m")
            )
    for r, c, t in titles:
        fig.layout.annotations[(r - 1) * 4 + c - 1].text = t
    style(fig, 620, hovermode="closest")
    for i in range(1, 9):
        fig.layout[f"yaxis{'' if i == 1 else i}"].update(scaleanchor=f"x{'' if i == 1 else i}", scaleratio=1)
    return fig


# ----------------------------------------------------------------------------- runs


def list_runs():
    runs = [d for d in EXP.iterdir() if (d / "log.csv").exists()]
    runs.sort(key=lambda d: (d / "config.json").stat().st_mtime)
    return {
        d.name: {
            "dir": d,
            "role": f"s{min(i, 7) + 1}",
            "log": pd.read_csv(d / "log.csv"),
            "done": (d / "val_pred.csv").exists(),
        }
        for i, d in enumerate(runs)
    }


def lb_scores():
    out = {}
    path = REPO / "submissions" / "LOG.md"
    for ln in path.read_text().splitlines():
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if len(cells) == 4 and ":" in cells[2]:
            nums = re.findall(r"\d+\.\d+", cells[3])
            if len(nums) >= 2:
                out[cells[2].split(":")[0]] = (float(nums[0]), float(nums[1]))
    return out


def fig_epochs(runs):
    fig = go.Figure()
    for name, r in runs.items():
        lg = r["log"]
        fig.add_trace(
            line(
                lg["epoch"],
                lg["val_score"],
                name + ("" if r["done"] else " (running)"),
                r["role"],
                hover=f"{name}: %{{y:.4f}}",
            )
        )
    style(fig, 340)
    fig.update_xaxes(title_text="epoch")
    fig.update_yaxes(title_text="val score (lower is better)")
    return fig


def fig_platform_bars(results, runs):
    fig = go.Figure()
    for name, d in results.items():
        pp = d["per_platform"]
        fig.add_trace(
            tr(
                go.Bar(
                    x=[PLAT_LABEL[p] for p in PLATFORMS],
                    y=[pp.loc[p, "score"] for p in PLATFORMS],
                    name=name,
                    hovertemplate=f"{name}: %{{y:.3f}}<extra></extra>",
                ),
                runs[name]["role"],
            )
        )
    style(fig, 340, hovermode="closest")
    k = max(1, len(results))
    fig.update_layout(barmode="group", bargap=max(0.3, 1 - 24 * k / 270), bargroupgap=0.15, barcornerradius=4)
    fig.update_yaxes(title_text="platform score (val)")
    return fig


# ----------------------------------------------------------------------------- model diagnostics


def merged(sol, sub):
    m = sol.merge(sub.rename(columns={"vx": "px", "vy": "py", "vz": "pz"}), on="window_id")
    return m.sort_values(["traj_id", "win_idx"]).reset_index(drop=True)


def traj_cost(d):
    """Each trajectory's share of the total val score (how the macro average weights it)."""
    pt = d["per_traj"].copy()
    n = pt.groupby("platform")["traj_id"].transform("size")
    pt["cost"] = (
        official.W_AVE * pt["AVE"] / official.AVE_REF + official.W_ATE * pt["ATE20"] / official.ATE_REF
    ) / (4 * n)
    pt["share"] = pt["cost"] / d["score"]
    return pt


def fig_timeseries(m_cnn, m_gru, tid, names, roles):
    a, b = m_cnn[m_cnn.traj_id == tid], m_gru[m_gru.traj_id == tid]
    t = a["win_idx"].to_numpy() + 0.5
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05)
    for r, (gt, pc, lab) in enumerate(
        [("vx_gt", "px", "body x"), ("vy_gt", "py", "body y"), ("vz_gt", "pz", "body z")], 1
    ):
        fig.add_trace(line(t, a[gt], "truth", "ink2", show=r == 1, hover="truth %{y:.2f}"), row=r, col=1)
        fig.add_trace(
            line(t, a[pc], names[0], roles[0], show=r == 1, width=1.5, hover=f"{names[0]} %{{y:.2f}}"),
            row=r,
            col=1,
        )
        fig.add_trace(
            line(t, b[pc], names[1], roles[1], show=r == 1, width=1.5, hover=f"{names[1]} %{{y:.2f}}"),
            row=r,
            col=1,
        )
        fig.update_yaxes(title_text=f"{lab} (m/s)", row=r, col=1)
    style(fig, 560)
    fig.update_xaxes(title_text="seconds", row=3, col=1)
    if t[-1] > 150:
        fig.update_xaxes(range=[0, 120])
    fig.update_xaxes(
        showspikes=True, spikemode="across", spikethickness=1, spikecolor=L["axis"], spikedash="solid"
    )
    return fig


def seg_path(g, cols):
    R = official._quat_to_R(g[["qx", "qy", "qz", "qw"]].to_numpy(float))
    v = g[list(cols)].to_numpy(float)
    P = np.cumsum(np.einsum("mij,mj->mi", R, v) * g["dt"].to_numpy(float)[:, None], axis=0)
    Q = g[["gx", "gy", "gz"]].to_numpy(float)
    Rr, t = official._umeyama_align(P, Q)
    Pa = P @ Rr.T + t
    return Pa, float(np.sqrt(np.mean(np.sum((Pa - Q) ** 2, axis=1))))


def fig_segment(m_cnn, m_gru, tid, names, roles):
    a, b = m_cnn[m_cnn.traj_id == tid], m_gru[m_gru.traj_id == tid]
    Q = a[["gx", "gy", "gz"]].to_numpy(float)
    bounds = official._segment_bounds(Q)
    errs = [seg_path(b.iloc[s : e + 1], ("px", "py", "pz"))[1] for s, e in bounds]
    k = int(np.argsort(errs)[len(errs) // 2])
    s, e = bounds[k]
    q = Q[s : e + 1, :2]
    c0 = q.mean(0)
    _, _, vt = np.linalg.svd(q - c0, full_matrices=False)  # display only: main direction -> horizontal
    rot = lambda xy: (xy[:, :2] - c0) @ vt.T
    fig = go.Figure()
    qr = rot(q)
    fig.add_trace(line(qr[:, 0], qr[:, 1], "truth", "ink2", hover="truth"))
    for m, name, role in [(a, names[0], roles[0]), (b, names[1], roles[1])]:
        Pa, rms = seg_path(m.iloc[s : e + 1], ("px", "py", "pz"))
        pr = rot(Pa)
        fig.add_trace(line(pr[:, 0], pr[:, 1], f"{name} · {rms:.2f} m RMS", role, hover=name))
    style(fig, 380, hovermode="closest")
    fig.update_xaxes(title_text="along the stretch (m)")
    fig.update_yaxes(title_text="across (m)", scaleanchor="x", scaleratio=1)
    return fig, f"segment {k + 1} of {len(bounds)} (the median one for {names[1]}), {e - s + 1} seconds"


def fig_err_vs_speed(m_cnn, m_gru, names, roles):
    fig = make_subplots(
        rows=1, cols=4, subplot_titles=[PLAT_LABEL[p] for p in PLATFORMS], horizontal_spacing=0.05
    )
    rows = []
    for c, p in enumerate(PLATFORMS, 1):
        a, b = m_cnn[m_cnn.platform == p], m_gru[m_gru.platform == p]
        sp = np.linalg.norm(a[["vx_gt", "vy_gt", "vz_gt"]].to_numpy(), axis=1)
        edges = np.unique(np.quantile(sp, np.linspace(0, 1, 9)))
        bin_ = np.clip(np.digitize(sp, edges[1:-1]), 0, len(edges) - 2)
        xs = [sp[bin_ == i].mean() for i in range(len(edges) - 1)]
        fig.add_trace(
            line(xs, xs, "predicting zero", "muted", show=c == 1, width=1, hover="zero: %{y:.2f}"),
            row=1,
            col=c,
        )
        for m, name, role in [(a, names[0], roles[0]), (b, names[1], roles[1])]:
            err = np.linalg.norm(
                m[["px", "py", "pz"]].to_numpy() - m[["vx_gt", "vy_gt", "vz_gt"]].to_numpy(), axis=1
            )
            ys = [err[bin_ == i].mean() for i in range(len(edges) - 1)]
            fig.add_trace(
                line(xs, ys, name, role, show=c == 1, mode="lines+markers", hover=f"{name}: %{{y:.3f}}"),
                row=1,
                col=c,
            )
            for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
                rows.append(
                    {
                        "platform": PLAT_LABEL[p],
                        "model": name,
                        "speed bin": i + 1,
                        "mean speed": x,
                        "mean error": y,
                        "windows": int((bin_ == i).sum()),
                    }
                )
    style(fig, 320)
    fig.update_xaxes(title_text="true speed (m/s)")
    fig.update_yaxes(title_text="mean error (m/s)", col=1)
    return fig, pd.DataFrame(rows)


# ----------------------------------------------------------------------------- page


def table_html(df, fmt=None, caption=None):
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = []
    for _, r in df.iterrows():
        tds = []
        for c in df.columns:
            v = r[c]
            s = (
                fmt[c].format(v)
                if c in fmt and isinstance(v, (int, float, np.floating, np.integer))
                else str(v)
            )
            num = isinstance(v, (int, float, np.floating, np.integer))
            tds.append(f'<td class="{"num" if num else ""}">{html.escape(s)}</td>')
        body.append("<tr>" + "".join(tds) + "</tr>")
    cap = f"<caption>{html.escape(caption)}</caption>" if caption else ""
    return f'<div class="tbl"><table>{cap}<thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def details(summary, inner):
    return f"<details><summary>{html.escape(summary)}</summary>{inner}</details>"


def chart(fid):
    return f'<div class="chart" id="{fid}"></div>'


def main():
    figs, parts = {}, []

    def put(fid, fig):
        figs[fid] = json.loads(fig.to_json())

    runs = list_runs()
    lb = lb_scores()
    sol = load_solution("val")
    results = {
        n: score_detailed(pd.read_csv(r["dir"] / "val_pred.csv"), sol) for n, r in runs.items() if r["done"]
    }
    win_runs = [n for n in results if n.startswith("window")]
    ctx_runs = [n for n in results if n.startswith("ctx")]
    best_win = min(win_runs, key=lambda n: results[n]["score"])
    best_ctx = min(ctx_runs, key=lambda n: results[n]["score"]) if ctx_runs else best_win
    names = [best_win, best_ctx]
    roles = [runs[n]["role"] for n in names]
    best_run = min(results, key=lambda n: results[n]["score"])
    best_lb = min(lb.items(), key=lambda kv: kv[1][1]) if lb else None

    # --- tiles
    tiles = [
        ("Best val score", f"{results[best_run]['score']:.3f}", best_run),
        (
            "Best private leaderboard",
            f"{best_lb[1][1]:.3f}" if best_lb else "—",
            f"{best_lb[0]} · public {best_lb[1][0]:.3f}" if best_lb else "no submission yet",
        ),
        ("All-zeros on val", "1.015", "the do-nothing reference"),
        ("Final leaderboard", "0.123", "1st place private · median 0.300"),
    ]
    parts.append(
        '<div class="tiles">'
        + "".join(
            f'<div class="tile"><div class="tl">{html.escape(a)}</div><div class="tv">{html.escape(b)}</div>'
            f'<div class="ts">{html.escape(c)}</div></div>'
            for a, b, c in tiles
        )
        + "</div>"
    )

    # --- 1 data
    f, note = fig_raw_imu()
    put("raw", f)
    f2, stats = fig_speed_dist()
    put("speed", f2)
    put("paths", fig_paths())
    parts.append(f"""
<section><h2>1 · The data</h2>
<h3>Three seconds of raw sensor data per platform</h3>
<p class="cap">What the model sees. Top row: accelerometer (gravity included, so one axis sits near ±9.8;
the human sensor hangs with its y axis pointing down); bottom row: gyroscope. Each excerpt is from a val recording
moving at that platform's 75th-percentile speed. Notice the sharp foot impacts of the dog, the sway of the walking person,
the smooth drone flight, and how little the steadily driving car shows: almost flat lines, which is why one second
on its own cannot reveal how fast it is going.</p>
{chart("raw")}<p class="fine">{html.escape(note)}</p>
<h3>How fast each platform moves, train vs val</h3>
<p class="cap">Distribution of the per-second speed (x axis cut at the 99.5th percentile). Drones are by far
the fastest; the "car" is a slow ground vehicle, almost always under 1.3 m/s. Dog and human spend a lot of time
standing still (the spike at zero). Train and val look alike at this level.</p>
{chart("speed")}
{details("Table: recordings, hours and speeds per platform", table_html(stats, {"hours": "{:.1f}", "median speed": "{:.2f}", "95th pct speed": "{:.2f}", "max speed": "{:.2f}"}))}
<h3>What the paths look like (top-down, val)</h3>
<p class="cap">Ground-truth paths seen from above: per platform a median-length recording (top) and the
longest one (bottom). Dot marks the start.</p>
{chart("paths")}
</section>""")

    # --- 2 models
    m_cnn = merged(sol, pd.read_csv(runs[best_win]["dir"] / "val_pred.csv"))
    m_gru = merged(sol, pd.read_csv(runs[best_ctx]["dir"] / "val_pred.csv"))
    cost = traj_cost(results[best_ctx])
    cost_cnn = traj_cost(results[best_win]).set_index("traj_id")
    picks = []
    for p in PLATFORMS:
        c = cost[cost.platform == p].sort_values("AVE")
        typical = c.iloc[len(c) // 2]["traj_id"]
        hardest = c.sort_values("cost").iloc[-1]["traj_id"]
        picks += (
            [(typical, p, "typical"), (hardest, p, "hardest")]
            if hardest != typical
            else [(typical, p, "typical")]
        )
    opts = []
    seg_notes = {}
    for tid, p, kind in picks:
        put(f"ts_{tid}", fig_timeseries(m_cnn, m_gru, tid, names, roles))
        fs, seg_notes[tid] = fig_segment(m_cnn, m_gru, tid, names, roles)
        put(f"seg_{tid}", fs)
        n = int((sol.traj_id == tid).sum())
        opts.append(f'<option value="{tid}">{PLAT_LABEL[p]} · {kind} · {tid} · {n} s</option>')
    f3, ev = fig_err_vs_speed(m_cnn, m_gru, names, roles)
    put("errspeed", f3)
    worst = cost.sort_values("cost", ascending=False).head(10).copy()
    worst["duration (s)"] = [int((sol.traj_id == t).sum()) for t in worst.traj_id]
    worst["mean speed"] = [
        np.linalg.norm(sol.loc[sol.traj_id == t, ["vx_gt", "vy_gt", "vz_gt"]].to_numpy(), axis=1).mean()
        for t in worst.traj_id
    ]
    worst["AVE window"] = [cost_cnn.loc[t, "AVE"] for t in worst.traj_id]
    worst["ATE20 window"] = [cost_cnn.loc[t, "ATE20"] for t in worst.traj_id]
    worst = worst.rename(
        columns={
            "traj_id": "recording",
            "AVE": "AVE context",
            "ATE20": "ATE20 context",
            "share": "share of score",
        }
    )
    worst["share of score"] = worst["share of score"] * 100
    worst["platform"] = worst["platform"].map(PLAT_LABEL)
    worst = worst[
        [
            "recording",
            "platform",
            "duration (s)",
            "mean speed",
            "AVE window",
            "AVE context",
            "ATE20 window",
            "ATE20 context",
            "share of score",
        ]
    ]
    fmt = {c: "{:.2f}" for c in worst.columns if c not in ("recording", "platform", "duration (s)")}
    fmt["share of score"] = "{:.1f} %"
    parts.append(f"""
<section><h2>2 · What the models get right and wrong (val)</h2>
<p class="cap">Comparing <b>{html.escape(names[0])}</b> (one second at a time, val {results[names[0]]["score"]:.3f})
with <b>{html.escape(names[1])}</b> (bidirectional GRU over neighbouring seconds, val {results[names[1]]["score"]:.3f}).</p>
<div class="ctl"><label for="rec">Recording</label><select id="rec">{"".join(opts)}</select></div>
<h3>Predicted vs true velocity over time</h3>
<p class="cap">Velocity per second along the sensor's own x, y and z axes (for the car x is forward; the human sensor
hangs with y down and some drone sensors are pitched ~45°, so the axes are not forward/sideways/up in general).
Long recordings open on their first two minutes; drag to zoom, double-click to see the whole recording.</p>
{chart("ts")}
<h3>The path view: one 20 m stretch, as the score sees it</h3>
<p class="cap">The trajectory half of the score: velocities are integrated into a path with the true orientation,
the path is rotated and shifted to fit the true one as well as possible (no stretching), and the leftover distance
is the error. Shown: <span id="segnote"></span>.</p>
{chart("seg")}
<h3>Error vs true speed</h3>
<p class="cap">Mean per-second error in eight equal-count speed bins. The grey line is what predicting zero would
cost (the error equals the speed), so the gap below it is what the model has learned.</p>
{chart("errspeed")}
{details("Table: error per speed bin", table_html(ev, {"mean speed": "{:.2f}", "mean error": "{:.3f}"}))}
<h3>The ten recordings that cost the most</h3>
<p class="cap">Share of the {html.escape(names[1])} val score each recording accounts for ("window" =
{html.escape(names[0])}, "context" = {html.escape(names[1])}; AVE in m/s, ATE20 in m). Each platform is 25 % of the score,
split equally between its recordings: one of the 7 human recordings weighs about 7× one of the 48 drone clips,
which is why single car and human recordings top this list although drone is the weakest platform overall.</p>
{table_html(worst, fmt)}
</section>""")

    # --- 3 experiments
    put("epochs", fig_epochs(runs))
    put("platbars", fig_platform_bars(results, runs))
    rt = []
    for n, d in results.items():
        pp = d["per_platform"]
        pub, priv = lb.get(n, (None, None))
        rt.append(
            {
                "run": n,
                "val score": d["score"],
                **{f"AVE {p}": pp.loc[p, "AVE"] for p in PLATFORMS},
                "LB public": "—" if pub is None else f"{pub:.3f}",
                "LB private": "—" if priv is None else f"{priv:.3f}",
            }
        )
    rt = pd.DataFrame(rt).sort_values("val score")
    parts.append(f"""
<section><h2>3 · Experiments</h2>
<h3>Val score per epoch</h3>
<p class="cap">Every training run, scored on val after each epoch with the official scorer.</p>
{chart("epochs")}
<h3>Score per platform, by run</h3>
<p class="cap">Each platform's share of the score (its four bars average to the run's total). Drone dominates.</p>
{chart("platbars")}
{table_html(rt, {c: "{:.3f}" for c in rt.columns if c not in ("run", "LB public", "LB private")})}
</section>""")

    page = PAGE.replace("__BODY__", "\n".join(parts))
    page = page.replace("__DATE__", dt.datetime.now().strftime("%Y-%m-%d %H:%M"))
    page = page.replace("__PAL__", json.dumps(PAL))
    page = page.replace("__FIGS__", json.dumps(figs).replace("</", "<\\/"))
    page = page.replace("__SEGNOTES__", json.dumps(seg_notes))
    page = page.replace("__PLOTLY__", get_plotlyjs())
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(page)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TartanIMU overview</title>
<style>
:root { color-scheme: light;
  --page:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781; --grid:#e1e0d9;
  --axis:#c3c2b7; --ring:rgba(11,11,11,0.10); }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) { color-scheme: dark;
  --page:#0d0d0d; --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --muted:#898781; --grid:#2c2c2a;
  --axis:#383835; --ring:rgba(255,255,255,0.10); } }
:root[data-theme="dark"] { color-scheme: dark;
  --page:#0d0d0d; --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --muted:#898781; --grid:#2c2c2a;
  --axis:#383835; --ring:rgba(255,255,255,0.10); }
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--ink); font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1280px; margin:0 auto; padding:24px 16px 64px; }
header { display:flex; justify-content:space-between; align-items:baseline; gap:16px; flex-wrap:wrap; }
h1 { font-size:22px; margin:0; font-weight:600; }
h2 { font-size:18px; font-weight:600; margin:40px 0 4px; padding-top:16px; border-top:1px solid var(--grid); }
h3 { font-size:15px; font-weight:600; margin:28px 0 2px; }
.sub, .cap, .fine { color:var(--ink2); }
.cap { margin:0 0 8px; max-width:900px; }
.fine { font-size:12px; color:var(--muted); margin:4px 0 0; }
button, select { font:inherit; color:var(--ink); background:var(--surface); border:1px solid var(--axis);
  border-radius:6px; padding:4px 10px; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin:20px 0 8px; }
.tile { background:var(--surface); border:1px solid var(--ring); border-radius:10px; padding:12px 14px; }
.tl { color:var(--ink2); font-size:13px; } .tv { font-size:26px; font-weight:600; } .ts { color:var(--muted); font-size:12px; }
.chart { background:var(--surface); border:1px solid var(--ring); border-radius:10px; padding:4px; min-height:200px; }
.ctl { display:flex; gap:8px; align-items:center; margin:12px 0; flex-wrap:wrap; }
.ctl select { max-width:100%; }
.tbl { overflow-x:auto; margin:8px 0; }
table { border-collapse:collapse; background:var(--surface); font-size:13px; }
caption { text-align:left; color:var(--ink2); padding:4px 0; }
th, td { padding:5px 10px; border-bottom:1px solid var(--grid); text-align:left; white-space:nowrap; }
th { color:var(--ink2); font-weight:600; }
td.num { text-align:right; font-variant-numeric:tabular-nums; }
details { margin:6px 0; } summary { cursor:pointer; color:var(--ink2); }
</style>
</head>
<body>
<main>
<header><div><h1>TartanIMU overview</h1>
<div class="sub">Post-deadline workspace · generated __DATE__ · val scored with the official scorer</div></div>
<button id="theme" type="button" aria-label="Switch colour theme">Theme: auto</button></header>
__BODY__
</main>
<script>__PLOTLY__</script>
<script>
const PAL = __PAL__;
const FIGS = __FIGS__;
const SEGNOTES = __SEGNOTES__;
const CONFIG = {responsive: true, displaylogo: false, modeBarButtonsToRemove: ['lasso2d', 'select2d']};
function mode() {
  const t = document.documentElement.dataset.theme;
  if (t === 'light' || t === 'dark') return t;
  return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}
function roleColor(P, r) { return r[0] === 's' && /^s\d$/.test(r) ? P.s[+r.slice(1) - 1] : P[r]; }
function themeFig(div) {
  if (!div || !div.data) return;
  const P = PAL[mode()];
  const lay = {paper_bgcolor: P.surface, plot_bgcolor: P.surface, 'font.color': P.ink2, 'legend.font.color': P.ink2,
               'hoverlabel.bgcolor': P.surface, 'hoverlabel.font.color': P.ink, 'hoverlabel.bordercolor': P.axis};
  for (const k of Object.keys(div.layout)) {
    if (/^[xy]axis\d*$/.test(k)) {
      lay[k + '.gridcolor'] = P.grid; lay[k + '.linecolor'] = P.axis; lay[k + '.tickfont.color'] = P.muted;
      lay[k + '.title.font.color'] = P.ink2; lay[k + '.spikecolor'] = P.axis;
    }
  }
  (div.layout.annotations || []).forEach((a, i) => { lay['annotations[' + i + '].font.color'] = P.ink2; });
  Plotly.relayout(div, lay);
  const idx = [], lc = [], mc = [];
  div.data.forEach((t, i) => { const r = t.meta && t.meta.role; if (r) { idx.push(i); lc.push(roleColor(P, r)); } });
  if (idx.length) Plotly.restyle(div, {'line.color': lc, 'marker.color': lc}, idx);
}
function draw(id, key) {
  const div = document.getElementById(id), f = FIGS[key];
  Plotly.newPlot(div, f.data, f.layout, CONFIG).then(themeFig);
}
for (const id of ['raw', 'speed', 'paths', 'errspeed', 'epochs', 'platbars']) draw(id, id);
const sel = document.getElementById('rec');
function showRec() {
  draw('ts', 'ts_' + sel.value); draw('seg', 'seg_' + sel.value);
  document.getElementById('segnote').textContent = SEGNOTES[sel.value];
}
sel.addEventListener('change', showRec); showRec();
const btn = document.getElementById('theme');
btn.addEventListener('click', () => {
  const cur = document.documentElement.dataset.theme || 'auto';
  const next = {auto: 'light', light: 'dark', dark: 'auto'}[cur];
  if (next === 'auto') delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = next;
  btn.textContent = 'Theme: ' + next;
  document.querySelectorAll('.chart').forEach(themeFig);
});
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => document.querySelectorAll('.chart').forEach(themeFig));
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
