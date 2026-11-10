"""Render the three orbit benchmark figures from saved scores, without training."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "reference"
PAPER, INK, DIM, RULE = "#FAF9F5", "#132D38", "#485F68", "#D4DDDA"
TEAL, BLUE, ORANGE = "#007768", "#44649B", "#B45C2D"
MODELS = {"bank": "Bayesian bank", "transformer": "Transformer", "gru": "GRU", "robust": "Robust Kalman"}
COLORS = {"bank": TEAL, "transformer": BLUE, "gru": ORANGE}
MARGIN = 0.052


def page(number, category, title, subtitle):
    fig = plt.figure(figsize=(16, 9), facecolor=PAPER)
    fig.text(MARGIN, 0.937, "ORBIT TRACKING LAB", color=TEAL, weight="bold", fontsize=13)
    fig.text(0.948, 0.937, f"{category.upper()}   /   FIG. {number:02d}", ha="right", color=DIM, fontsize=12)
    line(fig, 0.052, 0.948, 0.913)
    fig.text(MARGIN, 0.820, title, color=INK, family="DejaVu Serif", fontsize=35)
    fig.text(MARGIN, 0.768, subtitle, color=DIM, fontsize=16)
    return fig


def line(fig, x, x2, y):
    fig.add_artist(Line2D((x, x2), (y, y), transform=fig.transFigure, color=RULE, lw=1))


def footer(fig, text, source):
    line(fig, MARGIN, 0.948, 0.125)
    fig.text(MARGIN, 0.085, text, fontsize=13, color=INK)
    fig.text(MARGIN, 0.040, source, fontsize=10.5, color=DIM)


def axes(fig, box):
    ax = fig.add_axes(box, facecolor=PAPER)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=12, pad=8, colors=DIM)
    ax.set_axisbelow(True)
    return ax


def section(fig, x, title):
    fig.text(x, 0.669, title, fontsize=13, weight="bold", color=INK)


def forecast(primary, confirmation):
    fig = page(
        1,
        "Observation policy",
        "Choosing the sighting reduced forecast error",
        "Each tracker gets one measurement. The forecast target is the satellite’s position one orbit later.",
    )
    ax = axes(fig, [0.183, 0.254, 0.357, 0.358])
    ax.set(xlim=(18, 37), ylim=(-0.63, 3.63), xticks=[20, 25, 30, 35])
    ax.set_yticks(range(4), list(reversed(MODELS.values())), color=INK, fontsize=14)
    ax.set_xlabel("3D position RMSE (km)   ·   lower is better", color=DIM, labelpad=15, fontsize=12)
    ax.grid(axis="x", color=RULE)
    section(fig, MARGIN, "PRIMARY TEST  /  256 ORBITS")
    for y, key in zip(range(3, -1, -1), MODELS, strict=True):
        m = primary["methods"][key]
        f = m["policies"][m["validation_fixed"]]["position_rmse_m"] / 1000
        a = m["policies"]["adaptive"]["position_rmse_m"] / 1000
        ax.plot([a, f], [y, y], color="#84A79F", lw=3, zorder=2)
        ax.scatter(f, y, s=85, color=PAPER, edgecolor=DIM, linewidth=1.7, zorder=3)
        ax.scatter(a, y, s=95, color=TEAL, zorder=3)
        for value, color in [(a, TEAL), (f, DIM)]:
            ax.annotate(
                f"{value:.2f}",
                (value, y),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=12,
                weight="bold",
                color=color,
            )
    ax.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", color=TEAL, label="Tracker chooses"),
            Line2D(
                [], [], marker="o", linestyle="none", color=DIM, markerfacecolor=PAPER, label="Fixed choice"
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.04, 1.12),
        ncol=2,
        frameon=False,
        fontsize=12,
        handletextpad=0.15,
    )
    bx = axes(fig, [0.630, 0.254, 0.310, 0.325])
    section(fig, 0.608, "BAYESIAN BANK  /  REPLICATION")
    bx.set(xlim=(-2, 9), ylim=(-0.66, 1.48), xticks=[-2, 0, 2, 4, 6, 8], yticks=[])
    bx.axvline(0, color=DIM, ls=(0, (3, 3)), lw=1)
    bx.grid(axis="x", color=RULE)
    bx.set_xlabel("Reduction in RMSE (km)   ·   positive is better", color=DIM, labelpad=15, fontsize=12)
    for y, data, label in [(1, primary, "Primary"), (0, confirmation, "Confirmation")]:
        diff = data["methods"]["bank"]["adaptive_minus_fixed"]
        gain = -diff["difference_m"] / 1000
        low, high = -np.array(diff["interval95_m"])[::-1] / 1000
        bx.plot([low, high], [y, y], color=TEAL, lw=3, solid_capstyle="round")
        bx.scatter(gain, y, color=TEAL, s=100, zorder=3)
        bx.text(-1.85, y + 0.22, f"{label}    {gain:.2f} km", fontsize=14, color=INK, weight="bold")
        bx.text(-1.85, y - 0.31, f"95% interval: {low:.2f} to {high:.2f} km", fontsize=12, color=DIM)
    footer(
        fig,
        "The confirmation estimate was smaller, and its interval includes zero. Bars show paired 95% bootstrap intervals over whole orbits.",
        "Source: LSQ_IOD synthetic benchmark · metrics.json and confirmation.json · 256 independent orbits × 3 causes per run · fixed look selected on validation.",
    )
    return fig


def roc(rows, key, policy, expected):
    modes, scores = [], []
    for row in rows:
        if row["mode"] == 0:
            continue
        result = row["before"][key] if policy == "no-look" else row["after"][key][row["choices"][key]]
        _, fault, burn = result["weights"]
        modes.append(row["mode"] == 2)
        scores.append(burn / max(fault + burn, np.finfo(float).tiny))
    modes, scores = np.asarray(modes), np.asarray(scores)
    order = np.argsort(-scores, kind="stable")
    labels = modes[order]
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(order) - 1]
    tpr = np.r_[0, labels.cumsum()[ends] / labels.sum()]
    fpr = np.r_[0, (~labels).cumsum()[ends] / (~labels).sum()]
    auc = float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2))
    np.testing.assert_allclose(auc, expected, rtol=0, atol=1e-12)
    return fpr, tpr


def discrimination(primary, confirmation, rows):
    fig = page(
        2,
        "Cause identification",
        "One more look separates a fault from a maneuver",
        "The two causes produce identical readings through the alert. Each tracker then buys one observation.",
    )
    ax = axes(fig, [0.115, 0.245, 0.41, 0.413])
    ax.set(xlim=(0, 1), ylim=(0, 1.016), xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(color=RULE, linewidth=0.8)
    ax.plot([0, 1], [0, 1], ls=":", color=DIM, lw=1.4)
    ax.set_xlabel("Sensor faults called maneuvers", color=INK, fontsize=13, labelpad=14)
    ax.set_ylabel("Maneuvers detected", color=INK, fontsize=13, labelpad=8)
    for k, ls in [("gru", "-."), ("transformer", "--"), ("bank", "-")]:
        for data, records in zip((primary, confirmation), rows, strict=True):
            policies = data["methods"][k]["policies"]
            roc(records, k, "no-look", policies["no-look"]["fault_vs_burn_auc"])
            x, y = roc(records, k, "adaptive", policies["adaptive"]["fault_vs_burn_auc"])
            if data is primary:
                ax.plot(x, y, lw=2.2, color=COLORS[k], ls=ls)
    section(fig, 0.595, "AREA UNDER THE ROC CURVE")
    for x, txt in [(0.595, "Tracker"), (0.828, "Primary"), (0.942, "Confirmation")]:
        fig.text(x, 0.601, txt, color=DIM, fontsize=12, ha="left" if x < 0.6 else "right")
    for y, key in zip([0.543, 0.468, 0.393, 0.318], ["bank", "transformer", "gru", None], strict=True):
        name = MODELS[key] if key else "Before the look"
        color = COLORS[key] if key else DIM
        fig.add_artist(
            Line2D(
                [0.595, 0.618],
                [y + 0.006] * 2,
                transform=fig.transFigure,
                color=color,
                lw=2.7,
                ls={"bank": "-", "gru": "-.", "transformer": "--", None: ":"}[key],
            )
        )
        fig.text(0.627, y, name, fontsize=14, color=INK)
        for x0, data in [(0.828, primary), (0.942, confirmation)]:
            val = data["methods"][key or "bank"]["policies"]["adaptive" if key else "no-look"][
                "fault_vs_burn_auc"
            ]
            fig.text(x0, y, f"{val:.3f}", ha="right", fontsize=15, color=color, weight="bold")
    fig.text(0.595, 0.225, "0.5 = chance ranking     ·     1.0 = perfect ranking", color=DIM, fontsize=12)
    footer(
        fig,
        "Curves show the primary test across decision thresholds. Each tracker uses its own observation policy, chosen to minimize position error.",
        "Source: LSQ_IOD episode scores · 256 maneuvers paired with 256 faults per run · ordinary coasts excluded · ranking score: burn probability conditional on burn or fault.",
    )
    return fig


def calibration(primary, confirmation):
    fig = page(
        3,
        "Position uncertainty",
        "Wider regions still missed some maneuvers",
        "How often did the Bayesian tracker’s nominal 90% region contain the true position one orbit later?",
    )
    p = primary["methods"]["bank"]["policies"]["adaptive"]
    q = confirmation["methods"]["bank"]["policies"]["adaptive"]
    ax = axes(fig, [0.108, 0.250, 0.469, 0.409])
    ax.set(xlim=(0, 8.1), ylim=(0, 108), xticks=[0, 2, 4, 6, 8], yticks=[0, 25, 50, 75, 100])
    ax.grid(axis="y", color=RULE)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.axhline(90, color=DIM, ls=(0, (3, 4)), lw=1.4)
    ax.text(0.14, 92.5, "90% target", color=DIM, fontsize=11)
    ax.set_ylabel("Coverage during maneuvers", fontsize=13, color=INK)
    ax.set_xlabel("Median equivalent radius across all causes (km)", fontsize=13, color=INK, labelpad=14)
    modes = ("raw", "pooled", "worst_mode")
    xs = [
        q[k] / 1000
        for k in ("median_radius90_m", "calibrated_median_radius90_m", "worst_mode_median_radius90_m")
    ]
    ys = [100 * q["coverage_by_mode"][k]["burn"] for k in modes]
    ax.plot(xs, ys, color="#C48568", lw=2.5)
    ax.scatter(xs, ys, color=ORANGE, s=115, zorder=3)
    for x, y, name, offset in zip(
        xs, ys, ["Raw", "Pooled", "Conservative"], [(11, -2), (0, -35), (-4, -36)], strict=True
    ):
        ax.annotate(
            f"{name}\n{y:.1f}%",
            (x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=13,
            ha="left" if name == "Raw" else "center",
            va="center",
            color=INK,
            weight="bold",
        )
    section(fig, 0.632, "WHAT THE POOLED NUMBER HIDES")
    fig.text(
        0.632, 0.515, f"{p['calibrated_coverage90']:.1%}", color=TEAL, family="DejaVu Serif", fontsize=45
    )
    fig.text(0.633, 0.467, "covered across all causes in the primary test", color=DIM, fontsize=12)
    fig.text(
        0.632,
        0.335,
        f"{p['coverage_by_mode']['pooled']['burn']:.1%}",
        color=ORANGE,
        family="DejaVu Serif",
        fontsize=45,
    )
    fig.text(0.633, 0.285, "covered during maneuvers in that same test", color=DIM, fontsize=12)
    footer(
        fig,
        f"On fresh orbits, the conservative radius was {xs[2]:.2f} km versus {xs[1]:.2f} km for pooled calibration. Neither reached 90% maneuver coverage.",
        "Source: LSQ_IOD confirmation.json (plot) and metrics.json (callouts) · 256 maneuvers per sample · equivalent radius means a sphere of the same volume as the ellipsoid.",
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path, help="primary episodes.jsonl")
    parser.add_argument("confirmation", type=Path, help="confirmation episodes.jsonl")
    args = parser.parse_args()
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.labelcolor": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "lsq-iod-efficacy",
            "axes.unicode_minus": True,
        }
    )
    summaries = [json.loads((REF / f).read_text()) for f in ("metrics.json", "confirmation.json")]
    datasets = [
        [json.loads(s) for s in path.read_text().splitlines()] for path in (args.primary, args.confirmation)
    ]
    for rows, s in zip(datasets, summaries, strict=True):
        assert len(rows) == s["episodes"] and len({r["orbit_id"] for r in rows}) == s["independent_orbits"]
    figs = [
        ("forecast", forecast(*summaries)),
        ("discrimination", discrimination(*summaries, datasets)),
        ("calibration", calibration(*summaries)),
    ]
    with PdfPages(
        HERE / "orbit-tracker-figures.pdf",
        metadata={"Title": "Orbit tracker | benchmark figures", "CreationDate": None, "ModDate": None},
    ) as pdf:
        for name, fig in figs:
            pdf.savefig(fig)
            fig.savefig(HERE / f"{name}.png", dpi=100)
            path = HERE / f"{name}.svg"
            fig.savefig(path, metadata={"Date": None})
            svg = (
                path.read_text()
                .replace('width="1152pt" height="648pt"', 'width="1600" height="900"')
                .replace("'DejaVu Sans'", "'DejaVu Sans', Helvetica, Arial, sans-serif")
                .replace("'DejaVu Serif'", "'DejaVu Serif', Georgia, serif")
            )
            path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n")
            plt.close(fig)


if __name__ == "__main__":
    main()
