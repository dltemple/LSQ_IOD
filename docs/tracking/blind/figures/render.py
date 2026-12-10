"""Render the blind tracking development study from its two saved summaries."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
PAPER, INK, DIM, RULE = "#FAF9F5", "#132D38", "#485F68", "#D0DAD6"
TEAL, BLUE = "#007568", "#42649A"


def figure(pilot, control):
    fig = plt.figure(figsize=(16, 9), facecolor=PAPER)
    left, right, end = 0.051, 0.578, 0.947

    def label(x, y, s, size, **kwargs):
        fig.text(x, y, s, fontsize=size, color=kwargs.pop("color", INK), **kwargs)

    def rule(x0, x1, y):
        fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure, color=RULE, lw=1))

    base = pilot["diagnostics"]["blind"]["rmse_m"]
    gain = pilot["joint_gain_pct"]
    direction = "cut" if gain >= 0 else "raised"
    title = f"Knowing the onset and drift rate {direction} error by {abs(gain):.2f}%"
    label(left, 0.94, "ORBIT TRACKING LAB", 13, color=TEAL, weight="bold")
    label(end, 0.94, "BLIND TRACKING   /   FIG. 05", 12, color=DIM, ha="right")
    rule(left, end, 0.915)
    label(left, 0.817, title, 32, family="DejaVu Serif")
    n, count = pilot["orbits"], pilot["drift_passes_with_three_revisits"]
    outcome = "Training proceeded." if pilot["proceed"] else "The pilot stopped before neural training."
    label(
        left,
        0.759,
        f"{outcome} The threshold was 5% lower position RMSE; {count} of {n} drifting telescopes had at least three readings after onset.",
        14,
        color=DIM,
    )

    label(left, 0.677, "A   /   PILOT", 12, color=TEAL, weight="bold")
    label(left, 0.626, "Which hidden input helped?", 21, weight="bold")
    label(left, 0.585, f"{n} orbits, each under all four causes · one-orbit forecast", 12.5, color=DIM)
    label(right, 0.677, "B   /   CLASSICAL FILTER", 12, color=TEAL, weight="bold")
    label(right, 0.626, "What did the blind filter detect?", 20, weight="bold")
    s = control["controls"]["ordinary"]
    label(right, 0.585, f"{s['orbits']} separate development orbits · {s['passes']} passes", 12.5, color=DIM)

    ax = fig.add_axes([0.276, 0.273, 0.257, 0.246], facecolor=PAPER)
    ax.set(xlim=(-2.5, 6.0), ylim=(3.5, -0.5), xticks=[-2, 0, 2, 4, 6], yticks=[])
    ax.spines[:].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(axis="x", labelsize=11, length=0, pad=7, colors=DIM)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.axvline(0, color=RULE, lw=1.4)
    ax.axvline(5, color=TEAL, lw=1.4, ls=(0, (3, 3)))
    label(left, 0.532, "INFORMATION", 10.5, color=DIM, weight="bold")
    label(0.242, 0.532, "RMSE", 10.5, color=DIM, ha="right", weight="bold")
    ax.text(5, -0.67, "5% threshold", fontsize=10.5, color=TEAL, ha="center")
    keys = (("blind", "None (blind)"), ("rate", "Drift rate"), ("onset", "Onset"), ("joint", "Onset + rate"))
    for i, (key, name) in enumerate(keys):
        error = pilot["diagnostics"][key]["rmse_m"]
        diff = 100 * (1 - error / base)
        y = ax.get_position().y0 + ax.get_position().height * (3.5 - i) / 4
        color = TEAL if key == "joint" else BLUE if key != "blind" else DIM
        label(left, y, name, 14, va="center", weight="bold" if key == "joint" else "normal")
        label(0.242, y, f"{error / 1000:.3f} km", 14, va="center", ha="right", color=INK)
        ax.plot([0, diff], [i, i], lw=3, color=color, solid_capstyle="round")
        ax.scatter(
            diff,
            i,
            s=78,
            color=color,
            facecolor=PAPER if key == "blind" else color,
            edgecolor=color,
            lw=1.6,
            zorder=3,
        )
        txt = "baseline" if key == "blind" else f"{diff:+.2f}%".replace("-", "−")
        ax.annotate(
            txt,
            (diff, i),
            xytext=(8, 6 if key == "rate" else 0),
            textcoords="offset points",
            va="center",
            color=color,
            fontsize=11.5,
            weight="bold" if key == "joint" else "normal",
            bbox={"boxstyle": "square,pad=.12", "facecolor": PAPER, "edgecolor": "none"},
        )
    label(left, 0.201, "Reduction in 3D position RMSE relative to the blind filter.", 12.5, color=DIM)

    label(right, 0.532, "MEASURE", 10.5, color=DIM, weight="bold")
    label(end, 0.532, "OBSERVED", 10.5, color=DIM, weight="bold", ha="right")
    metrics = [
        ("False burn alarms", "Nonburn passes with any alarm", f"{s['false_alarms']} / {s['nonburn_n']}"),
        (
            "Timely burn detections",
            f"Within two post-onset sightings; {s['late_detections']} later",
            f"{s['timely_detections']} / {s['burn_n']}",
        ),
        (
            "Inside the 90% region",
            f"Position after one orbit; {s['calibrated_coverage']:.1%} covered",
            f"{s['calibrated_hits']} / {s['passes']}",
        ),
        (
            "Median region radius",
            "Equivalent sphere, same calibrated regions",
            f"{s['calibrated_median_radius_m']:.0f} m",
        ),
    ]
    for i, (name, explanation, value) in enumerate(metrics):
        y = 0.474 - i * 0.080
        rule(right, end, y + 0.043)
        label(right, y, name, 14, weight="bold")
        label(right, y - 0.027, explanation, 11, color=DIM)
        label(end, y - 0.003, value, 18, color=TEAL if i == 1 else INK, weight="bold", ha="right")

    low, high = pilot["diagnostics"]["joint"]["paired_gain"]["paired95_pct"]
    rule(left, end, 0.150)
    label(
        left,
        0.096,
        f"A: The paired 95% interval for the joint reduction is {low:.1f}% to {high:+.1f}%. The 5% decision uses the point estimate.".replace(
            "-", "−"
        ),
        12.5,
    )
    label(
        left,
        0.048,
        "Source: LSQ_IOD blind tracking simulation · reference/pilot.json and controls.json · 90% region size and burn threshold fitted on separate calibration passes.",
        10.8,
        color=DIM,
    )
    return fig, title


def main():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "svg.hashsalt": "blind-orbit-pilot",
        }
    )
    reference = HERE.parent / "reference"
    pilot, controls = (json.loads((reference / f"{name}.json").read_text()) for name in ("pilot", "controls"))
    fig, title = figure(pilot, controls)
    base = HERE / "blind-tracking"
    fig.savefig(base.with_suffix(".png"), dpi=100)
    fig.savefig(base.with_suffix(".pdf"), metadata={"Title": title, "CreationDate": None, "ModDate": None})
    svg = base.with_suffix(".svg")
    fig.savefig(svg, metadata={"Title": title, "Date": None})
    result = svg.read_text().replace('width="1152pt" height="648pt"', 'width="1600" height="900"')
    result = result.replace("'DejaVu Sans'", "'DejaVu Sans', Helvetica, Arial, sans-serif")
    result = result.replace("'DejaVu Serif'", "'DejaVu Serif', Georgia, serif")
    svg.write_text("\n".join(line.rstrip() for line in result.splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
