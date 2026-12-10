"""Render the persistent-bias figure from the saved four-world experiment."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
PAPER, INK, DIM, RULE = "#FAF9F5", "#132D38", "#485F68", "#D4DDDA"
TEAL, BLUE = "#007768", "#44649B"
NAMES = {"gru": "GRU", "transformer": "Transformer"}


def panel(fig, left, kicker, title, xlim, ticks, xlabel):
    fig.text(left, 0.689, kicker, color=TEAL, fontsize=12, weight="bold")
    fig.text(left, 0.632, title, color=INK, fontsize=21, weight="bold")
    ax = fig.add_axes([left, 0.25, 0.392, 0.318], facecolor=PAPER)
    ax.set(xlim=xlim, ylim=(-0.5, 1.59), xticks=ticks, yticks=[])
    ax.spines[:].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(RULE)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.tick_params(length=0, pad=7, labelsize=12, colors=DIM)
    ax.set_xlabel(xlabel, color=DIM, fontsize=13, labelpad=10)
    return ax


def reference(ax, value, label, *, dashed=True):
    ax.axvline(value, ymax=0.88, color=DIM if dashed else RULE, lw=1.2, ls=(0, (3, 4)) if dashed else "-")
    ax.text(value, 1.48, label, ha="center", color=DIM, fontsize=10.5)


def row_label(ax, y, text):
    ax.text(
        ax.get_xlim()[0],
        y + 0.27,
        text,
        fontsize=13,
        weight="bold",
        color=INK,
        bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 1.5},
    )


def value_label(ax, x, y, value, color):
    ax.annotate(
        value,
        (x, y),
        xytext=(0, -13),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=14,
        weight="bold",
        color=color,
        bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 0.8},
    )


def figure(result):
    sel = result["setup"]["selected"]
    name = NAMES[sel]
    tests = result["comparison"]
    coverage = result["uncertainty"]["persistent"]["draws"]
    n = result["test_orbits_per_draw"]
    win = all(v["vs_bank"][sel]["pct"] < 0 for v in tests.values())
    improved = all(v["burn_coverage_gain_pp"] > 0 for v in coverage.values())
    title = "Nonlinear forecasts covered more maneuvers" if improved else "Maneuver coverage on fresh orbits"
    fig = plt.figure(figsize=(16, 9), facecolor=PAPER)
    left, right = 0.053, 0.553

    def rule(y):
        fig.add_artist(Line2D([left, 0.947], [y, y], transform=fig.transFigure, color=RULE, lw=1))

    fig.text(left, 0.94, "ORBIT TRACKING LAB", fontsize=13, color=TEAL, weight="bold")
    fig.text(0.947, 0.94, "PERSISTENT TELESCOPE BIAS   /   FIG. 04", ha="right", fontsize=12, color=DIM)
    rule(0.913)
    fig.text(left, 0.826, title, family="DejaVu Serif", fontsize=35, color=INK)
    verdict = (
        f"The Bayesian bank beat the validation-selected {name} on both tests."
        if win
        else f"The validation-selected {name} missed the promotion criteria."
    )
    fig.text(
        left,
        0.772,
        verdict + " Both panels forecast position one nominal revolution ahead.",
        fontsize=15,
        color=DIM,
    )

    a = panel(
        fig,
        left,
        "A   /   TRACKER COMPARISON",
        "Position error across all four causes",
        (-20, 14),
        [-20, -10, 0, 10],
        f"Reduction in 3D position RMSE   ·   positive favors the {name}",
    )
    fig.text(
        left,
        0.588,
        f"{n} held-out orbits per draw, each simulated under four causes.",
        fontsize=12.5,
        color=DIM,
    )
    reference(a, 0, "parity", dashed=False)
    reference(a, 10, "10% goal")
    for y, label, seed in [(1, "Primary", "83017"), (0, "Confirmation", "94031")]:
        row = tests[seed]
        bank, gate = (row["scores"][key]["rmse_m"] / 1000 for key in ("bank", sel))
        gain = row["vs_bank"][sel]
        row_label(a, y, f"{label}   ·   bank {bank:.2f} km   /   {name} {gate:.2f} km")
        a.plot(gain["paired95_pct"], [y, y], color=BLUE, lw=3, solid_capstyle="round")
        a.scatter(gain["pct"], y, s=95, color=BLUE, zorder=3)
        value_label(a, gain["pct"], y, f"{gain['pct']:+.1f}%".replace("-", "−"), BLUE)

    b = panel(
        fig,
        right,
        "B   /   UNCERTAINTY ON TWO NEW DRAWS",
        "Maneuvers inside the forecast region",
        (0, 100),
        [0, 25, 50, 75, 100],
        "Share inside the raw nominal 90% position ellipsoid",
    )
    for xpos, color, fill, label in [
        (right, DIM, PAPER, "Linear projection"),
        (right + 0.16, TEAL, TEAL, "Nonlinear propagation"),
    ]:
        fig.add_artist(
            Line2D(
                [xpos + 0.004],
                [0.595],
                transform=fig.transFigure,
                marker="o",
                ms=8.5,
                markeredgewidth=1.5,
                markerfacecolor=fill,
                color=color,
            )
        )
        fig.text(xpos + 0.014, 0.588, label, color=DIM, fontsize=12.5)
    reference(b, 90, "90% target")
    for y, label, seed in [(1, "Fresh draw 1", "218903"), (0, "Fresh draw 2", "318907")]:
        row = coverage[seed]["methods"]
        lin, non = (row[key]["coverage"]["burn"] for key in ("linear", "nonlinear"))
        assert lin["n"] == non["n"] == n
        v, w = (100 * x["raw_hits"] / n for x in (lin, non))
        row_label(b, y, f"{label}   ·   {lin['raw_hits']} vs. {non['raw_hits']} of {n} maneuvers")
        b.plot([v, w], [y, y], lw=2.5, color="#84A79F", zorder=1)
        for x, fill, edge in [(v, PAPER, DIM), (w, TEAL, TEAL)]:
            b.scatter(x, y, s=95, facecolor=fill, edgecolor=edge, lw=1.8, zorder=3)
            value_label(b, x, y, f"{x:.1f}%", edge)

    rule(0.142)
    fig.text(
        left,
        0.095,
        "A: Lines show paired 95% bootstrap intervals over whole orbits.   B: Both forecasts use the same Bayesian posterior and sighting.",
        fontsize=13,
        color=INK,
    )
    fig.text(
        left,
        0.046,
        "Source: LSQ_IOD persistent-bias simulation · reference/results.json · four causes: coast, one bad reading, maneuver, persistent telescope bias.",
        fontsize=11,
        color=DIM,
    )
    return fig, title


def main():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "svg.hashsalt": "orbit-persistent-bias",
        }
    )
    result = json.loads((HERE.parent / "reference/results.json").read_text())
    fig, title = figure(result)
    path = HERE / "persistent-bias"
    fig.savefig(path.with_suffix(".png"), dpi=100)
    fig.savefig(path.with_suffix(".pdf"), metadata={"Title": title, "CreationDate": None, "ModDate": None})
    svg = path.with_suffix(".svg")
    fig.savefig(svg, metadata={"Title": title, "Date": None})
    source = (
        svg.read_text()
        .replace('width="1152pt" height="648pt"', 'width="1600" height="900"')
        .replace("'DejaVu Sans'", "'DejaVu Sans', Helvetica, Arial, sans-serif")
        .replace("'DejaVu Serif'", "'DejaVu Serif', Georgia, serif")
    )
    svg.write_text("\n".join(line.rstrip() for line in source.splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
