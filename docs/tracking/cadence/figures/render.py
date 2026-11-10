"""Render the paired cadence study from its locked policy and two saved test draws."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
PAPER, INK, DIM, RULE = "#FAF9F5", "#132D38", "#485F68", "#D0DAD6"
TEAL, BLUE = "#007568", "#42649A"
NAMES = {
    "early-other": "Other telescope",
    "early-repeat": "Repeat telescope",
    "early-range": "Early radar",
    "trigger-other": "Telescope trigger",
    "trigger-range": "Radar trigger",
    "gru": "GRU",
    "transformer": "Transformer",
}


def signed(x, digits=1):
    return f"{x:+.{digits}f}".replace("-", "−")


def figure(result, lock):
    selected = lock["selected"]
    assert selected == result["selected"]
    names = list(dict.fromkeys(("early-other", selected, "gru", "transformer")))
    draws = list(result["tests"].values())
    assert len(draws) == 2
    baselines = [d["scores"]["ordinary"] for d in draws]
    burn_n, nonburn_n = baselines[0]["burn_n"], baselines[0]["nonburn_n"]
    assert all(b["burn_n"] == burn_n and b["nonburn_n"] == nonburn_n for b in baselines)
    fig = plt.figure(figsize=(16, 9), facecolor=PAPER)
    left, right = 0.051, 0.948

    def label(x, y, txt, size, **style):
        fig.text(x, y, txt, fontsize=size, color=style.pop("color", INK), **style)

    def rule(y, lw=1):
        fig.add_artist(Line2D([left, right], [y, y], transform=fig.transFigure, lw=lw, color=RULE, zorder=0))

    label(left, 0.942, "ORBIT TRACKING LAB", 13, color=TEAL, weight="bold")
    label(right, 0.942, "OBSERVATION CADENCE   /   FIG. 06", 12, color=DIM, ha="right")
    rule(0.917)
    timing = [d["common_threshold_factorial"]["late-other_to_early-other"] for d in draws]
    same = [c["saving_s"] for c in timing]
    title = (
        "Moving the same telescope earlier shortened detection"
        if all(c["paired95_s"][0] > 0 for c in timing)
        else "What changes when a telescope looks earlier?"
    )
    verdict = (
        f"{NAMES[selected]} becomes the default."
        if result["promoted"]
        else "The late appointment stays the default."
    )
    label(left, 0.832, title, 32, family="DejaVu Serif")
    label(
        left,
        0.777,
        f"One common alarm rule: {signed(same[0], 2)} s and {signed(same[1], 2)} s saved on two test draws. {verdict}",
        14.5,
        color=DIM,
    )

    lo, hi = 0.267, 0.609
    groups = np.linspace(0.615, 0.303, len(names))
    spread = 0.038
    row_y = np.array([[center + spread / 2, center - spread / 2] for center in groups])
    plot_bottom, plot_top = row_y[-1, 1] - 0.025, row_y[0, 0] + 0.010
    ax = fig.add_axes((lo, plot_bottom, hi - lo, plot_top - plot_bottom), facecolor="none")
    ax.set_ylim(plot_bottom, plot_top)
    all_intervals = [v for k in names for d in draws for v in d["vs_ordinary"][k]["paired95_s"]]
    low, high = min(-0.1, min(all_intervals)), max(3, max(all_intervals))
    pad = max(0.23, (high - low) / 12)
    ax.set_xlim(low - pad, high + pad)
    ax.spines[:].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(RULE)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(axis="x", labelsize=11, colors=DIM, length=0, pad=4)
    ax.set_yticks([])
    ax.axvline(0, color="#A3B3B2", lw=1.1)
    ax.axvline(3, color=TEAL, lw=1.2, ls=(0, (3, 3)))
    ax.annotate(
        "3 s goal",
        (3, 1),
        xycoords=("data", "axes fraction"),
        xytext=(0, 4),
        textcoords="offset points",
        color=TEAL,
        fontsize=10.5,
        ha="center",
        va="bottom",
    )

    label(left, 0.704, "SCHEDULE", 10.8, color=DIM, weight="bold")
    label(0.183, 0.704, "DRAW", 10.8, color=DIM, weight="bold")
    label(lo, 0.704, "MEAN ALARM TIME SAVED, SECONDS", 10.8, color=DIM, weight="bold")
    label(0.675, 0.704, "SAVING", 10.8, color=DIM, weight="bold", ha="right")
    label(0.814, 0.704, "FALSE ALARMS", 10.8, color=DIM, weight="bold", ha="right")
    label(right, 0.704, "POSITION RMSE", 10.8, color=DIM, weight="bold", ha="right")
    label(0.814, 0.675, f"of {nonburn_n:,} nonburn passes", 10.3, color=DIM, ha="right")
    label(right, 0.675, "one orbit ahead", 10.3, color=DIM, ha="right")
    for g, (k, center) in enumerate(zip(names, groups, strict=True)):
        if g:
            rule((row_y[g - 1, 1] + row_y[g, 0]) / 2, lw=0.8)
        color = TEAL if k == selected else BLUE
        label(left, center + 0.005, NAMES[k], 14, color=INK, weight="bold", va="center")
        note = (
            "Validation choice"
            if k == selected
            else "Fixed at 90 s"
            if k == "early-other"
            else "Learned scheduler"
        )
        label(left, center - 0.020, note, 10.5, color=color, va="center")
        for j, test in enumerate(draws):
            y = row_y[g, j]
            pair, score = test["vs_ordinary"][k], test["scores"][k]
            a, b = pair["paired95_s"]
            val = pair["saving_s"]
            label(0.183, y, f"{j + 1}", 12, color=DIM, va="center")
            ax.plot([a, b], [y, y], color=color, lw=2.5, zorder=3, solid_capstyle="round")
            ax.scatter(
                val,
                y,
                s=53,
                marker="o" if j == 0 else "s",
                facecolor=PAPER if j else color,
                edgecolor=color,
                lw=1.6,
                zorder=4,
            )
            label(0.675, y, signed(val, 2) + " s", 12.5, color=color, ha="right", va="center", weight="bold")
            label(0.814, y, str(score["false_alarms"]), 13, ha="right", va="center")
            label(right, y, f"{score['rmse_m'] / 1000:.2f} km", 13, ha="right", va="center")
    label(
        lo,
        plot_bottom - 0.055,
        "Separate calibrated thresholds. Lines show paired 95% intervals.",
        10.8,
        color=DIM,
    )
    base_txt = [
        f"draw {i + 1}: {b['capped_mean_s']:.1f} s, {b['false_alarms']} false alarms, {b['rmse_m'] / 1000:.2f} km"
        for i, b in enumerate(baselines)
    ]
    label(left, 0.160, "Ordinary schedule  ·  " + "    /    ".join(base_txt), 13, color=INK)
    rule(0.138)
    site = [d["common_threshold_factorial"]["early-repeat_to_early-other"] for d in draws]
    unresolved = all(c["paired95_s"][0] <= 0 <= c["paired95_s"][1] for c in site)
    label(
        left,
        0.092,
        f"Switching telescopes at the same 90 s slot and threshold: {signed(site[0]['saving_s'], 2)} / {signed(site[1]['saving_s'], 2)} s."
        + (" Both paired intervals include zero." if unresolved else ""),
        12.7,
        color=INK,
    )
    label(
        left,
        0.048,
        f"Source: paired cadence simulation · {burn_n:,} burns per draw · premature or missing alarms count as 120 s · reference/results.json",
        11.3,
        color=DIM,
    )
    return fig, title


def main():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "svg.hashsalt": "cadence-observation-study",
        }
    )
    ref = HERE.parent / "reference"
    result, lock = (json.loads((ref / f"{k}.json").read_text()) for k in ("results", "lock"))
    fig, title = figure(result, lock)
    path = HERE / "observation-cadence"
    fig.savefig(path.with_suffix(".png"), dpi=100)
    fig.savefig(path.with_suffix(".pdf"), metadata={"Title": title, "CreationDate": None, "ModDate": None})
    svg = path.with_suffix(".svg")
    fig.savefig(svg, metadata={"Title": title, "Date": None})
    source = svg.read_text().replace('width="1152pt" height="648pt"', 'width="1600" height="900"')
    source = source.replace("'DejaVu Sans'", "'DejaVu Sans', Helvetica, Arial, sans-serif")
    source = source.replace("'DejaVu Serif'", "'DejaVu Serif', Georgia, serif")
    svg.write_text("\n".join(line.rstrip() for line in source.splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
