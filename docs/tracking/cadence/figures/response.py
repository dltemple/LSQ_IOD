"""Compare a single evidence-triggered radar observation with three timing controls."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from render import BLUE, DIM, INK, PAPER, RULE, TEAL, signed

HERE = Path(__file__).resolve().parent
CONTROLS = (
    ("ordinary", "Ordinary schedule", "Late, rotating instrument"),
    ("fixed-90", "Fixed radar", "90 s on every pass"),
    ("clock-matched", "Clock-matched radar", "Slots drawn without readings"),
)


def figure(result, lock):
    winner = result["selected"]
    assert lock["selected"] == winner
    draws = list(result["tests"].values())
    assert len(draws) == 2
    reports = [d["scores"][winner] for d in draws]
    n, nonburn = reports[0]["burn_n"], reports[0]["nonburn_n"]
    assert all(r["burn_n"] == n and r["nonburn_n"] == nonburn for r in reports)
    fig = plt.figure(figsize=(16, 9), facecolor=PAPER)
    left, end = 0.051, 0.949

    def label(x, y, value, size, **style):
        fig.text(x, y, value, fontsize=size, color=style.pop("color", INK), **style)

    def rule(y):
        fig.add_artist(Line2D([left, end], [y, y], transform=fig.transFigure, color=RULE, lw=1))

    label(left, 0.943, "ORBIT TRACKING LAB", 13, color=TEAL, weight="bold")
    label(end, 0.943, "RESPONSIVE RADAR   /   FIG. 07", 12, color=DIM, ha="right")
    rule(0.917)
    clocks = [d["selected_common_threshold"]["clock-matched"] for d in draws]
    if all(v["paired95_s"][0] > 0 for v in clocks):
        title = "Burn evidence shortened detection versus randomized radar slots"
    elif all(v["paired95_s"][1] < 0 for v in clocks):
        title = "Clock timing detected burns sooner than the evidence rule"
    else:
        title = "The evidence rule did not establish a timing win over the clock"
    label(left, 0.831, title, 30, family="DejaVu Serif")
    label(
        left,
        0.773,
        f"The rule requests radar when measured burn odds reach {lock['ratio']:g}× prior odds. "
        "The simulated response takes 6 s; otherwise radar waits until the late slot.",
        13.7,
        color=DIM,
    )
    x0, x1 = 0.262, 0.581
    label(left, 0.693, "EVIDENCE RULE VS.", 11, color=DIM, weight="bold")
    label(0.215, 0.693, "DRAW", 11, color=DIM, weight="bold")
    label(x0, 0.693, "SECONDS SAVED  ·  PAIRED 95% INTERVAL", 11, color=DIM, weight="bold")
    label(0.659, 0.693, "SAVING", 11, color=DIM, weight="bold", ha="right")
    label(0.812, 0.693, "Δ FALSE ALARMS", 11, color=DIM, weight="bold", ha="right")
    label(end, 0.693, "Δ POSITION RMSE", 11, color=DIM, weight="bold", ha="right")
    label(0.812, 0.663, f"per {nonburn:,} nonburn passes", 10.5, color=DIM, ha="right")
    label(end, 0.663, "higher is worse", 10.5, color=DIM, ha="right")
    points = [v for k, _, _ in CONTROLS for d in draws for v in d["selected_vs_controls"][k]["paired95_s"]]
    low, high = min(*points, 0), max(*points, 3)
    pad = max(0.35, (high - low) * 0.09)
    ax = fig.add_axes((x0, 0.290, x1 - x0, 0.350), facecolor="none")
    ax.set(xlim=(low - pad, high + pad), ylim=(0.290, 0.640), yticks=[])
    ax.spines[:].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(RULE)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(axis="x", length=0, labelsize=11, colors=DIM, pad=6)
    ax.axvline(0, color="#a3b3b2", lw=1.1)
    ax.plot([3, 3], [0.550, 0.626], lw=1.3, color=TEAL, ls=(0, (3, 3)))
    ax.annotate("3 s goal", (3, 0.632), color=TEAL, fontsize=11, ha="center", va="bottom")
    for i, (key, name, hint) in enumerate(CONTROLS):
        center = 0.596 - 0.130 * i
        if i:
            rule(center + 0.065)
        col = TEAL if key == "clock-matched" else BLUE
        label(left, center + 0.009, name, 14, weight="bold", va="center")
        label(left, center - 0.021, hint, 10.8, color=DIM, va="center")
        for j, d in enumerate(draws):
            a = d["selected_vs_controls"][key]
            delta = a["false_alarms_gained"] - a["false_alarms_lost"]
            assert delta == d["scores"][winner]["false_alarms"] - d["scores"][key]["false_alarms"]
            y = center + 0.020 if j == 0 else center - 0.020
            label(0.215, y, str(j + 1), 12, color=DIM, va="center")
            ax.plot(a["paired95_s"], [y, y], color=col, lw=2.7, solid_capstyle="round")
            ax.scatter(
                a["saving_s"],
                y,
                s=61,
                marker="o" if j == 0 else "s",
                edgecolor=col,
                facecolor=col if j == 0 else PAPER,
                lw=1.7,
                zorder=3,
            )
            label(
                0.659,
                y,
                signed(a["saving_s"], 2) + " s",
                13,
                color=col,
                weight="bold",
                ha="right",
                va="center",
            )
            label(0.812, y, signed(delta, 0) if delta else "0", 14, ha="right", va="center")
            label(end, y, signed(100 * (a["rmse_ratio"] - 1)) + "%", 14, ha="right", va="center")
    label(
        x0,
        0.232,
        "Positive favors the evidence rule. Each policy has a calibrated threshold.",
        11.3,
        color=DIM,
    )
    label(
        left,
        0.182,
        "Evidence rule   ·   "
        + "     /     ".join(
            f"draw {j + 1}: {r['capped_mean_s']:.1f} s, {r['false_alarms']} false alarms, {r['rmse_m'] / 1000:.2f} km"
            for j, r in enumerate(reports)
        ),
        13,
    )
    rule(0.153)
    verdict = "Adopt the evidence rule." if result["promoted"] else "Keep the ordinary schedule."
    fixed_unclear = all(
        d["selected_vs_controls"]["fixed-90"]["paired95_s"][0]
        <= 0
        <= d["selected_vs_controls"]["fixed-90"]["paired95_s"][1]
        for d in draws
    )
    label(
        left,
        0.104,
        f"{verdict}   Common rule vs randomized slots: {signed(clocks[0]['saving_s'], 2)} / {signed(clocks[1]['saving_s'], 2)} s."
        + ("   Both intervals vs fixed radar include zero." if fixed_unclear else ""),
        12.4,
    )
    label(
        left,
        0.054,
        f"Source: paired radar simulation · {n:,} burns per draw · delays capped at 120 s · clock control samples the validation slot distribution · radar-results.json",
        11,
        color=DIM,
    )
    return fig, title


def main():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "svg.hashsalt": "responsive-radar-study",
        }
    )
    ref = HERE.parent / "radar-reference"
    results, lock = (
        json.loads((ref / name).read_text()) for name in ("radar-results.json", "radar-lock.json")
    )
    fig, title = figure(results, lock)
    base = HERE / "responsive-radar"
    fig.savefig(base.with_suffix(".png"), dpi=100)
    fig.savefig(base.with_suffix(".pdf"), metadata={"Title": title, "CreationDate": None, "ModDate": None})
    svg = base.with_suffix(".svg")
    fig.savefig(svg, metadata={"Title": title, "Date": None})
    data = svg.read_text().replace('width="1152pt" height="648pt"', 'width="1600" height="900"')
    data = data.replace("'DejaVu Sans'", "'DejaVu Sans', Helvetica, Arial, sans-serif").replace(
        "'DejaVu Serif'", "'DejaVu Serif', Georgia, serif"
    )
    svg.write_text("\n".join(line.rstrip() for line in data.splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
