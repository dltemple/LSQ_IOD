"""Render the historical coastal comparison using only the committed forecast records."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
INK, MUTED, LINE, BG = "#142E38", "#4B6067", "#CBD5D1", "#FBFAF6"
TEAL, RUST, BLUE = "#00766C", "#A14B26", "#465F9B"


def draw():
    reference = HERE / "reference"
    data = json.loads((reference / "coast-results.json").read_text())
    sf, mon = (data["stations"][s] for s in ("9414290", "9413450"))
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "svg.fonttype": "none",
            "svg.hashsalt": "six-hour-coast-2019-2020",
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(16, 9), facecolor=BG)

    def txt(x, y, value, size=13, **kw):
        fig.text(x, y, value, fontsize=size, **kw)

    def rule(y):
        fig.add_artist(Line2D([0.055, 0.947], [y, y], transform=fig.transFigure, color=LINE, lw=1))

    txt(0.055, 0.935, "STATE ESTIMATION   /   COASTAL GAUGES", 13, color=TEAL, weight="bold")
    txt(0.947, 0.935, "CALIFORNIA   /   2020", 13, ha="right", color=MUTED)
    rule(0.906)
    txt(0.055, 0.83, "Forecasting six hours without a gauge reading", 32, family="DejaVu Serif")
    txt(
        0.055,
        0.778,
        "A correction fitted at San Francisco in 2019 was frozen and tested for a year at both coastal stations.",
        16,
        color=MUTED,
    )
    txt(0.055, 0.700, "A   /   MONTEREY, 1–3 JULY 2020 UTC", 13, color=TEAL, weight="bold")
    txt(0.606, 0.700, "B   /   ALL MONTHS OF 2020", 13, color=TEAL, weight="bold")
    txt(0.055, 0.657, "Water level above the published astronomical tide (cm)", 15, weight="bold")
    txt(0.606, 0.657, "RMSE reduction vs. the latest residual (%)", 15, weight="bold")
    ax = fig.add_axes((0.086, 0.394, 0.445, 0.221), facecolor=BG)
    bx = fig.add_axes((0.635, 0.394, 0.299, 0.221), facecolor=BG)
    for axis in (ax, bx):
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color(LINE)
        axis.tick_params(length=0, pad=6, labelsize=12)
        axis.grid(axis="y", color=LINE, lw=0.8)
        axis.set_axisbelow(True)
        axis.axhline(0, lw=1.0, color=MUTED)
    with np.load(reference / "forecasts-9413450-2020.npz", allow_pickle=False) as a:
        t = a["target_utc"]
        span = (t >= np.datetime64("2020-07-01T00")) & (t < np.datetime64("2020-07-04T00"))
        h = (t[span] - np.datetime64("2020-07-01T00")) / np.timedelta64(1, "h")
        for key, label, color, style, width in (
            ("observed", "Verified gauge", INK, "-", 2.2),
            ("persistence", "Latest residual", RUST, "--", 1.5),
            ("ridge", "Learned residual", TEAL, "-", 2.1),
        ):
            ax.plot(
                h, 100 * (a[key + "_m"][span] - a["tide_m"][span]), label=label, c=color, ls=style, lw=width
            )
        assert span.sum() == 72
    ax.set_xlim(0, 71)
    ax.set_xticks([0, 12, 24, 36, 48, 60], ["Jul 1", "12h", "Jul 2", "12h", "Jul 3", "12h"])
    ax.legend(loc="upper left", bbox_to_anchor=(-0.07, -0.20), frameon=False, ncol=3, fontsize=11)
    for s, style, color, marker in ((sf, "-", BLUE, "s"), (mon, "--", TEAL, "o")):
        vals = []
        for row in s["target_months"].values():
            vals.append(100 * (1 - row["ridge"]["rmse_cm"] / row["persistence"]["rmse_cm"]))
        bx.plot(np.arange(1, 13), vals, marker=marker, ls=style, lw=1.8, color=color, label=s["name"], ms=5)
    bx.set_xticks([1, 3, 5, 7, 9, 11], ["Jan", "Mar", "May", "Jul", "Sep", "Nov"])
    bx.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.20), frameon=False, ncol=2, fontsize=11)

    rule(0.291)
    cols = (0.055, 0.437, 0.585, 0.725, 0.946)
    for i, label in enumerate(
        ("SIX-HOUR FORECAST ERROR", "TIDE ONLY", "LATEST RESIDUAL", "LEARNED RESIDUAL", "INSIDE ±6.92 CM")
    ):
        txt(cols[i], 0.251, label, 11, ha="left" if i == 0 else "right", color=MUTED, weight="bold")
    for yy, s in ((0.195, sf), (0.150, mon)):
        vals = s["methods"]
        txt(cols[0], yy, s["name"], 16, weight="bold")
        for i, k in enumerate(("tide", "persistence", "ridge"), 1):
            txt(
                cols[i],
                yy,
                f"{vals[k]['rmse_cm']:.2f} cm",
                16,
                color=TEAL if k == "ridge" else INK,
                ha="right",
            )
        txt(cols[-1], yy, f"{vals['ridge']['hits90']:,} / {vals['ridge']['n']:,}", 15, ha="right")
    rule(0.122)
    txt(
        0.055,
        0.073,
        "Each hourly forecast used the preceding 24 measured residuals. The interval was calibrated at San Francisco in December 2019.",
        12,
        color=MUTED,
    )
    txt(
        0.055,
        0.035,
        "Source: NOAA CO-OPS verified hourly heights and hourly harmonic predictions, UTC, local MLLW. Rolling gaps are simulated; nearby stations share weather.",
        11,
        color=MUTED,
    )
    stem = HERE / "coast-blackout"
    fig.savefig(stem.with_suffix(".png"), dpi=100, metadata={"Software": "LSQ_IOD"})
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    svg = stem.with_suffix(".svg")
    title = "Six-hour forecasts at two coastal gauges"
    desc = (
        "A linear correction to the published tide reduced six-hour error versus the latest residual "
        "by 17.3% in San Francisco and 11.6% in Monterey. A three-day example and all twelve monthly "
        "comparisons are shown."
    )
    fig.savefig(svg, metadata={"Title": title, "Date": None})
    source = svg.read_text().replace('width="1152pt" height="648pt"', 'width="1600" height="900"')
    source = source.replace("<svg ", '<svg role="img" aria-labelledby="coast-title coast-desc" ', 1)
    source = source.replace("<title>", '<title id="coast-title">', 1)
    source = source.replace("</title>", f'</title>\n <desc id="coast-desc">{desc}</desc>', 1)
    source = source.replace("'DejaVu Sans'", "'DejaVu Sans', Helvetica, Arial, sans-serif")
    source = source.replace("'DejaVu Serif'", "'DejaVu Serif', Georgia, serif")
    svg.write_text("\n".join(line.rstrip() for line in source.splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    draw()
