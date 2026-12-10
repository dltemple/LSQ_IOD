"""Render the observatory figures from the published studies, without rerunning any models.

Run: uv run --no-project --with matplotlib==3.11.2 python docs/tracking/observatory/figures/render.py
To regenerate the compact allocation audit, add --fleet-traces DIR (fleet experiment output).
"""

import argparse
import gzip
import hashlib
import json
from datetime import datetime
from html import escape
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
PAPER, INK, DIM, RULE = "#FAF9F5", "#132D38", "#485F68", "#D0DAD6"
TEAL, BLUE, RUST = "#007568", "#42649A", "#9D471E"
LEFT, RIGHT = 0.051, 0.948


def read(study, file):
    return json.loads((HERE.parent / study / "reference" / file).read_text())


def title_text(fig, x, y, value, size, *, color=INK, **kwargs):
    fig.text(x, y, value, fontsize=size, color=color, **kwargs)


def rule(fig, y, x0=LEFT, x1=RIGHT):
    fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure, color=RULE, lw=0.85, zorder=0))


def sheet(kicker, title, subtitle):
    fig = plt.figure(figsize=(16, 9), facecolor=PAPER)
    title_text(fig, LEFT, 0.942, "ORBIT TRACKING LAB", 13, weight="bold", color=TEAL)
    title_text(fig, RIGHT, 0.942, kicker, 12, ha="right", color=DIM)
    rule(fig, 0.915)
    title_text(fig, LEFT, 0.835, title, 31, family="DejaVu Serif")
    title_text(fig, LEFT, 0.779, subtitle, 14, color=DIM)
    return fig


def axis(fig, bounds, *, y_grid=False, x_grid=False):
    ax = fig.add_axes(bounds, facecolor="none")
    ax.spines[:].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(RULE)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors=DIM, length=0, pad=7, labelsize=10.8)
    if y_grid:
        ax.grid(axis="y", color=RULE, linewidth=0.7)
    if x_grid:
        ax.grid(axis="x", color=RULE, linewidth=0.7)
    return ax


def header(fig, x, y, txt, **kwargs):
    title_text(fig, x, y, txt, 11.1, weight="bold", color=DIM, **kwargs)


def draw_mark(ax, x, y, draw, *, size=51):
    color = (TEAL, BLUE)[draw]
    ax.scatter(
        x,
        y,
        marker=("o", "s")[draw],
        s=size,
        edgecolors=color,
        facecolors=(color, PAPER)[draw],
        linewidths=1.65,
        zorder=4,
        clip_on=False,
    )


def draw_key(fig, x, y):
    for j, (marker, color) in enumerate((("o", TEAL), ("s", BLUE))):
        dx = x + j * 0.076
        fig.add_artist(
            Line2D(
                [dx],
                [y],
                transform=fig.transFigure,
                color=color,
                marker=marker,
                markerfacecolor=(TEAL, PAPER)[j],
                markeredgewidth=1.55,
                markersize=6.5,
                ls="",
            )
        )
        title_text(fig, dx + 0.010, y, f"Draw {j + 1}", 10.8, color=DIM, va="center")


def signed(value):
    return f"{value:+.1f}".replace("-", "−")


def summary_from_traces(trace_dir, study):
    """Common-threshold decisions before range. Inspect the chosen track's unpaid history before 90 s."""
    audit = {"threshold": 0.9724877308825551, "slot_s": 90, "tests": {}}
    for seed, draw in study["tests"].items():
        path = trace_dir / f"fleet-{seed}.jsonl.gz"
        counts = dict.fromkeys(draw["scores"], 0)
        scenes = 0
        # Hash decompressed JSONL, which does not depend on the gzip header on a replay.
        digest = hashlib.sha256()
        with gzip.open(path, "rb") as records:
            for line in records:
                digest.update(line)
                row = json.loads(line)
                scenes += 1
                for method, chosen in row["choices"].items():
                    free = row["tracks"][chosen]["paths"][0]
                    counts[method] += any(
                        t < audit["slot_s"] and p >= audit["threshold"]
                        for t, p in zip(free["times"], free["burn_p"], strict=True)
                    )
        assert scenes == draw["scores"]["round-robin"]["scenes"]
        audit["tests"][seed] = {
            "trace": path.name,
            "jsonl_sha256": digest.hexdigest(),
            "scenes": scenes,
            "selected_after_prior_alarm": counts,
        }
    (HERE / "fleet-prior-alarms.json").write_text(json.dumps(audit, indent=2) + "\n")


def fleet():
    study = read("fleet", "results.json")
    names = {
        "round-robin": "Round robin",
        "posterior": "Highest burn probability",
        "information": "Expected information",
        "alarm-opportunity": "Immediate alarm chance",
        "gru": "GRU scheduler",
    }
    audit = json.loads((HERE / "fleet-prior-alarms.json").read_text())
    tests = list(study["tests"].values())
    saved = [d["vs_rotation"]["information"]["saving_s"] for d in tests]
    nslots = [d["scores"]["round-robin"]["scenes"] for d in tests]
    assert len(tests) == 2 and nslots[0] == nslots[1]
    assert set(audit["tests"]) == set(study["tests"])
    primary = study["selected_classical"]
    assert primary == "information" and study["default_policy"] == "round-robin"
    assert len({f"{v:.1f}" for v in saved}) == 1
    title = f"Choosing the most informative radar target saved {saved[0]:.1f} s"
    fig = sheet(
        "SYNTHETIC FLEET   /   FIG. 08",
        title,
        "Four satellites shared one radar reading per scene. No scheduler reached the required 3 s improvement on both draws.",
    )
    header(fig, LEFT, 0.686, "RADAR POLICY")
    header(fig, 0.267, 0.686, "BURN DETECTION TIME SAVED")
    title_text(fig, 0.267, 0.653, "Seconds sooner than round robin", 11, color=DIM)
    for x, head, unit in (
        (0.696, "ALREADY ALARMED", f"ranges / {nslots[0]} slots"),
        (0.817, "FALSE ALARMS", "nonburn tracks"),
        (0.937, "POSITION ERROR", "one-orbit RMSE, km"),
    ):
        header(fig, x, 0.686, head, ha="right")
        title_text(fig, x, 0.653, unit, 10.8, color=DIM, ha="right")
    ylo, yhi = 0.256, 0.622
    ax = axis(fig, [0.267, ylo, 0.310, yhi - ylo], x_grid=True)
    ax.set_xlim(-0.15, 3.28)
    ax.set_ylim(-0.5, 4.5)
    ax.set_yticks([])
    ax.set_xticks([0, 1, 2, 3])
    ax.axvline(3, color=RUST, lw=1.15, ls=(0, (4, 4)))
    for idx, (method, name) in enumerate(names.items()):
        center = 4 - idx
        fy = ylo + (center + 0.5) / 5 * (yhi - ylo)
        if idx:
            rule(fig, fy + (yhi - ylo) / 10)
        title_text(fig, LEFT, fy, name, 13.2, weight="bold" if method == primary else "normal", va="center")
        for j, (seed, draw) in enumerate(study["tests"].items()):
            y = center + (0.108, -0.108)[j]
            score = draw["scores"][method]
            if method != "round-robin":
                pair = draw["vs_rotation"][method]
                lo, hi = pair["paired95_s"]
                assert np.isclose(
                    pair["saving_s"], draw["scores"]["round-robin"]["capped_mean_s"] - score["capped_mean_s"]
                )
                ax.plot([lo, hi], [y, y], color=(TEAL, BLUE)[j], lw=2.0, zorder=2, solid_capstyle="round")
                draw_mark(ax, pair["saving_s"], y, j)
            count = audit["tests"][seed]
            assert count["scenes"] == score["scenes"]
            values = (
                str(count["selected_after_prior_alarm"][method]),
                str(score["false_alarms"]),
                f"{score['rmse_m'] / 1000:.2f}",
            )
            for x, value in zip((0.696, 0.817, 0.937), values, strict=True):
                title_text(
                    fig,
                    x - (0.055 if j == 0 else 0),
                    fy,
                    value,
                    13,
                    color=(TEAL, BLUE)[j],
                    ha="right",
                    va="center",
                )
                if not j:
                    title_text(fig, x - 0.036, fy, "/", 10, ha="center", va="center", color=DIM)
        if method == "round-robin":
            ax.scatter(0, center, s=38, color=INK, zorder=3)
            ax.annotate(
                "Baseline",
                (0, center),
                xytext=(10, 0),
                textcoords="offset points",
                va="center",
                color=DIM,
                fontsize=10.5,
            )
    draw_key(fig, LEFT + 0.004, 0.200)
    title_text(
        fig,
        0.267,
        0.20,
        "Lines: paired 95% intervals, resampled by four-track scene.",
        11,
        va="center",
        color=DIM,
    )
    rule(fig, 0.166)
    burn = [d["scores"]["round-robin"]["burn_n"] for d in tests]
    nonburn = [d["scores"]["round-robin"]["nonburn_n"] for d in tests]
    title_text(
        fig,
        LEFT,
        0.113,
        f"Expected information saved {saved[0]:.2f} / {saved[1]:.2f} s per burn. Round robin remains the default.",
        15.5,
        weight="bold",
    )
    title_text(
        fig,
        LEFT,
        0.072,
        f"Each draw: {nslots[0]} scenes, {burn[0]} / {burn[1]} burns and {nonburn[0]:,} / {nonburn[1]:,} nonburn tracks. Alarms and delay use each policy’s calibrated threshold.",
        11,
        color=DIM,
    )
    title_text(
        fig,
        LEFT,
        0.040,
        "Already-alarmed counts use a single historical threshold before the radar slot. Source: fleet/reference/results.json and saved scene traces.",
        10.8,
        color=DIM,
    )
    description = (
        f"The information policy saved {saved[0]:.2f} and {saved[1]:.2f} seconds per true burn "
        "on two draws of four-satellite scenes. Neither reached the 3-second minimum. "
        "The table compares how often policies bought a reading for a track with a prior alarm, "
        "how many nonburn tracks raised false alarms, and position error one revolution later."
    )
    return fig, title, description


def dynamics():
    point, envelope = read("dynamics", "results.json"), read("dynamics", "envelope-results.json")
    tests = list(point["tests"].values())
    stress = [v["gru"]["worlds"]["changed"]["regions"] for v in envelope["tests"].values()]
    assert len(tests) == len(stress) == 2
    assert point["default_model"] == point["selected_classical"] == "ridge-1"
    n = tests[0]["scores"]["gru"]["n"]
    figure_title = "Learning the missing force lowered one-orbit error"
    fig = sheet(
        "SYNTHETIC BLACKOUT   /   FIG. 09",
        figure_title,
        "Both the linear predictor and the GRU beat gravity alone. Separate disturbance tests asked how much uncertainty to allow.",
    )
    header(fig, LEFT, 0.694, "A   /   ONE ORBIT WITHOUT NEW OBSERVATIONS")
    header(fig, 0.544, 0.694, "B   /   UNANNOUNCED DRAG INCREASE")
    title_text(fig, LEFT, 0.644, "3D position error, RMSE (m)", 15.2, weight="bold")
    title_text(fig, 0.544, 0.644, "GRU forecasts inside the region (%)", 15.2, weight="bold")
    rule(fig, 0.621, LEFT, 0.486)
    rule(fig, 0.621, 0.544, RIGHT)
    # The two studies use new, independent draws. Colors show the draw within each study.
    lo, hi = 0.322, 0.577
    methods = (
        ("gravity", "Gravity only"),
        ("constant-1", "Fitted constant drag"),
        ("ridge-1", "Linear residual"),
        ("gru", "Recurrent residual"),
    )
    ax = axis(fig, [0.195, lo, 0.214, hi - lo], x_grid=True)
    ax.set_xlim(0, 120)
    ax.set_xticks([0, 40, 80, 120])
    ax.set_yticks([])
    ax.set_ylim(-0.45, 3.45)
    header(fig, 0.485, 0.590, "DRAW 1 / 2", ha="right")
    for i, (k, name) in enumerate(methods):
        center = 3 - i
        fy = lo + (center + 0.45) / 3.9 * (hi - lo)
        vals = [d["scores"][k]["rmse_m"] for d in tests]
        title_text(fig, LEFT, fy, name, 12.6, va="center", weight="bold" if k == "ridge-1" else "normal")
        ax.hlines(center, 0, np.mean(vals), color=RULE, lw=1.2)
        for j, v in enumerate(vals):
            draw_mark(ax, v, center + (0.115, -0.115)[j], j)
        title_text(fig, 0.485, fy, f"{vals[0]:.1f} / {vals[1]:.1f}", 10.9, ha="right", va="center")
    rr = axis(fig, [0.681, lo, 0.171, hi - lo], x_grid=True)
    rr.set_xlim(0, 102)
    rr.set_ylim(-0.42, 2.42)
    rr.set_xticks([0, 50, 90])
    rr.set_yticks([])
    rr.axvline(90, color=RUST, lw=1.15, ls=(0, (4, 4)))
    header(fig, 0.944, 0.590, "RADIUS¹", ha="right")
    for i, (k, name) in enumerate(
        (("nominal", "Nominal"), ("uniform", "Uniform inflation"), ("directional", "Direction-aware"))
    ):
        center = 2 - i
        fy = lo + (center + 0.42) / 2.84 * (hi - lo)
        title_text(fig, 0.544, fy, name, 12.6, va="center", weight="bold" if k == "directional" else "normal")
        a, b = (r[k] for r in stress)
        assert a["radius90_m"] == b["radius90_m"]
        rr.hlines(center, 0, 100 * (a["coverage90"] + b["coverage90"]) / 2, color=RULE, lw=1.2)
        for j, r in enumerate((a, b)):
            assert r["n"] == n and np.isclose(r["coverage90"], r["covered"] / r["n"])
            draw_mark(rr, 100 * r["coverage90"], center + (0.086, -0.086)[j], j)
        title_text(fig, 0.944, fy, f"{a['radius90_m']:.1f} m", 12, ha="right", va="center")
    draw_key(fig, LEFT + 0.004, 0.253)
    title_text(
        fig, 0.225, 0.253, f"{n} independent orbits per draw in each experiment.", 11, va="center", color=DIM
    )
    title_text(fig, 0.682, 0.253, "Dashed line: 90% coverage target.", 11, va="center", color=DIM)
    rule(fig, 0.222)
    comp = [v["comparison"] for v in tests]
    assert all(v["paired95_pct"][0] < 0 < v["paired95_pct"][1] for v in comp)
    title_text(
        fig, LEFT, 0.172, "The GRU’s advantage over the linear model was unresolved.", 13.6, weight="bold"
    )
    for j, v in enumerate(comp):
        a, b = v["paired95_pct"]
        title_text(
            fig,
            LEFT,
            0.131 - 0.035 * j,
            f"Draw {j + 1}: {v['gain_pct']:.2f}% lower RMSE (paired 95% interval: {signed(a)}% to {signed(b)}%).",
            11.65,
            color=DIM,
        )
    title_text(
        fig, 0.544, 0.172, "Changing the region left the point forecast untouched.", 13.6, weight="bold"
    )
    hit = [r["directional"]["covered"] for r in stress]
    nom = [r["nominal"]["covered"] for r in stress]
    title_text(
        fig,
        0.544,
        0.131,
        f"Direction-aware: {hit[0]} / {hit[1]} hits per {n}, versus {nom[0]} / {nom[1]} nominal.",
        11.65,
        color=DIM,
    )
    title_text(
        fig,
        0.544,
        0.096,
        "¹ Radius of a sphere of equal volume; the longest axis can grow.",
        11.65,
        color=DIM,
    )
    rule(fig, 0.076)
    title_text(
        fig,
        LEFT,
        0.038,
        "Source: simulated navigation fixes and held-out orbits · dynamics/reference/results.json and envelope-results.json",
        10.8,
        color=DIM,
    )
    description = (
        f"Gravity alone, fitted constant drag, linear and recurrent residuals are compared "
        f"on two draws of {n} orbits. Both paired intervals for the recurrent gain over the "
        f"linear model include zero. In a separate drag-change study the direction-aware region "
        f"covered {hit[0]} and {hit[1]} of {n} positions, with a smaller volume than uniform inflation."
    )
    return fig, figure_title, description


def sentinel():
    result = read("sentinel", "sentinel-results.json")
    origins = read("sentinel", "test-origins.json")
    ranges = read("sentinel", "test-ranges.json")
    reference = read("sentinel", "reference-range-geometry.json")
    model = result["selected"]
    assert model == "degree-36"
    q = result["positions"][model]["revolution"]
    lsr = result["laser"][model]
    geometry = result["reference_only_geometry"]
    radius = q["radius90_m"]
    dates = sorted(result["days"])
    start = datetime.fromisoformat(dates[0] + "T00:00:00+00:00")
    rows = [v for v in origins if "models" in v]
    times = np.array([(datetime.fromisoformat(r["target_utc"]) - start).total_seconds() / 3600 for r in rows])
    metres = np.array([r["models"][model]["errors"]["revolution"]["error_m"] for r in rows])
    # The instrument clock starts at midnight on the calibration date, a day before the test.
    anchor = datetime.fromisoformat(
        read("sentinel", "sentinel-lock.json")["calibration_day"] + "T00:00:00+00:00"
    )
    range_times = np.array([(r["tx_s"] - (start - anchor).total_seconds()) / 3600 for r in ranges])
    range_errors = np.array([r["errors_m"][model] for r in ranges])

    def rms(arr):
        return np.sqrt(np.mean(np.square(arr)))

    inside = metres <= radius
    assert len(rows) == q["n"] and inside.sum() == q["hits90"] and np.isclose(rms(metres), q["rmse_m"])
    assert len(set(r["index"] for r in ranges)) == lsr["n"] and np.isclose(rms(range_errors), lsr["rms_m"])
    assert len(reference) == geometry["n"] and np.isclose(
        rms([v["reference_minus_observed_m"] for v in reference]), geometry["rms_m"]
    )
    assert len(dates) == 2
    for i, date in enumerate(dates):
        ds = result["days"][date]
        p = ds["positions"][model]["revolution"]
        laser_day = ds["laser"][model]
        pos = metres[(times >= i * 24) & (times < (i + 1) * 24)]
        las = range_errors[(range_times >= i * 24) & (range_times < (i + 1) * 24)]
        assert (
            len(pos) == p["n"]
            and np.isclose(rms(pos), p["rmse_m"])
            and len(las) == laser_day["n"]
            and np.isclose(rms(las), laser_day["rms_m"])
        )

    title = "Sentinel-3A: one orbit ahead, checked by ground lasers"
    fig = sheet(
        "REAL SPACECRAFT   /   FIG. 10",
        title,
        "Degree-36 gravity was selected on 1 February 2017. Each hourly forecast used the past hour of navigation data; laser ranges were withheld.",
    )
    header(fig, LEFT, 0.695, "A   /   ORBIT POSITION")
    header(fig, 0.535, 0.695, "B   /   INDEPENDENT LASER RANGING")
    title_text(fig, LEFT, 0.603, f"{q['rmse_m']:.2f} m", 31, family="DejaVu Serif", color=TEAL)
    title_text(fig, 0.174, 0.643, "3D position RMSE", 14, weight="bold")
    base = result["positions"]["degree-10"]["revolution"]
    assert base["n"] == q["n"] and np.isclose(
        rms([r["models"]["degree-10"]["errors"]["revolution"]["error_m"] for r in rows]), base["rmse_m"]
    )
    title_text(
        fig,
        0.174,
        0.604,
        f"{q['n']} one-orbit forecasts; degree-10 baseline: {base['rmse_m']:.1f} m",
        10.8,
        color=DIM,
    )
    title_text(fig, 0.535, 0.603, f"{lsr['rms_m']:.2f} m", 31, family="DejaVu Serif", color=BLUE)
    title_text(fig, 0.660, 0.643, "Laser range RMS error", 14, weight="bold")
    title_text(fig, 0.660, 0.604, f"{lsr['n']} normal points, 1–2 hours ahead", 10.8, color=DIM)
    for x0, x1 in ((LEFT, 0.475), (0.535, RIGHT)):
        rule(fig, 0.579, x0, x1)
    header(fig, LEFT, 0.538, "3D ERROR (m)")
    header(fig, 0.535, 0.538, "PREDICTED MINUS OBSERVED RANGE (m)")
    ax = axis(fig, [0.077, 0.296, 0.397, 0.224], y_grid=True)
    la = axis(fig, [0.574, 0.296, 0.374, 0.224], y_grid=True)
    for aa in (ax, la):
        aa.set_xlim(-0.4, 48.4)
        aa.set_xticks([0, 12, 24, 36], ["2 Feb · 00h", "12h", "3 Feb · 00h", "12h"])
        aa.axvline(24, color=RULE, lw=0.9, ls=(0, (2, 3)))
    ax.set_ylim(0, 2.10)
    ax.set_yticks([0, 0.5, 1, 1.5, 2], ["0", "0.5", "1.0", "1.5", "2.0"])
    ax.axhline(radius, color=RUST, ls=(0, (4, 4)), lw=1.15)
    ax.scatter(times[inside], metres[inside], s=34, color=TEAL, zorder=3)
    ax.scatter(
        times[~inside],
        metres[~inside],
        s=57,
        marker="D",
        edgecolors=RUST,
        facecolors=PAPER,
        linewidths=1.5,
        zorder=4,
    )
    # One marker per normal point. Overlap within a ground-station session is part of the sampling.
    la.set_ylim(-2.3, 2.3)
    la.set_yticks([-2, -1, 0, 1, 2])
    la.axhline(0, color=DIM, lw=0.9)
    la.scatter(range_times, range_errors, s=11, color=BLUE, linewidths=0, alpha=0.52, zorder=3)
    title_text(
        fig,
        LEFT,
        0.218,
        f"Dashed: {radius:.2f} m calibration radius. Diamonds mark the {int((~inside).sum())} misses.",
        11.3,
        color=DIM,
    )
    title_text(
        fig,
        0.535,
        0.218,
        f"{len(set(r['session'] for r in ranges))} laser sessions from {len(set(r['station'] for r in ranges))} stations; points cluster during a pass.",
        11.3,
        color=DIM,
    )
    rule(fig, 0.184)
    p1, p2 = (result["days"][d]["positions"][model]["revolution"] for d in dates)
    l1, l2 = (result["days"][d]["laser"][model] for d in dates)
    title_text(
        fig, LEFT, 0.140, f"Daily position RMSE: {p1['rmse_m']:.2f} / {p2['rmse_m']:.2f} m", 14, weight="bold"
    )
    title_text(
        fig, 0.535, 0.140, f"Daily laser RMS: {l1['rms_m']:.2f} / {l2['rms_m']:.2f} m", 14, weight="bold"
    )
    title_text(
        fig,
        LEFT,
        0.105,
        f"{q['hits90']} of {q['n']} positions fell inside the radius set on 1 February.",
        11.4,
        color=DIM,
    )
    title_text(
        fig,
        0.535,
        0.105,
        f"Daily normal points: {l1['n']} / {l2['n']}. Both time axes use UTC.",
        11.4,
        color=DIM,
    )
    rule(fig, 0.083)
    title_text(
        fig,
        LEFT,
        0.052,
        f"Geometry audit only: interpolating the reference orbit gave {100 * geometry['rms_m']:.1f} cm RMS over {geometry['n']} laser points. It uses future positions and is not a forecast.",
        11,
        color=INK,
    )
    title_text(
        fig,
        LEFT,
        0.024,
        "Sources: TU Graz kinematic orbit and ILRS laser normal points · 2–3 February 2017 UTC · sentinel/reference/sentinel-results.json",
        10.2,
        color=DIM,
    )
    description = (
        f"Position error for {q['n']} one-revolution forecasts and signed independent laser "
        f"range errors for {lsr['n']} normal points on 2 and 3 February 2017. "
        f"Position RMSE was {q['rmse_m']:.2f} m, with {q['hits90']} inside the fixed "
        f"{radius:.2f} m sphere. Forecast laser RMS was {lsr['rms_m']:.2f} m. "
        "The separate geometry audit uses future reference positions."
    )
    return fig, title, description


def calendar_figure():
    """One cell per target hour; laser coverage is scored by transmit time in the same UTC window."""
    root = HERE.parent / "sentinel"
    sources = [
        ("reference", "February", "TVGOGO v3", ["2017-02-02", "2017-02-03"]),
        ("may", "May", "TVGOGO v3", ["2017-05-01", "2017-05-02", "2017-05-03"]),
        ("august", "August", "Operational GNSS", ["2017-08-01", "2017-08-02", "2017-08-03"]),
    ]
    lock_path = root / "reference" / "sentinel-lock.json"
    lock = json.loads(lock_path.read_text())
    lock_hash = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    model = lock["selected"]
    radius = lock["radii_m"][model]
    months = []
    for dirname, month, product, dates in sources:
        ref = root / dirname
        metrics = json.loads((ref / "sentinel-results.json").read_text())
        rows = json.loads((ref / "test-origins.json").read_text())
        laser = json.loads((ref / "test-ranges.json").read_text())
        assert metrics["selected"] == model and metrics["lock_sha256"] == lock_hash
        assert sorted(metrics["days"]) == dates
        slots = np.full((len(dates), 24), np.nan)
        for row in rows:
            if "models" not in row:
                continue
            day = row["target_utc"][:10]
            hour = datetime.fromisoformat(row["target_utc"]).hour
            assert np.isnan(slots[dates.index(day), hour]), "two forecasts for a target hour"
            slots[dates.index(day), hour] = row["models"][model]["errors"]["revolution"]["error_m"]
        pos = metrics["positions"][model]["revolution"]
        lsr = metrics["laser"][model]
        assert np.isclose(radius, pos["radius90_m"])
        assert np.isfinite(slots).sum() == pos["n"] and (slots <= radius).sum() == pos["hits90"]
        assert np.isclose(np.sqrt(np.nanmean(np.square(slots))), pos["rmse_m"])
        assert len(set(v["index"] for v in laser)) == len(laser) == lsr["n"]
        assert np.isclose(np.sqrt(np.mean([v["errors_m"][model] ** 2 for v in laser])), lsr["rms_m"])
        for i, day in enumerate(dates):
            daily = metrics["days"][day]["positions"][model]["revolution"]
            assert np.isfinite(slots[i]).sum() == daily["n"] and (slots[i] <= radius).sum() == daily["hits90"]
        available = metrics["test_date_normal_points"]
        assert len(laser) + len(metrics["excluded_test_range_indices"]) == available
        months.append((month, product, dates, slots, pos, lsr, available))

    title = "A frozen orbit-error radius across three months"
    fig = sheet(
        "REAL SPACECRAFT   /   FIG. 11",
        title,
        f"The gravity model and {radius:.2f} m radius were fixed on 1 February. Each cell scores Sentinel-3A’s position one revolution after the last navigation fix.",
    )
    header(fig, LEFT, 0.690, "2017 ORBIT PRODUCT")
    header(fig, 0.212, 0.690, "DAY")
    header(fig, 0.257, 0.690, "FORECAST TARGET HOUR (UTC)")
    header(fig, 0.736, 0.690, "INSIDE RADIUS", ha="right")
    header(fig, 0.837, 0.690, "3D POSITION", ha="right")
    header(fig, RIGHT, 0.690, "LASER RANGE", ha="right")
    for x, lab in ((0.736, "hits / forecasts"), (0.837, "one-orbit RMSE"), (RIGHT, "1–2 h RMS")):
        title_text(fig, x, 0.659, lab, 10.8, ha="right", color=DIM)

    # Leave half a row between products; empty hours remain visibly empty instead of counting as misses.
    gappy_n = sum(len(m[2]) for m in months) + 0.7 * (len(months) - 1)
    low, high = 0.273, 0.608
    grid = fig.add_axes([0.251, low, 0.358, high - low], facecolor="none")
    grid.set_xlim(-0.7, 23.7)
    grid.set_ylim(gappy_n - 0.5, -0.5)
    grid.spines[:].set_visible(False)
    grid.set_yticks([])
    grid.xaxis.tick_top()
    grid.set_xticks([0, 3, 6, 9, 12, 15, 18, 21, 23], ["00", "03", "06", "09", "12", "15", "18", "21", "23"])
    grid.tick_params(axis="x", length=0, pad=2, labelsize=10.6, colors=DIM)
    green = "#8DBDB1"

    def fy(index):
        return high - (index + 0.5) * (high - low) / gappy_n

    offset = 0.0
    for j, (month, product, dates, slots, pos, lsr, available) in enumerate(months):
        if j:
            rule(fig, fy(offset - 0.85))
        mid = fy(offset + (len(dates) - 1) / 2)
        title_text(fig, LEFT, mid + 0.011, month, 17, weight="bold", va="center")
        title_text(fig, LEFT, mid - 0.021, product, 11.4, color=DIM, va="center")
        for i, (day, errors) in enumerate(zip(dates, slots, strict=True)):
            y = offset + i
            title_text(fig, 0.225, fy(y), day[-2:], 11.4, color=DIM, ha="center", va="center")
            for state, mask in (
                ("in", errors <= radius),
                ("out", errors > radius),
                ("missing", ~np.isfinite(errors)),
            ):
                hours = np.flatnonzero(mask)
                ys = np.full(len(hours), y)
                stroke, fill = {"in": (green, green), "out": (RUST, RUST), "missing": ("#98A9AB", PAPER)}[
                    state
                ]
                grid.scatter(
                    hours,
                    ys,
                    s=134,
                    marker="s",
                    edgecolors=stroke,
                    facecolors=fill,
                    linewidths=0.8,
                    clip_on=False,
                )
                if state == "out":
                    grid.plot(hours, ys, ls="", marker="x", color=PAPER, markersize=5.5, markeredgewidth=1.1)
        title_text(
            fig,
            0.736,
            mid + 0.012,
            f"{pos['hits90']} / {pos['n']}",
            17,
            ha="right",
            va="center",
            weight="bold",
        )
        title_text(
            fig,
            0.736,
            mid - 0.021,
            f"{100 * pos['coverage90']:.1f}%",
            11.4,
            ha="right",
            va="center",
            color=DIM,
        )
        title_text(fig, 0.837, mid + 0.012, f"{pos['rmse_m']:.2f} m", 16, ha="right", va="center", color=TEAL)
        title_text(fig, RIGHT, mid + 0.012, f"{lsr['rms_m']:.2f} m", 16, ha="right", va="center", color=BLUE)
        title_text(
            fig,
            RIGHT,
            mid - 0.021,
            f"{lsr['n']:,} / {available:,} points",
            11.4,
            ha="right",
            va="center",
            color=DIM,
        )
        offset += len(dates) + 0.7
    for x, color, fill, symbol, label in (
        (0.257, green, green, "", "Inside"),
        (0.337, RUST, RUST, "x", "Outside"),
        (0.431, "#98A9AB", PAPER, "", "No eligible target"),
    ):
        fig.add_artist(
            Line2D(
                [x],
                [0.220],
                transform=fig.transFigure,
                marker="s",
                markersize=9,
                markeredgecolor=color,
                markerfacecolor=fill,
                ls="",
            )
        )
        if symbol:
            fig.add_artist(
                Line2D(
                    [x],
                    [0.220],
                    transform=fig.transFigure,
                    marker=symbol,
                    markersize=5,
                    markeredgecolor=PAPER,
                    ls="",
                )
            )
        title_text(fig, x + 0.011, 0.220, label, 11.4, va="center", color=DIM)
    rule(fig, 0.182)
    title_text(
        fig,
        LEFT,
        0.126,
        f"The fixed radius covered {months[1][4]['coverage90']:.1%} in May and {months[2][4]['coverage90']:.1%} in August, which also used a different orbit product.",
        14.8,
        weight="bold",
    )
    title_text(
        fig,
        LEFT,
        0.083,
        "TVGOGO v3 ends in May. August uses the TU Graz operational GNSS series. Laser counts show scored / archived points. Adjacent hourly forecasts overlap.",
        11.5,
        color=DIM,
    )
    title_text(
        fig,
        LEFT,
        0.044,
        "Sources: TU Graz kinematic orbit solutions, ILRS laser normal points and the 1 February 2017 lock · sentinel/{reference,may,august}/sentinel-results.json",
        10.8,
        color=DIM,
    )
    counts = "; ".join(
        f"{m}: {p['hits90']} of {p['n']} inside, position RMSE {p['rmse_m']:.2f} m and laser RMS {laser['rms_m']:.2f} m on {laser['n']} of {available} laser points"
        for m, _, _, _, p, laser, available in months
    )
    description = f"One cell per eligible target UTC hour. The {radius:.2f} m radius was kept fixed. {counts}. August uses a different orbit product."
    return fig, title, description


def export(stem, fig, title, description):
    path = HERE / stem
    fig.savefig(path.with_suffix(".png"), dpi=100, metadata={"Title": title, "Description": description})
    fig.savefig(
        path.with_suffix(".pdf"),
        metadata={"Title": title, "Subject": description, "CreationDate": None, "ModDate": None},
    )
    svg = path.with_suffix(".svg")
    fig.savefig(svg, metadata={"Title": title, "Date": None})
    source = svg.read_text().replace('width="1152pt" height="648pt"', 'width="1600" height="900"')
    source = source.replace("<svg ", f'<svg role="img" aria-labelledby="{stem}-title {stem}-description" ', 1)
    source = source.replace("<title>", f'<title id="{stem}-title">', 1)
    source = source.replace(
        "</title>", f'</title>\n <desc id="{stem}-description">{escape(description)}</desc>', 1
    )
    source = source.replace("'DejaVu Sans'", "'DejaVu Sans', Helvetica, Arial, sans-serif")
    source = source.replace("'DejaVu Serif'", "'DejaVu Serif', Georgia, serif")
    svg.write_text("\n".join(line.rstrip() for line in source.splitlines()) + "\n")
    plt.close(fig)


def main():
    drawers = {
        "fleet-allocation": fleet,
        "blackout-dynamics": dynamics,
        "sentinel-forecast": sentinel,
        "sentinel-replication": calendar_figure,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=drawers, help="Render one figure (default: render all four)")
    parser.add_argument(
        "--fleet-traces", type=Path, help="Rebuild the compact count from saved fleet-<seed>.jsonl.gz files"
    )
    args = parser.parse_args()
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "svg.hashsalt": "orbit-observatory-figures",
            "axes.unicode_minus": True,
        }
    )
    if args.fleet_traces:
        summary_from_traces(args.fleet_traces, read("fleet", "results.json"))
    for stem in [args.only] if args.only else drawers:
        export(stem, *drawers[stem]())


if __name__ == "__main__":
    main()
