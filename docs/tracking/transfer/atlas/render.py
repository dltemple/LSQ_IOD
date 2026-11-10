"""Build the offline 2019 Sentinel-3 report from the two published score files."""

import argparse
import hashlib
import json
import math
import os
import subprocess
from datetime import datetime
from html import escape
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
CANDIDATES = ("physics", "mean", "ridge", "gru")
NAMES = {"physics": "Physics only", "mean": "Mean residual", "ridge": "Linear ridge", "gru": "Recurrent GRU"}
SHIPS = {"s3a": "Sentinel-3A", "s3b": "Sentinel-3B"}
BLOCKS = {"2019-09-01": "September", "2019-11-01": "November"}
PAPER, INK, DIM, GREEN, RUST, LINE = "#faf9f5", "#132d38", "#485f68", "#007568", "#9d471e", "#cfdbd8"


def rms(values):
    return math.sqrt(math.fsum(value * value for value in values) / len(values)) if values else None


def metres(value):
    return "n/a" if value is None else f"{value:.2f} m"


def pct(value):
    return "n/a" if value is None else f"{value:.1f}%"


def signed(value):
    return "n/a" if value is None else f"{value:+.1f}%"


def utc(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.utcoffset() is None or stamp.utcoffset().total_seconds() != 0:
        raise ValueError(f"expected an explicit UTC timestamp: {value}")
    return stamp


def equal_score(actual, published, key):
    if actual is None and published is None:
        return
    if actual is None or published is None or not math.isclose(actual, published, rel_tol=1e-8, abs_tol=2e-7):
        raise ValueError(f"record mismatch for {key}: {actual} vs published {published}")


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit(x):
    length = math.hypot(*x)
    return [v / length for v in x]


def verify_cartesian(row):
    state = row["physics_terminal"]
    radial, normal = unit(state[:3]), unit(cross(state[:3], state[3:]))
    miss = [a - b for a, b in zip(state[:3], row["reference_m"], strict=True)]
    base = [
        math.fsum(a * b for a, b in zip(miss, vec, strict=True))
        for vec in (radial, cross(normal, radial), normal)
    ]
    for model, correction in row["corrections_rtn_m"].items():
        for v, c, e in zip(base, correction, row["errors_rtn_m"][model], strict=True):
            equal_score(v + c, e, f"{row['sat']}/{row['origin_utc']}/{model}/Cartesian error")


def summary(origins, ranges, result, radii, label):
    population = {}
    for name in CANDIDATES:
        v = [row["errors_rtn_m"][name] for row in origins]
        norms = [math.hypot(*vec) for vec in v]
        e = [row["errors_m"][name] for row in ranges]
        stats = {
            "n": len(v),
            "rmse_m": rms(norms),
            "radial_rmse_m": rms([vec[0] for vec in v]),
            "hits": sum(x <= radii[name] for x in norms),
            "radius_m": radii[name],
            "laser_n": len(e),
            "laser_rmse_m": rms(e),
        }
        for key, value in stats.items():
            equal_score(value, result["models"][name].get(key), f"{label}/{name}/{key}")
        population[name] = stats
        if origins:
            component_rms = [rms([vec[j] for vec in v]) for j in range(3)]
            if "rtn_rmse_m" in result["models"][name]:
                for x, published in zip(component_rms, result["models"][name]["rtn_rmse_m"], strict=True):
                    equal_score(x, published, f"{label}/{name}/RTN RMS")
            stats["component_rms_m"] = component_rms
    gain = {}
    for name in CANDIDATES:
        baseline = population["physics"]["rmse_m"]
        gain[name] = 100 * (1 - population[name]["rmse_m"] / baseline) if baseline else None
        if name in result.get("gain_pct", {}):
            equal_score(gain[name], result["gain_pct"][name], f"{label}/{name}/gain")
    intervals = result.get("paired95_pct", {})
    return {
        "models": population,
        "gain": gain,
        "interval": intervals,
        "stations": len({p["station"] for p in ranges}),
        "ages": [min(p["lead_s"] for p in ranges), max(p["lead_s"] for p in ranges)] if ranges else [],
    }


def make_data(reference):
    inputs = {k: (reference / f"{k}.json").read_bytes() for k in ("records", "results")}
    records, results = (json.loads(inputs[k]) for k in ("records", "results"))
    if set(results["models"]) != set(CANDIDATES) or results["selected"] not in CANDIDATES:
        raise ValueError("expected the four registered models and the July selection")
    origins, ranges = records["origins"], records["laser"]
    if len({(r["sat"], r["block"], r["origin_utc"]) for r in origins}) != len(origins):
        raise ValueError("an origin appeared more than once within a spacecraft/block")
    if len({(q["sat"], q["block"], q["index"]) for q in ranges}) != len(ranges):
        raise ValueError("a laser return appeared more than once")
    known = set(CANDIDATES)
    for r in origins:
        if r["sat"] not in SHIPS or r["block"] not in BLOCKS or set(r["errors_rtn_m"]) != known:
            raise ValueError("unknown population or missing paired prediction")
        for xyz in r["errors_rtn_m"].values():
            if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
                raise ValueError("expected three finite RTN error coordinates in metres")
        period = (utc(r["target_utc"]) - utc(r["origin_utc"])).total_seconds()
        if period <= 0 or abs(period - r["period_s"]) > 2:
            raise ValueError("origin and target do not identify the recorded one-revolution forecast")
        if reference.resolve() == (HERE.parent / "reference").resolve() or "physics_terminal" in r:
            verify_cartesian(r)
    for q in ranges:
        if q["sat"] not in SHIPS or q["block"] not in BLOCKS or set(q["errors_m"]) != known:
            raise ValueError("unknown laser population or missing paired prediction")
        if not 3600 - 1e-3 <= q["lead_s"] < 7200 + 1e-3 or not all(
            math.isfinite(v) for v in q["errors_m"].values()
        ):
            raise ValueError("expected a real 1–2 hour laser lead and finite model errors")
        if reference.resolve() == (HERE.parent / "reference").resolve() or "predicted_m" in q:
            for m in CANDIDATES:
                equal_score(
                    q["predicted_m"][m] - q["observed_m"],
                    q["errors_m"][m],
                    f"{q['sat']}/{q['index']}/{m}/laser",
                )
    radii = results["radius_m"]
    views, points = {}, {}
    for sat in SHIPS:
        ship_rows = sorted((r for r in origins if r["sat"] == sat), key=lambda r: r["target_utc"])
        ship_ranges = [q for q in ranges if q["sat"] == sat]
        views[sat] = {"all": summary(ship_rows, ship_ranges, results["spacecraft"][sat], radii, sat)}
        points[sat] = {}
        for block in BLOCKS:
            o = [r for r in ship_rows if r["block"] == block]
            rs = [q for q in ship_ranges if q["block"] == block]
            key = f"{sat}/{block}"
            if key not in results["blocks"]:
                if o or rs:
                    raise ValueError(f"missing result for {key}")
                continue
            views[sat][block] = summary(o, rs, results["blocks"][key], radii, key)
            points[sat][block] = [
                [r["origin_utc"], r["target_utc"], r["period_s"], *[r["errors_rtn_m"][m] for m in CANDIDATES]]
                for r in o
            ]
    ages = [r["period_s"] / 60 for r in origins]
    return {
        "models": list(CANDIDATES),
        "names": NAMES,
        "ships": SHIPS,
        "blocks": BLOCKS,
        "selected": results["selected"],
        "passed": bool(results["gate"]["pass"]),
        "views": views,
        "points": points,
        "origin_n": len(origins),
        "range_n": len(ranges),
        "median_period_min": median(ages) if ages else None,
        "hash": {k: hashlib.sha256(v).hexdigest() for k, v in inputs.items()},
    }


def decision(data):
    chosen = data["selected"]
    if chosen == "physics":
        return "July selected the uncorrected gravity forecast.", "Keep physics as the default"
    if data["passed"]:
        return (
            f"The {NAMES[chosen].lower()} correction passed the registered comparison on both spacecraft.",
            "Use the selected correction on these arcs",
        )
    b = data["views"]["s3b"]["all"]["models"]
    if all(
        data["views"][s]["all"]["gain"][chosen] is not None and data["views"][s]["all"]["gain"][chosen] < 0
        for s in SHIPS
    ):
        return (
            f"July selected {NAMES[chosen]}, but it increased total position error on both spacecraft. "
            f"On unseen Sentinel-3B, 3D RMSE rose from {metres(b['physics']['rmse_m'])} to {metres(b[chosen]['rmse_m'])}; "
            f"radial RMSE changed from {metres(b['physics']['radial_rmse_m'])} to {metres(b[chosen]['radial_rmse_m'])}.",
            "Keep physics as the default",
        )
    return (
        f"July selected the {NAMES[chosen].lower()} correction. It did not clear every test on both spacecraft.",
        "Keep physics as the default",
    )


def check_detail(view, block_views, method):
    base, cand = (view["models"][k] for k in ("physics", method))
    if base["rmse_m"] is None or not cand["n"]:
        return [None] * 5
    laser_gain = None
    if all(v and v["models"][method]["laser_n"] for v in block_views) and base["laser_rmse_m"]:
        laser_gain = 100 * (cand["laser_rmse_m"] / base["laser_rmse_m"] - 1)
    return [
        view["gain"][method],
        sum(v and v["gain"][method] is not None and v["gain"][method] > 0 or 0 for v in block_views),
        laser_gain,
        100 * cand["hits"] / cand["n"],
        100 * (cand["radius_m"] / base["radius_m"] - 1) if base["radius_m"] else None,
    ]


def gate_table(data):
    method = data["selected"]
    readouts = []
    for ship in SHIPS:
        views = data["views"][ship]
        readouts.append(check_detail(views["all"], [views.get(b) for b in BLOCKS], method))
    rows = [
        ("Pooled 3D RMSE reduction", "≥ 10%", lambda v: signed(v), lambda x: x >= 10),
        (
            "Blocks with lower 3D RMSE",
            "2 of 2",
            lambda v: "n/a" if v is None else f"{v} of 2",
            lambda x: x == 2,
        ),
        ("Change in laser range RMS", "≤ +5%", lambda v: signed(v), lambda x: x <= 5),
        ("Inside August radius", "≥ 85%", lambda v: pct(v), lambda x: x >= 85),
        ("Change in radius vs physics", "≤ +10%", lambda v: signed(v), lambda x: x <= 10),
    ]
    html = []
    for i, (label, limit, fmt, passes) in enumerate(rows):
        cells = []
        for v in readouts:
            x = v[i]
            status = "unavailable" if x is None else "met" if passes(x) else "missed"
            cells.append(
                f'<td>{fmt(x)} <span class="gate-dot {status}" aria-label="{status}" title="{status}">{ {"met": "✓", "missed": "×", "unavailable": "·"}[status] }</span></td>'
            )
        html.append(f"<tr><th scope='row'>{label}</th><td>{limit}</td>{''.join(cells)}</tr>")
    return "".join(html)


def all_scores(data):
    rows = []
    for ship in SHIPS:
        for block, view in data["views"][ship].items():
            for name, stat in view["models"].items():
                rows.append(
                    f'<tr><th scope="row">{SHIPS[ship]}</th><td>{BLOCKS.get(block, "Both blocks")}</td><td>{NAMES[name]}</td>'
                    f"<td>{stat['n']}</td><td>{metres(stat['rmse_m'])}</td><td>{metres(stat['radial_rmse_m'])}</td>"
                    f"<td>{stat['hits']}/{stat['n']}</td><td>{metres(stat['radius_m'])}</td>"
                    f"<td>{stat['laser_n']}</td><td>{metres(stat['laser_rmse_m'])}</td></tr>"
                )
    return "".join(rows)


def followup_table(headers, rows):
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join(
        f'<tr><th scope="row">{escape(r[0])}</th>'
        + "".join(f"<td>{escape(str(v))}</td>" for v in r[1:])
        + "</tr>"
        for r in rows
    )
    return f'<div class="table-scroll"><table class="follow-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def coast_application(reference):
    source = reference.parent / "coast" / "reference" / "coast-results.json"
    if not source.is_file():
        return '<article id="coast-result"><span class="eyebrow">Water level · protocol</span><h3>Six hours without a tide gauge</h3><p>Withhold a second gauge and compare a fitted tide correction with carrying its last observed residual forward.</p></article>'
    report = json.loads(source.read_text())
    assert report["lead_hours"] == 6
    stations = report["stations"]
    rows = []
    for key, label in (("9414290", "San Francisco"), ("9413450", "Monterey")):
        v = stations[key]["methods"]
        rows.append(
            [
                label,
                str(v["ridge"]["n"]),
                f"{v['persistence']['rmse_cm']:.2f}",
                f"{v['ridge']['rmse_cm']:.2f}",
            ]
        )
    return (
        '<article id="coast-result"><span class="eyebrow">Water level · 2020 gauge test</span>'
        "<h3>Six hours without a tide gauge</h3><p>Fit a linear correction to astronomical tides with historical data from San Francisco. Compare it with carrying the most recent observed tide residual forward. Monterey contributed no training data.</p>"
        + followup_table(("Site", "Forecasts", "Persistence", "Ridge"), rows)
        + '<p class="caption">Six-hour water-level RMSE, centimetres. The two California sites can experience the same weather. These are simulated outages in observed time series.</p>'
        + '<a class="source" href="../coast/README.md">Read the coastal experiment →</a></article>'
    )


def radial_application(reference):
    source = reference.parent / "radial" / "reference" / "results.json"
    if not source.is_file():
        return '<article id="radial-result"><span class="eyebrow">Orbit height · registered follow-up</span><h3>Correct just the radial component</h3><p>The proposed follow-up keeps gravity along and across the track, applying the frozen correction only along the radius. February, June and October 2020 are reserved for both spacecraft.</p><a href="../radial-protocol.md">Read the new protocol →</a></article>'
    report = json.loads(source.read_text())
    raw = json.loads(source.with_name("records.json").read_text())
    for origin in raw["origins"]:
        verify_cartesian(origin)
    for row in raw["laser"]:
        for model, pred in row["predicted_m"].items():
            equal_score(pred - row["observed_m"], row["errors_m"][model], f"{row['sat']}/2020/{model}/laser")
    for cohort, view in (report["spacecraft"] | report["blocks"]).items():
        ship, _, block = cohort.partition("/")
        o = [r for r in raw["origins"] if r["sat"] == ship and (not block or r["block"] == block)]
        laser = [r for r in raw["laser"] if r["sat"] == ship and (not block or r["block"] == block)]
        for model, stats in view["models"].items():
            axes = [r["errors_rtn_m"][model] for r in o]
            fields = {
                "n": len(axes),
                "laser_n": len(laser),
                "rmse_m": rms([math.hypot(*vec) for vec in axes]),
                "radial_rmse_m": rms([vec[0] for vec in axes]),
                "laser_rmse_m": rms([r["errors_m"][model] for r in laser]),
                "radial_hits": sum(abs(vec[0]) <= stats["radial_radius_m"] for vec in axes),
            }
            for key, value in fields.items():
                equal_score(value, stats[key], f"{cohort}/2020/{model}/{key}")
    gate = report["gate"]
    chosen = gate["recommended"]
    shown = "ridge" if chosen == "physics" else chosen
    entries = [report["spacecraft"][ship]["models"] for ship in SHIPS]
    out = [
        [label, *[f"{s['physics'][key]:.3f} → {s[shown][key]:.3f}" for s in entries]]
        for key, label in (
            ("radial_rmse_m", "Radial RMSE"),
            ("rmse_m", "3D RMSE"),
            ("laser_rmse_m", "Laser RMS"),
        )
    ]
    out.append(
        ["Positions / laser points", *[f"{s[shown]['n']:,} / {s[shown]['laser_n']:,}" for s in entries]]
    )
    return (
        '<article id="radial-result"><span class="eyebrow">Orbit height · fresh 2020 dates</span>'
        "<h3>Correct just the radial component</h3><p>The 2019 result suggested keeping gravity along and across the track. A separately registered test applied the frozen radial corrections on February, June and October dates in 2020.</p>"
        + followup_table((f"Physics → {NAMES[shown]} (m)", "Sentinel-3A", "Sentinel-3B"), out)
        + '<p class="caption">The registered rule selected '
        + escape(NAMES[chosen])
        + ". "
        + (
            "The GRU also qualified but did not establish an advantage over ridge. "
            if gate["qualifies"]["gru"] and not gate["neural_win"]
            else ""
        )
        + "Total position error includes the other two directions.</p>"
        + '<a class="source" href="../radial/README.md">Read the radial follow-up →</a>'
        + '<div class="export-links"><b>Radial figure:</b><a href="radial-altitude.png">PNG</a><a href="radial-altitude.svg">SVG</a><a href="radial-altitude.pdf">PDF</a></div></article>'
    )


def build(reference, output):
    data = make_data(reference)
    chosen = data["selected"]
    method = "gru" if chosen == "physics" else chosen
    checkpoint, verdict = decision(data)
    document = (HERE / "template.html").read_text()
    is_example = reference.resolve() != (HERE.parent / "reference").resolve()
    if is_example and output.resolve() == HERE.resolve():
        raise ValueError("choose a separate output directory for alternate records")
    values = {
        "CSS": (HERE / "style.css").read_text().strip(),
        "SCRIPT": (HERE / "report.js").read_text().strip(),
        "COAST": coast_application(reference),
        "RADIAL": radial_application(reference),
        "TITLE": verdict,
        "CONCLUSION": checkpoint,
        "SELECTED": NAMES[chosen],
        "ORIGINS": str(data["origin_n"]),
        "RANGES": f"{data['range_n']:,}",
        "PERIOD": "Unavailable"
        if data["median_period_min"] is None
        else f"{data['median_period_min']:.1f} min",
        "GATES": gate_table(data),
        "SCORES": all_scores(data),
        "DATA": json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
        "SOURCE_HASH": data["hash"]["records"],
        "SUMMARY_HASH": data["hash"]["results"],
        "EXAMPLE": '<p class="mock">Preview only · alternate local inputs.</p>' if is_example else "",
    }
    for key, value in values.items():
        document = document.replace(f"@@{key}@@", value)
    if "@@" in document:
        raise ValueError("unfilled report template")
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.html").write_text(document)
    (output / "comparison.svg").write_text(figure(data, method, is_example))
    radial = reference.parent / "radial" / "reference" / "results.json"
    if radial.is_file():
        (output / "radial-altitude.svg").write_text(radial_figure(json.loads(radial.read_text())))
    return data


class Sheet:
    def __init__(self, title, description):
        self.lines = [
            '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title description" viewBox="0 0 1600 900" width="1600" height="900">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="description">{escape(description)}</desc>',
            f'<rect width="1600" height="900" fill="{PAPER}"/><g font-family="DejaVu Sans, Arial, sans-serif" fill="{INK}">',
        ]

    def render(self):
        return "\n".join(self.lines + ["</g></svg>", ""])

    def label(self, x, y, value, size=20, color=INK, extra=""):
        self.lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" {extra}>{escape(str(value))}</text>'
        )

    def line(self, x1, y1, x2, y2, width=1, color=LINE):
        self.lines.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'
        )

    def dot(self, x, y, color):
        self.lines.append(
            f'<circle cx="{x:.2f}" cy="{y}" r="7" fill="{color}" stroke="{PAPER}" stroke-width="2"/>'
        )

    def square(self, x, y):
        self.lines.append(
            f'<rect x="{x - 5:.2f}" y="{y - 5}" width="10" height="10" fill="{PAPER}" stroke="{INK}" stroke-width="2.4"/>'
        )


def figure(data, method, development=False):
    """An export distinct from the interactive chart: paired block-level RMSE by measurement."""
    cohorts = [(s, b, data["views"][s].get(b)) for s in SHIPS for b in BLOCKS]
    tradeoff = all(
        view
        and view["models"][method]["rmse_m"] is not None
        and view["models"][method]["radial_rmse_m"] < view["models"]["physics"]["radial_rmse_m"]
        and view["models"][method]["rmse_m"] > view["models"]["physics"]["rmse_m"]
        and view["models"][method]["laser_rmse_m"] is not None
        and view["models"][method]["laser_rmse_m"] > view["models"]["physics"]["laser_rmse_m"]
        for _, _, view in cohorts
    )
    sheet = Sheet(
        "One orbit later: paired errors by spacecraft and time block",
        f"Compare physics with {NAMES[method]} at one revolution using the same origins. Lower errors are better. Laser RMS uses independent returns at one to two hours. All units are metres.",
    )
    label, line, dot, square = sheet.label, sheet.line, sheet.dot, sheet.square
    label(80, 50, "ORBIT TRACKING LAB     /     ARCHIVAL TRANSFER STUDY", 21, GREEN, 'font-weight="bold"')
    label(1520, 50, "FIELD FIGURE 12  ·  2019", 19, DIM, 'text-anchor="end"')
    line(80, 72, 1520, 72)
    headline = "Lower radial error, higher 3D error" if tradeoff else "One orbit later, on two spacecraft"
    label(80, 150, headline, 55, extra='font-family="DejaVu Serif, Georgia, serif"')
    subtitle = (
        f"{NAMES[method]} reduced radial position error but increased total position and laser range error in all four 2019 test blocks."
        if tradeoff
        else f"{NAMES[method]} and gravity-only forecasts used the same observations in each test block."
    )
    if development:
        subtitle = "Preview from alternate local inputs. This is separate from the published replay."
    label(80, 198, subtitle, 22, DIM)
    square(93, 247)
    label(113, 254, "Physics only", 21)
    dot(325, 247, GREEN)
    label(343, 254, NAMES[method], 21)
    label(1520, 254, "Lower is better on all three axes", 20, DIM, 'text-anchor="end"')
    line(80, 279, 1520, 279)
    metrics = (
        ("rmse_m", "3D position", "One-revolution RMSE"),
        ("radial_rmse_m", "Radial position", "One-revolution RMSE"),
        ("laser_rmse_m", "Laser range", "1–2 hour RMS"),
    )
    for j, (metric, title, unit) in enumerate(metrics):
        left = 410 + j * 378
        end = left + 333
        label(left, 335, title, 31, extra='font-family="DejaVu Serif, Georgia, serif"')
        label(left, 369, unit + " (m)", 20, DIM)
        values = [
            u["models"][m][metric]
            for _, _, u in cohorts
            if u
            for m in ("physics", method)
            if u["models"][m][metric] is not None
        ]
        greatest = max(values, default=1) or 1
        mag = 10 ** math.floor(math.log10(greatest))
        top = (next(k for k in (1, 2, 2.5, 4, 5, 7.5, 10) if k * mag >= greatest - 1e-13)) * mag
        for tick in (0, 0.5, 1):
            x = left + tick * (end - left)
            line(x, 394, x, 649)
            label(
                x,
                685,
                f"{tick * top:g}",
                20,
                DIM,
                f'text-anchor="{"start" if tick == 0 else "end" if tick == 1 else "middle"}"',
            )
        for i, (sat, block, view) in enumerate(cohorts):
            y = 427 + i * 64
            if j == 0:
                label(82, y + 5, SHIPS[sat], 23, INK, 'font-weight="bold"')
                label(242, y + 5, BLOCKS[block][:3] + " 01–03", 20, DIM)
            if not view or view["models"][method][metric] is None:
                label(left + 12, y + 5, "No eligible score", 18, DIM)
                continue
            v = [view["models"][m][metric] for m in ("physics", method)]
            a, b = [left + t / top * (end - left) for t in v]
            line(a, y - 4, b, y + 4, 2.5, DIM)
            square(a, y - 4)
            dot(b, y + 4, GREEN)
    line(80, 726, 1520, 726)
    label(
        80,
        777,
        f"{data['origin_n']:,} orbit forecasts  /  {data['range_n']:,} held-out laser normal points",
        28,
        extra='font-weight="bold"',
    )
    label(
        80,
        821,
        "Each block begins on the first of the month and lasts three UTC days. Sentinel-3B was unseen in development.",
        20,
        DIM,
    )
    label(
        80,
        859,
        "Source: TU Graz operational kinematic positions, ILRS laser observations and the locked 2019 transfer replay.",
        18,
        DIM,
    )
    return sheet.render()


def radial_figure(report):
    """Six untouched 2020 calendar blocks, with measurement units separated by panel."""
    blue = "#42649a"
    right = 'text-anchor="end"'
    bold = 'font-weight="bold"'
    serif = 'font-family="DejaVu Serif, Georgia, serif"'
    ships = [report["spacecraft"][sat]["models"] for sat in SHIPS]
    blocks = sorted(report["blocks"].items())
    shown = report["gate"]["recommended"]
    if shown == "physics":
        shown = "ridge"
    n_origins = sum(s["physics"]["n"] for s in ships)
    n_laser = sum(s["physics"]["laser_n"] for s in ships)
    cm = [s[shown]["radial_rmse_m"] * 100 for s in ships]
    sheet = Sheet(
        "Radial-only orbit corrections on fresh 2020 dates",
        f"Radial position RMSE in centimetres across six 2020 spacecraft/time blocks. "
        f"Across {n_origins} forecasts, {NAMES[shown]} gave {cm[0]:.1f} cm on Sentinel-3A and {cm[1]:.1f} cm on Sentinel-3B. "
        f"A separate table shows full position and independent laser errors in metres; {n_laser} normal points were scored.",
    )
    txt, line = sheet.label, sheet.line

    def triangle(x, y):
        sheet.lines.append(
            f'<path d="M{x:.2f} {y - 6.5} l6.5 12 h-13 Z" fill="{PAPER}" stroke="{blue}" stroke-width="2.3"/>'
        )

    txt(80, 50, "ORBIT TRACKING LAB     /     RADIAL CONFIRMATION", 21, GREEN, bold)
    txt(1520, 50, "FIELD FIGURE 13  ·  2020", 19, DIM, right)
    line(80, 72, 1520, 72)
    lower = all(s[shown]["radial_rmse_m"] < s["physics"]["radial_rmse_m"] for s in ships)
    headline = (
        f"Radial error fell to {min(cm):.0f}–{max(cm):.0f} cm after one orbit"
        if lower
        else "Radial position after one orbit"
    )
    txt(80, 150, headline, 55, extra=serif)
    txt(
        80,
        198,
        "Only the radial correction was applied. Along-track and cross-track positions still came from the gravity model.",
        22,
        DIM,
    )
    sheet.square(93, 247)
    txt(114, 254, NAMES["physics"], 21)
    sheet.dot(312, 247, GREEN)
    txt(333, 254, NAMES["ridge"], 21)
    triangle(540, 247)
    txt(562, 254, NAMES["gru"], 21)
    txt(1520, 254, "One-revolution position  /  1–2 hour laser range", 19, DIM, right)
    line(80, 279, 1520, 279)

    txt(80, 324, "Radial RMSE by test window", 32, extra=serif)
    txt(80, 356, "Centimetres · first three UTC days of each month", 19, DIM)
    txt(80, 398, "SPACECRAFT", 15, DIM, bold)
    txt(232, 398, "MONTH", 15, DIM, bold)
    txt(857, 398, "ORIGINS", 15, DIM, right + " " + bold)
    left, width = 365, 398
    max_value = max(
        v["models"][m]["radial_rmse_m"] * 100 for _, v in blocks for m in ("physics", "ridge", "gru")
    )
    step = max(1, 5 * math.ceil((max_value / 4) / 5))
    ceiling = step * 4
    for tick in range(5):
        x = left + width * tick / 4
        line(x, 411, x, 692)
        txt(x, 398, str(tick * step), 17, DIM, 'text-anchor="middle"')
    for i, (group, view) in enumerate(blocks):
        sid, start = group.split("/")
        y = 433 + i * 43 + (20 if i >= 3 else 0)
        txt(80, y + 6, SHIPS[sid], 22, INK, bold)
        txt(232, y + 6, datetime.fromisoformat(start).strftime("%b"), 21, DIM)
        stats = view["models"]
        x = {m: left + width * stats[m]["radial_rmse_m"] * 100 / ceiling for m in ("physics", "ridge", "gru")}
        line(x["ridge"], y, x["physics"], y, 2, "#95a7a1")
        sheet.square(x["physics"], y)
        sheet.dot(x["ridge"], y - 4, GREEN)
        triangle(x["gru"], y + 5)
        txt(857, y + 6, str(stats["physics"]["n"]), 20, DIM, right)
    line(80, 548, 857, 548)

    line(896, 304, 896, 693)
    txt(938, 324, "Full position and laser range", 32, extra=serif)
    txt(938, 356, "Metres · pooled within each spacecraft", 19, DIM)
    columns = [1270, 1391, 1518]
    for i, (sid, stats) in enumerate(zip(SHIPS, ships, strict=True)):
        y = 410 + 148 * i
        txt(938, y, SHIPS[sid], 23, INK, bold)
        txt(
            1520,
            y,
            f"{stats['physics']['n']:,} forecasts  /  {stats['physics']['laser_n']:,} laser points",
            17,
            DIM,
            right,
        )
        line(938, y + 12, 1520, y + 12)
        for x, name in zip(columns, ("PHYSICS", "RIDGE", "GRU"), strict=True):
            txt(x, y + 38, name, 15, DIM, right + " " + bold)
        for j, (metric, label) in enumerate(
            (("rmse_m", "3D position RMSE"), ("laser_rmse_m", "Laser range RMS"))
        ):
            yy = y + 70 + 31 * j
            txt(938, yy, label, 19)
            for x, method, color in zip(
                columns, ("physics", "ridge", "gru"), (INK, GREEN, blue), strict=True
            ):
                txt(x, yy, f"{stats[method][metric]:.3f}", 20, color, right)
    line(80, 726, 1520, 726)
    before_after = [
        f"{s['physics']['radial_rmse_m'] * 100:.1f} → {s[shown]['radial_rmse_m'] * 100:.1f} cm" for s in ships
    ]
    txt(
        80,
        775,
        f"{NAMES[shown]} vs physics  /  3A: {before_after[0]}    ·    3B: {before_after[1]}",
        28,
        extra=bold,
    )
    txt(
        80,
        817,
        f"{n_origins:,} matched forecasts and {n_laser:,} held-out laser returns. The dates were reserved after the 2019 full-vector test.",
        20,
        DIM,
    )
    txt(
        80,
        857,
        "Source: TU Graz kinematic positions, ILRS laser normal points and the frozen 2020 radial replay. No sea-surface heights were scored.",
        18,
        DIM,
    )
    return sheet.render()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, default=HERE.parent / "reference")
    ap.add_argument("--output", type=Path, default=HERE)
    ap.add_argument(
        "--exports", action="store_true", help="write 1600×900 PNG and vector PDF with rsvg-convert"
    )
    opts = ap.parse_args()
    data = build(opts.reference, opts.output)
    if opts.exports:
        for stem in ("comparison", "radial-altitude"):
            if not (opts.output / f"{stem}.svg").is_file():
                continue
            for fmt in ("png", "pdf"):
                subprocess.run(
                    [
                        "rsvg-convert",
                        "--format",
                        fmt,
                        "--output",
                        str(opts.output / f"{stem}.{fmt}"),
                        str(opts.output / f"{stem}.svg"),
                    ],
                    check=True,
                    env={**os.environ, "SOURCE_DATE_EPOCH": "1572825600"},
                )
    print(f"{data['origin_n']} origins; {data['range_n']} laser observations; offline report: {opts.output}")
