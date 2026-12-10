"use strict";
const D = JSON.parse(document.getElementById("data").textContent),
  $ = (id) => document.getElementById(id),
  NS = "http://www.w3.org/2000/svg";
const states = {
  which: D.selected === "physics" ? "gru" : D.selected,
  pts: [],
  pick: 0,
  domain: 1,
};
const f = (x, d = 2) =>
    x == null || !Number.isFinite(x) ? "n/a" : x.toFixed(d),
  m = (x, d = 2) => (x == null ? "n/a" : f(x, d) + " m"),
  num = (n) => n.toLocaleString("en-US"),
  p = (a, b) => (b ? (100 * a) / b : 0);
const date = (s) =>
    new Date(s).toISOString().slice(0, 16).replace("T", " ") + " UTC",
  norm = (v) => Math.hypot(v[0], v[1], v[2]),
  name = (k) => D.names[k];
function elem(tag, attrs = {}, label) {
  const el = document.createElementNS(NS, tag);
  Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
  if (label != null) el.textContent = label;
  return el;
}
function cell(tag, txt) {
  const td = document.createElement(tag);
  td.textContent = txt;
  return td;
}
function niceTop(value) {
  const pow = 10 ** Math.floor(Math.log10(value || 1));
  return ([1, 2, 2.5, 4, 5, 7.5, 10].find((k) => k * pow >= value) ?? 10) * pow;
}
const maxErr = Object.values(D.points)
  .flatMap((x) => Object.values(x))
  .flat()
  .reduce((v, r) => Math.max(v, ...r.slice(3).map(norm)), 0);
states.domain = niceTop(maxErr * 1.015 || 1);
$("model").value = states.which;
function blocks() {
  const ship = $("craft").value,
    prev = $("block").value,
    el = $("block");
  el.replaceChildren(new Option("Both blocks", "all"));
  Object.keys(D.points[ship]).forEach((k) =>
    el.add(new Option(D.blocks[k] + " 01–03", k)),
  );
  el.value = [...el.options].some((o) => o.value === prev) ? prev : "all";
}

function showDirections(baseline, candidate) {
  const panel = $("axes");
  panel.replaceChildren();
  if (!candidate.n) {
    panel.textContent = "No matched positions for these dates.";
    return;
  }
  const delta = candidate.component_rms_m.map(
    (value, j) => value ** 2 - baseline.component_rms_m[j] ** 2,
  );
  const limit = Math.max(...delta.map(Math.abs), 1e-12);
  for (const [j, label] of ["Radial", "Along-track", "Cross-track"].entries()) {
    const row = document.createElement("div");
    row.className = "direction-row";
    const value = delta[j];
    const track = document.createElement("div");
    track.className = "direction-track";
    track.setAttribute("aria-hidden", "true");
    const bar = document.createElement("i");
    bar.className = value < 0 ? "less" : "more";
    bar.style.width = Math.abs(value / limit) * 48 + "%";
    track.append(bar);
    const diff =
      Math.abs(value) < 0.0005
        ? "0.000"
        : (value < 0 ? "−" : "+") + f(Math.abs(value), 3);
    row.append(cell("span", label), track, cell("b", diff + " m²"));
    panel.append(row);
  }
}

function draw() {
  const ship = $("craft").value,
    block = $("block").value,
    model = $("model").value,
    mi = D.models.indexOf(model),
    stats = D.views[ship][block],
    base = stats.models.physics,
    cand = stats.models[model];
  const pts = (
    block === "all"
      ? Object.values(D.points[ship]).flat()
      : D.points[ship][block]
  )
    .slice()
    .sort((a, b) => a[1].localeCompare(b[1]));
  states.pts = pts;
  states.which = model;
  states.pick = Math.max(0, Math.min(states.pick, pts.length - 1));
  const gain = stats.gain[model],
    gainLabel =
      gain == null
        ? "n/a"
        : Math.abs(gain) < 1e-7
          ? "No change"
          : f(Math.abs(gain), 1) + "% " + (gain > 0 ? "lower" : "higher");
  $("delta").textContent = gainLabel;
  $("delta").className =
    "delta " +
    (gain == null || Math.abs(gain) < 1e-7 ? "" : gain > 0 ? "good" : "bad");
  const interval = stats.interval?.[model],
    win = pts.filter((r) => norm(r[3 + mi]) < norm(r[3]) - 1e-10).length;
  $("comparison-sub").textContent =
    Array.isArray(interval) && interval.length === 2 && model !== "physics"
      ? "Paired 95% interval for the reduction: " +
        f(interval[0], 1) +
        "% to " +
        f(interval[1], 1) +
        "%. Resampling unit: UTC target day."
      : model === "physics"
        ? "The two axes show the same gravity forecast."
        : "Compared on exactly the same forecast targets.";
  $("plot-pop").textContent =
    D.ships[ship] +
    " · " +
    (block === "all"
      ? "1–3 Sep and 1–3 Nov 2019"
      : "1–3 " + D.blocks[block] + " 2019") +
    " · " +
    pts.length +
    " matched origins · " +
    win +
    " smaller with " +
    name(model) +
    ".";
  $("candidate-name").textContent = name(model);
  const body = $("paired-table");
  showDirections(base, cand);
  body.replaceChildren();
  const rows = [
    ["3D position RMSE", m(base.rmse_m, 3), m(cand.rmse_m, 3)],
    ["Radial RMSE", m(base.radial_rmse_m, 3), m(cand.radial_rmse_m, 3)],
    ["Laser range RMS", m(base.laser_rmse_m, 3), m(cand.laser_rmse_m, 3)],
    ["Inside 90% sphere", base.hits + "/" + base.n, cand.hits + "/" + cand.n],
    ["Sphere radius", m(base.radius_m), m(cand.radius_m)],
  ];
  rows.forEach((row) => {
    const tr = document.createElement("tr");
    const th = cell("th", row[0]);
    th.scope = "row";
    tr.append(th, cell("td", row[1]), cell("td", row[2]));
    body.append(tr);
  });
  $("laser-note").textContent = stats.ages.length
    ? num(cand.laser_n) +
      " measured normal points from " +
      stats.stations +
      " stations; forecast leads " +
      f(stats.ages[0] / 3600, 2) +
      "–" +
      f(stats.ages[1] / 3600, 2) +
      " h."
    : "No eligible independent laser ranges in this view.";
  $("announce").textContent = "";
  const plot = $("plot");
  plot.replaceChildren();
  const left = 63,
    right = 523,
    top = 36,
    btm = 338,
    W = right - left,
    H = btm - top,
    domain = states.domain;
  const compressed = $("scale").value === "compressed",
    val = (t) =>
      compressed ? Math.log1p(t / 0.1) / Math.log1p(domain / 0.1) : t / domain,
    X = (t) => left + W * val(t),
    Y = (t) => btm - H * val(t);
  plot.append(
    elem(
      "title",
      { id: "svg-title" },
      D.ships[ship] +
        ": " +
        name(model) +
        " versus physics, one-orbit position error in metres",
    ),
    elem(
      "desc",
      { id: "svg-desc" },
      "One mark per paired forecast. Below diagonal means smaller model error. " +
        pts.length +
        " origins; " +
        win +
        " smaller. " +
        (compressed
          ? "Axis spacing is log(1 + error / 0.1 metres); zeros are retained."
          : "Linear axes.") +
        " See the adjacent metrics and complete data table.",
    ),
    elem("path", {
      d: "M" + left + " " + btm + " H" + right + " V" + top + " Z",
      fill: "#e7f1eb",
    }),
  );
  let ticks = [];
  if (compressed) {
    ticks = [0];
    for (let pow = -4; pow <= Math.ceil(Math.log10(domain)); pow++)
      for (const k of [1, 3]) {
        let t = k * 10 ** pow;
        if (
          t < domain &&
          Y(ticks[ticks.length - 1]) - Y(t) > 38 &&
          Y(t) - top > 36
        )
          ticks.push(t);
      }
    ticks.push(domain);
  } else ticks = [0, domain / 4, domain / 2, (3 * domain) / 4, domain];
  for (const tick of ticks) {
    let x = X(tick),
      y = Y(tick),
      t = Number(tick.toPrecision(3));
    plot.append(
      elem("line", {
        x1: x,
        x2: x,
        y1: top,
        y2: btm,
        stroke: "#cad7d2",
        "stroke-width": 0.7,
      }),
      elem("line", {
        x1: left,
        x2: right,
        y1: y,
        y2: y,
        stroke: "#cad7d2",
        "stroke-width": 0.7,
      }),
      elem(
        "text",
        {
          x: x,
          y: btm + 21,
          "text-anchor": "middle",
          "font-size": 13,
          fill: "#485f68",
        },
        t,
      ),
      elem(
        "text",
        {
          x: left - 9,
          y: y + 5,
          "text-anchor": "end",
          "font-size": 13,
          fill: "#485f68",
        },
        t,
      ),
    );
  }
  plot.append(
    elem("line", {
      x1: left,
      y1: btm,
      x2: right,
      y2: top,
      stroke: "#71877e",
      "stroke-width": 1.55,
      "stroke-dasharray": "5 5",
    }),
    elem(
      "text",
      { x: left, y: 19, "font-size": 15, fill: "#132d38", "font-weight": 650 },
      name(model) + " error (m)",
    ),
    elem(
      "text",
      {
        x: (left + right) / 2,
        y: 384,
        "font-size": 15,
        "font-weight": 650,
        "text-anchor": "middle",
        fill: "#132d38",
      },
      "Physics-only error (m)",
    ),
  );
  const marks = elem("g");
  const hitboxes = elem("g");
  pts.forEach((r, i) => {
    let a = norm(r[3]),
      b = norm(r[3 + mi]),
      x = X(a),
      y = Y(b),
      diff = b - a;
    let mark;
    if (Math.abs(diff) < 1e-10)
      mark = elem("path", {
        d: "M" + x + " " + (y - 3.2) + " l3.2 3.2 -3.2 3.2 -3.2 -3.2 Z",
        fill: "#f4f2eb",
        stroke: "#647383",
        "stroke-width": 1,
      });
    else if (diff < 0)
      mark = elem("circle", {
        cx: x,
        cy: y,
        r: 3.4,
        fill: "#007568",
        opacity: 0.78,
      });
    else
      mark = elem("path", {
        d: "M" + (x - 2.9) + " " + (y - 2.9) + " l5.8 5.8 m0 -5.8 l-5.8 5.8",
        stroke: "#9d471e",
        "stroke-width": 1.55,
        opacity: 0.85,
      });
    marks.append(mark);
    const hit = elem("circle", {
      cx: x,
      cy: y,
      r: 7,
      fill: "transparent",
      "data-i": i,
      style: "cursor:pointer",
    });
    hit.append(
      elem(
        "title",
        {},
        date(r[1]) +
          ": physics " +
          m(a, 3) +
          ", " +
          name(model) +
          " " +
          m(b, 3),
      ),
    );
    hitboxes.append(hit);
  });
  plot.append(marks);
  const halo = elem("circle", {
    id: "halo",
    r: 8.5,
    stroke: "#132d38",
    "stroke-width": 2,
    fill: "none",
    "pointer-events": "none",
  });
  plot.append(halo, hitboxes);
  plot.onclick = (e) => {
    let id = e.target.getAttribute("data-i");
    if (id !== null) {
      states.pick = +id;
      selectPoint();
    }
  };
  states.X = X;
  states.Y = Y;
  $("origin").max = Math.max(0, pts.length - 1);
  selectPoint();
}
function selectPoint() {
  const i = states.pick,
    pts = states.pts,
    which = states.which,
    el = $("origin"),
    row = pts[i],
    h = $("halo"),
    out = $("individual");
  out.replaceChildren();
  el.value = i;
  $("prev").disabled = i === 0;
  $("next").disabled = i >= pts.length - 1;
  el.disabled = pts.length < 2;
  if (!row) {
    $("target-time").textContent = "No eligible target";
    h.setAttribute("visibility", "hidden");
    return;
  }
  const b = row[3],
    c = row[3 + D.models.indexOf(which)],
    t = date(row[1]),
    val = (x) => f(x, 3);
  h.setAttribute("visibility", "visible");
  h.setAttribute("cx", states.X(norm(b)));
  h.setAttribute("cy", states.Y(norm(c)));
  $("target-time").dateTime = row[1];
  $("target-time").textContent = "Target " + t;
  el.setAttribute(
    "aria-valuetext",
    "Forecast " + (i + 1) + " of " + pts.length + ", target " + t,
  );
  const items = [
    ["Forecast origin", date(row[0])],
    ["Physics error", m(norm(b), 3)],
    [name(which) + " error", m(norm(c), 3)],
    ["Compared model · R / T / N (m)", c.map(val).join(" / ")],
  ];
  for (const [k, v] of items) {
    const d = document.createElement("div");
    if (k.includes("R / T")) d.className = "xyz";
    d.append(cell("span", k), cell("strong", v));
    out.append(d);
  }
}
["model", "scale", "block"].forEach((id) =>
  $(id).addEventListener("change", () => {
    states.pick = 0;
    draw();
    $("announce").textContent = "Updated " + $("plot-pop").textContent;
  }),
);
$("craft").addEventListener("change", () => {
  blocks();
  states.pick = 0;
  draw();
  $("announce").textContent = "Updated " + $("plot-pop").textContent;
});
$("origin").addEventListener("input", (e) => {
  states.pick = +e.target.value;
  selectPoint();
});
$("prev").addEventListener("click", () => {
  if (states.pick > 0) states.pick--;
  selectPoint();
});
$("next").addEventListener("click", () => {
  if (states.pick < states.pts.length - 1) states.pick++;
  selectPoint();
});
blocks();
draw();
