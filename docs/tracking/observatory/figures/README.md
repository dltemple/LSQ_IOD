# Orbit observatory figures

The fleet and blackout figures use simulated satellites. The two Sentinel-3A figures use archived observations from a real spacecraft. Each figure is available as a 1600 × 900 PNG, an SVG with accessible text, and a vector PDF.

| Figure (PNG) | Vector downloads | What it shows | Inputs |
| --- | --- | --- | --- |
| [Fleet allocation](fleet-allocation.png) | [SVG](fleet-allocation.svg) · [PDF](fleet-allocation.pdf) | Alarm time saved versus round robin, paired 95% intervals, ranges bought after an alarm, false alarms and position error. | [Fleet results](../fleet/reference/results.json) and [counts from all saved scene traces](fleet-prior-alarms.json). |
| [Blackout dynamics](blackout-dynamics.png) | [SVG](blackout-dynamics.svg) · [PDF](blackout-dynamics.pdf) | Position error after one orbit without observations; coverage and region size on a separate simulated drag increase. | [Point forecasts](../dynamics/reference/results.json) and [uncertainty regions](../dynamics/reference/envelope-results.json). |
| [Sentinel-3A forecast](sentinel-forecast.png) | [SVG](sentinel-forecast.svg) · [PDF](sentinel-forecast.pdf) | Every February one-revolution position error and every eligible independent 1–2 hour laser range error. The reference-only geometry check uses future positions. | [February results, origins and ranges](../sentinel/reference/). |
| [Sentinel-3A across months](sentinel-replication.png) | [SVG](sentinel-replication.svg) · [PDF](sentinel-replication.pdf) | Every target hour in the two February test days and the three days each in May and August, with February’s frozen radius. May repeats February’s orbit product; August uses a different one. | [February](../sentinel/reference/), [May](../sentinel/may/) and [August](../sentinel/august/) forecast origins, laser ranges and summaries. |

From the repository root, rebuild all four from their checked-in records:

```sh
uv run --no-project --with matplotlib==3.11.2 python docs/tracking/observatory/figures/render.py
```

To render one figure, add `--only fleet-allocation`, `--only blackout-dynamics`, `--only sentinel-forecast` or `--only sentinel-replication`. The command installs Matplotlib in an isolated environment. You can also run the script directly in an environment with NumPy and Matplotlib. It does not refit a model, run a simulation, or download observations.

The fleet result file records alarm scores but does not retain the full pre-radar history. To regenerate [the compact count](fleet-prior-alarms.json), add `--only fleet-allocation --fleet-traces DIR`, where `DIR` contains the two `fleet-*.jsonl.gz` test files written by the [fleet experiment](../fleet/README.md). The script counts whether a selected track had crossed the common threshold before 90 seconds and records the hash of each decompressed trace.
