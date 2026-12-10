# One orbit later

[Open the offline atlas](index.html) to compare the gravity forecast with three corrections on the same Sentinel-3A and Sentinel-3B observations. The page opens directly from disk. It embeds its data, styles and controls; no server, external font or JavaScript library is required. [2019 full-vector comparison: PDF](comparison.pdf) · [SVG](comparison.svg) · [PNG](comparison.png). [2020 radial-only follow-up: PDF](radial-altitude.pdf) · [SVG](radial-altitude.svg) · [PNG](radial-altitude.png). Both figures are 1600 × 900 and preserve the separate position and laser error units.

The paired plot shows **one point per forecast origin**. Select a spacecraft, test block and candidate. A point below the diagonal means the candidate’s final position is closer to the later GNSS position than the physical forecast is. Click a point, or use the forecast slider with the arrow keys, to see its time and signed radial, along-track and cross-track errors. Both axes have the same fixed numerical limits across views. Compressed spacing uses `log(1 + error / 0.1 m)` and retains zero; choose linear spacing to see absolute distances. Every eligible origin is plotted under either scale.

The three direction bars measure the change in **mean squared error** in each direction, in square metres. They add to the change in total mean squared error. RMSE differences do not have that property. Laser RMS comes from separately measured ranges with 1–2 hours of lead; radial position error is not a measurement of ocean height. The full score table and decision thresholds can be read without JavaScript.

From the repository root:

```sh
python3 docs/tracking/transfer/atlas/render.py
```

The standard-library renderer verifies [the 2019 position and laser records](../reference/records.json) against [the 2019 summary](../reference/results.json), then writes `index.html` and `comparison.svg`. For each position, it independently reconstructs the local frame from the physical forecast state, projects the Cartesian miss and adds each recorded correction. For each laser measurement, it subtracts observed range from predicted range. It then checks every spacecraft, time block, candidate, radius, count and RMS used in the report. The page gives the SHA-256 digests of both input files. The 2020 radial panel repeats the Cartesian and laser checks on its own records. Its figure compares all six windows in centimetres for radial error and shows pooled 3D and independent range errors in metres. The coastal panel reads its separate published scores. Each follow-up links to its own protocol and evidence.

Add `--exports` with `rsvg-convert` installed to regenerate the vector PDF and the PNG. Alternate inputs and output directories may be supplied with `--reference` and `--output`; noncanonical inputs carry a visible layout-fixture label in both the page and the figure. [Scientific report](../README.md) · [Registered 2019 decision rule](../protocol.md)
