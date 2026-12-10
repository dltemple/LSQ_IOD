# Sentinel-3A: one revolution without new positions

A model selected on **1 February 2017** forecast the position of this Earth-observation satellite about **101 minutes** ahead. Its 3D RMS error was **1.08–1.19 m** across three historical arcs. Changing only the gravity field from degree/order 36 to 10 raised the error to **29.43–30.82 m**. The independent laser ranges support the position result along the stations' lines of sight.

[February forecast chart](../figures/sentinel-forecast.png) · [Calendar comparison](../figures/sentinel-replication.png) · [Original protocol](protocol.md) · [February calibration](reference/sentinel-lock.json)

| Evaluation window, UTC | GNSS position product | One-orbit position RMSE | Inside February's 1.80 m sphere | 1–2 hour laser range RMS | Laser points scored / recorded on evaluation dates |
| --- | --- | ---: | ---: | ---: | ---: |
| [Feb 2–3](reference/sentinel-results.json) | TU Graz TVGOGO v3 | 1.19 m | 43 / 47 (91.5%) | 0.84 m | 447 / 447 |
| [May 1–3](may/sentinel-results.json) | Same v3 product | 1.08 m | 65 / 70 (92.9%) | 0.70 m | 769 / 802 |
| [Aug 1–3](august/sentinel-results.json) | TU Graz operational kinematic orbit | 1.18 m | 62 / 70 (88.6%) | 0.68 m | 628 / 659 |

The original [six-month test](replication-protocol.md) required **TVGOGO v3 in August**. Its [public archive stops in May](../sentinel-data-august/availability.json). Before preparing either new GNSS arc, we [registered two separate questions](replication-addendum.md): does the February result repeat in the last full month of the same product, and does it hold on the August dates using a different GNSS-only product? Both kept the February settings. The originally specified same-product August result remains unavailable.

## What a forecast sees

At each whole UTC hour, use only navigation fixes dated in the preceding hour to fit position and velocity. Estimate the revolution period from this prefix and propagate without further satellite observations. All three force models share the same fixes, Earth orientation, lunar and solar gravity, integrator and forecast horizons. The static [ITG-Grace03 field](https://icgem.gfz.de/getmodel/gfc/aa45aad8427a87efdb462fe0b5910b44920ad705962de0fa58376e914ad21f28/ITG-Grace03.gfc) supplies the gravity coefficients. The 36×36 model also beat fitting an extra constant force to that earlier hour: that variant had 4.65, 4.37 and 4.35 m position RMSE on the three arcs.

The 22 first-day forecast errors selected the model and supplied the 21st-smallest distance, **1.799976 m**, as its empirical 90% radius. The position labels are later GPS-derived coordinates. Adjacent hourly forecasts overlap, so the fractions in the table are observed coverage, not confidence guarantees for an independent mission. The delivered navigation solutions use retrospective processing, including carrier-phase information over a pass. Earth orientation and station weather are also archival. The experiment withholds later delivered positions from each fit; it does not establish what a real-time receiver would have known.

## What the ground lasers check

At each recorded laser transmit time, use the forecast issued one to two hours earlier. Predict both legs of the optical path from the moving station to the spacecraft reflector and back, applying station weather, correction flags and nominal reflector attitude. Compare with half the measured round-trip distance. The laser measurements were never used to select a model, fit an orbit, adjust a station bias or decide which residuals to retain. Multiple returns at one station are correlated.

February had a separate warm-up/calibration day. On the two follow-ups, 33 May and 31 August returns arrived before a forecast could have the required lead and full hour of prior fixes. Every other range was scored. As a separate geometry check, replacing the forecast with a position interpolated from fixes on **both sides** of the return gave 4.31 cm RMS over 577 February points, 5.50 cm over 802 May points and 10.22 cm over 659 August points. The centimetre numbers belong only to that diagnostic.

## How the neural model fared

The [frozen transfer test](transfer-protocol.md) gave the simulator-trained models 49 one-sided navigation states over the preceding two orbits. All three transfer methods started from the same state. One orbit later, the simple gravity control gave **1,146 m** RMSE, the learned linear correction **1,452 m**, and the GRU **1,643 m** on all 47 held-out February forecasts. The simulator covered lower orbits with a simpler gravity field. The 36×36 model above also uses a different state fit, so only the three [matched transfer results](reference/transfer.json) isolate the effect of adding a learned force.

## Replay and inspect

From the repository root, after `python -m pip install -e .`:

```sh
study=docs/tracking/observatory
orbit-tracker sentinel --data "$study/sentinel-data" --settings "$study/sentinel/reference" \
  --output tracking-runs/sentinel-february --workers 2
orbit-tracker sentinel --data "$study/sentinel-data-may" --settings "$study/sentinel/reference" \
  --replication --output tracking-runs/sentinel-may --workers 2
orbit-tracker sentinel --data "$study/sentinel-data-august" --settings "$study/sentinel/reference" \
  --replication --output tracking-runs/sentinel-august --workers 2
```

Use empty output directories. Omit `--settings` on February to repeat first-day selection before scoring. The follow-ups verify the February settings and exact fixture against [their digests](reference/replication-fixtures.json). To replay the neural transfer on the February command, install `.[tracking]` and add `--transfer-models "$study/dynamics/reference"`. All scoring works offline with the included fixtures.

Each result directory contains the hourly origins, per-model 3D and local-frame errors, individual signed laser residuals, station/day summaries, exclusions and the separate geometry audit. Data provenance, coordinate/time conventions and source-file hashes: [February TVGOGO and ILRS](../sentinel-data/README.md), [May TVGOGO and ILRS](../sentinel-data-may/README.md), [August operational GNSS and ILRS](../sentinel-data-august/README.md).
