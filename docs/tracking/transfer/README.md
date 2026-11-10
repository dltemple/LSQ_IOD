# What should a learned model correct?

[Open the interactive research atlas](atlas/index.html). It works offline. Select a spacecraft, month and model to inspect the paired forecasts, or follow the evidence from a failed three-dimensional correction to a successful test on fresh dates. The [independent audit](audit.md) repeats the key checks using original one-second navigation positions, separate laser calculations and raw tide records.

In an extracted copy, double-click **Open the atlas.html** at the top level. Share the whole folder or ZIP to keep the printable figures, source records and verification commands with the page.

**Correcting altitude worked better than correcting the whole orbit.** On 416 historical, one-revolution forecasts in 2020, a linear model trained only on Sentinel-3A reduced radial position error from **33.4 to 12.1 cm on 3A** and **35.7 to 13.3 cm on 3B**. The two other coordinates stayed with the gravity model. Overall 3D error improved by about 4%; independent laser RMS stayed within 1% of gravity on each spacecraft. These are orbital position errors, not errors in measured ocean height. [The separately registered 2020 test](radial/README.md) records every date, interval and comparison.

## The experiment that led to that result

Fit a physical orbit on the preceding hour of measured navigation positions. Predict forward through one revolution without new positions. The learner sees twelve five-minute bins of past deviations from the fit and the spacecraft's orbital and solar geometry. Its target is the three-component error the physical model would otherwise make. Ridge regression sees the same bins as the three-seed GRU. Both can apply a bounded correction; neither sees a future navigation fix, satellite identity or laser return. [Inputs](features.md) · [Learner specification](learners.md) · [Prior physics benchmark](../observatory/sentinel/README.md)

Use January–June 2019 to fit, July to select a model and August to set its uncertainty radius, all on Sentinel-3A. July selected the GRU: **0.57 m** 3D RMSE versus **0.59 m** for ridge and **1.20 m** for unadjusted gravity. The [weights and radii](reference/lock.json) were committed before the September and November tests. Nothing from 3B entered these choices.

| 2019 test, 140 one-orbit positions per spacecraft | Gravity 3D RMSE | Ridge 3D RMSE | GRU 3D RMSE | Gravity → GRU laser RMS, 1–2 h lead | GRU sphere coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sentinel-3A, new dates | 1.16 m | 1.50 m | 1.55 m | 0.67 → 0.74 m (544 points) | 108/140 |
| Sentinel-3B, new spacecraft | 1.06 m | 1.62 m | 1.68 m | 0.65 → 0.90 m (510 points) | 105/140 |

**The 3D correction failed its [registered rule](protocol.md).** On 3B the GRU reduced radial error from 0.339 to 0.130 m, but raised along-track error, in the direction the satellite was moving, from 0.937 to 1.661 m. Leaving out any one test target date still gave a 3D loss on both ships. Leaving out any one contributing station still gave a laser-range loss. In a [development diagnostic](diagnostic-protocol.md), giving each July orbit a different orbit's navigation innovations raised median GRU RMSE from 0.57 to 0.97 m. Swapping its geometry instead raised it to 1.18 m. These [input swaps](reference/diagnostics.json) show which information mattered in July; they do not establish the physical cause of the later loss.

## Using the method outside orbit determination

The [coastal gauge study](coast/README.md) uses a published astronomical tide for the physics and learns the difference between tide and measured water level. Across **8,755 six-hour forecasts per station in 2020**, ridge reduced RMS error against carrying the latest measured residual forward by **17.3% at San Francisco** and **11.6% at Monterey**. Monterey contributed no fitting or calibration data. The two nearby stations share weather, and the tests simulate missing readings in verified archives. [Three proposed experiments](ideas.md) describe what different measurements could tell us next.

## Verify or reproduce

From a downloaded repository or extracted research bundle, Python's standard library can verify the exhibit without the network or a package install:

```sh
python3 docs/tracking/transfer/verify.py
```

It checks the file fingerprints, recomputes spacecraft errors from the saved Cartesian endpoints, verifies the laser differences, and reconstructs the two 2020 gauge forecasts from the original NOAA observations and tides. It does not re-integrate the orbit or retrain a network. To repeat the physical propagation and score all three studies from their pinned inputs:

```sh
python -m pip install -e .
study=docs/tracking/transfer
orbit-tracker transfer --data "$study/data" --settings "$study/reference" --workers 2 --output tracking-runs/transfer-2019
orbit-tracker radial --data "$study/data" --models "$study/reference" --settings "$study/radial/reference" --workers 2 --output tracking-runs/radial-2020
orbit-tracker coast --data "$study/coast/data" --settings "$study/coast/reference" --output tracking-runs/coast-2020
```

Use empty output directories. Only retraining the GRU needs `python -m pip install -e '.[tracking]'`; `orbit-tracker transfer --fit-only` with data and output paths repeats the original fit without opening test outcomes. Every reported command is local. [Data sources, time conventions and rebuilding from original observations](data/README.md) · [2019 results](reference/results.json) · [All 2019 forecast records](reference/records.json)
