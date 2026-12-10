# How large a region buys protection from a drag change?

**Change the shape as well as the size.** On two fresh draws, the GRU's nominal 90% ellipsoid contained only **146/384** and **119/384** positions after an unannounced rise in drag. A direction-aware ellipsoid contained **368/384** and **359/384**. Its volume-equivalent radius was **22.41 m**, versus **28.12 m** for a uniform expansion calibrated to the same two-world target. The point forecast was identical.

[Frozen supplement](disturbance-protocol.md) · [Calibration settings](reference/envelope-lock.json) · [Paired results and semiaxes](reference/envelope-results.json) · [Original blackout study](README.md)

Each of the 384 tracks per test had *two* possible futures. In one, drag followed the original law. In the other, an independent 2–5× multiplier appeared for part of the unobserved orbit. Their entire observed histories were identical. The predictor did not receive the multiplier, its start time, duration or even whether a change occurred.

We used fresh ordinary and disturbed orbits to estimate how errors spread in the radial, along-track and cross-track directions. Uniform inflation retained the original shape. The direction-aware alternative used the equally weighted error second moments of the two types of orbit. Then, on *different* calibration orbits, each method took the larger of the two groups' 90% distance cutoffs. A single region around each point forecast had to cover both possibilities. The source [primary region](reference/lock.json) stayed frozen.

| Point model / region | Ordinary hits, of 384 (draw 1 / 2) | Disturbed hits, of 384 | Equivalent radius | Longest semiaxis |
| --- | ---: | ---: | ---: | ---: |
| GRU / nominal | 348 / 349 | 146 / 119 | 8.84 m | 94 m |
| GRU / uniform inflation | 384 / 384 | 356 / 343 | 28.12 m | 298 m |
| GRU / direction-aware | 384 / 384 | **368 / 359** | **22.41 m** | 335 m |
| Linear / nominal | 352 / 360 | 177 / 164 | 9.82 m | 96 m |
| Linear / uniform inflation | 382 / 384 | 354 / 341 | 26.32 m | 256 m |
| Linear / direction-aware | 382 / 384 | **366 / 361** | **22.42 m** | 326 m |

Both direction-aware methods passed the stated per-draw coverage and size requirements. The reduction in equivalent radius versus uniform inflation was 20.3% for the GRU and 14.8% for the default linear predictor. For the GRU the principal semiaxes were about **335, 39.1 and 0.86 m**, versus **298, 37.2 and 2.00 m** under uniform inflation. Spending less width in the narrowest direction allowed a longer major axis with a smaller total volume. The region was much larger than the nominal one and covered all ordinary GRU cases in these two draws. That extra conservatism is the price of guarding against an unobservable change.

Use the opt-in region only if disturbances like these belong in your uncertainty model. It cannot restore point accuracy: GRU position RMSE on the two paired disturbed futures was 111.7 and 126.6 m, versus 32.3 and 38.8 m when the original forcing law continued. It has not been validated for maneuvers, arbitrary atmospheric changes, or real satellites.

```python
from lsq_iod.tracking.residual_experiment import ResidualForecaster

ref = "docs/tracking/observatory/dynamics/reference"
model = ResidualForecaster(ref, disturbance=ref)
region = model.forecast(fixes, period_s).region90_m2
```

To replay the locked comparison from the repository root:

```sh
orbit-tracker disturbance --models docs/tracking/observatory/dynamics/reference \
  --settings docs/tracking/observatory/dynamics/reference --output tracking-runs/disturbance
```

Omit `--settings` to repeat envelope calibration with the same frozen point models. Output raw records contain the shared observations, each model's one point forecast, both possible terminal positions and the RTN frame, so coverage can be recomputed from the saved matrices.
