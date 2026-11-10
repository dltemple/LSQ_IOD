# Six-hour coastal water-level forecasts

A linear correction fitted at **San Francisco** reduced 2020 water-level error by **17.3% at San Francisco** and **11.6% at Monterey**, compared with carrying the latest measured tide residual forward. Monterey supplied no training, validation or calibration data. Each station contributed 8,755 six-hour forecasts.

[View the chart](coast-blackout.png) · [SVG](coast-blackout.svg) · [PDF](coast-blackout.pdf) · [Frozen protocol](../coast-protocol.md) · [2019 calibration and weights](reference/coast-lock.json) · [All 2020 results](reference/coast-results.json)

| 2020 station | Published tide RMSE | Latest residual RMSE | Learned residual RMSE | Reduction vs. latest, paired month interval | Inside learned ±6.92 cm interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| San Francisco | 7.26 cm | 3.72 cm | **3.08 cm** | 17.3% (14.0–20.2%) | 8,502 / 8,755 (97.1%) |
| Monterey | 7.44 cm | 3.31 cm | **2.93 cm** | 11.6% (8.2–15.6%) | 8,547 / 8,755 (97.6%) |

At every eligible UTC hour, subtract the published astronomical tide from each of the last 24 verified water levels. The baseline adds the most recent difference to the tide forecast six hours ahead. The fitted model estimates that future difference from the full day's history. Neither model sees weather, the actual target height or intervening gauge readings. The station's astronomical prediction remains the base in both cases.

## What repeated, and what did not

The linear model beat persistence in every calendar month at both sites. It met the [prespecified rule](../coast-protocol.md) of at least 5% lower RMSE and 85% interval coverage at each station. Its signed bias was **+0.59 cm** at San Francisco and **+0.51 cm** at Monterey; persistence was close to unbiased at both. The December-calibrated 90% interval covered more than 97% of 2020 points, making it conservative on this year.

Each paired interval resamples twelve whole UTC target months with replacement 4,000 times (seed 20201117), recomputing both methods' RMSE on the same hours. In a separate check we omitted the same calendar month from both stations together. The pooled reduction versus persistence ranged from **14.3% to 16.1%** across those twelve omissions. Nearby stations experience related weather and adjacent rolling forecasts overlap. These results measure retrospective six-hour gaps; they do not measure actual outage recovery, extreme-water alerts or transfer to another coastline. A useful next comparison on a new coast is a fitted model with only the latest residual. That would separate the value of a full day of history from the value of shrinking one reading toward its long-run mean.

## Observations and fit

The [NOAA CO-OPS Data Retrieval API](https://api.tidesandcurrents.noaa.gov/api/prod/) supplied verified `hourly_height` records and hourly `predictions` at [San Francisco, 9414290](https://tidesandcurrents.noaa.gov/stationhome.html?id=9414290) and [Monterey, 9413450](https://tidesandcurrents.noaa.gov/stationhome.html?id=9413450). All requests used metric units, GMT/UTC and each station's local mean lower low water datum (MLLW). Heights compare within a station and datum. The [2019](data/development.json) and [2020](data/test.json) manifests contain exact public URLs, original byte counts and SHA-256s. The original JSON replies are included losslessly compressed; the reader checks their original hashes. No record was excluded because of its error. NOAA supplies retrospectively verified heights; these downloads do not establish the gauge latency or harmonic-product revision a forecaster would have had in 2020.

The model used 7,267 San Francisco origins in January–October 2019. November's 691 origins selected ridge penalty 0.01. December's 715 origins set separate error radii from the 645th-smallest absolute error at each model: **25.50 cm** for tide alone, **7.20 cm** for persistence and **6.92 cm** for the fitted correction. All history and the target must fall inside the same split. We froze this fit and its radii before retrieving either 2020 station.

Each 2020 gauge and tide series had 8,784 observations on the hourly UTC grid. The first 23 origin hours lacked a complete within-year history and the last six had targets outside the year. All remaining 8,755 origins had both a complete prefix and a measured target. The five intervening heights play no role. [San Francisco predictions](reference/forecasts-9414290-2020.npz) and [Monterey predictions](reference/forecasts-9413450-2020.npz) contain the origin and target timestamps, observed water level, and all three forecasts in metres. The displayed July trace uses the first three UTC dates of the second half of the year.

## Offline replay

From the repository root after installing the package:

```sh
study=docs/tracking/transfer/coast
orbit-tracker coast --data "$study/data" --settings "$study/reference" --output tracking-runs/coast
```

Choose an empty output directory. Omit `--settings` to refit and recalibrate on the 2019 records before replaying 2020. Run `uv run --no-project --with matplotlib==3.11.2 python "$study/chart.py"` to rebuild the three chart exports from the recorded forecasts.

To check the source bytes against the public provider, the separate [download script](fetch.py) accepts `development` or `test`. For example: `python "$study/fetch.py" development /tmp/coops-2019-check --verify "$study/data/development.json"`. The script reports a source mismatch if NOAA has revised a response.
