# When one telescope stays wrong

A telescope reports a satellite off course. The first reading looks identical whether the satellite burned, the telescope made one bad measurement, or its pointing stayed off. Repeated sightings can distinguish those explanations: a burn changes what every station should see, while a pointing offset stays with one telescope.

**Use the Bayesian filter that estimates the offset, and propagate its uncertainty through a curved orbit.** The filter beat both learned alternatives on two independent simulated tests. The curved forecast improved the estimated region where a maneuvering satellite could be one orbit later. Point forecasts changed little.

[![Single-look tracking: the GRU loses to the bank on both tests; curved forecasts contain 88% and 92% of maneuvers, versus 26% and 20% for linear forecasts.](figures/persistent-bias.png)](figures/persistent-bias.pdf)

[Vector figure](figures/persistent-bias.svg) · [Figure source](figures/render.py) · [Protocol frozen before training](protocol.md) · [Full results](reference/results.json)

## Which filter should set the cause probabilities?

Each of 256 new orbits per test had four paired outcomes: coast, one bad reading, a burn, and a sustained pointing offset. Everyone saw the same history and exactly one additional sighting. The GRU and Transformer replaced only the four cause probabilities; all methods used the same conditional orbit estimates and the same linear forecast for this comparison. Validation chose the GRU before either test. Across 768 nonburn cases and 256 burns on each draw:

| Estimator | One-orbit position RMSE, km (draw 1 / 2) | False burn calls (draw 1 / 2) | True burn detections (draw 1 / 2) |
| --- | ---: | ---: | ---: |
| Bayesian filter | **7.04 / 6.89** | **2 / 5** | **232 / 244** |
| GRU | 7.67 / 7.34 | 20 / 12 | 230 / 235 |
| Transformer | 8.26 / 8.09 | 9 / 5 | 218 / 219 |

We required 10% lower RMSE, a paired 95% interval excluding zero and no extra false alarms on both draws. The GRU's errors were **8.9% higher** (95% interval: 3.9–15.2%) and **6.5% higher** (2.4–11.2%). Its false alarm count also rose on both. The intervals resample whole orbits, keeping all four outcomes together.

The scheduler chose radar in 1,018 of 1,024 cases on each draw. A [separate fixed-sensor check](reference/controls.json) on 256 fresh orbits gave the Bayesian filter the lowest overall RMSE with **each** of the three sensors. It also isolated the value of estimating a station offset. With the second telescope fixed, a filter that treated all sensor faults as temporary called 40 of the 256 persistent offsets burns. The filter with an offset estimate called **1** a burn, and reduced position RMSE on those cases from **32.11 to 8.62 km**. This was a follow-up check; it did not select a model.

## Where will the satellite be after a maneuver?

Holding the sighting, cause probabilities and fitted states fixed, we changed how the tracker forecasts their uncertainty. The linear forecast projects small errors through a tangent map. After a full revolution a velocity error also shifts the satellite radially. The curved forecast propagates a set of possible starting states through the two-body orbit, then estimates the mean position and covariance from where they land.

On two **fresh** samples of 256 maneuvers each, the raw 90% region contained **67 → 226** and **50 → 236** true positions: **26.2% → 88.3%** and **19.5% → 92.2%**. The paired 95% intervals for the gains were 55.9–68.0 and 67.2–77.7 percentage points. Across all causes, the median equivalent radius stayed near 340 m and position RMSE changed by less than 0.3% on either draw. The evidence supports a better uncertainty estimate; it does not resolve an improvement in point accuracy.

For maneuvers alone, the median equivalent radius moved from 491 to 494 m and from 495 to 487 m. The [original three-cause benchmark](../README.md), with its original observation schedule, had a different tradeoff: raw maneuver coverage rose from 26.2% to 82.4% and from 22.3% to 82.0%, while median maneuver-region radii grew about 36%. It still missed 90% on both draws. The [score file](reference/results.json) also reports results after fitting a separate radius multiplier for each method on 128 calibration orbits, including counts by cause.

## Use it

`PersistentBiasTracker` needs only the base package. Here is one complete simulated case, including the one paid sighting:

```python
from lsq_iod.tracking import PersistentBiasTracker
from lsq_iod.tracking.sim import simulate_bias

episode = simulate_bias("test", 1, seed=42)[3]
tracker = PersistentBiasTracker()
for i, sighting in enumerate(episode.history):
    tracker.observe(sighting, surprise=(i == episode.surprise))
choice = tracker.choose(episode.offers, episode.forecast_map)
tracker.observe(episode.outcomes[choice])
correction_m, covariance_m2 = tracker.forecast(episode.nominal_state, episode.horizon_s)
```

Add the returned three-dimensional correction to the propagated nominal position. The nominal state is the inertial Cartesian position (m) and velocity (m/s) at the possible maneuver epoch; the horizon is seconds from that epoch. A sensor stream supplies the selected sighting in place of `episode.outcomes[choice]`. The original three-cause `OrbitTracker` exposes the same curved projection via `forecast_orbit(nominal_state, horizon_s)`.

To replay the saved gates or train both on CPU, from the repository root:

```sh
python -m pip install -e '.[tracking]'
orbit-tracker bias --models docs/tracking/persistent-bias/reference --output tracking-runs/bias-replay
orbit-tracker bias --output tracking-runs/bias-train
python docs/tracking/persistent-bias/controls.py
```

Use empty output directories. The commands write per-episode scores and the paired comparisons. The [training record](reference/run.json) gives checkpoint selection and budget: one training seed, 512 training orbit groups, 128 validation groups, at most 24 epochs each. The two networks see only observed innovations, their predicted scales, geometry and timing. The Bayesian filter knows the three possible bias durations and uses the full likelihood for each.

**What this establishes:** performance on held-out station locations and altitude bands under the same sensor and two-body laws. The possible maneuver epoch and first affected reading are supplied, and the simulated offset is constant while active. Neither published observation pass has the truth trajectory or cause labels needed to verify these accuracy or coverage numbers on real satellites. The [blind tracking pilot](../blind/README.md) removes the alert and allows a slowly drifting telescope, with this benchmark kept frozen for comparison.
