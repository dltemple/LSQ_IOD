# One more sighting

Later studies: [a persistent telescope offset](persistent-bias/README.md) and [a blind tracker with no event alert](blind/README.md). Each has its own observation schedule and results.

A telescope sees a satellite off its predicted path. Did the instrument give a bad reading, or did the satellite change velocity? [Open the offline demo](demo.html), play through the alert, choose **one** measurement, then reveal the hidden cause. You can switch estimators without getting another reading.

This is a controlled simulation of orbit **tracking** around an existing reference orbit. The original LSQ_IOD tools still handle orbit acquisition from observations. The tracker knows the possible impulse time, but it does not know whether an event occurred. Its three explanations have equal prior probability in this experiment.

## What worked

[View the benchmark charts](figures/README.md) or [download the three-page PDF](figures/orbit-tracker-figures.pdf).

Each of **256 held-out orbits** appears in three worlds: coast, one faulty sighting, and one impulsive maneuver. The fault and maneuver give exactly the same history, including the alert. Every model gets the same three opportunities at the same unit cost: an early reading from the same telescope, a later one from a second telescope, or one radar range. All are above the local horizon. We score the 3D position one nominal orbital period later. This need not be the next visible station pass.

| Estimator | Best fixed look on validation | Test RMS with that look | Test RMS with adaptive look | False burn alarms / burn recall | Raw / calibrated 90% coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| Single robust Kalman | Early telescope | 34.35 km | 32.16 km | No mode output | 62.8% / 89.8% |
| Three-hypothesis Bayesian bank | Second telescope | 27.52 km | **21.95 km** | 3.3% / 73.8% | 66.9% / 89.8% |
| GRU gate | Second telescope | 29.00 km | 23.76 km | 6.4% / 74.2% | 69.0% / 88.7% |
| Transformer gate | Second telescope | 28.03 km | 22.73 km | 7.8% / 75.8% | 69.0% / 88.9% |

**Choosing the measurement helped all four estimators.** For the Bayesian bank the reduction was 5.57 km (20.2%); a 95% paired bootstrap interval resampling entire orbit groups was 3.20–7.92 km. Before the extra reading, fault-versus-burn AUC was exactly 0.50 for every model with a gate. For the bank it rose to 0.938 after the selected reading. Always choosing the second telescope gave higher AUC (0.974) but worse position error. The best look for identifying the cause is not necessarily the best look for forecasting position.

The Bayesian bank knows the simulator's prior and approximate noise laws. It was the strongest estimator here. The neural gates learn to weight the same three physical trajectories; neither learned gravity, and neither beat that baseline. There was one training seed per architecture.

**Uncertainty matters.** The raw, moment-matched Gaussian ellipsoids undercover. A separate calibration set supplies one radius multiplier for each method and policy. For the adaptive bank this raised coverage from 66.9% to 89.8% and the median volume-equivalent radius from 0.60 km to 3.37 km. This radius is the radius of a sphere of the same volume, not the longest axis of the ellipsoid. Calibration is empirical. On the primary test set the pooled region covered all 256 coast and all 256 fault positions, but only **178 of 256 burns (69.5%)**. Raw burn coverage was 22.7%.

After seeing that breakdown we checked a conservative alternative: take the largest of the three calibration-set radius multipliers and apply it to **every** new case, without knowing its cause. On [256 fresh confirmation orbits](reference/confirmation.json) (seed 91771), adaptive bank burn coverage rose from 65.2% with the pooled multiplier to **85.5%**, while the median equivalent radius grew from 3.39 to 6.86 km. It still missed the 90% target for burns. On this second sample, adaptive versus fixed bank error was 24.21 versus 25.92 km; the paired interval for the improvement ranged from a 0.86 km loss to a 3.90 km gain. The size of the scheduling benefit varies across draws.

## Run it

From the repository root with Python 3.10 or later:

```sh
python -m pip install -e '.[tracking,dev]'
orbit-tracker score --models docs/tracking/reference --output tracking-runs/replay
orbit-tracker run --output tracking-runs/train
orbit-tracker replay
```

`score` reloads the included pickle-free GRU and Transformer checkpoints and the frozen comparator and calibration choices. `run` retrains both in sequence on CPU. Both write `metrics.json`, per-episode scores in `episodes.jsonl`, and a self-contained `demo.html`. Supply an empty output directory. With just the base dependencies, use `orbit-tracker run --classical-only --output tracking-runs/classical` to compare the two classical estimators.

`replay` is a separate reality check on the published measurements. It fits only the first 85% of each pass and scores later directions or ranges before optionally assimilating them. It supplies no event labels. The filter given successive tail readings has more information than the frozen prefix fit. Neither pass supplies a truth orbit or evidence of a real burn. See the [published-pass replay](reference/published.json).

## Use the tracker on a stream

```python
from lsq_iod.tracking import OrbitTracker
from lsq_iod.tracking.learned import load_gate

tracker = OrbitTracker(load_gate("docs/tracking/reference/transformer.npz"))
for i, sighting in enumerate(history):
    tracker.observe(sighting, surprise=(i == alert_index))
index = tracker.choose(offers, future_position_map)
tracker.observe(acquire(offers[index]))
delta_position_m, covariance_m2 = tracker.forecast(future_position_map)
```

Here `acquire` is your sensor or replay callback. Each `Look` contains elapsed seconds, station, instrument, the measurement Jacobian with respect to the six-component **epoch** state, and per-channel noise. A `Sighting` adds the observed-minus-nominal residual. The reference epoch is the possible impulse time; the surprise flag marks its first affected reading. The forecast map is the 3 × 6 position derivative at the forecast horizon. Add the returned offset to the nominal propagated position. The Bayesian bank is available without PyTorch via `OrbitTracker()`; [the real-pass adapter](../../src/lsq_iod/tracking/replay.py) shows how to build sightings around a fitted LSQ orbit. Learned gates were trained on the synthetic instruments and noise settings only.

## How it works

1. [Generate paired observations](../../src/lsq_iod/tracking/sim.py). Draw a circular low-Earth reference and perturb its initial state. Generate truth using nonlinear elliptic two-body propagation. The estimator instead receives a first-order state-to-position map about the reference. Use LSQ_IOD's celestial-to-terrestrial rotation, WGS84 station geometry, and Earth GM to project optical tangent-plane coordinates and radar ranges. The two-body simulation omits drag and higher gravity harmonics.
2. [Track three possible explanations](../../src/lsq_iod/tracking/filters.py). A fault adds uncertainty to the first surprising *measurement*. A burn adds uncertainty to the underlying *velocity*. The two hypotheses give the same probability to the first surprise but different subsequent states. Each branch uses a Kalman covariance update. The robust baseline maintains just one orbit and caps large standardized corrections.
3. [Learn the mixing weights](../../src/lsq_iod/tracking/learned.py). The GRU and masked Transformer adapt the gates in the [KVAE experimental branch](https://github.com/dwight-temple_ramp/kvae/blob/82d6285357e12221d1013ba7b5b23835916ad5c0/src/kvae/dynamics.py). At each prefix they see standardized innovations, uncertainties, channel masks, station geometry and timing. They train on the simulated causes using prefix cross-entropy. The three physical branch estimates remain separate. The video encoder, smoother and future observations are not inputs to the gates.
4. [Choose one look](../../src/lsq_iod/tracking/planner.py). For each offer, use five Gauss–Hermite nodes per measured coordinate to estimate expected position variance one orbit ahead, including the separation between the three possible orbits. Buy the smallest expected variance. For a neural gate the planner starts with its current weights and approximates future reweighting with Gaussian branch likelihoods; after the actual sighting the network sets the new weights.
5. [Score held-out predictions](../../src/lsq_iod/tracking/benchmark.py). All fixed offers are replayed separately on the same draws. Each adaptive run consumes only its chosen outcome. Train on 512 orbit groups; use 128 different groups for checkpoint and fixed-look selection, 128 separate groups for uncertainty calibration, then 256 groups for the test. The test station network and altitude bands are absent from training and validation. The fault/burn mix, sensor types, and time schedule families remain the same. The packed [run configuration](reference/run.json) and [full breakdown by mode and policy](reference/metrics.json) include the seeds, versions and budgets.

The [persistent telescope bias follow-up](persistent-bias/README.md) tests a fourth explanation absent from this original benchmark: a telescope that stays misaligned while other stations remain accurate. It compares both learned gates with a Bayesian filter that can estimate the offset, then checks how orbit curvature changes maneuver uncertainty.
