# Predicting one orbit after the observations stop

**Learning the missing force helped. Replacing a fitted linear force predictor with a GRU did not establish a further forecast gain.** With identical noisy starting states and gravity, position error one revolution after cutoff was 108–112 m for gravity alone, 43–45 m for a constant drag fitted over the last revolution, and about 37–38 m for both trained models. Keep the supervised linear predictor as the default. This experiment uses synthetic navigation fixes, not measurements from the telescope or Sentinel-3 experiments.

[View the chart](../figures/blackout-dynamics.png) · [Frozen protocol](protocol.md) · [Classical selection, calibration and checkpoint hashes](reference/lock.json) · [Two independent tests](reference/results.json) · [Blackout stresses](reference/stress.json) · [Force-shape diagnostic](reference/mechanism.json) · [Disturbance-aware envelope](disturbance.md)

## The blackout

Each satellite supplies 49 inertial Cartesian position and velocity fixes over two revolutions, with independent noise of 0.25 m and 0.0004 m/s per coordinate. All contenders use the *last measured state*, including its error. They receive nothing during the following orbit.

The force law contains the monopole and axisymmetric J2 term from the repo's ITG-Grace03s gravity coefficients. Its pole is fixed in the simulation frame. The unknown acceleration opposes inertial velocity; its magnitude varies with altitude, orbital phase and the synthetic density history. Four equally weighted families cover steady drag, periodic modulation, a smooth disturbance and correlated stochastic variability. This is not a thermosphere model or an operational orbit solution.

Drag does negative work. Changes in measured specific orbital energy, divided by distance travelled, give a noisy estimate of past along-velocity acceleration. The classical alternatives fit a constant or periodic drag, optionally with a relaxing trend; a regularized linear predictor trains on the same future-force labels as the network. The GRU encodes past measured energy increments and causal summaries. Its decoder rolls forward on its own predictions, elapsed phase and its hidden state. At each step softmax weights mix seven bounded physical acceleration magnitudes. This adapts the KVAE recurrent gating idea to a force law: gravity still moves the satellite. Both trained methods forecast twelve mean forces in µm/s², and the same integrator converts those forces to positions.

## Forecast error and uncertainty

Training used 768 whole orbits, three neural seeds and 40 epochs per seed; their predicted forces were averaged. On 192 separate validation orbits, the best classical model was ridge regression (regularization 1). Hyperparameters, weights and coverage calibration were locked before two test samples of 384 new orbits each. Test initial semimajor-axis altitudes were 385–435 km, a band omitted from training and validation; the four force families stayed the same.

| Predictor | Position RMSE, m (draw 1 / 2) | Inside nominal 90% region, of 384 (draw 1 / 2) | Volume-equivalent radius, m |
| --- | ---: | ---: | ---: |
| Known gravity only | 112.43 / 107.64 | 360 / 367 | 18.02 |
| Constant drag, last revolution | 44.54 / 42.87 | 355 / 356 | 12.08 |
| Supervised linear residual | 38.07 / 37.46 | 359 / 358 | 9.82 |
| Recurrent residual | 37.44 / 36.84 | 351 / 352 | 8.84 |

Relative to the selected linear predictor, GRU RMSE was **1.64% lower** (paired 95% interval −5.92% to +8.18%) and **1.66% lower** (−4.83% to +7.17%). Neither draw met the 10% gain or interval requirement. The GRU's empirical regions covered 91.4% and 91.7% of positions. Region shape was fitted in the radial/along-track/cross-track frame on 128 independent calibration errors; a further 128 set a finite-sample Mahalanobis cutoff. The quoted radius is that of a sphere with the same volume, not the long semiaxis or an error bound in every direction. Aggregate coverage is not a guarantee within each forcing regime.

**What the network used.** On 96 additional development orbits, its full profile gave 45.21 m RMSE. Replacing its twelve bins by their own orbit-average gave 50.01 m. Swapping each predicted profile with another orbit's gave 130.12 m. Supplying true future bin averages, which no estimator received, gave 8.80 m from the same noisy cutoff. Individual history carried information, and part of that information concerned the time profile. This [diagnostic](mechanism.md) did not select a model.

**Where it fails.** When all drag ceased, gravity alone gave 7.0 m RMSE versus 26.8 m for the GRU. With steady drag, a fitted constant gave 7.4 m versus 14.5 m for the GRU. In a separate stress the prefix had constant drag but the force increased fourfold partway through the blackout. The GRU's point error reached 161.7 m and only about 15% of positions were inside its nominal region. The linear predictor reached 159.2 m and about 28% coverage. No prefix-only model observed that change. The [uncertainty follow-up](disturbance.md) measures the price of protecting a forecast against a possible disturbance.

## Use a saved predictor

```python
from lsq_iod.tracking.residual_experiment import ResidualForecaster

model = ResidualForecaster("docs/tracking/observatory/dynamics/reference")
prediction = model.forecast(fixes, period_s)
```

`fixes` has shape (49, 6), in the same inertial frame throughout; observations are equally spaced by `period_s / 24`. The result contains the one-revolution position in metres, twelve predicted drag magnitudes, and a 3×3 ellipsoid matrix in the same frame. For position offset `d`, the 90% region is `d.T @ solve(region90_m2, d) <= 1`. The default linear model needs only base dependencies; select `model="gru"` to use the three stored PyTorch checkpoints. To replay all locked methods from the repository root:

```sh
python -m pip install -e '.[tracking]'
orbit-tracker residual --models docs/tracking/observatory/dynamics/reference --output tracking-runs/dynamics
```

Use an empty destination. Omit `--models` to refit before scoring. The output NPZs retain the actual measured histories, per-method forecasts, truth positions and errors for rechecking; the normalized model archives load without pickle. On a real spacecraft, harmonics beyond J2, time-varying orientation, radiation pressure, attitude, maneuvers and real measurement uncertainty may dominate. Neither the synthetic gain nor the region calibration transfers by assumption.
