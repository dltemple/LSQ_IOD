# Can a tracker recognize a burn without an alert?

**Keep the Bayesian tracker.** Across 32 simulated orbits, giving it the true event time and telescope drift rate reduced one-orbit position error from **5.167 km to 5.140 km (0.52%)**. The [protocol](protocol.md) required a 5% reduction before training a GRU or Transformer. All 32 affected telescopes had at least three repeat readings. The pilot stopped on forecast error; neither network was trained and neither reserved test draw was opened.

[Play a blind pass](demo.html) · [Download the figure](figures/blind-tracking.pdf) · [Pilot scores](reference/pilot.json) · [Development checks](reference/controls.json)

[![Blind tracking pilot and operating results on separate development orbits](figures/blind-tracking.png)](figures/blind-tracking.svg)

## What did knowing the answer to part of the problem buy?

Each orbit generated four passes with the same reference, station geometry and noise: clean, one bad angle reading, a velocity impulse, and one drifting telescope. The bank received 17 free readings plus one prescheduled follow-up. The pass clock and measurement geometry were independent of the event. Everyone forecast from the same cutoff, 204 seconds into the pass, to one nominal revolution later.

| Information given to the filter | Position RMSE, all 128 passes | RMSE on the 32 drifting-telescope passes |
| --- | ---: | ---: |
| Blind | 5.167 km | 6.188 km |
| True drift rate only | 5.018 km | 5.700 km |
| True onset time only | 5.228 km | 6.046 km |
| True onset time and drift rate | 5.140 km | 5.706 km |

The diagnostics received the same extra information on *every* member of a quartet, including clean passes. They never received the cause, the affected station, or the true orbit. Knowing the rate alone helped more on drifting-telescope passes than across all passes. Knowing the onset as well changed the errors on the other cases. These diagnostics describe this filter on this sample; they are not theoretical accuracy limits. The paired 95% interval for the joint reduction, resampling whole orbit groups, was **−3.87% to +6.00%**. The training decision was based on the prespecified point estimate, not a claim of equivalence.

## The harder problem was how soon to call a burn

The strongest blind baseline on 128 validation orbits used a fixed diffusion of 4 arcsec/√s for a telescope with a pointing fault (4.721 km RMSE, versus 4.726 km for the bank that inferred slow or fast drift). This fixed rate is the default in `BlindTracker`. Its burn alarm threshold and 90% region scale were fitted on 128 separate calibration orbits. The false-alarm budget was 1% of nonburn passes; a pass with several alarms counts once.

On **32 other development orbits**, it detected every burn eventually, but only **1/32** by the second sighting after onset. The other 31 alarms were late. The median delay was **42.2 seconds**; one of 96 nonburn passes triggered an alarm. One-orbit RMSE was 5.492 km. Its calibrated 90% region contained **108/128** true positions (84.4%), including **27/32** burns, at a median volume-equivalent radius of **318 m**. That radius describes ellipsoid volume, not typical 3D forecast error.

Removing all radar readings raised error to **11.115 km** on the same orbits. Lengthening the gap between readings raised median alarm delay to **78.1 seconds**, even though seven burns were detected within two sightings. Gaps make a sighting count look better while the spacecraft travels farther before detection. The [full control scores](reference/controls.json) also cover an unseen oscillating bias, a constant offset, each paid instrument separately, and a different fixed diffusion rate.

The [one earlier sighting study](../cadence/README.md) tests whether a different appointment reduces that delay at the same alarm budget. Its [responsive-radar follow-up](../cadence/responsive.md) separately tests whether the observed evidence can choose a better appointment than the clock.

## Reproduce or use the tracker

From the repository root, with the base package installed:

```sh
python -m pip install -e .
orbit-tracker blind --output tracking-runs/blind
```

Choose an empty directory. The command reproduces the pilot, its three diagnostics, calibration, nine development controls, two published passes and an offline interactive replay. The JSONL files record each acquired instrument, forecast error, uncertainty, alarm history and predictive log likelihood. The [run record](reference/run.json) distinguishes the pilot from the tests that stayed sealed.

```python
from lsq_iod.tracking import BlindTracker
from lsq_iod.tracking.blind_sim import simulate_blind

ep = simulate_blind("val", 1, seed=46)[2]
tracker = BlindTracker(ep.nominal_state)
for sighting in ep.sightings():
    predicted, measurement_cov = tracker.predict_measurement(sighting.look)
    tracker.observe(sighting)
    burn_probability = tracker.probabilities[2]
delta_position_m, position_cov_m2 = tracker.forecast(ep.horizon_s)
```

The nominal state is Cartesian position and velocity in GCRS at the start of the pass, in metres and metres per second. Supply each observed-minus-nominal measurement and its Jacobian with respect to that same state. Add the returned position correction to the nominal propagated position. The [filter](../../../src/lsq_iod/tracking/blind_bank.py) integrates over the possible event times and both telescope identities. It assigns four equal pass-level priors, reports the probability of a burn **by the latest reading**, and propagates the mixture through the curved two-body orbit.

**Scope.** The blind filter is not told the event time, but it knows the five possible windows centered at 30, 42, 54, 66 and 78 seconds; the simulator varies the true onset by up to two seconds around them. Instrument types, the drift family and impulse scale are also known. The two [published measurement passes](reference/published.json) have only seven held-out optical and three held-out radar readings, with no burn labels or independent truth orbit. Their one-step predictions agree across the blind drift models: the optical tail ends at 17.4 seconds, before any possible onset, and the radar pass has no telescope. This replay checks the measurement interface; it cannot validate drift inference or real maneuver detection.
